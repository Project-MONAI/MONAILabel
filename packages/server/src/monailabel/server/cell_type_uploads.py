# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Receive a source-grid mask together with the cell types of its objects."""

import math

from fastapi import Request
from pydantic import TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.types import Message

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import Asset, CellType, User
from monailabel.server.service import Services
from monailabel.server.slides import require_bounded
from monailabel.server.uploads import read_grid, recheck

# A list far past the limit is refused while it arrives, before it is parsed.
LIST_BYTES = 8 * 1024 * 1024
CELL_TYPES = TypeAdapter(list[CellType])


async def read_classified_grid(
    request: Request,
    service: Services,
    user: User,
    asset_id: str,
    revision: int,
    action: str,
    *,
    label_map: bool = False,
    draft_id: str | None = None,
) -> tuple[Asset, bytes, list[CellType] | None]:
    """A mask as the whole body, as ever, or as the `mask` part beside a `cell_types` part.

    A body without the part states no cell types, which is not the same as stating none.
    """
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        asset, content = await read_grid(
            request,
            service,
            user,
            asset_id,
            revision,
            action,
            label_map=label_map,
            draft_id=draft_id,
        )
        return asset, content, None
    if label_map or draft_id is not None:
        raise DomainError("Send cell types beside the source-grid mask of the image.")
    asset = await run_in_threadpool(service.store.get, Asset, asset_id)
    await run_in_threadpool(service.auth.require, user, asset.project_id, action)
    # Before any byte is read: a slide's full grid would be gigabytes of request body.
    require_bounded(asset)
    expected = math.prod(asset.spatial_shape)
    size = 0

    async def receive() -> Message:
        nonlocal size
        message = await request.receive()
        size += len(message.get("body", b""))
        if size > expected + 2 * LIST_BYTES:
            raise DomainError("The mask and its cell types exceed the source grid.", status=413)
        return message

    bounded = Request(request.scope, receive=receive)
    async with bounded.form(max_files=1, max_fields=1, max_part_size=LIST_BYTES) as form:
        stated, upload = form.get("cell_types"), form.get("mask")
        if not isinstance(stated, str) or not isinstance(upload, UploadFile):
            raise DomainError("Provide the cell types and the source-grid binary mask.")
        try:
            cell_types = CELL_TYPES.validate_json(stated)
        except ValidationError:
            raise DomainError(
                "Give each cell type a project label, a pixel of the image and a category of "
                "1 to 80 characters."
            ) from None
        content = await upload.read(expected + 1)
    if len(content) != expected:
        raise DomainError("The mask dimensions differ from the source.")

    def check() -> None:
        recheck(request, service, user, asset.project_id, action)
        if service.store.get(Asset, asset_id).revision != revision:
            raise Conflict("The source revision changed. Keep a copy and reload.")

    await run_in_threadpool(check)
    return asset, content, cell_types
