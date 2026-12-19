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

"""Bound binary request bodies while receiving them, including chunked uploads."""

import math
from threading import BoundedSemaphore

import numpy as np
from fastapi import Request
from starlette.concurrency import run_in_threadpool

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import Asset, User
from monailabel.server.access import principal
from monailabel.server.data import MAX_FILE_BYTES
from monailabel.server.drafts import draft_bytes
from monailabel.server.network import read_limited
from monailabel.server.reference_imports import decode_labels
from monailabel.server.service import Services


async def read_upload(request: Request) -> bytes:
    data = await read_limited(request, MAX_FILE_BYTES, "Image file exceeds 128 MiB.")
    if not data:
        raise DomainError("Select a nonempty image file.")
    return data


_decoders = BoundedSemaphore(2)


async def read_label_map(request: Request, asset: Asset) -> bytes:
    """Convert a viewer export to source-order bytes without relabeling or resampling."""
    content = await read_upload(request)

    def decode() -> bytes:
        if not _decoders.acquire(timeout=1):
            raise DomainError("Label import is busy. Try again shortly.", status=429)
        try:
            if asset.kind == "image2d":
                name = "mask.png"
            else:
                name = "mask.nii.gz" if content.startswith(b"\x1f\x8b") else "mask.nii"
            values, affine = decode_labels(name, content)
            if values.shape != tuple(asset.spatial_shape) or values.max() > 255:
                raise DomainError("Use one 8-bit project label ID per source pixel or voxel.")
            if asset.kind == "volume3d" and (
                affine is None
                or asset.affine is None
                or not np.allclose(affine, asset.affine, rtol=1e-5, atol=1e-4)
            ):
                raise DomainError("Mask affine does not match the source volume.")
            return values.astype(np.uint8).tobytes()
        finally:
            _decoders.release()

    return await run_in_threadpool(decode)


async def read_grid(
    request: Request,
    service: Services,
    user: User,
    asset_id: str,
    revision: int,
    action: str,
    planes: int = 1,
    *,
    label_map: bool = False,
    draft_id: str | None = None,
) -> tuple[Asset, bytes]:
    asset = await run_in_threadpool(service.store.get, Asset, asset_id)
    await run_in_threadpool(service.auth.require, user, asset.project_id, action)
    size = math.prod(asset.spatial_shape) * planes
    if draft_id is not None:
        if label_map:
            raise DomainError("Choose a draft or an exported mask.")
        await read_limited(request, 0, "Do not upload a mask when submitting a draft.")
        data = await run_in_threadpool(
            draft_bytes,
            asset,
            draft_id,
            "review" if action == "review" else "annotation",
            service,
            user,
        )
    elif label_map:
        data = await read_label_map(request, asset)
    else:
        data = await read_limited(request, size, "The mask exceeds the source grid.")
    if len(data) != size:
        raise DomainError("The mask dimensions differ from the source.")

    def check() -> None:
        current = principal(request, service)
        if user.id != current.id:
            raise Conflict("Reopen the image after changing accounts.")
        service.auth.require(current, asset.project_id, action)
        if service.store.get(Asset, asset_id).revision != revision:
            raise Conflict("The source revision changed. Keep a copy and reload.")

    await run_in_threadpool(check)
    return asset, data
