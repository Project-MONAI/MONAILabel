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

"""Receive a TIFF or SVS upload on disk, so its size never has to fit in memory."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import Request
from starlette.concurrency import run_in_threadpool

from monailabel.core.errors import DomainError
from monailabel.core.models import Asset, ImageMetadata, User
from monailabel.server.data import MAX_FILE_BYTES
from monailabel.server.service import Services
from monailabel.server.slides.service import size_text
from monailabel.server.uploads import recheck

NAMES = (".tif", ".tiff", ".svs")
MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
# Free space left for the database, masks and other work after a slide is stored.
RESERVE = 1024 * 1024 * 1024
SPACE_CHECK = 64 * 1024 * 1024
WRITE = 1024 * 1024


def streamed(name: str) -> bool:
    return name.lower().endswith(NAMES)


def require_space(root: Path, incoming: int) -> None:
    if shutil.disk_usage(root).free < incoming + RESERVE:
        raise DomainError(
            "The server does not have enough free disk space for this slide.", status=507
        )


async def receive(
    request: Request, service: Services, user: User, project_id: str, metadata: ImageMetadata
) -> Asset:
    limit = max(service.slides.max_bytes, MAX_FILE_BYTES)
    oversized = f"Slide file exceeds {size_text(limit)}."
    declared = None
    length = request.headers.get("content-length")
    if length is not None:
        try:
            declared = int(length)
        except ValueError as exc:
            raise DomainError("Invalid Content-Length.", status=400) from exc
        if declared < 0:
            raise DomainError("Invalid Content-Length.", status=400)
        if declared > limit:
            raise DomainError(oversized, status=413)
    root = service.artifacts.root
    if declared is not None and declared > MAX_FILE_BYTES:
        await run_in_threadpool(require_space, root, declared)
    # Inside private storage, with a name the cleanup at server start removes.
    descriptor, name = tempfile.mkstemp(dir=root)
    path = Path(name)
    try:
        digest = hashlib.sha256()
        size = checked = buffered = 0
        head = b""
        pending: list[bytes] = []
        with os.fdopen(descriptor, "wb") as stream:

            def write(blocks: list[bytes]) -> None:
                for block in blocks:
                    stream.write(block)
                    digest.update(block)

            async for block in request.stream():
                size += len(block)
                if len(head) < 4:
                    head = (head + block[:4])[:4]
                if size > MAX_FILE_BYTES:
                    # Only a TIFF may be larger than an ordinary image file.
                    if head not in MAGIC:
                        raise DomainError("Image file exceeds 128 MiB.", status=413)
                    if size > limit:
                        raise DomainError(oversized, status=413)
                    if size - checked >= SPACE_CHECK:
                        checked = size
                        await run_in_threadpool(
                            require_space, root, max(0, (declared or size) - size)
                        )
                pending.append(block)
                buffered += len(block)
                if buffered >= WRITE:
                    await run_in_threadpool(write, pending)
                    pending, buffered = [], 0
            await run_in_threadpool(write, pending)
        if not size:
            raise DomainError("Select a nonempty image file.")

        def finish() -> Asset:
            # A slow upload can outlive the session or role that started it.
            recheck(request, service, user, project_id, "manage")
            return service.slides.import_file(project_id, metadata, path, digest.hexdigest())

        return await run_in_threadpool(finish)
    finally:
        path.unlink(missing_ok=True)
