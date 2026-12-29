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

"""Authenticated display tiles and region submissions of whole slides."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.types import Message

from monailabel.core.errors import DomainError
from monailabel.core.models import Asset, Job
from monailabel.core.review_units import (
    RegionReview,
    RegionScope,
    ReviewUnit,
    SlideRegionCorrection,
    SlideRegionSubmission,
    UnitAnnotation,
)
from monailabel.core.slide_areas import SlideAreaRequest
from monailabel.server.access import Idempotency, Principal, Service, authorize
from monailabel.server.data import MAX_FILE_BYTES
from monailabel.server.slides import areas, regions
from monailabel.server.slides.reader import MAX_REGION_PIXELS
from monailabel.server.slides.service import MAX_TILE_SIDE
from monailabel.server.slides.tiff import MAX_LEVELS, MAX_SIDE
from monailabel.server.uploads import recheck

# One region's outline may list 65,536 pixel runs.
METADATA_BYTES = 4 * 1024 * 1024

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])

Coordinate = Annotated[int, Query(ge=0, le=MAX_SIDE)]
Side = Annotated[int, Query(ge=1, le=MAX_TILE_SIDE)]


@router.get("/projects/{project_id}/slide-capabilities")
def capabilities(project_id: str, service: Service) -> dict[str, int]:
    """The largest slide file an import may send; zero when slides are not streamed."""
    limit = service.slides.max_bytes
    return {"max_bytes": max(limit, MAX_FILE_BYTES) if limit else 0}


@router.get("/assets/{asset_id}/slide/region")
def region(
    asset_id: str,
    service: Service,
    x: Coordinate,
    y: Coordinate,
    width: Side,
    height: Side,
    level: Annotated[int, Query(ge=0, lt=MAX_LEVELS)] = 0,
) -> Response:
    """A rectangle of one pyramid level, in that level's pixel grid, as JPEG."""
    asset = service.store.get(Asset, asset_id)
    return Response(
        service.slides.region(asset, level, x, y, width, height),
        media_type="image/jpeg",
        # Slide pixels are private to project members; no cache may keep or share them.
        headers={"Cache-Control": "private, no-store"},
    )


@router.post("/assets/{asset_id}/slide/region-submissions", status_code=201)
async def submit_region(
    asset_id: str, request: Request, service: Service, user: Principal
) -> UnitAnnotation:
    """Save the label map of one region; the binary part holds that region's pixels only."""
    size = 0

    async def receive() -> Message:
        nonlocal size
        message = await request.receive()
        size += len(message.get("body", b""))
        # The largest region and its outline, whatever size the request states.
        if size > MAX_REGION_PIXELS + 2 * METADATA_BYTES:
            raise DomainError("A region submission exceeds the size of one region.", status=413)
        return message

    bounded = Request(request.scope, receive=receive)
    async with bounded.form(max_files=1, max_fields=1, max_part_size=METADATA_BYTES) as form:
        metadata, upload = form.get("metadata"), form.get("mask")
        if not isinstance(metadata, str) or not isinstance(upload, UploadFile):
            raise DomainError("Provide the region metadata and the binary mask of the region.")
        try:
            body = SlideRegionSubmission.model_validate_json(metadata)
        except ValidationError as exc:
            raise DomainError("Invalid region submission metadata.") from exc
        expected = body.region.width * body.region.height
        content = await upload.read(expected + 1)
    asset = service.store.get(Asset, asset_id)
    await run_in_threadpool(recheck, request, service, user, asset.project_id, "annotate")
    return await run_in_threadpool(
        regions.submit, service.store, service.artifacts, asset_id, body, content, user.id
    )


@router.post("/assets/{asset_id}/slide/area-annotations", status_code=202)
def annotate_area(
    asset_id: str,
    body: SlideAreaRequest,
    service: Service,
    user: Principal,
    key: Idempotency = None,
) -> Job:
    """Annotate an area larger than one region in tiles; it answers with a proposal per region."""
    return areas.start(
        service.store, service.artifacts, service.models, service.jobs, asset_id, body, user.id, key
    )


@router.post("/review-units/{unit_id}/review-complete", status_code=201)
async def correct_region(
    unit_id: str, request: Request, service: Service, user: Principal
) -> RegionReview:
    """Accept a region of a slide as the reviewer corrected it; the binary part holds its pixels."""
    unit = service.store.get(ReviewUnit, unit_id)
    expected = (
        unit.scope.region.width * unit.scope.region.height
        if isinstance(unit.scope, RegionScope)
        else 0
    )
    size = 0

    async def receive() -> Message:
        nonlocal size
        message = await request.receive()
        size += len(message.get("body", b""))
        # The reviewed region and its metadata, whatever size the request states.
        if size > min(expected, MAX_REGION_PIXELS) + 2 * METADATA_BYTES:
            raise DomainError("A region correction exceeds the size of its region.", status=413)
        return message

    bounded = Request(request.scope, receive=receive)
    async with bounded.form(max_files=1, max_fields=1, max_part_size=METADATA_BYTES) as form:
        metadata, upload = form.get("metadata"), form.get("mask")
        if not isinstance(metadata, str) or not isinstance(upload, UploadFile):
            raise DomainError("Provide the review metadata and the binary mask of the region.")
        try:
            body = SlideRegionCorrection.model_validate_json(metadata)
        except ValidationError as exc:
            raise DomainError("Invalid region review metadata.") from exc
        content = await upload.read(expected + 1)
    await run_in_threadpool(recheck, request, service, user, unit.project_id, "review")
    return await run_in_threadpool(
        regions.correct, service.store, service.artifacts, unit_id, body, content, user.id
    )
