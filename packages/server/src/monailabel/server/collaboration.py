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

"""Spatial feedback and independent readings from connected viewers."""

from __future__ import annotations

import io
from collections import Counter
from threading import BoundedSemaphore

import numpy as np
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response
from PIL import Image
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.inspection import (
    IndependentReading,
    Inspection,
    PairRequest,
    PairStatus,
    PinRequest,
    ReadingPair,
    ReviewPin,
)
from monailabel.core.models import Asset, Membership, Project, Role, User
from monailabel.core.video import VideoAsset
from monailabel.server.access import Principal, Service, authorize
from monailabel.server.data import validate_mask
from monailabel.server.drafts import mask_response
from monailabel.server.inspection import check_labels, open_pair
from monailabel.server.service import Services
from monailabel.server.slides import READINGS, require_bounded
from monailabel.server.uploads import read_grid

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


@router.get("/projects/{project_id}/pins")
def pins(project_id: str, service: Service) -> list[ReviewPin]:
    return service.store.list(ReviewPin, project_id)


class SamplePin(ReviewPin):
    """A pin as a viewer lists it beside the sample it belongs to."""

    author: str
    can_resolve: bool
    # False for a pin that was made on an earlier revision of the sample.
    current: bool


def sample_pins(
    source: Asset | VideoAsset, user: User, service: Services, resolved: bool
) -> list[SamplePin]:
    reviewer = bool(service.auth.roles(user, source.project_id) & {Role.MANAGER, Role.REVIEWER})
    with service.store.reading() as db:
        notes = [
            note
            for note in db.list(ReviewPin, source.project_id)
            if note.asset_id == source.id and (resolved or not note.resolved_by)
        ]
        names = {i: db.get(User, i).username for i in {note.author_id for note in notes}}
        return [
            SamplePin(
                **note.model_dump(),
                author=names[note.author_id],
                can_resolve=not note.resolved_by and (reviewer or note.author_id == user.id),
                current=note.base_revision == source.revision,
            )
            for note in notes
        ]


@router.get("/assets/{asset_id}/pins")
def asset_pins(
    asset_id: str, user: Principal, service: Service, resolved: bool = False
) -> list[SamplePin]:
    return sample_pins(service.store.get(Asset, asset_id), user, service, resolved)


@router.get("/videos/{video_id}/pins")
def video_pins(
    video_id: str, user: Principal, service: Service, resolved: bool = False
) -> list[SamplePin]:
    return sample_pins(service.store.get(VideoAsset, video_id), user, service, resolved)


@router.post("/assets/{asset_id}/pins")
def pin(asset_id: str, body: PinRequest, user: Principal, service: Service) -> ReviewPin:
    return add_pin(asset_id, body, user, service, False)


_decoders = BoundedSemaphore(2)


@router.get("/videos/{video_id}/frames/{frame}/preview")
def video_frame(video_id: str, frame: int, service: Service) -> Response:
    asset = service.store.get(VideoAsset, video_id)
    if not 0 <= frame < asset.frames:
        raise DomainError("Choose a frame in this source.")
    if not _decoders.acquire(timeout=1):
        raise DomainError("Video is busy. Try again shortly.", status=429)
    try:
        image = service.video_tracking.frame(asset, frame)
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        return Response(buffer.getvalue(), media_type="image/png")
    finally:
        _decoders.release()


@router.post("/videos/{video_id}/pins")
def video_pin(video_id: str, body: PinRequest, user: Principal, service: Service) -> ReviewPin:
    return add_pin(video_id, body, user, service, True)


def add_pin(
    identifier: str, body: PinRequest, user: User, service: Service, video: bool
) -> ReviewPin:
    with service.store.transaction() as db:
        asset: Asset | VideoAsset = (
            db.get(VideoAsset, identifier) if video else db.get(Asset, identifier)
        )
        if asset.revision != body.base_revision:
            raise Conflict("The source revision changed. Reload before commenting.")
        shape = (
            [asset.height, asset.width, asset.frames]
            if isinstance(asset, VideoAsset)
            else asset.spatial_shape
        )
        if len(body.position) != len(shape) or any(
            v >= size for v, size in zip(body.position, shape, strict=True)
        ):
            raise DomainError("Choose a location on the source grid.")
        if body.label_id and body.label_id not in {
            label.id for label in db.get(Project, asset.project_id).labels
        }:
            raise DomainError("Choose a label of the project.")
        if not body.message.strip():
            raise DomainError("Write a comment or a question.")
        note = ReviewPin(
            **body.model_dump(),
            project_id=asset.project_id,
            asset_id=asset.id,
            author_id=user.id,
        )
        db.insert(note)
        return note


@router.post("/projects/{project_id}/pins/{pin_id}/resolve-pin")
def resolve(project_id: str, pin_id: str, service: Service, user: Principal) -> ReviewPin:
    reviewer = bool(service.auth.roles(user, project_id) & {Role.MANAGER, Role.REVIEWER})
    with service.store.transaction() as db:
        note = db.get(ReviewPin, pin_id)
        if note.project_id != project_id or (note.author_id != user.id and not reviewer):
            raise DomainError(
                "Only the author or a project reviewer can resolve this pin.",
                status=403,
            )
        if note.resolved_by:
            raise Conflict("The note is already resolved.")
        updated = note.model_copy(update={"resolved_by": user.id})
        db.update(updated)
        return updated


@router.post("/projects/{project_id}/pairs")
def create_pair(project_id: str, body: PairRequest, service: Service) -> ReadingPair:
    with service.store.transaction() as db:
        asset = db.get(Asset, body.asset_id)
        if asset.project_id != project_id:
            raise DomainError("Choose an image in this project.")
        require_bounded(asset, READINGS)
        if asset.revision != body.base_revision or asset.annotation_id or open_pair(db, asset):
            raise Conflict("Select an unsubmitted source without an open reading pair.")
        readers = []
        for identifier in body.members:
            member = db.get(Membership, identifier)
            if (
                member.project_id != project_id
                or not set(member.roles) & {Role.MANAGER, Role.ANNOTATOR}
                or not db.get(User, member.user_id).active
            ):
                raise DomainError("Choose two active project annotators.")
            readers.append(member.user_id)
        labels = [label.id for label in db.get(Project, project_id).labels if label.id]
        if not labels or len(set(readers)) != 2:
            raise DomainError("Two distinct readers and at least one label are required.")
        pair = ReadingPair(
            project_id=project_id,
            asset_id=asset.id,
            base_revision=asset.revision,
            readers=readers,
            labels=labels,
        )
        db.insert(pair)
        return pair


@router.get("/projects/{project_id}/pairs")
def pairs(project_id: str, user: Principal, service: Service) -> list[PairStatus]:
    roles = service.auth.roles(user, project_id)
    reviewer = bool(roles & {Role.MANAGER, Role.REVIEWER})
    editor = bool(roles & {Role.MANAGER, Role.ANNOTATOR})
    with service.store.transaction() as db:
        readings = db.list(IndependentReading, project_id)
        seen = Counter(r.pair_id for r in readings)
        done = {r.pair_id for r in readings if r.reader_id == user.id}
        return [
            PairStatus(
                id=p.id,
                asset_id=p.asset_id,
                labels=p.labels,
                submitted=seen[p.id],
                mine=editor and user.id in p.readers and p.id not in done,
                can_reconcile=reviewer and seen[p.id] == 2,
            )
            for p in db.list(ReadingPair, project_id)
            if not p.cancelled
            and not p.annotation_id
            and (reviewer or (editor and user.id in p.readers))
        ]


@router.post("/projects/{project_id}/pairs/{pair_id}/cancel-pair")
def cancel_pair(project_id: str, pair_id: str, service: Service) -> dict[str, bool]:
    with service.store.transaction() as db:
        pair = db.get(ReadingPair, pair_id)
        if pair.project_id != project_id or pair.annotation_id or pair.cancelled:
            raise Conflict("Choose an open reading pair in this project.")
        db.update(pair.model_copy(update={"cancelled": True}))
        return {"cancelled": True}


@router.post("/assets/{asset_id}/pairs/{pair_id}/readings")
async def read_independently(
    asset_id: str,
    pair_id: str,
    request: Request,
    user: Principal,
    service: Service,
    x_edit: str = Header(),
    label_map: bool = False,
    draft_id: str | None = None,
) -> dict[str, bool]:
    try:
        inspection = Inspection.model_validate_json(x_edit)
    except ValidationError:
        raise DomainError("Confirm every label of the reading.") from None
    _, data = await read_grid(
        request,
        service,
        user,
        asset_id,
        inspection.base_revision,
        "annotate",
        label_map=label_map,
        draft_id=draft_id,
    )

    def complete() -> dict[str, bool]:
        with service.store.transaction() as db:
            asset = db.get(Asset, asset_id)
            pair = open_pair(db, asset)
            if not pair or pair.id != pair_id or user.id not in pair.readers:
                raise DomainError("An active reader assignment is required.", status=403)
            if any(
                r.pair_id == pair_id and r.reader_id == user.id
                for r in db.list(IndependentReading, asset.project_id)
            ):
                raise Conflict("Your reading is already sealed.")
            project = db.get(Project, asset.project_id)
            if set(pair.labels) != {label.id for label in project.labels if label.id}:
                raise Conflict("The project's labels changed. Start a new reading pair.")
            mask = validate_mask(
                np.frombuffer(data, dtype=np.uint8).reshape(asset.spatial_shape),
                asset,
                project,
            )
            if asset.revision != inspection.base_revision:
                raise Conflict("The source has changed.")
            names = {label.id: label.name for label in project.labels if label.id in pair.labels}
            check_labels(inspection, names, mask)
            if set(inspection.present + inspection.absent) != set(pair.labels):
                raise DomainError("Confirm every label before sealing this reading.")
            db.insert(
                IndependentReading(
                    project_id=asset.project_id,
                    asset_id=asset.id,
                    pair_id=pair_id,
                    reader_id=user.id,
                    mask_key=service.artifacts.put_array(mask),
                )
            )
        return {"sealed": True}

    return await run_in_threadpool(complete)


@router.get("/assets/{asset_id}/pairs/{pair_id}/readings/{number}")
def reading(
    asset_id: str,
    pair_id: str,
    number: int,
    user: Principal,
    service: Service,
    nifti: bool = False,
    png: bool = False,
) -> Response:
    source = service.store.get(Asset, asset_id)
    service.auth.require(user, source.project_id, "review")
    with service.store.transaction() as db:
        pair = open_pair(db, db.get(Asset, asset_id))
        if not pair or pair.id != pair_id or number not in (0, 1):
            raise Conflict("The reading pair is unavailable.")
        results = {
            r.reader_id: r.mask_key
            for r in db.list(IndependentReading, source.project_id)
            if r.pair_id == pair_id
        }
        if set(results) != set(pair.readers):
            raise Conflict("Wait for both independent readings.")
        key = results[pair.readers[number]]
    return mask_response(source, service.artifacts.array(key).tobytes(), nifti, png)
