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

"""Let a viewer move on to the next sample without returning to the web page."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import JsonValue

from monailabel.core.models import Asset, Contract
from monailabel.core.review_units import UnitScope
from monailabel.core.video import VideoAsset
from monailabel.core.work import Task
from monailabel.server.access import Principal, Service, authorize, request_token
from monailabel.server.console_api import require_review_target
from monailabel.server.work_queue import Source, Waiting, following, places

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])

Viewer = Literal["slicer", "ohif", "qupath", "cvat"]
Mode = Literal["annotation", "review"]
Identifier = Annotated[str | None, Query(max_length=64)]
NOTHING_WAITING = "No more samples are waiting for you in this project."


class OpenRequest(Contract):
    """The existing launch call for a viewer that needs a job to open a sample."""

    method: Literal["POST"] = "POST"
    path: str
    body: dict[str, JsonValue] | None = None


class NextUnit(Contract):
    id: str
    name: str
    revision: int
    scope: UnitScope


class NextItem(Contract):
    asset_id: str
    kind: Literal["image2d", "volume3d", "video"]
    name: str
    revision: int
    task: Task
    status: Literal["unannotated", "changes_requested", "pending"]
    # Whether this comes from an assignment to the account or from unassigned work.
    assigned: bool
    annotation_id: str | None
    unit: NextUnit | None
    # Another region or frame range of the sample that is already open.
    same_sample: bool
    open: OpenRequest | None


class NextSample(Contract):
    viewer: Viewer
    mode: Mode
    # Items that still wait once `next` has been opened.
    remaining: int
    message: str | None
    next: NextItem | None


def opens(viewer: Viewer, source: Source) -> bool:
    if isinstance(source, VideoAsset):
        return viewer == "cvat"
    return viewer in ({"slicer", "ohif"} if source.kind == "volume3d" else {"qupath"})


def launch(viewer: Viewer, mode: Mode, source: Source) -> OpenRequest | None:
    if viewer == "ohif":
        return OpenRequest(path=f"/api/assets/{source.id}/viewer?name=ohif&mode={mode}")
    if viewer == "cvat":
        return OpenRequest(
            path=f"/api/videos/{source.id}/editor",
            body={"base_revision": source.revision, "mode": mode},
        )
    # Slicer and QuPath load another sample of the project in the running viewer.
    return None


def describe(row: Waiting, viewer: Viewer, mode: Mode, current: str | None) -> NextItem:
    source = row.source
    return NextItem(
        asset_id=source.id,
        kind=source.kind,
        name=source.name,
        revision=source.revision,
        task=row.task,
        status=row.status,
        assigned=row.assigned,
        annotation_id=row.annotation_id,
        unit=NextUnit(
            id=row.unit.id, name=row.unit.name, revision=row.unit.revision, scope=row.unit.scope
        )
        if row.unit
        else None,
        same_sample=source.id == current,
        open=launch(viewer, mode, source),
    )


@router.get("/projects/{project_id}/next-sample")
def next_sample(
    project_id: str,
    service: Service,
    user: Principal,
    viewer: Viewer,
    mode: Mode,
    current: Identifier = None,
    current_unit: Identifier = None,
) -> NextSample:
    """The sample this account should open next in this viewer, as My Work and Reviews order it.

    `current` is the sample that is open and `current_unit` its region or frame range
    under review; neither is ever returned. The answer starts after the open sample's
    place in that order and wraps around: skipping a sample moves on, and so does
    submitting or deciding it, so a skipped sample returns after the rest. After a
    decision on one region or range, the rest of the same sample comes first.
    """
    task: Task = "review" if mode == "review" else "annotate"
    service.auth.require(user, project_id, task)
    with service.store.reading() as session:
        rows = [
            row for row in places(session, project_id, user.id, task) if opens(viewer, row.source)
        ]
    row, remaining = following(rows, current, current_unit)
    return NextSample(
        viewer=viewer,
        mode=mode,
        remaining=remaining,
        message=None if row else NOTHING_WAITING,
        next=describe(row, viewer, mode, current) if row else None,
    )


class ViewerSession(Contract):
    mode: Mode


class OpenedSample(Contract):
    asset_id: str
    mode: Mode
    # The browser desktop that now shows this sample; none in a native viewer.
    desktop_id: str | None


@router.post("/assets/{asset_id}/viewer-session")
def viewer_session(
    asset_id: str, body: ViewerSession, request: Request, service: Service, user: Principal
) -> OpenedSample:
    """Check that a running Slicer or QuPath may load this sample, before it does.

    A browser desktop is recorded for one sample. When its viewer moves on, the record
    follows, so the desktop list names what is shown and the first sample no longer
    decides whether the desktop stays open.
    """
    asset = service.store.get(Asset, asset_id)
    if body.mode == "review":
        require_review_target(service, user, asset)
    desktop = service.desktops.retarget(request_token(request), user, asset, body.mode)
    return OpenedSample(
        asset_id=asset.id, mode=body.mode, desktop_id=desktop.id if desktop else None
    )
