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

"""Authenticated clip import, CVAT launch, immutable tracks and review."""

import tempfile
from pathlib import Path
from typing import Annotated

import fastapi
from fastapi import APIRouter, Depends, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import Field

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import Contract, Job, Project, ReviewDecision
from monailabel.core.video import (
    TrackAnnotation,
    TrackSubmission,
    VideoAsset,
    VideoDecision,
    VideoEditorRequest,
    VideoFindTrackingRequest,
    VideoImport,
    VideoInteractiveRequest,
    VideoMetadata,
    VideoTargetRequest,
    VideoTrackingProposal,
    VideoTrackingRequest,
)
from monailabel.server.access import Principal, Service, authorize
from monailabel.server.labels import resolve_labels
from monailabel.server.review_units.decisions import ViewerDecision
from monailabel.server.video import review
from monailabel.server.video.assets import MAX_VIDEO_BYTES
from monailabel.server.video.models import VideoEditor

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


@router.get("/projects/{project_id}/videos")
def videos(project_id: str, service: Service) -> list[VideoAsset]:
    service.store.get(Project, project_id)
    return service.store.list(VideoAsset, project_id)


@router.get("/projects/{project_id}/video-capabilities")
def capabilities(project_id: str, service: Service) -> dict[str, bool]:
    return {
        "cvat": service.video_editors.managed or service.video_editors.client is not None,
        "managed": service.video_editors.managed,
    }


@router.post("/projects/{project_id}/videos/upload", status_code=201)
async def upload(
    project_id: str,
    request: Request,
    metadata: Annotated[VideoImport, Query()],
    service: Service,
) -> VideoAsset:
    length = request.headers.get("content-length")
    if length is not None:
        try:
            size = int(length)
        except ValueError as exc:
            raise DomainError("Invalid Content-Length.", status=400) from exc
        if size < 0:
            raise DomainError("Invalid Content-Length.", status=400)
        if size > MAX_VIDEO_BYTES:
            raise DomainError("Video exceeds 2 GiB.", status=413)
    with tempfile.TemporaryDirectory(prefix="monailabel-video-") as directory:
        path = Path(directory) / "clip.bin"
        with path.open("wb") as stream:
            size = 0
            async for block in request.stream():
                size += len(block)
                if size > MAX_VIDEO_BYTES:
                    raise DomainError("Video exceeds 2 GiB.", status=413)
                await run_in_threadpool(stream.write, block)
        return await run_in_threadpool(service.videos.import_file, project_id, metadata, path)


@router.get("/videos/{video_id}/metadata")
def metadata(video_id: str, service: Service) -> VideoMetadata:
    asset = service.store.get(VideoAsset, video_id)
    return VideoMetadata.model_validate_json(service.artifacts.read(asset.metadata_key))


@router.get("/videos/{video_id}/source")
def source(video_id: str, service: Service) -> FileResponse:
    asset = service.store.get(VideoAsset, video_id)
    return FileResponse(service.artifacts.path(asset.source_key), filename=asset.name)


@router.get("/videos/{video_id}/tracks")
def tracks(video_id: str, service: Service) -> TrackSubmission:
    asset = service.store.get(VideoAsset, video_id)
    return TrackSubmission(base_revision=asset.revision, document=service.videos.document(asset))


@router.get("/videos/{video_id}/revisions")
def revisions(video_id: str, service: Service) -> list[TrackAnnotation]:
    asset = service.store.get(VideoAsset, video_id)
    return [
        item
        for item in service.store.list(TrackAnnotation, asset.project_id)
        if item.asset_id == video_id
    ]


# What a reviewer compares the submitted revision with. Each of these reads saved
# records only: none starts a model, and none changes a revision or a draft.
Revision = Annotated[int, Query(ge=0, le=2**31)]


@router.get("/videos/{video_id}/changes")
def changes(
    video_id: str,
    service: Service,
    base_revision: Revision,
    unit_id: Annotated[str | None, Query(max_length=64)] = None,
    unit_revision: Annotated[int | None, Query(ge=1, le=2**31)] = None,
) -> review.VideoChanges:
    """What the revision under review changed, in the whole video or in one frame range."""
    if (unit_id is None) != (unit_revision is None):
        raise DomainError("Name a frame range together with its revision.")
    return review.changes(
        service.store,
        service.artifacts,
        service.store.get(VideoAsset, video_id),
        base_revision,
        unit_id,
        unit_revision,
    )


@router.get("/videos/{video_id}/revisions/{revision}/tracks")
def revision_tracks(
    video_id: str, revision: Annotated[int, fastapi.Path(ge=1, le=2**31)], service: Service
) -> review.RevisionTracks:
    return review.revision_tracks(
        service.store, service.artifacts, service.store.get(VideoAsset, video_id), revision
    )


@router.get("/videos/{video_id}/coverage")
def coverage(video_id: str, service: Service) -> review.VideoCoverage:
    return review.coverage(
        service.store, service.artifacts, service.store.get(VideoAsset, video_id)
    )


@router.get("/videos/{video_id}/model-proposals")
def model_proposals(
    video_id: str, service: Service, base_revision: Revision
) -> review.ModelProposals:
    """The stored model results the revision under review was drawn from."""
    return review.model_proposals(
        service.store, service.artifacts, service.store.get(VideoAsset, video_id), base_revision
    )


@router.get("/videos/{video_id}/model-proposals/{proposal_id}")
def model_proposal(video_id: str, proposal_id: str, service: Service) -> review.ProposalShapes:
    return review.proposal_shapes(
        service.store, service.store.get(VideoAsset, video_id), proposal_id
    )


@router.post("/videos/{video_id}/review", status_code=201)
def submit_tracks(
    video_id: str, body: TrackSubmission, service: Service, user: Principal
) -> TrackAnnotation:
    return service.videos.submit(video_id, body, user)


@router.post("/videos/{video_id}/decision")
def decide(video_id: str, body: VideoDecision, service: Service, user: Principal) -> ReviewDecision:
    return service.videos.decide(
        video_id,
        body.base_revision,
        # Keep whether the page named the decision it saw, even when that is "none".
        ViewerDecision.model_validate(
            body.model_dump(exclude={"base_revision"}, exclude_unset=True)
        ),
        user,
    )


@router.post("/videos/{video_id}/editor", status_code=202)
def editor(video_id: str, body: VideoEditorRequest, service: Service, user: Principal) -> Job:
    asset = service.store.get(VideoAsset, video_id)
    service.auth.require(user, asset.project_id, "review" if body.mode == "review" else "annotate")
    return service.video_editors.start(video_id, body)


@router.get("/videos/{video_id}/editors")
def editors(video_id: str, service: Service) -> list[VideoEditor]:
    asset = service.store.get(VideoAsset, video_id)
    return [
        item
        for item in service.store.list(VideoEditor, asset.project_id)
        if item.asset_id == video_id and item.ready
    ]


class EditorSubmission(Contract):
    editor_id: str = Field(min_length=1)
    # Proposals the editor page applied and then took back in this session.
    undone_proposal_ids: list[Annotated[str, Field(max_length=64)]] = Field(
        default_factory=list, max_length=1000
    )


@router.post("/videos/{video_id}/cvat-submit", status_code=201)
def submit_editor(
    video_id: str, body: EditorSubmission, service: Service, user: Principal
) -> TrackAnnotation:
    editor = service.store.get(VideoEditor, body.editor_id)
    service.auth.require(
        user, editor.project_id, "review" if editor.mode == "review" else "annotate"
    )
    return service.video_editors.submit(
        video_id, body.editor_id, user, undone=body.undone_proposal_ids
    )


@router.post("/videos/{video_id}/editors/{editor_id}/target")
def video_target(
    video_id: str, editor_id: str, body: VideoTargetRequest, service: Service, user: Principal
) -> dict[str, int | bool]:
    video = service.store.get(VideoAsset, video_id)
    editor = service.store.get(VideoEditor, editor_id)
    if editor.asset_id != video.id or editor.project_id != video.project_id or not editor.ready:
        raise DomainError("Choose a ready CVAT editor for this video.")
    service.auth.require(
        user, video.project_id, "review" if editor.mode == "review" else "annotate"
    )
    if (
        video.revision != body.base_revision
        or editor.base_revision != video.revision
        or editor.submitted_annotation_id
    ):
        raise Conflict("The video revision changed. Reopen it; your draft is preserved.")
    model = service.models.get(video.project_id, body.model_id)
    if not (
        service.video_tracking.supports(model)
        or (model.interaction and model.interaction.video_scopes)
    ):
        raise DomainError("Choose a compatible video annotation model.")
    _, labels = resolve_labels(
        service.store, video.project_id, [body.target], model.id, set_defaults=False
    )
    refresh = labels[0] not in editor.label_map
    if refresh:
        service.video_editors.ensure_labels(editor.id)
    return {"label_id": labels[0], "refresh": refresh}


@router.post("/videos/{video_id}/track", status_code=202)
def track_video(
    video_id: str, body: VideoTrackingRequest, service: Service, user: Principal
) -> Job:
    asset = service.store.get(VideoAsset, video_id)
    editor = service.store.get(VideoEditor, body.editor_id)
    service.auth.require(
        user, asset.project_id, "review" if editor.mode == "review" else "annotate"
    )
    service.video_editors.require_healthy()
    return service.video_tracking.start(video_id, body)


@router.post("/videos/{video_id}/find-and-track", status_code=202)
def find_and_track_video(
    video_id: str, body: VideoFindTrackingRequest, service: Service, user: Principal
) -> Job:
    asset = service.store.get(VideoAsset, video_id)
    editor = service.store.get(VideoEditor, body.editor_id)
    service.auth.require(
        user, asset.project_id, "review" if editor.mode == "review" else "annotate"
    )
    service.video_editors.require_healthy()
    return service.video_tracking.find(video_id, body)


@router.post("/videos/{video_id}/interactive", status_code=202)
def interactive_video(
    video_id: str, body: VideoInteractiveRequest, service: Service, user: Principal
) -> Job:
    asset = service.store.get(VideoAsset, video_id)
    editor = service.store.get(VideoEditor, body.editor_id)
    service.auth.require(
        user, asset.project_id, "review" if editor.mode == "review" else "annotate"
    )
    service.video_editors.require_healthy()
    return service.video_tracking.interactive(video_id, body)


@router.get("/videos/{video_id}/tracking-proposals/{proposal_id}")
def tracking_proposal(video_id: str, proposal_id: str, service: Service) -> VideoTrackingProposal:
    proposal = service.store.get(VideoTrackingProposal, proposal_id)
    if proposal.asset_id != video_id:
        raise DomainError("This proposal belongs to another video.", status=404)
    service.video_tracking.validate(video_id, proposal.request)
    return proposal


@router.get("/videos/{video_id}/tracking-proposals/{proposal_id}/masks")
def proposal_masks(video_id: str, proposal_id: str, service: Service) -> FileResponse:
    proposal = service.store.get(VideoTrackingProposal, proposal_id)
    if proposal.asset_id != video_id or not proposal.masks_key:
        raise DomainError("No source masks are available for this proposal.", status=404)
    return FileResponse(
        service.artifacts.path(proposal.masks_key),
        media_type="application/zip",
        filename="source-frame-masks.zip",
    )
