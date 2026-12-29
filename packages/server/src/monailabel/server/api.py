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

"""Versioned HTTP transport. Business rules live in application services."""

import asyncio
import gzip
import re
import time
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import Field, JsonValue, ValidationError
from starlette.concurrency import run_in_threadpool

from monailabel.core import __version__
from monailabel.core.dataset_templates import DatasetTemplate, DatasetTemplateImport
from monailabel.core.errors import DomainError
from monailabel.core.models import (
    TERMINAL_STATUSES,
    AnnotateRequest,
    Annotation,
    Asset,
    AssistantReply,
    AssistantRequest,
    BatchReviewRequest,
    ClassificationProposal,
    CompleteReview,
    Contract,
    DeleteAssetsRequest,
    DeleteProjectRequest,
    DeletionResult,
    ImageImport,
    ImageMetadata,
    Job,
    JobLogPage,
    Project,
    ProjectCreate,
    ProjectUpdate,
    Proposal,
    RegionProposal,
    RestoreRequest,
    ReviewDecision,
    ReviewRequest,
    Role,
    Split,
    ViewerInferenceRequest,
)
from monailabel.server.access import Idempotency, Principal, Service, authorize, request_token
from monailabel.server.assistant_tools.base import ToolContext
from monailabel.server.assistant_tools.interaction import update as update_viewer
from monailabel.server.cell_type_uploads import read_classified_grid
from monailabel.server.data import decode_image, nifti_bytes
from monailabel.server.dataset_exports import ExportRequest
from monailabel.server.dataset_release import Release
from monailabel.server.review_units.decisions import ViewerDecision
from monailabel.server.slides.upload import receive as receive_slide
from monailabel.server.slides.upload import streamed
from monailabel.server.uploads import read_upload

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


@router.get("/classification-proposals/{classification_id}")
def classification_proposal(classification_id: str, service: Service) -> ClassificationProposal:
    return service.store.get(ClassificationProposal, classification_id)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__, "mode": "local"}


@router.post("/projects", status_code=201)
def create_project(body: ProjectCreate, service: Service, user: Principal) -> Project:
    service.auth.require_project_creation(user)
    project = service.datasets.create(body)
    service.auth.add_member(project.id, user.id, [Role.MANAGER])
    service.presets.ensure(project.id)
    return service.store.get(Project, project.id)


@router.get("/projects")
def projects(service: Service, user: Principal) -> list[Project]:
    return [p for p in service.store.list(Project) if service.auth.roles(user, p.id)]


@router.get("/projects/{project_id}")
def project(project_id: str, service: Service) -> Project:
    return service.store.get(Project, project_id)


@router.get("/projects/{project_id}/changes")
def project_changes(project_id: str, service: Service) -> dict[str, int]:
    service.store.get(Project, project_id)
    return {"version": service.store.change_version(project_id)}


@router.patch("/projects/{project_id}")
def update_project(project_id: str, body: ProjectUpdate, service: Service) -> Project:
    return service.datasets.update(project_id, body)


class ReviewPolicy(Contract):
    different_reviewer_required: bool
    base_version: int = Field(ge=0)


@router.put("/projects/{project_id}/review-policy")
def review_policy(project_id: str, body: ReviewPolicy, service: Service) -> Project:
    return service.reviews.set_policy(
        project_id, body.different_reviewer_required, body.base_version
    )


@router.delete("/projects/{project_id}")
def delete_project(project_id: str, body: DeleteProjectRequest, service: Service) -> DeletionResult:
    return service.deletion.project(project_id, body.confirmation_name)


@router.delete("/projects/{project_id}/assets")
def delete_assets(project_id: str, body: DeleteAssetsRequest, service: Service) -> DeletionResult:
    return service.deletion.assets(project_id, body.asset_ids)


@router.delete("/assets/{asset_id}")
def delete_asset(asset_id: str, service: Service) -> DeletionResult:
    asset = service.store.get(Asset, asset_id)
    return service.deletion.assets(asset.project_id, [asset_id])


@router.post("/projects/{project_id}/assets", status_code=201)
def import_image(project_id: str, body: ImageImport, service: Service) -> Asset:
    return service.datasets.import_image(project_id, body)


@router.post("/projects/{project_id}/assets/upload", status_code=201)
async def upload_image(
    project_id: str,
    request: Request,
    metadata: Annotated[ImageMetadata, Query()],
    service: Service,
    user: Principal,
) -> Asset:
    if service.slides.max_bytes and streamed(metadata.name):
        # A whole slide can be many gigabytes: it is received on disk, not in memory.
        return await receive_slide(request, service, user, project_id, metadata)
    content = await read_upload(request)
    return await run_in_threadpool(service.datasets.import_content, project_id, metadata, content)


@router.get("/projects/{project_id}/assets")
def assets(project_id: str, service: Service) -> list[Asset]:
    service.store.get(Project, project_id)
    return service.store.list(Asset, project_id)


@router.get("/assets/{asset_id}")
def asset(asset_id: str, service: Service) -> Asset:
    return service.store.get(Asset, asset_id)


@router.get("/assets/{asset_id}/image")
def image(asset_id: str, service: Service) -> Response:
    asset = service.store.get(Asset, asset_id)
    if asset.kind == "volume3d" and asset.affine:
        if asset.source_key:
            content = service.artifacts.read(asset.source_key)
            if content.startswith(b"\x1f\x8b"):
                content = gzip.decompress(content)
        else:
            content = nifti_bytes(service.artifacts.array(asset.image_key)[..., 0], asset.affine)
        filename = f"{asset.id}.nii"
    elif asset.source_key:
        # The stored name is user input; only a plain extension may reach the header.
        suffix = Path(asset.name).suffix.lower()
        filename = asset.id + (suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix) else "")
        if asset.slide:
            # Sent from disk: a slide must never be held in memory as a whole.
            return FileResponse(
                service.artifacts.path(asset.source_key),
                media_type="application/octet-stream",
                filename=filename,
            )
        content = service.artifacts.read(asset.source_key)
    else:
        raise DomainError("No source image is available.")
    return Response(
        content,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/assets/{asset_id}/assign-train")
def assign_train(asset_id: str, service: Service) -> Asset:
    return service.datasets.assign_split(asset_id, Split.TRAIN)


@router.post("/assets/{asset_id}/assign-validation")
def assign_validation(asset_id: str, service: Service) -> Asset:
    return service.datasets.assign_split(asset_id, Split.VALIDATION)


@router.post("/assets/{asset_id}/annotate", status_code=202)
def annotate(
    asset_id: str, body: AnnotateRequest, service: Service, key: Idempotency = None
) -> Job:
    return service.annotations.annotate(asset_id, body, key)


@router.get("/proposals/{proposal_id}")
def proposal(proposal_id: str, service: Service) -> Proposal:
    return service.store.get(Proposal, proposal_id)


@router.get("/proposals/{proposal_id}/mask")
def proposal_mask(proposal_id: str, service: Service) -> dict[str, JsonValue]:
    proposal = service.store.get(Proposal, proposal_id)
    return {"mask": service.artifacts.array(proposal.mask_key).tolist()}


@router.get("/proposals/{proposal_id}/mask.bin")
def proposal_mask_binary(proposal_id: str, service: Service) -> Response:
    proposal = service.store.get(Proposal, proposal_id)
    return Response(
        service.artifacts.array(proposal.mask_key).tobytes(), media_type="application/octet-stream"
    )


@router.post("/proposals/{proposal_id}/reject")
def reject(proposal_id: str, service: Service) -> Proposal:
    return service.annotations.reject(proposal_id)


@router.post("/assets/{asset_id}/review", status_code=201)
def review(asset_id: str, body: ReviewRequest, service: Service, user: Principal) -> Annotation:
    return service.annotations.review(asset_id, body.model_copy(update={"reviewer": user.id}))


@router.post("/assets/{asset_id}/review-mask", status_code=201)
async def review_binary(
    asset_id: str,
    request: Request,
    service: Service,
    user: Principal,
    base_revision: Annotated[int, Query(ge=0)],
    covered_labels: Annotated[list[int], Query(min_length=1, max_length=32)],
    proposal_id: str | None = None,
    active_seconds: Annotated[int, Query(ge=0, le=604800)] = 0,
    edits: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> Annotation:
    asset, content, cell_types = await read_classified_grid(
        request, service, user, asset_id, base_revision, "annotate"
    )
    mask = np.frombuffer(content, dtype=np.uint8).reshape(asset.spatial_shape)
    body = ReviewRequest(
        base_revision=base_revision,
        proposal_id=proposal_id,
        covered_labels=covered_labels,
        reviewer=user.id,
        cell_types=cell_types,
        active_seconds=active_seconds,
        edits=edits,
    )
    return await run_in_threadpool(service.annotations.review, asset_id, body, mask)


class CompleteViewerReview(CompleteReview):
    # The decision the reviewer last saw for this annotation. Older viewer builds omit it.
    decision_id: str | None = None


@router.post("/assets/{asset_id}/review-complete", status_code=201)
async def complete_review(
    asset_id: str, request: Request, service: Service, user: Principal
) -> Annotation:
    # JSON metadata in a header keeps free-text comments out of request URLs/access logs.
    try:
        metadata = CompleteViewerReview.model_validate_json(
            request.headers.get("X-MONAILABEL-REVIEW", "")
        )
    except ValidationError:
        raise DomainError("Provide valid review revision, coverage and comment metadata.") from None
    asset, content, cell_types = await read_classified_grid(
        request, service, user, asset_id, metadata.base_revision, "review"
    )
    mask = np.frombuffer(content, dtype=np.uint8).reshape(asset.spatial_shape)
    body = ReviewRequest(
        base_revision=metadata.base_revision,
        covered_labels=metadata.covered_labels,
        reviewer=user.id,
        cell_types=cell_types,
        active_seconds=metadata.active_seconds,
        edits=metadata.edits,
    )
    return await run_in_threadpool(
        service.annotations.review,
        asset_id,
        body,
        mask,
        ViewerDecision.model_validate(
            {"verdict": "accepted"}
            | metadata.model_dump(include={"comment", "decision_id"}, exclude_unset=True)
        ),
    )


@router.post("/assets/{asset_id}/restore", status_code=201)
def restore(asset_id: str, body: RestoreRequest, service: Service, user: Principal) -> Annotation:
    return service.annotations.restore(asset_id, body.model_copy(update={"reviewer": user.id}))


@router.get("/assets/{asset_id}/annotations")
def annotations(asset_id: str, service: Service) -> list[Annotation]:
    asset = service.store.get(Asset, asset_id)
    project = service.store.get(Project, asset.project_id)
    return [
        a.for_project(project)
        for a in service.store.list(Annotation, project.id)
        if a.asset_id == asset_id
    ]


@router.post("/assets/{asset_id}/mask-import", status_code=201)
async def import_mask(
    asset_id: str,
    request: Request,
    service: Service,
    user: Principal,
    name: str,
    base_revision: int = Query(ge=0),
) -> Annotation:
    asset = service.store.get(Asset, asset_id)
    project = service.store.get(Project, asset.project_id)
    if asset.kind != "volume3d" or not name.lower().endswith((".nii", ".nii.gz")):
        raise DomainError("Reference mask import requires a NIfTI label map and volume.")
    content = await read_upload(request)
    values, affine = await run_in_threadpool(decode_image, name, content)
    if (
        affine is None
        or asset.affine is None
        or not np.allclose(affine, asset.affine, rtol=1e-5, atol=1e-4)
    ):
        raise DomainError(
            "Mask affine does not match the image; resample explicitly before import."
        )
    if not set(np.unique(values)) <= {label.id for label in project.labels}:
        raise DomainError("Reference mask contains unknown label IDs.")
    return service.annotations.review(
        asset_id,
        ReviewRequest(
            base_revision=base_revision,
            reviewer=user.id,
            covered_labels=[label.id for label in project.labels],
        ),
        imported_mask=values[..., 0].astype(np.uint8),
    )


@router.get("/annotations/{annotation_id}/mask")
def annotation_mask(annotation_id: str, service: Service) -> dict[str, JsonValue]:
    annotation = service.store.get(Annotation, annotation_id)
    return {"mask": service.artifacts.array(annotation.mask_key).tolist()}


@router.get("/annotations/{annotation_id}/mask.bin")
def annotation_mask_binary(annotation_id: str, service: Service) -> Response:
    annotation = service.store.get(Annotation, annotation_id)
    return Response(
        service.artifacts.array(annotation.mask_key).tobytes(),
        media_type="application/octet-stream",
    )


@router.get("/assets/{asset_id}/segmentation.nii")
def export_segmentation(asset_id: str, service: Service) -> Response:
    asset = service.store.get(Asset, asset_id)
    if not asset.affine or not asset.annotation_id:
        raise DomainError("Export requires a reviewed NIfTI asset.")
    annotation = service.store.get(Annotation, asset.annotation_id)
    source = service.artifacts.read(asset.source_key) if asset.source_key else None
    content = nifti_bytes(service.artifacts.array(annotation.mask_key), asset.affine, source)
    return Response(content, media_type="application/octet-stream")


@router.post("/projects/{project_id}/assistant")
def assistant(
    project_id: str, body: AssistantRequest, service: Service, request: Request
) -> AssistantReply:
    return service.assistants.run(project_id, body, request_token(request))


@router.post("/projects/{project_id}/spatial-inference", include_in_schema=False)
@router.post("/projects/{project_id}/viewer-inference")
def viewer_inference(
    project_id: str, body: ViewerInferenceRequest, service: Service, user: Principal
) -> AssistantReply:
    return update_viewer(
        ToolContext(
            service, project_id, user, body.context, "Update the selected target segmentation."
        ),
        body.scope,
    )


@router.get("/projects/{project_id}/jobs")
def jobs(project_id: str, service: Service) -> list[Job]:
    return service.store.list(Job, project_id)


@router.get("/projects/{project_id}/release")
def release_preview(project_id: str, service: Service) -> Release:
    return service.dataset_exports.preview(project_id)


@router.post("/projects/{project_id}/exports", status_code=202)
def export_dataset(
    project_id: str,
    body: ExportRequest,
    service: Service,
    idempotency_key: Annotated[str | None, Header()] = None,
) -> Job:
    return service.dataset_exports.start(project_id, body, idempotency_key)


@router.get("/jobs/{job_id}/export")
def download_export(job_id: str, service: Service) -> FileResponse:
    path, filename = service.dataset_exports.download(job_id)
    return FileResponse(path, filename=filename, media_type="application/zip")


@router.get("/jobs/{job_id}")
def job(job_id: str, service: Service) -> Job:
    return service.store.get(Job, job_id)


@router.get("/jobs/{job_id}/logs")
def job_logs(
    job_id: str,
    service: Service,
    after: int = Query(default=0, ge=0, le=2**63 - 1),
    limit: int = Query(default=1000, ge=1, le=1000),
) -> JobLogPage:
    return service.jobs.logs(job_id, after, limit)


@router.get("/jobs/{job_id}/logs/download")
def download_job_log(job_id: str, service: Service) -> StreamingResponse:
    job = service.store.get(Job, job_id)
    kind = (
        "evaluation"
        if job.kind in {"evaluate", "training_report"}
        else "batch-segmentation"
        if job.kind == "batch_annotate"
        else "training"
    )
    return StreamingResponse(
        service.jobs.download_log(job_id),
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="{kind}-{job.id}.log"'},
    )


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str, service: Service, user: Principal) -> Job:
    service.auth.require_cancel(user, service.store.get(Job, job_id))
    return service.jobs.cancel(job_id)


EVENT_STREAMS = 8


@router.get("/jobs/{job_id}/events")
async def events(
    job_id: str, request: Request, service: Service, user: Principal
) -> StreamingResponse:
    token = request_token(request)
    streams: Counter[str] = request.app.state.event_streams
    if streams[user.id] >= EVENT_STREAMS:
        raise DomainError("Too many open job streams. Close one and retry.", status=429)

    def read(recheck: bool, previous: str) -> tuple[Job, str, bool]:
        item = service.store.get(Job, job_id)
        data = item.model_dump_json()
        if recheck or data != previous:
            service.auth.require(service.auth.authenticate(token), item.project_id)
            recheck = True
        return item, data, recheck

    async def stream() -> AsyncIterator[str]:
        # Wait on the event loop: a quiet stream must not hold a worker thread,
        # or a few idle streams would stall every other request.
        streams[user.id] += 1
        previous = ""
        next_check = idle = 0.0
        try:
            while True:
                now = time.monotonic()
                try:
                    item, data, checked = await run_in_threadpool(read, now >= next_check, previous)
                except DomainError:
                    return
                if checked:
                    next_check = now + 5
                if data != previous:
                    yield f"event: job\ndata: {data}\n\n"
                    previous, idle = data, now
                elif now - idle >= 15:
                    # A comment lets the server notice a client that went away.
                    yield ": keep-alive\n\n"
                    idle = now
                if item.status in TERMINAL_STATUSES:
                    return
                await asyncio.sleep(0.25)
        finally:
            streams[user.id] -= 1
            if streams[user.id] <= 0:
                del streams[user.id]

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.get("/regions/{region_id}")
def region(region_id: str, service: Service) -> RegionProposal:
    return service.store.get(RegionProposal, region_id)


@router.get("/projects/{project_id}/dataset-templates")
def dataset_templates(project_id: str, service: Service) -> list[DatasetTemplate]:
    service.store.get(Project, project_id)
    return service.dataset_templates.catalog()


@router.post("/projects/{project_id}/dataset-imports", status_code=202)
def import_dataset_template(
    project_id: str, body: DatasetTemplateImport, service: Service, user: Principal
) -> Job:
    return service.dataset_templates.start(project_id, body, user.id)


@router.post("/projects/{project_id}/review-decisions")
def review_decisions(
    project_id: str, body: BatchReviewRequest, service: Service, user: Principal
) -> list[ReviewDecision]:
    return service.reviews.decide_batch(project_id, body, user)
