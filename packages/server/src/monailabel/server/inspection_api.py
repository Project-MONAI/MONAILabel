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

"""Viewer mask checks, inspection submissions and correction measurements."""

from threading import BoundedSemaphore
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool

from monailabel.core.errors import DomainError
from monailabel.core.evaluation import ModelSplit
from monailabel.core.inspection import (
    Correction,
    Finding,
    Inspection,
    MaskOperation,
    Refinement,
)
from monailabel.core.models import (
    Annotation,
    DecisionRequest,
    Job,
    Project,
    ReviewDecision,
    ReviewRequest,
    Split,
)
from monailabel.server import mask_operations
from monailabel.server.access import Principal, Service, authorize
from monailabel.server.cell_type_uploads import read_classified_grid
from monailabel.server.evaluation_sets import components, reserved
from monailabel.server.learning_data.cases import cases
from monailabel.server.uploads import read_grid

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])
_slot = BoundedSemaphore(1)


def parse[T: BaseModel](model: type[T], text: str) -> T:
    try:
        return model.model_validate_json(text)
    except ValidationError:
        raise DomainError("Check the mask settings and the selected label.") from None


@router.post("/assets/{asset_id}/mask-operation", response_model=None)
async def mask_operation(
    asset_id: str,
    request: Request,
    user: Principal,
    service: Service,
    x_edit: str = Header(),
) -> Response | list[Finding]:
    edit = parse(MaskOperation, x_edit)
    asset, data = await read_grid(request, service, user, asset_id, edit.base_revision, "edit")

    def apply() -> Response | list[Finding]:
        if edit.label_id not in {
            label.id for label in service.store.get(Project, asset.project_id).labels
        }:
            raise DomainError("Choose a label of the project.")
        if not _slot.acquire(timeout=1):
            raise DomainError("A mask operation is already running. Try again shortly.", status=429)
        try:
            mask = np.frombuffer(data, dtype=np.uint8).reshape(asset.spatial_shape)
            if edit.operation == "check":
                return mask_operations.inspect(mask, edit)
            result = mask_operations.transform(mask, edit, asset.affine)
            return Response(result.tobytes(), media_type="application/octet-stream")
        finally:
            _slot.release()

    return await run_in_threadpool(apply)


@router.post("/assets/{asset_id}/inspections", status_code=201)
async def submit(
    asset_id: str,
    request: Request,
    user: Principal,
    service: Service,
    x_edit: str = Header(),
    label_map: bool = False,
    draft_id: str | None = None,
) -> Annotation:
    meta = parse(Inspection, x_edit)
    action = "review" if meta.accept or meta.pair_id else "annotate"
    asset, data, cell_types = await read_classified_grid(
        request,
        service,
        user,
        asset_id,
        meta.base_revision,
        action,
        label_map=label_map,
        draft_id=draft_id,
    )
    if len(meta.present) + len(meta.absent) > 31:
        raise DomainError("Choose one status for each label of the project.")
    body = ReviewRequest(
        base_revision=meta.base_revision,
        proposal_id=meta.proposal_id,
        covered_labels=[0, *meta.present, *meta.absent],
        reviewer=user.id,
        cell_types=cell_types,
    )
    decision = DecisionRequest(verdict="accepted", comment=meta.comment) if meta.accept else None
    return await run_in_threadpool(
        service.annotations.review,
        asset_id,
        body,
        np.frombuffer(data, dtype=np.uint8).reshape(asset.spatial_shape),
        decision,
        meta,
    )


@router.post("/assets/{asset_id}/refine", status_code=202)
async def refine(
    asset_id: str,
    request: Request,
    user: Principal,
    service: Service,
    x_edit: str = Header(),
) -> Job:
    metadata = parse(Refinement, x_edit)
    asset, data = await read_grid(
        request, service, user, asset_id, metadata.base_revision, "annotate", 2
    )
    return await run_in_threadpool(service.refinement.start, asset, metadata, data, user.id)


@router.get("/projects/{project_id}/corrections")
def corrections(project_id: str, service: Service) -> dict[str, Any]:
    """Aggregate only current accepted references outside every reserved group."""
    with service.store.transaction() as session:
        groups, keys = reserved(session, project_id)
        for record in session.list(ModelSplit, project_id):
            groups.update(record.validation_groups)
            keys.update(record.validation_image_keys)
        cohorts = components(cases(session, project_id))
        eligible = {
            a.id: a
            for items in cohorts.values()
            if not any(
                v.split == Split.VALIDATION or v.group_id in groups or v.image_key in keys
                for v in items
            )
            for a in items
        }
        decisions = {d.annotation_id: d.verdict for d in session.list(ReviewDecision, project_id)}
        rows = session.list(Correction, project_id)
    by_model: dict[tuple[str, int], dict[str, Any]] = {}
    priorities = []
    total = seconds = edits = 0
    for sample in rows:
        source = eligible.get(sample.asset_id)
        if (
            not source
            or source.annotation_id != sample.annotation_id
            or decisions.get(sample.annotation_id) != "accepted"
        ):
            continue
        total += 1
        seconds += sample.active_seconds
        edits += sample.edits
        if not sample.model_id:
            continue
        for label, (changed, union) in sample.changes.items():
            if not union:
                continue
            row = by_model.setdefault(
                (sample.model_id, label),
                {
                    "model_id": sample.model_id,
                    "label_id": label,
                    "cases": 0,
                    "changed": 0,
                    "union": 0,
                    "active_seconds": 0,
                    "edits": 0,
                },
            )
            row["cases"] += 1
            row["changed"] += changed
            row["union"] += union
            row["active_seconds"] += sample.active_seconds
            row["edits"] += sample.edits
            if changed:
                priorities.append(
                    {
                        "asset_id": sample.asset_id,
                        "label_id": label,
                        "model_id": sample.model_id,
                        "fraction": changed / union,
                    }
                )
    return {
        "cases": total,
        "active_seconds": seconds,
        "edits": edits,
        "models": list(by_model.values()),
        "priorities": sorted(priorities, key=lambda v: -float(v["fraction"])),
    }
