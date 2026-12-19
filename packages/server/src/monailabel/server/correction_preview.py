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

"""Review a bounded change on the source grid, leaving persistence to the private draft API."""

import base64
import io

import numpy as np
from fastapi import APIRouter, Depends
from fastapi.responses import Response
from PIL import Image
from pydantic import Field
from scipy import ndimage  # type: ignore[import-untyped]

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import Annotation, Asset, Contract, Project, Proposal
from monailabel.server.access import Principal, Service, authorize
from monailabel.server.drafts import Mode, draft_bytes, owned

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


class CorrectionPreview(Contract):
    mode: Mode
    label_id: int = Field(gt=0, le=255)
    index: int = Field(ge=0)
    radius: int = Field(ge=1, le=4)
    selected: list[int] | None = Field(default=None, min_length=1, max_length=8)


class Plane(Contract):
    index: int
    added: int
    removed: int
    preview: str


def overlay(source: np.ndarray, target: np.ndarray, add: np.ndarray, erase: np.ndarray) -> str:
    # A cropped source-plane view keeps small corrections visible even on a large scan.
    x, y = np.where(add | erase)
    crop = np.s_[max(0, x.min() - 32) : x.max() + 33, max(0, y.min() - 32) : y.max() + 33]
    image = np.nan_to_num(source[crop].astype(float))
    lo, hi = np.percentile(image, [2, 98])
    gray = np.clip((image - lo) * 200 / max(1, hi - lo), 0, 200).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    rgb[target[crop], 2] = 255
    rgb[add[crop]] = [47, 235, 146]
    rgb[erase[crop]] = [255, 78, 72]
    result = Image.fromarray(rgb.transpose(1, 0, 2))
    result.thumbnail((240, 240))
    content = io.BytesIO()
    result.save(content, format="PNG")
    return base64.b64encode(content.getvalue()).decode("ascii")


@router.post("/assets/{asset_id}/drafts/{version}/correction-preview", response_model=None)
def correction_preview(
    asset_id: str, version: str, body: CorrectionPreview, service: Service, user: Principal
) -> list[Plane] | Response:
    asset = service.store.get(Asset, asset_id)
    if asset.kind != "volume3d" or body.index >= asset.spatial_shape[2]:
        raise DomainError("Choose a source K slice within the volume.")
    content = draft_bytes(asset, version, body.mode, service, user)
    with service.store.transaction() as session:
        draft = owned(session, asset, user, body.mode, version)
        if (
            draft.base_revision != asset.revision
            or session.get(Asset, asset.id).revision != asset.revision
        ):
            raise Conflict("The case has changed. Reopen the draft.")
        if body.label_id not in {
            label.id for label in session.get(Project, asset.project_id).labels
        }:
            raise DomainError("Choose a project structure.")
        if draft.proposal_id:
            proposal = session.get(Proposal, draft.proposal_id)
            if (
                proposal.status != "pending"
                or proposal.asset_id != asset.id
                or proposal.base_revision != asset.revision
            ):
                raise Conflict("The proposal is no longer current.")
            key = proposal.mask_key
        elif asset.annotation_id:
            key = session.get(Annotation, asset.annotation_id).mask_key
        else:
            raise DomainError(
                "Start with a proposal or an existing annotation before propagating edits."
            )
    baseline = service.artifacts.array(key)
    original = np.frombuffer(content, dtype=np.uint8).reshape(asset.spatial_shape)
    center = body.index
    before = baseline[:, :, center] == body.label_id
    after = original[:, :, center] == body.label_id
    if np.array_equal(before, after):
        raise DomainError("Choose a slice where you changed this structure in the viewer.")
    image = service.artifacts.array(asset.image_key) if not body.selected else None
    output = original.copy() if body.selected else original
    planes = []
    changed = set()
    for index in range(
        max(0, center - body.radius), min(asset.spatial_shape[2], center + body.radius + 1)
    ):
        plane = output[:, :, index]
        if index == center or not np.array_equal(plane, baseline[:, :, index]):
            continue
        target = plane == body.label_id
        if not target.any():
            continue
        add = (after & ~before) & (plane == 0) & ndimage.binary_dilation(target, iterations=3)
        erase = (before & ~after) & target & ~ndimage.binary_erosion(target, iterations=3)
        if not (add.any() or erase.any()) or not (target & ~erase).any():
            continue
        changed.add(index)
        if image is not None:
            gray = image[:, :, index]
            planes.append(
                Plane(
                    index=index,
                    added=int(add.sum()),
                    removed=int(erase.sum()),
                    preview=overlay(gray if gray.ndim == 2 else gray[..., 0], target, add, erase),
                )
            )
        elif body.selected and index in body.selected:
            plane[add] = body.label_id
            plane[erase] = 0
    if body.selected:
        if not set(body.selected) <= changed:
            raise Conflict(
                "Only unchanged neighboring slices with candidate changes can be selected."
            )
        return Response(output.tobytes(), media_type="application/octet-stream")
    return planes
