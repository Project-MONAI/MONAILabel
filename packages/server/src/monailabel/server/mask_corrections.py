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

"""Flagged slices of a generated mask, drawn again by a local model.

A vision model that flags a slice also draws the label as it should be. Its drawing is
not used as a mask: the box around it prompts a local model, and the same vision model
looks at what the local model drew. Only a slice that passes that second look changes.
The changed mask is a new generated mask for a person, offered in place of the one it was
made from. Nothing accepted, submitted or reviewed is touched.
"""

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from monailabel.core.errors import Cancelled, Conflict, DomainError
from monailabel.core.geometry import restore_plane
from monailabel.core.inspection import MaskOperation
from monailabel.core.label_work import LocalModel, Outline, SliceAdvice
from monailabel.core.models import (
    AnnotateRequest,
    Asset,
    ModelRecord,
    PlaneOrientation,
    Proposal,
    SliceScope,
    SpatialPrompt,
)
from monailabel.core.ports import Mask, MaskSlice
from monailabel.providers.mask_review import display_range
from monailabel.providers.spatial import MODELS, capabilities
from monailabel.server import spatial_annotation
from monailabel.server.mask_operations import inspect
from monailabel.server.models import Models
from monailabel.server.slice_views import Case, ends
from monailabel.server.storage import Session

logger = logging.getLogger(__name__)

# The shape flags kept for one label of a corrected mask, as mask generation keeps them.
FLAGS_KEPT = 5
UNSUITED = "{model} corrects volumes only. Select volumes, or correct with another model."
UNKNOWN = "Choose a local model of this project that takes a box on a slice."
# Why a flagged slice stays as it was. These are this application's words.
NO_OUTLINE = "The vision model drew no corrected outline."
CONTRADICTION = "The vision model called the label absent and drew it."
SMALL = "The corrected outline was too small to prompt from."
NOTHING = "The local model drew nothing in the box."
OVERLAP = "The correction overlapped another label."
FAILED = "The local model failed. See the server log."
FLAGGED_AGAIN = "The second check flagged the correction."
STILL_SEEN = "The second check saw the label on the slice it was taken off."
NOT_JUDGED = "The second check gave no judgement."
NOT_ANSWERED = "The second check was not answered."
ENDS = "It is one of the label's first or last slices once the absent ones are left out."
STOPPED = "The check stopped before this case was finished."
CHANGED = "The mask or its case changed while it was corrected."


def able(models: list[ModelRecord]) -> list[ModelRecord]:
    """The project's local models that draw one label from a box on one slice."""
    return [
        model
        for model in models
        if not model.archived
        and (spec := capabilities(model)) is not None
        and spec.inputs.get("box") == "slice"
        and "current_slice" in spec.output_scopes
    ]


def suits(model: ModelRecord, asset: Asset) -> bool:
    spec = capabilities(model)
    return spec is not None and (asset.kind == "volume3d" or not spec.volume_only)


def offered(models: list[ModelRecord], assets: list[Asset]) -> list[LocalModel]:
    """The local models that could correct every one of these cases."""
    return [
        LocalModel(model_id=model.id, name=model.name)
        for model in able(models)
        if all(suits(model, asset) for asset in assets)
    ]


def needed(assets: list[Asset]) -> str:
    """What a project lacks when no local model can correct these cases."""
    volumes = all(asset.kind == "volume3d" for asset in assets)
    names = [spec.name for spec in MODELS.values() if volumes or not spec.interaction.volume_only]
    return (
        "Correcting flagged slices needs a local model that takes a box on a slice: "
        + " or ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)
        + ". None is set up in this project for the selected cases."
    )


def chosen(models: list[ModelRecord], identifier: str, assets: list[Asset]) -> ModelRecord:
    model = next((m for m in able(models) if m.id == identifier), None)
    if model is None:
        raise DomainError(UNKNOWN)
    if not all(suits(model, asset) for asset in assets):
        raise DomainError(UNSUITED.format(model=model.name))
    return model


def absent(advice: SliceAdvice) -> bool:
    """Whether the reviewer says that the label is not on this picture at all."""
    return advice.visible is False or "absent_here" in advice.issues


def ends_without(sizes: NDArray[np.int64], gone: Iterable[int]) -> list[int]:
    """The first and last slices of one label once the slices in `gone` are left out.

    `sizes` is the label's area on every slice of the generated mask and `gone` the slices
    that the reviewer called absent. A mask that runs past its label has its own ends where
    the label is not, and the label's true first and last slices lie further in. Those are
    the slices a correction is weakest on, so they stay for a person as well.
    """
    remaining = sizes.copy()
    remaining[list(gone)] = 0
    return ends(remaining)


def prompt_box(
    view: MaskSlice, outlines: list[Outline], orientation: PlaneOrientation
) -> tuple[int, int, int, int] | None:
    """The box around a corrected outline as inclusive source rows and columns.

    An outline is in pixels of the picture as it was shown. None when the outline does
    not cover two pixels each way: a prompt needs a box with a width and a height.
    """
    height, width = view.mask.shape
    across = [x for outline in outlines for x, _ in outline.points]
    down = [y for outline in outlines for _, y in outline.points]
    if not across:
        return None
    left, right = max(math.floor(min(across)), 0), min(math.ceil(max(across)), width) - 1
    top, bottom = max(math.floor(min(down)), 0), min(math.ceil(max(down)), height) - 1
    if right <= left or bottom <= top:
        return None
    shown = np.zeros((height, width), dtype=bool)
    shown[top : bottom + 1, left : right + 1] = True
    source = restore_plane(shown, orientation)
    rows, columns = np.flatnonzero(source.any(axis=1)), np.flatnonzero(source.any(axis=0))
    return int(rows[0]), int(columns[0]), int(rows[-1]), int(columns[-1])


def shape_flags(mask: Mask, asset: Asset, label_ids: list[int]) -> list[JsonValue]:
    """The shape flags of a corrected mask, in the form mask generation keeps them."""
    flags: list[JsonValue] = []
    for label_id in label_ids:
        report = inspect(
            mask,
            MaskOperation(
                base_revision=asset.revision,
                operation="check",
                label_id=label_id,
                last=asset.spatial_shape[2] - 1 if mask.ndim == 3 else 0,
            ),
        )
        if report:
            flags.append(
                {
                    "label_id": label_id,
                    "findings": [f.model_dump(mode="json") for f in report[:FLAGS_KEPT]],
                    "count": len(report),
                }
            )
    return flags


@dataclass
class Drawing:
    """What a correction would put on one slice, or why there is nothing to put there."""

    # The label on that slice in source layout. All False where the label is taken off.
    label: NDArray[np.bool_] | None = None
    reason: str = ""
    box: tuple[int, int, int, int] | None = None


@dataclass
class Correcting:
    """One case while its flagged slices are corrected. Nothing is stored from here."""

    models: Models
    model: ModelRecord
    asset: Asset
    image: NDArray[Any]
    case: Case
    # The corrected mask: a copy of the generated mask that takes each slice that passed.
    mask: Mask = field(init=False)
    changed: int = 0

    def __post_init__(self) -> None:
        self.mask = np.array(self.case.mask, dtype=np.uint8, copy=True)

    def _plane(self, index: int | None) -> Mask:
        return self.mask[:, :, index] if index is not None else self.mask

    def draw(
        self, label_id: int, index: int | None, view: MaskSlice, advice: SliceAdvice
    ) -> Drawing:
        """What the flagged slice would become. The mask is as it was when this returns."""
        if absent(advice):
            if advice.corrected_outline:
                return Drawing(reason=CONTRADICTION)
            return Drawing(np.zeros(self._plane(index).shape, dtype=bool))
        if not advice.corrected_outline:
            return Drawing(reason=NO_OUTLINE)
        box = prompt_box(view, advice.corrected_outline, self.case.orientation)
        if box is None:
            return Drawing(reason=SMALL)
        top, left, bottom, right = box
        at = [] if index is None else [index]
        request = AnnotateRequest(
            model_id=self.model.id,
            label_ids=[label_id],
            # The local model sees the slice at the contrast the vision model saw it at.
            slice=(
                None
                if index is None
                else SliceScope(axis=2, index=index, window=list(display_range(view)))
            ),
            spatial_prompt=SpatialPrompt(box=[[top, left, *at], [bottom, right, *at]]),
        )
        plane = self._plane(index)
        before = plane.copy()
        try:
            model = self.models.for_labels(self.model, [label_id])
            spatial = spatial_annotation.validate(self.asset, request, model, [label_id])
            spatial_annotation.predict(
                self.models.spatial_provider(model),
                self.image,
                self.mask,
                model,
                request,
                spatial,
                label_id,
                lambda _: None,
            )
            label = plane == label_id
        except Cancelled:
            raise
        except Conflict:
            return Drawing(reason=OVERLAP, box=box)
        except DomainError as exc:
            return Drawing(reason=str(exc)[:200], box=box)
        except Exception:
            logger.exception("A local model failed to correct a slice of %s", self.asset.id)
            return Drawing(reason=FAILED, box=box)
        finally:
            # Nothing changes before the second look passes.
            plane[...] = before
        if not label.any():
            return Drawing(reason=NOTHING, box=box)
        return Drawing(label, box=box)

    def shown(
        self, label_id: int, index: int | None, view: MaskSlice, label: NDArray[np.bool_]
    ) -> MaskSlice:
        """The picture for the second look: `view` with `label` drawn in the label's place."""
        # A label that changed would otherwise change the contrast of the plain slice too,
        # and the second answer has to be about the annotation alone.
        return self.case.view(label_id, index, label, display_range(view) if view.volume else None)

    def keep(self, label_id: int, index: int | None, label: NDArray[np.bool_]) -> None:
        """Put a drawing that passed its second look into the corrected mask."""
        plane = self._plane(index)
        plane[plane == label_id] = 0
        plane[label] = label_id
        self.changed += 1


def successor(old: Proposal, mask_key: str, model: ModelRecord) -> Proposal:
    """The corrected mask as a new generated mask that stands where `old` stood."""
    return Proposal(
        project_id=old.project_id,
        asset_id=old.asset_id,
        base_revision=old.base_revision,
        # Both produced these pixels, so a correction is measured against neither alone.
        model_ids=[*old.model_ids, *([] if model.id in old.model_ids else [model.id])],
        label_ids=old.label_ids,
        mask_key=mask_key,
        prompt=old.prompt,
        corrected_from=old.id,
        # What left the server to make the checked mask left it for this one as well.
        first=old.first,
    )


def replace(session: Session, old: Proposal, new: Proposal, user_id: str) -> None:
    """Offer `new` in place of `old`. The person's unedited copy of `old` goes with it."""
    from monailabel.server.drafts import MaskDraft

    session.insert(new)
    session.update(old.model_copy(update={"status": "rejected"}))
    for draft in session.list(MaskDraft, old.project_id):
        # Only an unedited copy can be here: saved edits refuse the check before it starts
        # and again before a corrected mask is kept.
        if draft.proposal_id == old.id and draft.user_id == user_id and draft.mode == "annotation":
            session.connection.execute(
                "DELETE FROM records WHERE kind='MaskDraft' AND id=?", (draft.id,)
            )
