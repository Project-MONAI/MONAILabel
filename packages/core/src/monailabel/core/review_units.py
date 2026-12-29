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

"""Independently submitted regions and frame ranges within an immutable source."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from monailabel.core.models import (
    CellType,
    Contract,
    DecisionRequest,
    ImageRegion,
    Record,
    ReviewDecision,
)


class RegionScope(Contract):
    kind: Literal["region"] = "region"
    region: ImageRegion


class FrameScope(Contract):
    kind: Literal["frames"] = "frames"
    start: int = Field(strict=True, ge=0)
    stop: int = Field(strict=True, gt=0)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.stop <= self.start:
            raise ValueError("A frame range requires start < stop (stop is exclusive).")
        return self


UnitScope = Annotated[RegionScope | FrameScope, Field(discriminator="kind")]


class ReviewUnit(Record):
    project_id: str
    asset_id: str
    name: str
    scope: UnitScope
    label_ids: list[int]
    revision: int = 0
    annotation_id: str | None = None


class UnitAnnotation(Record):
    project_id: str
    asset_id: str
    unit_id: str
    revision: int
    # The whole-image or video revision this was saved with. A whole slide has none:
    # its regions record the slide's count of submissions and an empty identifier.
    source_revision: int
    source_annotation_id: str
    scope: UnitScope
    covered_labels: list[int]
    image_key: str
    mask_key: str
    created_by: str
    # The revision of the same region that a reviewer corrected to make this one.
    corrects: str | None = None
    # The cell types of the source revision that lie in this region of an ordinary image.
    cell_types: list[CellType] | None = None


class UnitDecision(DecisionRequest):
    base_revision: int = Field(ge=1)
    decision_id: str | None = None


class SlideRegionSubmission(Contract):
    """The label map of one region of a whole slide, sent beside it as its own pixels only."""

    region: ImageRegion
    # The revision of this region that was edited; zero when the region is new.
    base_revision: int = Field(strict=True, ge=0, le=2**31)
    covered_labels: list[int] = Field(min_length=1, max_length=32)
    proposal_id: str | None = Field(default=None, max_length=64)


class SlideRegionCorrection(Contract):
    """A reviewer's label map of a submitted region of a whole slide, accepted as corrected."""

    # The revision of the region that was reviewed and edited.
    base_revision: int = Field(strict=True, ge=1, le=2**31)
    covered_labels: list[int] = Field(min_length=1, max_length=32)
    comment: str = Field(default="", max_length=4000)
    # The decision the reviewer last saw for that revision.
    decision_id: str | None = Field(default=None, max_length=64)


class RegionReview(Contract):
    """The revision of a region that was accepted, and the decision recorded on it."""

    annotation: UnitAnnotation
    decision: ReviewDecision
