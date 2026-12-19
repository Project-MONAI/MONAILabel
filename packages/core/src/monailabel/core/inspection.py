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

"""Human inspection, source-grid corrections and independent readings."""

from typing import Annotated, Literal

from pydantic import Field

from monailabel.core.models import Contract, Record

LabelID = Annotated[int, Field(strict=True, ge=1, le=255)]
Position = list[Annotated[int, Field(strict=True, ge=0)]]
Labels = Annotated[list[LabelID], Field(max_length=31)]


class Inspection(Contract):
    base_revision: int = Field(ge=0)
    present: Labels = []
    absent: Labels = []
    uncertain: Labels = []
    proposal_id: str | None = None
    pair_id: str | None = None
    accept: bool = False
    decision_id: str | None = None
    comment: str = Field(default="", max_length=4000)
    active_seconds: int = Field(default=0, ge=0, le=604800)
    edits: int = Field(default=0, ge=0, le=1_000_000)


class MaskOperation(Contract):
    base_revision: int = Field(ge=0)
    operation: Literal[
        "check", "fill", "largest", "remove", "expand", "shrink", "smooth", "interpolate", "clear"
    ]
    label_id: LabelID
    axis: int = Field(default=2, ge=0, le=2)
    first: int = Field(default=0, ge=0)
    last: int = Field(default=0, ge=0)
    position: Position | None = Field(default=None, max_length=3)


class Finding(Contract):
    index: int
    text: str
    position: Position | None = None


class PinRequest(Contract):
    base_revision: int = Field(ge=0)
    position: Position = Field(min_length=2, max_length=3)
    label_id: LabelID | None = None
    message: str = Field(min_length=1, max_length=1000)
    help_requested: bool = False


class ReviewPin(Record, PinRequest):
    project_id: str
    asset_id: str
    author_id: str
    resolved_by: str | None = None


class PairRequest(Contract):
    asset_id: str
    base_revision: int = Field(ge=0)
    members: list[str] = Field(min_length=2, max_length=2)


class ReadingPair(Record):
    project_id: str
    asset_id: str
    base_revision: int
    readers: list[str]
    labels: Labels
    cancelled: bool = False
    annotation_id: str | None = None


class PairStatus(Contract):
    id: str
    asset_id: str
    submitted: int
    mine: bool
    can_reconcile: bool
    labels: Labels


class IndependentReading(Record):
    project_id: str
    asset_id: str
    pair_id: str
    reader_id: str
    mask_key: str


class Correction(Record):
    project_id: str
    asset_id: str
    annotation_id: str
    model_id: str | None = None
    proposal_id: str | None = None
    active_seconds: int
    edits: int
    # Changed foreground / union, measured only for inspected model targets.
    changes: dict[int, tuple[int, int]] = {}


class Refinement(Contract):
    base_revision: int = Field(ge=0)
    model_id: str
    label_id: LabelID
    session_id: str = Field(pattern="^[0-9a-f]{32}$")
    box_axis: int | None = Field(default=None, ge=0, le=2)
    box: list[Position] | None = Field(default=None, min_length=2, max_length=2)
    points: list[Position] = Field(default_factory=list, max_length=64)
    negatives: list[Position] = Field(default_factory=list, max_length=64)
