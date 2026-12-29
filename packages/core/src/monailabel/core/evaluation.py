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

"""Reusable evaluation policies, immutable reference versions, and reservations."""

from typing import Literal

from pydantic import Field

from monailabel.core.models import Contract, Label, Record, Sample, new_id


class ModelSplit(Record):
    project_id: str
    learner_id: str
    validation_percentage: int = 20
    validation_mode: Literal["percentage", "fixed", "none"] = "percentage"
    label_ids: list[int] = Field(default_factory=list)
    version: int = 0
    training_groups: list[str] = Field(default_factory=list)
    validation_groups: list[str] = Field(default_factory=list)
    training_image_keys: list[str] = Field(default_factory=list)
    validation_image_keys: list[str] = Field(default_factory=list)


class EvaluationReadiness(Contract):
    source: Literal["model", "project", "set"] | None = None
    label_ids: list[int] = Field(default_factory=list)
    sample_count: int = 0
    # The compared models that run outside this server: they are sent the held-out images.
    remote_models: list[str] = Field(default_factory=list)
    blocker: str | None = None
    missing_references: bool = False


class EvaluationSetCreate(Contract):
    name: str = Field(min_length=1, max_length=120)
    percentage: int = Field(default=20, ge=1, le=100)
    auto_update: bool = True
    asset_ids: list[str] | None = Field(default=None, max_length=10000)


class EvaluationSet(Record):
    project_id: str
    name: str
    percentage: int = 20
    auto_update: bool = True
    archived: bool = False
    version: int = 0
    seed: str = Field(default_factory=new_id)
    cohort_groups: list[str] = Field(default_factory=list)
    member_groups: list[str] = Field(default_factory=list)
    latest_version_id: str | None = None


class EvaluationSetUpdate(Contract):
    base_version: int = Field(ge=0)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    percentage: int | None = Field(default=None, ge=1, le=100)
    auto_update: bool | None = None
    archived: bool | None = None


class EvaluationSetExtend(Contract):
    base_version: int = Field(ge=0)
    asset_ids: list[str] = Field(min_length=1, max_length=10000)
    include_all: bool = False


class EvaluationSetPublish(Contract):
    base_version: int = Field(ge=0)
    label_ids: list[int] = Field(min_length=2, max_length=32)


class EvaluationSetDelete(Contract):
    base_version: int = Field(ge=0)


class EvaluationSetVersion(Record):
    project_id: str
    evaluation_set_id: str
    number: int
    protocol_version: int
    labels: list[Label]
    samples: list[Sample]
    published_by: str


class EvaluationReservation(Record):
    project_id: str
    group_id: str
    image_keys: list[str]


class ScoreReading(Contract):
    """One model's Dice on one label of a stored evaluation, as it counts.

    A model's Dice on a case whose scored mask began as a mask of that model is agreement
    with itself. It is read on the other cases.
    """

    # The Dice that counts. None where none does: no case is left, or the evaluation
    # kept one score for several labels of a case, so that none can be read on a part.
    dice: float | None
    # How many cases that Dice is of, or would be.
    cases: int
    # How many cases are left out because the scored mask of the label began as a mask
    # of the model: for a trained model, of any version of its training setup.
    own: int = 0


class EvaluationReading(Contract):
    """A stored evaluation as it is read. The evaluation itself is left as it was."""

    evaluation_id: str
    # How many cases the evaluation scored.
    cases: int
    # Each side's Dice by label.
    candidate: dict[int, ScoreReading]
    baseline: dict[int, ScoreReading]
    # The mean of the labels' Dice that count. None where none does.
    candidate_mean: float | None
    baseline_mean: float | None
    # The lowest Dice that the candidate has on one case of its own, among the cases on
    # which it counts for every label. None where no such case has a Dice.
    candidate_lowest: float | None = None
    # Indexes in the immutable comparison. Each case score combines all labels.
    candidate_excluded: list[int] = Field(default_factory=list)
    baseline_excluded: list[int] = Field(default_factory=list)
    # Reasons a label that met the stored thresholds cannot be promoted now.
    promotion_blockers: dict[int, str] = Field(default_factory=dict)
