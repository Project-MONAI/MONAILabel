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

"""Project work assignments and revision-specific mask checks."""

from typing import Literal

from pydantic import Field

from monailabel.core.first_annotation import FirstAnnotation, FirstAnnotationPlan
from monailabel.core.inspection import Finding
from monailabel.core.models import Contract, Record, SelectionRequest

Task = Literal["annotate", "review"]


class Assignment(Record):
    project_id: str
    asset_id: str
    membership_id: str
    task: Task


class AssignmentTarget(Contract):
    asset_id: str
    previous_id: str | None


class AssignCases(Contract):
    task: Task
    membership_id: str | None
    targets: list[AssignmentTarget] = Field(min_length=1, max_length=1000)
    selection_job_id: str | None = None


class MaskCheck(Contract):
    label_id: int
    name: str
    count: int
    fraction: float
    components: int
    previous_count: int | None = None
    flags: list[str]


class SliceFindings(Contract):
    """What a slice-by-slice check found for one label, as a generated mask keeps it."""

    label_id: int
    # The first few findings, and how many there are.
    findings: list[Finding]
    count: int


class MaskQuality(Contract):
    annotation_id: str
    revision: int
    # The whole image, one entry per covered label.
    structures: list[MaskCheck]
    # The same revision slice by slice. A label without a finding has no entry.
    slices: list[SliceFindings] = Field(default_factory=list)


class CaseReadiness(Contract):
    asset_id: str
    name: str
    group_id: str
    use: Literal["train", "validation", "excluded"]
    samples: int
    reason: str


class TrainingReadiness(Contract):
    ready: bool
    blocker: str | None
    training_groups: int
    validation_groups: int
    cases: list[CaseReadiness]


class AgentRequest(Contract):
    task: Literal["rank", "prepare", "compare"]
    options: SelectionRequest
    asset_ids: list[str] = Field(default_factory=list, max_length=100)
    # Generate masks only: a first annotation of volumes with a hosted vision model.
    first: FirstAnnotation | None = None
    # Generate masks only: the labels to segment, by name. A name the project has no label
    # for becomes one when the run is confirmed, if the chosen model segments it.
    targets: list[str] = Field(default_factory=list, max_length=31)


class AgentPlan(Contract):
    fingerprint: str
    eligible: int
    groups: int
    limit: int
    predictions: int
    remote_models: list[str]
    targets: list[str]
    excluded: dict[str, int]
    timed_cases: int = 0
    # The named labels that the project does not have yet. Confirming the run adds them.
    added: list[str] = Field(default_factory=list)
    # What a first annotation would send. Set only for a request that asks for one.
    first: FirstAnnotationPlan | None = None


class RunAgent(Contract):
    request: AgentRequest
    fingerprint: str = Field(pattern="^[a-f0-9]{64}$")
    allow_remote: bool = False


class AgentModel(Contract):
    model_id: str
    # The labels of the project that the model segments. None yet for a pretrained model
    # in a project whose labels are still to be named.
    label_ids: list[int]
    kinds: list[str]
    remote: bool
    entropy: bool
    # What a pretrained model segments besides, by name: labels a run can name and add.
    names: list[str] = Field(default_factory=list)
    # The standard anatomy color of those names that have one. A name without one gets
    # its color when a run adds it as a label.
    colors: dict[str, str] = Field(default_factory=dict)


class GeneratedMaskTarget(Contract):
    proposal_id: str
    draft_id: str | None


class SubmitGeneratedMasks(Contract):
    project_version: int = Field(ge=0)
    targets: list[GeneratedMaskTarget] = Field(min_length=1, max_length=100)


class AgentOverview(Contract):
    available: list[str]
    preparable: list[str]
    generated: list[str]
    submitted: list[str]
    excluded: dict[str, int]
    models: list[AgentModel]
    archives: int
    # Models that can give advice on generated masks now.
    checkers: list[str] = Field(default_factory=list)
    # Hosted vision models that can locate a label on the slices of a volume now, and
    # the local promptable models that turn their boxes into a mask, first choice first.
    locators: list[str] = Field(default_factory=list)
    segmenters: list[str] = Field(default_factory=list)


class LearningAdvice(Contract):
    learner_id: str
    model_id: str | None
    training_groups: int
    validation_groups: int
    new_cases: int
    ready: bool
    reason: str
    evaluation_id: str | None = None
    differences: dict[int, float] = Field(default_factory=dict)
    regressions: int = 0
