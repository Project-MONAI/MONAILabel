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


class MaskQuality(Contract):
    annotation_id: str
    revision: int
    structures: list[MaskCheck]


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


class RunAgent(Contract):
    request: AgentRequest
    fingerprint: str = Field(pattern="^[a-f0-9]{64}$")
    allow_remote: bool = False


class AgentModel(Contract):
    model_id: str
    label_ids: list[int]
    kinds: list[str]
    remote: bool
    entropy: bool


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
