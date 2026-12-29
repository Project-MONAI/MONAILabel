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

"""Training sources and recipes, evaluation, promotion and active learning."""

from fastapi import APIRouter, Depends, Response

from monailabel.core.errors import DomainError
from monailabel.core.evaluation import (
    EvaluationReadiness,
    EvaluationReading,
    EvaluationSet,
    EvaluationSetCreate,
    EvaluationSetDelete,
    EvaluationSetExtend,
    EvaluationSetPublish,
    EvaluationSetUpdate,
    EvaluationSetVersion,
    ModelSplit,
)
from monailabel.core.models import (
    DeleteModelRequest,
    EvaluateRequest,
    Evaluation,
    Job,
    Learner,
    LearnerCreate,
    LearnerUpdate,
    Project,
    PromoteRequest,
    Promotion,
    RecipeInfo,
    SelectionRequest,
    Snapshot,
    SnapshotRequest,
    StartTraining,
    TrainingReport,
    TrainingSource,
    TrainRequest,
)
from monailabel.core.work import TrainingReadiness
from monailabel.server.access import Idempotency, Principal, Service, authorize
from monailabel.server.evaluation_reading import readings
from monailabel.server.training_samples import training_sources

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


@router.get("/projects/{project_id}/evaluation-sets")
def sets(project_id: str, service: Service) -> list[EvaluationSet]:
    return service.store.list(EvaluationSet, project_id)


@router.post("/projects/{project_id}/evaluation-sets")
def create(project_id: str, body: EvaluationSetCreate, service: Service) -> EvaluationSet:
    return service.evaluation_sets.create(project_id, body)


@router.patch("/projects/{project_id}/evaluation-sets/{set_id}")
def update(
    project_id: str, set_id: str, body: EvaluationSetUpdate, service: Service
) -> EvaluationSet:
    return service.evaluation_sets.update(project_id, set_id, body)


@router.post("/projects/{project_id}/evaluation-sets/{set_id}/extend")
def extend(
    project_id: str, set_id: str, body: EvaluationSetExtend, service: Service
) -> EvaluationSet:
    return service.evaluation_sets.extend(project_id, set_id, body)


@router.delete("/projects/{project_id}/evaluation-sets/{set_id}")
def delete(
    project_id: str, set_id: str, body: EvaluationSetDelete, service: Service
) -> dict[str, bool]:
    service.evaluation_sets.delete(project_id, set_id, body)
    return {"deleted": True}


@router.get("/projects/{project_id}/evaluation-set-versions")
def versions(project_id: str, service: Service) -> list[EvaluationSetVersion]:
    return service.store.list(EvaluationSetVersion, project_id)


@router.post("/projects/{project_id}/evaluation-sets/{set_id}/versions")
def publish(
    project_id: str, set_id: str, body: EvaluationSetPublish, service: Service, user: Principal
) -> EvaluationSetVersion:
    return service.evaluation_sets.publish(project_id, set_id, body, user.id)


@router.get("/projects/{project_id}/model-splits")
def model_splits(project_id: str, service: Service) -> list[ModelSplit]:
    return service.store.list(ModelSplit, project_id)


@router.get("/projects/{project_id}/training-sources")
def list_training_sources(project_id: str, service: Service) -> list[TrainingSource]:
    with service.store.transaction() as session:
        session.get(Project, project_id)
        return training_sources(session, project_id)


@router.get("/projects/{project_id}/recipes")
def recipes(project_id: str, service: Service) -> list[RecipeInfo]:
    service.store.get(Project, project_id)
    return service.learning.recipes.list()


@router.get("/projects/{project_id}/learners")
def learners(project_id: str, service: Service) -> list[Learner]:
    return [learner for learner in service.store.list(Learner, project_id) if not learner.archived]


@router.post("/projects/{project_id}/learners", status_code=201)
def create_learner(project_id: str, body: LearnerCreate, service: Service) -> Learner:
    return service.learning.create(project_id, body)


@router.post("/projects/{project_id}/learners/{learner_id}/readiness")
def training_readiness(
    project_id: str, learner_id: str, body: StartTraining, service: Service, user: Principal
) -> TrainingReadiness:
    return service.learning.readiness(project_id, learner_id, body, user.id)


@router.post("/projects/{project_id}/learners/{learner_id}/train", status_code=202)
def train_learner(
    project_id: str, learner_id: str, body: StartTraining, service: Service, user: Principal
) -> Job:
    return service.learning.start(project_id, learner_id, body, authorized_by=user.id)


@router.patch("/projects/{project_id}/learners/{learner_id}")
def update_learner(
    project_id: str, learner_id: str, body: LearnerUpdate, service: Service
) -> Learner:
    return service.learning.update(project_id, learner_id, body)


@router.delete("/projects/{project_id}/learners/{learner_id}")
def delete_learner(
    project_id: str, learner_id: str, body: DeleteModelRequest, service: Service
) -> Learner:
    return service.learning.delete(project_id, learner_id, body)


@router.post("/projects/{project_id}/snapshots", status_code=201)
def create_snapshot(
    project_id: str, service: Service, user: Principal, body: SnapshotRequest | None = None
) -> Snapshot:
    return service.datasets.snapshot(project_id, request=body, authorized_by=user.id)


@router.get("/projects/{project_id}/snapshots")
def snapshots(project_id: str, service: Service) -> list[Snapshot]:
    return service.store.list(Snapshot, project_id)


@router.post("/projects/{project_id}/train", status_code=202)
def train(project_id: str, body: TrainRequest, service: Service, key: Idempotency = None) -> Job:
    return service.learning.train(project_id, body, key)


@router.post("/projects/{project_id}/evaluate/preview")
def evaluation_readiness(
    project_id: str, body: EvaluateRequest, service: Service, user: Principal
) -> EvaluationReadiness:
    return service.learning.evaluation_readiness(project_id, body, user.id)


@router.post("/projects/{project_id}/evaluate", status_code=202)
def evaluate(
    project_id: str,
    body: EvaluateRequest,
    service: Service,
    user: Principal,
    key: Idempotency = None,
) -> Job:
    return service.learning.evaluate(project_id, body, key, authorized_by=user.id)


@router.get("/evaluations/{evaluation_id}")
def evaluation(evaluation_id: str, service: Service) -> Evaluation:
    return service.store.get(Evaluation, evaluation_id)


@router.get("/projects/{project_id}/evaluations")
def evaluations(project_id: str, service: Service) -> list[Evaluation]:
    return service.store.list(Evaluation, project_id)


@router.get("/projects/{project_id}/evaluation-readings")
def evaluation_readings(project_id: str, service: Service) -> list[EvaluationReading]:
    """Each evaluation's Dice as it counts: a model is not scored on a case whose scored
    mask began as its own."""
    with service.store.transaction() as session:
        return readings(session, project_id)


@router.post("/projects/{project_id}/promote", status_code=201)
def promote(project_id: str, body: PromoteRequest, service: Service) -> Promotion:
    return service.learning.promote(project_id, body)


@router.post("/promotions/{promotion_id}/rollback")
def rollback(promotion_id: str, service: Service) -> Project:
    return service.learning.rollback(promotion_id)


@router.post("/projects/{project_id}/select", status_code=202)
def select(project_id: str, body: SelectionRequest, service: Service) -> Job:
    return service.selection.select(project_id, body)


@router.get("/jobs/{job_id}/training-report")
def training_report(job_id: str, service: Service) -> TrainingReport | None:
    return service.training_reports.get(job_id)


@router.post("/jobs/{job_id}/training-report", status_code=202)
def create_training_report(job_id: str, service: Service) -> Job:
    return service.training_reports.start(job_id)


@router.get("/evaluations/{evaluation_id}/cases/{index}/preview.png")
def comparison_preview(evaluation_id: str, index: int, service: Service) -> Response:
    report = service.store.get(Evaluation, evaluation_id)
    if not 0 <= index < len(report.cases):
        raise DomainError("Choose an evaluation case.", status=404)
    return Response(service.artifacts.read(report.cases[index].preview_key), media_type="image/png")
