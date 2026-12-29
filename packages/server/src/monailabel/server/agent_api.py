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

"""Guarded project actions. Previewing a plan never launches a model or changes a case."""

from fastapi import APIRouter, Depends

from monailabel.core.colors import normalize, standard_colors
from monailabel.core.dicom import DicomConnection
from monailabel.core.errors import Conflict, DomainError
from monailabel.core.label_work import MaskCheckPlan, MaskCheckRequest, RunMaskCheck
from monailabel.core.models import (
    Asset,
    BatchAnnotateRequest,
    Evaluation,
    Job,
    Learner,
    ModelRecord,
    Project,
    Role,
    SelectionRequest,
    StartTraining,
    TrainingMode,
)
from monailabel.core.work import (
    AgentModel,
    AgentOverview,
    AgentPlan,
    AgentRequest,
    LearningAdvice,
    RunAgent,
    SubmitGeneratedMasks,
)
from monailabel.server.access import Idempotency, Principal, Service, authorize
from monailabel.server.batch_annotation import generated_masks
from monailabel.server.first_annotation import segmenters
from monailabel.server.labels import resolve_labels
from monailabel.server.models.anatomy import inherited
from monailabel.server.models.anatomy import names as anatomy_names
from monailabel.server.selection import remote_model
from monailabel.server.selection_pool import pool

router = APIRouter(prefix="/api/projects/{project_id}", dependencies=[Depends(authorize)])


@router.get("/agents")
def overview(project_id: str, service: Service, user: Principal) -> AgentOverview:
    manager = Role.MANAGER in service.auth.roles(user, project_id)
    with service.store.transaction() as session:
        project = session.get(Project, project_id)
        available = pool(session, project_id, SelectionRequest())
        submitted = pool(session, project_id, SelectionRequest(), compare=True)
        preparable = pool(session, project_id, SelectionRequest(), preparer_id=user.id)
        generated = generated_masks(session, project_id, user.id)
        archives = len(session.list(DicomConnection, project_id)) if manager else 0
        models = session.list(ModelRecord, project_id)
    choices = []
    taken = {normalize(label.name) for label in project.labels}
    for model in models:
        if (
            model.archived
            or service.models.requires_spatial(model)
            or not service.models.configured(model)
        ):
            continue
        targets = service.models.supported_labels(project, model)
        # A pretrained model segments what it was trained on, also where the project has
        # no label for it yet. A run of Generate masks can name such a label.
        names = (
            [name for name in anatomy_names(model.provider) if normalize(name) not in taken]
            if inherited(model)
            else []
        )
        if not targets and not names:
            continue
        kinds = []
        if not service.models.requires_2d(model):
            kinds.append("volume3d")
        if not service.models.requires_3d(model):
            kinds.append("image2d")
        choices.append(
            AgentModel(
                model_id=model.id,
                label_ids=sorted(targets),
                kinds=kinds,
                remote=remote_model(model),
                entropy=model.provider == "monai-unet" and bool(model.state_key),
                names=names,
                colors=standard_colors(names),
            )
        )
    return AgentOverview(
        available=[a.id for a in available.assets] if manager else [],
        preparable=[a.id for a in preparable.assets],
        generated=list(generated),
        submitted=[a.id for a in submitted.assets] if manager else [],
        excluded=dict(available.excluded),
        models=choices,
        archives=archives,
        checkers=[model.id for model in service.mask_checks.able(models)],
        # The hosted vision models that can be shown slices of a volume to find a label,
        # and the local models that draw its mask from the boxes they give.
        locators=[
            model.id
            for model in models
            if not model.archived
            and model.provider in service.models.locators
            and service.models.configured(model)
        ],
        segmenters=[model.id for model in segmenters(models)],
    )


@router.post("/agents/preview")
def preview(project_id: str, body: AgentRequest, service: Service, user: Principal) -> AgentPlan:
    if body.task != "prepare":
        service.auth.require(user, project_id, "manage")
    return service.selection.preview(
        project_id, body, preparer_id=user.id if body.task == "prepare" else None
    ).preview


@router.post("/generated-masks/review", status_code=201)
def submit_generated(
    project_id: str, body: SubmitGeneratedMasks, service: Service, user: Principal
) -> list[str]:
    return service.batch_annotations.submit_generated(project_id, body, user.id)


@router.post("/generated-masks/check/preview")
def preview_check(
    project_id: str, body: MaskCheckRequest, service: Service, user: Principal
) -> MaskCheckPlan:
    return service.mask_checks.plan(project_id, body, user.id).preview


@router.post("/generated-masks/check", status_code=202)
def check_generated(
    project_id: str, body: RunMaskCheck, service: Service, user: Principal, key: Idempotency = None
) -> Job:
    """Ask a vision model for advice. It changes no mask and records no decision."""
    return service.mask_checks.start(project_id, body, user.id, key)


@router.post("/agents/run", status_code=202)
def run(
    project_id: str, body: RunAgent, service: Service, user: Principal, key: Idempotency = None
) -> Job:
    if body.request.task != "prepare":
        service.auth.require(user, project_id, "manage")
    plan = service.selection.preview(
        project_id, body.request, preparer_id=user.id if body.request.task == "prepare" else None
    )
    if plan.preview.fingerprint != body.fingerprint:
        raise Conflict("The plan changed. Review the current cases and prediction count.")
    if plan.preview.remote_models and not body.allow_remote:
        raise DomainError("Confirm remote processing before sending images to these models.")
    if not plan.preview.limit:
        raise DomainError("No eligible images match these settings.")
    if plan.preview.added:
        # The confirmed run names labels the project lacks. They become labels now, and
        # the run goes on as one for labels of the project, which is how it is checked
        # again when its job starts and when it ends.
        _, named = resolve_labels(
            service.store,
            project_id,
            body.request.targets,
            plan.models[0].id,
            # A first annotation is drawn by a local model, not by the hosted one named here.
            set_defaults=plan.first is None,
        )
        options = body.request.options
        request = body.request.model_copy(
            update={
                "targets": [],
                "options": options.model_copy(
                    update={
                        "label_ids": [
                            *options.label_ids,
                            *(i for i in named if i not in options.label_ids),
                        ]
                    }
                ),
            }
        )
        plan = service.selection.preview(project_id, request, preparer_id=user.id)
    if body.request.task == "prepare":
        return service.batch_annotations.start(
            project_id,
            BatchAnnotateRequest(
                limit=plan.preview.limit,
                # A first annotation is recorded under the model that draws its pixels.
                model_id=plan.first.preview.segmenter_id if plan.first else plan.models[0].id,
                label_ids=list(plan.targets),
                prompt=plan.project.instructions,
            ),
            user.id,
            prepared=plan,
            key=key,
        )
    return service.selection.start(plan, key, user_id=user.id)


@router.post("/agents/learning")
def learning_advice(
    project_id: str, service: Service, user: Principal, learner_id: str
) -> LearningAdvice:
    with service.store.transaction() as session:
        learner = session.get(Learner, learner_id)
        if learner.archived or learner.project_id != project_id:
            raise DomainError("Choose an active training setup in this project.")
        models = [
            m
            for m in session.list(ModelRecord, project_id)
            if m.learner_id == learner.id and not m.archived
        ]
        latest = models[-1] if models else None
        revisions = {a.id: a.revision for a in session.list(Asset, project_id)}
        comparison = next(
            (
                e
                for e in reversed(session.list(Evaluation, project_id))
                if latest and e.candidate_id == latest.id
            ),
            None,
        )
    request = StartTraining(
        mode=TrainingMode.CONTINUE
        if latest
        else TrainingMode.FINE_TUNE
        if learner.initial_model_id
        else TrainingMode.SCRATCH,
        parent_model_id=latest.id if latest else learner.initial_model_id,
    )
    ready = service.learning.readiness(project_id, learner.id, request, user.id)
    fresh = sum(
        1
        for c in ready.cases
        if c.use == "train"
        and (
            not latest
            or c.asset_id not in latest.training_assets
            or (
                c.asset_id in revisions
                and latest.training_revisions.get(c.asset_id) != revisions[c.asset_id]
            )
        )
    )
    deltas = {}
    regressions = 0
    if comparison:
        deltas = {
            k: v - comparison.baseline.per_class[k]
            for k, v in comparison.candidate.per_class.items()
            if k in comparison.baseline.per_class
        }
        regressions = sum(
            1
            for c in comparison.cases
            if c.candidate_dice is not None
            and c.baseline_dice is not None
            and c.candidate_dice < c.baseline_dice
        )
    if ready.blocker:
        reason = ready.blocker
    elif fresh:
        reason = "Review the new training cases and confirm settings before starting a run."
    elif latest and not comparison:
        reason = "Compare the latest version against a baseline on accepted held-out cases."
    elif regressions or any(value < 0 for value in deltas.values()):
        reason = "Inspect regressions before you use the new version."
    else:
        reason = "Collect more accepted examples before retraining."
    return LearningAdvice(
        learner_id=learner.id,
        model_id=latest.id if latest else None,
        training_groups=ready.training_groups,
        validation_groups=ready.validation_groups,
        new_cases=fresh,
        ready=ready.ready,
        reason=reason,
        evaluation_id=comparison.id if comparison else None,
        differences=deltas,
        regressions=regressions,
    )
