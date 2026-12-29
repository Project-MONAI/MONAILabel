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

"""Immutable training inputs, independent evaluation, and scoped model promotion."""

from pydantic import JsonValue

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.evaluation import (
    EvaluationReadiness,
    EvaluationSet,
    EvaluationSetVersion,
    ModelSplit,
)
from monailabel.core.models import (
    Asset,
    DeleteModelRequest,
    EvaluateRequest,
    Evaluation,
    Job,
    Learner,
    LearnerCreate,
    LearnerUpdate,
    ModelRecord,
    Project,
    PromoteRequest,
    Promotion,
    Sample,
    Snapshot,
    SnapshotRequest,
    Split,
    StartTraining,
    TrainingMode,
    TrainRequest,
    new_id,
)
from monailabel.core.ports import TrainingProgress, TrainingVolume, Volume, VolumeTrainer
from monailabel.core.text import counted
from monailabel.core.video import VideoAsset
from monailabel.core.work import TrainingReadiness
from monailabel.providers.sam import MODELS as SAM_MODELS
from monailabel.providers.sam import PROMPT_PROTOCOL, VOLUME_TRAINING_ONLY, volume_scoring_only
from monailabel.server.comparisons import Comparisons
from monailabel.server.data import Datasets
from monailabel.server.deletion import Deletion
from monailabel.server.evaluation_reading import readings
from monailabel.server.evaluation_sets import EvaluationSets, check_training
from monailabel.server.jobs import JobContext, Jobs, Outcome
from monailabel.server.models import Models
from monailabel.server.models.anatomy import ANATOMY_MODELS
from monailabel.server.models.anatomy import mapping as anatomy_mapping
from monailabel.server.readiness import describe_run
from monailabel.server.scoring import ValidationScorer
from monailabel.server.selection import remote_model
from monailabel.server.slides import VOLUME_RECIPE
from monailabel.server.storage import Artifacts, Session, Store
from monailabel.server.training_reports import TrainingReports

# Records saved by earlier builds name a device and still load; a request cannot.
NO_DEVICE_SETTING = "Models run on the GPU. Remove the device setting."


class Learning:
    def __init__(
        self,
        store: Store,
        artifacts: Artifacts,
        models: Models,
        jobs: Jobs,
        datasets: Datasets,
        scorer: ValidationScorer,
        reports: TrainingReports,
    ):
        self.store, self.artifacts, self.models, self.jobs = store, artifacts, models, jobs
        self.datasets = datasets
        self.scorer, self.reports = scorer, reports
        self.recipes = models.recipes

    def draft(self, project_id: str, request: LearnerCreate) -> Learner:
        """The training setup that a request would create, checked and not saved."""
        project = self.store.get(Project, project_id)
        ids = request.label_ids
        parent = (
            self.models.get(project_id, request.initial_model_id)
            if request.initial_model_id
            else None
        )
        inherited = bool(
            parent
            and parent.provider == request.recipe
            and request.recipe in ANATOMY_MODELS
            and (parent.read_only or parent.inherit_targets)
        )
        if request.inherit_targets and not inherited:
            raise DomainError("This initial model does not support inherited targets.")
        if (
            0 not in ids
            or len(set(ids)) != len(ids)
            or not set(ids) <= {label.id for label in project.labels}
        ):
            raise DomainError("Choose project labels, including background once.")
        if len(ids) < 2 and not inherited:
            raise DomainError("Choose at least one foreground target for this training setup.")
        if request.recipe in ANATOMY_MODELS - {"vista3d"} and parent is None:
            raise DomainError("Select TotalSegmentator base weights for fine-tuning.")
        if request.recipe in SAM_MODELS and parent is None:
            raise DomainError(
                f"Select the {SAM_MODELS[request.recipe].name} base model to fine-tune."
            )
        if "device" in request.config:
            raise DomainError(NO_DEVICE_SETTING)
        settings = dict(request.config)
        if request.recipe in ("nnunet-v2", *SAM_MODELS) and parent:
            settings = parent.config | settings
        if request.recipe == "monai-unet":
            if request.initial_model_id:
                parent = self.models.get(project_id, request.initial_model_id)
                settings = parent.config | settings
            else:
                layouts = {
                    # A whole slide is read as RGB regions; it has no array to inspect.
                    (
                        len(a.spatial_shape),
                        3 if a.slide else self.artifacts.array(a.image_key).shape[-1],
                    )
                    for a in self.store.list(Asset, project_id)
                }
                if self.store.list(VideoAsset, project_id):
                    layouts.add((2, 3))
                if len(layouts) > 1:
                    raise DomainError(
                        "Use a separate project for each image dimension/channel layout."
                    )
                if layouts:
                    dims, channels = layouts.pop()
                    settings.setdefault("spatial_dims", dims)
                    settings.setdefault("in_channels", channels)
        if request.recipe in ANATOMY_MODELS:
            if parent:
                settings = parent.config | settings
            settings["label_mapping"] = {
                str(key): value
                for key, value in anatomy_mapping(
                    request.recipe, [label for label in project.labels if label.id in ids]
                ).items()
            }
        config = self.recipes.validate(request.recipe, settings)
        if request.initial_model_id:
            parent = self.models.get(project_id, request.initial_model_id)
            if parent.provider != request.recipe:
                raise DomainError("Initial model must use the requested training recipe.")
            # A promptable base has no targets of its own; its versions record theirs.
            prompted_base = parent.provider in SAM_MODELS and parent.read_only
            if not (inherited or prompted_base) and parent.label_ids != [0] + [i for i in ids if i]:
                raise DomainError("Initial project model must use the same target mapping.")
        name = request.name.strip()
        if not name:
            raise DomainError("Give this model a name to use in chat.")
        return Learner(
            project_id=project_id,
            protocol_version=project.protocol_version,
            name=name,
            recipe=request.recipe,
            label_ids=[0] + [i for i in ids if i],
            config=config,
            initial_model_id=request.initial_model_id,
            inherit_targets=inherited,
        )

    def create(self, project_id: str, request: LearnerCreate) -> Learner:
        learner = self.draft(project_id, request)
        with self.store.transaction() as session:
            for old in session.list(Learner, project_id):
                if old.archived:
                    continue
                if (
                    old.name,
                    old.recipe,
                    old.label_ids,
                    self.recipes.validate(old.recipe, old.config)
                    if old.recipe == learner.recipe
                    else old.config,
                    old.protocol_version,
                    old.initial_model_id,
                    old.inherit_targets,
                ) == (
                    learner.name,
                    learner.recipe,
                    learner.label_ids,
                    learner.config,
                    learner.protocol_version,
                    learner.initial_model_id,
                    learner.inherit_targets,
                ):
                    return old
                if old.name.strip().casefold() == learner.name.casefold():
                    raise DomainError(
                        "Another training setup has this name. Choose a different name."
                    )
            self._check_model_name(session, project_id, learner.id, learner.name)
            session.insert(learner)
        return learner

    @staticmethod
    def _check_model_name(session: Session, project_id: str, learner_id: str, name: str) -> None:
        # Trained versions take the setup's name, so it must not match another model's.
        if any(
            model.learner_id != learner_id
            and not model.archived
            and model.name.strip().casefold() == name.casefold()
            for model in session.list(ModelRecord, project_id)
        ):
            raise DomainError("Another model has this name. Choose a different name.")

    def update(self, project_id: str, identifier: str, request: LearnerUpdate) -> Learner:
        with self.store.transaction() as session:
            learner = session.get(Learner, identifier)
            if learner.project_id != project_id or learner.archived:
                raise DomainError("Training setup is not available in this project.")
            if learner.version != request.base_version:
                raise Conflict("Training settings changed. Refresh and try again.")
            Deletion.idle(session, project_id)
            name = request.name.strip()
            if not name:
                raise DomainError("Give this model a name to use in chat.")
            if any(
                old.id != identifier
                and not old.archived
                and old.name.strip().casefold() == name.casefold()
                for old in session.list(Learner, project_id)
            ):
                raise DomainError("Another training setup has this name. Choose a different name.")
            self._check_model_name(session, project_id, identifier, name)
            updated = learner.model_copy(
                update={
                    "name": name,
                    "version": learner.version + 1,
                }
            )
            session.update(updated)
            # Versions sharing the setup's display name follow its rename. Preserve
            # older versions that were explicitly given a different name.
            for model in session.list(ModelRecord, project_id):
                if (
                    model.learner_id == learner.id
                    and not model.archived
                    and model.name == learner.name
                ):
                    session.update(
                        model.model_copy(update={"name": name, "version": model.version + 1})
                    )
        return updated

    def delete(self, project_id: str, identifier: str, request: DeleteModelRequest) -> Learner:
        with self.store.transaction() as session:
            learner = session.get(Learner, identifier)
            if learner.project_id != project_id or learner.archived:
                raise DomainError("Training setup is not available in this project.")
            if learner.version != request.base_version:
                raise Conflict("Training settings changed. Refresh before deleting.")
            if request.confirmation_name != learner.name:
                raise DomainError("Type the model's exact name to confirm deletion.")
            Deletion.idle(session, project_id)
            if request.scope == "model":
                Deletion.model_family(session, project_id, identifier, request.related_versions)
                return session.get(Learner, identifier)
            # Retain provenance for checkpoints and completed jobs; exclude from new work.
            updated = learner.model_copy(update={"archived": True, "version": learner.version + 1})
            session.update(updated)
        return updated

    def training_config(
        self, learner: Learner, project: Project, label_ids: list[int]
    ) -> dict[str, JsonValue]:
        """Resolve a run's targets without mutating the reusable training setup."""
        if (
            len(label_ids) < 2
            or label_ids[0] != 0
            or len(set(label_ids)) != len(label_ids)
            or not set(label_ids) <= {label.id for label in project.labels}
        ):
            raise DomainError(
                "Choose annotated organs for this training run, including background."
            )
        if learner.recipe not in ANATOMY_MODELS:
            if label_ids != learner.label_ids:
                raise DomainError(
                    "This network requires the training setup's fixed target mapping."
                )
            return self.recipes.validate(learner.recipe, learner.config)
        if not learner.inherit_targets and not set(label_ids) <= set(learner.label_ids):
            raise DomainError("Choose targets supported by this training setup.")
        settings: dict[str, JsonValue] = learner.config | {
            "label_mapping": {
                str(key): value
                for key, value in anatomy_mapping(
                    learner.recipe, [label for label in project.labels if label.id in label_ids]
                ).items()
            }
        }
        return self.recipes.validate(learner.recipe, settings)

    def run_config(
        self,
        learner: Learner,
        project: Project,
        label_ids: list[int],
        overrides: dict[str, JsonValue],
    ) -> dict[str, JsonValue]:
        settings = self.training_config(learner, project, label_ids)
        allowed = {
            "epochs",
            "steps_per_epoch",
            "batch_size",
            "patch_size",
            "learning_rate",
            "weight_decay",
            "seed",
            "spacing",
            "intensity_window",
        }
        if set(overrides) - (allowed & settings.keys()):
            raise DomainError(
                "Only this recipe's run settings can be overridden; "
                "architecture and output classes are fixed."
            )
        return self.recipes.validate(learner.recipe, settings | overrides)

    def readiness(
        self, project_id: str, learner_id: str, request: StartTraining, authorized_by: str
    ) -> TrainingReadiness:
        start = self.store.change_version(project_id)
        project = self.store.get(Project, project_id)
        learner = self.store.get(Learner, learner_id)
        if learner.project_id != project_id:
            raise DomainError("Choose a training setup from this project.")
        required = set(request.label_ids or learner.label_ids)
        training: list[Sample] = []
        validation: list[Sample] = []
        blocker = None
        try:
            run, snapshot, _ = self._prepare_run(
                project_id, learner_id, request, authorized_by=authorized_by, preview=True
            )
            _, training, labels, _ = self._training_inputs(project, run, snapshot)
            required = set(labels)
            with self.store.transaction() as session:
                check_training(session, project_id, training, learner_id)
            validation = [s for s in snapshot.samples if s.split == Split.VALIDATION]
        except DomainError as error:
            if error.status in (401, 403, 404):
                raise
            blocker = str(error)
            training = []
        with self.store.transaction() as session:
            report = describe_run(
                session, project, learner_id, required, training, validation, blocker
            )
        if self.store.change_version(project_id) != start:
            raise Conflict("Project data changed during preview. Check readiness again.")
        return report

    def _prepare_run(
        self,
        project_id: str,
        learner_id: str,
        request: StartTraining,
        *,
        authorized_by: str | None = None,
        preview: bool = False,
    ) -> tuple[TrainRequest, Snapshot, str | None]:
        learner = self.store.get(Learner, learner_id)
        project = self.store.get(Project, project_id)
        if (
            learner.archived
            or learner.project_id != project_id
            or learner.protocol_version != project.protocol_version
        ):
            raise DomainError("Training setup belongs to another project or protocol.")
        label_ids = request.label_ids or learner.label_ids
        if (
            request.parent_model_id
            and (request.mode == TrainingMode.CONTINUE or len(label_ids) < 2)
            and request.label_ids is None
            # A promptable base has no targets to adopt; the mode check explains the refusal.
            and learner.recipe not in SAM_MODELS
        ):
            label_ids = self.models.get(project_id, request.parent_model_id).label_ids
        config = self.run_config(learner, project, label_ids, request.config)
        evaluation_version_id = request.evaluation_version_id
        evaluation_set_id = request.evaluation_set_id
        if (
            not (evaluation_set_id or request.evaluation_version_id or request.snapshot_id)
            and request.validation_percentage is None
        ):
            evaluation_set_id = learner.evaluation_set_id
        saved_split = next(
            (
                item
                for item in self.store.list(ModelSplit, project_id)
                if item.learner_id == learner.id
            ),
            None,
        )
        # Preserve explicit legacy snapshots/references; shared data and existing
        # model-owned memberships always use this model's growing split.
        model_split = request.validation_percentage is not None or (
            not (evaluation_set_id or evaluation_version_id or request.snapshot_id)
            and (
                saved_split is not None
                or not any(a.split == Split.TRAIN for a in self.store.list(Asset, project_id))
            )
        )
        if (
            not evaluation_set_id
            and not evaluation_version_id
            and not request.snapshot_id
            and not model_split
        ):
            active = [
                item for item in self.store.list(EvaluationSet, project_id) if not item.archived
            ]
            if len(active) > 1:
                raise DomainError("Choose an evaluation set for this training run.")
            if active:
                evaluation_set_id = active[0].id
            elif not any(a.split == Split.VALIDATION for a in self.store.list(Asset, project_id)):
                # Imported training cases need no separate evaluation dataset.
                model_split = True
        reference = None
        if evaluation_set_id:
            # A preview of an unpublished set exists only in memory.
            reference = EvaluationSets(self.store).for_training(
                project_id,
                evaluation_set_id,
                label_ids,
                authorized_by or "system",
                preview=preview,
            )
        elif evaluation_version_id:
            reference = self.store.get(EvaluationSetVersion, evaluation_version_id)
        if reference and (
            reference.project_id != project_id
            or reference.protocol_version != project.protocol_version
            or not set(label_ids) <= {label.id for label in reference.labels}
        ):
            raise DomainError(
                "The evaluation version must belong to this project and cover the training labels."
            )
        snapshot = (
            self.store.get(Snapshot, request.snapshot_id)
            if request.snapshot_id
            else self.datasets.snapshot(
                project_id,
                request=SnapshotRequest(
                    sample_filter=request.sample_filter,
                    label_ids=label_ids,
                    allow_unreviewed_training=request.allow_unreviewed_training,
                    note=request.note,
                ),
                authorized_by=authorized_by,
                learner_id=learner.id if model_split or reference else None,
                external_validation=reference is not None,
                validation_percentage=request.validation_percentage
                if request.validation_percentage is not None
                else (saved_split.validation_percentage if saved_split else 0),
                parent_model_id=request.parent_model_id,
                preview=preview,
            )
        )
        if reference:
            if snapshot.project_id != project_id:
                raise DomainError("Snapshot belongs to another project.")
            snapshot = snapshot.model_copy(
                update={
                    "id": new_id(),
                    "evaluation_version_id": reference.id,
                    "samples": [s for s in snapshot.samples if s.split == Split.TRAIN]
                    + reference.samples,
                }
            )
            if not preview:
                with self.store.transaction() as session:
                    session.insert(snapshot)
        if snapshot.evaluation_requested and not any(
            s.split == Split.VALIDATION for s in snapshot.samples
        ):
            raise DomainError(
                "Accept at least one complete held-out validation case before starting this model."
            )
        return (
            TrainRequest(
                snapshot_id=snapshot.id,
                recipe=learner.recipe,
                config=config,
                label_ids=label_ids,
                learner_id=learner.id,
                name=learner.name,
                mode=request.mode,
                parent_model_id=request.parent_model_id,
            ),
            snapshot,
            evaluation_set_id,
        )

    def start(
        self,
        project_id: str,
        learner_id: str,
        request: StartTraining,
        *,
        authorized_by: str | None = None,
    ) -> Job:
        # Check an in-memory preview first: a rejected start must not save a split,
        # snapshot or evaluation version.
        run, preview, _ = self._prepare_run(
            project_id, learner_id, request, authorized_by=authorized_by, preview=True
        )
        _, samples, _, _ = self._training_inputs(self.store.get(Project, project_id), run, preview)
        with self.store.transaction() as session:
            self._check_start(session, project_id, run, samples)
        training, _, evaluation_set_id = self._prepare_run(
            project_id, learner_id, request, authorized_by=authorized_by
        )
        job = self.train(project_id, training)
        with self.store.transaction() as session:
            current = session.get(Learner, learner_id)
            if current.evaluation_set_id != evaluation_set_id:
                session.update(
                    current.model_copy(
                        update={
                            "evaluation_set_id": evaluation_set_id,
                            "version": current.version + 1,
                        }
                    )
                )
        return job

    def _training_inputs(
        self, project: Project, request: TrainRequest, snapshot: Snapshot
    ) -> tuple[dict[str, JsonValue], list[Sample], list[int], ModelRecord | None]:
        project_id = project.id
        if "device" in request.config:
            raise DomainError(NO_DEVICE_SETTING)
        config = self.recipes.validate(request.recipe, request.config)
        if (
            snapshot.project_id != project.id
            or snapshot.protocol_version != project.protocol_version
        ):
            raise DomainError("Snapshot does not match this project's protocol.")
        if snapshot.model_split_id and snapshot.model_split_id != request.learner_id:
            raise DomainError("This snapshot belongs to another model's training split.")
        samples = [s for s in snapshot.samples if s.split == Split.TRAIN]
        if any(s.label_source == "model_prediction" for s in samples) and (
            not snapshot.allow_unreviewed_training or not snapshot.authorized_by
        ):
            raise DomainError(
                "Training on model predictions requires a manager-authorized snapshot."
            )
        label_ids = request.label_ids or [label.id for label in snapshot.labels]
        if (
            0 not in label_ids
            or len(label_ids) < 2
            or len(set(label_ids)) != len(label_ids)
            or not set(label_ids) <= {label.id for label in snapshot.labels}
        ):
            raise DomainError(
                "Training labels must be unique labels from the snapshot, with background."
            )
        learner = None
        if request.learner_id:
            learner = self.store.get(Learner, request.learner_id)
            if (
                learner.archived
                or learner.project_id != project_id
                or learner.protocol_version != project.protocol_version
                or learner.recipe != request.recipe
            ):
                raise DomainError("Training request does not match its project model setup.")
            recommended = self.training_config(learner, project, label_ids)
            overrides = {k: v for k, v in config.items() if v != recommended.get(k)}
            if self.run_config(learner, project, label_ids, overrides) != config:
                raise DomainError("Training request does not match its project model setup.")
        parent = None
        if request.parent_model_id:
            parent = self.models.get(project.id, request.parent_model_id)
            pretrained_base = parent.read_only and (
                parent.provider in ANATOMY_MODELS or parent.provider in SAM_MODELS
            )
            inherited_targets = (
                parent.provider in ANATOMY_MODELS
                and parent.inherit_targets
                and request.mode == TrainingMode.FINE_TUNE
            )
            if parent.provider != request.recipe or (
                not (pretrained_base or inherited_targets) and parent.label_ids != label_ids
            ):
                raise DomainError("Parent must use this recipe and the same ordered label mapping.")
            if pretrained_base and request.mode != TrainingMode.FINE_TUNE:
                raise DomainError("Fine-tune the read-only base into a new project model.")
            for sample in samples:
                if (
                    request.recipe == "pixel-gaussian"
                    and sample.asset_id in parent.training_revisions
                    and (sample.revision != parent.training_revisions[sample.asset_id])
                ):
                    raise DomainError("Previously trained labels changed; retrain from scratch.")
            if request.recipe == "pixel-gaussian":
                samples = [s for s in samples if s.asset_id not in parent.training_assets]
        if request.recipe in SAM_MODELS and (
            parent is None or request.mode == TrainingMode.SCRATCH
        ):
            raise DomainError(
                f"{SAM_MODELS[request.recipe].name} is fine-tuned from its base model or from "
                "one of this model's versions. Choose which one to start from."
            )
        if request.recipe in SAM_MODELS and SAM_MODELS[request.recipe].volume:
            # Known from the records alone, so no run is queued that cannot work.
            if self.scorer.planar(project_id, samples):
                raise DomainError(VOLUME_TRAINING_ONLY)
            held_out = [s for s in snapshot.samples if s.split == Split.VALIDATION]
            if snapshot.evaluation_requested and self.scorer.planar(project_id, held_out):
                raise DomainError(volume_scoring_only(request.name))
        if request.recipe in ("nnunet-v2", *ANATOMY_MODELS) and any(s.slide for s in samples):
            # Known from the records alone, so no run is queued that cannot work.
            raise DomainError(VOLUME_RECIPE)
        if not samples:
            raise DomainError(
                "No new eligible training samples. Pool and validation data are excluded."
            )

        return config, samples, label_ids, parent

    @staticmethod
    def _check_start(
        session: Session, project_id: str, request: TrainRequest, samples: list[Sample]
    ) -> None:
        if request.learner_id:
            current_learner = session.get(Learner, request.learner_id)
            if current_learner.archived:
                raise Conflict("This model was deleted before training could start.")
            if any(
                job.kind == "train"
                and job.status in {"queued", "running"}
                and job.request.get("learner_id") == request.learner_id
                for job in session.list(Job, project_id)
            ):
                raise Conflict("This model is already training. Wait for its current run.")
        check_training(session, project_id, samples, request.learner_id)

    def train(self, project_id: str, request: TrainRequest, key: str | None = None) -> Job:
        project = self.store.get(Project, project_id)
        snapshot = self.store.get(Snapshot, request.snapshot_id)
        config, samples, label_ids, parent = self._training_inputs(project, request, snapshot)

        def work(context: JobContext) -> Outcome:
            context.log(
                f"{request.name} · {request.recipe} · {request.mode.value} · "
                f"{counted(len(samples), 'training sample')} from "
                f"{counted(len({s.asset_id for s in samples}), 'source file')}."
            )
            filters = snapshot.sample_filter
            if filters.source_ids or filters.asset_ids or filters.limit:
                context.log(
                    "Training filters · "
                    + (
                        f"{counted(len(filters.source_ids), 'source')} · "
                        if filters.source_ids
                        else ""
                    )
                    + (
                        f"{counted(len(filters.asset_ids), 'selected image')} · "
                        if filters.asset_ids
                        else ""
                    )
                    + (f"limit {counted(filters.limit, 'image')} · " if filters.limit else "")
                    + f"{counted(len(samples), 'eligible training sample')}; evaluation unchanged."
                )
            if config:
                epochs, steps = config.get("epochs"), config.get("steps_per_epoch")
                context.log(
                    f"{epochs} {'epoch' if epochs == 1 else 'epochs'} × "
                    f"{steps} {'step' if steps == 1 else 'steps'} · "
                    + (
                        "automatic batch and patch sizes · "
                        if request.recipe == "nnunet-v2"
                        else f"batch size {config.get('batch_size', 1)} · "
                    )
                    + f"learning rate {config.get('learning_rate')}."
                )
            progress = TrainingProgress(lambda value: context.progress(0.8 * value), context.log)
            context.log("Preparing training data and model weights.")
            state = self.artifacts.json(parent.state_key) if parent and parent.state_key else None
            if (
                parent
                and parent.read_only
                and (parent.provider in ANATOMY_MODELS or parent.provider in SAM_MODELS)
            ):
                state = {"format": f"{parent.provider}-base-v1"}
            trainer = self.recipes.trainer(request.recipe, config)
            if isinstance(trainer, VolumeTrainer):
                volumes = []
                for sample in samples:
                    if sample.video_frame or sample.image_region:
                        raise DomainError("This training recipe requires complete 3D volumes.")
                    affine = sample.affine or self.store.get(Asset, sample.asset_id).affine
                    if affine is None:
                        raise DomainError("This training recipe requires source volume geometry.")
                    volumes.append(
                        TrainingVolume(
                            Volume(self.artifacts.array(sample.image_key), affine),
                            self.artifacts.array(sample.mask_key),
                        )
                    )
                state = trainer.train_volumes(volumes, label_ids, request.mode, state, progress)
            else:
                from monailabel.server.learning_data.arrays import SampleArrays

                with SampleArrays(
                    self.artifacts, samples, label_ids, context.check_cancelled
                ) as examples:
                    state = trainer.train(examples, label_ids, request.mode, state, progress)
            model = ModelRecord(
                project_id=project.id,
                name=request.name,
                provider=request.recipe,
                label_ids=label_ids,
                state_key=self.artifacts.put_json(state),
                config=config,
                learner_id=request.learner_id,
                parent_id=parent.id if parent else None,
                snapshot_id=snapshot.id,
                training_assets=sorted(
                    set(parent.training_assets if parent else []) | {s.asset_id for s in samples}
                ),
                training_groups=sorted(
                    set(parent.training_groups if parent else []) | {s.group_id for s in samples}
                ),
                training_revisions=(parent.training_revisions if parent else {})
                | {s.asset_id: s.revision for s in samples},
                mode=request.mode,
                inherit_targets=bool(
                    request.recipe in ANATOMY_MODELS
                    and parent
                    and (parent.read_only or parent.inherit_targets)
                ),
                unreviewed_training=bool(parent and parent.unreviewed_training)
                or any(s.label_source == "model_prediction" for s in samples),
            )
            context.log(
                "Training finished. Evaluating the saved checkpoint on held-out cases."
                if snapshot.evaluation_requested
                else "Training finished. No evaluation was requested for this run."
            )
            report = self.reports.build(
                project, model, snapshot, context.job_id, context, start=0.8
            )
            return Outcome(
                {
                    "training_report_id": report.id,
                    "model_id": model.id,
                    "snapshot_id": snapshot.id,
                    "training_samples": len(samples),
                },
                [model, report],
            )

        def guard(session: Session) -> None:
            self._check_start(session, project.id, request, samples)
            if snapshot.model_split_id:
                current = session.get(ModelSplit, snapshot.model_split_id)
                if current.version != snapshot.model_split_version:
                    raise Conflict("This model's split changed. Refresh before training.")

        return self.jobs.submit(
            "train",
            project.id,
            request.model_dump(mode="json"),
            work,
            key,
            guard=guard,
            # The account that authorized the snapshot it trains on.
            user_id=snapshot.authorized_by,
        )

    def evaluation_readiness(
        self, project_id: str, request: EvaluateRequest, authorized_by: str
    ) -> EvaluationReadiness:
        try:
            _, candidate, baseline, labels, reference, validation = self._prepare_evaluation(
                project_id, request, authorized_by, preview=True
            )
        except DomainError as error:
            if error.status != 422:
                raise
            return EvaluationReadiness(
                blocker=str(error), missing_references=error.code == "missing_references"
            )
        return EvaluationReadiness(
            source="set"
            if isinstance(reference, EvaluationSetVersion)
            else "model"
            if reference.id == candidate.snapshot_id
            else "project",
            label_ids=labels,
            sample_count=len(validation),
            remote_models=[m.name for m in (candidate, baseline) if remote_model(m)],
        )

    def _prepare_evaluation(
        self, project_id: str, request: EvaluateRequest, authorized_by: str | None, *, preview: bool
    ) -> tuple[
        Project, ModelRecord, ModelRecord, list[int], Snapshot | EvaluationSetVersion, list[Sample]
    ]:
        project = self.store.get(Project, project_id)
        candidate = self.models.get(project_id, request.candidate_id)
        baseline = self.models.get(project_id, request.baseline_id)
        # Prompted models are scored with prompts derived from the reference, automatic
        # models without any; the two are never measured against each other.
        self.scorer.prompt_protocol(candidate, baseline)
        for model in (candidate, baseline):
            # Trainable recipes report a missing checkpoint when they run.
            if model.provider not in self.recipes.catalog and not self.models.configured(model):
                raise DomainError(f"{model.name} needs configuration before it can run.")
        shared = self.models.supported_labels(project, candidate) & self.models.supported_labels(
            project, baseline
        )
        # Prefer the candidate's trained targets. A base model's stored [0] is
        # not its vocabulary; resolve supported project structures separately.
        targets = set(candidate.label_ids) - {0} or set(baseline.label_ids) - {0} or shared
        label_ids = request.label_ids or sorted(targets & shared)
        if not label_ids or len(set(label_ids)) != len(label_ids) or not set(label_ids) <= shared:
            raise DomainError("Choose models with shared foreground labels to evaluate.")
        candidate = self.models.for_labels(candidate, label_ids)
        baseline = self.models.for_labels(baseline, label_ids)
        set_id = request.evaluation_set_id
        if not set_id and not request.evaluation_version_id and not request.snapshot_id:
            active = [s for s in self.store.list(EvaluationSet, project_id) if not s.archived]
            if len(active) > 1:
                raise DomainError("Choose an evaluation set for this comparison.")
            set_id = active[0].id if active else None
        if set_id:
            snapshot: Snapshot | EvaluationSetVersion = EvaluationSets(self.store).for_training(
                project_id, set_id, [0, *label_ids], authorized_by or "system", preview=preview
            )
        elif request.evaluation_version_id:
            snapshot = self.store.get(EvaluationSetVersion, request.evaluation_version_id)
        elif request.snapshot_id:
            snapshot = self.store.get(Snapshot, request.snapshot_id)
        else:
            # A model's percentage split lives in its frozen run, not on shared assets.
            saved = (
                self.store.get(Snapshot, candidate.snapshot_id) if candidate.snapshot_id else None
            )
            if saved and any(s.split == Split.VALIDATION for s in saved.samples):
                snapshot = saved
            else:
                snapshot = self.datasets.snapshot(
                    project_id,
                    request=SnapshotRequest(label_ids=[0, *label_ids]),
                    validation_only=True,
                    preview=preview,
                )
        validation = self.scorer.samples(project, candidate, snapshot, label_ids)
        self.scorer.samples(project, baseline, snapshot, label_ids)
        return project, candidate, baseline, label_ids, snapshot, validation

    def evaluate(
        self,
        project_id: str,
        request: EvaluateRequest,
        key: str | None = None,
        *,
        authorized_by: str | None = None,
    ) -> Job:
        # Check in memory first: a rejected request must not save a snapshot or version.
        _, *compared, _, _, held_out = self._prepare_evaluation(
            project_id, request, authorized_by, preview=True
        )
        outside = [model.name for model in compared if remote_model(model)]
        if outside and not request.allow_remote:
            raise DomainError(
                f"This comparison would send {len(held_out):,} held-out "
                f"{'case' if len(held_out) == 1 else 'cases'} to {' and '.join(outside)}, "
                "outside this server. Confirm remote processing to go on.",
                code="remote_confirmation_required",
                status=428,
            )
        project, candidate, baseline, label_ids, snapshot, validation = self._prepare_evaluation(
            project_id, request, authorized_by, preview=False
        )
        protocol, window = self.scorer.prompt_protocol(candidate, baseline)

        def work(context: JobContext) -> Outcome:
            names = ", ".join(label.name for label in project.labels if label.id in label_ids)
            context.log(
                f"Comparing {candidate.name} with {baseline.name} on "
                f"{counted(len(validation), 'held-out case')}. Labels: {names}."
            )
            if protocol:
                context.log(self.scorer.describe(protocol, window))
            if outside:
                context.log(
                    f"{' and '.join(outside)} {'runs' if len(outside) == 1 else 'run'} outside "
                    "this server: the held-out images are sent there, as approved."
                )
            self.scorer.check_references(validation, label_ids, context.check_cancelled)
            scores = []
            comparisons = Comparisons(validation, self.artifacts)
            for index, model in enumerate((candidate, baseline)):
                context.log(f"Evaluating model {index + 1} of 2: {model.name}.")

                def progress(
                    sample_index: int,
                    count: int,
                    model_index: int = index,
                    model_name: str = model.name,
                ) -> None:
                    context.progress((model_index + sample_index / count) / 2)
                    context.log(
                        f"{model_name}: evaluating held-out case {sample_index + 1} of {count}."
                    )

                score, _ = self.scorer.score(
                    project,
                    model,
                    validation,
                    label_ids,
                    progress,
                    context.check_cancelled,
                    comparisons=comparisons,
                    baseline=index == 1,
                    prompt_window=window,
                )
                scores.append(score)
                context.log(f"{model.name}: mean Dice {score.mean_dice:.4f}.")
                for label in project.labels:
                    if label.id in label_ids:
                        context.log(
                            f"{model.name} · {label.name}: Dice {score.per_class[label.id]:.4f}."
                        )
            candidate_score, baseline_score = scores
            context.log(
                f"Mean Dice was {candidate_score.mean_dice:.4f} for the candidate "
                f"and {baseline_score.mean_dice:.4f} for the baseline"
                + (f" under {protocol} prompts." if protocol else ".")
            )
            eligible = [
                label
                for label in label_ids
                if (
                    candidate_score.per_class[label] >= request.min_dice
                    and candidate_score.per_class[label] - baseline_score.per_class[label]
                    >= request.min_improvement
                )
            ]
            evaluation = Evaluation(
                project_id=project.id,
                snapshot_id=snapshot.id if isinstance(snapshot, Snapshot) else None,
                evaluation_version_id=snapshot.id
                if isinstance(snapshot, EvaluationSetVersion)
                else snapshot.evaluation_version_id,
                candidate_id=candidate.id,
                baseline_id=baseline.id,
                candidate=candidate_score,
                baseline=baseline_score,
                eligible_labels=eligible,
                min_dice=request.min_dice,
                min_improvement=request.min_improvement,
                validation_assets=[s.asset_id for s in validation],
                cases=comparisons.results(),
                prompt_protocol=protocol,
                prompt_window=window,
            )
            return Outcome({"evaluation_id": evaluation.id}, [evaluation])

        return self.jobs.submit(
            "evaluate",
            project.id,
            request.model_dump(mode="json"),
            work,
            key,
            user_id=authorized_by,
        )

    def promote(self, project_id: str, request: PromoteRequest) -> Promotion:
        with self.store.transaction() as session:
            project = session.get(Project, project_id)
            evaluation = session.get(Evaluation, request.evaluation_id)
            if evaluation.project_id != project_id:
                raise DomainError("Evaluation belongs to another project.")
            candidate = session.get(ModelRecord, evaluation.candidate_id)
            if candidate.archived:
                raise DomainError("Deleted models cannot be promoted.")
            prompted = self.models.requires_spatial(candidate)
            if prompted != self.models.requires_spatial(
                session.get(ModelRecord, evaluation.baseline_id)
            ) or evaluation.prompt_protocol != (PROMPT_PROTOCOL if prompted else None):
                # Scores from different protocols say nothing about which model is better.
                raise DomainError(
                    "This evaluation did not score both models under the current prompt "
                    "protocol. Evaluate the model against its baseline again before promoting."
                )
            if project.version != request.base_version:
                raise Conflict("Project defaults changed. Reload before promoting.")
            if len(set(request.label_ids)) != len(request.label_ids) or not set(
                request.label_ids
            ) <= set(evaluation.eligible_labels):
                raise DomainError(
                    "Selected classes did not pass the evaluation promotion criteria."
                )
            if any(
                project.defaults.get(label) != evaluation.baseline_id for label in request.label_ids
            ):
                raise Conflict("Evaluate against the currently selected baseline before promotion.")
            (reading,) = readings(session, project_id, [evaluation])
            for label in request.label_ids:
                if reason := reading.promotion_blockers.get(label):
                    raise DomainError(f"Cannot promote label {label}. {reason}")
            return self.record_promotion(
                session,
                project,
                evaluation.candidate_id,
                request.label_ids,
                evaluation_id=evaluation.id,
            )

    @staticmethod
    def record_promotion(
        session: Session,
        project: Project,
        model_id: str,
        label_ids: list[int],
        *,
        evaluation_id: str | None = None,
        comparison_id: str | None = None,
    ) -> Promotion:
        """Make a model the labels' default and keep what a rollback restores.

        The caller has decided that the model may take over, against this project version,
        and names the evaluation or the New label comparison that it decided on.
        """
        promotion = Promotion(
            project_id=project.id,
            evaluation_id=evaluation_id,
            comparison_id=comparison_id,
            model_id=model_id,
            label_ids=label_ids,
            previous_defaults=project.defaults,
            project_version=project.version + 1,
        )
        session.insert(promotion)
        session.update(
            project.model_copy(
                update={
                    "defaults": project.defaults | dict.fromkeys(label_ids, model_id),
                    "version": promotion.project_version,
                }
            )
        )
        return promotion

    def rollback(self, promotion_id: str) -> Project:
        with self.store.transaction() as session:
            promotion = session.get(Promotion, promotion_id)
            project = session.get(Project, promotion.project_id)
            if promotion.reverted or project.version != promotion.project_version:
                raise Conflict("Only the current, unreverted promotion can be rolled back.")
            if any(
                session.get(ModelRecord, model_id).archived
                for model_id in promotion.previous_defaults.values()
            ):
                raise DomainError(
                    "A previous default was deleted. Choose an available default instead."
                )
            project = project.model_copy(
                update={
                    "defaults": promotion.previous_defaults,
                    "version": project.version + 1,
                }
            )
            session.update(project)
            session.update(promotion.model_copy(update={"reverted": True}))
            return project
