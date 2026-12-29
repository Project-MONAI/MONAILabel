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

"""Preview and run reproducible case selection and independent mask comparisons."""

import hashlib
import json
import random
from dataclasses import dataclass, field

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import (
    Annotation,
    Job,
    ModelRecord,
    Project,
    SelectionRequest,
    WorkItem,
)
from monailabel.core.text import counted
from monailabel.core.work import AgentPlan, AgentRequest
from monailabel.providers.vision import VISION_PROVIDERS
from monailabel.server import acquisition, first_annotation
from monailabel.server.first_annotation import FirstPlan
from monailabel.server.jobs import JobContext, Jobs, Outcome
from monailabel.server.labels import with_labels
from monailabel.server.models import Models
from monailabel.server.selection_pool import Pool, pool
from monailabel.server.storage import Artifacts, Session, Store


def remote_model(model: ModelRecord) -> bool:
    return model.provider in {*VISION_PROVIDERS, "http-mask", "huggingface"}


@dataclass
class SelectionPlan:
    project: Project
    request: AgentRequest
    source: Pool
    models: list[ModelRecord]
    targets: dict[int, str]
    preview: AgentPlan
    preparer_id: str | None = None
    # Every eligible case before selection and limits: id -> (revision, image).
    candidates: dict[str, tuple[int, str]] = field(default_factory=dict)
    # Set when a hosted vision model helps make the first mask of each case.
    first: FirstPlan | None = None

    def guard(self, session: Session) -> None:
        current = plan(session, self.project.id, self.request, self.preparer_id)
        if current.preview.fingerprint != self.preview.fingerprint:
            raise Conflict("Eligible cases or model settings changed. Preview the plan again.")

    def surviving(self, session: Session) -> set[str]:
        """Cases still eligible when a run finishes; unrelated project changes keep the run."""
        current = plan(
            session,
            self.project.id,
            self.request.model_copy(update={"asset_ids": []}),
            self.preparer_id,
        )
        if [(m.id, m.version, m.state_key) for m in current.models] != [
            (m.id, m.version, m.state_key) for m in self.models
        ] or current.targets != self.targets:
            raise Conflict("Eligible cases or model settings changed. Preview the plan again.")
        return {k for k, v in self.candidates.items() if current.candidates.get(k) == v}


def plan(
    session: Session, project_id: str, request: AgentRequest, preparer_id: str | None = None
) -> SelectionPlan:
    project = session.get(Project, project_id)
    opts = request.options
    compare = request.task == "compare"
    ranking = request.task == "rank"
    if request.first and request.task != "prepare":
        raise DomainError(first_annotation.PREPARE_ONLY)
    n_models = (
        1
        if not ranking or opts.strategy == "entropy"
        else 2
        if opts.strategy in acquisition.PAIR_METHODS
        else 0
    )
    if len(opts.model_ids) != n_models or len(set(opts.model_ids)) != n_models:
        raise DomainError(f"This task needs {n_models} distinct automatic models.")
    models = [session.get(ModelRecord, k) for k in opts.model_ids]
    source = pool(session, project_id, opts, compare=compare, preparer_id=preparer_id)
    if request.targets and request.task != "prepare":
        raise DomainError("Only Generate masks names the labels it segments.")
    # A run that names its labels is planned as if the project had them all. The ones
    # it lacks are added when the run is confirmed, and saved nowhere before that.
    project, named, added = with_labels(project, request.targets)
    if 0 in named:
        raise DomainError("Background is what no label covers. Name the labels to segment.")
    labels = {x.id: x.name for x in project.labels if x.id}
    supported = set(labels)
    for model in models:
        if Models.requires_spatial(model):
            raise DomainError("This model needs viewer prompts. Choose an automatic model.")
        supported &= Models.supported_labels(project, model)
    ids = [*opts.label_ids, *(i for i in named if i not in opts.label_ids)] or sorted(supported)
    # A model segments what it was trained on, and a name beyond that is said by name.
    if named and (beyond := [labels[i] for i in named if i not in supported]):
        raise DomainError(
            f"{' and '.join(m.name for m in models)} cannot segment: {', '.join(beyond)}."
        )
    if request.task == "prepare" and models and not ids:
        raise DomainError(
            f"Name the labels for {models[0].name} to segment. "
            "This project has no label of its own that it segments."
        )
    if len(ids) != len(set(ids)) or not set(ids) <= supported or (models and not ids):
        raise DomainError("Choose labels that every selected model segments.")
    if (
        ranking
        and opts.strategy == "entropy"
        and (models[0].provider != "monai-unet" or not models[0].state_key)
    ):
        raise DomainError("Regional entropy requires a trained MONAI U-Net.")
    targets = {i: labels[i] for i in ids}
    eligible = {}
    for asset in source.assets:
        # A first annotation shows a volume slice by slice, so the hosted model that
        # reads one image at a time takes volumes there and nothing else.
        if (
            asset.kind != "volume3d"
            if request.first
            else any(
                (Models.requires_3d(m) and asset.kind != "volume3d")
                or (Models.requires_2d(m) and asset.kind != "image2d")
                for m in models
            )
        ):
            source.excluded["Incompatible dimensions"] += 1
        elif (
            compare
            and asset.annotation_id
            and not set(ids) <= set(session.get(Annotation, asset.annotation_id).covered_labels)
        ):
            source.excluded["Missing target coverage"] += 1
        else:
            eligible[asset.id] = asset
    if request.asset_ids:
        if (
            len(set(request.asset_ids)) != len(request.asset_ids)
            or not set(request.asset_ids) <= eligible.keys()
        ):
            raise Conflict("The selected cases are no longer eligible. Refresh and try again.")
        if len(request.asset_ids) > opts.limit and not ranking:
            raise DomainError("Raise the case limit to include all selected cases.")
        source.assets = [eligible[k] for k in request.asset_ids]
    else:
        source.assets = list(eligible.values())
    count = len(source.assets)
    source.groups = {a.id: source.groups[a.id] for a in source.assets}
    groups = len(set(source.groups.values()))
    limit = min(opts.limit, groups if ranking else count)
    if not ranking:
        source.assets = source.assets[:limit]
    remote = [m.name for m in models if remote_model(m)]
    first = (
        first_annotation.plan(session, project, request.first, models[0], ids, source.assets)
        if request.first
        else None
    )
    identity = [
        project.id,
        project.version,
        request.model_dump(mode="json"),
        [(m.id, m.version, m.state_key) for m in models],
        [(a.id, a.revision, a.image_key, source.groups[a.id]) for a in source.assets],
        [(a.id, a.revision, t) for a, t in source.timings],
        source.accepted,
    ]
    if first:
        identity.append(first.identity)
    preview = AgentPlan(
        fingerprint=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        eligible=count,
        groups=groups,
        limit=limit,
        predictions=len(source.assets) * len(models),
        remote_models=remote,
        targets=list(targets.values()) if models else [],
        excluded=dict(source.excluded),
        timed_cases=len(source.timings),
        added=added,
        first=first.preview if first else None,
    )
    return SelectionPlan(
        project,
        request,
        source,
        [Models.for_labels(m, ids) for m in models],
        targets,
        preview,
        preparer_id,
        {a.id: (a.revision, a.image_key) for a in eligible.values()},
        first,
    )


class Selection:
    def __init__(self, store: Store, artifacts: Artifacts, models: Models, jobs: Jobs):
        self.store, self.artifacts, self.models, self.jobs = store, artifacts, models, jobs

    def preview(
        self, project_id: str, request: AgentRequest, *, preparer_id: str | None = None
    ) -> SelectionPlan:
        with self.store.transaction() as session:
            result = plan(session, project_id, request, preparer_id)
        for model in result.models:
            if not self.models.configured(model):
                raise DomainError(f"{model.name} needs configuration before it can run.")
        return result

    def select(self, project_id: str, request: SelectionRequest) -> Job:
        prepared = self.preview(project_id, AgentRequest(task="rank", options=request))
        if prepared.preview.remote_models:
            raise DomainError(
                "Review the remote models and confirm processing through the agent preview."
            )
        return self.start(prepared)

    def start(
        self, prepared: SelectionPlan, key: str | None = None, *, user_id: str | None = None
    ) -> Job:
        """`user_id` is the account that confirmed the plan, kept with the job."""
        request, project, source = prepared.request, prepared.project, prepared.source
        opts = request.options
        compare = request.task == "compare"
        method = "compare" if compare else opts.strategy
        labels = prepared.targets
        models = prepared.models

        def work(context: JobContext) -> Outcome:
            rng = random.Random(opts.seed)
            items: list[WorkItem] = []
            vectors = []
            uncertainties = []
            for n, asset in enumerate(source.assets):
                context.progress(n / len(source.assets), f"Case {n + 1} of {len(source.assets)}")
                item = WorkItem(
                    asset_id=asset.id, revision=asset.revision, score=rng.random(), reason="random"
                )
                if method != "random":
                    image = self.artifacts.array(asset.image_key)
                    if method in acquisition.FEATURE_METHODS:
                        vectors.append(acquisition.descriptor(image))
                    if method == "entropy":
                        uncertainties.append(
                            self.models.regional_entropy(models[0], image, asset.affine)
                        )
                    elif models:
                        first = self.models.predict(project, models[0], image, affine=asset.affine)
                        context.check_cancelled()
                        if compare:
                            assert asset.annotation_id
                            second = self.artifacts.array(
                                self.store.get(Annotation, asset.annotation_id).mask_key
                            )
                        else:
                            second = self.models.predict(
                                project, models[1], image, affine=asset.affine
                            )
                        item = acquisition.disagreement(
                            asset, first, second, labels, whole=method == "disagreement"
                        )
                        if method == "cost":
                            item = item.model_copy(
                                update={
                                    "estimated_seconds": acquisition.estimate_time(
                                        asset, source.timings
                                    )
                                }
                            )
                items.append(item)
            # Work elsewhere in the project must not discard a finished run. Changed models
            # or targets still do; cases that stopped being eligible are left out.
            with self.store.transaction() as session:
                eligible = prepared.surviving(session)
            kept = [n for n, item in enumerate(items) if item.asset_id in eligible]
            if items and not kept:
                raise Conflict("Eligible cases or model settings changed. Preview the plan again.")
            if len(kept) < len(items):
                left = len(items) - len(kept)
                context.log(
                    f"Left out {counted(left, 'case')} that "
                    f"{'is' if left == 1 else 'are'} no longer eligible."
                )
                items = [items[n] for n in kept]
                vectors = [vectors[n] for n in kept] if vectors else vectors
                uncertainties = [uncertainties[n] for n in kept] if uncertainties else uncertainties
            if compare:
                selected = sorted(items, key=lambda item: -item.score)
            elif method == "entropy":
                selected = acquisition.scheduled_entropy(
                    opts, items, source.groups, uncertainties, source.accepted, labels
                )
            else:
                selected = acquisition.choose(opts, items, source.groups, vectors)
            return Outcome(
                {"items": [r.model_dump(mode="json", exclude_none=True) for r in selected]}
            )

        return self.jobs.submit(
            "second_read" if compare else "select",
            project.id,
            opts.model_dump(mode="json")
            | {
                "asset_ids": [a.id for a in source.assets],
                "model_versions": {m.id: m.version for m in models},
                "plan": prepared.preview.model_dump(mode="json"),
            },
            work,
            key,
            guard=prepared.guard,
            user_id=user_id,
        )
