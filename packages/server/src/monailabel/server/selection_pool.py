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

"""Select independent source groups without exposing private work or evaluation data."""

from collections import Counter
from dataclasses import dataclass, field

from monailabel.core.errors import DomainError
from monailabel.core.evaluation import ModelSplit
from monailabel.core.inspection import Correction, ReadingPair
from monailabel.core.models import (
    TERMINAL_STATUSES,
    Annotation,
    Asset,
    Job,
    Learner,
    Membership,
    ModelRecord,
    Proposal,
    ReviewDecision,
    SelectionRequest,
    Split,
)
from monailabel.core.work import Assignment
from monailabel.server.evaluation_sets import components, reserved
from monailabel.server.learning_data.cases import cases
from monailabel.server.storage import Session, referenced_assets


@dataclass
class Pool:
    assets: list[Asset] = field(default_factory=list)
    groups: dict[str, str] = field(default_factory=dict)
    excluded: Counter[str] = field(default_factory=Counter)
    timings: list[tuple[Asset, int]] = field(default_factory=list)
    accepted: int = 0


def pool(
    session: Session,
    project_id: str,
    options: SelectionRequest,
    *,
    compare: bool = False,
    current_job_id: str | None = None,
    preparer_id: str | None = None,
    selected_proposals: frozenset[str] = frozenset(),
) -> Pool:
    from monailabel.server.drafts import MaskDraft

    learner_ids = set()
    if options.learner_id:
        learner = session.get(Learner, options.learner_id)
        if learner.project_id != project_id or learner.archived:
            raise DomainError("Choose an active training setup in this project.")
        learner_ids.add(learner.id)
    for identifier in options.model_ids:
        model = session.get(ModelRecord, identifier)
        if model.project_id != project_id or model.archived:
            raise DomainError("Choose active models from this project.")
        if model.learner_id:
            learner_ids.add(model.learner_id)
    groups, keys = reserved(session, project_id)
    for split in session.list(ModelSplit, project_id):
        if split.learner_id in learner_ids:
            groups.update(split.validation_groups)
            keys.update(split.validation_image_keys)
    own = (
        {m.id for m in session.list(Membership, project_id) if m.user_id == preparer_id}
        if preparer_id
        else set()
    )
    assignments = [a for a in session.list(Assignment, project_id) if a.task == "annotate"]
    assigned = {a.asset_id for a in assignments if a.membership_id in own}
    busy = {a.asset_id for a in assignments if a.membership_id not in own}
    busy.update(
        d.asset_id
        for d in session.list(MaskDraft, project_id)
        if not (
            d.user_id == preparer_id
            and d.mode == "annotation"
            and d.proposal_id in selected_proposals
        )
    )
    busy.update(
        p.asset_id
        for p in session.list(ReadingPair, project_id)
        if not p.cancelled and not p.annotation_id
    )
    busy.update(
        p.asset_id
        for p in session.list(Proposal, project_id)
        if p.status == "pending" and p.id not in selected_proposals
    )
    for job in session.list(Job, project_id):
        if (
            job.id != current_job_id
            and job.status not in TERMINAL_STATUSES
            and job.kind in {"annotate", "batch_annotate"}
        ):
            busy.update(referenced_assets(job.request))
    decisions = {d.annotation_id: d.verdict for d in session.list(ReviewDecision, project_id)}
    times = {
        c.annotation_id: c.active_seconds
        for c in session.list(Correction, project_id)
        if options.strategy == "cost"
        and c.active_seconds > 0
        # The time on a mask that began as no model's proposal, such as one drawn from
        # nothing, is time at work. It does not say what correcting a model's mask takes.
        and c.proposal_id
        and decisions.get(c.annotation_id) == "accepted"
        and (not options.label_ids or set(c.changes).intersection(options.label_ids))
    }
    result = Pool()
    for group, sources in components(cases(session, project_id)).items():
        held = any(
            s.split == Split.VALIDATION or s.group_id in groups or s.image_key in keys
            for s in sources
        )
        annotated = {s.image_key for s in sources if s.annotation_id}
        active = {s.image_key for s in sources if s.id in busy}
        seen: set[str] = set()
        for source in sources:
            a = source.source
            if not isinstance(a, Asset) or options.kind and a.kind != options.kind:
                continue
            if a.slide:
                # Ranking and batch annotation read whole images.
                result.excluded["Whole slide"] += 1
                continue
            if held:
                result.excluded["Held out"] += 1
                continue
            if a.annotation_id and decisions.get(a.annotation_id) == "accepted":
                result.accepted += 1
                if a.annotation_id in times:
                    result.timings.append((a, times[a.annotation_id]))
            if compare:
                if not a.annotation_id or session.get(Annotation, a.annotation_id).regions:
                    result.excluded["No whole-image submission"] += 1
                    continue
            # A percentage evaluation set marks its other cases as training; held-out
            # cases were excluded above, so unlabelled training cases still need work.
            elif a.image_key in annotated:
                result.excluded["Submitted or outside pool"] += 1
                continue
            elif a.image_key in active:
                result.excluded["Work in progress"] += 1
                continue
            if a.image_key in seen:
                result.excluded["Duplicate image"] += 1
                continue
            seen.add(a.image_key)
            result.groups[a.id] = group
            result.assets.append(a)
    result.assets.sort(key=lambda a: (a.id not in assigned, a.created_at, a.id))
    return result
