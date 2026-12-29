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

"""Explain the actual prepared sample list without publishing a training plan."""

from collections import Counter

from monailabel.core.evaluation import ModelSplit
from monailabel.core.models import Annotation, Asset, Project, ReviewDecision, Sample, Split
from monailabel.core.work import CaseReadiness, TrainingReadiness
from monailabel.server.evaluation_sets import components, reserved
from monailabel.server.learning_data.cases import LearningCase, cases
from monailabel.server.storage import Session


def describe_run(
    session: Session,
    project: Project,
    learner_id: str,
    required: set[int],
    training: list[Sample],
    validation: list[Sample],
    blocker: str | None,
) -> TrainingReadiness:
    sources = cases(session, project.id)
    decisions = {d.annotation_id: d.verdict for d in session.list(ReviewDecision, project.id)}
    groups, keys = reserved(session, project.id)
    for split in session.list(ModelSplit, project.id):
        if split.learner_id == learner_id:
            groups.update(split.validation_groups)
            keys.update(split.validation_image_keys)
    for source in sources:
        if source.split == Split.VALIDATION:
            groups.add(source.group_id)
            keys.add(source.image_key)
    train = Counter(s.asset_id for s in training)
    valid = Counter(s.asset_id for s in validation)
    predictions = {s.asset_id for s in training if s.label_source == "model_prediction"}
    labels = {label.id: label.name for label in project.labels}

    def reason(source: LearningCase) -> str:
        if source.id in valid:
            return "Accepted held-out reference"
        if source.id in train:
            return (
                "Authorized model prediction" if source.id in predictions else "Accepted coverage"
            )
        if source.group_id in groups or source.image_key in keys:
            return "Reserved for evaluation"
        if not source.annotation_id:
            # A whole slide is submitted by region and never has a submission of its own.
            slide = isinstance(source.source, Asset) and source.source.slide is not None
            return "No accepted region covers the selected labels" if slide else "No submission"
        if isinstance(source.source, Asset):
            annotation = session.get(Annotation, source.annotation_id)
            if not annotation.regions:
                if decisions.get(annotation.id) == "changes_requested":
                    return "Changes requested"
                if decisions.get(annotation.id) != "accepted":
                    return "Awaiting review"
                missing = required.difference(annotation.covered_labels)
                if missing:
                    return "Missing coverage for " + ", ".join(
                        labels.get(i, str(i)) for i in sorted(missing)
                    )
                return (
                    "Run blocked"
                    if blocker
                    else "Outside selected training data or already learned"
                )
        return "Check accepted region or frame coverage and sample filters"

    related = components(sources)
    return TrainingReadiness(
        ready=not blocker,
        blocker=blocker,
        training_groups=sum(any(a.id in train for a in items) for items in related.values()),
        validation_groups=sum(any(a.id in valid for a in items) for items in related.values()),
        cases=[
            CaseReadiness(
                asset_id=a.id,
                name=a.name,
                group_id=a.group_id,
                use="train" if a.id in train else "validation" if a.id in valid else "excluded",
                samples=train[a.id] + valid[a.id],
                reason=reason(a),
            )
            for a in sources
        ],
    )
