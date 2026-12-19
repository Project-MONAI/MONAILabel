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

"""Native segmentation scores against fixed, reviewed, held-out references."""

from collections.abc import Callable

import numpy as np

from monailabel.core.errors import DomainError
from monailabel.core.evaluation import EvaluationSetVersion
from monailabel.core.models import (
    Asset,
    ModelMetrics,
    ModelRecord,
    Project,
    Sample,
    Snapshot,
    Split,
)
from monailabel.core.ports import IGNORE_LABEL
from monailabel.server.comparisons import Comparisons
from monailabel.server.learning_data.arrays import SampleArrays
from monailabel.server.lineage import training_identity
from monailabel.server.models import Models
from monailabel.server.storage import Artifacts, Store
from monailabel.totalsegmentator.catalog import MODELS as TOTAL_MODELS


class ValidationScorer:
    def __init__(self, store: Store, artifacts: Artifacts, models: Models):
        self.store, self.artifacts, self.models = store, artifacts, models

    def samples(
        self,
        project: Project,
        model: ModelRecord,
        snapshot: Snapshot | EvaluationSetVersion,
        label_ids: list[int],
    ) -> list[Sample]:
        if (
            snapshot.project_id != project.id
            or snapshot.protocol_version != project.protocol_version
        ):
            raise DomainError("Evaluation references must match this project's protocol.")
        if not label_ids or not set(label_ids) <= {
            label.id for label in snapshot.labels if label.id
        }:
            raise DomainError("Evaluation references must cover the model's foreground structures.")
        validation = [s for s in snapshot.samples if s.split == Split.VALIDATION]
        if not validation:
            raise DomainError(
                "No held-out cases were saved for this run. Choose an independent evaluation set.",
                code="missing_references",
            )
        if any(s.label_source != "reviewed" or not s.decision_id for s in validation):
            raise DomainError("Evaluation requires accepted reference annotations.")
        if model.provider in TOTAL_MODELS and any(
            s.group_id.startswith(("totalsegmentator:", "totalsegmentator-mr:")) for s in validation
        ):
            raise DomainError(
                "TotalSegmentator sample collections include upstream development data. "
                "Use an independent dataset to evaluate this pretrained model or its descendants."
            )
        used_groups, used_images = training_identity(self.store, model)
        if any(s.group_id in used_groups or s.image_key in used_images for s in validation):
            raise DomainError("Evaluation source groups overlap model training lineage.")
        return validation

    def score(
        self,
        project: Project,
        model: ModelRecord,
        validation: list[Sample],
        label_ids: list[int],
        progress: Callable[[int, int], None],
        check_cancelled: Callable[[], None] = lambda: None,
        *,
        comparisons: Comparisons | None = None,
        baseline: bool = False,
    ) -> tuple[ModelMetrics, dict[int, float]]:
        model = self.models.for_labels(model, label_ids)
        intersections = {label: 0 for label in label_ids}
        denominators = {label: 0 for label in label_ids}
        references = {label: 0 for label in label_ids}
        with SampleArrays(self.artifacts, validation, [0, *label_ids], check_cancelled) as arrays:
            for index, (sample, (image, reference)) in enumerate(
                zip(validation, arrays, strict=True)
            ):
                progress(index, len(validation))
                affine = sample.affine
                if affine is None and sample.video_frame is None and sample.image_region is None:
                    affine = self.store.get(Asset, sample.asset_id).affine
                predicted = self.models.predict(project, model, image, project.instructions, affine)
                if comparisons is not None:
                    comparisons.add(index, reference, predicted, label_ids, baseline=baseline)
                coverage = reference != IGNORE_LABEL
                for label in label_ids:
                    truth, output = reference == label, (predicted == label) & coverage
                    intersections[label] += int(np.count_nonzero(truth & output))
                    denominators[label] += int(truth.sum() + output.sum())
                    references[label] += int(truth.sum())
        if any(count == 0 for count in references.values()):
            raise DomainError(
                "Evaluation must contain reviewed examples of every target structure."
            )
        dice = {label: 2 * intersections[label] / denominators[label] for label in label_ids}
        iou = {
            label: intersections[label] / (denominators[label] - intersections[label])
            for label in label_ids
        }
        return ModelMetrics(per_class=dice, mean_dice=sum(dice.values()) / len(dice)), iou
