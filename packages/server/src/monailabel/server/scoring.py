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

"""Native segmentation scores against fixed, reviewed, held-out references.

Automatic models are scored on what they produce unaided. A prompted model is
scored under a recorded prompt protocol that derives one box per structure from
the reference, so a fine-tuned version and its base are measured identically.
"""

from collections.abc import Callable, Iterable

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
    SpatialPrompt,
    Split,
)
from monailabel.core.ports import IGNORE_LABEL, Image, Mask, TrainingMask
from monailabel.providers.sam import MODELS as SAM_MODELS
from monailabel.providers.sam import (
    PROMPT_PROTOCOL,
    WINDOW_PERCENTILES,
    planes,
    tight_box,
    volume_scoring_only,
)
from monailabel.providers.spatial import capabilities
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
            raise DomainError("Evaluation references must cover the model's foreground labels.")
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
        spec = capabilities(model)
        if spec and spec.volume_only and self.planar(project.id, validation):
            # Known from the records alone, so nothing is queued that cannot be scored.
            raise DomainError(volume_scoring_only(model.name))
        return validation

    def planar(self, project_id: str, samples: Iterable[Sample]) -> bool:
        """Whether any sample is a 2D image, region or video frame instead of a volume."""
        kinds = {asset.id: asset.kind for asset in self.store.list(Asset, project_id)}
        return any(
            sample.video_frame is not None
            or sample.image_region is not None
            or kinds.get(sample.asset_id) == "image2d"
            for sample in samples
        )

    def prompt_protocol(self, *models: ModelRecord) -> tuple[str | None, list[float] | None]:
        """The one way every model in a score is prompted, and its fixed volume window."""
        prompted = [model for model in models if self.models.requires_spatial(model)]
        if not prompted:
            return None, None
        for model in models:
            if model not in prompted:
                raise DomainError(
                    f"{prompted[0].name} requires viewer spatial prompts and {model.name} runs "
                    "without them, so their scores are measured differently and cannot be "
                    "compared. "
                    "Compare a fine-tuned version with its base model instead."
                )
            if model.provider not in SAM_MODELS:
                raise DomainError(
                    f"{model.name} requires viewer spatial prompts; "
                    "automatic unprompted evaluation is unavailable."
                )
        windows: set[tuple[float, float]] = set()
        for model in prompted:
            window = model.config.get("intensity_window")
            if isinstance(window, list) and len(window) == 2:
                low, high = window
                if isinstance(low, (int, float)) and isinstance(high, (int, float)):
                    windows.add((float(low), float(high)))
        if len(windows) > 1:
            raise DomainError(
                "These versions were fine-tuned at different intensity windows, so one "
                "prompt protocol cannot score both. Compare each with its base model."
            )
        return PROMPT_PROTOCOL, list(windows.pop()) if windows else None

    @staticmethod
    def describe(protocol: str, window: list[float] | None) -> str:
        low, high = WINDOW_PERCENTILES
        return (
            f"Prompt protocol {protocol}: one tight box around each label of the reference on "
            "each image or slice, no points. Volumes are shown at "
            + (
                f"the fixed intensity window {window[0]:g} to {window[1]:g}."
                if window
                else f"each volume's {low:g} to {high:g} percentile intensity range."
            )
        )

    def _prompted(
        self,
        model: ModelRecord,
        image: Image,
        reference: TrainingMask,
        label_ids: list[int],
        window: list[float] | None,
        check_cancelled: Callable[[], None],
    ) -> Mask:
        """Segment each reference structure from one tight box per 2D image or K slice."""
        spec = capabilities(model)
        if spec and spec.volume_only and image.ndim != 4:
            raise DomainError(volume_scoring_only(model.name))
        provider = self.models.spatial_provider(model)
        predicted = np.zeros(reference.shape, dtype=np.uint8)
        for index, plane in planes(image, window):
            check_cancelled()
            truth = reference if index is None else reference[:, :, index]
            output = predicted if index is None else predicted[:, :, index]
            # Where two structures' masks overlap, the lower label ID keeps the pixel.
            for label in sorted(label_ids):
                box = tight_box(truth == label)
                if box is None:
                    continue
                mask = provider.predict_prompted(
                    plane, label, model, SpatialPrompt(box=box), None, False, lambda _: None
                ).mask
                if mask.shape != truth.shape or not set(np.unique(mask)) <= {0, label}:
                    raise DomainError("The spatial model returned invalid geometry or labels.")
                output[(mask == label) & (output == 0)] = label
        return predicted

    def check_references(
        self,
        validation: list[Sample],
        label_ids: list[int],
        check_cancelled: Callable[[], None] = lambda: None,
    ) -> None:
        """Fail before any prediction when a target has no reviewed reference pixels."""
        missing = set(label_ids)
        with SampleArrays(self.artifacts, validation, [0, *label_ids], check_cancelled) as arrays:
            for _, reference in arrays:
                missing -= {int(value) for value in np.unique(reference)}
                if not missing:
                    return
        raise DomainError("Evaluation must contain reviewed examples of every target label.")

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
        prompt_window: list[float] | None = None,
    ) -> tuple[ModelMetrics, dict[int, float]]:
        model = self.models.for_labels(model, label_ids)
        prompted = self.models.requires_spatial(model)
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
                predicted = (
                    self._prompted(
                        model, image, reference, label_ids, prompt_window, check_cancelled
                    )
                    if prompted
                    else self.models.predict(project, model, image, project.instructions, affine)
                )
                if comparisons is not None:
                    comparisons.add(index, reference, predicted, label_ids, baseline=baseline)
                coverage = reference != IGNORE_LABEL
                for label in label_ids:
                    truth, output = reference == label, (predicted == label) & coverage
                    intersections[label] += int(np.count_nonzero(truth & output))
                    denominators[label] += int(truth.sum() + output.sum())
                    references[label] += int(truth.sum())
        if any(count == 0 for count in references.values()):
            raise DomainError("Evaluation must contain reviewed examples of every target label.")
        dice = {label: 2 * intersections[label] / denominators[label] for label in label_ids}
        iou = {
            label: intersections[label] / (denominators[label] - intersections[label])
            for label in label_ids
        }
        return ModelMetrics(per_class=dice, mean_dice=sum(dice.values()) / len(dice)), iou
