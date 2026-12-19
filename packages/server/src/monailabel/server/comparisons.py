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

"""Per-source scores and matched error views from the two existing evaluation passes."""

import io
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from PIL import Image as PILImage

from monailabel.core.models import CaseComparison, Sample
from monailabel.core.ports import IGNORE_LABEL
from monailabel.server.storage import Artifacts


@dataclass
class Counts:
    hits: int = 0
    total: int = 0

    @property
    def dice(self) -> float | None:
        return 2 * self.hits / self.total if self.total else None


@dataclass
class Example:
    index: int
    plane: int | None
    errors: int
    candidate: bytes
    key: str = ""


def thumbnail(reference: np.ndarray, output: np.ndarray, plane: int | None) -> PILImage.Image:
    # Mask-only previews contain no source-image pixels. Pair both models on
    # the same slice, frame or region without resampling the scored masks.
    if plane is not None:
        reference, output = reference[:, :, plane].T, output[:, :, plane].T
    height, width = reference.shape
    scale = max(1, height / 256, width / 256)
    shape = (max(1, round(width / scale)), max(1, round(height / scale)))

    def reduce(values: np.ndarray) -> np.ndarray:
        return np.asarray(
            PILImage.fromarray(values.astype(np.int32)).resize(shape, PILImage.Resampling.NEAREST)
        )

    ref, pred = reduce(reference), reduce(output)
    rgb = np.full((*ref.shape, 3), [24, 35, 46], dtype=np.uint8)
    rgb[(ref > 0) & (pred == ref)] = [59, 190, 158]
    rgb[(ref > 0) & (pred == 0)] = [252, 169, 66]
    rgb[(ref == 0) & (pred > 0)] = [103, 164, 255]
    rgb[(ref > 0) & (pred > 0) & (pred != ref)] = [232, 87, 112]
    rgb[ref == IGNORE_LABEL] = [98, 101, 110]
    return PILImage.fromarray(rgb)


class Comparisons:
    def __init__(self, validation: list[Sample], artifacts: Artifacts):
        self.validation = validation
        self.artifacts = artifacts
        self.counts: dict[tuple[str, bool], Counts] = defaultdict(Counts)
        self.examples: dict[str, Example] = {}

    def add(
        self,
        index: int,
        reference: np.ndarray,
        predicted: np.ndarray,
        labels: list[int],
        *,
        baseline: bool,
    ) -> None:
        asset_id = self.validation[index].asset_id
        counts = self.counts[asset_id, baseline]
        output = np.where((reference != IGNORE_LABEL) & np.isin(predicted, labels), predicted, 0)
        counts.hits += int(np.count_nonzero((reference == output) & (reference > 0)))
        counts.total += int(np.count_nonzero(reference > 0) + np.count_nonzero(output))
        example = self.examples.get(asset_id)
        if baseline:
            if not example or index != example.index:
                return
            right = thumbnail(reference, output, example.plane)
            with PILImage.open(io.BytesIO(example.candidate)) as left:
                pair = PILImage.new("RGB", (left.width * 2 + 2, left.height), "white")
                pair.paste(left)
                pair.paste(right, (left.width + 2, 0))
                stream = io.BytesIO()
                pair.save(stream, format="PNG")
            example.key = self.artifacts.put(stream.getvalue())
            return
        errors = (reference != output) & (reference != IGNORE_LABEL)
        plane = None
        if errors.ndim == 3:
            totals = errors.sum(axis=(0, 1))
            plane = int(np.argmax(totals if totals.any() else (reference > 0).sum(axis=(0, 1))))
        count = int(errors.sum())
        if example and count <= example.errors:
            return
        stream = io.BytesIO()
        thumbnail(reference, output, plane).save(stream, format="PNG")
        self.examples[asset_id] = Example(index, plane, count, stream.getvalue())

    def results(self) -> list[CaseComparison]:
        rows = []
        for asset_id, example in self.examples.items():
            sample = self.validation[example.index]
            rows.append(
                CaseComparison(
                    asset_id=asset_id,
                    revision=sample.revision,
                    candidate_dice=self.counts[asset_id, False].dice,
                    baseline_dice=self.counts[asset_id, True].dice,
                    slice_index=example.plane,
                    frame_index=sample.video_frame.index if sample.video_frame else None,
                    region=sample.image_region,
                    preview_key=example.key,
                )
            )
        return sorted(rows, key=lambda r: r.candidate_dice if r.candidate_dice is not None else 2)
