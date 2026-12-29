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

"""Small execution ports; implementations own their framework and vendor details."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from monailabel.core.first_annotation import SliceLocation
from monailabel.core.label_work import SliceAdvice
from monailabel.core.models import (
    ClassificationObject,
    Label,
    ModelRecord,
    ObjectClassification,
    SliceScope,
    SpatialPrompt,
    TrainingMode,
)
from monailabel.core.video import ToolDetection, TrackingLoss, VideoKeyframe

Image = NDArray[np.float32]
Mask = NDArray[np.uint8]
# Signed training masks reserve -1 for pixels outside accepted coverage.
TrainingMask = Mask | NDArray[np.int16]
IGNORE_LABEL = -1
Progress = Callable[[float], None]


@dataclass(frozen=True)
class TrainingProgress:
    """Optional training messages alongside the existing numeric progress callback."""

    update: Progress
    message: Callable[[str], None]

    def __call__(self, value: float) -> None:
        self.update(value)


def training_message(progress: Progress, message: str) -> None:
    if isinstance(progress, TrainingProgress):
        progress.message(message)


@dataclass(frozen=True)
class Prediction:
    mask: Mask


@runtime_checkable
class EntropyProvider(Protocol):
    """Peak regional entropy and optional source K plane per class. Zero is the global score."""

    def regional_entropy(
        self, image: Image, affine: list[list[float]] | None, model: ModelRecord
    ) -> dict[int, tuple[float, int | None]]: ...


class Segmenter(Protocol):
    def predict(
        self, image: Image, labels: list[Label], prompt: str, model: ModelRecord
    ) -> Prediction: ...


class PromptedSegmenter(Protocol):
    def predict_prompted(
        self,
        image: Image,
        label_id: int,
        model: ModelRecord,
        spatial: SpatialPrompt,
        plane: SliceScope | None,
        full_volume: bool,
        progress: Progress,
    ) -> Prediction: ...


class Trainer(Protocol):
    def train(
        self,
        samples: Iterable[tuple[Image, TrainingMask]],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
    ) -> dict[str, JsonValue]: ...


@dataclass(frozen=True)
class Volume:
    image: Image
    affine: list[list[float]]


@dataclass(frozen=True)
class TrainingVolume:
    volume: Volume
    mask: TrainingMask


@runtime_checkable
class VolumeSegmenter(Protocol):
    def predict_volume(
        self, volume: Volume, labels: list[Label], prompt: str, model: ModelRecord
    ) -> Prediction: ...


@runtime_checkable
class VolumeTrainer(Protocol):
    def train_volumes(
        self,
        samples: Iterable[TrainingVolume],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
    ) -> dict[str, JsonValue]: ...


class Classifier(Protocol):
    def classify(
        self,
        image: Image,
        objects: list[ClassificationObject],
        categories: list[str],
        prompt: str,
        model: ModelRecord,
    ) -> list[ObjectClassification]: ...


class BinaryArtifacts(Protocol):
    """A provider can persist checkpoints without knowing their storage location."""

    def put(self, content: bytes, suffix: str = "bin") -> str: ...

    def read(self, key: str) -> bytes: ...


@dataclass(frozen=True)
class VideoTrackingResult:
    keyframes: list[VideoKeyframe]
    # Lossless PNG masks on the original source grid, keyed by frame number.
    masks: dict[int, bytes]
    warnings: list[str]
    # Set when the tracker stopped early; `keyframes` then ends on the last frame with the
    # target. A tracker that leaves it unset reports absence through outside keyframes.
    loss: TrackingLoss | None = None


class VideoTracker(Protocol):
    def track(
        self,
        source: "Path",
        width: int,
        height: int,
        seed: VideoKeyframe,
        frame_count: int,
        progress: Progress,
        output: str = "box",
        seed_mask: bytes | None = None,
    ) -> VideoTrackingResult: ...


class ToolDetector(Protocol):
    def locate(
        self, image: Image, label: Label, prompt: str, model: ModelRecord
    ) -> ToolDetection: ...


@dataclass(frozen=True)
class MaskSlice:
    """One 2D picture of a generated mask: a 2D image, or one slice of a volume."""

    # `H×W×C`. A 2D image is in [0, 1]; a volume slice keeps its source intensities.
    image: Image
    # `H×W`: the pixels of one label on this picture.
    mask: NDArray[np.bool_]
    # First row, first column, last row and last column, all inclusive, of that label in
    # the whole case as this picture is laid out. The label on this picture lies inside.
    box: tuple[int, int, int, int]
    volume: bool = False
    # How a volume slice is laid out, when the volume's geometry says so.
    layout: str = ""
    # The intensities a volume slice is shown between, when it has to be shown as an
    # earlier picture of it was. None: chosen from the label on this picture.
    window: tuple[float, float] | None = None


class MaskReviewer(Protocol):
    """Gives advice on one outlined picture. It never changes or approves a mask."""

    def review(
        self, view: MaskSlice, label: Label, prompt: str, model: ModelRecord
    ) -> SliceAdvice: ...


class LabelLocator(Protocol):
    """Says where one label lies on one slice. Its box only ever prompts a local model."""

    def locate(
        self,
        picture: Image,
        label: Label,
        prompt: str,
        model: ModelRecord,
        *,
        layout: str = "",
        traced: bool = False,
    ) -> SliceLocation: ...
