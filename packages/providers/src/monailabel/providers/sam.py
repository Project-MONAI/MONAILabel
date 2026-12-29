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

"""Pinned local SAM capabilities and provenance; no tensor-framework imports.

Scoring a prompted model needs prompts. `box-v1` derives them from the accepted
reference so that a fine-tuned version and its base are measured identically.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from monailabel.core.errors import DomainError

# One inclusive box around each reference structure on each 2D image or K slice.
# No points and no jitter; the box is the only thing taken from the reference.
PROMPT_PROTOCOL = "box-v1"
# Volumes without a fixed window are displayed between these percentiles of all voxels.
WINDOW_PERCENTILES = (0.5, 99.5)


@dataclass(frozen=True)
class SamModel:
    name: str
    repository: str
    revision: str
    filename: str
    checksum: str
    size: int
    volume: bool


MODELS = {
    "sam2": SamModel(
        "SAM 2.1",
        "facebook/sam2.1-hiera-tiny",
        "de431c4043854a71d8101e17995dfe596bf101a5",
        "sam2.1_hiera_tiny.pt",
        "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
        156008466,
        False,
    ),
    "medsam2": SamModel(
        "MedSAM2",
        "wanglab/MedSAM2",
        "e4a6f35edd7e091619cbc0750f462f1574e23955",
        "MedSAM2_latest.pt",
        "c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060",
        156040129,
        True,
    ),
}


def propagation_refusal(provider: str, name: str) -> str:
    """Why a fine-tuned version does not propagate, and which model does."""
    return (
        f"{name} is a fine-tuned version and segments one image, region, frame or slice "
        f"at a time. Use {MODELS[provider].name} to propagate through a volume or video."
    )


# Said before a run is queued and again by the trainer, which sees the arrays themselves.
VOLUME_TRAINING_ONLY = (
    "This model reads medical volumes. Fine-tune SAM 2.1 on 2D images, regions and video frames."
)


def volume_scoring_only(name: str) -> str:
    """Why a volume-only model cannot be scored on 2D references."""
    return f"{name} reads medical volumes; these cases are 2D images."


def display_window(
    volume: np.ndarray[Any, Any], window: list[float] | tuple[float, float] | None
) -> tuple[float, float]:
    """The intensity range shown to the model: a fixed window, else the volume's percentiles."""
    if window is not None:
        return float(window[0]), float(window[1])
    low, high = (float(value) for value in np.percentile(volume, WINDOW_PERCENTILES))
    return low, high if high > low else low + 1


def windowed(
    plane: np.ndarray[Any, Any], low: float, high: float
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """A slice in [0, 1] at a display window, as the viewer sends a selected slice."""
    scaled = (plane.astype(np.float32) - low) / (high - low)
    return np.asarray(np.clip(scaled, 0, 1), dtype=np.float32)


def planes(
    image: np.ndarray[Any, Any], window: list[float] | tuple[float, float] | None
) -> Iterator[tuple[int | None, np.ndarray[Any, np.dtype[np.float32]]]]:
    """Yield the 2D images a prompt applies to: the image itself, or a volume's K slices."""
    if image.ndim == 3:
        yield None, np.asarray(image, dtype=np.float32)
        return
    if image.ndim != 4 or image.shape[-1] != 1:
        raise DomainError("Prompted models read 2D images or single-channel volumes.")
    low, high = display_window(image, window)
    for index in range(image.shape[2]):
        yield index, windowed(image[:, :, index], low, high)


def tight_box(target: np.ndarray[Any, np.dtype[np.bool_]]) -> list[list[float]] | None:
    """Inclusive `[[row, column], [row, column]]` corners of a 2D structure; None when absent."""
    rows, columns = np.nonzero(target)
    if not len(rows):
        return None
    return [
        [float(rows.min()), float(columns.min())],
        [float(rows.max()), float(columns.max())],
    ]
