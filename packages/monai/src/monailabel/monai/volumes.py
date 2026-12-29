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

"""Shared physical-grid and intensity preprocessing for local scalar-volume recipes."""

from collections.abc import Hashable, Iterable, Sequence
from typing import Any, cast

import numpy as np
import torch
from monai.data.meta_tensor import MetaTensor
from monai.transforms.compose import Compose
from monai.transforms.intensity.dictionary import ScaleIntensityRanged
from monai.transforms.spatial.dictionary import Orientationd, Spacingd

from monailabel.core.errors import DomainError
from monailabel.core.ports import Image, Volume
from monailabel.providers.mask_review import AIR

# A window leaves this percent of a label's intensities outside at either end.
OUTSIDE = 0.5
# How many voxels of a label are read from one volume for the window.
READ = 20_000


def label_window(
    samples: Iterable[tuple[Image, np.ndarray[Any, Any]]], foreground: Sequence[int], seed: int
) -> tuple[float, float] | None:
    """The range of intensities that the labels have in CT training volumes.

    CT scans share one scale of values, so one window serves all of them, and what lies
    outside the labels' range says little about where the labels end. A volume is taken
    to be CT when it holds values as low as air, which other modalities do not store.
    Those have no common scale and get no window.

    The window runs from the lowest label's low end to the highest label's high end, so
    a small label is not lost beside a large one.
    """
    rng = np.random.default_rng(seed)
    inside: dict[int, list[np.ndarray[Any, Any]]] = {label: [] for label in foreground}
    for image, mask in samples:
        if float(image.min()) > AIR:
            return None
        for label, read in inside.items():
            values = image[..., 0][mask == label]
            read.append(rng.choice(values, READ, replace=False) if len(values) > READ else values)
    ends = [
        np.percentile(np.concatenate(read), [OUTSIDE, 100 - OUTSIDE])
        for read in inside.values()
        if sum(len(values) for values in read)
    ]
    if not ends:
        return None
    low, high = float(min(low for low, _ in ends)), float(max(high for _, high in ends))
    return (low, high) if high > low else None


def windowed(image: Image, window: tuple[float, float]) -> Image:
    """An image between 0 and 1: its window's ends, and everything beyond them."""
    low, high = window
    scaled = (np.asarray(image, dtype=np.float32) - low) / (high - low)
    return cast(Image, np.clip(scaled, 0, 1, out=scaled))


def prepare_volume(
    volume: Volume,
    spacing: float,
    window: tuple[float, float] | None,
    mask: np.ndarray[Any, Any] | None = None,
) -> tuple[dict[Hashable, Any], Compose]:
    image = volume.image
    affine = np.asarray(volume.affine, dtype=np.float64)
    if image.ndim != 4 or image.shape[-1] != 1 or not np.isfinite(image).all():
        raise DomainError("Preprocessing expects a finite scalar 3D volume.")
    if (
        affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or abs(np.linalg.det(affine[:3, :3])) < 1e-10
    ):
        raise DomainError("Preprocessing requires valid source voxel-to-world geometry.")
    data: dict[Hashable, Any] = {
        "image": MetaTensor(
            torch.from_numpy(image[..., 0].copy()).unsqueeze(0), affine=torch.from_numpy(affine)
        )
    }
    keys = ["image"]
    if mask is not None:
        if mask.shape != image.shape[:-1]:
            raise DomainError("Training mask geometry differs from the source image.")
        data["label"] = MetaTensor(
            torch.from_numpy(mask.copy()).unsqueeze(0), affine=torch.from_numpy(affine)
        )
        keys.append("label")
    transform = Compose(
        [
            Orientationd(keys, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
            Spacingd(
                keys,
                pixdim=(spacing,) * 3,
                mode=["bilinear"] + (["nearest"] if mask is not None else []),
            ),
        ]
    )
    if window:
        transform = Compose(
            [
                *transform.transforms,
                ScaleIntensityRanged(
                    "image", a_min=window[0], a_max=window[1], b_min=0, b_max=1, clip=True
                ),
            ]
        )
    return cast(dict[Hashable, Any], transform(data)), transform
