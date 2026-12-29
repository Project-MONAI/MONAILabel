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

"""The run settings New label gives the U-Net training setup it creates.

The recipe's own defaults are a quick trial: 640 steps on crops of 64 voxels of the
source grid. On a CT of a body region such a crop covers a few centimetres, and a network
trained that way on 12 spleen volumes found almost nothing in held-out cases. New label
starts a training from its dialog, with no place to choose run settings, so it sets them.
"""

import math
from collections.abc import Iterable
from statistics import median

import numpy as np
from pydantic import JsonValue

from monailabel.core.models import Asset

# Enough steps for a first version from a few cases; a few minutes on one GPU.
LONGER: dict[str, JsonValue] = {"epochs": 50, "steps_per_epoch": 100, "batch_size": 2}
# A volume longer than this many voxels is resampled until its longest side is about this
# long, so that one crop covers more than a third of it.
LONGEST = 256
CROP = 96


def side(asset: Asset) -> tuple[int, float] | None:
    """The longest side of a volume, in voxels and in millimetres, if its geometry is known."""
    if asset.affine is None or len(asset.spatial_shape) != 3:
        return None
    sizes = np.linalg.norm(np.asarray(asset.affine, dtype=np.float64)[:3, :3], axis=0)
    if not np.isfinite(sizes).all() or not sizes.all():
        return None
    return max(asset.spatial_shape), float(
        max(n * s for n, s in zip(asset.spatial_shape, sizes, strict=True))
    )


def run_settings(assets: Iterable[Asset]) -> dict[str, JsonValue]:
    """Run settings for a U-Net of these volumes; each is a default the manager can change."""
    sides = [found for asset in assets if (found := side(asset))]
    if not sides or median(voxels for voxels, _ in sides) <= LONGEST:
        return dict(LONGER)
    # In steps of half a millimetre, within what the recipe accepts.
    spacing = math.ceil(median(mm for _, mm in sides) / LONGEST * 2) / 2
    return {**LONGER, "spacing": min(4.0, max(0.5, spacing)), "patch_size": CROP}


def said(config: dict[str, JsonValue]) -> str:
    """The run settings of a U-Net setup in words, as a preview states them."""
    epochs, steps = config.get("epochs"), config.get("steps_per_epoch")
    text = "of the recipe's length"
    if isinstance(epochs, int) and isinstance(steps, int):
        text = (
            f"{epochs} epoch{'' if epochs == 1 else 's'} of {steps} step{'' if steps == 1 else 's'}"
        )
    if crop := config.get("patch_size"):
        text += f" on crops of {crop} voxels"
    spacing = config.get("spacing")
    if isinstance(spacing, int | float):
        text += f", resampled to {spacing:g} mm"
    return text
