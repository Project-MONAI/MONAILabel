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

"""New label chooses the run settings of the U-Net setup it creates from the volumes."""

import numpy as np
import pytest

from monailabel.core.models import Asset
from monailabel.monai.config import UNetConfig
from monailabel.server.label_training import LONGER, run_settings, said


def volume(shape, voxel, affine=True):
    matrix = np.diag([*voxel, 1.0])
    # A rotated grid has the same voxel sizes; they are read from the columns.
    matrix[:3, :3] = matrix[:3, :3] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    return Asset(
        project_id="p",
        name="case.nii.gz",
        group_id="g",
        kind="volume3d",
        split="pool",
        image_key="0" * 64 + ".npy",
        spatial_shape=list(shape),
        affine=matrix.tolist() if affine else None,
    )


@pytest.mark.parametrize(
    "volumes,expected",
    [
        # Abdominal CT, 512 voxels of 0.8 mm: 410 mm across, resampled to 2 mm.
        ([volume((512, 512, 90), (0.8, 0.8, 5))], {"spacing": 2.0, "patch_size": 96}),
        # A wider scan at 0.98 mm is 502 mm across and gets the same.
        ([volume((512, 512, 55), (0.98, 0.98, 5))], {"spacing": 2.0, "patch_size": 96}),
        # A head CT, 512 voxels of 0.45 mm: 230 mm across, resampled to 1 mm.
        ([volume((512, 512, 160), (0.45, 0.45, 1))], {"spacing": 1.0, "patch_size": 96}),
        # A long scan stays within the recipe's coarsest spacing.
        ([volume((512, 512, 900), (1.2, 1.2, 2))], {"spacing": 4.0, "patch_size": 96}),
        # Small volumes keep their own grid: a hippocampus crop and a brain MRI.
        ([volume((35, 51, 35), (1, 1, 1))], {}),
        ([volume((240, 240, 155), (1, 1, 1))], {}),
        # Without geometry, or with no volume yet, nothing is resampled.
        ([volume((512, 512, 90), (0.8, 0.8, 5), affine=False)], {}),
        ([], {}),
    ],
)
def test_wide_volumes_are_resampled_and_small_ones_keep_their_grid(volumes, expected):
    settings = run_settings(volumes)
    assert settings == LONGER | expected
    # Whatever is chosen is something the recipe accepts.
    UNetConfig.model_validate(settings | {"pieces": "as-trained"})


def test_the_typical_volume_decides_and_not_one_odd_case():
    wide, small = volume((512, 512, 90), (0.8, 0.8, 5)), volume((64, 64, 40), (1, 1, 1))
    assert "spacing" in run_settings([wide, wide, small])
    assert "spacing" not in run_settings([wide, small, small])


def test_a_preview_states_the_run_settings_in_words():
    assert said(run_settings([volume((512, 512, 90), (0.8, 0.8, 5))])) == (
        "50 epochs of 100 steps on crops of 96 voxels, resampled to 2 mm"
    )
    assert said(run_settings([])) == "50 epochs of 100 steps"
    # A setup made before these settings existed says what it really runs with.
    stored = UNetConfig(pieces="as-trained").model_dump(mode="json")
    assert said(stored) == "20 epochs of 32 steps on crops of 64 voxels"
    assert said({"spacing": 1.5, "patch_size": 80, "epochs": 5, "steps_per_epoch": 7}) == (
        "5 epochs of 7 steps on crops of 80 voxels, resampled to 1.5 mm"
    )
