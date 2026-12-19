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

"""Synthetic fixtures for repeatable workflow checks; never claimed to be clinical data."""

import base64

import numpy as np

from monailabel.core.colors import normalize
from monailabel.core.geometry import label_counts
from monailabel.core.models import (
    Asset,
    ImageImport,
    Label,
    Project,
    ProjectCreate,
    Proposal,
    Split,
)
from monailabel.core.ports import Mask
from monailabel.server.data import Datasets, nifti_bytes
from monailabel.server.storage import Artifacts, Store

DEMO_STRUCTURES = (
    Label(id=1, name="Structure A", color="#32d6bb"),
    Label(id=2, name="Structure B", color="#f6ad55"),
)


def imported_coverage(
    project: Project, asset: Asset, coverage: list[int], mask: Mask, proposal: Proposal | None
) -> list[int]:
    """Exclude unused practice targets from a viewer's blanket submission on an import."""
    practice = {label.id for label in project.labels if label in DEMO_STRUCTURES}
    if not practice or not set(coverage) - practice - {0}:
        return coverage
    practice.difference_update(
        label.id for label in DEMO_STRUCTURES if normalize(label.name) in asset.source_labels
    )
    if proposal:
        practice.difference_update(proposal.label_ids)
    counts = label_counts(mask)
    return [i for i in coverage if i not in practice or counts[i]]


def create_demo(store: Store, artifacts: Artifacts, datasets: Datasets) -> dict[str, str]:
    project = datasets.create(
        ProjectCreate(
            name="Segmentation demo",
            instructions=(
                "Practice with synthetic sample images, not patient scans. "
                "Segment the two structures. Review all voxels and all labels."
            ),
            labels=[
                Label(id=0, name="Background", color="#18212f"),
                *DEMO_STRUCTURES,
            ],
        )
    )
    with store.transaction() as session:
        session.update(project.model_copy(update={"is_demo": True}))
    affine: list[list[float]] = [[-1.2, 0, 0, 42], [0, 1.5, 0, -30], [0, 0, 2.0, 10], [0, 0, 0, 1]]
    x, y, z = np.indices((48, 40, 24))
    for index in range(12):
        rng = np.random.default_rng(1000 + index)
        shift = rng.integers(-2, 3, size=3)
        reference = np.zeros(x.shape, dtype=np.uint8)
        region_a = ((x - 16 - shift[0]) / 10) ** 2 + ((y - 19 - shift[1]) / 12) ** 2 + (
            (z - 12) / 8
        ) ** 2 < 1
        region_b = ((x - 34) / 7) ** 2 + ((y - 22) / 9) ** 2 + ((z - 11 - shift[2]) / 7) ** 2 < 1
        reference[region_a] = 1
        reference[region_b] = 2
        signal = np.asarray([0.08, 0.49, 0.84], dtype=np.float32)[reference]
        # Include a contrast shift so learning on several cases can improve on one.
        if index == 0:
            signal += 0.20
        image = (signal + rng.normal(0, 0.035, x.shape)).astype(np.float32)
        split = Split.TRAIN if index < 6 else Split.VALIDATION if index < 9 else Split.POOL
        asset = datasets.import_image(
            project.id,
            ImageImport(
                name=f"synthetic-{index:02}.nii",
                group_id=f"synthetic-case-{index:02}",
                split=split,
                image_base64=base64.b64encode(nifti_bytes(image, affine)).decode(),
            ),
        )
        with store.transaction() as session:
            session.update(asset.model_copy(update={"fixture_key": artifacts.put_array(reference)}))
    return {"project_id": project.id}
