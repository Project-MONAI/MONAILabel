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

"""A small project with generated volumes whose masks are known, for tests that need data.

Twelve 48 x 40 x 24 volumes each show two ellipsoid regions on a noisy background: six
for training, three for validation and three in the pool, one patient group each. The
mask each volume was generated from stands in for what a person would draw.
"""

import base64
from typing import Any

import httpx
import numpy as np

from monailabel.client.client import Client
from monailabel.server.data import nifti_bytes

NAME = "Generated volumes"
LABELS = [
    {"id": 0, "name": "Background", "color": "#18212f"},
    {"id": 1, "name": "Region A", "color": "#32d6bb"},
    {"id": 2, "name": "Region B", "color": "#f6ad55"},
]
AFFINE: list[list[float]] = [[-1.2, 0, 0, 42], [0, 1.5, 0, -30], [0, 0, 2.0, 10], [0, 0, 0, 1]]
SPLITS = ["train"] * 6 + ["validation"] * 3 + ["pool"] * 3

# The mask each imported volume was generated from, by asset.
_references: dict[str, np.ndarray[Any, Any]] = {}


def volume(index: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The image of one generated volume and the mask it was generated from."""
    x, y, z = np.indices((48, 40, 24))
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
    # The first volume has another contrast, so training on several beats training on it.
    if index == 0:
        signal += 0.20
    return (signal + rng.normal(0, 0.035, x.shape)).astype(np.float32), reference


def small_project(client: Client | httpx.Client, name: str = NAME) -> dict[str, str]:
    """Create the project and import its volumes through the API, as the signed-in account."""
    if not isinstance(client, Client):
        client = Client(http=client)
    project = client.post(
        "/api/projects",
        {
            "name": name,
            "instructions": "Segment the two regions. Review all voxels and all labels.",
            "labels": LABELS,
        },
    )
    for index, split in enumerate(SPLITS):
        image, reference = volume(index)
        asset = client.post(
            f"/api/projects/{project['id']}/assets",
            {
                "name": f"synthetic-{index:02}.nii",
                "group_id": f"synthetic-case-{index:02}",
                "split": split,
                "image_base64": base64.b64encode(nifti_bytes(image, AFFINE)).decode(),
            },
        )
        _references[asset["id"]] = reference
    return {"project_id": project["id"]}


def reference_mask(asset: str) -> list[Any]:
    """The mask a generated volume was made from, as a request sends it.

    `asset` is the asset's ID or a path that ends with it.
    """
    mask: list[Any] = _references[asset.rstrip("/").rsplit("/", 1)[-1]].tolist()
    return mask


def accept_reference(client: Client, asset: dict[str, Any], proposal_id: str | None = None) -> None:
    """Submit a volume's reference mask as its annotation and accept it."""
    annotation = client.post(
        f"/api/assets/{asset['id']}/review",
        {
            "base_revision": 0,
            "proposal_id": proposal_id,
            "mask": reference_mask(asset["id"]),
            "covered_labels": [0, 1, 2],
            "reviewer": "reference-review",
        },
    )
    client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})


def learning_cycle(client: Client) -> dict[str, Any]:
    """Take a new project through one learning cycle and the start of a second.

    A model trained on one accepted case annotates the other training cases.
    A second model trains on all the training cases. It is compared with the first
    on independent validation masks, promoted, used for a pool case and trained again.
    """
    setup = small_project(client)
    project_id = setup["project_id"]
    prefix = f"/api/projects/{project_id}"
    assets = client.get(prefix + "/assets")
    first = next(asset for asset in assets if asset["split"] == "train")
    # Fit the comparison model before any prediction, so that no hosted project default
    # is called.
    accept_reference(client, first)
    initial = client.post(prefix + "/snapshots")
    job = client.post(
        prefix + "/train", {"snapshot_id": initial["id"], "name": "Single-case model"}
    )
    baseline = client.wait(job["id"])["model_id"]
    client.request(
        "PUT",
        prefix + "/annotation-model",
        {"model_id": baseline, "base_version": client.get(prefix)["version"]},
    )
    for asset in assets:
        if asset["split"] == "pool" or asset["id"] == first["id"]:
            continue
        if asset["split"] == "validation":
            accept_reference(client, asset)
            continue
        job = client.post(f"/api/assets/{asset['id']}/annotate", {"model_id": baseline})
        accept_reference(client, asset, client.wait(job["id"])["proposal_id"])
    snapshot = client.post(prefix + "/snapshots")
    job = client.post(prefix + "/train", {"snapshot_id": snapshot["id"]})
    candidate = client.wait(job["id"])["model_id"]
    job = client.post(
        prefix + "/evaluate",
        {"snapshot_id": snapshot["id"], "candidate_id": candidate, "baseline_id": baseline},
    )
    evaluation_id = client.wait(job["id"])["evaluation_id"]
    evaluation = client.get(f"/api/evaluations/{evaluation_id}")
    assert evaluation["eligible_labels"], "the candidate did not meet the promotion criteria"
    promotion = client.post(
        prefix + "/promote",
        {
            "evaluation_id": evaluation_id,
            "label_ids": evaluation["eligible_labels"],
            "base_version": client.get(prefix)["version"],
        },
    )
    pool = next(asset for asset in assets if asset["split"] == "pool")
    job = client.post(f"/api/assets/{pool['id']}/annotate", {})
    proposal = client.get(f"/api/proposals/{client.wait(job['id'])['proposal_id']}")
    assert proposal["model_ids"] == [candidate], "the promoted model did not annotate next"
    job = client.post(
        prefix + "/select",
        {"strategy": "disagreement", "model_ids": [baseline, candidate], "limit": 2},
    )
    selection = client.wait(job["id"])
    accept_reference(client, pool, proposal["id"])
    client.post(f"/api/assets/{pool['id']}/assign-train")
    next_snapshot = client.post(prefix + "/snapshots")
    job = client.post(
        prefix + "/train",
        {
            "snapshot_id": next_snapshot["id"],
            "mode": "continue",
            "parent_model_id": candidate,
            "name": "Second learning round",
        },
    )
    second = client.wait(job["id"])
    return {
        **setup,
        "baseline_id": baseline,
        "snapshot_id": snapshot["id"],
        "model_id": candidate,
        "evaluation_id": evaluation_id,
        "promotion_id": promotion["id"],
        "second_model_id": second["model_id"],
        "second_training_samples": second["training_samples"],
        "selection": selection,
        "asset_id": pool["id"],
    }
