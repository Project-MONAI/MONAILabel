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

"""Exercise the complete HTTP workflow using explicitly synthetic fixture reviews."""

from collections.abc import Callable
from typing import Any

from monailabel.client.client import Client


def run_demo(client: Client, report: Callable[[str], None] = print) -> dict[str, Any]:
    setup = client.post("/api/demo")
    project_id = setup["project_id"]
    prefix = f"/api/projects/{project_id}"
    report(f"Created synthetic NIfTI project: {project_id}")
    report("Fixture masks simulate human corrections in this automated demo only.")
    assets = client.get(prefix + "/assets")
    first = next(asset for asset in assets if asset["split"] == "train")

    def accept_fixture(asset: dict[str, Any], proposal_id: str | None = None) -> None:
        reference = client.get(f"/api/assets/{asset['id']}/fixture")["mask"]
        annotation = client.post(
            f"/api/assets/{asset['id']}/review",
            {
                "base_revision": 0,
                "proposal_id": proposal_id,
                "mask": reference,
                "covered_labels": [0, 1, 2],
                "reviewer": "synthetic-fixture-review",
            },
        )
        client.post(
            f"/api/annotations/{annotation['id']}/decision",
            {
                "verdict": "accepted",
                "comment": "Synthetic fixture verification only.",
            },
        )

    # Fit the comparison model locally before making any predictions. A hosted
    # project default must never be invoked by this automated exercise.
    accept_fixture(first)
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
        job = client.post(f"/api/assets/{asset['id']}/annotate", {"model_id": baseline})
        accept_fixture(asset, client.wait(job["id"])["proposal_id"])
    snapshot = client.post(prefix + "/snapshots")
    job = client.post(f"/api/projects/{project_id}/train", {"snapshot_id": snapshot["id"]})
    candidate = client.wait(job["id"])["model_id"]
    job = client.post(
        f"/api/projects/{project_id}/evaluate",
        {
            "snapshot_id": snapshot["id"],
            "candidate_id": candidate,
            "baseline_id": baseline,
        },
    )
    evaluation_id = client.wait(job["id"])["evaluation_id"]
    evaluation = client.get(f"/api/evaluations/{evaluation_id}")
    report(f"Baseline Dice: {evaluation['baseline']['mean_dice']:.4f}")
    report(f"Learned model Dice: {evaluation['candidate']['mean_dice']:.4f}")
    if not evaluation["eligible_labels"]:
        raise RuntimeError("Synthetic candidate did not meet promotion criteria.")
    project = client.get(f"/api/projects/{project_id}")
    promotion = client.post(
        f"/api/projects/{project_id}/promote",
        {
            "evaluation_id": evaluation_id,
            "label_ids": evaluation["eligible_labels"],
            "base_version": project["version"],
        },
    )
    pool = next(a for a in assets if a["split"] == "pool")
    job = client.post(f"/api/assets/{pool['id']}/annotate", {})
    proposal = client.get(f"/api/proposals/{client.wait(job['id'])['proposal_id']}")
    if proposal["model_ids"] != [candidate]:
        raise RuntimeError("Promoted model was not used for the next annotation.")
    job = client.post(
        f"/api/projects/{project_id}/select",
        {
            "strategy": "disagreement",
            "model_ids": [baseline, candidate],
            "limit": 2,
        },
    )
    selection = client.wait(job["id"])
    accept_fixture(pool, proposal["id"])
    client.post(f"/api/assets/{pool['id']}/assign-train")
    next_snapshot = client.post(f"/api/projects/{project_id}/snapshots")
    job = client.post(
        f"/api/projects/{project_id}/train",
        {
            "snapshot_id": next_snapshot["id"],
            "mode": "continue",
            "parent_model_id": candidate,
            "name": "Second learning round",
        },
    )
    second = client.wait(job["id"])
    report("Verified: reviewed masks → real training → held-out evaluation → model handoff.")
    report("Verified: active selection and a second training round using one newly reviewed case.")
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
