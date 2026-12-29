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

"""Approved data can train without a separate evaluation dataset or invented scores."""

from test_model_splits import add_cases, setup, train
from volume_fixture import reference_mask

from monailabel.core.models import Snapshot


def test_training_without_evaluation_and_explicit_grouped_ratio(client, http):
    prefix = setup(client)
    assets = add_cases(client, http, prefix, 0, 5)
    for name, options, expected_train, expected_validation in (
        ("All approved", {}, 5, 0),
        ("With evaluation", {"validation_percentage": 20}, 4, 1),
    ):
        learner = client.post(
            prefix + "/learners",
            {"name": name, "recipe": "pixel-gaussian", "label_ids": [0, 1]},
        )
        job = client.post(prefix + f"/learners/{learner['id']}/train", options)
        result = client.wait(job["id"])
        snapshot = http.app.state.services.store.get(Snapshot, result["snapshot_id"])
        training = {s.asset_id for s in snapshot.samples if s.split == "train"}
        validation = {s.asset_id for s in snapshot.samples if s.split == "validation"}
        assert len(training) == expected_train and len(validation) == expected_validation
        assert not training & validation
        assert training | validation == {a["id"] for a in assets}
        report = client.get(f"/api/jobs/{job['id']}/training-report")
        assert report["error"] is None
        assert report["evaluation_requested"] == bool(expected_validation)
        assert (report["metrics"] is not None) == bool(expected_validation)
        assert client.get(prefix + "/evaluation-sets") == []
        # Omitting the choice retains this model's previous setting.
        again = client.post(prefix + f"/learners/{learner['id']}/train", {})
        client.wait(again["id"])
        assert client.get(f"/api/jobs/{again['id']}/training-report")[
            "evaluation_requested"
        ] == bool(expected_validation)


def test_single_approved_source_can_train_but_cannot_be_its_own_validation(client, http):
    prefix = setup(client)
    add_cases(client, http, prefix, 0, 1)
    learner = client.post(
        prefix + "/learners",
        {"name": "First model", "recipe": "pixel-gaussian", "label_ids": [0, 1]},
    )
    route = prefix + f"/learners/{learner['id']}/train"
    split = http.post(route, json={"validation_percentage": 20})
    assert split.status_code == 422 and "independent" in split.text
    job = client.post(route, {})
    client.wait(job["id"])
    report = client.get(f"/api/jobs/{job['id']}/training-report")
    assert report["metrics"] is None and report["error"] is None
    assert report["validation_assets"] == []


def test_disabling_evaluation_keeps_prior_heldout_cases_excluded(client, http):
    prefix = setup(client)
    add_cases(client, http, prefix, 0, 5)
    learner = client.post(
        prefix + "/learners",
        {"name": "Stable membership", "recipe": "pixel-gaussian", "label_ids": [0, 1]},
    )
    route = prefix + f"/learners/{learner['id']}/train"
    evaluated = client.wait(client.post(route, {"validation_percentage": 20})["id"])
    store = http.app.state.services.store
    first = store.get(Snapshot, evaluated["snapshot_id"])
    heldout = {s.asset_id for s in first.samples if s.split == "validation"}
    result = client.wait(client.post(route, {"validation_percentage": 0})["id"])
    second = store.get(Snapshot, result["snapshot_id"])
    assert not second.evaluation_requested
    assert len(second.samples) == 4
    assert not heldout & {s.asset_id for s in second.samples}


def test_comparison_checks_saved_validation_and_both_training_histories(
    client, http, install_test_model
):
    prefix = setup(client)
    pid = prefix.rsplit("/", 1)[-1]
    add_cases(client, http, prefix, 0, 5)
    baseline = install_test_model(http.app.state.services, pid, channels=3)

    def trained(name, percentage):
        learner = client.post(
            prefix + "/learners", {"name": name, "recipe": "pixel-gaussian", "label_ids": [0, 1]}
        )
        model, _ = train(client, prefix, learner, percentage)
        return model

    full = trained("All sources", 0)
    heldout = trained("With held-out samples", 20)
    endpoint = prefix + "/evaluate"
    pair = {"candidate_id": full["id"], "baseline_id": baseline}
    before = http.app.state.services.store.change_version(pid)
    blocked = client.post(endpoint + "/preview", pair)
    assert blocked["missing_references"] and not blocked["sample_count"]
    assert "No held-out cases" in blocked["blocker"]
    response = http.post(endpoint, json=pair)
    assert response.status_code == 422 and blocked["blocker"] in response.text
    assert http.app.state.services.store.change_version(pid) == before

    pair["candidate_id"] = heldout["id"]
    ready = client.post(endpoint + "/preview", pair)
    assert ready["source"] == "model" and ready["sample_count"] == 1
    assert ready["label_ids"] == [1] and ready["blocker"] is None
    overlap = pair | {"baseline_id": full["id"]}
    assert "overlap" in client.post(endpoint + "/preview", overlap)["blocker"]
    assert http.post(endpoint, json=overlap).status_code == 422
    assert http.app.state.services.store.change_version(pid) == before
    result = client.wait(client.post(endpoint, pair)["id"])
    comparison = client.get("/api/evaluations/" + result["evaluation_id"])
    assert comparison["snapshot_id"] == heldout["snapshot_id"]
    assert len(comparison["validation_assets"]) == 1
    assert not set(heldout["training_assets"]) & set(comparison["validation_assets"])

    extra = add_cases(client, http, prefix, 5, 6)[0]
    fixed = client.post(
        prefix + "/evaluation-sets",
        {"name": "Independent", "asset_ids": [extra["id"]], "percentage": 100},
    )
    pair.update(candidate_id=full["id"], evaluation_set_id=fixed["id"])
    ready = client.post(endpoint + "/preview", pair)
    assert ready["source"] == "set" and ready["sample_count"] == 1
    assert not client.get(prefix + "/evaluation-set-versions")
    result = client.wait(client.post(endpoint, pair)["id"])
    comparison = client.get("/api/evaluations/" + result["evaluation_id"])
    assert comparison["validation_assets"] == [extra["id"]]


def test_comparison_of_existing_models_only_requires_reviewed_validation(
    client, http, seeded, install_test_model
):
    setup_info, cases = seeded
    pid = setup_info["project_id"]
    prefix = "/api/projects/" + pid
    pair = {
        "candidate_id": install_test_model(http.app.state.services, pid),
        "baseline_id": setup_info["baseline_id"],
    }
    preview = prefix + "/evaluate/preview"
    assert "Held-out cases need accepted masks" in client.post(preview, pair)["blocker"]
    source = next(a for a in cases if a["split"] == "validation")
    path = "/api/assets/" + source["id"]
    annotation = client.post(
        path + "/review",
        {
            "base_revision": 0,
            "covered_labels": [0, 1, 2],
            "mask": reference_mask(path),
        },
    )
    client.post("/api/annotations/" + annotation["id"] + "/decision", {"verdict": "accepted"})
    ready = client.post(preview, pair)
    assert ready["source"] == "project" and ready["sample_count"] == 1
    assert not client.get(prefix + "/snapshots")
    assert http.post(prefix + "/snapshots").status_code == 422
    result = client.wait(client.post(prefix + "/evaluate", pair)["id"])
    assert client.get("/api/evaluations/" + result["evaluation_id"])["validation_assets"] == [
        source["id"]
    ]
