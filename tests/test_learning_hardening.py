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

"""Rejected or interrupted learning work leaves shared data usable and saves nothing."""

import io
import json
import threading
import time

import httpx
import numpy as np
import pytest
from chat_fixture import request_tool
from model_fixture import gaussian_checkpoint
from PIL import Image

from monailabel.core.errors import Cancelled, DomainError
from monailabel.core.evaluation import EvaluationSetVersion
from monailabel.core.models import Label, ModelRecord, Snapshot
from monailabel.providers.spatial import MODELS as SPATIAL_MODELS
from monailabel.server.jobs import Outcome

LABELS = [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}]
CHANGED = "Eligible cases or model settings changed. Preview the plan again."


def png(number, mask=False):
    pixels = np.zeros((8, 8) if mask else (8, 8, 3), dtype=np.uint8)
    if mask:
        pixels[2:5, 2:5] = 1
    else:
        pixels[:] = (number, 15, 25)
        pixels[2:5, 2:5] = (200, number, 20)
    content = io.BytesIO()
    Image.fromarray(pixels).save(content, format="PNG")
    return content.getvalue()


def ok(response, status=None):
    assert response.is_success if status is None else response.status_code == status, response.text
    return response.json()


def project(http, labels=LABELS, count=0):
    pid = ok(http.post("/api/projects", json={"name": "Hardening", "labels": labels}))["id"]
    for number in range(count):
        upload(http, pid, number)
    return pid, f"/api/projects/{pid}"


def upload(http, pid, number):
    return ok(
        http.post(
            f"/api/projects/{pid}/assets/upload",
            params={"name": f"{number}.png", "group_id": f"patient-{number}"},
            content=png(number),
        ),
        201,
    )


def assets(http, prefix):
    return ok(http.get(prefix + "/assets"))


def submit(http, asset, covered=(0, 1)):
    body = {
        "base_revision": asset["revision"],
        "covered_labels": list(covered),
        "mask": [[int(2 <= x < 5 and 2 <= y < 5) for x in range(8)] for y in range(8)],
    }
    return ok(http.post(f"/api/assets/{asset['id']}/review", json=body))


def accept(http, annotation):
    ok(http.post(f"/api/annotations/{annotation['id']}/decision", json={"verdict": "accepted"}))


def accept_all(http, prefix, covered=(0, 1)):
    for asset in assets(http, prefix):
        accept(http, submit(http, asset, covered))


def install(http, pid, name, means=(0.1, 0.9), **fields):
    service = http.app.state.services
    model = ModelRecord(
        project_id=pid,
        name=name,
        provider="pixel-gaussian",
        label_ids=list(range(len(means))),
        state_key=gaussian_checkpoint(service, means, channels=3),
        **fields,
    )
    with service.store.transaction() as session:
        session.insert(model)
    return model.id


def wait(http, job):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        current = ok(http.get(f"/api/jobs/{job['id']}"))
        if current["status"] not in {"queued", "running"}:
            return current
        time.sleep(0.02)
    raise AssertionError("Job did not finish.")


def label_import(http, prefix, number, group, kind="label", **metadata):
    return http.post(
        f"{prefix}/{kind}-imports",
        data={"metadata": json.dumps({"labels": {"1": "Spleen"}, "group_id": group} | metadata)},
        files={
            "image": (f"{number}.png", png(number), "image/png"),
            "labels": (f"{number}-mask.png", png(number, mask=True), "image/png"),
        },
    )


@pytest.mark.parametrize("path", ["rest", "assistant"])
def test_percentage_set_keeps_other_cases_rankable_and_importable(http, path):
    pid, prefix = project(http, count=10)
    model = install(http, pid, "Segmenter")
    if path == "rest":
        ok(http.post(prefix + "/evaluation-sets", json={"name": "Eval", "percentage": 20}))
    else:
        ok(
            request_tool(
                http, pid, "Reserve 20% for evaluation", "create_evaluation_set", name="Eval"
            )
        )
    cases = assets(http, prefix)
    training = [a for a in cases if a["split"] == "train"]
    held_out = [a for a in cases if a["split"] == "validation"]
    assert (len(training), len(held_out)) == (8, 2)

    # Rank cases and Generate masks still see the cases the set left for training.
    overview = ok(http.get(prefix + "/agents"))
    assert set(overview["available"]) == set(overview["preparable"]) == {a["id"] for a in training}
    for body in (
        {"task": "rank", "options": {"strategy": "representative", "limit": 3}},
        {"task": "prepare", "options": {"model_ids": [model], "limit": 3}},
    ):
        plan = ok(http.post(prefix + "/agents/preview", json=body))
        assert (plan["eligible"], plan["excluded"]) == (8, {"Held out": 2})

    # Labels can still be imported for those patients; new images keep the patient's use.
    existing = training[0]
    number = int(existing["name"].split(".")[0])
    ok(label_import(http, prefix, number, existing["group_id"]), 201)
    added = ok(label_import(http, prefix, 77, existing["group_id"]), 201)
    assert ok(http.get(f"/api/assets/{added['asset_id']}"))["split"] == "train"
    plan = ok(http.post(prefix + "/agents/preview", json={"task": "rank", "options": {"limit": 3}}))
    assert plan["excluded"] == {"Held out": 2, "Submitted or outside pool": 2}

    # Evaluation and training still cannot swap cases.
    reserved = held_out[0]
    refused = label_import(http, prefix, 78, reserved["group_id"])
    assert refused.status_code == 409 and "reserved for evaluation" in refused.text
    refused = label_import(
        http, prefix, 79, training[1]["group_id"], "evaluation", evaluation_set_name="Other"
    )
    assert refused.status_code == 409 and "assigned to training" in refused.text


def test_training_request_cannot_join_a_pool_patient(http):
    pid, prefix = project(http, count=1)
    refused = label_import(http, prefix, 5, "patient-0", split="train")
    assert refused.status_code == 409 and "different use" in refused.text


def test_rejected_training_start_saves_no_split_or_snapshot(http):
    labels = [*LABELS, {"id": 2, "name": "Liver"}]
    pid, prefix = project(http, labels, count=6)
    accept_all(http, prefix, (0, 1, 2))
    other = install(http, pid, "Other mapping", (0.1, 0.5, 0.9))
    learner = ok(
        http.post(
            prefix + "/learners",
            json={"name": "Spleen", "recipe": "pixel-gaussian", "label_ids": [0, 1]},
        )
    )
    start = f"{prefix}/learners/{learner['id']}/train"
    store = http.app.state.services.store

    def saved():
        return len(ok(http.get(prefix + "/model-splits"))), len(store.list(Snapshot, pid))

    rejected = http.post(
        start,
        json={
            "mode": "fine_tune",
            "parent_model_id": other,
            "validation_percentage": 20,
            "label_ids": [0, 1],
        },
    )
    assert rejected.status_code == 422 and "same ordered label mapping" in rejected.text
    assert saved() == (0, 0)
    # The refused request must not withhold validation cases from a later run.
    job = wait(http, ok(http.post(start, json={"mode": "scratch", "validation_percentage": 0})))
    assert job["status"] == "succeeded" and job["result"]["training_samples"] == 6


def test_rejected_evaluation_saves_no_reference_version(http):
    pid, prefix = project(http, count=2)
    accept_all(http, prefix)
    reference = assets(http, prefix)[0]
    record = ok(
        http.post(
            prefix + "/evaluation-sets",
            json={
                "name": "Fixed",
                "percentage": 100,
                "auto_update": False,
                "asset_ids": [reference["id"]],
            },
        )
    )
    baseline = install(http, pid, "Baseline", (0.3, 0.6))
    # A model whose recorded lineage already contains the reserved patient.
    candidate = install(http, pid, "Overlapping", training_groups=[reference["group_id"]])
    body = {"candidate_id": candidate, "baseline_id": baseline, "evaluation_set_id": record["id"]}
    rejected = http.post(prefix + "/evaluate", json=body)
    assert rejected.status_code == 422 and "overlap model training lineage" in rejected.text
    assert http.app.state.services.store.list(EvaluationSetVersion, pid) == []
    # Without a saved version the unused set can still be deleted.
    current = next(s for s in ok(http.get(prefix + "/evaluation-sets")) if s["id"] == record["id"])
    assert (
        http.request(
            "DELETE",
            f"{prefix}/evaluation-sets/{record['id']}",
            json={"base_version": current["version"]},
        ).status_code
        < 300
    )


def rank(http, prefix, models, during):
    """Run a two-model ranking and call `during` from inside its third prediction."""
    service = http.app.state.services
    body = {
        "task": "rank",
        "options": {"strategy": "target", "limit": 8, "model_ids": models, "label_ids": [1]},
    }
    plan = ok(http.post(prefix + "/agents/preview", json=body))
    predict, calls = service.models.predict, []

    def counted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            during()
        return predict(*args, **kwargs)

    service.models.predict = counted
    try:
        started = http.post(
            prefix + "/agents/run", json={"request": body, "fingerprint": plan["fingerprint"]}
        )
        return plan, wait(http, ok(started)), len(calls)
    finally:
        service.models.predict = predict


def test_finished_ranking_survives_other_work_and_drops_ineligible_cases(http):
    pid, prefix = project(http, count=8)
    models = [install(http, pid, "A"), install(http, pid, "B", (0.2, 0.7))]
    cases = assets(http, prefix)
    pending = submit(http, cases[0])
    taken = cases[5]

    def other_work():
        accept(http, pending)  # A reviewer finishes a case that was never in this ranking.
        submit(http, taken)  # An annotator submits one of the ranked cases.

    plan, job, predictions = rank(http, prefix, models, other_work)
    assert plan["eligible"] == 7 and predictions == plan["predictions"] == 14
    assert job["status"] == "succeeded", job["error"]
    ranked = {item["asset_id"] for item in job["result"]["items"]}
    assert ranked == {a["id"] for a in cases} - {cases[0]["id"], taken["id"]}
    logs = ok(http.get(f"/api/jobs/{job['id']}/logs"))["entries"]
    assert "Left out 1 case that is no longer eligible." in [entry["message"] for entry in logs]

    def change_model():
        model = next(m for m in ok(http.get(prefix + "/models")) if m["id"] == models[0])
        ok(
            http.patch(
                f"{prefix}/models/{model['id']}",
                json={"name": "A2", "base_version": model["version"]},
            )
        )

    _, job, _ = rank(http, prefix, models, change_model)
    assert job["status"] == "failed" and job["error"] == CHANGED


def test_cancelled_job_stops_waiting_for_the_local_runtime(http):
    runtime = pytest.importorskip("monailabel.monai.runtime")
    pid, _ = project(http)
    jobs = http.app.state.services.jobs
    entered, stopped = [], threading.Event()

    def inference(context):
        try:
            with runtime.execution():
                entered.append(True)
        except Cancelled:
            stopped.set()
            raise
        return Outcome({})

    # Stands in for a local training run that holds the runtime for hours.
    assert runtime._RUNTIME_LOCK.acquire(timeout=5)
    try:
        job = jobs.submit("evaluate", pid, {}, inference)
        while jobs.store.get(type(job), job.id).status != "running":
            time.sleep(0.01)
        ok(http.post(f"/api/jobs/{job.id}/cancel"))
        assert stopped.wait(10) and not entered
        # The worker is free again while training still holds the runtime.
        after = jobs.submit("evaluate", pid, {"n": 2}, lambda context: Outcome({}))
        assert wait(http, {"id": after.id})["status"] == "succeeded"
    finally:
        runtime._RUNTIME_LOCK.release()


def test_evaluation_readiness_reports_models_that_cannot_run(http, monkeypatch):
    pid, prefix = project(http, count=2)
    candidate = install(http, pid, "Candidate")
    service = http.app.state.services
    monkeypatch.delenv("MONAILABEL_TEST_ABSENT_TOKEN", raising=False)
    monkeypatch.setattr(service.models, "predict", lambda *args, **kwargs: pytest.fail("ran"))
    prompted = ModelRecord(
        project_id=pid, name="Prompted", provider=next(iter(SPATIAL_MODELS)), label_ids=[0]
    )
    unconfigured = ModelRecord(
        project_id=pid,
        name="Unconfigured",
        provider="http-mask",
        label_ids=[0, 1],
        config={"url": "http://127.0.0.1:9/mask", "token_env": "MONAILABEL_TEST_ABSENT_TOKEN"},
    )
    with service.store.transaction() as session:
        session.insert(prompted)
        session.insert(unconfigured)
    for baseline, reason in (
        (prompted, "Prompted requires viewer spatial prompts"),
        (unconfigured, "Unconfigured needs configuration before it can run."),
    ):
        body = {"candidate_id": candidate, "baseline_id": baseline.id}
        assert reason in ok(http.post(prefix + "/evaluate/preview", json=body))["blocker"]
        rejected = http.post(prefix + "/evaluate", json=body)
        assert rejected.status_code == 422 and reason in rejected.text
    assert ok(http.get(prefix + "/jobs")) == []


def test_setup_names_are_required_and_distinct_from_other_models(http):
    pid, prefix = project(http, count=4)
    accept_all(http, prefix)
    install(http, pid, "Base")
    setup = {"recipe": "pixel-gaussian", "label_ids": [0, 1]}
    blank = http.post(prefix + "/learners", json=setup | {"name": "  "})
    assert blank.status_code == 422 and "Give this model a name" in blank.text
    taken = http.post(prefix + "/learners", json=setup | {"name": " base "})
    assert taken.status_code == 422 and "Another model has this name" in taken.text

    learner = ok(http.post(prefix + "/learners", json=setup | {"name": "Spleen"}))
    start = f"{prefix}/learners/{learner['id']}/train"
    trained = wait(http, ok(http.post(start, json={"validation_percentage": 0})))
    rename = f"{prefix}/learners/{learner['id']}"
    taken = http.patch(rename, json={"name": "BASE", "base_version": learner["version"]})
    assert taken.status_code == 422 and "Another model has this name" in taken.text
    # Its own versions share the setup's name and follow a valid rename.
    ok(http.patch(rename, json={"name": "Spleen v2", "base_version": learner["version"]}))
    names = {m["id"]: m["name"] for m in ok(http.get(prefix + "/models"))}
    assert names[trained["result"]["model_id"]] == "Spleen v2"
    assert sorted(names.values()) == ["Base", "Spleen v2"]


def test_explicit_evaluation_selection_refuses_trained_cases(http):
    pid, prefix = project(http, count=4)
    accept_all(http, prefix)
    learner = ok(
        http.post(
            prefix + "/learners",
            json={"name": "Spleen", "recipe": "pixel-gaussian", "label_ids": [0, 1]},
        )
    )
    start = f"{prefix}/learners/{learner['id']}/train"
    assert wait(http, ok(http.post(start, json={"validation_percentage": 0})))["status"] == (
        "succeeded"
    )
    trained = assets(http, prefix)[0]
    refused = http.post(
        prefix + "/evaluation-sets",
        json={
            "name": "Fixed",
            "percentage": 100,
            "auto_update": False,
            "asset_ids": [trained["id"]],
        },
    )
    assert refused.status_code == 409 and "were used for training" in refused.text
    assert ok(http.get(prefix + "/evaluation-sets")) == []
    assert {a["split"] for a in assets(http, prefix)} == {"pool"}


def test_evaluation_checks_reference_structures_before_predicting(http, monkeypatch):
    labels = [*LABELS, {"id": 2, "name": "Liver"}]
    pid, prefix = project(http, labels, count=2)
    accept_all(http, prefix, (0, 1, 2))  # Liver is covered but never drawn.
    record = ok(
        http.post(
            prefix + "/evaluation-sets",
            json={"name": "Fixed", "percentage": 100, "auto_update": False},
        )
    )
    models = [install(http, pid, name, (0.1, 0.5, 0.9)) for name in ("Candidate", "Baseline")]
    service = http.app.state.services
    predictions = []
    monkeypatch.setattr(service.models, "predict", lambda *args, **kwargs: predictions.append(1))
    body = {"candidate_id": models[0], "baseline_id": models[1], "evaluation_set_id": record["id"]}
    job = wait(http, ok(http.post(prefix + "/evaluate", json=body)))
    assert job["status"] == "failed" and "every target label" in job["error"]
    assert not predictions


def test_a_comparison_sends_held_out_images_outside_the_server_only_when_approved(
    http, monkeypatch
):
    pid, prefix = project(http, count=3)
    accept_all(http, prefix)
    fixed = ok(
        http.post(
            prefix + "/evaluation-sets",
            json={"name": "Fixed", "percentage": 100, "auto_update": False},
        )
    )
    local = [install(http, pid, name) for name in ("Local", "Other")]
    service = http.app.state.services
    hosted = ModelRecord(
        project_id=pid,
        name="Hosted",
        provider="http-mask",
        label_ids=[0, 1],
        config={"url": "http://unused.test/predict"},
    )
    with service.store.transaction() as session:
        session.insert(hosted)
    predict, sent = service.models.predict, []

    def answer(project, model, image, *args, **kwargs):
        if model.id != hosted.id:
            return predict(project, model, image, *args, **kwargs)
        sent.append(image.shape)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[2:5, 2:5] = 1
        return mask

    monkeypatch.setattr(service.models, "predict", answer)

    def versions():
        return len(service.store.list(EvaluationSetVersion, pid))

    def lines(job):
        page = ok(http.get(f"/api/jobs/{job['id']}/logs"))
        return [entry["message"] for entry in page["entries"]]

    # Either side of the comparison can be the model outside the server.
    saved = versions()
    for pair in ((hosted.id, local[0]), (local[0], hosted.id)):
        body = {"candidate_id": pair[0], "baseline_id": pair[1], "evaluation_set_id": fixed["id"]}
        check = ok(http.post(prefix + "/evaluate/preview", json=body))
        assert (check["remote_models"], check["sample_count"]) == (["Hosted"], 3)
        jobs = len(ok(http.get(prefix + "/jobs")))
        for refused in (
            http.post(prefix + "/evaluate", json=body),
            http.post(prefix + "/evaluate", json=body | {"allow_remote": False}),
        ):
            assert refused.status_code == 428, refused.text
            assert refused.json()["detail"] == (
                "This comparison would send 3 held-out cases to Hosted, outside this server. "
                "Confirm remote processing to go on."
            )
        # A refused comparison queues nothing, sends nothing and saves no reference version.
        assert len(ok(http.get(prefix + "/jobs"))) == jobs and not sent and versions() == saved

    # Two models of this server are compared as before, and nothing is said about sending.
    ours = {"candidate_id": local[0], "baseline_id": local[1], "evaluation_set_id": fixed["id"]}
    assert ok(http.post(prefix + "/evaluate/preview", json=ours))["remote_models"] == []
    finished = wait(http, ok(http.post(prefix + "/evaluate", json=ours), 202))
    assert finished["status"] == "succeeded"
    assert "outside this server" not in "".join(lines(finished))
    assert not sent and versions() == saved + 1

    # The assistant never approves it: it names the page that asks.
    reply = ok(
        request_tool(
            http,
            pid,
            "Compare Hosted with Local",
            "evaluate_candidate",
            candidate_id=hosted.id,
            baseline_id=local[0],
            evaluation_set_id=fixed["id"],
        )
    )
    assert reply["job_id"] is None and not sent
    assert reply["message"] == (
        "Hosted runs outside this workspace, and this comparison would send 3 held-out cases "
        "there. Choose Compare on the Models page to approve it. No images have been sent."
    )

    approved = wait(http, ok(http.post(prefix + "/evaluate", json=body | {"allow_remote": True})))
    assert approved["status"] == "succeeded", approved
    assert len(sent) == 3
    assert (
        "Hosted runs outside this server: the held-out images are sent there, as approved."
        in lines(approved)
    )


def offline(*args, **kwargs):
    raise httpx.ConnectError("offline")


def test_vista_download_failure_is_explained_and_stays_off_the_runtime(tmp_path, monkeypatch):
    runtime = pytest.importorskip("monailabel.monai.vista_runtime")
    from monailabel.core.ports import Volume
    from monailabel.monai import vista_weights
    from monailabel.monai.runtime import _RUNTIME_LOCK
    from monailabel.server.storage import Artifacts

    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(vista_weights.httpx, "stream", offline)
    with pytest.raises(DomainError, match="Could not download the pinned VISTA3D checkpoint"):
        vista_weights.pretrained_weights.__wrapped__()
    assert not list(tmp_path.rglob("model.*"))

    calls = []

    def load_base(net):
        calls.append((net, _RUNTIME_LOCK.locked()))
        raise DomainError("stop")

    monkeypatch.setattr(runtime, "load_base", load_base)
    model = ModelRecord(
        name="VISTA",
        provider="vista3d",
        read_only=True,
        label_ids=[0, 5],
        config={"patch_size": 32},
    )
    volume = Volume(np.zeros((32, 24, 16, 1), np.float32), np.eye(4).tolist())
    with pytest.raises(DomainError, match="stop"):
        runtime.VistaSegmenter({}, Artifacts(tmp_path)).predict_volume(
            volume, [Label(id=5, name="Spleen", color="#00ff00")], "", model
        )
    # The base weights are fetched before the shared runtime is taken.
    assert calls == [(None, False)]


def test_totalsegmentator_download_failure_is_explained(tmp_path, monkeypatch):
    from monailabel.totalsegmentator import weights

    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(weights.httpx, "stream", offline)
    with pytest.raises(DomainError, match="Could not download the pinned TotalSegmentator"):
        weights.pretrained_weights("totalsegmentator-ct")
