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

"""Local project agent workflows, including stale plans and private draft recovery."""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pytest
from chat_fixture import call, request_tool
from volume_fixture import reference_mask

from monailabel.core.dicom import RemoteDicomSeries
from monailabel.core.models import (
    Annotation,
    Asset,
    Job,
    ModelRecord,
    Project,
    Proposal,
    SelectionRequest,
    WorkItem,
)
from monailabel.server.acquisition import choose, disagreement, estimate_time, scheduled_entropy
from monailabel.server.dicom.connections import shortlist


def run(client, prefix, task, **opts):
    body = {"task": task, "options": opts}
    plan = client.post(prefix + "/agents/preview", body)
    job = client.post(prefix + "/agents/run", {"request": body, "fingerprint": plan["fingerprint"]})
    return plan, client.wait(job["id"])


@pytest.mark.parametrize("method", ["representative", "cold_start", "random"])
def test_distinct_groups_and_assignment_conflict(http, client, seeded, method):
    setup, assets = seeded
    prefix = "/api/projects/" + setup["project_id"]
    body = {"task": "rank", "options": {"strategy": method, "limit": 100}}
    view = client.get(prefix + "/agents")
    assert view["available"]
    assert not {a["id"] for a in assets if a["split"] == "validation"}.intersection(
        view["available"]
    )
    plan = client.post(prefix + "/agents/preview", body)
    payload = {"request": body, "fingerprint": plan["fingerprint"]}
    job = client.post(prefix + "/agents/run", payload)
    rows = client.wait(job["id"])["items"]
    groups = {a["id"]: a["group_id"] for a in assets}
    assert len({groups[r["asset_id"]] for r in rows}) == len(rows) == plan["groups"]
    assert not plan["predictions"]
    member = client.get(prefix + "/members")[0]
    assignment = {
        "task": "annotate",
        "targets": [{"asset_id": rows[0]["asset_id"], "previous_id": None}],
        "membership_id": member["id"],
        "selection_job_id": job["id"],
    }
    client.request("PUT", prefix + "/assignments", assignment)
    assert http.put(prefix + "/assignments", json=assignment).status_code == 409
    assert http.post(prefix + "/agents/run", json=payload).status_code == 409


def test_preview_respects_roles_remote_approval_and_project_boundaries(
    http, client, seeded, monkeypatch
):
    setup, _ = seeded
    service = http.app.state.services
    prefix = "/api/projects/" + setup["project_id"]
    other = client.post("/api/projects", {"name": "Another project"})
    model = ModelRecord(
        name="External", provider="http-mask", project_id=setup["project_id"], label_ids=[0, 1]
    )
    with service.store.transaction() as session:
        session.insert(model)
    monkeypatch.setattr(service.models, "configured", lambda _: True)
    monkeypatch.setattr(service.models, "predict", lambda *a, **kw: pytest.fail("model called"))
    body = {"task": "prepare", "options": {"model_ids": [model.id], "limit": 1}}
    assert http.post(f"/api/projects/{other['id']}/agents/preview", json=body).status_code == 422
    plan = client.post(prefix + "/agents/preview", body)
    assert plan["remote_models"] == ["External"] and plan["predictions"] == 1
    assert (
        http.post(
            prefix + "/agents/run", json={"request": body, "fingerprint": plan["fingerprint"]}
        ).status_code
        == 422
    )
    account = {"username": "agent-reader", "password": "test-password-1234"}
    who = client.post("/api/auth/users", account)
    client.request("PUT", prefix + "/members", {"user_id": who["id"], "roles": ["reviewer"]})
    client.post("/api/auth/login", account)
    assert http.get(prefix + "/agents").status_code == 403
    assert http.post(prefix + "/generated-masks/review", json={}).status_code == 403
    assert http.post(prefix + "/agents/preview", json=body).status_code == 403


def test_annotator_submits_selected_masks_in_one_transaction(client, seeded, http):
    setup, _ = seeded
    prefix = "/api/projects/" + setup["project_id"]
    endpoint = prefix + "/generated-masks/review"
    available = client.get(prefix + "/agents")["preparable"]
    annotator = {"username": "mask-editor", "password": "test-password-1234"}
    who = client.post("/api/auth/users", annotator)
    member = client.request(
        "PUT", prefix + "/members", {"user_id": who["id"], "roles": ["annotator"]}
    )
    mine = available[-1]
    client.request(
        "PUT",
        prefix + "/assignments",
        {
            "task": "annotate",
            "membership_id": member["id"],
            "targets": [{"asset_id": mine, "previous_id": None}],
        },
    )
    assert mine not in client.get(prefix + "/agents")["preparable"]
    client.post("/api/auth/login", annotator)
    preview = request_tool(
        http,
        setup["project_id"],
        "Generate masks for two cases",
        "plan_agent",
        task="prepare",
        limit=2,
    )
    assert preview.json()["data"]["agent"] == {"task": "prepare", "limit": 2}
    assert not preview.json().get("job_id")
    options = client.get(prefix + "/agents")
    assert not options["available"] and not options["submitted"]
    assert options["preparable"][0] == mine
    for task in ("rank", "compare"):
        body = {"task": task, "options": {}}
        assert http.post(prefix + "/agents/preview", json=body).status_code == 403
        assert (
            http.post(
                prefix + "/agents/run",
                json={
                    "request": body,
                    "fingerprint": "0" * 64,
                },
            ).status_code
            == 403
        )
    _, batch = run(
        client, prefix, "prepare", model_ids=[setup["baseline_id"]], label_ids=[1], limit=3
    )
    assert batch["asset_ids"][0] == mine
    a, b, c = batch["proposal_ids"]
    assert set(client.get(prefix + "/agents")["generated"]) == {a, b, c}
    body = {
        "project_version": client.get(prefix)["version"],
        "targets": [{"proposal_id": k, "draft_id": None} for k in (a, b)],
    }
    copy = client.post(f"/api/proposals/{b}/start-draft")
    assert copy["prepared"]
    assert http.post(endpoint, json=body).status_code == 409
    assert all(not s["annotation_id"] for s in client.get(prefix + "/assets"))
    body["targets"][1]["draft_id"] = copy["id"]
    sent = client.post(endpoint, body)
    assert len(sent) == 2
    assert http.post(endpoint, json=body).status_code == 409
    assert client.get(prefix + "/agents")["generated"] == [c]
    assert not client.get(prefix + "/decisions")
    assert not client.get(prefix + "/drafts")
    store = http.app.state.services.store
    for identifier, proposal in zip(sent, (a, b), strict=True):
        annotation = store.get(Annotation, identifier)
        assert annotation.mask_key == store.get(Proposal, proposal).mask_key
        assert annotation.covered_labels == [0, 1] and annotation.revision == 1
        assert annotation.proposal_id == proposal


def test_bulk_submission_preserves_edits_and_other_masks(client, seeded, http):
    setup, _ = seeded
    prefix = "/api/projects/" + setup["project_id"]
    endpoint = prefix + "/generated-masks/review"
    _, batch = run(client, prefix, "prepare", model_ids=[setup["baseline_id"]], limit=2)
    a, b = batch["proposal_ids"]
    copy = client.post(f"/api/proposals/{b}/start-draft")
    url = "/api/assets/" + copy["asset_id"]
    content = bytearray(http.get(url + "/drafts/" + copy["id"] + "?mode=annotation").content)
    content[0] = 0 if content[0] else 1
    saved = http.post(
        url + "/mask-draft?mode=annotation&base_revision=0",
        content=bytes(content),
        headers={"X-Draft-Owner": copy["user_id"], "X-Draft-Version": copy["id"]},
    ).json()
    assert not saved["prepared"]
    for version in (None, copy["id"], saved["id"]):
        response = http.post(
            endpoint,
            json={
                "project_version": client.get(prefix)["version"],
                "targets": [
                    {"proposal_id": a, "draft_id": None},
                    {"proposal_id": b, "draft_id": version},
                ],
            },
        )
        assert response.status_code == 409
    assert all(not s["annotation_id"] for s in client.get(prefix + "/assets"))
    assert http.get(url + "/drafts/" + saved["id"] + "?mode=annotation").content == content
    assert set(client.get(prefix + "/agents")["generated"]) == {a, b}
    assert (
        http.post(
            endpoint,
            json={
                "project_version": client.get(prefix)["version"],
                "targets": [{"proposal_id": a, "draft_id": None}] * 2,
            },
        ).status_code
        == 409
    )
    assert client.get(f"/api/proposals/{a}")["status"] == "pending"


def test_model_ranking_preparation_and_second_read(client, seeded, http):
    setup, assets = seeded
    service = http.app.state.services
    prefix = "/api/projects/" + setup["project_id"]
    first = setup["baseline_id"]
    model = service.store.get(ModelRecord, first)
    other = ModelRecord(**(model.model_dump(exclude={"id"}) | {"name": "Second"}))
    with service.store.transaction() as session:
        session.insert(other)
    for strategy in ["target", "hybrid", "cost", "disagreement"]:
        plan, result = run(
            client, prefix, "rank", limit=2, model_ids=[first, other.id], strategy=strategy
        )
        assert plan["predictions"] == 2 * plan["eligible"]
        assert len(result["items"]) == 2
        assert all(r["score"] >= 0 for r in result["items"])
        if strategy == "cost":
            assert "too few timed" in result["items"][0]["reason"]
    plan, batch = run(client, prefix, "prepare", model_ids=[first], label_ids=[1], limit=1)
    assert batch["checks"][0]["proposal_id"] == batch["proposal_ids"][0]
    assert not batch["annotation_ids"]
    key = batch["asset_ids"][0]
    assert key not in client.get(prefix + "/agents")["available"]
    path = "/api/assets/" + key
    saved = client.post(
        path + "/review",
        {
            "base_revision": 0,
            "covered_labels": [0, 1, 2],
            "mask": reference_mask(path),
        },
    )
    _, compare = run(client, prefix, "compare", model_ids=[first], label_ids=[1], limit=1)
    assert compare["items"][0]["revision"] == saved["revision"]
    assert not client.get(prefix + "/decisions")
    learner = client.post(
        prefix + "/learners",
        {"name": "Specialist", "recipe": "pixel-gaussian", "label_ids": [0, 1, 2]},
    )
    advice = client.post(prefix + "/agents/learning?learner_id=" + learner["id"])
    assert not advice["ready"] and advice["reason"]


def test_private_proposal_and_neighbor_preview(http, client, seeded):
    setup, _ = seeded
    service = http.app.state.services
    prefix = "/api/projects/" + setup["project_id"]
    image = np.arange(12 * 12 * 4, dtype=np.int16).reshape(12, 12, 4)
    asset = http.post(
        prefix + "/assets/upload",
        params={"name": "test.nii"},
        content=nib.Nifti1Image(image, np.eye(4)).to_bytes(),
    ).json()
    base = "/api/assets/" + asset["id"]
    mask = np.zeros(image.shape, np.uint8)
    mask[4:8, 4:8, :] = 1
    mask[3, 4, 2] = 2
    proposal = Proposal(
        asset_id=asset["id"],
        project_id=setup["project_id"],
        model_ids=[setup["baseline_id"]],
        label_ids=[1],
        base_revision=0,
        prompt="",
        mask_key=service.artifacts.put_array(mask),
    )
    with service.store.transaction() as session:
        session.insert(proposal)
    url = "/api/proposals/" + proposal.id + "/start-draft"
    d = client.post(url)
    assert http.post(url).status_code == 409
    original = http.get(base + "/drafts/" + d["id"] + "?mode=annotation").content
    assert original == mask.tobytes()

    def save(draft, content):
        return http.post(
            base + "/mask-draft?mode=annotation&base_revision=0",
            content=content,
            headers={"X-Draft-Owner": draft["user_id"], "X-Draft-Version": draft["id"]},
        )

    mask[3, 4:7, 1] = 1
    mask[4, 4, 1] = 0
    mask[6, 8, 0] = 1
    edited = save(d, mask.tobytes()).json()
    url = base + "/drafts/" + edited["id"] + "/correction-preview"
    body = {"mode": "annotation", "index": 1, "radius": 1, "label_id": 1}
    preview = client.post(url, body)
    assert [(p["index"], p["added"], p["removed"]) for p in preview] == [(2, 2, 1)]
    assert http.post(url, json=body | {"selected": [0]}).status_code == 409
    changed = http.post(url, json=body | {"selected": [2]}).content
    assert np.frombuffer(changed, np.uint8).reshape(mask.shape)[3, 4, 2] == 2
    assert save(d, changed).status_code == 409
    updated = save(edited, changed).json()
    assert http.post(url, json=body).status_code == 409
    assert save(updated, mask.tobytes()).status_code == 200
    assert not service.store.list(Annotation, setup["project_id"])
    assert service.store.get(Proposal, proposal.id).status == "pending"


def test_dicom_shortlist_reports_exclusions():
    a = RemoteDicomSeries(study_uid="1", series_uid="1", patient_id="one", study_date="20250101")
    newer = a.model_copy(update={"series_uid": "2", "study_date": "20260101"})
    missing = a.model_copy(update={"series_uid": "3", "patient_id": ""})
    imported = a.model_copy(update={"series_uid": "4", "imported_asset_id": "existing"})
    result = shortlist([a, newer, newer, missing, imported], 10, True)
    assert result.items == [newer] and result.truncated
    assert result.excluded == {
        "Duplicate series": 1,
        "Same patient": 1,
        "Missing patient ID": 1,
        "Already imported": 1,
    }


def test_accepted_release_is_frozen_and_excludes_unsaved_work(client, seeded, http):
    setup, assets = seeded
    prefix = "/api/projects/" + setup["project_id"]
    asset = assets[0]["id"]
    path = "/api/assets/" + asset
    annotation = client.post(
        path + "/review",
        {
            "base_revision": 0,
            "covered_labels": [0, 1, 2],
            "mask": reference_mask(path),
        },
    )
    assert not client.get(prefix + "/release")["asset_ids"]
    decision = "/api/annotations/" + annotation["id"] + "/decision"
    client.post(decision, {"verdict": "accepted"})
    report = client.get(prefix + "/release")
    assert report["asset_ids"] == [asset] and report["structures"] == {"1": 1, "2": 1}
    body = {"release_fingerprint": report["fingerprint"], "asset_ids": [asset]}
    job = client.post(prefix + "/exports", body)
    client.wait(job["id"])
    client.post(decision, {"verdict": "changes_requested", "comment": "New issue"})
    assert http.post(prefix + "/exports", json=body).status_code == 409
    with ZipFile(io.BytesIO(http.get(f"/api/jobs/{job['id']}/export").content)) as archive:
        assert report["fingerprint"] in archive.read("dataset-card.md").decode()
        assert json.loads(archive.read("manifest.json"))["release"]["references"] == 1


@pytest.mark.parametrize(
    "case",
    json.loads((Path(__file__).parent / "fixtures/agent_prompts.json").read_text()),
    ids=lambda case: case["id"],
)
def test_agent_chat_opens_preview_without_jobs(http, client, seeded, case):
    options = case["arguments"]
    setup, _ = seeded
    service = http.app.state.services
    service.assistants.provider.queue = [
        call("load_skill", name="monailabel-project-agents"),
        call(case["tool"], **options),
    ]
    reply = client.post(
        f"/api/projects/{setup['project_id']}/assistant",
        {
            "message": case["prompt"],
            "request_id": "a" * 32,
        },
    )
    plan = reply["data"]["agent"]
    # Generate masks opens on a named model by its ID, and only on one of this project.
    plan.pop("model_ids", None)
    assert plan == {key: value for key, value in options.items() if key != "model_name"}
    assert not reply.get("job_id")


def test_chat_opens_generate_masks_with_what_the_prompt_named(http, client, seeded):
    """Labels are named where masks are made: a prompt fills the dialog and starts nothing."""
    setup, _ = seeded
    pid, model = setup["project_id"], setup["baseline_id"]
    service = http.app.state.services
    before = service.store.get(Project, pid)

    def ask(message, tool_name="plan_agent", **arguments):
        service.assistants.provider.queue = [
            call("load_skill", name="monailabel-project-agents"),
            call(tool_name, **arguments),
        ]
        reply = client.post(f"/api/projects/{pid}/assistant", {"message": message})
        assert reply["tools"] == [tool_name] and not reply.get("job_id")
        return reply["data"]["agent"], reply["message"]

    # A label of the project and a new one, the count and the model, as the prompt said.
    plan, message = ask(
        "Generate masks of region a and liver for two cases with Test segmenter.",
        task="prepare",
        targets=["region a", "liver", "Region_A"],
        limit=2,
        model_name="test segmenter",
    )
    assert plan == {
        "task": "prepare",
        "limit": 2,
        "targets": ["Region A", "Liver"],
        "model_ids": [model],
    }
    assert message == (
        "Generate masks opens in the workspace for Region A and Liver, on 2 cases, with "
        'Test segmenter. "Liver" is new to this project and becomes a label when you '
        "confirm. Nothing has started."
    )
    # Several new names, and no count or model: the dialog offers the rest.
    plan, message = ask(
        "Generate masks of spleen and liver.", task="prepare", targets=["spleen", "liver"]
    )
    assert plan == {"task": "prepare", "targets": ["Spleen", "Liver"]}
    assert message == (
        "Generate masks opens in the workspace for Spleen and Liver. Choose the model there. "
        "Spleen and Liver are new to this project and become labels when you confirm. "
        "Nothing has started."
    )
    # Only the user's own words choose the model.
    plan, message = ask(
        "Generate masks of liver for two cases.",
        task="prepare",
        targets=["Liver"],
        limit=2,
        model_name="Test segmenter",
    )
    assert plan == {"task": "prepare", "limit": 2, "targets": ["Liver"]}
    assert "Test segmenter" not in message and "Choose the model there." in message
    # A model that is not here is said, and left to the dialog.
    plan, message = ask(
        "Generate masks of liver with Atlas.",
        task="prepare",
        targets=["Liver"],
        model_name="Atlas",
    )
    assert plan == {"task": "prepare", "targets": ["Liver"]}
    assert 'No model here is named "Atlas", so choose the model there.' in message
    # The first word of a model's name is enough to name it.
    plan, message = ask(
        "Generate masks of liver with the test model.",
        task="prepare",
        targets=["Liver"],
        model_name="Test segmenter",
    )
    assert plan == {"task": "prepare", "targets": ["Liver"], "model_ids": [model]}
    assert "for Liver, with Test segmenter." in message
    # One name in the field of the other plans is taken as well.
    plan, _ = ask("Generate masks of liver.", task="prepare", target="liver")
    assert plan == {"task": "prepare", "targets": ["Liver"]}
    # Nothing was named: the dialog opens as its button opens it.
    plan, message = ask(
        "Generate masks for two cases. Let me choose the model before running.",
        task="prepare",
        limit=2,
    )
    assert plan == {"task": "prepare", "limit": 2}
    assert message == (
        "Generate masks opens in the workspace on 2 cases. Choose the model there. "
        "Nothing has started."
    )

    # The other plans take one label, also when it arrives as a list.
    plan, _ = ask(
        "Rank three cases by disagreement on Region A.",
        task="rank",
        strategy="target",
        limit=3,
        targets=["Region A"],
    )
    assert plan == {"task": "rank", "strategy": "target", "limit": 3, "target": "Region A"}

    # A request for a batch that asks to generate masks, or in which the user names no
    # model, opens the same dialog instead of starting. Chat chooses no model by itself.
    plan, message = ask(
        "Generate masks of liver for two cases with Test segmenter.",
        "annotate_batch",
        targets=["Liver"],
        limit=2,
        model_name="Test segmenter",
    )
    assert plan == {"task": "prepare", "limit": 2, "targets": ["Liver"], "model_ids": [model]}
    assert message.startswith(
        "Generate masks opens in the workspace for Liver, on 2 cases, with Test segmenter."
    )
    plan, message = ask(
        "Segment liver and region a in three cases and submit them for review.",
        "annotate_batch",
        targets=["Liver", "Region A"],
        limit=3,
        # The planner chose this model. The user did not name it.
        model_name="Test segmenter",
        submit_for_review=True,
    )
    assert plan == {"task": "prepare", "limit": 3, "targets": ["Liver", "Region A"]}
    assert message == (
        "Generate masks opens in the workspace for Liver and Region A, on 3 cases. "
        'Choose the model there. "Liver" is new to this project and becomes a label when '
        "you confirm. The masks appear in My Work, where you send them to review. Nothing "
        "has started."
    )
    # Labels of the project do not start a batch either: their default models are not
    # the user's choice.
    plan, message = ask(
        "Segment Region A in three cases.",
        "annotate_batch",
        targets=["Region A"],
        limit=3,
    )
    assert plan == {"task": "prepare", "limit": 3, "targets": ["Region A"]}
    assert message == (
        "Generate masks opens in the workspace for Region A, on 3 cases. Choose the "
        "model there. Nothing has started."
    )
    # A hosted model that is the project's default is neither used nor named.
    hosted = ModelRecord(name="External", provider="http-mask", project_id=pid, label_ids=[0, 1])
    with service.store.transaction() as session:
        session.insert(hosted)
        session.update(
            session.get(Project, pid).model_copy(
                update={"annotation_model_id": hosted.id, "defaults": {1: hosted.id}}
            )
        )
    before = service.store.get(Project, pid)
    # Named by the user, it waits for the approval that the plan requires, on either tool.
    for tool_name, arguments in (
        ("plan_agent", {"task": "prepare", "targets": ["liver"], "model_name": "External"}),
        ("annotate_batch", {"targets": ["liver"], "model_name": "External"}),
    ):
        plan, message = ask(
            "Segment the liver in two cases with External.", tool_name, limit=2, **arguments
        )
        assert plan == {
            "task": "prepare",
            "limit": 2,
            "targets": ["Liver"],
            "model_ids": [hosted.id],
        }
        assert message == (
            "Generate masks opens in the workspace for Liver, on 2 cases, with External. "
            '"Liver" is new to this project and becomes a label when you confirm. External '
            "runs outside this workspace. Review the plan and approve sending images to it "
            "before anything starts. No images have been sent."
        )
    for arguments in ({}, {"model_name": "External"}, {"model_id": hosted.id}):
        plan, message = ask(
            "Segment spleen and liver in three cases.",
            "annotate_batch",
            targets=["Spleen", "Liver"],
            limit=3,
            **arguments,
        )
        assert plan == {"task": "prepare", "limit": 3, "targets": ["Spleen", "Liver"]}
        assert message == (
            "Generate masks opens in the workspace for Spleen and Liver, on 3 cases. Choose "
            "the model there. Spleen and Liver are new to this project and become labels "
            "when you confirm. Nothing has started."
        )

    # A model that the planner proposed and that is not here is no reason to refuse.
    plan, message = ask(
        "Run batch segmentation for liver and pancreas on 4 cases.",
        "annotate_batch",
        targets=["liver", "pancreas"],
        limit=4,
        model_name="Atlas",
    )
    assert plan == {"task": "prepare", "limit": 4, "targets": ["Liver", "Pancreas"]}
    assert "Atlas" not in message

    # None of it added a label or started a job.
    assert service.store.get(Project, pid) == before
    assert service.store.list(Job, pid) == []


def test_next_cases_returns_a_model_free_pick_or_a_prediction_preview(http, client, seeded):
    setup, _ = seeded
    pid = setup["project_id"]
    requested = request_tool(
        http, pid, "Pick one random case", "next_cases", strategy="random", limit=1
    )
    assert len(client.wait(requested.json()["job_id"])["items"]) == 1
    review = request_tool(
        http, pid, "Rank two cases by disagreement", "next_cases", strategy="disagreement", limit=2
    ).json()
    assert not review["job_id"]
    assert review["data"]["agent"] == {
        "task": "rank",
        "strategy": "disagreement",
        "limit": 2,
        "model_ids": [],
    }


def test_model_disagreement_opens_ranking_instead_of_a_second_read(http, client, seeded):
    setup, _ = seeded
    http.app.state.services.assistants.provider.queue = [
        call("load_skill", name="monailabel-project-agents"),
        call("plan_agent", task="compare", strategy="disagreement", limit=2),
    ]
    reply = client.post(
        f"/api/projects/{setup['project_id']}/assistant",
        {"message": "Compare two models to find the two cases with the most disagreement"},
    )
    assert reply["data"]["agent"] == {"task": "rank", "strategy": "disagreement", "limit": 2}
    assert not reply.get("job_id")


def test_effort_ranking_includes_tied_sizes_and_bounds_the_time_penalty():
    sample = Asset(
        name="CT",
        project_id="p",
        group_id="g",
        image_key="source",
        spatial_shape=[32, 32, 32],
        kind="volume3d",
        split="pool",
    )
    observations = [(sample.model_copy(update={"group_id": str(i)}), 10 * i) for i in range(1, 8)]
    assert estimate_time(sample, observations[:2]) is None
    distant = sample.model_copy(update={"spatial_shape": [512, 512, 64]})
    assert estimate_time(sample, [*reversed(observations), (distant, 999)]) == 40

    items = [
        WorkItem(asset_id=key, score=1, reason="", estimated_seconds=seconds)
        for key, seconds in [("slow", 1000), ("typical", 40), ("fast", 1)]
    ]
    ranked = choose(
        SelectionRequest(strategy="cost"),
        items,
        {r.asset_id: r.asset_id for r in items},
        [(vector, 0.0) for vector in np.eye(3)],
    )
    assert [r.asset_id for r in ranked] == ["fast", "typical", "slow"]
    assert ranked[0].score == 2
    assert ranked[-1].score == pytest.approx(0.65 * 0.5 + 0.35)


def test_source_plane_and_entropy_group_sampling():
    asset = Asset(
        name="test",
        project_id="p",
        group_id="a",
        image_key="x",
        spatial_shape=[4, 4, 4],
        kind="volume3d",
        split="pool",
    )
    empty = np.zeros(asset.spatial_shape, np.uint8)
    mask = empty.copy()
    mask[:, :, 2] = 1
    assert disagreement(asset, mask, empty, {1: "Target"}).slice_index == 2
    assert disagreement(asset, empty, empty, {1: "Target"}).disagreement is None
    items = [WorkItem(asset_id=k, score=0, reason="") for k in "abc"]
    groups = {"a": "one", "b": "one", "c": "two"}
    scores = [{0: (0.8, 2), 1: (0.7, 1), 2: (0.5, 2)}] * 3
    result = scheduled_entropy(
        SelectionRequest(strategy="entropy"), items, groups, scores, 1, {1: "a", 2: "b"}
    )
    assert len(result) == 2 and len({groups[r.asset_id] for r in result}) == 2


def test_generate_masks_names_its_labels_and_adds_the_new_ones(http, client, monkeypatch):
    """A project without labels: images, a pretrained model, and names given with the run."""
    import gzip

    from monailabel.core.models import Project

    service = http.app.state.services
    project = client.post("/api/projects", {"name": "Imported volumes"})
    assert [label["name"] for label in project["labels"]] == ["Background"]
    prefix = "/api/projects/" + project["id"]
    for index in range(3):
        # Each case has pixels of its own: the same image twice is one image to the pool.
        volume = nib.Nifti1Image(np.full((8, 8, 8), index, dtype=np.float32), np.eye(4))
        upload = http.post(
            prefix + "/assets/upload",
            params={"name": f"scan-{index}.nii.gz", "group_id": f"patient-{index}"},
            content=gzip.compress(volume.to_bytes()),
        )
        assert upload.status_code == 201, upload.text
    vista = ModelRecord(
        project_id=project["id"], name="VISTA3D", provider="vista3d", read_only=True, label_ids=[0]
    )
    with service.store.transaction() as session:
        session.insert(vista)
    calls = []

    def predict(project, model, image, prompt, affine):
        calls.append(model.label_ids)
        mask = np.zeros(image.shape[:3], dtype=np.uint8)
        mask[2:5, 2:5, 2:5] = model.label_ids[-1]
        return mask

    monkeypatch.setattr(service.models, "predict", predict)

    def refused(body, path="/agents/preview"):
        response = http.post(prefix + path, json=body)
        assert response.status_code == 422, response.text
        return response.json()["detail"]

    def body(*names, task="prepare", **opts):
        return {
            "task": task,
            "targets": list(names),
            "options": {"model_ids": [vista.id], "limit": 1, **opts},
        }

    # The model is offered although the project has no label for it yet, with what it
    # segments, in the words a person reads.
    offered = client.get(prefix + "/agents")["models"]
    assert [(m["model_id"], m["label_ids"]) for m in offered] == [(vista.id, [])]
    assert len(offered[0]["names"]) == 118
    assert {"Spleen", "Liver", "Right kidney", "Vertebrae L5"} <= set(offered[0]["names"])
    # Nothing is segmented until a label is named, and only what the model segments.
    assert refused(body()) == (
        "Name the labels for VISTA3D to segment. "
        "This project has no label of its own that it segments."
    )
    assert refused(body("spleen", "unicorn horn")) == "VISTA3D cannot segment: Unicorn horn."
    assert refused(body("Background")) == (
        "Background is what no label covers. Name the labels to segment."
    )
    assert refused(body("  ")) == "A label name has 1 to 80 characters."
    assert refused(body("spleen", task="rank", strategy="entropy")) == (
        "Only Generate masks names the labels it segments."
    )
    # A preview says what the run would add, and adds nothing.
    plan = client.post(prefix + "/agents/preview", body("spleen", " SPLEEN "))
    assert (plan["targets"], plan["added"], plan["limit"]) == (["Spleen"], ["Spleen"], 1)
    assert client.get(prefix) == project
    # Confirming it adds the label, makes the model its default, and segments it.
    job = client.post(
        prefix + "/agents/run",
        {"request": body("spleen", " SPLEEN "), "fingerprint": plan["fingerprint"]},
    )
    first = client.wait(job["id"])
    assert len(first["proposal_ids"]) == 1 and not first["failed"]
    assert calls == [[0, 1]]
    saved = service.store.get(Project, project["id"])
    assert [(label.id, label.name) for label in saved.labels] == [(0, "Background"), (1, "Spleen")]
    assert saved.defaults == {1: vista.id}
    assert [p.label_ids for p in service.store.list(Proposal, project["id"])] == [[1]]
    # A second run names one label the project has by now and one more.
    plan = client.post(prefix + "/agents/preview", body("Spleen", "right kidney"))
    assert (plan["targets"], plan["added"]) == (["Spleen", "Right kidney"], ["Right kidney"])
    job = client.post(
        prefix + "/agents/run",
        {"request": body("Spleen", "right kidney"), "fingerprint": plan["fingerprint"]},
    )
    second = client.wait(job["id"])
    assert second["asset_ids"] != first["asset_ids"] and not second["failed"]
    assert calls == [[0, 1], [0, 1, 2]]
    saved = service.store.get(Project, project["id"])
    assert [label.name for label in saved.labels] == ["Background", "Spleen", "Right kidney"]
    # What was previewed before the label was added is stale, and is refused as such.
    stale = http.post(
        prefix + "/agents/run",
        json={"request": body("Spleen", "right kidney"), "fingerprint": plan["fingerprint"]},
    )
    assert stale.status_code == 409
    # With labels of its own, the run needs no names, and the list offers the rest.
    plan = client.post(prefix + "/agents/preview", body())
    assert (plan["targets"], plan["added"]) == (["Spleen", "Right kidney"], [])
    offered = client.get(prefix + "/agents")["models"][0]
    assert offered["label_ids"] == [1, 2]
    assert len(offered["names"]) == 116 and "Spleen" not in offered["names"]


def test_a_trained_model_segments_only_its_own_labels(http, client, seeded):
    from monailabel.core.models import Project

    setup, _ = seeded
    service = http.app.state.services
    prefix = "/api/projects/" + setup["project_id"]
    before = service.store.get(Project, setup["project_id"])
    known = before.labels[1].name
    request = {
        "task": "prepare",
        "targets": [known, "pancreas"],
        "options": {"model_ids": [setup["baseline_id"]], "limit": 1},
    }
    response = http.post(prefix + "/agents/preview", json=request)
    assert response.status_code == 422
    assert response.json()["detail"] == "Test segmenter cannot segment: Pancreas."
    assert service.store.get(Project, setup["project_id"]) == before
    # It offers no names beyond the project's labels, and takes those by name.
    offered = next(
        m for m in client.get(prefix + "/agents")["models"] if m["model_id"] == setup["baseline_id"]
    )
    assert offered["names"] == []
    request["targets"] = [known.upper()]
    plan = client.post(prefix + "/agents/preview", request)
    assert (plan["targets"], plan["added"]) == ([known], [])


def test_planned_labels_are_the_ones_a_run_would_add():
    from monailabel.core.errors import DomainError
    from monailabel.core.models import Label, Project
    from monailabel.server.labels import label_names, with_labels

    project = Project(
        name="P",
        labels=[Label(id=0, name="Background"), Label(id=4, name="Kidney left")],
        label_id_high_watermark=6,
    )
    assert label_names([" spleen ", "Spleen", "kidney_left", "Kidney left"]) == [
        "spleen",
        "kidney_left",
    ]
    # Nothing named, or only what the project has, is the project itself.
    assert with_labels(project, []) == (project, [], [])
    assert with_labels(project, ["KIDNEY_LEFT", "background"]) == (project, [4, 0], [])
    # A new name takes the ID after the highest one ever given, as a saved label would.
    planned, ids, added = with_labels(project, ["spleen", "kidney_left", "liver"])
    assert (ids, added) == ([7, 4, 8], ["Spleen", "Liver"])
    assert [(label.id, label.name) for label in planned.labels[2:]] == [(7, "Spleen"), (8, "Liver")]
    assert planned.version == project.version and planned.label_id_high_watermark == 8
    assert len(project.labels) == 2
    with pytest.raises(DomainError, match="1 to 80 characters"):
        with_labels(project, ["x" * 81])
    with pytest.raises(DomainError, match="32-label limit"):
        with_labels(project, [f"label {index}" for index in range(31)])
