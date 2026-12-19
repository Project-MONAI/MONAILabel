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

import threading
from uuid import uuid4

import pytest

from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.errors import NotFound
from monailabel.core.models import Asset, Job, JobStatus, ModelRecord, Snapshot
from monailabel.server.deletion import cleanup_storage
from monailabel.server.jobs import Outcome


def delete_project(http, project):
    return http.request(
        "DELETE",
        f"/api/projects/{project['id']}",
        json={"confirmation_name": project["name"]},
    )


def submit(client, asset):
    mask = client.get(f"/api/assets/{asset['id']}/fixture")["mask"]
    annotation = client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": 0, "mask": mask, "covered_labels": [0, 1, 2]},
    )
    client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})
    return annotation


def test_project_delete_cascades_records_but_preserves_other_projects_and_shared_blobs(
    http, client, seeded
):
    setup, assets = seeded
    service = http.app.state.services
    project = client.get(f"/api/projects/{setup['project_id']}")
    second = client.post("/api/projects", {"name": "Keep me"})
    credential = service.secrets.save(project["id"], "Fixture credential", "not-a-real-key")
    submit(client, assets[0])
    client.post(f"/api/projects/{project['id']}/snapshots")
    planner = service.assistants.provider
    planner.queue = [
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id=uuid4().hex, name="inspect_workspace", arguments={"collection": "models"}
                )
            ],
        ),
        ChatMessage(role="assistant", content="Available models"),
    ]
    client.post(f"/api/projects/{project['id']}/assistant", {"message": "List models"})
    with service.store.transaction() as session:
        conversations = [
            row[0]
            for row in session.connection.execute(
                "SELECT id FROM records WHERE kind='Conversation' AND project_id=?",
                (project["id"],),
            )
        ]
        # Simulate an old receipt without project_id: it still needs cascading.
        session.connection.execute("UPDATE records SET project_id=NULL WHERE kind='ToolExecution'")
    shared = service.artifacts.put(b"shared-checkpoint")
    private = service.artifacts.put(b"private-checkpoint")
    for pid, key in [(project["id"], private), (second["id"], shared)]:
        with service.store.transaction() as session:
            session.insert(
                ModelRecord(
                    project_id=pid,
                    name="Checkpoint",
                    provider="fixture",
                    label_ids=[0],
                    state_key=service.artifacts.put_json({"weights": key}),
                )
            )
    assert delete_project(http, project).status_code == 200
    assert http.get(f"/api/projects/{project['id']}").status_code == 404
    assert http.get(f"/api/assets/{assets[0]['id']}/image").status_code == 404
    assert client.get("/api/auth/me")["username"] == "owner"
    assert client.get(f"/api/projects/{second['id']}")["name"] == "Keep me"
    with service.store.transaction() as session:
        assert not session.connection.execute(
            "SELECT id FROM records WHERE project_id=?", (project["id"],)
        ).fetchall()
        assert not session.connection.execute(
            "SELECT id FROM records WHERE kind='EncryptedCredential' AND id=?", (credential.id,)
        ).fetchall()
        assert not session.connection.execute(
            "SELECT id FROM records WHERE kind='ToolExecution' "
            "AND json_extract(data,'$.conversation_id')=?",
            (conversations[0],),
        ).fetchall()
    # Online deletion retains CAS data until a quiescent startup can collect it safely.
    assert service.artifacts.path(private).exists()
    cleanup_storage(service.store, service.artifacts)
    assert not service.artifacts.path(private).exists()
    assert service.artifacts.read(shared) == b"shared-checkpoint"


def test_asset_batch_delete_removes_selected_revisions_only(http, client, seeded):
    setup, assets = seeded
    annotation = submit(client, assets[0])
    ids = [a["id"] for a in assets[:2]]
    response = http.request(
        "DELETE", f"/api/projects/{setup['project_id']}/assets", json={"asset_ids": ids}
    )
    assert response.status_code == 200 and set(response.json()["asset_ids"]) == set(ids)
    assert len(client.get(f"/api/projects/{setup['project_id']}/assets")) == 10
    assert http.get(f"/api/annotations/{annotation['id']}/mask.bin").status_code == 404
    assert http.get(f"/api/assets/{assets[2]['id']}/image").status_code == 200
    assert client.get(f"/api/projects/{setup['project_id']}/decisions") == []


def test_snapshot_files_cannot_be_deleted_individually_and_batch_is_atomic(http, client, seeded):
    setup, assets = seeded
    submit(client, assets[0])
    snapshot = client.post(f"/api/projects/{setup['project_id']}/snapshots")
    original = http.app.state.services.store.get(Snapshot, snapshot["id"])
    response = http.request(
        "DELETE",
        f"/api/projects/{setup['project_id']}/assets",
        json={"asset_ids": [a["id"] for a in assets[:2]]},
    )
    assert response.status_code == 409 and "snapshot" in response.json()["detail"]
    assert len(client.get(f"/api/projects/{setup['project_id']}/assets")) == len(assets)
    assert http.app.state.services.store.get(Snapshot, snapshot["id"]) == original
    assert http.delete(f"/api/assets/{assets[1]['id']}").status_code == 200


@pytest.mark.parametrize("role", ["annotator", "reviewer", "outsider"])
def test_only_project_managers_can_delete(http, client, seeded, role):
    setup, assets = seeded
    project = client.get(f"/api/projects/{setup['project_id']}")
    user = client.post("/api/auth/users", {"username": role, "password": "test-password-1234"})
    if role != "outsider":
        client.request(
            "PUT",
            f"/api/projects/{project['id']}/members",
            {"user_id": user["id"], "roles": [role]},
        )
    client.post("/api/auth/login", {"username": role, "password": "test-password-1234"})
    assert delete_project(http, project).status_code == 403
    assert http.delete(f"/api/assets/{assets[0]['id']}").status_code == 403
    assert (
        http.request(
            "DELETE", f"/api/projects/{project['id']}/assets", json={"asset_ids": [assets[0]["id"]]}
        ).status_code
        == 403
    )


def test_confirmation_scope_and_active_job_guards(http, client, seeded):
    setup, assets = seeded
    project = client.get(f"/api/projects/{setup['project_id']}")
    assert delete_project(http, dict(project, name="wrong")).status_code == 422
    other = client.post("/api/demo")
    foreign = client.get(f"/api/projects/{other['project_id']}/assets")[0]
    assert (
        http.request(
            "DELETE",
            f"/api/projects/{project['id']}/assets",
            json={"asset_ids": [assets[0]["id"], foreign["id"]]},
        ).status_code
        == 422
    )
    service = http.app.state.services
    job = Job(project_id=project["id"], kind="annotate", request={}, status=JobStatus.RUNNING)
    with service.store.transaction() as session:
        session.insert(job)
    assert delete_project(http, project).status_code == 409
    assert http.delete(f"/api/assets/{assets[0]['id']}").status_code == 409
    assert len(client.get(f"/api/projects/{project['id']}/assets")) == len(assets)


def test_late_upload_snapshot_and_chat_writes_cannot_resurrect_deleted_resources(
    http, client, seeded
):
    setup, assets = seeded
    service = http.app.state.services
    asset = service.store.get(Asset, assets[0]["id"])
    assert http.delete(f"/api/assets/{asset.id}").status_code == 200
    with pytest.raises(NotFound), service.store.transaction() as session:
        session.insert(asset)
    with pytest.raises(NotFound), service.store.transaction() as session:
        session.insert(
            Job(project_id=setup["project_id"], kind="annotate", request={"asset_id": asset.id})
        )
    project = client.get(f"/api/projects/{setup['project_id']}")
    assert delete_project(http, project).status_code == 200
    with pytest.raises(NotFound), service.store.transaction() as session:
        session.insert(
            ModelRecord(
                project_id=project["id"], name="Late checkpoint", provider="fixture", label_ids=[0]
            )
        )


def test_cancelled_worker_cannot_publish_after_project_deletion(http, client, seeded):
    setup, _ = seeded
    service = http.app.state.services
    project = client.get(f"/api/projects/{setup['project_id']}")
    started, finish = threading.Event(), threading.Event()
    model = ModelRecord(
        project_id=project["id"], name="Late model", provider="fixture", label_ids=[0]
    )

    def work(ctx):
        started.set()
        assert finish.wait(5)
        return Outcome({"model_id": model.id}, [model])

    try:
        job = service.jobs.submit("train", project["id"], {}, work)
        assert started.wait(5)
        service.jobs.cancel(job.id)
        assert delete_project(http, project).status_code == 200
    finally:
        finish.set()
        service.jobs.close()
    assert not service.store.list(ModelRecord, project["id"])
    assert not service.store.list(Job, project["id"])


def imported_image(service, project_id, name, labels=()):
    import io

    from PIL import Image

    from monailabel.core.models import ImageMetadata

    stream = io.BytesIO()
    Image.new("RGB", (4, 4), "gray").save(stream, format="PNG")
    return service.datasets.import_content(
        project_id, ImageMetadata(name=name), stream.getvalue(), source_labels=list(labels)
    )


def test_imported_viewer_mask_and_last_synthetic_sample_cleanup(http, client):
    project_id = client.post("/api/demo")["project_id"]
    prefix = f"/api/projects/{project_id}"
    fixtures = [a["id"] for a in client.get(prefix + "/assets")]
    service = http.app.state.services
    service.dataset_templates.ensure_labels(project_id, {1: "Spleen", 2: "Liver"})
    asset = imported_image(service, project_id, "scan.png")
    labels = {label["name"]: label["id"] for label in client.get(prefix)["labels"]}
    spleen, liver = labels["Spleen"], labels["Liver"]
    path = f"/api/assets/{asset.id}/review-mask"
    response = http.post(
        path,
        params={"base_revision": 0, "covered_labels": [0, 1, 2, spleen, liver]},
        content=bytes([spleen]) + bytes(15),
    )
    assert response.status_code == 201, response.text
    assert response.json()["covered_labels"] == [0, spleen, liver]
    report = client.get(f"/api/annotations/{response.json()['id']}/quality")
    assert [row["name"] for row in report["structures"]] == ["Spleen", "Liver"]
    assert report["structures"][1]["flags"] == ["Empty"]
    response = http.request("DELETE", prefix + "/assets", json={"asset_ids": fixtures[:-1]})
    assert response.status_code == 200
    assert len(client.get(prefix)["labels"]) == 5
    assert http.delete(f"/api/assets/{fixtures[-1]}").status_code == 200
    assert [label["id"] for label in client.get(prefix)["labels"]] == [0, spleen, liver]


def test_imported_viewer_mask_keeps_painted_and_declared_demo_labels(http, client):
    project_id = client.post("/api/demo")["project_id"]
    service = http.app.state.services
    spleen = service.dataset_templates.ensure_labels(project_id, {1: "Spleen"})[1]
    asset = imported_image(service, project_id, "scan.png", ["Structure B"])
    response = http.post(
        f"/api/assets/{asset.id}/review-mask",
        params={"base_revision": 0, "covered_labels": [0, 1, 2, spleen]},
        content=bytes([1, spleen]) + bytes(14),
    )
    assert response.status_code == 201, response.text
    assert response.json()["covered_labels"] == [0, 1, 2, spleen]


def test_delete_cleans_imported_structures_defaults_and_never_reuses_ids(
    http, client, tmp_path, monkeypatch
):
    from monailabel.core.models import Project
    from monailabel.core.video import VideoImport, VideoMetadata

    service = http.app.state.services
    project = client.post("/api/projects", {"name": "Mixed sources"})
    prefix = f"/api/projects/{project['id']}"
    clip = tmp_path / "synthetic.avi"
    clip.write_bytes(b"synthetic video fixture")
    monkeypatch.setattr(
        "monailabel.server.video.assets.probe_video",
        lambda path: VideoMetadata(
            width=4, height=4, timestamps=[0.0], duration=1, codec="fixture"
        ),
    )
    video = service.videos.import_file(
        project["id"], VideoImport(name=clip.name, group_id="procedure", labels=["Snare"]), clip
    )
    assert video.source_labels == ["snare"]
    spleen = service.dataset_templates.ensure_labels(project["id"], {1: "Spleen"})[1]
    image = imported_image(service, project["id"], "spleen.png", ["spleen"])
    model = ModelRecord(
        project_id=project["id"], name="Promptable base", provider="fixture", label_ids=[0]
    )
    with service.store.transaction() as session:
        session.insert(model)
        current = session.get(Project, project["id"])
        session.update(current.model_copy(update={"defaults": {1: model.id, spleen: model.id}}))
    assert (
        http.request("DELETE", prefix + "/assets", json={"asset_ids": [video.id]}).status_code
        == 200
    )
    current = client.get(prefix)
    assert [(label["id"], label["name"]) for label in current["labels"]] == [
        (0, "Background"),
        (spleen, "Spleen"),
    ]
    assert current["defaults"] == {str(spleen): model.id}
    assert current["protocol_version"] == project["protocol_version"]
    assert client.get(f"/api/assets/{image.id}")["source_labels"] == ["spleen"]
    assert http.delete(f"/api/assets/{image.id}").status_code == 200
    cleared = client.get(prefix)
    assert [label["id"] for label in cleared["labels"]] == [0]
    assert cleared["defaults"] == {}
    assert service.store.get(ModelRecord, model.id) == model
    # Old downloaded masks must never silently acquire a different structure name.
    liver = service.dataset_templates.ensure_labels(project["id"], {1: "Liver"})[1]
    assert liver > spleen
    assert [label["name"] for label in client.get(prefix)["labels"]] == ["Background", "Liver"]


def test_partial_delete_preserves_shared_structure_then_clears_last_legacy_sample(http, client):
    project = client.post(
        "/api/projects",
        {
            "name": "Shared targets",
            "labels": [{"id": 0, "name": "Background"}, {"id": 9, "name": "Spleen"}],
        },
    )
    service = http.app.state.services
    first = imported_image(service, project["id"], "first.png", ["Spleen"])
    second = imported_image(service, project["id"], "second.png", ["Spleen"])
    assert http.delete(f"/api/assets/{first.id}").status_code == 200
    assert [label["id"] for label in client.get(f"/api/projects/{project['id']}")["labels"]] == [
        0,
        9,
    ]
    # Existing workspace records have no provenance field. Last-sample deletion
    # still clears their unused definitions rather than leaving stale structures.
    with service.store.transaction() as session:
        session.update(second.model_copy(update={"source_labels": []}))
    assert http.delete(f"/api/assets/{second.id}").status_code == 200
    assert [label["id"] for label in client.get(f"/api/projects/{project['id']}")["labels"]] == [0]


def test_deletion_keeps_saved_model_targets_and_other_project_labels(http, client):
    from monailabel.core.evaluation import EvaluationSet
    from monailabel.core.models import Learner, Project

    project = client.post(
        "/api/projects",
        {
            "name": "Keep model",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 1, "name": "Snare"},
                {"id": 2, "name": "Spleen"},
            ],
        },
    )
    other = client.post("/api/projects", {"name": "Unrelated", "labels": project["labels"]})
    service = http.app.state.services
    image = imported_image(service, project["id"], "source.png")
    model = ModelRecord(
        project_id=project["id"], name="Fixed targets", provider="fixture", label_ids=[0, 1]
    )
    evaluation = EvaluationSet(
        project_id=project["id"],
        name="Model evaluation",
        cohort_groups=[image.group_id],
        member_groups=[image.group_id],
    )
    learner = Learner(
        project_id=project["id"],
        name="Retained setup",
        recipe="fixture",
        label_ids=[0, 1],
        protocol_version=project["protocol_version"],
        evaluation_set_id=evaluation.id,
    )
    with service.store.transaction() as session:
        for record in (model, evaluation, learner):
            session.insert(record)
    assert http.delete(f"/api/assets/{image.id}").status_code == 200
    assert [label["id"] for label in client.get(f"/api/projects/{project['id']}")["labels"]] == [
        0,
        1,
    ]
    assert service.store.get(Project, other["id"]).labels == Project.model_validate(other).labels

    assert service.store.get(EvaluationSet, evaluation.id).member_groups == []


def test_deletion_checks_historical_masks_not_just_latest_coverage(http, client):
    import numpy as np

    from monailabel.core.models import Annotation

    project = client.post(
        "/api/projects",
        {
            "name": "Mask history",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 1, "name": "Snare"},
                {"id": 2, "name": "Spleen"},
            ],
        },
    )
    service = http.app.state.services
    removed = imported_image(service, project["id"], "remove.png", ["Snare"])
    kept = imported_image(service, project["id"], "keep.png", ["Spleen"])
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[0, 0] = 1
    annotation = Annotation(
        project_id=project["id"],
        asset_id=kept.id,
        revision=1,
        mask_key=service.artifacts.put_array(mask),
        covered_labels=[0, 2],
        reviewer="fixture",
    )
    with service.store.transaction() as session:
        session.insert(annotation)
    assert http.delete(f"/api/assets/{removed.id}").status_code == 200
    assert [label["id"] for label in client.get(f"/api/projects/{project['id']}")["labels"]] == [
        0,
        1,
        2,
    ]
    np.testing.assert_array_equal(service.artifacts.array(annotation.mask_key), mask)


def test_asset_deletion_removes_indirect_job_logs_and_receipts(http, client):
    from monailabel.core.chat import Conversation, ToolExecution
    from monailabel.core.models import JobLog

    project = client.post("/api/projects", {"name": "Related records"})
    service = http.app.state.services
    image = imported_image(service, project["id"], "source.png")
    job = Job(
        project_id=project["id"],
        kind="annotate",
        request={"asset_id": image.id},
        status=JobStatus.SUCCEEDED,
    )
    log = JobLog(project_id=project["id"], job_id=job.id, sequence=1, message="Completed")
    conversation = Conversation(project_id=project["id"], user_id="fixture", asset_id=image.id)
    receipt = ToolExecution(
        project_id=project["id"], conversation_id=conversation.id, request_hash="fixture"
    )
    with service.store.transaction() as session:
        for record in (job, log, conversation, receipt):
            session.insert(record)
    assert http.delete(f"/api/assets/{image.id}").status_code == 200
    for model in (Job, JobLog, Conversation, ToolExecution):
        assert not service.store.list(model, project["id"])
