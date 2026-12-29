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

import os
from types import SimpleNamespace

import pytest
from chat_fixture import request_tool
from volume_fixture import reference_mask, small_project

from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.errors import DomainError
from monailabel.core.models import Job, JobStatus, Project, User
from monailabel.providers.remote import parse_config
from monailabel.server.secrets import Secrets
from monailabel.server.storage import Store


def sign_in(http, username):
    response = http.post(
        "/api/auth/login", json={"username": username, "password": "test-password-1234"}
    )
    assert response.status_code == 200


def test_workspace_key_recovery_and_private_storage(tmp_path):
    directory = tmp_path / "new"
    store = Store(directory / "monailabel.sqlite3")
    keys = Secrets(store, directory)
    saved = keys.save("project", "model", "fixture-value")
    key = directory / "secrets.key"
    if os.name == "posix":
        for path in (directory, store.path, key):
            assert path.stat().st_mode & 0o077 == 0
    backup = key.rename(tmp_path / "backup")
    with pytest.raises(DomainError, match="Restore secrets.key"):
        Secrets(store, directory)
    assert not key.exists()
    backup.rename(key)
    assert Secrets(store, directory).resolve("project", saved.id) == "fixture-value"


def test_large_json_checks_session_before_parsing_and_bounds_account_requests(http):
    data = b" " * 8192 + b'{"name":"Example"}'
    headers = {"Content-Type": "application/json"}
    assert http.post("/api/projects", content=data, headers=headers).status_code == 201
    http.cookies.clear()
    for path, status in [
        ("/api/auth/login", 413),
        ("/api/auth/setup", 413),
        ("/api/projects", 401),
    ]:
        for body in (data, iter([data[:4096], data[4096:]])):
            assert http.post(path, content=body, headers=headers).status_code == status


@pytest.mark.parametrize(
    "headers",
    [
        [("origin", "")],
        [("origin", "http://[")],
        [("origin", "http://testserver/extra")],
        [("origin", "http://testserver"), ("origin", "https://other.test")],
        [("sec-fetch-site", "cross-site")],
    ],
)
def test_invalid_browser_write_context_is_rejected(http, headers):
    assert http.post("/api/auth/logout", headers=headers).status_code == 403
    assert http.get("/api/auth/me").status_code == 200
    assert http.post("/api/auth/logout", headers={"origin": "http://testserver"}).is_success


def test_authentication_and_origin_boundary(http):
    assert (
        http.post(
            "/api/auth/setup", json={"username": "second", "password": "test-password-1234"}
        ).status_code
        == 409
    )
    foreign = {"Origin": "https://malicious.example"}
    assert (
        http.post("/api/projects", json={"name": "Elsewhere"}, headers=foreign).status_code == 403
    )
    assert http.get("/api/projects", headers={"host": "malicious.example"}).status_code == 400
    http.post("/api/auth/logout")
    assert http.get("/api/projects").status_code == 401
    assert http.post("/api/projects", json={"name": "Signed out"}).status_code == 401
    assert (
        http.post(
            "/api/auth/login", json={"username": "owner", "password": "incorrect-password"}
        ).status_code
        == 401
    )


@pytest.mark.parametrize("role", ["annotator", "reviewer"])
def test_project_roles_are_enforced_everywhere(http, client, seeded, role):
    setup, assets = seeded
    pid, aid = setup["project_id"], assets[0]["id"]
    own = client.get("/api/auth/me")
    user = client.post("/api/auth/users", {"username": role, "password": "test-password-1234"})
    client.request("PUT", f"/api/projects/{pid}/members", {"user_id": user["id"], "roles": [role]})
    other = client.post(
        "/api/projects",
        {
            "name": "Other project",
            "labels": [
                {"id": 0, "name": "Background", "color": "#000000"},
                {"id": 1, "name": "Liver", "color": "#ff0000"},
            ],
        },
    )
    annotation = client.post(
        f"/api/assets/{aid}/review",
        {
            "base_revision": 0,
            "mask": reference_mask(aid),
            "covered_labels": [0, 1, 2],
        },
    )
    sign_in(http, role)
    assert [p["id"] for p in client.get("/api/projects")] == [pid]
    assert http.get(f"/api/projects/{other['id']}/assets").status_code == 403
    assert http.get(f"/api/projects/{pid}/credentials").status_code == 403
    assert http.post(f"/api/projects/{pid}/snapshots").status_code == 403
    assert (
        http.post(f"/api/projects/{pid}/assistant", json={"message": "create snapshot"}).status_code
        == 403
    )
    assert (
        http.post(
            "/api/assistant", json={"message": "configure models", "project_id": pid}
        ).status_code
        == 403
    )
    status = http.post(
        f"/api/annotations/{annotation['id']}/decision", json={"verdict": "accepted"}
    ).status_code
    assert status == (201 if role == "reviewer" else 403)
    status = http.post(f"/api/assets/{aid}/annotate", json={}).status_code
    assert status == (202 if role == "annotator" else 403)
    status = http.post(
        f"/api/assets/{aid}/review-mask",
        params={"base_revision": 1, "covered_labels": [0, 1, 2]},
        content=b"bad-size",
    ).status_code
    assert status == (422 if role == "annotator" else 403)
    status = http.post(
        f"/api/projects/{pid}/assistant",
        json={"message": "annotate this volume", "context": {"asset_id": aid}},
    ).status_code
    assert status == (200 if role == "annotator" else 403)
    assert (
        http.post(
            "/api/auth/users", json={"username": "escalate", "password": "test-password-1234"}
        ).status_code
        == 403
    )
    assert (
        http.put(
            f"/api/projects/{pid}/members", json={"user_id": user["id"], "roles": ["manager"]}
        ).status_code
        == 403
    )
    assert client.get("/api/auth/me")["id"] != own["id"]


def test_keys_are_private_rotatable_and_scoped(http, client, seeded):
    setup, assets = seeded
    pid = setup["project_id"]
    secret = "secret-value-do-not-leak-12345"
    cred = client.post(f"/api/projects/{pid}/credentials", {"name": "Inference", "api_key": secret})
    assert secret not in str(cred)
    model = client.post(
        f"/api/projects/{pid}/models",
        {
            "name": "Mask service",
            "provider": "http-mask",
            "label_ids": [0, 1, 2],
            "config": {"url": "https://example.org/predict", "credential_id": cred["id"]},
        },
    )
    assert secret not in str(model)
    service = http.app.state.services
    assert service.secrets.resolve(pid, cred["id"]) == secret
    assert secret.encode() not in service.store.path.read_bytes()
    invalid = http.post(f"/api/projects/{pid}/credentials", json={"name": "", "api_key": secret})
    assert invalid.status_code == 422 and secret not in invalid.text
    rotated = client.post(
        f"/api/projects/{pid}/credentials",
        {"name": "Rotated", "api_key": "replacement-secret", "credential_id": cred["id"]},
    )
    assert rotated["id"] == cred["id"]
    assert service.secrets.resolve(pid, cred["id"]) == "replacement-secret"
    other = small_project(client)["project_id"]
    assert (
        http.post(
            f"/api/projects/{other}/models",
            json={
                "name": "Wrong key scope",
                "provider": "http-mask",
                "label_ids": [0, 1, 2],
                "config": {"url": "https://example.org/predict", "credential_id": cred["id"]},
            },
        ).status_code
        == 403
    )
    user = client.post(
        "/api/auth/users", {"username": "disabled", "password": "test-password-1234"}
    )
    client.request("PUT", f"/api/auth/users/{user['id']}", {"active": False})
    assert (
        http.post(
            "/api/auth/login", json={"username": "disabled", "password": "test-password-1234"}
        ).status_code
        == 401
    )


def test_disabled_identity_invalidates_existing_tokens(http, client):
    user = client.post(
        "/api/auth/users", {"username": "temporary", "password": "test-password-1234"}
    )
    auth = http.app.state.services.auth
    identity = User.model_validate(user)
    token = auth.issue(identity)
    also_signed_in = auth.issue(identity)
    client.request("PUT", f"/api/auth/users/{user['id']}", {"active": False})
    assert http.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    with pytest.raises(DomainError, match="disabled"):
        auth.issue(identity)
    client.request("PUT", f"/api/auth/users/{user['id']}", {"active": True})
    for old in [token, also_signed_in]:
        response = http.get("/api/auth/me", headers={"Authorization": f"Bearer {old}"})
        assert response.status_code == 401
    assert client.get("/api/auth/me")["is_admin"]
    sign_in(http, "temporary")
    assert client.get("/api/auth/me")["id"] == user["id"]


def test_explicit_authorization_never_falls_back_to_cookie(http, client):
    user = client.post("/api/auth/users", {"username": "reader", "password": "test-password-1234"})
    token = http.app.state.services.auth.issue(User.model_validate(user))
    for value in ["Basic invalid", "Bearer", "bearer invalid", ""]:
        assert http.get("/api/auth/me", headers={"Authorization": value}).status_code == 401
    bearer = ("Authorization", "bearer " + token)
    assert http.get("/api/auth/me", headers=[bearer, bearer]).status_code == 401
    assert http.get("/api/auth/me", headers=[bearer]).json()["id"] == user["id"]
    assert client.get("/api/auth/me")["is_admin"]


def test_login_throttling_normalizes_users_and_expires(http, client, monkeypatch):
    from monailabel.server import auth

    now = 10.0
    monkeypatch.setattr(auth, "monotonic", lambda: now)
    client.post("/api/auth/users", {"username": "other", "password": "test-password-1234"})
    for name in (" Owner ", "owner") * 4:
        response = http.post("/api/auth/login", json={"username": name, "password": "wrong"})
        assert response.status_code == 401
    with monkeypatch.context() as patch:
        patch.setattr(auth, "digest", lambda *_: pytest.fail("Blocked attempts must skip scrypt"))
        response = http.post("/api/auth/login", json={"username": "owner", "password": "wrong"})
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "60"
    sign_in(http, "other")
    now += 60
    sign_in(http, "owner")


def test_server_environment_keys_are_bound_to_exact_endpoints(http, client, seeded, monkeypatch):
    project = seeded[0]["project_id"]
    path = f"/api/projects/{project}/models"
    url = "https://provider.example/predict"
    config = {"url": url, "token_env": "EXAMPLE_MODEL_KEY"}
    model = {"name": "Mask", "provider": "http-mask", "label_ids": [0, 1], "config": config}
    monkeypatch.delenv("MONAILABEL_MODEL_KEY_ENDPOINTS", raising=False)
    assert http.post(path, json=model).status_code == 403
    monkeypatch.setenv("MONAILABEL_MODEL_KEY_ENDPOINTS", '{"EXAMPLE_MODEL_KEY": "' + url + '"}')
    for other in [config | {"token_env": "OPENAI_API_KEY"}, config | {"url": url + "/other"}]:
        assert http.post(path, json=model | {"config": other}).status_code == 403
    saved = client.post(path, model)
    service = http.app.state.services
    existing = service.models.get(project, saved["id"])
    assert parse_config(existing).url == url
    monkeypatch.delenv("MONAILABEL_MODEL_KEY_ENDPOINTS")
    with pytest.raises(DomainError, match="not configured"):
        parse_config(existing)


def test_project_manager_uses_catalog_without_arbitrary_endpoints(http, client, seeded):
    prefix = f"/api/projects/{seeded[0]['project_id']}"
    user = client.post("/api/auth/users", {"username": "manager", "password": "test-password-1234"})
    client.request("PUT", prefix + "/members", {"user_id": user["id"], "roles": ["manager"]})
    sign_in(http, "manager")
    assert client.get(prefix + "/model-services")
    body = {
        "name": "Mask",
        "provider": "http-mask",
        "label_ids": [0, 1],
        "config": {"url": "https://example.test/predict"},
    }
    assert http.post(prefix + "/models", json=body).status_code == 403


def test_remove_project_member_preserves_other_access_and_saved_reviews(http, client, seeded):
    setup, assets = seeded
    first = f"/api/projects/{setup['project_id']}"
    second = f"/api/projects/{small_project(client)['project_id']}"
    editor = client.post(
        "/api/auth/users", {"username": "editor", "password": "test-password-1234"}
    )
    manager = client.post(
        "/api/auth/users", {"username": "manager", "password": "test-password-1234"}
    )
    own = client.request(
        "PUT", first + "/members", {"user_id": manager["id"], "roles": ["manager"]}
    )
    assignment = {"user_id": editor["id"], "roles": ["annotator"]}
    member = client.request("PUT", first + "/members", assignment)
    other = client.request("PUT", second + "/members", assignment)
    sign_in(http, "editor")
    token = client.post("/api/auth/token")["token"]
    headers = {"Authorization": f"Bearer {token}"}
    asset = f"/api/assets/{assets[0]['id']}"
    submitted = client.post(
        asset + "/review",
        {
            "base_revision": 0,
            "mask": reference_mask(asset),
            "covered_labels": [0, 1, 2],
        },
    )
    path = first + "/members/" + member["id"]
    assert http.delete(path).status_code == 403
    sign_in(http, "manager")
    assert http.delete(first + "/members/" + own["id"]).status_code == 422
    assert http.delete(first + "/members/" + other["id"]).status_code == 403
    assert http.delete(path).status_code == 200
    assert http.get(first, headers=headers).status_code == 403
    assert http.get(asset, headers=headers).status_code == 403
    assert http.get(second, headers=headers).status_code == 200
    assert client.get(asset + "/annotations") == [submitted]
    restored = client.request("PUT", first + "/members", assignment)
    assert restored["id"] != member["id"]
    assert http.delete(path).status_code == 404
    assert http.get(first, headers=headers).status_code == 200


def test_active_job_stream_stops_before_sending_updates_after_signout(http, client, monkeypatch):
    from monailabel.server import api

    service = http.app.state.services
    project = client.post("/api/projects", {"name": "Job progress"})
    job = Job(project_id=project["id"], kind="train", request={})
    with service.store.transaction() as session:
        session.insert(job)
    token = http.cookies["monailabel_session"]

    async def complete_after_logout(_):
        service.auth.revoke(token)
        with service.store.transaction() as session:
            session.update(job.model_copy(update={"status": JobStatus.SUCCEEDED}))

    monkeypatch.setattr(api, "asyncio", SimpleNamespace(sleep=complete_after_logout))
    events = http.get(f"/api/jobs/{job.id}/events")
    assert events.status_code == 200
    assert events.text.count("event: job") == 1
    assert "queued" in events.text and "succeeded" not in events.text


def test_signout_while_waiting_for_coordinator_stops_its_action(http, monkeypatch):
    service = http.app.state.services
    token = http.cookies["monailabel_session"]

    def respond(*args, **kwargs):
        service.auth.revoke(token)
        return ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="late", name="create_project", arguments={"name": "Late"})],
        )

    monkeypatch.setattr(service.assistants.provider, "complete", respond)
    response = http.post("/api/assistant", json={"message": "Create a project named Late"})
    assert response.status_code == 401
    assert not service.store.list(Project)


def test_annotator_cannot_cancel_training_through_api_or_chat(http, client, seeded):
    pid = seeded[0]["project_id"]
    prefix = f"/api/projects/{pid}"
    account = client.post(
        "/api/auth/users", {"username": "editor", "password": "test-password-1234"}
    )
    client.request("PUT", prefix + "/members", {"user_id": account["id"], "roles": ["annotator"]})
    service = http.app.state.services
    training = Job(project_id=pid, kind="train", request={})
    annotation = Job(project_id=pid, kind="annotate", request={})
    with service.store.transaction() as session:
        session.insert(training)
        session.insert(annotation)
    sign_in(http, "editor")
    allowed = client.get(prefix + "/permissions")["cancellable_annotation_jobs"]
    assert "train" not in allowed and "annotate" in allowed
    assert http.post(f"/api/jobs/{training.id}/cancel").status_code == 403
    service.assistants.provider.queue = [
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(id="cancel", name="cancel_job", arguments={"job_id": training.id})
            ],
        ),
    ]
    assert http.post(prefix + "/assistant", json={"message": "Cancel training"}).status_code == 403
    assert service.store.get(Job, training.id).status == "queued"
    assert client.post(f"/api/jobs/{annotation.id}/cancel")["status"] == "cancelled"
    sign_in(http, "owner")
    cancellation = request_tool(http, pid, "Cancel training", "cancel_job", job_id=training.id)
    assert cancellation.json()["data"]["job_id"] == training.id
    assert service.store.get(Job, training.id).status == "cancelled"
    assert client.post(f"/api/jobs/{training.id}/cancel")["status"] == "cancelled"
