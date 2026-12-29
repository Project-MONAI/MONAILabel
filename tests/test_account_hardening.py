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

import asyncio
import sqlite3
import threading
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from monailabel.core.errors import DomainError
from monailabel.core.models import Job, JobStatus
from monailabel.server import api
from monailabel.server.auth import LoginSession, session_id

PASSWORD = "test-password-1234"


def account(http, username, password=PASSWORD):
    response = http.post("/api/auth/users", json={"username": username, "password": password})
    assert response.status_code == 201, response.text
    return response.json()


def other(http, username, password=PASSWORD, address="127.0.0.1"):
    client = TestClient(http.app, client=(address, 50001))
    response = client.post("/api/auth/login", json={"username": username, "password": password})
    return client, response


@pytest.mark.parametrize(
    "username",
    ["<img src=x onerror=alert(1)>", "admın", "two words", "-dash", "a" * 81, "tab\tname"],
)
def test_usernames_are_plain_ascii_identifiers(http, username):
    response = http.post("/api/auth/users", json={"username": username, "password": PASSWORD})
    assert response.status_code == 422
    assert "<" not in response.text


def test_usernames_fold_case_and_allow_mail_style_names(http):
    assert (
        account(http, "  Dr.Jane_Doe+ct@Example.org ")["username"] == "dr.jane_doe+ct@example.org"
    )
    assert other(http, "DR.JANE_DOE+CT@example.org")[1].status_code == 200


def test_change_password_keeps_this_session_and_ends_every_other(http):
    account(http, "annotator")
    first, response = other(http, "annotator")
    assert response.status_code == 200
    second, _ = other(http, "annotator")
    token = first.post("/api/auth/token").json()["token"]
    bearer = {"Authorization": f"Bearer {token}"}
    assert second.get("/api/auth/me").status_code == 200

    wrong = first.post(
        "/api/auth/password",
        json={"current_password": "not-the-password", "new_password": "a-new-password-5678"},
    )
    # A wrong current password is not an expired session: the workspace must stay open.
    assert wrong.status_code == 403 and "not-the-password" not in wrong.text
    short = first.post(
        "/api/auth/password", json={"current_password": PASSWORD, "new_password": "short"}
    )
    assert short.status_code == 422 and second.get("/api/auth/me").status_code == 200

    changed = first.post(
        "/api/auth/password",
        json={"current_password": PASSWORD, "new_password": "a-new-password-5678"},
    )
    assert changed.json() == {"updated": True}
    assert first.get("/api/auth/me").status_code == 200
    assert second.get("/api/auth/me").status_code == 401
    assert TestClient(http.app).get("/api/auth/me", headers=bearer).status_code == 401
    assert other(http, "annotator")[1].status_code == 401
    assert other(http, "annotator", "a-new-password-5678")[1].status_code == 200
    anonymous = TestClient(http.app).post(
        "/api/auth/password",
        json={"current_password": PASSWORD, "new_password": "a-new-password-5678"},
    )
    assert anonymous.status_code == 401


def test_administrator_resets_passwords_and_grants_administration(http):
    target = account(http, "reviewer")
    session, _ = other(http, "reviewer")
    path = f"/api/auth/users/{target['id']}"
    assert session.post(path + "/password", json={"password": "x" * 12}).status_code == 403
    assert session.put(path, json={"is_admin": True}).status_code == 403
    assert http.post(path + "/password", json={"password": "short"}).status_code == 422
    assert session.get("/api/auth/me").status_code == 200

    assert http.post(path + "/password", json={"password": "reset-password-9012"}).json() == {
        "updated": True
    }
    assert session.get("/api/auth/me").status_code == 401
    assert other(http, "reviewer")[1].status_code == 401
    session, response = other(http, "reviewer", "reset-password-9012")
    assert response.status_code == 200

    owner = http.get("/api/auth/me").json()["id"]
    for body in ({"active": False}, {"is_admin": False}):
        assert http.put(f"/api/auth/users/{owner}", json=body).status_code == 422
    assert http.post(f"/api/auth/users/{owner}/password", json={"password": "y" * 12}).is_error
    assert http.put(path, json={}).status_code == 422
    assert session.get("/api/auth/users").status_code == 403
    assert http.put(path, json={"is_admin": True}).json()["is_admin"] is True
    assert session.get("/api/auth/users").status_code == 200
    assert http.put(path, json={"is_admin": False, "active": False}).json() == {
        **target,
        "is_admin": False,
        "active": False,
    }
    assert session.get("/api/auth/me").status_code == 401


def test_sign_out_ends_tokens_made_from_the_session_and_everywhere_ends_all(http):
    account(http, "scripter")
    browser, _ = other(http, "scripter")
    elsewhere, _ = other(http, "scripter")
    child = browser.post("/api/auth/token").json()["token"]
    anonymous = TestClient(http.app)
    grandchild = anonymous.post(
        "/api/auth/token", headers={"Authorization": f"Bearer {child}"}
    ).json()["token"]

    def alive(token):
        return anonymous.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
        ).is_success

    assert alive(child) and alive(grandchild)
    assert browser.post("/api/auth/logout").json() == {"logged_out": True}
    assert not alive(child) and not alive(grandchild)
    assert elsewhere.get("/api/auth/me").status_code == 200

    third, _ = other(http, "scripter")
    assert third.post("/api/auth/logout", json={"everywhere": True}).is_success
    assert elsewhere.get("/api/auth/me").status_code == 401
    assert http.get("/api/auth/me").status_code == 200


def test_tokens_cannot_extend_a_sign_in_beyond_a_day_and_old_sessions_are_purged(http):
    auth, store = http.app.state.services.auth, http.app.state.services.store
    root = http.cookies["monailabel_session"]
    start = datetime.now(UTC) - timedelta(hours=20)
    with store.transaction() as session:
        item = session.get(LoginSession, session_id(root))
        session.update(
            item.model_copy(
                update={"authenticated_at": start, "expires_at": start + timedelta(hours=24)}
            )
        )
        session.insert(
            LoginSession(id="expired", user_id=item.user_id, expires_at=start - timedelta(days=3))
        )
    owner = auth.authenticate(root)
    child = auth.issue(owner, root)
    with store.transaction() as session:
        made = session.get(LoginSession, session_id(child))
        assert made.parent_id == session_id(root) and made.authenticated_at == start
        assert made.expires_at == start + timedelta(hours=24)
        assert all(s.id != "expired" for s in session.list(LoginSession))
    assert auth.issue(owner) != child
    with pytest.raises(DomainError):
        auth.issue(owner, "unknown-token")


def test_one_address_cannot_lock_an_account_for_everyone(http):
    account(http, "target")
    attacker = TestClient(http.app, client=("203.0.113.9", 4000))
    wrong = {"username": "target", "password": "wrong-password-0000"}
    statuses = [attacker.post("/api/auth/login", json=wrong).status_code for _ in range(9)]
    assert statuses == [401] * 8 + [429]
    assert other(http, "target", address="198.51.100.7")[1].status_code == 200
    # The attacker's address stays throttled for that account, even with the right password.
    assert (
        attacker.post(
            "/api/auth/login", json={"username": "target", "password": PASSWORD}
        ).status_code
        == 429
    )


def test_api_reference_requires_sign_in(http):
    anonymous = TestClient(http.app)
    for path in ("/openapi.json", "/docs", "/redoc"):
        assert anonymous.get(path).status_code == 401
        assert http.get(path).status_code == 200
    assert "/api/auth/password" in http.get("/openapi.json").json()["paths"]


def test_first_administrator_and_local_files_need_a_loopback_peer(tmp_path):
    from chat_fixture import ScriptedChat

    from monailabel.server.app import create_app

    body = {"username": "owner", "password": PASSWORD}
    with TestClient(create_app(tmp_path, chat_provider=ScriptedChat())) as named:
        # The test client's default peer name is not a loopback address.
        assert named.post("/api/auth/setup", json=body).status_code == 403
        local = TestClient(named.app, client=("::1", 50000))
        assert local.post("/api/auth/setup", json=body).status_code == 201


def test_a_page_opened_by_another_account_is_refused_on_every_signed_in_route(http):
    me = http.get("/api/auth/me").json()["id"]
    stale = {"X-Workspace-User": "someone-else"}
    # Routes outside the project router share the check: desktops, accounts and sign-out.
    for method, path in (
        ("GET", "/api/desktops"),
        ("GET", "/api/auth/users"),
        ("POST", "/api/auth/token"),
        ("POST", "/api/auth/logout"),
        ("GET", "/api/projects"),
    ):
        refused = http.request(method, path, headers=stale)
        assert refused.status_code == 409, (path, refused.text)
        assert refused.json()["code"] == "account_changed"
        assert refused.json()["detail"].startswith("Account changed")
    # The refused sign-out left the session alone; the matching account is served as before.
    assert http.get("/api/desktops", headers={"X-Workspace-User": me}).status_code == 200
    assert http.get("/api/auth/me").json()["id"] == me


def test_last_manager_cannot_drop_the_manager_role(http):
    account(http, "lead")
    second = account(http, "second")
    lead, _ = other(http, "lead")
    project = lead.post("/api/projects", json={"name": "Managed"}).json()
    members = f"/api/projects/{project['id']}/members"
    me = lead.get("/api/auth/me").json()["id"]
    demote = {"user_id": me, "roles": ["annotator"]}
    assert lead.put(members, json=demote).status_code == 422
    assert lead.put(members, json={"user_id": second["id"], "roles": ["manager"]}).is_success
    # A disabled co-manager does not count.
    assert http.put(f"/api/auth/users/{second['id']}", json={"active": False}).is_success
    assert lead.put(members, json=demote).status_code == 422
    assert http.put(f"/api/auth/users/{second['id']}", json={"active": True}).is_success
    assert lead.put(members, json=demote).json()["roles"] == ["annotator"]


def test_upload_names_cannot_shape_response_headers(http, client):
    import base64
    import io

    from PIL import Image

    from monailabel.core.models import Asset

    project = client.post("/api/projects", {"name": "Names"})
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(stream, "PNG")
    route = f"/api/projects/{project['id']}/assets/upload"
    for name in ("line.png\r\nX-Injected: 1", "nul.png\x00.exe", "tab\t.png"):
        refused = http.post(route, params={"name": name}, content=stream.getvalue())
        assert refused.status_code == 422
        body = {"name": name, "image_base64": base64.b64encode(stream.getvalue()).decode()}
        assert http.post(route.removesuffix("/upload"), json=body).status_code == 422
    assert (
        http.post(
            route, params={"name": "ok.png", "group_id": "a\nb"}, content=stream.getvalue()
        ).status_code
        == 422
    )
    video = http.post(
        f"/api/projects/{project['id']}/videos/upload",
        params={"name": "clip\r\n.mp4", "group_id": "case"},
        content=b"0",
    )
    assert video.status_code == 422

    for name, expected in (('q.png";x="y', ""), ("semi.png;a=b", ""), ("Scan.PNG", ".png")):
        created = http.post(route, params={"name": name}, content=stream.getvalue())
        assert created.status_code == 201, created.text
        asset = created.json()["id"]
        header = http.get(f"/api/assets/{asset}/image").headers["content-disposition"]
        assert header == f'attachment; filename="{asset}{expected}"'
    # A name stored by an earlier release must not break or shape the download either.
    with http.app.state.services.store.transaction() as session:
        session.update(session.get(Asset, asset).model_copy(update={"name": "old.png\r\nX: 1"}))
    response = http.get(f"/api/assets/{asset}/image")
    assert response.status_code == 200
    assert response.headers["content-disposition"] == f'attachment; filename="{asset}"'


def test_out_of_range_numbers_are_client_errors(http, client):
    project = client.post("/api/projects", {"name": "Numbers"})
    job = Job(project_id=project["id"], kind="train", request={}, status=JobStatus.SUCCEEDED)
    with http.app.state.services.store.transaction() as session:
        session.insert(job)
    for value in (2**63, 10**40):
        response = http.get(f"/api/jobs/{job.id}/logs", params={"after": value})
        assert response.status_code == 422
    assert http.get(f"/api/jobs/{job.id}/logs", params={"after": 2**63 - 1}).json()["entries"] == []


def test_a_locked_workspace_asks_the_client_to_retry(http, monkeypatch):
    auth = http.app.state.services.auth

    def locked(token):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(auth, "authenticate", locked)
    busy = http.get("/api/projects")
    assert (busy.status_code, busy.headers["retry-after"]) == (503, "5")
    assert busy.json()["code"] == "workspace_busy"

    def broken(token):
        raise sqlite3.OperationalError("no such table: records")

    # Any other database fault stays a server error.
    monkeypatch.setattr(auth, "authenticate", broken)
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        http.get("/api/projects")


def test_idle_job_streams_do_not_hold_worker_threads_and_are_capped(http, client):
    """Forty quiet streams used to occupy every worker thread and stall the server."""
    service = http.app.state.services
    project = client.post("/api/projects", {"name": "Streams"})
    job = Job(project_id=project["id"], kind="train", request={})
    with service.store.transaction() as session:
        session.insert(job)
    owner = http.get("/api/auth/me").json()["id"]
    streams = http.app.state.event_streams
    waiting = threading.Event()
    finish = threading.Event()
    real = asyncio.sleep

    async def pause(_):
        waiting.set()
        while not finish.is_set():
            await real(0.01)

    api.asyncio = type("Loop", (), {"sleep": staticmethod(pause)})
    try:
        result = {}
        reader = threading.Thread(
            target=lambda: result.update(
                response=TestClient(http.app, cookies=http.cookies).get(
                    f"/api/jobs/{job.id}/events"
                )
            )
        )
        reader.start()
        assert waiting.wait(5)
        assert streams[owner] == 1
        # The open stream is parked on the event loop, so ordinary requests still run.
        assert http.get("/api/auth/me").status_code == 200
        streams[owner] = api.EVENT_STREAMS
        assert http.get(f"/api/jobs/{job.id}/events").status_code == 429
        streams[owner] = 1
        with service.store.transaction() as session:
            session.update(job.model_copy(update={"status": JobStatus.SUCCEEDED}))
        finish.set()
        reader.join(5)
        assert not reader.is_alive()
    finally:
        finish.set()
        api.asyncio = asyncio
    assert result["response"].text.count("event: job") == 2
    assert owner not in streams
