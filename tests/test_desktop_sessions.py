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

"""Desktop ownership, launch selection, lifecycle and authenticated streaming."""

import socketserver
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import Request, WebSocketDisconnect
from volume_fixture import reference_mask, small_project

from monailabel.core.errors import DomainError, NotFound
from monailabel.core.models import Job, Role, User
from monailabel.server.auth import LoginSession
from monailabel.server.console_api import desktop_backend_url, local_desktop
from monailabel.server.desktops.models import DesktopSession


@pytest.fixture
def runtime(http, tmp_path, monkeypatch):
    runtime = http.app.state.services.desktops.runtime
    runtime.dist = tmp_path / "novnc"
    runtime.dist.mkdir()
    (runtime.dist / "vnc.html").write_text('<html><script type="module">upstream()</script></html>')
    running = set()
    calls = []

    def start(identifier, viewer, configuration, progress):
        calls.append((identifier, viewer, configuration))
        running.add(identifier)

    monkeypatch.setattr(runtime, "start", start)
    monkeypatch.setattr(runtime, "running", lambda identifier: identifier in running)
    monkeypatch.setattr(runtime, "stop", lambda identifier: running.discard(identifier))
    runtime.calls = calls
    return runtime


def launch(client, asset, **kwargs):
    query = "&".join(f"{key}={value}" for key, value in kwargs.items())
    result = client.wait(client.post(f"/api/assets/{asset['id']}/viewer?{query}")["id"])
    return result["url"].rsplit("/", 1)[-1]


@pytest.mark.parametrize(
    "hostname,client_host,expected",
    [
        ("localhost", "127.0.0.1", True),
        ("127.0.0.2", "127.0.0.1", True),
        ("[::1]", "::1", True),
        ("viewer.example", "127.0.0.1", False),
        ("localhost", "192.168.1.10", False),
        ("192.168.1.3", "127.0.0.1", False),
    ],
)
def test_local_launch_requires_loopback_address_and_connection(
    hostname, client_host, expected, monkeypatch
):
    monkeypatch.setenv("DISPLAY", ":42")
    request = Request(
        {
            "type": "http",
            "scheme": "http",
            "path": "/",
            "headers": [(b"host", hostname.encode())],
            "client": (client_host, 1234),
        }
    )
    assert local_desktop(request) is expected


@pytest.mark.parametrize(
    "address,expected",
    [
        ("127.0.0.1", "http://127.0.0.1:8123"),
        ("192.0.2.10", "http://192.0.2.10:8123"),
        ("::1", "http://[::1]:8123"),
        ("2001:db8::10", "http://[2001:db8::10]:8123"),
        ("0.0.0.0", "http://127.0.0.1:8123"),
        ("::", "http://[::1]:8123"),
    ],
)
def test_desktop_bridge_uses_actual_interface_and_preserves_tls_override(
    monkeypatch, address, expected
):
    monkeypatch.delenv("MONAILABEL_DESKTOP_BACKEND_URL", raising=False)
    app = SimpleNamespace(state=SimpleNamespace(direct_tls=False))
    request = Request(
        {
            "type": "http",
            "scheme": "https",
            "path": "/",
            "headers": [(b"host", b"workspace.example")],
            "server": (address, 8123),
            "app": app,
        }
    )
    assert desktop_backend_url(request) == expected
    app.state.direct_tls = True
    assert desktop_backend_url(request) == "https://workspace.example"
    app.state.local_ca_certificate = "public-test-certificate"
    assert desktop_backend_url(request) == expected.replace("http:", "https:")
    monkeypatch.setenv("MONAILABEL_DESKTOP_BACKEND_URL", "https://bridge.example/")
    assert desktop_backend_url(request) == "https://bridge.example"


def test_remote_launch_reuses_only_same_account_asset_and_mode(client, http, seeded, runtime):
    _, assets = seeded
    asset = assets[0]
    http.app.state.local_ca_certificate = "public-test-certificate"
    identifier = launch(client, asset)
    assert launch(client, asset) == identifier
    assert len(runtime.calls) == 1
    configuration = runtime.calls[0][2]
    service = http.app.state.services
    assert configuration["shared_filesystem"] is False
    assert configuration["ca_certificate"] == "public-test-certificate"
    assert configuration["asset_id"] == asset["id"]
    assert service.auth.authenticate(configuration["token"]).username == "owner"
    response = http.get(f"/api/desktops/{identifier}")
    assert response.status_code == 200
    assert "token" not in response.text and "credential" not in response.text
    assert http.get(f"/desktop/{identifier}").status_code == 200
    client_html = http.get(f"/desktop/{identifier}/client/vnc.html")
    assert "/static/desktop-client.js" in client_html.text
    assert "upstream()" not in client_html.text
    assert client_html.headers["cache-control"] == "no-store"
    assert "ws://testserver/" in client_html.headers["content-security-policy"]
    assert launch(client, assets[1]) != identifier
    client.post(
        f"/api/assets/{asset['id']}/review",
        {
            "base_revision": 0,
            "mask": reference_mask(asset["id"]),
            "covered_labels": [0, 1, 2],
        },
    )
    assert launch(client, asset, mode="review") != identifier


def test_headless_linux_launch_uses_browser_desktop_on_localhost(
    client, http, seeded, runtime, monkeypatch
):
    http.headers["host"] = "localhost"
    monkeypatch.setattr("monailabel.server.console_api.sys.platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    asset = seeded[1][0]
    session = launch(client, asset)
    assert runtime.calls[0][0:2] == (session, "slicer")
    assert runtime.calls[0][2]["asset_id"] == asset["id"]
    assert runtime.calls[0][2]["shared_filesystem"] is False


def test_browser_override_on_localhost(client, http, seeded, runtime):
    http.headers["host"] = "localhost"
    assert launch(client, seeded[1][0], target="browser")
    assert len(runtime.calls) == 1


def test_other_accounts_and_logged_out_clients_cannot_view_end_or_stream(
    client, http, seeded, runtime
):
    identifier = launch(client, seeded[1][0])
    service = http.app.state.services
    other = service.auth.create_user("other", "a-different-password")
    service.auth.add_member(seeded[0]["project_id"], other.id, [Role.ANNOTATOR])
    http.cookies.clear()
    http.post("/api/auth/login", json={"username": "other", "password": "a-different-password"})
    for path in (
        f"/api/desktops/{identifier}",
        f"/desktop/{identifier}",
        f"/desktop/{identifier}/client/vnc.html",
    ):
        assert http.get(path).status_code == 403
    assert http.delete(f"/api/desktops/{identifier}").status_code == 403
    assert http.post(f"/api/desktops/{identifier}/close-tab").status_code == 403
    assert http.get("/api/desktops").json() == []
    with (
        pytest.raises(WebSocketDisconnect),
        http.websocket_connect(
            f"/desktop/{identifier}/socket", headers={"origin": "http://testserver"}
        ),
    ):
        pass
    http.cookies.clear()
    assert http.get(f"/desktop/{identifier}").status_code == 401


def test_end_revokes_native_token_and_preserves_submitted_data(client, http, seeded, runtime):
    asset = seeded[1][0]
    identifier = launch(client, asset)
    token = runtime.calls[0][2]["token"]
    assert http.delete(f"/api/desktops/{identifier}").status_code == 204
    assert http.delete(f"/api/desktops/{identifier}").status_code == 204
    assert not runtime.running(identifier)
    assert http.get(f"/api/desktops/{identifier}").status_code == 410
    with pytest.raises(DomainError):
        http.app.state.services.auth.authenticate(token)
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == asset["revision"]
    assert launch(client, asset) != identifier


def test_active_desktop_prevents_deleting_its_source(client, http, seeded, runtime):
    asset = seeded[1][0]
    identifier = launch(client, asset)
    response = http.delete(f"/api/assets/{asset['id']}")
    assert response.status_code == 409
    assert runtime.running(identifier)
    assert http.delete(f"/api/desktops/{identifier}").status_code == 204
    assert http.delete(f"/api/assets/{asset['id']}").status_code == 200


def test_native_exit_cleans_up_session_and_revokes_credential(client, http, seeded, runtime):
    asset = seeded[1][0]
    identifier = launch(client, asset)
    token = runtime.calls[0][2]["token"]
    runtime.stop(identifier)  # The native process has exited independently of the browser.
    assert http.get(f"/api/desktops/{identifier}").status_code == 410
    service = http.app.state.services
    assert service.store.get(DesktopSession, identifier).ended
    with pytest.raises(DomainError):
        service.auth.authenticate(token)
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == asset["revision"]
    assert http.get("/api/desktops").json() == []


def test_runtime_check_failure_keeps_session_and_credential(
    client, http, seeded, runtime, monkeypatch
):
    identifier = launch(client, seeded[1][0])
    token = runtime.calls[0][2]["token"]

    def unavailable(identifier):
        raise DomainError("Docker is temporarily unavailable.", status=503)

    monkeypatch.setattr(runtime, "running", unavailable)
    assert http.get(f"/api/desktops/{identifier}").status_code == 503
    service = http.app.state.services
    assert not service.store.get(DesktopSession, identifier).ended
    assert service.auth.authenticate(token)


@pytest.fixture
def tab_close(http, runtime, monkeypatch):
    monkeypatch.setattr("monailabel.server.desktops.sessions.CLOSE_DELAY_SECONDS", 0.05)
    stopped = threading.Event()
    stop = runtime.stop

    def tracked_stop(identifier):
        stop(identifier)
        stopped.set()

    monkeypatch.setattr(runtime, "stop", tracked_stop)
    return http.app.state.services.desktops, stopped


def test_closing_last_tab_ends_session_and_revokes_token(client, http, seeded, runtime, tab_close):
    desktops, stopped = tab_close
    asset = seeded[1][0]
    identifier = launch(client, asset)
    token = runtime.calls[0][2]["token"]
    user = http.app.state.services.auth.authenticate(token)
    desktops.connected(identifier, user)
    assert http.post(f"/api/desktops/{identifier}/close-tab").status_code == 204
    desktops.disconnected(identifier)
    assert stopped.wait(2)
    # Serialize with the stop callback before checking the final record.
    with desktops.lock:
        assert http.app.state.services.store.get(DesktopSession, identifier).ended
    with pytest.raises(DomainError):
        http.app.state.services.auth.authenticate(token)
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == asset["revision"]


@pytest.mark.parametrize("action", ["refresh", "another_tab", "network_loss", "server_restart"])
def test_tab_cleanup_preserves_connected_or_interrupted_drafts(
    client, http, seeded, runtime, tab_close, action
):
    desktops, stopped = tab_close
    identifier = launch(client, seeded[1][0])
    user = http.app.state.services.auth.authenticate(runtime.calls[0][2]["token"])
    desktops.connected(identifier, user)
    if action == "another_tab":
        desktops.connected(identifier, user)
    if action != "network_loss":
        assert http.post(f"/api/desktops/{identifier}/close-tab").status_code == 204
    desktops.disconnected(identifier)
    if action == "refresh":
        desktops.connected(identifier, user)
    elif action == "server_restart":
        desktops.close()
    assert not stopped.wait(0.15)
    assert runtime.running(identifier)


def test_failed_start_revokes_token(client, http, seeded, runtime, monkeypatch):
    def failed(*args):
        raise DomainError("The runtime failed.")

    monkeypatch.setattr(runtime, "start", failed)
    job = client.post(f"/api/assets/{seeded[1][0]['id']}/viewer")
    with pytest.raises(RuntimeError, match="runtime failed"):
        client.wait(job["id"])
    service = http.app.state.services
    desktop = service.store.list(DesktopSession)[0]
    assert desktop.ended
    assert service.store.get(LoginSession, desktop.credential_id).expires_at <= datetime.now(UTC)


def test_slow_launch_preserves_existing_connections_and_pending_session(
    client, http, seeded, runtime, monkeypatch
):
    existing = launch(client, seeded[1][0])
    service = http.app.state.services
    desktops = service.desktops
    user = service.auth.authenticate(runtime.calls[0][2]["token"])
    entered, release = threading.Event(), threading.Event()
    start = runtime.start

    def slow_start(*args):
        entered.set()
        assert release.wait(5)
        start(*args)

    monkeypatch.setattr(runtime, "start", slow_start)
    job = client.post(f"/api/assets/{seeded[1][1]['id']}/viewer")
    with ThreadPoolExecutor(max_workers=2) as requests:
        try:
            assert entered.wait(2)
            pending = next(s for s in service.store.list(DesktopSession) if s.id != existing)
            requests.submit(desktops.connected, existing, user).result(timeout=2)
            response = requests.submit(http.get, f"/api/desktops/{pending.id}").result(timeout=2)
            assert response.status_code == 409
            assert not service.store.get(DesktopSession, pending.id).ended
            assert runtime.running(existing)
        finally:
            release.set()
    result = client.wait(job["id"])
    assert result["url"] == f"/desktop/{pending.id}"
    assert http.get(f"/api/desktops/{pending.id}").status_code == 200
    desktops.disconnected(existing)


@pytest.mark.parametrize("action", ["end", "cancel", "disable"])
def test_launch_interrupted_during_setup_leaves_no_runtime_or_credential(
    client, http, seeded, runtime, monkeypatch, action
):
    service = http.app.state.services
    start, stop = runtime.start, runtime.stop
    stopped = threading.Event()

    def interrupted_start(identifier, viewer, configuration, progress):
        user = service.auth.authenticate(configuration["token"])
        if action == "end":
            service.desktops.end(identifier, user)
        elif action == "cancel":
            job = next(j for j in service.store.list(Job) if j.kind == "viewer")
            service.jobs.cancel(job.id)
        else:
            with service.store.transaction() as session:
                session.update(user.model_copy(update={"active": False}))
        start(identifier, viewer, configuration, progress)

    def tracked_stop(identifier):
        stop(identifier)
        stopped.set()

    monkeypatch.setattr(runtime, "start", interrupted_start)
    monkeypatch.setattr(runtime, "stop", tracked_stop)
    client.post(f"/api/assets/{seeded[1][0]['id']}/viewer")
    assert stopped.wait(2)
    # The explicit end may happen before startup resumes; wait for the worker cleanup.
    with service.desktops.launch_lock:
        desktop = service.store.list(DesktopSession)[0]
        assert desktop.ended
        assert not runtime.running(desktop.id)
        assert desktop.id not in service.desktops.starting
    with pytest.raises(DomainError):
        service.auth.authenticate(runtime.calls[0][2]["token"])


def test_reconnect_renews_bridge_token_without_restarting(client, http, seeded, runtime):
    identifier = launch(client, seeded[1][0])
    service = http.app.state.services
    desktop = service.store.get(DesktopSession, identifier)
    with service.store.transaction() as session:
        credential = session.get(LoginSession, desktop.credential_id)
        session.update(credential.model_copy(update={"expires_at": datetime.now(UTC)}))
    assert launch(client, seeded[1][0]) == identifier
    assert service.auth.authenticate(runtime.calls[0][2]["token"])
    assert len(runtime.calls) == 1


def test_revoked_bridge_cannot_be_renewed_or_destroy_a_draft(client, http, seeded, runtime):
    asset = seeded[1][0]
    identifier = launch(client, asset)
    service = http.app.state.services
    token = runtime.calls[0][2]["token"]
    service.auth.revoke(token)
    service.desktops.renew(
        service.store.get(DesktopSession, identifier), http.cookies["monailabel_session"]
    )
    with pytest.raises(DomainError):
        service.auth.authenticate(token)
    assert launch(client, asset) != identifier
    assert runtime.running(identifier)


def deleted_credential(service, identifier):
    """Leave a desktop as two days without a reconnect do: its session is deleted."""
    desktop = service.store.get(DesktopSession, identifier)
    with service.store.transaction() as session:
        credential = session.get(LoginSession, desktop.credential_id)
        session.update(
            credential.model_copy(update={"expires_at": datetime.now(UTC) - timedelta(days=2)})
        )
    # Every sign-in deletes the sessions that expired more than a day ago.
    service.auth.issue(service.store.get(User, desktop.user_id))
    with pytest.raises(NotFound):
        service.store.get(LoginSession, desktop.credential_id)
    return desktop


def test_deleted_bridge_credential_is_not_restored_and_its_sample_reopens(
    client, http, seeded, runtime
):
    asset = seeded[1][0]
    identifier = launch(client, asset)
    service = http.app.state.services
    token = runtime.calls[0][2]["token"]
    desktop = deleted_credential(service, identifier)
    # It may have been revoked before it was deleted, so a reconnect restores nothing.
    service.desktops.renew(desktop, http.cookies["monailabel_session"])
    with pytest.raises(DomainError):
        service.auth.authenticate(token)
    with pytest.raises(NotFound):
        service.store.get(LoginSession, desktop.credential_id)
    assert launch(client, asset) != identifier
    assert runtime.running(identifier)


@pytest.mark.parametrize("ending", ["owner", "account"])
def test_desktop_ends_after_its_credential_was_deleted(client, http, seeded, runtime, ending):
    identifier = launch(client, seeded[1][0])
    service = http.app.state.services
    desktop = deleted_credential(service, identifier)
    if ending == "owner":
        assert http.delete(f"/api/desktops/{identifier}").status_code == 204
    else:
        service.desktops.end_for_user(desktop.user_id)
    assert service.store.get(DesktopSession, identifier).ended
    assert not runtime.running(identifier)


def test_session_limit_preserves_existing_drafts(client, http, seeded, runtime, monkeypatch):
    monkeypatch.setenv("MONAILABEL_DESKTOP_LIMIT", "1")
    identifier = launch(client, seeded[1][0])
    job = client.post(f"/api/assets/{seeded[1][1]['id']}/viewer")
    with pytest.raises(RuntimeError, match="slots are in use"):
        client.wait(job["id"])
    assert runtime.running(identifier)
    assert launch(client, seeded[1][0]) == identifier


def test_exited_desktops_release_slots_without_replacing_running_drafts(
    client, seeded, runtime, monkeypatch
):
    monkeypatch.setenv("MONAILABEL_DESKTOP_LIMIT", "1")
    identifier = launch(client, seeded[1][0])
    runtime.stop(identifier)
    assert launch(client, seeded[1][1]) != identifier


def sign_in(http, username):
    service = http.app.state.services
    user = next((u for u in service.store.list(User) if u.username == username), None)
    user = user or service.auth.create_user(username, "a-different-password")
    http.cookies.clear()
    response = http.post(
        "/api/auth/login",
        json={
            "username": username,
            "password": "test-password-1234" if username == "owner" else "a-different-password",
        },
    )
    assert response.status_code == 200, response.text
    return user


def test_account_limit_leaves_slots_for_other_accounts(client, http, seeded, runtime, monkeypatch):
    monkeypatch.setenv("MONAILABEL_DESKTOP_LIMIT", "2")
    monkeypatch.setenv("MONAILABEL_DESKTOP_USER_LIMIT", "1")
    service = http.app.state.services
    member = sign_in(http, "member")
    service.auth.add_member(seeded[0]["project_id"], member.id, [Role.REVIEWER])
    identifier = launch(client, seeded[1][0])
    job = client.post(f"/api/assets/{seeded[1][1]['id']}/viewer")
    with pytest.raises(RuntimeError, match="reached its desktop limit"):
        client.wait(job["id"])
    assert runtime.running(identifier)
    sign_in(http, "owner")
    assert launch(client, seeded[1][0]) != identifier


def test_managers_and_administrators_list_and_end_other_accounts_desktops(
    client, http, seeded, runtime
):
    service = http.app.state.services
    project = seeded[0]["project_id"]
    asset = seeded[1][0]
    elsewhere = small_project(client)["project_id"]
    member = sign_in(http, "member")
    service.auth.add_member(project, member.id, [Role.REVIEWER])
    service.auth.add_member(elsewhere, sign_in(http, "outsider").id, [Role.MANAGER])
    service.auth.add_member(project, sign_in(http, "manager").id, [Role.MANAGER])
    for username in ("manager", "owner"):
        sign_in(http, "member")
        identifier = launch(client, asset)
        token = runtime.calls[-1][2]["token"]
        sign_in(http, "outsider")
        assert http.get("/api/desktops").json() == []
        assert http.delete(f"/api/desktops/{identifier}").status_code == 403
        sign_in(http, username)
        (listed,) = http.get("/api/desktops").json()
        assert (listed["id"], listed["owner"], listed["url"]) == (identifier, "member", None)
        # Ending a desktop never grants access to another account's display.
        assert http.get(f"/desktop/{identifier}").status_code == 403
        assert http.get(f"/api/desktops/{identifier}").status_code == 403
        assert http.delete(f"/api/desktops/{identifier}").status_code == 204
        assert not runtime.running(identifier)
        assert http.get("/api/desktops").json() == []
        with pytest.raises(DomainError):
            service.auth.authenticate(token)
    sign_in(http, "owner")
    assert http.delete(f"/api/assets/{asset['id']}").status_code == 200


def test_ending_an_accounts_desktops_releases_slots_and_tokens(
    client, http, seeded, runtime, monkeypatch
):
    service = http.app.state.services
    project = seeded[0]["project_id"]
    member = sign_in(http, "member")
    service.auth.add_member(project, member.id, [Role.REVIEWER])
    identifiers = [launch(client, asset) for asset in seeded[1][:2]]
    tokens = [call[2]["token"] for call in runtime.calls]
    service.desktops.end_for_user(member.id, "another-project")
    service.desktops.end_for_user("another-account", project)
    assert all(runtime.running(identifier) for identifier in identifiers)
    stop = runtime.stop

    def unavailable(identifier):
        raise DomainError("Docker is temporarily unavailable.", status=503)

    # The account change must succeed, and the bridge tokens must stop working.
    monkeypatch.setattr(runtime, "stop", unavailable)
    service.desktops.end_for_user(member.id, project)
    for token in tokens:
        with pytest.raises(DomainError):
            service.auth.authenticate(token)
    assert not any(service.store.get(DesktopSession, i).ended for i in identifiers)
    monkeypatch.setattr(runtime, "stop", stop)
    service.desktops.end_for_user(member.id)
    assert all(service.store.get(DesktopSession, i).ended for i in identifiers)
    assert not any(runtime.running(identifier) for identifier in identifiers)
    sign_in(http, "owner")
    assert http.delete(f"/api/assets/{seeded[1][0]['id']}").status_code == 200


@pytest.mark.parametrize("change", ["disabled", "removed"])
def test_launch_reclaims_slots_of_disabled_or_removed_accounts(
    client, http, seeded, runtime, monkeypatch, change
):
    monkeypatch.setenv("MONAILABEL_DESKTOP_LIMIT", "1")
    service = http.app.state.services
    member = sign_in(http, "member")
    membership = service.auth.add_member(seeded[0]["project_id"], member.id, [Role.REVIEWER])
    identifier = launch(client, seeded[1][0])
    owner = sign_in(http, "owner")
    # Bypass the account routes: the launch itself must not depend on their cleanup.
    if change == "disabled":
        with service.store.transaction() as session:
            session.update(member.model_copy(update={"active": False}))
    else:
        service.auth.remove_member(seeded[0]["project_id"], membership.id, owner)
    assert launch(client, seeded[1][1]) != identifier
    assert not runtime.running(identifier)
    assert service.store.get(DesktopSession, identifier).ended


def test_zero_limit_turns_browser_desktops_off(client, http, seeded, runtime, monkeypatch):
    identifier = launch(client, seeded[1][0])
    monkeypatch.setenv("MONAILABEL_DESKTOP_LIMIT", "0")
    job = client.post(f"/api/assets/{seeded[1][1]['id']}/viewer")
    with pytest.raises(RuntimeError, match="turned off"):
        client.wait(job["id"])
    assert len(runtime.calls) == 1
    for path in (f"/api/desktops/{identifier}", f"/desktop/{identifier}"):
        assert http.get(path).status_code == 403
    with (
        pytest.raises(WebSocketDisconnect),
        http.websocket_connect(
            f"/desktop/{identifier}/socket", headers={"origin": "http://testserver"}
        ),
    ):
        pass
    # A desktop started before the change can still be ended.
    (listed,) = http.get("/api/desktops").json()
    assert (listed["id"], listed["url"]) == (identifier, None)
    assert http.delete(f"/api/desktops/{identifier}").status_code == 204
    assert not runtime.running(identifier)


def test_secure_display_policy(http, client, seeded, runtime):
    identifier = launch(client, seeded[1][0])
    http.base_url = "https://testserver"
    policy = http.get(f"/desktop/{identifier}").headers["content-security-policy"]
    assert "wss://testserver/" in policy
    assert "ws://testserver/" not in policy


def test_websocket_streams_bytes_and_rechecks_access(client, http, seeded, runtime, monkeypatch):
    class Echo(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.sendall(b"RFB 003.008\n")
            while data := self.request.recv(1024):
                self.request.sendall(data)

    identifier = launch(client, seeded[1][0])
    with tempfile.TemporaryDirectory(prefix="monai-rfb-") as directory:
        socket = Path(directory) / "rfb.sock"
        with socketserver.ThreadingUnixStreamServer(str(socket), Echo) as server:
            server.daemon_threads = True
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            monkeypatch.setattr(runtime, "socket", lambda _: socket)
            try:
                for origin in ("https://other.example", "null", "https://testserver", ""):
                    with (
                        pytest.raises(WebSocketDisconnect),
                        http.websocket_connect(
                            f"/desktop/{identifier}/socket", headers={"origin": origin}
                        ),
                    ):
                        pass
                with http.websocket_connect(
                    f"/desktop/{identifier}/socket", headers={"origin": "http://testserver"}
                ) as websocket:
                    assert websocket.receive_bytes() == b"RFB 003.008\n"
                    websocket.send_bytes(b"keyboard and pointer input")
                    assert websocket.receive_bytes() == b"keyboard and pointer input"
                    http.post("/api/auth/logout")
                    with pytest.raises(WebSocketDisconnect):
                        websocket.receive_bytes()
            finally:
                server.shutdown()
                worker.join()


@pytest.mark.parametrize("mode", [0o700, 0o755])
def test_display_requires_a_private_socket_directory(client, http, seeded, runtime, mode):
    class Greeting(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.sendall(b"RFB 003.008\n")

    identifier = launch(client, seeded[1][0])
    with tempfile.TemporaryDirectory(prefix="monai-rfb-") as directory:
        runtime.sockets = Path(directory)
        runtime.sockets.chmod(mode)
        runtime.socket(identifier).parent.mkdir(mode=0o700)
        with socketserver.ThreadingUnixStreamServer(
            str(runtime.socket(identifier)), Greeting
        ) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                connection = http.websocket_connect(
                    f"/desktop/{identifier}/socket", headers={"origin": "http://testserver"}
                )
                if mode == 0o700:
                    with connection as websocket:
                        assert websocket.receive_bytes() == b"RFB 003.008\n"
                else:
                    with pytest.raises(WebSocketDisconnect), connection:
                        pass
            finally:
                server.shutdown()
                worker.join()


def test_container_disables_native_launch(monkeypatch):
    monkeypatch.setenv("MONAILABEL_NATIVE_VIEWERS", "0")
    request = Request(
        {
            "type": "http",
            "scheme": "http",
            "path": "/",
            "headers": [(b"host", b"localhost")],
            "client": ("127.0.0.1", 1234),
        }
    )
    assert local_desktop(request) is False
