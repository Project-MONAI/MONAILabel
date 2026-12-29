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

"""A viewer's credential never outlives the sign-in that asked for it."""

import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from monailabel.core.errors import DomainError
from monailabel.core.models import User
from monailabel.server import console_api
from monailabel.server.auth import LIFETIME, LoginSession, session_id
from monailabel.server.desktops.models import DesktopSession

LIMIT = 2 * LIFETIME
OTHER = {"username": "other", "password": "other-password-1234"}


def owner(http):
    return http.app.state.services.store.get(User, http.get("/api/auth/me").json()["id"])


def cookie(http):
    return http.cookies["monailabel_session"]


def record(http, token):
    return http.app.state.services.store.get(LoginSession, session_id(token))


def aged(http, token, hours):
    """Make a session one whose sign-in was ``hours`` ago, as a token made late from it is."""
    store = http.app.state.services.store
    with store.transaction() as session:
        item = session.get(LoginSession, session_id(token))
        signed_in = datetime.now(UTC) - timedelta(hours=hours)
        session.update(item.model_copy(update={"authenticated_at": signed_in}))
    return signed_in


def finished(http, job):
    for _ in range(400):
        result = http.get(f"/api/jobs/{job['id']}").json()
        if result["status"] in {"succeeded", "failed", "cancelled", "interrupted"}:
            return result
        time.sleep(0.02)
    pytest.fail("The job did not finish.")


@pytest.fixture
def desktops(http, monkeypatch):
    """Browser desktops without Docker: record the token each one was started with."""
    runtime = http.app.state.services.desktops.runtime
    running, tokens = set(), []

    def start(identifier, viewer, configuration, progress):
        tokens.append(configuration["token"])
        running.add(identifier)

    monkeypatch.setattr(runtime, "start", start)
    monkeypatch.setattr(runtime, "running", lambda identifier: identifier in running)
    monkeypatch.setattr(runtime, "stop", lambda identifier: running.discard(identifier))
    return SimpleNamespace(tokens=tokens)


@pytest.fixture
def native(monkeypatch):
    """Native viewer launches on this computer, without starting a viewer."""
    tokens = []

    class Manager:
        def ensure(self, name, progress=None):
            return name

        def launch(self, installation, url, project_id, **options):
            tokens.append(options["token"])
            return {"viewer": installation}

    monkeypatch.setattr(console_api, "ViewerManager", Manager)
    monkeypatch.setattr(console_api, "local_desktop", lambda request: True)
    return SimpleNamespace(tokens=tokens)


def test_viewer_credential_keeps_the_sign_in_time_of_the_session_that_asked(http):
    auth = http.app.state.services.auth
    signed_in = aged(http, cookie(http), 20)
    credential = record(http, auth.issue(owner(http), origin=cookie(http), label="Viewer"))
    assert credential.authenticated_at == signed_in
    assert credential.expires_at == signed_in + LIMIT
    # It is not a child: the browser's sign-out leaves an open viewer able to save.
    assert credential.parent_id is None


def test_a_credential_asked_for_by_a_credential_gains_no_time(http):
    auth = http.app.state.services.auth
    signed_in = aged(http, cookie(http), 20)
    token = cookie(http)
    for _ in range(3):
        # Each viewer could be used to open the next one.
        token = auth.issue(owner(http), origin=token, label="Viewer")
        assert record(http, token).expires_at == signed_in + LIMIT
    assert record(http, auth.issue(owner(http), token)).expires_at == signed_in + LIMIT


def test_viewer_credential_outlives_sign_out_but_not_sign_out_everywhere(http):
    auth = http.app.state.services.auth
    user = owner(http)
    credential = auth.issue(user, origin=cookie(http), label="Viewer")
    second = auth.issue(user, origin=cookie(http), label="Viewer")
    kept = auth.issue(user)
    auth.revoke(cookie(http))
    assert auth.authenticate(credential).id == user.id
    auth.revoke(kept, everywhere=True)
    for token in (credential, second):
        with pytest.raises(DomainError) as refused:
            auth.authenticate(token)
        assert refused.value.status == 401


@pytest.mark.parametrize("state", ["signed out", "expired", "another account", "unknown"])
def test_no_credential_on_the_authority_of_a_session_that_has_none(http, state):
    auth = http.app.state.services.auth
    user = owner(http)
    token = auth.issue(user)
    if state == "signed out":
        auth.revoke(token)
    elif state == "expired":
        store = http.app.state.services.store
        with store.transaction() as session:
            item = session.get(LoginSession, session_id(token))
            session.update(item.model_copy(update={"expires_at": datetime.now(UTC)}))
    elif state == "another account":
        token = auth.issue(auth.create_user(OTHER["username"], OTHER["password"]))
    else:
        token = "not-a-token"
    before = len(http.app.state.services.store.list(LoginSession))
    with pytest.raises(DomainError) as refused:
        auth.issue(user, origin=token, label="Viewer")
    assert refused.value.status == 401
    assert len(http.app.state.services.store.list(LoginSession)) == before


@pytest.mark.parametrize("target", ["auto", "browser"])
def test_opening_viewers_never_extends_a_sign_in(http, seeded, desktops, native, target):
    """A stolen token must not stay valid by launching one viewer after another."""
    signed_in = aged(http, cookie(http), 20)
    asset = seeded[1][0]
    job = http.post(f"/api/assets/{asset['id']}/viewer?target={target}")
    assert finished(http, job.json())["status"] == "succeeded"
    token = (native if target == "auto" else desktops).tokens[0]
    assert http.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).is_success
    assert record(http, token).expires_at == signed_in + LIMIT
    # The viewer's own credential can ask for the next viewer; it gains nothing.
    other = seeded[1][1]
    job = http.post(
        f"/api/assets/{other['id']}/viewer?target={target}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert finished(http, job.json())["status"] == "succeeded"
    again = (native if target == "auto" else desktops).tokens[1]
    assert record(http, again).expires_at == signed_in + LIMIT


def test_reconnecting_renews_a_desktop_only_as_far_as_that_sign_in_allows(http, seeded, desktops):
    service = http.app.state.services
    signed_in = aged(http, cookie(http), 20)
    job = http.post(f"/api/assets/{seeded[1][0]['id']}/viewer?target=browser")
    assert finished(http, job.json())["status"] == "succeeded"
    desktop = service.store.list(DesktopSession)[0]
    credential = desktops.tokens[0]
    # The same old sign-in reconnects: nothing is added.
    service.desktops.renew(desktop, cookie(http))
    assert record(http, credential).expires_at == signed_in + LIMIT
    # A new sign-in reconnects: the desktop continues under that sign-in's limit.
    fresh = service.auth.issue(owner(http))
    before = datetime.now(UTC)
    service.desktops.renew(desktop, fresh)
    renewed = record(http, credential)
    assert before + LIFETIME <= renewed.expires_at <= datetime.now(UTC) + LIFETIME
    assert renewed.authenticated_at == record(http, fresh).authenticated_at
    # The older sign-in reconnecting afterwards does not shorten it.
    service.desktops.renew(desktop, cookie(http))
    assert record(http, credential).expires_at == renewed.expires_at


@pytest.mark.parametrize("state", ["signed out", "another account"])
def test_a_desktop_is_not_renewed_without_a_live_session_of_its_owner(
    http, seeded, desktops, state
):
    service = http.app.state.services
    job = http.post(f"/api/assets/{seeded[1][0]['id']}/viewer?target=browser")
    assert finished(http, job.json())["status"] == "succeeded"
    desktop = service.store.list(DesktopSession)[0]
    expires = record(http, desktops.tokens[0]).expires_at
    if state == "signed out":
        token = service.auth.issue(owner(http))
        service.auth.revoke(token)
    else:
        token = service.auth.issue(service.auth.create_user(OTHER["username"], OTHER["password"]))
    with pytest.raises(DomainError) as refused:
        service.desktops.renew(desktop, token)
    assert refused.value.status == 401
    assert record(http, desktops.tokens[0]).expires_at == expires
