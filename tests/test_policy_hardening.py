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

"""Who may create projects, signing out one session, and requiring a different reviewer."""

import ast
import io
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_videos
from chat_fixture import ScriptedChat, call, request_tool
from fastapi.testclient import TestClient
from PIL import Image

from monailabel.core.errors import DomainError
from monailabel.core.models import (
    Annotation,
    Asset,
    AssistantContext,
    DecisionRequest,
    Project,
    Proposal,
    ReviewDecision,
    User,
)
from monailabel.core.video import TrackDocument, TrackSubmission, VideoAsset
from monailabel.core.work import Assignment
from monailabel.server import console_api, main
from monailabel.server.app import create_app
from monailabel.server.assistant_tools import catalog
from monailabel.server.assistant_tools.base import ToolContext
from monailabel.server.assistant_tools.workspace import (
    FORM_COMMANDS,
    GUIDES,
    direct_command,
    unavailable_command,
)
from monailabel.server.auth import LoginSession
from monailabel.server.batch_annotation import submit_mask
from monailabel.server.desktops.models import DesktopSession
from monailabel.server.instructions import NO_PROJECT_CREATION

clip = test_videos.clip
isolated_cvat = test_videos.isolated_cvat

PASSWORD = "test-password-1234"
ADMINISTRATORS_CREATE = (
    "Only administrators can create projects on this server. Ask an administrator to create "
    "the project and give you a role in it."
)
SETTING = "Require a different reviewer"
LABELS = [
    {"id": 0, "name": "Background", "color": "#000000"},
    {"id": 1, "name": "Nuclei", "color": "#00ff00"},
    {"id": 2, "name": "Tissue", "color": "#ff0000"},
]


def account(http, username):
    response = http.post("/api/auth/users", json={"username": username, "password": PASSWORD})
    assert response.status_code == 201, response.text
    return response.json()


def signed_in(http, username, port=50001):
    """A separate browser for another account, or another sign-in of the same one."""
    browser = TestClient(http.app, client=("127.0.0.1", port))
    response = browser.post("/api/auth/login", json={"username": username, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return browser


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def finished(http, job):
    for _ in range(400):
        result = http.get(f"/api/jobs/{job['id']}").json()
        if result["status"] in {"succeeded", "failed", "cancelled", "interrupted"}:
            return result
        time.sleep(0.02)
    pytest.fail("The job did not finish.")


# Project creation


# A launcher run in these tests names an endpoint nothing listens on, so no local
# assistant, with its container and model download, can start even if a stub is removed.
NO_ASSISTANT = [
    *["--assistant", "compatible", "--assistant-model", "unused"],
    *["--assistant-base-url", "http://127.0.0.1:9/v1"],
]


def workspace(directory, monkeypatch, policy=None):
    # Keep every cache under the test's own directory, never the account's shared one.
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(directory / ".cache"))
    if policy is not None:
        monkeypatch.setenv("MONAILABEL_PROJECT_CREATION", policy)
    return TestClient(
        create_app(directory, chat_provider=ScriptedChat()), client=("127.0.0.1", 50000)
    )


def create_by_every_path(browser):
    """Every way an account can ask for a new project, as (name, response) pairs."""
    planner = browser.app.state.services.assistants.provider
    results = [
        ("route", browser.post("/api/projects", json={"name": "By route"})),
        # The page's own "Create a project" command is answered without the coordinator.
        ("form", browser.post("/api/assistant", json={"message": "Create a project"})),
    ]
    planner.queue = [call("create_project", name="By chat")]
    results.append(
        ("tool", browser.post("/api/assistant", json={"message": "Create a project named By chat"}))
    )
    # A name the user never wrote falls back to the form.
    planner.queue = [call("create_project", name="Invented")]
    results.append(("fallback", browser.post("/api/assistant", json={"message": "Start one"})))
    planner.queue = []
    return results


def test_any_account_creates_projects_by_default(http):
    account(http, "member")
    member = signed_in(http, "member")
    assert member.get("/api/auth/me").json()["can_create_projects"] is True
    results = dict(create_by_every_path(member))
    assert results["route"].status_code == 201
    assert results["form"].json()["data"] == {"form": "project"}
    assert results["tool"].json()["tools"] == ["create_project"]
    assert results["fallback"].json()["data"] == {"form": "project"}
    names = sorted(p["name"] for p in member.get("/api/projects").json())
    assert names == ["By chat", "By route"]
    # Whoever creates a project manages it.
    for project in member.get("/api/projects").json():
        roles = member.get(f"/api/projects/{project['id']}/permissions").json()["roles"]
        assert roles == ["manager"]


def test_restricted_creation_refuses_every_path_for_other_accounts(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, "administrators") as owner:
        owner.post("/api/auth/setup", json={"username": "owner", "password": PASSWORD})
        account(owner, "member")
        member = signed_in(owner, "member")
        assert member.get("/api/auth/me").json()["can_create_projects"] is False
        results = dict(create_by_every_path(member))
        # "fallback" is a tool call the account was never offered: it is refused like a route.
        for name in ("route", "fallback"):
            assert results[name].status_code == 403, (name, results[name].text)
            assert results[name].json()["code"] == "project_creation_restricted", name
            assert results[name].json()["detail"] == ADMINISTRATORS_CREATE, name
        # Asked in so many words, chat answers with that sentence and opens no form.
        for name in ("form", "tool"):
            assert results[name].status_code == 200, (name, results[name].text)
            reply = results[name].json()
            assert reply["message"] == ADMINISTRATORS_CREATE, name
            assert reply["tools"] == ["explain_unavailable"] and reply["data"] == {}, name
        store = owner.app.state.services.store
        assert store.list(Project) == [] and member.get("/api/projects").json() == []

        # Administrators are unaffected, and a member still works in a project they are given.
        assert owner.get("/api/auth/me").json()["can_create_projects"] is True
        results = dict(create_by_every_path(owner))
        assert results["route"].status_code == 201
        assert results["form"].json()["data"] == {"form": "project"}
        assert results["tool"].json()["tools"] == ["create_project"]
        assert len(store.list(Project)) == 2
        project = results["route"].json()
        prefix = f"/api/projects/{project['id']}"
        user = member.get("/api/auth/me").json()
        owner.put(prefix + "/members", json={"user_id": user["id"], "roles": ["manager"]})
        assert member.patch(
            prefix, json={"name": "Renamed", "base_version": project["version"]}
        ).is_success
        assert [p["name"] for p in member.get("/api/projects").json()] == ["Renamed"]

        # Losing administrator access takes the ability away at once.
        account(owner, "second")
        second = owner.get("/api/auth/users").json()[-1]
        assert owner.put(f"/api/auth/users/{second['id']}", json={"is_admin": True}).is_success
        promoted = signed_in(owner, "second", 50002)
        assert promoted.post("/api/projects", json={"name": "While administrator"}).is_success
        assert owner.put(f"/api/auth/users/{second['id']}", json={"is_admin": False}).is_success
        assert promoted.post("/api/projects", json={"name": "Afterwards"}).status_code == 403


def test_chat_does_not_offer_project_creation_to_an_account_that_cannot_create(
    tmp_path, monkeypatch
):
    with workspace(tmp_path, monkeypatch, "administrators") as owner:
        owner.post("/api/auth/setup", json={"username": "owner", "password": PASSWORD})
        account(owner, "member")
        member = signed_in(owner, "member")
        planner = owner.app.state.services.assistants.provider
        store = owner.app.state.services.store

        def ask(browser, message, *calls, path="/api/assistant"):
            """The reply, and what each coordinator step was given: its tools and messages."""
            planner.calls.clear()
            planner.queue = list(calls)
            response = browser.post(path, json={"message": message})
            planner.queue = []
            steps = [
                ({tool.name: tool for tool in tools}, [m.content for m in messages])
                for messages, tools in planner.calls
            ]
            return response, steps

        # A request in the user's own words reaches the coordinator, which has nothing that
        # creates a project and is told to answer with who can.
        wish = "My team needs somewhere to label liver scans"
        reply, steps = ask(
            member,
            wish,
            call("load_skill", name="monailabel-workspace"),
            call("explain_unavailable", action="create_project"),
        )
        assert reply.status_code == 200, reply.text
        assert reply.json()["message"] == ADMINISTRATORS_CREATE
        assert reply.json()["tools"] == ["explain_unavailable"] and reply.json()["data"] == {}
        (first, _), (tools, messages) = steps
        assert list(first) == ["load_skill"]
        assert "creating projects" not in first["load_skill"].description
        assert "monailabel-workspace opens setup forms" in first["load_skill"].description
        assert "create_project" not in tools
        forms = tools["open_form"].parameters["properties"]["form"]["enum"]
        assert "project" not in forms and {"dataset", "model", "team", "credential"} <= set(forms)
        assert "setup form: local file upload" in tools["open_form"].description
        explain = tools["explain_unavailable"]
        assert "create_project" in explain.parameters["properties"]["action"]["enum"]
        assert "This account cannot create projects" in explain.description
        assert f"<account_limits>\n{NO_PROJECT_CREATION}\n</account_limits>" in messages[-2]

        # An administrator on the same server is offered everything, as before.
        reply, steps = ask(
            owner,
            wish,
            call("load_skill", name="monailabel-workspace"),
            call("open_form", form="project"),
        )
        assert reply.json()["data"] == {"form": "project"}
        (first, _), (tools, messages) = steps
        assert "monailabel-workspace enables creating projects" in first["load_skill"].description
        assert "create_project" in tools
        assert "project" in tools["open_form"].parameters["properties"]["form"]["enum"]
        assert "setup form: project, local file upload" in tools["open_form"].description
        explain = tools["explain_unavailable"]
        assert "create_project" not in explain.parameters["properties"]["action"]["enum"]
        assert "cannot create projects" not in explain.description
        assert not any("account_limits" in content for content in messages)
        # An account that can create projects cannot be told that it cannot.
        administrator = store.get(User, owner.get("/api/auth/me").json()["id"])
        services = owner.app.state.services
        assert services.auth.can_create_projects(administrator)
        registry = catalog(ToolContext(services, None, administrator, AssistantContext(), wish))
        (wrong,) = call("explain_unavailable", action="create_project").tool_calls
        with pytest.raises(DomainError) as invalid:
            registry.execute(wrong)
        assert invalid.value.code == "invalid_tool_arguments"

        # An exact request is answered without the coordinator, in a project as well.
        project = owner.post("/api/projects", json={"name": "Shared"}).json()
        user = member.get("/api/auth/me").json()
        prefix = f"/api/projects/{project['id']}"
        owner.put(prefix + "/members", json={"user_id": user["id"], "roles": ["manager"]})
        for path in ("/api/assistant", prefix + "/assistant"):
            for message in ("New project", "How do I create a project?", "Set up a project for CT"):
                reply, steps = ask(member, message, path=path)
                assert reply.json()["message"] == ADMINISTRATORS_CREATE, (path, message)
                assert reply.json()["tools"] == ["explain_unavailable"] and steps == []
        # The starter question is answered for an account that cannot create a project.
        reply, steps = ask(member, "How do I get started?", path="/api/assistant")
        assert reply.json()["message"] == GUIDES["start_as_member"] and steps == []
        assert "administrator creates projects" in GUIDES["start_as_member"]
        assert "Create a project" not in GUIDES["start_as_member"]
        # The forms the account does have still open.
        reply, steps = ask(member, "Import files", path=prefix + "/assistant")
        assert reply.json()["data"] == {"form": "dataset"} and steps == []

        # A tool call the account was never offered is refused by the tool itself.
        for message, forged in (
            ("Get a Liver study going", call("create_project", name="Liver")),
            ("Start one", call("open_form", form="project")),
        ):
            reply, _ = ask(member, message, forged)
            assert reply.status_code == 403, reply.text
            assert reply.json()["code"] == "project_creation_restricted"
            assert reply.json()["detail"] == ADMINISTRATORS_CREATE
        assert [p.name for p in store.list(Project)] == ["Shared"]


@pytest.mark.parametrize(
    "message,asks",
    [
        ("Create a project", True),
        ("  NEW project. ", True),
        ("create project", True),
        ("Please create a new project", True),
        ("Can I create a project?", True),
        ("How do I create a project?", True),
        ("Create a project named Liver CT", True),
        ("I'd like to set up another project for my team", True),
        ("Start a project called Kidney", True),
        # Anything else is read by the coordinator, whose tools do not offer creation either.
        ("Open my project", False),
        ("Create a project model", False),
        ("Create a model for this project", False),
        ("Create a project and import the sample data", False),
        ("Do not create a project", False),
        ("Delete project and create a new one", False),
        ("Import files", False),
    ],
)
def test_only_an_exact_request_for_a_new_project_skips_the_coordinator(message, asks):
    restricted = unavailable_command(message, viewer=False, creates=False)
    assert restricted == ("create_project" if asks else None)
    # In a viewer too: the account cannot create a project from anywhere.
    assert unavailable_command(message, viewer=True, creates=False) == restricted
    # An account that may create projects is never answered this way.
    assert unavailable_command(message, viewer=False) is None
    assert unavailable_command(message, viewer=False, creates=True) is None


def test_every_exact_form_command_follows_the_creation_policy():
    for command, form in FORM_COMMANDS.items():
        usual = direct_command(command, AssistantContext(), project=True)
        assert (usual.name, usual.arguments) == ("open_form", {"form": form})
        restricted = direct_command(command, AssistantContext(), project=True, creates=False)
        if form == "project":
            assert restricted.name == "explain_unavailable"
            assert restricted.arguments == {"action": "create_project"}
        else:
            assert (restricted.name, restricted.arguments) == (usual.name, usual.arguments)
    assert "project" in FORM_COMMANDS.values()


def test_every_function_that_creates_a_project_checks_the_policy():
    """A new creation path must call the policy check."""
    source = Path(console_api.__file__).parent
    creators = {}
    for path in source.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            called = {
                ast.unparse(item.func) for item in ast.walk(node) if isinstance(item, ast.Call)
            }
            if any(name.endswith("datasets.create") for name in called):
                creators[f"{path.name}:{node.name}"] = any(
                    name.endswith("auth.require_project_creation") for name in called
                )
    assert set(creators) == {"api.py:create_project", "workspace.py:create_project"}
    assert all(creators.values())
    # Project records are inserted in one place.
    inserts = [
        path.name
        for path in source.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "Project"
    ]
    assert inserts == ["data.py"]


@pytest.mark.parametrize("value", ["admins", "", "Administrators", "everyone,administrators"])
def test_an_unknown_creation_policy_stops_the_server(tmp_path, monkeypatch, value, capsys):
    with (
        pytest.raises(ValueError, match="MONAILABEL_PROJECT_CREATION must be one of"),
        workspace(tmp_path, monkeypatch, value),
    ):
        pass
    # The launcher reports it before opening the workspace.
    monkeypatch.setattr(main, "create_app", lambda *a, **k: pytest.fail("The server started."))
    monkeypatch.setattr(
        sys, "argv", ["monailabel", "--data-dir", str(tmp_path / "unused"), *NO_ASSISTANT]
    )
    with pytest.raises(SystemExit) as stopped:
        main.main()
    assert stopped.value.code == 2
    assert "MONAILABEL_PROJECT_CREATION must be one of" in capsys.readouterr().err
    assert not (tmp_path / "unused").exists()


def test_the_launcher_option_sets_the_policy_and_rejects_other_values(
    tmp_path, monkeypatch, capsys
):
    # Set through monkeypatch first so the value the launcher writes is removed afterwards.
    monkeypatch.setenv("MONAILABEL_PROJECT_CREATION", "everyone")
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.setattr(main, "create_app", lambda *a, **k: pytest.fail("The server started."))
    monkeypatch.setattr(sys, "argv", ["monailabel", "--project-creation", "nobody", *NO_ASSISTANT])
    with pytest.raises(SystemExit) as stopped:
        main.main()
    assert stopped.value.code == 2 and "--project-creation" in capsys.readouterr().err

    started = []
    monkeypatch.setattr(main, "configure_workspace", lambda directory: tmp_path)
    monkeypatch.setattr(
        main,
        "create_app",
        lambda *a, **k: SimpleNamespace(state=SimpleNamespace()),
    )
    monkeypatch.setattr(
        main.uvicorn,
        "run",
        lambda *a, **k: started.append(main.os.environ["MONAILABEL_PROJECT_CREATION"]),
    )
    monkeypatch.setattr(
        sys, "argv", ["monailabel", "--project-creation", "administrators", *NO_ASSISTANT]
    )
    main.main()
    assert started == ["administrators"]


# Sessions


def sessions(browser, **kwargs):
    response = browser.get("/api/auth/sessions", **kwargs)
    assert response.status_code == 200, response.text
    return response.json()


def test_an_account_lists_only_its_own_sessions_without_any_token(http):
    account(http, "member")
    laptop = signed_in(http, "member")
    token = laptop.post("/api/auth/token").json()["token"]
    cookie = laptop.cookies["monailabel_session"]

    listed = sessions(laptop)
    assert [(s["label"], s["current"]) for s in listed] == [
        ("Password sign-in", True),
        ("API token", False),
    ]
    assert all(set(s) == {"id", "label", "created_at", "expires_at", "current"} for s in listed)
    now = datetime.now(UTC)
    for item in listed:
        assert now - timedelta(minutes=1) < datetime.fromisoformat(item["created_at"]) <= now
        assert now < datetime.fromisoformat(item["expires_at"]) <= now + timedelta(hours=12)
    text = json.dumps(listed)
    assert token not in text and cookie not in text

    # The same list seen with the token marks the token as the current session.
    assert [s["current"] for s in sessions(TestClient(http.app), headers=bearer(token))] == [
        False,
        True,
    ]
    # The administrator sees their own setup sign-in and nothing of the member's.
    own = sessions(http)
    assert [(s["label"], s["current"]) for s in own] == [("Password sign-in", True)]
    assert not {s["id"] for s in own} & {s["id"] for s in listed}

    # A session id identifies a session to its owner. It never signs anyone in.
    for item in listed:
        anonymous = TestClient(http.app)
        assert anonymous.get("/api/auth/me", headers=bearer(item["id"])).status_code == 401
        anonymous.cookies.set("monailabel_session", item["id"])
        assert anonymous.get("/api/auth/me").status_code == 401
        assert anonymous.get("/api/auth/sessions").status_code == 401
        assert anonymous.delete(f"/api/auth/sessions/{item['id']}").status_code == 401


def test_ending_one_session_ends_its_tokens_and_leaves_the_others(http):
    account(http, "member")
    laptop = signed_in(http, "member")
    desk = signed_in(http, "member", 50002)
    token = laptop.post("/api/auth/token").json()["token"]
    other_token = desk.post("/api/auth/token").json()["token"]
    first, second, _, _ = sessions(desk)
    assert not first["current"] and second["current"]

    # Another account cannot end it, and learns nothing about whether it exists.
    refused = http.delete(f"/api/auth/sessions/{first['id']}")
    missing = http.delete("/api/auth/sessions/" + "0" * 64)
    assert refused.status_code == missing.status_code == 404
    assert refused.json() == missing.json() == {"code": "not_found", "detail": "Session not found."}
    assert laptop.get("/api/auth/me").status_code == 200

    ended = desk.delete(f"/api/auth/sessions/{first['id']}")
    assert ended.json() == {"signed_out": True, "current": False}
    assert laptop.get("/api/auth/me").status_code == 401
    assert http.get("/api/auth/me", headers=bearer(token)).status_code == 401
    assert desk.get("/api/auth/me").status_code == 200
    assert TestClient(http.app).get("/api/auth/me", headers=bearer(other_token)).is_success
    assert [s["label"] for s in sessions(desk)] == ["Password sign-in", "API token"]
    # It is gone for its owner too, and the administrator's session was never touched.
    assert desk.delete(f"/api/auth/sessions/{first['id']}").status_code == 404
    assert http.get("/api/auth/me").status_code == 200

    # A token that ends the sign-in it came from has ended itself.
    reply = TestClient(http.app).delete(
        f"/api/auth/sessions/{second['id']}", headers=bearer(other_token)
    )
    assert reply.json() == {"signed_out": True, "current": True}
    assert desk.get("/api/auth/me").status_code == 401
    assert http.get("/api/auth/me", headers=bearer(other_token)).status_code == 401


def test_ending_the_current_session_signs_this_browser_out(http):
    account(http, "member")
    browser = signed_in(http, "member")
    (current,) = sessions(browser)
    reply = browser.delete(f"/api/auth/sessions/{current['id']}")
    assert reply.json() == {"signed_out": True, "current": True}
    assert 'monailabel_session=""' in reply.headers["set-cookie"]
    assert browser.get("/api/auth/me").status_code == 401
    assert browser.get("/api/auth/sessions").status_code == 401


def test_session_routes_keep_the_account_protections(http):
    (current,) = sessions(http)
    route = f"/api/auth/sessions/{current['id']}"
    assert http.delete(route, headers={"Origin": "https://attacker.example"}).status_code == 403
    assert http.delete(route, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    for method, path in (("GET", "/api/auth/sessions"), ("DELETE", route)):
        stale = http.request(method, path, headers={"X-Workspace-User": "someone-else"})
        assert stale.status_code == 409 and stale.json()["code"] == "account_changed"
    assert http.get("/api/auth/me").status_code == 200
    # Sessions that were signed out everywhere are not listed after the next sign-in.
    account(http, "member")
    browser = signed_in(http, "member")
    browser.post("/api/auth/token")
    assert browser.post("/api/auth/logout", json={"everywhere": True}).is_success
    assert [s["label"] for s in sessions(signed_in(http, "member", 50002))] == ["Password sign-in"]


def test_expired_sessions_are_not_listed_and_cannot_be_ended_or_extended(http):
    account(http, "member")
    browser = signed_in(http, "member")
    old = signed_in(http, "member", 50002)
    store = http.app.state.services.store
    expired = next(s["id"] for s in sessions(old) if s["current"])
    with store.transaction() as session:
        record = session.get(LoginSession, expired)
        session.update(record.model_copy(update={"expires_at": datetime.now(UTC)}))
    assert [s["current"] for s in sessions(browser)] == [True]
    assert browser.delete(f"/api/auth/sessions/{expired}").status_code == 404
    # A token cannot be made from a session that ended while the request was in flight.
    auth = http.app.state.services.auth
    member = auth.authenticate(browser.cookies["monailabel_session"])
    owner = auth.authenticate(http.cookies["monailabel_session"])
    for user, parent in (
        (member, old.cookies["monailabel_session"]),
        (member, "never-issued"),
        # Nor from another account's session.
        (owner, browser.cookies["monailabel_session"]),
    ):
        with pytest.raises(DomainError, match="Sign in again") as stopped:
            auth.issue(user, parent)
        assert stopped.value.status == 401
    assert [s["label"] for s in sessions(browser)] == ["Password sign-in"]


def test_sessions_from_before_labels_still_load_and_work(http):
    account(http, "member")
    browser = signed_in(http, "member")
    token = browser.post("/api/auth/token").json()["token"]
    store = http.app.state.services.store
    with store.transaction() as session:
        session.connection.execute(
            "UPDATE records SET data=json_remove(data,'$.label') WHERE kind='LoginSession'"
        )
        rows = session.connection.execute(
            "SELECT data FROM records WHERE kind='LoginSession'"
        ).fetchall()
    assert rows and all("label" not in json.loads(row[0]) for row in rows)
    assert http.get("/api/auth/me", headers=bearer(token)).status_code == 200
    assert [s["label"] for s in sessions(browser)] == ["Sign-in", "Token"]
    older = sessions(browser)[1]
    assert browser.delete(f"/api/auth/sessions/{older['id']}").is_success
    assert http.get("/api/auth/me", headers=bearer(token)).status_code == 401


@pytest.fixture
def desktops(http, monkeypatch):
    """Browser desktops without Docker: record what each one was started with."""
    runtime = http.app.state.services.desktops.runtime
    running, started = set(), []

    def start(identifier, viewer, configuration, progress):
        started.append(configuration)
        running.add(identifier)

    monkeypatch.setattr(runtime, "start", start)
    monkeypatch.setattr(runtime, "running", lambda identifier: identifier in running)
    monkeypatch.setattr(runtime, "stop", lambda identifier: running.discard(identifier))
    return SimpleNamespace(running=running, started=started)


@pytest.fixture
def native(monkeypatch):
    """Native viewer launches on this computer, without starting a viewer."""
    launched = []

    class Manager:
        def ensure(self, name, progress=None):
            return name

        def launch(self, installation, url, project_id, **options):
            launched.append(options["token"])
            return {"viewer": installation}

    monkeypatch.setattr(console_api, "ViewerManager", Manager)
    monkeypatch.setattr(console_api, "local_desktop", lambda request: True)
    return SimpleNamespace(launched=launched)


def test_viewer_tokens_are_labelled_and_end_alone(http, seeded, desktops, native):
    volume = seeded[1][0]
    project = http.post("/api/projects", json={"name": "Pathology", "labels": LABELS}).json()
    slide = image(http, f"/api/projects/{project['id']}", "slide.png")
    for asset in (volume, slide):
        for target in ("auto", "browser"):
            launch = http.post(f"/api/assets/{asset['id']}/viewer?target={target}")
            assert finished(http, launch.json())["status"] == "succeeded"
    assert [s["label"] for s in sessions(http)] == [
        "Password sign-in",
        "Slicer viewer",
        "Slicer browser desktop",
        "QuPath viewer",
        "QuPath browser desktop",
    ]
    tokens = [
        native.launched[0],
        desktops.started[0]["token"],
        native.launched[1],
        desktops.started[1]["token"],
    ]
    for token in tokens:
        assert http.get("/api/auth/me", headers=bearer(token)).status_code == 200

    # Ending the Slicer viewer's session ends that token only.
    listed = sessions(http)
    assert http.delete(f"/api/auth/sessions/{listed[1]['id']}").json()["current"] is False
    assert [http.get("/api/auth/me", headers=bearer(token)).status_code for token in tokens] == [
        401,
        200,
        200,
        200,
    ]

    # Ending a browser desktop revokes its token, so it leaves the list.
    store = http.app.state.services.store
    desktop = next(d for d in store.list(DesktopSession) if d.viewer == "slicer")
    assert desktop.credential_id == listed[2]["id"]
    assert http.delete(f"/api/desktops/{desktop.id}").status_code == 204
    assert http.get("/api/auth/me", headers=bearer(tokens[1])).status_code == 401
    assert [s["label"] for s in sessions(http)] == [
        "Password sign-in",
        "QuPath viewer",
        "QuPath browser desktop",
    ]
    # Ending a desktop's session from the list revokes the token and keeps the desktop,
    # and the draft in it, for its owner to reconnect to.
    remaining = next(d for d in store.list(DesktopSession) if not d.ended)
    assert http.delete(f"/api/auth/sessions/{remaining.credential_id}").is_success
    assert http.get("/api/auth/me", headers=bearer(tokens[3])).status_code == 401
    assert remaining.id in desktops.running
    assert http.get(f"/api/desktops/{remaining.id}").status_code == 200

    # Signing out the browser leaves a running viewer its own token, as before.
    assert http.post("/api/auth/logout").is_success
    assert TestClient(http.app).get("/api/auth/me", headers=bearer(tokens[2])).is_success


@pytest.mark.parametrize("target", ["auto", "browser"])
def test_a_launch_queued_before_sign_out_creates_no_token(
    http, seeded, desktops, native, target, monkeypatch
):
    """Signing out everywhere must not be followed by a new token from an older request."""
    service = http.app.state.services
    cookie = http.cookies["monailabel_session"]
    queue = service.jobs.submit

    def sign_out_first(*args, **kwargs):
        # The request was authenticated; its job starts only after the account signed out.
        service.auth.revoke(cookie, everywhere=True)
        return queue(*args, **kwargs)

    monkeypatch.setattr(service.jobs, "submit", sign_out_first)
    job = http.post(f"/api/assets/{seeded[1][0]['id']}/viewer?target={target}")
    assert job.status_code == 202, job.text
    result = finished(signed_in(http, "owner"), job.json())
    assert result["status"] == "failed" and "Sign in again" in result["error"], result
    assert not native.launched and not desktops.started
    live = [s for s in service.store.list(LoginSession) if not s.revoked]
    assert [s.label for s in live] == ["Password sign-in"]
    assert not service.store.list(DesktopSession)


# A different reviewer


def image(http, prefix, name):
    content = io.BytesIO()
    Image.fromarray(np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)).save(
        content, format="PNG"
    )
    response = http.post(
        prefix + "/assets/upload",
        params={"name": name, "group_id": name},
        content=content.getvalue(),
    )
    assert response.status_code == 201, response.text
    return response.json()


def mask(value=1):
    pixels = np.zeros((12, 16), dtype=np.uint8)
    pixels[2:6, 3:9] = value
    return pixels


def submit(browser, asset, revision=0, value=1, **extra):
    response = browser.post(
        f"/api/assets/{asset['id']}/review",
        json={
            "base_revision": revision,
            "covered_labels": [0, 1, 2],
            "mask": mask(value).tolist(),
            **extra,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def require_other_reviewer(browser, prefix, required=True):
    version = browser.get(prefix).json()["version"]
    return browser.put(
        prefix + "/review-policy",
        json={"different_reviewer_required": required, "base_version": version},
    )


def refused(response):
    """The refusal every decision path gives for the reviewer's own submission."""
    assert response.status_code == 403, response.text
    body = response.json()
    assert body["code"] == "different_reviewer_required" and SETTING in body["detail"]
    return True


def decide(browser, annotation, verdict="accepted"):
    return browser.post(f"/api/annotations/{annotation['id']}/decision", json={"verdict": verdict})


def decide_batch(browser, prefix, annotations, verdict="accepted"):
    seen = {d["annotation_id"]: d["id"] for d in browser.get(prefix + "/decisions").json()}
    items = [{"annotation_id": a["id"], "decision_id": seen.get(a["id"])} for a in annotations]
    return browser.post(prefix + "/review-decisions", json={"items": items, "verdict": verdict})


def complete(browser, asset, revision, value=1):
    """A viewer's corrected acceptance: the mask and the decision in one request."""
    return browser.post(
        f"/api/assets/{asset['id']}/review-complete",
        content=mask(value).tobytes(),
        headers={
            "X-MONAILABEL-REVIEW": json.dumps(
                {"base_revision": revision, "covered_labels": [0, 1, 2]}
            )
        },
    )


def inspect(browser, asset, revision, value=1):
    """The coverage form's acceptance of an inspected mask."""
    return browser.post(
        f"/api/assets/{asset['id']}/inspections",
        content=mask(value).tobytes(),
        headers={
            "X-Edit": json.dumps(
                {
                    "base_revision": revision,
                    "present": [value],
                    "absent": [3 - value],
                    "accept": True,
                }
            )
        },
    )


@pytest.fixture
def team(http):
    """An administrator's project: an annotator who also reviews, a reviewer and a manager."""
    project = http.post("/api/projects", json={"name": "Two readers", "labels": LABELS}).json()
    prefix = f"/api/projects/{project['id']}"
    people = {}
    members = {
        "annotator": ["annotator", "reviewer"],
        "reviewer": ["reviewer"],
        "manager": ["manager"],
    }
    for port, (name, roles) in enumerate(members.items(), 50001):
        user = account(http, name)
        assert http.put(
            prefix + "/members", json={"user_id": user["id"], "roles": roles}
        ).is_success
        people[name] = signed_in(http, name, port)
    return SimpleNamespace(
        prefix=prefix,
        project=project,
        owner=http,
        store=http.app.state.services.store,
        services=http.app.state.services,
        decisions=lambda: http.get(prefix + "/decisions").json(),
        own=lambda browser: browser.get(prefix + "/permissions").json()["own_submissions"],
        **people,
    )


def test_one_person_annotates_and_accepts_alone_by_default(http):
    project = http.post("/api/projects", json={"name": "Solo", "labels": LABELS}).json()
    prefix = f"/api/projects/{project['id']}"
    assert project["different_reviewer_required"] is False
    first, second, third, fourth = (image(http, prefix, f"{n}.png") for n in range(4))
    saved = submit(http, first)
    assert decide(http, saved).status_code == 201
    assert decide(http, saved, "changes_requested").status_code == 201
    assert decide_batch(http, prefix, [saved, submit(http, second)]).status_code == 200
    submit(http, third)
    assert complete(http, third, 1, value=2).status_code == 201
    submit(http, fourth)
    assert inspect(http, fourth, 1).status_code == 201
    region = {"x": 1, "y": 1, "width": 6, "height": 6}
    submit(http, fourth, 1, regions=[region])
    (unit,) = http.get(prefix + "/review-units").json()
    own_unit = http.post(
        f"/api/review-units/{unit['id']}/decision",
        json={"base_revision": unit["revision"], "verdict": "accepted"},
    )
    assert own_unit.status_code == 201, own_unit.text
    assert {d["reviewer_id"] for d in http.get(prefix + "/decisions").json()} == {
        http.get("/api/auth/me").json()["id"]
    }
    assert http.get(prefix + "/permissions").json()["own_submissions"] == []


def test_self_review_is_refused_on_every_image_decision_path(team):
    assert require_other_reviewer(team.owner, team.prefix).json()["different_reviewer_required"]
    assets = [image(team.owner, team.prefix, f"{n}.png") for n in range(4)]
    own = [submit(team.annotator, asset) for asset in assets[:3]]
    colleague = submit(team.manager, assets[3])
    assert sorted(team.own(team.annotator)) == sorted(a["id"] for a in own)
    assert team.own(team.manager) == [colleague["id"]] and team.own(team.reviewer) == []

    for verdict in ("accepted", "changes_requested", "pending"):
        assert refused(decide(team.annotator, own[0], verdict))
    for verdict in ("accepted", "changes_requested"):
        assert refused(decide_batch(team.annotator, team.prefix, [own[0]], verdict))
    # Leaving a pending review pending records nothing, so there is nothing to refuse.
    assert decide_batch(team.annotator, team.prefix, [own[0]], "pending").json() == []
    # One own submission stops the whole selection: nothing in it is decided.
    assert refused(decide_batch(team.annotator, team.prefix, [colleague, own[1]]))
    assert refused(complete(team.annotator, assets[1], 1, value=2))
    assert refused(inspect(team.annotator, assets[2], 1))
    assert team.decisions() == []
    assert [a.revision for a in team.store.list(Asset, team.project["id"])] == [1, 1, 1, 1]

    # Someone else's work is still theirs to review, and a different reviewer decides the rest.
    assert decide(team.annotator, colleague).status_code == 201
    assert decide(team.reviewer, own[0]).status_code == 201
    assert decide_batch(team.reviewer, team.prefix, own[:2], "changes_requested").status_code == 200
    assert complete(team.reviewer, assets[1], 1, value=2).status_code == 201
    assert inspect(team.reviewer, assets[2], 1).status_code == 201
    reviewers = {d["reviewer_id"] for d in team.decisions()}
    assert team.annotator.get("/api/auth/me").json()["id"] in reviewers and len(reviewers) == 2


def test_the_assistant_proposes_only_the_reviews_the_account_can_decide(team):
    assets = [image(team.owner, team.prefix, f"{n}.png") for n in range(4)]
    own = [submit(team.annotator, asset) for asset in assets[:3]]
    colleague = submit(team.manager, assets[3])
    planner = team.services.assistants.provider

    def preview(browser, **arguments):
        planner.queue = [call("review_saved_annotations", verdict="accepted", **arguments)]
        return browser.post(team.prefix + "/assistant", json={"message": "Accept these"})

    def proposed(reply):
        return sorted(item["annotation_id"] for item in reply["data"]["review_preview"]["items"])

    # Off by default: everything pending is proposed and nothing is said about whose it is.
    everything = preview(team.annotator, scope="pending").json()
    assert proposed(everything) == sorted(a["id"] for a in [*own, colleague])
    assert "review_note" not in everything["data"]
    assert "different reviewer" not in everything["message"]

    require_other_reviewer(team.owner, team.prefix)
    reply = preview(team.annotator, scope="pending").json()
    assert proposed(reply) == [colleague["id"]]
    note = (
        "This project requires a different reviewer: "
        "3 revisions you submitted are left for someone else."
    )
    assert reply["data"]["review_note"] == note and reply["message"].endswith(" " + note)
    # A named selection is trimmed the same way.
    chosen = preview(
        team.manager, scope="selected", annotation_ids=[colleague["id"], own[0]["id"]]
    ).json()
    assert proposed(chosen) == [own[0]["id"]]
    assert chosen["data"]["review_note"] == (
        "This project requires a different reviewer: "
        "1 revision you submitted is left for someone else."
    )
    # Someone who submitted none of it is offered all of it, without a note.
    other = preview(team.reviewer, scope="pending").json()
    assert len(proposed(other)) == 4 and "review_note" not in other["data"]

    # The decision is still checked when it is confirmed: adding an own revision is refused.
    forged = {
        **reply["data"]["review_preview"],
        "items": [
            *reply["data"]["review_preview"]["items"],
            {"annotation_id": own[0]["id"], "decision_id": None},
        ],
    }
    assert refused(team.annotator.post(team.prefix + "/review-decisions", json=forged))
    assert team.decisions() == []
    # What the assistant proposed is applied as it stands.
    confirmed = team.annotator.post(
        team.prefix + "/review-decisions", json=reply["data"]["review_preview"]
    )
    assert confirmed.status_code == 200, confirmed.text
    assert [d["annotation_id"] for d in team.decisions()] == [colleague["id"]]

    # Only when nothing is left to decide is the request refused, with the setting named.
    assert refused(preview(team.annotator, scope="pending"))
    assert refused(preview(team.annotator, scope="selected", annotation_ids=[own[1]["id"]]))
    # A request that matches nothing was never about this rule.
    nothing = preview(team.annotator, scope="changes_requested")
    assert nothing.json()["message"] == "No saved reviews match this selection."
    assert len(team.decisions()) == 1


def test_a_corrected_acceptance_judges_the_revision_under_review(team):
    require_other_reviewer(team.owner, team.prefix)
    asset = image(team.owner, team.prefix, "corrected.png")
    submit(team.annotator, asset)
    corrected = complete(team.reviewer, asset, 1, value=2)
    assert corrected.status_code == 201 and corrected.json()["revision"] == 2
    # The correction is now the reviewer's own submission: a later decision needs someone else.
    assert team.own(team.reviewer) == [corrected.json()["id"]] and team.own(team.annotator) == []
    assert refused(decide(team.reviewer, corrected.json(), "pending"))
    assert refused(complete(team.reviewer, asset, 2, value=1))
    assert decide(team.annotator, corrected.json(), "changes_requested").status_code == 201
    assert [d["verdict"] for d in team.decisions()] == ["accepted", "changes_requested"]


def test_regions_are_reviewed_by_someone_other_than_their_submitter(team):
    require_other_reviewer(team.owner, team.prefix)
    asset = image(team.owner, team.prefix, "regions.png")
    region = {"x": 1, "y": 1, "width": 8, "height": 8}
    submit(team.annotator, asset, regions=[region])
    (unit,) = team.owner.get(team.prefix + "/review-units").json()
    body = {"base_revision": unit["revision"], "verdict": "accepted"}
    route = f"/api/review-units/{unit['id']}/decision"
    current = team.owner.get(f"/api/assets/{asset['id']}").json()["annotation_id"]
    assert sorted(team.own(team.annotator)) == sorted([current, unit["annotation_id"]])
    assert refused(team.annotator.post(route, json=body))
    assert refused(decide_batch(team.annotator, team.prefix, [{"id": unit["annotation_id"]}]))
    assert team.decisions() == []
    assert team.reviewer.post(route, json=body).status_code == 201

    # A colleague's whole-image revision that leaves the region untouched does not make
    # the region theirs: its submitter still cannot decide it on its own.
    whole = submit(team.manager, asset, 1, value=1)
    (unit,) = team.owner.get(team.prefix + "/review-units").json()
    assert team.own(team.annotator) == [unit["annotation_id"]]
    decision = team.decisions()[-1]["id"]
    assert refused(team.annotator.post(route, json=body | {"decision_id": decision}))

    # Nor through the colleague's whole image, whose decision is copied to the region.
    recorded = team.decisions()
    assert refused(decide(team.annotator, whole))
    assert refused(decide_batch(team.annotator, team.prefix, [whole]))
    assert refused(complete(team.annotator, asset, 2))
    assert "Region 1, which you submitted" in decide(team.annotator, whole).json()["detail"]
    assert team.decisions() == recorded
    assert team.owner.get(f"/api/assets/{asset['id']}").json()["revision"] == 2
    assert decide(team.reviewer, whole).status_code == 201
    assert [d["annotation_id"] for d in team.decisions()[len(recorded) :]] == [
        whole["id"],
        unit["annotation_id"],
    ]


def test_video_decisions_need_a_different_reviewer(team, clip):
    require_other_reviewer(team.owner, team.prefix)
    video = team.owner.post(
        team.prefix + "/videos/upload",
        params={"name": "clip.mp4", "group_id": "procedure-1", "labels": ["Nuclei"]},
        content=clip,
    ).json()
    polygon = [1, 1, 20, 1, 20, 20, 1, 20]
    document = {
        "tracks": [
            {
                "id": "first",
                "label_id": 1,
                "keyframes": [{"frame": n, "points": polygon} for n in range(2)]
                + [{"frame": 2, "points": polygon, "outside": True}],
            }
        ]
    }
    saved = team.annotator.post(
        f"/api/videos/{video['id']}/review", json={"base_revision": 0, "document": document}
    )
    assert saved.status_code == 201, saved.text
    (unit,) = team.owner.get(team.prefix + "/review-units").json()
    assert sorted(team.own(team.annotator)) == sorted([saved.json()["id"], unit["annotation_id"]])
    whole = {"base_revision": 1, "verdict": "accepted"}
    ranged = {"base_revision": unit["revision"], "verdict": "accepted"}
    for verdict in ("accepted", "changes_requested", "pending"):
        assert refused(
            team.annotator.post(
                f"/api/videos/{video['id']}/decision", json=whole | {"verdict": verdict}
            )
        )
    assert refused(team.annotator.post(f"/api/review-units/{unit['id']}/decision", json=ranged))
    # The assistant's video review tool records nothing either.
    assert refused(
        request_tool(
            team.annotator,
            team.project["id"],
            "Accept",
            "review_video_tracks",
            video_id=video["id"],
            **whole,
        )
    )
    assert team.decisions() == []
    accepted = request_tool(
        team.reviewer,
        team.project["id"],
        "Accept",
        "review_video_tracks",
        video_id=video["id"],
        **whole,
    )
    assert accepted.status_code == 200, accepted.text
    assert {d["reviewer_id"] for d in team.decisions()} == {
        team.reviewer.get("/api/auth/me").json()["id"]
    }

    # A colleague's later revision leaves the first range with its submitter, who then
    # cannot decide it through the whole video either.
    document["tracks"].append(
        {
            "id": "second",
            "label_id": 1,
            "keyframes": [{"frame": n, "points": polygon} for n in (4, 5)],
        }
    )
    later = team.manager.post(
        f"/api/videos/{video['id']}/review", json={"base_revision": 1, "document": document}
    )
    assert later.status_code == 201, later.text
    units = team.owner.get(team.prefix + "/review-units").json()
    assert len(units) == 2
    assert team.own(team.annotator) == [unit["annotation_id"]]
    (added,) = [u for u in units if u["id"] != unit["id"]]
    whole = {"base_revision": 2, "verdict": "accepted"}
    route = f"/api/videos/{video['id']}/decision"
    recorded = team.decisions()
    assert refused(team.annotator.post(route, json=whole))
    assert "which you submitted" in team.annotator.post(route, json=whole).json()["detail"]
    assert refused(team.manager.post(route, json=whole))
    assert team.decisions() == recorded
    # The colleague's own range is still theirs to review, and the whole video another's.
    ranged = {"base_revision": added["revision"], "verdict": "accepted"}
    assert (
        team.annotator.post(f"/api/review-units/{added['id']}/decision", json=ranged).status_code
        == 201
    )
    assert team.reviewer.post(route, json=whole).is_success
    assert [d["annotation_id"] for d in team.decisions()[-3:]] == [
        later.json()["id"],
        unit["annotation_id"],
        added["annotation_id"],
    ]

    # A submission that carries its own decision is held to the same rule.
    users = {user.username: user for user in team.store.list(User)}
    correction = TrackSubmission(base_revision=2, document=TrackDocument.model_validate(document))
    accept = DecisionRequest(verdict="accepted")
    for name in ("manager", "annotator"):
        with pytest.raises(DomainError) as error:
            team.services.videos.submit(video["id"], correction, users[name], accept)
        assert error.value.code == "different_reviewer_required"
    assert team.store.get(VideoAsset, video["id"]).revision == 2
    team.services.videos.submit(video["id"], correction, users["reviewer"], accept)
    assert team.store.get(VideoAsset, video["id"]).revision == 3


def test_restored_and_batch_submitted_work_keeps_its_submitters(team):
    require_other_reviewer(team.owner, team.prefix)
    asset = image(team.owner, team.prefix, "restored.png")
    original = submit(team.annotator, asset)
    submit(team.manager, asset, 1, value=2)
    # A colleague restoring the annotator's revision does not turn it into reviewable work
    # for the annotator, and the colleague who restored it cannot review it either.
    restored = team.manager.post(
        f"/api/assets/{asset['id']}/restore",
        json={"annotation_id": original["id"], "base_revision": 2, "reviewer": "ignored"},
    )
    assert restored.status_code == 201 and restored.json()["restored_from"] == original["id"]
    assert team.own(team.annotator) == team.own(team.manager) == [restored.json()["id"]]
    assert refused(decide(team.annotator, restored.json()))
    assert refused(decide(team.manager, restored.json()))
    assert decide(team.reviewer, restored.json()).status_code == 201

    # A mask a model generated belongs to the account that sent it to review.
    generated = image(team.owner, team.prefix, "generated.png")
    annotator = team.annotator.get("/api/auth/me").json()["id"]
    with team.store.transaction() as session:
        proposal = Proposal(
            project_id=team.project["id"],
            asset_id=generated["id"],
            base_revision=0,
            model_ids=["model"],
            label_ids=[1],
            mask_key=team.services.artifacts.put_array(mask()),
            prompt="",
        )
        session.insert(proposal)
        sent = submit_mask(session, session.get(Asset, generated["id"]), proposal, annotator)
    assert sent.id in team.own(team.annotator)
    assert refused(decide(team.annotator, {"id": sent.id}))
    assert decide(team.manager, {"id": sent.id}).status_code == 201


def assign(browser, prefix, member, assets, task="review", previous=None):
    targets = [
        {"asset_id": asset["id"], "previous_id": (previous or {}).get(asset["id"])}
        for asset in assets
    ]
    return browser.put(
        prefix + "/assignments", json={"membership_id": member, "task": task, "targets": targets}
    )


def test_the_work_queue_never_hands_an_account_a_review_of_its_own_submission(team):
    members = {m["username"]: m["id"] for m in team.owner.get(team.prefix + "/members").json()}

    def queue(browser):
        listed = browser.get(team.prefix + "/assignments").json()
        return sorted((a["asset_id"], a["task"], a["membership_id"]) for a in listed)

    def stored(asset, task="review"):
        return [
            a.membership_id
            for a in team.store.list(Assignment, team.project["id"])
            if a.asset_id == asset["id"] and a.task == task
        ]

    mine, theirs, later = (image(team.owner, team.prefix, f"queue-{n}.png") for n in range(3))
    submit(team.annotator, mine)
    submit(team.manager, theirs)
    own_review = (mine["id"], "review", members["annotator"])

    # Off by default: a manager hands anyone any review, exactly as before.
    first = assign(team.manager, team.prefix, members["annotator"], [mine])
    assert first.status_code == 200 and len(first.json()) == 1
    assert queue(team.annotator) == queue(team.manager) == [own_review]

    # Once the project requires a different reviewer, that assignment is no longer offered
    # to its submitter or counted as theirs, and it comes back if the rule is turned off.
    require_other_reviewer(team.owner, team.prefix)
    assert queue(team.annotator) == queue(team.manager) == []
    require_other_reviewer(team.owner, team.prefix, False)
    assert queue(team.annotator) == [own_review]
    require_other_reviewer(team.owner, team.prefix)

    # A selection is assigned without the member's own submission, and a selection of
    # nothing else is refused with the reason.
    several = assign(team.manager, team.prefix, members["annotator"], [mine, theirs, later])
    assert several.status_code == 200
    assert sorted(a["asset_id"] for a in several.json()) == sorted([theirs["id"], later["id"]])
    assert queue(team.annotator) == sorted(
        (asset["id"], "review", members["annotator"]) for asset in (theirs, later)
    )
    for member, asset in (("annotator", mine), ("manager", theirs)):
        alone = assign(team.manager, team.prefix, members[member], [asset])
        assert alone.status_code == 422, alone.text
        assert alone.json()["code"] == "different_reviewer_required"
        assert f"{member} submitted every selected case" in alone.json()["detail"]
        assert SETTING in alone.json()["detail"]
    assert stored(theirs) == [members["annotator"]]
    # Annotation work is not a review and is assigned as before.
    assert assign(team.manager, team.prefix, members["annotator"], [mine], "annotate").is_success

    # Submitting a case you were asked to review takes it out of your queue.
    assert (later["id"], "review", members["annotator"]) in queue(team.annotator)
    submit(team.annotator, later)
    reviews = [item for item in queue(team.manager) if item[1] == "review"]
    assert reviews == [(theirs["id"], "review", members["annotator"])]
    assert reviews == [item for item in queue(team.annotator) if item[1] == "review"]
    # It is not listed, so it cannot be named; assigning the case again replaces it.
    unlisted = team.store.list(Assignment, team.project["id"])
    unlisted = {a.asset_id: a.id for a in unlisted if a.task == "review"}
    stale = assign(team.manager, team.prefix, members["reviewer"], [later], previous=unlisted)
    assert stale.status_code == 409
    again = assign(team.manager, team.prefix, members["reviewer"], [mine, later])
    assert again.status_code == 200 and len(again.json()) == 2
    assert stored(mine) == stored(later) == [members["reviewer"]]
    assert [item[0] for item in queue(team.reviewer)] == sorted([mine["id"], later["id"]])

    # A case with someone else's region still has something to review.
    slide = image(team.owner, team.prefix, "queue-regions.png")
    submit(team.annotator, slide, regions=[{"x": 0, "y": 0, "width": 4, "height": 4}])
    assert assign(team.manager, team.prefix, members["annotator"], [slide]).status_code == 422
    submit(team.manager, slide, 1, regions=[{"x": 8, "y": 0, "width": 4, "height": 4}])
    shared = assign(team.manager, team.prefix, members["annotator"], [slide])
    assert shared.status_code == 200 and len(shared.json()) == 1
    assert (slide["id"], "review", members["annotator"]) in queue(team.annotator)

    # An assignment that stopped being listed returns with someone else's newer revision.
    back = image(team.owner, team.prefix, "queue-back.png")
    returned = (back["id"], "review", members["annotator"])
    assert assign(team.manager, team.prefix, members["annotator"], [back]).is_success
    submit(team.annotator, back)
    assert returned not in queue(team.annotator) and returned not in queue(team.manager)
    submit(team.manager, back, 1, value=2)
    assert returned in queue(team.annotator) and returned in queue(team.manager)


def test_managers_and_administrators_are_bound_and_only_managers_change_the_setting(team):
    version = team.owner.get(team.prefix).json()["version"]
    body = {"different_reviewer_required": True, "base_version": version}
    for browser in (team.annotator, team.reviewer):
        assert browser.put(team.prefix + "/review-policy", json=body).status_code == 403
    outsider = account(team.owner, "outsider")
    assert (
        outsider
        and signed_in(team.owner, "outsider", 50009)
        .put(team.prefix + "/review-policy", json=body)
        .status_code
        == 403
    )
    assert team.owner.get(team.prefix).json()["different_reviewer_required"] is False
    assert (
        team.manager.put(
            team.prefix + "/review-policy", json=body | {"base_version": version + 5}
        ).status_code
        == 409
    )
    saved = team.manager.put(team.prefix + "/review-policy", json=body)
    assert saved.status_code == 200 and saved.json()["version"] == version + 1
    assert saved.json()["different_reviewer_required"] is True
    # Other project settings keep it.
    renamed = team.manager.patch(team.prefix, json={"name": "Renamed", "base_version": version + 1})
    assert renamed.json()["different_reviewer_required"] is True

    first, second = (image(team.owner, team.prefix, f"{n}.png") for n in range(2))
    by_owner, by_manager = submit(team.owner, first), submit(team.manager, second)
    assert refused(decide(team.owner, by_owner))
    assert refused(decide(team.manager, by_manager))
    assert decide(team.owner, by_manager).status_code == 201

    # A manager can turn it off again, which restores the single-person flow.
    assert require_other_reviewer(team.manager, team.prefix, False).status_code == 200
    assert decide(team.manager, by_manager, "changes_requested").status_code == 201
    assert decide(team.owner, by_owner).status_code == 201
    assert team.own(team.owner) == []


def test_the_setting_survives_a_restart(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch) as first:
        first.post("/api/auth/setup", json={"username": "owner", "password": PASSWORD})
        project = first.post("/api/projects", json={"name": "Kept", "labels": LABELS}).json()
        prefix = f"/api/projects/{project['id']}"
        saved = submit(first, image(first, prefix, "kept.png"))
        assert require_other_reviewer(first, prefix).status_code == 200
    with workspace(tmp_path, monkeypatch) as second:
        second.post("/api/auth/login", json={"username": "owner", "password": PASSWORD})
        assert second.get(prefix).json()["different_reviewer_required"] is True
        assert refused(decide(second, saved))
        store = second.app.state.services.store
        assert store.list(ReviewDecision) == [] and len(store.list(Annotation)) == 1
        assert require_other_reviewer(second, prefix, False).status_code == 200
        assert decide(second, saved).status_code == 201
