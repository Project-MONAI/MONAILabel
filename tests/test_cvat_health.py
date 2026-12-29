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

"""A mostly full large disk does not stop the video editor; a real shortage is explained."""

import subprocess
import time
from collections import namedtuple
from pathlib import Path

import httpx
import pytest
import test_videos
import yaml

from monailabel.core.errors import DomainError
from monailabel.viewers import cvat_runtime
from monailabel.viewers.cvat import CvatClient
from monailabel.viewers.cvat_runtime import (
    CVAT_DATA,
    RESERVE,
    CvatManager,
    HealthProblem,
    health_problems,
    require_space,
    unhealthy,
)

isolated_cvat = test_videos.isolated_cvat
clip = test_videos.clip
video = test_videos.video
managed_editor = test_videos.managed_editor
cvat = test_videos.cvat
Usage = namedtuple("Usage", "total used free")
GIB = 1024**3
# What CVAT 2.86 answered on a 3.6 TB disk with 330 GB free.
FULL_DISK = {
    "Cache backend: default": "working",
    "Cache backend: media": "working",
    "DatabaseBackend": "working",
    "DatabaseBackend[default]": "working",
    "DiskUsage": "warning: f87830729297 90.9% disk usage exceeds 90%",
    "MemoryUsage": "working",
    "OPAHealthCheck": "working",
}


def disk(monkeypatch, free):
    """Report `free` bytes for a directory, or for every directory when given one number."""
    seen = []

    def usage(directory):
        seen.append(Path(directory))
        value = free[Path(directory)] if isinstance(free, dict) else free
        return Usage(4000 * GIB, 4000 * GIB - value, value)

    monkeypatch.setattr(cvat_runtime, "disk_usage", usage)
    return seen


def logged(caplog):
    """What a refusal left in the server log, the one place that has a server path."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == cvat_runtime.__name__ and record.levelname == "WARNING"
    ]


FULL = (
    "CVAT stopped accepting work because the disk holding its data is 90.9% full "
    "(CVAT's limit is 90%). Free space on the disk that holds CVAT's data (Docker's data "
    "directory), then open the editor again."
)


def test_cvat_reports_a_full_disk_in_plain_words_without_a_server_path():
    problems = health_problems(FULL_DISK)
    assert unhealthy(problems) == FULL
    assert problems[0].lasting
    # The container's host name in CVAT's text is not passed on.
    assert "f87830729297" not in unhealthy(problems)


def test_a_healthy_or_unreadable_answer_reports_nothing():
    assert health_problems({name: "working" for name in FULL_DISK}) == []
    for answer in (None, [], "<html>System status</html>", {"DiskUsage": 5}, {3: "broken"}):
        assert health_problems(answer) == []


def test_each_failing_check_is_named_once_without_cvat_internal_addresses():
    problems = health_problems(
        {
            "DatabaseBackend": "unavailable: Database error",
            "DatabaseBackend[default]": "unavailable: Database error",
            "Cache backend: default": "unavailable: Cache key does not match",
            "MemoryUsage": "warning: f87830729297 85 MB available RAM below 100 MB",
            "OPAHealthCheck": "unknown error: 500 Server Error: Internal Server Error "
            "for url: http://opa:8181/health?bundles",
            "Storage<script>Check": "unexpected result: /home/django/data is read-only",
        }
    )
    assert [p.reason for p in problems] == [
        "its database is not answering",
        "its cache is not answering",
        "the server has only 85 MB of memory available (CVAT needs 100 MB)",
        "its permission service is not answering",
        "its StoragescriptCheck check reports a problem",
    ]
    message = unhealthy(problems)
    assert message.startswith("CVAT stopped accepting work because its database is not answering")
    # The resource limit decides the advice: waiting does not clear it.
    assert message.endswith("Close other programs on the server, then open the editor again.")
    for private in ("opa:8181", "/home/django", "f87830729297", "<"):
        assert private not in message
    assert [p.lasting for p in problems] == [False, False, True, False, False]
    # A text CVAT changes still names the check.
    assert health_problems({"DiskUsage": "warning: no space"})[0].reason == (
        "the disk holding its data is too full"
    )
    assert health_problems({"MemoryUsage": "warning: low"})[0].reason == (
        "the server is short of memory"
    )


def test_the_free_space_rule_is_absolute_and_names_the_directory_only_in_the_log(
    monkeypatch, tmp_path, caplog
):
    workspace, docker = tmp_path / "workspace", tmp_path / "docker"
    places = [("the workspace", workspace), (CVAT_DATA, docker), ("nothing", None)]
    # 3.6 TB that is 99.9% full still has room: only the free bytes count.
    seen = disk(monkeypatch, {workspace: 4 * GIB, docker: RESERVE})
    with caplog.at_level("DEBUG"):
        require_space(places)
    assert seen == [workspace, docker]
    # This runs on every save: space that is there is not worth a line.
    assert not caplog.records
    disk(monkeypatch, {workspace: 4 * GIB, docker: RESERVE - 1})
    with pytest.raises(DomainError) as refused:
        require_space(places)
    assert refused.value.status == 507
    assert str(refused.value) == (
        "The video editor needs 1.0 GiB free on the disk that holds CVAT's data (Docker's "
        "data directory), and that disk has 1.0 GiB free. Free space there, then open the "
        "editor again. Saved drafts are kept."
    )
    assert str(docker) not in str(refused.value) and str(tmp_path) not in str(refused.value)
    assert logged(caplog) == [f"The video editor needs 1.0 GiB free and {docker} has 1.0 GiB free."]
    # A clip CVAT is about to copy counts towards what must remain.
    disk(monkeypatch, {workspace: 3 * GIB + GIB // 2, docker: 40 * GIB})
    require_space(places, incoming=2 * GIB)
    with pytest.raises(
        DomainError, match=r"needs 4\.0 GiB free .* the workspace, and that disk has 3\.5 GiB"
    ) as refused:
        require_space(places, incoming=3 * GIB, retry="save again")
    assert str(workspace) not in str(refused.value) and str(tmp_path) not in str(refused.value)
    assert logged(caplog)[1:] == [
        f"The video editor needs 4.0 GiB free and {workspace} has 3.5 GiB free."
    ]


def test_a_directory_that_cannot_be_measured_does_not_block_the_editor(monkeypatch, tmp_path):
    def usage(directory):
        raise PermissionError(directory)

    monkeypatch.setattr(cvat_runtime, "disk_usage", usage)
    require_space([(CVAT_DATA, tmp_path)])


def test_the_managed_stack_applies_no_percentage_rule():
    compose = yaml.safe_load((cvat_runtime.RESOURCES / "compose.yaml").read_text())
    for name in ("server", "importer", "chunks", "utilities"):
        # CVAT reads this as its limit in percent; zero turns the rule off.
        assert compose["services"][name]["environment"]["CVAT_HEALTH_DISK_USAGE_MAX"] == 0


def test_the_manager_asks_only_a_stack_it_started_and_reads_its_answer(
    monkeypatch, tmp_path, caplog
):
    manager = CvatManager(tmp_path, "0123456789ab")
    calls = []

    def get(url, **options):
        calls.append((url, options["params"]))
        if answer == "down":
            raise httpx.ConnectError("refused")
        if answer == "page":
            return httpx.Response(500, text="<html>System status</html>")
        return httpx.Response(500, json=FULL_DISK)

    monkeypatch.setattr(cvat_runtime.httpx, "get", get)
    answer = "json"
    assert manager.health() == [] and not calls
    manager.url, manager.data_root = "http://127.0.0.1:7", Path("/srv/docker")
    problems = manager.health()
    assert problems == [
        HealthProblem(
            "the disk holding its data is 90.9% full (CVAT's limit is 90%)",
            "Free space on the disk that holds CVAT's data (Docker's data directory)",
            True,
        )
    ]
    # The page is told which disk in words; the directory is for the server log.
    assert "/srv/docker" not in unhealthy(problems)
    assert logged(caplog) == ["CVAT reports a full disk. Docker keeps its data in /srv/docker."]
    assert calls == [("http://127.0.0.1:7/api/server/health/", {"format": "json"})]
    answer = "page"
    assert manager.health() == []
    answer = "down"
    assert unhealthy(manager.health()) == (
        "CVAT stopped accepting work because it is not answering. "
        "Check that Docker is running and wait a minute, then open the editor again."
    )
    # Neither answer is about a disk.
    assert len(logged(caplog)) == 1
    answer, manager.data_root = "json", None
    assert manager.health() == problems
    assert logged(caplog)[1:] == [
        "CVAT reports a full disk. Docker keeps its data in a directory that is not on "
        "this machine."
    ]


def test_docker_data_directory_is_used_only_when_it_is_a_local_directory(monkeypatch, tmp_path):
    answers = iter([str(tmp_path), str(tmp_path / "missing"), "relative", ""])

    def run(args, **_):
        assert args == ["docker", "info", "--format", "{{.DockerRootDir}}"]
        return type("Result", (), {"stdout": next(answers) + "\n"})()

    monkeypatch.setattr(CvatManager, "_run", staticmethod(run))
    assert CvatManager._data_root() == tmp_path
    assert [CvatManager._data_root() for _ in range(3)] == [None, None, None]

    def stopped(args, **_):
        raise DomainError("CVAT setup failed.")

    monkeypatch.setattr(CvatManager, "_run", staticmethod(stopped))
    assert CvatManager._data_root() is None


def unhealthy_stack(monkeypatch, service, problems):
    """Make the fake managed stack answer its health check with `problems`."""
    answers = problems if callable(problems) else lambda: problems
    monkeypatch.setattr(service.video_editors.manager, "health", answers)


def test_waiting_helps_a_starting_service_but_not_a_resource_limit(
    http, managed_editor, monkeypatch
):
    editors = http.app.state.services.video_editors
    starting = HealthProblem("its permission service is not answering", cvat_runtime.RESTART)
    full = health_problems(FULL_DISK)[0]
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    answers = [[starting], [starting], []]
    unhealthy_stack(monkeypatch, http.app.state.services, lambda: answers.pop(0))
    editors.require_healthy(wait=60)
    assert clock[0] == 2 and not answers
    # Without a wait the first answer is reported.
    unhealthy_stack(monkeypatch, http.app.state.services, [starting])
    with pytest.raises(DomainError, match="permission service is not answering") as refused:
        editors.require_healthy()
    assert refused.value.status == 503
    # A full disk is reported at once, and a service that never starts when the wait ends.
    clock[0] = 0.0
    unhealthy_stack(monkeypatch, http.app.state.services, [starting, full])
    with pytest.raises(DomainError, match="Free space on the disk that holds CVAT's data"):
        editors.require_healthy(wait=60)
    assert clock[0] == 0
    unhealthy_stack(monkeypatch, http.app.state.services, [starting])
    with pytest.raises(DomainError, match="wait a minute, then open the editor again"):
        editors.require_healthy(wait=60)
    assert clock[0] == 60


def test_health_is_never_asked_of_a_stack_that_is_not_running(http, video, monkeypatch):
    editors = http.app.state.services.video_editors

    def forbidden():
        raise AssertionError("The health check must not reach or start CVAT.")

    monkeypatch.setattr(editors.manager, "health", forbidden)
    assert editors.managed and editors.client is None
    editors.require_healthy(wait=60)
    # An external CVAT keeps its own page and rules.
    editors.managed, editors.client = False, CvatClient("http://cvat.test", "test-token")
    editors.require_healthy()


def member(http, client, project_id, username, roles):
    user = client.post("/api/auth/users", {"username": username, "password": "test-password-1234"})
    if roles is not None:
        client.request(
            "PUT", f"/api/projects/{project_id}/members", {"user_id": user["id"], "roles": roles}
        )
    return username


def sign_in(http, username):
    http.post("/api/auth/logout")
    response = http.post(
        "/api/auth/login", json={"username": username, "password": "test-password-1234"}
    )
    assert response.status_code == 200, response.text


def test_the_editor_page_tells_project_members_the_reason_and_nobody_else(
    http, client, video, managed_editor, monkeypatch
):
    editor, calls = managed_editor
    service = http.app.state.services
    path = f"/api/cvat/editors/{editor.id}/health"
    assert http.get(path).json() == {"problem": None}
    unhealthy_stack(monkeypatch, service, health_problems(FULL_DISK))
    assert http.get(path).json() == {"problem": FULL}
    pid = video["project_id"]
    member(http, client, pid, "annotator", ["annotator"])
    member(http, client, pid, "reviewer", ["reviewer"])
    member(http, client, pid, "outsider", None)
    sign_in(http, "annotator")
    assert http.get(path).json() == {"problem": FULL}
    # A reviewer cannot work in an annotation task, and reads the same sentence on the
    # Activity page: it names no server path.
    sign_in(http, "reviewer")
    assert http.get(path).json() == {"problem": FULL}
    sign_in(http, "outsider")
    response = http.get(path)
    assert response.status_code == 403 and "disk" not in response.text
    http.post("/api/auth/logout")
    response = http.get(path)
    assert response.status_code == 401 and "disk" not in response.text
    # None of this asked the CVAT service anything through the proxy client.
    assert not calls


def test_the_editor_page_reports_a_space_shortage_the_same_way(
    http, video, managed_editor, monkeypatch, tmp_path, caplog
):
    editor, _ = managed_editor
    service = http.app.state.services
    service.video_editors.manager.data_root = tmp_path / "docker"
    disk(monkeypatch, {tmp_path: 50 * GIB, tmp_path / "docker": GIB // 2})
    problem = http.get(f"/api/cvat/editors/{editor.id}/health").json()["problem"]
    assert problem == (
        "The video editor needs 1.0 GiB free on the disk that holds CVAT's data (Docker's "
        "data directory), and that disk has 0.5 GiB free. Free space there, then open the "
        "editor again. Saved drafts are kept."
    )
    assert str(tmp_path) not in problem
    assert logged(caplog) == [
        f"The video editor needs 1.0 GiB free and {tmp_path / 'docker'} has 0.5 GiB free."
    ]


def test_opening_saving_and_submitting_are_refused_without_free_space(
    http, video, managed_editor, monkeypatch, tmp_path, caplog
):
    editor, calls = managed_editor
    disk(monkeypatch, RESERVE - 1)
    opened = http.post(f"/api/videos/{video['id']}/editor", json={"base_revision": 0})
    assert opened.status_code == 507
    assert "the workspace, and that disk has 1.0 GiB free" in opened.json()["detail"]
    assert http.get(f"/api/projects/{video['project_id']}/jobs").json() == []
    saved = http.patch("/cvat-api/jobs/21/annotations?action=update", json={"tracks": []})
    assert saved.status_code == 507
    assert saved.json()["detail"].endswith(
        "Free space there, then save again. Saved drafts are kept."
    )
    submitted = http.post(f"/api/videos/{video['id']}/cvat-submit", json={"editor_id": editor.id})
    assert submitted.status_code == 507 and "then submit again" in submitted.json()["detail"]
    # No answer names the directory; each refusal left it in the server log.
    assert not [answer for answer in (opened, saved, submitted) if str(tmp_path) in answer.text]
    assert len(logged(caplog)) == 3 and all(
        f"and {tmp_path} has" in line for line in logged(caplog)
    )
    # Reading the draft needs no space, and nothing was written to CVAT.
    assert http.get("/cvat-api/jobs/21/annotations").status_code == 200
    assert [request.method for request in calls] == ["GET"]
    # Free bytes decide, however full the disk is.
    disk(monkeypatch, RESERVE + 64)
    assert http.patch("/cvat-api/jobs/21/annotations?action=update", json={"tracks": []}).is_success
    assert len(logged(caplog)) == 3


def finished(http, job):
    for _ in range(200):
        result = http.get(f"/api/jobs/{job['id']}").json()
        if result["status"] not in {"running", "queued"}:
            return result
        time.sleep(0.02)
    pytest.fail("The editor job did not finish.")


def test_a_new_task_counts_the_clip_cvat_copies(http, video, cvat, monkeypatch):
    tasks, _ = cvat
    service = http.app.state.services
    service.video_editors.managed = True
    size = service.artifacts.path(video["source_key"]).stat().st_size
    # Enough to open the editor, one byte short once CVAT has copied the clip.
    disk(monkeypatch, RESERVE + size - 1)
    job = http.post(f"/api/videos/{video['id']}/editor", json={"base_revision": 0}).json()
    result = finished(http, job)
    assert result["status"] == "failed"
    # The Activity page shows this to every project member.
    assert result["error"] == (
        "The video editor needs 1.0 GiB free on the disk that holds the workspace, and that "
        "disk has 1.0 GiB free. Free space there, then open the editor again. Saved drafts "
        "are kept."
    )
    assert not tasks
    disk(monkeypatch, RESERVE + size)
    job = http.post(f"/api/videos/{video['id']}/editor", json={"base_revision": 0}).json()
    assert finished(http, job)["status"] == "succeeded" and list(tasks) == [1]


def test_opening_the_editor_reports_why_cvat_is_unhealthy(http, video, managed_editor, monkeypatch):
    unhealthy_stack(monkeypatch, http.app.state.services, health_problems(FULL_DISK))
    job = http.post(f"/api/videos/{video['id']}/editor", json={"base_revision": 0}).json()
    result = finished(http, job)
    assert result["status"] == "failed"
    assert result["error"] == FULL
    assert not managed_editor[1]


def tracking_request(editor):
    return {
        "editor_id": editor.id,
        "base_revision": 0,
        "client_id": 1,
        "label_id": 1,
        "seed": {"frame": 0, "box": [1, 2, 20, 30]},
        "frame_count": 2,
        "draft_signature": "a" * 64,
    }


def test_tracking_is_not_started_for_an_editor_that_cannot_take_the_result(
    http, client, video, managed_editor, monkeypatch
):
    editor, _ = managed_editor
    service = http.app.state.services
    unhealthy_stack(monkeypatch, service, health_problems(FULL_DISK))
    started = []
    for name in ("start", "find", "interactive"):
        monkeypatch.setattr(service.video_tracking, name, lambda *a, n=name: started.append(n))
    prefix = f"/api/videos/{video['id']}"
    refused = http.post(prefix + "/track", json=tracking_request(editor))
    assert refused.status_code == 503
    assert "the disk holding its data is 90.9% full" in refused.json()["detail"]
    # The reason is for accounts that may track; anyone else is refused before the check.
    member(http, client, video["project_id"], "reviewer", ["reviewer"])
    sign_in(http, "reviewer")
    denied = http.post(prefix + "/track", json=tracking_request(editor))
    assert denied.status_code == 403 and "disk" not in denied.text
    assert not started


def test_the_assistant_reports_the_reason_instead_of_starting_tracking(
    http, video, managed_editor, monkeypatch
):
    from monailabel.core.chat import ChatMessage, ToolCall

    editor, _ = managed_editor
    service = http.app.state.services
    unhealthy_stack(monkeypatch, service, health_problems(FULL_DISK))
    monkeypatch.setattr(
        service.video_tracking, "start", lambda *a: pytest.fail("Tracking must not start.")
    )
    service.assistants.provider.queue.append(
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(id="track", name="track_selected_video_tool", arguments={"frame_count": 2})
            ],
        )
    )
    reply = http.post(
        f"/api/projects/{video['project_id']}/assistant",
        json={
            "message": "Track this tool for 2 frames",
            "context": {
                "base_revision": 0,
                "video": {
                    "video_id": video["id"],
                    "editor_id": editor.id,
                    "frame": 0,
                    "client_id": 1,
                    "label_id": 1,
                    "box": [1, 2, 20, 30],
                    "draft_signature": "a" * 64,
                },
            },
        },
    )
    # The panel shows a refused request's detail in its status line.
    assert reply.status_code == 503
    assert reply.json()["detail"].startswith(
        "CVAT stopped accepting work because the disk holding its data is 90.9% full"
    )
    assert http.get(f"/api/projects/{video['project_id']}/jobs").json() == []


def test_a_failed_native_build_names_its_output_only_in_the_log(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path))
    monkeypatch.setattr(
        CvatManager, "_run", lambda command: subprocess.CompletedProcess(command, 0, "")
    )

    def build(command, **_):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(cvat_runtime.subprocess, "run", build)
    with pytest.raises(DomainError) as refused:
        CvatManager._build_native_images(
            {"MONAILABEL_CVAT_SERVER_IMAGE": "native:test"}, lambda _text: None
        )
    # This fails the editor's job, whose error every project member can read.
    assert str(refused.value) == (
        "Native CVAT build failed. The server log names the file with its output."
    )
    assert str(tmp_path) not in str(refused.value)
    assert logged(caplog) == [
        f"Native CVAT build failed. Its output is in {tmp_path / 'cvat-builds' / 'server.log'}."
    ]
