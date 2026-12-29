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

"""Opening the CVAT editor says which step is running, in words that name no server detail."""

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import test_videos

from monailabel.core.errors import DomainError
from monailabel.server.jobs import JobContext
from monailabel.viewers import cvat_runtime
from monailabel.viewers.cvat import CvatClient
from monailabel.viewers.cvat_runtime import (
    VERSION,
    CvatManager,
    HealthProblem,
    image_part,
    layer_progress,
)

isolated_cvat = test_videos.isolated_cvat
clip = test_videos.clip
video = test_videos.video
cvat = test_videos.cvat
managed_editor = test_videos.managed_editor


@pytest.fixture(autouse=True)
def own_cache(monkeypatch):
    """The CVAT of a test is kept under the test's own folder, whatever the shell exports."""
    monkeypatch.delenv("MONAILABEL_CACHE_DIR", raising=False)


# What `docker pull` printed for a small image on a machine that had one of its layers.
PULL = """\
7.2.10-alpine: Pulling from library/redis
0368fd46e3c6: Pulling fs layer
407621d26c3b: Pulling fs layer
4f4fb700ef54: Pulling fs layer
87acabadf81b: Pulling fs layer
4f4fb700ef54: Already exists
407621d26c3b: Download complete
0368fd46e3c6: Download complete
87acabadf81b: Download complete
28dc139e0d91: Download complete
0368fd46e3c6: Pull complete
4f4fb700ef54: Pull complete
407621d26c3b: Pull complete
87acabadf81b: Pull complete
Digest: sha256:395ccd7ee4db0867de0d0410f4712a9e0331cff9fdbd864f71ec0f7982d3ffe6
Status: Downloaded newer image for registry.internal.example:5000/library/redis:7.2.10-alpine
registry.internal.example:5000/library/redis:7.2.10-alpine
""".splitlines(keepends=True)
# Nothing of Docker's own output, of an image's address or of a server path is shown.
PRIVATE = ("registry", "internal.example", "sha256", "library/", "alpine", ":v", "/", "\\")


def test_layers_are_counted_as_they_arrive_and_as_they_are_unpacked():
    seen = [layer_progress(PULL[:count]) for count in range(len(PULL) + 1)]
    assert seen[0] == seen[1] == (0, 0, 0)
    assert seen[5] == (0, 0, 4)
    # A layer Docker already has needs no download and no unpacking.
    assert seen[6] == (1, 1, 4)
    assert seen[9] == (4, 1, 4)
    # The image's configuration is not a layer, and a layer is counted once.
    assert seen[10] == (4, 1, 4)
    assert seen[14] == seen[-1] == (4, 4, 4)
    assert all(a <= b for a, b in zip(seen, seen[1:], strict=False))
    # Lines of another kind, or of a client that prints differently, count nothing.
    assert layer_progress(["Pulling fs layer\n", "abc: Pulling fs layer\n", "\n"]) == (0, 0, 0)
    assert layer_progress(["0368fd46e3c6: Pull complete\n"]) == (0, 0, 0)


@pytest.mark.parametrize(
    ("image", "part"),
    [
        (f"cvat/server:v{VERSION}", "the CVAT server"),
        ("postgres:15-alpine", "CVAT's database"),
        ("docker.io/library/postgres:15-alpine", "CVAT's database"),
        ("redis:7.2.10-alpine", "CVAT's job queue"),
        ("apache/kvrocks:2.12.1", "CVAT's cache"),
        ("openpolicyagent/opa:0.63.0", "CVAT's permission service"),
        ("postgres@sha256:" + "a" * 64, "CVAT's database"),
        # An operator's own build of the server, the one image that can be replaced.
        ("registry.internal.example:5000/team/cvat-server-arm64:2.86.0", "the CVAT server"),
        ("monailabel/cvat-server:2.86.0-arm64", "the CVAT server"),
    ],
)
def test_an_image_is_named_by_what_it_is_never_by_its_address(image, part):
    assert image_part(image) == part
    assert not any(private in part for private in PRIVATE)


class Docker:
    """Stands in for the Docker CLI: which images it has, and what a pull prints."""

    def __init__(self, present=(), output=PULL):
        self.present, self.output = set(present), output
        # Whether the image of the browser interface holds one.
        self.interface = True
        self.calls, self.pulled = [], []

    def run(self, args, *, input=None, environment=None):
        self.calls.append(list(args))
        output = ""
        if args[:3] == ["docker", "compose", "version"]:
            output = "2.40.3\n"
        elif args[:3] == ["docker", "image", "inspect"]:
            if args[3] not in self.present:
                raise DomainError(
                    "CVAT setup failed. Check that Docker is running and can pull images."
                )
        elif "config" in args:
            # The four services of the server share one image.
            output = (
                f"cvat/server:v{VERSION}\npostgres:15-alpine\ncvat/server:v{VERSION}\n"
                "redis:7.2.10-alpine\napache/kvrocks:2.12.1\nopenpolicyagent/opa:0.63.0\n"
            )
        elif args[:2] == ["docker", "cp"] and self.interface:
            (Path(args[-1]) / "index.html").write_text("<html>")
        return subprocess.CompletedProcess(args, 0, output, "")

    def stream(self, args, line, timeout=1800):
        assert args[:2] == ["docker", "pull"]
        self.calls.append(list(args))
        self.pulled.append(args[2])
        for text in self.output:
            line(text)
        self.present.add(args[2])


@pytest.fixture
def docker(monkeypatch):
    fake = Docker()
    monkeypatch.setattr(cvat_runtime.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(cvat_runtime, "image_environment", dict)
    monkeypatch.setattr(CvatManager, "_run", staticmethod(fake.run))
    monkeypatch.setattr(CvatManager, "_stream", staticmethod(fake.stream))
    return fake


def test_only_the_missing_images_are_downloaded_each_under_its_own_step(docker):
    docker.present = {"postgres:15-alpine"}
    messages = []
    CvatManager._download(
        {
            f"cvat/server:v{VERSION}": "the CVAT server",
            "postgres:15-alpine": "CVAT's database",
            "registry.internal.example:5000/library/redis:7.2.10-alpine": "CVAT's job queue",
        },
        messages.append,
    )
    assert docker.pulled == [
        f"cvat/server:v{VERSION}",
        "registry.internal.example:5000/library/redis:7.2.10-alpine",
    ]
    server = "Downloading the CVAT server (image 1 of 2)"
    queue = "Downloading CVAT's job queue (image 2 of 2)"
    layers = [
        ": 1 of 4 layers downloaded.",
        ": 2 of 4 layers downloaded.",
        ": 3 of 4 layers downloaded.",
        ": 4 of 4 layers downloaded, 1 unpacked.",
        ": 4 of 4 layers downloaded, 2 unpacked.",
        ": 4 of 4 layers downloaded, 3 unpacked.",
        ": 4 of 4 layers downloaded, 4 unpacked.",
    ]
    assert messages == [
        server + ".",
        *(server + text for text in layers),
        queue + ".",
        *(queue + text for text in layers),
    ]
    assert not any(private in message for message in messages for private in PRIVATE)
    # With every image here, nothing is fetched and nothing is said.
    docker.pulled.clear()
    CvatManager._download({"postgres:15-alpine": "CVAT's database"}, messages.append)
    assert docker.pulled == [] and len(messages) == 16


def test_a_client_that_prints_no_layers_still_names_the_image(docker):
    docker.output = ["Pulling from library/redis\n", "Status: Image is up to date\n"]
    messages = []
    CvatManager._download({"redis:7.2.10-alpine": "CVAT's job queue"}, messages.append)
    assert messages == ["Downloading CVAT's job queue (image 1 of 1)."]


def script(body):
    return [sys.executable, "-c", body]


def test_a_command_is_read_line_by_line_without_the_server_s_secrets(monkeypatch):
    monkeypatch.setenv("MONAILABEL_TEST_TOKEN", "never-passed-on")
    lines = []
    CvatManager._stream(
        script(
            "import os, sys\n"
            "print('one', flush=True)\n"
            "print('two', file=sys.stderr, flush=True)\n"
            "print(os.environ.get('MONAILABEL_TEST_TOKEN', 'absent'))\n"
        ),
        lines.append,
    )
    assert lines == ["one\n", "two\n", "absent\n"]


def test_a_failed_download_is_refused_in_fixed_words(monkeypatch):
    lines = []
    with pytest.raises(DomainError) as refused:
        CvatManager._stream(
            script(
                "import sys\n"
                "print('Error response from daemon: pull access denied for "
                "registry.internal.example:5000/team/cvat, repository does not exist')\n"
                "sys.exit(1)\n"
            ),
            lines.append,
        )
    # Docker's own words name the registry; the page gets ours.
    assert str(refused.value) == (
        "CVAT setup failed. Check that Docker is running and can pull images."
    )
    assert len(lines) == 1
    # A download that never ends is stopped, and refused the same way.
    started = time.monotonic()
    with pytest.raises(DomainError, match="CVAT setup failed"):
        CvatManager._stream(script("import time\ntime.sleep(60)\n"), lines.append, timeout=0.3)
    assert time.monotonic() - started < 20


def test_a_cancelled_job_stops_the_download_it_waits_for(tmp_path):
    class Cancelled(Exception):
        pass

    mark = tmp_path / "still-running"

    def line(text):
        raise Cancelled(text)

    started = time.monotonic()
    with pytest.raises(Cancelled, match="first"):
        CvatManager._stream(
            script(
                "import pathlib, sys, time\n"
                "print('first', flush=True)\n"
                "time.sleep(3)\n"
                f"pathlib.Path({str(mark)!r}).write_text('late')\n"
            ),
            line,
        )
    # The command was killed at once: it neither ran on nor was waited for.
    assert time.monotonic() - started < 2.5
    time.sleep(3.2 - (time.monotonic() - started))
    assert not mark.exists()


class Answer:
    def __init__(self, status_code=200):
        self.status_code = status_code

    @staticmethod
    def json():
        return {"version": VERSION}


def starting_stack(monkeypatch, answers):
    """CVAT's address, answering as a stack does while it starts. Time passes only in sleep."""
    clock = [0.0]

    class Http:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        @staticmethod
        def get(_path):
            answer = answers.pop(0) if answers else Answer()
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(cvat_runtime.httpx, "Client", Http)
    monkeypatch.setattr(cvat_runtime.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cvat_runtime.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    return clock


def test_a_first_launch_names_every_step_from_the_images_to_the_interface(
    docker, monkeypatch, tmp_path
):
    manager = CvatManager(tmp_path / "cache", "0123456789ab")
    docker.present = {"postgres:15-alpine", "redis:7.2.10-alpine", "apache/kvrocks:2.12.1"}
    starting_stack(
        monkeypatch, [httpx.ConnectError("refused"), Answer(502), httpx.ReadTimeout("slow")]
    )
    messages = []
    url = manager.ensure("monailabel_service", "service-password", messages.append)
    steps = [message for message in messages if "layers" not in message]
    assert steps == [
        "Checking which of CVAT's images Docker already has.",
        "Downloading the CVAT server (image 1 of 2).",
        "Downloading CVAT's permission service (image 2 of 2).",
        "Starting CVAT's services.",
        "Waiting for CVAT to prepare its database and start (0 s).",
        "Waiting for CVAT to prepare its database and start (1 s).",
        "Waiting for CVAT to prepare its database and start (2 s).",
        "Checking MONAI Label's account in CVAT.",
        "Downloading CVAT's browser interface (image 1 of 1).",
        "Unpacking CVAT's browser interface.",
    ]
    assert messages[2] == "Downloading the CVAT server (image 1 of 2): 1 of 4 layers downloaded."
    # The shared image is fetched once, before Compose starts the services that need it.
    assert docker.pulled == [
        f"cvat/server:v{VERSION}",
        "openpolicyagent/opa:0.63.0",
        f"cvat/ui:v{VERSION}",
    ]
    order = [" ".join(call[-6:]) for call in docker.calls]
    assert order.index("docker pull openpolicyagent/opa:0.63.0") < order.index(
        "up -d server importer chunks utilities"
    )
    assert (manager.dist / "index.html").is_file()
    # Neither the service password, the port nor a path of the server is in a step.
    private = ("service-password", url.rsplit(":", 1)[-1], str(tmp_path), "0123456789ab")
    assert not any(secret in message for message in messages for secret in (*private, *PRIVATE))


def test_a_later_launch_downloads_nothing_and_says_what_it_does(docker, monkeypatch, tmp_path):
    manager = CvatManager(tmp_path / "cache", "0123456789ab")
    manager.dist.mkdir(parents=True)
    (manager.dist / "index.html").write_text("<html>")
    docker.present = {
        f"cvat/server:v{VERSION}",
        "postgres:15-alpine",
        "redis:7.2.10-alpine",
        "apache/kvrocks:2.12.1",
        "openpolicyagent/opa:0.63.0",
    }
    starting_stack(monkeypatch, [])
    messages = []
    manager.ensure("monailabel_service", "service-password", messages.append)
    assert messages == [
        "Checking which of CVAT's images Docker already has.",
        "Starting CVAT's services.",
        "Checking MONAI Label's account in CVAT.",
    ]
    # The interface that is already unpacked is not fetched again.
    assert docker.pulled == []
    assert not any(call[:2] == ["docker", "create"] for call in docker.calls)


def test_a_failed_download_ends_the_launch_before_anything_is_started(
    docker, monkeypatch, tmp_path
):
    def refused(args, line, timeout=1800):
        raise DomainError("CVAT setup failed. Check that Docker is running and can pull images.")

    monkeypatch.setattr(CvatManager, "_stream", staticmethod(refused))
    messages = []
    with pytest.raises(DomainError, match="can pull images"):
        CvatManager(tmp_path / "cache", "0123456789ab").ensure("name", "secret", messages.append)
    assert messages[-1] == "Downloading the CVAT server (image 1 of 5)."
    assert not any("up" in call for call in docker.calls)


@pytest.fixture
def progress(monkeypatch):
    """Every step the job that opens an editor reports, with how far its bar is."""
    seen = []
    report = JobContext.progress

    def recorded(self, value, message=None):
        seen.append((value, message))
        report(self, value, message)

    monkeypatch.setattr(JobContext, "progress", recorded)
    return seen


def unhurried(monkeypatch):
    """The editor's own waits take no time; the test's still do."""
    monkeypatch.setattr(
        "monailabel.server.video.editor.time",
        SimpleNamespace(sleep=lambda _seconds: None, monotonic=time.monotonic),
    )


def test_opening_an_editor_reports_each_step_and_the_bar_never_goes_back(
    http, video, cvat, progress, monkeypatch
):
    unhurried(monkeypatch)

    def decoding(self, request_id, pause):
        # What CVAT answers while it decodes: nothing yet, then how far it is.
        for done in (None, 0.4, 1.0):
            pause(done)

    monkeypatch.setattr(CvatClient, "wait", decoding)
    job = http.post(f"/api/videos/{video['id']}/editor", json={"base_revision": 0}).json()
    test_videos.wait(http, job)
    assert progress == [
        (0.3, "Checking that CVAT is ready for work."),
        (0.35, "Creating a CVAT task for this video revision."),
        (0.4, "Copying the clip to CVAT."),
        (0.45, "CVAT is decoding the original video frames."),
        (pytest.approx(0.59), "CVAT is decoding the original video frames: 40%."),
        (pytest.approx(0.8), "CVAT is decoding the original video frames: 100%."),
        (0.85, "Loading this revision's tracks into the CVAT task."),
        (0.95, "Opening the editor."),
    ]
    values = [value for value, _ in progress]
    assert values == sorted(values)


def test_the_first_editor_of_a_server_reports_the_start_of_cvat(
    http, video, cvat, progress, monkeypatch
):
    editors = http.app.state.services.video_editors
    client, editors.client, editors.managed = editors.client, None, True
    assert editors.manager.root.is_relative_to(editors.store.path.parent)

    def ensure(username, password, report):
        report("Checking which of CVAT's images Docker already has.")
        report("Starting CVAT's services.")
        return "http://cvat.test"

    class Login:
        status_code = 200

        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"key": "test-token"}

    class Http:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        @staticmethod
        def post(_url, **_):
            return Login()

    starting = HealthProblem("its permission service is not answering", cvat_runtime.RESTART)
    answers = [[starting], [starting], []]
    monkeypatch.setattr(editors.manager, "ensure", ensure)
    monkeypatch.setattr(editors.manager, "health", lambda: answers.pop(0) if answers else [])
    monkeypatch.setattr(
        "monailabel.server.video.editor.httpx",
        SimpleNamespace(Client=Http, HTTPError=httpx.HTTPError),
    )
    unhurried(monkeypatch)
    monkeypatch.setattr("monailabel.server.video.editor.CvatClient", lambda url, token: client)
    job = http.post(f"/api/videos/{video['id']}/editor", json={"base_revision": 0}).json()
    test_videos.wait(http, job)
    waiting = "Waiting for CVAT to finish starting: its permission service is not answering."
    assert progress[:7] == [
        (0.05, "Checking which of CVAT's images Docker already has."),
        (0.05, "Starting CVAT's services."),
        (0.05, "Signing in to CVAT."),
        (0.3, "Checking that CVAT is ready for work."),
        (0.3, waiting),
        (0.3, waiting),
        (0.35, "Creating a CVAT task for this video revision."),
    ]
    assert progress[-1] == (0.95, "Opening the editor.")


def test_waiting_for_a_starting_stack_says_what_is_waited_for(http, managed_editor, monkeypatch):
    editors = http.app.state.services.video_editors
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    database = HealthProblem("its database is still being prepared", cvat_runtime.RESTART)
    rules = HealthProblem("its permission service is not answering", cvat_runtime.RESTART)
    answers = [[database, rules], [rules], []]
    monkeypatch.setattr(editors.manager, "health", lambda: answers.pop(0))
    told = []
    editors.require_healthy(wait=60, waiting=told.append)
    assert told == [
        "Waiting for CVAT to finish starting: its database is still being prepared and "
        "its permission service is not answering.",
        "Waiting for CVAT to finish starting: its permission service is not answering.",
    ]
    # Without a wait nothing is waited for, so nothing is said.
    answers[:] = [[rules]]
    with pytest.raises(DomainError, match="permission service is not answering"):
        editors.require_healthy(waiting=told.append)
    assert len(told) == 2


def test_cvat_s_own_progress_is_passed_on_only_when_it_is_a_fraction():
    answers = [
        {"status": "queued"},
        {"status": "started", "progress": 0.25},
        {"status": "started", "progress": 1},
        {"status": "started", "progress": "0.5"},
        {"status": "started", "progress": True},
        {"status": "started", "progress": 40},
        {"status": "started", "progress": -0.1},
        {"status": "started", "progress": None},
        {"status": "finished", "progress": 1.0},
    ]
    client = CvatClient("http://cvat.test", "test-token")
    client.http.close()
    client.http = httpx.Client(
        base_url=client.url,
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=answers.pop(0))),
    )
    seen = []
    client.wait("import:task-1", seen.append)
    assert seen == [None, 0.25, 1.0, None, None, None, None, None]
    assert not answers


def test_cvat_s_page_is_given_the_shortcuts_of_the_panel_beside_it(http, managed_editor, tmp_path):
    editor, _calls = managed_editor
    manager = http.app.state.services.video_editors.manager
    assert manager.dist.is_relative_to(tmp_path)
    manager.dist.mkdir(parents=True)
    (manager.dist / "index.html").write_text("<!doctype html><html><head><title>CVAT</title>")
    page = http.get(f"/tasks/{editor.task_id}/jobs/{editor.job_id}")
    assert page.status_code == 200, page.text
    assert page.text.startswith(
        '<!doctype html><html><head><script src="/static/cvat-bridge.js"></script>'
        '<script type="module" src="/static/cvat-frame-keys.js"></script>'
        '<link rel="stylesheet" href="/static/cvat-native.css"><title>CVAT</title>'
    )
    # The module and the table it shares with the panel are served to that page.
    for name in ("cvat-frame-keys.js", "cvat-shortcuts.js", "cvat-startup.js"):
        served = http.get(f"/static/{name}")
        assert served.status_code == 200, name
        assert "javascript" in served.headers["content-type"]
    assert "./cvat-shortcuts.js" in http.get("/static/cvat-frame-keys.js").text
    # A task of another editor gets no page, and so no keys.
    assert http.get(f"/tasks/{editor.task_id + 1}/jobs/{editor.job_id}").status_code == 404
