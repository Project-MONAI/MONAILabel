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

"""Training workers: tokens, leases, what a worker may return, and runs from end to end."""

import ast
import hashlib
import io
import json
import os
import pickle
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from volume_fixture import learning_cycle

from monailabel.core import __version__
from monailabel.core.errors import Cancelled, DomainError
from monailabel.core.models import Job, TrainingMode
from monailabel.core.ports import TrainingProgress, TrainingVolume, Volume, VolumeTrainer
from monailabel.providers import recipes
from monailabel.providers.local import GaussianTrainer
from monailabel.providers.worker import cli, runner
from monailabel.providers.worker.protocol import (
    PROTOCOL,
    Gpu,
    TaskSpec,
    array_blocks,
    read_array,
)
from monailabel.providers.worker.runner import Worker
from monailabel.providers.worker.transport import Connection, Refused, WorkerError
from monailabel.server.workers import admission, nnunet_files
from monailabel.server.workers import service as workers
from monailabel.server.workers.tokens import TrainingWorker

# The test client ignores the timeouts the worker sets on a real connection, and says so.
pytestmark = pytest.mark.filterwarnings(
    "ignore:You should not use the 'timeout' argument with the TestClient"
)
ROOT = Path(__file__).resolve().parents[1]
WORKER_API = "/api/workers"
UNET = dict(
    spatial_dims=2,
    patch_size=16,
    channels=[4, 8, 16, 32],
    epochs=1,
    steps_per_epoch=1,
)
REFUSED = {"code": "worker_token_required", "detail": "A valid worker token is required."}


def until(condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := condition():
            return value
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for the condition.")


def samples(count=3):
    rng = np.random.default_rng(7)
    result = []
    for _ in range(count):
        mask = np.zeros((24, 24), dtype=np.uint8)
        mask[6:18, 6:18] = 1
        image = rng.normal(0.2, 0.01, (24, 24, 1)).astype(np.float32)
        image[mask == 1] += 0.6
        result.append((image, mask))
    return result


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def sha(content):
    return hashlib.sha256(content).hexdigest()


class Run(threading.Thread):
    """A training job's side of one run, through the trainer the server builds for a recipe."""

    def __init__(
        self,
        service,
        recipe="pixel-gaussian",
        config=None,
        data=None,
        parent=None,
        labels=(0, 1),
        mode=None,
    ):
        super().__init__(daemon=True)
        self.service, self.recipe, self.parent = service, recipe, parent
        self.config, self.data = config or {}, samples() if data is None else data
        self.labels = list(labels)
        self.mode = mode or (TrainingMode.CONTINUE if parent else TrainingMode.SCRATCH)
        self.messages, self.values = [], []
        self.cancel = threading.Event()
        self.state = self.error = None

    def progress(self, value):
        if self.cancel.is_set():
            raise Cancelled()
        self.values.append(value)

    def run(self):
        catalog = self.service.models.recipes
        trainer = catalog.trainer(self.recipe, catalog.validate(self.recipe, self.config))
        train = trainer.train_volumes if isinstance(trainer, VolumeTrainer) else trainer.train
        progress = TrainingProgress(self.progress, self.messages.append)
        try:
            self.state = train(self.data, self.labels, self.mode, self.parent, progress)
        except BaseException as error:
            self.error = error

    def finished(self, timeout=60):
        self.join(timeout)
        assert not self.is_alive(), "The run is still waiting."
        return self


@pytest.fixture(autouse=True)
def quiet_machine(monkeypatch):
    """No GPU is asked what it is, and the worker loop does not wait between calls."""
    monkeypatch.setattr(runner, "gpus", lambda: [Gpu(name="Test GPU", memory_mb=1)])
    monkeypatch.setattr(workers, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(workers, "HEARTBEAT_SECONDS", 0.05)


@pytest.fixture
def tiny_sam(monkeypatch):
    """The SAM fine-tuning tests' small network, so no weights are downloaded."""
    import test_sam_finetuning
    import torch

    from monailabel.sam import runtime as sam_runtime

    monkeypatch.setattr(sam_runtime, "base", test_sam_finetuning.tiny_base)
    sam_runtime._network.cache_clear()
    sam_runtime._DERIVED.clear()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield test_sam_finetuning
    torch.set_num_threads(threads)
    sam_runtime._network.cache_clear()
    sam_runtime._DERIVED.clear()


@pytest.fixture
def service(http):
    return http.app.state.services


@pytest.fixture
def register(http):
    def register(name="gpu-box"):
        response = http.post("/api/worker-tokens", json={"name": name})
        assert response.status_code == 201, response.text
        return response.json()

    return register


@pytest.fixture
def peer(http):
    """A client without the administrator's session, as a worker machine is."""
    return TestClient(http.app, client=("203.0.113.9", 40000))


@pytest.fixture
def announce(peer):
    def announce(token, only=("pixel-gaussian",), **changes):
        body = {
            "protocol": PROTOCOL,
            "version": __version__,
            "capabilities": {"recipes": list(only), "platform": "Linux x86_64"},
        } | changes
        return peer.post(f"{WORKER_API}/hello", json=body, headers=bearer(token))

    return announce


@pytest.fixture
def connected(register, announce):
    """A registered worker that has announced itself, driven by hand."""

    def connected(name="gpu-box", only=("pixel-gaussian",)):
        token = register(name)["token"]
        assert announce(token, only).status_code == 200
        return token

    return connected


@pytest.fixture
def started(service):
    """Runs started by a test; none is left waiting when it ends."""
    runs = []

    def start(*arguments, **options):
        run = Run(service, *arguments, **options)
        run.start()
        runs.append(run)
        return run

    yield start
    for run in runs:
        run.cancel.set()
        run.join(30)


@pytest.fixture
def leased(peer, service, started):
    """A queued run and the lease a worker took on it."""

    def leased(token, *arguments, **options):
        run = started(*arguments, **options)
        until(lambda: service.workers.tasks or not run.is_alive())
        response = peer.post(f"{WORKER_API}/lease", headers=bearer(token))
        assert response.status_code == 200, (response.status_code, response.text, run.messages)
        offer = response.json()
        return run, f"{WORKER_API}/tasks/{offer['lease']}", offer["task"]

    return leased


@pytest.fixture
def worker(peer, register, tmp_path):
    """The real worker loop, talking to the test server."""

    def worker(name="gpu-box", only=("pixel-gaussian",)):
        token = register(name)["token"]
        connection = Connection("http://testserver", token, insecure=True, client=peer)
        spool = tmp_path / f"spool-{name}"
        spool.mkdir()
        loop = Worker(connection, only=only, spool=spool, report=lambda line: None)
        loop.token, loop.spool = token, spool
        loop.hello()
        return loop

    return worker


def unet_checkpoint(**changes):
    import torch

    content = {
        "weights": {"layer.weight": torch.zeros(2, 2)},
        "optimizer": {"state": {}, "param_groups": []},
        "steps": 1,
    } | changes
    output = io.BytesIO()
    torch.save(content, output)
    return output.getvalue()


def upload(peer, token, task, name, content, digest=None):
    headers = bearer(token) | {"X-Content-SHA256": digest or sha(content)}
    return peer.put(f"{task}/results/{name}", content=content, headers=headers)


def stored(service):
    return {path.name for path in service.artifacts.root.rglob("*") if path.is_file()}


def staged(service):
    return [path for path in service.workers.staging.rglob("*") if path.is_file()]


# Administration


def test_a_token_is_shown_once_and_only_its_hash_is_kept(http, service, register):
    created = register("gpu-box")
    token = created["token"]
    assert token.startswith("mlw_") and len(token) > 70
    assert created["worker"] == http.get("/api/worker-tokens").json()[0]
    assert created["worker"] | {"id": "", "created_at": ""} == {
        "id": "",
        "name": "gpu-box",
        "created_at": "",
        "created_by": "owner",
        "last_seen_at": None,
        "status": "never connected",
        "version": "",
        "capabilities": None,
        "task": None,
    }
    record = service.store.get(TrainingWorker, created["worker"]["id"])
    secret = token.rsplit("_", 1)[-1] if token.count("_") == 2 else token.split("_", 2)[2]
    assert record.secret_hash == sha(secret.encode())
    for path in service.store.path.parent.glob("monailabel.sqlite3*"):
        assert secret.encode() not in path.read_bytes()
    assert "secret" not in http.get("/api/worker-tokens").text


def test_only_an_administrator_manages_workers(http, peer, register):
    token = register()["token"]
    worker_id = http.get("/api/worker-tokens").json()[0]["id"]
    http.post("/api/auth/users", json={"username": "annotator", "password": "test-password-1234"})
    login = peer.post(
        "/api/auth/login", json={"username": "annotator", "password": "test-password-1234"}
    )
    assert login.status_code == 200
    for method, path, body in (
        ("GET", "/api/worker-tokens", None),
        ("POST", "/api/worker-tokens", {"name": "mine"}),
        ("DELETE", f"/api/worker-tokens/{worker_id}", None),
    ):
        assert peer.request(method, path, json=body).status_code == 403
        anonymous = TestClient(http.app)
        assert anonymous.request(method, path, json=body).status_code == 401
        # A worker cannot register or revoke workers with its own token.
        assert anonymous.request(method, path, json=body, headers=bearer(token)).status_code == 401
    assert [item["name"] for item in http.get("/api/worker-tokens").json()] == ["gpu-box"]


def test_a_request_from_another_site_cannot_manage_workers(http, register):
    worker_id = register()["worker"]["id"]
    elsewhere = {"Origin": "https://elsewhere.example"}
    assert http.post("/api/worker-tokens", json={"name": "b"}, headers=elsewhere).status_code == 403
    assert http.delete(f"/api/worker-tokens/{worker_id}", headers=elsewhere).status_code == 403
    assert [item["name"] for item in http.get("/api/worker-tokens").json()] == ["gpu-box"]


def test_worker_names_are_unique_and_registrations_are_bounded(http, register, monkeypatch):
    register("gpu-box")
    assert http.post("/api/worker-tokens", json={"name": "GPU-Box"}).status_code == 409
    assert http.post("/api/worker-tokens", json={"name": "  "}).status_code == 422
    assert http.post("/api/worker-tokens", json={"name": "x" * 81}).status_code == 422
    monkeypatch.setattr(workers, "MAX_WORKERS", 2)
    register("second")
    refused = http.post("/api/worker-tokens", json={"name": "third"})
    assert refused.status_code == 422 and "At most 2 workers" in refused.json()["detail"]
    # Revoking one makes room again.
    worker_id = http.get("/api/worker-tokens").json()[0]["id"]
    assert http.delete(f"/api/worker-tokens/{worker_id}").json() == {"revoked": True}
    register("third")


# Which token is valid where


def test_a_worker_token_is_valid_on_worker_routes_only(http, peer, register):
    token = register()["token"]
    project = http.post("/api/projects", json={"name": "P", "modality": "CT"})
    for method, path in (
        ("GET", "/api/projects"),
        ("GET", "/api/auth/me"),
        ("GET", "/api/health"),
        ("GET", "/openapi.json"),
        ("GET", "/api/worker-tokens"),
        ("POST", "/api/auth/token"),
        ("GET", f"/api/projects/{project.json().get('id', 'none')}"),
    ):
        response = peer.request(method, path, headers=bearer(token))
        assert response.status_code == 401, (path, response.text)


def test_a_session_or_api_token_is_not_valid_on_worker_routes(http, peer, connected):
    token = connected()
    api_token = http.post("/api/auth/token").json()["token"]
    worker_id = token.split("_")[1]
    lease = f"{WORKER_API}/lease"
    # The administrator's cookie, then their API token, then damaged worker tokens.
    assert http.post(lease).json() == REFUSED
    for headers in (
        {},
        bearer(api_token),
        bearer("mlw_"),
        bearer(f"mlw_{worker_id}_"),
        bearer(f"mlw_{worker_id}_wrong"),
        bearer(f"mlw_{'0' * 32}_{token.split('_', 2)[2]}"),
        bearer(token.removeprefix("mlw_")),
        {"Authorization": f"Basic {token}"},
        [("Authorization", f"Bearer {token}"), ("Authorization", f"Bearer {token}")],
    ):
        for method, path in (
            ("POST", f"{WORKER_API}/hello"),
            ("POST", lease),
            ("GET", f"{WORKER_API}/tasks/x/samples/0/image"),
            ("GET", f"{WORKER_API}/tasks/x/artifacts/{'0' * 64}.bin"),
            ("POST", f"{WORKER_API}/tasks/x/progress"),
            ("PUT", f"{WORKER_API}/tasks/x/results/checkpoint_key"),
            ("POST", f"{WORKER_API}/tasks/x/complete"),
            ("POST", f"{WORKER_API}/tasks/x/fail"),
        ):
            response = peer.request(method, path, headers=headers, content=b"{}")
            assert (response.status_code, response.json()) == (401, REFUSED), (path, headers)
    assert peer.post(lease, headers=bearer(token)).status_code == 204


def test_a_large_body_on_a_worker_route_needs_a_worker_token(http, peer, connected):
    token = connected()
    large = json.dumps({"padding": "x" * 9000}).encode()
    # The session that may send large bodies elsewhere is refused before the body is read.
    assert http.post(f"{WORKER_API}/hello", content=large).status_code == 401
    assert peer.post(f"{WORKER_API}/hello", content=large).status_code == 401
    assert peer.post(f"{WORKER_API}/hello", content=large, headers=bearer(token)).status_code == 422
    # A worker token admits no large body anywhere else.
    assert peer.post("/api/projects", content=large, headers=bearer(token)).status_code == 401


def test_revocation_takes_effect_on_the_next_request(http, peer, connected):
    token = connected()
    worker_id = http.get("/api/worker-tokens").json()[0]["id"]
    assert peer.post(f"{WORKER_API}/lease", headers=bearer(token)).status_code == 204
    assert http.delete(f"/api/worker-tokens/{worker_id}").status_code == 200
    assert peer.post(f"{WORKER_API}/lease", headers=bearer(token)).json() == REFUSED
    assert http.get("/api/worker-tokens").json() == []
    assert http.delete(f"/api/worker-tokens/{worker_id}").status_code == 404


# Announcement


def test_an_announced_worker_is_listed_with_what_it_can_run(http, register, announce):
    token = register()["token"]
    capabilities = {
        "recipes": ["monai-unet", "nnunet-v2"],
        "gpus": [{"name": "RTX <b>6000</b>", "memory_mb": 48000}],
        "platform": "Linux aarch64",
        "versions": {"torch": "2.13.0"},
    }
    reply = announce(token, capabilities=capabilities)
    assert reply.json() == {
        "protocol": PROTOCOL,
        "version": __version__,
        "name": "gpu-box",
        "poll_seconds": 0.05,
        "heartbeat_seconds": 0.05,
    }
    listed = http.get("/api/worker-tokens").json()[0]
    assert listed["status"] == "online" and listed["version"] == __version__
    assert listed["capabilities"] == capabilities and listed["last_seen_at"]


@pytest.mark.parametrize("change", [{"protocol": PROTOCOL + 1}, {"version": "0.9.0"}])
def test_the_server_refuses_a_worker_on_another_version(http, peer, register, announce, change):
    token = register()["token"]
    refused = announce(token, **change)
    assert refused.status_code == 409 and refused.json()["code"] == "worker_incompatible"
    detail = refused.json()["detail"]
    assert str(change.get("version", __version__)) in detail and __version__ in detail
    assert "Install the same MONAI Label version" in detail
    # It was not connected, so it is offered nothing.
    asked = peer.post(f"{WORKER_API}/lease", headers=bearer(token))
    assert asked.status_code == 409 and asked.json()["code"] == "hello_required"
    assert http.get("/api/worker-tokens").json()[0]["status"] != "online"


@pytest.mark.parametrize(
    "reply",
    [
        {"protocol": PROTOCOL + 1, "version": __version__},
        {"protocol": PROTOCOL, "version": "9.9.9"},
        {"protocol": "1", "version": __version__},
        {},
    ],
)
def test_the_worker_refuses_a_server_on_another_version(reply):
    answer = reply | {"name": "w", "poll_seconds": 1, "heartbeat_seconds": 1}
    server = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=answer)))
    loop = Worker(Connection("https://label.example", "t", client=server))
    with pytest.raises(Refused) as refused:
        loop.hello()
    if reply.get("version") == "9.9.9":
        assert "9.9.9" in str(refused.value) and __version__ in str(refused.value)


def test_an_announcement_is_bounded_and_never_echoed(peer, register):
    token = register()["token"]
    hello = {"protocol": PROTOCOL, "version": __version__}
    secret = "do-not-repeat-this"
    for capabilities in (
        {"recipes": ["x"] * 65},
        {"recipes": ["Bad Recipe"]},
        {"recipes": [], "gpus": [{"name": secret, "memory_mb": -1}]},
        {"recipes": [], "platform": secret * 10},
        {"recipes": [], "versions": {secret: "v" * 81}},
        {"recipes": [], secret: 1},
    ):
        response = peer.post(
            f"{WORKER_API}/hello",
            json=hello | {"capabilities": capabilities},
            headers=bearer(token),
        )
        assert response.status_code == 422 and secret not in response.text
    for content in (b"[", b"{" + b" " * 70000 + b"}", b'{"protocol": NaN}'):
        response = peer.post(f"{WORKER_API}/hello", content=content, headers=bearer(token))
        assert response.status_code == (413 if len(content) > 65536 else 422)


# Where a run trains


def test_without_workers_a_run_trains_here_exactly_as_before(service, started):
    run = started().finished()
    expected = GaussianTrainer().train(samples(), [0, 1], TrainingMode.SCRATCH, None, lambda _: 0)
    assert run.state == expected and run.error is None
    assert run.messages == []


def test_a_registered_worker_that_cannot_take_the_run_leaves_it_here(
    service, register, connected, started
):
    register("never-started")
    run = started().finished()
    assert run.state and run.messages == [
        "No connected worker can run this recipe. Training on this server."
    ]
    # One that offers other recipes only is not given this one either.
    connected("unet-only", only=("monai-unet",))
    assert started().finished().messages == run.messages


def test_a_worker_without_a_gpu_is_sent_no_neural_training(service, worker, started, monkeypatch):
    announced = set(runner.capabilities().recipes)
    assert {"pixel-gaussian", "monai-unet", "vista3d", "sam2", "medsam2"} <= announced
    assert {"totalsegmentator-ct", "totalsegmentator-mr"} <= announced
    monkeypatch.setattr(runner, "gpus", lambda: [])
    assert runner.capabilities().recipes == ["pixel-gaussian"] and not runner.capabilities().gpus
    loop = worker(only=("monai-unet", "pixel-gaussian"))
    lines, stop = [], threading.Event()
    loop.report = lines.append
    stop.set()
    loop.serve(stop)
    assert lines == [
        "Connected to http://testserver as 'gpu-box'. Runs: pixel-gaussian.",
        "MONAI Label needs an NVIDIA GPU, and PyTorch cannot access one. "
        "This worker trains only the intensity baseline.",
    ]
    # The server keeps the run: it is never handed to a machine that would refuse it.
    run = started("monai-unet", UNET).finished()
    assert run.error is None and run.state["format"] == "monai-unet-v1"
    assert run.messages[0] == "No connected worker can run this recipe. Training on this server."
    assert not any("Training on worker" in message for message in run.messages)
    assert loop.once() is False
    baseline = started()
    until(lambda: service.workers.tasks)
    assert loop.once() is True
    assert "Training on worker 'gpu-box'." in baseline.finished().messages


def test_a_run_trains_on_a_worker_and_returns_the_same_model(service, worker, started):
    loop = worker()
    run = started()
    until(lambda: service.workers.tasks)
    assert loop.once() is True
    run.finished()
    expected = GaussianTrainer().train(samples(), [0, 1], TrainingMode.SCRATCH, None, lambda _: 0)
    assert run.error is None and run.state == expected
    assert run.messages[:3] == [
        "Queued for a training worker.",
        "Training on worker 'gpu-box' (Test GPU).",
        "Receiving 3 training samples.",
    ]
    assert not service.workers.tasks and not service.workers.leases
    assert loop.once() is False
    assert list(loop.spool.iterdir()) == []
    # A run on one sample says one sample, on the server and in the worker's own lines.
    lines = []
    loop.report = lines.append
    one = started(data=samples(1))
    until(lambda: service.workers.tasks)
    assert loop.once() is True
    assert one.finished().messages[2] == "Receiving 1 training sample."
    assert lines[0] == "Training pixel-gaussian on 1 sample."


def test_a_worker_holds_one_lease_at_a_time(service, peer, connected, leased, started):
    token = connected()
    first, task, _ = leased(token)
    second = started()
    until(lambda: len(service.workers.tasks) == 2)
    assert peer.post(f"{WORKER_API}/lease", headers=bearer(token)).status_code == 204
    assert second.is_alive() and not second.state
    # It is offered the next run once the first is returned.
    state = GaussianTrainer().train(samples(), [0, 1], TrainingMode.SCRATCH, None, lambda _: 0)
    done = peer.post(f"{task}/complete", json={"state": state}, headers=bearer(token))
    assert done.json() == {"accepted": True} and first.finished().state == state
    assert peer.post(f"{WORKER_API}/lease", headers=bearer(token)).status_code == 200


def test_a_queued_run_trains_here_when_its_worker_goes_offline(
    service, connected, started, monkeypatch
):
    connected()
    monkeypatch.setattr(workers, "ONLINE_SECONDS", 0.3)
    run = started().finished()
    assert run.state and run.messages == [
        "Queued for a training worker.",
        "No worker is connected for this run. Training on this server.",
    ]


# Leases


def test_another_worker_cannot_use_a_lease(service, peer, connected, leased):
    holder, other = connected("holder"), connected("other")
    run, task, _ = leased(holder)
    unknown = f"{WORKER_API}/tasks/{'A' * 43}"
    content = unet_checkpoint()
    for token, prefix in ((other, task), (holder, unknown)):
        answers = [
            peer.get(f"{prefix}/samples/0/image", headers=bearer(token)),
            peer.get(f"{prefix}/samples/0/mask", headers=bearer(token)),
            peer.get(f"{prefix}/artifacts/{'0' * 64}.bin", headers=bearer(token)),
            peer.post(f"{prefix}/progress", json={"progress": 0.5}, headers=bearer(token)),
            upload(peer, token, prefix, "checkpoint_key", content),
            peer.post(f"{prefix}/complete", json={"state": {}}, headers=bearer(token)),
            peer.post(f"{prefix}/fail", json={"error": "x"}, headers=bearer(token)),
        ]
        # A lease held by someone else is answered exactly like one that never existed.
        assert {(a.status_code, a.json()["code"]) for a in answers} == {(404, "lease_unknown")}
    assert run.is_alive() and run.values[-1] == 0
    assert peer.get(f"{task}/samples/0/image", headers=bearer(holder)).status_code == 200
    assert staged(service) == []


def test_an_expired_lease_returns_the_run_to_the_queue(
    service, peer, connected, leased, monkeypatch
):
    token = connected()
    monkeypatch.setattr(workers, "LEASE_SECONDS", 0.3)
    run, task, _ = leased(token)
    until(lambda: any("stopped responding" in message for message in run.messages))
    assert run.messages[-1] == (
        "Worker 'gpu-box' stopped responding. Waiting for a worker again (attempt 2 of 3)."
    )
    gone = peer.post(f"{task}/progress", json={"progress": 0.5}, headers=bearer(token))
    assert (gone.status_code, gone.json()["code"]) == (410, "lease_ended")
    late = peer.post(f"{task}/complete", json={"state": {}}, headers=bearer(token))
    assert late.status_code == 410 and run.is_alive()
    again = peer.post(f"{WORKER_API}/lease", headers=bearer(token))
    assert again.status_code == 200 and again.json()["lease"] not in task


def test_a_heartbeat_keeps_a_lease(service, peer, connected, leased, monkeypatch):
    token = connected()
    monkeypatch.setattr(workers, "LEASE_SECONDS", 0.5)
    run, task, _ = leased(token)
    for step in range(8):
        time.sleep(0.15)
        beat = peer.post(f"{task}/progress", json={"progress": step / 10}, headers=bearer(token))
        assert beat.json() == {"cancelled": False}
    assert run.is_alive() and not any("stopped responding" in m for m in run.messages)
    assert run.values[-1] == pytest.approx(0.7)


def test_a_run_fails_once_its_worker_was_lost_too_often(
    service, peer, connected, started, monkeypatch
):
    token = connected()
    monkeypatch.setattr(workers, "LEASE_SECONDS", 0.2)
    run = started()
    for _ in range(workers.MAX_ATTEMPTS):
        until(lambda: any(task.status == "queued" for task in service.workers.tasks))
        assert peer.post(f"{WORKER_API}/lease", headers=bearer(token)).status_code == 200
    run.finished()
    assert isinstance(run.error, DomainError) and run.state is None
    assert str(run.error) == (
        "Training stopped after its worker was lost 3 times. Last: Worker 'gpu-box' stopped "
        "responding. Check the training workers, then start the run again."
    )
    assert not service.workers.tasks and not service.workers.leases


def test_revoking_a_worker_takes_its_run_back(http, service, peer, connected, leased):
    token = connected()
    run, task, _ = leased(token)
    worker_id = http.get("/api/worker-tokens").json()[0]["id"]
    assert http.get("/api/worker-tokens").json()[0]["task"]["recipe"] == "pixel-gaussian"
    http.delete(f"/api/worker-tokens/{worker_id}")
    # The run does not wait for a worker that is gone.
    run.finished()
    assert run.state and run.messages[-2:] == [
        "Worker 'gpu-box' was revoked. Waiting for a worker again (attempt 2 of 3).",
        "No worker is connected for this run. Training on this server.",
    ]
    assert peer.post(f"{task}/progress", json={"progress": 1}, headers=bearer(token)).json() == (
        REFUSED
    )


def test_cancelling_the_job_reaches_the_worker_at_its_next_heartbeat(
    service, peer, connected, leased
):
    token = connected()
    run, task, _ = leased(token)
    run.cancel.set()
    # The job ends at once; the server does not wait for the worker.
    run.finished(5)
    assert isinstance(run.error, Cancelled)
    beat = peer.post(f"{task}/progress", json={"progress": 0.5}, headers=bearer(token))
    assert beat.json() == {"cancelled": True}
    for response in (
        peer.get(f"{task}/samples/0/image", headers=bearer(token)),
        peer.post(f"{task}/complete", json={"state": {}}, headers=bearer(token)),
    ):
        assert (response.status_code, response.json()["code"]) == (410, "lease_ended")
        assert response.json()["detail"] == "The job was cancelled."
    assert not service.workers.tasks and not service.workers.leases


def test_a_worker_failure_fails_the_run_with_its_reason(service, peer, connected, leased):
    token = connected()
    run, task, _ = leased(token)
    for body in ({"error": ""}, {"error": "x" * 4001}, {"error": "x", "more": 1}):
        assert peer.post(f"{task}/fail", json=body, headers=bearer(token)).status_code == 422
    failed = peer.post(f"{task}/fail", json={"error": "Out of memory."}, headers=bearer(token))
    assert failed.json() == {"accepted": True}
    run.finished()
    assert str(run.error) == "Worker 'gpu-box' could not finish the run: Out of memory."


# What a lease may read


def test_samples_go_to_the_lease_holder_as_plain_arrays(service, peer, connected, leased):
    token = connected()
    data = samples(2)
    data[1] = (np.asfortranarray(data[1][0]), data[1][1].astype(np.int16) - 1)
    run, task, spec = leased(token, data=data)
    assert spec["samples"] == 2 and spec["volumes"] is False and spec["artifacts"] == []
    for index, (image, mask) in enumerate(data):
        for part, expected in (("image", image), ("mask", mask)):
            response = peer.get(f"{task}/samples/{index}/{part}", headers=bearer(token))
            received = np.load(io.BytesIO(response.content), allow_pickle=False)
            assert received.dtype == expected.dtype and np.array_equal(received, expected)
    for path in ("samples/2/image", "samples/-1/image"):
        assert peer.get(f"{task}/{path}", headers=bearer(token)).status_code == 404
    assert peer.get(f"{task}/samples/{10**30}/image", headers=bearer(token)).status_code == 404
    assert peer.get(f"{task}/samples/0/other", headers=bearer(token)).status_code == 422


def test_volumes_carry_their_geometry(service, peer, connected, leased):
    token = connected(only=("monai-unet",))
    affine = [[0, -1.5, 0, 4], [1.25, 0, 0, -3], [0, 0, 2.5, 12], [0, 0, 0, 1]]
    image = np.zeros((6, 7, 8, 1), dtype=np.float32)
    mask = np.zeros((6, 7, 8), dtype=np.uint8)
    volume = TrainingVolume(Volume(image, affine), mask)
    run, task, spec = leased(token, "monai-unet", UNET | {"spatial_dims": 3}, data=[volume])
    assert spec["volumes"] is True and spec["results"] == ["checkpoint_key"]
    geometry = peer.get(f"{task}/samples/0/affine", headers=bearer(token))
    assert geometry.json() == {"affine": affine}
    received = peer.get(f"{task}/samples/0/image", headers=bearer(token)).content
    assert np.load(io.BytesIO(received), allow_pickle=False).shape == (6, 7, 8, 1)


def test_arrays_cross_the_wire_without_pickle(tmp_path):
    for array in (
        np.arange(24, dtype=np.int16).reshape(2, 3, 4)[:, ::-1],
        np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3)),
    ):
        path = tmp_path / "array.npy"
        path.write_bytes(b"".join(array_blocks(array, size=5)))
        assert np.array_equal(read_array(path), array)
    with pytest.raises(DomainError):
        list(array_blocks(np.array([{"a": 1}], dtype=object)))
    pickled = tmp_path / "pickled.npy"
    np.save(pickled, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(DomainError, match="plain numeric"):
        read_array(pickled)


def test_parent_files_are_limited_to_the_run(service, peer, connected, leased):
    token = connected()
    parent_key = service.artifacts.put(b"parent checkpoint")
    other_key = service.artifacts.put(b"another project's file")
    parent = GaussianTrainer().train(samples(), [0, 1], TrainingMode.SCRATCH, None, lambda _: 0)
    run, task, spec = leased(token, parent=parent | {"nested": {"checkpoint_key": parent_key}})
    assert spec["artifacts"] == [parent_key]
    allowed = peer.get(f"{task}/artifacts/{parent_key}", headers=bearer(token))
    assert allowed.status_code == 200 and allowed.content == b"parent checkpoint"
    for key in (other_key, "..%2F..%2Fmonailabel.sqlite3", "x.bin", f"{'0' * 64}.bin"):
        response = peer.get(f"{task}/artifacts/{key}", headers=bearer(token))
        assert response.status_code == 404 and b"another" not in response.content


def test_progress_and_messages_reach_the_job_within_bounds(
    service, peer, connected, leased, monkeypatch
):
    token = connected()
    monkeypatch.setattr(workers, "MESSAGE_LINES", 4)
    run, task, _ = leased(token)
    beat = {"progress": 0.25, "messages": ["Epoch 1/2 <b>", "Epoch 2/2"]}
    assert peer.post(f"{task}/progress", json=beat, headers=bearer(token)).status_code == 200
    until(lambda: 0.25 in run.values)
    assert run.messages[-2:] == beat["messages"]
    # A message cannot start a line of its own in the job log.
    forged = {"progress": 0.25, "messages": ["one\nERROR two\x1b[31m\tthree"]}
    assert peer.post(f"{task}/progress", json=forged, headers=bearer(token)).status_code == 200
    until(lambda: run.messages[-1].startswith("one"))
    assert run.messages[-1] == "one ERROR two [31m three"
    for invalid in (
        {"progress": 2},
        {"progress": -0.1},
        {"progress": "0.5x"},
        {"progress": 0.5, "messages": ["x"] * 51},
        {"progress": 0.5, "messages": ["x" * 1001]},
        {"progress": 0.5, "messages": [1]},
        {"progress": 0.5, "extra": True},
    ):
        response = peer.post(f"{task}/progress", json=invalid, headers=bearer(token))
        assert response.status_code == 422, invalid
    for content in (b'{"progress": NaN}', b'{"progress": Infinity}', b"x"):
        raw = peer.post(f"{task}/progress", content=content, headers=bearer(token))
        assert raw.status_code == 422
    huge = json.dumps({"progress": 0.5, "messages": ["x" * 1000] * 50, "pad": "x" * 20000})
    assert peer.post(f"{task}/progress", content=huge, headers=bearer(token)).status_code == 413
    more = {"progress": 0.5, "messages": ["three", "four", "five"]}
    peer.post(f"{task}/progress", json=more, headers=bearer(token))
    until(lambda: 0.5 in run.values)
    assert run.messages[-2:] == ["three", "Further messages from the worker are not recorded."]


# What a worker may return


def unet_run(leased, token):
    run, task, spec = leased(token, "monai-unet", UNET)
    assert spec["results"] == ["checkpoint_key"]
    return run, task, spec


def test_only_a_declared_result_file_is_received(service, peer, connected, leased):
    token = connected(only=("monai-unet",))
    run, task, _ = unet_run(leased, token)
    content = unet_checkpoint()
    for name in ("plans_key", "other", "checkpoint_key.bin", "%2e%2e", "a" * 300):
        refused = upload(peer, token, task, name, content)
        assert refused.status_code == 422, name
        assert refused.json()["detail"] == "This run does not return such a file."
    # A name with a path in it reaches no route that receives a file.
    for name in ("..", "..%2F..%2Fartifacts%2Fx", "checkpoint_key/extra", "/etc/passwd"):
        assert upload(peer, token, task, name, content).status_code in {404, 405}, name
    assert staged(service) == [] and run.is_alive()


def test_an_oversized_result_is_refused_declared_or_streamed(
    service, peer, connected, leased, monkeypatch
):
    token = connected(only=("monai-unet",))
    run, task, _ = unet_run(leased, token)
    monkeypatch.setattr(admission, "CHECKPOINT_BYTES", 1024)
    content = b"x" * 2048
    assert upload(peer, token, task, "checkpoint_key", content).status_code == 413
    # Without a stated length the limit is applied to what actually arrives.
    headers = bearer(token) | {"X-Content-SHA256": sha(content)}
    blocks = iter([content[:1000], content[1000:]])
    streamed = peer.put(f"{task}/results/checkpoint_key", content=blocks, headers=headers)
    assert streamed.status_code == 413 and "content-length" not in streamed.request.headers
    lying = headers | {"Content-Length": "abc"}
    assert peer.put(f"{task}/results/checkpoint_key", content=b"x", headers=lying).is_error
    assert staged(service) == [] and stored(service) == set()


def test_a_result_must_match_its_stated_hash(service, peer, connected, leased):
    token = connected(only=("monai-unet",))
    run, task, _ = unet_run(leased, token)
    content = unet_checkpoint()
    wrong = upload(peer, token, task, "checkpoint_key", content, digest=sha(b"other"))
    assert wrong.status_code == 422
    assert wrong.json()["detail"] == "The received file does not match its stated SHA-256."
    for digest in ("", "abc", sha(content).upper(), sha(content) + "0"):
        headers = bearer(token) | ({"X-Content-SHA256": digest} if digest else {})
        missing = peer.put(f"{task}/results/checkpoint_key", content=content, headers=headers)
        assert missing.status_code == 422 and "X-Content-SHA256" in missing.json()["detail"]
    assert staged(service) == [] and stored(service) == set()
    accepted = upload(peer, token, task, "checkpoint_key", content)
    assert accepted.json() == {"key": f"{sha(content)}.bin"}
    # Checked, but not stored before the run's result is accepted.
    assert len(staged(service)) == 1 and stored(service) == set()


def test_one_upload_at_a_time_is_received_for_each_result_file(
    service, peer, connected, leased, tmp_path
):
    from monailabel.core.errors import Conflict

    token = connected(only=("monai-unet",))
    run, task, _ = unet_run(leased, token)
    holder = service.store.get(TrainingWorker, token.split("_")[1])
    lease = task.rsplit("/", 1)[1]
    kind, path = service.workers.expect(holder, lease, "checkpoint_key")
    assert kind == recipes.WEIGHTS and path.parent.parent == service.workers.staging
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    with pytest.raises(Conflict):
        service.workers.expect(holder, lease, "checkpoint_key")
    assert upload(peer, token, task, "checkpoint_key", unet_checkpoint()).status_code == 409
    service.workers.received(path, lease, "checkpoint_key")
    # A refused upload frees its place, and so does an accepted one.
    for content in (b"not a checkpoint", unet_checkpoint(), unet_checkpoint(steps=2)):
        upload(peer, token, task, "checkpoint_key", content)
    assert len(staged(service)) == 1


def test_a_file_that_changed_after_its_check_is_not_stored(service, peer, connected, leased):
    token = connected(only=("monai-unet",))
    run, task, spec = unet_run(leased, token)
    content = unet_checkpoint()
    key = upload(peer, token, task, "checkpoint_key", content).json()["key"]
    # The stored bytes are the ones that were checked, or the run fails.
    staged(service)[0].write_bytes(pickle.dumps("something else"))
    state = {"format": "monai-unet-v1", "checkpoint_key": key, "config": spec["config"]}
    done = peer.post(f"{task}/complete", json={"state": state}, headers=bearer(token))
    assert done.json() == {"accepted": True}
    run.finished()
    assert str(run.error) == "A returned file changed after it was checked."
    assert run.state is None and stored(service) == set() and staged(service) == []


class Planted:
    """Unpickling this creates a file: the stand-in for code a worker wants the server to run."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


def test_a_checkpoint_that_would_run_code_is_refused_and_never_run(
    service, peer, connected, leased, tmp_path
):
    import torch

    marker = tmp_path / "executed"
    saved = io.BytesIO()
    torch.save(unet_checkpoint_content() | {"optimizer": Planted(marker)}, saved)
    payloads = [saved.getvalue(), pickle.dumps(Planted(marker))]
    # The payload is live: an ordinary load runs it.
    torch.load(io.BytesIO(payloads[0]), weights_only=False)
    assert marker.exists()
    marker.unlink()
    token = connected(only=("monai-unet",))
    run, task, _ = unet_run(leased, token)
    for payload in payloads:
        refused = upload(peer, token, task, "checkpoint_key", payload)
        assert refused.status_code == 422 and refused.json()["code"] == "worker_result_refused"
        assert refused.json()["detail"] == (
            "The checkpoint was refused: the file holds more than tensors and plain values."
        )
    assert not marker.exists()
    assert staged(service) == [] and stored(service) == set()
    state = {"format": "monai-unet-v1", "checkpoint_key": f"{sha(payloads[0])}.bin"}
    done = peer.post(f"{task}/complete", json={"state": state}, headers=bearer(token))
    assert done.status_code == 422 and run.is_alive()


def unet_checkpoint_content():
    import torch

    return {"weights": {"w": torch.zeros(1)}, "optimizer": {"state": {}}, "steps": 1}


@pytest.mark.parametrize(
    "change",
    [{"weights": {}}, {"weights": {"w": [1.0]}}, {"steps": True}, {"optimizer": None}],
)
def test_a_checkpoint_of_another_shape_is_refused(tmp_path, change):
    path = tmp_path / "checkpoint.bin"
    path.write_bytes(unet_checkpoint(**change))
    with pytest.raises(DomainError, match="no weights, optimizer state and step count"):
        admission.check_checkpoint(recipes.WEIGHTS, path)


def test_the_checking_process_is_given_no_secrets_and_is_stopped_when_slow(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.bin"
    path.write_bytes(unet_checkpoint())
    seen = {}
    real = subprocess.Popen

    def started(command, **options):
        seen.update(options["env"], command=command)
        return real(command, **options)

    monkeypatch.setenv("MONAILABEL_SECRET_FOR_TEST", "value")
    monkeypatch.setattr(admission.subprocess, "Popen", started)
    admission.check_checkpoint(recipes.WEIGHTS, path)
    assert "MONAILABEL_SECRET_FOR_TEST" not in seen and seen["CUDA_VISIBLE_DEVICES"] == ""
    assert seen["command"][1:3] == ["-m", "monailabel.server.workers.checkpoint_probe"]
    monkeypatch.setattr(admission, "PROBE_SECONDS", 0.01)
    with pytest.raises(DomainError, match="could not be read safely"):
        admission.check_checkpoint(recipes.WEIGHTS, path)


def test_a_result_must_describe_its_run_and_only_returned_files(service, peer, connected, leased):
    token = connected(only=("monai-unet",))
    run, task, spec = unet_run(leased, token)
    content = unet_checkpoint()
    key = f"{sha(content)}.bin"
    state = {
        "format": "monai-unet-v1",
        "checkpoint_key": key,
        "config": spec["config"],
        "label_ids": [0, 1],
        "steps": 1,
    }

    def complete(value):
        return peer.post(f"{task}/complete", json={"state": value}, headers=bearer(token))

    # Nothing was returned yet, so the state cannot name a file.
    assert "did not return every result file: checkpoint_key" in complete(state).json()["detail"]
    assert upload(peer, token, task, "checkpoint_key", content).status_code == 200
    other = service.artifacts.put(b"another project's file")
    for change in (
        {"checkpoint_key": other},
        {"extra": {"deep": [other]}},
        {"format": "vista3d-v1"},
        {"config": spec["config"] | {"epochs": 99}},
        {"label_ids": [0, 2]},
        {"provider": "vista3d"},
        {"note": "x" * 4001},
    ):
        refused = complete(state | change)
        assert refused.status_code == 422, change
        assert refused.json()["code"] == "worker_result_refused"
    missing = {name: value for name, value in state.items() if name != "config"}
    assert complete(missing).status_code == 422
    assert peer.post(
        f"{task}/complete", content=b'{"state": {"steps": NaN}}', headers=bearer(token)
    ).is_error
    large = json.dumps({"state": state | {"pad": ["x" * 1000] * 1100}})
    assert peer.post(f"{task}/complete", content=large, headers=bearer(token)).status_code == 413
    assert run.is_alive() and stored(service) == {other}
    assert complete(state).json() == {"accepted": True}
    assert run.finished().state == state
    # The file is stored under the hash it was checked at, and the upload area is empty.
    assert service.artifacts.read(key) == content and staged(service) == []
    assert complete(state).status_code == 410


# The real worker loop


def test_a_unet_trains_on_a_worker_and_continues_from_its_checkpoint(service, worker, started):
    from monailabel.core.models import ModelRecord
    from monailabel.monai.runtime import ImageUNetSegmenter

    loop = worker(only=("monai-unet",))
    run = started("monai-unet", UNET)
    until(lambda: service.workers.tasks)
    assert loop.once() is True
    state = run.finished().state
    assert run.error is None and state["format"] == "monai-unet-v1" and state["steps"] == 1
    assert "Training on worker 'gpu-box' (Test GPU)." in run.messages
    assert "Saving checkpoint." in run.messages
    assert "Training on this server" not in " ".join(run.messages)
    content = service.artifacts.read(state["checkpoint_key"])
    assert state["checkpoint_key"] == f"{sha(content)}.bin"
    model = ModelRecord(name="m", provider="monai-unet", label_ids=[0, 1], config=state["config"])
    image = samples(1)[0][0]
    predicted = ImageUNetSegmenter(state, service.artifacts).predict(image, [], "", model)
    assert predicted.mask.shape == image.shape[:2]
    # The parent checkpoint goes to the worker, and only that file.
    again = started("monai-unet", UNET, parent=state)
    until(lambda: service.workers.tasks)
    assert service.workers.tasks[0].spec.artifacts == [state["checkpoint_key"]]
    assert loop.once() is True
    continued = again.finished().state
    assert again.error is None and continued["steps"] == 2
    assert continued["checkpoint_key"] != state["checkpoint_key"]
    assert list(loop.spool.iterdir()) == [] and staged(service) == []


def test_sam_fine_tunes_on_a_worker_from_its_base_and_from_a_version(
    service, worker, started, tiny_sam
):
    import torch

    from monailabel.sam import runtime as sam_runtime

    loop = worker(only=("sam2",))
    options = dict(data=tiny_sam.squares(6), labels=(0, 1, 2), mode=TrainingMode.FINE_TUNE)
    # A read-only base names no file: nothing but the samples goes to the worker.
    run = started("sam2", tiny_sam.FAST, parent={"format": "sam2-base-v1"}, **options)
    until(lambda: service.workers.tasks)
    assert service.workers.tasks[0].spec.artifacts == []
    assert service.workers.tasks[0].spec.results == ["checkpoint_key"]
    assert loop.once() is True
    state = run.finished().state
    assert run.error is None and state["format"] == sam_runtime.DELTA_FORMAT
    assert state["provider"] == "sam2" and state["steps"] == 2
    assert "Training on worker 'gpu-box' (Test GPU)." in run.messages
    assert not any("this server" in message for message in run.messages)
    # The server stored the decoder-only checkpoint it checked, and loads it onto its base.
    content = service.artifacts.read(state["checkpoint_key"])
    assert state["checkpoint_key"] == f"{sha(content)}.bin"
    saved = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    assert saved["steps"] == 2 and all(
        name.startswith(sam_runtime.TRAINED) for name in saved["weights"]
    )
    sam_runtime.load_delta(tiny_sam.tiny_base("sam2"), "sam2", state, service.artifacts)
    # Fine-tuning a version sends its checkpoint, and only that file, to the worker.
    again = started("sam2", tiny_sam.FAST, parent=state, **options)
    until(lambda: service.workers.tasks)
    assert service.workers.tasks[0].spec.artifacts == [state["checkpoint_key"]]
    assert loop.once() is True
    tuned = again.finished().state
    assert again.error is None and tuned["checkpoint_key"] != state["checkpoint_key"]
    assert list(loop.spool.iterdir()) == [] and staged(service) == []


class Slow:
    """A trainer that keeps reporting until it is stopped, and records where its data was."""

    seen: dict = {}

    def train(self, data, labels, mode, parent, progress):
        image, _ = data[0]
        root = Path(image.filename).parents[1]
        Slow.seen = {
            "root": root,
            "mode": stat.S_IMODE(root.stat().st_mode),
            "files": sorted(path.name for path in (root / "samples").iterdir()),
            "writable": image.flags.writeable,
        }
        for step in range(2000):
            progress(step / 2000)
            time.sleep(0.01)
        raise AssertionError("The run was never stopped.")


@pytest.mark.parametrize("ending", ["cancelled", "failed", "revoked"])
def test_the_worker_removes_a_runs_data_however_it_ends(
    http, service, worker, started, monkeypatch, ending
):
    loop = worker()

    class Failing(Slow):
        def train(self, *arguments):
            raise ValueError("The trainer broke.")

    chosen = Failing() if ending == "failed" else Slow()
    monkeypatch.setattr(recipes, "trainer", lambda *arguments: chosen)
    run = started()
    until(lambda: service.workers.tasks)
    thread = threading.Thread(target=loop.once, daemon=True)
    thread.start()
    if ending == "cancelled":
        until(lambda: (run.values or [0])[-1] > 0)
        run.cancel.set()
    elif ending == "revoked":
        until(lambda: (run.values or [0])[-1] > 0)
        http.delete(f"/api/worker-tokens/{http.get('/api/worker-tokens').json()[0]['id']}")
    thread.join(30)
    assert not thread.is_alive()
    run.finished()
    if ending == "failed":
        assert str(run.error) == (
            "Worker 'gpu-box' could not finish the run: ValueError: The trainer broke."
        )
    else:
        # The data sat in a directory only this user can open, as copy-on-write maps.
        assert Slow.seen["mode"] == 0o700 and Slow.seen["writable"]
        assert Slow.seen["files"] == [
            f"{part}-{index}.npy" for part in ("image", "mask") for index in range(3)
        ]
        assert not Slow.seen["root"].exists()
    if ending == "revoked":
        assert run.state and "Training on this server" in run.messages[-1]
        # A worker whose token no longer works stops at its next request.
        with pytest.raises(Refused, match="refused this worker's token"):
            loop.once()
    assert list(loop.spool.iterdir()) == []


def test_training_through_the_api_runs_on_a_connected_worker(http, client, service, worker):
    loop = worker()
    stop = threading.Event()
    serving = threading.Thread(target=loop.serve, args=(stop,), daemon=True)
    serving.start()
    try:
        result = learning_cycle(client)
    finally:
        stop.set()
        serving.join(30)
    evaluation = client.get(f"/api/evaluations/{result['evaluation_id']}")
    assert evaluation["candidate"]["mean_dice"] > 0.98
    jobs = [job for job in service.store.list(Job) if job.kind == "train"]
    assert len(jobs) >= 2 and all(job.status == "succeeded" for job in jobs)
    for job in jobs:
        lines = [e["message"] for e in http.get(f"/api/jobs/{job.id}/logs").json()["entries"]]
        assert "Training on worker 'gpu-box' (Test GPU)." in lines
        assert not any("on this server" in line for line in lines)
    listed = http.get("/api/worker-tokens").json()[0]
    assert listed["status"] == "online" and listed["task"] is None


# Transport


@pytest.mark.parametrize(
    "address",
    ["http://10.1.2.3:8000", "http://label.example", "http://127.0.0.1.example:8000"],
)
def test_plain_http_to_another_machine_is_refused(address):
    with pytest.raises(WorkerError, match="Refusing plain HTTP"):
        Connection(address, "token")
    assert Connection(address, "token", insecure=True).origin == address
    for local in ("http://127.0.0.1:8000", "http://localhost:8000", "http://[::1]:8000"):
        assert Connection(local, "token").origin == local
    assert Connection("https://label.example:8443/", "token").origin == "https://label.example:8443"


@pytest.mark.parametrize(
    "address",
    ["label.example", "ftp://label.example", "https://user:pw@label.example", "https://h/x", ""],
)
def test_a_server_address_is_an_origin_and_nothing_else(address):
    with pytest.raises(WorkerError):
        Connection(address, "token")


def test_a_redirect_is_never_followed_and_the_token_stays_home(tmp_path):
    seen = []

    def server(request):
        seen.append((request.url.host, request.headers.get("authorization")))
        return httpx.Response(307, headers={"Location": "https://elsewhere.example/api/workers"})

    connection = Connection(
        "https://label.example",
        "worker-token",
        client=httpx.Client(transport=httpx.MockTransport(server), follow_redirects=True),
    )
    source = tmp_path / "file.bin"
    source.write_bytes(b"content")
    for call in (
        lambda: connection.call("POST", "/hello", {}),
        lambda: connection.download("/tasks/x/samples/0/image", tmp_path / "target"),
        lambda: connection.upload("/tasks/x/results/checkpoint_key", source),
    ):
        seen.clear()
        with pytest.raises(Refused, match="does not follow redirects"):
            call()
        assert seen == [("label.example", "Bearer worker-token")]


def test_the_default_client_follows_no_redirect_and_ignores_proxy_settings(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    client = Connection("https://label.example", "token").client
    assert client.follow_redirects is False and client.trust_env is False


# The command


def test_the_launcher_starts_a_worker(monkeypatch):
    from monailabel.launcher import main

    calls = []
    monkeypatch.setattr(sys, "argv", ["monailabel", "worker", "--server", "https://h"])
    monkeypatch.setattr(cli, "main", lambda: calls.append(sys.argv[1:]))
    monkeypatch.setattr("monailabel.server.main.main", lambda: calls.append("server"))
    main()
    assert calls == [["--server", "https://h"]]


@pytest.mark.parametrize(
    ("arguments", "token", "message"),
    [
        (["--server", "http://10.1.2.3:8000"], "t", "Refusing plain HTTP to 10.1.2.3"),
        (["--server", "https://label.example"], "", "Set MONAILABEL_WORKER_TOKEN"),
        (["--server", "https://h", "--recipe", "nope"], "t", "Not installed here: nope."),
        (["--server", "https://h", "--ca-file", "/nonexistent/ca.crt"], "t", "is not a file"),
        (["--server", "https://h", "--token-file", "/nonexistent/token"], "t", "--token-file"),
        (["--token-file", "x"], "t", "--server"),
    ],
)
def test_the_command_refuses_before_it_connects(monkeypatch, capsys, arguments, token, message):
    monkeypatch.setenv("MONAILABEL_WORKER_TOKEN", token)
    monkeypatch.setattr(Worker, "serve", lambda *_: pytest.fail("The worker connected."))
    with pytest.raises(SystemExit) as stopped:
        cli.main(arguments)
    errors = capsys.readouterr().err
    assert stopped.value.code == 2 and message in errors and "Traceback" not in errors


def test_the_command_reads_its_token_from_a_file_and_reports_a_refusal(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.delenv("MONAILABEL_WORKER_TOKEN", raising=False)
    token = tmp_path / "token"
    token.write_text("mlw_file_token\n")
    seen = {}

    def serve(self, stop):
        seen["authorization"] = self.connection.authorization
        raise Refused("The server refused this worker's token. It may have been revoked.")

    monkeypatch.setattr(Worker, "serve", serve)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--server", "https://label.example", "--token-file", str(token)])
    assert stopped.value.code == 1 and "revoked" in capsys.readouterr().err
    assert seen["authorization"] == {"Authorization": "Bearer mlw_file_token"}


def test_the_help_says_what_the_worker_machine_needs(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    for expected in (
        "--server URL",
        "--token-file",
        "--ca-file",
        "--insecure-http",
        "MONAILABEL_WORKER_TOKEN",
        "core, providers, monai, totalsegmentator, sam and sam-runtime packages",
        "does not start or import the server",
        "copied to this machine for the length of the run",
        "Training needs an NVIDIA GPU here; CUDA_VISIBLE_DEVICES chooses among several.",
    ):
        assert expected in text


def test_worker_and_provider_code_never_imports_the_server():
    sources = sorted((ROOT / "packages/providers/src").rglob("*.py"))
    assert any(path.name == "runner.py" for path in sources)
    for path in sources:
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(name.startswith("monailabel.server") for name in names), path
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, monailabel.providers.worker.cli as cli, monailabel.providers.recipes\n"
            "print(sorted(m for m in sys.modules if m.startswith('monailabel.server')))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert loaded.stdout.strip() == "[]"


# Recipes and their results


def test_every_recipe_names_its_trainer_and_its_result_files(service):
    from monailabel.monai.nnunet_runtime import FILES
    from monailabel.sam.runtime import DELTA_FORMAT
    from monailabel.totalsegmentator.catalog import MODELS

    catalog = service.models.recipes.catalog
    assert set(recipes.available()) == {name for name, info in catalog.items() if info.available}
    assert set(recipes.TOTAL) == set(MODELS)
    assert set(recipes.result("nnunet-v2").files) == set(FILES)
    assert recipes.result("sam2").format == DELTA_FORMAT
    for name in catalog:
        declared = recipes.result(name)
        assert set(declared.files.values()) <= {recipes.WEIGHTS} | recipes.JSON_KINDS | {
            recipes.NNUNET_CHECKPOINT
        }
        if name != "pixel-gaussian":
            assert "checkpoint_key" in declared.files and declared.format
    sources = {
        "monai-unet-v1": "monai/src/monailabel/monai/runtime.py",
        "vista3d-v1": "monai/src/monailabel/monai/vista_runtime.py",
        "nnunet-v2-v1": "monai/src/monailabel/monai/nnunet_runtime.py",
        "totalsegmentator-v1": "totalsegmentator/src/monailabel/totalsegmentator/runtime.py",
    }
    for saved, source in sources.items():
        assert f'"format": "{saved}"' in (ROOT / "packages" / source).read_text()
    assert {recipes.result(name).format for name in catalog} - {None, DELTA_FORMAT} == set(sources)
    with pytest.raises(DomainError):
        recipes.result("unknown")
    with pytest.raises(DomainError):
        recipes.trainer("unknown", {}, service.artifacts)


def test_the_server_builds_local_trainers_from_the_shared_recipes(service):
    from monailabel.monai.runtime import ImageUNetTrainer, UNetTrainer

    catalog = service.models.recipes
    catalog.remote = None
    assert isinstance(catalog.trainer("pixel-gaussian", {}), GaussianTrainer)
    assert type(catalog.trainer("monai-unet", UNET)) is ImageUNetTrainer
    assert type(catalog.trainer("monai-unet", UNET | {"spatial_dims": 3})) is UNetTrainer


# nnU-Net files


def configuration(dimensions):
    letter = f"{dimensions}d"
    return {
        "data_identifier": "nnUNetPlans_3d_fullres" if dimensions == 3 else "nnUNetPlans_2d",
        "preprocessor_name": "DefaultPreprocessor",
        "batch_size": 2,
        "patch_size": [32, 24, 28][-dimensions:],
        "median_image_size_in_voxels": [32.0, 24.0, 28.0][-dimensions:],
        "spacing": [2.3, 1.2, 1.8][-dimensions:],
        "normalization_schemes": ["CTNormalization"],
        "use_mask_for_norm": [False],
        "resampling_fn_data": "resample_data_or_seg_to_shape",
        "resampling_fn_seg": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": dict(is_seg=False, order=3, order_z=0, force_separate_z=None),
        "resampling_fn_seg_kwargs": dict(is_seg=True, order=1, order_z=0, force_separate_z=None),
        "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
        "resampling_fn_probabilities_kwargs": dict(
            is_seg=False, order=1, order_z=0, force_separate_z=None
        ),
        "architecture": {
            "network_class_name": (
                "dynamic_network_architectures.architectures.unet.ResidualEncoderUNet"
            ),
            "arch_kwargs": {
                "n_stages": 3,
                "features_per_stage": [32, 64, 128],
                "conv_op": f"torch.nn.modules.conv.Conv{letter}",
                "kernel_sizes": [[3] * dimensions] * 3,
                "strides": [[1] * dimensions, [2] * dimensions, [2] * dimensions],
                "n_blocks_per_stage": [1, 3, 4],
                "n_conv_per_stage_decoder": [1, 1],
                "conv_bias": True,
                "norm_op": f"torch.nn.modules.instancenorm.InstanceNorm{letter}",
                "norm_op_kwargs": {"eps": 1e-05, "affine": True},
                "dropout_op": None,
                "dropout_op_kwargs": None,
                "nonlin": "torch.nn.LeakyReLU",
                "nonlin_kwargs": {"inplace": True},
            },
            "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"],
        },
        "batch_dice": False,
    }


INTENSITY = dict(
    max=165.7,
    mean=130.2,
    median=130.3,
    min=97.7,
    percentile_00_5=105.3,
    percentile_99_5=157.0,
    std=9.9,
)


def plans():
    """The plan this application's nnU-Net planner writes, as a worker returns it."""
    return {
        "dataset_name": "Dataset001_MONAILabel",
        "plans_name": "nnUNetPlans",
        "original_median_spacing_after_transp": [2.3, 1.2, 1.8],
        "original_median_shape_after_transp": [32, 24, 28],
        "image_reader_writer": "NibabelIOWithReorient",
        "transpose_forward": [0, 1, 2],
        "transpose_backward": [0, 1, 2],
        "configurations": {"2d": configuration(2), "3d_fullres": configuration(3)},
        "experiment_planner_used": "nnUNetPlannerResEncL",
        "label_manager": "LabelManager",
        "foreground_intensity_properties_per_channel": {"0": INTENSITY},
    }


def nnunet_task(samples=1):
    return TaskSpec(
        recipe="nnunet-v2",
        config={"modality": "CT", "epochs": 1},
        label_ids=[0, 42, 7],
        mode=TrainingMode.SCRATCH,
        parent_state=None,
        volumes=True,
        samples=samples,
        artifacts=[],
        results=sorted(recipes.result("nnunet-v2").files),
    )


def check(tmp_path, kind, value):
    path = tmp_path / "file.json"
    path.write_text(value if isinstance(value, str) else json.dumps(value))
    admission.check_file(kind, path, nnunet_task())


def changed(value, path, replacement):
    result = json.loads(json.dumps(value))
    target = result
    for step in path[:-1]:
        target = target[step]
    if replacement is ...:
        del target[path[-1]]
    else:
        target[path[-1]] = replacement
    return result


def test_the_plan_this_applications_planner_writes_is_accepted(tmp_path):
    check(tmp_path, recipes.NNUNET_PLANS, plans())
    cascade = plans()
    cascade["configurations"]["3d_lowres"] = configuration(3) | {"next_stage": "3d_cascade_fullres"}
    cascade["configurations"]["3d_cascade_fullres"] = {
        "inherits_from": "3d_fullres",
        "previous_stage": "3d_lowres",
    }
    check(tmp_path, recipes.NNUNET_PLANS, cascade)


ARCHITECTURE = ("configurations", "3d_fullres", "architecture")


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        # Names that nnU-Net imports or looks up.
        ((*ARCHITECTURE, "network_class_name"), "subprocess.Popen"),
        ((*ARCHITECTURE, "arch_kwargs", "conv_op"), "os.system"),
        ((*ARCHITECTURE, "arch_kwargs", "norm_op"), "builtins.exec"),
        ((*ARCHITECTURE, "arch_kwargs", "nonlin"), "torch.nn.ReLU"),
        ((*ARCHITECTURE, "arch_kwargs", "dropout_op"), "torch.nn.Dropout"),
        ((*ARCHITECTURE, "arch_kwargs", "args"), ["rm", "-rf"]),
        ((*ARCHITECTURE, "_kw_requires_import"), ["conv_op", "args"]),
        (("configurations", "3d_fullres", "preprocessor_name"), "Other"),
        (("configurations", "3d_fullres", "resampling_fn_data"), "os.system"),
        (("configurations", "3d_fullres", "normalization_schemes"), ["Unknown"]),
        (("image_reader_writer",), "SimpleITKIO"),
        (("label_manager",), "os.system"),
        (("experiment_planner_used",), "Other"),
        (("dataset_name",), "../../x"),
        # Fields and types the planner does not write.
        (("configurations", "other"), {}),
        (("configurations", "3d_fullres", "extra"), 1),
        (("extra",), 1),
        (("plans_name",), ...),
        ((*ARCHITECTURE, "arch_kwargs", "n_stages"), "3"),
        ((*ARCHITECTURE, "arch_kwargs", "n_stages"), 10**6),
        ((*ARCHITECTURE, "arch_kwargs", "features_per_stage"), [32] * 17),
        (("configurations", "3d_fullres", "batch_size"), 0),
        (("configurations", "3d_fullres", "batch_dice"), "false"),
        (("transpose_forward",), [0, 1, 5]),
    ],
)
def test_a_plan_that_names_anything_else_is_refused(tmp_path, path, replacement):
    with pytest.raises(DomainError, match="fields or values this server does not accept"):
        check(tmp_path, recipes.NNUNET_PLANS, changed(plans(), path, replacement))


def test_the_other_nnunet_files_must_be_exactly_what_the_run_produces(tmp_path):
    from monailabel.monai.nnunet_runtime import DATASET, export_dataset

    mask = np.zeros((4, 4, 4), dtype=np.int16)
    mask[:2], mask[2:] = 42, 7
    volume = TrainingVolume(Volume(np.zeros((4, 4, 4, 1), np.float32), np.eye(4).tolist()), mask)
    export_dataset(tmp_path / "export", [volume], [0, 42, 7], "CT")
    written = (tmp_path / "export" / "raw" / DATASET / "dataset.json").read_text()
    # What the exporter writes for these inputs is the one description accepted for them.
    check(tmp_path, recipes.NNUNET_DATASET, written)
    description = json.loads(written)
    for change in (
        {"overwrite_image_reader_writer": "SimpleITKIO"},
        {"numTraining": 2},
        {"labels": description["labels"] | {"extra": 9}},
        {"channel_names": {"0": "MRI"}},
        {"extra": 1},
    ):
        with pytest.raises(DomainError, match="does not match this run"):
            check(tmp_path, recipes.NNUNET_DATASET, description | change)
    fingerprint = {
        "foreground_intensity_properties_per_channel": {"0": INTENSITY},
        "median_relative_size_after_cropping": 1.0,
        "shapes_after_crop": [[32, 24, 28]],
        "spacings": [[2.3, 1.2, 1.8]],
    }
    check(tmp_path, recipes.NNUNET_FINGERPRINT, fingerprint)
    for change in ({"extra": 1}, {"spacings": [["a", 1, 1]]}, {"shapes_after_crop": [[1, 2]]}):
        with pytest.raises(DomainError, match="does not accept"):
            check(tmp_path, recipes.NNUNET_FINGERPRINT, fingerprint | change)
    for text in ("[", '{"spacings": [[NaN, 1, 1]]}', "[" * 100000):
        with pytest.raises(DomainError, match="not valid JSON"):
            check(tmp_path, recipes.NNUNET_FINGERPRINT, text)
    assert nnunet_files.dataset([0, 42, 7], "CT", 1) == description


def test_an_nnunet_checkpoint_is_admitted_only_with_plain_values(tmp_path):
    import torch

    from monailabel.monai.nnunet_worker import plain

    history = {"train_losses": [np.float32(0.5), np.float32(0.25)], "lrs": [0.01, 0.009]}
    checkpoint = {
        "network_weights": {"layer.weight": torch.zeros(2, 2)},
        "optimizer_state": {"state": {}, "param_groups": []},
        "grad_scaler_state": None,
        "logging": history,
        "_best_ema": None,
        "current_epoch": 2,
        "init_args": {"configuration": "3d_fullres", "fold": 0, "device": torch.device("cuda")},
        "trainer_name": "nnUNetTrainer",
        "inference_allowed_mirroring_axes": (0, 1, 2),
    }
    path = tmp_path / "checkpoint_final.pth"

    def admit(content):
        torch.save(content, path)
        admission.check_checkpoint(recipes.NNUNET_CHECKPOINT, path)

    # As upstream logs it, the history holds NumPy scalars that need unpickling.
    with pytest.raises(DomainError, match="more than tensors and plain values"):
        admit(checkpoint)
    saved = checkpoint | {"logging": {name: plain(values) for name, values in history.items()}}
    assert saved["logging"]["train_losses"] == [0.5, 0.25]
    assert all(type(value) is float for value in saved["logging"]["train_losses"])
    admit(saved)
    for change in (
        {"trainer_name": "nnUNetTrainer_5epochs"},
        {"init_args": {"configuration": "2d"}},
        {"network_weights": {}},
    ):
        with pytest.raises(DomainError, match="does not run|no nnU-Net network weights"):
            admit(saved | change)


@pytest.mark.skipif(
    os.environ.get("MONAILABEL_TEST_NNUNET_GPU") != "1", reason="Opt-in nnU-Net GPU integration"
)
def test_gpu_nnunet_trains_on_a_worker_and_its_files_are_admitted(
    service, worker, started, device_rule
):
    from monailabel.core.models import Label, ModelRecord
    from monailabel.monai.nnunet_runtime import NNUNetSegmenter

    affine = [[0, -1.8, 0, 45], [1.2, 0, 0, -30], [0, 0, 2.3, 12], [0, 0, 0, 1]]
    mask = np.zeros((24, 28, 32), dtype=np.int16)
    mask[7:17, 8:20, 9:23] = 1
    mask[:4] = -1
    image = np.random.default_rng(72).normal(30, 10, (*mask.shape, 1)).astype(np.float32)
    image[mask == 1] += 100
    data = [TrainingVolume(Volume(image, affine), mask)]
    config = {"modality": "CT", "epochs": 1, "steps_per_epoch": 2}
    loop = worker(only=("nnunet-v2",))
    run = started("nnunet-v2", config, data=data)
    until(lambda: service.workers.tasks)
    assert loop.once() is True
    state = run.finished(600).state
    assert run.error is None and state["training"]["completed_epochs"] == 1
    assert "Training on worker 'gpu-box' (Test GPU)." in run.messages
    again = started("nnunet-v2", config, data=data, parent=state)
    until(lambda: service.workers.tasks)
    assert sorted(service.workers.tasks[0].spec.artifacts) == sorted(
        state[name] for name in recipes.result("nnunet-v2").files
    )
    assert loop.once() is True
    continued = again.finished(600).state
    assert again.error is None and continued["training"]["completed_epochs"] == 2
    model = ModelRecord(name="m", provider="nnunet-v2", label_ids=[0, 1], config=config)
    predicted = NNUNetSegmenter(continued, service.artifacts).predict_volume(
        data[0].volume, [Label(id=1, name="Tumor")], "", model
    )
    assert predicted.mask.shape == mask.shape and set(np.unique(predicted.mask)) <= {0, 1}
    assert list(loop.spool.iterdir()) == [] and staged(service) == []
