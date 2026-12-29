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

"""Interactive requests keep their own workers; a wait for the local runtime is explained."""

import ast
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml
from chat_fixture import ScriptedChat
from fastapi.testclient import TestClient

import monailabel.server.jobs as jobs_module
from monailabel.core import cancellation
from monailabel.core.errors import Cancelled, Conflict
from monailabel.core.models import Job, JobStatus, ModelRecord
from monailabel.core.ports import TrainingProgress
from monailabel.server import main
from monailabel.server.app import create_app
from monailabel.server.auth import ANNOTATION_JOBS
from monailabel.server.jobs import INTERACTIVE_JOBS, LOGGED_JOBS, JobContext, Jobs, Outcome
from monailabel.server.storage import Store

BACKGROUND_JOBS = {
    "annotate_area",
    "batch_annotate",
    "dataset_export",
    "dataset_import",
    "dicom_import",
    "evaluate",
    "label_compare",
    "mask_check",
    "second_read",
    "select",
    "train",
    "training_report",
}
INTERACTIVE_THREAD = "monailabel-interactive"


def until(condition, message="Condition was not reached."):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if result := condition():
            return result
        time.sleep(0.01)
    pytest.fail(message)


def finished(store, job):
    def current():
        saved = store.get(Job, job.id)
        return saved if saved.status not in {"queued", "running"} else None

    return until(current, "Job did not finish.")


class Held:
    """Work that reports where it runs and holds its worker until released."""

    def __init__(self):
        self.started, self.release = threading.Event(), threading.Event()
        self.worker = threading.current_thread()

    @property
    def thread(self):
        return self.worker.name

    def __call__(self, context):
        self.worker = threading.current_thread()
        self.started.set()
        while not self.release.wait(0.01):
            context.check_cancelled()
        return Outcome({})


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "db.sqlite")


@pytest.fixture
def start(store):
    """Create job runners and held work that are always released and closed."""
    runners, held = [], []

    def create(factory=Jobs, **capacity):
        runners.append(factory(store, **capacity))
        return runners[-1]

    def hold(jobs, kind, request=None):
        held.append(Held())
        return jobs.submit(kind, "p", request or {"n": len(held)}, held[-1]), held[-1]

    yield create, hold
    for work in held:
        work.release.set()
    for jobs in runners:
        jobs.close()


def submitted_kinds():
    """Every literal job kind the server passes to `Jobs.submit`."""
    kinds = set()
    for path in Path(jobs_module.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "submit"
                and ast.unparse(node.func.value).endswith("jobs")
                and node.args
            ):
                kinds.update(
                    n.value
                    for n in ast.walk(node.args[0])
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                )
    return kinds


def test_every_submitted_kind_has_a_lane():
    # A new kind runs in the background lane unless it is added to INTERACTIVE_JOBS. Decide
    # which it is: a person waiting on one request must not queue behind hours of training.
    assert submitted_kinds() == INTERACTIVE_JOBS | BACKGROUND_JOBS
    assert not INTERACTIVE_JOBS & BACKGROUND_JOBS
    # Every request an annotator may cancel is interactive, except the multi-case batch,
    # the tiles of an area of a whole slide and a vision model's check of generated masks,
    # which can take many minutes.
    batches, openers = ANNOTATION_JOBS - INTERACTIVE_JOBS, INTERACTIVE_JOBS - ANNOTATION_JOBS
    assert batches == {"annotate_area", "batch_annotate", "mask_check"}
    assert openers == {"viewer", "video_editor"}
    assert set(LOGGED_JOBS) <= BACKGROUND_JOBS


@pytest.mark.parametrize("kind", sorted(INTERACTIVE_JOBS))
def test_interactive_job_starts_while_every_background_worker_is_busy(store, start, kind):
    create, hold = start
    jobs = create(workers=2, interactive=1)
    long = [hold(jobs, "train"), hold(jobs, "batch_annotate")]
    assert all(work.started.wait(5) for _, work in long)
    behind, queued = hold(jobs, "evaluate")
    threads = []

    def prompt(context):
        threads.append(threading.current_thread().name)
        return Outcome({"done": True})

    job = jobs.submit(kind, "p", {}, prompt)
    assert finished(store, job).result == {"done": True}
    assert threads[0].startswith(INTERACTIVE_THREAD)
    # The long jobs still hold both background workers, and the next one waits for them.
    assert [store.get(Job, j.id).status for j, _ in long] == ["running", "running"]
    assert not queued.started.is_set() and store.get(Job, behind.id).status == "queued"


@pytest.mark.parametrize("kind", [*sorted(BACKGROUND_JOBS), "a_new_kind"])
def test_background_job_waits_for_a_background_worker_beside_an_idle_interactive_lane(
    store, start, kind
):
    create, hold = start
    jobs = create(workers=1, interactive=2)
    _, running = hold(jobs, "train")
    assert running.started.wait(5)
    job, work = hold(jobs, kind)
    # Both interactive workers are free, and stay free for interactive work.
    prompt = jobs.submit("annotate", "p", {}, lambda context: Outcome({}))
    assert finished(store, prompt).status == "succeeded"
    assert not work.started.wait(0.2) and store.get(Job, job.id).status == "queued"
    running.release.set()
    assert work.started.wait(5)
    assert not work.thread.startswith(INTERACTIVE_THREAD)
    assert running.thread == work.thread  # The single background worker.


def test_full_interactive_lane_queues_without_taking_a_background_worker(store, start):
    create, hold = start
    jobs = create(workers=1, interactive=1)
    _, first = hold(jobs, "annotate")
    assert first.started.wait(5)
    second, waiting = hold(jobs, "classify")
    background = jobs.submit("evaluate", "p", {}, lambda context: Outcome({}))
    assert finished(store, background).status == "succeeded"
    assert not waiting.started.wait(0.2) and store.get(Job, second.id).status == "queued"
    first.release.set()
    assert waiting.started.wait(5) and waiting.thread.startswith(INTERACTIVE_THREAD)


def test_without_reserved_workers_every_kind_shares_one_pool(store, start):
    create, hold = start
    jobs = create(workers=1)
    _, running = hold(jobs, "train")
    assert running.started.wait(5)
    job, work = hold(jobs, "annotate")
    assert not work.started.wait(0.2) and store.get(Job, job.id).status == "queued"
    running.release.set()
    assert work.started.wait(5) and work.thread == running.thread


@pytest.mark.parametrize("kind", ["annotate", "train"])
def test_cancellation_and_idempotency_are_the_same_in_both_lanes(store, start, kind):
    create, _ = start
    jobs = create(workers=1, interactive=1)
    started, finish = threading.Event(), threading.Event()
    model = ModelRecord(project_id="p", name="Never publish", provider="test", label_ids=[0, 1])

    def work(context):
        started.set()
        assert finish.wait(5)
        return Outcome({"model_id": model.id}, [model])

    try:
        job = jobs.submit(kind, "p", {"round": 1}, work, "same-key")
        assert started.wait(5)
        assert jobs.submit(kind, "p", {"round": 1}, work, "same-key").id == job.id
        with pytest.raises(Conflict):
            jobs.submit(kind, "p", {"round": 2}, work, "same-key")
        # A key belongs to one operation, whichever lane the other kind would run in.
        other = "train" if kind == "annotate" else "annotate"
        with pytest.raises(Conflict):
            jobs.submit(other, "p", {"round": 1}, work, "same-key")
        assert jobs.cancel(job.id).status == JobStatus.CANCELLED
    finally:
        finish.set()
    jobs.close()
    assert store.get(Job, job.id).status == JobStatus.CANCELLED
    assert [j.id for j in store.list(Job)] == [job.id] and not store.list(ModelRecord)


@pytest.mark.parametrize("kind", ["annotate", "train"])
def test_guard_result_log_and_failure_are_the_same_in_both_lanes(store, start, kind):
    create, _ = start
    jobs = create(workers=1, interactive=1)
    ran = []

    def refuse(session):
        raise Conflict("Not now.")

    with pytest.raises(Conflict, match="Not now"):
        jobs.submit(kind, "p", {}, lambda context: ran.append(1) or Outcome({}), guard=refuse)
    assert not store.list(Job)

    model = ModelRecord(project_id="p", name="Published", provider="test", label_ids=[0, 1])
    checked = []
    done = jobs.submit(
        kind,
        "p",
        {},
        lambda context: Outcome({"model_id": model.id}, [model]),
        guard=lambda session: checked.append(session.list(Job)),
    )
    assert finished(store, done).result == {"model_id": model.id}
    assert checked == [[]] and store.get(ModelRecord, model.id) == model
    logged = ["Training queued.", "Training started.", "Training completed. Model saved."]
    assert [e.message for e in jobs.logs(done.id).entries] == (logged if kind == "train" else [])

    def fail(context):
        raise Conflict("Source changed.")

    failed = finished(store, jobs.submit(kind, "p", {"n": 2}, fail))
    assert failed.status == JobStatus.FAILED and failed.error == "Source changed."
    assert not ran
    # The worker that ran the failed job takes the next one.
    again = jobs.submit(kind, "p", {"n": 3}, lambda context: Outcome({}))
    assert finished(store, again).status == JobStatus.SUCCEEDED


def test_shutdown_interrupts_both_lanes_and_starts_nothing_queued(store, start):
    create, hold = start
    jobs = create(workers=1, interactive=1)
    running = [hold(jobs, "train"), hold(jobs, "annotate")]
    assert all(work.started.wait(5) for _, work in running)
    queued = [hold(jobs, "evaluate"), hold(jobs, "classify")]
    begun = time.monotonic()
    jobs.close()

    assert time.monotonic() - begun < 5
    assert not any(work.started.is_set() for _, work in queued)
    for job, _ in running + queued:
        current = store.get(Job, job.id)
        assert current.status == JobStatus.INTERRUPTED and current.result == {}
        assert current.error == "Server restarted. Submit a new job to retry."
    assert jobs.logs(running[0][0].id).entries[-1].message == (
        "Training interrupted by server restart."
    )
    # Both lanes' workers have ended, and neither lane accepts more work.
    assert not any(work.worker.is_alive() for _, work in running)
    for kind in ("train", "annotate"):
        with pytest.raises(RuntimeError):
            jobs.executor.submit(kind, lambda: None)


def test_restart_interrupts_unfinished_interactive_jobs(store, start):
    create, _ = start
    running = Job(project_id="p", kind="annotate", request={}, status=JobStatus.RUNNING)
    complete = Job(project_id="p", kind="annotate", request={}, status=JobStatus.SUCCEEDED)
    with store.transaction() as session:
        session.insert(running)
        session.insert(complete)
    create(interactive=1)
    assert store.get(Job, running.id).status == JobStatus.INTERRUPTED
    assert store.get(Job, complete.id).status == JobStatus.SUCCEEDED


def fills(store, hold, jobs, kind, capacity):
    """Whether exactly `capacity` jobs of this kind run at once."""
    held = [hold(jobs, kind) for _ in range(capacity + 1)]
    until(lambda: all(work.started.is_set() for _, work in held[:capacity]))
    job, extra = held[-1]
    return not extra.started.wait(0.3) and store.get(Job, job.id).status == "queued"


@pytest.mark.parametrize(
    ("environment", "background", "interactive"),
    [
        ({}, 2, 2),
        ({"MONAILABEL_BACKGROUND_JOBS": "", "MONAILABEL_INTERACTIVE_JOBS": " "}, 2, 2),
        ({"MONAILABEL_BACKGROUND_JOBS": "1", "MONAILABEL_INTERACTIVE_JOBS": "3"}, 1, 3),
    ],
)
def test_server_capacity_comes_from_the_environment(
    store, start, monkeypatch, environment, background, interactive
):
    create, hold = start
    for name in ("MONAILABEL_BACKGROUND_JOBS", "MONAILABEL_INTERACTIVE_JOBS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    jobs = create(Jobs.from_env)
    assert fills(store, hold, jobs, "train", background)
    assert fills(store, hold, jobs, "annotate", interactive)


def test_zero_interactive_capacity_turns_the_reserved_lane_off(store, start, monkeypatch):
    create, hold = start
    monkeypatch.setenv("MONAILABEL_BACKGROUND_JOBS", "1")
    monkeypatch.setenv("MONAILABEL_INTERACTIVE_JOBS", "0")
    jobs = create(Jobs.from_env)
    _, running = hold(jobs, "train")
    assert running.started.wait(5)
    job, work = hold(jobs, "annotate")
    assert not work.started.wait(0.2) and store.get(Job, job.id).status == "queued"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MONAILABEL_BACKGROUND_JOBS", "0"),
        ("MONAILABEL_BACKGROUND_JOBS", "-1"),
        ("MONAILABEL_BACKGROUND_JOBS", "two"),
        ("MONAILABEL_INTERACTIVE_JOBS", "-1"),
        ("MONAILABEL_INTERACTIVE_JOBS", "1.5"),
        ("MONAILABEL_INTERACTIVE_JOBS", "2 workers"),
    ],
)
def test_invalid_capacity_is_refused_before_any_worker_starts(store, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(jobs_module, "Lanes", lambda *sizes: pytest.fail("Workers started."))
    with pytest.raises(ValueError, match=f"{name} must be a whole number"):
        Jobs.from_env(store)


def test_server_does_not_start_with_an_invalid_capacity(tmp_path, monkeypatch):
    monkeypatch.setenv("MONAILABEL_INTERACTIVE_JOBS", "many")
    with (
        pytest.raises(ValueError, match="MONAILABEL_INTERACTIVE_JOBS must be a whole number"),
        TestClient(create_app(tmp_path, chat_provider=ScriptedChat())),
    ):
        pytest.fail("The server started.")
    # The refused start released the workspace, so a corrected value opens it.
    monkeypatch.setenv("MONAILABEL_INTERACTIVE_JOBS", "1")
    with TestClient(create_app(tmp_path, chat_provider=ScriptedChat())) as http:
        assert http.app.state.services.jobs.executor.interactive


@pytest.mark.parametrize("name", ["MONAILABEL_BACKGROUND_JOBS", "MONAILABEL_INTERACTIVE_JOBS"])
def test_launcher_reports_an_invalid_capacity_and_exits(tmp_path, monkeypatch, capsys, name):
    monkeypatch.setenv(name, "many")
    monkeypatch.setattr(main, "create_app", lambda *a, **k: pytest.fail("The server started."))
    monkeypatch.setattr(sys, "argv", ["monailabel-server", "--data-dir", str(tmp_path / "unused")])
    with pytest.raises(SystemExit) as stopped:
        main.main()
    assert stopped.value.code == 2
    # One line from the launcher, before it opens the workspace.
    error = capsys.readouterr().err
    assert error.count(f"{name} must be a whole number") == 1 and "Traceback" not in error
    assert not (tmp_path / "unused").exists()


def test_compose_passes_job_capacity_only_when_set():
    compose = Path(__file__).parents[1] / "compose.yaml"
    environment = yaml.safe_load(compose.read_text())["services"]["monailabel"]["environment"]
    for name in ("MONAILABEL_BACKGROUND_JOBS", "MONAILABEL_INTERACTIVE_JOBS"):
        assert name in environment and environment[name] is None


def test_server_keeps_an_interactive_request_ahead_of_long_jobs(http, client, seeded):
    setup, assets = seeded
    service = http.app.state.services
    held = [Held(), Held()]
    try:
        long = [
            service.jobs.submit("train", setup["project_id"], {"n": n}, work)
            for n, work in enumerate(held)
        ]
        assert all(work.started.wait(5) for work in held)
        waiting = service.jobs.submit(
            "evaluate", setup["project_id"], {}, lambda context: Outcome({})
        )
        # The viewer's request runs through the real annotation service.
        job = client.post(f"/api/assets/{assets[0]['id']}/annotate", {})
        assert job["kind"] == "annotate"
        assert "proposal_id" in client.wait(job["id"], timeout=30)
        assert service.store.get(Job, waiting.id).status == "queued"
        assert [service.store.get(Job, j.id).status for j in long] == ["running", "running"]
    finally:
        for work in held:
            work.release.set()


def test_wait_notice_restores_the_message_and_stops_for_a_finished_job(store):
    job = Job(
        project_id="p",
        kind="annotate",
        request={},
        status=JobStatus.RUNNING,
        progress=0.25,
        progress_message="Slice 1 of 3 · U-Net",
    )
    with store.transaction() as session:
        session.insert(job)
    context = JobContext(store, job.id)
    context.waiting("")  # Nothing to restore.
    assert store.get(Job, job.id) == job
    context.waiting("Waiting for training.")
    context.waiting("Waiting for another run.")
    current = store.get(Job, job.id)
    assert current.progress_message == "Waiting for another run." and current.progress == 0.25
    context.waiting("")
    assert store.get(Job, job.id) == job
    # A later wait remembers the message of that moment.
    context.progress(0.5, "Slice 2 of 3 · U-Net")
    context.waiting("Waiting for training.")
    context.waiting("")
    assert store.get(Job, job.id).progress_message == "Slice 2 of 3 · U-Net"

    context.waiting("Waiting for training.")
    with store.transaction() as session:
        session.update(session.get(Job, job.id).model_copy(update={"status": JobStatus.CANCELLED}))
    for reason in ("Waiting for another run.", ""):
        with pytest.raises(Cancelled):
            context.waiting(reason)
    assert store.get(Job, job.id).progress_message == "Waiting for training."


def test_wait_reasons_reach_only_the_current_runner():
    seen, inner = [], []
    cancellation.waiting("Nobody is listening.")
    with cancellation.cancellable(lambda: None, seen.append):
        cancellation.waiting("Outer.")
        with cancellation.cancellable(lambda: None, inner.append):
            cancellation.waiting("Inner.")
        with cancellation.cancellable(lambda: None):
            cancellation.waiting("No notice requested.")
        cancellation.waiting("")
        other = threading.Thread(target=cancellation.waiting, args=("Another thread.",))
        other.start()
        other.join()
    cancellation.waiting("Closed.")
    assert seen == ["Outer.", ""] and inner == ["Inner."]


@pytest.fixture
def runtime():
    module = pytest.importorskip("monailabel.monai.runtime")
    yield module
    until(lambda: not module._RUNTIME_LOCK.locked(), "A test left the local runtime held.")


def holder(runtime, training):
    """Job work that takes the local runtime as training or inference does, and keeps it."""
    holding, release = threading.Event(), threading.Event()

    def work(context):
        with runtime.execution(context.progress if training else None):
            holding.set()
            assert release.wait(30)
        return Outcome({})

    return work, holding, release


@pytest.mark.parametrize("training", [True, False])
def test_prompt_behind_the_local_runtime_starts_at_once_and_says_what_it_waits_for(
    store, start, runtime, monkeypatch, training
):
    create, _ = start
    jobs = create(workers=1, interactive=1)
    notices = []
    notify = JobContext.waiting
    monkeypatch.setattr(
        JobContext, "waiting", lambda self, reason: notices.append(reason) or notify(self, reason)
    )
    work, holding, release = holder(runtime, training)
    entered = []

    def prompt(context):
        context.progress(0.25, "Slice 1 of 1 · U-Net")
        with runtime.execution():
            entered.append(store.get(Job, context.job_id).progress_message)
        return Outcome({"done": True})

    try:
        jobs.submit("train" if training else "evaluate", "p", {}, work)
        assert holding.wait(5)
        job = jobs.submit("annotate", "p", {}, prompt)
        reason = runtime.TRAINING_WAIT if training else runtime.INFERENCE_WAIT
        until(
            lambda: store.get(Job, job.id).progress_message == reason,
            "The job did not say what it is waiting for.",
        )
        waiting = store.get(Job, job.id)
        assert waiting.status == "running" and waiting.progress == 0.25
        time.sleep(0.8)  # Several more checks of the runtime write nothing new.
        assert not entered and notices == [reason]
    finally:
        release.set()
    assert finished(store, job).result == {"done": True}
    # The job's own message is back before the model runs.
    assert entered == ["Slice 1 of 1 · U-Net"] and notices == [reason, ""]


def test_cancelled_prompt_stops_waiting_and_frees_its_interactive_worker(store, start, runtime):
    create, _ = start
    jobs = create(workers=1, interactive=1)
    work, holding, release = holder(runtime, training=True)
    entered, stopped = [], threading.Event()

    def prompt(context):
        try:
            with runtime.execution():
                entered.append(True)
        except Cancelled:
            stopped.set()
            raise
        return Outcome({})

    try:
        jobs.submit("train", "p", {}, work)
        assert holding.wait(5)
        job = jobs.submit("annotate", "p", {}, prompt)
        until(lambda: store.get(Job, job.id).progress_message == runtime.TRAINING_WAIT)
        jobs.cancel(job.id)
        assert stopped.wait(5) and not entered
        after = jobs.submit("annotate", "p", {"n": 2}, lambda context: Outcome({}))
        assert finished(store, after).status == "succeeded"
        assert store.get(Job, job.id).status == "cancelled"
    finally:
        release.set()


def test_training_behind_training_logs_the_wait_once(store, start, runtime):
    create, _ = start
    jobs = create(workers=2)
    work, holding, release = holder(runtime, training=True)
    entered = threading.Event()

    def train(context):
        progress = TrainingProgress(context.progress, context.log)
        with runtime.execution(progress):
            entered.set()
        return Outcome({})

    try:
        jobs.submit("train", "p", {"n": 1}, work)
        assert holding.wait(5)
        job = jobs.submit("train", "p", {"n": 2}, train)
        until(lambda: store.get(Job, job.id).progress_message == runtime.TRAINING_WAIT)
        assert not entered.wait(0.8)
    finally:
        release.set()
    assert finished(store, job).status == "succeeded" and entered.is_set()
    assert [entry.message for entry in jobs.logs(job.id).entries] == [
        "Training queued.",
        "Training started.",
        runtime.TRAINING_WAIT,
        "Training completed. Model saved.",
    ]


def test_runtime_is_released_when_the_job_ended_as_its_turn_came(runtime, monkeypatch):
    import torch

    threads, seen = torch.get_num_threads(), []
    monkeypatch.setattr(runtime, "_TRAINING", False)

    def notice(reason):
        seen.append(reason)
        if not reason:
            raise Cancelled()

    assert runtime._RUNTIME_LOCK.acquire(timeout=5)
    threading.Timer(0.4, runtime._RUNTIME_LOCK.release).start()
    with (
        cancellation.cancellable(lambda: None, notice),
        pytest.raises(Cancelled),
        runtime.execution(),
    ):
        pytest.fail("Cancelled work must not run.")
    assert seen == [runtime.INFERENCE_WAIT, ""]
    assert not runtime._RUNTIME_LOCK.locked() and torch.get_num_threads() == threads


def behind(lock, work, reason):
    """Run `work` behind a held lock as a job would: once cancelled, once let through."""
    polls, seen = [], []

    def check():
        polls.append(1)
        if len(polls) > 1:
            raise Cancelled()

    assert lock.acquire(timeout=5)
    # A wait that cannot be cancelled would block here: let it through, to fail instead.
    rescue = threading.Timer(10, lock.release)
    rescue.start()
    try:
        with cancellation.cancellable(check, seen.append), pytest.raises(Cancelled):
            work()
        # The wait was explained once, and the cancelled request never took the lock.
        assert seen == [reason] and lock.locked()
    finally:
        rescue.cancel()
        rescue.join()
        if lock.locked():
            lock.release()
    seen.clear()
    assert lock.acquire(timeout=5)
    threading.Timer(0.4, lock.release).start()
    with cancellation.cancellable(lambda: None, seen.append), pytest.raises(LookupError):
        work()
    # Its turn came: the notice was withdrawn, the work ran and the lock is free again.
    assert seen == [reason, ""] and not lock.locked()


def reached(*_):
    raise LookupError("The work started.")


def test_a_turn_is_released_when_the_job_ended_as_it_came():
    lock, seen = threading.Lock(), []

    def notice(reason):
        seen.append(reason)
        if not reason:
            raise Cancelled()

    with cancellation.turn(lock, "Free."):
        assert lock.locked() and seen == []
    assert lock.acquire(timeout=5)
    threading.Timer(0.4, lock.release).start()
    with (
        cancellation.cancellable(lambda: None, notice),
        pytest.raises(Cancelled),
        cancellation.turn(lock, "Busy."),
    ):
        pytest.fail("Cancelled work must not run.")
    assert seen == ["Busy.", ""] and not lock.locked()


def test_sam_prompt_behind_another_sam_request_says_so_and_can_be_cancelled(monkeypatch):
    np = pytest.importorskip("numpy")
    sam = pytest.importorskip("monailabel.sam.runtime")
    from monailabel.core.models import SpatialPrompt

    monkeypatch.setattr(sam, "_network", reached)
    model = ModelRecord(name="SAM", provider="sam2", label_ids=[0, 1])
    prompt = SpatialPrompt(box=[[1, 1], [5, 5]])
    image = np.zeros((8, 8, 1), dtype=np.float32)

    def work():
        sam.SamSegmenter().predict_prompted(image, 1, model, prompt, None, False, lambda _: None)

    behind(sam._LOCK, work, sam.WAIT)


def test_sam_video_tracking_waits_its_turn_the_same_way(tmp_path, monkeypatch):
    sam = pytest.importorskip("monailabel.sam.runtime")
    video = pytest.importorskip("monailabel.sam.video")
    from monailabel.core.video import TrackKeyframe

    monkeypatch.setattr(video, "_network", reached)
    seed = TrackKeyframe(frame=0, box=[1, 1, 5, 5])

    def work():
        video.SamVideoTracker().track(tmp_path / "clip.mp4", 16, 16, seed, 4, lambda _: None)

    behind(sam._LOCK, work, sam.WAIT)


def test_nninteractive_refinement_behind_another_says_so_and_can_be_cancelled():
    np = pytest.importorskip("numpy")
    refinement = pytest.importorskip("monailabel.nninteractive.refinement")
    from monailabel.core.inspection import Refinement

    worker = refinement.InteractiveWorker()
    request = Refinement(
        model_id="local", base_revision=0, session_id="a" * 32, label_id=1, points=[[1, 1, 1]]
    )
    image = np.zeros((4, 4, 4, 1), dtype=np.float32)
    channels = np.zeros((2, 4, 4, 4), dtype=np.uint8)

    def work():
        worker.predict(("key",), image, request, channels, reached)

    behind(worker.lock, work, refinement.WAIT)
