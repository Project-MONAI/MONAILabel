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

"""Training on registered workers: tokens, the task queue and its leases.

A training job keeps its own thread on the server. When a connected worker can run the
recipe, that thread hands the run to the queue and waits; otherwise it trains here, as
it does without workers. A worker reads and returns files only for the lease it holds.
"""

import hashlib
import secrets
import shutil
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import JsonValue

from monailabel.core import __version__
from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import Contract, TrainingMode, User, new_id
from monailabel.core.ports import (
    Image,
    Progress,
    Trainer,
    TrainingMask,
    TrainingVolume,
    VolumeTrainer,
    training_message,
)
from monailabel.providers.recipes import NNUNET, result
from monailabel.providers.worker.protocol import (
    PROTOCOL,
    Capabilities,
    Completion,
    Failure,
    Heartbeat,
    HeartbeatReply,
    Hello,
    Offer,
    TaskSpec,
    Welcome,
    mismatch,
)
from monailabel.server.jobs import running_job
from monailabel.server.storage import Artifacts, Store
from monailabel.server.workers import admission
from monailabel.server.workers.tokens import TrainingWorker, mint, refused, verify

MAX_WORKERS = 32
LEASES_PER_WORKER = 1
# Leases a run may lose before it fails instead of waiting for another worker.
MAX_ATTEMPTS = 3
POLL_SECONDS = 2.0
HEARTBEAT_SECONDS = 5.0
# A lease without a call from its worker for this long is lost.
LEASE_SECONDS = 60.0
# A worker without any call for this long is no longer offered work.
ONLINE_SECONDS = 30.0
# Job log lines one run accepts from its worker.
MESSAGE_LINES = 2000


class WorkerTask(Contract):
    recipe: str
    job_id: str | None
    progress: float


class WorkerInfo(Contract):
    """A registered worker as administrators see it, without its credential."""

    id: str
    name: str
    created_at: datetime
    created_by: str
    last_seen_at: datetime | None
    status: Literal["online", "offline", "never connected"]
    version: str
    capabilities: Capabilities | None
    task: WorkerTask | None


@dataclass
class Connected:
    name: str
    capabilities: Capabilities
    seen: float


@dataclass
class Upload:
    path: Path
    key: str


@dataclass
class Task:
    spec: TaskSpec
    samples: Sequence[Any]
    job_id: str | None
    id: str = field(default_factory=new_id)
    status: Literal["queued", "leased", "done", "failed"] = "queued"
    lease: str | None = None
    worker_id: str | None = None
    worker_name: str = ""
    expires: float = 0.0
    attempts: int = 0
    progress: float = 0.0
    # Lines for the job log: the server's own notes, then what the worker reported.
    notes: deque[str] = field(default_factory=deque)
    lines: int = 0
    uploads: dict[str, Upload] = field(default_factory=dict)
    # Result files arriving now, by lease: one upload at a time for each.
    receiving: set[tuple[str, str]] = field(default_factory=set)
    state: dict[str, JsonValue] | None = None
    error: str = ""


def lease_error(reason: str, *, ended: bool = False) -> DomainError:
    # A lease that another worker holds is answered like one that never existed.
    return DomainError(
        reason,
        code="lease_ended" if ended else "lease_unknown",
        status=410 if ended else 404,
    )


def stored_files(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, str) and admission.ARTIFACT_KEY.fullmatch(value):
        found.add(value)
    elif isinstance(value, dict):
        for item in value.values():
            found |= stored_files(item)
    elif isinstance(value, list):
        for item in value:
            found |= stored_files(item)
    return found


class Workers:
    def __init__(self, store: Store, artifacts: Artifacts, data_dir: Path):
        self.store, self.artifacts = store, artifacts
        self.staging = data_dir / "worker-uploads"
        # Whatever a stopped server left half received belongs to no run.
        shutil.rmtree(self.staging, ignore_errors=True)
        self.changed = threading.Condition()
        self.tasks: list[Task] = []
        self.leases: dict[str, Task] = {}
        # Recently ended leases: the worker that held one and whether its job was cancelled.
        self.ended: OrderedDict[str, tuple[str, str, bool]] = OrderedDict()
        self.connected: dict[str, Connected] = {}

    def close(self) -> None:
        shutil.rmtree(self.staging, ignore_errors=True)

    # Administration

    def create(self, name: str, user: User) -> tuple[WorkerInfo, str]:
        name = name.strip()
        if not name:
            raise DomainError("Name the worker.")
        worker, token = mint(name, user.id)
        with self.store.transaction() as session:
            current = session.list(TrainingWorker)
            if len(current) >= MAX_WORKERS:
                raise DomainError(
                    f"At most {MAX_WORKERS} workers can be registered. Revoke one first."
                )
            if any(item.name.casefold() == name.casefold() for item in current):
                raise Conflict("A worker with this name is already registered.")
            session.insert(worker)
        return self._info(worker, {user.id: user.username}), token

    def revoke(self, worker_id: str) -> None:
        """Remove the worker. Its token stops working and the run it holds is taken back."""
        with self.store.transaction() as session:
            worker = session.get(TrainingWorker, worker_id)
            session.connection.execute(
                "DELETE FROM records WHERE kind='TrainingWorker' AND id=?", (worker_id,)
            )
        with self.changed:
            self.connected.pop(worker_id, None)
            for task in [t for t in self.leases.values() if t.worker_id == worker_id]:
                self._lose(task, f"Worker '{worker.name}' was revoked.")
            self.changed.notify_all()

    def registered(self) -> list[WorkerInfo]:
        with self.store.reading() as session:
            workers = session.list(TrainingWorker)
            names = {user.id: user.username for user in session.list(User)}
        return [self._info(worker, names) for worker in workers]

    def _info(self, worker: TrainingWorker, names: dict[str, str]) -> WorkerInfo:
        with self.changed:
            online = self._online(worker.id)
            task = next((t for t in self.leases.values() if t.worker_id == worker.id), None)
            running = (
                WorkerTask(recipe=task.spec.recipe, job_id=task.job_id, progress=task.progress)
                if task
                else None
            )
        return WorkerInfo(
            id=worker.id,
            name=worker.name,
            created_at=worker.created_at,
            created_by=names.get(worker.created_by, ""),
            last_seen_at=worker.last_seen_at,
            status="online" if online else "offline" if worker.last_seen_at else "never connected",
            version=worker.version,
            capabilities=worker.capabilities,
            task=running,
        )

    # Worker calls

    def authenticate(self, token: str) -> TrainingWorker:
        with self.store.reading() as session:
            worker = verify(session, token)
        now = datetime.now(UTC)
        with self.changed:
            if worker.id in self.connected:
                self.connected[worker.id].seen = time.monotonic()
        # Often enough for the list of workers; not a write on every call.
        if worker.last_seen_at is None or now - worker.last_seen_at > timedelta(seconds=30):
            worker = self._save(worker.id, {"last_seen_at": now})
        return worker

    def _save(self, worker_id: str, changes: dict[str, Any]) -> TrainingWorker:
        with self.store.transaction() as session:
            try:
                worker = session.get(TrainingWorker, worker_id).model_copy(update=changes)
            except DomainError:
                # Revoked between the check and this write.
                raise refused() from None
            session.update(worker)
        return worker

    def hello(self, worker: TrainingWorker, hello: Hello) -> Welcome:
        if reason := mismatch("worker", hello.protocol, hello.version):
            raise DomainError(reason, code="worker_incompatible", status=409)
        worker = self._save(
            worker.id,
            {
                "version": hello.version,
                "capabilities": hello.capabilities,
                "last_seen_at": datetime.now(UTC),
            },
        )
        with self.changed:
            self.connected[worker.id] = Connected(worker.name, hello.capabilities, time.monotonic())
            self.changed.notify_all()
        return Welcome(
            protocol=PROTOCOL,
            version=__version__,
            name=worker.name,
            poll_seconds=POLL_SECONDS,
            heartbeat_seconds=HEARTBEAT_SECONDS,
        )

    def _online(self, worker_id: str) -> bool:
        connection = self.connected.get(worker_id)
        return bool(connection and time.monotonic() - connection.seen < ONLINE_SECONDS)

    def _can_run(self, worker_id: str, recipe: str) -> bool:
        if not self._online(worker_id):
            return False
        capabilities = self.connected[worker_id].capabilities
        # An nnU-Net model is read back only by the nnU-Net version that trained it.
        return recipe in capabilities.recipes and (
            recipe != NNUNET or capabilities.versions.get("nnunetv2") == admission.nnunet_version()
        )

    def _candidates(self, recipe: str) -> bool:
        return any(self._can_run(worker_id, recipe) for worker_id in self.connected)

    def lease(self, worker: TrainingWorker) -> Offer | None:
        with self.changed:
            if worker.id not in self.connected:
                raise DomainError(
                    "Announce this worker before asking for work.",
                    code="hello_required",
                    status=409,
                )
            held = sum(task.worker_id == worker.id for task in self.leases.values())
            if held >= LEASES_PER_WORKER:
                return None
            for task in self.tasks:
                if task.status == "queued" and self._can_run(worker.id, task.spec.recipe):
                    break
            else:
                return None
            lease = secrets.token_urlsafe(32)
            task.status, task.lease = "leased", lease
            task.worker_id, task.worker_name = worker.id, worker.name
            task.expires = time.monotonic() + LEASE_SECONDS
            task.progress = 0.0
            self.leases[lease] = task
            gpus = self.connected[worker.id].capabilities.gpus
            task.notes.append(
                f"Training on worker '{worker.name}'" + (f" ({gpus[0].name})." if gpus else ".")
            )
            self.changed.notify_all()
            return Offer(lease=lease, task=task.spec)

    def _held(self, worker: TrainingWorker, lease: str) -> Task:
        """The task this worker holds under this lease. The caller holds the lock."""
        task = self.leases.get(lease)
        if task is None or task.worker_id != worker.id:
            past = self.ended.get(lease)
            if past and past[0] == worker.id:
                raise lease_error(past[1], ended=True)
            raise lease_error("This worker holds no such lease.")
        task.expires = time.monotonic() + LEASE_SECONDS
        return task

    def sample(
        self, worker: TrainingWorker, lease: str, index: int
    ) -> tuple[Image, TrainingMask, list[list[float]] | None]:
        with self.changed:
            task = self._held(worker, lease)
        if not 0 <= index < task.spec.samples:
            raise lease_error("This run has no such sample.")
        item = task.samples[index]
        if isinstance(item, TrainingVolume):
            return item.volume.image, item.mask, item.volume.affine
        image, mask = item
        return image, mask, None

    def artifact(self, worker: TrainingWorker, lease: str, key: str) -> Path:
        with self.changed:
            task = self._held(worker, lease)
        if key not in task.spec.artifacts:
            raise lease_error("This run has no such file.")
        return self.artifacts.path(key)

    def heartbeat(self, worker: TrainingWorker, lease: str, beat: Heartbeat) -> HeartbeatReply:
        with self.changed:
            past = self.ended.get(lease)
            if past and past[0] == worker.id and past[2]:
                return HeartbeatReply(cancelled=True)
            task = self._held(worker, lease)
            task.progress = beat.progress
            for message in beat.messages:
                task.lines += 1
                if task.lines <= MESSAGE_LINES:
                    # One line in the job log each, whatever the worker put in it.
                    task.notes.append("".join(c if c.isprintable() else " " for c in message))
                elif task.lines == MESSAGE_LINES + 1:
                    task.notes.append("Further messages from the worker are not recorded.")
            self.changed.notify_all()
        return HeartbeatReply(cancelled=False)

    def expect(self, worker: TrainingWorker, lease: str, name: str) -> tuple[str, Path]:
        """The kind of a result file this lease may return, and where to receive it."""
        with self.changed:
            task = self._held(worker, lease)
            kind = result(task.spec.recipe).files.get(name)
            if kind is None:
                raise admission.refuse("This run does not return such a file.")
            if (lease, name) in task.receiving:
                # Bounds the disk one lease can fill to its declared files.
                raise Conflict("This file is already being received.")
            task.receiving.add((lease, name))
            # The directory is named by the server; the worker's name only selects a kind.
            directory = self.staging / task.id
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        return kind, directory / f"{secrets.token_hex(8)}.part"

    def received(self, path: Path, lease: str, name: str) -> None:
        """The upload `expect` opened has ended, whether or not its file was kept."""
        with self.changed:
            for task in self.tasks:
                if task.id == path.parent.name:
                    task.receiving.discard((lease, name))

    def admit(self, worker: TrainingWorker, lease: str, name: str, path: Path, digest: str) -> str:
        """Check a received file and keep it for the run's result. Returns its storage key."""
        try:
            with self.changed:
                task = self._held(worker, lease)
            kind = result(task.spec.recipe).files[name]
            admission.check_file(kind, path, task.spec)
            key = f"{digest}.{admission.suffix(kind)}"
            with self.changed:
                # The run may have been cancelled or taken back while the file was checked.
                if self._held(worker, lease) is not task:
                    raise lease_error("This worker holds no such lease.")
                previous = task.uploads.get(name)
                task.uploads[name] = Upload(path, key)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        if previous:
            previous.path.unlink(missing_ok=True)
        return key

    def complete(self, worker: TrainingWorker, lease: str, completion: Completion) -> None:
        with self.changed:
            task = self._held(worker, lease)
            files = {name: upload.key for name, upload in task.uploads.items()}
            task.state = admission.check_state(task.spec, completion.state, files)
            task.status = "done"
            self._end(task, "This run has finished.")
            self.changed.notify_all()

    def fail(self, worker: TrainingWorker, lease: str, failure: Failure) -> None:
        with self.changed:
            task = self._held(worker, lease)
            task.status = "failed"
            task.error = f"Worker '{task.worker_name}' could not finish the run: {failure.error}"
            self._end(task, "This run has failed.")
            self.changed.notify_all()

    # Leases. The caller holds the lock.

    def _end(self, task: Task, reason: str, *, cancelled: bool = False) -> None:
        if task.lease and task.worker_id:
            self.leases.pop(task.lease, None)
            self.ended[task.lease] = (task.worker_id, reason, cancelled)
            while len(self.ended) > 256:
                self.ended.popitem(last=False)
        task.lease = None

    def _lose(self, task: Task, reason: str) -> None:
        """Take a run back from its worker: queue it again, or fail it after too many losses."""
        self._end(task, "This lease has ended.")
        task.attempts += 1
        self._discard(task)
        if task.attempts >= MAX_ATTEMPTS:
            task.status = "failed"
            task.error = (
                f"Training stopped after its worker was lost {task.attempts} times. "
                f"Last: {reason} Check the training workers, then start the run again."
            )
        else:
            task.status = "queued"
            task.notes.append(
                f"{reason} Waiting for a worker again "
                f"(attempt {task.attempts + 1} of {MAX_ATTEMPTS})."
            )

    def _discard(self, task: Task) -> None:
        for upload in task.uploads.values():
            upload.path.unlink(missing_ok=True)
        task.uploads = {}

    # The training job's side

    def trainer(
        self, recipe: str, config: dict[str, JsonValue], local: Trainer | VolumeTrainer
    ) -> Trainer | VolumeTrainer:
        """A trainer that sends its run to a worker when one can take it, else runs `local`."""
        if isinstance(local, VolumeTrainer):
            return RemoteVolumeTrainer(self, recipe, config, local)
        return RemoteTrainer(self, recipe, config, local)

    def run(
        self,
        recipe: str,
        config: dict[str, JsonValue],
        samples: Iterable[Any],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
        here: Callable[[], dict[str, JsonValue]],
        *,
        volumes: bool,
    ) -> dict[str, JsonValue]:
        with self.changed:
            available = self._candidates(recipe)
        if not available or not isinstance(samples, Sequence):
            # Without registered workers nothing is said: the run is an ordinary local one.
            if self.connected or self.store.list(TrainingWorker):
                training_message(
                    progress, "No connected worker can run this recipe. Training on this server."
                )
            return here()
        task = Task(
            TaskSpec(
                recipe=recipe,
                config=config,
                label_ids=label_ids,
                mode=mode,
                parent_state=parent_state,
                volumes=volumes,
                samples=len(samples),
                artifacts=sorted(stored_files(parent_state)),
                results=sorted(result(recipe).files),
            ),
            samples,
            running_job(),
        )
        training_message(progress, "Queued for a training worker.")
        cancelled = True
        try:
            with self.changed:
                self.tasks.append(task)
            while True:
                with self.changed:
                    if task.status == "leased" and time.monotonic() > task.expires:
                        self._lose(task, f"Worker '{task.worker_name}' stopped responding.")
                    notes = list(task.notes)
                    task.notes.clear()
                    status: str = task.status
                    value = task.progress
                    if status == "queued" and not self._candidates(recipe):
                        self.tasks.remove(task)
                        status = "local"
                for note in notes:
                    training_message(progress, note)
                if status == "done":
                    state = self._store(task)
                    cancelled = False
                    return state
                if status == "failed":
                    cancelled = False
                    raise DomainError(task.error)
                if status == "local":
                    training_message(
                        progress, "No worker is connected for this run. Training on this server."
                    )
                    return here()
                # Ends the wait when the job is cancelled.
                progress(value)
                with self.changed:
                    if not task.notes and task.status == status:
                        self.changed.wait(0.25)
        finally:
            with self.changed:
                if task in self.tasks:
                    self.tasks.remove(task)
                self._end(
                    task,
                    "The job was cancelled." if cancelled else "This run has finished.",
                    cancelled=cancelled,
                )
                self._discard(task)
            shutil.rmtree(self.staging / task.id, ignore_errors=True)

    def _store(self, task: Task) -> dict[str, JsonValue]:
        """Move the checked files into the artifact store under the hashes they were checked at."""
        assert task.state is not None
        for upload in task.uploads.values():
            digest, _, suffix = upload.key.partition(".")
            # Hashed again here, so the stored bytes are the ones that were checked.
            with upload.path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise DomainError("A returned file changed after it was checked.")
            if suffix == "json":
                stored = self.artifacts.put(upload.path.read_bytes(), "json")
            else:
                try:
                    stored = self.artifacts.adopt(upload.path, digest)
                except OSError:
                    # The upload directory is on another filesystem than the store.
                    stored = self.artifacts.put_file(upload.path)
            if stored != upload.key:
                raise DomainError("A returned file changed after it was checked.")
        return task.state


class RemoteTrainer:
    def __init__(self, workers: Workers, recipe: str, config: dict[str, JsonValue], local: Trainer):
        self.workers, self.recipe, self.config, self.local = workers, recipe, config, local

    def train(
        self,
        samples: Iterable[tuple[Image, TrainingMask]],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
    ) -> dict[str, JsonValue]:
        return self.workers.run(
            self.recipe,
            self.config,
            samples,
            label_ids,
            mode,
            parent_state,
            progress,
            lambda: self.local.train(samples, label_ids, mode, parent_state, progress),
            volumes=False,
        )


class RemoteVolumeTrainer:
    def __init__(
        self, workers: Workers, recipe: str, config: dict[str, JsonValue], local: VolumeTrainer
    ):
        self.workers, self.recipe, self.config, self.local = workers, recipe, config, local

    def train_volumes(
        self,
        samples: Iterable[TrainingVolume],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
    ) -> dict[str, JsonValue]:
        return self.workers.run(
            self.recipe,
            self.config,
            samples,
            label_ids,
            mode,
            parent_state,
            progress,
            lambda: self.local.train_volumes(samples, label_ids, mode, parent_state, progress),
            volumes=True,
        )
