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

"""A local durable job ledger with cooperative cancellation and atomic publication."""

import logging
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from pydantic import JsonValue

from monailabel.core.cancellation import cancellable
from monailabel.core.errors import Cancelled, Conflict, DomainError, NotFound
from monailabel.core.models import (
    TERMINAL_STATUSES,
    Asset,
    Job,
    JobLog,
    JobLogPage,
    JobStatus,
    Record,
    User,
)
from monailabel.server.evaluation_sets import EvaluationSets
from monailabel.server.storage import Session, Store

logger = logging.getLogger(__name__)
# The job whose work the current thread runs, for a service that sends that work elsewhere.
_RUNNING: ContextVar[str | None] = ContextVar("monailabel_running_job", default=None)
# A run can be stopped between planning a step and submitting its job.
_LABEL_RUN: ContextVar[tuple[int, Callable[[Session], None] | None] | None] = ContextVar(
    "monailabel_label_run", default=None
)
LOG_LIMIT = 1000
LOGGED_JOBS = {
    "train": "Training",
    "evaluate": "Evaluation",
    "training_report": "Evaluation",
    "batch_annotate": "Batch segmentation",
    "select": "Case selection",
    "second_read": "Second reader",
    "mask_check": "Mask check",
    "label_compare": "Held-out comparison",
}
# One request on one sample, with a person waiting in a viewer or on a workspace page.
# Every other kind is background work that can hold a worker for hours.
INTERACTIVE_JOBS = frozenset(
    {
        "annotate",
        "bounding_box",
        "classify",
        "model_comparison",
        "roi",
        "video_editor",
        "video_find_tracking",
        "video_interactive",
        "video_tracking",
        "viewer",
    }
)


@contextmanager
def label_run(label_id: int, guard: Callable[[Session], None] | None = None) -> Iterator[None]:
    """Jobs submitted inside are kept as started by this label's New label run."""
    token = _LABEL_RUN.set((label_id, guard))
    try:
        yield
    finally:
        _LABEL_RUN.reset(token)


def ended() -> dict[str, object]:
    """What a job is updated with when it ends: the time, beside its last status."""
    return {"finished_at": datetime.now(UTC)}


def running_job() -> str | None:
    return _RUNNING.get()


def _capacity(name: str, default: int, minimum: int) -> int:
    # An empty value, as a Compose file passes for an unset variable, keeps the default.
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    if not value.isdecimal() or int(value) < minimum:
        raise ValueError(f"{name} must be a whole number of at least {minimum}.")
    return int(value)


def lane_capacity() -> tuple[int, int]:
    """The server's background and interactive workers; an invalid setting stops it."""
    return (
        _capacity("MONAILABEL_BACKGROUND_JOBS", 2, 1),
        _capacity("MONAILABEL_INTERACTIVE_JOBS", 2, 0),
    )


class Lanes:
    """Job workers, some reserved for interactive kinds so background jobs never hold them."""

    def __init__(self, background: int, interactive: int = 0):
        self.background = ThreadPoolExecutor(
            max_workers=background, thread_name_prefix="monailabel"
        )
        # Without reserved workers every kind shares the background pool.
        self.interactive = (
            ThreadPoolExecutor(max_workers=interactive, thread_name_prefix="monailabel-interactive")
            if interactive
            else None
        )

    def submit(self, kind: str, run: Callable[..., None], *args: object) -> None:
        reserved = self.interactive if kind in INTERACTIVE_JOBS else None
        (reserved or self.background).submit(run, *args)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        pools = [pool for pool in (self.background, self.interactive) if pool]
        # Close both before waiting, so neither starts queued work while the other drains.
        for pool in pools:
            pool.shutdown(wait=False, cancel_futures=cancel_futures)
        if wait:
            for pool in pools:
                pool.shutdown(wait=True)


def append_log(
    session: Session, job: Job, message: str, level: Literal["info", "error"] = "info"
) -> Job:
    job = job.model_copy(update={"log_count": job.log_count + 1})
    session.insert(
        JobLog(
            project_id=job.project_id,
            job_id=job.id,
            sequence=job.log_count,
            level=level,
            message=message[:4000],
        )
    )
    return job


def _username(session: Session, user_id: str) -> str | None:
    try:
        return session.get(User, user_id).username
    except NotFound:
        return None


@dataclass
class Outcome:
    result: dict[str, JsonValue]
    records: list[Record] = field(default_factory=list)
    # Runs in the transaction that stores the records, to remove what they replace.
    settle: Callable[[Session], None] | None = None


class JobContext:
    def __init__(self, store: Store, job_id: str):
        self.store, self.job_id = store, job_id
        self._own_message: str | None = None

    def waiting(self, reason: str) -> None:
        """Show what the work is queued behind; an empty reason restores the job's message."""
        if not reason and self._own_message is None:
            return
        with self.store.transaction() as session:
            job = session.get(Job, self.job_id)
            if job.status in TERMINAL_STATUSES:
                raise Cancelled()
            if self._own_message is None:
                self._own_message = job.progress_message
            session.update(
                job.model_copy(update={"progress_message": reason[:4000] or self._own_message})
            )
        if not reason:
            self._own_message = None

    def check_cancelled(self) -> None:
        if self.store.get(Job, self.job_id).status in TERMINAL_STATUSES:
            raise Cancelled()

    def progress(self, value: float, message: str | None = None) -> None:
        with self.store.transaction() as session:
            job = session.get(Job, self.job_id)
            if job.status in TERMINAL_STATUSES:
                raise Cancelled()
            session.update(
                job.model_copy(
                    update={
                        "progress": min(0.99, max(0, value)),
                        "progress_message": job.progress_message if message is None else message,
                    }
                )
            )

    def log(self, message: str, level: Literal["info", "error"] = "info") -> None:
        with self.store.transaction() as session:
            job = session.get(Job, self.job_id)
            if job.status in TERMINAL_STATUSES:
                raise Cancelled()
            job = append_log(session, job, message, level)
            session.update(job.model_copy(update={"progress_message": message[:4000]}))


class Jobs:
    def __init__(self, store: Store, workers: int = 2, interactive: int = 0):
        """`interactive` reserves that many more workers for `INTERACTIVE_JOBS`."""
        self.store = store
        self.executor = Lanes(workers, interactive)
        self.interrupt()

    @classmethod
    def from_env(cls, store: Store) -> "Jobs":
        """The server's capacity: a reserved interactive lane beside the background workers."""
        return cls(store, *lane_capacity())

    def interrupt(self) -> None:
        """No job outlives its server process: end every unfinished one."""
        with self.store.transaction() as session:
            for job in session.list(Job):
                if job.status not in TERMINAL_STATUSES:
                    if title := LOGGED_JOBS.get(job.kind):
                        job = append_log(
                            session, job, f"{title} interrupted by server restart.", "error"
                        )
                    session.update(
                        job.model_copy(
                            update={
                                "status": JobStatus.INTERRUPTED,
                                "error": "Server restarted. Submit a new job to retry.",
                            }
                            | ended()
                        )
                    )

    def submit(
        self,
        kind: str,
        project_id: str,
        request: dict[str, JsonValue],
        work: Callable[[JobContext], Outcome],
        key: str | None = None,
        *,
        guard: Callable[[Session], None] | None = None,
        user_id: str | None = None,
    ) -> Job:
        """`user_id` is the account that asked, where the request does not name it."""
        asked = user_id or request.get("user_id")
        with self.store.transaction() as session:
            if key:
                for old in session.list(Job, project_id):
                    if old.idempotency_key == key:
                        if old.kind != kind or old.request != request:
                            raise Conflict(
                                "Idempotency key was already used for a different request."
                            )
                        return old
            if guard:
                guard(session)
            run = _LABEL_RUN.get()
            if run and run[1]:
                run[1](session)
            job = Job(
                project_id=project_id,
                kind=kind,
                request=request,
                idempotency_key=key,
                started_by=_username(session, asked) if isinstance(asked, str) else None,
                label_run=run[0] if run else None,
            )
            session.insert(job)
            if title := LOGGED_JOBS.get(kind):
                job = append_log(session, job, f"{title} queued.")
                session.update(job)
        self.executor.submit(kind, self._run, job.id, work)
        return job

    def _run(self, identifier: str, work: Callable[[JobContext], Outcome]) -> None:
        try:
            with self.store.transaction() as session:
                job = session.get(Job, identifier)
                if job.status in TERMINAL_STATUSES:
                    return
                if title := LOGGED_JOBS.get(job.kind):
                    job = append_log(session, job, f"{title} started.")
                session.update(job.model_copy(update={"status": JobStatus.RUNNING}))
            context = JobContext(self.store, identifier)
            # Inference queued behind a local training run polls this while it waits,
            # and the job shows what it is waiting for.
            running = _RUNNING.set(identifier)
            try:
                with cancellable(context.check_cancelled, context.waiting):
                    outcome = work(context)
            finally:
                _RUNNING.reset(running)
            with self.store.transaction() as session:
                job = session.get(Job, identifier)
                if job.status in TERMINAL_STATUSES:
                    return
                for record in outcome.records:
                    session.insert(record)
                    if isinstance(record, Asset):
                        EvaluationSets.on_import(session, record, is_new=True)
                if outcome.settle:
                    outcome.settle(session)
                if title := LOGGED_JOBS.get(job.kind):
                    suffix = (
                        " Model saved."
                        if job.kind == "train"
                        else " Report saved."
                        if job.kind in {"evaluate", "training_report"}
                        else ""
                    )
                    job = append_log(session, job, f"{title} completed.{suffix}")
                session.update(
                    job.model_copy(
                        update={
                            "status": JobStatus.SUCCEEDED,
                            "progress": 1.0,
                            "result": outcome.result,
                        }
                        | ended()
                    )
                )
        except Cancelled:
            return
        except Exception as exc:
            if not isinstance(exc, DomainError):
                logger.exception("Job %s failed", identifier)
            message = (
                str(exc) if isinstance(exc, DomainError) else "Job failed; inspect server logs."
            )
            with self.store.transaction() as session:
                try:
                    job = session.get(Job, identifier)
                except NotFound:
                    # A cancelled job's project/data may have been deleted while it unwound.
                    return
                if job.status not in TERMINAL_STATUSES:
                    if job.kind in LOGGED_JOBS:
                        job = append_log(session, job, message, "error")
                    session.update(
                        job.model_copy(
                            update={"status": JobStatus.FAILED, "error": message} | ended()
                        )
                    )

    def cancel(self, identifier: str) -> Job:
        with self.store.transaction() as session:
            return self.cancel_job(session, session.get(Job, identifier))

    @staticmethod
    def cancel_job(session: Session, job: Job) -> Job:
        """Cancel a job in the transaction that read it."""
        if job.status not in TERMINAL_STATUSES:
            if title := LOGGED_JOBS.get(job.kind):
                job = append_log(session, job, f"{title} cancelled.")
            job = job.model_copy(update={"status": JobStatus.CANCELLED} | ended())
            session.update(job)
        return job

    def logs(self, identifier: str, after: int = 0, limit: int | None = None) -> JobLogPage:
        limit = limit or LOG_LIMIT
        with self.store.transaction() as session:
            job = session.get(Job, identifier)
            rows = session.connection.execute(
                "SELECT data FROM records WHERE kind='JobLog' AND project_id=? "
                "AND json_extract(data, '$.job_id')=? AND json_extract(data, '$.sequence')>? "
                "ORDER BY json_extract(data, '$.sequence') DESC LIMIT ?",
                (job.project_id, identifier, after, limit),
            )
            return JobLogPage(
                entries=list(reversed([JobLog.model_validate_json(row[0]) for row in rows])),
                next_cursor=job.log_count,
                truncated=after < job.log_count - limit,
                total_lines=job.log_count,
            )

    def download_log(self, identifier: str) -> Iterator[str]:
        # Capture the end once: downloading an active run must still finish.
        job = self.store.get(Job, identifier)
        after = 0
        while True:
            with self.store.transaction() as session:
                rows = session.connection.execute(
                    "SELECT data FROM records WHERE kind='JobLog' AND project_id=? "
                    "AND json_extract(data, '$.job_id')=? "
                    "AND json_extract(data, '$.sequence')>? "
                    "AND json_extract(data, '$.sequence')<=? "
                    "ORDER BY json_extract(data, '$.sequence') LIMIT ?",
                    (job.project_id, identifier, after, job.log_count, LOG_LIMIT),
                )
                entries = [JobLog.model_validate_json(row[0]) for row in rows]
            if not entries:
                return
            for entry in entries:
                after = entry.sequence
                yield f"{entry.created_at.isoformat()} {entry.level.upper()} {entry.message}\n"

    def close(self) -> None:
        # Leave what a restart would: queued jobs never start, and running work stops at
        # its next cancellation check instead of holding the server open until it is done.
        try:
            self.interrupt()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)
