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

"""New label going on by itself.

Once a manager starts New label for a label, it takes each next step that it would
otherwise propose, and waits only for the people who review. A step is planned and run
exactly as a manager's confirmation would run it, under the manager who turned this
on, so every guard of a confirmed step holds. Images leave only under a manager's
standing approval of their model and host. A step that failed waits for a manager, and a step is
never taken a second time while nothing has changed.
"""

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Event, Thread
from typing import TYPE_CHECKING

from monailabel.core.errors import Conflict, DomainError, NotFound
from monailabel.core.label_agent import (
    Action,
    Going,
    HostedVision,
    LabelCourse,
    LabelRun,
    LabelStepRequest,
    LabelWork,
    RunLabelStep,
    StepState,
    StepTaken,
)
from monailabel.core.models import TERMINAL_STATUSES, Job, JobStatus, User
from monailabel.server.storage import Session

if TYPE_CHECKING:
    from monailabel.server.label_agent import LabelAgent, Planned

logger = logging.getLogger(__name__)

# The steps New label takes by itself, in the order it proposes them. First annotations
# come after the review: more masks are not made while masks wait for people. It never
# chooses which model is used: the comparison is the last thing it does with a version.
ORDER: tuple[Action, ...] = ("compare", "train", "check")
NAMES: dict[Action, str] = {
    "first": "First annotations",
    "check": "The check with a vision model",
    "train": "Training",
    "compare": "The comparison on held-out cases",
}
ENDED_BADLY = {JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INTERRUPTED}
# As many steps as a label's course keeps.
KEPT = 100
GOES_ON = "New label goes on by itself when they are reviewed."
FREE_AGAIN = "New label goes on by itself when one of these cases is free again."
CONFIRM = "A manager confirms the step in New label to go on."
# Where a failed job points its reader, which a page that links the job leaves out.
SEE_ACTIVITY = "See Activity for details."
NOT_YET = (
    "New label does not go on by itself for this label. A manager confirms each step, or "
    "turns “Go on by itself” on in New label."
)
MANAGER_GONE = (
    "The account that New label went on under no longer manages this project. A manager "
    "turns “Go on by itself” on again in New label."
)
CHECK_NOT_APPROVED = (
    "The check with a vision model is left out, because sending images is not approved "
    "for this label. It is optional. A manager approves it in New label."
)
NEEDS_APPROVAL = (
    "First annotations send images to {}, which needs a manager’s approval. A manager "
    "confirms them in New label, and can approve every later step there too."
)
NO_PROGRESS = "{} ran and left the label where it was."
CONFIRM_SENDS = "Confirm automatic image sharing with the selected vision model and endpoint."
NOTHING_TO_SEND_TO = "No hosted vision model is set up, so there is no host to approve."
SENDER_GONE = (
    "The account that approved sending images no longer manages this project. A manager "
    "approves it again in New label."
)
AFTER_START = (
    "After that New label goes on by itself, round by round until every case has a mask: "
    "it makes the first annotations, waits for the review, trains at {} accepted patient "
    "groups and compares the trained version on held-out cases. It says how that version "
    "scored and does not change which model is used: people choose."
)
AFTER_START_SENDS = "A manager must approve the model and endpoint before images are sent."
AFTER_START_OFF = "“Go on by itself” is off, so every further step waits for a manager."


@dataclass(frozen=True)
class Turn:
    """Where a label that goes on by itself stands, and the step it takes next."""

    state: Going
    sentence: str
    takes: Action | None = None
    # Said beside where the label stands.
    note: str | None = None
    # The step it stands at, where that is not the one it takes.
    at: Action | None = None
    # Why it stopped, without what a manager does about it, and the work that ended
    # badly, when work did.
    reason: str | None = None
    job_id: str | None = None
    # The step it waits at cannot be taken as the project stands: the sentence says what
    # is missing, and a manager has nothing to confirm until that is there.
    blocked: bool = False


def approves(settings: LabelWork, sender: User | None, vision: HostedVision | None) -> bool:
    """A shared gateway does not make different models interchangeable."""
    return bool(
        settings.sends
        and sender is not None
        and vision is not None
        and settings.vision_model_id == vision.id
        and settings.sends_target == vision.target
        and vision.host in settings.sends_to
    )


def held(action: Action, course: LabelCourse | None, ended: dict[str, Job]) -> Turn | None:
    """Why New label does not take this step again by itself, if it does not."""
    taken = course.taken.get(action) if course else None
    if taken is None:
        return None
    job = ended.get(taken.job_id or "")
    name = NAMES[action]
    if job is not None and job.status in ENDED_BADLY:
        if job.status == JobStatus.INTERRUPTED:
            if not taken.again:
                # A restart of the server is no fault of the step: it is started once more.
                return None
            what = reason = f"{name} was interrupted twice by a restart of the server."
        elif job.status == JobStatus.CANCELLED:
            what = reason = f"{name} was cancelled."
        else:
            what = f"{name} failed. {job.error or 'See Activity for its log.'}"
            # The page that shows the reason links the work itself.
            reason = (job.error or f"{name} failed.").removesuffix(SEE_ACTIVITY).strip()
        return Turn(
            "stopped",
            f"{what} New label stopped here. {CONFIRM}",
            at=action,
            reason=reason,
            job_id=job.id,
        )
    if taken.held:
        # Planned again whenever the project changes: it goes on once the reason is gone.
        return Turn(
            "stopped" if taken.ran else "manager",
            f"{taken.held} {CONFIRM}" if taken.ran else taken.held,
            action,
            reason=taken.held if taken.ran else None,
            job_id=taken.job_id if taken.ran else None,
        )
    return None


def turn(
    *,
    steps: Sequence[StepState],
    wanted: set[Action],
    done: str,
    review: str | None,
    busy: Sequence[str],
    waiting: int,
    sends_first: bool,
    destination: str | None,
    approved: bool,
    auto_accept: bool,
    course: LabelCourse | None,
    ended: dict[str, Job],
    in_use: str | None = None,
) -> Turn:
    """What a label that goes on by itself does now.

    `wanted` are the steps New label would propose if each were its turn, `review` is
    the sentence of the masks that wait for people, when any do, and `done` the one for
    a label that nothing waits for. `in_use` says that every case without a mask is held
    by other work, such as a draft that a person has open, when that is all that keeps
    the label from its next first annotations.
    """
    if busy:
        return Turn("working", busy[0])
    states = {step.action: step for step in steps}
    note = None
    for action in ORDER:
        step = states.get(action)
        if step is None or not step.available:
            continue
        # With auto-accept on, the check is how a case is accepted without a person, so
        # it is taken on either route.
        if not (action in wanted or (action == "check" and auto_accept)):
            continue
        if action == "check" and not approved:
            note = CHECK_NOT_APPROVED
            continue
        return held(action, course, ended) or Turn("working", step.sentence, action, note)
    if review:
        return Turn("review", review, note=note)
    first = states.get("first")
    if waiting and first:
        if not first.available:
            if in_use:
                # Nothing here is a manager's to do: the cases are held by people's work.
                return Turn("people", in_use, at="first")
            return Turn("manager", first.sentence, at="first", blocked=True)
        if sends_first and not approved:
            return Turn(
                "manager", NEEDS_APPROVAL.format(destination or "a hosted model"), at="first"
            )
        return held("first", course, ended) or Turn("working", first.sentence, "first")
    return Turn("done", done)


def step_key(planned: "Planned") -> str:
    """What a step would take. The same step with the same key changes nothing twice."""
    preview = planned.preview
    identity = [
        preview.action,
        sorted(preview.asset_ids),
        preview.cases,
        preview.held_out,
        preview.model,
        [model.id for model in planned.facts.versions],
    ]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def course_of(session: Session, project_id: str, label_id: int) -> LabelCourse | None:
    from monailabel.server.label_agent import record_id

    try:
        return session.get(LabelCourse, record_id(project_id, label_id))
    except NotFound:
        return None


def remember(session: Session, work: LabelWork, entry: StepTaken) -> None:
    """Keep a step that New label took by itself, or why it could not take it."""
    from monailabel.server.label_agent import record_id

    # A stop or deletion can win the race with a step returning from submission.
    if session.get(LabelWork, work.id).version != work.version:
        return
    project_id, label_id = work.project_id, work.label_id
    course = course_of(session, project_id, label_id)
    fresh = course is None
    if course is None:
        course = LabelCourse(
            id=record_id(project_id, label_id), project_id=project_id, label_id=label_id
        )
    before = course.taken.get(entry.action)
    if (
        before is not None
        and not entry.ran
        and (before.key, before.held, before.ran) == (entry.key, entry.held, entry.ran)
    ):
        # Said already. Writing it again would only look like a change of the project.
        return
    # A step is listed once, when it is run: not when it is held, before or after.
    history = [*course.history, entry][-KEPT:] if entry.ran and not entry.held else course.history
    course = course.model_copy(
        update={"taken": course.taken | {entry.action: entry}, "history": history}
    )
    if fresh:
        session.insert(course)
    else:
        session.update(course)


def forget(session: Session, project_id: str, label_id: int, action: Action) -> None:
    """A manager confirmed the step: whatever stopped New label there no longer does."""
    course = course_of(session, project_id, label_id)
    if course is None or action not in course.taken:
        return
    left = {key: value for key, value in course.taken.items() if key != action}
    session.update(course.model_copy(update={"taken": left}))


class Continuation:
    """Looks at every started label that goes on by itself, and takes its next step."""

    def __init__(self, agent: "LabelAgent", interval: float = 3.0):
        self.agent, self.store, self.interval = agent, agent.store, interval
        # By label: the project's change counter at the last look, and the job that was
        # under way then. A look is skipped while neither has moved.
        self._seen: dict[str, int] = {}
        self._working: dict[str, str] = {}
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = Thread(target=self._loop, name="new-label", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception:
                # Whatever a look meets, the server and the next look go on.
                logger.exception("New label could not look at its labels")

    def tick(self) -> list[LabelRun]:
        """One look at every label that goes on by itself. Returns the steps it took."""
        runs: list[LabelRun] = []
        for work in self.store.list(LabelWork):
            if self._stop.is_set():
                break
            if work.paused or not (work.learner_id and work.continues and work.continues_by):
                continue
            try:
                if job_id := self._working.get(work.id):
                    # Its own work is under way: nothing to decide until that ends, however
                    # often its progress changes the project's counter.
                    if self.store.get(Job, job_id).status not in TERMINAL_STATUSES:
                        continue
                    del self._working[work.id]
                before = self.store.change_version(work.project_id)
                if self._seen.get(work.id) == before:
                    continue
                run = self.advance(work.project_id, work.label_id)
                self._seen[work.id] = before
                if run is not None:
                    runs.append(run)
            except NotFound:
                # The label, its project or a job was deleted meanwhile.
                self._working.pop(work.id, None)
            except Exception:
                logger.exception("New label could not go on with label %s", work.id)
                self._seen[work.id] = self.store.change_version(work.project_id)
        return runs

    def advance(self, project_id: str, label_id: int) -> LabelRun | None:
        """Take the next step of one label, if it is one New label takes by itself now."""
        from monailabel.server.label_agent import record_id

        agent = self.agent
        try:
            work = self.store.get(LabelWork, record_id(project_id, label_id))
        except NotFound:
            return None
        if work.paused or not (work.learner_id and work.continues and work.continues_by):
            return None
        user_id = work.continues_by
        status = agent.status(project_id, label_id, user_id)
        going = status.agent
        if going is None or not going.on or status.settings.version != work.version:
            return None
        if going.job is not None:
            self._working[work.id] = going.job.id
        action = going.takes
        if action is None:
            return None
        request = LabelStepRequest(action=action)
        try:
            planned = agent.plan(project_id, label_id, request, user_id)
        except Conflict:
            return None
        except DomainError as error:
            if error.status in (401, 403, 404):
                raise
            self._hold(work, action, going.by, "", str(error))
            return None
        preview, facts = planned.preview, planned.facts
        if facts.settings.version != work.version:
            return None
        key = step_key(planned)
        if preview.blocker:
            self._hold(work, action, going.by, key, preview.blocker)
            return None
        if preview.remote and (
            not approves(facts.settings, facts.sender, preview.vision)
            or not set(preview.destinations) <= set(facts.settings.sends_to)
        ):
            # Where the label stands already says that a manager's approval is missing.
            return None
        taken = facts.course.taken.get(action) if facts.course else None
        again = False
        if taken is not None and taken.ran:
            job = facts.ended.get(taken.job_id or "")
            if job is not None and job.status in ENDED_BADLY:
                if job.status != JobStatus.INTERRUPTED or taken.again:
                    return None
                again = True
            elif taken.key == key:
                if not taken.held:
                    with self.store.transaction() as session:
                        remember(
                            session,
                            work,
                            taken.model_copy(update={"held": NO_PROGRESS.format(NAMES[action])}),
                        )
                return None
        try:
            run = agent.run(
                project_id,
                label_id,
                RunLabelStep(
                    request=request,
                    fingerprint=preview.fingerprint,
                    project_version=preview.project_version,
                    allow_remote=preview.remote,
                ),
                user_id,
                by_itself=True,
            )
        except Conflict:
            # Something changed while the step was planned. The next look plans it again.
            return None
        except DomainError as error:
            if error.status in (401, 403, 404):
                raise
            self._hold(work, action, going.by, key, str(error))
            return None
        with self.store.transaction() as session:
            remember(
                session,
                work,
                StepTaken(
                    action=action,
                    at=datetime.now(UTC),
                    by=going.by or "",
                    job_id=run.job_id,
                    key=key,
                    again=again,
                ),
            )
        if run.job_id:
            self._working[work.id] = run.job_id
        logger.info("New label took the step %s for label %s", action, work.id)
        return run

    def _hold(self, work: LabelWork, action: Action, by: str | None, key: str, why: str) -> None:
        with self.store.transaction() as session:
            remember(
                session,
                work,
                StepTaken(
                    action=action,
                    at=datetime.now(UTC),
                    by=by or "",
                    key=key,
                    held=why,
                    ran=False,
                ),
            )
