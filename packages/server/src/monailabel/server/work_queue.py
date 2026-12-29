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

"""The work that waits for one account, in the order My Work and Reviews show it.

The web page derives the same lists from the project records in ``static/work.js``
and ``static/review-items.js``; a test keeps the two in agreement.
"""

from collections.abc import Callable
from dataclasses import dataclass

from monailabel.core.inspection import ReadingPair
from monailabel.core.models import Asset, Membership, ReviewDecision
from monailabel.core.review_units import ReviewUnit
from monailabel.core.video import VideoAsset
from monailabel.core.work import Assignment, Task
from monailabel.server.batch_annotation import generated_masks
from monailabel.server.review_units.decisions import own_submissions, sole_submitters
from monailabel.server.review_units.queue import saved_reviews
from monailabel.server.storage import Session

Source = Asset | VideoAsset
# A sample is as far along as its least reviewed region or frame range.
ORDER = ("changes_requested", "pending", "unannotated", "accepted")


@dataclass(frozen=True)
class Waiting:
    """One row of work: a sample to annotate, or a revision to review."""

    source: Source
    task: Task
    status: str
    assigned: bool
    annotation_id: str | None = None
    unit: ReviewUnit | None = None
    # Unset for work that is done or not offered: it only keeps its place in the order.
    ready: bool = True

    @property
    def key(self) -> tuple[str, str | None]:
        return self.source.id, self.unit.id if self.unit else None


def _statuses(
    session: Session, project_id: str
) -> tuple[Callable[[Source], str], Callable[[str | None], str]]:
    """The status the pages show for a sample, and for one saved revision."""
    # Later decisions replace earlier ones for the same revision.
    verdicts = {d.annotation_id: d.verdict for d in session.list(ReviewDecision, project_id)}
    units: dict[str, list[ReviewUnit]] = {}
    for unit in session.list(ReviewUnit, project_id):
        units.setdefault(unit.asset_id, []).append(unit)

    def revision(annotation_id: str | None) -> str:
        return verdicts.get(annotation_id, "pending") if annotation_id else "unannotated"

    def sample(source: Source) -> str:
        found = [revision(unit.annotation_id) for unit in units.get(source.id, [])] or [
            revision(source.annotation_id)
        ]
        return next(name for name in ORDER if name in found)

    return sample, revision


def samples(session: Session, project_id: str) -> list[Source]:
    """Images and videos in the order of the Datasets page."""
    sources: list[Source] = [
        *session.list(Asset, project_id),
        *session.list(VideoAsset, project_id),
    ]
    # Stable: an image and a video imported at the same instant keep this order.
    return sorted(sources, key=lambda source: source.created_at)


def waiting(session: Session, project_id: str, user_id: str, task: Task) -> list[Waiting]:
    """Work of one kind that is ready for the account: its assignments, then unassigned work.

    Work assigned to another member is theirs. A sample with open independent readings,
    with a generated mask waiting in My Work, or that another account is editing is not
    offered for annotation; a revision the account may not decide is not offered for review.
    """
    return [row for row in places(session, project_id, user_id, task) if row.ready]


def places(session: Session, project_id: str, user_id: str, task: Task) -> list[Waiting]:
    """Every sample or revision of one kind in the order `waiting` takes its rows from.

    The account's assignments come first, then the rest as Datasets or Reviews list it.
    Work that is done, or is not offered to the account, keeps its place there, so what
    follows a sample can be found after it was submitted or decided.
    """
    sources = {source.id: source for source in samples(session, project_id)}
    status, revision_status = _statuses(session, project_id)
    members = {m.id for m in session.list(Membership, project_id) if m.user_id == user_id}
    blocked = sole_submitters(session, project_id)
    accounts = {m.id: m.user_id for m in session.list(Membership, project_id)} if blocked else {}
    assignments = [
        item
        for item in session.list(Assignment, project_id)
        if item.task == task
        # A review assignment of a case its reviewer submitted alone counts as absent.
        and not (
            task == "review" and accounts.get(item.membership_id) in blocked.get(item.asset_id, ())
        )
    ]
    assigned = {item.asset_id for item in assignments}
    # In the order of the assignments; a sample has one assignment for a task at most.
    mine = dict.fromkeys(item.asset_id for item in assignments if item.membership_id in members)
    reading = {
        pair.asset_id
        for pair in session.list(ReadingPair, project_id)
        if not pair.cancelled and not pair.annotation_id
    }
    result: list[Waiting] = []
    if task == "review":
        own = set(own_submissions(session, project_id, user_id))
        units = {unit.id: unit for unit in session.list(ReviewUnit, project_id)}
        saved: dict[str, list[Waiting]] = {}
        for item in saved_reviews(session, project_id):
            state = revision_status(item.annotation_id)
            # An assignment with open readings waits for them; another member's is theirs.
            held = item.asset_id in (reading if item.asset_id in mine else assigned)
            saved.setdefault(item.asset_id, []).append(
                Waiting(
                    sources[item.asset_id],
                    task,
                    state,
                    item.asset_id in mine,
                    item.annotation_id,
                    units[item.unit_id] if item.unit_id else None,
                    state == "pending" and item.annotation_id not in own and not held,
                )
            )
        for asset_id in (*mine, *(asset_id for asset_id in saved if asset_id not in mine)):
            result.extend(saved.get(asset_id, []))
        return result

    from monailabel.server.drafts import MaskDraft

    queued = {p.asset_id for p in generated_masks(session, project_id, user_id).values()}
    editing = {
        draft.asset_id
        for draft in session.list(MaskDraft, project_id)
        if draft.user_id != user_id
        and draft.mode == "annotation"
        and draft.asset_id in sources
        and draft.base_revision == sources[draft.asset_id].revision
    }

    def ready(source: Source) -> bool:
        return (
            source.id not in reading
            and source.id not in queued
            and status(source) in {"unannotated", "changes_requested"}
        )

    for source in map(sources.get, mine):
        if source:
            result.append(
                Waiting(
                    source, task, status(source), True, source.annotation_id, ready=ready(source)
                )
            )
    for source in sources.values():
        if source.id not in mine:
            offered = source.id not in assigned and source.id not in editing and ready(source)
            result.append(
                Waiting(source, task, status(source), False, source.annotation_id, ready=offered)
            )
    return result


def following(
    rows: list[Waiting], current: str | None, current_unit: str | None
) -> tuple[Waiting | None, int]:
    """The row that waits after the open one, wrapping around, and how many wait besides it.

    `rows` are the `places` of the queue. Without a unit the whole open sample is passed
    over, with one only that region or frame range. Skipping a sample that still waits
    therefore moves on, not back, and so does submitting or deciding one: a skipped
    sample returns after the rest.
    """

    def is_current(row: Waiting) -> bool:
        if current is None or row.source.id != current:
            return False
        # A row without a unit is the whole sample, whatever unit is named with it.
        return current_unit is None or row.unit is None or row.unit.id == current_unit

    position = max(
        (index for index, row in enumerate(rows) if row.ready and is_current(row)), default=None
    )
    if position is None:
        # The open sample, region or range was just finished and no longer waits. The
        # rest of its sample comes first, then the work after its place in the order. A
        # sample without a place is followed by the top of the queue.
        position = next(
            (index - 1 for index, row in enumerate(rows) if row.source.id == current), -1
        )
    others = [
        row
        for row in rows[position + 1 :] + rows[: position + 1]
        if row.ready and not is_current(row)
    ]
    return (others[0], len(others) - 1) if others else (None, 0)
