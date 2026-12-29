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

"""Resolve the current review target and publish whole-source decisions to its items."""

from collections.abc import Mapping

from monailabel.core.errors import Conflict, DomainError, NotFound
from monailabel.core.models import Annotation, Asset, DecisionRequest, Project, ReviewDecision
from monailabel.core.review_units import ReviewUnit, UnitAnnotation
from monailabel.core.video import TrackAnnotation, VideoAsset
from monailabel.server.review_units.queue import saved_reviews
from monailabel.server.storage import Session

Revision = Annotation | UnitAnnotation | TrackAnnotation


class ViewerDecision(DecisionRequest):
    """A verdict with the decision its reviewer last saw. Older viewer builds omit it."""

    decision_id: str | None = None


def submitters(
    session: Session, revision: Revision, annotations: Mapping[str, Annotation] | None = None
) -> set[str]:
    """The accounts whose submission a revision is.

    That is the account that saved it, whether by hand, from a batch or through the
    assistant. A restored revision also belongs to whoever saved the revision it copies,
    and a region to whoever saved the image revision it was cut from, so handing work
    to another account never lets its author review it.
    """
    owners: set[str] = set()
    seen: set[str] = set()
    item: Revision | None = revision
    while item is not None and item.id not in seen:
        seen.add(item.id)
        if isinstance(item, Annotation):
            owners.add(item.reviewer)
            origin = item.restored_from
        elif isinstance(item, UnitAnnotation):
            owners.add(item.created_by)
            origin = item.source_annotation_id
        else:
            owners.add(item.created_by)
            origin = None
        item = None
        if origin and annotations is not None:
            item = annotations.get(origin)
        elif origin:
            try:
                item = session.get(Annotation, origin)
            except NotFound:
                # A video range comes from a track revision, saved by the same account.
                item = None
    return owners


def check_reviewer(
    session: Session, project_id: str, revision: Revision | None, user_id: str
) -> None:
    """Refuse a decision on the reviewer's own submission where the project asks for another.

    Every service that records a review decision calls this with the revision under
    review, before it saves a correction. ``None`` means the reviewer is deciding on
    work nobody else submitted.
    """
    if not session.get(Project, project_id).different_reviewer_required:
        return
    advice = (
        " Ask another reviewer, or ask a manager to turn off "
        "“Require a different reviewer” in the project settings."
    )
    if revision is None or user_id in submitters(session, revision):
        raise DomainError(
            "This project requires a different reviewer: you cannot record a review "
            "decision on a revision you submitted." + advice,
            code="different_reviewer_required",
            status=403,
        )
    if isinstance(revision, UnitAnnotation):
        return
    # A decision on a whole image or video is copied to its regions and frame ranges,
    # which keep their own submitter when a later revision leaves them unchanged.
    for unit in session.list(ReviewUnit, project_id):
        if (
            unit.asset_id == revision.asset_id
            and unit.annotation_id
            and user_id in submitters(session, session.get(UnitAnnotation, unit.annotation_id))
        ):
            raise DomainError(
                "This project requires a different reviewer: a decision on the whole image "
                f"or video would also apply to {unit.name}, which you submitted. Decide "
                "the other regions or frame ranges separately in Reviews." + advice,
                code="different_reviewer_required",
                status=403,
            )


def current_submitters(session: Session, project_id: str) -> dict[str, set[str]]:
    """The submitters of each revision that is current for an image, video, region or range."""
    annotations = {a.id: a for a in session.list(Annotation, project_id)}
    sources: list[Asset | VideoAsset | ReviewUnit] = [
        *session.list(Asset, project_id),
        *session.list(VideoAsset, project_id),
        *session.list(ReviewUnit, project_id),
    ]
    latest = {source.annotation_id for source in sources}
    revisions: list[Revision] = [
        *annotations.values(),
        *session.list(TrackAnnotation, project_id),
        *session.list(UnitAnnotation, project_id),
    ]
    return {
        revision.id: submitters(session, revision, annotations)
        for revision in revisions
        if revision.id in latest
    }


def own_submissions(session: Session, project_id: str, user_id: str) -> list[str]:
    """Current revisions the account cannot review; empty unless the project asks for another."""
    if not session.get(Project, project_id).different_reviewer_required:
        return []
    return [
        revision
        for revision, owners in current_submitters(session, project_id).items()
        if user_id in owners
    ]


def sole_submitters(session: Session, project_id: str) -> dict[str, set[str]]:
    """For each image or video, the accounts that submitted every revision saved for it.

    That is each of its regions or frame ranges where it has them, otherwise the whole
    source. Such an account has no decision to record there, so a work queue neither
    assigns nor offers it that case. Empty unless the project asks for another reviewer.
    """
    if not session.get(Project, project_id).different_reviewer_required:
        return {}
    owners = current_submitters(session, project_id)
    cases: dict[str, set[str]] = {}
    for item in saved_reviews(session, project_id):
        who = owners.get(item.annotation_id, set())
        cases[item.asset_id] = cases[item.asset_id] & who if item.asset_id in cases else set(who)
    return {asset_id: accounts for asset_id, accounts in cases.items() if accounts}


def check_seen(
    session: Session, project_id: str, annotation_id: str, request: DecisionRequest, user_id: str
) -> None:
    previous = next(
        (
            d
            for d in reversed(session.list(ReviewDecision, project_id))
            if d.annotation_id == annotation_id
        ),
        None,
    )
    if isinstance(request, ViewerDecision) and "decision_id" in request.model_fields_set:
        if (previous.id if previous else None) != request.decision_id:
            raise Conflict("A review decision changed. Refresh reviews and try again.")
    elif (
        request.verdict == "accepted"
        and previous
        and previous.verdict == "changes_requested"
        and previous.reviewer_id != user_id
    ):
        # Without the decision the reviewer saw, never accept over a colleague's request unseen.
        raise Conflict("Another reviewer requested changes. Reload the review before accepting.")


def target(
    session: Session, identifier: str
) -> tuple[Annotation | UnitAnnotation | TrackAnnotation, Asset | ReviewUnit | VideoAsset]:
    try:
        unit_annotation = session.get(UnitAnnotation, identifier)
    except NotFound:
        pass
    else:
        return unit_annotation, session.get(ReviewUnit, unit_annotation.unit_id)
    try:
        annotation = session.get(Annotation, identifier)
    except NotFound:
        video_annotation = session.get(TrackAnnotation, identifier)
        return video_annotation, session.get(VideoAsset, video_annotation.asset_id)
    if annotation.regions is not None:
        raise DomainError("Review each submitted region separately in the review queue.")
    return annotation, session.get(Asset, annotation.asset_id)


def decide_source_units(
    session: Session, project_id: str, asset_id: str, request: DecisionRequest, user_id: str
) -> None:
    for unit in session.list(ReviewUnit, project_id):
        if unit.asset_id == asset_id and unit.annotation_id:
            session.insert(
                ReviewDecision(
                    project_id=project_id,
                    asset_id=asset_id,
                    annotation_id=unit.annotation_id,
                    revision=unit.revision,
                    reviewer_id=user_id,
                    verdict=request.verdict,
                    comment=request.comment,
                )
            )
