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

"""Case ownership coordinates work without granting access or changing reviews."""

from collections.abc import Callable
from threading import BoundedSemaphore

from fastapi import APIRouter, Depends
from scipy import ndimage  # type: ignore[import-untyped]

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.geometry import label_counts
from monailabel.core.models import (
    Annotation,
    Asset,
    Job,
    Membership,
    Project,
    Role,
    SelectionRequest,
    User,
)
from monailabel.core.work import AssignCases, Assignment, MaskCheck, MaskQuality, SliceFindings
from monailabel.server.access import Principal, Service, authorize
from monailabel.server.learning_data.cases import cases
from monailabel.server.mask_corrections import shape_flags
from monailabel.server.review_units.decisions import sole_submitters
from monailabel.server.selection_pool import pool
from monailabel.server.storage import Session

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


def _own_cases(session: Session, project_id: str) -> Callable[[str, str], bool]:
    """Whether a member would be reviewing a case in which every submission is their own.

    Where the project requires a different reviewer, such a review is not assigned or
    offered, and an assignment that became one is treated as absent until it is replaced.
    """
    blocked = sole_submitters(session, project_id)
    accounts = {m.id: m.user_id for m in session.list(Membership, project_id)} if blocked else {}
    return lambda membership_id, asset_id: accounts.get(membership_id) in blocked.get(asset_id, ())


@router.get("/projects/{project_id}/assignments")
def assignments(project_id: str, user: Principal, service: Service) -> list[Assignment]:
    manager = Role.MANAGER in service.auth.roles(user, project_id)
    with service.store.transaction() as session:
        members = {
            m.id for m in session.list(Membership, project_id) if manager or m.user_id == user.id
        }
        own = _own_cases(session, project_id)
        return [
            item
            for item in session.list(Assignment, project_id)
            if item.membership_id in members
            and not (item.task == "review" and own(item.membership_id, item.asset_id))
        ]


@router.put("/projects/{project_id}/assignments")
def assign_cases(project_id: str, body: AssignCases, service: Service) -> list[Assignment]:
    with service.store.transaction() as session:
        session.get(Project, project_id)
        if body.membership_id is not None:
            member = session.get(Membership, body.membership_id)
            role = Role.ANNOTATOR if body.task == "annotate" else Role.REVIEWER
            if (
                member.project_id != project_id
                or not set(member.roles) & {Role.MANAGER, role}
                or not session.get(User, member.user_id).active
            ):
                raise DomainError("Choose an active project member with the required role.")
        ids = {target.asset_id for target in body.targets}
        if len(ids) != len(body.targets) or not ids <= {a.id for a in cases(session, project_id)}:
            raise DomainError("Select distinct samples from this project.")
        if body.selection_job_id:
            job = session.get(Job, body.selection_job_id)
            if (
                job.project_id != project_id
                or job.kind != "select"
                or job.status != "succeeded"
                or body.task != "annotate"
            ):
                raise Conflict("Choose a completed ranking from this project.")
            options = SelectionRequest.model_validate(
                {k: v for k, v in job.request.items() if k in SelectionRequest.model_fields}
            )
            allowed = pool(session, project_id, options)
            rows = job.result.get("items")
            assert isinstance(rows, list)
            revisions = {
                r["asset_id"]: r.get("revision", 0)
                for r in rows
                if isinstance(r, dict) and isinstance(r.get("asset_id"), str)
            }
            if not ids <= {a.id for a in allowed.assets if revisions.get(a.id) == a.revision}:
                raise Conflict("Ranked work changed. Refresh and rank the remaining cases.")
        own = _own_cases(session, project_id) if body.task == "review" else None
        skipped = {
            asset_id
            for asset_id in ids
            if own and body.membership_id is not None and own(body.membership_id, asset_id)
        }
        if skipped and skipped == ids:
            # The rest of a selection is still assigned; with nothing left, say why.
            raise DomainError(
                "This project requires a different reviewer: "
                f"{session.get(User, member.user_id).username} submitted every selected case. "
                "Choose another reviewer, or ask a manager to turn off "
                "“Require a different reviewer” in the project settings.",
                code="different_reviewer_required",
            )
        previous = {
            item.asset_id: item
            for item in session.list(Assignment, project_id)
            if item.task == body.task
        }
        result = []
        for target in body.targets:
            old = previous.get(target.asset_id)
            # An assignment that is not listed cannot be named by the page replacing it.
            unlisted = bool(old and own and own(old.membership_id, old.asset_id))
            if target.previous_id != (old.id if old and not unlisted else None):
                raise Conflict("An assignment changed. Refresh My Work and try again.")
            if target.asset_id in skipped:
                continue
            if old:
                session.connection.execute(
                    "DELETE FROM records WHERE kind='Assignment' AND id=?", (old.id,)
                )
            if body.membership_id is not None:
                new = Assignment(
                    project_id=project_id,
                    asset_id=target.asset_id,
                    task=body.task,
                    membership_id=body.membership_id,
                )
                session.insert(new)
                result.append(new)
        return result


_quality_slot = BoundedSemaphore(1)


@router.get("/annotations/{annotation_id}/quality")
def mask_quality(annotation_id: str, service: Service) -> MaskQuality:
    """Advisory geometry checks on immutable whole-image revisions, never a verdict."""
    # Component analysis allocates an integer label map as large as the input.
    if not _quality_slot.acquire(timeout=1):
        raise DomainError("Another mask check is running. Try again shortly.", status=429)
    try:
        return _inspect_mask(annotation_id, service)
    finally:
        _quality_slot.release()


def _inspect_mask(annotation_id: str, service: Service) -> MaskQuality:
    annotation = service.store.get(Annotation, annotation_id)
    if annotation.regions:
        raise DomainError("Mask checks require whole-image coverage.")
    project = service.store.get(Project, annotation.project_id)
    mask = service.artifacts.array(annotation.mask_key)
    previous = next(
        (
            a
            for a in service.store.list(Annotation, project.id)
            if a.asset_id == annotation.asset_id
            and a.revision == annotation.revision - 1
            and not a.regions
        ),
        None,
    )
    before = None
    if previous:
        old = service.artifacts.array(previous.mask_key)
        before = label_counts(old)
    checks = []
    counts = label_counts(mask)
    for label in project.labels:
        if not label.id or label.id not in annotation.covered_labels:
            continue
        count = int(counts[label.id])
        prior = (
            int(before[label.id])
            if before is not None and previous and label.id in previous.covered_labels
            else None
        )
        components = int(ndimage.label(mask == label.id)[1]) if count else 0
        flags = []
        if not count:
            flags.append("Empty")
        if components > 1:
            flags.append("Disconnected regions")
        if count >= 0.9 * mask.size:
            flags.append("Covers at least 90% of the image")
        if prior is not None and count != prior:
            if not prior or not count:
                flags.append("Newly present" if count else "No longer present")
            elif max(count, prior) >= 2 * min(count, prior):
                flags.append("Size changed by a factor of two or more")
        checks.append(
            MaskCheck(
                label_id=label.id,
                name=label.name,
                count=count,
                fraction=count / mask.size,
                components=components,
                previous_count=prior,
                flags=flags,
            )
        )
    # What My Work showed for this mask when it was generated: the same function, so the
    # same count for an unchanged mask, and the same cap on the findings of one label.
    slices = shape_flags(
        mask, service.store.get(Asset, annotation.asset_id), [check.label_id for check in checks]
    )
    return MaskQuality(
        annotation_id=annotation.id,
        revision=annotation.revision,
        structures=checks,
        slices=[SliceFindings.model_validate(item) for item in slices],
    )
