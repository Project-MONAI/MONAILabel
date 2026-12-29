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

"""Batch inference with per-case publication and pending human review."""

import logging

from pydantic import JsonValue

from monailabel.core.errors import Cancelled, Conflict, DomainError
from monailabel.core.inspection import MaskOperation, ReadingPair
from monailabel.core.models import (
    TERMINAL_STATUSES,
    AnnotateRequest,
    Annotation,
    Asset,
    BatchAnnotateRequest,
    Job,
    JobStatus,
    Membership,
    Project,
    Proposal,
    SelectionRequest,
    Split,
)
from monailabel.core.text import counted
from monailabel.core.work import Assignment, SubmitGeneratedMasks
from monailabel.server.annotation import Annotations
from monailabel.server.evaluation_sets import reserved
from monailabel.server.first_annotation import FirstAnnotations, Halted
from monailabel.server.jobs import JobContext, Jobs, Outcome
from monailabel.server.mask_operations import inspect
from monailabel.server.selection import SelectionPlan
from monailabel.server.selection_pool import pool
from monailabel.server.storage import Session, Store, referenced_assets

logger = logging.getLogger(__name__)


def candidates(
    session: Session,
    project_id: str,
    *,
    current_job_id: str | None = None,
    user_id: str | None = None,
) -> list[Asset]:
    """Unannotated cases that `user_id` may fill without overtaking a colleague's work."""
    from monailabel.server.drafts import MaskDraft

    groups, images = reserved(session, project_id)
    assets = session.list(Asset, project_id)
    for asset in assets:
        if asset.split == Split.VALIDATION:
            groups.add(asset.group_id)
            images.add(asset.image_key)
    busy = {
        p.asset_id
        for p in session.list(Proposal, project_id)
        if p.status == "pending" and not p.editor_owner_id
    }
    busy.update(
        p.asset_id
        for p in session.list(ReadingPair, project_id)
        if not p.cancelled and not p.annotation_id
    )
    # A private draft or a case assigned to someone else is work in progress.
    busy.update(d.asset_id for d in session.list(MaskDraft, project_id))
    own = {m.id for m in session.list(Membership, project_id) if m.user_id == user_id}
    busy.update(
        a.asset_id
        for a in session.list(Assignment, project_id)
        if a.task == "annotate" and a.membership_id not in own
    )
    for job in session.list(Job, project_id):
        if (
            job.id != current_job_id
            and job.status not in TERMINAL_STATUSES
            and job.kind in {"annotate", "batch_annotate"}
        ):
            busy.update(referenced_assets(job.request))
    return [
        a
        for a in assets
        if a.split != Split.VALIDATION
        and a.group_id not in groups
        and a.image_key not in images
        and a.annotation_id is None
        and a.id not in busy
        # A whole slide is annotated by region, never as one image.
        and a.slide is None
    ]


def generated_masks(session: Session, project_id: str, user_id: str) -> dict[str, Proposal]:
    """Only current whole-case outputs of completed preparation work can be submitted."""
    outputs: set[str] = set()
    for job in session.list(Job, project_id):
        if (
            job.kind != "batch_annotate"
            or job.status not in TERMINAL_STATUSES
            or not job.request.get("plan")
        ):
            continue
        checks = job.result.get("checks")
        if isinstance(checks, list):
            for check in checks:
                if isinstance(check, dict) and isinstance(pid := check.get("proposal_id"), str):
                    outputs.add(pid)
    proposals = session.list(Proposal, project_id)
    for p in proposals:
        # A corrected mask stands where the generated mask it was made from stood. It is
        # listed after that mask, so a correction of a correction is found as well.
        if p.corrected_from in outputs:
            outputs.add(p.id)
    pending = {
        p.id: p
        for p in proposals
        if p.id in outputs
        and p.status == "pending"
        and not p.editor_owner_id
        and not p.slice
        and not p.volume_plane
        and not p.image_region
    }
    if not pending:
        return {}
    ready = pool(
        session,
        project_id,
        SelectionRequest(),
        preparer_id=user_id,
        selected_proposals=frozenset(pending),
    )
    revisions = {a.id: a.revision for a in ready.assets}
    return {pid: p for pid, p in pending.items() if revisions.get(p.asset_id) == p.base_revision}


def submit_mask(session: Session, asset: Asset, proposal: Proposal, user_id: str) -> Annotation:
    annotation = Annotation(
        project_id=asset.project_id,
        asset_id=asset.id,
        revision=asset.revision + 1,
        mask_key=proposal.mask_key,
        covered_labels=[0, *proposal.label_ids],
        reviewer=user_id,
        proposal_id=proposal.id,
    )
    session.insert(annotation)
    session.update(
        asset.model_copy(update={"revision": annotation.revision, "annotation_id": annotation.id})
    )
    # The mask was applied. Its annotation still needs a separate review decision.
    session.update(proposal.model_copy(update={"status": "accepted"}))
    return annotation


class CaseContext(JobContext):
    def __init__(self, parent: JobContext, index: int, total: int, name: str):
        super().__init__(parent.store, parent.job_id)
        self.index, self.total, self.name = index, total, name

    def progress(self, value: float, message: str | None = None) -> None:
        super().progress(
            (self.index + value) / self.total,
            f"Image {self.index + 1} of {self.total} · {self.name}"
            + (f" · {message}" if message else ""),
        )


class BatchAnnotations:
    def __init__(self, store: Store, annotations: Annotations, jobs: Jobs):
        self.store, self.annotations, self.jobs = store, annotations, jobs
        self.first = FirstAnnotations(store, annotations.artifacts, annotations.models)

    def submit_generated(
        self, project_id: str, body: SubmitGeneratedMasks, user_id: str
    ) -> list[str]:
        """Commit the confirmed selection together, without rerunning a model."""
        from monailabel.server.drafts import MaskDraft, resolve_prepared

        with self.store.transaction() as session:
            project = session.get(Project, project_id)
            if project.version != body.project_version:
                raise Conflict("The project changed. Check the labels and confirm again.")
            pending = generated_masks(session, project_id, user_id)
            labels = {label.id for label in project.labels if label.id}
            seen: set[str] = set()
            submitted: list[str] = []
            drafts = {
                d.proposal_id: d
                for d in session.list(MaskDraft, project_id)
                if d.user_id == user_id and d.mode == "annotation" and d.proposal_id
            }
            for target in body.targets:
                proposal = pending.get(target.proposal_id)
                if (
                    not proposal
                    or proposal.asset_id in seen
                    or not set(proposal.label_ids) <= labels
                ):
                    raise Conflict(
                        "A mask or case changed. Refresh My Work and check your selection."
                    )
                asset = session.get(Asset, proposal.asset_id)
                copy = drafts.get(proposal.id)
                if (copy.id if copy else None) != target.draft_id or (
                    copy
                    and not resolve_prepared(session, self.annotations.artifacts, copy).prepared
                ):
                    raise Conflict(
                        "A saved edit changed this selection. Reopen the case to inspect it."
                    )
                if copy:
                    # A matching, unedited copy is now represented by the submitted revision.
                    session.connection.execute(
                        "DELETE FROM records WHERE kind='MaskDraft' AND id=?", (copy.id,)
                    )
                seen.add(asset.id)
                submitted.append(submit_mask(session, asset, proposal, user_id).id)
            return submitted

    def start(
        self,
        project_id: str,
        request: BatchAnnotateRequest,
        user_id: str,
        *,
        prepared: SelectionPlan | None = None,
        key: str | None = None,
    ) -> Job:
        if prepared:
            assets = prepared.source.assets
        else:
            with self.store.transaction() as session:
                assets = candidates(session, project_id, user_id=user_id)[: request.limit]
        if not assets:
            raise DomainError(
                "No unannotated images are available. Remaining images may be evaluation-only, "
                "assigned to someone else or have a draft in progress."
            )
        # A first annotation was validated with its plan; its cases share one tally of
        # what the run sends, which starts with the job.
        first = prepared.first if prepared else None
        # Validate every case/model before starting any inference. Reuse the single-image path.
        operations = (
            []
            if first
            else [
                self.annotations.prepare(
                    asset.id,
                    AnnotateRequest(
                        model_id=request.model_id,
                        label_ids=request.label_ids,
                        prompt=request.prompt,
                    ),
                )
                for asset in assets
            ]
        )
        asset_ids = [a.id for a in assets]

        def guard(session: Session) -> None:
            if prepared:
                prepared.guard(session)
            eligible = {a.id: a for a in candidates(session, project_id, user_id=user_id)}
            if any(a.id not in eligible or eligible[a.id].revision != a.revision for a in assets):
                raise Conflict("The available images changed. Retry the batch request.")

        def work(context: JobContext) -> Outcome:
            result: dict[str, JsonValue] = {
                "asset_ids": [],
                "proposal_ids": [],
                "annotation_ids": [],
                "failed": [],
                "selected_count": len(assets),
                "requested_count": request.limit,
                "submit_for_review": request.submit_for_review,
            }
            checks: list[JsonValue] = []
            if prepared:
                result["checks"] = checks
            tally = self.first.run(first, context.job_id, result) if first else None
            halted = ""
            for index, asset in enumerate(assets):
                case = CaseContext(context, index, len(assets), asset.name)
                case.progress(0)
                context.log(
                    f"Image {index + 1} of {len(assets)} · {asset.name}: segmentation started."
                )
                try:
                    if prepared and first and tally:
                        proposal = self.first.proposal(first, prepared.project, asset, tally, case)
                    else:
                        outcome = operations[index](case)
                        proposal = next(r for r in outcome.records if isinstance(r, Proposal))
                    findings: list[JsonValue] = []
                    if prepared:
                        mask = self.annotations.artifacts.array(proposal.mask_key)
                        for label in proposal.label_ids:
                            case.check_cancelled()
                            report = inspect(
                                mask,
                                MaskOperation(
                                    base_revision=asset.revision,
                                    operation="check",
                                    label_id=label,
                                    last=asset.spatial_shape[2] - 1 if mask.ndim == 3 else 0,
                                ),
                            )
                            if report:
                                findings.append(
                                    {
                                        "label_id": label,
                                        "findings": [f.model_dump(mode="json") for f in report[:5]],
                                        "count": len(report),
                                    }
                                )
                    with self.store.transaction() as session:
                        job = session.get(Job, context.job_id)
                        if job.status == JobStatus.CANCELLED:
                            raise Cancelled()
                        current = session.get(Asset, asset.id)
                        eligible = {
                            a.id
                            for a in candidates(
                                session, project_id, current_job_id=job.id, user_id=user_id
                            )
                        }
                        if current.revision != proposal.base_revision or current.id not in eligible:
                            raise Conflict(
                                "Image changed during segmentation; no annotation saved."
                            )
                        if prepared:
                            ready = pool(
                                session,
                                project_id,
                                prepared.request.options,
                                current_job_id=job.id,
                                preparer_id=prepared.preparer_id,
                            )
                            if asset.id not in ready.groups:
                                raise Conflict("Work started on this case. Skipping the proposal.")
                            check: dict[str, JsonValue] = {
                                "asset_id": asset.id,
                                "revision": asset.revision,
                                "proposal_id": proposal.id,
                                "issues": findings,
                            }
                            if proposal.first:
                                # How a hosted vision model helped make this mask.
                                check["first"] = proposal.first.model_dump(mode="json")
                            checks.append(check)
                        session.insert(proposal)
                        if request.submit_for_review:
                            annotation = submit_mask(session, current, proposal, user_id)
                            ids = result["annotation_ids"]
                            assert isinstance(ids, list)
                            ids.append(annotation.id)
                        for key, value in (
                            ("asset_ids", asset.id),
                            ("proposal_ids", proposal.id),
                        ):
                            ids = result[key]
                            assert isinstance(ids, list)
                            ids.append(value)
                        session.update(job.model_copy(update={"result": result}))
                    saved = (
                        "submitted for pending review"
                        if request.submit_for_review
                        else "proposal saved"
                    )
                    context.log(f"{asset.name}: segmentation completed; {saved}.")
                except Cancelled:
                    raise
                except Exception as exc:
                    if not isinstance(exc, DomainError):
                        logger.exception("Batch segmentation failed for %s", asset.id)
                    failures = result["failed"]
                    assert isinstance(failures, list)
                    error = (
                        str(exc)
                        if isinstance(exc, DomainError)
                        else "Segmentation failed; inspect server logs."
                    )
                    failures.append(
                        {
                            "asset_id": asset.id,
                            "name": asset.name,
                            "error": error,
                        }
                    )
                    with self.store.transaction() as session:
                        job = session.get(Job, context.job_id)
                        session.update(job.model_copy(update={"result": result}))
                    context.log(f"{asset.name}: {error}", "error")
                    if isinstance(exc, Halted):
                        halted = error
                        break
                case.progress(1)
            if halted:
                # The masks of the cases that were finished stay; nothing more is sent.
                finished = result["asset_ids"]
                assert isinstance(finished, list)
                raise DomainError(
                    f"{halted} The run stopped and sent no more images. "
                    f"{len(finished)} of {counted(len(assets), 'case')} "
                    f"{'has' if len(assets) == 1 else 'have'} a generated mask."
                )
            if not result["asset_ids"]:
                raise DomainError(
                    "Segmentation failed for every selected image. See Activity for details."
                )
            completed = result["asset_ids"]
            failed = result["failed"]
            assert isinstance(completed, list) and isinstance(failed, list)
            context.log(
                f"Finished: {counted(len(completed), 'image')} segmented; {len(failed)} failed."
            )
            return Outcome(result)

        return self.jobs.submit(
            "batch_annotate",
            project_id,
            request.model_dump(mode="json")
            | {"asset_ids": asset_ids, "user_id": user_id}
            | (
                {
                    "plan": prepared.preview.model_dump(mode="json"),
                    "model_versions": {m.id: m.version for m in prepared.models}
                    | (
                        {first.segmenter.id: first.segmenter.version}
                        if first and first.segmenter
                        else {}
                    ),
                }
                if prepared
                else {}
            ),
            work,
            key,
            guard=guard,
        )
