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

"""A vision model's advice on generated masks.

The advice is kept in the job that asked for it. It is never a review decision: it
changes no mask, proposal or revision, nor what is trained on, exported or evaluated.

A person can ask in the same check that a local model draws the flagged slices again.
A case whose slices changed gets a new generated mask in place of the checked one, for a
person to inspect and submit like any other. Nothing submitted or reviewed is touched.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NoReturn

import httpx
import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from monailabel.core.errors import Cancelled, Conflict, DomainError, NotFound
from monailabel.core.label_work import (
    CheckedSlice,
    MaskCheckPlan,
    MaskCheckRequest,
    RunMaskCheck,
    SliceAdvice,
    SliceCorrection,
    Unanswered,
)
from monailabel.core.models import (
    TERMINAL_STATUSES,
    Asset,
    Job,
    ModelRecord,
    Project,
    Proposal,
    RegionProposal,
)
from monailabel.core.ports import MaskSlice
from monailabel.core.text import counted
from monailabel.core.video import VideoTrackingProposal
from monailabel.providers.remote import parse_config
from monailabel.server import mask_corrections as corrections
from monailabel.server.batch_annotation import generated_masks
from monailabel.server.jobs import JobContext, Jobs, Outcome
from monailabel.server.models import Models
from monailabel.server.selection import remote_model
from monailabel.server.slice_views import Case, areas, choose, ends
from monailabel.server.storage import Artifacts, Session, Store

# One request carries one image: the plain picture beside the same picture annotated.
IMAGES_PER_SLICE = 1
# One check never sends more requests than this, whatever is selected. A slice that a
# correction may change counts twice: it is sent again for its second look.
MAX_SLICES = 1000
# A slice that a service does not answer needs a person's look, and the check goes on.
# After this many in a row the service is taken to be down, and no more images are sent.
UNANSWERED_IN_A_ROW = 3
UNANSWERED = "The model did not answer."
EDITED = "Saved edits are not checked. The check reads the generated mask."
NO_MODEL = (
    "No hosted vision model is set up. A manager can add one under Models → Add model → "
    "Use a hosted vision model."
)
UNSUPPORTED = "A mask check reads 2D images and volumes. Whole slides and video are not checked."
UNREADABLE = "A mask check reads grayscale or RGB images with a mask of the same size."
CHANGED = "A mask or case changed. Refresh My Work and check your selection."
PLAN_CHANGED = "The plan changed. Review the current cases and prediction count."
UNCONFIRMED = "Confirm remote processing before sending images to these models."

Picture = tuple[int, int | None]


@dataclass(frozen=True)
class Target:
    proposal: Proposal
    asset: Asset
    # Label and K slice of every picture, in the order they are sent. A 2D image has no slice.
    pictures: tuple[Picture, ...] = ()
    # By label, the first and last slices of a volume, which a person is asked to look at.
    ends: tuple[tuple[int, tuple[int, ...]], ...] = ()

    @property
    def correctable(self) -> frozenset[Picture]:
        """The pictures a correction may change. The ends of a label stay for a person.

        These are the ends as generated. A check that corrects holds back more once it
        knows which slices the reviewer called absent.
        """
        last = {(label_id, index) for label_id, slices in self.ends for index in slices}
        return frozenset(picture for picture in self.pictures if picture not in last)

    @property
    def identity(self) -> tuple[str, str, str, int, str]:
        return (
            self.proposal.id,
            self.proposal.mask_key,
            self.asset.id,
            self.asset.revision,
            self.asset.image_key,
        )


@dataclass(frozen=True)
class CheckPlan:
    project: Project
    request: MaskCheckRequest
    model: ModelRecord
    targets: list[Target]
    preview: MaskCheckPlan
    # The local model that draws flagged slices again, when the person asked for that.
    corrector: ModelRecord | None = None


@dataclass
class Tally:
    """What a check has sent and heard so far, in the shape its job keeps."""

    plan: MaskCheckPlan
    # The provider's own name for the model, as its service is asked for it.
    model_ref: str
    cases: int = 0
    slices: int = 0
    answered: int = 0
    # Corrected slices that were sent again for their second look.
    second: int = 0
    checks: list[dict[str, JsonValue]] = field(default_factory=list)
    skipped: list[dict[str, JsonValue]] = field(default_factory=list)

    def result(self) -> dict[str, JsonValue]:
        correcting = self.plan.corrector_id is not None
        return {
            # What left the server, without anything that names a case.
            "sent": {
                "purpose": "mask_check",
                "model_id": self.plan.model_id,
                "model": self.plan.model,
                "model_ref": self.model_ref,
                "destination": self.plan.destination,
                "cases": self.cases,
                "slices": self.slices,
                "images": IMAGES_PER_SLICE * (self.slices + self.second),
                **({"second": self.second} if correcting else {}),
            },
            "planned": self.plan.slices,
            "answered": self.answered,
            "checks": [dict(check) for check in self.checks],
            "skipped": [*self.skipped],
            # The local model that drew flagged slices again. It ran on this server.
            **(
                {"correction": {"model_id": self.plan.corrector_id, "model": self.plan.corrector}}
                if correcting
                else {}
            ),
        }


def _whole(value: JsonValue) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def flagged(session: Session, project_id: str) -> dict[str, dict[int, list[int]]]:
    """Slices that the shape checks flagged, by proposal and label.

    A generated mask is checked when it is made, and a corrected mask when it is kept.
    """
    result: dict[str, dict[int, list[int]]] = {}
    for job in session.list(Job, project_id):
        checks = job.result.get("checks") if job.kind in {"batch_annotate", "mask_check"} else None
        for check in checks if isinstance(checks, list) else []:
            if isinstance(check, dict) and job.kind == "mask_check":
                check = check.get("correction")
            if not isinstance(check, dict):
                continue
            proposal_id, issues = check.get("proposal_id"), check.get("issues")
            if not isinstance(proposal_id, str) or not isinstance(issues, list):
                continue
            for issue in issues:
                if not isinstance(issue, dict):
                    continue
                label, findings = _whole(issue.get("label_id")), issue.get("findings")
                if label is None or not isinstance(findings, list):
                    continue
                result.setdefault(proposal_id, {}).setdefault(label, []).extend(
                    index
                    for finding in findings
                    if isinstance(finding, dict)
                    and (index := _whole(finding.get("index"))) is not None
                )
    return result


class MaskChecks:
    def __init__(self, store: Store, artifacts: Artifacts, models: Models, jobs: Jobs):
        self.store, self.artifacts, self.models, self.jobs = store, artifacts, models, jobs
        # A stored mask never changes, and a preview is taken again when the check starts.
        self._sizes = lru_cache(maxsize=128)(self._measure)

    def _measure(self, mask_key: str) -> dict[int, NDArray[np.int64]]:
        table = areas(self.artifacts.array(mask_key))
        return {int(label): table[:, label] for label in np.flatnonzero(table.any(axis=0))}

    def able(self, models: list[ModelRecord]) -> list[ModelRecord]:
        """The project's models that can check masks now."""
        return [
            model
            for model in models
            if not model.archived
            and model.provider in self.models.reviewers
            and self.models.configured(model)
        ]

    def _model(self, models: list[ModelRecord], identifier: str | None) -> ModelRecord:
        able = self.able(models)
        if identifier is None:
            if not able:
                raise DomainError(NO_MODEL)
            return able[0]
        model = next((m for m in able if m.id == identifier), None)
        if model is None:
            raise DomainError("Choose a hosted vision model that is set up in this project.")
        return model

    @staticmethod
    def _refuse(session: Session, project_id: str, proposal_id: str) -> NoReturn:
        """Say why a mask cannot be checked, without describing another project's records."""
        try:
            proposal: Proposal | None = session.get(Proposal, proposal_id)
        except NotFound:
            proposal = None
        if proposal and proposal.project_id == project_id:
            if session.get(Asset, proposal.asset_id).slide is not None:
                raise DomainError(UNSUPPORTED)
        elif any(
            record.id == proposal_id
            for kind in (VideoTrackingProposal, RegionProposal)
            for record in session.list(kind, project_id)
        ):
            raise DomainError(UNSUPPORTED)
        raise Conflict(CHANGED)

    def _targets(
        self, session: Session, project: Project, proposal_ids: list[str], user_id: str
    ) -> list[Target]:
        """The selected masks, each one that this person could submit and has not edited."""
        from monailabel.server.drafts import MaskDraft, resolve_prepared

        if len(set(proposal_ids)) != len(proposal_ids):
            raise DomainError("Select each mask once.")
        eligible = generated_masks(session, project.id, user_id)
        labels = {label.id for label in project.labels if label.id}
        edits = {
            draft.proposal_id: draft
            for draft in session.list(MaskDraft, project.id)
            if draft.user_id == user_id and draft.mode == "annotation" and draft.proposal_id
        }
        targets = []
        for proposal_id in proposal_ids:
            proposal = eligible.get(proposal_id)
            if proposal is None:
                self._refuse(session, project.id, proposal_id)
            if not set(proposal.label_ids) <= labels:
                raise Conflict(CHANGED)
            copy = edits.get(proposal.id)
            if copy and not resolve_prepared(session, self.artifacts, copy).prepared:
                raise DomainError(EDITED)
            asset = session.get(Asset, proposal.asset_id)
            if asset.kind not in {"image2d", "volume3d"} or asset.slide is not None:
                raise DomainError(UNSUPPORTED)
            targets.append(Target(proposal, asset))
        return targets

    def plan(
        self, project_id: str, request: MaskCheckRequest, user_id: str, *, fit: bool = False
    ) -> CheckPlan:
        """What a check would send. Nothing is sent and nothing changes.

        With `fit`, the masks that one check has no room for are left out instead of
        refusing them all. The plan that comes back is then the plan of the masks it kept.
        """
        with self.store.transaction() as session:
            project = session.get(Project, project_id)
            models = session.list(ModelRecord, project_id)
            targets = self._targets(session, project, request.proposal_ids, user_id)
            flags = flagged(session, project_id)
        model = self._model(models, request.model_id)
        config = parse_config(model)
        assets = [target.asset for target in targets]
        corrector = (
            corrections.chosen(models, request.correct_with, assets)
            if request.correct_with
            else None
        )
        names = {label.id: label.name for label in project.labels}
        planned: list[Target] = []
        for target in targets:
            mask = self.artifacts.array(target.proposal.mask_key)
            image = self.artifacts.array(target.asset.image_key)
            if image.shape[:-1] != mask.shape or image.shape[-1] not in {1, 3}:
                raise DomainError(f"{target.asset.name} cannot be checked. {UNREADABLE}")
            sizes = self._sizes(target.proposal.mask_key)
            marked = flags.get(target.proposal.id, {})
            pictures: list[Picture] = [
                (label_id, index if mask.ndim == 3 else None)
                for label_id in target.proposal.label_ids
                if label_id in sizes
                for index in choose(sizes[label_id], request.slices, marked.get(label_id, ()))
            ]
            last = tuple(
                (label_id, tuple(ends(sizes[label_id])))
                for label_id in target.proposal.label_ids
                if label_id in sizes and mask.ndim == 3
            )
            planned.append(Target(target.proposal, target.asset, tuple(pictures), last))
        if fit:
            room, kept = MAX_SLICES, 0
            for target in planned:
                room -= len(target.pictures) + (len(target.correctable) if corrector else 0)
                if room < 0:
                    break
                kept += 1
            # A first mask that is too large for any check is refused as it always is.
            planned = planned[: max(kept, 1)]
            assets = [target.asset for target in planned]
            request = request.model_copy(
                update={"proposal_ids": [target.proposal.id for target in planned]}
            )
        sent = {label_id for target in planned for label_id, _ in target.pictures}
        slices = sum(len(target.pictures) for target in planned)
        # A slice is sent a second time only after a correction, and only where one is allowed.
        second = sum(len(target.correctable) for target in planned) if corrector else 0
        if slices + second > MAX_SLICES:
            raise DomainError(
                (
                    f"This check could send {slices + second} images and one check sends at "
                    f"most {MAX_SLICES}. Select fewer masks, check a few slices per label, or "
                    "check without the correction."
                )
                if corrector
                else (
                    f"This check would send {slices} slices and one check sends at most "
                    f"{MAX_SLICES}. Select fewer masks, or check a few slices per label."
                )
            )
        identity = {
            "project": [project.id, project.version],
            "slices": request.slices,
            "model": [model.id, model.version, config.url, config.model],
            "targets": [[*t.identity, [list(p) for p in t.pictures]] for t in planned],
            "correct": (
                [corrector.id, corrector.version, corrector.state_key] if corrector else None
            ),
        }
        offered = corrections.offered(models, assets)
        preview = MaskCheckPlan(
            fingerprint=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
            cases=sum(1 for target in planned if target.pictures),
            slices=slices,
            images=IMAGES_PER_SLICE * (slices + second),
            labels=[name for label_id, name in names.items() if label_id in sent],
            model_id=model.id,
            model=model.name,
            destination=httpx.URL(config.url).host,
            remote=remote_model(model),
            empty=sum(1 for target in planned if not target.pictures),
            correctors=offered,
            no_corrector="" if offered else corrections.needed(assets),
            corrector_id=corrector.id if corrector else None,
            corrector=corrector.name if corrector else None,
            second=second,
        )
        return CheckPlan(project, request, model, planned, preview, corrector)

    def start(
        self,
        project_id: str,
        body: RunMaskCheck,
        user_id: str,
        key: str | None,
        *,
        origin: dict[str, JsonValue] | None = None,
        settled: Callable[[JobContext, dict[str, JsonValue]], None] | None = None,
    ) -> Job:
        """Send the confirmed plan, and nothing that the person did not see in it.

        `origin` is kept in the job: what asked for the check, when a person did not ask
        from Generated masks. `settled` is given each case when its check has finished
        with nothing left open, as the job keeps it. A case whose check stopped is never
        given to it.
        """
        plan = self.plan(project_id, body.request, user_id)
        preview, model, project, corrector = plan.preview, plan.model, plan.project, plan.corrector
        if preview.fingerprint != body.fingerprint:
            raise Conflict(PLAN_CHANGED)
        if preview.remote and not body.allow_remote:
            raise DomainError(UNCONFIRMED)
        if not preview.slices:
            raise DomainError("The selected masks are empty. There is nothing to check.")
        targets = [target for target in plan.targets if target.pictures]
        reviewer = self.models.reviewers[model.provider]
        labels = {label.id: label for label in project.labels}

        def same(session: Session, known: ModelRecord) -> bool:
            stored = session.get(ModelRecord, known.id)
            return (stored.version, stored.config, stored.archived, stored.state_key) == (
                known.version,
                known.config,
                known.archived,
                known.state_key,
            )

        def guard(session: Session) -> None:
            current = session.get(Project, project_id)
            now = self._targets(session, current, body.request.proposal_ids, user_id)
            if (
                current.version != project.version
                or not same(session, model)
                or (corrector is not None and not same(session, corrector))
                or [t.identity for t in now] != [t.identity for t in plan.targets]
            ):
                raise Conflict(PLAN_CHANGED)

        def unchanged(session: Session, target: Target) -> bool:
            try:
                now = self._targets(
                    session, session.get(Project, project_id), [target.proposal.id], user_id
                )
            except DomainError:
                return False
            return now[0].identity == target.identity

        def work(context: JobContext) -> Outcome:
            tally = Tally(preview, str(parse_config(model).model))
            unanswered = 0
            # What is kept of a flagged slice that is left for a person as an end of its label.
            left = SliceCorrection(outcome="kept", reason=corrections.ENDS)

            def stopped(exc: DomainError) -> DomainError:
                return DomainError(
                    f"{exc} {tally.answered} of {counted(preview.slices, 'slice')} "
                    f"{'was' if preview.slices == 1 else 'were'} answered "
                    "before the check stopped.",
                    code=exc.code,
                    status=exc.status,
                )

            def look(
                view: MaskSlice, label_id: int, name: str, what: str
            ) -> tuple[SliceAdvice, DomainError | None]:
                """Ask the vision model about one picture. No answer is not a pass.

                The error, when there is one, says that the service is taken to be down.
                """
                nonlocal unanswered
                try:
                    answer = reviewer.review(
                        view, labels[label_id], project.structure_guide.get(label_id, ""), model
                    )
                except Unanswered as exc:
                    unanswered += 1
                    context.log(f"{name}: {what} was not answered. {exc}")
                    down = exc.lasting or unanswered >= UNANSWERED_IN_A_ROW
                    return SliceAdvice(verdict="cannot_tell", reason=UNANSWERED), (
                        exc if down else None
                    )
                except DomainError as exc:
                    raise stopped(exc) from exc
                unanswered = 0
                return answer, None

            def correct(
                fixing: corrections.Correcting,
                label_id: int,
                index: int | None,
                view: MaskSlice,
                answer: SliceAdvice,
            ) -> tuple[SliceCorrection, DomainError | None]:
                """Try a correction of one flagged slice. It is kept only if it passes."""
                name = fixing.asset.name
                drawing = fixing.draw(label_id, index, view, answer)
                box = (
                    [[drawing.box[0], drawing.box[1]], [drawing.box[2], drawing.box[3]]]
                    if drawing.box
                    else None
                )
                if drawing.label is None:
                    return SliceCorrection(outcome="kept", reason=drawing.reason, box=box), None
                if tally.second >= preview.second:
                    raise DomainError("The check reached the number of second looks it was shown.")
                # Counted before it leaves, like the first look.
                tally.second += 1
                self._save(context, tally, progress_message=f"Second check of a slice · {name}")
                again, failure = look(
                    fixing.shown(label_id, index, view, drawing.label),
                    label_id,
                    name,
                    "the second check of a slice",
                )
                removed = not drawing.label.any()
                if again.verdict == "looks_right" and not (removed and again.visible is not False):
                    fixing.keep(label_id, index, drawing.label)
                    return (
                        SliceCorrection(outcome="removed" if removed else "corrected", box=box),
                        None,
                    )
                reason = (
                    corrections.NOT_ANSWERED
                    if again.reason == UNANSWERED
                    else corrections.NOT_JUDGED
                    if again.verdict == "cannot_tell"
                    else corrections.STILL_SEEN
                    if again.verdict == "looks_right"
                    else corrections.FLAGGED_AGAIN
                )
                return SliceCorrection(outcome="kept", reason=reason, box=box), failure

            def told(
                label_id: int,
                index: int | None,
                answer: SliceAdvice,
                correction: SliceCorrection | None = None,
            ) -> JsonValue:
                """The advice on one picture as its job keeps it."""
                return CheckedSlice(
                    label_id=label_id, index=index, correction=correction, **answer.model_dump()
                ).model_dump(
                    mode="json",
                    # The outline is used for the correction and never kept.
                    exclude={"corrected_outline", *([] if correction else ["correction"])},
                )

            def held(target: Target, answers: dict[int, SliceAdvice]) -> dict[int, list[int]]:
                """By label, the first and last slices that remain once the absent ones go.

                Only labels with a slice that was called absent are named: the ends of
                every other label are the ends of its generated mask.
                """
                gone: dict[int, list[int]] = {}
                for place, answer in answers.items():
                    label_id, index = target.pictures[place]
                    if index is not None and corrections.absent(answer):
                        gone.setdefault(label_id, []).append(index)
                sizes = self._sizes(target.proposal.mask_key)
                return {
                    label_id: corrections.ends_without(sizes[label_id], slices)
                    for label_id, slices in gone.items()
                }

            def publish(
                fixing: corrections.Correcting, target: Target, entry: dict[str, JsonValue]
            ) -> bool:
                """Offer the corrected mask in place of the checked one, or not at all."""
                asset = target.asset
                flags = corrections.shape_flags(fixing.mask, asset, target.proposal.label_ids)
                present = set(np.flatnonzero(np.bincount(fixing.mask.ravel(), minlength=256)))
                mask_key = self.artifacts.put_array(fixing.mask)
                with self.store.transaction() as session:
                    job = session.get(Job, context.job_id)
                    if job.status in TERMINAL_STATUSES:
                        raise Cancelled()
                    current = session.get(Project, project_id)
                    if (
                        not unchanged(session, target)
                        or not present <= {label.id for label in current.labels}
                        or fixing.mask.shape != tuple(asset.spatial_shape)
                    ):
                        return False
                    # The mask as it is stored now, not as it was when the check was planned.
                    checked = session.get(Proposal, target.proposal.id)
                    new = corrections.successor(checked, mask_key, fixing.model)
                    corrections.replace(session, checked, new, user_id)
                    entry["correction"] = {"proposal_id": new.id, "issues": flags}
                    session.update(job.model_copy(update={"result": tally.result()}))
                return True

            def revoke(advice: list[JsonValue], reason: str) -> None:
                """Say of every slice of a case that it stays as it was."""
                for item in advice:
                    tried = item.get("correction") if isinstance(item, dict) else None
                    if isinstance(tried, dict) and tried.get("outcome") != "kept":
                        tried["outcome"], tried["reason"] = "kept", reason

            most = (
                counted(preview.images, "image") if corrector else counted(preview.slices, "slice")
            )
            context.log(
                f"Sending up to {most} of {counted(preview.cases, 'case')} to "
                f"{model.name} at {preview.destination}."
            )
            for target in targets:
                asset = target.asset
                with self.store.transaction() as session:
                    current = unchanged(session, target)
                if not current:
                    # The person no longer sees this mask as it was planned; send none of it.
                    tally.skipped.append({"asset_id": asset.id, "proposal_id": target.proposal.id})
                    self._save(context, tally)
                    context.log(f"{asset.name}: the mask or its case changed. Nothing was sent.")
                    continue
                image = self.artifacts.array(asset.image_key)
                case = Case(image, self.artifacts.array(target.proposal.mask_key), asset.affine)
                fixing = (
                    corrections.Correcting(self.models, corrector, asset, image, case)
                    if corrector
                    else None
                )
                advice: list[JsonValue] = []
                entry: dict[str, JsonValue] = {
                    "asset_id": asset.id,
                    "revision": asset.revision,
                    "proposal_id": target.proposal.id,
                    "planned": len(target.pictures),
                    "advice": advice,
                    # Listed for a person whether or not they were sent.
                    "ends": [
                        {"label_id": label_id, "slices": [*slices]}
                        for label_id, slices in target.ends
                    ],
                }
                tally.checks.append(entry)
                offered = False
                # The flagged answers of this case, by their place among its pictures. They
                # are held until every slice was looked at: which slices are the label's
                # first and last is known only then.
                pending: dict[int, SliceAdvice] = {}
                try:
                    for label_id, index in target.pictures:
                        view = case.view(label_id, index)
                        if tally.slices >= preview.slices:
                            raise DomainError(
                                "The check reached the number of slices it was shown."
                            )
                        # Counted before it leaves, so a stopped check never understates it.
                        tally.slices += 1
                        if not advice:
                            tally.cases += 1
                        self._save(
                            context,
                            tally,
                            progress=min(0.99, (tally.slices - 1) / preview.slices),
                            progress_message=(
                                f"Slice {tally.slices} of {preview.slices} · {asset.name}"
                            ),
                        )
                        answer, failure = look(view, label_id, asset.name, f"slice {tally.slices}")
                        if answer.reason != UNANSWERED:
                            tally.answered += 1
                        if fixing and answer.verdict == "needs_correction":
                            pending[len(advice)] = answer
                        advice.append(told(label_id, index, answer))
                        # What arrived is kept even when the check was just cancelled.
                        self._save(context, tally, keep=True)
                        if failure:
                            raise stopped(failure) from failure
                    if fixing and pending:
                        inner = held(target, pending)
                        if inner:
                            entry["ends"] = [
                                {
                                    "label_id": label_id,
                                    "slices": sorted({*slices, *inner.get(label_id, ())}),
                                }
                                for label_id, slices in target.ends
                            ]
                        allowed = target.correctable
                        for place, answer in pending.items():
                            label_id, index = target.pictures[place]
                            if (label_id, index) not in allowed:
                                continue
                            if index in inner.get(label_id, ()):
                                correction, failure = left, None
                            else:
                                correction, failure = correct(
                                    fixing, label_id, index, case.view(label_id, index), answer
                                )
                            advice[place] = told(label_id, index, answer, correction)
                            self._save(context, tally, keep=True)
                            if failure:
                                raise stopped(failure) from failure
                    if fixing and fixing.changed:
                        offered = publish(fixing, target, entry)
                        if not offered:
                            revoke(advice, corrections.CHANGED)
                            self._save(context, tally, keep=True)
                            context.log(
                                f"{asset.name}: the mask or its case changed. "
                                "The correction was not kept."
                            )
                except BaseException:
                    if fixing and fixing.changed and not offered:
                        # A case is corrected as a whole or not at all.
                        entry.pop("correction", None)
                        revoke(advice, corrections.STOPPED)
                        self._save(context, tally, keep=True, quiet=True)
                    raise
                if fixing and offered:
                    context.log(
                        f"{asset.name}: {counted(fixing.changed, 'slice')} corrected by "
                        f"{fixing.model.name} and kept as a new generated mask."
                    )
                context.log(f"{asset.name}: {counted(len(advice), 'slice')} sent.")
                if settled:
                    settled(context, entry)
                    self._save(context, tally, keep=True)
            if not tally.slices:
                raise DomainError(
                    "Nothing was sent: every selected mask or its case changed before the check."
                )
            context.log(
                f"Finished: {tally.answered} of {counted(preview.slices, 'slice')} answered."
            )
            return Outcome(tally.result())

        return self.jobs.submit(
            "mask_check",
            project_id,
            # A check that corrects nothing is kept as it always was.
            body.request.model_dump(mode="json", exclude=None if corrector else {"correct_with"})
            | {
                "asset_ids": [target.asset.id for target in targets],
                "user_id": user_id,
                "plan": preview.model_dump(mode="json"),
                "model_versions": {
                    model.id: model.version,
                    **({corrector.id: corrector.version} if corrector else {}),
                },
            }
            | (origin or {}),
            work,
            key,
            guard=guard,
        )

    def _save(
        self,
        context: JobContext,
        tally: Tally,
        *,
        keep: bool = False,
        quiet: bool = False,
        **update: JsonValue,
    ) -> None:
        """Keep what was sent and answered so far, so a stopped check still says it.

        `quiet` is for a check that is already stopping for another reason.
        """
        with self.store.transaction() as session:
            job = session.get(Job, context.job_id)
            stopped = job.status in TERMINAL_STATUSES
            if keep or not stopped:
                session.update(job.model_copy(update={"result": tally.result(), **update}))
        if stopped and not quiet:
            raise Cancelled()
