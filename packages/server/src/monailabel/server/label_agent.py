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

"""New label: take one label of a project from its first masks to a small local model.

Only settings are stored, and the steps New label took by itself. Which step a label is
at is read from the project's masks, decisions and model versions each time, so it cannot
drift from them. New label never chooses which model is used, and writes no default: it
says how its trained version scored, and people choose. Every step is a preview that is
confirmed: a run is refused unless it carries the preview's fingerprint and the project's
version. A manager confirms Start. After that New label confirms each next step itself,
as `label_course` describes, unless a manager turned that off.
"""

import hashlib
import json
import logging
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from difflib import get_close_matches
from typing import Literal

import httpx
import numpy as np
from pydantic import JsonValue, ValidationError

from monailabel.core.colors import normalize
from monailabel.core.errors import Cancelled, Conflict, DomainError, NotFound
from monailabel.core.evaluation import EvaluationSetVersion, ModelSplit
from monailabel.core.first_annotation import FirstAnnotation, FirstAnnotationPlan
from monailabel.core.inspection import Correction
from monailabel.core.label_agent import (
    AUTO_REVIEWER,
    Action,
    AutoAcceptance,
    Candidate,
    CaseCorrection,
    CaseDice,
    CheckOutcome,
    DefaultChange,
    HeldOutScore,
    HostedVision,
    JobProgress,
    LabelCase,
    LabelCases,
    LabelChecks,
    LabelComparison,
    LabelCourse,
    LabelGroups,
    LabelModelFloor,
    LabelPreview,
    LabelProgress,
    LabelRecord,
    LabelRun,
    LabelRunTarget,
    LabelSettingsUpdate,
    LabelStartPreview,
    LabelStatus,
    LabelStepRequest,
    LabelWork,
    Membership,
    ModelRef,
    PathStep,
    Route,
    RunLabelStep,
    SentImages,
    Stage,
    Step,
    StepState,
    Tally,
    VersionRecord,
)
from monailabel.core.label_work import MaskCheckPlan, MaskCheckRequest, RunMaskCheck
from monailabel.core.models import (
    TERMINAL_STATUSES,
    Annotation,
    Asset,
    BatchAnnotateRequest,
    EvaluateRequest,
    Evaluation,
    Job,
    Label,
    Learner,
    LearnerCreate,
    ModelRecord,
    Project,
    Promotion,
    Proposal,
    ReviewDecision,
    Role,
    Sample,
    SelectionRequest,
    Snapshot,
    SnapshotRequest,
    Split,
    StartTraining,
    TrainingReport,
    User,
)
from monailabel.core.video import VideoAsset
from monailabel.core.work import AgentRequest, Assignment, TrainingReadiness
from monailabel.providers.catalog import SERVICES
from monailabel.providers.remote import parse_config
from monailabel.providers.vision import VISION_PROVIDERS
from monailabel.server import first_annotation, mask_checks
from monailabel.server import mask_corrections as corrections
from monailabel.server.batch_annotation import BatchAnnotations, generated_masks, submit_mask
from monailabel.server.comparisons import Comparisons
from monailabel.server.data import Datasets
from monailabel.server.evaluation_reading import began_as
from monailabel.server.evaluation_sets import components, reserved
from monailabel.server.hosted_use import HostedLedger
from monailabel.server.jobs import JobContext, Jobs, Outcome, label_run
from monailabel.server.label_course import (
    AFTER_START,
    AFTER_START_OFF,
    AFTER_START_SENDS,
    CONFIRM_SENDS,
    FREE_AGAIN,
    GOES_ON,
    MANAGER_GONE,
    NOT_YET,
    NOTHING_TO_SEND_TO,
    SENDER_GONE,
    approves,
    course_of,
    forget,
    turn,
)
from monailabel.server.label_training import run_settings, said
from monailabel.server.learning import Learning
from monailabel.server.learning_data.cases import LearningCase, cases
from monailabel.server.mask_checks import EDITED, NO_MODEL, CheckPlan, MaskChecks
from monailabel.server.model_splits import refresh_percentage_sets
from monailabel.server.models import Models, anatomy
from monailabel.server.scoring import ValidationScorer
from monailabel.server.selection import Selection, SelectionPlan
from monailabel.server.selection_pool import pool
from monailabel.server.storage import Artifacts, Session, Store, referenced_assets

logger = logging.getLogger(__name__)

SLIDES_AND_VIDEO = "Whole slides and video are not part of New label yet."
VOLUMES_ONLY = "New label works on volumes. Ordinary 2D images are not part of it yet."
NO_VOLUMES = "Import volumes before starting New label."
PLAN_CHANGED = "The plan changed. Review it and confirm again."
PROJECT_CHANGED = "The project changed. Review the plan and confirm again."
UNCONFIRMED = "Confirm remote processing before sending images to these models."
SETTINGS_CHANGED = "These settings changed. Reload them before saving."
NOTHING_LEAVES = "Nothing leaves this server."
TRAINING_STAYS = (
    "Nothing is sent to a hosted model. Training runs on this server, or on a training "
    "worker registered with it."
)
VISION_UNAVAILABLE = (
    "The selected vision model is unavailable. Choose another in Advanced or reconnect it."
)
NO_HOSTED = (
    "No hosted vision model is set up. Add one under Models or annotate the first cases by hand."
)
NO_SEGMENTER = (
    "First annotations of a new label need MedSAM2 or nnInteractive in this project: it "
    "draws the mask from the boxes that the hosted vision model gives. Add one under Models."
)
HELD_OUT_BY_PERSON = (
    "Held-out cases are not annotated by the model they score. Use first annotations, or "
    "annotate them by hand."
)
CONFIRM_AUTO_ACCEPT = (
    "Confirm auto-accept. Training cases that pass every check would be accepted without "
    "a person. Held-out and evaluation-only cases always need a person."
)
AUTO_NEEDS_PERSON = (
    "This project requires a different reviewer, and an automatic decision has no "
    "reviewer. Leave auto-accept off, or turn off “Require a different reviewer” in the "
    "project settings."
)
AUTO_MANAGER_GONE = (
    "The account that turned auto-accept on no longer manages this project. Turn "
    "auto-accept off in the settings, or have a manager turn it on again."
)
MASK_CHANGED = "The mask or its case changed during the check."
NEEDS_MODALITY = "nnU-Net needs the modality of the volumes. Choose CT or MRI in the settings."
# The run settings of a U-Net setup, said before it is created and before each training.
RUN_SETTINGS = "A run is {}. Models → Training → Start training changes these settings for a run."
# Said where the label stands when the specialist's masks go to people unchecked.
CHECK_LEFT_OUT = (
    "The check with a vision model is left out, because no hosted vision model is set up. "
    "It is optional. A manager can add one under Models → Add model → Use a hosted vision "
    "model."
)
# As many case names as a sentence lists before it counts the rest.
NAMED = 8
# Said with the cases that a step leaves out although they have no mask of the label.
ONE_MASK = (
    "A case holds one mask, so one is generated only where nothing is submitted or under way."
)
RECIPES = {"monai-unet": "U-Net", "nnunet-v2": "nnU-Net"}
PAUSED = "A manager stopped this run. Resume it in Agents to continue."
CHECK_LIMIT = 100
# The steps of a round in the order the pages draw them, and the step of a label that
# each is. A round ends with the comparison: which model is used is for people to choose.
STAGES: tuple[Stage, ...] = ("start", "annotate", "check", "review", "train", "compare")
STAGE_OF: dict[str, Stage] = {
    "start": "start",
    "first": "annotate",
    "check": "check",
    "review": "review",
    "train": "train",
    "compare": "compare",
}
# Why a round leaves a step out, in a few words.
NO_CHECKER = "no vision model"
NOT_APPROVED = "sending not approved"
NOT_PROPOSED = "optional"
NOT_RUN = "not run"
# Said after the score of a version that does not meet what the run asks.
TRAINS_AGAIN = "It trains again when more cases are accepted."

State = Literal["waiting", "generated", "submitted", "accepted", "other"]


@dataclass(frozen=True)
class Case:
    """One volume, as this label sees it."""

    asset: Asset
    # Its patient group, joined with any group that shares an image with it.
    group: str
    membership: Membership
    state: State
    flagged: bool = False
    annotation: Annotation | None = None
    decision: ReviewDecision | None = None
    # The generated mask of this label that waits for a person.
    proposal: Proposal | None = None


@dataclass(frozen=True)
class Division:
    """How a training setup's split divides the patient groups, saved and as it would be."""

    saved: dict[str, Membership]
    planned: dict[str, Membership]
    training_groups: frozenset[str] = frozenset()
    validation_groups: frozenset[str] = frozenset()
    training_images: frozenset[str] = frozenset()
    validation_images: frozenset[str] = frozenset()

    @property
    def total(self) -> int:
        return sum(1 for place in self.planned.values() if place != "evaluation_only")

    @property
    def held_out(self) -> int:
        return sum(1 for place in self.planned.values() if place == "held_out")

    @property
    def joined(self) -> list[str]:
        return [key for key, place in self.saved.items() if place == "unassigned"]


@dataclass
class Facts:
    """What one transaction read about a label. Everything shown is worked out from it."""

    project: Project
    label: Label
    settings: LabelWork
    stored: bool
    models: list[ModelRecord]
    learners: list[Learner]
    learner: Learner | None
    split: ModelSplit | None
    versions: list[ModelRecord]
    cases: list[Case]
    kinds: Counter[str]
    related: dict[str, list[LearningCase]]
    excluded: tuple[set[str], set[str]]
    # Comparisons of this learner's versions with another model, and how many held-out
    # patient groups each scored.
    evaluations: list[tuple[Evaluation, int]]
    comparisons: list[LabelComparison]
    reports: list[TrainingReport]
    active: list[Job]
    # Every recorded change of this label's default to a model, restored or not, oldest first.
    promotions: list[Promotion] = field(default_factory=list)
    # Generated masks of this label, by case, that the manager who asked could have
    # checked and that no finished check has looked at.
    checkable: dict[str, Proposal] = field(default_factory=dict)
    # Of those, the ones left out because that manager saved edits to them.
    edited: int = 0
    # The generated masks of this label that anyone has saved edits to and not sent.
    editing: int = 0
    # What a finished check said, by the generated mask that waits now.
    looked: dict[str, dict[str, JsonValue]] = field(default_factory=dict)
    # The account that turned auto-accept on, while it still manages the project.
    manager: User | None = None
    # The account that New label goes on under, and the one that approved sending
    # images, each while it still manages the project.
    continuing: User | None = None
    sender: User | None = None
    # The steps New label took by itself, and the jobs of those steps that have ended.
    course: LabelCourse | None = None
    ended: dict[str, Job] = field(default_factory=dict)
    # The generated masks that the account that asked can inspect and submit.
    eligible: frozenset[str] = frozenset()
    # The cases that Generate masks would take now for a model without a training setup:
    # nothing of them is submitted, and no other work on them is under way.
    open: frozenset[str] = frozenset()
    # The cases with a generated mask of other labels that waits for a person.
    elsewhere: frozenset[str] = frozenset()
    # When each batch of masks of this label was started since New label was started
    # for it, oldest first. A batch that made no mask is not among them.
    batches: list[datetime] = field(default_factory=list)
    # By case and revision, the models whose generated mask of this label that revision
    # began as: for every case as it stands and for every case a comparison scored.
    origins: dict[tuple[str, int], frozenset[str]] = field(default_factory=dict)
    # By comparison with another model, the patient group of each held-out case it scored.
    scored: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def division(self) -> Division:
        return divide(
            self.learner.id if self.learner else "",
            self.settings.held_out_percent,
            self.split,
            self.related,
            self.excluded,
        )


@dataclass(frozen=True)
class Routing:
    route: Route
    # The specialist that supports the label, also when the override leaves it out.
    specialist: ModelRecord | None
    suggestions: list[str]


@dataclass(frozen=True)
class Verdict:
    """How the latest trained version stands against what the run asks of a local model."""

    model: ModelRecord
    sentence: str
    passes: bool = False
    evidence_id: str | None = None
    # Whether the evidence is a New label comparison and not an evaluation.
    comparison: bool = False
    dice: float | None = None
    baseline: str | None = None
    # The specialist's Dice where it is a measurement, as `Beside` keeps it.
    baseline_dice: float | None = None
    baseline_cases: int | None = None
    compared_dice: float | None = None
    baseline_own: int = 0
    groups: int = 0
    # The held-out case that scored lowest on its own, and its Dice.
    lowest: tuple[str, float] | None = None
    # The evidence kept no score for each case, so only a new comparison can settle the rule.
    recompare: bool = False
    # How many held-out cases the score leaves out, because their accepted mask began as
    # a mask of the label's own training setup.
    own: int = 0


@dataclass
class Planned:
    facts: Facts
    routing: Routing
    preview: LabelPreview
    start_settings: LabelWork | None = None
    division: Division | None = None
    selection: AgentRequest | None = None
    model: ModelRecord | None = None
    validation: list[Sample] = field(default_factory=list)
    groups: int = 0
    # The held-out accepted cases that a comparison leaves out: their accepted mask began
    # as a mask of the label's own training setup.
    left: frozenset[str] = frozenset()
    firsts: dict[str, tuple[str, list[str]]] = field(default_factory=dict)
    learner: LearnerCreate | None = None
    # What a hosted first annotation stands for, as Generate masks fingerprints it.
    first: list[JsonValue] | None = None
    check: CheckPlan | None = None


def record_id(project_id: str, label_id: int) -> str:
    return f"{project_id}-label-{label_id}"


def divide(
    learner_id: str,
    percent: int,
    split: ModelSplit | None,
    related: dict[str, list[LearningCase]],
    excluded: tuple[set[str], set[str]],
) -> Division:
    """Place every patient group, so that held-out cases are known before any is annotated.

    A training run chooses held-out groups only among those accepted when it starts. Here
    every group gets its place first, by the same order the run would use, and the run
    then finds nothing left to choose.
    """
    training = set(split.training_groups) if split else set()
    validation = set(split.validation_groups) if split else set()
    training_images = set(split.training_image_keys) if split else set()
    validation_images = set(split.validation_image_keys) if split else set()
    groups, images = excluded
    saved: dict[str, Membership] = {}
    for key, items in related.items():
        if any(
            a.split == Split.VALIDATION or a.group_id in groups or a.image_key in images
            for a in items
        ):
            saved[key] = "evaluation_only"
        elif any(a.group_id in validation or a.image_key in validation_images for a in items):
            saved[key] = "held_out"
        elif any(a.group_id in training or a.image_key in training_images for a in items):
            saved[key] = "training"
        else:
            saved[key] = "unassigned"
    planned = dict(saved)
    divided = [key for key, place in saved.items() if place != "evaluation_only"]
    held = sum(1 for key in divided if saved[key] == "held_out")
    target = (
        min(len(divided) - 1, max(1, math.ceil(len(divided) * percent / 100)))
        if len(divided) > 1
        else 0
    )
    unplaced = sorted(
        (key for key in divided if saved[key] == "unassigned"),
        key=lambda key: hashlib.sha256(f"{learner_id}:{key}".encode()).digest(),
    )
    for index, key in enumerate(unplaced):
        held_out = index < target - held
        planned[key] = "held_out" if held_out else "training"
        for item in related[key]:
            (validation if held_out else training).add(item.group_id)
            (validation_images if held_out else training_images).add(item.image_key)
    return Division(
        saved,
        planned,
        frozenset(training),
        frozenset(validation),
        frozenset(training_images),
        frozenset(validation_images),
    )


def auto_accept_refusal(
    settings: LabelWork, membership: Membership, outcome: CheckOutcome | None
) -> str | None:
    """Why a person must decide on a case, or None when auto-accept may accept it.

    It accepts nothing itself. A case qualifies only when a manager turned the setting
    on, the case trains this label's model, and every slice of the label was looked at
    and passed: as it was generated, or after a correction's second look. The first and
    last slices of the label must pass as they were generated.
    """
    if not (settings.auto_accept and settings.auto_accept_by and settings.auto_accept_at):
        return "Auto-accept is off."
    if membership == "held_out":
        return "Held-out cases always need a person."
    if membership == "evaluation_only":
        return "Evaluation-only cases always need a person."
    if membership != "training":
        return "This case has no place in the split yet."
    if outcome is None or not outcome.planned:
        return "No check ran on this case."
    passed = set(outcome.passed)
    if outcome.flagged:
        return "A checked slice was flagged."
    if outcome.unanswered:
        return "A checked slice was not judged."
    if len(passed | set(outcome.corrected)) < outcome.planned:
        return "The check did not look at every slice."
    if not outcome.ends or not set(outcome.ends) <= passed:
        return "The first and last slices of the label did not all pass as generated."
    return None


def _entries(job: Job) -> list[dict[str, JsonValue]]:
    checks = job.result.get("checks")
    return (
        [entry for entry in checks if isinstance(entry, dict)] if isinstance(checks, list) else []
    )


def looked_at(jobs: list[Job]) -> dict[str, dict[str, JsonValue]]:
    """What finished checks said, by generated mask. The newest check of a mask stands.

    A case that a check did not get through is left out: it was not looked at. A
    corrected mask is named by the check that made it, which looked at every slice it
    changed a second time.
    """
    found: dict[str, dict[str, JsonValue]] = {}
    for job in jobs:
        if job.kind != "mask_check" or job.status not in TERMINAL_STATUSES:
            continue
        for entry in _entries(job):
            advice, planned = entry.get("advice"), entry.get("planned")
            if (
                not isinstance(advice, list)
                or not isinstance(planned, int)
                or len(advice) < planned
            ):
                continue
            correction = entry.get("correction")
            for name in (
                entry.get("proposal_id"),
                correction.get("proposal_id") if isinstance(correction, dict) else None,
            ):
                if isinstance(name, str):
                    found[name] = entry
    return found


def outcome_of(entry: dict[str, JsonValue], label_id: int) -> CheckOutcome:
    """One case of a check, as the auto-accept rule reads it.

    Whatever is not plainly a pass counts against the case.
    """
    passed: list[int] = []
    corrected: list[int] = []
    flagged: list[int] = []
    unanswered = 0
    advice = entry.get("advice")
    for item in advice if isinstance(advice, list) else []:
        if not isinstance(item, dict):
            unanswered += 1
            continue
        if item.get("label_id") != label_id:
            continue
        index, tried = item.get("index"), item.get("correction")
        if not isinstance(index, int) or isinstance(index, bool):
            unanswered += 1
        elif item.get("verdict") == "looks_right":
            passed.append(index)
        elif item.get("verdict") != "needs_correction":
            unanswered += 1
        elif isinstance(tried, dict) and tried.get("outcome") in {"corrected", "removed"}:
            corrected.append(index)
        else:
            flagged.append(index)
    last: list[int] = []
    ends = entry.get("ends")
    for item in ends if isinstance(ends, list) else []:
        slices = item.get("slices") if isinstance(item, dict) else None
        if isinstance(item, dict) and item.get("label_id") == label_id and isinstance(slices, list):
            last.extend(i for i in slices if isinstance(i, int) and not isinstance(i, bool))
    planned = entry.get("planned")
    return CheckOutcome(
        planned=planned if isinstance(planned, int) and planned > 0 else 0,
        passed=passed,
        corrected=corrected,
        flagged=flagged,
        unanswered=unanswered,
        ends=last,
    )


def _score(value: float) -> str:
    return f"{value:.3f}"


def _lowest(facts: Facts, scores: list[tuple[str, float | None]]) -> tuple[str, float] | None:
    """The held-out case that scored lowest on its own, by its name, and its Dice."""
    names = {case.asset.id: case.asset.name for case in facts.cases}
    kept = [
        (dice, names.get(asset_id, "a deleted case"))
        for asset_id, dice in scores
        if dice is not None
    ]
    if not kept:
        return None
    dice, name = min(kept)
    return name, dice


@dataclass(frozen=True)
class Beside:
    """How the model that a version was compared with stands beside it.

    That model's Dice on a held-out case whose accepted mask began as its own mask is
    agreement with itself. So its Dice is read on the other cases: on all of the
    comparison's, with their voxels pooled, where none began as its own, and else on the
    cases that did not, once they make up enough patient groups, as the mean of each
    case's Dice. With fewer it has no Dice, and the version is judged without it.
    """

    name: str
    # The model's Dice and the version's on the cases where the model's is a measurement.
    dice: float | None = None
    version: float | None = None
    # How many those cases are, where they are not all of the comparison's.
    cases: int | None = None
    # How many held-out cases have an accepted mask that began as the model's own.
    own: int = 0
    # How many held-out cases the comparison kept a Dice of.
    of: int = 0

    @property
    def there(self) -> str:
        """The cases that the model's Dice is of, where they are not all of them."""
        return (
            f"{_plural(self.cases or 0, 'held-out case')} whose accepted "
            f"{_verb(self.cases or 0, 'mask', 'masks')} did not begin as {self.name}'s own"
        )

    def said(self, version: str) -> str:
        """The sentence that stands beside a version's score, with a space before it."""
        if not self.own:
            if self.dice is None:
                return ""
            return f" {self.name} scored {_score(self.dice)} on the same cases."
        if self.dice is None or self.version is None or self.cases is None:
            if self.own >= self.of:
                return (
                    f" The accepted mask of that case began as {self.name}'s own, so "
                    f"{self.name} has no score of its own on it."
                    if self.of == 1
                    else f" Their accepted masks began as {self.name}'s own, so {self.name} "
                    "has no score of its own on them."
                )
            return (
                f" The accepted {_verb(self.own, 'mask', 'masks')} of {self.own} of the "
                f"{self.of} held-out cases began as {self.name}'s own, and the others are too "
                f"few to score {self.name} on."
            )
        return (
            f" On the {self.there}, {self.name} scored {_score(self.dice)} and {version} "
            f"{_score(self.version)}."
        )


def _beside(
    facts: Facts, evaluation: Evaluation, name: str, skip: frozenset[int] = frozenset()
) -> Beside:
    """How the model of a comparison stands beside the version it was compared with.

    `skip` are the cases that the version's own score leaves out, by their place among
    the comparison's. The other model is not read on them either.
    """
    label = facts.label.id
    pooled = evaluation.baseline.per_class.get(label)
    own = {
        index
        for index, case in enumerate(evaluation.cases)
        if index not in skip
        and evaluation.baseline_id in facts.origins.get((case.asset_id, case.revision), ())
    }
    if not own and not skip:
        return Beside(name, pooled, evaluation.candidate.per_class.get(label))
    others: list[tuple[str, float, float]] = []
    for index, case in enumerate(evaluation.cases):
        if (
            index not in own
            and index not in skip
            and case.candidate_dice is not None
            and case.baseline_dice is not None
        ):
            others.append((case.asset_id, case.candidate_dice, case.baseline_dice))
    groups = facts.scored.get(evaluation.id, {})
    of = len(evaluation.cases) - len(skip)
    if not own:
        # Only the version's own masks were left out. Both are read on the same cases.
        if not others:
            return Beside(name)
        return Beside(
            name,
            sum(theirs for _, _, theirs in others) / len(others),
            sum(ours for _, ours, _ in others) / len(others),
        )
    if len({groups.get(asset_id, asset_id) for asset_id, _, _ in others}) < max(
        1, facts.settings.min_held_out
    ):
        return Beside(name, own=len(own), of=of)
    return Beside(
        name,
        sum(theirs for _, _, theirs in others) / len(others),
        sum(ours for _, ours, _ in others) / len(others),
        len(others),
        len(own),
        of,
    )


@dataclass(frozen=True)
class Reading:
    """A stored comparison of a version, as New label reads it.

    A held-out case whose accepted mask began as a mask of the label's own training setup,
    of this version or of another, says how well the model agrees with itself. A
    comparison leaves such cases out when it chooses its cases. One that was stored
    before it did is read on its other cases: the version's Dice is then the mean of
    each of those cases' own Dice, and its patient groups are theirs.
    """

    # None where every scored case began as the model's own.
    dice: float | None
    groups: int
    cases: int
    # The scored cases that are left out, by their place among them.
    skip: frozenset[int]
    # Each of the other cases with its own Dice.
    each: list[tuple[str, float | None]]

    @property
    def own(self) -> int:
        return len(self.skip)

    @property
    def scored(self) -> float:
        assert self.dice is not None
        return self.dice


def _reading(
    facts: Facts,
    scored: list[tuple[str, int | None, float | None]],
    dice: float,
    groups: int,
    cases: int,
    places: dict[str, str],
) -> Reading:
    """A comparison's stored score without the cases that began as the model's own.

    `scored` is each case with the revision of its accepted mask and its own Dice, and
    `places` the patient group of each case.
    """
    mine = {m.id for m in facts.versions}
    standing = {c.asset.id: c.annotation.revision for c in facts.cases if c.annotation is not None}
    skip: set[int] = set()
    for index, (asset_id, revision, _) in enumerate(scored):
        at = standing.get(asset_id) if revision is None else revision
        if at is not None and mine & facts.origins.get((asset_id, at), frozenset()):
            skip.add(index)
    each = [(asset_id, own) for index, (asset_id, _, own) in enumerate(scored) if index not in skip]
    if not skip:
        return Reading(dice, groups, cases, frozenset(), each)
    measured = [own for _, own in each if own is not None]
    return Reading(
        sum(measured) / len(measured) if measured else None,
        len({places.get(asset_id, asset_id) for asset_id, _ in each}),
        len(each),
        frozenset(skip),
        each,
    )


def _begun(count: int, name: str) -> str:
    """Said beside a score that leaves held-out cases out, with a space before it."""
    return (
        f" The accepted {_verb(count, 'mask', 'masks')} of {count} other held-out "
        f"{_verb(count, 'case', 'cases')} began as {name}'s own, so "
        f"{_verb(count, 'it is', 'they are')} not scored."
    )


def _asked(settings: LabelWork, baseline: str | None) -> str:
    """What the run asks of a local model, in the few words that stand beside a score."""
    parts = [_score(settings.dice_floor)]
    if settings.case_floor > 0:
        parts.append(f"every case {_score(settings.case_floor)}")
    if baseline:
        parts.append(f"not below {baseline}")
    return ", ".join(parts)


def _day(at: datetime) -> str:
    """The day of a moment, as a sentence states it. A day needs its time zone."""
    at = at.astimezone(UTC)
    return f"{at.day} {at:%B %Y} (UTC)"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _verb(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


def _too_few_held_out(needed: int, held_out: int) -> str:
    """A split that can never reach the comparison is said early, while it is cheap to change."""
    return (
        f"Only {_plural(held_out, 'patient group')} {_verb(held_out, 'is', 'are')} held out "
        f"and a comparison needs {needed}. Import more cases, or lower the number under Advanced."
    )


def _too_few_accepted(needed: int, accepted: int, begun: int = 0, name: str = "") -> str:
    """Why a comparison waits: fewer held-out patient groups are accepted than it needs.

    `begun` are the accepted held-out groups that are not counted, because their accepted
    masks began as masks of the label's own model, which `name` names.
    """
    if not begun:
        return (
            f"{accepted} of {_plural(needed, 'held-out patient group')} "
            f"{_verb(needed, 'is', 'are')} accepted. The comparison needs more."
        )
    return (
        f"A comparison needs {_plural(needed, 'accepted held-out patient group')} whose masks "
        f"were not begun by the model, and there {_verb(accepted, 'is', 'are')} {accepted}. "
        f"The accepted masks of {_plural(begun, 'other held-out patient group')} began as "
        f"{name}'s own, so they are not scored."
    )


def _listed(names: list[str]) -> str:
    """Case names as a sentence lists them: the first few, then how many more."""
    shown, more = names[:NAMED], len(names) - NAMED
    if more > 0:
        return ", ".join(shown) + f" and {more} more"
    return " and ".join([", ".join(shown[:-1]), shown[-1]] if len(shown) > 1 else shown)


def _none_now(name: str) -> str:
    """Said of the first annotations while every case without a mask is held by other work."""
    return f'No case can get a first mask of "{name}" now.'


def _without(name: str, cases: LabelCases) -> str:
    """How many cases have no mask of the label, and how many of them can get one now.

    A case that is submitted without the label, or that has other work under way, has
    no mask of it either. Generate masks takes neither, so they are not counted as
    cases that a first annotation can be made of.
    """
    ready, without = cases.open.total, cases.waiting.total + cases.other_labels
    if ready == without:
        return f'{_plural(ready, "case")} {_verb(ready, "has", "have")} no mask of "{name}" yet.'
    return (
        f'{ready} of the {without} cases without a mask of "{name}" can get a first annotation now.'
    )


def shape_flags(jobs: list[Job], label_id: int) -> set[str]:
    """Generated masks whose shape checks found something on this label.

    A mask is checked when it is generated, and a corrected mask when it is kept.
    """
    flagged: set[str] = set()
    for job in jobs:
        if job.kind not in {"batch_annotate", "mask_check"}:
            continue
        for entry in _entries(job):
            check = entry.get("correction") if job.kind == "mask_check" else entry
            if not isinstance(check, dict):
                continue
            proposal_id, issues = check.get("proposal_id"), check.get("issues")
            if (
                isinstance(proposal_id, str)
                and isinstance(issues, list)
                and any(
                    isinstance(issue, dict)
                    and issue.get("label_id") == label_id
                    and issue.get("findings")
                    for issue in issues
                )
            ):
                flagged.add(proposal_id)
    return flagged


class LabelAgent:
    def __init__(
        self,
        store: Store,
        artifacts: Artifacts,
        models: Models,
        jobs: Jobs,
        datasets: Datasets,
        scorer: ValidationScorer,
        learning: Learning,
        selection: Selection,
        batch: BatchAnnotations,
        checks: MaskChecks,
    ):
        self.store, self.artifacts, self.models, self.jobs = store, artifacts, models, jobs
        self.datasets, self.scorer, self.learning = datasets, scorer, learning
        self.selection, self.batch, self.checks = selection, batch, checks

    # What is read.

    @staticmethod
    def _settings(session: Session, project_id: str, label_id: int) -> tuple[LabelWork, bool]:
        try:
            return session.get(LabelWork, record_id(project_id, label_id)), True
        except NotFound:
            # Settings that nobody saved read the same every time: they are as old as the
            # project, not as the read. A page that compares two reads sees no change.
            return (
                LabelWork(
                    id=record_id(project_id, label_id),
                    project_id=project_id,
                    label_id=label_id,
                    created_at=session.get(Project, project_id).created_at,
                ),
                False,
            )

    def _facts(self, session: Session, project_id: str, label_id: int, user_id: str = "") -> Facts:
        """Read a label. `user_id` is the manager who asks: a check is planned for the
        generated masks that this account could submit."""
        # The record of who belongs to a project, not a case's place in a split.
        from monailabel.core.models import Membership as Member
        from monailabel.server.drafts import MaskDraft, resolve_prepared

        project = session.get(Project, project_id)
        label = next((x for x in project.labels if x.id and x.id == label_id), None)
        if label is None:
            raise NotFound("Label", str(label_id))
        settings, stored = self._settings(session, project_id, label_id)
        models = session.list(ModelRecord, project_id)
        learners = session.list(Learner, project_id)
        learner = next(
            (x for x in learners if x.id == settings.learner_id and not x.archived), None
        )
        split = None
        if learner:
            split = next(
                (x for x in session.list(ModelSplit, project_id) if x.learner_id == learner.id),
                None,
            )
        versions = sorted(
            (m for m in models if learner and m.learner_id == learner.id and not m.archived),
            key=lambda m: (m.created_at, m.id),
        )
        sources = cases(session, project_id)
        related = components(sources)
        excluded = reserved(session, project_id)
        division = divide(
            learner.id if learner else "", settings.held_out_percent, split, related, excluded
        )
        groups = {item.id: key for key, items in related.items() for item in items}
        decisions = {d.annotation_id: d for d in session.list(ReviewDecision, project_id)}
        jobs = session.list(Job, project_id)
        flags = shape_flags(jobs, label_id)
        generated: dict[str, Proposal] = {}
        elsewhere: set[str] = set()
        proposals = {p.id: p for p in session.list(Proposal, project_id)}
        for proposal in proposals.values():
            if (
                proposal.status == "pending"
                and not proposal.editor_owner_id
                and proposal.slice is None
                and proposal.volume_plane is None
                and proposal.image_region is None
            ):
                if label_id in proposal.label_ids:
                    generated[proposal.asset_id] = proposal
                else:
                    elsewhere.add(proposal.asset_id)
        # Asked of the pool that Generate masks chooses from, so that the cases counted
        # here as open are the ones a first annotation would take.
        ready = pool(
            session, project_id, SelectionRequest(kind="volume3d"), preparer_id=user_id or None
        )
        kinds: Counter[str] = Counter(video=len(session.list(VideoAsset, project_id)))
        listed: list[Case] = []
        for asset in session.list(Asset, project_id):
            if asset.slide is not None:
                kinds["slide"] += 1
                continue
            if asset.kind != "volume3d":
                kinds["image"] += 1
                continue
            kinds["volume"] += 1
            state: State = "waiting"
            annotation = decision = None
            flagged = False
            if asset.annotation_id:
                annotation = session.get(Annotation, asset.annotation_id)
                if annotation.regions is None and {0, label_id} <= set(annotation.covered_labels):
                    decision = decisions.get(annotation.id)
                    accepted = decision is not None and decision.verdict == "accepted"
                    state = "accepted" if accepted else "submitted"
                else:
                    state = "other"
            elif (found := generated.get(asset.id)) and found.base_revision == asset.revision:
                state, flagged = "generated", found.id in flags
            listed.append(
                Case(
                    asset,
                    groups[asset.id],
                    division.saved[groups[asset.id]],
                    state,
                    flagged,
                    annotation,
                    decision,
                    found if state == "generated" else None,
                )
            )
        eligible = generated_masks(session, project_id, user_id)
        drafts = session.list(MaskDraft, project_id)
        edits = {
            draft.proposal_id
            for draft in drafts
            if draft.user_id == user_id
            and draft.mode == "annotation"
            and draft.proposal_id in eligible
            and not resolve_prepared(session, self.artifacts, draft).prepared
        }
        # The cases whose generated mask someone is editing: My Work lists such a mask
        # as a saved edit of theirs, not among the generated masks.
        unsent = {case.asset.id for case in listed if case.state == "generated"}
        editing = {
            draft.asset_id
            for draft in drafts
            if draft.mode == "annotation"
            and draft.asset_id in unsent
            and not resolve_prepared(session, self.artifacts, draft).prepared
        }
        looked = looked_at(jobs)
        checkable: dict[str, Proposal] = {}
        edited = 0
        for case in listed:
            mask = case.proposal
            if mask is None or mask.id not in eligible or mask.id in looked:
                continue
            if mask.id in edits:
                edited += 1
            else:
                checkable[case.asset.id] = mask
        members = session.list(Member, project_id)

        def managing(user: str | None) -> User | None:
            """The account, while it is active and manages this project."""
            if not user:
                return None
            try:
                account = session.get(User, user)
            except NotFound:
                return None
            manages = account.is_admin or any(
                m.user_id == account.id and Role.MANAGER in m.roles for m in members
            )
            return account if account.active and manages else None

        manager = managing(settings.auto_accept_by)
        course = course_of(session, project_id, label_id)
        started = {step.job_id for step in course.taken.values()} if course else set()
        ids = {m.id for m in versions}
        evaluations: list[tuple[Evaluation, int]] = []
        scored: dict[str, dict[str, str]] = {}
        for evaluation in session.list(Evaluation, project_id):
            if evaluation.candidate_id not in ids:
                continue
            samples: list[Sample] = []
            if evaluation.snapshot_id:
                samples = session.get(Snapshot, evaluation.snapshot_id).samples
            elif evaluation.evaluation_version_id:
                samples = session.get(
                    EvaluationSetVersion, evaluation.evaluation_version_id
                ).samples
            held = set(evaluation.validation_assets)
            scored[evaluation.id] = {
                s.asset_id: s.group_id
                for s in samples
                if s.split == Split.VALIDATION and s.asset_id in held
            }
            evaluations.append((evaluation, len(set(scored[evaluation.id].values()))))
        standing = [
            case.annotation
            for case in listed
            if case.annotation is not None and case.membership == "held_out"
        ]
        comparisons = [
            c
            for c in session.list(LabelComparison, project_id)
            if c.label_id == label_id and c.model_id in ids
        ]
        origins = began_as(
            session,
            project_id,
            label_id,
            [
                *((a.asset_id, a.revision) for a in standing),
                *((c.asset_id, c.revision) for e, _ in evaluations for c in e.cases),
                *(
                    (x.asset_id, x.revision)
                    for c in comparisons
                    for x in c.cases
                    if x.revision is not None
                ),
            ],
            standing,
            proposals,
        )
        return Facts(
            project=project,
            label=label,
            settings=settings,
            stored=stored,
            models=models,
            learners=learners,
            learner=learner,
            split=split,
            versions=versions,
            cases=listed,
            kinds=kinds,
            related=related,
            excluded=excluded,
            evaluations=evaluations,
            origins=origins,
            scored=scored,
            comparisons=comparisons,
            reports=[r for r in session.list(TrainingReport, project_id) if r.model_id in ids],
            active=[j for j in jobs if j.status not in TERMINAL_STATUSES],
            promotions=[p for p in session.list(Promotion, project_id) if label_id in p.label_ids],
            checkable=checkable,
            edited=edited,
            editing=len(editing),
            looked=looked,
            manager=manager,
            continuing=managing(settings.continues_by) if settings.continues else None,
            sender=managing(settings.sends_by) if settings.sends else None,
            course=course,
            ended={j.id: j for j in jobs if j.id in started and j.status in TERMINAL_STATUSES},
            eligible=frozenset(eligible),
            open=frozenset(asset.id for asset in ready.assets),
            elsewhere=frozenset(elsewhere),
            batches=sorted(
                job.created_at
                for job in jobs
                if learner
                and job.kind == "batch_annotate"
                and job.created_at >= learner.created_at
                and isinstance(wanted := job.request.get("label_ids"), list)
                and label_id in wanted
                and (job.status not in TERMINAL_STATUSES or job.result.get("proposal_ids"))
            ),
        )

    # What is worked out from it.

    def _routing(self, facts: Facts, model_id: str | None = None) -> Routing:
        """Whether a local specialist supports the label, and which one annotates first."""
        name, project = facts.label.name, facts.project
        specialists = [m for m in facts.models if not m.archived and anatomy.inherited(m)]
        able = [
            m
            for m in specialists
            if anatomy.supports(m.provider, name) and self.models.configured(m)
        ]
        if model_id is not None:
            chosen = next((m for m in able if m.id == model_id), None)
            if chosen is None:
                raise DomainError(f'Choose a local specialist model that supports "{name}".')
        elif not able:
            words: list[str] = []
            for model in specialists:
                known = {normalize(target) for target in anatomy.targets(model.provider)}
                words.extend(
                    w
                    for w in get_close_matches(normalize(name), sorted(known), n=3, cutoff=0.6)
                    if w not in words
                )
            return Routing("unknown", None, words[:3])
        else:
            # The label's own default first, then the project's, then a pretrained base.
            chosen = next(
                (
                    m
                    for wanted in (
                        project.defaults.get(facts.label.id),
                        project.annotation_model_id,
                    )
                    for m in able
                    if m.id == wanted
                ),
                next((m for m in able if m.read_only), able[0]),
            )
        return Routing("override" if facts.settings.treat_as_new else "known", chosen, [])

    @staticmethod
    def _vision(model: ModelRecord) -> HostedVision:
        config = parse_config(model)
        host = httpx.URL(config.url).host
        provider = next(
            (
                service.name
                for service in SERVICES.values()
                if config.url in (service.inference_url, service.responses_url)
            ),
            "Custom endpoint",
        )
        identity = [model.id, model.provider, config.url, config.model]
        return HostedVision(
            id=model.id,
            name=model.name,
            provider=provider,
            host=host,
            target=hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
        )

    def _vision_models(self, facts: Facts) -> list[HostedVision]:
        # Read saved credentials outside the workspace transaction. A configured
        # project default comes first, followed by the existing catalog order.
        choices = [
            self._vision(model)
            for model in facts.models
            if not model.archived
            and model.provider in VISION_PROVIDERS
            and self.models.configured(model)
        ]
        return sorted(choices, key=lambda m: m.id != facts.project.annotation_model_id)

    def _hosted(
        self, facts: Facts, choices: list[HostedVision] | None = None
    ) -> HostedVision | None:
        options = self._vision_models(facts) if choices is None else choices
        selected = facts.settings.vision_model_id
        if selected:
            return next((item for item in options if item.id == selected), None)
        return options[0] if options else None

    @staticmethod
    def _route_sentence(facts: Facts, routing: Routing, hosted: HostedVision | None) -> str:
        name = facts.label.name
        if routing.route == "known" and routing.specialist:
            return (
                f'{routing.specialist.name} supports "{name}" and makes its first annotations '
                "on this server."
            )
        start = (
            f'"{name}" is treated as a new label, so {routing.specialist.name} is left out'
            if routing.specialist
            else f'No local specialist model in this project supports "{name}"'
        )
        if hosted is None:
            if facts.settings.vision_model_id:
                return f"{start}. {VISION_UNAVAILABLE}"
            return (
                f"{start}, and no hosted vision model is set up to help with its first annotations."
            )
        joint = " and" if routing.specialist else ", so"
        return (
            f"{start}{joint} {hosted.name} helps make its first annotations, which sends "
            f"images to {hosted.host}."
        )

    @staticmethod
    def _refusal(kinds: Counter[str]) -> str | None:
        if kinds["volume"]:
            return None
        if kinds["slide"] or kinds["video"]:
            return SLIDES_AND_VIDEO
        return VOLUMES_ONLY if kinds["image"] else NO_VOLUMES

    @staticmethod
    def _tallies(facts: Facts) -> LabelCases:
        totals: Counter[str] = Counter()
        held: Counter[str] = Counter()
        for case in facts.cases:
            if case.membership == "evaluation_only":
                totals["evaluation_only"] += 1
                continue
            if case.state == "other":
                totals["other_labels"] += 1
                continue
            # Before New label is started no case has a place, and none is late.
            totals["unassigned"] += bool(facts.learner) and case.membership == "unassigned"
            names: list[str] = [case.state]
            if case.flagged:
                names.append("flagged")
            if case.state == "waiting" and case.asset.id in facts.open:
                names.append("open")
            for name in names:
                totals[name] += 1
                held[name] += case.membership == "held_out"

        def tally(name: str) -> Tally:
            return Tally(total=totals[name], held_out=held[name])

        return LabelCases(
            waiting=tally("waiting"),
            open=tally("open"),
            generated=tally("generated"),
            flagged=tally("flagged"),
            submitted=tally("submitted"),
            accepted=tally("accepted"),
            evaluation_only=totals["evaluation_only"],
            other_labels=totals["other_labels"],
            unassigned=totals["unassigned"],
        )

    @staticmethod
    def _groups(facts: Facts) -> tuple[LabelGroups, int]:
        """Patient groups, and how many held-out ones have a mask of this label under way."""
        members: dict[str, list[Case]] = {}
        for case in facts.cases:
            members.setdefault(case.group, []).append(case)
        result: Counter[str] = Counter()
        under_way = 0
        mine = {m.id for m in facts.versions}

        def scorable(case: Case) -> bool:
            """Whether a comparison can score the case: it is accepted, and its accepted
            mask did not begin as a mask of the label's own training setup."""
            mask = case.annotation
            return (
                case.state == "accepted"
                and mask is not None
                and not mine & facts.origins.get((mask.asset_id, mask.revision), frozenset())
            )

        for cohort in members.values():
            place = cohort[0].membership
            if place == "evaluation_only":
                continue
            result["total"] += 1
            result["held_out"] += place == "held_out"
            if place == "held_out" and any(
                c.state in {"generated", "submitted", "accepted"} for c in cohort
            ):
                under_way += 1
            if any(c.state == "accepted" for c in cohort):
                result["accepted"] += 1
                result["accepted_training"] += place == "training"
                result["accepted_held_out"] += place == "held_out"
                result["scorable_held_out"] += place == "held_out" and any(
                    scorable(c) for c in cohort
                )
        return (
            LabelGroups(
                total=result["total"],
                held_out=result["held_out"],
                accepted=result["accepted"],
                accepted_training=result["accepted_training"],
                accepted_held_out=result["accepted_held_out"],
                scorable_held_out=result["scorable_held_out"],
            ),
            under_way,
        )

    @staticmethod
    def _verdict(facts: Facts, routing: Routing) -> Verdict | None:
        """What the run asks of a trained version, and whether the latest one meets it.

        Enough held-out patient groups, a Dice of at least the floor and, where a
        specialist annotates the label, a Dice not below the specialist's on the held-out
        cases whose accepted masks did not begin as the specialist's own. Then every
        held-out case on its own: a pooled Dice can hide one case that came out wrong.
        Nothing follows from it but what is said: people choose the model they use.
        """
        if not facts.versions:
            return None
        latest, label, settings = facts.versions[-1], facts.label.id, facts.settings
        baseline: str | None = None
        beside: Beside | None = None
        if routing.route == "known" and routing.specialist:
            baseline = routing.specialist.name
            scored = [
                (e, n)
                for e, n in facts.evaluations
                if e.candidate_id == latest.id
                and e.baseline_id == routing.specialist.id
                and label in e.candidate.per_class
                and label in e.baseline.per_class
            ]
            if not scored:
                return Verdict(
                    latest,
                    f"{latest.name} has no score against {baseline} on held-out cases yet.",
                )
            evaluation, counted = scored[-1]
            evidence = evaluation.id
            seen = {c.asset_id for c in evaluation.cases}
            reading = _reading(
                facts,
                [(c.asset_id, c.revision, c.candidate_dice) for c in evaluation.cases],
                evaluation.candidate.per_class[label],
                counted,
                len(evaluation.validation_assets),
                facts.scored.get(evaluation.id, {}),
            )
            beside = _beside(facts, evaluation, baseline, reading.skip)
        else:
            own = [c for c in facts.comparisons if c.model_id == latest.id]
            if not own:
                return Verdict(latest, f"{latest.name} has no score on held-out cases yet.")
            evidence = own[-1].id
            seen = {c.asset_id for c in own[-1].cases}
            reading = _reading(
                facts,
                [(c.asset_id, c.revision, c.dice) for c in own[-1].cases],
                own[-1].dice,
                own[-1].held_out_groups,
                own[-1].held_out_cases,
                {case.asset.id: case.group for case in facts.cases},
            )
        # A held-out case whose accepted mask began as a mask of this training setup is
        # no measurement of it. The score is read on the others, and so are its groups.
        # The cases left out are the ones a stored comparison scored all the same, and
        # the accepted ones that a comparison did not take for that reason, as they stand.
        mine = {m.id for m in facts.versions}
        groups, each = reading.groups, reading.each
        left = reading.own + sum(
            1
            for case in facts.cases
            if case.membership == "held_out"
            and case.state == "accepted"
            and case.annotation is not None
            and case.asset.id not in seen
            and mine
            & facts.origins.get((case.annotation.asset_id, case.annotation.revision), frozenset())
        )
        begun = _begun(left, latest.name) if left else ""
        compared = baseline is None
        needs = (
            f"A comparison needs {_plural(settings.min_held_out, 'held-out patient group')} "
            "whose masks were not begun by the model."
        )
        if reading.dice is None:
            return Verdict(
                latest,
                f"{latest.name} has no score on held-out cases yet: the accepted "
                f"{_verb(reading.own, 'mask', 'masks')} of the "
                f"{_plural(reading.own, 'held-out case')} it was "
                f"scored on began as its own. {needs}",
                evidence_id=evidence,
                comparison=compared,
                baseline=baseline,
                own=left,
            )
        dice = reading.dice
        lowest = _lowest(facts, each)
        passes = recompare = False
        # What the specialist's score says is said beside the version's: its score on
        # the same cases, or why it has none of its own.
        base = beside.dice if beside else None
        ours = beside.version if beside else None
        said = beside.said(latest.name) if beside else ""
        if groups < settings.min_held_out:
            sentence = (
                f"{latest.name} scored {_score(dice)} on "
                f"{_plural(groups, 'held-out patient group')}.{begun} {needs}"
                if left
                else f"{latest.name} scored {_score(dice)} on "
                f"{_plural(groups, 'held-out patient group')}, and this run asks for a "
                f"comparison on {settings.min_held_out}.{said}"
            )
        elif dice < settings.dice_floor:
            sentence = (
                f"{latest.name} scored {_score(dice)} on held-out cases, below "
                f"{_score(settings.dice_floor)}.{begun}{said} {TRAINS_AGAIN}"
            )
        elif beside and base is not None and ours is not None and ours < base:
            sentence = (
                f"{latest.name} scored {_score(ours)} on the {beside.there}, below "
                f"{baseline}, which scored {_score(base)} on "
                f"{_verb(beside.cases, 'it', 'them')}.{begun} {TRAINS_AGAIN}"
                if beside.cases is not None
                else f"{latest.name} scored {_score(dice)} on held-out cases, below {baseline}, "
                f"which scored {_score(base)} on the same cases.{begun} {TRAINS_AGAIN}"
            )
        elif settings.case_floor > 0 and not each:
            # Scored before each case's own Dice was kept. What cannot be read does not pass.
            recompare = True
            sentence = (
                f"{latest.name} scored {_score(dice)} on held-out cases, but that comparison "
                "kept no score for each case. Compare it again."
            )
        elif settings.case_floor > 0 and lowest and lowest[1] < settings.case_floor:
            sentence = (
                f"{latest.name} scored {_score(dice)} on held-out cases, but {lowest[0]} scored "
                f"{_score(lowest[1])} on its own, below {_score(settings.case_floor)}."
                f"{begun}{said} {TRAINS_AGAIN}"
            )
        else:
            passes = True
            # The specialist is part of what was asked only where it has a score.
            asked = _asked(settings, baseline if base is not None else None)
            sentence = (
                f"{latest.name} scored {_score(dice)} on "
                f"{_plural(groups, 'held-out patient group')}, which meets what this run asks "
                f"of a local model ({asked}).{begun}{said} "
                # After a sentence about other cases or another model, "it" would be those.
                f"Choose {latest.name if said or begun else 'it'} wherever a model is chosen."
            )
        return Verdict(
            latest,
            sentence,
            passes,
            evidence,
            compared,
            dice,
            baseline,
            base,
            beside.cases if beside else None,
            ours if beside and beside.cases is not None else None,
            beside.own if beside else 0,
            groups,
            lowest,
            recompare,
            left,
        )

    @staticmethod
    def _checked(facts: Facts) -> LabelChecks:
        """What finished checks said about the generated masks that wait now."""
        counts: Counter[str] = Counter()
        for case in facts.cases:
            entry = facts.looked.get(case.proposal.id) if case.proposal else None
            if entry is None:
                continue
            said = outcome_of(entry, facts.label.id)
            counts["masks"] += 1
            counts["slices"] += (
                len(said.passed) + len(said.corrected) + len(said.flagged) + said.unanswered
            )
            counts["flagged"] += len(said.corrected) + len(said.flagged)
            counts["corrected"] += len(said.corrected)
            counts["left"] += len(said.flagged)
            counts["not_judged"] += said.unanswered
        return LabelChecks(
            unchecked=len(facts.checkable),
            masks=counts["masks"],
            slices=counts["slices"],
            flagged=counts["flagged"],
            corrected=counts["corrected"],
            left=counts["left"],
            not_judged=counts["not_judged"],
        )

    @staticmethod
    def _under_way(facts: Facts) -> dict[str, str]:
        """This label's own work that is queued or running, each with its sentence."""
        learner, label = facts.learner, facts.label
        ids = {m.id for m in facts.versions}
        waiting = {case.asset.id for case in facts.cases if case.proposal}
        found: dict[str, str] = {}
        for job in facts.active:
            request = job.request
            if job.kind == "train" and learner and request.get("learner_id") == learner.id:
                found["train"] = f"Training of {learner.name} is queued or running."
            elif (job.kind == "evaluate" and request.get("candidate_id") in ids) or (
                job.kind == "label_compare" and request.get("label_id") == label.id
            ):
                found["compare"] = "A comparison on held-out cases is queued or running."
            elif job.kind == "batch_annotate":
                wanted = request.get("label_ids")
                if isinstance(wanted, list) and label.id in wanted:
                    found["generate"] = f'Generating masks of "{label.name}" is queued or running.'
            elif job.kind == "mask_check":
                asked = request.get("asset_ids")
                if isinstance(asked, list) and waiting.intersection(
                    asset_id for asset_id in asked if isinstance(asset_id, str)
                ):
                    found["check"] = (
                        f'A check of generated masks of "{label.name}" is queued or running.'
                    )
        return found

    def _steps(
        self,
        facts: Facts,
        routing: Routing,
        hosted: HostedVision | None,
        tallies: LabelCases,
        groups: LabelGroups,
        verdict: Verdict | None,
        checks: LabelChecks,
    ) -> tuple[list[StepState], Step, str, list[Step], set[Action]]:
        """Every step with whether it can run now, the one New label proposes, the steps
        that are finished as the label stands, and the steps it would propose if each
        were its turn: several can be wanted at once, and one is proposed."""
        name, settings, learner = facts.label.name, facts.settings, facts.learner
        refusal = self._refusal(facts.kinds)
        if refusal:
            return [], "unsupported", refusal, [], set()
        if learner is None:
            sentence = (
                f'Start New label for "{name}". It creates the training setup and chooses '
                "the held-out patient groups, which a person always reviews."
            )
            start = StepState(action="start", available=True, proposed=True, sentence=sentence)
            return [start], "start", sentence, [], set()
        busy = self._under_way(facts)
        waiting, ready = tallies.waiting, tallies.open
        offers: dict[Action, tuple[bool, bool, str]] = {}

        # A case that waits is not always one that Generate masks can take: it may have
        # a mask of another label under way. The count is of the cases it can take now.
        none_now = _none_now(name)
        if not waiting.total:
            offers["first"] = (
                False,
                False,
                none_now
                if tallies.other_labels
                else f'No case waits for a first mask of "{name}".',
            )
        elif routing.route == "known" and routing.specialist:
            offers["first"] = (
                (
                    True,
                    True,
                    f"{_without(name, tallies)} {routing.specialist.name} can annotate "
                    f"{_verb(ready.total, 'it', 'them')} on this server.",
                )
                if ready.total
                else (False, False, none_now)
            )
        elif hosted is None:
            offers["first"] = (
                False,
                False,
                VISION_UNAVAILABLE if facts.settings.vision_model_id else NO_HOSTED,
            )
        elif not (drawers := first_annotation.segmenters(facts.models)):
            offers["first"] = False, False, NO_SEGMENTER
        elif not ready.total:
            offers["first"] = False, False, none_now
        else:
            offers["first"] = (
                True,
                True,
                f"{_without(name, tallies)} {hosted.name} can find it on a few slices of "
                f"each and {drawers[0].name} draw the mask on this server, which sends images "
                f"to {hosted.host}.",
            )

        unchecked = checks.unchecked
        if not unchecked:
            offers["check"] = False, False, f'No generated mask of "{name}" waits for a check.'
        elif hosted is None:
            offers["check"] = (
                False,
                False,
                VISION_UNAVAILABLE if facts.settings.vision_model_id else NO_MODEL,
            )
        elif "check" in busy:
            offers["check"] = False, False, busy["check"]
        else:
            # Proposed where a specialist made the masks: a hosted model then looks at
            # them before a person does. Elsewhere it is offered and not proposed.
            offers["check"] = (
                True,
                routing.route == "known",
                f'{_plural(unchecked, "generated mask")} of "{name}" '
                f"{_verb(unchecked, 'has', 'have')} had no check. {hosted.name} can look "
                f"at {_verb(unchecked, 'it', 'them')}, which sends images to {hosted.host}.",
            )

        accepted = groups.accepted
        # A label that goes on by itself is not proposed its training: it starts it.
        comes = "starts" if settings.continues and facts.continuing else "is proposed"
        trained = len(set(verdict.model.training_groups)) if verdict else 0
        again = math.ceil(trained * (1 + settings.retrain_growth_percent / 100))
        able = bool(groups.accepted_training and groups.accepted_held_out) and "train" not in busy
        if not verdict:
            proposed = able and accepted >= settings.train_at
            sentence = (
                f"{_plural(accepted, 'patient group')} {_verb(accepted, 'is', 'are')} accepted "
                f'for "{name}": {groups.accepted_training} to train {learner.name} and '
                f"{groups.accepted_held_out} held out to score it."
                if proposed
                else f"{accepted} of {settings.train_at} patient groups are accepted. Training "
                f"{comes} at {settings.train_at}, with at least one of them held out."
            )
        else:
            proposed = able and groups.accepted_training >= again > trained
            sentence = (
                f"{learner.name} was trained on {_plural(trained, 'patient group')}; "
                f"{groups.accepted_training} of its training groups "
                f"{_verb(groups.accepted_training, 'is', 'are')} accepted now. "
                + ("Train it again." if proposed else f"Training {comes} again at {again}.")
            )
        # A split that holds out fewer groups than a comparison needs can never reach one,
        # however many cases are accepted. That is said where the manager looks, not only
        # in a note.
        never = (
            _too_few_held_out(settings.min_held_out, groups.held_out)
            if groups.held_out < settings.min_held_out
            else None
        )
        if never:
            sentence = f"{sentence} {never}"
        offers["train"] = able, proposed, sentence

        # A comparison counts the held-out groups it can score: one whose accepted masks
        # began as the label's own model's masks is not among them.
        scorable = groups.scorable_held_out
        enough = scorable >= settings.min_held_out
        short = never or _too_few_accepted(
            settings.min_held_out, scorable, groups.accepted_held_out - scorable, learner.name
        )
        if not verdict:
            offers["compare"] = False, False, f"Train {learner.name} before comparing it."
        else:
            running = "compare" in busy
            stale = verdict.evidence_id is None or verdict.groups < settings.min_held_out
            # A comparison that kept no score for each case cannot settle the rule either.
            again = stale or verdict.recompare
            offers["compare"] = (
                enough and not running,
                enough and not running and again,
                verdict.sentence
                if enough and not stale
                else f"Compare {verdict.model.name} on "
                f"{_plural(scorable, 'held-out patient group')}."
                if enough
                else short,
            )

        # The comparison is the last step: New label says how the version scored and
        # changes no default. More masks are made after the review, by the model that
        # made the first ones.
        order: tuple[Literal["compare", "train", "check"], ...] = ("compare", "train", "check")
        proposal = next((action for action in order if offers[action][1]), None)
        review = tallies.generated.total + tallies.submitted.total
        step: Step
        if proposal:
            step, sentence = proposal, offers[proposal][2]
        elif waits := self._waits(name, tallies, checks):
            step, sentence = "review", waits
        elif waiting.total:
            # Also when it cannot run from here: this is where the label is.
            step, sentence = "first", offers["first"][2]
        else:
            step, sentence = "done", f'Nothing waits for "{name}". Import more volumes to go on.'
            if verdict:
                # Where the label stands: how its latest version scored, and whether that
                # meets what the run asks. Otherwise only the record would say so.
                standing = verdict.sentence
                if never:
                    # No comparison can be made: say why, and not only that none was.
                    standing = never if verdict.evidence_id else f"{standing} {never}"
                sentence = f"{standing} {sentence}"
        states = [
            StepState(
                action="start",
                available=False,
                proposed=False,
                sentence=f'New label is started for "{name}" with {learner.name}.',
            ),
            *(
                StepState(
                    action=action,
                    available=offers[action][0],
                    proposed=action == step,
                    sentence=offers[action][2],
                )
                for action in ("first", "check", "train", "compare")
            ),
        ]
        # A step is finished when it has been done and nothing of it is left to do now.
        # Marked, so that a step behind the label does not read as one not yet reached.
        masks = tallies.generated.total + tallies.submitted.total + tallies.accepted.total
        # A check stays finished after a person decided on the masks that it looked at.
        looked = checks.masks > 0 or any(
            said.passed or said.corrected or said.flagged
            for said in (outcome_of(entry, facts.label.id) for entry in facts.looked.values())
        )
        finished: dict[Step, bool] = {
            "start": True,
            "first": not waiting.total and not tallies.other_labels and masks > 0,
            "check": looked and not checks.unchecked,
            "review": not review and tallies.accepted.total > 0,
            "train": verdict is not None and not offers["train"][1],
            "compare": verdict is not None
            and verdict.evidence_id is not None
            and verdict.groups >= settings.min_held_out
            and not verdict.recompare,
        }
        return (
            states,
            step,
            sentence,
            [key for key, done in finished.items() if done],
            {action for action, offer in offers.items() if offer[1]},
        )

    @staticmethod
    def _waits(name: str, tallies: LabelCases, checks: LabelChecks) -> str | None:
        """The masks of the label that wait for a person, in one sentence, when any do."""
        review = tallies.generated.total + tallies.submitted.total
        if not review:
            return None
        held = tallies.generated.held_out + tallies.submitted.held_out
        sentence = (
            f"{_plural(tallies.generated.total, 'generated mask')} and "
            f'{_plural(tallies.submitted.total, "submitted case")} of "{name}" '
            f"{_verb(review, 'waits', 'wait')} for a person; {held} of them "
            f"{_verb(held, 'is', 'are')} held out."
        )
        if checks.masks:
            sentence += (
                f" A check looked at {_plural(checks.masks, 'generated mask')}: "
                f"{_plural(checks.flagged, 'slice')} flagged, {checks.corrected} corrected, "
                f"{checks.left} left for a person, {checks.not_judged} not judged."
            )
        return sentence

    def _going(
        self,
        facts: Facts,
        routing: Routing,
        hosted: HostedVision | None,
        tallies: LabelCases,
        checks: LabelChecks,
        verdict: Verdict | None,
        steps: list[StepState],
        wanted: set[Action],
        step: Step,
        sentence: str,
    ) -> tuple[LabelProgress | None, str | None]:
        """Where New label stands with a started label, and what it says beside that.

        None for a label that is not started: there is nothing to follow yet.
        """
        learner, settings, label = facts.learner, facts.settings, facts.label
        if learner is None:
            return None, None
        busy = self._under_way(facts)
        on = not settings.paused and settings.continues and facts.continuing is not None
        # Every case without a mask may be held by other work: a draft that a person has
        # open, an assignment, a mask of another label. Then New label waits for those
        # people and for no manager, and says how many cases and why.
        in_use = None
        first = next((s for s in steps if s.action == "first"), None)
        if first is not None and not first.available and first.sentence == _none_now(label.name):
            closed = self._closed(facts, tallies)
            accepted = tallies.accepted.total
            if closed:
                in_use = (
                    f'{_plural(accepted, "case")} of "{label.name}" '
                    f"{_verb(accepted, 'is', 'are')} accepted. {closed}"
                    if accepted
                    else closed
                )
        going = turn(
            steps=steps,
            wanted=wanted,
            done=sentence,
            review=self._waits(label.name, tallies, checks),
            busy=list(busy.values()),
            waiting=tallies.waiting.total,
            sends_first=not (routing.route == "known" and routing.specialist),
            destination=f"{hosted.name} at {hosted.host}" if hosted else None,
            approved=approves(settings, facts.sender, hosted),
            auto_accept=settings.auto_accept,
            course=facts.course,
            ended=facts.ended,
            in_use=in_use,
        )
        state, said, takes, note = going.state, going.sentence, going.takes, going.note
        at: Step = "review" if state == "review" else "done" if state == "done" else step
        moved = takes or going.at
        if moved:
            at = moved
        after = None
        if settings.paused:
            state, said, takes, note, at = "paused", PAUSED, None, None, step
        elif not on:
            # A manager confirms each step: where the label stands is what the steps say.
            state, said, takes, note, at = "off", sentence, None, None, step
            after = MANAGER_GONE if settings.continues and settings.continues_by else NOT_YET
        elif state == "review":
            # What the review leads to, so that the people who review know what follows.
            ahead = next((s.sentence for s in steps if s.action == "train"), None)
            after = f"{GOES_ON} {ahead}" if ahead else GOES_ON
        elif state == "people":
            after = FREE_AGAIN
        work = next(
            (
                job
                for job in facts.active
                if (job.kind == "train" and job.request.get("learner_id") == learner.id)
                or (job.kind == "label_compare" and job.request.get("label_id") == label.id)
                or (
                    job.kind == "evaluate"
                    and job.request.get("candidate_id") in {m.id for m in facts.versions}
                )
                or (
                    job.kind == "batch_annotate"
                    and isinstance(asked := job.request.get("label_ids"), list)
                    and label.id in asked
                )
                or (job.kind == "mask_check" and "check" in busy)
            ),
            None,
        )
        doing: Action | None = None
        if work:
            # Which step of the list the work is. Masks of the label are its
            # annotations, whichever model a person or New label made them with.
            doing = (
                "train"
                if work.kind == "train"
                else "check"
                if work.kind == "mask_check"
                else "compare"
                if work.kind in ("label_compare", "evaluate")
                else "first"
            )
            if on:
                at = doing
        standing = None
        if verdict:
            # Where the version is found, and how it stands: its score, and whether
            # that meets what the run asks or which part is missing.
            listed = f"{verdict.model.name} is trained and listed under Models."
            standing = f"{listed} {verdict.sentence}"
        return (
            LabelProgress(
                project_id=facts.project.id,
                label_id=label.id,
                label=label.name,
                color=label.color,
                on=on,
                by=facts.continuing.username if on and facts.continuing else None,
                since=settings.continues_at if on else None,
                state=state,
                step=at,
                sentence=said,
                next=after,
                reason=going.reason if state == "stopped" else None,
                stopped_job=going.job_id if state == "stopped" else None,
                takes=takes,
                blocked=state == "manager" and going.blocked,
                job=JobProgress(
                    id=work.id,
                    kind=work.kind,
                    progress=work.progress,
                    message=work.progress_message,
                    step=doing,
                )
                if work and not settings.paused
                else None,
                generated=tallies.generated.total,
                submitted=tallies.submitted.total,
                mine=sum(
                    1
                    for case in facts.cases
                    if case.proposal and case.proposal.id in facts.eligible
                ),
                editing=facts.editing,
                model=ModelRef(id=verdict.model.id, name=verdict.model.name) if verdict else None,
                standing=standing,
            ),
            note if on else None,
        )

    @staticmethod
    def _path(at: Step, done: list[Step], left_out: dict[Stage, str]) -> list[PathStep]:
        """The steps of the round a label is in. `at` is the step it stands at, `done`
        the steps that are finished as it stands, and `left_out` the steps this run does
        not take, each with why."""
        now = STAGE_OF.get(at)
        finished = {STAGE_OF[step] for step in done if step in STAGE_OF}
        place = STAGES.index(now) if now else None
        path = []
        for index, stage in enumerate(STAGES):
            reason = None
            state: Literal["done", "now", "ahead", "left_out"]
            if index == place:
                state = "now"
            elif stage in left_out:
                state, reason = "left_out", left_out[stage]
            elif place is None:
                # Nothing waits: each step is done or was never reached.
                state = "done" if stage in finished else "ahead"
            elif index > place:
                state = "ahead"
            elif stage == "check" and stage not in finished:
                # The round went past the check without one: it is optional.
                state, reason = "left_out", NOT_RUN
            else:
                state = "done"
            path.append(PathStep(step=stage, state=state, reason=reason))
        return path

    def _round(
        self,
        facts: Facts,
        routing: Routing,
        hosted: HostedVision | None,
        tallies: LabelCases,
        verdict: Verdict | None,
        done: list[Step],
        going: LabelProgress,
    ) -> LabelProgress:
        """The round a started label is in, its steps, and its cases in numbers."""
        settings, label = facts.settings, facts.label
        assert facts.learner is not None
        left_out: dict[Stage, str] = {}
        if hosted is None:
            left_out["check"] = NO_CHECKER
        elif going.on and not approves(settings, facts.sender, hosted):
            left_out["check"] = NOT_APPROVED
        elif going.on and routing.route != "known" and not settings.auto_accept:
            left_out["check"] = NOT_PROPOSED
        # The cases whose masks are being made now are part of the round under way.
        making: set[str] = set()
        for job in facts.active:
            wanted = job.request.get("label_ids")
            if job.kind == "batch_annotate" and isinstance(wanted, list) and label.id in wanted:
                making |= referenced_assets(job.request)
        left = sum(
            1
            for case in facts.cases
            if case.state == "waiting"
            and case.membership != "evaluation_only"
            and case.asset.id not in making
        )
        per_round = settings.batch_size
        batches = len(facts.batches)
        return going.model_copy(
            update={
                "started_at": facts.learner.created_at,
                "round": max(1, batches),
                "rounds_about": max(1, batches + math.ceil(left / per_round)),
                "path": self._path(going.step, done, left_out),
                "per_round": per_round,
                "left": left,
                "cases": tallies.waiting.total
                + tallies.generated.total
                + tallies.submitted.total
                + tallies.accepted.total,
                "accepted": tallies.accepted.total,
            }
        )

    # What a person asks for.

    def status(self, project_id: str, label_id: int, user_id: str = "") -> LabelStatus:
        with self.store.transaction() as session:
            facts = self._facts(session, project_id, label_id, user_id)
        return self._status(facts)

    def _status(self, facts: Facts) -> LabelStatus:
        routing = self._routing(facts)
        choices = self._vision_models(facts)
        hosted = self._hosted(facts, choices)
        tallies = self._tallies(facts)
        groups, _ = self._groups(facts)
        verdict = self._verdict(facts, routing)
        checks = self._checked(facts)
        steps, step, sentence, done, wanted = self._steps(
            facts, routing, hosted, tallies, groups, verdict, checks
        )
        if facts.learner and facts.settings.paused:
            sentence = PAUSED
            steps = [s.model_copy(update={"available": False, "proposed": False}) for s in steps]
        notes: list[str] = []
        if routing.suggestions:
            notes.append(
                "The closest names a local specialist model supports: "
                + ", ".join(routing.suggestions)
                + ". A label with one of these names would use the specialist."
            )
        others = facts.kinds["slide"] + facts.kinds["video"] + facts.kinds["image"]
        if others and facts.kinds["volume"]:
            notes.append(
                "Whole slides, video and ordinary 2D images of this project are left out "
                f"({others}). New label works on volumes."
            )
        if not tallies.open.total and (closed := self._closed(facts, tallies)):
            # While a case is open the preview of the step counts the others by reason.
            # With none open there is no such preview, so it is said here.
            notes.append(closed)
        if tallies.unassigned:
            notes.append(
                f"{_plural(tallies.unassigned, 'case')} "
                f"{_verb(tallies.unassigned, 'was', 'were')} imported after the held-out "
                "patient groups were chosen. The next confirmed step places them."
            )
        learner = facts.learner
        if learner and groups.held_out < facts.settings.min_held_out:
            few = _too_few_held_out(facts.settings.min_held_out, groups.held_out)
            # Once: not as a note under a sentence that already says it.
            if few not in sentence:
                notes.append(few)
        if verdict and verdict.evidence_id and verdict.sentence not in sentence:
            # A version that was compared: its score, and whether it meets what the run
            # asks or which part is missing, also while another step is where the label
            # stands.
            notes.append(verdict.sentence)
        if (
            learner
            and routing.route == "known"
            and hosted is None
            and not facts.settings.vision_model_id
            and checks.unchecked
        ):
            # The check would be proposed here. Without a model for it the label goes on
            # to the people who review, and says that it did.
            notes.append(CHECK_LEFT_OUT)
        if step == "review" and (waits := self._held_out_waiting(facts)):
            # Where people are the next step: which of their cases a comparison needs.
            notes.append(waits)
        if facts.settings.auto_accept and (refusal := self._auto_refusal(facts)):
            notes.append(refusal)
        going, beside = self._going(
            facts, routing, hosted, tallies, checks, verdict, steps, wanted, step, sentence
        )
        if going is not None:
            going = self._round(facts, routing, hosted, tallies, verdict, done, going)
        if beside:
            notes.append(beside)
        if going is not None and going.next == MANAGER_GONE:
            # Said where the label stands too: the switch alone only says that it is off.
            notes.append(MANAGER_GONE)
        if facts.settings.vision_model_id and hosted is None:
            notes.append(VISION_UNAVAILABLE)
        if facts.settings.sends and facts.sender is None:
            notes.append(SENDER_GONE)
        elif facts.settings.sends and hosted and not approves(facts.settings, facts.sender, hosted):
            notes.append("Automatic sharing is off. Review the model in Advanced.")
        return LabelStatus(
            project_id=facts.project.id,
            label_id=facts.label.id,
            label=facts.label.name,
            project_version=facts.project.version,
            settings=facts.settings,
            route=routing.route,
            route_sentence=self._route_sentence(facts, routing, hosted),
            override=routing.route == "override",
            specialist=ModelRef(id=routing.specialist.id, name=routing.specialist.name)
            if routing.specialist
            else None,
            hosted=ModelRef(id=hosted.id, name=hosted.name) if hosted else None,
            suggestions=routing.suggestions,
            refusal=self._refusal(facts.kinds),
            learner=ModelRef(id=learner.id, name=learner.name) if learner else None,
            step=step,
            sentence=sentence,
            working=list(self._under_way(facts).values()),
            cases=tallies,
            checks=checks,
            auto_accept_by=facts.manager.username
            if facts.settings.auto_accept and facts.manager
            else None,
            groups=groups,
            held_out_assets=[c.asset.id for c in facts.cases if c.membership == "held_out"],
            steps=steps,
            done=done,
            candidate=Candidate(
                model_id=verdict.model.id,
                name=verdict.model.name,
                dice=verdict.dice,
                baseline=verdict.baseline,
                baseline_dice=verdict.baseline_dice,
                baseline_cases=verdict.baseline_cases,
                compared_dice=verdict.compared_dice,
                baseline_own=verdict.baseline_own,
                held_out_groups=verdict.groups,
                own_cases=verdict.own,
                passes=verdict.passes,
                sentence=verdict.sentence,
            )
            if verdict
            else None,
            notes=notes,
            agent=going,
            sends_by=facts.sender.username if facts.sender else None,
            sends_host=hosted.host if hosted else None,
            vision_models=choices,
            sharing_approved=approves(facts.settings, facts.sender, hosted),
        )

    def started(self, project_id: str, annotator_id: str | None = None) -> list[LabelProgress]:
        """Where New label stands with every started label of a project, for the pages
        that follow it. `annotator_id` is the account that asks, when it may annotate:
        the generated masks that it can inspect and submit are counted for it."""
        with self.store.transaction() as session:
            project = session.get(Project, project_id)
            labels = {label.id for label in project.labels if label.id}
            works = [
                work
                for work in session.list(LabelWork, project_id)
                if work.learner_id and work.label_id in labels
            ]
            listed = [
                # Where it stands is what the manager it goes on under would be shown.
                self._facts(session, project_id, work.label_id, work.continues_by or "")
                for work in works
            ]
            own = (
                frozenset(generated_masks(session, project_id, annotator_id))
                if annotator_id and works
                else frozenset()
            )
        found = []
        for facts in listed:
            facts.eligible = own
            going = self._status(facts).agent
            if going is not None:
                found.append(going)
        return sorted(found, key=lambda item: item.label_id)

    @staticmethod
    def _closed(facts: Facts, tallies: LabelCases) -> str | None:
        """Why cases without a mask of the label get no first annotation now.

        A case holds one mask. One that is submitted without this label, or that has a
        mask of another label under way, is closed to Generate masks, which would put
        its own mask in that one's place.
        """
        name = facts.label.name
        # The cases whose first annotation is being made are said as work under way.
        making: set[str] = set()
        for job in facts.active:
            wanted = job.request.get("label_ids")
            if (
                job.kind == "batch_annotate"
                and isinstance(wanted, list)
                and facts.label.id in wanted
            ):
                making |= referenced_assets(job.request)
        held_back = [
            case
            for case in facts.cases
            if case.state == "waiting"
            and case.membership != "evaluation_only"
            and case.asset.id not in facts.open
            and case.asset.id not in making
        ]
        masked = sum(1 for case in held_back if case.asset.id in facts.elsewhere)
        busy, submitted = len(held_back) - masked, tallies.other_labels
        total = len(held_back) + submitted
        if not total:
            return None
        reasons = []
        if submitted:
            reasons.append(
                f"{submitted} {_verb(submitted, 'is', 'are')} submitted without this label"
            )
        if masked:
            reasons.append(
                f"{masked} {_verb(masked, 'has', 'have')} a generated mask of another label"
            )
        if busy:
            reasons.append(
                f"{busy} {_verb(busy, 'has', 'have')} other work under way, such as a draft "
                "or an assignment"
            )
        return (
            f'{_plural(total, "case")} without a mask of "{name}" '
            f"{_verb(total, 'gets', 'get')} no first annotation now, because a case holds one "
            "mask: " + ", ".join(reasons) + "."
        )

    @staticmethod
    def _left_out(facts: Facts, takes: set[str], kept: set[str]) -> str | None:
        """The cases without a mask of the label that a step does not take, and why.

        `takes` are the cases it can take and `kept` the held-out ones that are kept
        from the version they score.
        """
        counts: Counter[str] = Counter()
        for case in facts.cases:
            asset_id = case.asset.id
            if case.state not in {"waiting", "other"} or asset_id in takes:
                continue
            if case.membership == "evaluation_only":
                counts["evaluation-only"] += 1
            elif asset_id in kept:
                counts["held out"] += 1
            elif case.state == "other":
                counts["submitted without this label"] += 1
            elif asset_id in facts.elsewhere:
                counts["with a generated mask of another label"] += 1
            else:
                counts["with other work under way"] += 1
        order = (
            "evaluation-only",
            "held out",
            "submitted without this label",
            "with a generated mask of another label",
            "with other work under way",
        )
        said = [f"{counts[reason]} {reason}" for reason in order if counts[reason]]
        if not said:
            return None
        # Why a case that has no mask of the label is closed all the same.
        why = f" {ONE_MASK}" if any(counts[reason] for reason in order[2:]) else ""
        return "Left out: " + ", ".join(said) + "." + why

    @staticmethod
    def _held_out_waiting(facts: Facts) -> str | None:
        """The held-out cases that wait for a person, by name and by where they wait.

        A comparison needs them accepted, and nothing else marks which cases they are.
        """
        places = {
            "generated": "under Generated masks in My Work",
            "submitted": "in Reviews",
        }
        parts = []
        for state, place in places.items():
            names = [
                case.asset.name
                for case in facts.cases
                if case.membership == "held_out" and case.state == state
            ]
            if names:
                parts.append(f"{_listed(names)} {place}")
        if not parts:
            return None
        return "Held-out cases that wait for a person: " + "; ".join(parts) + "."

    def _recipe(self, settings: LabelWork, assets: Iterable[Asset] = ()) -> dict[str, JsonValue]:
        """The recipe settings of this label's training setup, checked as the recipe would.

        `assets` are the volumes the setup will train on, when a setup is being planned.
        """
        config = dict(settings.recipe_settings)
        if settings.recipe == "nnunet-v2":
            if settings.modality is None and "modality" not in config:
                raise DomainError(NEEDS_MODALITY)
            config.setdefault("modality", settings.modality)
        else:
            # The dialog starts training without a form for run settings, and the recipe's
            # own are a quick trial. Whatever the manager saved for the label wins.
            for key, value in run_settings(assets).items():
                config.setdefault(key, value)
            # A network trained on the few cases of a new label scatters small pieces of
            # it over an image. Its versions keep as many as the training masks have.
            config.setdefault("pieces", "as-trained")
        self.learning.recipes.validate(settings.recipe, config)
        return config

    def control(
        self,
        project_id: str,
        label_id: int,
        target: LabelRunTarget,
        action: Literal["stop", "resume", "delete"],
        user_id: str,
    ) -> LabelWork:
        """Change one run and cancel only its own jobs in the same write."""
        with self.store.transaction() as session:
            current, _ = self._settings(session, project_id, label_id)
            if current.learner_id != target.learner_id or current.version != target.base_version:
                raise Conflict(SETTINGS_CHANGED)
            learner = session.get(Learner, target.learner_id)
            if learner.archived or learner.project_id != project_id:
                raise Conflict(SETTINGS_CHANGED)
            version = current.version + 1
            if action == "resume":
                if not current.paused:
                    raise Conflict("This run is already active.")
                updated = current.model_copy(
                    update={
                        "paused": False,
                        "continues_by": user_id if current.continues else None,
                        "continues_at": datetime.now(UTC) if current.continues else None,
                        "version": version,
                    }
                )
            else:
                if action == "stop" and current.paused:
                    raise Conflict("This run is already stopped.")
                cancelled = set()
                for job in session.list(Job, project_id):
                    if job.label_run == label_id and job.status not in TERMINAL_STATUSES:
                        self.jobs.cancel_job(session, job)
                        cancelled.add(job.id)
                course = course_of(session, project_id, label_id)
                if action == "delete":
                    # Keep the model's safeguards and split. A fresh run gets fresh
                    # settings and approvals, with a version newer than any open form.
                    if current.case_floor:
                        session.insert(
                            LabelModelFloor(
                                id=learner.id,
                                project_id=project_id,
                                label_id=label_id,
                                case_floor=current.case_floor,
                            )
                        )
                    updated = LabelWork(
                        id=current.id, project_id=project_id, label_id=label_id, version=version
                    )
                    if course:
                        session.connection.execute(
                            "DELETE FROM records WHERE kind='LabelCourse' AND id=?", (course.id,)
                        )
                else:
                    updated = current.model_copy(
                        update={
                            "paused": True,
                            "continues_by": None,
                            "continues_at": None,
                            "version": version,
                        }
                    )
                    if course and cancelled:
                        # Resume can retry a step cancelled by Stop. Keep the history
                        # and any unrelated failure that still needs a manager.
                        taken = {k: v for k, v in course.taken.items() if v.job_id not in cancelled}
                        session.update(course.model_copy(update={"taken": taken}))
            session.update(updated)
            return updated

    def save(
        self, project_id: str, label_id: int, body: LabelSettingsUpdate, user_id: str
    ) -> LabelWork:
        """Save a label's settings against the version the manager saw."""
        with self.store.transaction() as session:
            facts = self._facts(session, project_id, label_id, user_id)
        updated = self._updated_settings(facts, body, user_id)
        with self.store.transaction() as session:
            saved, stored = self._settings(session, project_id, label_id)
            if (
                saved.version != facts.settings.version
                or saved.learner_id != facts.settings.learner_id
            ):
                raise Conflict(SETTINGS_CHANGED)
            if stored:
                session.update(updated)
            else:
                # Saved settings are as old as their first save.
                updated = updated.model_copy(update={"created_at": datetime.now(UTC)})
                session.insert(updated)
        return updated

    def _updated_settings(self, facts: Facts, body: LabelSettingsUpdate, user_id: str) -> LabelWork:
        """Validate a settings form without writing anything, including approvals."""
        current = facts.settings
        if current.version != body.base_version:
            raise Conflict(SETTINGS_CHANGED)
        changes = body.model_dump(
            exclude_unset=True,
            exclude={"base_version", "confirm_auto_accept", "confirm_sends", "confirm_target"},
        )
        # A value that is left out, or sent empty, keeps what is saved.
        changes = {k: v for k, v in changes.items() if v is not None or k == "modality"}
        fixed = {"recipe", "modality", "recipe_settings", "held_out_percent"}
        if facts.learner and any(changes[k] != getattr(current, k) for k in fixed & changes.keys()):
            raise DomainError(
                f'The training setup of "{facts.label.name}" exists, so its recipe and held-out '
                f"share are fixed. Delete {facts.learner.name} under Models to choose again."
            )
        if changes.get("auto_accept") and not current.auto_accept:
            # A review that the project wants from a person cannot be given by a rule.
            if facts.project.different_reviewer_required:
                raise DomainError(AUTO_NEEDS_PERSON)
            if not body.confirm_auto_accept:
                raise DomainError(CONFIRM_AUTO_ACCEPT)
            changes |= {"auto_accept_by": user_id, "auto_accept_at": datetime.now(UTC)}
        elif changes.get("auto_accept") is False:
            changes |= {"auto_accept_by": None, "auto_accept_at": None}
        if changes.get("continues"):
            # A started label goes on under the manager who turns this on, from now. One
            # that is not started yet goes on under the manager who confirms Start.
            if (
                facts.learner
                and not current.paused
                and not (current.continues and facts.continuing)
            ):
                changes |= {"continues_by": user_id, "continues_at": datetime.now(UTC)}
        elif changes.get("continues") is False:
            changes |= {"continues_by": None, "continues_at": None}
        selected = body.vision_model_id
        switched = selected is not None and selected != current.vision_model_id
        if selected is not None or body.sends:
            choices = self._vision_models(facts)
            if selected is not None:
                hosted = next((m for m in choices if m.id == selected), None)
                if hosted is None:
                    raise DomainError(VISION_UNAVAILABLE)
            else:
                hosted = self._hosted(facts, choices)
            if body.sends:
                if hosted is None:
                    raise DomainError(NOTHING_TO_SEND_TO)
                if not body.confirm_sends:
                    raise DomainError(CONFIRM_SENDS)
                if body.confirm_target != hosted.target:
                    raise Conflict("The vision connection changed. Review and confirm again.")
                changes |= {
                    "vision_model_id": hosted.id,
                    "sends_target": hosted.target,
                    "sends_by": user_id,
                    "sends_at": datetime.now(UTC),
                    "sends_to": [hosted.host],
                }
        if not body.sends and (switched or body.sends is False):
            changes |= {
                "sends": False,
                "sends_by": None,
                "sends_at": None,
                "sends_to": [],
                "sends_target": None,
            }
        try:
            updated = LabelWork.model_validate(
                current.model_dump() | changes | {"version": current.version + 1}
            )
        except ValidationError as exc:
            raise DomainError("These settings are out of range.") from exc
        if {"recipe", "modality", "recipe_settings"} & changes.keys():
            self._recipe(updated)
        return updated

    @staticmethod
    def _auto_refusal(facts: Facts) -> str | None:
        """Why no decision can be automatic in this project now, whatever a check says."""
        if facts.project.different_reviewer_required:
            return AUTO_NEEDS_PERSON
        if facts.manager is None or facts.settings.auto_accept_at is None:
            return AUTO_MANAGER_GONE
        return None

    def _fingerprint(
        self, facts: Facts, routing: Routing, request: LabelStepRequest, extra: object
    ) -> str:
        learner, split, specialist = facts.learner, facts.split, routing.specialist
        identity = {
            # Unset optional settings preserve their saved values. Explicit null can
            # clear a setting, so the fingerprint must distinguish the two.
            "request": request.model_dump(mode="json", exclude_unset=True),
            "project": [facts.project.id, facts.project.version],
            "label": [facts.label.id, facts.label.name],
            "settings": facts.settings.model_dump(mode="json", exclude={"created_at"}),
            "learner": [learner.id, learner.version] if learner else None,
            "split": split.version if split else None,
            "route": [routing.route, [specialist.id, specialist.version] if specialist else None],
            "versions": [[m.id, m.version] for m in facts.versions],
            "extra": extra,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def plan(
        self, project_id: str, label_id: int, request: LabelStepRequest, user_id: str
    ) -> Planned:
        """What a step would do and what would leave the server. Nothing changes."""
        with self.store.transaction() as session:
            facts = self._facts(session, project_id, label_id, user_id)
        if refusal := self._refusal(facts.kinds):
            raise DomainError(refusal)
        chooses = request.action in {"first", "check"}
        if (request.asset_ids or request.limit is not None) and not chooses:
            raise DomainError("Only first annotations and the check choose cases.")
        if request.model_id is not None and request.action != "first":
            raise DomainError("Only first annotations choose a specialist model.")
        if request.start_settings is not None and request.action != "start":
            raise DomainError("Only Start can include new settings.")
        routing = self._routing(facts, request.model_id)
        build: dict[Action, Callable[[Facts, Routing, LabelStepRequest, str], Planned]] = {
            "start": self._plan_start,
            "first": self._plan_first,
            "check": self._plan_check,
            "train": self._plan_train,
            "compare": self._plan_compare,
        }
        if request.action != "start" and facts.learner is None:
            return self._planned(
                facts,
                routing,
                request,
                f'Start New label for "{facts.label.name}" first.',
                NOTHING_LEAVES,
                blocker=f'Start New label for "{facts.label.name}" first.',
            )
        if facts.learner and facts.settings.paused:
            return self._planned(facts, routing, request, PAUSED, NOTHING_LEAVES, blocker=PAUSED)
        return build[request.action](facts, routing, request, user_id)

    def _planned(
        self,
        facts: Facts,
        routing: Routing,
        request: LabelStepRequest,
        sentence: str,
        leaves: str,
        extra: object = None,
        *,
        blocker: str | None = None,
        model: str | None = None,
        cases: int = 0,
        held_out: int = 0,
        asset_ids: list[str] | None = None,
        notes: list[str] | None = None,
        vision: HostedVision | None = None,
        readiness: TrainingReadiness | None = None,
        start: LabelStartPreview | None = None,
        images: int = 0,
        first: FirstAnnotationPlan | None = None,
        check: MaskCheckPlan | None = None,
        accepts: str | None = None,
    ) -> Planned:
        # Never substitute a different connection between choosing and planning a step.
        remote = first or check
        if remote:
            model_id = (
                remote.locator_id if isinstance(remote, FirstAnnotationPlan) else remote.model_id
            )
            if not vision or vision.id != model_id or vision.host != remote.destination:
                raise Conflict("The vision connection changed. Review and confirm again.")
            extra = [extra, vision.target]
        return Planned(
            facts,
            routing,
            LabelPreview(
                vision=vision,
                action=request.action,
                fingerprint=self._fingerprint(facts, routing, request, extra),
                project_version=facts.project.version,
                route=routing.route,
                sentence=sentence,
                leaves=leaves,
                remote=vision is not None,
                images=images,
                destinations=[vision.host] if vision else [],
                model=model,
                cases=cases,
                held_out=held_out,
                asset_ids=asset_ids or [],
                blocker=blocker,
                notes=notes or [],
                readiness=readiness,
                start=start,
                first=first,
                check=check,
                accepts=accepts,
            ),
        )

    def _plan_start(
        self, facts: Facts, routing: Routing, request: LabelStepRequest, user_id: str
    ) -> Planned:
        # Keep the saved revision in the fingerprint. New approvals get their time
        # at confirmation, so their preview timestamps must not enter the fingerprint.
        draft = facts
        if request.start_settings:
            draft = replace(
                facts, settings=self._updated_settings(facts, request.start_settings, user_id)
            )
            routing = self._routing(draft)
        label, settings = draft.label, draft.settings
        taken = {x.name.strip().casefold() for x in facts.learners if not x.archived} | {
            m.name.strip().casefold() for m in facts.models if not m.archived
        }
        hosted = self._hosted(draft)
        base = f"{label.name} local model"
        name = next(
            n for n in (base, *(f"{base} {i}" for i in range(2, 100))) if n.casefold() not in taken
        )
        blocker = None
        config: dict[str, JsonValue] = {}
        try:
            config = self._recipe(settings, [case.asset for case in facts.cases])
            # Everything that would refuse the setup is said here, before a run.
            self.learning.draft(
                facts.project.id,
                LearnerCreate(
                    name=name, recipe=settings.recipe, label_ids=[0, label.id], config=config
                ),
            )
        except DomainError as error:
            if error.status in (401, 403, 404):
                raise
            blocker = str(error)
        if facts.learner:
            blocker = f'New label is already started for "{label.name}".'
        division = draft.division
        sentence = (
            f'Creates the training setup "{name}" ({RECIPES[settings.recipe]}) and holds out '
            f"{division.held_out} of {_plural(division.total, 'patient group')} to score it. A "
            "person always reviews held-out cases, and they are never trained on."
        )
        if config.get("pieces") == "as-trained":
            sentence += (
                f' Each version keeps at most as many separate pieces of "{label.name}" as its '
                "training masks have."
            )
        if settings.recipe == "monai-unet" and not blocker:
            sentence += f" {RUN_SETTINGS.format(said(config))}"
        if request.start_settings:
            sentence += (
                f" First annotations use up to {_plural(settings.batch_size, 'case')} per batch."
            )
            if settings.auto_accept:
                sentence += " Auto-accept is on for eligible training cases."
        if settings.continues:
            # What a confirmed Start sets going, so that it is confirmed knowingly.
            sentence += f" {AFTER_START.format(settings.train_at)} "
            if request.start_settings and request.start_settings.sends and hosted:
                sentence += f"Starting approves sharing with {hosted.name} at {hosted.host}."
            elif facts.sender and hosted and approves(settings, facts.sender, hosted):
                sentence += (
                    f"{facts.sender.username} approved sharing with {hosted.name} at {hosted.host}."
                )
            else:
                sentence += AFTER_START_SENDS
        else:
            sentence += f" {AFTER_START_OFF}"
        planned = self._planned(
            facts,
            routing,
            request,
            sentence,
            NOTHING_LEAVES,
            [name, config, sorted(division.planned.items()), hosted.target if hosted else None],
            start=LabelStartPreview(
                recipe=RECIPES[settings.recipe],
                modality=str(config["modality"])
                if settings.recipe == "nnunet-v2" and not blocker
                else None,
                groups=division.total,
                min_held_out=settings.min_held_out,
                batch_size=settings.batch_size,
                train_at=settings.train_at,
                continues=settings.continues,
                auto_accept=settings.auto_accept,
                approved_vision=hosted
                if (
                    (request.start_settings and request.start_settings.sends)
                    or approves(settings, facts.sender, hosted)
                )
                else None,
                training=said(config) if settings.recipe == "monai-unet" and not blocker else None,
                limit_pieces=config.get("pieces") == "as-trained",
            ),
            blocker=blocker,
            model=name,
            held_out=division.held_out,
            notes=[_too_few_held_out(settings.min_held_out, division.held_out)]
            if division.held_out < settings.min_held_out
            else [],
        )
        planned.start_settings = settings
        planned.learner = LearnerCreate(
            name=name, recipe=settings.recipe, label_ids=[0, label.id], config=config
        )
        return planned

    def _batch(
        self,
        facts: Facts,
        model: ModelRecord,
        limit: int,
        asset_ids: list[str],
        user_id: str,
        first: FirstAnnotation | None = None,
    ) -> SelectionPlan:
        return self.selection.preview(
            facts.project.id,
            AgentRequest(
                task="prepare",
                options=SelectionRequest(
                    model_ids=[model.id], label_ids=[facts.label.id], limit=limit, kind="volume3d"
                ),
                asset_ids=asset_ids,
                first=first,
            ),
            preparer_id=user_id,
        )

    def _plan_batch(
        self,
        facts: Facts,
        routing: Routing,
        request: LabelStepRequest,
        user_id: str,
        model: ModelRecord,
        limit: int,
        held_first: int,
        first: FirstAnnotation | None = None,
    ) -> Planned:
        """Generate masks on chosen cases.

        With `first`, `model` is a hosted vision model that finds the label on a few
        slices of each case, and a local model draws the mask. Without it `model` runs
        on this server.
        """
        label, division = facts.label, facts.division
        by_id = {case.asset.id: case for case in facts.cases}

        def held(asset_id: str) -> bool:
            case = by_id.get(asset_id)
            return case is not None and division.planned[case.group] == "held_out"

        everything = self._batch(facts, model, 100, [], user_id, first)
        eligible = list(everything.candidates)
        if request.asset_ids:
            chosen = list(request.asset_ids)
            if model.learner_id and any(held(asset_id) for asset_id in chosen):
                raise DomainError(HELD_OUT_BY_PERSON)
        elif model.learner_id:
            # A split that is about to hold a case out keeps it from the model it scores.
            chosen = [asset_id for asset_id in eligible if not held(asset_id)][:limit]
        else:
            # Held-out cases first while the comparison still needs them.
            ahead = [asset_id for asset_id in eligible if held(asset_id)][: max(0, held_first)]
            chosen = [*ahead, *(i for i in eligible if i not in ahead)][:limit]
        # A version is kept from the cases that score it, also from those about to be held out.
        kept = {asset_id for asset_id in by_id if held(asset_id)} if model.learner_id else set()
        left = self._left_out(facts, set(eligible) - kept, kept)
        notes = [left] if left else []
        if division.joined:
            joined = sum(1 for key in division.joined if division.planned[key] == "held_out")
            notes.append(
                f"{_plural(len(division.joined), 'patient group')} imported since the split was "
                f"last saved {_verb(len(division.joined), 'is', 'are')} placed now: {joined} "
                "held out."
            )
        places = sorted(division.planned.items())
        if not chosen:
            reason = f'No case waits for {model.name} to annotate "{label.name}".'
            planned = self._planned(
                facts, routing, request, reason, NOTHING_LEAVES, places, blocker=reason, notes=notes
            )
            planned.division = division
            return planned
        selection = self._batch(facts, model, len(chosen), chosen, user_id, first)
        cases = selection.source.assets
        outside = selection.preview.remote_models
        held_out = sum(1 for asset in cases if held(asset.id))
        reviewed = (
            f"; {held_out} of them {_verb(held_out, 'is', 'are')} held out and always "
            "reviewed by a person. "
            if held_out
            else ". "
        )
        sent = selection.first
        if sent:
            # What leaves is what Generate masks would state for the same cases.
            plan = sent.preview
            sentence = (
                f'{plan.locator} finds "{label.name}" on a few slices of '
                f"{_plural(len(cases), 'case')} and {plan.segmenter} draws the masks on this "
                f"server{reviewed}The masks wait under Generated masks. A case whose label "
                "is not found gets no mask and stays for a person."
            )
            leaves = (
                f"Up to {_plural(plan.images, 'image')} of {_plural(len(cases), 'case')} "
                f"{_verb(plan.images, 'is', 'are')} sent to {plan.locator} at "
                f"{plan.destination}, with the name and guide note of the label. Each image "
                "is one slice, windowed for display, without a file name or identifier; at "
                f"most {plan.images_per_case} of a case."
            )
        else:
            sentence = (
                f'{model.name} annotates "{label.name}" on {_plural(len(cases), "case")} on '
                f"this server{reviewed}The masks wait under Generated masks."
            )
            leaves = NOTHING_LEAVES
        identity: list[object] = [
            [model.id, model.version, model.state_key],
            [[a.id, a.revision, a.image_key] for a in cases],
            places,
            sent.identity if sent else None,
        ]
        planned = self._planned(
            facts,
            routing,
            request,
            sentence,
            leaves,
            identity,
            # Without a first annotation these steps are defined as local: a model outside
            # this server is refused.
            blocker=f"{' and '.join(outside)} runs outside this server."
            if outside and not sent
            else None,
            model=model.name,
            cases=len(cases),
            held_out=held_out,
            asset_ids=[a.id for a in cases],
            notes=notes,
            vision=self._vision(model) if sent else None,
            images=sent.preview.images if sent else 0,
            first=sent.preview if sent else None,
        )
        planned.division, planned.selection = division, selection.request
        planned.first = sent.identity if sent else None
        return planned

    def _plan_first(
        self, facts: Facts, routing: Routing, request: LabelStepRequest, user_id: str
    ) -> Planned:
        """First annotations: by the specialist that knows the label, or else by a hosted
        vision model that finds it and a local model that draws it."""
        first = None
        if routing.route == "known" and routing.specialist is not None:
            model = routing.specialist
        else:
            hosted = self._hosted(facts)
            drawers = first_annotation.segmenters(facts.models)
            missing = VISION_UNAVAILABLE if facts.settings.vision_model_id else NO_HOSTED
            reason = missing if hosted is None else None if drawers else NO_SEGMENTER
            if hosted is None or reason:
                return self._planned(
                    facts, routing, request, str(reason), NOTHING_LEAVES, blocker=reason
                )
            model = next(m for m in facts.models if m.id == hosted.id)
            first = FirstAnnotation(method="locate", segmenter_id=drawers[0].id)
        _, under_way = self._groups(facts)
        try:
            return self._plan_batch(
                facts,
                routing,
                request,
                user_id,
                model,
                request.limit or facts.settings.batch_size,
                facts.settings.min_held_out - under_way,
                first,
            )
        except DomainError as error:
            if first is None or error.status != 422:
                raise
            # What Generate masks would refuse, such as more images than one run sends.
            return self._planned(
                facts, routing, request, str(error), NOTHING_LEAVES, blocker=str(error)
            )

    def _plan_check(
        self, facts: Facts, routing: Routing, request: LabelStepRequest, user_id: str
    ) -> Planned:
        """A hosted vision model looks at this label's generated masks before a person does.

        It is the check of Generated masks, planned for the masks that no finished check
        has looked at. With auto-accept on it sends every annotated slice: the rule
        needs the first and last slices of the label.
        """
        label, settings = facts.label, facts.settings
        name = label.name
        waiting = facts.checkable
        if request.asset_ids:
            if (
                len(set(request.asset_ids)) != len(request.asset_ids)
                or not set(request.asset_ids) <= waiting.keys()
            ):
                raise Conflict(
                    f'Choose cases with a generated mask of "{name}" that no check has looked at.'
                )
            chosen = [waiting[asset_id] for asset_id in request.asset_ids]
        else:
            chosen = list(waiting.values())
        chosen = chosen[: request.limit or CHECK_LIMIT]
        notes = []
        if facts.edited:
            notes.append(
                f"{_plural(facts.edited, 'mask')} with saved edits "
                f"{_verb(facts.edited, 'is', 'are')} left out. {EDITED}"
            )
        hosted = self._hosted(facts)
        refusal = self._auto_refusal(facts) if settings.auto_accept else None
        reason = (
            f'No generated mask of "{name}" waits for a check.'
            if not chosen
            else (VISION_UNAVAILABLE if settings.vision_model_id else NO_MODEL)
            if hosted is None
            else self._under_way(facts).get("check") or refusal
        )
        plan = None
        if hosted and chosen and not reason:
            by_id = {case.asset.id: case.asset for case in facts.cases}
            local = corrections.offered(facts.models, [by_id[p.asset_id] for p in chosen])
            try:
                plan = self.checks.plan(
                    facts.project.id,
                    MaskCheckRequest(
                        proposal_ids=[p.id for p in chosen],
                        model_id=hosted.id,
                        slices="every" if settings.auto_accept else settings.check_slices,
                        correct_with=local[0].model_id
                        if settings.correct_flagged and local
                        else None,
                    ),
                    user_id,
                    fit=True,
                )
            except DomainError as error:
                if error.status in (401, 403, 404):
                    raise
                reason = str(error)
        if plan is None or hosted is None:
            return self._planned(
                facts, routing, request, str(reason), NOTHING_LEAVES, blocker=reason, notes=notes
            )
        check, model, host = plan.preview, hosted.name, hosted.host
        later = len(chosen) - len(plan.targets)
        if later:
            notes.append(
                f"{_plural(later, 'more mask')} {_verb(later, 'waits', 'wait')} for the next "
                f"check: one check sends at most {mask_checks.MAX_SLICES} images."
            )
        if settings.correct_flagged and not check.corrector and check.no_corrector:
            notes.append(check.no_corrector)
        if check.empty:
            notes.append(
                f"{_plural(check.empty, 'mask')} {_verb(check.empty, 'is', 'are')} empty. "
                f"Nothing of {_verb(check.empty, 'it', 'them')} is sent."
            )
        places = {case.asset.id: case.membership for case in facts.cases}
        held_out = sum(1 for t in plan.targets if places[t.asset.id] == "held_out")
        accepts = None
        if settings.auto_accept and facts.manager and settings.auto_accept_at:
            training = sum(1 for t in plan.targets if places[t.asset.id] == "training")
            # "Of these" needs more than one mask.
            of_training = (
                f"This mask is {'' if training else 'not '}of a training case."
                if len(plan.targets) == 1
                else f"{training} of these {len(plan.targets)} masks "
                f"{_verb(training, 'is', 'are')} of training cases."
            )
            accepts = (
                f"Auto-accept has been on since {_day(settings.auto_accept_at)}, turned on by "
                f"{facts.manager.username}. Training cases whose every checked slice passes, "
                "the label's first and last slices among them, are submitted and accepted "
                "without a person. Held-out and evaluation-only cases always wait for a person. "
                f"{of_training} With auto-accept on the check sends every annotated slice."
            )
        on = (
            f"{_plural(check.slices, 'slice')} of {_plural(check.cases, 'generated mask')} of "
            f'"{name}"'
        )
        sentence = (
            f"{model} looks at {on}. Where it flags a slice, {check.corrector} draws the "
            f"label again on this server, and the slice changes only if it passes {model}'s "
            "second look. A case with a changed slice gets a new generated mask in place of "
            "the checked one. The first and last slices of a label are never changed."
            if check.corrector
            else f"{model} looks at {on}. It is advice: no mask changes."
        ) + ("" if accepts else " Nothing is accepted or submitted.")
        leaves = (
            f"Up to {_plural(check.images, 'image')} of {_plural(check.cases, 'case')} "
            f"{_verb(check.images, 'is', 'are')} sent to {model} at {host}, with the name and "
            "guide note of the label. Each image is one slice cropped around the label: the "
            "plain slice beside the same slice with the label's outline."
            + (
                f" A slice that {check.corrector} corrects is sent once more for its second look."
                if check.corrector
                else ""
            )
        )
        planned = self._planned(
            facts,
            routing,
            request,
            sentence,
            leaves,
            [check.fingerprint, accepts, later],
            blocker=None if check.slices else "The masks are empty. There is nothing to check.",
            model=model,
            cases=check.cases,
            held_out=held_out,
            asset_ids=[t.asset.id for t in plan.targets],
            notes=notes,
            vision=hosted,
            images=check.images,
            check=check,
            accepts=accepts,
        )
        planned.check = plan
        return planned

    def _plan_train(
        self, facts: Facts, routing: Routing, request: LabelStepRequest, user_id: str
    ) -> Planned:
        learner, settings = facts.learner, facts.settings
        assert learner is not None
        ready = self.learning.readiness(facts.project.id, learner.id, StartTraining(), user_id)
        groups, _ = self._groups(facts)
        notes = []
        if not facts.versions and groups.accepted < settings.train_at:
            notes.append(
                f"Training is proposed at {settings.train_at} accepted patient groups; "
                f"{groups.accepted} {_verb(groups.accepted, 'is', 'are')} accepted."
            )
        sentence = (
            f"Trains {learner.name} ({RECIPES.get(learner.recipe, learner.recipe)}) on "
            f"{_plural(ready.training_groups, 'accepted patient group')}; "
            f"{ready.validation_groups} {_verb(ready.validation_groups, 'is', 'are')} held out "
            "to score it."
        )
        if learner.recipe == "monai-unet":
            # The setup's own settings, which may be older than the ones a new setup gets.
            sentence += f" {RUN_SETTINGS.format(said(learner.config))}"
        return self._planned(
            facts,
            routing,
            request,
            sentence,
            TRAINING_STAYS,
            {
                "cases": [[c.asset_id, c.use, c.samples] for c in ready.cases],
                "blocker": ready.blocker,
            },
            blocker=ready.blocker,
            model=learner.name,
            cases=sum(1 for c in ready.cases if c.use == "train"),
            held_out=sum(1 for c in ready.cases if c.use == "validation"),
            notes=notes,
            readiness=ready,
        )

    def _held_out(
        self,
        facts: Facts,
        models: list[ModelRecord],
        *,
        save: bool,
        without: frozenset[str] = frozenset(),
    ) -> Snapshot:
        """This label's accepted cases as its training setup divides them now.

        `without` are the held-out cases that a comparison leaves out, as its plan found
        them. They are taken out of the snapshot that the comparison scores.
        """
        assert facts.learner is not None and facts.split is not None
        snapshot = self.datasets.snapshot(
            facts.project.id,
            request=SnapshotRequest(label_ids=[0, facts.label.id]),
            learner_id=facts.learner.id,
            validation_percentage=facts.split.validation_percentage,
            preview=not save,
        )
        if without:
            snapshot = snapshot.model_copy(
                update={
                    "samples": [
                        s
                        for s in snapshot.samples
                        if not (s.split == Split.VALIDATION and s.asset_id in without)
                    ]
                }
            )
            if save:
                with self.store.transaction() as session:
                    session.update(snapshot)
        for model in models:
            # Refuses a case that the model, or a version it grew from, trained on.
            self.scorer.samples(facts.project, model, snapshot, [facts.label.id])
        return snapshot

    def _plan_compare(
        self, facts: Facts, routing: Routing, request: LabelStepRequest, user_id: str
    ) -> Planned:
        learner, settings = facts.learner, facts.settings
        assert learner is not None
        if not facts.versions or facts.split is None:
            reason = f"Train {learner.name} before comparing it."
            return self._planned(facts, routing, request, reason, NOTHING_LEAVES, blocker=reason)
        candidate = facts.versions[-1]
        specialist = routing.specialist if routing.route == "known" else None
        blocker = None
        validation: list[Sample] = []
        try:
            snapshot = self._held_out(
                facts, [candidate, *([specialist] if specialist else [])], save=False
            )
            validation = [s for s in snapshot.samples if s.split == Split.VALIDATION]
        except DomainError as error:
            if error.status in (401, 403, 404):
                raise
            blocker = str(error)
        keys = {case.asset.id: case.group for case in facts.cases}
        # A held-out case whose accepted mask began as a mask of this training setup, of
        # this version or another, would score the model against itself. It is left out
        # here, where the comparison chooses its cases, and the preview says so.
        mine = {m.id for m in facts.versions}
        left = [
            s for s in validation if mine & facts.origins.get((s.asset_id, s.revision), frozenset())
        ]
        if left:
            validation = [s for s in validation if s not in left]
        groups = len({keys.get(s.asset_id, s.group_id) for s in validation})
        if blocker is None and groups < settings.min_held_out:
            scored = {keys.get(s.asset_id, s.group_id) for s in validation}
            blocker = _too_few_accepted(
                settings.min_held_out,
                groups,
                len({keys.get(s.asset_id, s.group_id) for s in left} - scored),
                candidate.name,
            )
        if blocker is None and "compare" in self._under_way(facts):
            blocker = f"A comparison of {candidate.name} has not finished yet."
        firsts: dict[str, tuple[str, list[str]]] = {}
        if specialist is None and validation:
            with self.store.transaction() as session:
                firsts = self._firsts(session, facts, {s.asset_id for s in validation})
        on = (
            f"{_plural(len(validation), 'held-out accepted case')} of "
            f"{_plural(groups, 'patient group')}"
        )
        # One held-out case is "it" and "that case", and one first annotation "was" close.
        measured = len(firsts)
        of = "that case" if measured == 1 == len(validation) else f"{measured} of those cases"
        # The specialist's score on a case whose accepted mask began as its own mask is
        # agreement with itself, and the preview says so before anything is scored.
        began = ""
        if specialist:
            others = [
                s
                for s in validation
                if specialist.id not in facts.origins.get((s.asset_id, s.revision), ())
            ]
            own = len(validation) - len(others)
            enough = len({keys.get(s.asset_id, s.group_id) for s in others}) >= max(
                1, settings.min_held_out
            )
            if own and not others:
                began = (
                    f" {_verb(own, 'Its accepted mask', 'Their accepted masks')} began as "
                    f"{specialist.name}'s own, so {specialist.name}'s score on "
                    f"{_verb(own, 'it', 'them')} is not read."
                )
            elif own:
                began = (
                    f" The accepted {_verb(own, 'mask', 'masks')} of {own} of them began as "
                    f"{specialist.name}'s own, "
                    + (
                        f"so {specialist.name}'s score is read on the others alone."
                        if enough
                        else f"and the others are too few to score {specialist.name} on."
                    )
                )
        dropped = _begun(len(left), candidate.name) if left else ""
        sentence = (
            f"Scores {candidate.name} and {specialist.name} on {on}. Neither trained on "
            f"{_verb(len(validation), 'it', 'them')}.{dropped}{began}"
            if specialist
            else f"Scores {candidate.name} on {on}, which it did not train on, and measures "
            f"how close the first {_verb(measured, 'annotation', 'annotations')} of {of} "
            f"{_verb(measured, 'was', 'were')} to what was accepted.{dropped}"
        )
        planned = self._planned(
            facts,
            routing,
            request,
            sentence,
            NOTHING_LEAVES,
            [
                candidate.id,
                [[s.asset_id, s.revision, s.mask_key] for s in validation],
                sorted(firsts.items()),
                blocker,
            ],
            blocker=blocker,
            model=candidate.name,
            cases=len(validation),
            held_out=len(validation),
            asset_ids=[s.asset_id for s in validation],
        )
        planned.validation, planned.groups, planned.firsts = validation, groups, firsts
        planned.left = frozenset(s.asset_id for s in left)
        return planned

    def _firsts(
        self, session: Session, facts: Facts, asset_ids: set[str]
    ) -> dict[str, tuple[str, list[str]]]:
        """The first generated mask of this label that each case was submitted from."""
        names = {m.id: m.name for m in facts.models}
        history: dict[str, list[Annotation]] = {}
        for annotation in session.list(Annotation, facts.project.id):
            if annotation.asset_id in asset_ids and annotation.proposal_id:
                history.setdefault(annotation.asset_id, []).append(annotation)
        result: dict[str, tuple[str, list[str]]] = {}
        for asset_id, revisions in history.items():
            for annotation in sorted(revisions, key=lambda a: a.revision):
                try:
                    proposal = session.get(Proposal, str(annotation.proposal_id))
                except NotFound:
                    continue
                if (
                    facts.label.id in proposal.label_ids
                    and proposal.slice is None
                    and proposal.volume_plane is None
                    and proposal.image_region is None
                ):
                    result[asset_id] = proposal.mask_key, self._makers(names, proposal)
                    break
        return result

    @staticmethod
    def _makers(names: dict[str, str], proposal: Proposal) -> list[str]:
        """The models that made a generated mask, by name."""
        makers = {names.get(i, "A deleted model") for i in proposal.model_ids}
        if proposal.first:
            # The hosted model that found the label, beside the one that drew.
            found = proposal.first
            makers.add(names.get(found.locator_id, found.locator))
        return sorted(makers)

    def cases(self, project_id: str, label_id: int) -> list[LabelCase]:
        """The volumes of the project as this label sees them, in the project's order: the
        place of each in the label's training, how it stands, what made its mask and the
        member it is with."""
        from monailabel.core.models import Membership as Member
        from monailabel.server.drafts import MaskDraft

        with self.store.transaction() as session:
            facts = self._facts(session, project_id, label_id)
            names = {m.id: m.name for m in facts.models}
            firsts = self._firsts(
                session, facts, {c.asset.id for c in facts.cases if c.annotation is not None}
            )
            members = {m.id: m.user_id for m in session.list(Member, project_id)}
            assigned: dict[tuple[str, str], str | None] = {
                (a.asset_id, a.task): members.get(a.membership_id)
                for a in session.list(Assignment, project_id)
            }
            drafting: dict[tuple[str, str], str] = {}
            for draft in session.list(MaskDraft, project_id):
                task = "review" if draft.mode == "review" else "annotate"
                drafting.setdefault((draft.asset_id, task), draft.user_id)

            def member(user_id: str | None) -> str | None:
                if not user_id:
                    return None
                try:
                    return session.get(User, user_id).username
                except NotFound:
                    return None

            listed = []
            for case in facts.cases:
                holder = source = None
                if case.state in ("waiting", "generated", "submitted"):
                    # What it needs next is a person's: to annotate it, or to review it.
                    key = case.asset.id, "review" if case.state == "submitted" else "annotate"
                    holder = member(assigned.get(key)) or member(drafting.get(key))
                if case.proposal is not None:
                    source = ", ".join(self._makers(names, case.proposal))
                elif case.state in ("submitted", "accepted") and case.asset.id in firsts:
                    source = ", ".join(firsts[case.asset.id][1])
                listed.append(
                    LabelCase(
                        asset_id=case.asset.id,
                        name=case.asset.name,
                        membership=case.membership,
                        state=case.state,
                        flagged=case.flagged,
                        source=source,
                        holder=holder,
                    )
                )
        return listed

    # What a person confirms.

    def run(
        self,
        project_id: str,
        label_id: int,
        body: RunLabelStep,
        user_id: str,
        key: str | None = None,
        *,
        by_itself: bool = False,
    ) -> LabelRun:
        """Do the step that was previewed, and nothing that the preview did not show.

        `by_itself` is set by New label when it goes on without a manager. A manager's
        own confirmation takes away whatever stopped New label at that step.
        """
        action = body.request.action
        if key and (repeated := self._repeated(project_id, action, key)):
            return repeated
        planned = self.plan(project_id, label_id, body.request, user_id)
        preview = planned.preview
        if preview.project_version != body.project_version:
            raise Conflict(PROJECT_CHANGED)
        if preview.fingerprint != body.fingerprint:
            raise Conflict(PLAN_CHANGED)
        if preview.blocker:
            raise DomainError(preview.blocker)
        if preview.remote and not body.allow_remote:
            raise DomainError(UNCONFIRMED)
        if action == "start":
            return self._run_start(planned, user_id)

        def guard(session: Session) -> None:
            # Check at enqueue, even when preparing a training snapshot or a
            # selection took time after the manager's plan was verified.
            current, _ = self._settings(session, project_id, label_id)
            if (
                current.paused
                or current.version != planned.facts.settings.version
                or current.learner_id != planned.facts.settings.learner_id
            ):
                raise Conflict(PLAN_CHANGED)
            if not by_itself:
                forget(session, project_id, label_id, action)

        with label_run(label_id, guard):
            return self._submit(planned, body, user_id, key)

    def _submit(
        self, planned: Planned, body: RunLabelStep, user_id: str, key: str | None
    ) -> LabelRun:
        action = body.request.action
        project_id = planned.facts.project.id
        if action == "first":
            return LabelRun(action=action, job_id=self._run_batch(planned, user_id, key).id)
        if action == "check":
            return LabelRun(action=action, job_id=self._run_check(planned, body, user_id, key).id)
        if action == "train":
            assert planned.facts.learner is not None
            job = self.learning.start(
                project_id, planned.facts.learner.id, StartTraining(), authorized_by=user_id
            )
            return LabelRun(action=action, job_id=job.id)
        return LabelRun(action=action, job_id=self._run_compare(planned, user_id, key).id)

    def _repeated(self, project_id: str, action: Action, key: str) -> LabelRun | None:
        """The job that an earlier request with this idempotency key started.

        The work it started changes what a new preview would show, so a repeated request
        is answered before anything is planned again.
        """
        kinds = {
            "first": {"batch_annotate"},
            "check": {"mask_check"},
            "compare": {"evaluate", "label_compare"},
        }.get(action, set())
        for job in self.store.list(Job, project_id):
            if job.idempotency_key == key:
                if job.kind not in kinds:
                    raise Conflict("Idempotency key was already used for a different request.")
                return LabelRun(action=action, job_id=job.id)
        return None

    def _unchanged(self, session: Session, planned: Planned, user_id: str = "") -> Facts:
        """Read the label again inside a write, and refuse what the preview did not show."""
        before = planned.facts
        facts = self._facts(session, before.project.id, before.label.id, user_id)
        learner, split = facts.learner, facts.split
        if (
            facts.project.version != before.project.version
            or facts.settings.version != before.settings.version
            or (learner.id if learner else None) != (before.learner.id if before.learner else None)
            or (split.version if split else None)
            != (before.split.version if before.split else None)
            or [m.id for m in facts.versions] != [m.id for m in before.versions]
        ):
            raise Conflict(PLAN_CHANGED)
        return facts

    def _divide(
        self, session: Session, facts: Facts, learner: Learner, shown: Division | None = None
    ) -> None:
        """Save every patient group's place in this label's split."""
        division = divide(
            learner.id, facts.settings.held_out_percent, facts.split, facts.related, facts.excluded
        )
        if shown is not None and division.planned != shown.planned:
            # A case arrived after the preview; its place was not shown.
            raise Conflict(PLAN_CHANGED)
        record = facts.split or ModelSplit(
            id=learner.id, project_id=facts.project.id, learner_id=learner.id
        )
        updates = {
            "validation_mode": "percentage",
            "validation_percentage": facts.settings.held_out_percent,
            "label_ids": [0, facts.label.id],
            "training_groups": sorted(division.training_groups),
            "validation_groups": sorted(division.validation_groups),
            "training_image_keys": sorted(division.training_images),
            "validation_image_keys": sorted(division.validation_images),
        }
        if facts.split is None:
            session.insert(record.model_copy(update=updates | {"version": 1}))
        elif any(getattr(record, key) != value for key, value in updates.items()):
            session.update(record.model_copy(update=updates | {"version": record.version + 1}))

    def _run_start(self, planned: Planned, user_id: str) -> LabelRun:
        assert planned.learner is not None and planned.start_settings is not None
        learner = self.learning.create(planned.facts.project.id, planned.learner)
        try:
            with self.store.transaction() as session:
                facts = self._unchanged(session, planned)
                self._divide(session, replace(facts, settings=planned.start_settings), learner)
                update: dict[str, object] = {
                    "learner_id": learner.id,
                    "paused": False,
                    "version": facts.settings.version + 1,
                }
                if planned.start_settings.continues:
                    # From here New label goes on under the manager who confirmed Start.
                    update |= {"continues_by": user_id, "continues_at": datetime.now(UTC)}
                settings = planned.start_settings.model_copy(update=update)
                if facts.stored:
                    session.update(settings)
                else:
                    settings = settings.model_copy(update={"created_at": datetime.now(UTC)})
                    session.insert(settings)
        except BaseException:
            # A setup that no label points to would only be a stray entry under Models.
            # Another start of the same plan may have got there first and kept it.
            with self.store.transaction() as session:
                if not any(
                    work.learner_id == learner.id
                    for work in session.list(LabelWork, learner.project_id)
                ):
                    session.update(
                        learner.model_copy(
                            update={"archived": True, "version": learner.version + 1}
                        )
                    )
            raise
        return LabelRun(action="start", learner_id=learner.id)

    def _run_batch(self, planned: Planned, user_id: str, key: str | None) -> Job:
        facts, request = planned.facts, planned.selection
        assert facts.learner is not None and request is not None
        with self.store.transaction() as session:
            self._divide(
                session, self._unchanged(session, planned), facts.learner, planned.division
            )
        # Planned again now that every group has its place: a case that the split has
        # just held out is no longer eligible for the model it scores.
        selection = self.selection.preview(facts.project.id, request, preparer_id=user_id)
        sent = selection.first
        if [a.id for a in selection.source.assets] != planned.preview.asset_ids or (
            sent.identity if sent else None
        ) != planned.first:
            raise Conflict(PLAN_CHANGED)
        return self.batch.start(
            facts.project.id,
            BatchAnnotateRequest(
                limit=selection.preview.limit,
                # A first annotation is recorded under the model that draws its pixels.
                model_id=sent.preview.segmenter_id if sent else selection.models[0].id,
                label_ids=[facts.label.id],
                prompt=facts.project.instructions,
            ),
            user_id,
            prepared=selection,
            key=key,
        )

    def _run_check(
        self, planned: Planned, body: RunLabelStep, user_id: str, key: str | None
    ) -> Job:
        plan, facts = planned.check, planned.facts
        assert plan is not None
        accepting = facts.settings.auto_accept

        def settled(context: JobContext, entry: dict[str, JsonValue]) -> None:
            self._settle(planned, user_id, context, entry)

        return self.checks.start(
            facts.project.id,
            RunMaskCheck(
                request=plan.request,
                fingerprint=plan.preview.fingerprint,
                allow_remote=body.allow_remote,
            ),
            user_id,
            key,
            # Kept in the job: which label asked, and whether its masks could be accepted.
            origin={"label_agent": {"label_id": facts.label.id, "auto_accept": accepting}},
            # The only way into auto-accept: a check that a manager confirmed while the
            # setting was on, and whose preview said so.
            settled=settled if accepting else None,
        )

    def _settle(
        self, planned: Planned, user_id: str, context: JobContext, entry: dict[str, JsonValue]
    ) -> None:
        """Decide on one case whose check has finished, and say in its job what was decided."""
        name = next(
            (c.asset.name for c in planned.facts.cases if c.asset.id == entry.get("asset_id")),
            "A case",
        )
        try:
            with self.store.transaction() as session:
                decided = self._accept(session, planned, user_id, context.job_id, entry)
        except DomainError as error:
            decided = str(error)
        except Cancelled:
            raise
        except Exception:
            # Nothing was accepted: the write did not happen. The check goes on.
            logger.exception("Auto-accept failed for a case of job %s", context.job_id)
            decided = "Auto-accept failed. See the server log."
        if isinstance(decided, str):
            entry["auto_accept"] = {"accepted": False, "reason": decided}
            context.log(f"{name}: left for a person. {decided}")
            return
        entry["auto_accept"] = {
            "accepted": True,
            "annotation_id": decided.annotation_id,
            "decision_id": decided.decision_id,
        }
        context.log(
            f"{name}: submitted and accepted without a person, under the auto-accept "
            f"setting of {decided.manager}."
        )

    def _accept(
        self,
        session: Session,
        planned: Planned,
        user_id: str,
        job_id: str,
        entry: dict[str, JsonValue],
    ) -> AutoAcceptance | str:
        """Submit and accept one checked case, or say why a person must decide on it.

        Everything is read again in this write. Whatever the rule cannot establish
        leaves the case for a person.
        """
        from monailabel.server.drafts import MaskDraft, resolve_prepared

        before, check = planned.facts, planned.check
        assert check is not None
        project_id, label = before.project.id, before.label
        if session.get(Job, job_id).status in TERMINAL_STATUSES:
            raise Cancelled()
        facts = self._facts(session, project_id, label.id, user_id)
        settings = facts.settings
        if settings.version != before.settings.version:
            return "The settings of this label changed during the check."
        if refusal := self._auto_refusal(facts):
            return refusal
        manager = facts.manager
        assert manager is not None and settings.auto_accept_at is not None
        case = next((c for c in facts.cases if c.asset.id == entry.get("asset_id")), None)
        if case is None:
            return "This case is not a volume of the project."
        said = outcome_of(entry, label.id)
        if refusal := auto_accept_refusal(settings, case.membership, said):
            return refusal
        # The mask that waits now: the corrected one where the check kept a correction.
        correction = entry.get("correction")
        current = correction if isinstance(correction, dict) else entry
        mask = case.proposal
        if (
            mask is None
            or mask.id != current.get("proposal_id")
            or mask.id not in generated_masks(session, project_id, user_id)
        ):
            return MASK_CHANGED
        if mask.label_ids != [label.id]:
            return "This mask holds other labels too."
        if case.flagged:
            return "A shape check flagged this mask."
        if any(
            a.task == "review" and a.asset_id == case.asset.id
            for a in session.list(Assignment, project_id)
        ):
            return "A reviewer is assigned to this case."
        for draft in session.list(MaskDraft, project_id):
            if draft.proposal_id != mask.id:
                continue
            if not resolve_prepared(session, self.artifacts, draft).prepared:
                return "This mask has saved edits."
            # An unedited copy is now represented by the submitted revision.
            session.connection.execute(
                "DELETE FROM records WHERE kind='MaskDraft' AND id=?", (draft.id,)
            )
        annotation = submit_mask(session, case.asset, mask, AUTO_REVIEWER)
        checked = sorted({*said.passed, *said.corrected})
        at = settings.auto_accept_at
        decision = ReviewDecision(
            project_id=project_id,
            asset_id=case.asset.id,
            annotation_id=annotation.id,
            revision=annotation.revision,
            reviewer_id=AUTO_REVIEWER,
            verdict="accepted",
            comment=(
                "Accepted by New label without a person, under the auto-accept setting of "
                f"{manager.username}, on since {_day(at)}. {check.model.name} "
                f'passed all {_plural(len(checked), "annotated slice")} of "{label.name}", '
                "its first and last slices among them"
                + (
                    f", after {check.corrector.name} drew {len(said.corrected)} of them again."
                    if check.corrector and said.corrected
                    else "."
                )
            ),
        )
        session.insert(decision)
        record = AutoAcceptance(
            project_id=project_id,
            label_id=label.id,
            asset_id=case.asset.id,
            annotation_id=annotation.id,
            decision_id=decision.id,
            proposal_id=mask.id,
            manager_id=manager.id,
            manager=manager.username,
            turned_on_at=at,
            settings_version=settings.version,
            confirmed_by=user_id,
            job_id=job_id,
            model_id=check.model.id,
            model=check.model.name,
            corrector=check.corrector.name if check.corrector and said.corrected else None,
            slices=checked,
            corrected=sorted(said.corrected),
            ends=sorted(said.ends),
        )
        session.insert(record)
        refresh_percentage_sets(session, project_id)
        return record

    def _run_compare(self, planned: Planned, user_id: str, key: str | None) -> Job:
        facts, routing = planned.facts, planned.routing
        candidate, label, settings = facts.versions[-1], facts.label, facts.settings
        project = facts.project
        if routing.route == "known" and routing.specialist:
            snapshot = self._held_out(
                facts, [candidate, routing.specialist], save=True, without=planned.left
            )
            try:
                return self.learning.evaluate(
                    project.id,
                    EvaluateRequest(
                        snapshot_id=snapshot.id,
                        candidate_id=candidate.id,
                        baseline_id=routing.specialist.id,
                        label_ids=[label.id],
                        min_dice=settings.dice_floor,
                        min_improvement=0,
                    ),
                    key,
                    authorized_by=user_id,
                )
            except BaseException:
                # A saved snapshot keeps its cases from being deleted; this one scored nothing.
                with self.store.transaction() as session:
                    session.connection.execute(
                        "DELETE FROM records WHERE kind='Snapshot' AND id=?", (snapshot.id,)
                    )
                raise
        validation, groups, firsts = planned.validation, planned.groups, planned.firsts

        def guard(session: Session) -> None:
            if "compare" in self._under_way(self._unchanged(session, planned)):
                raise Conflict(f"A comparison of {candidate.name} has not finished yet.")

        def work(context: JobContext) -> Outcome:
            context.log(
                f"Scoring {candidate.name} on {_plural(len(validation), 'held-out accepted case')} "
                f"of {_plural(groups, 'patient group')}. Nothing leaves this server."
            )
            self.scorer.check_references(validation, [label.id], context.check_cancelled)

            def progress(index: int, count: int) -> None:
                context.progress(0.9 * index / count, f"Held-out case {index + 1} of {count}")

            # Each case's own Dice is kept beside the pooled one that the rule reads.
            each = Comparisons(validation, self.artifacts)
            score, _ = self.scorer.score(
                project,
                candidate,
                validation,
                [label.id],
                progress,
                context.check_cancelled,
                comparisons=each,
            )
            dice = score.per_class[label.id]
            scored = [
                CaseDice(
                    asset_id=asset_id, dice=each.counts[asset_id, False].dice, revision=revision
                )
                for asset_id, revision in {s.asset_id: s.revision for s in validation}.items()
            ]
            hits = total = measured = 0
            makers: set[str] = set()
            for sample in validation:
                context.check_cancelled()
                if sample.asset_id not in firsts:
                    continue
                mask_key, models = firsts[sample.asset_id]
                first = self.artifacts.array(mask_key) == label.id
                accepted = self.artifacts.array(sample.mask_key) == label.id
                if first.shape != accepted.shape:
                    continue
                measured += 1
                makers.update(models)
                hits += int(np.count_nonzero(first & accepted))
                total += int(np.count_nonzero(first)) + int(np.count_nonzero(accepted))
            first_dice = 2 * hits / total if total else None
            of = "this case" if measured == 1 == len(validation) else f"{measured} of these cases"
            context.log(
                f"{candidate.name}: Dice {dice:.4f}."
                + (
                    f" The first {_verb(measured, 'annotation', 'annotations')} of {of}: "
                    f"Dice {first_dice:.4f} against what was accepted."
                    if first_dice is not None
                    else " None of these cases has a stored first annotation."
                )
            )
            comparison = LabelComparison(
                project_id=project.id,
                label_id=label.id,
                model_id=candidate.id,
                route=routing.route,
                held_out_cases=len(validation),
                held_out_groups=groups,
                dice=dice,
                first_dice=first_dice,
                first_cases=measured,
                first_models=sorted(makers),
                cases=scored,
                dice_floor=settings.dice_floor,
                min_held_out=settings.min_held_out,
                case_floor=settings.case_floor,
            )
            return Outcome(
                {
                    "comparison_id": comparison.id,
                    "model_id": candidate.id,
                    "dice": dice,
                    "first_dice": first_dice,
                    "first_cases": measured,
                    "held_out_cases": len(validation),
                    "held_out_groups": groups,
                    # The lowest Dice of one held-out case on its own.
                    "lowest_dice": min(
                        (case.dice for case in scored if case.dice is not None), default=None
                    ),
                },
                [comparison],
            )

        return self.jobs.submit(
            "label_compare",
            project.id,
            {"label_id": label.id, "model_id": candidate.id, "user_id": user_id},
            work,
            key,
            guard=guard,
        )

    def record(self, project_id: str, label_id: int) -> LabelRecord:
        """What this label cost and what it produced, from records that outlive samples."""
        with self.store.transaction() as session:
            facts = self._facts(session, project_id, label_id)
            sent = [
                use for use in HostedLedger.of(session, project_id) if label_id in use.label_ids
            ]
            efforts = {c.annotation_id: c for c in session.list(Correction, project_id)}
            accepted = [c for c in facts.cases if c.state == "accepted" and c.annotation]
            firsts = self._firsts(session, facts, {c.asset.id for c in accepted})
            automatic = {
                a.decision_id: a
                for a in session.list(AutoAcceptance, project_id)
                if a.label_id == label_id
            }
        listed = []
        for case in accepted:
            assert case.annotation is not None and case.decision is not None
            effort = efforts.get(case.annotation.id)
            # A viewer that reports neither time nor edits measured nothing: that is not
            # a correction of zero seconds.
            measured = effort is not None and bool(effort.active_seconds or effort.edits)
            changed = effort.changes.get(label_id) if effort else None
            maker = firsts.get(case.asset.id)
            # Only while that decision stands: a person may have decided since.
            rule = automatic.get(case.decision.id)
            listed.append(
                CaseCorrection(
                    asset_id=case.asset.id,
                    name=case.asset.name,
                    accepted_at=case.decision.created_at,
                    evaluation_only=case.membership == "evaluation_only",
                    seconds=effort.active_seconds if effort and effort.active_seconds else None,
                    edits=effort.edits if effort and measured else None,
                    changed=changed[0] / changed[1] if changed and changed[1] else None,
                    held_out=case.membership == "held_out",
                    first_model=", ".join(maker[1]) if maker else None,
                    automatic=f"New label, under the auto-accept setting of {rule.manager}"
                    if rule
                    else None,
                )
            )
        listed.sort(key=lambda c: (c.accepted_at, c.asset_id))
        names = {m.id: m.name for m in facts.models}
        versions = []
        # The lowest held-out case of each comparison, on either route.
        # Each stored comparison as it is read: without the held-out cases whose accepted
        # mask began as a mask of this training setup. One that has no other case is no
        # score, and is not listed as one.
        places = {case.asset.id: case.group for case in facts.cases}
        readings = {
            e.id: _reading(
                facts,
                [(c.asset_id, c.revision, c.candidate_dice) for c in e.cases],
                e.candidate.per_class.get(label_id, 0.0),
                counted,
                len(e.validation_assets),
                facts.scored.get(e.id, {}),
            )
            for e, counted in facts.evaluations
        }
        readings |= {
            c.id: _reading(
                facts,
                [(x.asset_id, x.revision, x.dice) for x in c.cases],
                c.dice,
                c.held_out_groups,
                c.held_out_cases,
                places,
            )
            for c in facts.comparisons
        }
        lows: dict[str, tuple[str | None, float | None]] = {
            key: _lowest(facts, reading.each) or (None, None) for key, reading in readings.items()
        }
        besides = {
            e.id: _beside(
                facts, e, names.get(e.baseline_id, "A deleted model"), readings[e.id].skip
            )
            for e, _ in facts.evaluations
        }
        for number, model in enumerate(facts.versions, 1):
            scores = [
                HeldOutScore(
                    kind="training",
                    at=report.created_at,
                    dice=report.metrics.per_class[label_id],
                    cases=len(report.validation_assets),
                )
                for report in facts.reports
                if report.model_id == model.id
                and report.metrics
                and label_id in report.metrics.per_class
            ]
            scores += [
                HeldOutScore(
                    kind="comparison",
                    at=evaluation.created_at,
                    dice=readings[evaluation.id].scored,
                    cases=readings[evaluation.id].cases,
                    groups=readings[evaluation.id].groups,
                    own_cases=readings[evaluation.id].own,
                    baseline=besides[evaluation.id].name,
                    baseline_dice=besides[evaluation.id].dice,
                    baseline_cases=besides[evaluation.id].cases,
                    compared_dice=besides[evaluation.id].version
                    if besides[evaluation.id].cases is not None
                    else None,
                    baseline_own=besides[evaluation.id].own,
                    route="known",
                    dice_floor=evaluation.min_dice,
                    lowest_case=lows[evaluation.id][0],
                    lowest_dice=lows[evaluation.id][1],
                )
                for evaluation, _ in facts.evaluations
                if evaluation.candidate_id == model.id
                and label_id in evaluation.candidate.per_class
                and readings[evaluation.id].dice is not None
            ]
            scores += [
                HeldOutScore(
                    kind="comparison",
                    at=comparison.created_at,
                    dice=readings[comparison.id].scored,
                    cases=readings[comparison.id].cases,
                    groups=readings[comparison.id].groups,
                    own_cases=readings[comparison.id].own,
                    first_dice=comparison.first_dice,
                    first_cases=comparison.first_cases,
                    route=comparison.route,
                    dice_floor=comparison.dice_floor,
                    lowest_case=lows[comparison.id][0],
                    lowest_dice=lows[comparison.id][1],
                    case_floor=comparison.case_floor,
                )
                for comparison in facts.comparisons
                if comparison.model_id == model.id and readings[comparison.id].dice is not None
            ]
            changes = [
                DefaultChange(
                    at=promotion.created_at,
                    replaced=names.get(promotion.previous_defaults[label_id], "A deleted model")
                    if label_id in promotion.previous_defaults
                    else None,
                    restored=promotion.reverted,
                )
                for promotion in facts.promotions
                if promotion.model_id == model.id
            ]
            versions.append(
                VersionRecord(
                    model_id=model.id,
                    name=model.name,
                    number=number,
                    created_at=model.created_at,
                    training_groups=len(set(model.training_groups)),
                    scores=sorted(scores, key=lambda s: s.at),
                    made_default=changes,
                )
            )
        routing = self._routing(facts)
        return LabelRecord(
            project_id=project_id,
            label_id=label_id,
            label=facts.label.name,
            route=routing.route,
            route_sentence=self._route_sentence(facts, routing, self._hosted(facts)),
            override=routing.route == "override",
            settings=facts.settings,
            images_sent=sum(use.images for use in sent),
            sent=[
                SentImages(
                    purpose=use.purpose,
                    job_kind=use.job_kind,
                    model=use.model,
                    model_ref=use.model_ref,
                    destination=use.destination,
                    images=use.images,
                    requests=use.requests,
                    first_at=use.created_at,
                    last_at=use.last_at,
                )
                for use in sent
            ],
            auto_accepted=sum(1 for c in listed if c.automatic),
            corrections=listed,
            versions=versions,
            taken=facts.course.history if facts.course else [],
            # A step that New label no longer takes is not one it holds.
            held=sorted(
                (
                    step
                    for step in facts.course.taken.values()
                    if step.held and step.action not in ("default", "rest")
                ),
                key=lambda s: s.at,
            )
            if facts.course
            else [],
            # The first round begins with the start, and each later one with its batch.
            rounds=[facts.learner.created_at, *facts.batches[1:]] if facts.learner else [],
        )
