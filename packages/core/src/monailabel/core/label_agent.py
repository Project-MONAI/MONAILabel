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

"""New label: one label of a project, from its first masks to a small local model.

Only settings are stored, and the steps New label took by itself. The step a label is at
is worked out from the project's masks, decisions and model versions each time it is
asked for, so it cannot drift. New label never chooses which model is used: it trains a
version, says how it scored, and leaves the choice to the people of the project.
"""

from datetime import datetime
from typing import Literal

from pydantic import Field, JsonValue

from monailabel.core.first_annotation import FirstAnnotationPlan
from monailabel.core.label_work import MaskCheckPlan, SliceChoice
from monailabel.core.models import Contract, Record
from monailabel.core.work import TrainingReadiness

# Known: a local specialist model of the project supports the label. Override: one does,
# and the label is treated as new all the same. Unknown: none does.
Route = Literal["known", "override", "unknown"]
# What a person can confirm: the steps of the label.
Action = Literal["start", "first", "check", "train", "compare"]
# A step that New label took by itself, as it was recorded. Earlier releases also made a
# version the label's default and annotated the remaining cases with it; a record of
# those steps is still read.
PastAction = Literal["start", "first", "check", "train", "compare", "default", "rest"]
Step = Literal[
    "unsupported",
    "start",
    "first",
    "check",
    "review",
    "train",
    "compare",
    "done",
]
# What a hosted model was asked for.
Purpose = Literal["annotate", "classify", "check", "locate"]
Membership = Literal["training", "held_out", "evaluation_only", "unassigned"]
# The reviewer of a decision that no person made. It is no account and can never sign in:
# an account's id is 32 hexadecimal digits.
AUTO_REVIEWER = "new-label"
# Where New label stands with a label that goes on by itself. Off: a manager confirms
# every step. Working: its own work is queued or running. Review: people decide next.
# Manager: it needs something that only a manager gives, such as an approval to send
# images. Stopped: a step it took failed or changed nothing. Done: nothing waits.
# "people" is a label whose remaining cases are held by work of people that is under way.
# A manager can pause the whole run independently of a failed step.
Going = Literal["off", "working", "review", "people", "manager", "stopped", "paused", "done"]
# The steps of one round of a label, as the pages draw them. "annotate" is the first
# annotations, which make the masks of a round.
Stage = Literal["start", "annotate", "check", "review", "train", "compare"]


class LabelWork(Record):
    """The New label settings of one label."""

    project_id: str
    label_id: int = Field(ge=1, le=255)
    # Ignore the local specialist models for this label.
    treat_as_new: bool = False
    # Maximum cases per first-annotation batch, including automatic rounds.
    batch_size: int = Field(default=5, ge=1, le=100)
    # Accepted patient groups at which training is proposed.
    train_at: int = Field(default=10, ge=2, le=10000)
    held_out_percent: int = Field(default=20, ge=5, le=50)
    # Training is proposed again when the training groups have grown by this much.
    retrain_growth_percent: int = Field(default=50, ge=10, le=1000)
    # Accepted held-out patient groups that a comparison needs.
    min_held_out: int = Field(default=5, ge=1, le=10000)
    # The Dice on held-out cases that the run asks of a local model.
    dice_floor: float = Field(default=0.85, ge=0, le=1)
    # The lowest Dice any single held-out case may have for a version to meet what the
    # run asks. A pooled Dice can hide one case that came out wrong. 0 leaves this part
    # of the rule out.
    case_floor: float = Field(default=0.70, ge=0, le=1)
    recipe: Literal["monai-unet", "nnunet-v2"] = "monai-unet"
    # nnU-Net plans for one modality.
    modality: Literal["CT", "MRI"] | None = None
    # Advanced: the recipe's own settings for this label's training setup.
    recipe_settings: dict[str, JsonValue] = Field(default_factory=dict)
    # The check of generated masks: which slices a hosted vision model is shown, and
    # whether a local model draws the flagged ones again.
    check_slices: SliceChoice = "few"
    correct_flagged: bool = True
    auto_accept: bool = False
    # The manager who turned auto-accept on, and when.
    auto_accept_by: str | None = None
    auto_accept_at: datetime | None = None
    # The training setup that New label created for this label. Its split says which
    # cases are held out.
    learner_id: str | None = None
    paused: bool = False
    # Once started, New label takes each next step by itself and waits only for the
    # people who review. It does so under the manager who confirmed Start or turned
    # this on, from that time, and only while that account manages the project.
    continues: bool = True
    continues_by: str | None = None
    continues_at: datetime | None = None
    # An explicit choice is kept even if the connection becomes unavailable.
    vision_model_id: str | None = None
    # Automatic sharing is scoped to this label and the exact model connection.
    # An earlier approval that named only a host needs a new confirmation.
    sends_target: str | None = None
    sends: bool = False
    sends_by: str | None = None
    sends_at: datetime | None = None
    sends_to: list[str] = Field(default_factory=list)
    version: int = 0


class LabelRunTarget(Contract):
    """The specific run and revision the manager saw."""

    learner_id: str = Field(min_length=1)
    base_version: int = Field(ge=0)


class LabelModelFloor(Record):
    """The per-case promotion threshold of a training setup whose run was deleted."""

    project_id: str
    label_id: int
    case_floor: float


class StepTaken(Contract):
    """One step that New label took by itself."""

    action: PastAction
    at: datetime
    # The manager under whose confirmation it was taken, by name.
    by: str = ""
    # The work it started, when the step is one that runs as a job.
    job_id: str | None = None
    # What the step took: its cases, its version. The same step with the same key
    # would change nothing a second time.
    key: str = ""
    # Why the step could not be taken, or that it left the label where it was.
    held: str | None = None
    # Whether the step was run. An entry that only says why it could not be is not one.
    ran: bool = True
    # Started again once, after a server restart interrupted it.
    again: bool = False


class LabelCourse(Record):
    """What New label did by itself for one label. Kept apart from its settings, whose
    version guards the settings form."""

    project_id: str
    label_id: int
    # The latest time each step was taken by itself. A manager's own confirmation of a
    # step removes its entry, and with it whatever stopped New label there.
    taken: dict[str, StepTaken] = Field(default_factory=dict)
    # Every step taken by itself, oldest first, the latest hundred.
    history: list[StepTaken] = Field(default_factory=list)


class LabelSettingsUpdate(Contract):
    base_version: int = Field(ge=0)
    treat_as_new: bool | None = None
    batch_size: int | None = Field(default=None, ge=1, le=100)
    train_at: int | None = Field(default=None, ge=2, le=10000)
    held_out_percent: int | None = Field(default=None, ge=5, le=50)
    retrain_growth_percent: int | None = Field(default=None, ge=10, le=1000)
    min_held_out: int | None = Field(default=None, ge=1, le=10000)
    dice_floor: float | None = Field(default=None, ge=0, le=1)
    case_floor: float | None = Field(default=None, ge=0, le=1)
    recipe: Literal["monai-unet", "nnunet-v2"] | None = None
    modality: Literal["CT", "MRI"] | None = None
    recipe_settings: dict[str, JsonValue] | None = None
    check_slices: SliceChoice | None = None
    correct_flagged: bool | None = None
    auto_accept: bool | None = None
    # Turning auto-accept on is refused without this.
    confirm_auto_accept: bool = False
    continues: bool | None = None
    vision_model_id: str | None = Field(default=None, min_length=1)
    sends: bool | None = None
    # Turning the standing approval on is refused without this.
    confirm_sends: bool = False
    confirm_target: str | None = None


class HostedUse(Record):
    """Images sent to one hosted model for one purpose. It names no case, job or person."""

    # Not `project_id`: the count is no part of the project's working records, and it
    # outlives the samples and jobs it counted. It is removed with its project.
    project: str
    # The labels the model was asked about, when the request named any.
    label_ids: list[int] = Field(default_factory=list)
    purpose: Purpose
    # The kind of work that sent them; empty when no job did.
    job_kind: str = ""
    model_id: str
    model: str
    # The provider's own name for the model.
    model_ref: str = ""
    # The host that received them.
    destination: str
    images: int = 0
    requests: int = 0
    last_at: datetime


class CaseDice(Contract):
    """One held-out case's own Dice in a comparison. A pooled Dice can hide a case."""

    asset_id: str
    # Unset where neither the accepted mask nor the version's has the label.
    dice: float | None
    # The revision of the accepted mask that was scored. A comparison from before it was
    # kept has none, and is read by the case as it stands.
    revision: int | None = None


class LabelComparison(Record):
    """A trained version scored on held-out accepted cases. Nothing was sent to make it."""

    project_id: str
    label_id: int
    model_id: str
    route: Route
    held_out_cases: int
    held_out_groups: int
    dice: float
    # How close the stored first annotations of those same cases were to what was
    # accepted, and how many of the cases had one.
    first_dice: float | None = None
    first_cases: int = 0
    first_models: list[str] = Field(default_factory=list)
    # Each held-out case's own Dice, beside `dice`, which pools their voxels. The rule
    # reads both.
    cases: list[CaseDice] = Field(default_factory=list)
    # The settings in force. A comparison from before the floor for each case has none.
    dice_floor: float
    min_held_out: int
    case_floor: float | None = None


class CheckOutcome(Contract):
    """What a check said about one label of one case, as the auto-accept rule reads it."""

    # Slices that the check meant to send.
    planned: int = Field(ge=0)
    # Slices that passed as they were generated.
    passed: list[int] = Field(default_factory=list)
    # Flagged slices that a local model drew again and that passed their second look.
    corrected: list[int] = Field(default_factory=list)
    # Slices that still need a person after any correction.
    flagged: list[int] = Field(default_factory=list)
    # Slices without a judgement, answered or not.
    unanswered: int = Field(default=0, ge=0)
    # The first and last slices of the label, which must pass as they were generated.
    ends: list[int] = Field(default_factory=list)


class AutoAcceptance(Record):
    """A case that New label submitted and accepted without a person, and under what."""

    project_id: str
    label_id: int
    asset_id: str
    annotation_id: str
    decision_id: str
    # The generated mask that was accepted.
    proposal_id: str
    # The manager who turned auto-accept on, when, and the settings in force.
    manager_id: str
    manager: str
    turned_on_at: datetime
    settings_version: int
    # The manager who confirmed the check that this decision was made in.
    confirmed_by: str
    job_id: str
    # The hosted vision model that checked the mask, and the local model that drew its
    # corrected slices.
    model_id: str
    model: str
    corrector: str | None = None
    # Every slice that was checked, those among them that were corrected, and the
    # label's first and last slices.
    slices: list[int]
    corrected: list[int] = Field(default_factory=list)
    ends: list[int]


class LabelCase(Contract):
    """One volume of the project, as a label's run sees it."""

    asset_id: str
    name: str
    # Its place in the label's training: trained on, held out for the comparison, kept
    # for evaluation alone, or without a place yet.
    membership: Membership
    # No mask of this label yet, a generated one that waits for a person, a submitted
    # one that waits for review, an accepted one, or an annotation of other labels.
    state: Literal["waiting", "generated", "submitted", "accepted", "other"]
    # Whether the check of its generated mask's shape flagged it.
    flagged: bool = False
    # The models that made its mask of this label, where a model made it first.
    source: str | None = None
    # The member it is with: the one it is assigned to for what it needs next, else the
    # one who has work on it saved and not sent.
    holder: str | None = None


class Tally(Contract):
    total: int = 0
    held_out: int = 0


class LabelCases(Contract):
    # No mask of this label yet.
    waiting: Tally = Field(default_factory=Tally)
    # Of those, the cases that can get a generated mask now: nothing of them is submitted
    # and no other work on them is under way.
    open: Tally = Field(default_factory=Tally)
    # A generated mask waits for a person.
    generated: Tally = Field(default_factory=Tally)
    # Of the generated masks, those a check flagged.
    flagged: Tally = Field(default_factory=Tally)
    # Submitted and not accepted.
    submitted: Tally = Field(default_factory=Tally)
    accepted: Tally = Field(default_factory=Tally)
    evaluation_only: int = 0
    # Submitted without this label. Generate masks leaves these cases out.
    other_labels: int = 0
    # Imported after the held-out cases were last chosen.
    unassigned: int = 0


class LabelChecks(Contract):
    """What hosted checks said about the generated masks of this label that wait now."""

    # Generated masks that this manager could have checked and no finished check has
    # looked at.
    unchecked: int = 0
    masks: int = 0
    slices: int = 0
    flagged: int = 0
    corrected: int = 0
    # Flagged slices that stay for a person.
    left: int = 0
    not_judged: int = 0


class LabelGroups(Contract):
    """Patient groups, as this label's training setup divides them."""

    total: int = 0
    held_out: int = 0
    accepted: int = 0
    accepted_training: int = 0
    accepted_held_out: int = 0
    # Of the accepted held-out groups, the ones a comparison can score. A group whose
    # accepted masks all began as masks of the label's own training setup is not one:
    # the model's Dice on them would be agreement with itself.
    scorable_held_out: int = 0


class ModelRef(Contract):
    id: str
    name: str


class HostedVision(ModelRef):
    """A configured choice, with an opaque identity for confirming this connection."""

    provider: str
    host: str
    target: str


class StepState(Contract):
    action: Action
    available: bool
    proposed: bool
    sentence: str


class JobProgress(Contract):
    """Work of a label that is queued or running."""

    id: str
    kind: str
    progress: float = 0
    message: str = ""
    # The step of the label that this work is.
    step: Action | None = None


class PathStep(Contract):
    """One step of the round a label is in."""

    step: Stage
    # Done in this round, the step the label is at, still ahead, or left out of the run.
    state: Literal["done", "now", "ahead", "left_out"]
    # Why a step is left out, in a few words.
    reason: str | None = None


class LabelProgress(Contract):
    """Where New label stands with one started label, for the pages that follow it."""

    project_id: str
    label_id: int
    label: str
    color: str
    # Whether it goes on by itself, under whose confirmation and since when.
    on: bool
    by: str | None = None
    since: datetime | None = None
    state: Going
    # The step it is at: the one under way, the one it takes next or the one it waits at.
    step: Step
    # What it is doing or waiting for.
    sentence: str
    # What comes after, where that helps: what the review leads to.
    next: str | None = None
    # Why it stopped, in a sentence of its own, and the work that ended badly, when
    # work did. Set while it is stopped.
    reason: str | None = None
    stopped_job: str | None = None
    # The step it takes by itself at its next look, when there is one.
    takes: Action | None = None
    # The step it waits at cannot be taken as the project stands, for want of a model
    # for one. The sentence says what is missing, and nothing waits to be confirmed.
    blocked: bool = False
    job: JobProgress | None = None
    # What waits for people: generated masks in My Work and submitted cases in Reviews.
    generated: int = 0
    submitted: int = 0
    # Of the generated masks, those the account that asked can inspect and submit.
    mine: int = 0
    # Of the generated masks, those that someone has saved edits to and not sent. My
    # Work lists such a mask as that person's saved edit.
    editing: int = 0
    # The latest trained version, and where it stands, in one sentence.
    model: ModelRef | None = None
    standing: str | None = None
    # When New label was started for the label.
    started_at: datetime | None = None
    # The round the label is in. A round is one batch of masks, their review, and the
    # training and comparison that follow when the rules call for them.
    round: int = Field(default=1, ge=1)
    # About how many rounds there are in all, as the label stands now.
    rounds_about: int = Field(default=1, ge=1)
    # The steps of the round the label is in.
    path: list[PathStep] = Field(default_factory=list)
    # How many cases a round takes at most, and how many cases have no mask yet and are
    # not being annotated now.
    per_round: int = 0
    left: int = 0
    # The cases of the label, and how many of them are accepted. Evaluation-only cases
    # and cases submitted without this label are not among them.
    cases: int = 0
    accepted: int = 0


class Candidate(Contract):
    """The latest trained version and how it stands."""

    model_id: str
    name: str
    dice: float | None = None
    # The model it was compared with, and that model's Dice where it is a measurement.
    # A held-out case whose accepted mask began as that model's own says nothing about
    # it, so it has no Dice where too few other cases were scored.
    baseline: str | None = None
    baseline_dice: float | None = None
    # Set where that Dice is of some of the held-out cases only: how many they are, and
    # this version's Dice on them alone. Both are the mean of each case's own Dice.
    baseline_cases: int | None = None
    compared_dice: float | None = None
    # How many held-out cases have an accepted mask that began as that model's own.
    baseline_own: int = 0
    held_out_groups: int = 0
    # How many held-out cases the score leaves out because their accepted mask began as
    # a mask of this label's own training setup.
    own_cases: int = 0
    # Whether it meets what the run asks of a local model. Nothing follows from it but
    # what is said: people choose the model they use.
    passes: bool = False
    sentence: str


class LabelStatus(Contract):
    project_id: str
    label_id: int
    label: str
    project_version: int
    settings: LabelWork
    route: Route
    route_sentence: str
    # Whether the override is in force: it is set and a specialist supports the label.
    override: bool
    specialist: ModelRef | None = None
    hosted: ModelRef | None = None
    vision_models: list[HostedVision] = Field(default_factory=list)
    sharing_approved: bool = False
    # The closest names a specialist supports, when none supports this label.
    suggestions: list[str] = Field(default_factory=list)
    # Why New label cannot work on this project.
    refusal: str | None = None
    learner: ModelRef | None = None
    step: Step
    sentence: str
    # Work of this label that is queued or running.
    working: list[str] = Field(default_factory=list)
    cases: LabelCases
    checks: LabelChecks = Field(default_factory=LabelChecks)
    # Who turned auto-accept on, when it is on.
    auto_accept_by: str | None = None
    groups: LabelGroups
    held_out_assets: list[str] = Field(default_factory=list)
    steps: list[StepState]
    # The steps that are finished as the label stands, "review" among them.
    done: list[Step] = Field(default_factory=list)
    candidate: Candidate | None = None
    notes: list[str] = Field(default_factory=list)
    # Whether New label goes on by itself, and where it stands when it does.
    agent: LabelProgress | None = None
    # Who gave the standing approval to send images, while it stands.
    sends_by: str | None = None
    # The current destination, also shown before a manager grants approval.
    sends_host: str | None = None


class LabelStepRequest(Contract):
    action: Action
    # Unsaved choices included in the Start preview and committed with its split.
    start_settings: LabelSettingsUpdate | None = None
    # First annotations and the check: the chosen cases, or the first `limit`.
    asset_ids: list[str] = Field(default_factory=list, max_length=100)
    limit: int | None = Field(default=None, ge=1, le=100)
    # First annotations: which specialist, when several support the label.
    model_id: str | None = None


class LabelStartPreview(Contract):
    """The effective choices in a proposed run, including any unsaved changes."""

    recipe: str
    modality: str | None = None
    groups: int
    min_held_out: int
    batch_size: int
    train_at: int
    continues: bool
    auto_accept: bool
    approved_vision: HostedVision | None = None
    training: str | None = None
    limit_pieces: bool = False


class LabelPreview(Contract):
    action: Action
    fingerprint: str
    project_version: int
    route: Route
    # What would happen.
    sentence: str
    # What would leave the server.
    leaves: str
    remote: bool = False
    images: int = 0
    destinations: list[str] = Field(default_factory=list)
    vision: HostedVision | None = None
    model: str | None = None
    cases: int = 0
    held_out: int = 0
    asset_ids: list[str] = Field(default_factory=list)
    # Why the step cannot run now. A run is refused with this sentence.
    blocker: str | None = None
    notes: list[str] = Field(default_factory=list)
    readiness: TrainingReadiness | None = None
    start: LabelStartPreview | None = None
    # A first annotation with a hosted vision model, as Generate masks previews it.
    first: FirstAnnotationPlan | None = None
    # A check of generated masks, as the check previews itself.
    check: MaskCheckPlan | None = None
    # What auto-accept would do in this run, when it is on.
    accepts: str | None = None


class RunLabelStep(Contract):
    request: LabelStepRequest
    fingerprint: str = Field(pattern="^[a-f0-9]{64}$")
    project_version: int = Field(ge=0)
    allow_remote: bool = False


class LabelRun(Contract):
    action: Action
    job_id: str | None = None
    learner_id: str | None = None


class SentImages(Contract):
    purpose: Purpose
    job_kind: str
    model: str
    model_ref: str
    destination: str
    images: int
    requests: int
    first_at: datetime
    last_at: datetime


class CaseCorrection(Contract):
    asset_id: str
    name: str
    accepted_at: datetime
    # The label record includes independent references, the run does not.
    evaluation_only: bool = False
    # None: not measured. A viewer that reports no time is not a correction of no time.
    seconds: int | None = None
    edits: int | None = None
    # The share of the first mask of this label that was changed, when it was measured.
    changed: float | None = None
    held_out: bool = False
    first_model: str | None = None
    # Set when New label accepted the case under a manager's auto-accept setting.
    automatic: str | None = None


class HeldOutScore(Contract):
    # Scored when the version was trained, or by a later comparison.
    kind: Literal["training", "comparison"]
    at: datetime
    dice: float
    cases: int
    groups: int | None = None
    # As in `Candidate`: the compared model, its Dice where that is a measurement, the
    # cases and this version's Dice on them where they are not all of the comparison's,
    # and how many accepted masks began as the compared model's own.
    baseline: str | None = None
    baseline_dice: float | None = None
    baseline_cases: int | None = None
    compared_dice: float | None = None
    baseline_own: int = 0
    # How many held-out cases of the comparison `dice` leaves out because their accepted
    # mask began as a mask of this label's own training setup. `cases`, `groups` and the
    # lowest case are then of the others.
    own_cases: int = 0
    first_dice: float | None = None
    first_cases: int | None = None
    route: Route | None = None
    dice_floor: float | None = None
    # The held-out case that scored lowest on its own, where the comparison kept them,
    # and the Dice that every case needed, where the comparison kept that.
    lowest_case: str | None = None
    lowest_dice: float | None = None
    case_floor: float | None = None


class DefaultChange(Contract):
    """One time a version was made the label's default, by an earlier release of New
    label. Kept as what happened: New label no longer changes a default."""

    at: datetime
    # The default it replaced, by name. None: the label had none.
    replaced: str | None = None
    # Whether the previous default was restored afterwards.
    restored: bool = False


class VersionRecord(Contract):
    model_id: str
    name: str
    # Its place among the label's versions in the order they were trained, as the Models
    # page numbers them.
    number: int = Field(default=1, ge=1)
    created_at: datetime
    training_groups: int
    scores: list[HeldOutScore] = Field(default_factory=list)
    made_default: list[DefaultChange] = Field(default_factory=list)


class LabelRecord(Contract):
    project_id: str
    label_id: int
    label: str
    route: Route
    route_sentence: str
    override: bool
    settings: LabelWork
    images_sent: int
    sent: list[SentImages]
    # Cases that were accepted without a person.
    auto_accepted: int = 0
    # Accepted cases in the order they were accepted.
    corrections: list[CaseCorrection]
    versions: list[VersionRecord]
    # The steps New label took by itself, oldest first.
    taken: list[StepTaken] = Field(default_factory=list)
    # The steps it holds as the label stands, each with why, oldest first. A step is
    # held until it is taken again or a manager confirms it.
    held: list[StepTaken] = Field(default_factory=list)
    # When each round of the label began, the first with the start of New label.
    rounds: list[datetime] = Field(default_factory=list)
