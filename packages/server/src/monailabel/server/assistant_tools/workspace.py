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

"""Workspace navigation and configuration tools; secrets are entered in protected forms."""

import json
import re
from typing import Literal
from uuid import uuid4

from pydantic import ConfigDict, Field, JsonValue

from monailabel.core.chat import ToolCall
from monailabel.core.colors import normalize
from monailabel.core.errors import DomainError
from monailabel.core.evaluation import (
    EvaluationReading,
    EvaluationSet,
    EvaluationSetVersion,
    ModelSplit,
)
from monailabel.core.models import (
    Asset,
    AssistantContext,
    AssistantReply,
    Contract,
    Evaluation,
    Job,
    Learner,
    ModelRecord,
    Project,
    ProjectCreate,
    ReviewDecision,
    Role,
)
from monailabel.core.review_units import ReviewUnit
from monailabel.core.text import counted
from monailabel.core.video import VideoAsset
from monailabel.providers.spatial import capabilities
from monailabel.server.evaluation_reading import readings
from monailabel.server.labels import label_names
from monailabel.server.models.anatomy import inherited, supports
from monailabel.server.selection import remote_model
from monailabel.server.training_samples import training_sources

from .base import (
    ToolContext,
    ToolRegistry,
    mentions_model,
    not_reviewing,
    require_review,
    require_submission,
    review_command,
)


class AgentArgs(Contract):
    task: Literal["acquire", "rank", "prepare", "compare", "correct", "learn", "release", "label"]
    strategy: (
        Literal[
            "representative",
            "cold_start",
            "target",
            "hybrid",
            "cost",
            "entropy",
            "random",
            "disagreement",
        ]
        | None
    ) = None
    limit: int | None = Field(default=None, ge=1, le=100)
    target: str | None = Field(
        default=None,
        max_length=80,
        description="One label name, for label and rank. For prepare use targets.",
    )
    targets: list[str] = Field(
        default_factory=list,
        max_length=31,
        description="For prepare: the label names the user said. They need not be labels "
        "of the project yet.",
    )
    model_name: str | None = Field(
        default=None,
        max_length=120,
        description="For prepare: the model the user named. Omit when none was named.",
    )
    modality: str | None = Field(default=None, max_length=16)


def _plan(args: AgentArgs) -> dict[str, JsonValue]:
    """What the page opens. Only Generate masks takes several labels or a model by name."""
    return args.model_dump(mode="json", exclude_none=True, exclude={"targets", "model_name"})


def open_label(ctx: ToolContext, args: AgentArgs) -> AssistantReply:
    """Say where one label stands with New label and open its dialog.

    It reads. A manager confirms Start in the dialog, and turns going on by itself on or
    off there. This reply starts and approves nothing either way.
    """
    ctx.service.auth.require(ctx.user, ctx.project.id, "manage")
    nothing = "Nothing was started or approved."
    data: dict[str, JsonValue] = {"agent": _plan(args)}
    wanted = normalize(args.target or "")
    label = next(
        (item for item in ctx.project.labels if item.id and normalize(item.name) == wanted), None
    )
    if label is None:
        # Background is a label already, and none to work on.
        background = any(
            not item.id and normalize(item.name) == wanted for item in ctx.project.labels
        )
        return AssistantReply(
            assistant="coordinator",
            message=(
                f'"{args.target}" is not a label of this project. Add it under New label in '
                f"the workspace. {nothing}"
                if wanted and not background
                else f"Choose or add the label under New label in the workspace. {nothing}"
            ),
            data=data,
        )
    status = ctx.service.label_agent.status(ctx.project.id, label.id, ctx.user.id)
    going = status.agent
    detail: dict[str, JsonValue] = {
        "label_id": label.id,
        "name": label.name,
        "route": status.route,
        "step": status.step,
        "sentence": status.sentence,
    }
    start = f'New label for "{label.name}". {status.route_sentence}'
    if going is not None and going.on:
        # A started label that goes on by itself: what it does or waits for now.
        detail["continues"] = True
        message = (
            f"{start} {going.sentence} It goes on by itself, under {going.by}’s confirmation. "
            "Follow it under Agents in the workspace, where its switch turns that off."
        )
    elif going is not None and going.state == "paused":
        message = f"{start} {going.sentence}"
    elif going is None and status.settings.continues:
        message = (
            f"{start} {status.sentence} Confirm Start in the workspace. After that New label "
            "goes on by itself."
        )
    else:
        message = f"{start} {status.sentence} Preview and confirm the step in the workspace."
    data["label"] = detail
    return AssistantReply(assistant="coordinator", message=f"{message} {nothing}", data=data)


def open_agent(ctx: ToolContext, args: AgentArgs) -> AssistantReply:
    if args.task != "prepare" and not args.target and args.targets:
        # The other plans take one label. A name given as a list is still that name.
        args = args.model_copy(update={"target": args.targets[0]})
    if args.task == "label":
        return open_label(ctx, args)
    # A ranking strategy compares models across cases. A second read uses a submission.
    if args.task == "compare" and args.strategy:
        args = args.model_copy(update={"task": "rank"})
    action = {"prepare": "annotate", "correct": "edit", "release": "read"}.get(args.task, "manage")
    ctx.service.auth.require(ctx.user, ctx.project.id, action)
    if args.task == "prepare":
        model = model_named(ctx, args.model_name) if args.model_name else None
        return generate_masks(
            ctx,
            [*args.targets, *([args.target] if args.target else [])],
            args.limit,
            model=model,
            missing=None if model else args.model_name,
        )
    return AssistantReply(
        assistant="coordinator",
        message="Review the options in the workspace. No changes have been applied.",
        data={"agent": _plan(args)},
    )


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def model_named(ctx: ToolContext, name: str) -> ModelRecord | None:
    """The project's model of this name, in its latest version, however the name is cased."""
    models = [m for m in ctx.service.store.list(ModelRecord, ctx.project.id) if not m.archived]
    return next((m for m in reversed(models) if _words(m.name) == _words(name)), None)


def _said(message: str, model: ModelRecord) -> bool:
    """Whether the user's words name the model: in full, or by the first word of its name."""
    first = _words(model.name).split()[:1]
    return mentions_model(message, model) or (
        bool(first) and len(first[0]) > 3 and first[0] in _words(message).split()
    )


def generate_masks(
    ctx: ToolContext,
    targets: list[str],
    limit: int | None,
    *,
    model: ModelRecord | None = None,
    missing: str | None = None,
    note: str = "",
) -> AssistantReply:
    """Open Generate masks with the labels, the cases and the model that were asked for.

    It reads. The labels are named where the masks are made: a name that is new to the
    project becomes a label when the person confirms the run, which the dialog says
    before anything starts. The dialog chooses the cases and offers the models. `missing`
    is a model name that no model of the project has.
    """
    project = ctx.project
    known = {normalize(label.name): label.name for label in project.labels if label.id}
    names = [
        known.get(normalize(name), name[:1].upper() + name[1:]) for name in label_names(targets)
    ]
    plan: dict[str, JsonValue] = {"task": "prepare"}
    if limit:
        plan["limit"] = limit
    if names:
        plan["targets"] = list[JsonValue](names)
    hosted = model is not None and remote_model(model)
    if model and not (mentions_model if hosted else _said)(ctx.message, model):
        # Only the user's own words choose the model, and a hosted one only by its name.
        model, hosted = None, False
    if model:
        plan["model_ids"] = [model.id]
    what = ", ".join(
        part
        for part in (
            "for " + _listed(names) if names else "",
            "on " + counted(limit, "case") if limit else "",
            "with " + model.name if model else "",
        )
        if part
    )
    new = [name for name in names if normalize(name) not in known]
    message = f"Generate masks opens in the workspace{' ' + what if what else ''}."
    if missing and f" {_words(missing)} " in f" {_words(ctx.message)} ":
        # A name the user did not say was the planner's, and is not worth a sentence.
        message += f' No model here is named "{missing}", so choose the model there.'
    elif not model:
        # Chat chooses no model by itself, and names none that the user did not.
        message += " Choose the model there."
    if new:
        message += (
            f' "{new[0]}" is new to this project and becomes a label when you confirm.'
            if len(new) == 1
            else f" {_listed(new)} are new to this project and become labels when you confirm."
        )
    # Images leave the workspace only after the approval that the plan requires.
    ending = (
        f"{model.name} runs outside this workspace. Review the plan and approve sending "
        "images to it before anything starts. No images have been sent."
        if model and hosted
        else "Nothing has started."
    )
    return AssistantReply(
        assistant="coordinator",
        message=" ".join(filter(None, [message, note, ending])),
        data={"agent": plan},
    )


class ProjectArgs(Contract):
    name: str = Field(min_length=1, max_length=120)
    instructions: str = Field(default="", max_length=8000)


class FormArgs(Contract):
    form: Literal[
        "project",
        "dataset",
        "dataset-template",
        "dicom",
        "model",
        "credential",
        "team",
        "video-import",
    ]


# The forms offered to an account that server policy does not let create projects. Only
# the advertised choices change: a call that names the project form anyway still reaches
# the form's own check, which answers with who can create projects.
class MemberFormArgs(FormArgs):
    model_config = ConfigDict(
        json_schema_extra=lambda schema: schema["properties"]["form"]["enum"].remove("project")
    )


class ClarifyArgs(Contract):
    question: str = Field(min_length=1, max_length=1000)


# What chat cannot do for an account that server policy does not let create projects.
class MemberUnavailableArgs(Contract):
    action: Literal[
        "create_project",
        "delete_project",
        "delete_files",
        "delete_model",
        "undo",
        "mask_edit",
        "other",
    ]


# For every other account, creating a project is something chat does.
class UnavailableArgs(MemberUnavailableArgs):
    action: Literal["delete_project", "delete_files", "delete_model", "undo", "mask_edit", "other"]


# Where the workspace keeps what chat has no tool for. Destructive actions stay in forms.
UNAVAILABLE = {
    "delete_project": "Chat cannot delete a project. A project manager can choose **Delete** "
    "beside the project name and type that name to confirm.",
    "delete_files": "Chat cannot delete imported files. A project manager can select them in "
    "**Datasets** and choose **Delete selected files**.",
    "delete_model": "Chat cannot delete a model. A project manager can choose **Delete** in "
    "**Models**: under **Training** for a training setup and its versions, or under "
    "**Annotation** for a model connection. Base models cannot be deleted.",
    "undo": "Chat cannot undo a workspace change. **Undo** reverses edits in an open viewer. "
    "A running job can be cancelled in **Activity**, and a saved review decision can be "
    "changed in **Reviews**.",
    "mask_edit": "Chat cannot apply that contour edit. Use the viewer’s editing controls "
    "and inspect the result before submitting. No new segmentation was started.",
    "other": "Chat has no action for that. It can set up projects, import data, annotate, "
    "review, train and compare models. Other changes are made on the workspace pages.",
}


class GuideArgs(Contract):
    topic: Literal["start", "annotate", "review"]


# The answers to the workspace's own starter questions. They name the pages and buttons
# that exist; a small model asked the same question invents some.
GUIDES = {
    "start": "To get started:\n\n"
    "1. **Create a project.** Choose **New** under the project menu, or send “Create a "
    "project”. A name is enough: labels can be added later.\n"
    "2. **Import data.** In **Datasets**, choose **Import files** for your own NIfTI, PNG, "
    "JPEG or TIFF images, or **Sample datasets** for public practice data.\n"
    "3. **Annotate.** Open a sample from **Datasets** in a viewer. In the viewer's "
    "assistant, ask for what you need, for example “Annotate spleen over the full volume”, "
    "correct the mask, then choose **Submit for review**.\n"
    "4. **Review.** In **Reviews**, mark each submitted mask **Good** or **Needs changes**.\n"
    "5. **Train a model.** Accepted masks train a project model under **Models**. "
    "**Overview → New label** takes one label through these steps to a local model.",
    "start_as_member": "To get started:\n\n"
    "1. **Get a project.** On this server an administrator creates projects and gives "
    "your account a role in one. It then appears in the project menu.\n"
    "2. **Annotate.** Open **My Work**, or a sample from **Datasets**, in a viewer. In "
    "the viewer's assistant, ask for what you need, for example “Annotate spleen over the "
    "full volume”, correct the mask, then choose **Submit for review**.\n"
    "3. **Review.** With the reviewer role, mark submitted masks **Good** or **Needs "
    "changes** in **Reviews**.",
    "annotate": "To annotate a sample:\n\n"
    "1. Open **My Work** and choose **Open next**, or open any sample from **Datasets** "
    "in a viewer.\n"
    "2. In the viewer's assistant, choose a label and ask for what you need, for example "
    "“Annotate this slice” or “Annotate spleen over the full volume”, or draw with the "
    "viewer's own tools.\n"
    "3. Correct the mask, then choose **Submit for review**.\n\n"
    "A case that comes back shows **Needs changes** and the reviewer's comment in "
    "**My Work**.",
    "review": "To review an annotation:\n\n"
    "1. Open **Reviews**. It lists the submitted masks that wait for a decision.\n"
    "2. Choose **Check mask** for sizes and flags, or open the sample in a viewer from its "
    "row to inspect it.\n"
    "3. Select the rows and choose **Review decision → Good** or **Needs changes**, with "
    "a comment that says what to correct. A viewer opened from **Reviews** offers the "
    "same decision in its panel.\n\n"
    "A decision needs the reviewer or manager role in the project.",
}
# The starter questions, as the workspace sends them.
GUIDE_COMMANDS = {
    "how do i get started": "start",
    "how do i annotate a sample": "annotate",
    "how do i review an annotation": "review",
}


class InspectArgs(Contract):
    collection: Literal[
        "projects",
        "models",
        "assets",
        "learners",
        "jobs",
        "review_queue",
        "evaluations",
        "evaluation_sets",
        "evaluation_set_versions",
        "dataset_templates",
        "model_splits",
        "training_sources",
        "training_recipes",
        "progress",
    ]
    offset: int = Field(default=0, ge=0)
    model_location: Literal["local", "remote"] | None = Field(
        default=None, description="For models, restrict to local processing or remote endpoints."
    )
    model_target: str | None = Field(
        default=None,
        min_length=1,
        max_length=80,
        description="For models, one segmentation target.",
    )
    template_id: str | None = Field(
        default=None,
        description="For dataset_templates, inspect one template and all its labels.",
    )
    recipe_id: str | None = Field(
        default=None,
        description="For training_recipes, select vista3d, nnunet-v2, monai-unet, "
        "totalsegmentator-ct or totalsegmentator-mr to inspect actual training defaults.",
    )


class ViewerArgs(Contract):
    viewer: Literal["slicer", "qupath", "ohif"]


class SelectModelArgs(Contract):
    model_id: str


class ViewerEditArgs(Contract):
    operation: Literal["undo", "redo", "save_draft", "submit"]


class ReviewArgs(Contract):
    verdict: Literal["accepted", "changes_requested"]
    comment: str = Field(default="", max_length=4000)


class CancelArgs(Contract):
    job_id: str


# One lookup's share of a small coordinator context, in characters.
RESULT_LIMIT = 8000
LISTED = 20
# Lookups whose reply is the whole answer, not context for an explanation.
COMPLETE = {"training_recipes", "progress"}


def tool_output(result: AssistantReply, limit: int = RESULT_LIMIT + 2000) -> str:
    """Bound what one tool result adds to the coordinator's context, and say what was cut."""
    limit = min(limit, RESULT_LIMIT + 2000)
    content = result.model_dump_json()
    if len(content) <= limit:
        return content
    data: dict[str, JsonValue] = {}
    cut = []
    for key, value in result.data.items():
        if len(json.dumps(value)) <= 400:
            data[key] = value
        elif isinstance(value, list):
            kept: list[JsonValue] = []
            size = 0
            for item in value:
                size += len(json.dumps(item))
                if size > limit // 2:
                    break
                kept.append(item)
            data[key] = kept
            if len(kept) < len(value):
                cut.append(f"{len(value) - len(kept)} more {key}")
        else:
            cut.append(key)
    data["truncated"] = f"Not shown: {', '.join(cut)}. Never guess what was left out."
    return result.model_copy(
        update={"message": result.message[: limit // 4], "data": data}
    ).model_dump_json()


def model_summary(model: ModelRecord) -> dict[str, JsonValue]:
    interaction = capabilities(model)
    return {
        "interaction": interaction.model_dump(mode="json") if interaction else None,
        "id": model.id,
        "name": model.name,
        "provider": model.provider,
        "execution": "remote" if remote_model(model) else "local",
        "label_ids": list[JsonValue](model.label_ids),
        "read_only": model.read_only,
        "spatial_prompts_required": interaction is not None,
        "annotation_scope": "medical volume or slice"
        if interaction and interaction.volume_only
        else "2D image or selected slice"
        if interaction
        else None,
        "inherit_targets": model.inherit_targets,
        "preset": model.preset,
        "trained": bool(model.state_key),
        "parent_id": model.parent_id,
        "learner_id": model.learner_id,
        "snapshot_id": model.snapshot_id,
    }


def unavailable(ctx: ToolContext, action: str) -> AssistantReply:
    if action != "create_project":
        return AssistantReply(assistant="coordinator", message=UNAVAILABLE[action])
    try:
        ctx.service.auth.require_project_creation(ctx.user)
    except DomainError as error:
        if error.code != "project_creation_restricted":
            raise
        # The sentence every refused route gives, as the answer to the request.
        return AssistantReply(assistant="coordinator", message=str(error))
    # The account can create projects after all, so it gets what it asked for.
    return form(ctx, FormArgs(form="project"))


def register(registry: ToolRegistry) -> None:
    ctx = registry.context
    # Where only administrators create projects, other accounts are told so instead of
    # being offered a tool or a form the server would refuse.
    creates = ctx.creates_projects
    if not ctx.context.viewer_actions and not ctx.context.video:
        registry.add(
            "plan_agent",
            "Open a reviewable plan in the web workspace for DICOM discovery (acquire), "
            "case ranking (rank), mask generation (prepare, with targets = the label names "
            "the user said, limit = the case count and model_name when a model is named; "
            "the plan chooses the cases and a named label need not exist in the project), "
            "second read (compare), "
            "edits on nearby slices (correct), learning readiness (learn), a "
            "reviewed dataset release (release) or New label, which takes one label from "
            "first annotations to a local model (label, with target = the label's name). "
            "Never include identifiers or credentials.",
            AgentArgs,
            lambda a: open_agent(ctx, a),
        )
    registry.add(
        "clarify_request",
        "Ask for essential missing information before an action. No operation is performed. "
        "Ask only for information the user must supply. Discover internal IDs and catalog "
        "entries through inspect_workspace; never ask the user to supply a template or model ID. "
        "Never ask which cases a batch or a plan takes, or whether to add a label that the "
        "user named: the plan or the job chooses the cases and adds a named label.",
        ClarifyArgs,
        lambda a: AssistantReply(
            assistant="coordinator",
            message="Before I can proceed: " + a.question,
        ),
        workspace=True,
    )
    registry.add(
        "explain_unavailable",
        "Tell the user that chat has no tool for the request and where to do it instead: "
        "deleting a project, imported files or a model, or undoing a workspace change. "
        "Use other for any other unsupported request. No operation is performed. "
        "Never answer such a request with a lookup or another action."
        + (
            ""
            if creates
            else " This account cannot create projects: answer a request to create one "
            "with action=create_project."
        ),
        UnavailableArgs if creates else MemberUnavailableArgs,
        lambda a: unavailable(ctx, a.action),
        workspace=True,
    )
    registry.add(
        "show_guide",
        "Answer one of the workspace's starter questions with its fixed steps.",
        GuideArgs,
        lambda a: AssistantReply(
            assistant="coordinator",
            message=GUIDES["start_as_member" if a.topic == "start" and not creates else a.topic],
        ),
        workspace=True,
        # Reached only by the exact starter questions, never chosen by the model.
        offered=False,
    )
    registry.add(
        "open_form",
        (
            "Open an editable setup form: "
            + ("project, " if creates else "")
            + "local file upload (dataset), "
            "sample/template chooser (dataset-template), annotation "
            "model connection, DICOMweb connection/search (dicom), API credential or team. "
            "Never ask for API "
            "key values in chat. Use when configuration details are missing. For a named "
            "sample dataset import, use inspect_workspace(dataset_templates) and "
            "import_dataset_template instead."
        ),
        FormArgs if creates else MemberFormArgs,
        lambda a: form(ctx, a),
        workspace=True,
    )
    registry.add(
        "create_project",
        (
            "Create a named annotation project. Requires the user's chosen project name. "
            "A project starts without labels and this tool takes none: labels are named "
            "later, when masks are generated or New label is started."
        ),
        ProjectArgs,
        lambda a: create_project(ctx, a),
        workspace=True,
        offered=creates,
    )
    registry.add(
        "inspect_workspace",
        (
            "List accessible projects or current-project models, assets, "
            "trainable learners, jobs, held-out evaluations, pending review queue, "
            "progress (annotation progress: samples not submitted, pending review, needing "
            "changes and accepted) or "
            "dataset_templates (available sample/public datasets, IDs, masks, source sections, "
            "modalities and download sizes). Inspect dataset_templates before importing one. "
            "training_recipes returns actual default hyperparameters; use recipe_id to select "
            "a recipe. learners includes saved configuration for each project training setup. "
            "IDs from results "
            "can be used in later tools. Results are summaries, up to 50 items; when "
            "truncated is present, call again with its offset instead of guessing the rest."
        ),
        InspectArgs,
        lambda a: inspect(ctx, a),
        workspace=True,
    )
    registry.add(
        "select_annotation_model",
        (
            "Change this conversation/viewer's annotation model selection "
            "using an existing model ID. Does not change project defaults "
            "or the coordinator."
        ),
        SelectModelArgs,
        lambda a: select_model(ctx, a),
    )
    registry.add(
        "open_viewer",
        (
            "Ask the client to prepare/install/reuse and open Slicer, QuPath "
            "or OHIF for the current sample. Actual launch uses the authenticated "
            "viewer API."
        ),
        ViewerArgs,
        lambda a: open_viewer(ctx, a),
    )
    registry.add(
        "viewer_edit",
        (
            "Undo, redo, save a local draft, or submit the current annotation, "
            "only when explicitly requested and supported by the current "
            "viewer."
        ),
        ViewerEditArgs,
        lambda a: viewer_edit(ctx, a),
        requires_asset=ctx.context.video is None,
        action="edit",
    )
    registry.add(
        "review_annotation",
        (
            "Record Good/accepted (including any corrections) or Bad/needs "
            "changes in the current viewer. Reviewer permission is required. "
            "No decision leaves the sample pending."
        ),
        ReviewArgs,
        lambda a: review(ctx, a),
        requires_asset=True,
        action="review",
    )
    registry.add(
        "cancel_job",
        "Cancel a named running or queued job in the current project.",
        CancelArgs,
        lambda a: cancel(ctx, a),
        action="annotate",
    )


def form(ctx: ToolContext, args: FormArgs) -> AssistantReply:
    if args.form != "project":
        ctx.service.auth.require(ctx.user, ctx.project.id, "manage")
    else:
        ctx.service.auth.require_project_creation(ctx.user)
    return AssistantReply(
        assistant="coordinator",
        message={
            "project": "Let's define your project.",
            "dataset": "Choose images and optional labels for shared data, or evaluation only.",
            "dataset-template": "Choose a sample dataset and what to import.",
            "dicom": "Connect to a DICOM server, then choose the series to import.",
            "model": "Connect an annotation model or create a trainable project model.",
            "credential": (
                "Enter your API key in the credential form; keys do not belong in chat history."
            ),
            "team": "Manage users and project roles in Team.",
            "video-import": "Choose a video clip and its patient or procedure ID.",
        }[args.form],
        data={"form": args.form},
    )


def create_project(ctx: ToolContext, args: ProjectArgs) -> AssistantReply:
    # A generated name must never silently create an unrelated project.
    name = " ".join(args.name.split())
    message = " ".join(ctx.message.split())
    if not name or not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", message, re.IGNORECASE):
        return form(ctx, FormArgs(form="project"))
    ctx.service.auth.require_project_creation(ctx.user)
    # A project starts without labels. They are named where masks are made.
    project = ctx.service.datasets.create(
        ProjectCreate(name=args.name, instructions=args.instructions)
    )
    ctx.service.auth.add_member(project.id, ctx.user.id, [Role.MANAGER])
    ctx.service.presets.ensure(project.id)
    return AssistantReply(
        assistant="dataset",
        message=(
            f"Created project {project.name}. Import data next. You name labels later, when "
            "you generate masks or start New label."
        ),
        data={
            "project": ctx.service.store.get(Project, project.id).model_dump(mode="json"),
            "select_project": project.id,
        },
    )


def evaluation_summary(
    evaluation: Evaluation, reading: EvaluationReading, models: dict[str, str]
) -> dict[str, JsonValue]:
    """Use the same independent figures as the workspace, without case-level data."""

    def score(value: float | None) -> str:
        return "not scored" if value is None else f"{value:.3f}"

    e = evaluation
    return {
        "id": e.id,
        "name": f"{models.get(e.candidate_id, 'Candidate')} "
        f"{score(reading.candidate_mean)} vs {models.get(e.baseline_id, 'baseline')} "
        f"{score(reading.baseline_mean)} mean Dice"
        + (f" under {e.prompt_protocol} prompts" if e.prompt_protocol else ""),
        "prompt_protocol": e.prompt_protocol,
        "candidate_id": e.candidate_id,
        "baseline_id": e.baseline_id,
        "candidate": {
            "mean_dice": reading.candidate_mean,
            "per_class": {str(k): v.dice for k, v in reading.candidate.items()},
        },
        "baseline": {
            "mean_dice": reading.baseline_mean,
            "per_class": {str(k): v.dice for k, v in reading.baseline.items()},
        },
        "eligible_labels": [k for k in e.eligible_labels if k not in reading.promotion_blockers],
        "evaluation_version_id": e.evaluation_version_id,
        "snapshot_id": e.snapshot_id,
        "cases": reading.cases,
        "created_at": e.created_at.isoformat(),
    }


def matches_model(model: ModelRecord, args: InspectArgs) -> bool:
    if args.model_location and remote_model(model) != (args.model_location == "remote"):
        return False
    if not args.model_target:
        return True
    if inherited(model):
        return supports(model.provider, args.model_target)
    # available() gives fixed-label models their named targets. Promptable
    # models without a fixed vocabulary can take a new label.
    return model.supported_targets is None or args.model_target.casefold() in {
        name.casefold() for name in model.supported_targets
    }


def inspect(ctx: ToolContext, args: InspectArgs) -> AssistantReply:
    store = ctx.service.store
    items: list[JsonValue]
    if (args.model_location or args.model_target) and args.collection != "models":
        raise DomainError("Model filters apply only to models.")
    if args.collection == "training_recipes":
        recipes = [
            recipe
            for recipe in ctx.service.learning.recipes.list()
            if not args.recipe_id or recipe.id == args.recipe_id
        ]
        if not recipes:
            raise DomainError(
                "Unknown training recipe. Inspect training_recipes for available IDs."
            )
        items = [
            recipe.model_dump(mode="json", exclude={"supported_targets", "target_class_ids"})
            for recipe in recipes
        ]
        sections = []
        for recipe in recipes[args.offset : args.offset + 50]:
            rows = [
                f"**{recipe.name} — training defaults**",
                "",
                "| Parameter | Default |",
                "| --- | --- |",
            ]
            for key, value in recipe.default_config.items():
                display = (
                    "Set from selected targets"
                    if key == "label_mapping" and not value
                    else str(value)
                    if value is not None
                    else "Automatic"
                )
                rows.append(f"| {key.replace('_', ' ').capitalize()} | {display} |")
            if not recipe.default_config:
                rows = [f"**{recipe.name}**", "No default hyperparameters are available."]
            if recipe.id == "nnunet-v2":
                rows.extend(["", "Choose CT or MRI when creating the model."])
            sections.append("\n".join(rows))
        return AssistantReply(
            assistant="coordinator",
            message="\n\n".join(sections),
            data={args.collection: items[args.offset : args.offset + 50], "total": len(items)},
        )
    if args.collection == "projects":
        items = [
            {"id": p.id, "name": p.name}
            for p in store.list(Project)
            if ctx.service.auth.roles(ctx.user, p.id)
        ]
    else:
        project_id = ctx.project.id
        if args.collection == "dataset_templates":
            items = []
            for template in ctx.service.dataset_templates.catalog():
                if args.template_id and template.id != args.template_id:
                    continue
                summary = template.model_dump(
                    mode="json",
                    exclude={"description", "source_url", "license", "cached"}
                    # The catalog names what can be imported; one template has its references.
                    | (set() if args.template_id else {"labels_url", "license_url", "citation"}),
                )
                if not args.template_id and len(template.targets) > 31:
                    summary.pop("targets")
                    summary["target_count"] = len(template.targets)
                    summary["label_details"] = "Inspect this template_id for its full label list."
                items.append(summary)
        elif args.collection == "models":
            items = [
                model_summary(m)
                for m in ctx.service.models.available(project_id, ctx.context.asset_id)
                if matches_model(m, args)
            ]
        elif args.collection == "assets":
            items = [
                {
                    "id": a.id,
                    "name": a.name,
                    "kind": a.kind,
                    "shape": list[JsonValue](a.spatial_shape),
                    "revision": a.revision,
                    "split": a.split,
                }
                for a in store.list(Asset, project_id)
            ]
        elif args.collection == "training_sources":
            with store.transaction() as session:
                items = [
                    {"id": s.id, "name": s.name, "sample_count": len(s.asset_ids)}
                    for s in training_sources(session, project_id)
                ]
        elif args.collection == "model_splits":
            learners = {x.id: x.name for x in store.list(Learner, project_id)}
            items = [
                {
                    "id": s.id,
                    "name": learners.get(s.learner_id, "Model split"),
                    "learner_id": s.learner_id,
                    "validation_mode": s.validation_mode,
                    "validation_percentage": s.validation_percentage,
                    "label_ids": list[JsonValue](s.label_ids),
                    "version": s.version,
                    "training_groups": len(s.training_groups),
                    "validation_groups": len(s.validation_groups),
                }
                for s in store.list(ModelSplit, project_id)
            ]
        elif args.collection == "learners":
            items = [
                {
                    "id": x.id,
                    "name": x.name,
                    "recipe": x.recipe,
                    "label_ids": list[JsonValue](x.label_ids),
                    "inherit_targets": x.inherit_targets,
                    "config": x.config,
                }
                for x in store.list(Learner, project_id)
                if not x.archived
            ]
        elif args.collection == "jobs":
            items = [
                {
                    "id": j.id,
                    "name": f"{j.kind}: {j.status.value}",
                    "kind": j.kind,
                    "status": j.status,
                    # Results can list every processed sample; keep identifiers and counts.
                    "result": {
                        key: len(value) if isinstance(value, (list, dict)) else value
                        for key, value in j.result.items()
                        if not isinstance(value, str) or len(value) <= 200
                    },
                }
                for j in store.list(Job, project_id)
            ]
        elif args.collection == "evaluation_sets":
            items = [
                {
                    "id": r.id,
                    "name": r.name,
                    "percentage": r.percentage,
                    "auto_update": r.auto_update,
                    "archived": r.archived,
                    "version": r.version,
                    "latest_version_id": r.latest_version_id,
                    "member_groups": len(r.member_groups),
                    "cohort_groups": len(r.cohort_groups),
                }
                for r in store.list(EvaluationSet, project_id)
            ]
        elif args.collection == "evaluation_set_versions":
            names = {r.id: r.name for r in store.list(EvaluationSet, project_id)}
            items = [
                {
                    "id": v.id,
                    "name": f"{names.get(v.evaluation_set_id, 'Evaluation set')} "
                    f"version {v.number}",
                    "evaluation_set_id": v.evaluation_set_id,
                    "number": v.number,
                    "labels": [label.name for label in v.labels],
                    "samples": len(v.samples),
                }
                for v in store.list(EvaluationSetVersion, project_id)
            ]
        elif args.collection == "evaluations":
            with store.transaction() as session:
                models = {m.id: m.name for m in session.list(ModelRecord, project_id)}
                evaluations = session.list(Evaluation, project_id)
                scores = readings(session, project_id, evaluations)
            items = [
                evaluation_summary(e, score, models)
                for e, score in zip(evaluations, scores, strict=True)
            ]
        elif args.collection == "progress":
            return progress(ctx)
        else:
            decisions = {d.annotation_id: d for d in store.list(ReviewDecision, project_id)}
            from monailabel.server.review_units.queue import saved_reviews

            with store.transaction() as session:
                reviews = saved_reviews(session, project_id)
            items = [
                {
                    "asset_id": a.asset_id,
                    "annotation_id": a.annotation_id,
                    "name": a.name,
                    "unit_id": a.unit_id,
                }
                for a in reviews
                if a.annotation_id
                and (
                    a.annotation_id not in decisions
                    or decisions[a.annotation_id].verdict == "pending"
                )
            ]
    # Bound what one lookup feeds back to the coordinator, and say what was left out.
    shown: list[JsonValue] = []
    size = 0
    for item in items[args.offset : args.offset + 50]:
        size += len(json.dumps(item))
        if shown and size > RESULT_LIMIT:
            break
        shown.append(item)
    data: dict[str, JsonValue] = {args.collection: shown, "total": len(items)}
    rest = len(items) - args.offset - len(shown)
    if rest > 0:
        data["truncated"] = (
            f"{rest} more not shown. Call again with offset={args.offset + len(shown)}; "
            "never guess the rest."
        )
    # A collection is named in the plural; "review queue" has one form.
    kind = args.collection.replace("_", " ")
    if args.model_location:
        kind = f"{args.model_location} models"
    found = counted(len(items), kind.removesuffix("s"), kind)
    listed = []
    for item in shown[:LISTED]:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        name = str(item["name"])
        if args.collection == "models":
            if item["execution"] == "remote":
                name += " (sends images to a remote endpoint)"
            elif item["spatial_prompts_required"]:
                name += " (requires a spatial prompt)"
        listed.append(name)
    more = len(items) - args.offset - len(listed)
    return AssistantReply(
        assistant="coordinator",
        message=f"{found} available."
        if not listed
        else "\n".join(
            [
                f"{found} available:",
                "",
                *[f"- {name}" for name in listed],
                *([f"- and {more} more"] if more > 0 else []),
            ]
        ),
        data=data,
    )


def progress(ctx: ToolContext) -> AssistantReply:
    """Count samples by review status, as the project overview does."""
    project = ctx.project
    with ctx.service.store.transaction() as session:
        verdicts = {d.annotation_id: d.verdict for d in session.list(ReviewDecision, project.id)}
        units: dict[str, list[ReviewUnit]] = {}
        for unit in session.list(ReviewUnit, project.id):
            units.setdefault(unit.asset_id, []).append(unit)
        sources: list[Asset | VideoAsset] = [
            *session.list(Asset, project.id),
            *session.list(VideoAsset, project.id),
        ]

    def status(annotation_id: str | None) -> str:
        return verdicts.get(annotation_id, "pending") if annotation_id else "not_submitted"

    counts = dict.fromkeys(["accepted", "pending", "changes_requested", "not_submitted"], 0)
    for source in sources:
        found = [status(unit.annotation_id) for unit in units.get(source.id, [])] or [
            status(source.annotation_id)
        ]
        # A sample with several review regions is as far along as its least reviewed one.
        counts[
            next(
                name
                for name in ("changes_requested", "pending", "not_submitted", "accepted")
                if name in found
            )
        ] += 1
    total = len(sources)
    summary: dict[str, JsonValue] = {
        "samples": total,
        "not_submitted": counts["not_submitted"],
        "pending_review": counts["pending"],
        "needs_changes": counts["changes_requested"],
        "accepted": counts["accepted"],
    }
    return AssistantReply(
        assistant="coordinator",
        message=f"Annotation progress for {project.name}: no samples yet."
        if not total
        else "\n".join(
            [
                f"Annotation progress for {project.name}: {counts['accepted']} of "
                f"{counted(total, 'sample')} accepted.",
                "",
                f"- Not submitted: {counts['not_submitted']}",
                f"- Pending review: {counts['pending']}",
                f"- Needs changes: {counts['changes_requested']}",
                f"- Accepted: {counts['accepted']}",
            ]
        ),
        data={"progress": summary},
    )


def select_model(ctx: ToolContext, args: SelectModelArgs) -> AssistantReply:
    model = ctx.service.models.get(ctx.project.id, args.model_id)
    if ctx.context.asset_id and not ctx.service.models.compatible(model, ctx.asset):
        raise DomainError(f"{model.name} requires a volume. Choose a model for 2D images.")
    return AssistantReply(
        assistant="model",
        message=f"Selected {model.name} for annotation in this conversation.",
        data={"model_id": model.id},
    )


def open_viewer(ctx: ToolContext, args: ViewerArgs) -> AssistantReply:
    if ctx.context.asset_id:
        asset = ctx.asset
        if (args.viewer in {"slicer", "ohif"}) != (asset.kind == "volume3d"):
            raise DomainError("Use Slicer or OHIF for volumes and QuPath for 2D images.")
    return AssistantReply(
        assistant="viewer",
        message="The client will prepare the viewer and connect it to this project.",
        data={
            "client_action": "use_viewer",
            "viewer": args.viewer,
            "project_id": ctx.project_id,
            "asset_id": ctx.context.asset_id,
        },
    )


FORM_COMMANDS = {
    "new project": "project",
    "create project": "project",
    "create a project": "project",
    "import files": "dataset",
    "import a dataset": "dataset",
    "add a model": "model",
    "configure a model": "model",
    "manage team": "team",
    "add an api key": "credential",
}


# An exact request to delete a project, its files or a model, or to undo a workspace change.
# Chat has no tool for these; a small model otherwise answers them with an unrelated lookup.
_ASKING = (
    r"(?:(?:please|kindly) |(?:can|could|may|should|would|will) (?:i|we|you) (?:please )?"
    r"|how (?:do|can|could|should|would) (?:i|we|you) |how to "
    r"|i (?:want|need|would like) to |i'd like to |let's )?"
)
_REMOVE = r"(?:delete|remove|erase|destroy|drop|wipe|trash|get rid of) "
_WHICH = (
    r"(?:(?:this|the|that|my|our|a|an|current|whole|entire|selected|these|those|all|every"
    r"|all of|all the|all my|all of the|all these) )?"
)
# A name beside the noun, such as “the Radiology project”. Words that belong to requests
# chat does support, or that relate two things, leave the request to the coordinator.
_NAME = (
    r"(?:(?!(?:from|in|on|of|for|to|with|and|or|by|at|as|default|evaluation|set|annotations?"
    r"|masks?|labels?|segments?|segmentation|box(?:es)?|regions?|points?|hints?|prompts?"
    r"|tracks?|drafts?|predictions?|proposals?|results?|versions?|checkpoints?|weights"
    r"|training|jobs?|runs?|access|members?|users?)\b)[^\s?]+ ?){0,3}"
)
_LAST = r"(?: (?:that|this|it|my last (?:change|action)|the last (?:change|action|step)))?"
_HERE = r"(?: (?:from|in) (?:this|the|my|our) (?:current )?(?:project|workspace))?"
UNAVAILABLE_COMMANDS = (
    ("delete_model", rf"{_REMOVE}{_WHICH}{_NAME}\bmodels?{_HERE}", False),
    ("delete_project", rf"{_REMOVE}{_WHICH}{_NAME}\bprojects?", False),
    ("delete_model", rf"{_REMOVE}{_WHICH}models? {_NAME}", False),
    ("delete_project", rf"{_REMOVE}{_WHICH}projects? {_NAME}", False),
    # In a viewer, removing an image's contents or undoing is an edit of the open source.
    (
        "delete_files",
        rf"{_REMOVE}{_WHICH}(?:imported |uploaded )?"
        rf"(?:datasets?|data|files?|images?|samples?|cases?|scans?|volumes?|videos?|clips?){_HERE}",
        True,
    ),
    ("undo", rf"(?:undo|revert|roll ?back){_LAST}", True),
    # A request to adjust an existing contour must not trigger fresh inference.
    (
        "mask_edit",
        rf"fill (?:all )?(?:the )?holes?(?: in {_WHICH}(?:mask|contour|segmentation))?",
        False,
    ),
    (
        "mask_edit",
        rf"copy {_WHICH}(?:mask|contour|segmentation) (?:to|onto) (?:the )?(?:next|previous) slice",
        False,
    ),
)


# An exact request for a new project, with or without its name.
_CREATE_PROJECT = (
    r"(?:new project|(?:create|make|set up|start|add) "
    r"(?:(?:a|another|one|my|our|me a|us a) )?(?:new |another |first )?project)"
    r"(?: (?:called|named|titled|for|with|about) .+)?"
)


def unavailable_command(message: str, *, viewer: bool, creates: bool = True) -> str | None:
    """The unsupported action an exact command names, or None to let the coordinator decide.

    creates is whether the account may create projects. One that may not is told who can,
    whatever the request names, instead of being offered a form the server would refuse.
    """
    command = " ".join(message.casefold().split()).rstrip(".!?").strip()
    if not creates and re.fullmatch(_ASKING + _CREATE_PROJECT, command):
        return "create_project"
    for action, pattern, workspace_only in UNAVAILABLE_COMMANDS:
        if not (viewer and workspace_only) and re.fullmatch(_ASKING + pattern, command):
            return action
    return None


# A verb with only a pronoun names nothing to act on unless an earlier turn does.
_VAGUE = (
    r"(?:please )?(?:(?:just )?(?:fix|do|change|update|handle|repair|sort out) "
    r"(?:it|that|this)(?: (?:now|again|please|for me))?|go ahead|proceed|do so|carry on)"
)
VAGUE_QUESTION = (
    "What should I do, and to what? For example “Show the models” or, with an image "
    "open in a viewer, “Annotate this slice”."
)


# An import that states a percentage names what to import. A small model sometimes answers
# it with the upload form, where a person chooses files and nothing is imported.
SPLIT_GUIDANCE = (
    "The user stated a percentage of a named sample dataset, so no form is needed. Find the "
    "dataset's template_id in dataset_templates and call import_dataset_split with the "
    "evaluation percentage. Call load_skill(monailabel-dataset-import) first when that tool "
    "is not available. Do not open a form."
)


def form_for_split(message: str, call: ToolCall) -> bool:
    """Whether a call opens an import form for a request that states a percentage split."""
    return (
        call.name == "open_form"
        and call.arguments.get("form") in {"dataset", "dataset-template"}
        and bool(re.search(r"\bimport\b", message, re.IGNORECASE))
        and bool(re.search(r"\d\s*(?:%|percent\b)", message, re.IGNORECASE))
    )


def direct_command(
    message: str,
    context: AssistantContext,
    *,
    project: bool,
    first: bool = False,
    creates: bool = True,
) -> ToolCall | None:
    """Route exact form and viewer commands through the authenticated tool registry.

    first marks the opening request of a conversation, which no earlier turn explains.
    creates is whether the account may create projects.
    """
    command = " ".join(message.casefold().split()).rstrip(".!")
    viewer = bool(context.viewer_actions or context.video)
    if action := unavailable_command(message, viewer=viewer, creates=creates):
        return ToolCall(id=uuid4().hex, name="explain_unavailable", arguments={"action": action})
    if first and re.fullmatch(_VAGUE, command):
        return ToolCall(
            id=uuid4().hex, name="clarify_request", arguments={"question": VAGUE_QUESTION}
        )
    # Execution location determines whether an image leaves the server. A
    # direct inventory question gets the same classification as a job preview.
    if project and (
        match := re.fullmatch(
            r"(?:list|show(?: me)?|which|what) (?:the |all )?(local|hosted|remote) "
            r"(?:annotation |segmentation )?models(?: can i use| are available| do i have)?"
            r"(?: for ([\w -]{1,80}?) segmentation)?(?: in this project)?",
            command.rstrip("?").strip(),
        )
    ):
        return ToolCall(
            id=uuid4().hex,
            name="inspect_workspace",
            arguments={
                "collection": "models",
                "model_location": "local" if match[1] == "local" else "remote",
                "model_target": match[2],
            },
        )
    if not viewer:
        if topic := GUIDE_COMMANDS.get(command.rstrip("?").strip()):
            return ToolCall(id=uuid4().hex, name="show_guide", arguments={"topic": topic})
        # Preserve the setup name, including its case. "Start training the …"
        # requests an existing learner, never creation of a different setup.
        request = re.sub(
            r"^(?:(?:can|could|would|will) you )?(?:please )?",
            "",
            " ".join(message.split()).rstrip(".!?"),
            flags=re.IGNORECASE,
        )
        training = re.fullmatch(
            r'start training (?:the )?(?:"([^"]{1,120})"|([\w][\w .-]{0,119}))',
            request,
            re.IGNORECASE,
        )
        if project and training:
            name = training[1] or training[2]
            # Leave pronouns, compound instructions and overrides to the coordinator.
            if training[1] or not re.search(
                r"\b(?:the|it|this|that|selected|current|new|a|an|model|learner|setup|"
                r"with|without|and|or|for|using|on|from|in|epochs?|steps?|now)\b",
                name,
                re.IGNORECASE,
            ):
                return ToolCall(
                    id=uuid4().hex, name="start_training", arguments={"learner_name": name}
                )
        form_name = FORM_COMMANDS.get(request.casefold().removesuffix(" for me"))
        if form_name and (project or form_name == "project"):
            return ToolCall(id=uuid4().hex, name="open_form", arguments={"form": form_name})
        return None
    # The exact words the review tool requires anyway; the reviewer role is checked there.
    reviewing = context.asset_id and "review_annotation" in context.viewer_actions
    if reviewing and (decision := review_command(message)):
        return ToolCall(id=uuid4().hex, name="review_annotation", arguments=decision)
    operation = command.removesuffix(" that").removesuffix(" my last change")
    if command in {"save draft", "save my draft"}:
        operation = "save_draft"
    elif operation not in {"undo", "redo"}:
        return None
    if operation not in context.viewer_actions or not (context.asset_id or context.video):
        return None
    return ToolCall(id=uuid4().hex, name="viewer_edit", arguments={"operation": operation})


def viewer_edit(ctx: ToolContext, args: ViewerEditArgs) -> AssistantReply:
    if args.operation == "submit":
        require_submission(ctx.message)
    if ctx.context.video:
        from monailabel.core.video import EditVideoAction

        from .videos import draft_context

        prompt, video, editor = draft_context(ctx)
        if args.operation not in ctx.context.viewer_actions:
            raise DomainError("This operation is unavailable in the current CVAT session.")
        return AssistantReply(
            assistant="viewer",
            message=f"Requested {args.operation.replace('_', ' ')} in CVAT.",
            data=EditVideoAction(
                project_id=video.project_id,
                video_id=video.id,
                editor_id=editor.id,
                base_revision=video.revision,
                draft_signature=prompt.draft_signature,
                operation=args.operation,
            ).model_dump(mode="json"),
        )
    if args.operation == "submit":
        ctx.service.auth.require(ctx.user, ctx.project.id, "annotate")
    if args.operation not in ctx.context.viewer_actions:
        raise DomainError(
            "This operation is not available through the current viewer's "
            "chat. Use its annotation controls."
        )
    asset = ctx.asset
    return AssistantReply(
        assistant="viewer",
        message=f"Requested {args.operation.replace('_', ' ')} in the viewer.",
        data={
            "client_action": "viewer_edit",
            "operation": args.operation,
            "project_id": ctx.project_id,
            "asset_id": asset.id,
            "base_revision": asset.revision,
        },
    )


def cancel(ctx: ToolContext, args: CancelArgs) -> AssistantReply:
    job = ctx.service.store.get(Job, args.job_id)
    if job.project_id != ctx.project_id:
        raise DomainError("Job belongs to another project.")
    ctx.service.auth.require_cancel(ctx.user, job)
    ctx.service.jobs.cancel(job.id)
    return AssistantReply(
        assistant="coordinator",
        message="Requested cancellation of this job.",
        data={"job_id": job.id},
    )


def review(ctx: ToolContext, args: ReviewArgs) -> AssistantReply:
    asset = ctx.asset
    if "review_annotation" not in ctx.context.viewer_actions:
        # A viewer offers the decision only in review mode, to a person who may review.
        raise DomainError(not_reviewing(ctx))
    if not asset.annotation_id:
        raise DomainError("Submit the complete annotation before reviewing it.")
    require_review(ctx.message, args.verdict)
    return AssistantReply(
        assistant="review",
        message="Recording the review decision in your viewer.",
        data={
            "client_action": "review_annotation",
            "project_id": ctx.project_id,
            "asset_id": asset.id,
            "base_revision": asset.revision,
            "annotation_id": asset.annotation_id,
            "verdict": args.verdict,
            "comment": args.comment,
        },
    )
