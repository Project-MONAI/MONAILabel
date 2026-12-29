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

"""Typed tool registration and request-bound access to application services."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import ValidationError

from monailabel.core.chat import ToolCall, ToolDefinition
from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import (
    Asset,
    AssistantContext,
    AssistantReply,
    Contract,
    ModelRecord,
    Project,
    Role,
    User,
)
from monailabel.core.video import VideoAsset
from monailabel.server.labels import prompt_model
from monailabel.server.selection import remote_model
from monailabel.server.slides import regions as slide_regions

if TYPE_CHECKING:
    from monailabel.server.service import Services

T = TypeVar("T", bound=Contract)


def require(value: str | None, name: str) -> str:
    if not value:
        raise DomainError(f"Select {name} in the request context first.")
    return value


_CURRENT_WORK = (
    r"(?: (?:this|it|(?:(?:this|the|my) )?(?:(?:current|saved|corrected) )?"
    r"(?:annotations?|segmentation|mask|draft|(?:cvat )?tracks|case)))?"
)


_REVIEW_COMMANDS = {
    "accepted": r"(?:(?:(?:(?:this |the )?(?:segmentation|mask|annotation) )?looks good\. )?"
    rf"(?:accept|approve){_CURRENT_WORK}"
    rf"|mark{_CURRENT_WORK} (?:as )?(?:good|accepted))",
    "changes_requested": rf"(?:request changes|reject{_CURRENT_WORK}"
    rf"|mark{_CURRENT_WORK} (?:as )?(?:bad|needs changes))(?:[;:] .+)?",
    "pending": rf"reset{_CURRENT_WORK} to pending",
}


def _review_command(message: str) -> str:
    return " ".join(message.casefold().split()).rstrip(".!").removeprefix("please ")


def require_review(message: str, verdict: str) -> None:
    """A model cannot turn a skip or a request for changes into an approval."""
    if not re.fullmatch(_REVIEW_COMMANDS[verdict], _review_command(message)):
        raise DomainError("Say “Accept”, “Request changes” or use the review controls.")


def review_command(message: str) -> dict[str, str] | None:
    """The decision an exact review command states, so it needs no model to interpret it."""
    command = _review_command(message)
    if re.fullmatch(_REVIEW_COMMANDS["accepted"], command):
        return {"verdict": "accepted"}
    if re.fullmatch(_REVIEW_COMMANDS["changes_requested"], command):
        # The reason follows the first separator and keeps the reviewer's own wording.
        reason = re.split(r"[;:] ", " ".join(message.split()), maxsplit=1)[1:]
        return {"verdict": "changes_requested", "comment": reason[0] if reason else ""}
    return None


def require_submission(message: str) -> None:
    """A viewer submission publishes work. Only an explicit request can authorize it."""
    command = " ".join(message.casefold().split()).rstrip(".!")
    if not re.fullmatch(
        rf"(?:please )?submit{_CURRENT_WORK}(?: for review)?",
        command,
    ):
        raise DomainError("To submit the current work, say “Submit for review” or use the viewer.")


def asks_submission(message: str) -> bool:
    """Whether the user's own words ask to send results to review."""
    return bool(
        re.search(
            r"\bsubmit|\b(?:send|sent|queue|put|move|hand|pass)\b.*\b(?:for|to|in|into)\b"
            r".{0,20}\breviews?\b",
            message,
            re.IGNORECASE | re.DOTALL,
        )
    )


def asks_preview(message: str) -> bool:
    """Whether the user's own words ask for Generate masks, or to choose before a run."""
    return bool(
        re.search(
            r"\bgenerat\w*\b.{0,40}\bmasks?\b|\bpreview\b"
            r"|\bbefore (?:running|starting|it (?:runs|starts)|you (?:run|start))\b"
            r"|\blet me (?:choose|pick|check|confirm|see)\b",
            message,
            re.IGNORECASE | re.DOTALL,
        )
    )


def require_clear(
    message: str,
    targets: list[str],
    scope: str,
    *,
    selected_track: bool = False,
    frame_count: int = 1,
) -> None:
    """Match the proposed edit against the current request, independent of chat history."""
    command = " ".join(message.casefold().split()).rstrip(".!")
    verb = re.match(r"(?:please )?(?:clear|erase|delete|remove(?: or clear)?) ", command)
    error = "To clear annotations, say “Clear” with the exact label and scope, or use the viewer."
    if not verb:
        raise DomainError(error)
    text = command[verb.end() :]
    # Remove only the proposed scope. Any remaining qualifier invalidates the edit.
    qualifier = {
        "current_slice": r"(?:this|current|selected) slice",
        "selected_region": r"(?:this|current|selected) region",
        "full": r"(?:(?:this|current|whole|entire|full) )?(?:image|volume)",
        "current_frame": r"(?:this|current|selected) frame",
        "frames": rf"{frame_count} frames?",
        "whole_video": r"(?:whole|entire|full) (?:video|clip)",
    }[scope]
    text, matched = re.subn(
        rf"\b(?:(?:on|in|inside|for|across) )?(?:the )?{qualifier}\b(?: for)?", "", text, count=1
    )
    if not matched and scope not in {"full", "current_frame"}:
        raise DomainError(error)
    text = text.strip().removeprefix("the ")
    if selected_track:
        valid = text in {"selected track", "this track"}
    elif not targets:
        valid = bool(re.fullmatch(r"all(?: (?:annotations|labels|segments|masks))?|segments", text))
    else:
        text = re.sub(r" (?:annotations?|labels?|segments?|masks?)$", "", text)
        names = re.split(r", (?:and )?| and ", text)
        valid = sorted(names) == sorted(name.strip().casefold() for name in targets)
    if not valid:
        raise DomainError(error)


def mentions_model(message: str, model: ModelRecord) -> bool:
    """Check a proposed override against the user's words, never tool or history text."""

    def normalize(text: str) -> str:
        return " ".join(re.findall(r"[^\W_]+", text.casefold()))

    # Accept display names with or without version numbers, e.g. GPT-6.3 Astra.
    name = normalize(model.name)
    family = " ".join(word for word in name.split() if not word.isdecimal())
    aliases = {name, normalize(model.id)}
    if family in {"gpt astra", "gpt sol", "claude fable", "claude opus"}:
        aliases.update({family, family.split()[-1]})
    if family.startswith(("claude ", "gemini ")):
        aliases.update({family, family.split()[0]})
    if name == "vista3d":
        aliases.add("vista 3d")
    if name == "sam 2 1":
        aliases.update({"sam 2", "sam2", "sam2 1"})
    text = f" {normalize(message)} "
    return any(alias and f" {alias} " in text for alias in aliases)


@dataclass
class ToolContext:
    service: "Services"
    project_id: str | None
    user: User
    context: AssistantContext
    message: str
    # Whether server policy lets this account create projects. Chat offers creation only
    # then; the tools that create one check the policy themselves either way.
    creates_projects: bool = True

    @property
    def project(self) -> Project:
        return self.service.store.get(Project, require(self.project_id, "a project"))

    @property
    def asset(self) -> Asset:
        asset = self.service.store.get(Asset, require(self.context.asset_id, "an asset"))
        if asset.project_id != self.project_id:
            raise DomainError("Selected asset belongs to another project.")
        # A region of a whole slide is at its own revision, which other regions do not move.
        if self.context.base_revision is not None and (
            slide_regions.revision(self.service.store, asset, self.context.image_region)
            != self.context.base_revision
        ):
            raise Conflict(
                "The saved annotation changed while interpreting this prompt. Reload and retry."
            )
        return asset

    def model_id(
        self,
        identifier: str | None,
        name: str | None = None,
        *,
        targets: list[str] | None = None,
        source: Asset | VideoAsset | None = None,
    ) -> str | None:
        project = self.project
        if name:
            matches = [
                model
                for model in self.service.store.list(ModelRecord, project.id)
                if not model.archived and model.name.casefold() == name.strip().casefold()
            ]
            if identifier:
                matches = [m for m in matches if m.id == identifier]
            elif (
                len(matches) > 1
                and len({m.learner_id for m in matches}) == 1
                and matches[0].learner_id
            ):
                # A model name selects its latest active version, never another family.
                matches = matches[-1:]
            if len(matches) != 1:
                raise DomainError(
                    "Choose one exact model name from the available models. "
                    "If supplying a model ID as well, it must identify that same model. "
                    "No operation was started.",
                    code="invalid_model_selection",
                )
            identifier = matches[0].id
        chosen = self.named_model(identifier) or self.context.model_id
        if targets is not None:
            return self.service.models.select_for_targets(
                project, source or self.asset, targets, chosen
            )
        if chosen:
            self.service.models.get(project.id, chosen)
        return prompt_model(self.service.store, project, chosen)

    def named_model(self, identifier: str | None) -> str | None:
        """A tool's model argument, unless only the user's words may choose that model.

        A tool argument alone never replaces the selected model or sends data to a hosted
        one; the caller then falls back to the selection or default.
        """
        if identifier and identifier != self.context.model_id:
            proposed = self.service.models.get(self.project.id, identifier)
            if (self.context.model_id or remote_model(proposed)) and not mentions_model(
                self.message, proposed
            ):
                return None
        return identifier

    def require_chosen(self, *models: ModelRecord) -> None:
        """Refuse a hosted model that nobody chose.

        A request in a viewer that names no model uses the model selected there, and
        otherwise a default. A default that runs outside the workspace is not the
        person's choice, so nothing is sent to it and the reply does not name it.
        """
        for model in models:
            if (
                remote_model(model)
                and model.id != self.context.model_id
                and not mentions_model(self.message, model)
            ):
                raise DomainError(
                    "Select a model in the viewer, or name one in your message. The default "
                    "for this request runs outside this workspace, and nothing was sent to it.",
                    code="model_choice_required",
                )

    def model(self, identifier: str | None) -> ModelRecord:
        return self.service.models.get(
            self.project.id, require(self.model_id(identifier), "an annotation model")
        )


def tool_schema(model: type[Contract]) -> dict[str, Any]:
    """Keep validation constraints while omitting display-only schema titles."""

    def compact(value: Any) -> Any:
        if isinstance(value, list):
            return [compact(item) for item in value]
        if not isinstance(value, dict):
            return value
        return {
            key: (
                {name: compact(schema) for name, schema in item.items()}
                if key in {"properties", "$defs"}
                else compact(item)
            )
            for key, item in value.items()
            if key != "title"
        }

    return compact(model.model_json_schema())  # type: ignore[no-any-return]


class Empty(Contract):
    pass


@dataclass(frozen=True)
class Tool:
    definition: ToolDefinition
    arguments_model: type[Contract]
    invoke: Callable[[ToolCall], AssistantReply]
    action: str
    workspace: bool
    requires_asset: bool
    # A tool this account cannot use stays registered: a call made anyway reaches the
    # tool's own refusal instead of being repaired into a different action.
    offered: bool = True


NOT_REVIEWING = (
    "A review decision is recorded in review mode. Open the sample from Reviews to decide "
    "on it. Nothing was recorded."
)
NOT_A_REVIEWER = (
    "A review decision is recorded in review mode, by a reviewer who opens the sample from "
    "Reviews. Nothing was recorded."
)
SUBMIT_INSTEAD = " Choose Submit for review to send this annotation to a reviewer."


def not_reviewing(ctx: ToolContext) -> str:
    """Why a review decision is not recorded outside review mode, and what to do instead."""
    reviewer = bool(
        ctx.project_id
        and ctx.service.auth.roles(ctx.user, ctx.project_id) & {Role.MANAGER, Role.REVIEWER}
    )
    if reviewer:
        return NOT_REVIEWING
    # A viewer open for annotation offers the step that does hand the work on.
    return NOT_A_REVIEWER + (SUBMIT_INSTEAD if "submit" in ctx.context.viewer_actions else "")


class ToolRegistry:
    def __init__(self, context: ToolContext):
        self.context = context
        self.tools: dict[str, Tool] = {}

    def add(
        self,
        name: str,
        description: str,
        args: type[T],
        handler: Callable[[T], AssistantReply],
        *,
        action: str = "read",
        workspace: bool = False,
        requires_asset: bool = False,
        offered: bool = True,
    ) -> None:
        self.tools[name] = Tool(
            ToolDefinition(name=name, description=description, parameters=tool_schema(args)),
            args,
            lambda call: handler(args.model_validate(call.arguments)),
            action,
            workspace,
            requires_asset,
            offered,
        )

    def definitions(self) -> list[ToolDefinition]:
        return [
            tool.definition
            for tool in self.tools.values()
            if tool.offered
            and (self.context.project_id or tool.workspace)
            and (self.context.context.asset_id or not tool.requires_asset)
        ]

    def execute(self, call: ToolCall) -> AssistantReply:
        tool = self.tools.get(call.name)
        if not tool or not (self.context.project_id or tool.workspace):
            raise DomainError("This tool is not available in the current workspace.")
        if (
            call.name == "review_annotation"
            and "review_annotation" not in self.context.context.viewer_actions
        ):
            # Said before the role is checked: an annotator who asks is told how the work
            # goes on, and not only that the role forbids it. Nothing is recorded either way.
            raise DomainError(not_reviewing(self.context))
        if self.context.project_id:
            self.context.service.auth.require(
                self.context.user, self.context.project_id, tool.action
            )
        if call.name in {
            "annotate",
            "annotate_batch",
            "locate_region",
            "find_and_track_video_tool",
        }:
            command = " ".join(self.context.message.casefold().split())
            if re.search(
                r"\b(?:from now on|as (?:my |the )?default|for future annotations)\b", command
            ):
                raise DomainError(
                    "Choose the annotation model first, then request inference separately. "
                    "No images were sent."
                )
        try:
            return tool.invoke(call)
        except ValidationError as error:
            fields = ", ".join(".".join(map(str, e["loc"])) for e in error.errors())
            corrections = []
            for issue in error.errors():
                field = ".".join(map(str, issue["loc"]))
                if issue["type"] == "extra_forbidden":
                    corrections.append(f"Remove unsupported field '{field}'.")
                elif issue["type"] == "missing":
                    corrections.append(f"Supply required field '{field}'.")
                elif issue["type"] == "literal_error":
                    corrections.append(f"'{field}' must be {issue['ctx']['expected']}.")
            # Repair malformed tool schemas, not semantically invalid ranges/limits.
            # A model must not silently change a user's out-of-bounds slice request.
            repairable = all(
                e["type"] in {"literal_error", "extra_forbidden", "missing"} for e in error.errors()
            )
            raise DomainError(
                "Invalid tool arguments for "
                + fields
                + ". "
                + " ".join(corrections)
                + " No operation was started.",
                code="invalid_tool_arguments" if repairable else "invalid_request",
            ) from None
