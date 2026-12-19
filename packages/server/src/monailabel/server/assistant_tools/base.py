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
    User,
)
from monailabel.core.video import VideoAsset
from monailabel.server.labels import prompt_model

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


def require_review(message: str, verdict: str) -> None:
    """A model cannot turn a skip or a request for changes into an approval."""
    command = " ".join(message.casefold().split()).rstrip(".!").removeprefix("please ")
    patterns = {
        "accepted": r"(?:(?:(?:(?:this |the )?(?:segmentation|mask|annotation) )?looks good\. )?"
        rf"(?:accept|approve){_CURRENT_WORK}"
        rf"|mark{_CURRENT_WORK} (?:as )?(?:good|accepted))",
        "changes_requested": rf"(?:request changes|reject{_CURRENT_WORK}"
        rf"|mark{_CURRENT_WORK} (?:as )?(?:bad|needs changes))(?:[;:] .+)?",
        "pending": rf"reset{_CURRENT_WORK} to pending",
    }
    if not re.fullmatch(patterns[verdict], command):
        raise DomainError("Say “Accept”, “Request changes” or use the review controls.")


def require_submission(message: str) -> None:
    """A viewer submission publishes work. Only an explicit request can authorize it."""
    command = " ".join(message.casefold().split()).rstrip(".!")
    if not re.fullmatch(
        rf"(?:please )?submit{_CURRENT_WORK}(?: for review)?",
        command,
    ):
        raise DomainError("To submit the current work, say “Submit for review” or use the viewer.")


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


def _mentions_model(message: str, model: ModelRecord) -> bool:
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

    @property
    def project(self) -> Project:
        return self.service.store.get(Project, require(self.project_id, "a project"))

    @property
    def asset(self) -> Asset:
        asset = self.service.store.get(Asset, require(self.context.asset_id, "an asset"))
        if asset.project_id != self.project_id:
            raise DomainError("Selected asset belongs to another project.")
        if self.context.base_revision is not None and asset.revision != self.context.base_revision:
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
        selected = self.context.model_id
        chosen = identifier or selected
        if targets is not None:
            # Tool arguments alone must not switch the model that receives viewer data.
            if selected and identifier and identifier != selected:
                proposed = self.service.models.get(project.id, identifier)
                if not _mentions_model(self.message, proposed):
                    chosen = selected
            return self.service.models.select_for_targets(
                project, source or self.asset, targets, chosen
            )
        if chosen:
            self.service.models.get(project.id, chosen)
        return prompt_model(self.service.store, project, chosen)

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
    ) -> None:
        self.tools[name] = Tool(
            ToolDefinition(name=name, description=description, parameters=tool_schema(args)),
            args,
            lambda call: handler(args.model_validate(call.arguments)),
            action,
            workspace,
            requires_asset,
        )

    def definitions(self) -> list[ToolDefinition]:
        return [
            tool.definition
            for tool in self.tools.values()
            if (self.context.project_id or tool.workspace)
            and (self.context.context.asset_id or not tool.requires_asset)
        ]

    def execute(self, call: ToolCall) -> AssistantReply:
        tool = self.tools.get(call.name)
        if not tool or not (self.context.project_id or tool.workspace):
            raise DomainError("This tool is not available in the current workspace.")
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
