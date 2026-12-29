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

"""Packaged Agent Skills with model-driven activation and bounded tool discovery.

Only trusted application resources are loaded, never uploads or the current directory.
Skill tool lists narrow model context; service authorization remains authoritative.
"""

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Literal
from uuid import uuid4
from xml.sax.saxutils import escape

import yaml
from pydantic import Field, ValidationError, field_validator

from monailabel.core.chat import ToolCall, ToolDefinition
from monailabel.core.errors import DomainError
from monailabel.core.models import Contract

WORKFLOW_TOOL_REMINDER = (
    "Loading a skill only reads instructions. Fulfill the original request with a tool. "
    "To show or list existing data, use inspect_workspace; do not start a new job. "
    "If the current workflow has no suitable tool, load the matching skill first. "
    "If no skill has one, call explain_unavailable; never substitute a lookup. "
    "If the request does not say what to do, ask with clarify_request. "
    "Do not report completion without a tool result."
)
# “How do I…” asks for an explanation and “List…” for the lookup itself, whichever
# purpose a small model passes.
EXPLANATION = re.compile(
    r"\W*(?:how (?:do|can|should|would|could) (?:i|we|you)|how (?:to|does)|why|explain"
    r"|what (?:happens|would happen) if|should (?:i|we))\b",
    re.IGNORECASE,
)
LISTING = re.compile(r"\W*(?:list|show|display)\b(?!.*\bhow\b)", re.IGNORECASE)
# What an explanation may still run: lookups and replies. A question opens no form and
# starts no work, whichever tools its skill describes.
ANSWER_TOOLS = frozenset(
    {"inspect_workspace", "list_videos", "clarify_request", "explain_unavailable", "show_guide"}
)


# Added to a skill that describes creating projects when the account cannot create one.
NO_PROJECT_CREATION = (
    "This account cannot create projects on this server: create_project and the project "
    "form are not available to it. Answer any request for a new project with "
    "explain_unavailable(action=create_project). When explaining how to get started, say "
    "that an administrator creates the project and gives the account a role in it; leave "
    "out New."
)


class SkillHeader(Contract):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    description: str = Field(min_length=1, max_length=1024)
    license: str | None = None
    compatibility: str | None = Field(default=None, min_length=1, max_length=500)
    metadata: dict[str, str] = Field(default_factory=dict)
    allowed_tools: str = Field(default="", alias="allowed-tools")

    @field_validator("description")
    @classmethod
    def nonempty_description(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Skill description cannot be blank")
        return value


@dataclass(frozen=True)
class Skill:
    header: SkillHeader
    body: str

    @property
    def tools(self) -> set[str]:
        return set(self.header.allowed_tools.split())


def parse_skill(text: str, directory: str) -> Skill:
    """Validate bundled skills at startup; fail clearly on packaging/authoring errors."""
    sections = text.split("---\n", 2)
    if len(sections) != 3 or sections[0] or not sections[2].strip():
        raise ValueError(f"Invalid SKILL.md frontmatter or empty instructions: {directory}")
    header = SkillHeader.model_validate(yaml.safe_load(sections[1]))
    if header.name != directory:
        raise ValueError(f"Skill name must match its directory: {directory}")
    if header.metadata.get("monailabel-context") not in {
        "workspace",
        "project",
        "project-workspace",
        "viewer",
    }:
        raise ValueError(
            "Skill needs a monailabel-context of workspace, project, project-workspace "
            f"or viewer: {directory}"
        )
    if not header.allowed_tools.strip():
        raise ValueError(f"Skill needs registered allowed-tools: {directory}")
    sources = set(header.metadata.get("monailabel-sources", "").split())
    if sources - {"volume3d", "image2d", "video"}:
        raise ValueError(f"Skill has unsupported monailabel-sources: {directory}")
    return Skill(header, sections[2].strip())


@lru_cache(maxsize=1)
def skills() -> tuple[Skill, ...]:
    root = files("monailabel.server").joinpath("resources/assistant/skills")
    return tuple(
        parse_skill(path.joinpath("SKILL.md").read_text(encoding="utf-8"), path.name)
        for path in sorted(root.iterdir(), key=lambda p: p.name)
        if path.is_dir() and path.joinpath("SKILL.md").is_file()
    )


@lru_cache(maxsize=32)
def coordinator_instructions(
    *,
    viewer: bool = True,
    project: bool = True,
    in_workspace: bool = True,
    source_kind: str | None = None,
) -> str:
    text = files("monailabel.server").joinpath("resources/assistant/AGENTS.md").read_text()
    catalog = "\n".join(
        f"<skill><name>{escape(skill.header.name)}</name>"
        f"<description>{escape(skill.header.description)}</description></skill>"
        for skill in available_skills(
            viewer=viewer, project=project, in_workspace=in_workspace, source_kind=source_kind
        )
    )
    return text + "\n<available_skills>\n" + catalog + "\n</available_skills>"


def available_skills(
    *, viewer: bool, project: bool, in_workspace: bool = True, source_kind: str | None = None
) -> tuple[Skill, ...]:
    contexts = {"workspace"}
    if project:
        contexts.add("project")
        if in_workspace:
            contexts.add("project-workspace")
    if viewer:
        contexts.add("viewer")
    return tuple(
        skill
        for skill in skills()
        if skill.header.metadata["monailabel-context"] in contexts
        and (
            in_workspace
            or source_kind is None
            or not (sources := skill.header.metadata.get("monailabel-sources"))
            or source_kind in sources.split()
        )
    )


class LoadSkillArgs(Contract):
    name: str
    purpose: Literal["action", "answer"] = "action"


class SkillSession:
    """Fresh per user turn: previous workflow choices never become implicit defaults."""

    def __init__(
        self,
        definitions: list[ToolDefinition],
        *,
        viewer: bool,
        project: bool,
        in_workspace: bool = True,
        source_kind: str | None = None,
        inspect: Callable[[str], str] | None = None,
        explanation: bool = False,
    ):
        self.catalog = {
            skill.header.name: skill
            for skill in available_skills(
                viewer=viewer, project=project, in_workspace=in_workspace, source_kind=source_kind
            )
        }
        self.viewer_source = None if in_workspace else source_kind
        self.all_tools = definitions
        # Server policy can keep an account from creating projects. Its tool is then not
        # offered, and neither the skill list nor a loaded skill presents it.
        self.creates = any(tool.name == "create_project" for tool in definitions)
        self.active: set[str] = set()
        self.needs_action = False
        self.explanation = explanation
        self.inspect = inspect
        self.attached: set[str] = set()

    def initial_skill(self, message: str) -> ToolCall | None:
        """Offer the relevant tools first where the request identifies its workflow.

        This loads instructions only. The coordinator must still choose an action
        with its arguments, or ask for clarification.
        """
        command = " ".join(message.casefold().split()).rstrip(".!?").removeprefix("please ")
        name = None
        if self.explanation:
            if command.startswith(("what happens if ", "what would happen if ")) and re.search(
                r"\b(?:accept|reject|review|submit)\b", command
            ):
                name = "monailabel-review"
        elif re.match(r"(?:delete|remove|archive|rename) (?:the )?evaluation set\b", command):
            name = "monailabel-model-evaluation"
        elif self.viewer_source and re.match(
            r"(?:(?:segment|annotate) .+ (?:using|with) |"
            r"start (?:sam|medsam|nninteractive)(?:\d|\b)|clear (?:all )?input )",
            command,
        ):
            name = {
                "image2d": "monailabel-pathology",
                "volume3d": "monailabel-radiology",
                "video": "monailabel-video",
            }.get(self.viewer_source)
        if not name or name not in self.catalog:
            return None
        return ToolCall(
            id=uuid4().hex,
            name="load_skill",
            arguments={"name": name, "purpose": "answer" if self.explanation else "action"},
        )

    def definitions(self) -> list[ToolDefinition]:
        exposed = (
            {"inspect_workspace", "clarify_request", "explain_unavailable"}
            if self.active
            else set()
        )
        for name in self.active:
            exposed.update(self.catalog[name].tools)
        return [
            ToolDefinition(
                name="load_skill",
                description="Enable the action tools for a workflow and read its instructions. "
                "Tools are loaded on demand: monailabel-workspace "
                + ("enables creating projects" if self.creates else "opens setup forms")
                + "; other skills enable importing, annotation, review, training or comparison. "
                "Choose a name from available_skills, then use the newly available tools. "
                "You can load another skill if the current tools do not support the request.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": list(self.catalog)},
                        "purpose": {
                            "type": "string",
                            "enum": ["action", "answer"],
                            "default": "action",
                            "description": "action performs requested work (default); "
                            "answer is only for explanations or questions about a workflow.",
                        },
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
            ),
            *[tool for tool in self.all_tools if tool.name in exposed],
        ]

    def load(self, call: ToolCall) -> str:
        try:
            args = LoadSkillArgs.model_validate(call.arguments)
        except ValidationError:
            raise DomainError(
                "load_skill requires a name from available_skills and optional purpose: "
                "action or answer.",
                code="invalid_tool_arguments",
            ) from None
        skill = self.catalog.get(args.name)
        if skill is None:
            raise DomainError(
                "Choose a skill name from available_skills.", code="invalid_tool_arguments"
            )
        self.needs_action = self.needs_action or (args.purpose == "action" and not self.explanation)
        if args.name in self.active:
            return "This skill is already loaded. Use its tools or ask for missing information."
        content = f'<skill_instructions name="{args.name}">\n{skill.body}\n</skill_instructions>'
        if not self.creates and "create_project" in skill.tools:
            content += "\n<account_limits>\n" + NO_PROJECT_CREATION + "\n</account_limits>"
        if self.inspect:
            for collection in skill.header.metadata.get("monailabel-collections", "").split():
                content += (
                    "\n<workspace_data>\n"
                    + escape(self.inspect(collection))
                    + "\n</workspace_data>"
                )
                self.attached.add(collection)
        self.active.add(args.name)
        return content


def instruction_revision() -> str:
    content = coordinator_instructions() + "\n".join(
        skill.header.model_dump_json() + skill.body for skill in skills()
    )
    return hashlib.sha256(content.encode()).hexdigest()[:16]


if __name__ == "__main__":
    for skill in skills():
        print(f"Valid skill: {skill.header.name}")
