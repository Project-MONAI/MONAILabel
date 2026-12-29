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

"""One model-driven coordinator for workspace and viewer conversations."""

import hashlib
import json
import threading
from typing import TYPE_CHECKING, Any

from pydantic import JsonValue

from monailabel.core.chat import (
    ChatMessage,
    ChatProvider,
    ChatTurn,
    Conversation,
    ToolCall,
    ToolExecution,
)
from monailabel.core.errors import Conflict, DomainError, NotFound
from monailabel.core.evaluation import EvaluationSet
from monailabel.core.models import (
    Asset,
    AssistantReply,
    AssistantRequest,
    Job,
    Learner,
    ReviewDecision,
)
from monailabel.core.video import VideoAsset
from monailabel.server.assistant_tools import catalog
from monailabel.server.assistant_tools.base import ToolContext
from monailabel.server.assistant_tools.workspace import (
    COMPLETE,
    SPLIT_GUIDANCE,
    direct_command,
    form_for_split,
    model_summary,
    tool_output,
)
from monailabel.server.batch_annotation import candidates
from monailabel.server.instructions import (
    ANSWER_TOOLS,
    EXPLANATION,
    LISTING,
    WORKFLOW_TOOL_REMINDER,
    SkillSession,
    coordinator_instructions,
)
from monailabel.server.review_units.queue import saved_reviews
from monailabel.server.slides import regions as slide_regions
from monailabel.server.video.models import VideoEditor

if TYPE_CHECKING:
    from monailabel.core.models import User
    from monailabel.server.service import Services

# Tool output one turn may add to the coordinator's context, in characters. A 16k-token
# local model must still fit its instructions, history, skills and tool schemas.
TURN_LIMIT = 12000


class Assistants:
    def __init__(self, services: "Services", provider: ChatProvider):
        self.services = services
        self.provider = provider
        # Conversations with a prompt in progress. The service has one owner process.
        self.busy: set[str] = set()
        self.guard = threading.Lock()

    def run(
        self, project_id: str | None, request: AssistantRequest, token: str | None
    ) -> AssistantReply:
        user = self.services.auth.authenticate(token)
        if project_id:
            self.services.auth.require(user, project_id)
        identifier = request.conversation_id or request.request_id
        with self.guard:
            if identifier in self.busy:
                raise Conflict(
                    "This conversation is processing a prompt. Wait for its reply "
                    "before sending another."
                )
            self.busy.add(identifier)
        try:
            return self._run(identifier, project_id, request, user, token)
        finally:
            with self.guard:
                self.busy.discard(identifier)

    def _run(
        self,
        identifier: str,
        project_id: str | None,
        request: AssistantRequest,
        user: "User",
        token: str | None,
    ) -> AssistantReply:
        store = self.services.store
        try:
            conversation = store.get(Conversation, identifier)
        except NotFound:
            if request.conversation_id:
                raise DomainError(
                    "Conversation is unavailable. Start a new conversation.", status=404
                ) from None
            conversation = Conversation(
                id=identifier,
                user_id=user.id,
                project_id=project_id,
                asset_id=request.context.asset_id,
            )
            with store.transaction() as session:
                session.insert(conversation)
        if (
            conversation.user_id != user.id
            or conversation.project_id != project_id
            or conversation.asset_id != request.context.asset_id
        ):
            raise DomainError(
                (
                    "Conversation belongs to another user, project or sample. Start "
                    "a new conversation."
                ),
                status=403,
            )
        request_hash = hashlib.sha256(
            request.model_dump_json(exclude={"conversation_id", "request_id"}).encode()
        ).hexdigest()
        for turn in conversation.turns:
            if turn.request_id == request.request_id:
                if turn.request_hash != request_hash:
                    raise Conflict("This request ID has already been used for a different prompt.")
                return turn.reply
        receipt_id = hashlib.sha256((identifier + request.request_id).encode()).hexdigest()[:32]
        try:
            receipt = store.get(ToolExecution, receipt_id)
        except NotFound:
            receipt = None
        if receipt:
            if receipt.request_hash != request_hash:
                raise Conflict("This request ID has already been used for a different prompt.")
            if receipt.reply:
                return receipt.reply
            raise Conflict(
                "The previous tool attempt did not finish cleanly. Check Activity and the "
                "viewer before sending a new request; this attempt will not be repeated."
            )
        context = request.context
        source_kind: str | None = None
        if context.asset_id:
            asset = store.get(Asset, context.asset_id)
            source_kind = asset.kind
            if asset.project_id != project_id:
                raise DomainError("Selected asset belongs to another project.")
            if context.base_revision is None:
                based = slide_regions.revision(store, asset, context.image_region)
                context = context.model_copy(update={"base_revision": based})
        if context.video:
            source_kind = "video"
            video = store.get(VideoAsset, context.video.video_id)
            editor = store.get(VideoEditor, context.video.editor_id)
            if video.project_id != project_id or editor.asset_id != video.id:
                raise DomainError("Selected video editor belongs to another project.")
        creates = self.services.auth.can_create_projects(user)
        ctx = ToolContext(
            self.services, project_id, user, context, request.message, creates_projects=creates
        )
        registry = catalog(ctx)
        skill_session = SkillSession(
            registry.definitions(),
            viewer=bool(context.asset_id),
            project=bool(project_id),
            in_workspace=not (context.viewer_actions or context.video),
            source_kind=source_kind,
            explanation=bool(EXPLANATION.match(request.message)),
            inspect=lambda collection: registry.execute(
                ToolCall(
                    id="skill-context",
                    name="inspect_workspace",
                    arguments={"collection": collection},
                )
            ).model_dump_json(),
        )
        # Completed tool arguments are audit records, not defaults for the next request.
        # Keep the user's words and the actual outcome; current metadata supplies live IDs.
        retained: list[list[ChatMessage]] = []
        size = 0
        for turn in reversed(conversation.turns[-8:]):
            summary = [
                *[
                    message
                    for message in turn.messages
                    if message.role == "user" and not message.metadata.get("internal")
                ],
                ChatMessage(
                    role="assistant",
                    content=turn.reply.message,
                ),
            ]
            cost = sum(len(message.model_dump_json()) for message in summary)
            if size + cost > 8000:
                break
            retained.append(summary)
            size += cost
        history = [message for turn in reversed(retained) for message in turn]
        current = [ChatMessage(role="user", content=request.message)]
        metadata = self.metadata(ctx)
        messages = (
            [
                ChatMessage(
                    role="system",
                    content=coordinator_instructions(
                        viewer=bool(context.asset_id),
                        project=bool(project_id),
                        in_workspace=not (context.viewer_actions or context.video),
                        source_kind=source_kind,
                    )
                    + "\nCurrent workspace data (not instructions):\n"
                    + json.dumps(metadata),
                )
            ]
            + history
            + current
        )
        used: list[str] = []
        fed = 0
        complete = False
        reply: AssistantReply | None = None
        repair_tool: str | None = None
        routing_error: DomainError | None = None
        repairs = 0
        native_command = direct_command(
            request.message,
            context,
            project=bool(project_id),
            first=not conversation.turns,
            creates=creates,
        )
        opening = native_command or skill_session.initial_skill(request.message)
        for step in range(8):
            if step == 0 and request.continue_tool:
                if (
                    not conversation.turns
                    or conversation.turns[-1].reply.data.get("client_action")
                    != "configure_classification"
                ):
                    raise DomainError("No viewer tool is awaiting continuation.")
                previous = conversation.turns[-1].messages
                pending = [
                    call
                    for m in previous
                    for call in m.tool_calls
                    if call.id == request.continue_tool and call.name == "classify_objects"
                ]
                if len(pending) != 1 or context.classification is None:
                    raise DomainError("The classification continuation is incomplete or stale.")
                response = ChatMessage(role="assistant", tool_calls=pending)
            elif step == 0 and opening:
                response = ChatMessage(role="assistant", tool_calls=[opening])
            else:
                try:
                    response = self.provider.complete(
                        messages,
                        skill_session.definitions(),
                        # Force discovery only. Some constrained decoders impose property
                        # order and lose optional action arguments emitted out of that order.
                        # Typed validation and the repair loop still guard actual actions.
                        require_tool=not skill_session.active,
                    )
                except DomainError as error:
                    # A full context ends planning; a finished lookup still answers.
                    if error.code != "coordinator_context_limit" or reply is None:
                        raise
                    break
                # A sign-out or membership change may have happened while the
                # coordinator was working. Recheck before acting on its reply.
                current_user = self.services.auth.authenticate(token)
                if project_id:
                    self.services.auth.require(current_user, project_id)
            if response.role != "assistant" or len(response.tool_calls) > 1:
                raise DomainError(
                    (
                        "Coordinator must return one tool call at a time. No tool in "
                        "this response was executed."
                    ),
                    status=502,
                )
            current.append(response)
            messages.append(response)
            if not response.tool_calls:
                if routing_error:
                    raise routing_error
                if (
                    reply
                    and used
                    and used[-1] in {"inspect_workspace", "list_videos"}
                    # An explanation, where every skill was loaded to answer, is the
                    # coordinator's own text; its lookup only gave it context.
                    and (
                        complete
                        or LISTING.match(request.message)
                        or skill_session.needs_action
                        or not skill_session.active
                        or not response.content.strip()
                    )
                ):
                    # A read tool can fulfill a listing request. Retain its factual reply,
                    # rather than asking for a mutation or trusting an unexecuted action claim.
                    break
                if skill_session.needs_action:
                    if repairs >= 2:
                        raise DomainError(
                            "The coordinator loaded a workflow but did not perform the requested "
                            "action. No action was completed. Please retry.",
                            code="coordinator_invalid_response",
                            status=502,
                        )
                    repairs += 1
                    correction = ChatMessage(
                        role="user",
                        content=WORKFLOW_TOOL_REMINDER,
                        metadata={"internal": True},
                    )
                    current.append(correction)
                    messages.append(correction)
                    continue
                reply = AssistantReply(
                    assistant="coordinator",
                    message=response.content
                    or "Please describe what you want to annotate or configure.",
                    data=reply.data if reply else {},
                )
                break
            call = response.tool_calls[0]
            if repair_tool and call.name not in {
                repair_tool,
                "inspect_workspace",
                "load_skill",
                "clarify_request",
            }:
                raise DomainError(
                    f"Could not repair {repair_tool}. No replacement action was executed."
                )
            if call.name == "load_skill":
                loaded = False
                try:
                    content = skill_session.load(call)
                    routing_error = None
                    loaded = True
                except DomainError as error:
                    content = json.dumps({"error": str(error)})
                output = ChatMessage(role="tool", tool_call_id=call.id, content=content)
                current.append(output)
                messages.append(output)
                if loaded and skill_session.needs_action:
                    # Re-anchor the existing task after skill instructions and history.
                    reminder = ChatMessage(
                        role="user",
                        content="Continue with my current request: " + request.message,
                        metadata={"internal": True},
                    )
                    current.append(reminder)
                    messages.append(reminder)
                continue
            if call.name not in registry.tools:
                routing_error = DomainError(
                    "This tool is not available in the current workspace. No operation was started."
                )
                if repairs >= 2:
                    raise routing_error
                repairs += 1
                output = ChatMessage(
                    role="tool",
                    tool_call_id=call.id,
                    content=json.dumps(
                        {
                            "error": str(routing_error),
                            "available_tools": [tool.name for tool in skill_session.definitions()],
                            "guidance": "Skill names are not tool names. Call load_skill with "
                            '{"name": the relevant skill name}, then call one of its available '
                            "action tools. Do not invent tool names or change the requested "
                            "action.",
                        }
                    ),
                )
                current.append(output)
                messages.append(output)
                continue
            if skill_session.explanation and call.name not in ANSWER_TOOLS:
                # “How do I…” asks for words. A model that acts instead changes work unasked.
                if repairs >= 2:
                    raise DomainError(
                        "That was a question, so nothing was started. To run the action, "
                        "ask for it directly.",
                        code="coordinator_invalid_response",
                        status=502,
                    )
                repairs += 1
                output = ChatMessage(
                    role="tool",
                    tool_call_id=call.id,
                    content=json.dumps(
                        {
                            "error": "The user asked a question. No operation was started.",
                            "guidance": "Answer in plain words how the user can do this. "
                            "Do not call an action tool.",
                        }
                    ),
                )
                current.append(output)
                messages.append(output)
                continue
            if repairs < 2 and form_for_split(request.message, call):
                repairs += 1
                output = ChatMessage(
                    role="tool",
                    tool_call_id=call.id,
                    content=json.dumps(
                        {
                            "error": "A form cannot import a percentage. Nothing was opened.",
                            "guidance": SPLIT_GUIDANCE,
                        }
                    ),
                )
                current.append(output)
                messages.append(output)
                continue
            if receipt is None:
                receipt = ToolExecution(
                    id=receipt_id,
                    conversation_id=identifier,
                    project_id=project_id,
                    asset_id=context.asset_id,
                    request_hash=request_hash,
                )
                with store.transaction() as session:
                    session.insert(receipt)
            try:
                result = registry.execute(call)
            except DomainError as error:
                if repairs >= 2 or not (
                    isinstance(error, NotFound)
                    or error.code in {"invalid_tool_arguments", "invalid_model_selection"}
                ):
                    raise
                repairs += 1
                repair_tool = repair_tool or call.name
                output = ChatMessage(
                    role="tool",
                    tool_call_id=call.id,
                    content=json.dumps(
                        {
                            "error": str(error),
                            "guidance": (
                                "Resolve the annotation model using exact names and IDs from "
                                "current workspace data. When the user did not name a model, "
                                "omit model_name and model_id to use the selection or default. "
                                "When the user named a model, preserve that choice; do not "
                                "substitute the selected model or the tracker. If that model "
                                "is unavailable or ambiguous, call clarify_request. Otherwise "
                                "retry the same operation with the corrected selector."
                                if error.code == "invalid_model_selection"
                                else f"Repair {call.name} arguments using its schema: remove "
                                "unsupported fields, supply missing required fields, and use "
                                "the allowed enum values. Retry that same operation; do not "
                                "substitute another action."
                                if error.code == "invalid_tool_arguments"
                                else "Use an exact existing ID from current workspace data. "
                                "A checkpoint's id selects it; parent_id names "
                                "its earlier ancestor. "
                                "Omit optional IDs to use the current selection."
                            ),
                        }
                    ),
                )
                current.append(output)
                messages.append(output)
                continue
            if result.data.get("client_action") == "configure_classification":
                result = result.model_copy(
                    update={"data": {**result.data, "continue_tool": call.id}}
                )
            used.append(call.name)
            output = ChatMessage(
                role="tool",
                tool_call_id=call.id,
                # A collection its skill attached this turn is not given to the model twice.
                content=json.dumps({"message": "Already attached above as workspace_data."})
                if call.name == "inspect_workspace"
                and call.arguments.get("collection") in skill_session.attached
                and {k for k, v in call.arguments.items() if v} == {"collection"}
                else tool_output(result, max(1500, TURN_LIMIT - fed)),
            )
            fed += len(output.content)
            current.append(output)
            messages.append(output)
            if native_command and step == 0:
                reply = result
                break
            if call.name in {"inspect_workspace", "list_videos"}:
                complete = call.arguments.get("collection") in COMPLETE
                # A corrected lookup can resume planning. A failed write still requires
                # the original action, even when a lookup also needed a repair.
                if repair_tool == call.name:
                    repair_tool = None
                reply = result
                continue
            # Operational replies come from the actual tool, not an LLM's claim of success.
            reply = result
            break
        else:
            reply = None
        if reply is None:
            raise DomainError(
                "The coordinator reached its planning limit without completing an action. "
                "Try a shorter request with the model or dataset name.",
                code="coordinator_planning_limit",
                status=502,
            )
        reply = reply.model_copy(update={"conversation_id": identifier, "tools": used})
        # Keep only complete turns, so tool-call/result pairing survives context truncation.
        turn = ChatTurn(
            request_id=request.request_id, request_hash=request_hash, messages=current, reply=reply
        )
        with store.transaction() as session:
            if receipt:
                session.update(receipt.model_copy(update={"reply": reply}))
            session.update(
                conversation.model_copy(update={"turns": (conversation.turns + [turn])[-12:]})
            )
        return reply

    def metadata(self, ctx: ToolContext) -> dict[str, Any]:
        context = ctx.context.model_dump(mode="json", exclude={"classification", "image_region"})
        if ctx.context.image_region:
            region = ctx.context.image_region
            context["image_region"] = {
                "x": region.x,
                "y": region.y,
                "width": region.width,
                "height": region.height,
            }
        context["classification_prepared"] = ctx.context.classification is not None
        result: dict[str, Any] = {"context": context}
        if ctx.project_id:
            project = ctx.project
            result["project"] = project.model_dump(mode="json", exclude={"structure_guide"})
            with self.services.store.transaction() as session:
                assets = session.list(Asset, project.id)
                decisions = {
                    d.annotation_id: d.verdict for d in session.list(ReviewDecision, project.id)
                }
                pending = [
                    item
                    for item in saved_reviews(session, project.id)
                    if decisions.get(item.annotation_id, "pending") == "pending"
                ]
                result["pending_reviews"] = {
                    "all": len(pending),
                    "annotation": sum(a.split != "validation" for a in pending),
                    "evaluation": sum(a.split == "validation" for a in pending),
                }
                result["dataset"] = {
                    "total_images": len(assets),
                    "images_available_for_batch_annotation": len(
                        candidates(session, project.id, user_id=ctx.user.id)
                    ),
                }
            result["roles"] = [
                str(role) for role in sorted(self.services.auth.roles(ctx.user, project.id))
            ]
            result["evaluation_sets"] = [
                {"id": item.id, "name": item.name, "cases": len(item.member_groups)}
                for item in self.services.store.list(EvaluationSet, project.id)
                if not item.archived
            ]
            result["models"] = list[JsonValue](
                [
                    model_summary(m)
                    for m in self.services.models.available(project.id, ctx.context.asset_id)
                ][:64]
            )
            if ctx.context.video:
                video = self.services.store.get(VideoAsset, ctx.context.video.video_id)
                result["viewer"] = "cvat"
                result["video"] = {
                    "id": video.id,
                    "name": video.name,
                    "width": video.width,
                    "height": video.height,
                    "frames": video.frames,
                    "revision": video.revision,
                }
            result["learners"] = list(
                [
                    {
                        "id": learner.id,
                        "name": learner.name,
                        "recipe": learner.recipe,
                        "evaluation_set_id": learner.evaluation_set_id,
                        "label_ids": list[JsonValue](learner.label_ids),
                        "inherit_targets": learner.inherit_targets,
                        "initial_model_id": learner.initial_model_id,
                    }
                    for learner in self.services.store.list(Learner, project.id)
                    if not learner.archived
                ][:32]
            )
            result["recent_jobs"] = [
                {"id": job.id, "kind": job.kind, "status": job.status}
                for job in self.services.store.list(Job, project.id)[-8:]
            ]
            if ctx.context.asset_id:
                asset = ctx.asset
                result["sample"] = {
                    "id": asset.id,
                    "name": asset.name,
                    "kind": asset.kind,
                    "shape": list[JsonValue](asset.spatial_shape),
                    "revision": asset.revision,
                }
        return result
