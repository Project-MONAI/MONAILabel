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

"""Tool calling through native OpenAI/Claude APIs or compatible Chat Completions."""

import hashlib
import json
import logging
import os
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import ValidationError

from monailabel.core.chat import ChatMessage, ToolCall, ToolDefinition
from monailabel.core.errors import DomainError

from .config import CoordinatorConfig
from .responses import parse_response, response_payload

logger = logging.getLogger(__name__)

# Current Claude models reject forced tool choice, so the requirement is stated instead.
TOOL_REQUIRED = "A tool call is required for this step. Call one available tool now."
THINKING = {"thinking", "redacted_thinking"}


class Unavailable(DomainError):
    """The coordinator could not answer; a transient failure may pass on retry."""

    def __init__(self, message: str, *, transient: bool = False):
        super().__init__(message, code="coordinator_unavailable", status=503)
        self.transient = transient


class HttpChat:
    def __init__(
        self,
        config: CoordinatorConfig,
        *,
        key: Callable[[], str | None] | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.config = config
        self.key = key or self._environment_key
        self.transport = transport

    def _environment_key(self) -> str | None:
        name = self.config.credential_env
        value = os.environ.get(name) if name else None
        if name and not value:
            raise DomainError(
                f"Coordinator credential is missing. Set {name} and restart MONAI Label.",
                code="coordinator_unavailable",
                status=503,
            )
        return value

    def complete(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
        *,
        require_tool: bool = False,
    ) -> ChatMessage:
        key = self.key()
        native = self.config.provider == "anthropic"
        responses = self.config.provider == "openai"
        omitted = 0
        if native:
            payload, omitted = self._claude(messages, tools)
            if omitted:
                logger.info(
                    "Coordinator model=%s left out %s earlier reasoning block(s): the "
                    "instructions, tools or earlier messages changed after they were produced",
                    self.config.model_name,
                    omitted,
                )
        elif responses:
            payload = response_payload(self.config, messages, tools)
        else:
            payload = self._openai(messages, tools)
        if require_tool:
            if not tools:
                raise DomainError("A required tool call needs at least one available tool.")
            if not native:
                payload["tool_choice"] = "required"
            if (
                self.config.provider == "local"
                and self.config.variant == "4b"
                and self.config.thinking is None
            ):
                # Workflow discovery only selects a skill. Nano can spend its
                # entire budget reasoning here; the required-tool decoder then
                # returns HTTP 500 because there is no final tool content.
                # Keep reasoning for the subsequent action and honor overrides.
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Content-Type": "application/json"}
        if native:
            headers["anthropic-version"] = "2023-06-01"
            if key:
                headers["x-api-key"] = key
        elif key:
            headers["Authorization"] = f"Bearer {key}"
        path = "/messages" if native else "/responses" if responses else "/chat/completions"
        url = self.config.endpoint + path
        try:
            with httpx.Client(
                timeout=self.config.timeout, transport=self.transport, follow_redirects=False
            ) as client:
                response = client.post(url, json=payload, headers=headers)
                reset = False
                if native and self._stale_thinking(response):
                    # The API tied this reasoning to another request although its recorded
                    # context matched. Resend once without it, as the API's diagnostic directs.
                    stripped = self._claude(messages, tools, thinking=False)[0]["messages"]
                    reset = stripped != payload["messages"]
                    if reset:
                        logger.warning(
                            "Coordinator model=%s earlier reasoning was rejected as bound to "
                            "another conversation; resent once without it",
                            self.config.model_name,
                        )
                        payload["messages"] = stripped
                        response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                if len(response.content) > 2_000_000:
                    raise ValueError("Response is too large")
                result = response.json()
            reason = (
                result.get("stop_reason")
                if native
                else (result.get("incomplete_details") or {}).get("reason", result.get("status"))
                if responses
                else result.get("choices", [{}])[0].get("finish_reason")
            )
            usage = result.get("usage") or {}
            # Log only accounting metadata, never prompts, responses or credentials.
            token_usage = {
                name: value
                for name, value in usage.items()
                if name in {"prompt_tokens", "completion_tokens", "input_tokens", "output_tokens"}
                and isinstance(value, int)
            }
            logger.info(
                "Coordinator model=%s finish_reason=%s tokens=%s",
                self.config.model_name,
                reason,
                token_usage,
            )
            if reason in {"length", "max_tokens", "max_output_tokens"}:
                logger.warning(
                    "Coordinator response token limit: model=%s finish_reason=%s tokens=%s",
                    self.config.model_name,
                    reason,
                    token_usage,
                )
                raise DomainError(
                    "Coordinator reached its response token limit before finishing a tool call. "
                    "No tool from this response was executed. Try a shorter request or "
                    "increase the coordinator output budget; server logs record token usage.",
                    code="coordinator_invalid_response",
                    status=502,
                )
            if native:
                parsed = self._parse_claude(
                    result,
                    reset,
                    context=self._context(payload["system"], payload["tools"], payload["messages"]),
                    omitted=omitted,
                )
                if require_tool and not parsed.tool_calls and messages[-1].content != TOOL_REQUIRED:
                    # Automatic tool choice does not guarantee a call: ask once more.
                    return self.complete(
                        [*messages, ChatMessage(role="user", content=TOOL_REQUIRED)],
                        tools,
                        require_tool=True,
                    )
            elif responses:
                parsed = parse_response(result)
            else:
                parsed = self._parse_openai(result)
            if require_tool and not parsed.tool_calls:
                raise ValueError("The coordinator omitted its required tool call.")
            return parsed
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            logger.warning(
                "Coordinator request failed: provider=%s model=%s http_status=%s",
                self.config.provider,
                self.config.model_name,
                status,
            )
            guidance = (
                "The model service failed while processing the request. "
                "Check its health and runtime logs, then retry."
                if status >= 500
                else "Check its model, API base URL, credentials and tool-calling support."
            )
            exhausted = False
            if status == 429:
                # Inspect only known error codes; upstream messages may contain private data.
                try:
                    detail = error.response.json().get("error") or {}
                    exhausted = detail.get("type") == "insufficient_quota" or detail.get(
                        "code"
                    ) in {"insufficient_quota", "credit_balance_exhausted"}
                except (ValueError, AttributeError, TypeError):
                    exhausted = False
                guidance = (
                    "The API account has insufficient credit or quota. Check provider billing "
                    "and spending limits, then restart MONAI Label."
                    if exhausted
                    else "The API rate limit was reached. Wait before retrying."
                )
            if status in {400, 413} and self._context_overflow(error.response):
                raise DomainError(
                    "This conversation is too long for the assistant's model. Start a new "
                    "conversation, or ask a narrower question.",
                    code="coordinator_context_limit",
                    status=422,
                ) from None
            raise Unavailable(
                f"Coordinator endpoint returned HTTP {status}. {guidance}",
                transient=status >= 500 or (status == 429 and not exhausted),
            ) from None
        except httpx.HTTPError:
            raise Unavailable(
                "Cannot reach the coordinator. Check its runtime or hosted endpoint.",
                transient=True,
            ) from None
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, ValidationError):
            raise DomainError(
                "Coordinator returned an incomplete or invalid tool-call response. "
                "No tool from this response was executed.",
                code="coordinator_invalid_response",
                status=502,
            ) from None

    def _openai(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> dict[str, Any]:
        wire = []
        for message in messages:
            item: dict[str, Any] = {"role": message.role, "content": message.content}
            if message.tool_calls:
                item["tool_calls"] = message.metadata.get("openai_tool_calls") or [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in message.tool_calls
                ]
            if message.tool_call_id:
                item["tool_call_id"] = message.tool_call_id
            wire.append(item)
        result: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": wire,
            "tools": [{"type": "function", "function": tool.model_dump()} for tool in tools],
            "tool_choice": "auto",
            "max_completion_tokens": self.config.max_tokens,
        }
        if self.config.provider == "local":
            result.update(temperature=0, chat_template_kwargs={"enable_thinking": True})
        if self.config.temperature is not None:
            result["temperature"] = self.config.temperature
        if self.config.thinking is not None:
            result["chat_template_kwargs"] = {"enable_thinking": self.config.thinking}
        if self.config.provider == "local" and self.config.variant == "9b":
            # Nano v2 selects reasoning through its documented system directive.
            wire[0]["content"] += "\n/no_think" if self.config.thinking is False else "\n/think"
        return result

    def _parse_openai(self, result: dict[str, Any]) -> ChatMessage:
        choice = result["choices"][0]
        if choice.get("finish_reason") not in {"stop", "tool_calls"}:
            raise ValueError("Unfinished response")
        message = choice["message"]
        calls = message.get("tool_calls") or []
        if any(call.get("type") != "function" for call in calls):
            raise ValueError("Unsupported tool type")
        content = message.get("content") or ""
        if self.config.variant == "9b" and "</think>" in content:
            content = content.split("</think>", 1)[1].strip()
        return ChatMessage(
            role="assistant",
            content=content,
            tool_calls=[
                ToolCall(
                    id=call["id"],
                    name=call["function"]["name"],
                    # Some servers send "" for a tool that takes no arguments.
                    arguments=json.loads(call["function"]["arguments"] or "{}"),
                )
                for call in calls
            ],
            metadata={"openai_tool_calls": calls} if calls else {},
        )

    @staticmethod
    def _error_text(response: httpx.Response) -> str:
        """Upstream error text for classification only; it is never logged or shown."""
        try:
            body = response.json()
            detail = body.get("error", body)
            if isinstance(detail, dict):
                detail = f"{detail.get('message')} {detail.get('code')}"
            return detail.casefold() if isinstance(detail, str) else ""
        except (ValueError, AttributeError):
            return ""

    @classmethod
    def _context_overflow(cls, response: httpx.Response) -> bool:
        text = cls._error_text(response)
        return any(
            phrase in text
            for phrase in (
                "context length",
                "context window",
                "context_length_exceeded",
                "prompt is too long",
                "input tokens",
                "token count",
                "too many tokens",
            )
        )

    @classmethod
    def _stale_thinking(cls, response: httpx.Response) -> bool:
        text = cls._error_text(response) if response.status_code == 400 else ""
        return "signature" in text and "thinking" in text

    @staticmethod
    def _context(system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> str:
        """Identify what Claude ties new reasoning to: instructions, tool set and prior messages.

        Tools form a set keyed by name and JSON key order carries no meaning. Reasoning sent
        in those messages is included, so a block is replayed only beside the blocks that
        were present when it was produced.
        """
        canonical = json.dumps(
            [system, sorted(tools, key=lambda tool: str(tool["name"])), messages],
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    def _claude(
        self, messages: list[ChatMessage], tools: list[ToolDefinition], *, thinking: bool = True
    ) -> tuple[dict[str, Any], int]:
        """Build the request, and count reasoning blocks left out for a changed context."""
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        declared = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]
        wire: list[dict[str, Any]] = []
        omitted = 0
        # Reasoning removed by an earlier recovery must stay out of later requests.
        reset = max(
            (i for i, m in enumerate(messages) if m.metadata.get("claude_thinking_reset")),
            default=-1,
        )
        for index, message in enumerate(messages):
            if message.role == "system":
                continue
            role = "user" if message.role == "tool" else message.role
            blocks: list[dict[str, Any]] = []
            if message.role == "tool":
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id,
                        "content": message.content,
                    }
                )
            elif message.metadata.get("claude_content"):
                replayed: Any = message.metadata["claude_content"]
                reasoning = sum(block["type"] in THINKING for block in replayed)
                keep = thinking and index >= reset
                if (
                    keep
                    and reasoning
                    and message.metadata.get("claude_context")
                    != self._context(system, declared, wire)
                ):
                    # Loading a skill changes the tool list, and Claude rejects reasoning
                    # replayed under other instructions, tools or earlier messages. Leave
                    # it out before sending; the text and tool calls stay exactly as received.
                    keep = False
                    omitted += reasoning
                blocks = [block for block in replayed if keep or block["type"] not in THINKING]
            else:
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                blocks.extend(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                    for call in message.tool_calls
                )
            if wire and wire[-1]["role"] == role:
                wire[-1]["content"].extend(blocks)
            else:
                wire.append({"role": role, "content": blocks})
        result: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": system,
            "messages": wire,
            "tools": declared,
        }
        if tools:
            # The coordinator executes one tool per response.
            result["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        return result, omitted

    @staticmethod
    def _parse_claude(
        result: dict[str, Any], reset: bool = False, *, context: str = "", omitted: int = 0
    ) -> ChatMessage:
        if result.get("stop_reason") not in {"end_turn", "tool_use"}:
            raise ValueError("Unfinished response")
        blocks = result["content"]
        return ChatMessage(
            role="assistant",
            content="\n".join(b["text"] for b in blocks if b["type"] == "text"),
            tool_calls=[
                ToolCall(id=b["id"], name=b["name"], arguments=b["input"])
                for b in blocks
                if b["type"] == "tool_use"
            ],
            # claude_context identifies the request these blocks answer. The two counters
            # tell a planned omission from the recovery after a rejected request.
            metadata={"claude_content": blocks, "claude_context": context}
            | ({"claude_thinking_omitted": omitted} if omitted else {})
            | ({"claude_thinking_reset": True} if reset else {}),
        )
