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

"""Resolve predefined annotation connections once, before any annotation runs."""

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from pydantic import JsonValue

from monailabel.core.errors import DomainError
from monailabel.providers.catalog.compatibility import base_model, gateway_model
from monailabel.providers.catalog.discovery import CatalogModel, discover
from monailabel.providers.catalog.services import SERVICES, HostedService, ServiceId
from monailabel.providers.vision import VisionProvider

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PresetSpec:
    key: str
    direct_service: ServiceId
    pattern: str
    reasoning_effort: str | None = None
    legacy_name: str | None = None

    def rank(self, model: str) -> tuple[int, int, int] | None:
        """Only standard, compatible releases are eligible, never specialized variants."""
        model = base_model(model)
        match = re.fullmatch(self.pattern, model)
        if not match:
            return None
        major, *minor = match.groups(default="0")
        return int(major), int(minor[0]) if minor else 0, model_tier(model)


def model_tier(identifier: str) -> int:
    # Gemini has several general-purpose models in a single generation.
    return {"carbon": 4, "neon": 3, "pro": 2, "flash": 1}.get(identifier.rsplit("-", 1)[-1], 0)


# Keep stored preset identities stable across version and provider changes.
DEFAULT_HOSTED_PRESET = "nvidia-astra"
HOSTED_PRESETS = (
    PresetSpec(
        DEFAULT_HOSTED_PRESET,
        "openai",
        r"gpt-(\d+)(?:\.(\d+))?-astra",
        "high",
        "GPT-6 Astra · NVIDIA gateway (paid)",
    ),
    PresetSpec("claude-fable", "anthropic", r"claude-fable-(\d+)(?:-(\d+))?"),
    PresetSpec("gemini-flash", "gemini", r"gemini-(\d+)(?:\.(\d+))?-(?:carbon|neon|pro|flash)"),
)

# A saved Opus connection remains selectable in its original project. It never
# becomes a Fable connection or gets provisioned for a new project.
LEGACY_OPUS = PresetSpec("nvidia-claude-opus-5", "anthropic", r"claude-opus-(5)")
SUPPORTED_PRESETS = (*HOSTED_PRESETS, LEGACY_OPUS)


@dataclass(frozen=True)
class PresetConnection:
    provider: VisionProvider
    config: dict[str, JsonValue]

    @property
    def name(self) -> str:
        identifier = base_model(gateway_model(str(self.config["model"])))
        if identifier.startswith("claude-fable-"):
            return "Claude Fable " + identifier.removeprefix("claude-fable-").replace("-", ".")
        if identifier.startswith("gpt-"):
            return "GPT-" + identifier[4:].removesuffix("-astra") + " Astra"
        return identifier.replace("-", " ").title()


def _available(identifier: ServiceId) -> dict[str, CatalogModel]:
    service = SERVICES[identifier]
    key = os.environ.get(service.token_env, "").strip()
    if not key:
        return {}
    try:
        return {model.id: model for model in discover(service, key).models}
    except DomainError as exc:
        log.warning("Could not discover %s annotation presets: %s", service.name, exc)
        return {}


def connection(service: HostedService, model: CatalogModel) -> PresetConnection:
    config: dict[str, JsonValue] = {
        "url": model.url,
        "model": model.id,
        "token_env": service.token_env,
        "timeout": 180,
        "max_output_tokens": 16384,
    }
    if model.provider == "openai-chat-polygons":
        config["max_tokens_field"] = service.max_tokens_field
    return PresetConnection(model.provider, config)


def resolve_presets(
    specs: tuple[PresetSpec, ...] = HOSTED_PRESETS,
) -> dict[str, PresetConnection]:
    services: list[ServiceId] = ["nvidia", *sorted({spec.direct_service for spec in specs})]
    with ThreadPoolExecutor(max_workers=4) as pool:
        catalogs = dict(zip(services, pool.map(_available, services), strict=True))
    resolved = {}
    for spec in specs:
        choices = []
        providers: tuple[ServiceId, ...] = ("nvidia", spec.direct_service)
        for service_id in providers:
            gateway = service_id == "nvidia"
            for model in catalogs[service_id].values():
                identifier = gateway_model(model.id) if gateway else model.id
                rank = spec.rank(identifier)
                if rank is None:
                    continue
                # Prefer the gateway for the same release, then its stable alias.
                alias = base_model(identifier) == identifier
                priority = (rank, gateway, alias, model.id == identifier, identifier)
                choices.append((priority, service_id, model))
        if not choices:
            continue
        _, service_id, model = max(choices, key=lambda choice: choice[0])
        selected = connection(SERVICES[service_id], model)
        if spec.reasoning_effort:
            selected.config["reasoning_effort"] = spec.reasoning_effort
        resolved[spec.key] = selected
    return resolved
