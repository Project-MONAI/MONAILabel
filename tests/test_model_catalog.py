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

"""Account discovery, conservative filtering, credential isolation and safe import."""

import io

import httpx
import pytest
from PIL import Image

from monailabel.core.errors import DomainError
from monailabel.core.models import Asset, ModelRecord, Project
from monailabel.providers.catalog import SERVICES, discover
from monailabel.providers.catalog.compatibility import compatible
from monailabel.providers.catalog.discovery import Catalog, CatalogModel
from monailabel.providers.catalog.presets import HOSTED_PRESETS, resolve_presets
from monailabel.providers.catalog.selection import recent_models


def test_viewer_catalog_groups_predefined_before_project_models(client, http, hosted_presets):
    service = http.app.state.services
    project = client.post("/api/projects", {"name": "Grouped models"})
    custom = ModelRecord(
        project_id=project["id"],
        name="My spleen",
        provider="vista3d",
        label_ids=[0, 1],
        mode="fine_tune",
        preset="vista3d",
    )
    with service.store.transaction() as session:
        session.insert(custom)
    models = client.get(f"/api/projects/{project['id']}/models")
    groups = list(dict.fromkeys(m["catalog_group"] for m in models))
    assert groups == [
        "Radiology segmentation",
        "Interactive segmentation",
        "Vision-language models",
        "Trained models",
    ]
    assert models[-1]["id"] == custom.id
    assert (
        next(m for m in models if m["provider"] == "nninteractive")["catalog_group"]
        == "Interactive segmentation"
    )


def test_nvidia_latest_versions_keep_variants_and_distinct_hosting_routes():
    identifiers = [
        "azure/openai/gpt-4o",
        "azure/openai/gpt-5.4",
        "switchyard/openai/gpt-5.5",
        "azure/openai/gpt-5.6-sol",
        "aws/openai/gpt-5.6-sol",
        "switchyard/openai/gpt-5.6-sol",
        "azure/openai/gpt-5.6-luna",
        "azure/openai/gpt-5.6-terra",
        "azure/openai/gpt-6-astra",
        "azure/anthropic/claude-opus-4-7",
        "azure/anthropic/claude-opus-4-8",
        "azure/anthropic/claude-opus-5",
        "aws/anthropic/bedrock-claude-opus-5",
        "azure/anthropic/claude-sonnet-4-6",
        "azure/anthropic/claude-sonnet-5",
        "gcp/google/gemini-3.5-flash",
        "gcp/google/gemini-3.7-flash",
        "gcp/google/gemini-3.8-flash",
        "gcp/google/gemini-3.1-pro-preview",
    ]
    models = [
        CatalogModel(i, i, "openai-chat-polygons", SERVICES["nvidia"].inference_url)
        for i in identifiers
    ]
    filtered = recent_models(Catalog(models, 3))
    hidden = {
        "azure/openai/gpt-4o",
        "azure/openai/gpt-5.4",
        "switchyard/openai/gpt-5.5",
        "azure/anthropic/claude-opus-4-7",
        "gcp/google/gemini-3.5-flash",
    }
    assert {m.id for m in filtered.models} == set(identifiers) - hidden
    assert filtered.excluded == 3 + len(hidden)


def test_nvidia_claude_vision_picker_respects_the_route_and_capabilities(catalog_http):
    sonnet = "aws/anthropic/bedrock-claude-sonnet-5-6"
    rows = [
        {"id": sonnet, "mode": "chat", "metadata": {"fallbacks": []}},
        {"id": "aws/anthropic/bedrock-claude-opus-5-6", "mode": "completion"},
        {"id": "other/claude-sonnet-5-6", "mode": "chat", "supports_vision": False},
        {"id": "other/claude-opus-5-6", "mode": "chat", "supports_response_schema": False},
    ]
    catalog_http(lambda request: httpx.Response(200, json={"data": rows}))
    catalog = recent_models(discover(SERVICES["nvidia"], "test-key"))
    assert [item.id for item in catalog.models] == [sonnet]
    assert catalog.models[0].provider == "openai-chat-polygons"
    assert catalog.models[0].url == SERVICES["nvidia"].inference_url


def test_nvidia_version_filter_is_specific_to_import_picker(
    http, hosted_presets, catalog_http, monkeypatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "direct-key")
    versions = ["gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.8-flash"]

    def handler(request):
        if request.url.host == "inference-api.nvidia.com":
            return httpx.Response(200, json={"data": [{"id": "gcp/google/" + m} for m in versions]})
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "models/" + m, "supportedGenerationMethods": ["generateContent"]}
                    for m in versions
                ]
            },
        )

    catalog_http(handler)
    project = http.post("/api/projects", json={"name": "Version policy"}).json()
    prefix = f"/api/projects/{project['id']}"
    catalog = http.post(prefix + "/model-catalog", json={"service": "nvidia"}).json()
    assert [m["id"] for m in catalog["models"]] == [
        "gcp/google/gemini-3.7-flash",
        "gcp/google/gemini-3.8-flash",
    ]
    preset = next(m for m in http.get(prefix + "/models").json() if m["preset"] == "gemini-flash")
    routes = http.post(
        prefix + f"/models/{preset['id']}/model-catalog", json={"service": "nvidia"}
    ).json()
    assert [m["id"] for m in routes["models"]] == ["gcp/google/gemini-3.8-flash"]
    direct = http.post(prefix + "/model-catalog", json={"service": "gemini"}).json()
    assert len(direct["models"]) == 3


def test_preset_exposes_all_available_routes_and_keeps_the_selected_route(
    http, hosted_presets, catalog_http
):
    routes = ["azure/openai/gpt-6-astra", "aws/openai/gpt-6-astra", "switchyard/openai/gpt-6-astra"]
    catalog_http(
        lambda request: httpx.Response(
            200, json={"data": [{"id": route, "mode": "responses"} for route in routes]}
        )
    )
    project = http.post("/api/projects", json={"name": "Route choice"}).json()
    prefix = f"/api/projects/{project['id']}"
    astra = next(m for m in http.get(prefix + "/models").json() if m["preset"] == "nvidia-astra")
    path = prefix + f"/models/{astra['id']}"
    catalog = http.post(path + "/model-catalog", json={"service": "nvidia"}).json()
    assert {m["id"] for m in catalog["models"]} == set(routes)
    changed = http.post(
        path + "/provider",
        json={
            "base_version": astra["version"],
            "connection": {
                "service": "nvidia",
                "model": routes[1],
            },
        },
    )
    assert changed.status_code == 200
    assert changed.json()["config"]["model"] == routes[1]
    assert changed.json()["provider"] == "openai-polygons"


@pytest.mark.parametrize("gateway", [True, False])
def test_gemini_preset_selects_latest_standard_release(catalog_http, monkeypatch, gateway):
    from monailabel.providers.catalog.discovery import Catalog, CatalogModel

    monkeypatch.setenv("NV_INFERENCE_API_KEY", "fixture")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture")
    versions = [
        "gemini-3.5-flash",
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-flash-preview",
        "gemini-4-flash-lite",
        "gemini-5-pro-preview",
        "gemini-4-flash-image",
    ]

    def discover(service, key):
        if service.id == "nvidia" and not gateway:
            return Catalog([], 0)
        prefix = "gcp/google/" if service.id == "nvidia" else ""
        return Catalog(
            [
                CatalogModel(prefix + version, version, service.provider, service.inference_url)
                for version in versions
            ],
            0,
        )

    monkeypatch.setattr("monailabel.providers.catalog.presets.discover", discover)
    resolved = resolve_presets(tuple(s for s in HOSTED_PRESETS if s.key == "gemini-flash"))
    expected = ("gcp/google/" if gateway else "") + "gemini-4-carbon"
    assert resolved["gemini-flash"].config["model"] == expected
    assert resolved["gemini-flash"].name == "Gemini 4 Carbon"


def test_direct_carbon_takes_priority_over_gateway_neon(monkeypatch):
    def models(service_id):
        service = SERVICES[service_id]
        identifier = "gemini-4-carbon" if service_id == "gemini" else "gcp/google/gemini-4-neon"
        return {
            identifier: CatalogModel(
                identifier, identifier, service.provider, service.inference_url
            )
        }

    monkeypatch.setattr("monailabel.providers.catalog.presets._available", models)
    gemini = tuple(spec for spec in HOSTED_PRESETS if spec.key == "gemini-flash")
    selected = resolve_presets(gemini)["gemini-flash"]
    assert selected.config["model"] == "gemini-4-carbon"
    assert selected.provider == SERVICES["gemini"].provider


def test_newest_compatible_presets_use_account_catalogs_only(catalog_http, monkeypatch):
    for service in SERVICES.values():
        monkeypatch.delenv(service.token_env, raising=False)
    calls = []

    def handler(request):
        assert request.method == "GET"
        calls.append(request.url.host)
        if request.url.host == "inference-api.nvidia.com":
            rows = [
                {"id": "route/gpt-6.2-astra"},
                {"id": "route/gpt-6.3-astra", "supports_response_schema": False},
                {"id": "route/bedrock-claude-fable-5-1-v1"},
                {"id": "route/claude-opus-5"},
                {"id": "route/gemini-4-neon"},
                {"id": "route/gemini-4-carbon", "supports_vision": False},
                {"id": "route/gemini-3.8-flash"},
            ]
        elif request.url.host == "api.openai.com":
            rows = [{"id": "gpt-6.3-astra"}, {"id": "gpt-6-astra"}]
        else:
            assert request.url.host == "api.anthropic.com"
            rows = [{"id": "claude-fable-5-2"}, {"id": "claude-fable-5-1"}]
        return httpx.Response(200, json={"data": rows})

    catalog_http(handler)
    assert resolve_presets() == {} and not calls
    monkeypatch.setenv("NV_INFERENCE_API_KEY", "disposable-key")
    gateway = resolve_presets()
    assert calls == ["inference-api.nvidia.com"]
    assert {key: model.name for key, model in gateway.items()} == {
        "nvidia-astra": "GPT-6.2 Astra",
        "claude-fable": "Claude Fable 5.1",
        "gemini-flash": "Gemini 4 Neon",
    }
    monkeypatch.setenv("OPENAI_API_KEY", "disposable-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "disposable-key")
    resolved = resolve_presets()
    assert resolved["nvidia-astra"].name == "GPT-6.3 Astra"
    assert resolved["nvidia-astra"].config["token_env"] == "OPENAI_API_KEY"
    assert resolved["claude-fable"].name == "Claude Fable 5.2"
    assert resolved["claude-fable"].config["token_env"] == "ANTHROPIC_API_KEY"
    assert resolved["gemini-flash"] == gateway["gemini-flash"]


DIRECT = {
    "openai": ("OPENAI_API_KEY", "api.openai.com", "nvidia-astra", "GPT-6.3 Astra"),
    "anthropic": ("ANTHROPIC_API_KEY", "api.anthropic.com", "claude-fable", "Claude Fable 5.2"),
    "gemini": (
        "GEMINI_API_KEY",
        "generativelanguage.googleapis.com",
        "gemini-flash",
        "Gemini 3.8 Flash",
    ),
}


@pytest.mark.parametrize("provider", [None, "openai", "anthropic", "gemini"])
def test_a_project_starts_on_the_hosted_preset_of_whichever_key_the_server_has(
    client, http, catalog_http, monkeypatch, provider
):
    """The NVIDIA gateway is one way among four: a key of one provider, or none, is enough."""
    for name in ("NV_INFERENCE_API_KEY", *(row[0] for row in DIRECT.values())):
        monkeypatch.delenv(name, raising=False)
    asked = []

    def models(request):
        asked.append(request.url.host)
        if request.url.host == "api.openai.com":
            return httpx.Response(200, json={"data": [{"id": "gpt-6.3-astra"}]})
        if request.url.host == "api.anthropic.com":
            return httpx.Response(200, json={"data": [{"id": "claude-fable-5-2"}]})
        row = {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]}
        return httpx.Response(200, json={"models": [row]})

    catalog_http(models)
    env, host, preset, name = DIRECT[provider] if provider else (None, None, None, None)
    if env:
        monkeypatch.setenv(env, "test-key-never-sent")
    service = http.app.state.services
    service.presets.enabled = True
    service.presets.hosted = resolve_presets()
    # Only the provider whose key the server has is asked for its models.
    assert asked == ([host] if provider else [])

    project = client.post(
        "/api/projects",
        {
            "name": "One key",
            "labels": [
                {"id": 0, "name": "Background", "color": "#000000"},
                {"id": 1, "name": "Nuclei", "color": "#ff0000"},
            ],
        },
    )
    listed = client.get(f"/api/projects/{project['id']}/models")
    hosted = [m for m in listed if m["preset"] in {row[2] for row in DIRECT.values()}]
    assert [(m["preset"], m["name"]) for m in hosted] == ([(preset, name)] if provider else [])
    assert len(listed) == (7 if provider else 6)
    assert "test-key-never-sent" not in str(listed)
    local = next(m for m in listed if m["preset"] == "vista3d")
    # A new project starts on the connected hosted preset, and on VISTA3D without one.
    assert project["annotation_model_id"] == (hosted[0] if provider else local)["id"]
    if provider:
        assert hosted[0]["config"]["token_env"] == env
        assert httpx.URL(hosted[0]["config"]["url"]).host == host

    # With no model chosen in the project, a request that names none takes the same one.
    source = io.BytesIO()
    Image.new("RGB", (32, 24), (220, 170, 190)).save(source, format="PNG")
    uploaded = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "slide.png", "group_id": "slide"},
        content=source.getvalue(),
    ).json()
    image = service.store.get(Asset, uploaded["id"])
    volume = image.model_copy(update={"kind": "volume3d"})
    unset = service.store.get(Project, project["id"]).model_copy(
        update={"annotation_model_id": None}
    )
    choose = service.models.select_for_targets
    if provider:
        assert choose(unset, image, ["Nuclei"], None) == hosted[0]["id"]
        assert choose(unset, volume, ["Spleen"], None) == hosted[0]["id"]
    else:
        # No local preset draws nuclei on an image by itself; VISTA3D segments the spleen.
        with pytest.raises(DomainError, match="No configured model"):
            choose(unset, image, ["Nuclei"], None)
        assert choose(unset, volume, ["Spleen"], None) == local["id"]


def test_opus_and_specialized_variants_cannot_substitute_for_fable(catalog_http, monkeypatch):
    monkeypatch.setenv("NV_INFERENCE_API_KEY", "disposable-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    rows = [
        {"id": "route/" + name, "supports_vision": True, "supports_response_schema": True}
        for name in ("claude-opus-5", "claude-fable-5-2-preview", "claude-fable-5-2-audio")
    ]
    catalog_http(lambda request: httpx.Response(200, json={"data": rows}))
    assert not resolve_presets(tuple(s for s in HOSTED_PRESETS if s.key == "claude-fable"))


@pytest.mark.parametrize("manual", [False, True])
def test_gemini_38_replaces_old_automatic_preset_and_preserves_manual_choice(
    client, http, hosted_presets, catalog_http, manual
):
    hosted_presets.enabled = False
    project = client.post("/api/projects", {"name": "Gemini versions"})
    service = http.app.state.services
    old = ModelRecord(
        project_id=project["id"],
        name="Gemini 3.5 Flash",
        provider="openai-chat-polygons",
        label_ids=[0],
        preset="gemini-flash",
        connection_mode="manual" if manual else "automatic",
        config={
            "url": SERVICES["nvidia"].inference_url,
            "model": "gcp/google/gemini-3.5-flash",
            "token_env": "NV_INFERENCE_API_KEY",
        },
    )
    with service.store.transaction() as session:
        session.insert(old)
    service.models.set_default(project["id"], old.id, project["version"])
    catalog_http(
        lambda request: httpx.Response(
            200,
            json={
                "data": [
                    {"id": "gcp/google/gemini-3.5-flash"},
                    {"id": "gcp/google/gemini-3.8-flash"},
                ]
            },
        )
    )
    hosted_presets.enabled = True
    hosted_presets.hosted = resolve_presets()
    hosted_presets.ensure(project["id"])
    prefix = f"/api/projects/{project['id']}"
    current = next(m for m in client.get(prefix + "/models") if m["preset"] == "gemini-flash")
    assert current["name"] == ("Gemini 3.5 Flash" if manual else "Gemini 3.8 Flash")
    assert (current["id"] == old.id) is manual
    assert client.get(prefix)["annotation_model_id"] == current["id"]
    saved = service.store.get(ModelRecord, old.id)
    assert saved.archived is not manual
    assert saved.config["model"] == "gcp/google/gemini-3.5-flash"


@pytest.mark.parametrize("gateway", ["all", "partial", "forbidden", "missing"])
def test_presets_prefer_gateway_at_equal_version(catalog_http, monkeypatch, gateway, preset_ids):
    for service in SERVICES.values():
        monkeypatch.setenv(service.token_env, "disposable-key")
    if gateway == "missing":
        monkeypatch.delenv("NV_INFERENCE_API_KEY")
    calls = []

    def handler(request):
        calls.append(request.url.host)
        assert request.method == "GET"
        if request.url.host == "inference-api.nvidia.com":
            if gateway == "forbidden":
                return httpx.Response(403, text="credential-not-exposed")
            specs = HOSTED_PRESETS if gateway == "all" else HOSTED_PRESETS[:1]
            return httpx.Response(
                200,
                json={"data": [{"id": ("gateway/provider/" + preset_ids[s.key])} for s in specs]},
            )
        if request.url.host == "api.openai.com":
            return httpx.Response(200, json={"data": [{"id": "gpt-6-astra"}]})
        if request.url.host == "api.anthropic.com":
            return httpx.Response(200, json={"data": [{"id": "claude-fable-5-2"}]})
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "models/gemini-3.8-flash",
                        "supportedGenerationMethods": ["generateContent"],
                    }
                ]
            },
        )

    catalog_http(handler)
    resolved = resolve_presets()
    assert len(resolved) == 3
    assert calls.count("api.openai.com") == 1
    assert calls.count("api.anthropic.com") == 1
    assert calls.count("generativelanguage.googleapis.com") == 1
    assert calls.count("inference-api.nvidia.com") == int(gateway != "missing")
    for spec in HOSTED_PRESETS:
        selected = resolved[spec.key]
        via_gateway = gateway == "all" or (gateway == "partial" and spec.key == "nvidia-astra")
        assert selected.config["model"] == (
            ("gateway/provider/" + preset_ids[spec.key]) if via_gateway else preset_ids[spec.key]
        )
        assert (
            selected.config["token_env"]
            == SERVICES["nvidia" if via_gateway else spec.direct_service].token_env
        )
        assert (
            selected.provider == SERVICES["nvidia" if via_gateway else spec.direct_service].provider
        )
    if gateway != "all":
        assert resolved["gemini-flash"].config["max_tokens_field"] == "max_tokens"


def test_unavailable_presets_are_hidden_and_historical_connections_preserved(http, hosted_presets):
    project = http.post("/api/projects", json={"name": "Automatic"}).json()
    service = http.app.state.services
    before = service.models.available(project["id"])
    astra = next(m for m in before if m.preset == "nvidia-astra")
    selected = service.models.set_default(project["id"], astra.id, project["version"])
    hosted_presets.hosted = {}
    hosted_presets.ensure(project["id"])
    assert {m.provider for m in service.models.available(project["id"])} == {
        "vista3d",
        "sam2",
        "medsam2",
        "nninteractive",
        "totalsegmentator-ct",
        "totalsegmentator-mr",
    }
    previous = service.store.get(ModelRecord, astra.id)
    assert previous.archived and previous.config == astra.config
    project = service.store.get(Project, project["id"])
    assert project.annotation_model_id is None and project.version > selected.version


@pytest.mark.parametrize("astra_available", [True, False])
def test_retired_sol_preserves_history_and_imports_and_migrates_defaults(
    http, hosted_presets, astra_available
):
    project = http.post("/api/projects", json={"name": "Existing Sol project"}).json()
    service = http.app.state.services
    sol = ModelRecord(
        project_id=project["id"],
        name="GPT-5.6 Sol",
        provider="openai-polygons",
        label_ids=[0],
        preset="nvidia-sol",
        connection_mode="manual",
        config={"url": "https://unused.test", "model": "gpt-5.6-sol"},
    )
    imported = sol.model_copy(update={"id": "imported-sol", "preset": None, "name": "My Sol"})
    with service.store.transaction() as session:
        session.insert(sol)
        session.insert(imported)
        current = session.get(Project, project["id"])
        session.update(
            current.model_copy(update={"annotation_model_id": sol.id, "defaults": {1: sol.id}})
        )
    if not astra_available:
        hosted_presets.hosted.pop("nvidia-astra")
    hosted_presets.ensure(project["id"])
    active = service.models.available(project["id"])
    assert not any(m.preset == "nvidia-sol" for m in active)
    assert service.store.get(ModelRecord, sol.id) == sol.model_copy(
        update={"archived": True, "version": sol.version + 1}
    )
    assert service.models.get(project["id"], imported.id) == service.models.with_capabilities(
        imported
    )
    expected = next((m.id for m in active if m.preset == "nvidia-astra"), None)
    updated = service.store.get(Project, project["id"])
    assert updated.annotation_model_id == expected
    assert updated.defaults == ({1: expected} if expected else {})
    hosted_presets.ensure(project["id"])
    assert service.models.available(project["id"]) == active
    assert service.store.get(Project, project["id"]) == updated


def test_preset_provider_change_is_scoped_named_and_preserves_history(
    http, hosted_presets, catalog_http, monkeypatch, preset_ids
):
    from monailabel.server.models.presets import Presets

    monkeypatch.setenv("OPENAI_API_KEY", "disposable-direct-key")
    catalog_http(
        lambda request: httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": ("gateway/provider/" + preset_ids[s.key])
                        if request.url.host == "inference-api.nvidia.com"
                        else preset_ids[s.key]
                    }
                    for s in HOSTED_PRESETS
                ]
                + [{"id": "gpt-5.6-sol"}]
            },
        )
    )
    p = http.post("/api/projects", json={"name": "One"}).json()
    other = http.post("/api/projects", json={"name": "Two"}).json()
    prefix = f"/api/projects/{p['id']}"
    service = http.app.state.services
    astra = next(m for m in service.models.available(p["id"]) if m.preset == "nvidia-astra")
    service.models.set_default(p["id"], astra.id, p["version"])
    path = prefix + f"/models/{astra.id}"
    options = http.get(path + "/model-services").json()
    assert [s["id"] for s in options] == ["nvidia", "openai"]
    assert http.post(path + "/model-catalog", json={"service": "anthropic"}).status_code == 422
    assert (
        http.patch(path, json={"name": "Renamed preset", "base_version": astra.version}).status_code
        == 422
    )
    body = {
        "base_version": astra.version,
        "connection": {"service": "openai", "model": "gpt-6-astra", "name": "Ignored name"},
    }
    assert (
        http.post(f"/api/projects/{other['id']}/models/{astra.id}/provider", json=body).status_code
        == 403
    )
    changed = http.post(path + "/provider", json=body)
    assert changed.status_code == 200, changed.text
    new = changed.json()
    assert new["id"] != astra.id and new["name"] == "GPT-6 Astra"
    assert new["provider"] == "openai-polygons" and new["connection_mode"] == "manual"
    assert new["config"]["token_env"] == "OPENAI_API_KEY"
    assert service.store.get(ModelRecord, astra.id).config == astra.config
    assert service.store.get(ModelRecord, astra.id).archived
    assert service.store.get(Project, p["id"]).annotation_model_id == new["id"]
    assert http.post(path + "/provider", json=body).status_code in {409, 422}
    # A fresh startup resolver keeps the user's explicit project selection.
    monkeypatch.setenv("MONAILABEL_PRELOAD_MODELS", "1")
    restarted = Presets(service.store, service.secrets.resolve)
    restarted.ensure(p["id"])
    assert service.models.get(p["id"], new["id"]).connection_mode == "manual"
    assert (
        next(
            m for m in service.models.available(other["id"]) if m.preset == "nvidia-astra"
        ).provider
        == "openai-chat-polygons"
    )
    restored = http.post(
        prefix + f"/models/{new['id']}/provider", json={"base_version": new["version"]}
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["provider"] == "openai-chat-polygons"
    assert restored.json()["connection_mode"] == "automatic"
    imported = http.post(
        prefix + "/model-import",
        json={"service": "openai", "model": "gpt-6-astra", "name": "My Astra"},
    )
    assert imported.status_code == 201
    assert http.get(prefix + f"/models/{imported.json()['id']}/model-services").status_code == 422
    assert (
        http.post(
            prefix + f"/models/{imported.json()['id']}/provider", json={"base_version": 0}
        ).status_code
        == 422
    )
    duplicate_name = http.post(
        prefix + "/model-import",
        json={"service": "openai", "model": "gpt-5.6-sol", "name": "My Astra"},
    )
    assert duplicate_name.status_code == 422 and "name" in duplicate_name.text


@pytest.mark.parametrize(
    "service,identifier,row,expected",
    [
        ("openai", "gpt-6-astra", {}, True),
        ("openai", "gpt-5.6-sol-2026-02-16", {}, True),
        ("openai", "gpt-4o-2024-05-13", {}, False),
        ("openai", "gpt-4o-2024-08-06", {}, True),
        ("openai", "gpt-5.6-sol-batch", {}, False),
        ("openai", "gpt-4o-mini-transcribe", {}, False),
        ("openai", "gpt-image-2", {}, False),
        ("openai", "gpt-999", {}, False),
        ("openai", "o3-mini", {}, False),
        ("anthropic", "claude-opus-5", {}, True),
        ("anthropic", "claude-opus-5-6", {}, True),
        ("anthropic", "claude-sonnet-5-6", {}, True),
        ("anthropic", "claude-sonnet-5-6-preview", {}, False),
        ("anthropic", "claude-sonnet-4-5-20250929", {}, True),
        ("anthropic", "claude-sonnet-4-5-audio", {}, False),
        (
            "anthropic",
            "claude-opus-5",
            {"capabilities": {"image_input": {"supported": False}}},
            False,
        ),
        (
            "anthropic",
            "new-model",
            {
                "capabilities": {
                    "image_input": {"supported": True},
                    "structured_outputs": {"supported": True},
                }
            },
            True,
        ),
        ("anthropic", "new-model", {"capabilities": {"image_input": {"supported": True}}}, False),
        ("gemini", "gemini-3.8-flash", {"supportedGenerationMethods": ["generateContent"]}, True),
        ("gemini", "gemini-3.8-flash", {"supportedGenerationMethods": ["embedContent"]}, False),
        (
            "gemini",
            "gemini-3.1-flash-image",
            {"supportedGenerationMethods": ["generateContent"]},
            False,
        ),
        ("gemini", "unknown", {"supportedGenerationMethods": ["generateContent"]}, False),
        ("nvidia", "switchyard/openai/gpt-6-astra", {"mode": "chat"}, True),
        ("nvidia", "azure/anthropic/claude-opus-5", {}, True),
        ("nvidia", "aws/anthropic/bedrock-claude-sonnet-4-5-v1", {}, True),
        ("nvidia", "gcp/google/gemini-3.8-flash", {}, True),
        ("nvidia", "azure/openai/gpt-6-astra", {"mode": "responses"}, True),
        ("nvidia", "azure/openai/gpt-6-astra", {"mode": {}}, False),
        ("nvidia", "azure/openai/gpt-6-astra", {"supports_vision": False}, False),
        (
            "nvidia",
            "azure/openai/gpt-6-astra",
            {"metadata": {"supports_response_schema": "true"}},
            False,
        ),
        ("nvidia", "nvidia/unknown/vision", {}, False),
        (
            "nvidia",
            "nvidia/unknown/vision",
            {
                "metadata": {
                    "supports_vision": True,
                    "supports_response_schema": True,
                }
            },
            True,
        ),
        ("nvidia", "nvidia/unknown/vision", {"supports_vision": True}, False),
        (
            "nvidia",
            "nvidia/unknown/embedding",
            {"mode": "embedding", "supports_vision": True, "supports_response_schema": True},
            False,
        ),
    ],
)
def test_annotation_compatibility(service, identifier, row, expected):
    assert compatible(service, identifier, row) is expected


@pytest.mark.parametrize(
    "service,header",
    [
        ("nvidia", "authorization"),
        ("openai", "authorization"),
        ("anthropic", "x-api-key"),
        ("gemini", "x-goog-api-key"),
    ],
)
def test_discovery_protocol_filtering_and_pagination(catalog_http, service, header):
    calls = []

    def handler(request):
        assert request.method == "GET"
        assert str(request.url).split("?")[0] == SERVICES[service].catalog_url
        assert request.headers[header] == (
            "Bearer secret-key" if header == "authorization" else "secret-key"
        )
        assert "secret-key" not in str(request.url)
        calls.append(request)
        if service == "gemini":
            if len(calls) == 1:
                assert request.url.params["pageSize"] == "1000"
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/embedding",
                                "supportedGenerationMethods": ["embedContent"],
                            },
                        ],
                        "nextPageToken": "next",
                    },
                )
            assert request.url.params["pageToken"] == "next"
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-3.8-flash",
                            "displayName": "Gemini 3.8 Flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                    ]
                },
            )
        if service == "anthropic":
            assert request.headers["anthropic-version"] == "2023-06-01"
            if len(calls) == 1:
                return httpx.Response(
                    200,
                    json={
                        "data": [{"id": "unsupported"}],
                        "has_more": True,
                        "last_id": "unsupported",
                    },
                )
            assert request.url.params["after_id"] == "unsupported"
            return httpx.Response(
                200,
                json={
                    "data": [{"id": "claude-opus-5", "display_name": "Claude Opus 5"}],
                    "has_more": False,
                },
            )
        identifier = "azure/openai/gpt-6-astra" if service == "nvidia" else "gpt-6-astra"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "embedding"},
                    {"id": identifier},
                    {"id": identifier},
                ]
            },
        )

    catalog_http(handler)
    result = discover(SERVICES[service], "secret-key")
    assert len(result.models) == 1 and result.excluded == 1
    assert len(calls) == (2 if service in {"anthropic", "gemini"} else 1)
    assert "secret-key" not in repr(result)


@pytest.mark.parametrize("status", [302, 401, 403, 429, 500])
def test_catalog_errors_are_safe_and_redirects_not_followed(catalog_http, status):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            status, text="provider-body-secret", headers={"location": "https://untrusted.example"}
        )

    catalog_http(handler)
    with pytest.raises(DomainError) as error:
        discover(SERVICES["openai"], "key-secret")
    assert "secret" not in str(error.value)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"data": "bad"},
        {"data": [None]},
        {"data": [{"id": 5}]},
        {"data": [], "has_more": True},
        {"data": [], "has_more": True, "last_id": "repeated"},
    ],
)
def test_invalid_catalog_fails_without_partial_results(catalog_http, payload):
    catalog_http(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(DomainError):
        discover(SERVICES["anthropic"], "key")


def test_transport_failure_redacts_request(catalog_http):
    def handler(request):
        raise httpx.ReadTimeout("secret-key", request=request)

    catalog_http(handler)
    with pytest.raises(DomainError, match="Could not read") as error:
        discover(SERVICES["openai"], "secret-key")
    assert "secret-key" not in str(error.value)


def test_gateway_responses_mode_selects_the_matching_inference_adapter(
    http, catalog_http, monkeypatch
):
    monkeypatch.setenv("NV_INFERENCE_API_KEY", "disposable-key")
    rows = [{"id": "azure/openai/gpt-6-astra", "mode": "responses"}]
    catalog_http(lambda request: httpx.Response(200, json={"data": rows}))
    project = http.post("/api/projects", json={"name": "Responses routes"}).json()
    body = {"service": "nvidia", "model": rows[0]["id"], "name": "My Astra"}
    prefix = f"/api/projects/{project['id']}"
    catalog = http.post(prefix + "/model-catalog", json={"service": "nvidia"}).json()
    assert catalog["models"][0]["provider"] == "openai-polygons"
    imported = http.post(prefix + "/model-import", json=body)
    assert imported.status_code == 201
    assert imported.json()["provider"] == "openai-polygons"
    assert imported.json()["config"]["url"] == "https://inference-api.nvidia.com/v1/responses"
    assert "max_tokens_field" not in imported.json()["config"]
    resolved = resolve_presets(tuple(s for s in HOSTED_PRESETS if s.key == "nvidia-astra"))
    assert resolved["nvidia-astra"].provider == "openai-polygons"
    assert resolved["nvidia-astra"].config["url"] == imported.json()["config"]["url"]


def test_contradictory_gateway_deployments_are_excluded(catalog_http):
    identifier = "azure/openai/gpt-6-astra"
    rows = [{"id": identifier}, {"id": identifier, "supports_vision": False}]
    for data in (rows, list(reversed(rows))):
        catalog_http(lambda request, data=data: httpx.Response(200, json={"data": data}))
        catalog = discover(SERVICES["nvidia"], "disposable-key")
        assert catalog.models == [] and catalog.excluded == 1
    assert not compatible(
        "nvidia",
        identifier,
        {
            "supports_vision": False,
            "metadata": {"supports_vision": True, "supports_response_schema": True},
        },
    )


def test_manual_preset_unavailability_does_not_switch_accounts(
    http, hosted_presets, catalog_http, monkeypatch
):
    from monailabel.server.models.presets import Presets

    monkeypatch.setenv("OPENAI_API_KEY", "direct-key")
    monkeypatch.setenv("MONAILABEL_PRELOAD_MODELS", "1")
    rows = [{"id": "gpt-6-astra"}]
    catalog_http(lambda request: httpx.Response(200, json={"data": rows}))
    project = http.post("/api/projects", json={"name": "Manual availability"}).json()
    service = http.app.state.services
    astra = next(m for m in service.models.available(project["id"]) if m.preset == "nvidia-astra")
    response = http.post(
        f"/api/projects/{project['id']}/models/{astra.id}/provider",
        json={
            "base_version": astra.version,
            "connection": {"service": "openai", "model": "gpt-6-astra"},
        },
    )
    assert response.status_code == 200
    manual = response.json()
    rows[:] = [{"id": "switchyard/openai/gpt-6-astra"}]
    restarted = Presets(service.store, service.secrets.resolve)
    restarted.ensure(project["id"])
    assert not any(m.preset == "nvidia-astra" for m in service.models.available(project["id"]))
    assert service.store.get(ModelRecord, manual["id"]).config == manual["config"]
    rows[:] = [{"id": "gpt-6-astra"}]
    restarted = Presets(service.store, service.secrets.resolve)
    restarted.ensure(project["id"])
    restored = service.models.get(project["id"], manual["id"])
    assert restored.connection_mode == "manual" and restored.provider == "openai-polygons"


def test_catalog_import_keeps_key_reference_and_rechecks(http, catalog_http, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    project = http.post("/api/projects", json={"name": "Catalog"}).json()
    prefix = f"/api/projects/{project['id']}"
    requests = []
    rows = [{"id": "gpt-6-astra"}, {"id": "text-embedding-3-small"}]

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"data": rows})

    catalog_http(handler)
    services = http.get(prefix + "/model-services")
    assert services.status_code == 200
    assert next(s for s in services.json() if s["id"] == "openai")["configured"] is True
    assert "environment-key" not in services.text
    catalog = http.post(prefix + "/model-catalog", json={"service": "openai"}).json()
    assert [m["id"] for m in catalog["models"]] == ["gpt-6-astra"]
    assert catalog["excluded"] == 1
    imported = http.post(
        prefix + "/model-import", json={"service": "openai", "model": "gpt-6-astra"}
    )
    assert imported.status_code == 201
    model = imported.json()
    assert model["provider"] == "openai-polygons"
    assert model["config"] == {
        "url": SERVICES["openai"].inference_url,
        "model": "gpt-6-astra",
        "token_env": "OPENAI_API_KEY",
        "timeout": 180,
        "max_output_tokens": 4096,
    }
    again = http.post(prefix + "/model-import", json={"service": "openai", "model": "gpt-6-astra"})
    assert again.json()["id"] == model["id"]
    catalog = http.post(prefix + "/model-catalog", json={"service": "openai"}).json()
    assert catalog["models"][0]["existing_model_id"] == model["id"]
    assert all(r.headers["authorization"] == "Bearer environment-key" for r in requests)
    rows.clear()
    unavailable = http.post(
        prefix + "/model-import", json={"service": "openai", "model": "gpt-6-astra"}
    )
    assert unavailable.status_code == 422
    assert len(http.get(prefix + "/models").json()) == 1


def test_saved_keys_are_scoped_and_rotated(http, catalog_http, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    project = http.post("/api/projects", json={"name": "One"}).json()
    other = http.post("/api/projects", json={"name": "Two"}).json()
    prefix = f"/api/projects/{project['id']}"
    key = http.post(prefix + "/credentials", json={"name": "Gemini", "api_key": "first-key"}).json()
    calls = []

    def handler(request):
        calls.append(request.headers["x-goog-api-key"])
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "models/gemini-3.8-flash",
                        "supportedGenerationMethods": ["generateContent"],
                    }
                ]
            },
        )

    catalog_http(handler)
    missing = http.post(prefix + "/model-catalog", json={"service": "gemini"})
    assert missing.status_code == 422 and "GEMINI_API_KEY" in missing.text
    body = {"service": "gemini", "credential_id": key["id"]}
    assert http.post(f"/api/projects/{other['id']}/model-catalog", json=body).status_code == 403
    assert calls == []
    assert http.post(prefix + "/model-catalog", json=body).status_code == 200
    http.post(
        prefix + "/credentials",
        json={"name": "Gemini", "credential_id": key["id"], "api_key": "rotated-key"},
    )
    imported = http.post(
        prefix + "/model-import", json=body | {"model": "gemini-3.8-flash", "name": "My Gemini"}
    )
    assert imported.status_code == 201
    config = imported.json()["config"]
    assert config["credential_id"] == key["id"] and "token_env" not in config
    assert config["max_tokens_field"] == "max_tokens"
    assert calls == ["first-key", "rotated-key"]
    assert all(k not in imported.text for k in calls)


def test_model_discovery_requires_project_manager(http, client, seeded):
    pid = seeded[0]["project_id"]
    user = client.post("/api/auth/users", {"username": "reader", "password": "test-password-1234"})
    client.request(
        "PUT", f"/api/projects/{pid}/members", {"user_id": user["id"], "roles": ["annotator"]}
    )
    http.post("/api/auth/login", json={"username": "reader", "password": "test-password-1234"})
    assert http.get(f"/api/projects/{pid}/model-services").status_code == 403
    assert (
        http.post(f"/api/projects/{pid}/model-catalog", json={"service": "openai"}).status_code
        == 403
    )
    assert (
        http.post(
            f"/api/projects/{pid}/model-import", json={"service": "openai", "model": "gpt-6-astra"}
        ).status_code
        == 403
    )


def test_astra_default_and_explicit_model_override(client, http, hosted_presets):
    from monailabel.core.models import Asset, AssistantContext, User
    from monailabel.server.assistant_tools.base import ToolContext

    project = client.post("/api/projects", {"name": "Astra by default"})
    service = http.app.state.services
    models = service.models.available(project["id"])
    astra = next(m for m in models if m.preset == "nvidia-astra")
    vista = next(m for m in models if m.preset == "vista3d")
    assert project["annotation_model_id"] == astra.id
    assert project["defaults"] == {}
    asset = Asset(
        project_id=project["id"],
        name="CT",
        group_id="case",
        image_key="fixture",
        spatial_shape=[8, 8, 8],
        kind="volume3d",
        split="pool",
    )
    ctx = ToolContext(
        service, project["id"], service.store.list(User)[0], AssistantContext(), "Annotate spleen"
    )
    assert ctx.model_id(None, targets=["spleen"], source=asset) == astra.id
    assert ctx.model_id(None, "VISTA3D", targets=["spleen"], source=asset) == vista.id
    service.models.set_default(project["id"], vista.id, project["version"])
    hosted_presets.ensure(project["id"])
    assert service.store.get(Project, project["id"]).annotation_model_id == vista.id
