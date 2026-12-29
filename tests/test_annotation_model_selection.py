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

import io

import numpy as np
import pytest
from model_fixture import gaussian_checkpoint
from PIL import Image

from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.errors import DomainError
from monailabel.core.models import Asset, Job, Label, ModelRecord, Project
from monailabel.core.ports import Prediction


@pytest.fixture
def pathology(client, http, monkeypatch):
    monkeypatch.setenv(
        "MONAILABEL_MODEL_KEY_ENDPOINTS",
        '{"TEST_ANNOTATION_KEY": "https://unused.test/chat/completions"}',
    )
    monkeypatch.setenv("TEST_ANNOTATION_KEY", "fixture-only")
    project = client.post(
        "/api/projects",
        {
            "name": "Pathology",
            "labels": [
                {"id": 0, "name": "Background", "color": "#000000"},
                {"id": 1, "name": "Nuclei", "color": "#ff0000"},
            ],
        },
    )
    source = io.BytesIO()
    Image.new("RGB", (32, 24), (220, 170, 190)).save(source, format="PNG")
    asset = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "slide.png", "group_id": "slide"},
        content=source.getvalue(),
    ).json()
    service = http.app.state.services
    models = {}
    with service.store.transaction() as session:
        for key, name, provider in [
            ("vista3d", "VISTA3D", "vista3d"),
            ("nvidia-astra", "GPT-6 Astra", "openai-chat-polygons"),
            ("nvidia-claude-opus-5", "Claude Opus 5", "openai-chat-polygons"),
            ("custom-claude", "My Claude", "anthropic-polygons"),
        ]:
            models[key] = ModelRecord(
                project_id=project["id"],
                name=name,
                provider=provider,
                label_ids=[0],
                preset=key,
                read_only=True,
                config={
                    "url": "https://unused.test/chat/completions",
                    "model": "fixture",
                    "token_env": "TEST_ANNOTATION_KEY",
                }
                if provider != "vista3d"
                else {},
            )
            session.insert(models[key])
        current = session.get(Project, project["id"])
        session.update(current.model_copy(update={"annotation_model_id": models["vista3d"].id}))
    return project["id"], asset["id"], models


@pytest.mark.parametrize(
    "selected", [None, "nvidia-astra", "nvidia-claude-opus-5", "custom-claude"]
)
def test_nuclei_region_uses_compatible_model_and_preserves_saved_mask(
    client, http, pathology, selected
):
    project_id, asset_id, models = pathology
    service = http.app.state.services
    calls = []

    class Segmenter:
        def predict(self, image, labels, prompt, model):
            calls.append((image.shape, model.id, [label.name for label in labels]))
            return Prediction(np.ones(image.shape[:-1], dtype=np.uint8))

    service.models.providers["openai-chat-polygons"] = Segmenter()
    service.models.providers["anthropic-polygons"] = Segmenter()
    arguments = {"targets": ["Nuclei"], "scope": "selected_region"}
    if selected:
        arguments["model_name"] = models[selected].name
    service.assistants.provider.queue = [
        ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="nuclei", name="annotate", arguments=arguments)],
        )
    ]
    body = {
        "message": "Annotate this region for nuclie",
        "context": {
            "asset_id": asset_id,
            "image_region": {"x": 4, "y": 5, "width": 8, "height": 6},
        }
        # A model selected in the viewer is honoured without being typed again.
        | ({"model_id": models[selected].id} if selected else {}),
    }
    if not selected:
        # Nobody selected or named a model, and every model here is hosted: none is
        # chosen for the person, nothing is sent and the refusal names no model.
        refused = http.post(f"/api/projects/{project_id}/assistant", json=body)
        assert refused.status_code == 422
        assert refused.json()["code"] == "model_choice_required"
        assert not any(model.name in refused.text for model in models.values())
        assert calls == [] and service.store.list(Job, project_id) == []
        return
    reply = client.post(f"/api/projects/{project_id}/assistant", body)
    chosen = models[selected]
    assert chosen.name in reply["message"]
    result = client.wait(reply["job_id"])
    assert calls == [((6, 8, 3), chosen.id, ["Background", "Nuclei"])]
    mask = np.frombuffer(
        http.get(f"/api/proposals/{result['proposal_id']}/mask.bin").content, np.uint8
    ).reshape(24, 32)
    assert mask[5:11, 4:12].sum() == 48 and mask.sum() == 48
    assert client.get(f"/api/assets/{asset_id}")["revision"] == 0
    metadata = service.assistants.provider.calls[-1][0][0].content
    assert '"name": "VISTA3D"' not in metadata


def test_nuclei_prefers_dedicated_model_and_respects_explicit_choice(client, http, pathology):
    project_id, asset_id, models = pathology
    service = http.app.state.services
    dedicated = ModelRecord(
        project_id=project_id,
        name="Nuclei model",
        provider="pixel-gaussian",
        state_key=gaussian_checkpoint(service, channels=3),
        label_ids=[0, 1],
    )
    with service.store.transaction() as session:
        session.insert(dedicated)
    project = service.store.get(Project, project_id)
    asset = service.store.get(Asset, asset_id)
    assert service.models.select_for_targets(project, asset, ["Nuclei"], None) == dedicated.id
    assert (
        service.models.select_for_targets(project, asset, ["Nuclei"], models["nvidia-astra"].id)
        == models["nvidia-astra"].id
    )


@pytest.mark.parametrize("project_default", [True, False])
def test_radiology_respects_project_choice_and_otherwise_defaults_to_astra(
    http, pathology, project_default
):
    project_id, asset_id, models = pathology
    service = http.app.state.services
    project = service.store.get(Project, project_id)
    if not project_default:
        project = project.model_copy(update={"annotation_model_id": None})
    volume = service.store.get(Asset, asset_id).model_copy(update={"kind": "volume3d"})
    expected = models["vista3d" if project_default else "nvidia-astra"]
    assert service.models.select_for_targets(project, volume, ["Spleen"], None) == expected.id
    assert (
        service.models.select_for_targets(project, volume, ["Spleen"], models["nvidia-astra"].id)
        == models["nvidia-astra"].id
    )


@pytest.mark.parametrize(
    "connected",
    [
        ("claude-fable",),
        ("gemini-flash",),
        ("gemini-flash", "claude-fable"),
        ("gemini-flash", "claude-fable", "nvidia-astra"),
    ],
)
def test_automatic_takes_whichever_hosted_preset_is_connected(http, pathology, connected):
    """No provider's model is expected: a key of Anthropic or Google alone is enough."""
    project_id, asset_id, models = pathology
    service = http.app.state.services
    names = {"claude-fable": "Claude Fable 5.2", "gemini-flash": "Gemini 3.8 Flash"}
    presets = {"nvidia-astra": models["nvidia-astra"]}
    with service.store.transaction() as session:
        session.update(models["custom-claude"].model_copy(update={"archived": True}))
        if "nvidia-astra" not in connected:
            session.update(models["nvidia-astra"].model_copy(update={"archived": True}))
        for key in connected:
            if key in names:
                presets[key] = models["nvidia-astra"].model_copy(
                    update={"id": key, "name": names[key], "preset": key}
                )
                session.insert(presets[key])
    # The presets' own order, whatever order they were connected in.
    first = next(
        presets[key] for key in ("nvidia-astra", "claude-fable", "gemini-flash") if key in connected
    )
    project = service.store.get(Project, project_id)
    image = service.store.get(Asset, asset_id)
    assert service.models.select_for_targets(project, image, ["Nuclei"], None) == first.id
    # A volume of a project with no model chosen takes it before the local VISTA3D.
    volume = image.model_copy(update={"kind": "volume3d"})
    unset = project.model_copy(update={"annotation_model_id": None})
    assert service.models.select_for_targets(unset, volume, ["Spleen"], None) == first.id
    with service.store.transaction() as session:
        for key in connected:
            session.update(presets[key].model_copy(update={"archived": True}))
    assert (
        service.models.select_for_targets(unset, volume, ["Spleen"], None) == models["vista3d"].id
    )


def test_unconfigured_automatic_model_does_not_start_a_job(client, http, pathology, monkeypatch):
    project_id, asset_id, _ = pathology
    monkeypatch.delenv("TEST_ANNOTATION_KEY")
    http.app.state.services.assistants.provider.queue = [
        ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="nuclei", name="annotate", arguments={"targets": ["Nuclei"]})],
        )
    ]
    response = http.post(
        f"/api/projects/{project_id}/assistant",
        json={"message": "Annotate nuclei", "context": {"asset_id": asset_id}},
    )
    assert response.status_code == 422
    assert "No configured model" in response.json()["detail"]
    assert client.get(f"/api/projects/{project_id}/jobs") == []


def test_automatic_does_not_escalate_to_other_presets_and_explicit_volume_choice_fails(
    http, pathology
):
    project_id, asset_id, models = pathology
    service = http.app.state.services
    astra = models["nvidia-astra"]
    with service.store.transaction() as session:
        session.update(astra.model_copy(update={"archived": True}))
        session.update(models["custom-claude"].model_copy(update={"archived": True}))
    project = service.store.get(Project, project_id)
    asset = service.store.get(Asset, asset_id)
    with pytest.raises(DomainError, match="No configured model"):
        service.models.select_for_targets(project, asset, ["Nuclei"], None)
    with pytest.raises(DomainError, match="requires a volume"):
        service.models.select_for_targets(project, asset, ["Nuclei"], models["vista3d"].id)


def test_automatic_preserves_per_target_defaults_and_rejects_ambiguous_models(http, pathology):
    project_id, asset_id, _ = pathology
    service = http.app.state.services
    first = ModelRecord(
        project_id=project_id,
        name="Nuclei A",
        provider="pixel-gaussian",
        state_key=gaussian_checkpoint(service, channels=3),
        label_ids=[0, 1],
    )
    second = first.model_copy(update={"id": "second-nuclei-model", "name": "Nuclei B"})
    with service.store.transaction() as session:
        session.insert(first)
        session.insert(second)
    project = service.store.get(Project, project_id)
    asset = service.store.get(Asset, asset_id)
    with pytest.raises(DomainError, match="Several models"):
        service.models.select_for_targets(project, asset, ["Nuclei"], None)
    assert (
        service.models.select_for_targets(
            project.model_copy(update={"defaults": {1: first.id}}), asset, ["Nuclei"], None
        )
        == first.id
    )
    with service.store.transaction() as session:
        session.update(second.model_copy(update={"label_ids": [0, 2]}))
    project = project.model_copy(
        update={
            "labels": project.labels + [Label(id=2, name="Cells", color="#00ff00")],
            "defaults": {1: first.id, 2: second.id},
        }
    )
    assert service.models.select_for_targets(project, asset, ["Nuclei", "Cells"], None) is None


def test_image_model_catalog_excludes_volume_models_and_other_projects(client, http, pathology):
    project_id, asset_id, models = pathology
    service = http.app.state.services
    with service.store.transaction() as session:
        for provider, dimensions in [("medsam2", None), ("monai-unet", 3), ("monai-unet", 2)]:
            session.insert(
                ModelRecord(
                    project_id=project_id,
                    name=f"{provider}-{dimensions}",
                    provider=provider,
                    label_ids=[0, 1],
                    config={"spatial_dims": dimensions} if dimensions else {},
                )
            )
    available = client.get(f"/api/projects/{project_id}/models?asset_id={asset_id}")
    assert {m["name"] for m in available} == {
        "GPT-6 Astra",
        "Claude Opus 5",
        "My Claude",
        "monai-unet-2",
    }
    assert models["vista3d"].id in {
        m["id"] for m in client.get(f"/api/projects/{project_id}/models")
    }
    other = client.post("/api/projects", {"name": "Other"})
    assert http.get(f"/api/projects/{other['id']}/models?asset_id={asset_id}").status_code == 422


@pytest.mark.parametrize("incomplete", ["weights", "provider_model"])
def test_automatic_skips_incomplete_models_but_keeps_explicit_defaults(http, pathology, incomplete):
    project_id, asset_id, models = pathology
    service = http.app.state.services
    model = (
        ModelRecord(
            project_id=project_id,
            name="Untrained nuclei model",
            provider="monai-unet",
            label_ids=[0, 1],
            config={"spatial_dims": 2},
        )
        if incomplete == "weights"
        else ModelRecord(
            project_id=project_id,
            name="Incomplete nuclei endpoint",
            provider="openai-chat-polygons",
            label_ids=[0, 1],
            config={"url": "https://unused.test/chat/completions"},
        )
    )
    with service.store.transaction() as session:
        session.insert(model)
    project = service.store.get(Project, project_id)
    asset = service.store.get(Asset, asset_id)
    assert not service.models.configured(model)
    assert (
        service.models.select_for_targets(project, asset, ["Nuclei"], None)
        == models["nvidia-astra"].id
    )
    assert service.models.select_for_targets(project, asset, ["Nuclei"], model.id) == model.id
    assert (
        service.models.select_for_targets(
            project.model_copy(update={"annotation_model_id": model.id}), asset, ["Nuclei"], None
        )
        == model.id
    )
