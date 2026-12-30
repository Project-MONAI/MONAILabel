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

import base64
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from monailabel.core.errors import DomainError
from monailabel.core.models import Label, ModelRecord
from monailabel.providers.remote import RemoteSegmenter

LABELS = [
    Label(id=0, name="Background", color="#000000"),
    Label(id=1, name="Liver", color="#ff0000"),
]


def mock_endpoint(monkeypatch, handler):
    real = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )


def model(provider, **config):
    return ModelRecord(
        project_id="p",
        name="Test",
        provider=provider,
        label_ids=[0, 1],
        config={"url": "https://provider.example/predict", **config},
    )


def test_http_mask_explicit_volume_contract_and_credential(monkeypatch):
    def handler(request):
        assert request.headers["authorization"] == "Bearer hidden-secret"
        data = json.loads(request.content)
        assert data["spatial_shape"] == [4, 3, 2]
        assert data["labels"][1]["name"] == "Liver"
        assert data["prompt"] == "liver boundary"
        return httpx.Response(200, json={"mask": np.ones((4, 3, 2), dtype=int).tolist()})

    mock_endpoint(monkeypatch, handler)
    provider = RemoteSegmenter("http-mask", lambda project, credential: "hidden-secret")
    predicted = provider.predict(
        np.zeros((4, 3, 2, 1), dtype=np.float32),
        LABELS,
        "liver boundary",
        model("http-mask", credential_id="key"),
    )
    assert predicted.mask.shape == (4, 3, 2)
    assert predicted.mask.dtype == np.uint8


@pytest.mark.parametrize(
    "payload", [{"mask": [[1.0]]}, {"mask": [[9]]}, {"mask": [[1, 0]]}, {"no_mask": []}]
)
def test_remote_output_contract_is_enforced(monkeypatch, payload):
    mock_endpoint(monkeypatch, lambda request: httpx.Response(200, json=payload))
    with pytest.raises(DomainError, match="mask contract"):
        RemoteSegmenter("http-mask").predict(
            np.zeros((1, 1, 1), dtype=np.float32), LABELS, "", model("http-mask")
        )


def test_remote_error_does_not_expose_provider_body(monkeypatch):
    mock_endpoint(monkeypatch, lambda request: httpx.Response(401, text="secret-body-api-key"))
    with pytest.raises(DomainError) as error:
        RemoteSegmenter("http-mask").predict(
            np.zeros((1, 1, 1), dtype=np.float32), LABELS, "", model("http-mask")
        )
    assert "secret" not in str(error.value)
    assert "401" in str(error.value)


@pytest.mark.parametrize(
    "status,guidance",
    [
        (429, "rate limit and quota.*local model"),
        (503, "temporarily unavailable.*Try again shortly"),
    ],
)
def test_provider_limit_or_outage_is_reported_without_exposing_body_or_retrying(
    monkeypatch, status, guidance
):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, text="secret-body-api-key")

    mock_endpoint(monkeypatch, handler)
    with pytest.raises(DomainError, match=rf"{status}.*{guidance}") as error:
        RemoteSegmenter("openai-polygons").predict(
            np.zeros((2, 2, 1), dtype=np.float32),
            LABELS,
            "",
            model("openai-polygons", model="gpt-6-astra"),
        )
    assert error.value.code == "provider_error"
    assert "secret" not in str(error.value)
    assert len(calls) == 1


def test_huggingface_binary_masks_are_mapped(monkeypatch):
    stream = io.BytesIO()
    Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).save(stream, format="PNG")
    mask = base64.b64encode(stream.getvalue()).decode()

    def handler(request):
        assert request.headers["content-type"] == "image/png"
        assert request.content.startswith(b"\x89PNG")
        return httpx.Response(200, json=[{"label": "liver", "mask": mask, "score": 0.9}])

    mock_endpoint(monkeypatch, handler)
    result = RemoteSegmenter("huggingface").predict(
        np.zeros((2, 2, 3), dtype=np.float32),
        LABELS,
        "",
        model("huggingface", label_map={"liver": 1}),
    )
    np.testing.assert_array_equal(result.mask, [[0, 1], [1, 0]])


def test_responses_polygon_adapter_and_explicit_2d_boundary(monkeypatch):
    def handler(request):
        data = json.loads(request.content)
        assert data["model"] == "configured-vision-model"
        assert data["text"]["format"]["strict"] is True
        assert data["input"][0]["content"][1]["type"] == "input_image"
        polygons = {
            "polygons": [
                {"label_id": 1, "points": [{"x": 0, "y": 0}, {"x": 3, "y": 0}, {"x": 0, "y": 3}]}
            ]
        }
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": json.dumps(polygons)}],
                    }
                ]
            },
        )

    mock_endpoint(monkeypatch, handler)
    provider = RemoteSegmenter("openai-polygons")
    registered = model("openai-polygons", model="configured-vision-model")
    result = provider.predict(np.zeros((4, 4, 3), dtype=np.float32), LABELS, "liver", registered)
    assert result.mask[0, 0] == 1 and result.mask[3, 3] == 0
    with pytest.raises(DomainError, match="2D"):
        provider.predict(np.zeros((4, 4, 4, 1), dtype=np.float32), LABELS, "", registered)


@pytest.mark.parametrize(
    "provider_model,reasoning_effort,max_tokens_field",
    [
        ("switchyard/openai/gpt-5.6-sol", "high", "max_completion_tokens"),
        ("azure/openai/gpt-6-astra", "high", "max_completion_tokens"),
        ("azure/anthropic/claude-opus-5", None, "max_completion_tokens"),
        ("aws/anthropic/bedrock-claude-sonnet-5-6", None, "max_completion_tokens"),
        ("my-custom-gemini-vision-model", None, "max_tokens"),
    ],
)
def test_chat_polygon_adapter_uses_exact_model_and_environment_key(
    monkeypatch, provider_model, reasoning_effort, max_tokens_field
):
    monkeypatch.setenv("NV_INFERENCE_API_KEY", "test-key")

    def handler(request):
        data = json.loads(request.content)
        assert data["model"] == provider_model
        assert request.headers["authorization"] == "Bearer test-key"
        assert data["response_format"]["json_schema"]["strict"] is True
        output_schema = data["response_format"]["json_schema"]["schema"]
        polygons_schema = output_schema["properties"]["polygons"]
        points_schema = output_schema["$defs"]["Polygon"]["properties"]["points"]
        if "bedrock-claude" in provider_model:
            assert "maxItems" not in polygons_schema and "maxItems" not in points_schema
            assert "maxItems: 64" in polygons_schema["description"]
            assert "maxItems: 512" in points_schema["description"]
        else:
            assert polygons_schema["maxItems"] == 64
            assert points_schema["maxItems"] == 512
        assert data[max_tokens_field] == 2048
        assert len({"max_tokens", "max_completion_tokens"} & data.keys()) == 1
        if reasoning_effort:
            assert data["reasoning_effort"] == reasoning_effort
        else:
            assert "reasoning_effort" not in data
        content = data["messages"][1]["content"]
        assert json.loads(content[0]["text"])["width"] == 5
        assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        polygons = {
            "polygons": [
                {
                    "label_id": 1,
                    "points": [
                        {"x": 1, "y": 0},
                        {"x": 4, "y": 0},
                        {"x": 1, "y": 2},
                    ],
                }
            ]
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(polygons),
                            "refusal": None,
                        },
                    }
                ]
            },
        )

    mock_endpoint(monkeypatch, handler)
    result = RemoteSegmenter("openai-chat-polygons").predict(
        np.zeros((3, 5, 1), dtype=np.float32),
        LABELS,
        "liver boundary",
        model(
            "openai-chat-polygons",
            url="https://inference-api.nvidia.com/v1/chat/completions",
            model=provider_model,
            token_env="NV_INFERENCE_API_KEY",
            max_output_tokens=2048,
            reasoning_effort=reasoning_effort,
            max_tokens_field=max_tokens_field,
        ),
    )
    assert result.mask.shape == (3, 5)
    # x=4 is the polygon's right edge, so the pixel beyond it stays empty.
    assert result.mask[0, 2] == 1 and result.mask[0, 4] == 0 and result.mask[2, 4] == 0


@pytest.mark.parametrize("provider_model", ["gemini-3.8-flash", "gcp/google/gemini-3.8-flash"])
def test_gemini_polygon_schema_avoids_rejected_array_caps(monkeypatch, provider_model):
    polygons = {
        "polygons": [
            {"label_id": 1, "points": [{"x": 0, "y": 0}, {"x": 4, "y": 0}, {"x": 0, "y": 4}]}
        ]
    }

    def handler(request):
        data = json.loads(request.content)
        assert data["model"] == provider_model
        output_schema = data["response_format"]["json_schema"]["schema"]
        polygon_array = output_schema["properties"]["polygons"]
        points = output_schema["$defs"]["Polygon"]["properties"]["points"]
        # Gemini rejected the original nested caps (64 polygons, 512 points) with 400.
        assert "maxItems" not in polygon_array and "maxItems" not in points
        assert "64" in polygon_array["description"] and "512" in points["description"]
        assert points["minItems"] == 3
        assert output_schema["$defs"]["Point"]["properties"]["x"]["maximum"] == 4
        assert output_schema["$defs"]["Polygon"]["properties"]["label_id"]["enum"] == [1]
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(polygons)}}]
            },
        )

    mock_endpoint(monkeypatch, handler)
    result = RemoteSegmenter("openai-chat-polygons").predict(
        np.zeros((4, 4, 1), dtype=np.float32),
        LABELS,
        "liver",
        model("openai-chat-polygons", model=provider_model),
    )
    assert result.mask[0, 0] == 1 and result.mask[3, 3] == 0


@pytest.mark.parametrize("polygon_count,point_count", [(65, 3), (1, 513)])
def test_gemini_array_caps_are_still_validated_locally(monkeypatch, polygon_count, point_count):
    polygons = {
        "polygons": [{"label_id": 1, "points": [{"x": 0, "y": 0}] * point_count}] * polygon_count
    }
    mock_endpoint(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(polygons)}}]
            },
        ),
    )
    with pytest.raises(DomainError, match="No partial mask was applied") as error:
        RemoteSegmenter("openai-chat-polygons").predict(
            np.zeros((4, 4, 1), dtype=np.float32),
            LABELS,
            "liver",
            model("openai-chat-polygons", model="gcp/google/gemini-3.8-flash"),
        )
    assert error.value.code == "provider_output_invalid"


@pytest.mark.parametrize(
    "choice",
    [
        {"finish_reason": "length", "message": {"content": '{"polygons":[]}'}},
        {"finish_reason": "stop", "message": {"content": None, "refusal": "Unable"}},
        {
            "finish_reason": "stop",
            "message": {
                "content": (
                    '{"polygons":[{"label_id":1,"points":[{"x":true,"y":0},'
                    '{"x":1,"y":0},{"x":1,"y":1}]}]}'
                )
            },
        },
        {
            "finish_reason": "stop",
            "message": {
                "content": (
                    '{"polygons":[{"label_id":1,"points":[{"x":4,"y":0},'
                    '{"x":1,"y":0},{"x":1,"y":1}]}]}'
                )
            },
        },
    ],
)
def test_chat_rejects_incomplete_refused_or_invalid_geometry(monkeypatch, choice):
    mock_endpoint(monkeypatch, lambda request: httpx.Response(200, json={"choices": [choice]}))
    with pytest.raises(DomainError, match="mask contract"):
        RemoteSegmenter("openai-chat-polygons").predict(
            np.zeros((2, 2, 1), dtype=np.float32),
            LABELS,
            "",
            model("openai-chat-polygons", model="configured-model"),
        )


@pytest.mark.parametrize("provider", ["openai-chat-polygons", "openai-polygons"])
def test_captured_polygon_on_crop_boundary_is_accepted_without_extra_requests(
    monkeypatch, provider
):
    # A polygon from the public CMU crop: y=270 is its bottom edge, not an array index.
    polygons = json.loads((Path(__file__).parent / "fixtures/polygon_crop_edge.json").read_text())
    calls = []

    def handler(request):
        calls.append(request)
        body = json.loads(request.content)
        specification = (
            body["response_format"]["json_schema"]["schema"]
            if provider == "openai-chat-polygons"
            else body["text"]["format"]["schema"]
        )
        point = specification["$defs"]["Point"]["properties"]
        assert point["x"]["minimum"] == 0 and point["x"]["maximum"] == 394
        assert point["y"]["minimum"] == 0 and point["y"]["maximum"] == 270
        message = json.dumps(polygons)
        payload = (
            {"choices": [{"finish_reason": "stop", "message": {"content": message}}]}
            if provider == "openai-chat-polygons"
            else {
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": message}]}
                ]
            }
        )
        return httpx.Response(200, json=payload)

    mock_endpoint(monkeypatch, handler)
    prediction = RemoteSegmenter(provider).predict(
        np.zeros((270, 394, 3), dtype=np.float32),
        LABELS,
        "segment the crop",
        model(provider, model="fixture"),
    )
    assert prediction.mask.shape == (270, 394)
    assert prediction.mask[269, 75] == 1
    assert prediction.mask[256, 75] == 0 and prediction.mask[260, 70] == 0
    assert len(calls) == 1


def test_continuous_polygon_edges_rasterize_into_exact_image_extent():
    from monailabel.providers.polygons import mask_from_polygons

    mask = mask_from_polygons(
        {
            "polygons": [
                {
                    "label_id": 1,
                    "points": [
                        {"x": 0, "y": 0},
                        {"x": 5, "y": 0},
                        {"x": 5, "y": 3},
                        {"x": 0, "y": 3},
                    ],
                }
            ]
        },
        (3, 5),
        [0, 1],
    )
    np.testing.assert_array_equal(mask, np.ones((3, 5), dtype=np.uint8))


@pytest.mark.parametrize("point", [{"x": 5.01, "y": 1}, {"x": 1, "y": 3.01}])
def test_beyond_crop_edge_is_rejected_with_safe_geometry_diagnostic(monkeypatch, point):
    polygons = {
        "polygons": [{"label_id": 1, "points": [{"x": 0, "y": 0}, point, {"x": 1, "y": 1}]}]
    }
    mock_endpoint(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(polygons)}}]
            },
        ),
    )
    with pytest.raises(DomainError, match="outside the 5 × 3 input image") as error:
        RemoteSegmenter("openai-chat-polygons").predict(
            np.zeros((3, 5, 1), dtype=np.float32),
            LABELS,
            "",
            model("openai-chat-polygons", model="fixture"),
        )
    assert "No partial mask was applied" in str(error.value)


@pytest.mark.parametrize(
    "content", ["sensitive-provider-body", '{"polygons":[{"label_id":"private-value"}]}']
)
def test_polygon_parse_diagnostics_do_not_echo_response_content(monkeypatch, content):
    mock_endpoint(
        monkeypatch,
        lambda request: httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        ),
    )
    with pytest.raises(DomainError) as error:
        RemoteSegmenter("openai-chat-polygons").predict(
            np.zeros((3, 5, 1), dtype=np.float32),
            LABELS,
            "",
            model("openai-chat-polygons", model="fixture"),
        )
    assert error.value.code == "provider_output_invalid"
    assert "sensitive" not in str(error.value) and "private" not in str(error.value)
