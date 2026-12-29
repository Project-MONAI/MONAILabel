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

"""Spatial annotation contracts, scope isolation and provider selection."""

import io

import numpy as np
import pytest
from PIL import Image

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import (
    AnnotateRequest,
    Asset,
    ImageRegion,
    ModelRecord,
    PromptPoint,
    SliceScope,
    SpatialPrompt,
)
from monailabel.core.ports import Prediction
from monailabel.server import spatial_annotation
from monailabel.server.models import Models


def asset(shape=(6, 7, 4)):
    return Asset(
        project_id="p",
        name="sample",
        group_id="g",
        split="pool",
        kind="volume3d" if len(shape) == 3 else "image2d",
        spatial_shape=list(shape),
        image_key="image",
        source_key="source",
    )


def model(provider="medsam2"):
    return ModelRecord(
        project_id="p", name=provider, provider=provider, label_ids=[0], read_only=True
    )


def test_spatial_contract_rejects_unsafe_and_ambiguous_geometry():
    for value in [
        {},
        {"box": [[1, 2], [0, 4]]},
        {"box": [[1, 2], [3, 4, 5]]},
        {"points": [{"coordinates": [1, float("nan")]}]},
        {"points": [{"coordinates": [1, 2], "positive": False}]},
    ]:
        with pytest.raises(ValueError):
            SpatialPrompt.model_validate(value)
    assert SpatialPrompt(
        points=[PromptPoint(coordinates=[2, 3]), PromptPoint(coordinates=[4, 5], positive=False)]
    )


def test_sam_requires_valid_source_hints_and_one_target():
    plane = SliceScope(axis=2, index=2, window=[0, 1])
    request = AnnotateRequest(slice=plane, spatial_prompt=SpatialPrompt(box=[[1, 2, 2], [4, 5, 2]]))
    assert spatial_annotation.validate(asset(), request, model(), [1]) == request.spatial_prompt
    for body, selected, labels in [
        (request.model_copy(update={"spatial_prompt": None}), model(), [1]),
        (request.model_copy(update={"slice": None}), model(), [1]),
        (request, model(), [1, 2]),
        (request.model_copy(update={"all_slices": True}), model("sam2"), [1]),
        (
            request.model_copy(
                update={"spatial_prompt": SpatialPrompt(box=[[1, 2, 2], [6, 5, 2]])}
            ),
            model(),
            [1],
        ),
        (
            request.model_copy(
                update={
                    "spatial_prompt": SpatialPrompt(points=[PromptPoint(coordinates=[2, 3, 1])])
                }
            ),
            model(),
            [1],
        ),
    ]:
        with pytest.raises(DomainError):
            spatial_annotation.validate(asset(), body, selected, labels)
    assert Models.promptable(model()) and Models.requires_spatial(model())
    Models.validate_targets(model(), ["New organ"])


class Predictor:
    def __init__(self):
        self.calls = []

    def predict_prompted(self, image, label, model, spatial, plane, full, progress):
        self.calls.append((image.shape, spatial, plane, full))
        progress(0.5)
        return Prediction(np.full(image.shape[:-1], label, dtype=np.uint8))


def test_spatial_slice_preserves_other_slices_and_overlapping_labels():
    image = np.zeros((6, 7, 4, 1), dtype=np.float32)
    original = np.zeros(image.shape[:-1], dtype=np.uint8)
    original[1, 1, 0] = 2
    req = AnnotateRequest(
        slice=SliceScope(axis=2, index=2, window=[0, 1]),
        spatial_prompt=SpatialPrompt(box=[[1, 2, 2], [4, 5, 2]]),
    )
    hints = spatial_annotation.validate(asset(), req, model(), [1])
    result = spatial_annotation.predict(
        Predictor(), image, original.copy(), model(), req, hints, 1, lambda p: None
    )
    assert (result[:, :, 2] == 1).all()
    np.testing.assert_array_equal(result[:, :, [0, 1, 3]], original[:, :, [0, 1, 3]])
    original[1, 1, 2] = 2
    with pytest.raises(Conflict):
        spatial_annotation.predict(
            Predictor(), image, original.copy(), model(), req, hints, 1, lambda p: None
        )


def test_selected_pathology_region_is_one_crop_with_source_restoration():
    image = np.zeros((20, 30, 3), dtype=np.float32)
    original = np.zeros((20, 30), dtype=np.uint8)
    original[0, 0] = 2
    crop = ImageRegion(x=4, y=3, width=7, height=5, runs=[(0, 10)])
    req = AnnotateRequest(image_region=crop)
    hints = spatial_annotation.validate(asset((20, 30)), req, model("sam2"), [1])
    provider = Predictor()
    result = spatial_annotation.predict(
        provider, image, original.copy(), model("sam2"), req, hints, 1, lambda p: None
    )
    assert provider.calls == [((5, 7, 3), SpatialPrompt(box=[[0, 0], [4, 6]]), None, False)]
    assert np.count_nonzero(result == 1) == 10 and result[0, 0] == 2


def test_sam_job_records_hints_and_missing_hints_never_call_provider(client, http, monkeypatch):
    service = http.app.state.services
    service.presets.enabled = True
    project = client.post(
        "/api/projects",
        {
            "name": "SAM workflow",
            "labels": [
                {"id": 0, "name": "Background", "color": "#000000"},
                {"id": 1, "name": "Object", "color": "#00ff00"},
            ],
        },
    )
    content = io.BytesIO()
    Image.fromarray(np.zeros((6, 7), dtype=np.uint8)).save(content, format="PNG")
    response = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "test.png"},
        content=content.getvalue(),
    )
    assert response.status_code == 201
    sample = response.json()
    sam = next(
        m for m in client.get(f"/api/projects/{project['id']}/models") if m["provider"] == "sam2"
    )
    provider = Predictor()
    monkeypatch.setattr(service.models, "spatial_provider", lambda model: provider)
    path = "/api/assets/" + sample["id"] + "/annotate"
    rejected = http.post(path, json={"model_id": sam["id"], "label_ids": [1]})
    assert rejected.status_code == 422 and "spatial hint" in rejected.text
    assert provider.calls == []
    hints = {"box": [[1, 2], [4, 5]], "points": []}
    result = client.wait(
        client.post(path, {"model_id": sam["id"], "label_ids": [1], "spatial_prompt": hints})["id"]
    )
    proposal = client.get("/api/proposals/" + result["proposal_id"])
    recorded = hints | {"scribbles": [], "lassos": []}
    assert proposal["spatial_prompt"] == recorded and proposal["base_revision"] == 0
    assert proposal["model_ids"] == [sam["id"]]


def test_volume_tracking_state_is_never_read_from_an_unfinished_copy(monkeypatch):
    torch = pytest.importorskip("torch")
    runtime = pytest.importorskip("monailabel.sam.runtime")

    class Tracker:
        """SAM 2's video predictor reduced to a record of how a volume drives it."""

        image_size = 8

        def __init__(self, device):
            self.device, self.calls = torch.device(device), []

        def init_state(self, frames, height, width, **options):
            self.calls.append(options)
            return {"count": len(frames), "shape": (height, width)}

        def reset_state(self, state):
            pass

        def add_new_points_or_box(self, state, **prompt):
            self.calls.append("prompt")

        def propagate_in_video(self, state, start_frame_idx, reverse):
            self.calls.append("track")
            last = -1 if reverse else state["count"]
            for index in range(start_frame_idx, last, -1 if reverse else 1):
                yield index, [1], torch.ones((1, 1, *state["shape"]))

    def calls(slices, device):
        tracker = Tracker(device)
        monkeypatch.setattr(
            runtime.torch.cuda, "synchronize", lambda _: tracker.calls.append("wait")
        )
        mask = runtime.SamSegmenter._volume(
            tracker,
            np.zeros((2, 2, slices, 1), dtype=np.float32),
            SliceScope(axis=2, index=1, window=[0, 1]),
            None,
            None,
            np.array([0, 0, 1, 1], dtype=np.float32),
            lambda _: None,
        )
        assert mask.shape == (2, 2, slices) and mask.all()
        return tracker.calls

    limit = runtime.DEVICE_STATE_SLICES
    # State on the device is never copied, so there is no copy to wait for.
    on_device = {"offload_video_to_cpu": True, "offload_state_to_cpu": False}
    assert calls(limit, "cuda") == [on_device, "prompt", "track", "prompt", "track"]
    # A longer volume bounds device memory with state on the CPU, and each prompt's copy
    # is complete before tracking reads it.
    on_cpu = {"offload_video_to_cpu": True, "offload_state_to_cpu": True}
    waited = ["prompt", "wait", "track"]
    assert calls(limit + 1, "cuda") == [on_cpu, *waited, *waited]
    # Without a device there is no asynchronous copy.
    assert calls(limit + 1, "cpu") == [on_cpu, "prompt", "track", "prompt", "track"]
