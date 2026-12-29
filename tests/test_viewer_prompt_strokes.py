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

"""Scribble and lasso prompts: contracts, pixels, the nnInteractive path and refusals."""

import gzip
import io
import json
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.errors import DomainError
from monailabel.core.models import (
    AnnotateRequest,
    Asset,
    AssistantContext,
    ImageRegion,
    InteractionCapabilities,
    ModelRecord,
    PromptPoint,
    PromptStroke,
    Proposal,
    SliceScope,
    SpatialObject,
    SpatialPrompt,
    User,
)
from monailabel.core.ports import Prediction
from monailabel.core.strokes import NO_AREA, ONE_SLICE, OUTSIDE, stroke_pixels, stroke_slice
from monailabel.core.video import VideoInteractiveRequest, VideoTrackingRequest
from monailabel.nninteractive import runtime
from monailabel.providers import spatial as declared
from monailabel.server import spatial_annotation
from monailabel.server.assistant_tools import catalog
from monailabel.server.assistant_tools.base import ToolContext
from monailabel.server.assistant_tools.spatial import prompt_for

STROKES = {"positive_scribble", "negative_scribble", "lasso"}
SQUARE = [[2, 2], [2, 7], [7, 7], [7, 2]]


def marked(pixels):
    return {tuple(int(v) for v in cell) for cell in np.argwhere(pixels)}


def stroke(coordinates, positive=True):
    return PromptStroke(coordinates=coordinates, positive=positive)


def on_slice(vertices, index=4):
    return [[*vertex, index] for vertex in vertices]


def in_volume(shape, where, pixels):
    volume = np.zeros(shape, dtype=bool)
    np.moveaxis(volume, where[0], 0)[where[1]] = pixels
    return volume


def hint(identifier, kind, coordinates, positive=True, target="Spleen"):
    return SpatialObject(
        id=identifier, target=target, kind=kind, coordinates=coordinates, positive=positive
    ).model_dump(mode="json")


# Pixels of a stroke


@pytest.mark.parametrize(
    "thickness,expected",
    [
        (1, {(2, c) for c in range(2, 9)}),
        (
            2,
            {(2, c) for c in range(1, 10)} | {(r, c) for r in (1, 3) for c in range(2, 9)},
        ),
    ],
)
def test_scribble_marks_a_line_of_the_requested_thickness(thickness, expected):
    where, pixels = stroke_pixels(
        stroke([[2, 2], [2, 8]]), (12, 12), filled=False, thickness=thickness
    )
    assert where is None and marked(pixels) == expected


def test_scribble_stays_connected_and_one_click_marks_a_dot():
    _, diagonal = stroke_pixels(stroke([[0, 0], [9, 5]]), (12, 12), filled=False)
    cells = sorted(marked(diagonal))
    assert cells[0] == (0, 0) and cells[-1] == (9, 5) and 10 <= len(cells) <= 15
    assert all(
        abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1
        for a, b in zip(cells, cells[1:], strict=False)
    )
    # No marked pixel is further than its own half-diagonal from the line drawn.
    assert all(abs(5 * r - 9 * c) / np.hypot(9, 5) <= np.sqrt(0.5) for r, c in cells)
    _, dot = stroke_pixels(stroke([[5, 5]]), (12, 12), filled=False, thickness=1)
    assert marked(dot) == {(5, 5)}
    _, wide = stroke_pixels(stroke([[5, 5]]), (12, 12), filled=False, thickness=2)
    assert marked(wide) == {(5, 5), (4, 5), (6, 5), (5, 4), (5, 6)}


def test_lasso_marks_the_enclosed_area_with_its_outline_and_closes_itself():
    _, pixels = stroke_pixels(stroke(SQUARE), (10, 10), filled=True)
    assert marked(pixels) == {(r, c) for r in range(2, 8) for c in range(2, 8)}
    # Drawing the same outline the other way round, or repeating the first vertex, is the same.
    for vertices in (SQUARE[::-1], [*SQUARE, SQUARE[0]]):
        assert np.array_equal(stroke_pixels(stroke(vertices), (10, 10), filled=True)[1], pixels)
    corner = [[1, 1], [1, 8], [4, 8], [4, 4], [8, 4], [8, 1]]
    _, pixels = stroke_pixels(stroke(corner), (10, 10), filled=True)
    assert pixels[2, 6] and pixels[6, 2] and pixels[4, 8] and pixels[8, 4]
    assert not pixels[5:, 5:].any() and not pixels[0].any() and not pixels[:, 0].any()


@pytest.mark.parametrize(
    "vertices",
    [[[2, 2], [2, 5], [2, 8]], [[2.1, 2.1], [2.4, 2.1], [2.1, 2.4]], [[3, 3], [3, 3], [3, 3]]],
)
def test_lasso_that_encloses_no_pixel_is_refused(vertices):
    with pytest.raises(DomainError, match=NO_AREA):
        stroke_pixels(stroke(vertices), (10, 10), filled=True)


def test_stroke_is_drawn_on_its_own_source_slice_of_any_orientation():
    shape = (8, 9, 7)
    for axis in range(3):
        vertices = [[2, 2], [5, 2], [5, 5]]
        outline = stroke([v[:axis] + [3] + v[axis:] for v in vertices])
        assert stroke_slice(outline) == (axis, 3)
        where, pixels = stroke_pixels(outline, shape, filled=True)
        volume = in_volume(shape, where, pixels)
        assert where == (axis, 3) and pixels.shape == shape[:axis] + shape[axis + 1 :]
        assert volume.any() and np.all(np.argwhere(volume)[:, axis] == 3)
    # A straight stroke fits two orientations: the open slice decides where its width goes.
    straight = stroke([[3, 2, 5], [3, 6, 5]])
    for preferred, beside, absent in ((2, (2, 4, 5), (3, 4, 4)), (0, (3, 4, 4), (2, 4, 5))):
        where, pixels = stroke_pixels(
            straight, shape, filled=False, thickness=2, preferred=preferred
        )
        volume = in_volume(shape, where, pixels)
        assert volume[3, 2:7, 5].all() and volume[beside] and not volume[absent]
    assert stroke_slice(straight, preferred=1) == (0, 3)


def test_stroke_across_slices_or_outside_the_image_is_refused():
    shape = (8, 9, 7)
    assert stroke_slice(stroke([[1, 1, 1], [2, 2, 2]])) is None
    with pytest.raises(DomainError, match=ONE_SLICE):
        stroke_pixels(stroke([[1, 1, 1], [2, 2, 2]]), shape, filled=False)
    for vertices in ([[7.5, 0, 0]], [[0, 0, 7]], [[1, 1]]):
        with pytest.raises(DomainError, match=OUTSIDE):
            stroke_pixels(stroke(vertices), shape, filled=False)
    # The last voxel is inside.
    assert stroke_pixels(stroke([[7, 8, 6]]), shape, filled=False)[1].sum() == 1


# Contracts


def test_stored_prompts_of_points_and_boxes_still_load():
    earlier = {"box": [[1, 2], [4, 5]], "points": [{"coordinates": [2, 3], "positive": True}]}
    loaded = SpatialPrompt.model_validate(earlier)
    assert loaded.scribbles == [] and loaded.lassos == []
    assert loaded.model_dump() == earlier | {"scribbles": [], "lassos": []}
    context = AssistantContext.model_validate(
        {"spatial_objects": [{"id": "b", "kind": "box", "coordinates": [[1, 2], [4, 5]]}]}
    )
    assert context.interaction_mode == "navigate" and context.spatial_objects[0].kind == "box"


def test_one_include_stroke_is_a_prompt_and_exclusions_alone_are_not():
    assert SpatialPrompt(scribbles=[stroke([[1, 2, 3]])]).box is None
    assert SpatialPrompt(lassos=[stroke(on_slice(SQUARE))]).points == []
    with pytest.raises(
        ValidationError, match="Add an include scribble, a lasso, a positive point or a box"
    ):
        SpatialPrompt(scribbles=[stroke([[1, 2, 3]], positive=False)])
    with pytest.raises(ValidationError, match="Include at least one positive point or a box"):
        SpatialPrompt(points=[PromptPoint(coordinates=[1, 2], positive=False)])
    with pytest.raises(ValidationError, match="matching source dimensions"):
        SpatialPrompt(points=[PromptPoint(coordinates=[1, 2])], scribbles=[stroke([[1, 2, 3]])])


def test_strokes_are_bounded():
    line = [[1, 1, 1]] * 256
    assert len(SpatialObject(id="s", kind="scribble", coordinates=line).coordinates) == 256
    assert SpatialObject(id="s", kind="scribble", coordinates=line[:1]).positive
    with pytest.raises(ValidationError):
        SpatialObject(id="s", kind="scribble", coordinates=[*line, [1, 1, 1]])
    with pytest.raises(ValidationError):
        stroke([*line, [1, 1, 1]])
    for build in (
        lambda: SpatialObject(id="l", kind="lasso", coordinates=line[:2]),
        lambda: SpatialPrompt(lassos=[stroke(line[:2])]),
    ):
        with pytest.raises(ValidationError, match="A lasso needs at least three vertices"):
            build()
    with pytest.raises(ValidationError, match="Provide one point or two box corners"):
        SpatialObject(id="p", kind="point", coordinates=line[:3])
    assert len(SpatialPrompt(scribbles=[stroke(line)] * 16).scribbles) == 16
    with pytest.raises(ValidationError, match="Thin the scribbles and lassos to 4096 vertices"):
        SpatialPrompt(scribbles=[stroke(line)] * 16, lassos=[stroke(line[:3])])
    objects = [
        {"id": f"s{n}", "kind": "scribble", "coordinates": line, "target": "Spleen"}
        for n in range(17)
    ]
    assert len(AssistantContext(spatial_objects=objects[:16]).spatial_objects) == 16
    with pytest.raises(ValidationError, match="Thin the scribbles and lassos to 4096 vertices"):
        AssistantContext(spatial_objects=objects)


def test_only_nninteractive_declares_strokes_and_video_never_does(client, http):
    http.app.state.services.presets.enabled = True
    project = client.post("/api/projects", {"name": "Declared inputs"})
    models = client.get(f"/api/projects/{project['id']}/models")
    interactive = {m["provider"]: m["interaction"]["inputs"] for m in models if m["interaction"]}
    assert {"nninteractive", "sam2", "medsam2"} <= interactive.keys()
    for provider, inputs in interactive.items():
        assert STROKES & inputs.keys() == (STROKES if provider == "nninteractive" else set())
    assert {interactive["nninteractive"][key] for key in STROKES} == {"slice"}
    assert interactive["nninteractive"]["box"] == "slice"
    with pytest.raises(ValidationError, match="Scribbles and lassos are not available for video"):
        InteractionCapabilities(
            inputs={"positive_point": "slice", "lasso": "slice"},
            output_scopes=["current_slice"],
            video_scopes=["frame"],
        )


def test_video_requests_refuse_strokes():
    shared = {"editor_id": "e", "base_revision": 0, "label_id": 1, "draft_signature": "a" * 64}
    prompt = {"points": [{"coordinates": [12, 18]}]}
    interactive = shared | {"model_id": "m", "frame": 1, "spatial_prompt": prompt}
    tracking = shared | {
        "client_id": None,
        "seed": {"frame": 0, "box": [1, 2, 20, 30]},
        "spatial_prompt": prompt,
    }
    line = [{"coordinates": [[3, 4], [5, 6], [7, 4]]}]
    for contract, body in (
        (VideoInteractiveRequest, interactive),
        (VideoTrackingRequest, tracking),
    ):
        assert contract.model_validate(body).spatial_prompt.points
        for kind in ("scribbles", "lassos"):
            refused = body | {"spatial_prompt": prompt | {kind: line}}
            with pytest.raises(ValidationError, match="not available for video"):
                contract.model_validate(refused)
    assert VideoTrackingRequest.model_validate(tracking | {"spatial_prompt": None})


# From the viewer's hints to the model's prompt


def test_prompt_takes_the_target_strokes_of_the_open_slice_or_of_the_volume():
    objects = [
        SpatialObject.model_validate(item)
        for item in (
            hint("s1", "scribble", on_slice([[2, 2], [2, 8]])),
            hint("s2", "scribble", on_slice([[5, 5], [6, 6]]), positive=False),
            hint("l1", "lasso", on_slice(SQUARE)),
            hint("s3", "scribble", on_slice([[2, 2], [2, 8]], 6)),
            hint("other", "scribble", on_slice([[9, 9]]), target="Liver"),
            hint("p", "point", on_slice([[4, 4]])),
        )
    ]
    scope = SliceScope(axis=2, index=4)
    inputs = declared.MODELS["nninteractive"].interaction.inputs
    prompt = prompt_for(objects, scope, "spleen", inputs=inputs)
    assert [s.positive for s in prompt.scribbles] == [True, False]
    assert prompt.scribbles[0].coordinates == on_slice([[2, 2], [2, 8]])
    assert prompt.lassos == [stroke(on_slice(SQUARE))] and len(prompt.points) == 1
    full = prompt_for(objects, scope, "Spleen", full_volume=True, inputs=inputs)
    assert [s.coordinates[0][2] for s in full.scribbles] == [4, 4, 6]
    # A stroke is never dropped for a model that cannot read it: that model refuses it.
    # A point such a model cannot read is left out, as before.
    for unread in (declared.MODELS["sam2"].interaction.inputs, {"box": "slice"}):
        kept = prompt_for(objects, scope, "Spleen", inputs=unread)
        assert len(kept.scribbles) == 2 and len(kept.lassos) == 1
        assert len(kept.points) == ("positive_point" in unread)
    with pytest.raises(DomainError, match="Add a box, a lasso, a positive point or an include"):
        prompt_for(objects[1:2], scope, "Spleen", inputs=inputs)
    with pytest.raises(DomainError, match="Add a box or positive point for this target"):
        prompt_for(objects[1:2], scope, "Spleen", inputs=declared.MODELS["sam2"].interaction.inputs)


def asset(shape=(20, 22, 10)):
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


def model(provider="nninteractive"):
    name = declared.MODELS[provider].name
    return ModelRecord(project_id="p", name=name, provider=provider, label_ids=[0], read_only=True)


def request(spatial, *, full=False, index=4, **fields):
    return AnnotateRequest(
        slice=SliceScope(axis=2, index=index, window=(0, 100)),
        all_slices=full,
        spatial_prompt=spatial,
        **fields,
    )


def test_model_accepts_strokes_it_declares():
    spatial = SpatialPrompt(
        scribbles=[stroke(on_slice([[2, 2], [2, 8]])), stroke(on_slice([[9, 9]]), positive=False)],
        lassos=[stroke(on_slice(SQUARE))],
    )
    assert spatial_annotation.validate(asset(), request(spatial), model(), [1]) == spatial
    # In the whole volume a stroke may lie on any slice of any orientation.
    elsewhere = SpatialPrompt(scribbles=[stroke([[3, 2, 1], [3, 9, 8]])])
    assert spatial_annotation.validate(asset(), request(elsewhere, full=True), model(), [1])


@pytest.mark.parametrize(
    "spatial,full,provider,sentence",
    [
        (
            {"scribbles": [{"coordinates": on_slice([[2, 2], [2, 8]])}]},
            False,
            "sam2",
            "SAM 2.1 does not accept positive scribble inputs.",
        ),
        (
            {
                "points": [{"coordinates": [4, 4, 4]}],
                "scribbles": [{"coordinates": on_slice([[2, 2]]), "positive": False}],
            },
            False,
            "medsam2",
            "MedSAM2 does not accept negative scribble inputs.",
        ),
        (
            {"lassos": [{"coordinates": on_slice(SQUARE)}]},
            False,
            "sam2",
            "SAM 2.1 does not accept lasso inputs.",
        ),
        (
            {
                "points": [{"coordinates": [4, 4, 4]}],
                "lassos": [{"coordinates": on_slice(SQUARE), "positive": False}],
            },
            False,
            "nninteractive",
            "A lasso marks a region to include. Use an exclude scribble to remove one.",
        ),
        (
            {"scribbles": [{"coordinates": [[2, 2, 4], [3, 3, 5]]}]},
            True,
            "nninteractive",
            ONE_SLICE,
        ),
        (
            {"scribbles": [{"coordinates": on_slice([[2, 2], [2, 8]], 6)}]},
            False,
            "nninteractive",
            "Draw scribbles and lassos on the selected source slice.",
        ),
        (
            {"lassos": [{"coordinates": on_slice([[2, 2], [2, 5], [2, 8]])}]},
            False,
            "nninteractive",
            NO_AREA,
        ),
        (
            {"scribbles": [{"coordinates": on_slice([[2, 2], [2, 22]])}]},
            False,
            "nninteractive",
            OUTSIDE,
        ),
        (
            {"scribbles": [{"coordinates": [[2, 2], [2, 8]]}]},
            False,
            "nninteractive",
            OUTSIDE,
        ),
    ],
)
def test_refused_strokes_name_the_reason(spatial, full, provider, sentence):
    with pytest.raises(DomainError) as refused:
        spatial_annotation.validate(
            asset(), request(SpatialPrompt.model_validate(spatial), full=full), model(provider), [1]
        )
    assert str(refused.value) == sentence


@pytest.fixture
def strokes_on_images(monkeypatch):
    """A 2D model that declares strokes: none ships today, the rules are the model's."""
    spec = declared.MODELS["sam2"]
    inputs = {**spec.interaction.inputs, **dict.fromkeys(STROKES, "slice")}
    monkeypatch.setitem(
        declared.MODELS,
        "sam2",
        declared.SpatialModel(
            spec.name, spec.interaction.model_copy(update={"inputs": inputs, "video_scopes": []})
        ),
    )


def test_strokes_follow_the_declaration_and_never_a_selected_region(strokes_on_images):
    spatial = SpatialPrompt(scribbles=[stroke([[2, 2], [2, 8]])], lassos=[stroke(SQUARE)])
    whole = AnnotateRequest(spatial_prompt=spatial)
    assert spatial_annotation.validate(asset((20, 30)), whole, model("sam2"), [1]) == spatial
    region = AnnotateRequest(
        spatial_prompt=spatial, image_region=ImageRegion(x=1, y=1, width=12, height=12)
    )
    with pytest.raises(DomainError, match="Scribbles and lassos apply to a whole image or volume"):
        spatial_annotation.validate(asset((20, 30)), region, model("sam2"), [1])


# The nnInteractive path


def checkpoint(folder, **declared_by_checkpoint):
    folder.mkdir(exist_ok=True)
    (folder / "inference_session_class.json").write_text(json.dumps(declared_by_checkpoint))
    return folder


def segment(spatial, image, plane=None, full=True):
    return runtime.NNInteractiveSegmenter().predict_prompted(
        image, 7, model(), spatial, plane or SliceScope(axis=2, index=4), full, lambda _: None
    )


def sent(root):
    """What the worker is given: the prompt, then each stroke's kind, polarity and voxels."""
    request = json.loads((root / "request.json").read_text())
    shape = np.load(root / "image.npy").shape[:-1]
    drawn = np.load(root / "strokes.npz") if request["strokes"] else {}
    return request["spatial"], [
        (
            "lasso" if item["lasso"] else "scribble",
            item["positive"],
            marked(in_volume(shape, (item["axis"], item["index"]), drawn[f"arr_{number}"])),
        )
        for number, item in enumerate(request["strokes"])
    ]


def painted(strokes, shape):
    """A stand-in for the model: what was included, without what was excluded."""
    mask = np.zeros(shape, dtype=np.uint8)
    for positive in (True, False):
        for _, polarity, voxels in strokes:
            if polarity == positive:
                mask[tuple(np.array(sorted(voxels)).T)] = positive
    return mask


@pytest.mark.parametrize("declared_thickness", [{}, {"preferred_scribble_thickness": 1}])
def test_each_stroke_reaches_the_worker_as_its_own_pixels_of_the_checkpoint_thickness(
    tmp_path, monkeypatch, declared_thickness
):
    image = np.zeros((20, 22, 10, 1), dtype=np.float32)
    spatial = SpatialPrompt(
        scribbles=[
            stroke(on_slice([[10, 3], [10, 12]])),
            stroke([[15, 15, 6]], positive=False),
            stroke(on_slice([[4, 3], [4, 6]])),
        ],
        lassos=[stroke(on_slice(SQUARE))],
    )
    monkeypatch.setattr(
        runtime, "weights", lambda progress: checkpoint(tmp_path, **declared_thickness)
    )
    seen = []

    def run(root, progress):
        seen.append(sent(root))
        np.save(root / "mask.npy", painted(seen[-1][1], image.shape[:-1]))

    monkeypatch.setattr(runtime, "run_worker", run)
    mask = segment(spatial, image).mask
    recorded, strokes = seen[0]
    assert recorded == spatial.model_dump()
    # The checkpoint asks for scribbles two voxels thick unless it says otherwise.
    wide = not declared_thickness
    beside = {(r, c, 4) for r in (9, 11) for c in range(3, 13)} | {(10, 2, 4), (10, 13, 4)}
    around = {(14, 15, 6), (16, 15, 6), (15, 14, 6), (15, 16, 6)}
    across = {(r, c, 4) for r in (3, 5) for c in range(3, 7)} | {(4, 2, 4), (4, 7, 4)}
    # Regions first, then lines as drawn. A line inside a region keeps all its own pixels.
    assert strokes == [
        ("lasso", True, {(r, c, 4) for r in range(2, 8) for c in range(2, 8)}),
        ("scribble", True, {(10, c, 4) for c in range(3, 13)} | (beside if wide else set())),
        ("scribble", False, {(15, 15, 6)} | (around if wide else set())),
        ("scribble", True, {(4, c, 4) for c in range(3, 7)} | (across if wide else set())),
    ]
    assert np.array_equal(mask, painted(strokes, image.shape[:-1]) * 7)


def test_prompt_without_strokes_sends_the_worker_none(tmp_path, monkeypatch):
    image = np.zeros((20, 22, 10, 1), dtype=np.float32)
    monkeypatch.setattr(runtime, "weights", lambda progress: tmp_path)

    def run(root, progress):
        assert sent(root)[1] == [] and not (root / "strokes.npz").exists()
        np.save(root / "mask.npy", np.zeros(image.shape[:-1], np.uint8))

    monkeypatch.setattr(runtime, "run_worker", run)
    assert not segment(SpatialPrompt(points=[PromptPoint(coordinates=[2, 3, 4])]), image).mask.any()


def test_worker_replays_each_stroke_alone_with_inclusions_first(tmp_path, monkeypatch):
    calls = []
    shape = (6, 8, 5)
    np.save(tmp_path / "image.npy", np.zeros((*shape, 1), dtype=np.float32))
    region, line, dot, side = (np.zeros(size, dtype=bool) for size in [(6, 8)] * 3 + [(8, 5)])
    region[2:4, 4:7] = line[1, 1:4] = dot[4, 5] = side[2:5, 1] = True
    np.savez_compressed(tmp_path / "strokes.npz", region, line, dot, side)
    request = {
        "weights": "w",
        "spatial": {
            "box": [[0, 0, 2], [5, 7, 2]],
            "points": [
                {"coordinates": [4, 6, 2], "positive": False},
                {"coordinates": [2, 3, 2], "positive": True},
            ],
        },
        "strokes": [
            {"lasso": True, "positive": True, "axis": 2, "index": 3},
            {"lasso": False, "positive": True, "axis": 2, "index": 2},
            {"lasso": False, "positive": False, "axis": 2, "index": 2},
            {"lasso": False, "positive": True, "axis": 0, "index": 5},
        ],
    }
    (tmp_path / "request.json").write_text(json.dumps(request))

    class Session:
        def __init__(self, **kwargs):
            pass

        def initialize_from_trained_model_folder(self, path, use_fold):
            pass

        def set_image(self, values):
            pass

        def set_target_buffer(self, result):
            self.result = result

        def add_bbox_interaction(self, bounds, include_interaction):
            calls.append(("box", bounds, include_interaction))

        def add_point_interaction(self, coordinates, include_interaction):
            calls.append(("point", coordinates, include_interaction))

        def add_lasso_interaction(self, pixels, include_interaction):
            assert pixels.dtype == bool and pixels.shape == shape
            calls.append(("lasso", marked(pixels), include_interaction))
            self.result[pixels] = include_interaction

        def add_scribble_interaction(self, pixels, include_interaction):
            assert pixels.dtype == bool and pixels.shape == shape
            calls.append(("scribble", marked(pixels), include_interaction))
            self.result[pixels] = include_interaction

    monkeypatch.setitem(
        sys.modules,
        "nnInteractive.inference.inference_session",
        SimpleNamespace(nnInteractiveInferenceSession=Session),
    )
    worker = runpy.run_path(str(Path(runtime.__file__).with_name("worker.py")))
    worker["run"](tmp_path)
    included = [
        {(r, c, 3) for r in (2, 3) for c in (4, 5, 6)},
        {(1, c, 2) for c in (1, 2, 3)},
        {(5, r, 1) for r in (2, 3, 4)},
    ]
    # Points before strokes: a point replayed after a stroke on another object lost its object.
    assert calls == [
        ("box", [[0, 6], [0, 8], [2, 3]], True),
        ("point", (2, 3, 2), True),
        ("lasso", included[0], True),
        ("scribble", included[1], True),
        ("scribble", included[2], True),
        ("point", (4, 6, 2), False),
        ("scribble", {(4, 5, 2)}, False),
    ]
    assert marked(np.load(tmp_path / "mask.npy")) == set().union(*included)
    assert (tmp_path / "progress").read_text() == "1.0"


# The viewer's Update and the chat tools


@pytest.fixture
def volume(client, http):
    http.app.state.services.presets.enabled = True
    project = client.post("/api/projects", {"name": "Stroke prompts"})
    content = gzip.compress(nib.Nifti1Image(np.zeros((20, 22, 10), np.int16), np.eye(4)).to_bytes())
    sample = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "source.nii.gz"},
        content=content,
    ).json()
    models = {m["provider"]: m for m in client.get(f"/api/projects/{project['id']}/models")}
    return project, sample, models


def update(volume, objects, *, provider="nninteractive", scope="current_slice", **context):
    project, sample, models = volume
    return (
        f"/api/projects/{project['id']}/viewer-inference",
        {
            "scope": scope,
            "context": {
                "asset_id": sample["id"],
                "base_revision": 0,
                "model_id": models[provider]["id"],
                "slice": {"axis": 2, "index": 4, "window": [0, 100]},
                "interaction_target": "Spleen",
                "spatial_objects": objects,
                **context,
            },
        },
    )


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """The real provider with a stand-in for the isolated model process."""
    seen = []

    def run(root, progress):
        seen.append(sent(root))
        shape = np.load(root / "image.npy").shape[:-1]
        np.save(root / "mask.npy", painted(seen[-1][1], shape))

    folder = checkpoint(tmp_path / "weights", preferred_scribble_thickness=1)
    monkeypatch.setattr(runtime, "weights", lambda progress: folder)
    monkeypatch.setattr(runtime, "run_worker", run)
    return seen


OBJECTS = [
    hint("s1", "scribble", on_slice([[10, 3], [10, 12]])),
    hint("s2", "scribble", on_slice([[15, 15], [15, 18]]), positive=False),
    hint("l1", "lasso", on_slice(SQUARE)),
    hint("s3", "scribble", on_slice([[12, 3], [12, 6]], 6)),
    hint("liver", "lasso", on_slice(SQUARE), target="Liver"),
]


@pytest.mark.parametrize("scope", ["current_slice", "full"])
def test_update_replays_the_target_strokes_and_records_them(client, http, volume, worker, scope):
    project, sample, _ = volume
    path, body = update(volume, OBJECTS, scope=scope)
    calls_before = len(http.app.state.services.assistants.provider.calls)
    result = client.wait(client.post(path, body)["job_id"])
    assert len(http.app.state.services.assistants.provider.calls) == calls_before
    proposal = client.get("/api/proposals/" + result["proposal_id"])
    recorded = proposal["spatial_prompt"]
    assert recorded["box"] is None and recorded["points"] == []
    assert recorded["lassos"] == [{"coordinates": on_slice(SQUARE), "positive": True}]
    drawn = [(s["coordinates"][0][2], s["positive"]) for s in recorded["scribbles"]]
    assert drawn == [(4, True), (4, False)] + ([(6, True)] if scope == "full" else [])
    prompt, strokes = worker[0]
    assert prompt == recorded
    assert strokes == [
        ("lasso", True, {(r, c, 4) for r in range(2, 8) for c in range(2, 8)}),
        ("scribble", True, {(10, c, 4) for c in range(3, 13)}),
        ("scribble", False, {(15, c, 4) for c in range(15, 19)}),
    ] + ([("scribble", True, {(12, c, 6) for c in range(3, 7)})] if scope == "full" else [])
    label = next(
        item["id"]
        for item in client.get(f"/api/projects/{project['id']}")["labels"]
        if item["name"] == "Spleen"
    )
    mask = np.frombuffer(http.get(f"/api/proposals/{proposal['id']}/mask.bin").content, np.uint8)
    mask = mask.reshape(sample["spatial_shape"])
    assert np.array_equal(mask, painted(strokes, mask.shape) * label)
    assert mask[..., 4].sum() == label * (36 + 10) and mask[10, 12, 4] and not mask[15, 16, 4]
    assert client.get("/api/assets/" + sample["id"])["revision"] == 0
    body["context"]["base_revision"] = 9
    assert http.post(path, json=body).status_code == 409


@pytest.mark.parametrize(
    "objects,provider,scope,sentence",
    [
        (OBJECTS[:1], "sam2", "current_slice", "SAM 2.1 does not accept positive scribble inputs."),
        (OBJECTS[2:3], "medsam2", "current_slice", "MedSAM2 does not accept lasso inputs."),
        (
            [OBJECTS[0], hint("l", "lasso", on_slice(SQUARE), positive=False)],
            "nninteractive",
            "current_slice",
            "A lasso marks a region to include. Use an exclude scribble to remove one.",
        ),
        (
            [hint("s", "scribble", [[2, 2, 4], [3, 3, 5]])],
            "nninteractive",
            "full",
            ONE_SLICE,
        ),
        (
            [hint("l", "lasso", on_slice([[2, 2], [2, 5], [2, 8]]))],
            "nninteractive",
            "current_slice",
            NO_AREA,
        ),
        (
            [hint("s", "scribble", on_slice([[2, 2], [2, 30]]))],
            "nninteractive",
            "current_slice",
            OUTSIDE,
        ),
        (
            [hint("s", "scribble", on_slice([[-2, 2], [2, 8]]))],
            "nninteractive",
            "current_slice",
            OUTSIDE,
        ),
        (
            OBJECTS[1:2],
            "nninteractive",
            "current_slice",
            "Add a box, a lasso, a positive point or an include scribble for this target "
            "before running the spatial model.",
        ),
        (
            OBJECTS[3:4],
            "nninteractive",
            "current_slice",
            "Add a box, a lasso, a positive point or an include scribble for this target "
            "before running the spatial model.",
        ),
    ],
)
def test_update_refuses_with_a_sentence_before_any_job(
    client, http, volume, worker, objects, provider, scope, sentence
):
    _, sample, _ = volume
    path, body = update(volume, objects, provider=provider, scope=scope)
    refused = http.post(path, json=body)
    assert refused.status_code == 422 and refused.json()["detail"] == sentence
    assert worker == [] and http.app.state.services.store.list(Proposal) == []
    assert client.get("/api/assets/" + sample["id"])["revision"] == 0


def test_update_refuses_more_vertices_than_a_request_may_carry(http, volume, worker):
    line = on_slice([[2, c % 20] for c in range(256)])
    path, body = update(volume, [hint(f"s{n}", "scribble", line) for n in range(17)])
    refused = http.post(path, json=body)
    assert refused.status_code == 422 and "4096 vertices" in refused.text and worker == []
    body["context"]["spatial_objects"] = [hint("s", "scribble", line) | {"coordinates": line * 2}]
    assert http.post(path, json=body).status_code == 422 and worker == []


@pytest.mark.parametrize("kind,flat", [("scribble", [[2, 2], [2, 8]]), ("point", [[2, 2]])])
def test_update_refuses_hints_of_mixed_dimensions_with_a_sentence(http, volume, worker, kind, flat):
    objects = [hint("flat", kind, flat), hint("p", "point", on_slice([[4, 4]]))]
    path, body = update(volume, objects, scope="full")
    refused = http.post(path, json=body)
    assert refused.status_code == 422 and worker == []
    assert refused.json()["detail"] == "Viewer input dimensions do not match the source image."


def test_update_with_strokes_needs_a_role_in_the_project(client, http, volume, worker):
    project, _, _ = volume
    path, body = update(volume, OBJECTS)
    person = {"username": "visitor", "password": "test-password-1234"}
    user = client.post("/api/auth/users", person)
    members = f"/api/projects/{project['id']}/members"
    member = client.request("PUT", members, {"user_id": user["id"], "roles": ["annotator"]})
    client.request("DELETE", f"{members}/{member['id']}")
    http.post("/api/auth/login", json=person).raise_for_status()
    refused = http.post(path, json=body)
    assert refused.status_code == 403 and worker == []


def tools(http, volume, message="", **context):
    project, sample, models = volume
    service = http.app.state.services
    return catalog(
        ToolContext(
            service,
            project["id"],
            service.store.list(User)[0],
            AssistantContext(
                asset_id=sample["id"],
                base_revision=0,
                slice=SliceScope(axis=2, index=4),
                **context,
            ),
            message,
        )
    )


@pytest.mark.parametrize(
    "mode,words",
    [
        ("positive_scribble", "include scribble"),
        ("negative_scribble", "exclude scribble"),
        ("lasso", "lasso"),
    ],
)
def test_chat_switches_to_a_stroke_tool_only_where_it_can_be_drawn(http, volume, mode, words):
    _, _, models = volume
    drawn = [SpatialObject.model_validate(item) for item in OBJECTS]
    context = {
        "model_id": models["nninteractive"]["id"],
        "interaction_target": "Spleen",
        "spatial_objects": drawn,
    }
    call = ToolCall(id="mode", name="set_interaction_mode", arguments={"mode": mode})
    registry = tools(
        http, volume, viewer_actions=["set_interaction_mode", "stroke_prompts"], **context
    )
    reply = registry.execute(call)
    assert reply.job_id is None and reply.message.startswith(f"Activating {words} prompts")
    assert reply.data["client_action"] == "set_interaction_mode" and reply.data["mode"] == mode
    assert reply.data["target"] == "Spleen" and reply.data["expected"] == OBJECTS
    # A viewer build without the stroke tools is never sent a mode it cannot show.
    older = tools(http, volume, viewer_actions=["set_interaction_mode"], **context)
    with pytest.raises(DomainError) as refused:
        older.execute(call)
    assert str(refused.value) == "Open Slicer or OHIF to draw scribbles and lassos."
    assert (
        older.execute(
            ToolCall(id="box", name="set_interaction_mode", arguments={"mode": "box"})
        ).data["mode"]
        == "box"
    )
    for provider in ("sam2", "medsam2"):
        other = tools(
            http,
            volume,
            viewer_actions=["set_interaction_mode", "stroke_prompts"],
            **context | {"model_id": models[provider]["id"]},
        )
        with pytest.raises(DomainError) as refused:
            other.execute(call)
        name = models[provider]["name"]
        assert str(refused.value) == f"{name} does not support {mode.replace('_', ' ')} input."


def test_chat_never_offers_stroke_tools_for_video():
    from monailabel.server.assistant_tools.videos import interaction_mode

    for mode in sorted(STROKES):
        with pytest.raises(DomainError) as refused:
            interaction_mode(SimpleNamespace(), mode, None, None)
        assert str(refused.value) == "Scribbles and lassos are not available for video."


def edit(http, volume, arguments, objects=OBJECTS):
    project, sample, _ = volume
    http.app.state.services.assistants.provider.queue = [
        ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="edit", name="edit_spatial_prompts", arguments=arguments)],
        )
    ]
    return http.post(
        f"/api/projects/{project['id']}/assistant",
        json={
            "message": "Edit my hints",
            "context": {
                "asset_id": sample["id"],
                "base_revision": 0,
                "slice": {"axis": 2, "index": 4, "window": [0, 100]},
                "viewer_actions": ["edit_spatial_prompts"],
                "spatial_objects": list(objects),
            },
        },
    )


@pytest.mark.parametrize(
    "arguments,removed",
    [
        ({"kind": "scribble", "polarity": "all", "target": "Spleen"}, ["s1", "s2"]),
        ({"kind": "scribble", "polarity": "negative", "target": "Spleen"}, ["s2"]),
        (
            {"kind": "scribble", "polarity": "all", "scope": "full", "all_targets": True},
            ["s1", "s2", "s3"],
        ),
        ({"kind": "lasso", "polarity": "all", "target": "Spleen"}, ["l1"]),
        ({"kind": "lasso", "polarity": "all", "all_targets": True}, ["l1", "liver"]),
        ({"kind": "all", "polarity": "all", "all_targets": True, "scope": "full"}, None),
    ],
)
def test_chat_clears_strokes_by_kind_polarity_target_and_scope(http, volume, arguments, removed):
    response = edit(http, volume, {"operation": "clear", **arguments})
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["client_action"] == "edit_spatial_prompts" and data["upsert"] == []
    assert data["remove"] == (removed or [item["id"] for item in OBJECTS])
    assert data["expected"] == OBJECTS


@pytest.mark.parametrize("operation", ["add", "move"])
@pytest.mark.parametrize("kind", ["scribble", "lasso"])
def test_chat_never_draws_or_moves_a_stroke(http, volume, operation, kind):
    response = edit(
        http,
        volume,
        {
            "operation": operation,
            "kind": kind,
            "polarity": "positive",
            "target": "Spleen",
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Draw scribbles and lassos in the viewer. Chat can switch to the tool "
        "or clear what was drawn."
    )


def test_strokes_on_an_image_reach_a_model_that_declares_them(
    client, http, monkeypatch, strokes_on_images
):
    service = http.app.state.services
    service.presets.enabled = True
    labels = [{"id": 0, "name": "Background", "color": "#000000"}]
    labels.append({"id": 1, "name": "Object", "color": "#00ff00"})
    project = client.post("/api/projects", {"name": "Image strokes", "labels": labels})
    content = io.BytesIO()
    Image.fromarray(np.zeros((20, 30), dtype=np.uint8)).save(content, format="PNG")
    sample = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "test.png"},
        content=content.getvalue(),
    ).json()
    sam = next(
        m for m in client.get(f"/api/projects/{project['id']}/models") if m["provider"] == "sam2"
    )
    assert sam["interaction"]["inputs"].keys() >= STROKES
    received = []

    def predict(image, label, selected, spatial, plane, full, progress):
        received.append(spatial)
        return Prediction(np.zeros(image.shape[:-1], np.uint8))

    monkeypatch.setattr(
        service.models, "spatial_provider", lambda model: SimpleNamespace(predict_prompted=predict)
    )
    prompt = {"lassos": [{"coordinates": SQUARE}], "scribbles": [{"coordinates": [[1, 1], [1, 9]]}]}
    path = "/api/assets/" + sample["id"] + "/annotate"
    body = {"model_id": sam["id"], "label_ids": [1], "spatial_prompt": prompt}
    client.wait(client.post(path, body)["id"])
    assert received == [SpatialPrompt.model_validate(prompt)]
    region = {"x": 1, "y": 1, "width": 12, "height": 12}
    refused = http.post(path, json=body | {"image_region": region})
    assert refused.status_code == 422 and len(received) == 1
    assert refused.json()["detail"] == "Scribbles and lassos apply to a whole image or volume."


# Opt-in: the real model on the GPU


@pytest.mark.skipif(
    os.environ.get("MONAILABEL_TEST_NNINTERACTIVE_GPU") != "1",
    reason="Opt-in local nnInteractive GPU prediction",
)
def test_nninteractive_segments_what_was_scribbled_and_lassoed(client, http):
    http.app.state.services.presets.enabled = True
    project = client.post("/api/projects", {"name": "Stroke prompts on the GPU"})
    grid = np.stack(np.meshgrid(np.arange(72), np.arange(64), np.arange(40), indexing="ij"))
    first = ((grid - np.reshape([22, 22, 20], (3, 1, 1, 1))) ** 2).sum(axis=0) <= 10**2
    second = ((grid - np.reshape([50, 42, 20], (3, 1, 1, 1))) ** 2).sum(axis=0) <= 9**2
    values = np.random.default_rng(7).normal(-900, 20, grid.shape[1:])
    values[first | second] += 1100
    content = gzip.compress(nib.Nifti1Image(values.astype(np.int16), np.eye(4)).to_bytes())
    sample = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "spheres.nii.gz"},
        content=content,
    ).json()
    models = {m["provider"]: m for m in client.get(f"/api/projects/{project['id']}/models")}
    volume = project, sample, models
    scribble = hint("s", "scribble", on_slice([[16, 22], [22, 26], [28, 22]], 20))
    lasso = hint(
        "l", "lasso", on_slice([[40, 32], [40, 52], [60, 52], [60, 32]], 20), target="Liver"
    )
    inside = hint("i", "scribble", on_slice([[44, 38], [56, 46]], 20))
    below = hint("x", "scribble", on_slice([[52, 36], [57, 42], [52, 48]], 20), positive=False)

    def predicted(objects, target="Spleen", scope="full"):
        path, body = update(volume, objects, scope=scope, interaction_target=target)
        body["context"]["slice"] = {"axis": 2, "index": 20}
        result = client.wait(client.post(path, body)["job_id"], timeout=600)
        mask = http.get(f"/api/proposals/{result['proposal_id']}/mask.bin").content
        return np.frombuffer(mask, np.uint8).reshape(sample["spatial_shape"]) > 0

    def overlap(mask, truth):
        return 2 * np.count_nonzero(mask & truth) / (mask.sum() + truth.sum())

    # One scribble on one slice segments the first sphere through the volume, not the other.
    mask = predicted([scribble, lasso])
    assert overlap(mask, first) > 0.9 and not (mask & second).any()
    # The slice scope keeps the same answer on the open slice only.
    mask = predicted([scribble, lasso], scope="current_slice")
    assert overlap(mask[..., 20], first[..., 20]) > 0.9 and not mask[..., :20].any()
    assert not mask[..., 21:].any()
    # A lasso around the second sphere on one slice segments that sphere.
    mask = predicted([scribble, lasso], "Liver")
    assert overlap(mask, second) > 0.9 and not (mask & first).any()
    # Two scribbles on separate objects of one target keep both objects whole.
    mask = predicted([scribble, inside])
    assert (mask & first).sum() > 0.9 * first.sum() and (mask & second).sum() > 0.9 * second.sum()
    assert mask.sum() < 1.2 * (first.sum() + second.sum())
    # A point on one object and a scribble on the other keep both objects whole. Replayed
    # after the scribble, the point's sphere came out at a tenth of its size.
    mask = predicted([scribble, hint("p", "point", on_slice([[50, 42]], 20))])
    assert (mask & first).sum() > 0.9 * first.sum() and (mask & second).sum() > 0.9 * second.sum()
    # An exclude scribble takes out the part of the sphere it was drawn in and keeps the rest.
    whole, cut = predicted([inside]), predicted([inside, below])
    assert cut[52:].sum() < 0.7 * whole[52:].sum() and cut[:49].sum() > 0.8 * whole[:49].sum()
    assert client.get("/api/assets/" + sample["id"])["revision"] == 0
