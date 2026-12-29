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

"""Annotating, submitting, reviewing, training on and exporting regions of whole slides."""

import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
from slide_fixture import LZW, picture, pyramid, write_slide

from monailabel.client.verify import verify_export
from monailabel.core.errors import Conflict, DomainError
from monailabel.core.evaluation import EvaluationSet, EvaluationSetPublish
from monailabel.core.models import (
    AnnotateRequest,
    Asset,
    ImageRegion,
    ImageTiling,
    Job,
    ModelRecord,
    Project,
    Snapshot,
    SpatialPrompt,
)
from monailabel.core.ports import IGNORE_LABEL, Prediction
from monailabel.core.review_units import SlideRegionSubmission
from monailabel.server.access import SLIDE_ROUTES
from monailabel.server.deletion import cleanup_storage
from monailabel.server.learning_data.arrays import SampleArrays
from monailabel.server.slides import reader, regions, service
from monailabel.server.slides.reader import SlideReader

LABELS = [
    {"id": 0, "name": "Background", "color": "#000000"},
    {"id": 1, "name": "Nuclei", "color": "#00ff00"},
    {"id": 2, "name": "Stroma", "color": "#ff0000"},
]
PASSWORD = "test-password-1234"
WHOLE = "Whole slides are read by region. Select a region instead of using the whole image."
REGION = {"x": 40, "y": 30, "width": 64, "height": 48}


def add_slide(http, tmp_path, project, seed=0, group="patient-1", split="train"):
    source = picture(150, 200, seed=seed)
    path = tmp_path / f"slide-{seed}.tif"
    write_slide(path, pyramid(source, 3, tile=32, compression=LZW))
    response = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": f"slide-{seed}.tif", "group_id": group, "split": split},
        content=path.read_bytes(),
    )
    assert response.status_code == 201, response.text
    assert response.json()["slide"]
    return response.json(), source


@pytest.fixture
def setup(client, http, tmp_path, monkeypatch):
    # Let a picture of a few thousand pixels count as too large to decode whole.
    monkeypatch.setattr(service, "MAX_IMAGE_PIXELS", 5000)
    project = client.post("/api/projects", {"name": "Slides", "labels": LABELS})
    asset, source = add_slide(http, tmp_path, project)
    model = client.post(
        f"/api/projects/{project['id']}/models",
        {
            "name": "Fixture model",
            "provider": "http-mask",
            "label_ids": [0, 1, 2],
            "config": {"url": "http://unused.test/predict"},
        },
    )
    return project, asset, model, source


def local_mask(region=REGION, label=1):
    mask = np.zeros((region["height"], region["width"]), dtype=np.uint8)
    mask[4:20, 6:30] = label
    return mask


def submit(http, asset, region=REGION, mask=None, revision=0, labels=(0, 1), **extra):
    mask = local_mask(region) if mask is None else mask
    metadata = {
        "region": region,
        "base_revision": revision,
        "covered_labels": list(labels),
        **extra,
    }
    return http.post(
        f"/api/assets/{asset['id']}/slide/region-submissions",
        files={
            "metadata": (None, json.dumps(metadata)),
            "mask": ("mask.bin", bytes(mask) if isinstance(mask, bytes) else mask.tobytes()),
        },
    )


def units(client, project):
    return client.get(f"/api/projects/{project['id']}/review-units")


def accept(client, unit):
    return client.post(
        f"/api/review-units/{unit['id']}/decision",
        {"base_revision": unit["revision"], "verdict": "accepted"},
    )


def member(client, project, name, role):
    user = client.post("/api/auth/users", {"username": name, "password": PASSWORD})
    client.request(
        "PUT", f"/api/projects/{project['id']}/members", {"user_id": user["id"], "roles": [role]}
    )
    return user


def sign_in(http, name):
    response = http.post("/api/auth/login", json={"username": name, "password": PASSWORD})
    assert response.status_code == 200, response.text


class Segmenter:
    def __init__(self):
        self.calls = []

    def predict(self, image, labels, prompt, model):
        self.calls.append(image.copy())
        result = np.zeros(image.shape[:2], dtype=np.uint8)
        result[2:6, 3:9] = 1
        result[-1, -1] = 1
        return Prediction(result)


def annotate(client, http, project, asset, model, region):
    reply = client.post(
        f"/api/projects/{project['id']}/assistant",
        {
            "message": "annotate nuclei inside this region",
            "context": {"asset_id": asset["id"], "model_id": model["id"], "image_region": region},
        },
    )
    outcome = client.wait(reply["job_id"])
    proposal = client.get("/api/proposals/" + outcome["proposal_id"])
    content = http.get(f"/api/proposals/{proposal['id']}/mask.bin").content
    return proposal, content


# --- Annotation -----------------------------------------------------------------------


@pytest.mark.parametrize("irregular", [False, True])
def test_a_region_is_annotated_from_stored_pixels_into_a_mask_of_its_own_size(
    client, http, setup, monkeypatch, irregular
):
    project, asset, model, source = setup
    region = dict(REGION)
    inside = np.ones((48, 64), dtype=bool)
    if irregular:
        region["runs"] = [[0, 64 * 47]]
        inside[-1] = False
    segmenter = Segmenter()
    services = http.app.state.services
    services.models.providers["http-mask"] = segmenter
    # A model reads the stored pixels; the JPEG tiles a viewer shows are never its input.
    monkeypatch.setattr(
        service.Slides, "region", lambda *a, **k: pytest.fail("A display tile was read.")
    )
    read = []
    original = SlideReader.region
    monkeypatch.setattr(
        SlideReader, "region", lambda self, *a: read.append(a) or original(self, *a)
    )
    proposal, content = annotate(client, http, project, asset, model, region)
    assert read == [(0, 40, 30, 64, 48)]
    expected = source[30:78, 40:104].astype(np.float32) / np.float32(255)
    np.testing.assert_array_equal(
        segmenter.calls[0], np.where(inside[..., None], expected, 0) if irregular else expected
    )
    assert proposal["image_region"] == region | {"runs": region.get("runs")}
    assert proposal["base_revision"] == 0 and proposal["status"] == "pending"
    mask = np.frombuffer(content, dtype=np.uint8).reshape(48, 64)
    assert (mask[2:6, 3:9] == 1).all() and mask[-1, -1] == (0 if irregular else 1)
    assert np.count_nonzero(mask) == 24 + (0 if irregular else 1)
    # Nothing the size of the slide was stored, and the slide itself is unchanged.
    stored = {
        services.artifacts.array(p.name).shape for p in services.artifacts.root.rglob("*.npy")
    }
    assert stored == {(48, 64)}
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0


def test_a_whole_slide_is_never_annotated_as_one_image(client, http, setup, monkeypatch):
    project, asset, model, _ = setup
    services = http.app.state.services
    monkeypatch.setattr(
        SlideReader, "region", lambda *a, **k: pytest.fail("No slide pixels may be read.")
    )
    context = {"asset_id": asset["id"], "model_id": model["id"]}
    full = http.post(
        f"/api/projects/{project['id']}/assistant",
        json={"message": "annotate the full image for nuclei", "context": context},
    )
    assert full.status_code == 422 and full.json()["detail"] == WHOLE
    region = ImageRegion(**REGION)
    with pytest.raises(DomainError, match="Select a region instead of using the whole image"):
        services.annotations.annotate(asset["id"], AnnotateRequest(label_ids=[1]))
    # Tiling walks the whole image, and the contract keeps it apart from a region.
    with pytest.raises(DomainError, match="Select a region instead of using the whole image"):
        services.annotations.annotate(
            asset["id"], AnnotateRequest(label_ids=[1], image_tiling=ImageTiling())
        )
    with pytest.raises(ValueError, match="tiling is for the full image"):
        AnnotateRequest(label_ids=[1], image_region=region, image_tiling=ImageTiling())
    for outside in ({"x": 180, "y": 30, "width": 64, "height": 48}, {"x": 0, "y": 140} | {}):
        outside = {"width": 16, "height": 16} | outside
        with pytest.raises(DomainError, match="Select a region inside"):
            services.annotations.annotate(
                asset["id"],
                AnnotateRequest(
                    label_ids=[1], model_id=model["id"], image_region=ImageRegion(**outside)
                ),
            )
    # The route keyed by the image stays closed: region work goes through the project.
    by_image = http.post(
        f"/api/assets/{asset['id']}/annotate", json={"label_ids": [1], "image_region": REGION}
    )
    assert by_image.status_code == 422 and by_image.json()["detail"] == WHOLE
    assert client.get(f"/api/projects/{project['id']}/jobs") == []


def test_a_region_is_not_annotated_across_a_submitted_one(client, http, setup, monkeypatch):
    project, asset, model, _ = setup
    assert submit(http, asset).status_code == 201
    monkeypatch.setattr(
        SlideReader, "region", lambda *a, **k: pytest.fail("No slide pixels may be read.")
    )
    crossing = http.post(
        f"/api/projects/{project['id']}/assistant",
        json={
            "message": "annotate nuclei inside this region",
            "context": {
                "asset_id": asset["id"],
                "model_id": model["id"],
                "image_region": REGION | {"x": 60},
            },
        },
    )
    assert crossing.status_code == 409 and "overlaps Region 1" in crossing.json()["detail"]


def test_annotating_a_submitted_region_starts_from_its_saved_labels(client, http, setup):
    project, asset, model, _ = setup
    saved = np.zeros((48, 64), dtype=np.uint8)
    saved[30:40, 30:50] = 2
    assert submit(http, asset, mask=saved, labels=(0, 1, 2)).status_code == 201
    http.app.state.services.models.providers["http-mask"] = Segmenter()
    proposal, content = annotate(client, http, project, asset, model, REGION)
    mask = np.frombuffer(content, dtype=np.uint8).reshape(48, 64)
    assert (mask[30:40, 30:50] == 2).all() and (mask[2:6, 3:9] == 1).all()
    # The proposal names the revision of the region it was made from.
    assert proposal["base_revision"] == 1
    stale = submit(http, asset, mask=mask, revision=0, proposal_id=proposal["id"])
    assert stale.status_code == 409
    done = submit(http, asset, mask=mask, revision=1, labels=(0, 1, 2), proposal_id=proposal["id"])
    assert done.status_code == 201 and done.json()["revision"] == 2
    assert client.get("/api/proposals/" + proposal["id"])["status"] == "accepted"
    again = submit(http, asset, mask=local_mask(), revision=2, proposal_id=proposal["id"])
    assert again.status_code == 409 and "not pending" in again.json()["detail"]


def panel_context(asset, model, region=None, revision=None, target="Nuclei"):
    """What the QuPath panel sends with a prompt and with its Update button."""
    context = {
        "asset_id": asset["id"],
        "viewer_actions": ["set_interaction_mode", "edit_spatial_prompts", "undo", "submit"],
        "image_tiling": {"tile_size": 256, "overlap": 32},
        "interaction_target": target,
        "interaction_mode": "navigate",
        "spatial_objects": [],
        "model_id": model["id"],
    }
    if region:
        context["image_region"] = region
    if revision is not None:
        context["base_revision"] = revision
    return context


def test_the_update_button_and_chat_annotate_a_region_at_its_own_revision(client, http, setup):
    project, asset, model, _ = setup
    http.app.state.services.models.providers["http-mask"] = Segmenter()
    prefix = f"/api/projects/{project['id']}"

    def press(context, scope="selected_region"):
        return http.post(prefix + "/viewer-inference", json={"context": context, "scope": scope})

    def ask(context):
        body = {"message": "annotate nuclei inside this region", "context": context}
        return http.post(prefix + "/assistant", json=body)

    def proposed(response):
        assert response.status_code == 200, response.text
        outcome = client.wait(response.json()["job_id"])
        proposal = client.get("/api/proposals/" + outcome["proposal_id"])
        return proposal, http.get(f"/api/proposals/{proposal['id']}/mask.bin").content

    # A region that was never submitted is at revision 0, for the button as for chat.
    new = panel_context(asset, model, REGION, 0)
    pressed, pressed_mask = proposed(press(new))
    asked, asked_mask = proposed(ask(new))
    assert pressed["image_region"] == asked["image_region"] == REGION | {"runs": None}
    assert pressed["base_revision"] == asked["base_revision"] == 0
    assert pressed_mask == asked_mask and len(pressed_mask) == 64 * 48
    # Another region moves the slide's revision; this region is still at its own.
    assert submit(http, asset, mask=local_mask()).status_code == 201
    other = REGION | {"x": 120, "y": 100, "width": 32, "height": 32}
    assert submit(http, asset, region=other, mask=local_mask(other)).status_code == 201
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 2
    current = panel_context(asset, model, REGION, 1)
    assert proposed(press(current))[0]["base_revision"] == 1
    assert proposed(ask(current))[0]["base_revision"] == 1
    # A viewer that shows another revision of the region is refused before a model runs.
    calls = len(http.app.state.services.models.providers["http-mask"].calls)
    for revision in (0, 2):
        outdated = panel_context(asset, model, REGION, revision)
        for response in (press(outdated), ask(outdated)):
            assert response.status_code == 409, response.text
            assert "changed" in response.json()["detail"]
    assert len(http.app.state.services.models.providers["http-mask"].calls) == calls
    # Chat without a revision reads the region as it is; the button must name what it shows.
    assert proposed(ask(panel_context(asset, model, REGION)))[0]["base_revision"] == 1
    unnamed = press(panel_context(asset, model, REGION))
    assert unnamed.status_code == 422
    assert unnamed.json()["detail"] == (
        "Refresh the viewer to supply the current annotation revision."
    )
    untargeted = press(panel_context(asset, model, REGION, 1, target=" "))
    assert untargeted.status_code == 422
    assert untargeted.json()["detail"] == "Choose or type a target label before updating the mask."
    # With no region selected, both scopes say what a slide needs.
    for scope in ("selected_region", "full"):
        whole = press(panel_context(asset, model), scope)
        assert whole.status_code == 422 and whole.json()["detail"] == WHOLE, whole.text
    assert press(panel_context(asset, model, REGION, 1), "full").json()["detail"] == WHOLE
    assert len(http.app.state.services.models.providers["http-mask"].calls) == calls + 1


def test_points_and_boxes_on_a_slide_reach_the_model_in_region_coordinates(
    client, http, tmp_path, monkeypatch
):
    calls = []

    class Predictor:
        def predict_prompted(self, image, label, model, spatial, plane, full, progress):
            calls.append((image.shape, spatial))
            result = np.zeros(image.shape[:-1], dtype=np.uint8)
            result[1:5, 2:8] = label
            return Prediction(result)

    services = http.app.state.services
    # The built-in prompted models are listed for projects created with presets on.
    services.presets.enabled = True
    monkeypatch.setattr(service, "MAX_IMAGE_PIXELS", 5000)
    monkeypatch.setattr(services.models, "spatial_provider", lambda model: Predictor())
    project = client.post("/api/projects", {"name": "Prompted", "labels": LABELS})
    asset, _ = add_slide(http, tmp_path, project)
    sam = next(
        m for m in client.get(f"/api/projects/{project['id']}/models") if m["provider"] == "sam2"
    )
    prompt = SpatialPrompt(
        box=[[35, 50], [60, 90]], points=[{"coordinates": [40, 60], "positive": True}]
    )
    job = services.annotations.annotate(
        asset["id"],
        AnnotateRequest(
            model_id=sam["id"],
            label_ids=[1],
            image_region=ImageRegion(**REGION),
            spatial_prompt=prompt,
        ),
    )
    outcome = client.wait(job.id)
    shape, hints = calls[0]
    assert shape == (48, 64, 3)
    assert hints.box == [[5, 10], [30, 50]] and hints.points[0].coordinates == [10, 20]
    proposal = client.get("/api/proposals/" + outcome["proposal_id"])
    # The saved prompt stays in slide coordinates, as the region does.
    assert proposal["spatial_prompt"]["box"] == [[35, 50], [60, 90]]
    mask = np.frombuffer(
        http.get(f"/api/proposals/{proposal['id']}/mask.bin").content, dtype=np.uint8
    )
    assert mask.size == 48 * 64 and np.count_nonzero(mask) == 24
    # The panel's Update button takes the same path: a box drawn for the chosen label.
    drawn = {"id": "b", "target": "Nuclei", "kind": "box", "coordinates": [[35, 50], [60, 90]]}
    context = panel_context(asset, sam, REGION, 0) | {
        "spatial_objects": [drawn],
        "interaction_mode": "box",
        "image_tiling": None,
    }
    pressed = http.post(
        f"/api/projects/{project['id']}/viewer-inference",
        json={"context": context, "scope": "selected_region"},
    )
    assert pressed.status_code == 200, pressed.text
    outcome = client.wait(pressed.json()["job_id"])
    shape, hints = calls[1]
    assert shape == (48, 64, 3) and hints.box == [[5, 10], [30, 50]]
    again = client.get("/api/proposals/" + outcome["proposal_id"])
    assert again["image_region"] == REGION | {"runs": None} and again["base_revision"] == 0
    assert again["label_ids"] == [1]


# --- Submission -----------------------------------------------------------------------


def test_a_region_is_submitted_as_its_own_revisions(client, http, setup):
    project, asset, _, _ = setup
    first = submit(http, asset)
    assert first.status_code == 201, first.text
    saved = first.json()
    assert saved["revision"] == 1 and saved["source_revision"] == 1
    assert saved["scope"] == {"kind": "region", "region": REGION | {"runs": None}}
    assert saved["image_key"] == asset["image_key"] and saved["source_annotation_id"] == ""
    unit = units(client, project)[0]
    assert unit["name"] == "Region 1" and unit["revision"] == 1
    assert unit["annotation_id"] == saved["id"]
    # The slide counts its submissions and still has no label map of the whole image.
    current = client.get(f"/api/assets/{asset['id']}")
    assert current["revision"] == 1 and current["annotation_id"] is None
    assert client.get(f"/api/assets/{asset['id']}/annotations") == []
    stored = http.get(f"/api/review-units/{unit['id']}/region-mask?base_revision=1")
    assert "no-store" in stored.headers["cache-control"]
    np.testing.assert_array_equal(
        np.frombuffer(stored.content, dtype=np.uint8).reshape(48, 64), local_mask()
    )
    # The same labels again are not a new revision.
    same = submit(http, asset, revision=1)
    assert same.status_code == 201 and same.json()["id"] == saved["id"]
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 1
    changed = local_mask()
    changed[40:44, 50:60] = 1
    second = submit(http, asset, mask=changed, revision=1)
    assert second.status_code == 201 and second.json()["revision"] == 2
    assert second.json()["source_revision"] == 2
    history = client.get(f"/api/review-units/{unit['id']}/annotations")
    assert [a["revision"] for a in history] == [1, 2]
    # The first revision is immutable: its label map is still stored.
    np.testing.assert_array_equal(
        http.app.state.services.artifacts.array(history[0]["mask_key"]), local_mask()
    )
    assert (
        http.get(f"/api/review-units/{unit['id']}/region-mask?base_revision=1").status_code == 409
    )
    # A second region elsewhere is a second unit.
    other = REGION | {"x": 120, "y": 100, "width": 32, "height": 32}
    assert submit(http, asset, region=other).status_code == 201
    assert [u["name"] for u in units(client, project)] == ["Region 1", "Region 2"]
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 3


@pytest.mark.parametrize(
    ("change", "status", "match"),
    [
        ({"revision": 1}, 409, "This region changed"),
        ({"labels": (0, 7)}, 422, "unique project label IDs"),
        ({"labels": (0, 1, 1)}, 422, "unique project label IDs"),
        ({"mask": np.full((48, 64), 9, dtype=np.uint8)}, 422, "outside the project's label"),
        ({"mask": b"\0" * (48 * 64 - 1)}, 422, "exactly the pixels of the submitted region"),
        ({"mask": b"\0" * (48 * 64 + 1)}, 422, "exactly the pixels of the submitted region"),
        ({"mask": b"\0" * (150 * 200)}, 422, "exactly the pixels of the submitted region"),
        ({"region": REGION | {"x": 150}}, 422, "outside the slide"),
        ({"region": REGION | {"y": 2**40}}, 422, "outside the slide"),
        ({"region": REGION | {"width": 0}}, 422, "Invalid region submission metadata"),
        ({"region": REGION | {"x": -1}}, 422, "Invalid region submission metadata"),
        ({"region": REGION | {"x": 1.5}}, 422, "Invalid region submission metadata"),
        ({"region": REGION | {"width": 8192, "height": 4096}}, 413, "size of one region"),
        (
            {"region": REGION | {"width": 8192, "height": 4096}, "mask": b"\0"},
            422,
            "Invalid region submission metadata",
        ),
        ({"region": REGION | {"level": 1}}, 422, "Invalid region submission metadata"),
        ({"revision": -1}, 422, "Invalid region submission metadata"),
        ({"labels": ()}, 422, "Invalid region submission metadata"),
        ({"proposal_id": "missing"}, 404, "not found"),
    ],
)
def test_invalid_region_submissions_are_refused_and_change_nothing(
    client, http, setup, change, status, match
):
    project, asset, _, _ = setup
    response = submit(http, asset, **change)
    assert response.status_code == status, response.text
    assert match in response.json()["detail"]
    assert units(client, project) == []
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0
    assert not list(http.app.state.services.artifacts.root.rglob("*.npy"))


def test_labels_outside_an_irregular_outline_are_refused(client, http, setup):
    project, asset, _, _ = setup
    region = REGION | {"runs": [[0, 64 * 40]]}
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[45, 3] = 1
    response = submit(http, asset, region=region, mask=mask)
    assert response.status_code == 422 and "outside the outline" in response.json()["detail"]
    mask[45, 3] = 0
    mask[10, 3] = 1
    assert submit(http, asset, region=region, mask=mask).status_code == 201


def test_regions_of_a_slide_may_not_overlap(client, http, setup):
    project, asset, _, _ = setup
    assert submit(http, asset).status_code == 201
    crossing = submit(http, asset, region=REGION | {"x": 100, "y": 70})
    assert crossing.status_code == 409 and "overlaps Region 1" in crossing.json()["detail"]
    touching = submit(http, asset, region=REGION | {"x": 104, "width": 32})
    assert touching.status_code == 201 and len(units(client, project)) == 2


def test_a_submission_cannot_make_the_server_hold_more_than_one_region(http, setup, monkeypatch):
    _, asset, _, _ = setup
    monkeypatch.setattr("monailabel.server.slides.api.MAX_REGION_PIXELS", 4096)
    monkeypatch.setattr("monailabel.server.slides.api.METADATA_BYTES", 4096)
    # A body larger than any region is cut off while it is read, whatever it claims to hold.
    large = submit(http, asset, mask=b"\0" * 20000)
    assert large.status_code == 413 and "size of one region" in large.json()["detail"]
    missing = http.post(
        f"/api/assets/{asset['id']}/slide/region-submissions",
        files={"metadata": (None, "{}")},
    )
    assert missing.status_code == 422 and "binary mask of the region" in missing.json()["detail"]
    # The contract itself caps a region at the pixels one read may assemble.
    with pytest.raises(ValueError, match="pixel limit"):
        SlideRegionSubmission(
            region={"x": 0, "y": 0, "width": 4097, "height": 4096},
            base_revision=0,
            covered_labels=[0, 1],
        )
    assert reader.MAX_REGION_PIXELS == 16 * 1024 * 1024


def test_region_routes_of_ordinary_images_still_refuse_a_slide(client, http, setup):
    project, asset, _, _ = setup
    assert ("POST", "/api/assets/{asset_id}/slide/region-submissions") in SLIDE_ROUTES
    assert ("POST", "/api/assets/{asset_id}/region-submissions") not in SLIDE_ROUTES
    whole = http.post(
        f"/api/assets/{asset['id']}/region-submissions",
        files={"metadata": (None, "{}"), "mask": ("mask.bin", b"\0")},
    )
    assert whole.status_code == 422 and whole.json()["code"] == "slide_region_required"
    assert whole.json()["detail"] == (
        "Submit a region of a whole slide with the label map of that region only."
    )
    for path, body in (
        ("review", {"base_revision": 0, "covered_labels": [0, 1], "regions": [REGION]}),
        ("review-complete?base_revision=0&verdict=accepted", None),
    ):
        response = http.post(f"/api/assets/{asset['id']}/{path}", json=body)
        assert response.status_code == 422 and response.json()["detail"] == WHOLE, path
    # An ordinary image has no region-sized label maps to submit.
    content = io.BytesIO()
    Image.fromarray(np.zeros((12, 16, 3), dtype=np.uint8)).save(content, format="PNG")
    plain = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "plain.png"},
        content=content.getvalue(),
    ).json()
    small = {"x": 0, "y": 0, "width": 4, "height": 4}
    refused = submit(http, plain, region=small, mask=np.zeros((4, 4), dtype=np.uint8))
    assert refused.status_code == 422 and "not a whole slide" in refused.json()["detail"]
    assert units(client, project) == []


def test_independent_readings_are_refused_for_a_slide(client, http, setup):
    project, asset, _, _ = setup
    readers = [member(client, project, name, "annotator") for name in ("first", "second")]
    members = {m["user_id"]: m["id"] for m in client.get(f"/api/projects/{project['id']}/members")}
    body = {
        "asset_id": asset["id"],
        "base_revision": 0,
        "members": [members[reader["id"]] for reader in readers],
    }
    refused = http.post(f"/api/projects/{project['id']}/pairs", json=body)
    assert refused.status_code == 422 and refused.json()["code"] == "slide_region_required"
    assert refused.json()["detail"] == (
        "Independent readings are not available for a whole slide, which is annotated by region."
    )
    assert client.get(f"/api/projects/{project['id']}/pairs") == []
    # Nothing paused: the slide still takes a region.
    assert submit(http, asset).status_code == 201


def test_a_slide_opens_for_review_once_a_region_is_submitted(
    client, http, setup, tmp_path, monkeypatch
):
    project, asset, _, _ = setup
    other, _ = add_slide(http, tmp_path, project, seed=1, group="patient-2")
    member(client, project, "annotator", "annotator")
    member(client, project, "reviewer", "reviewer")
    launched = []

    def record(kind, project_id, request, work, key=None, **_):
        launched.append(request)
        return Job(kind=kind, project_id=project_id, request=request)

    monkeypatch.setattr(http.app.state.services.jobs, "submit", record)
    route = f"/api/assets/{asset['id']}/viewer?mode=review&target=browser"
    sign_in(http, "reviewer")
    nothing = http.post(route)
    assert nothing.status_code == 422
    assert nothing.json()["detail"] == "Submit an annotation before opening it for review."
    sign_in(http, "annotator")
    assert submit(http, asset).status_code == 201
    assert http.post(route).status_code == 403
    sign_in(http, "reviewer")
    assert http.post(route).status_code == 202
    assert [(r["viewer"], r["mode"]) for r in launched] == [("qupath", "review")]
    # A region of one slide does not open another.
    assert http.post(route.replace(asset["id"], other["id"])).status_code == 422
    assert len(launched) == 1


# --- Roles ----------------------------------------------------------------------------


def test_roles_apply_to_slide_regions_as_to_image_regions(client, http, setup):
    project, asset, model, _ = setup
    other = client.post("/api/projects", {"name": "Elsewhere", "labels": LABELS})
    member(client, project, "annotator", "annotator")
    member(client, project, "reviewer", "reviewer")
    member(client, other, "outsider", "manager")
    context = {"asset_id": asset["id"], "model_id": model["id"], "image_region": REGION}
    prompt = {"message": "annotate nuclei inside this region", "context": context}
    http.app.state.services.models.providers["http-mask"] = Segmenter()

    sign_in(http, "outsider")
    assert submit(http, asset).status_code == 403
    assert http.post(f"/api/projects/{project['id']}/assistant", json=prompt).status_code == 403

    sign_in(http, "reviewer")
    assert submit(http, asset).status_code == 403
    refused = http.post(f"/api/projects/{project['id']}/assistant", json=prompt)
    assert refused.status_code == 403

    sign_in(http, "annotator")
    assert submit(http, asset).status_code == 201
    unit = units(client, project)[0]
    decision = {"base_revision": 1, "verdict": "accepted"}
    route = f"/api/review-units/{unit['id']}"
    assert http.post(route + "/decision", json=decision).status_code == 403
    assert http.get(route + "/region-mask?base_revision=1").status_code == 200

    sign_in(http, "outsider")
    assert http.post(route + "/decision", json=decision).status_code == 403
    for path in ("", "/region-mask?base_revision=1", "/preview?base_revision=1", "/annotations"):
        assert http.get(route + path).status_code == 403, path
    assert units(client, other) == []

    sign_in(http, "reviewer")
    assert http.get(route + "/preview?base_revision=1").status_code == 200
    assert http.post(route + "/decision", json=decision).status_code == 201


def test_a_project_can_require_a_different_reviewer_for_a_slide_region(client, http, setup):
    project, asset, _, _ = setup
    services = http.app.state.services
    with services.store.transaction() as session:
        record = session.get(Project, project["id"])
        session.update(record.model_copy(update={"different_reviewer_required": True}))
    member(client, project, "second", "reviewer")
    assert submit(http, asset).status_code == 201
    unit = units(client, project)[0]
    decision = {"base_revision": 1, "verdict": "accepted"}
    own = http.post(f"/api/review-units/{unit['id']}/decision", json=decision)
    assert own.status_code == 403 and own.json()["code"] == "different_reviewer_required"
    sign_in(http, "second")
    assert http.post(f"/api/review-units/{unit['id']}/decision", json=decision).status_code == 201


# --- Review ---------------------------------------------------------------------------


def test_a_submitted_region_is_previewed_on_its_stored_pixels_and_decided(client, http, setup):
    project, asset, _, source = setup
    assert submit(http, asset).status_code == 201
    unit = units(client, project)[0]
    route = f"/api/review-units/{unit['id']}"
    plain = Image.open(
        io.BytesIO(http.get(route + "/preview?base_revision=1&overlay=false").content)
    )
    np.testing.assert_array_equal(np.asarray(plain), source[30:78, 40:104])
    overlay = np.asarray(
        Image.open(io.BytesIO(http.get(route + "/preview?base_revision=1").content))
    )
    changed = np.any(overlay != source[30:78, 40:104], axis=-1)
    np.testing.assert_array_equal(changed, local_mask() == 1)
    assert http.get(route + "/preview?base_revision=2").status_code == 409
    stale = http.post(route + "/decision", json={"base_revision": 2, "verdict": "accepted"})
    assert stale.status_code == 409
    rejected = client.post(
        route + "/decision",
        {"base_revision": 1, "verdict": "changes_requested", "comment": "Missed nuclei"},
    )
    assert rejected["revision"] == 1 and rejected["annotation_id"] == unit["annotation_id"]
    # A revised region is a new item to review; the old decision stays with revision 1.
    revised = local_mask()
    revised[30:36, 10:20] = 1
    assert submit(http, asset, mask=revised, revision=1).status_code == 201
    unit = units(client, project)[0]
    old = http.post(
        route + "/decision",
        json={"base_revision": 1, "verdict": "accepted", "decision_id": rejected["id"]},
    )
    assert old.status_code == 409
    accepted = accept(client, unit)
    assert accepted["verdict"] == "accepted" and accepted["revision"] == 2
    # A decision on the slide as one image does not exist.
    whole = http.post(
        f"/api/assets/{asset['id']}/review-complete?base_revision=3&verdict=accepted",
        content=b"",
    )
    assert whole.status_code == 422 and whole.json()["detail"] == WHOLE


# --- Training, evaluation and export --------------------------------------------------


def learner(client, project, name="Local specialist"):
    return client.post(
        f"/api/projects/{project['id']}/learners",
        {
            "name": name,
            "recipe": "monai-unet",
            "label_ids": [0, 1],
            "config": {
                "epochs": 1,
                "steps_per_epoch": 2,
                "patch_size": 16,
                "channels": [4, 8, 16, 32],
            },
        },
    )


def test_slide_regions_are_decided_together_from_the_review_list(client, http, setup):
    project, asset, _, _ = setup
    assert submit(http, asset).status_code == 201
    other = REGION | {"x": 120, "y": 100, "width": 32, "height": 32}
    assert submit(http, asset, region=other).status_code == 201
    ids = [unit["annotation_id"] for unit in units(client, project)]
    body = {"verdict": "accepted", "items": [{"annotation_id": i} for i in ids]}
    saved = client.post(f"/api/projects/{project['id']}/review-decisions", body)
    assert [(d["annotation_id"], d["verdict"], d["revision"]) for d in saved] == [
        (ids[0], "accepted", 1),
        (ids[1], "accepted", 1),
    ]
    # A reviewer who saw no decision cannot answer the ones just saved.
    stale = http.post(
        f"/api/projects/{project['id']}/review-decisions", json=body | {"verdict": "pending"}
    )
    assert stale.status_code == 409
    assert client.get(f"/api/assets/{asset['id']}")["annotation_id"] is None


def test_accepted_slide_regions_train_and_score_a_model_from_stored_pixels(
    client, http, setup, tmp_path
):
    project, asset, fixture, source = setup
    region = REGION | {"runs": [[0, 64 * 40]]}
    assert submit(http, asset, region=region).status_code == 201
    other = REGION | {"x": 120, "y": 100, "width": 32, "height": 32}
    assert submit(http, asset, region=other).status_code == 201
    prefix = f"/api/projects/{project['id']}"
    record = learner(client, project)
    # Nothing is usable before a reviewer accepts a region.
    blocked = http.post(prefix + f"/learners/{record['id']}/train", json={})
    assert blocked.status_code == 422
    first, second = units(client, project)
    accept(client, first)
    result = client.wait(client.post(prefix + f"/learners/{record['id']}/train", {})["id"])
    services = http.app.state.services
    snapshot = services.store.get(Snapshot, result["snapshot_id"])
    # Only the accepted region is a sample; the pending one is left out.
    assert [s.unit_id for s in snapshot.samples] == [first["id"]]
    sample = snapshot.samples[0]
    assert sample.slide and sample.image_key == asset["image_key"]
    assert sample.group_id == "patient-1" and sample.revision == 1
    assert sample.image_region == ImageRegion(**region)
    with SampleArrays(services.artifacts, snapshot.samples, [0, 1], lambda: None) as arrays:
        image, mask = arrays[0]
    np.testing.assert_array_equal(image, source[30:78, 40:104].astype(np.float32) / np.float32(255))
    assert np.count_nonzero(mask == IGNORE_LABEL) == 64 * 8
    assert np.count_nonzero(mask == 1) == np.count_nonzero(local_mask())
    model = services.store.get(ModelRecord, result["model_id"])
    assert model.training_groups == ["patient-1"] and model.training_revisions == {asset["id"]: 1}
    output = services.models.predict(
        services.store.get(Project, project["id"]), model, image, "Segment", None
    )
    assert output.shape == (48, 64)
    # A second slide, held out, scores the model on its accepted region.
    held, _ = add_slide(http, tmp_path, project, seed=3, group="patient-2", split="validation")
    assert submit(http, held).status_code == 201
    accept(client, units(client, project)[-1])
    services.models.providers["http-mask"] = Segmenter()
    pair = {"candidate_id": model.id, "baseline_id": fixture["id"]}
    ready = client.post(prefix + "/evaluate/preview", pair)
    assert ready["blocker"] is None and ready["sample_count"] == 1, ready
    # The fixture stands in for a mask service outside the server, which needs approval.
    scored = client.wait(client.post(prefix + "/evaluate", pair | {"allow_remote": True})["id"])
    comparison = client.get("/api/evaluations/" + scored["evaluation_id"])
    assert comparison["validation_assets"] == [held["id"]]


def test_all_regions_of_a_slide_stay_on_one_side_of_a_models_split(client, http, setup, tmp_path):
    project, asset, _, _ = setup
    slides = [asset] + [
        add_slide(http, tmp_path, project, seed=n, group=f"patient-{n}")[0] for n in (2, 3, 4)
    ]
    for item in slides:
        for region in (REGION, REGION | {"x": 120, "y": 100, "width": 32, "height": 32}):
            assert submit(http, item, region=region).status_code == 201
    for unit in units(client, project):
        accept(client, unit)
    record = learner(client, project)
    prefix = f"/api/projects/{project['id']}"
    result = client.wait(
        client.post(prefix + f"/learners/{record['id']}/train", {"validation_percentage": 50})["id"]
    )
    snapshot = http.app.state.services.store.get(Snapshot, result["snapshot_id"])
    sides: dict[str, set[str]] = {}
    for sample in snapshot.samples:
        assert sample.slide
        sides.setdefault(sample.asset_id, set()).add(sample.split)
    assert len(snapshot.samples) == 8 and len(sides) == 4
    assert all(len(found) == 1 for found in sides.values())
    assert {next(iter(found)) for found in sides.values()} == {"train", "validation"}


def test_recipes_that_need_whole_volumes_refuse_slide_regions_before_training(client, http, setup):
    project, asset, _, _ = setup
    assert submit(http, asset).status_code == 201
    accept(client, units(client, project)[0])
    prefix = f"/api/projects/{project['id']}"
    volumes = client.post(
        prefix + "/learners",
        {
            "name": "Volumes",
            "recipe": "nnunet-v2",
            "label_ids": [0, 1],
            "config": {"modality": "CT"},
        },
    )
    before = http.app.state.services.store.change_version(project["id"])
    preview = client.post(prefix + f"/learners/{volumes['id']}/readiness", {})
    assert not preview["ready"] and "trains on whole 3D volumes" in preview["blocker"]
    started = http.post(prefix + f"/learners/{volumes['id']}/train", json={})
    assert started.status_code == 422 and "whole 3D volumes" in started.json()["detail"]
    assert http.app.state.services.store.change_version(project["id"]) == before
    assert not [j for j in client.get(prefix + "/jobs") if j["kind"] == "train"]
    # The 2D recipe takes the same region.
    ready = client.post(prefix + f"/learners/{learner(client, project)['id']}/readiness", {})
    assert ready["ready"] and ready["cases"][0]["reason"] == "Accepted coverage"


def test_a_slide_is_not_reserved_for_an_evaluation_set(client, http, setup, tmp_path):
    project, asset, _, _ = setup
    prefix = f"/api/projects/{project['id']}"
    sets = prefix + "/evaluation-sets"
    # Reserving a case is permanent, so the slide is refused before anything is reserved.
    refused = http.post(sets, json={"name": "Independent", "asset_ids": [asset["id"]]})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == (
        "slide-0.tif is a whole slide. An evaluation set needs references for whole images, "
        "and a slide has them for regions only. Hold slides out with the model's own "
        "evaluation split instead."
    )
    assert client.get(sets) == []
    # A share of the project never takes a slide either, also not one imported later.
    record = client.post(sets, {"name": "Share", "percentage": 100, "auto_update": True})
    assert record["member_groups"] == []
    add_slide(http, tmp_path, project, seed=1, group="patient-2")
    record = client.get(sets)[0]
    assert record["member_groups"] == []
    extended = http.post(
        f"{sets}/{record['id']}/extend",
        json={"base_version": record["version"], "asset_ids": [asset["id"]], "include_all": True},
    )
    assert extended.status_code == 422 and "is a whole slide" in extended.json()["detail"]
    assert {a["split"] for a in client.get(prefix + "/assets")} == {"train"}
    # A set that somehow holds only slides has nothing to score.
    services = http.app.state.services
    held = EvaluationSet(project_id=project["id"], name="Held", member_groups=["patient-1"])
    with services.store.transaction() as session:
        session.insert(held)
    with pytest.raises(DomainError, match="holds whole slides only"):
        services.evaluation_sets.publish(
            project["id"], held.id, EvaluationSetPublish(base_version=0, label_ids=[0, 1]), "owner"
        )


def test_an_export_carries_the_slide_file_and_region_masks_with_their_place(
    client, http, setup, tmp_path
):
    project, asset, _, _ = setup
    region = REGION | {"runs": [[0, 64 * 40]]}
    assert submit(http, asset, region=region).status_code == 201
    unit = units(client, project)[0]
    accept(client, unit)
    job = client.post(
        f"/api/projects/{project['id']}/exports", {"asset_ids": [asset["id"]], "annotations": "all"}
    )
    result = client.wait(job["id"])
    path = tmp_path / "export.zip"
    path.write_bytes(http.get(f"/api/jobs/{job['id']}/export").content)
    assert verify_export(path, result["sha256"])["valid"]
    services = http.app.state.services
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        sample = manifest["assets"][0]
        # The original file, byte for byte, and no decoded copy of it.
        assert archive.read(sample["image"]) == services.artifacts.read(asset["source_key"])
        assert sample["slide"]["levels"][0] == {"width": 200, "height": 150}
        assert sample["annotations"] == [] and sample["spatial_shape"] == [150, 200]
        reference = sample["review_units"][0]
        assert reference["scope"] == {"kind": "region", "region": region}
        assert reference["mask_extent"] == "region" and reference["name"] == "Region 1"
        assert reference["review"]["verdict"] == "accepted"
        mask = np.asarray(Image.open(io.BytesIO(archive.read(reference["file"]))))
        np.testing.assert_array_equal(mask, local_mask())
        assert "mask_extent 'region'" in manifest["conventions"]["regions"]
    preview = client.get(f"/api/projects/{project['id']}/release")
    assert preview["scoped_samples"] == 1 and preview["excluded"] == {}


def test_deleting_a_slide_removes_its_regions(client, http, setup):
    project, asset, _, _ = setup
    assert submit(http, asset).status_code == 201
    services = http.app.state.services
    assert list(services.artifacts.root.rglob("*.npy"))
    assert http.delete(f"/api/assets/{asset['id']}").status_code in (200, 204)
    assert units(client, project) == []
    assert client.get(f"/api/projects/{project['id']}/assets") == []
    # Files nothing names any more are reclaimed when the server next starts.
    cleanup_storage(services.store, services.artifacts)
    assert not [p for p in services.artifacts.root.rglob("*") if p.is_file()]


def test_region_helpers_keep_footprints_and_refuse_conflicts(setup, http):
    _, asset, _, _ = setup
    services = http.app.state.services
    region = ImageRegion(x=40, y=30, width=4, height=2, runs=[(1, 3), (5, 7)])
    assert regions.at_origin(region) == ImageRegion(x=0, y=0, width=4, height=2, runs=region.runs)
    assert submit(http, asset).status_code == 201
    slide = services.store.get(Asset, asset["id"])
    with pytest.raises(Conflict, match="overlaps Region 1"):
        regions.begin(
            services.store, services.artifacts, slide, ImageRegion(**(REGION | {"x": 41}))
        )
    image, mask, revision = regions.begin(
        services.store, services.artifacts, slide, ImageRegion(**REGION)
    )
    assert image.shape == (48, 64, 3) and image.dtype == np.float32 and revision == 1
    np.testing.assert_array_equal(mask, local_mask())
    mask[:] = 9  # A copy: the stored revision cannot be changed through it.
    np.testing.assert_array_equal(
        regions.begin(services.store, services.artifacts, slide, ImageRegion(**REGION))[1],
        local_mask(),
    )
