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

"""An area of a whole slide larger than one region is annotated in tiles, as one job."""

import io
import threading

import numpy as np
import pytest
import slide_fixture
import test_slide_regions as slides
from PIL import Image
from scipy import ndimage
from test_slide_regions import member, sign_in, submit, units

from monailabel.core import slide_areas
from monailabel.core.errors import DomainError
from monailabel.core.models import ImageTiling, ModelRecord, Proposal
from monailabel.core.ports import Prediction
from monailabel.core.slide_areas import SlideArea, area_cells, tile_count
from monailabel.server.access import SLIDE_ROUTES
from monailabel.server.slides import service
from monailabel.server.slides.reader import SlideReader

ROWS, COLUMNS = 300, 400
AREA = {"x": 20, "y": 10, "width": 330, "height": 250}
TILING = {"tile_size": 64, "overlap": 8}
# Dark discs on light tissue: (row, column, radius). The first lies on a border between two
# tiles, the second on a border between two regions, the third on a corner of four regions.
NUCLEI = [(40, 70, 9), (60, 164, 10), (154, 164, 11), (200, 300, 8), (150, 40, 6)]


def tissue():
    """A slide's pixels with a dark disc for each nucleus."""
    pixels = np.full((ROWS, COLUMNS, 3), (230, 200, 220), np.uint8)
    y, x = np.mgrid[0:ROWS, 0:COLUMNS]
    for row, column, radius in NUCLEI:
        pixels[(y - row) ** 2 + (x - column) ** 2 <= radius**2] = (40, 30, 150)
    return pixels


def nuclei(image, margin=3):
    """Dark pixels that have only dark pixels around them: the answer depends on context."""
    dark = image[..., 0] < 0.4
    return ndimage.binary_erosion(dark, np.ones((2 * margin + 1,) * 2, bool), border_value=1)


class Detector:
    """A model that sees one tile at a time and labels the nuclei in it."""

    def __init__(self):
        self.shapes = []

    def predict(self, image, labels, prompt, model):
        self.shapes.append(image.shape)
        return Prediction(nuclei(image).astype(np.uint8))


@pytest.fixture
def setup(client, http, tmp_path, monkeypatch):
    # A picture of a few thousand pixels counts as a slide, and a region of it is small.
    monkeypatch.setattr(service, "MAX_IMAGE_PIXELS", 5000)
    monkeypatch.setattr(slide_areas, "REGION_SIDE", 150)
    project = client.post("/api/projects", {"name": "Areas", "labels": slides.LABELS})
    path = tmp_path / "tissue.tif"
    slide_fixture.write_slide(
        path, slide_fixture.pyramid(tissue(), 4, tile=32, compression=slide_fixture.LZW)
    )
    response = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "tissue.tif"},
        content=path.read_bytes(),
    )
    assert response.status_code == 201 and response.json()["slide"], response.text
    services = http.app.state.services
    detector = Detector()
    # A model of this server: nothing leaves it.
    model = ModelRecord(
        project_id=project["id"], name="Detector", provider="detector", label_ids=[0, 1]
    )
    with services.store.transaction() as session:
        session.insert(model)
    services.models.providers["detector"] = detector
    return project, response.json(), model, detector


def request(model, area=AREA, **more):
    return {"area": area, "model_id": model.id, "label_ids": [1], "image_tiling": TILING} | more


def start(http, asset, body, **headers):
    return http.post(
        f"/api/assets/{asset['id']}/slide/area-annotations", json=body, headers=headers
    )


def proposals(http, project):
    return http.app.state.services.store.list(Proposal, project["id"])


def assembled(http, found, area=AREA):
    """The label maps of an area's regions, put together on the area's own grid."""
    whole = np.full((area["height"], area["width"]), 255, np.uint8)
    for proposal in found:
        region = proposal.image_region
        top, left = region.y - area["y"], region.x - area["x"]
        part = whole[top : top + region.height, left : left + region.width]
        # No pixel belongs to two regions.
        assert (part == 255).all()
        part[:] = http.app.state.services.artifacts.array(proposal.mask_key)
    assert (whole != 255).all()
    return whole


def expected(area=AREA):
    """What the detector answers for the whole area at once."""
    pixels = tissue()[area["y"] : area["y"] + area["height"], area["x"] : area["x"] + area["width"]]
    return nuclei(pixels.astype(np.float32) / 255).astype(np.uint8)


# --- The regions and tiles of an area -------------------------------------------------


@pytest.mark.parametrize(
    ("area", "tiling"),
    [
        (
            SlideArea(x=7, y=3, width=4096 * 3 + 5, height=4097),
            ImageTiling(tile_size=1024, overlap=64),
        ),
        (SlideArea(x=0, y=0, width=48, height=48), ImageTiling(tile_size=64, overlap=8)),
        (SlideArea(x=100, y=200, width=2900, height=95), ImageTiling(tile_size=64, overlap=8)),
        (SlideArea(x=0, y=0, width=5000, height=4200), ImageTiling()),
        (SlideArea(x=5, y=9, width=6000, height=6000), ImageTiling(tile_size=2048, overlap=256)),
    ],
)
def test_the_regions_of_an_area_cover_it_once_and_every_tile_has_its_context(area, tiling):
    step, margin = tiling.tile_size - 2 * tiling.overlap, tiling.overlap
    cells = area_cells(area, tiling)
    right, bottom = area.x + area.width, area.y + area.height
    for cell in cells:
        region = cell.region
        # Within the pixel limit of one region, with its borders on tile borders.
        assert region.width <= 4096 and region.height <= 4096
        assert (region.x - area.x) % step == 0 and (region.y - area.y) % step == 0
        written = 0
        for tile in cell.tiles:
            read, write = tile.read, tile.write
            written += write.width * write.height
            assert write.width <= step and write.height <= step
            assert region.x <= write.x and write.x + write.width <= region.x + region.width
            assert region.y <= write.y and write.y + write.height <= region.y + region.height
            # Context on every side that the area has pixels on, also across region borders,
            # and nothing of the slide outside the area.
            assert read.x == max(area.x, write.x - margin)
            assert read.y == max(area.y, write.y - margin)
            assert read.x + read.width == min(right, write.x + write.width + margin)
            assert read.y + read.height == min(bottom, write.y + write.height + margin)
        # Every pixel of the region is written by exactly one tile.
        assert written == region.width * region.height
        assert len({(t.write.x, t.write.y) for t in cell.tiles}) == len(cell.tiles)
    corners = {(c.region.x, c.region.y) for c in cells}
    assert len(corners) == len(cells)
    assert sum(c.region.width * c.region.height for c in cells) == area.width * area.height
    assert sum(len(c.tiles) for c in cells) == tile_count(area, tiling)


def test_regions_of_an_area_have_nearly_equal_sizes():
    cells = area_cells(SlideArea(x=0, y=0, width=5000, height=4200), ImageTiling())
    assert [(c.region.width, c.region.height) for c in cells] == [
        (2688, 2112),
        (2312, 2112),
        (2688, 2088),
        (2312, 2088),
    ]


def test_an_area_that_is_too_large_is_refused_with_its_size():
    step = 192
    # The default tiles, 64 by 64 of them, are the most one request annotates.
    largest = SlideArea(x=0, y=0, width=64 * step, height=64 * step)
    assert tile_count(largest, ImageTiling()) == 4096
    assert len(area_cells(largest, ImageTiling())) == 16
    wider = SlideArea(x=0, y=0, width=64 * step + 1, height=64 * step)
    with pytest.raises(DomainError) as refused:
        area_cells(wider, ImageTiling())
    assert str(refused.value) == (
        "This area needs 4,160 tiles of 192 × 192 pixels. One request annotates at most "
        "4,096 tiles: select a smaller area, or use larger tiles."
    )
    assert refused.value.code == "slide_area_too_large"
    larger_tiles = ImageTiling(tile_size=1024, overlap=64)
    assert len(area_cells(wider, larger_tiles)) == 16
    # Larger tiles do not lift the limit on what one request leaves to review.
    most = SlideArea(x=0, y=0, width=16384, height=16384)
    assert len(area_cells(most, larger_tiles)) == 25
    with pytest.raises(DomainError) as refused:
        area_cells(most.model_copy(update={"height": 16385}), larger_tiles)
    assert str(refused.value) == (
        "This area holds 268,451,840 pixels. One request annotates at most 268,435,456 "
        "pixels: select a smaller area."
    )


# --- The job --------------------------------------------------------------------------


def test_an_area_is_annotated_in_tiles_as_regions_without_duplicates_at_borders(
    client, http, setup, monkeypatch
):
    project, asset, model, detector = setup
    read = []
    original = SlideReader.region
    monkeypatch.setattr(
        SlideReader, "region", lambda self, *a: read.append(a) or original(self, *a)
    )
    # A model reads the stored pixels; the JPEG tiles a viewer shows are never its input.
    monkeypatch.setattr(
        service.Slides, "region", lambda *a, **k: pytest.fail("A display tile was read.")
    )
    response = start(http, asset, request(model))
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "annotate_area" and job["request"]["asset_id"] == asset["id"]
    result = client.wait(job["id"])
    found = proposals(http, project)
    # 330 by 250 pixels in tiles of 48: 7 by 6 of them, in regions of at most 144 pixels a side.
    assert result == {"proposal_ids": [p.id for p in found], "regions": 6, "tiles": 42}
    assert [
        (p.image_region.x, p.image_region.y, p.image_region.width, p.image_region.height)
        for p in found
    ] == [
        (20, 10, 144, 144),
        (164, 10, 144, 144),
        (308, 10, 42, 144),
        (20, 154, 144, 106),
        (164, 154, 144, 106),
        (308, 154, 42, 106),
    ]
    for proposal in found:
        assert proposal.status == "pending" and proposal.base_revision == 0
        assert proposal.label_ids == [1] and proposal.model_ids == [model.id]
        assert proposal.image_tiling.model_dump() == TILING
    # One tile with its context is read and seen at a time, at full resolution and never
    # more: 64 pixels a side at most, and nothing outside the area.
    assert len(detector.shapes) == 42 == len(read)
    assert {shape[:2] for shape in detector.shapes} == {(a[4], a[3]) for a in read}
    assert max(a[3] for a in read) == 64 == max(a[4] for a in read)
    assert all(a[0] == 0 and a[1] >= 20 and a[2] >= 10 for a in read)
    assert max(a[1] + a[3] for a in read) == 350 and max(a[2] + a[4] for a in read) == 260
    # Put together, the regions hold what the model answers for the whole area at once: a
    # nucleus on a border between two tiles or two regions is there once, whole.
    whole = assembled(http, found)
    np.testing.assert_array_equal(whole, expected())
    assert ndimage.label(whole)[1] == len(NUCLEI)
    # Nothing larger than a region was stored.
    services = http.app.state.services
    stored = {
        services.artifacts.array(p.name).shape for p in services.artifacts.root.rglob("*.npy")
    }
    assert stored == {(144, 144), (144, 42), (106, 144), (106, 42)}


def test_a_repeated_request_with_the_same_key_starts_one_job(client, http, setup):
    project, asset, model, detector = setup
    first = start(http, asset, request(model), **{"Idempotency-Key": "area-1"})
    again = start(http, asset, request(model), **{"Idempotency-Key": "area-1"})
    assert first.status_code == again.status_code == 202
    assert first.json()["id"] == again.json()["id"]
    client.wait(first.json()["id"])
    assert len(detector.shapes) == 42 and len(proposals(http, project)) == 6


def test_the_regions_of_an_area_are_submitted_and_reviewed_like_any_region(client, http, setup):
    project, asset, model, _ = setup
    client.wait(start(http, asset, request(model)).json()["id"])
    found = proposals(http, project)
    artifacts = http.app.state.services.artifacts
    # Nothing is submitted by the job: a person corrects and submits each region.
    assert units(client, project) == []
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0
    for proposal in found[:2]:
        region = proposal.image_region.model_dump(exclude_none=True)
        saved = submit(
            http,
            asset,
            region=region,
            mask=np.array(artifacts.array(proposal.mask_key)),
            proposal_id=proposal.id,
        )
        assert saved.status_code == 201, saved.text
    assert [u["scope"]["region"]["x"] for u in units(client, project)] == [20, 164]
    assert [p.status for p in proposals(http, project)][:3] == ["accepted", "accepted", "pending"]
    # What is submitted now lies in the way of another area there, and of nothing elsewhere.
    again = start(http, asset, request(model))
    assert again.status_code == 409
    assert again.json()["detail"] == (
        "This area overlaps Region 1. Select an area clear of the submitted regions, "
        "or select that region to revise it."
    )
    clear = start(
        http, asset, request(model, area={"x": 20, "y": 154, "width": 100, "height": 100})
    )
    assert clear.status_code == 202, clear.text
    client.wait(clear.json()["id"])


def plain_image(http, project):
    source = io.BytesIO()
    Image.new("RGB", (40, 30), (200, 180, 210)).save(source, format="PNG")
    response = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "plain.png"},
        content=source.getvalue(),
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_an_area_request_is_refused_with_the_reason_before_any_tile_is_read(
    client, http, setup, monkeypatch
):
    project, asset, model, detector = setup
    services = http.app.state.services

    def refused(body, status=422):
        response = start(http, asset, body)
        assert response.status_code == status, response.text
        return response.json()["detail"]

    assert refused(request(model, area={"x": 100, "y": 100, "width": 301, "height": 50})) == (
        "Select an area inside the slide."
    )
    assert refused(request(model, area={"x": 0, "y": 251, "width": 50, "height": 50})) == (
        "Select an area inside the slide."
    )
    monkeypatch.setattr(slide_areas, "MAX_AREA_TILES", 41)
    assert refused(request(model)) == (
        "This area needs 42 tiles of 48 × 48 pixels. One request annotates at most "
        "41 tiles: select a smaller area, or use larger tiles."
    )
    monkeypatch.setattr(slide_areas, "MAX_AREA_TILES", 4096)
    assert refused(request(model, label_ids=[7])) == (
        "Select unique foreground label IDs from this project."
    )
    assert refused(request(model, label_ids=[2])) == "Selected model does not support label 2."
    assert "extra" in str(refused(request(model) | {"extra": 1}))
    assert "area" in str(refused(request(model, area={"x": 0, "y": 0, "width": 0, "height": 5})))
    # A model that needs prompts, and one that reads volumes, cannot work through tiles.
    prompted = ModelRecord(
        project_id=project["id"], name="Prompted", provider="sam2", label_ids=[0, 1]
    )
    volumes = ModelRecord(
        project_id=project["id"], name="Volumes", provider="nnunet-v2", label_ids=[0, 1]
    )
    with services.store.transaction() as session:
        session.insert(prompted)
        session.insert(volumes)
    assert refused(request(prompted)) == (
        "Prompted needs points or a box, so it cannot annotate an area in tiles. "
        "Choose a model that runs without prompts."
    )
    assert refused(request(volumes)) == "Volumes reads volumes. Choose a model for 2D images."
    # An ordinary image has no areas: it is annotated whole.
    picture = plain_image(http, project)
    plain = http.post(f"/api/assets/{picture['id']}/slide/area-annotations", json=request(model))
    assert plain.status_code == 422 and plain.json()["detail"] == "This image is not a whole slide."
    missing = http.post(f"/api/assets/{'0' * 32}/slide/area-annotations", json=request(model))
    assert missing.status_code == 404
    assert detector.shapes == [] and proposals(http, project) == []
    assert client.get(f"/api/projects/{project['id']}/jobs") == []


def test_tiles_leave_the_server_only_after_the_person_agreed(client, http, setup):
    project, asset, _, _ = setup
    services = http.app.state.services
    remote = client.post(
        f"/api/projects/{project['id']}/models",
        {
            "name": "Remote detector",
            "provider": "http-mask",
            "label_ids": [0, 1],
            "config": {"url": "http://unused.test/predict"},
        },
    )
    # Stands where the request to the remote service would be made: nothing is sent by a test.
    detector = Detector()
    services.models.providers["http-mask"] = detector
    body = request(ModelRecord.model_validate(remote))
    for unconfirmed in (body, body | {"allow_remote": False}):
        asked = start(http, asset, unconfirmed)
        assert asked.status_code == 428
        assert asked.json() == {
            "code": "remote_confirmation_required",
            "detail": "This area would send 42 tiles of the slide to Remote detector, outside "
            "this server. Confirm remote processing to go on.",
        }
    # An area that fits in one tile would send one tile.
    small = start(http, asset, body | {"area": {"x": 20, "y": 10, "width": 40, "height": 40}})
    assert small.status_code == 428 and small.json()["detail"] == (
        "This area would send 1 tile of the slide to Remote detector, outside "
        "this server. Confirm remote processing to go on."
    )
    assert detector.shapes == [] and client.get(f"/api/projects/{project['id']}/jobs") == []
    agreed = start(http, asset, body | {"allow_remote": True})
    assert agreed.status_code == 202, agreed.text
    client.wait(agreed.json()["id"])
    assert len(detector.shapes) == 42 and len(proposals(http, project)) == 6


def test_only_someone_who_may_annotate_the_project_annotates_an_area(client, http, setup):
    project, asset, model, detector = setup
    assert ("POST", "/api/assets/{asset_id}/slide/area-annotations") in SLIDE_ROUTES
    other = client.post("/api/projects", {"name": "Elsewhere", "labels": slides.LABELS})
    member(client, project, "annotator", "annotator")
    member(client, project, "reviewer", "reviewer")
    leaving = member(client, project, "leaving", "annotator")
    member(client, other, "outsider", "manager")
    membership = next(
        m
        for m in client.get(f"/api/projects/{project['id']}/members")
        if m["user_id"] == leaving["id"]
    )
    client.request("DELETE", f"/api/projects/{project['id']}/members/{membership['id']}")
    for name in ("reviewer", "outsider", "leaving"):
        sign_in(http, name)
        assert start(http, asset, request(model)).status_code == 403, name
    http.post("/api/auth/logout")
    assert start(http, asset, request(model)).status_code == 401
    assert detector.shapes == [] and proposals(http, project) == []
    sign_in(http, "annotator")
    allowed = start(http, asset, request(model))
    assert allowed.status_code == 202, allowed.text
    client.wait(allowed.json()["id"])
    assert len(proposals(http, project)) == 6


class Paused(Detector):
    """A detector that waits at one tile until the test lets it go on."""

    def __init__(self, at):
        super().__init__()
        self.at, self.entered, self.release = at, threading.Event(), threading.Event()

    def predict(self, image, labels, prompt, model):
        if len(self.shapes) == self.at:
            self.entered.set()
            assert self.release.wait(20)
        return super().predict(image, labels, prompt, model)


def test_an_area_job_reports_its_tiles_and_stops_when_cancelled(client, http, setup):
    project, asset, model, _ = setup
    services = http.app.state.services
    paused = Paused(at=16)
    services.models.providers["detector"] = paused
    member(client, project, "annotator", "annotator")
    member(client, project, "reviewer", "reviewer")
    sign_in(http, "annotator")
    # Whoever may annotate is offered Cancel for it in Activity.
    permissions = http.get(f"/api/projects/{project['id']}/permissions").json()
    assert "annotate_area" in permissions["cancellable_annotation_jobs"]
    job = start(http, asset, request(model)).json()
    try:
        assert paused.entered.wait(20)
        running = http.get(f"/api/jobs/{job['id']}").json()
        # The seventeenth tile of 42 is the eighth of the second region.
        assert running["status"] == "running"
        assert running["progress_message"] == "Tile 17 of 42 · region 2 of 6 · Detector"
        assert running["progress"] == pytest.approx(16 / 42)
        # A reviewer may not stop it; the annotator who started it may.
        sign_in(http, "reviewer")
        assert http.post(f"/api/jobs/{job['id']}/cancel").status_code == 403
        sign_in(http, "annotator")
        assert http.post(f"/api/jobs/{job['id']}/cancel").json()["status"] == "cancelled"
    finally:
        paused.release.set()
    with pytest.raises(RuntimeError):
        client.wait(job["id"])
    # It stopped before the next tile, and nothing of the area is offered.
    assert len(paused.shapes) == 17 and proposals(http, project) == []
    assert http.get(f"/api/jobs/{job['id']}").json()["status"] == "cancelled"


def test_a_tile_that_fails_names_itself_and_nothing_is_offered(client, http, setup):
    project, asset, model, _ = setup

    class Failing(Detector):
        def predict(self, image, labels, prompt, model):
            if len(self.shapes) == 20:
                raise DomainError("The model returned no mask.")
            return super().predict(image, labels, prompt, model)

    http.app.state.services.models.providers["detector"] = Failing()
    job = start(http, asset, request(model)).json()
    with pytest.raises(RuntimeError):
        client.wait(job["id"])
    failed = client.get(f"/api/jobs/{job['id']}")
    assert failed["status"] == "failed"
    assert failed["error"] == (
        "Tile 21 of 42 · region 3 of 6 · Detector: The model returned no mask."
    )
    assert proposals(http, project) == []


def test_two_models_of_one_request_each_label_their_structure(client, http, setup):
    project, asset, model, _ = setup
    services = http.app.state.services

    class Stroma:
        """Labels as stroma the light pixels in the first columns of what it is given."""

        def predict(self, image, labels, prompt, model):
            result = np.zeros(image.shape[:2], np.uint8)
            result[:, :4] = 2 * (image[:, :4, 0] >= 0.4)
            return Prediction(result)

    second = ModelRecord(
        project_id=project["id"], name="Stroma model", provider="stroma", label_ids=[0, 2]
    )
    with services.store.transaction() as session:
        session.insert(second)
    services.models.providers["stroma"] = Stroma()
    for identifier, label in ((model.id, 1), (second.id, 2)):
        version = client.get(f"/api/projects/{project['id']}")["version"]
        client.request(
            "PUT",
            f"/api/projects/{project['id']}/defaults",
            {"model_id": identifier, "label_ids": [label], "base_version": version},
        )
    # Each structure goes to its default model, as in an ordinary annotation request.
    body = {"area": AREA, "label_ids": [1, 2], "image_tiling": TILING}
    result = client.wait(start(http, asset, body).json()["id"])
    assert result["tiles"] == 42
    found = proposals(http, project)
    assert all(p.model_ids == [model.id, second.id] and p.label_ids == [1, 2] for p in found)
    whole = assembled(http, found)
    np.testing.assert_array_equal(whole == 1, expected() == 1)
    assert set(np.unique(whole)) == {0, 1, 2}
    job = client.get(f"/api/projects/{project['id']}/jobs")[-1]
    assert job["progress_message"] == "Tile 42 of 42 · region 6 of 6 · Stroma model"

    # Two models that claim the same pixels are not settled by whichever ran last.
    class Everything:
        def predict(self, image, labels, prompt, model):
            return Prediction(np.full(image.shape[:2], 2, np.uint8))

    services.models.providers["stroma"] = Everything()
    with pytest.raises(RuntimeError, match="label the same pixels differently"):
        client.wait(start(http, asset, body).json()["id"])
    assert len(proposals(http, project)) == len(found)
