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

"""Pixel masks in a track document: the contract, CVAT's mask shapes, and what reads them."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import test_dataset_exports
import test_video_tracking_loss as loss_tests
import test_videos
from PIL import Image
from pydantic import ValidationError

from monailabel.client.verify import verify_export
from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.errors import DomainError
from monailabel.core.ports import Prediction, VideoTrackingResult
from monailabel.core.video import (
    MaskKeyframe,
    ObjectTrack,
    PolygonKeyframe,
    TrackDocument,
    TrackingLoss,
    VideoTrackingRequest,
    mask_keyframe,
    mask_pixels,
)
from monailabel.providers.video_geometry import mask_png, outline_loss, polygon_from_mask
from monailabel.server.learning_data.arrays import polygon_mask
from monailabel.server.review_units.video import changed_frames
from monailabel.server.video import assets, tracking
from monailabel.viewers import cvat as boundary
from monailabel.viewers.cvat import decode_tracks, encode_tracks

clip = loss_tests.clip
video = loss_tests.video
cvat = loss_tests.cvat
isolated_cvat = test_videos.isolated_cvat
wait = test_videos.wait
FRAMES = loss_tests.FRAMES
WIDTH, HEIGHT = 64, 48
KEPT = "Your CVAT draft has been kept."


def ring(shift=0):
    """A ring with a small second part beside it: a hole and two parts."""
    pixels = np.zeros((HEIGHT, WIDTH), dtype=bool)
    pixels[10:30, 8 + shift : 28 + shift] = True
    pixels[16:24, 14 + shift : 22 + shift] = False
    pixels[12:16, 34 + shift : 38 + shift] = True
    return pixels


def key(frame, shift=0, **fields):
    return mask_keyframe(ring(shift), frame, **fields)


def ended(last, frame):
    return last.model_copy(update={"frame": frame, "outside": True})


def track(*keys, label=1, identifier="grasper-mask"):
    return {"id": identifier, "label_id": label, "keyframes": [k.model_dump() for k in keys]}


def rectangle():
    return {"id": "box", "label_id": 2, "keyframes": [{"frame": 0, "box": [1, 2, 20, 30]}]}


def revision():
    """Masks on frames 2–3, 4–6 and from frame 9 to the end of the clip, beside a rectangle."""
    return {
        "tracks": [
            rectangle(),
            track(key(2), key(4, 3), ended(key(4, 3), 7), key(9, 1)),
        ]
    }


def shape(pixels, frame, label=11, *, margin=0, **fields):
    """A CVAT mask shape, as its brush stores one: runs over a rectangle, background first."""
    rows, columns = np.flatnonzero(pixels.any(axis=1)), np.flatnonzero(pixels.any(axis=0))
    left, right = max(0, columns[0] - margin), columns[-1]
    top, bottom = max(0, rows[0] - margin), rows[-1]
    runs, value = [0], False
    for pixel in pixels[top : bottom + 1, left : right + 1].ravel():
        if pixel == value:
            runs[-1] += 1
        else:
            runs.append(1)
            value = pixel
    return {
        "type": "mask",
        "frame": frame,
        "label_id": label,
        # CVAT answers with decimal numbers, whatever it was sent.
        "points": [float(value) for value in (*runs, left, top, right, bottom)],
        "group": 0,
        "occluded": False,
        "outside": False,
        "z_order": 0,
        "rotation": 0.0,
        "attributes": [],
        "elements": [],
        **fields,
    }


def read(shapes, **ids):
    return decode_tracks(
        {"tags": [], "tracks": [], "shapes": shapes}, {11: 1, 12: 2}, {}, "editor", FRAMES, ids
    )


def test_a_mask_keeps_its_holes_and_parts_and_refuses_runs_that_do_not_fill_it():
    mask = key(3)
    assert np.array_equal(mask_pixels(mask, WIDTH, HEIGHT), ring())
    assert (mask.left, mask.top, mask.width, mask.height) == (8, 10, 30, 20)
    assert mask.box == [8, 10, 38, 30]
    document = TrackDocument.model_validate({"tracks": [track(mask), rectangle()]})
    again = TrackDocument.model_validate_json(document.model_dump_json())
    assert again == document and isinstance(again.tracks[0].keyframes[0], MaskKeyframe)
    square = {"frame": 0, "left": 0, "top": 0, "width": 2, "height": 2}
    for runs in ([1, 2], [0, 5], [1, 0, 3], [4], [-1, 5], [0, 2, 1.5, 0.5]):
        with pytest.raises(ValidationError):
            MaskKeyframe(**square, rle=runs)
    with pytest.raises(ValidationError):
        MaskKeyframe(frame=0, left=0, top=0, width=8192, height=40, rle=[1, 1] * 100_001)
    with pytest.raises(ValidationError, match="cannot mix rectangle, polygon and mask"):
        ObjectTrack(
            label_id=1,
            keyframes=[mask, PolygonKeyframe(frame=4, points=[0, 0, 4, 0, 4, 4])],
        )
    with pytest.raises(ValueError, match="at least one pixel"):
        mask_keyframe(np.zeros((4, 4), dtype=bool), 0)
    # Painted onto a frame, what lies outside the frame is dropped.
    corner = MaskKeyframe(frame=0, left=60, top=44, width=8, height=8, rle=[0, 64])
    painted = mask_pixels(corner, WIDTH, HEIGHT)
    assert painted.shape == (HEIGHT, WIDTH) and painted.sum() == 16 and painted[44:, 60:].all()


def test_a_document_without_masks_is_read_and_written_as_before():
    old = test_videos.document()
    parsed = TrackDocument.model_validate(old)
    for item in parsed.model_dump()["tracks"]:
        assert all(set(k) == {"frame", "box", "outside", "occluded"} for k in item["keyframes"])
    # Nothing about a clip's length is needed, and CVAT is sent no shape.
    payload = encode_tracks(parsed, {1: 11})
    assert payload["shapes"] == [] and len(payload["tracks"]) == len(parsed.tracks)
    payload["tracks"][0]["id"] = 7
    assert decode_tracks(payload, {11: 1}, {7: parsed.tracks[0].id}, "editor") == parsed
    for output in ("box", "polygon"):
        VideoTrackingRequest(
            editor_id="e",
            base_revision=0,
            client_id=1,
            label_id=1,
            seed=parsed.tracks[0].keyframes[0],
            output=output,
            draft_signature="a" * 64,
        )


def test_a_mask_track_is_one_cvat_mask_on_every_frame_it_shows_and_comes_back_exactly():
    document = TrackDocument.model_validate(revision())
    with pytest.raises(ValueError, match="number of frames"):
        encode_tracks(document, {1: 11, 2: 12})
    payload = encode_tracks(document, {1: 11, 2: 12}, FRAMES)
    assert [s["frame"] for s in payload["shapes"]] == [2, 3, 4, 5, 6, *range(9, FRAMES)]
    assert {(s["type"], s["label_id"], s["outside"]) for s in payload["shapes"]} == {
        ("mask", 11, False)
    }
    first = key(2)
    assert payload["shapes"][0]["points"] == [*first.rle, 8, 10, 37, 29]
    assert payload["shapes"][1]["points"] == payload["shapes"][0]["points"]
    # The rectangle is the only CVAT track.
    assert [t["label_id"] for t in payload["tracks"]] == [12]
    answer = json.loads(json.dumps(payload))
    answer["tracks"][0]["id"] = 7
    for item in answer["shapes"]:
        item["points"] = [float(value) for value in item["points"]]
    labels = {11: 1, 12: 2}
    again = decode_tracks(answer, labels, {7: "box"}, "editor", FRAMES, {1: "grasper-mask"})
    assert again == document
    # Masks cannot be read without the length of their clip, and the refusal's cause says so.
    with pytest.raises(DomainError, match=KEPT) as refused:
        decode_tracks(answer, labels, {7: "box"}, "editor")
    assert "number of frames" in str(refused.value.__cause__)
    # A label that had no mask track gets one named after the editor that drew it.
    assert decode_tracks(answer, labels, {7: "box"}, "editor", FRAMES).tracks[1].id == (
        "editor-mask-1"
    )


def test_masks_drawn_in_cvat_are_one_mask_for_each_label():
    part, other = ring(), np.zeros((HEIGHT, WIDTH), dtype=bool)
    part[12:16, 34:38] = False
    other[12:16, 34:38] = True
    erased = shape(ring(), 4)
    erased["points"] = [600.0, *erased["points"][-4:]]
    document = read(
        [
            # Two strokes of one label on one frame, stored with room around them: the
            # rectangle of the second lies over pixels of the first.
            shape(part, 3, margin=3, z_order=2, group=4),
            shape(other, 3, margin=8, occluded=True),
            shape(ring(5), 3, label=12),
            # CVAT keeps a shape whose pixels were all erased.
            erased,
            # A mask propagated to the next frame is held, not stored twice.
            shape(ring(2), 5),
            shape(ring(2), 6),
        ]
    )
    grasper, scissors = document.tracks
    assert (grasper.id, grasper.label_id) == ("editor-mask-1", 1)
    assert grasper.keyframes == [
        key(3, occluded=True),
        ended(key(3, occluded=True), 4),
        key(5, 2),
        ended(key(5, 2), 7),
    ]
    assert scissors.keyframes == [key(3, 5), ended(key(3, 5), 4)]
    # A mask on the last frame of the clip ends with the clip.
    assert read([shape(ring(), FRAMES - 1)]).tracks[0].keyframes == [key(FRAMES - 1)]


@pytest.mark.parametrize(
    "change",
    [
        {"type": "rectangle", "points": [1.0, 2.0, 20.0, 30.0]},
        {"type": "polygon"},
        {"rotation": 15.0},
        {"attributes": [{"spec_id": 1, "value": "x"}]},
        {"frame": FRAMES},
        {"label_id": 99},
        {"points": [0.0, 2.5, 1.5, 0.0, 0.0, 1.0, 1.0]},
        {"points": [0.0, 4.5, 0.0, 0.0, 1.0, 1.0]},
        {"points": [0.0, 3.0, 0.0, 0.0, 1.0, 1.0]},
        {"points": [1.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0]},
    ],
    ids=[
        "rectangle",
        "polygon",
        "rotated",
        "attributes",
        "frame",
        "label",
        "fraction",
        "rounded",
        "total",
        "empty-run",
    ],
)
def test_what_a_mask_cannot_be_is_refused_and_the_draft_is_kept(change):
    with pytest.raises(DomainError, match=KEPT):
        read([{**shape(ring(), 3), **change}])
    with pytest.raises(DomainError, match=KEPT):
        decode_tracks(
            {"tags": [{"frame": 0, "label_id": 11}], "tracks": [], "shapes": []},
            {11: 1},
            {},
            "editor",
            FRAMES,
        )


def test_a_draft_with_more_masks_than_a_revision_keeps_is_refused(monkeypatch):
    shapes = [shape(ring(frame % 3), frame) for frame in range(6)]
    # Six masks and the keyframe that ends them.
    assert len(read(shapes).tracks[0].keyframes) == 7
    monkeypatch.setattr(boundary, "MAX_MASK_FRAMES", 5)
    with pytest.raises(DomainError) as refused:
        read(shapes)
    assert str(refused.value) == boundary.TOO_MANY_MASKS and KEPT in boundary.TOO_MANY_MASKS
    monkeypatch.setattr(boundary, "MAX_MASK_FRAMES", 20_000)
    # What CVAT sends is bounded before it is read: six equal masks are one keyframe of
    # the document, and still six masks to read.
    resting = [shape(ring(), frame) for frame in range(6)]
    monkeypatch.setattr(boundary, "MAX_MASK_RUNS", len(key(0).rle) * 6 - 1)
    with pytest.raises(DomainError) as refused:
        read(resting)
    assert str(refused.value) == boundary.TOO_MANY_MASKS
    monkeypatch.setattr(boundary, "MAX_MASK_RUNS", len(key(0).rle) * 6)
    assert len(read(resting).tracks[0].keyframes) == 2

    def line(column):
        pixels = np.zeros((HEIGHT, WIDTH), dtype=bool)
        pixels[4:44, column] = True
        return pixels

    # Two thin parts far apart are two runs each, and many as the one mask of their label:
    # what the document would hold is bounded too.
    parts = [shape(line(2), 0), shape(line(50), 0)]
    assert [len(part["points"]) - 4 for part in parts] == [2, 2]
    united, end = read(parts).tracks[0].keyframes
    assert len(united.rle) == 82 and end.outside
    monkeypatch.setattr(boundary, "MAX_MASK_RUNS", 163)
    with pytest.raises(DomainError) as refused:
        read(parts)
    assert str(refused.value) == boundary.TOO_MANY_MASKS
    monkeypatch.setattr(boundary, "MAX_MASK_RUNS", 164)
    assert read(parts).tracks[0].keyframes == [united, end]


def submit(http, video, document, base=0):
    return http.post(
        f"/api/videos/{video['id']}/review", json={"base_revision": base, "document": document}
    )


def test_a_revision_with_masks_opens_in_cvat_and_an_edited_draft_is_submitted(http, video, cvat):
    prefix = f"/api/videos/{video['id']}"
    assert submit(http, video, revision()).status_code == 201
    opened = wait(http, http.post(prefix + "/editor", json={"base_revision": 1}).json())
    task = cvat[1]
    assert [s["frame"] for s in task["shapes"]] == [2, 3, 4, 5, 6, *range(9, FRAMES)]
    # The person repaints frame 5, erases frames 9 and later, and brushes Scissors on frame 1.
    task["shapes"] = [s for s in task["shapes"] if s["frame"] < 9 and s["frame"] != 5]
    task["shapes"] += [shape(ring(6), 5), shape(ring(9), 1, label=12)]
    submitted = http.post(prefix + "/cvat-submit", json={"editor_id": opened["editor_id"]})
    assert submitted.status_code == 201, submitted.text
    saved = TrackDocument.model_validate(http.get(prefix + "/tracks").json()["document"])
    assert [(t.id, t.label_id) for t in saved.tracks] == [
        ("box", 2),
        ("grasper-mask", 1),
        (f"{opened['editor_id']}-mask-2", 2),
    ]
    assert saved.tracks[1].keyframes == [
        key(2),
        key(4, 3),
        key(5, 6),
        key(6, 3),
        ended(key(6, 3), 7),
    ]
    assert saved.tracks[2].keyframes == [key(1, 9), ended(key(1, 9), 2)]
    # Only the frames whose pixels changed go to review: frame 6 shows what it showed.
    before = TrackDocument.model_validate(revision())
    assert changed_frames(before, saved, FRAMES) == {1, 5, *range(9, FRAMES)}
    (unit,) = http.get(f"/api/projects/{video['project_id']}/review-units").json()
    assert (unit["name"], unit["revision"]) == (f"Frames 0–{FRAMES - 1}", 2)
    # A mask is segmentation of its label, as a polygon is.
    assert unit["label_ids"] == [0, 1, 2]
    changes = http.get(prefix + "/changes", params={"base_revision": 2}).json()
    by_label = {item["label_id"]: item for item in changes["labels"]}
    assert (by_label[1]["changed"], by_label[1]["removed"]) == (1, FRAMES - 9)
    # Scissors was on frame 1 already, as its rectangle: the new mask changes that frame.
    assert (by_label[2]["added"], by_label[2]["changed"]) == (0, 1)
    earlier = http.get(prefix + "/revisions/1/tracks").json()["document"]
    assert earlier == TrackDocument.model_validate(revision()).model_dump(mode="json")
    # A jump lands on a pixel of the mask, not in its hole.
    structures = http.get(prefix + "/coverage").json()["structures"]
    row, column, frame = structures[0]["position"]
    assert frame == 2 and ring()[row, column] and not ring()[20, 18]


def test_the_review_picture_of_a_frame_shows_the_mask_that_is_held_there(http, video):
    # Masks on frames 2–5 from one keyframe, and no other shape: the range under review.
    assert submit(http, video, {"tracks": [track(key(2), ended(key(2), 6))]}).status_code == 201
    (unit,) = http.get(f"/api/projects/{video['project_id']}/review-units").json()

    def picture(frame, overlay):
        response = http.get(
            f"/api/review-units/{unit['id']}/preview",
            params={"base_revision": unit["revision"], "frame": frame, "overlay": overlay},
        )
        assert response.status_code == 200, response.text
        return np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB")).astype(int)

    for frame in (2, 4, 5):
        tinted = np.abs(picture(frame, True) - picture(frame, False)).sum(axis=-1) > 0
        # The pixels of the mask and no others: its hole and the gap between its parts stay.
        assert not (tinted & ~ring()).any()
        assert (tinted & ring()).sum() > 0.9 * ring().sum()


def test_a_jump_to_a_mask_lands_on_one_of_its_pixels(http, video):
    hollow = ring()
    hollow[12:16, 34:38] = False
    # A ring alone: the middle of the rectangle around it lies in its hole.
    mask = mask_keyframe(hollow, 2)
    assert mask.box == [8, 10, 28, 30] and not hollow[20, 18]
    assert submit(http, video, {"tracks": [track(mask, ended(mask, 4))]}).status_code == 201
    structure = http.get(f"/api/videos/{video['id']}/coverage").json()["structures"][0]
    row, column, frame = structure["position"]
    assert (structure["label_id"], structure["count"], frame) == (1, 2, 2)
    assert hollow[row, column]


def test_an_export_holds_the_masks_as_they_were_submitted(http, client, video, tmp_path):
    assert submit(http, video, revision()).status_code == 201
    stored = TrackDocument.model_validate(revision()).model_dump(mode="json")
    archive, manifest = test_dataset_exports.exported(
        http, client, video["project_id"], video["id"]
    )
    with archive:
        (sample,) = manifest["assets"]
        (annotation,) = sample["annotations"]
        document = json.loads(archive.read(annotation["file"]))
        assert document == stored
        # Read with nothing but what the manifest says, a mask is the pixels that were drawn.
        assert "rle" in manifest["conventions"]["video"]
        mask = document["tracks"][1]["keyframes"][0]
        values = np.repeat(np.arange(len(mask["rle"])) % 2 == 1, mask["rle"])
        pixels = np.zeros((HEIGHT, WIDTH), dtype=bool)
        pixels[
            mask["top"] : mask["top"] + mask["height"], mask["left"] : mask["left"] + mask["width"]
        ] = values.reshape(mask["height"], mask["width"])
        assert np.array_equal(pixels, ring())
        # The range under review goes out with the same masks.
        (unit,) = sample["review_units"]
        assert json.loads(archive.read(unit["file"])) == stored
        path = tmp_path / "masks.zip"
        path.write_bytes(archive.fp.getvalue())
        assert verify_export(path)["valid"]


def loose(frame):
    mask = key(frame)
    return MaskKeyframe(
        frame=frame,
        left=mask.left,
        top=mask.top,
        width=mask.width,
        height=mask.height + 1,
        rle=[*mask.rle[:-1], mask.rle[-1] + mask.width],
    )


@pytest.mark.parametrize(
    ("tracks", "sentence"),
    [
        ([track(loose(2))], assets.MASK_FORM),
        ([track(key(2), key(3))], assets.MASK_FORM),
        ([track(key(2), ended(key(2, 1), 4))], assets.MASK_FORM),
        ([track(key(2), ended(key(2), 4), ended(key(2), 6))], assets.MASK_FORM),
        ([track(key(2)), track(key(5), identifier="again")], assets.MASK_ORDER),
        ([track(key(2)), rectangle()], assets.MASK_ORDER),
        ([track(key(2), label=2), track(key(2), identifier="first")], assets.MASK_ORDER),
        (
            [track(key(2).model_copy(update={"left": 40}))],
            "Track geometry or frame is outside this video.",
        ),
    ],
    ids=["loose", "repeated", "end-differs", "ended-twice", "two-tracks", "before", "order", "out"],
)
def test_a_mask_revision_cvat_could_not_return_exactly_is_refused(http, video, tracks, sentence):
    refused = submit(http, video, {"tracks": tracks})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == sentence
    assert http.get(f"/api/videos/{video['id']}/tracks").json()["base_revision"] == 0


def test_a_revision_keeps_a_bounded_number_of_mask_frames_and_runs(http, video, monkeypatch):
    held = {"tracks": [track(key(2))]}
    monkeypatch.setattr(assets, "MAX_MASK_FRAMES", FRAMES - 3)
    refused = submit(http, video, held)
    assert refused.status_code == 422
    assert refused.json()["detail"].startswith(
        f"These tracks hold pixel masks on {FRAMES - 2} frames in {len(key(2).rle)} runs"
    )
    monkeypatch.setattr(assets, "MAX_MASK_FRAMES", FRAMES - 2)
    monkeypatch.setattr(assets, "MAX_MASK_RUNS", len(key(2).rle) - 1)
    assert submit(http, video, held).status_code == 422
    monkeypatch.setattr(assets, "MAX_MASK_RUNS", len(key(2).rle))
    assert submit(http, video, held).status_code == 201


class Painter:
    """A tracker that answers with outlines and the exact masks they were made from."""

    def __init__(self, pixels, lost=None, notes=()):
        self.pixels, self.lost, self.notes, self.calls = pixels, lost, list(notes), []

    def track(
        self, source, width, height, seed, frame_count, progress, output="box", seed_mask=None
    ):
        self.calls.append((output, seed_mask))
        frames = range(seed.frame, min(seed.frame + frame_count, self.lost or FRAMES))
        keys = [polygon_from_mask(self.pixels(n).astype(np.uint8), n)[0] for n in frames]
        masks = {n: mask_png(self.pixels(n).astype(np.uint8)) for n in frames}
        loss = (
            TrackingLoss(frame=self.lost, reason="absent", stop=seed.frame + frame_count)
            if self.lost
            else None
        )
        return VideoTrackingResult(keys, masks, self.notes, loss)


def solid(frame):
    pixels = np.zeros((HEIGHT, WIDTH), dtype=bool)
    pixels[10:30, 8 + frame : 28 + frame] = True
    return pixels


def speck(frame):
    pixels = solid(frame)
    pixels[40, 60] = True
    return pixels


def follow(http, video, editor, tracker, seed, output, count=6):
    http.app.state.services.video_tracking.provider = tracker
    response = http.post(
        f"/api/videos/{video['id']}/track",
        json={
            "editor_id": editor,
            "base_revision": 0,
            "client_id": 3,
            "label_id": 1,
            "seed": seed.model_dump(),
            "output": output,
            "frame_count": count,
            "draft_signature": "a" * 64,
        },
    )
    assert response.status_code == 202, response.text
    job = loss_tests.finish(http, response.json())
    if job["status"] != "succeeded":
        return job, None
    path = f"/api/videos/{video['id']}/tracking-proposals/{job['result']['video_proposal_id']}"
    return job, http.get(path).json()


@pytest.fixture
def editor(http, video, cvat):
    opened = wait(
        http, http.post(f"/api/videos/{video['id']}/editor", json={"base_revision": 0}).json()
    )
    return opened["editor_id"]


def test_a_result_an_outline_cannot_show_is_proposed_as_masks(http, video, editor):
    assert outline_loss(solid(0).astype(np.uint8)) == 0
    assert (
        0 < outline_loss(speck(0).astype(np.uint8)) < 0.01 < outline_loss(ring().astype(np.uint8))
    )
    # A hole the outline fills and a part it drops each count, alone and together.
    holed, apart = ring(), ring()
    holed[12:16, 34:38] = False
    apart[16:24, 14:22] = True
    assert outline_loss(holed.astype(np.uint8)) == 64 / 336
    assert outline_loss(apart.astype(np.uint8)) == 16 / 416
    assert outline_loss(ring().astype(np.uint8)) == (64 + 16) / 352
    seed = polygon_from_mask(solid(2).astype(np.uint8), 2)[0]
    # One solid part, and one with a stray pixel, stay polygons a person can drag.
    for pixels in (solid, speck):
        _, proposal = follow(http, video, editor, Painter(pixels), seed, "polygon")
        assert proposal["request"]["output"] == "polygon"
        assert all("points" in item for item in proposal["keyframes"])
        assert proposal["request"]["client_id"] == 3
    _, proposal = follow(http, video, editor, Painter(lambda n: ring(n)), seed, "polygon")
    assert proposal["request"]["output"] == "mask"
    # The polygon that was selected is not the mask: the result is a new object.
    assert proposal["request"]["client_id"] is None
    assert [MaskKeyframe.model_validate(item) for item in proposal["keyframes"]] == [
        key(frame, frame) for frame in range(2, 8)
    ]
    assert proposal["warnings"] == [
        "6 frames have holes or several parts that an outline cannot show, so the result is a "
        "pixel mask on every frame. Correct it with CVAT's brush and eraser. "
        "The selected polygon track was not changed."
    ]
    assert proposal["masks_key"]


def test_tracking_from_a_brushed_mask_gives_masks_of_the_same_object(http, video, editor):
    # What the tracker says about its outlines is not said of masks, which keep every pixel.
    tracker = Painter(solid, notes=["6 frames contain holes. Polygons show the outer outline."])
    _, proposal = follow(http, video, editor, tracker, key(2, 2), "mask")
    (output, seed_mask), *_ = tracker.calls
    # The tracker draws outlines from the brushed pixels, which it is given exactly.
    assert output == "polygon"
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(seed_mask)).convert("L")) > 0, ring(2))
    assert proposal["request"]["output"] == "mask" and proposal["request"]["client_id"] == 3
    # The brushed frame keeps the person's own pixels; the others are the tracker's.
    assert [MaskKeyframe.model_validate(item) for item in proposal["keyframes"]] == [
        key(2, 2),
        *(mask_keyframe(solid(frame), frame) for frame in range(3, 8)),
    ]
    assert proposal["warnings"] == []

    class Boxes:
        def track(self, source, width, height, seed, frame_count, *_, **__):
            keys = [polygon_from_mask(solid(n).astype(np.uint8), n)[0] for n in range(2, 8)]
            return VideoTrackingResult(keys, {}, [])

    job, _ = follow(http, video, editor, Boxes(), key(2, 2), "mask")
    assert job["status"] == "failed"
    assert job["error"] == "The tracker returned the wrong annotation shape."


def test_inputs_for_an_object_that_is_a_mask_update_it_as_a_mask(
    http, video, editor, monkeypatch, hosted_presets
):
    service = http.app.state.services
    hosted_presets.ensure(video["project_id"])
    models = http.get(f"/api/cvat/editors/{editor}").json()["detection_models"]
    model = next(m for m in models if m["provider"] == "sam2")
    segmented = {"pixels": solid(2)}
    monkeypatch.setattr(
        service.models,
        "spatial_provider",
        lambda model: SimpleNamespace(
            predict_prompted=lambda *_: Prediction(segmented["pixels"].astype(np.uint8))
        ),
    )
    tracker = Painter(solid)
    service.video_tracking.provider = tracker

    def update(**fields):
        response = http.post(
            f"/api/videos/{video['id']}/interactive",
            json={
                "editor_id": editor,
                "base_revision": 0,
                "model_id": model["id"],
                "label_id": 1,
                "client_id": 7,
                "frame": 2,
                "draft_signature": "a" * 64,
                "spatial_prompt": {"points": [{"coordinates": [20, 18]}]},
                **fields,
            },
        )
        if response.status_code != 202:
            return response, None
        job = loss_tests.finish(http, response.json())
        if job["status"] != "succeeded":
            return job, None
        path = f"/api/videos/{video['id']}/tracking-proposals/{job['result']['video_proposal_id']}"
        return job, http.get(path).json()

    # A polygon object and one solid part: its outline is updated, as before.
    _, proposal = update()
    assert (proposal["request"]["output"], proposal["request"]["client_id"]) == ("polygon", 7)
    # The same result for an object that is a mask replaces that mask as a mask.
    _, proposal = update(output="mask")
    assert (proposal["request"]["output"], proposal["request"]["client_id"]) == ("mask", 7)
    assert [MaskKeyframe.model_validate(item) for item in proposal["keyframes"]] == [
        mask_keyframe(solid(2), 2)
    ]
    assert proposal["warnings"] == [] and not tracker.calls
    # Over a range the tracker starts from the segmented pixels, and every frame is a mask.
    _, proposal = update(output="mask", frame_count=3)
    assert (proposal["request"]["output"], proposal["request"]["client_id"]) == ("mask", 7)
    assert [MaskKeyframe.model_validate(item) for item in proposal["keyframes"]] == [
        mask_keyframe(solid(frame), frame) for frame in (2, 3, 4)
    ]
    ((output, seed_mask),) = tracker.calls
    assert output == "polygon"
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(seed_mask)).convert("L")) > 0, solid(2))
    # A polygon object whose result needs a mask keeps its outline: the mask is a new object.
    segmented["pixels"] = ring(2)
    _, proposal = update()
    assert (proposal["request"]["output"], proposal["request"]["client_id"]) == ("mask", None)
    assert proposal["warnings"][-1].endswith("The selected polygon track was not changed.")
    # A mask no keyframe can hold is refused in words, and only the two shapes can be asked for.
    monkeypatch.setattr(tracking, "mask_keyframe", lambda *_, **__: MaskKeyframe(frame=0))
    job, _ = update(output="mask")
    assert job["error"] == (
        "The segmented mask is too detailed to keep as a pixel mask. "
        "Adjust the points or box and retry."
    )
    refused, _ = update(output="box")
    assert refused.status_code == 422


def chat(http, video, editor, arguments, **selected):
    """Ask the assistant to track what is selected in CVAT, as the editor page does."""
    http.app.state.services.assistants.provider.queue.append(
        ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="t", name="track_selected_video_tool", arguments=arguments)],
        )
    )
    response = http.post(
        f"/api/projects/{video['project_id']}/assistant",
        json={
            "message": "Track this",
            "context": {
                "base_revision": 0,
                "video": {
                    "video_id": video["id"],
                    "editor_id": editor,
                    "frame": 2,
                    "client_id": 3,
                    "label_id": 1,
                    "draft_signature": "a" * 64,
                    **selected,
                },
            },
        },
    )
    assert response.status_code == 200, response.text
    reply = response.json()
    job = loss_tests.finish(http, {"id": reply["job_id"]})
    assert job["status"] == "succeeded", job.get("error")
    path = f"/api/videos/{video['id']}/tracking-proposals/{job['result']['video_proposal_id']}"
    return reply, http.get(path).json()


def test_asking_to_track_a_selected_mask_tracks_it_as_a_mask(http, video, editor):
    brushed = key(2, 2).model_dump(include={"left", "top", "width", "height", "rle"})
    tracker = Painter(solid)
    http.app.state.services.video_tracking.provider = tracker
    reply, proposal = chat(http, video, editor, {"frame_count": 3}, mask=brushed)
    assert reply["message"].startswith("Tracking the selected tool with SAM 2.1.")
    # A mask stays a mask unless something else is asked for, and stays the same object.
    assert proposal["request"]["output"] == "mask" and proposal["request"]["client_id"] == 3
    assert MaskKeyframe.model_validate(proposal["request"]["seed"]) == key(2, 2)
    assert [MaskKeyframe.model_validate(item) for item in proposal["keyframes"]] == [
        key(2, 2),
        mask_keyframe(solid(3), 3),
        mask_keyframe(solid(4), 4),
    ]
    # One frame of a selected mask is that mask: no tracker runs.
    tracker.calls.clear()
    reply, proposal = chat(http, video, editor, {"frame_count": 1}, mask=brushed)
    assert reply["message"].startswith("Preparing the selected annotation.")
    assert [MaskKeyframe.model_validate(item) for item in proposal["keyframes"]] == [key(2, 2)]
    assert tracker.calls == []
    # A selected rectangle is still a rectangle.
    _, proposal = chat(http, video, editor, {"frame_count": 1}, box=[8, 10, 28, 30])
    assert proposal["request"]["output"] == "box" and "box" in proposal["keyframes"][0]
    # A mask that does not fill its rectangle is no selection.
    http.app.state.services.assistants.provider.queue.clear()
    refused = http.post(
        f"/api/projects/{video['project_id']}/assistant",
        json={
            "message": "Track this",
            "context": {
                "base_revision": 0,
                "video": {
                    "video_id": video["id"],
                    "editor_id": editor,
                    "frame": 2,
                    "draft_signature": "a" * 64,
                    "mask": {**brushed, "rle": brushed["rle"][:-1]},
                },
            },
        },
    )
    assert refused.status_code == 422
    assert "Mask runs must fill their rectangle, background first." in refused.text


def test_a_mask_proposal_is_bounded(http, video, editor, monkeypatch):
    monkeypatch.setattr(tracking, "MAX_MASK_RUNS", 2 * 6 * len(key(0).rle) - 2)
    job, _ = follow(http, video, editor, Painter(lambda n: ring(n)), key(2, 2), "mask")
    assert job["status"] == "failed"
    assert job["error"] == "Mask proposal exceeds the geometry limit. Use a shorter frame range."
    monkeypatch.setattr(tracking, "MAX_MASK_RUNS", 2 * 6 * len(key(0).rle))
    job, _ = follow(http, video, editor, Painter(lambda n: ring(n)), key(2, 2), "mask")
    assert job["status"] == "succeeded"


def test_a_lost_mask_ends_its_label_and_a_later_mask_continues_it(http, video, editor, cvat):
    prefix = f"/api/videos/{video['id']}"
    job, proposal = follow(
        http, video, editor, Painter(lambda n: ring(n), lost=6), key(2, 2), "mask", count=20
    )
    keys = [MaskKeyframe.model_validate(item) for item in proposal["keyframes"]]
    assert keys == [*(key(n, n) for n in range(2, 6)), ended(key(5, 5), 6)]
    assert proposal["loss"]["frame"] == 6 and job["result"]["tracking_loss"]["stop"] == 22
    assert (
        "draw its mask there with the brush, select it, and track again."
        in (proposal["warnings"][0])
    )
    assert "Continue here" not in proposal["warnings"][0]
    # The page puts the proposal's masks into the draft; the person brushes frame 9 later.
    cvat[1]["shapes"] = [shape(ring(n), n) for n in range(2, 6)] + [shape(ring(1), 9)]
    submitted = http.post(prefix + "/cvat-submit", json={"editor_id": editor})
    assert submitted.status_code == 201, submitted.text
    saved = TrackDocument.model_validate(http.get(prefix + "/tracks").json()["document"])
    (mask,) = saved.tracks
    assert [loss.frame for loss in mask.losses] == [6]
    # Frames 6–8 are unknown; from frame 9 the label is annotated again.
    assert mask.untracked() == {6, 7, 8}


def test_a_mask_result_is_compared_with_the_revision_that_holds_it(http, video, editor, cvat):
    prefix = f"/api/videos/{video['id']}"

    def still(frame):
        """The object rests on frames 2–4 and has moved on frame 5."""
        return ring(0 if frame < 5 else 3)

    _, proposal = follow(http, video, editor, Painter(still), key(2), "mask", count=4)
    assert [item["frame"] for item in proposal["keyframes"]] == [2, 3, 4, 5]
    # The page puts the result into the draft. The person fills the hole on frame 5, which
    # leaves the rectangle around the mask as the model had it, and submits.
    filled = ring(3)
    filled[16:24, 17:25] = True
    cvat[1]["shapes"] = [shape(ring(), n) for n in (2, 3, 4)] + [shape(filled, 5)]
    submitted = http.post(prefix + "/cvat-submit", json={"editor_id": editor})
    assert submitted.status_code == 201, submitted.text
    saved = TrackDocument.model_validate(http.get(prefix + "/tracks").json()["document"])
    # The revision holds one keyframe for the three frames on which the mask rests.
    repainted = mask_keyframe(filled, 5)
    assert repainted.box == key(5, 3).box
    assert saved.tracks[0].keyframes == [key(2), repainted, ended(repainted, 6)]
    compared = http.get(prefix + "/model-proposals", params={"base_revision": 1}).json()
    (result,) = compared["proposals"]
    # Frames 3 and 4 are kept as proposed although the revision has no keyframe there.
    assert (result["start"], result["stop"]) == (2, 6)
    assert (result["kept"], result["changed"]) == (3, 1)
    assert result["places"] == [{"kind": "frames", "start": 5, "stop": 6}]
    assert compared["unmatched"] == 0
    # What is drawn for comparison is the model's own mask on every frame.
    shapes = http.get(prefix + f"/model-proposals/{result['proposal_id']}").json()
    assert [MaskKeyframe.model_validate(item) for item in shapes["keyframes"]] == [
        key(2),
        key(3),
        key(4),
        key(5, 3),
    ]


def test_training_reads_a_mask_as_its_own_pixels():
    document = TrackDocument.model_validate({"tracks": revision()["tracks"][1:]})
    assert not polygon_mask(document, 1, WIDTH, HEIGHT).any()
    for frame, shift in ((2, 0), (3, 0), (4, 3), (6, 3), (9, 1), (FRAMES - 1, 1)):
        labels = polygon_mask(document, frame, WIDTH, HEIGHT)
        assert np.array_equal(labels == 1, ring(shift)), frame
        # The hole is background, not part of the object.
        assert labels[20, 18 + shift] == 0
    assert not (polygon_mask(document, 7, WIDTH, HEIGHT) == 1).any()
    crossing = TrackDocument.model_validate(
        {"tracks": [track(key(2)), track(key(2, 4), label=2, identifier="scissors-mask")]}
    )
    with pytest.raises(DomainError, match="overlapping segmentation classes"):
        polygon_mask(crossing, 2, WIDTH, HEIGHT)
