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

"""A tracker that loses its target ends the track there, and the track can be continued."""

import io
import json
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import get_args

import httpx
import numpy as np
import pytest
import test_videos
import torch
from PIL import Image

from monailabel.core.models import ReviewDecision, Split
from monailabel.core.ports import VideoTrackingResult
from monailabel.core.review_units import FrameScope
from monailabel.core.video import (
    TRACKING_PATIENCE,
    ObjectTrack,
    PolygonKeyframe,
    TrackDocument,
    TrackingLoss,
    TrackingMonitor,
    TrackKeyframe,
    VideoTrackingProposal,
    VideoTrackingRequest,
)
from monailabel.server.learning_data.cases import cases, unit_samples
from monailabel.server.review_units.video import EventKind, timeline
from monailabel.server.video.losses import restore_losses
from monailabel.server.video.models import VideoEditor
from monailabel.viewers.cvat import CvatClient, decode_tracks, encode_tracks

FRAMES = 48
isolated_cvat = test_videos.isolated_cvat
wait = test_videos.wait


@pytest.fixture
def clip(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required for the video decoding integration test")
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=10",
            "-frames:v",
            str(FRAMES),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


@pytest.fixture
def video(http, client, clip):
    project = client.post("/api/projects", {"name": "Tracking loss"})
    response = http.post(
        f"/api/projects/{project['id']}/videos/upload",
        params={"name": "clip.mp4", "group_id": "procedure-1", "labels": ["Grasper", "Scissors"]},
        content=clip.read_bytes(),
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
def editor(http, video):
    """A ready editor whose CVAT draft the server never needs to read."""
    record = VideoEditor(
        project_id=video["project_id"],
        asset_id=video["id"],
        base_revision=0,
        mode="annotation",
        server_url="http://cvat.test",
        task_id=11,
        job_id=21,
        ready=True,
        label_map={1: 101, 2: 102},
    )
    with http.app.state.services.store.transaction() as session:
        session.insert(record)
    return record


@pytest.fixture
def cvat(http):
    """CVAT's task API, keeping each task's annotations the way the browser saved them."""
    tasks = {}

    def respond(request):
        path = request.url.path
        if path == "/api/tasks" and request.method == "GET":
            return httpx.Response(200, json={"results": []})
        if path == "/api/tasks" and request.method == "POST":
            tasks[len(tasks) + 1] = {"tags": [], "shapes": [], "tracks": []}
            return httpx.Response(201, json={"id": len(tasks)})
        if path.startswith("/api/requests/"):
            return httpx.Response(200, json={"status": "finished"})
        if path == "/api/labels":
            return httpx.Response(
                200,
                json={"results": [{"name": "Grasper", "id": 11}, {"name": "Scissors", "id": 12}]},
            )
        if path == "/api/jobs":
            return httpx.Response(200, json={"results": [{"id": 101, "type": "annotation"}]})
        identifier = int(path.split("/")[3])
        if path.endswith("/data/"):
            return httpx.Response(202, json={"rq_id": f"import:task-{identifier}"})
        if path.endswith("/data/meta"):
            return httpx.Response(
                200,
                json={
                    "size": FRAMES,
                    "start_frame": 0,
                    "stop_frame": FRAMES - 1,
                    "frames": [{"width": 64, "height": 48}],
                },
            )
        if path.endswith("/annotations"):
            if request.method == "PUT":
                tasks[identifier] = json.loads(request.content)
                for index, track in enumerate(tasks[identifier]["tracks"]):
                    track["id"] = 900 + index
            return httpx.Response(200, json=tasks[identifier])
        raise AssertionError(path)

    adapter = CvatClient("http://cvat.test", "test-token")
    adapter.http.close()
    adapter.http = httpx.Client(base_url="http://cvat.test", transport=httpx.MockTransport(respond))
    editors = http.app.state.services.video_editors
    editors.client, editors.managed, editors.public_url = adapter, False, "http://cvat.test"
    return tasks


def shape(frame, output="box"):
    """Geometry that differs on every frame, so a changed frame is always detectable."""
    box = [1.0 + frame / 2, 2.0, 21.0 + frame / 2, 30.0 + frame / 8]
    if output == "polygon":
        left, top, right, bottom = box
        return PolygonKeyframe(frame=frame, points=[left, top, right, top, right, bottom])
    return TrackKeyframe(frame=frame, box=box)


class ScriptedTracker:
    """Plays back a mask area per frame through the monitor the SAM 2 tracker uses."""

    def __init__(self, areas=None):
        self.areas, self.calls = areas or {}, []

    def track(
        self, source, width, height, seed, frame_count, progress, output="box", seed_mask=None
    ):
        self.calls.append((seed.frame, frame_count))
        monitor, keys, masks, missed, last = TrackingMonitor(), [], {}, [], seed
        for frame in range(seed.frame, seed.frame + frame_count):
            if monitor.observe(self.areas.get(frame, 400)):
                missed.append(frame)
                if monitor.lost:
                    break
                continue
            for gap in missed:
                keys.append(last.model_copy(update={"frame": gap, "outside": True}))
            missed.clear()
            last = shape(frame, output)
            keys.append(last)
            if output == "polygon":
                masks[frame] = f"mask-{frame}".encode()
        loss = (
            TrackingLoss(frame=missed[0], reason=monitor.reason, stop=seed.frame + frame_count)
            if missed
            else None
        )
        return VideoTrackingResult(keys, masks, [], loss)


class OutsideTracker(ScriptedTracker):
    """A tracker with no signal of its own: every frame comes back, absent ones as outside."""

    def track(
        self, source, width, height, seed, frame_count, progress, output="box", seed_mask=None
    ):
        self.calls.append((seed.frame, frame_count))
        frames = range(seed.frame, seed.frame + frame_count)
        keys = [
            shape(frame, output).model_copy(update={"outside": not self.areas.get(frame, 400)})
            for frame in frames
        ]
        masks = {frame: f"mask-{frame}".encode() for frame in frames} if output == "polygon" else {}
        return VideoTrackingResult(keys, masks, [], None)


def absent(*frames):
    return dict.fromkeys(frames, 0)


def finish(http, job):
    for _ in range(300):
        result = http.get(f"/api/jobs/{job['id']}").json()
        if result["status"] in {"succeeded", "failed", "cancelled"}:
            return result
        time.sleep(0.02)
    pytest.fail("Video job timed out")


def track(http, video, editor_id, tracker, *, start=2, count=40, output="box", revision=0):
    """Track from a selected shape and return the finished job and its proposal."""
    http.app.state.services.video_tracking.provider = tracker
    response = http.post(
        f"/api/videos/{video['id']}/track",
        json={
            "editor_id": editor_id,
            "base_revision": revision,
            "client_id": 3,
            "label_id": 1,
            "seed": shape(start, output).model_dump(),
            "output": output,
            "frame_count": count,
            "draft_signature": "a" * 64,
        },
    )
    assert response.status_code == 202, response.text
    job = finish(http, response.json())
    if job["status"] != "succeeded":
        return job, None
    proposal = http.get(
        f"/api/videos/{video['id']}/tracking-proposals/{job['result']['video_proposal_id']}"
    )
    assert proposal.status_code == 200, proposal.text
    return job, proposal.json()


def test_the_monitor_bridges_a_short_absence_and_gives_up_after_the_patience_window():
    monitor = TrackingMonitor()
    assert monitor.observe(1000) is None
    for _ in range(TRACKING_PATIENCE - 1):
        assert monitor.observe(0) == "absent"
    assert not monitor.lost
    assert monitor.observe(1000) is None and monitor.missing == 0 and monitor.reason is None
    for _ in range(TRACKING_PATIENCE):
        assert not monitor.lost
        monitor.observe(0)
    assert monitor.lost and monitor.reason == "absent"


def test_the_monitor_rejects_masks_that_cannot_be_the_same_object():
    monitor = TrackingMonitor()
    assert monitor.observe(1000) is None and monitor.observe(1040) is None
    # The limits are exclusive: a mask at 1% or at twice the largest is still the object.
    assert monitor.observe(11) is None and monitor.observe(2080) is None
    assert monitor.observe(2000) is None
    assert monitor.observe(20) == "collapsed"
    assert monitor.observe(4161) == "expanded"
    # The cause is the one that started the absence, not the last one seen.
    assert monitor.observe(0) == "absent" and monitor.reason == "collapsed"
    assert monitor.observe(1500) is None and monitor.largest == 2080
    # The very first mask has nothing to be compared with.
    assert TrackingMonitor().observe(1) is None


def test_the_monitor_follows_an_object_that_is_still_coming_into_view():
    # SAM 2.1 mask areas from a seed on the visible sliver of an object leaving an occluder.
    emerging = [88, 205, 334, 475, 617, 758, 889, 1003, 1058, 1062]
    monitor = TrackingMonitor()
    assert [monitor.observe(area) for area in emerging] == [None] * len(emerging)
    # Its size has settled, so a mask that now jumps onto something larger is rejected.
    assert monitor.settled and monitor.observe(2968) == "expanded"
    assert monitor.observe(2532) == "expanded" and monitor.observe(1060) is None


@pytest.mark.parametrize("tracker", [ScriptedTracker, OutsideTracker])
def test_a_lost_target_ends_the_track_on_the_last_frame_it_was_seen(http, video, editor, tracker):
    job, proposal = track(http, video, editor.id, tracker(absent(*range(12, FRAMES))))
    keys = proposal["keyframes"]
    assert [key["frame"] for key in keys] == list(range(2, 13))
    assert [key["outside"] for key in keys] == [False] * 10 + [True]
    # The keyframe that ends the track repeats the last shape; nothing is invented after it.
    assert keys[-1]["box"] == keys[-2]["box"] == shape(11).box
    loss = {"frame": 12, "reason": "absent", "stop": 42, "time": 1.2}
    assert proposal["loss"] == job["result"]["tracking_loss"] == loss
    assert proposal["warnings"] == [
        "Tracking lost the target at frame 12 (1.20 s): it is hidden or has left the view. "
        "The track ends at frame 11 and frames 12–41 were not tracked. Go to a later frame "
        "where the target is visible, choose Continue here, correct its shape, and track again."
    ]


@pytest.mark.parametrize("tracker", [ScriptedTracker, OutsideTracker])
def test_a_short_occlusion_is_bridged_with_absent_frames(http, video, editor, tracker):
    hidden = range(8, 8 + TRACKING_PATIENCE - 1)
    job, proposal = track(http, video, editor.id, tracker(absent(*hidden)))
    keys = proposal["keyframes"]
    assert [key["frame"] for key in keys] == list(range(2, 42))
    assert {key["frame"] for key in keys if key["outside"]} == set(hidden)
    assert proposal["loss"] is None and proposal["warnings"] == []
    assert "tracking_loss" not in job["result"]


@pytest.mark.parametrize("tracker", [ScriptedTracker, OutsideTracker])
def test_a_target_back_after_the_patience_window_is_not_adopted(http, video, editor, tracker):
    hidden = range(8, 8 + TRACKING_PATIENCE)
    _, proposal = track(http, video, editor.id, tracker(absent(*hidden)))
    assert [key["frame"] for key in proposal["keyframes"]] == list(range(2, 9))
    assert proposal["loss"]["frame"] == 8 and proposal["loss"]["stop"] == 42


@pytest.mark.parametrize(
    "areas,reason,why",
    [
        ({12: 3}, "collapsed", "its mask shrank to almost nothing"),
        ({12: 801}, "expanded", "its mask jumped onto a much larger region"),
    ],
)
def test_an_implausible_mask_is_a_loss_with_its_cause(http, video, editor, areas, reason, why):
    script = areas | absent(*range(13, FRAMES))
    _, proposal = track(http, video, editor.id, ScriptedTracker(script))
    assert proposal["loss"]["frame"] == 12 and proposal["loss"]["reason"] == reason
    assert why in proposal["warnings"][0]
    assert proposal["keyframes"][-1] == {**shape(11).model_dump(), "frame": 12, "outside": True}


def test_masks_stop_where_the_track_does(http, video, editor):
    job, proposal = track(
        http,
        video,
        editor.id,
        OutsideTracker(absent(5, 6, *range(12, FRAMES))),
        output="polygon",
    )
    assert proposal["loss"]["frame"] == 12
    archive = http.get(
        f"/api/videos/{video['id']}/tracking-proposals/{proposal['id']}/masks"
    ).content
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        assert json.loads(bundle.read("metadata.json"))["frames"] == list(range(2, 12))
        assert sorted(bundle.namelist())[-2:] == ["000011.png", "metadata.json"]


class Reply:
    """A tracker that returns one prepared result."""

    def __init__(self, result):
        self.result = result

    def track(self, *args, **kwargs):
        return self.result


@pytest.mark.parametrize(
    "result,error",
    [
        # A loss that does not follow the last frame with the target.
        (
            VideoTrackingResult(
                [shape(frame) for frame in range(2, 10)],
                {},
                [],
                TrackingLoss(frame=12, reason="absent", stop=42),
            ),
            "invalid source-frame geometry",
        ),
        # A lost track that still covers every requested frame.
        (
            VideoTrackingResult(
                [shape(frame) for frame in range(2, 42)],
                {},
                [],
                TrackingLoss(frame=42, reason="absent", stop=43),
            ),
            "invalid source-frame geometry",
        ),
        # A lost track ending on a frame without the target.
        (
            VideoTrackingResult(
                [shape(2), shape(3).model_copy(update={"outside": True})],
                {},
                [],
                TrackingLoss(frame=4, reason="absent", stop=42),
            ),
            "invalid source-frame geometry",
        ),
        # Fewer frames than requested and no loss to explain it.
        (
            VideoTrackingResult([shape(frame) for frame in range(2, 10)], {}, [], None),
            "invalid source-frame geometry",
        ),
        # Nothing at all on the frame the person started from.
        (
            VideoTrackingResult(
                [shape(frame).model_copy(update={"outside": True}) for frame in range(2, 42)],
                {},
                [],
                None,
            ),
            "did not find the tool on the starting frame",
        ),
    ],
)
def test_an_inconsistent_tracker_result_creates_no_proposal(http, video, editor, result, error):
    job, proposal = track(http, video, editor.id, Reply(result))
    assert job["status"] == "failed" and error in job["error"] and proposal is None
    assert not http.app.state.services.store.list(VideoTrackingProposal, video["project_id"])


def lost_track(*, stop=30, loss=True, points=None):
    """Seen on frames 0–4 and 7–9, hidden on 5–6, lost at frame 10."""
    key = PolygonKeyframe(frame=0, points=points or [5, 5, 20, 5, 20, 20, 5, 20])
    keys = [
        key.model_copy(update={"frame": frame, "outside": frame in {5, 6, 10}})
        for frame in range(11)
    ]
    return {
        "id": "tool",
        "label_id": 1,
        "keyframes": [key.model_dump() for key in keys],
        "losses": [{"frame": 10, "reason": "absent", "stop": stop, "time": 1.0}] if loss else [],
    }


def test_a_loss_names_the_keyframe_that_ends_its_track(http, video):
    path = f"/api/videos/{video['id']}/review"
    for frame in (9, 11):
        track = lost_track()
        track["losses"][0]["frame"] = frame
        response = http.post(path, json={"base_revision": 0, "document": {"tracks": [track]}})
        assert response.status_code == 422 and "outside keyframe" in response.text
    beyond = http.post(
        path, json={"base_revision": 0, "document": {"tracks": [lost_track(stop=FRAMES + 1)]}}
    )
    assert beyond.status_code == 422 and "beyond this video" in beyond.text
    assert http.get(f"/api/videos/{video['id']}/tracks").json()["base_revision"] == 0


def test_untracked_frames_last_until_the_object_is_shown_again():
    track = ObjectTrack.model_validate(lost_track())
    assert track.untracked() == set(range(10, 30))
    key = track.keyframes[0]
    later = [
        # An outside keyframe a proposal left in the untracked frames does not end them.
        key.model_copy(update={"frame": 14, "outside": True}),
        key.model_copy(update={"frame": 20}),
        key.model_copy(update={"frame": 21, "outside": True}),
    ]
    continued = track.model_copy(update={"keyframes": [*track.keyframes, *later]})
    assert continued.untracked() == set(range(10, 20))
    # Hidden frames between two sightings are absent, not untracked.
    assert not {5, 6} & continued.untracked()
    assert TrackDocument(tracks=[continued]).untracked() == set(range(10, 20))


def test_absent_frames_and_the_loss_round_trip_through_cvat(http, video, cvat):
    document = TrackDocument.model_validate({"tracks": [lost_track()]})
    encoded = encode_tracks(document, {1: 11})
    assert [s["outside"] for s in encoded["tracks"][0]["shapes"]] == [
        frame in {5, 6, 10} for frame in range(11)
    ]
    encoded["tracks"][0]["id"] = 7
    decoded = decode_tracks(encoded, {11: 1}, {7: "tool"}, "editor")
    # CVAT keeps the absent frames; only the server knows why the track ends.
    assert decoded.tracks[0].keyframes == document.tracks[0].keyframes
    assert decoded.tracks[0].losses == [] and decoded != document
    assert restore_losses(decoded, document, []) == document

    prefix = f"/api/videos/{video['id']}"
    http.post(
        prefix + "/review", json={"base_revision": 0, "document": document.model_dump()}
    ).raise_for_status()
    opened = wait(http, http.post(prefix + "/editor", json={"base_revision": 1}).json())
    assert [s["outside"] for s in cvat[1]["tracks"][0]["shapes"]] == [
        frame in {5, 6, 10} for frame in range(11)
    ]
    assert "losses" not in json.dumps(cvat[1])
    submitted = http.post(prefix + "/cvat-submit", json={"editor_id": opened["editor_id"]})
    assert submitted.status_code == 201, submitted.text
    saved = http.get(prefix + "/tracks").json()
    assert saved["base_revision"] == 2 and saved["document"] == document.model_dump()


def proposal_with_loss(keys, loss=10, label=1):
    return VideoTrackingProposal(
        project_id="project",
        asset_id="clip",
        request=VideoTrackingRequest(
            editor_id="editor",
            base_revision=0,
            client_id=None,
            label_id=label,
            seed=keys[0],
            frame_count=30,
            draft_signature="a" * 64,
        ),
        keyframes=[*keys, keys[-1].model_copy(update={"frame": loss, "outside": True})],
        provider="sam2",
        loss=TrackingLoss(frame=loss, reason="absent", stop=30, time=1.0),
    )


def test_a_loss_follows_the_track_that_carries_the_proposal():
    keys = [shape(frame) for frame in range(10)]
    proposal = proposal_with_loss(keys)
    ended = [*keys, keys[-1].model_copy(update={"frame": 10, "outside": True})]
    base = TrackDocument()

    def restored(*tracks):
        document = TrackDocument(
            tracks=[
                ObjectTrack(id=f"t{index}", label_id=label, keyframes=keyframes)
                for index, (label, keyframes) in enumerate(tracks)
            ]
        )
        return [track.losses for track in restore_losses(document, base, [proposal]).tracks]

    assert restored((1, ended)) == [[proposal.loss]]
    # Correcting some of its frames does not make the track forget where it was lost.
    corrected = [shape(0).model_copy(update={"box": [2, 2, 9, 9]}), *ended[1:]]
    corrected[9] = corrected[9].model_copy(update={"box": [3, 3, 30, 30]})
    assert restored((1, corrected)) == [[proposal.loss]]
    # Another object of the same label that happens to end on that frame was never lost.
    other = [k.model_copy(update={"box": [30, 30, 40, 40]}) for k in ended]
    assert restored((1, other), (1, ended)) == [[], [proposal.loss]]
    assert restored((2, ended)) == [[]]
    # Once the track continues across the frame there is no loss left to record.
    across = [*keys, shape(10), shape(11)]
    assert restored((1, across)) == [[]]
    # A proposal that was never applied, or was undone, marks nothing.
    assert restored((1, other)) == [[]]


def cvat_shapes(keyframes):
    return [
        {
            "type": "polygon" if "points" in key else "rectangle",
            "frame": key["frame"],
            "points": key.get("points") or key["box"],
            "outside": key["outside"],
            "occluded": key["occluded"],
            "rotation": 0,
            "attributes": [],
        }
        for key in keyframes
    ]


def units(http, video):
    return http.get(f"/api/projects/{video['project_id']}/review-units").json()


def events(http, unit):
    path = f"/api/review-units/{unit['id']}/timeline?base_revision={unit['revision']}"
    return [(e["frame"], e["kind"]) for e in http.get(path).json()["events"]]


def accept(http, unit):
    response = http.post(
        f"/api/review-units/{unit['id']}/decision",
        json={"base_revision": unit["revision"], "verdict": "accepted"},
    )
    assert response.status_code == 201, response.text


def training_frames(http, video):
    service = http.app.state.services
    with service.store.transaction() as session:
        decisions = {d.annotation_id: d for d in session.list(ReviewDecision, video["project_id"])}
        case = next(c for c in cases(session, video["project_id"]) if c.id == video["id"])
        samples = unit_samples(session, service.artifacts, case, {0, 1}, Split.TRAIN, decisions)
    return sorted(sample.video_frame.index for sample in samples)


def test_a_correction_on_a_later_frame_continues_the_same_track(http, video, cvat):
    prefix = f"/api/videos/{video['id']}"
    tracker = ScriptedTracker(absent(*range(10, FRAMES)))
    opened = wait(http, http.post(prefix + "/editor", json={"base_revision": 0}).json())
    _, lost = track(http, video, opened["editor_id"], tracker, start=0, count=30, output="polygon")
    assert lost["loss"]["frame"] == 10

    # The browser writes the proposal into the CVAT draft as one new track.
    cvat[1]["tracks"] = [
        {
            "id": 41,
            "label_id": 11,
            "frame": 0,
            "attributes": [],
            "shapes": cvat_shapes(lost["keyframes"]),
        }
    ]
    http.post(prefix + "/cvat-submit", json={"editor_id": opened["editor_id"]}).raise_for_status()
    first = http.get(prefix + "/tracks").json()["document"]["tracks"]
    assert [t["losses"] for t in first] == [[lost["loss"]]]
    # Only the frames with the target are up for review, and the reviewer sees why they end.
    (unit,) = units(http, video)
    assert unit["scope"] == {"kind": "frames", "start": 0, "stop": 10}
    assert events(http, unit) == [(0, "appears"), (9, "lost")]
    accept(http, unit)
    decisions = http.get(f"/api/projects/{video['project_id']}/decisions").json()

    # A person shows the track again on frame 20, corrects it, and tracks on from there.
    reopened = wait(http, http.post(prefix + "/editor", json={"base_revision": 1}).json())
    assert cvat[2]["tracks"][0]["shapes"] == cvat_shapes(lost["keyframes"])
    tracker.areas, tracker.calls = {}, []
    _, more = track(
        http,
        video,
        reopened["editor_id"],
        tracker,
        start=20,
        count=8,
        output="polygon",
        revision=1,
    )
    # Nothing before the correction is tracked again.
    assert tracker.calls == [(20, 8)] and more["loss"] is None
    assert more["request"]["client_id"] == 3
    assert [key["frame"] for key in more["keyframes"]] == list(range(20, 28))
    ends = {**more["keyframes"][-1], "frame": 28, "outside": True}
    cvat[2]["tracks"][0]["shapes"] += cvat_shapes([*more["keyframes"], ends])
    http.post(prefix + "/cvat-submit", json={"editor_id": reopened["editor_id"]}).raise_for_status()

    (before,), (after,) = first, http.get(prefix + "/tracks").json()["document"]["tracks"]
    assert after["id"] == before["id"]
    # Every frame up to the loss is byte for byte what was produced and reviewed.
    assert json.dumps(after["keyframes"][:11]) == json.dumps(before["keyframes"])
    assert [key["frame"] for key in after["keyframes"][11:]] == list(range(20, 29))
    # The gap nobody tracked is still marked, and is not offered as reviewed absence.
    assert after["losses"] == before["losses"]
    assert TrackDocument.model_validate({"tracks": [after]}).untracked() == set(range(10, 20))
    same, added = units(http, video)
    assert same == unit and added["scope"] == {"kind": "frames", "start": 20, "stop": 28}
    assert http.get(f"/api/projects/{video['project_id']}/decisions").json() == decisions
    assert training_frames(http, video) == list(range(10))
    accept(http, added)
    assert training_frames(http, video) == [*range(10), *range(20, 28)]


def test_a_new_track_is_reviewed_and_trained_only_where_it_was_seen(http, video):
    http.post(
        f"/api/videos/{video['id']}/review",
        json={"base_revision": 0, "document": {"tracks": [lost_track()]}},
    ).raise_for_status()
    ranges = units(http, video)
    # Neither the hidden frames nor the frames after the loss are offered for acceptance.
    assert [(u["scope"]["start"], u["scope"]["stop"]) for u in ranges] == [(0, 5), (7, 10)]
    assert events(http, ranges[0]) == [(0, "appears"), (4, "last_visible")]
    assert events(http, ranges[1]) == [(7, "appears"), (9, "lost")]
    for unit in ranges:
        accept(http, unit)
    assert training_frames(http, video) == [0, 1, 2, 3, 4, 7, 8, 9]


@pytest.mark.parametrize("marked", [True, False])
def test_frames_after_a_loss_are_not_trained_as_background(http, video, marked):
    path = f"/api/videos/{video['id']}/review"
    key = PolygonKeyframe(frame=0, points=[5, 5, 20, 5, 20, 20, 5, 20])
    whole = [key.model_copy(update={"frame": frame}).model_dump() for frame in range(30)]
    whole.append(key.model_copy(update={"frame": 30, "outside": True}).model_dump())
    document = {"tracks": [{"id": "tool", "label_id": 1, "keyframes": whole}]}
    http.post(path, json={"base_revision": 0, "document": document}).raise_for_status()
    (unit,) = units(http, video)
    accept(http, unit)
    assert training_frames(http, video) == list(range(30))

    # Tracking again from frame 10 loses the target at frame 20.
    again = lost_track(points=[6, 6, 22, 6, 22, 22, 6, 22], loss=marked)
    moved = PolygonKeyframe.model_validate(again["keyframes"][0])
    kept = whole[:10]
    kept += [moved.model_copy(update={"frame": frame}).model_dump() for frame in range(10, 20)]
    kept.append(moved.model_copy(update={"frame": 20, "outside": True}).model_dump())
    losses = [{"frame": 20, "reason": "absent", "stop": 30, "time": 2.0}] if marked else []
    document = {"tracks": [{"id": "tool", "label_id": 1, "keyframes": kept, "losses": losses}]}
    http.post(path, json={"base_revision": 1, "document": document}).raise_for_status()
    (unit,) = units(http, video)
    # The reviewed range still spans the frames the track used to cover.
    assert unit["scope"] == {"kind": "frames", "start": 0, "stop": 30} and unit["revision"] == 2
    assert events(http, unit)[-1] == (19, "lost" if marked else "last_visible")
    assert training_frames(http, video) == []
    accept(http, unit)
    # A person who ends a track says the object is gone; a tracker that lost it does not.
    assert training_frames(http, video) == list(range(20 if marked else 30))


def test_the_timeline_marks_only_the_end_a_tracker_gave_up_on():
    document = TrackDocument.model_validate({"tracks": [lost_track()]})
    assert [(e.frame, e.kind) for e in timeline(document, FrameScope(start=0, stop=30)).events] == [
        (0, "appears"),
        (4, "last_visible"),
        (7, "appears"),
        (9, "lost"),
    ]


def test_the_review_dialog_names_every_timeline_event():
    import monailabel.server

    page = Path(monailabel.server.__file__).parent / "static" / "review-inspection.js"
    block = re.search(r"const events = \{(.*?)\};", page.read_text(), re.S)
    assert block is not None
    # An event without a label would be listed as "undefined" beside its frame.
    assert set(re.findall(r"^\s*(\w+):", block[1], re.M)) == set(get_args(EventKind))


@pytest.fixture
def located(http, client, video, editor):
    """A model that locates the tool, and a tracker that follows it."""
    from monailabel.core.video import ToolDetection

    model = client.post(
        f"/api/projects/{video['project_id']}/models",
        {
            "name": "GPT-5.6 Sol",
            "provider": "openai-chat-polygons",
            "config": {"url": "https://unused.test", "model": "sol-fixture"},
        },
    )

    class Detector:
        def locate(self, image, label, prompt, chosen):
            return ToolDetection(status="found", box=[1.5, 2, 20, 30])

    service = http.app.state.services
    service.video_tracking.detector = Detector()
    service.video_tracking.provider = ScriptedTracker()
    return model


def latest_request(http, video):
    proposals = http.app.state.services.store.list(VideoTrackingProposal, video["project_id"])
    return proposals[-1].request


def test_a_located_tool_can_continue_an_ended_track(http, video, editor, located):
    request = {
        "editor_id": editor.id,
        "base_revision": 0,
        "model_id": located["id"],
        "label_id": 1,
        "frame": 20,
        "frame_count": 4,
        "draft_signature": "b" * 64,
    }
    path = f"/api/videos/{video['id']}/find-and-track"
    wait(http, http.post(path, json={**request, "client_id": 7}).json())
    continued = latest_request(http, video)
    assert continued.client_id == 7 and continued.seed.frame == 20
    wait(http, http.post(path, json=request).json())
    assert latest_request(http, video).client_id is None
    assert http.post(path, json={**request, "client_id": -1}).status_code == 422


@pytest.mark.parametrize(
    "selected,continued,expected",
    [
        # The person chose Continue here and the revealed track is the selected one.
        ({"client_id": 7, "label_id": 1}, 7, 7),
        # Another object is selected now, so the located tool is a new track.
        ({"client_id": 9, "label_id": 1}, 7, None),
        ({"client_id": 7, "label_id": 2}, 7, None),
        ({"client_id": 7, "label_id": 1}, None, None),
    ],
)
def test_the_assistant_continues_the_track_the_person_chose(
    http, video, editor, located, selected, continued, expected
):
    from monailabel.core.chat import ChatMessage, ToolCall

    http.app.state.services.assistants.provider.queue.append(
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="find",
                    name="find_and_track_video_tool",
                    # A shape named in the request never changes the shape of the track.
                    arguments={"frame_count": 4, "label_name": "Grasper", "output": "polygon"}
                    if expected
                    else {"frame_count": 4, "label_name": "Grasper"},
                )
            ],
        )
    )
    response = http.post(
        f"/api/projects/{video['project_id']}/assistant",
        json={
            "message": "Find the grasper again and continue tracking for 4 frames",
            "context": {
                "base_revision": 0,
                "model_id": located["id"],
                "label_ids": [selected["label_id"]],
                "video": {
                    "video_id": video["id"],
                    "editor_id": editor.id,
                    "frame": 20,
                    "box": [1, 2, 10, 20],
                    "draft_signature": "c" * 64,
                    "continue_client_id": continued,
                    **selected,
                },
            },
        },
    )
    assert response.status_code == 200, response.text
    wait(http, {"id": response.json()["job_id"]})
    request = latest_request(http, video)
    assert request.client_id == expected and request.output == "box"
    assert request.seed.frame == 20


class Network:
    """SAM 2's video predictor reduced to a script: a mask and an object score per frame."""

    image_size = 32

    def __init__(self, script, starts):
        self.script, self.starts = script, starts
        self.states, self.seen = [], []

    def mask(self, frame):
        visible = np.zeros((48, 64), dtype=bool)
        rows, columns = self.script(frame)[0]
        visible[10 : 10 + rows, frame : frame + columns] = True
        return visible

    def init_state(self, frames, height, width, **options):
        assert (height, width) == (48, 64) and frames.shape[1:] == (3, 32, 32)
        state = {
            "start": self.starts[-1],
            "count": len(frames),
            "options": options,
            "output_dict": {"non_cond_frame_outputs": {}},
        }
        self.states.append(state)
        return state

    def add_new_mask(self, state, frame_idx, obj_id, mask):
        state["prompt"] = np.array(mask)

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        state["prompt"] = [float(value) for value in box]

    def propagate_in_video(self, state, start_frame_idx=0):
        for index in range(state["count"]):
            frame = state["start"] + index
            self.seen.append(frame)
            logits = torch.where(torch.from_numpy(self.mask(frame)), 8.0, -8.0)[None, None]
            state["output_dict"]["non_cond_frame_outputs"][index] = {
                "object_score_logits": torch.tensor([[self.script(frame)[1]]])
            }
            yield index, [1], logits

    def reset_state(self, state):
        state["reset"] = True


@pytest.fixture
def sam(monkeypatch, clip):
    """The real tracker on the real clip, with only the network replaced."""
    from monailabel.sam import video as module

    starts = []
    decode = subprocess.Popen

    def popen(command, **options):
        select = next(part for part in command if part.startswith("select="))
        starts.append(int(select.split("\\,")[1]))
        return decode(command, **options)

    monkeypatch.setattr(module, "CHUNK_FRAMES", 20)
    monkeypatch.setattr(module.subprocess, "Popen", popen)

    def run(script, output="box", count=FRAMES):
        network = Network(script, starts)
        monkeypatch.setattr(module, "_network", lambda *_: network)
        seed = TrackKeyframe(frame=0, box=[0, 10, 12, 18])
        result = module.SamVideoTracker().track(
            clip, 64, 48, seed, count, lambda value: None, output
        )
        return result, network

    return run, starts


@pytest.mark.parametrize("output", ["box", "polygon"])
def test_sam_object_score_bridges_an_occlusion_and_ends_the_track(sam, output):
    run, starts = sam

    def script(frame):
        # SAM still paints a mask on some frames it scores as having no object.
        return (8, 12), (-3.0 if 17 <= frame <= 21 or frame >= 40 else 4.0)

    result, network = run(script, output)
    keys = result.keyframes
    assert [key.frame for key in keys] == list(range(40))
    assert {key.frame for key in keys if key.outside} == set(range(17, 22))
    assert result.loss == TrackingLoss(frame=40, reason="absent", stop=FRAMES)
    # Each chunk restarts on the last frame with the target and carries its exact mask,
    # so the absence across the first chunk boundary does not blind the next chunk.
    assert starts == [0, 16, 35]
    assert network.states[0]["prompt"] == [0.0, 10.0, 12.0, 18.0]
    for state, frame in zip(network.states[1:], (16, 35), strict=True):
        assert np.array_equal(state["prompt"], network.mask(frame))
    assert all(state["reset"] for state in network.states)
    # The runtime's CPU offload returned stale, empty masks now and then.
    assert all(
        state["options"] == {"offload_video_to_cpu": True, "offload_state_to_cpu": False}
        for state in network.states
    )
    if output == "polygon":
        assert sorted(result.masks) == list(range(40))
        for frame, content in result.masks.items():
            pixels = np.asarray(Image.open(io.BytesIO(content))) > 0
            assert np.array_equal(pixels, network.mask(frame) & (frame not in range(17, 22)))
        hidden = [key for key in keys if key.outside]
        assert all(key.points == keys[16].points for key in hidden)
    else:
        assert result.masks == {}
        assert keys[0].box == [0, 10, 12, 18] and keys[39].box == [39.0, 10.0, 51.0, 18.0]
        assert all(key.box == keys[16].box for key in keys[17:22])


def test_sam_stops_propagating_once_the_patience_window_has_passed(sam):
    run, starts = sam
    result, network = run(lambda frame: ((8, 12), -4.0 if 5 <= frame <= 30 else 4.0))
    assert [key.frame for key in result.keyframes] == list(range(5))
    assert not any(key.outside for key in result.keyframes)
    assert result.loss == TrackingLoss(frame=5, reason="absent", stop=FRAMES)
    # The object is visible again from frame 31, but nobody looks that far.
    assert max(network.seen) == 5 + TRACKING_PATIENCE - 1 and starts == [0]


def test_sam_mask_that_jumps_onto_another_region_is_a_loss(sam):
    run, _ = sam
    # A confident score while the mask grows to four times the settled object.
    result, _ = run(lambda frame: ((16, 24) if frame >= 6 else (8, 12), 5.0), count=12)
    assert [key.frame for key in result.keyframes] == list(range(6))
    assert result.loss == TrackingLoss(frame=6, reason="expanded", stop=12)
