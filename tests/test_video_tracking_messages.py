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

"""A tracking run says each thing once, and names a download only when it starts with one."""

import time

import numpy as np
import pytest
import test_videos

from monailabel.core.ports import Prediction, VideoTrackingResult
from monailabel.core.video import TrackKeyframe
from monailabel.providers.sam import MODELS

isolated_cvat = test_videos.isolated_cvat
clip = test_videos.clip
video = test_videos.video
managed_editor = test_videos.managed_editor
find_tracking = test_videos.find_tracking

TRACKING = "Tracking the selected tool with SAM 2.1."
DOWNLOADS = TRACKING + " This run downloads the model weights first."
STARTING = (
    "The starting segmentation has holes or disconnected regions; "
    "its polygon shows the largest outer outline. Original masks are retained."
)


def frames(count):
    """What the SAM tracker says about polygons that leave part of a mask out."""
    return (
        ("1 frame contains" if count == 1 else f"{count} frames contain")
        + " holes or disconnected regions. Polygons show the largest outer outline; "
        "download the original masks for all pixels."
    )


def finished(http, started):
    assert started.status_code == 202, started.text
    for _ in range(300):
        job = http.get(f"/api/jobs/{started.json()['id']}").json()
        if job["status"] not in {"running", "queued"}:
            assert job["status"] == "succeeded", job
            return job
        time.sleep(0.02)
    pytest.fail("The tracking job did not finish.")


def warnings(http, video, job):
    proposal = http.get(
        f"/api/videos/{video['id']}/tracking-proposals/{job['result']['video_proposal_id']}"
    ).json()
    assert proposal["masks_key"]
    return proposal["warnings"]


@pytest.fixture
def segmented(http, video, find_tracking):
    """A request to segment a tool whose mask has a small hole, as a polygon, and track it."""
    request, _ = find_tracking
    service = http.app.state.services
    model = http.post(
        f"/api/projects/{video['project_id']}/models",
        json={
            "name": "Chosen annotation model",
            "provider": "http-mask",
            "label_ids": [0, 1],
            "config": {"url": "https://unused.test"},
        },
    )
    assert model.status_code == 201, model.text
    mask = np.zeros((48, 64), np.uint8)
    mask[4:30, 8:40] = 1
    # Four of 832 pixels: too little for the result to be kept as a pixel mask.
    mask[10:12, 15:17] = 0

    class Segmenter:
        def predict(self, image, labels, prompt, chosen):
            return Prediction(mask)

    service.models.providers["http-mask"] = Segmenter()
    return {**request, "model_id": model.json()["id"], "output": "polygon"}


class Network:
    """SAM 2's video predictor reduced to the same plain rectangle on every frame."""

    image_size = 32

    def init_state(self, frames, height, width, **options):
        return {
            "count": len(frames),
            "shape": (height, width),
            "output_dict": {"non_cond_frame_outputs": {}},
        }

    def add_new_mask(self, state, frame_idx, obj_id, mask):
        pass

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        pass

    def propagate_in_video(self, state, start_frame_idx=0):
        import torch

        target = torch.zeros(state["shape"], dtype=torch.bool)
        target[4:30, 8:40] = True
        for index in range(state["count"]):
            state["output_dict"]["non_cond_frame_outputs"][index] = {
                "object_score_logits": torch.tensor([[4.0]])
            }
            yield index, [1], torch.where(target, 8.0, -8.0)[None, None]

    def reset_state(self, state):
        pass


@pytest.fixture
def builtin(http, monkeypatch, tmp_path):
    """The tracker the server uses when nothing replaces it, with only its network replaced."""
    module = pytest.importorskip("monailabel.sam.video")
    from monailabel.sam import weights

    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(module, "_network", lambda *_: Network())
    monkeypatch.setattr(
        weights.httpx, "stream", lambda *_, **__: pytest.fail("No download may start.")
    )
    http.app.state.services.video_tracking.provider = None
    return weights


def test_a_starting_mask_with_a_hole_is_explained_once_for_a_tracked_range(
    http, video, segmented, builtin
):
    job = finished(http, http.post(f"/api/videos/{video['id']}/find-and-track", json=segmented))
    # The tracker counts the starting frame, whose mask it was given, and no other frame
    # here has a hole: the note about the starting segmentation would repeat it.
    assert warnings(http, video, job) == [frames(1)]
    # The page joins the notes into one message.
    assert " ".join(warnings(http, video, job)).count("largest outer outline") == 1


def test_a_single_frame_and_a_silent_tracker_keep_the_note_about_the_starting_mask(
    http, video, segmented
):
    path = f"/api/videos/{video['id']}/find-and-track"
    # One frame is annotated by the chosen model alone: no tracker runs.
    job = finished(http, http.post(path, json={**segmented, "frame_count": 1}))
    assert warnings(http, video, job) == [STARTING]

    class Silent:
        def track(
            self, source, width, height, seed, frame_count, progress, output="box", seed_mask=None
        ):
            keys = [seed.model_copy(update={"frame": seed.frame + i}) for i in range(frame_count)]
            return VideoTrackingResult(keys, {seed.frame: seed_mask}, self.notes)

    tracker = Silent()
    http.app.state.services.video_tracking.provider = tracker
    tracker.notes = []
    assert warnings(http, video, finished(http, http.post(path, json=segmented))) == [STARTING]
    # A tracker with a note of its own has counted the starting frame in it.
    tracker.notes = [frames(3)]
    assert warnings(http, video, finished(http, http.post(path, json=segmented))) == [frames(3)]


def test_sam_weights_are_looked_for_on_disk_and_nowhere_else(tmp_path, monkeypatch):
    weights = pytest.importorskip("monailabel.sam.weights")
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(
        weights.httpx, "stream", lambda *_, **__: pytest.fail("No download may start.")
    )
    assert not weights.cached("sam2")
    # Asking leaves nothing behind either.
    assert not (tmp_path / "models").exists()
    spec = MODELS["sam2"]
    path = weights.location("sam2")
    assert path == tmp_path / "models" / "sam2" / spec.revision / spec.filename
    # A download in progress writes beside the checkpoint, which appears only when verified.
    path.parent.mkdir(parents=True)
    (path.parent / "weights.part").write_bytes(b"partial")
    assert not weights.cached("sam2")
    path.write_bytes(b"checkpoint")
    assert weights.cached("sam2")
    # It is the file the runtime loads, without a download.
    monkeypatch.setattr(weights, "verify", lambda *_: None)
    assert weights.weights.__wrapped__("sam2") == path


def test_the_status_names_a_download_only_on_the_run_that_starts_with_one(
    http, video, segmented, builtin
):
    path = f"/api/videos/{video['id']}/find-and-track"
    assert not builtin.cached("sam2")
    job = finished(http, http.post(path, json=segmented))
    assert job["progress_message"] == DOWNLOADS
    # The weights are there from now on, as after the first run.
    checkpoint = builtin.location("sam2")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    job = finished(http, http.post(path, json=segmented))
    assert job["progress_message"] == TRACKING


def test_a_replaced_tracker_is_not_said_to_download_sam_weights(
    http, video, managed_editor, monkeypatch, tmp_path
):
    # Nothing is cached here, and the tracker in use is not the one that would fetch it.
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))

    class Tracker:
        def track(
            self, source, width, height, seed, frame_count, progress, output="box", seed_mask=None
        ):
            keys = [TrackKeyframe(frame=i, box=[i + 1, 2, i + 10, 20]) for i in range(frame_count)]
            return VideoTrackingResult(keys, {}, [])

    http.app.state.services.video_tracking.provider = Tracker()
    request = {
        "editor_id": managed_editor[0].id,
        "base_revision": 0,
        "client_id": 3,
        "label_id": 1,
        "seed": {"frame": 0, "box": [1, 2, 10, 20]},
        "frame_count": 3,
        "draft_signature": "a" * 64,
    }
    job = finished(http, http.post(f"/api/videos/{video['id']}/track", json=request))
    assert job["progress_message"] == TRACKING
    assert not (tmp_path / "models").exists()
