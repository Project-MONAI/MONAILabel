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

"""Source geometry, isolated prompt replay, cancellation and pinned-weight integrity."""

import hashlib
import json
import runpy
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from monailabel.core.errors import DomainError
from monailabel.core.models import ModelRecord, PromptPoint, SliceScope, SpatialPrompt
from monailabel.nninteractive import runtime, weights


def test_worker_replays_hints_in_source_axes(tmp_path, monkeypatch):
    calls = []
    image = np.arange(5 * 7 * 9, dtype=np.float32).reshape(5, 7, 9, 1) - 200
    np.save(tmp_path / "image.npy", image)
    request = {
        "weights": "verified-weights",
        "spatial": {
            "box": [[1, 2, 4], [3, 5, 4]],
            "points": [
                {"coordinates": [4, 6, 7], "positive": False},
                {"coordinates": [2, 3, 4], "positive": True},
            ],
        },
    }
    (tmp_path / "request.json").write_text(json.dumps(request))

    class Session:
        def __init__(self, **kwargs):
            assert str(kwargs["device"]) == "cuda:0"

        def initialize_from_trained_model_folder(self, path, use_fold):
            assert path == "verified-weights" and use_fold == 0

        def set_image(self, values):
            np.testing.assert_array_equal(values, image[..., 0][None])

        def set_target_buffer(self, result):
            self.result = result

        def add_bbox_interaction(self, bounds, include_interaction):
            calls.append((bounds, include_interaction))

        def add_point_interaction(self, coordinates, include_interaction):
            calls.append((coordinates, include_interaction))
            self.result[coordinates] = include_interaction

    monkeypatch.setitem(
        sys.modules,
        "nnInteractive.inference.inference_session",
        SimpleNamespace(nnInteractiveInferenceSession=Session),
    )
    worker = runpy.run_path(str(Path(runtime.__file__).with_name("worker.py")))
    worker["run"](tmp_path)
    assert calls == [([[1, 4], [2, 6], [4, 5]], True), ((2, 3, 4), True), ((4, 6, 7), False)]
    result = np.load(tmp_path / "mask.npy")
    assert result.shape == (5, 7, 9) and result[2, 3, 4] == 1 and result.sum() == 1
    assert (tmp_path / "progress").read_text() == "1.0"


def test_refinement_replays_each_mark_alone_with_its_own_prediction(tmp_path, monkeypatch):
    calls = []
    shape = (6, 8, 5)
    seed, hints = np.zeros((2, *shape), dtype=np.uint8)
    seed[0, 0, 0] = 1
    hints[1, 1:4, 2] = hints[4, 5:7, 2] = 1  # two include scribbles that do not touch
    hints[2:4, 5:7, 4] = 3  # an include lasso
    hints[5, 0:2, 1] = 2  # an exclude scribble
    hints[0, 6, 0] = hints[1, 7, 1] = 4  # one exclude lasso whose cells meet at a corner
    np.save(tmp_path / "input.npy", np.stack([seed, hints]))
    request = {"box": [[0, 0, 2], [5, 7, 2]], "points": [[2, 3, 2]], "negatives": [[4, 6, 2]]}
    (tmp_path / "pending.json").write_text(json.dumps(request))
    result = np.zeros(shape, dtype=np.uint8)

    def cells(values):
        return {tuple(map(int, cell)) for cell in np.argwhere(values)}

    class Session:
        # Only the starting mask is added without a prediction: the others take no such choice.
        def add_initial_seg_interaction(self, initial, run_prediction):
            calls.append(("seed", cells(initial), run_prediction))

        def add_bbox_interaction(self, bounds, include_interaction):
            calls.append(("box", bounds, include_interaction))

        def add_point_interaction(self, coordinates, include_interaction):
            calls.append(("point", coordinates, include_interaction))

        def add_scribble_interaction(self, pixels, include_interaction):
            calls.append(("scribble", cells(pixels), include_interaction))
            result[pixels] = include_interaction

        def add_lasso_interaction(self, pixels, include_interaction):
            calls.append(("lasso", cells(pixels), include_interaction))
            result[pixels] = include_interaction

    class Waiting(Exception):
        pass

    def wait(seconds):
        raise Waiting

    monkeypatch.setitem(
        sys.modules,
        "nnInteractive.inference.inference_session",
        SimpleNamespace(nnInteractiveInferenceSession=Session),
    )
    worker = runpy.run_path(str(Path(runtime.__file__).with_name("worker.py")))
    monkeypatch.setattr(worker["time"], "sleep", wait)
    with pytest.raises(Waiting):
        worker["refine"](tmp_path, Session(), result)
    assert calls == [
        ("seed", {(0, 0, 0)}, False),
        ("box", [[0, 6], [0, 8], [2, 3]], True),
        ("point", (2, 3, 2), True),
        ("scribble", {(1, 1, 2), (1, 2, 2), (1, 3, 2)}, True),
        ("scribble", {(4, 5, 2), (4, 6, 2)}, True),
        ("lasso", {(2, 5, 4), (2, 6, 4), (3, 5, 4), (3, 6, 4)}, True),
        ("point", (4, 6, 2), False),
        ("scribble", {(5, 0, 1), (5, 1, 1)}, False),
        ("lasso", {(0, 6, 0), (1, 7, 1)}, False),
    ]
    assert not (tmp_path / "pending.json").exists()
    np.testing.assert_array_equal(np.load(tmp_path / "mask.npy"), result)


@pytest.mark.parametrize("full", [True, False])
def test_result_uses_project_label_and_requested_scope(monkeypatch, tmp_path, full):
    image = np.arange(5 * 7 * 9, dtype=np.float32).reshape(5, 7, 9, 1) - 200
    spatial = SpatialPrompt(points=[PromptPoint(coordinates=[2, 3, 4])])
    monkeypatch.setattr(runtime, "weights", lambda progress: tmp_path)

    def run(root, progress):
        np.testing.assert_array_equal(np.load(root / "image.npy"), image)
        assert json.loads((root / "request.json").read_text())["spatial"] == spatial.model_dump()
        np.save(root / "mask.npy", np.ones(image.shape[:-1], np.uint8))

    monkeypatch.setattr(runtime, "run_worker", run)
    result = (
        runtime.NNInteractiveSegmenter()
        .predict_prompted(
            image,
            7,
            ModelRecord(
                project_id="p", name="nnInteractive", provider="nninteractive", label_ids=[0]
            ),
            spatial,
            SliceScope(axis=1, index=3),
            full,
            lambda _: None,
        )
        .mask
    )
    assert result.shape == image.shape[:-1] and result.dtype == np.uint8
    assert np.all(result[:, 3, :] == 7)
    assert np.all(result[:, :3, :] == (7 if full else 0))
    assert np.all(result[:, 4:, :] == (7 if full else 0))


def test_cancel_stops_entire_worker_process_group(tmp_path, monkeypatch):
    killed = []

    class Process:
        pid = 42

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **kw: Process())
    monkeypatch.setattr(runtime.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

    def cancel(_):
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError, match="cancelled"):
        runtime.run_worker(tmp_path, cancel)
    assert killed == [(42, signal.SIGTERM)]


def test_corrupt_cached_weights_are_rejected_before_loading(tmp_path, monkeypatch):
    content = b"verified checkpoint fixture"
    root = tmp_path / weights.REVISION
    root.mkdir()
    path = root / "checkpoint.pth"
    path.write_bytes(content)
    monkeypatch.setattr(weights, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(
        weights, "FILES", {path.name: (len(content), hashlib.sha256(content).hexdigest())}
    )
    assert weights.weights(lambda _: None) == root
    path.write_bytes(b"x" * len(content))
    with pytest.raises(DomainError, match="checksum"):
        weights.weights(lambda _: None)


def test_persistent_worker_scopes_reuse_and_box_changes(tmp_path, monkeypatch):
    from monailabel.core.inspection import Refinement
    from monailabel.nninteractive import refinement

    workers = []
    stopped = []

    class Process:
        def __init__(self, root):
            self.root = root

        def poll(self):
            task = self.root / "pending.json"
            if task.exists():
                self.last = json.loads(task.read_text())
                task.unlink()
                seed, _ = np.load(self.root / "input.npy")
                np.save(self.root / "mask.npy", 1 - seed)

    def start(root, *, persistent):
        assert persistent
        workers.append(Process(root))
        return workers[-1]

    monkeypatch.setattr(refinement, "weights", lambda progress: tmp_path)
    monkeypatch.setattr(refinement, "start_worker", start)
    monkeypatch.setattr(refinement, "stop_worker", stopped.append)
    monkeypatch.setattr(refinement.time, "sleep", lambda _: None)
    worker = refinement.InteractiveWorker()
    request = Refinement(
        model_id="local",
        base_revision=0,
        session_id="a" * 32,
        label_id=1,
        box=[[1, 2, 1], [3, 6, 3]],
        box_axis=1,
    )
    image = np.zeros((5, 8, 5, 1), dtype=np.float32)
    channels = np.zeros((2, 5, 8, 5), dtype=np.uint8)
    channels[0, 0, 0, 0] = 1

    def run(key="user", progress=lambda p: None):
        return worker.predict((key,), image, request, channels, progress)

    try:
        result = run()
        assert workers[0].last["box"] == [[1, 4, 1], [3, 4, 3]]
        assert result.sum() == 46 and result[0, 0, 0] == 1
        channels[0, 1, 3, 2] = 1
        assert run()[1, 3, 2] == 0 and len(workers) == 1
        run("other")
        assert len(workers) == 2 and stopped == workers[:1]
        assert not workers[0].root.exists()

        def cancel(p):
            if p > 0.1:
                raise InterruptedError

        with pytest.raises(InterruptedError):
            run("other", cancel)
        assert stopped == workers
        assert not workers[-1].root.exists()
    finally:
        worker.close()
