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

"""One bounded interactive worker, scoped to a single image and editor session."""

import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from monailabel.core.cancellation import turn
from monailabel.core.errors import DomainError
from monailabel.core.inspection import Refinement
from monailabel.core.ports import Image, Mask, Progress
from monailabel.nninteractive.runtime import start_worker, stop_worker
from monailabel.nninteractive.weights import weights

WAIT = "Waiting for another nnInteractive refinement to finish. They run one at a time."


class InteractiveWorker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.directory: tempfile.TemporaryDirectory[str] | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.key: tuple[str, ...] | None = None
        self.timer: threading.Timer | None = None

    def _reset(self) -> None:
        if self.timer:
            self.timer.cancel()
        if self.process:
            stop_worker(self.process)
        if self.directory:
            self.directory.cleanup()
        self.key = self.process = self.directory = self.timer = None

    def close(self) -> None:
        with self.lock:
            self._reset()

    def _expire(self) -> None:
        with self.lock:
            if self.timer is threading.current_thread():
                self._reset()

    def predict(
        self,
        key: tuple[str, ...],
        image: Image,
        request: Refinement,
        channels: Mask,
        progress: Progress,
    ) -> Mask:
        with turn(self.lock, WAIT):
            progress(0.05)
            try:
                if key != self.key or not self.process or self.process.poll() is not None:
                    self._reset()
                    base = weights(progress)
                    self.directory = tempfile.TemporaryDirectory(prefix="monailabel-refine-")
                    root = Path(self.directory.name)
                    np.save(root / "image.npy", image, allow_pickle=False)
                    (root / "request.json").write_text(json.dumps({"weights": str(base)}))
                    self.process = start_worker(root, persistent=True)
                    self.key = key
                assert self.directory
                root = Path(self.directory.name)
                np.save(root / "input.npy", channels, allow_pickle=False)
                task = root / "task.json"
                # The pinned weights support planar boxes only. Prompt on the
                # central plane and confine the delta to the requested cuboid.
                region = None
                prompt = request
                if request.box and (
                    request.box_axis is not None
                    or all(a < b for a, b in zip(*request.box, strict=True))
                ):
                    lo, hi = map(list, request.box)
                    region = tuple(slice(a, b + 1) for a, b in zip(lo, hi, strict=True))
                    axis = 2 if request.box_axis is None else request.box_axis
                    lo[axis] = hi[axis] = (lo[axis] + hi[axis]) // 2
                    prompt = request.model_copy(update={"box": [lo, hi]})
                task.write_text(prompt.model_dump_json(include={"points", "negatives", "box"}))
                task.replace(root / "pending.json")
                target = root / "mask.npy"
                start = time.monotonic()
                while not target.is_file():
                    progress(min(0.9, 0.25 + (time.monotonic() - start) / 60))
                    if self.process.poll() is not None or time.monotonic() - start > 600:
                        raise DomainError(
                            "nnInteractive refinement failed. Check the local GPU runtime."
                        )
                    time.sleep(0.2)
                mask = np.load(target, allow_pickle=False)
                target.unlink()
                (root / "input.npy").unlink()
                if mask.shape != image.shape[:-1] or mask.dtype != np.uint8 or mask.max() > 1:
                    raise DomainError("nnInteractive returned invalid source geometry or labels.")
                if self.timer:
                    self.timer.cancel()
                self.timer = threading.Timer(120, self._expire)
                self.timer.daemon = True
                self.timer.start()
                if region:
                    clipped = channels[0].copy()
                    clipped[region] = mask[region]
                    return np.asarray(clipped, dtype=np.uint8)
                return np.asarray(mask, dtype=np.uint8)
            except BaseException:
                self._reset()
                raise
