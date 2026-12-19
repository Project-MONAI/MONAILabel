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

"""Slicer recovery for the shared, account-owned source-grid mask slot."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import Future
from typing import Any

import numpy as np
from numpy.typing import NDArray


def fingerprint(mask: NDArray[np.uint8] | None) -> bytes | None:
    if mask is None or not np.any(mask):
        return None
    return hashlib.sha256(np.ascontiguousarray(mask)).digest()


def modification_key(node: Any) -> tuple[tuple[int, int | None], ...]:
    # Label map edits can happen without a change to the MRML display node.
    segments = node.GetSegmentation()
    times = []
    for i in range(segments.GetNumberOfSegments()):
        segment = segments.GetNthSegment(i)
        voxels = segment.GetRepresentation("Binary labelmap")
        times.append((segment.GetMTime(), voxels.GetMTime() if voxels else None))
    return tuple(times)


class VolumeDraft:
    def __init__(self, dock: Any, mask: NDArray[np.uint8] | None) -> None:
        self.dock = dock
        self.mode = "review" if dock.review_mode else "annotation"
        self.base = "/api/assets/" + dock.asset["id"]
        self.slot = self.base + "/mask-draft?mode=" + self.mode
        self.baseline = fingerprint(mask)
        self.owner: str | None = None
        self.draft: dict[str, Any] | None = None
        self.pending = False
        self.modified = modification_key(dock.segmentation)
        self.due: float | None = None
        self.connected = False
        self.saving: Future[None] | None = None

    def connect(self, result: dict[str, Any]) -> None:
        self.owner = result["user_id"]
        self.draft = result["draft"]
        self.pending = bool(self.draft)
        self.show_status()
        if self.mode == "annotation" and self.draft and self.draft.get("prepared"):
            self.restore()

    def show_status(self) -> None:
        restore = (
            self.pending
            and self.draft is not None
            and self.draft["base_revision"] == self.dock.asset["revision"]
        )
        self.dock.restore_button.setVisible(restore)
        if self.pending:
            message = "Earlier draft available." if restore else "Older draft retained in My Work."
        else:
            message = "Your edits are saved" if self.draft else ""
            if self.draft and self.draft.get("prepared"):
                message = "Generated mask loaded. Inspect it before submitting."
        self.dock.draft_status.setText(message)

    def discard(self) -> None:
        if self.draft:
            version = self.draft["id"]
            self.dock.request(f"{self.base}/drafts/{version}/discard-draft?mode={self.mode}", {})

    def tick(self) -> None:
        if not self.connected:
            self.connected = True
            self.dock.run(lambda: self.dock.request(self.slot), self.connect)
            return
        if self.saving is not None:
            if not self.saving.done():
                # Let the worker acquire the GIL between Slicer timer callbacks.
                time.sleep(0.001)
                return
            saved, self.saving = self.saving, None
            saved.result()
            self.show_status()
        if self.pending or not self.owner or not self.dock.segmentation.GetScene():
            return
        key = modification_key(self.dock.segmentation)
        if key != self.modified:
            self.modified = key
            self.due = time.monotonic() + 1.5
            self.dock.draft_status.setText("Saving your edits…")
        if self.due is None or time.monotonic() < self.due:
            return
        self.due = None
        mask = self.dock.current_mask()
        revision = self.dock.asset["revision"]

        def save() -> None:
            if fingerprint(mask) == self.baseline:
                self.discard()
                self.draft = None
                return
            self.draft = self.dock.request(
                self.slot + f"&base_revision={revision}",
                mask.tobytes(),
                headers={
                    "X-Draft-Owner": self.owner,
                    "X-Draft-Version": self.draft["id"] if self.draft else "new",
                },
            )

        # Autosaving must leave the interaction toolbar available. The dock's
        # single worker orders this write and its new version before any submit.
        # Only tick() on the UI thread updates the widgets.
        self.saving = self.dock.executor.submit(save)

    def restore(self) -> None:
        if (
            not self.pending
            or not self.draft
            or self.draft["base_revision"] != self.dock.asset["revision"]
        ):
            return
        path = self.base + "/drafts/" + self.draft["id"] + "?mode=" + self.mode

        def apply(content: bytes) -> None:
            if fingerprint(self.dock.current_mask()) != self.baseline:
                raise RuntimeError("Undo local edits before restoring this draft.")
            mask = np.frombuffer(content, dtype=np.uint8).reshape(self.dock.asset["spatial_shape"])
            self.dock.editor.saveStateForUndo()
            self.dock.apply_mask(mask)
            self.dock.proposal_id = self.draft.get("proposal_id") if self.draft else None
            self.modified = modification_key(self.dock.segmentation)
            self.pending = False
            self.show_status()

        self.dock.run(lambda: self.dock.request(path, raw=True), apply)

    def submitted(self, payload: bytes) -> None:
        """Called in the submission worker after a successful server response."""
        self.baseline = fingerprint(np.frombuffer(payload, dtype=np.uint8))
        if self.pending:
            return
        try:
            self.discard()
        except Exception:
            # A completed submission is final even if cleanup loses a version race.
            self.pending = True
            return
        self.draft = None
