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
import json
import time
import urllib.parse
from collections.abc import Callable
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
        self.pending = False  # the slot holds a draft this viewer has not loaded
        self.foreign = False  # which another viewer saved during this session
        self.stale = False  # a newer revision was submitted elsewhere
        self.dirty = False  # edits that are not in the server draft
        self.replacing = False
        # Hashes of masks sent in saves whose outcome this viewer does not know.
        self.unconfirmed: set[bytes] = set()
        self.modified = modification_key(dock.segmentation)
        self.due: float | None = None
        self.reconnect = 0.0
        self.failures = 0
        self.epoch = self.started = 0
        self.conflict: Exception | None = None
        self.connected = False
        self.saving: Future[Any] | None = None
        self.finish: Callable[[Any], None] = self.saved

    def connect(self, result: dict[str, Any]) -> None:
        self.connected = True
        self.failures = 0
        self.owner = result["user_id"]
        self.draft = result["draft"]
        self.pending = bool(self.draft)
        self.show_status()
        if self.mode == "annotation" and self.draft and self.draft.get("prepared"):
            self.restore()

    def show_status(self) -> None:
        current = (
            self.draft is not None and self.draft["base_revision"] == self.dock.asset["revision"]
        )
        self.dock.restore_button.setVisible(self.pending and current)
        self.dock.replace_button.setVisible(self.pending)
        # While saving cannot run, say so plainly and keep saying it.
        if self.stale:
            message = (
                "A newer revision was submitted. Edits here are not being saved and cannot "
                "be submitted. Reload the sample to open the new revision."
            )
        elif self.pending:
            message = (
                "Another viewer saved a different draft."
                if self.foreign
                else "An earlier draft is available."
                if current
                else "An older draft is kept in My Work."
            )
            message += " New edits are not being saved. " + (
                "Restore it, or replace it with the current mask."
                if current
                else "Download it there if you need it, then replace it with the current mask."
            )
        elif self.draft and self.draft.get("prepared"):
            message = "Generated mask loaded. Inspect it before submitting."
        else:
            message = "Your edits are saved" if current and not self.dirty else ""
        self.dock.draft_status.setText(message)

    def unsaved(self) -> bool:
        """Whether this viewer holds edits that are not in the server draft."""
        node = self.dock.segmentation
        return self.dirty or bool(node.GetScene() and modification_key(node) != self.modified)

    def flush(self) -> bool:
        """Send edits that are not in the draft at the next tick, without waiting for a pause.

        False: saving is paused or the slot is not known yet, so they cannot be sent.
        """
        if not self.connected or self.pending or self.stale:
            return False
        if self.saving is None and self.dock.segmentation.GetScene():
            key = modification_key(self.dock.segmentation)
            if key != self.modified:
                self.modified, self.dirty = key, True
            if self.dirty:
                self.due = time.monotonic()
        return True

    def discard(self) -> None:
        if self.draft:
            version = self.draft["id"]
            self.dock.request(f"{self.base}/drafts/{version}/discard-draft?mode={self.mode}", {})
            self.draft = None

    def background(self, work: Callable[[], Any], finish: Callable[[Any], None]) -> None:
        # Autosaving must leave the interaction toolbar available. The dock's
        # single worker orders this request and its new version before any submit.
        # Only tick() on the UI thread updates the widgets.
        self.finish, self.started = finish, self.epoch
        self.saving = self.dock.executor.submit(work)

    def tick(self) -> None:
        now = time.monotonic()
        if self.saving is not None:
            if not self.saving.done():
                # Let the worker acquire the GIL between Slicer timer callbacks.
                time.sleep(0.001)
                return
            finished, self.saving = self.saving, None
            if self.started != self.epoch:
                # A submission finished meanwhile. Start again from its state.
                if self.pending and self.draft is None:
                    # Its queue also completed a Replace, so no earlier draft is left.
                    self.pending = self.foreign = False
                    self.show_status()
                self.due = now if self.connected else None
                return
            try:
                self.finish(finished.result())
            except Exception as error:
                if self.finish == self.replaced and getattr(error, "status", None) != 409:
                    # The earlier draft is still there. Only the user asks again.
                    self.dock.draft_status.setText(
                        f"Could not replace the earlier draft. {error} "
                        "New edits are still not being saved. Try again."
                    )
                else:
                    self.failed(error)
            return
        if not self.connected:
            if now >= self.reconnect:
                self.background(lambda: self.dock.request(self.slot), self.connect)
            return
        if not self.dock.segmentation.GetScene():
            return
        key = modification_key(self.dock.segmentation)
        if key != self.modified:
            self.modified = key
            self.dirty = True
            if self.pending or self.stale:
                self.show_status()
            else:
                self.due = now + 1.5
                self.dock.draft_status.setText("Saving your edits…")
        if self.replacing:
            self.replacing = False
            if self.pending:
                self.background(self.discard, self.replaced)
            return
        if self.pending or self.stale or self.due is None or now < self.due:
            return
        self.due = None
        mask = self.dock.current_mask()
        revision = self.dock.asset["revision"]
        # The draft keeps what was measured on the sample up to this mask and the model
        # result the mask began as. No proposal is stated as none, so that one a person
        # undid is not left with the draft. A review names no proposal when it is saved.
        proposal = None if self.mode == "review" else self.dock.proposal_id
        stated = urllib.parse.urlencode(
            {**self.dock.correction.kept(), "proposal_id": proposal or ""}
        )

        def save() -> None:
            # This viewer's own draft from before its submission is removed first.
            if self.draft and self.draft["base_revision"] != revision:
                self.discard()
            current = fingerprint(mask)
            if current == self.baseline:
                self.discard()
                return
            payload = mask.tobytes()
            # A lost reply may hide a save the server completed. Remember what was sent.
            self.unconfirmed.add(current or hashlib.sha256(payload).digest())
            self.draft = self.dock.request(
                self.slot + f"&base_revision={revision}&{stated}",
                payload,
                headers={
                    "X-Draft-Owner": self.owner,
                    "X-Draft-Version": self.draft["id"] if self.draft else "new",
                },
            )

        self.background(save, self.saved)

    def saved(self, _: Any) -> None:
        self.failures = 0
        self.unconfirmed.clear()
        self.dirty = False
        self.show_status()

    def failed(self, error: Exception) -> None:
        self.dirty = self.dirty or self.connected
        if getattr(error, "status", None) == 409 and self.connected:
            # The slot, the account or the revision changed elsewhere. Read them
            # again instead of sending the same stale version forever.
            self.conflict = error
            known = self.draft["id"] if self.draft else None
            revision = self.dock.asset["revision"]
            compare = bool(self.unconfirmed)

            def read() -> tuple[dict[str, Any], dict[str, Any], bytes | None]:
                slot, asset = self.dock.request(self.slot), self.dock.request(self.base)
                found, content = slot["draft"], None
                if (
                    compare
                    and found
                    and found["id"] != known
                    and found["base_revision"] == revision
                ):
                    # A save whose reply was lost leaves this viewer's own mask in the slot
                    # under an id it never received. Its content tells it from another viewer's.
                    path = f"{self.base}/drafts/{found['id']}?mode={self.mode}"
                    content = hashlib.sha256(self.dock.request(path, raw=True)).digest()
                return slot, asset, content

            self.background(read, self.reconcile)
            return
        self.backoff(error)

    def backoff(self, error: Exception) -> None:
        status = getattr(error, "status", None)
        # Nothing can be saved without the slot, so that request is always repeated.
        retry = (
            not self.connected or status is None or status >= 500 or status in {401, 408, 409, 429}
        )
        if retry:
            # The exponent is capped: a long outage must not overflow the delay.
            wait = time.monotonic() + min(30.0, 2.0 * 2 ** min(self.failures, 4))
            self.failures += 1
            if self.connected:
                self.due = wait
            else:
                self.reconnect = wait
        self.dock.draft_status.setText(
            f"Draft not synced. {error}" + (" Retrying…" if retry else "")
        )

    def reconcile(self, result: tuple[dict[str, Any], dict[str, Any], bytes | None]) -> None:
        slot, asset, content = result
        found = slot["draft"]["id"] if slot["draft"] else None
        known = self.draft["id"] if self.draft else None
        if slot["user_id"] != self.owner or (
            found == known and asset["revision"] <= self.dock.asset["revision"]
        ):
            self.backoff(self.conflict or RuntimeError("The draft changed elsewhere."))
            return
        if asset["revision"] > self.dock.asset["revision"]:
            self.stale = True
        else:
            self.draft = slot["draft"]
            # Only a draft whose content differs from what this viewer sent is someone else's.
            own = content is not None and content in self.unconfirmed
            self.pending = self.foreign = bool(self.draft) and not own
            if not self.pending:
                # This viewer's own draft, or a free slot after a discard: saving goes on.
                self.due = time.monotonic()
        self.unconfirmed.clear()
        self.show_status()

    def restore(self) -> None:
        if (
            not self.pending
            or not self.draft
            or self.draft["base_revision"] != self.dock.asset["revision"]
        ):
            return
        draft = self.draft
        path = self.base + "/drafts/" + draft["id"] + "?mode=" + self.mode

        def apply(content: bytes) -> None:
            if fingerprint(self.dock.current_mask()) != self.baseline:
                raise RuntimeError("Undo local edits before restoring this draft.")
            mask = np.frombuffer(content, dtype=np.uint8).reshape(self.dock.asset["spatial_shape"])
            self.dock.editor.saveStateForUndo()
            # Work of an earlier session comes back: putting it back is no edit made now.
            self.dock.apply_mask(mask, edit=False)
            # The time and the edits it took are in the draft, and the count goes on from
            # them. So is the proposal it began as, which a submission checks before naming.
            self.dock.correction.resume(draft)
            self.dock.proposal_id = draft.get("proposal_id")
            self.modified = modification_key(self.dock.segmentation)
            self.pending = self.foreign = self.dirty = False
            self.show_status()

        self.dock.run(lambda: self.dock.request(path, raw=True), apply)

    def replace(self) -> None:
        """The user chose to give up the earlier draft. Saving resumes with this mask."""
        self.replacing = self.pending

    def replaced(self, _: Any) -> None:
        self.pending = self.foreign = False
        self.dirty, self.due = True, time.monotonic()
        self.show_status()
        self.dock.draft_status.setText("Saving your edits…")

    def submitted(self, payload: bytes) -> None:
        """Called in the submission worker after a successful server response."""
        self.baseline = fingerprint(np.frombuffer(payload, dtype=np.uint8))
        self.dirty = self.stale = False
        self.unconfirmed = set()
        self.epoch += 1
        # Never discard a pending draft that this viewer did not restore.
        if self.pending:
            return
        try:
            self.discard()
        except Exception:
            # A completed submission is final. The next save retries this cleanup.
            self.due = time.monotonic() + 2


def named(path: str, headers: dict[str, str] | None) -> str | None:
    """The proposal a submission names, in its query or in its answer about coverage."""
    stated = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query).get("proposal_id")
    if stated:
        return stated[-1]
    edit = (headers or {}).get("X-Edit")
    return (json.loads(edit).get("proposal_id") or None) if edit else None


def unnamed(path: str, headers: dict[str, str] | None) -> tuple[str, dict[str, str] | None]:
    """The same submission as a mask that began as no proposal."""
    parts = urllib.parse.urlsplit(path)
    kept = [
        (name, value)
        for name, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if name != "proposal_id"
    ]
    path = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(kept)))
    if headers and "X-Edit" in headers:
        edit = json.loads(headers["X-Edit"])
        edit.pop("proposal_id", None)
        headers = {**headers, "X-Edit": json.dumps(edit)}
    return path, headers


def stands(proposal: Any, asset: dict[str, Any]) -> bool:
    """Whether the server takes a submission of this sample that names the proposal.

    A proposal that came back with a draft may have been decided, or belong to a revision
    that is gone. Naming it then would have the person's mask refused.
    """
    return (
        isinstance(proposal, dict)
        and proposal.get("asset_id") == asset["id"]
        and proposal.get("status") == "pending"
        and proposal.get("base_revision") == asset["revision"]
    )


def adopt(earlier: Any) -> None:
    """Continue an open sample's helper under this release after an in-place bridge update.

    It keeps what it knows: the submitted baseline, the slot's owner and version, and a
    draft that is still waiting. The bridge is not updated while a request is in flight.
    """
    state = vars(earlier)
    # The first release marked the slot as read before the reply arrived.
    state["connected"] = state.get("owner") is not None
    if "dirty" not in state:
        # It also kept no record of a failed save. Send the mask again to be sure.
        resend = state["connected"] and not state.get("pending")
        state["dirty"], state["due"] = resend, time.monotonic() if resend else None
    earlier.__class__ = VolumeDraft
    for name, value in vars(VolumeDraft(earlier.dock, None)).items():
        state.setdefault(name, value)
    earlier.finish = earlier.saved
