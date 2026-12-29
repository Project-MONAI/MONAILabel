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

"""How long a person worked on the open sample in Slicer, and how many edits they made.

The server keeps both numbers with a submitted revision. A second counts when the person
used the mouse or the keyboard in Slicer within the cut-off before it. An edit is one
change of the sample's voxels. Neither says what was done, or when.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

# How long after the latest input the person still counts as at work.
IDLE = 30.0
# The most the server accepts.
MOST_SECONDS, MOST_EDITS = 604_800, 1_000_000
# Qt's events for input from the person. A pointer that only moves is not one of them.
# A key that a shortcut takes arrives as ShortcutOverride and never as KeyPress.
INPUT = (
    "MouseButtonPress",
    "MouseButtonRelease",
    "MouseButtonDblClick",
    "Wheel",
    "KeyPress",
    "ShortcutOverride",
    "TabletPress",
    "TabletRelease",
    "TouchBegin",
    "TouchUpdate",
    "TouchEnd",
)


class Clock:
    """Seconds with input, and edits, since a sample was opened or last submitted."""

    def __init__(self, now: Callable[[], float] = time.monotonic, idle: float = IDLE) -> None:
        self.now, self.idle = now, idle
        self.reset()

    def reset(self) -> None:
        self.ended = 0.0  # seconds of the stretches of input that are over
        self.since: float | None = None  # where the stretch of the latest input began
        self.until = 0.0  # and where it ends unless more input follows
        self.edits = 0
        self.reported = (0.0, 0)  # what the submission on its way was told

    def input(self) -> None:
        at = self.now()
        if self.since is not None and at > self.until:
            self.ended += self.until - self.since
            self.since = None
        if self.since is None:
            self.since = at
        self.until = at + self.idle

    def edit(self) -> None:
        # A model's answer can arrive long after the request. It is an edit, not input.
        self.edits += 1

    def seconds(self) -> float:
        if self.since is None:
            return self.ended
        return self.ended + min(self.now(), self.until) - self.since

    def report(self) -> dict[str, int]:
        """The two numbers for a submission, remembered until its outcome is known."""
        self.reported = (self.seconds(), self.edits)
        return {
            "active_seconds": min(int(self.reported[0]), MOST_SECONDS),
            "edits": min(self.edits, MOST_EDITS),
        }

    def submitted(self) -> None:
        """The server saved the mask of the last report. Only what came after it is left."""
        seconds, edits = self.reported
        self.ended -= seconds
        self.edits -= edits
        self.reported = (0.0, 0)

    def kept(self) -> dict[str, int]:
        """The two numbers as a draft keeps them. Unlike a report, it is no submission."""
        return {
            "active_seconds": min(int(self.seconds()), MOST_SECONDS),
            "edits": min(self.edits, MOST_EDITS),
        }

    def resume(self, draft: Any) -> None:
        """Go on from the time and the edits that a restored draft was saved with."""
        seconds, edits = measured(draft)
        self.ended += seconds
        self.edits += edits


def measured(draft: Any) -> tuple[int, int]:
    """The seconds and the edits a draft was saved with.

    A draft from before they were kept has none. Neither has one whose numbers no viewer
    can have measured: both are then taken as zero, never as a guess.
    """
    held = draft if isinstance(draft, dict) else {}
    seconds, edits = held.get("active_seconds", 0), held.get("edits", 0)
    whole = type(seconds) is int and type(edits) is int
    if not whole or not 0 <= seconds <= MOST_SECONDS or not 0 <= edits <= MOST_EDITS:
        return 0, 0
    return seconds, edits


def voxels(node: Any) -> frozenset[int] | None:
    """What tells one state of a segmentation's voxels from the next, without reading them."""
    if node is None or not node.GetScene():
        return None
    segments = node.GetSegmentation()
    times = set()
    for index in range(segments.GetNumberOfSegments()):
        held = segments.GetNthSegment(index).GetRepresentation("Binary labelmap")
        # A label without voxels has an empty grid of its own, or shares the grid of others.
        if held is not None and held.GetExtent()[0] <= held.GetExtent()[1]:
            times.add(int(held.GetMTime()))
    return frozenset(times)


def watch(dock: Any, qt: Any, slicer: Any) -> None:
    """Count for the panel's open sample. An in-place update goes on from what was counted."""
    earlier, dock.correction = getattr(dock, "correction", None), Clock()
    # What was counted goes on. How it is counted is this release's.
    for name in ("ended", "since", "until", "edits", "reported"):
        if hasattr(earlier, name):
            setattr(dock.correction, name, getattr(earlier, name))
    if not hasattr(dock, "correction_voxels"):
        settle(dock)
    kinds = frozenset(int(getattr(qt.QEvent, name)) for name in INPUT)
    moved = int(qt.QEvent.MouseMove)

    class Listener(qt.QObject):  # type: ignore[misc]
        def eventFilter(self, watched: Any, event: Any) -> bool:
            kind = int(event.type())
            # Qt and Slicer send such events themselves as well, as when a list changes.
            # The person's come from the display. A drag is input while a button is held.
            if (
                (kind in kinds or kind == moved)
                and event.spontaneous()
                and (kind != moved or int(event.buttons()))
            ):
                dock.correction.input()
            return False

    replaced = getattr(dock, "correction_listener", None)
    if replaced is not None:
        slicer.app.removeEventFilter(replaced)
        replaced.deleteLater()
    # Input reaches a view, the Segment Editor, a dialog or this panel: any window of
    # Slicer. The main window owns the listener, so that it is gone before Python is.
    dock.correction_listener = Listener(slicer.util.mainWindow())
    slicer.app.installEventFilter(dock.correction_listener)


def settle(dock: Any) -> None:
    """Edits are counted from the voxels as they are now."""
    dock.correction_voxels = voxels(getattr(dock, "segmentation", None))


def opened(dock: Any) -> None:
    """Another sample, or this one again from the server: both numbers start at zero."""
    dock.correction.reset()
    settle(dock)


def tick(dock: Any) -> None:
    """Count what changed the voxels since the last tick as one edit.

    Slicer applies a stroke when the button is released and a tool's result at once, so
    one action of the person is one change, whichever labels it touches.
    """
    now = voxels(dock.segmentation)
    if now != dock.correction_voxels:
        # A sample that came or went is not an edit of it.
        if now is not None and dock.correction_voxels is not None:
            dock.correction.edit()
        dock.correction_voxels = now
