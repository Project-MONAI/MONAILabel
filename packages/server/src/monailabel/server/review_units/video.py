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

"""Detect affected time intervals, including changes to interpolated tracks."""

from bisect import bisect_right, insort
from collections import Counter
from typing import Literal

import numpy as np

from monailabel.core.models import Contract
from monailabel.core.review_units import FrameScope
from monailabel.core.video import MaskKeyframe, ObjectTrack, TrackDocument


def state(track: ObjectTrack | None, frames: list[int], frame: int) -> object:
    position = bisect_right(frames, frame) - 1
    if track is None or position < 0:
        return None
    key = track.keyframes[position]
    if key.outside:
        return None
    if isinstance(key, MaskKeyframe):
        # A mask is held as it is: the same pixels are the same state on every frame,
        # whichever keyframe holds them.
        return track.label_id, key.model_copy(update={"frame": frame}), None
    following = track.keyframes[position + 1] if position + 1 < len(track.keyframes) else None
    # Exact keyframes do not depend on the next interpolation endpoint, and a shape is
    # held, not interpolated, up to the keyframe that ends its track.
    if key.frame == frame or (following and following.outside):
        following = None
    return track.label_id, key, following


def changed_frames(before: TrackDocument, after: TrackDocument, count: int) -> set[int]:
    old = {track.id: track for track in before.tracks}
    new = {track.id: track for track in after.tracks}
    changed = np.zeros(count, dtype=bool)
    for identifier in old.keys() | new.keys():
        first, second = old.get(identifier), new.get(identifier)
        if first == second:
            continue
        tracks = [first, second]
        frames = [[key.frame for key in track.keyframes] if track else [] for track in tracks]

        boundaries = sorted({0, count, *frames[0], *frames[1]})
        for start, stop in zip(boundaries, boundaries[1:], strict=False):
            if state(first, frames[0], start) != state(second, frames[1], start):
                changed[start] = True
            if stop > start + 1 and state(first, frames[0], start + 1) != state(
                second, frames[1], start + 1
            ):
                changed[start + 1 : stop] = True
    return set(np.flatnonzero(changed).tolist())


EventKind = Literal["appears", "occluded", "clear", "last_visible", "lost"]


class TrackEvent(Contract):
    frame: int
    label_id: int
    track: int
    kind: EventKind


class TrackTimeline(Contract):
    tracks: dict[int, int]
    events: list[TrackEvent]
    omitted: int


def timeline(document: TrackDocument, scope: FrameScope) -> TrackTimeline:
    """Index visibility transitions on the frozen revision, never expanding interpolated frames."""
    counts: Counter[int] = Counter()
    events: list[TrackEvent] = []
    omitted = 0

    def record(frame: int, label: int, track: int, kind: EventKind) -> None:
        nonlocal omitted
        event = TrackEvent(frame=frame, label_id=label, track=track, kind=kind)
        insort(events, event, key=lambda e: (e.frame, e.track))
        if len(events) > 100:
            events.pop()
            omitted += 1

    for number, track in enumerate(document.tracks, 1):
        seen = False
        keys = track.keyframes
        lost = {loss.frame for loss in track.losses}
        for index, key in enumerate(keys):
            if key.frame >= scope.stop:
                break
            following = keys[index + 1] if index + 1 < len(keys) else None
            if key.outside or (following and following.frame <= scope.start):
                continue
            if not seen:
                counts[track.label_id] += 1
                seen = True
            prior = keys[index - 1] if index else None
            kind: EventKind | None
            if key.frame < scope.start:
                kind = "occluded" if key.occluded else None
            elif not prior or prior.outside:
                kind = "occluded" if key.occluded else "appears"
            elif key.occluded != prior.occluded:
                kind = "occluded" if key.occluded else "clear"
            else:
                kind = None
            if kind:
                record(max(scope.start, key.frame), track.label_id, number, kind)
            if following and following.outside and following.frame <= scope.stop:
                # A track a tracker gave up on is not known to be absent afterwards.
                ended: EventKind = "lost" if following.frame in lost else "last_visible"
                record(following.frame - 1, track.label_id, number, ended)
    return TrackTimeline(tracks=dict(counts), events=events, omitted=omitted)
