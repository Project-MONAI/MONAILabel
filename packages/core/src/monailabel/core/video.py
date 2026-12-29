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

"""Video and temporal annotation contracts, independent of a viewer or tracker."""

from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import AfterValidator, Field, model_validator

from monailabel.core.models import (
    PRINTABLE,
    Contract,
    DecisionRequest,
    PixelMask,
    Record,
    SpatialPrompt,
    Split,
    new_id,
)

Coordinate = Annotated[float, Field(ge=0, allow_inf_nan=False)]
STROKES = "Scribbles and lassos are not available for video."


def frame_hints(prompt: SpatialPrompt) -> SpatialPrompt:
    if prompt.scribbles or prompt.lassos:
        raise ValueError(STROKES)
    return prompt


# A frame takes points and a box. No tracker reads a stroke, so one is refused, never dropped.
FramePrompt = Annotated[SpatialPrompt, AfterValidator(frame_hints)]


class VideoMetadata(Contract):
    width: int = Field(gt=0, le=8192)
    height: int = Field(gt=0, le=8192)
    # Presentation-order timestamps from the decoder, not index / nominal FPS.
    timestamps: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] = Field(
        min_length=1, max_length=200_000
    )
    duration: float = Field(gt=0, allow_inf_nan=False)
    # Original presentation timestamp of the first frame, before zero normalization.
    start_time: float = Field(default=0, allow_inf_nan=False)
    codec: str
    rotation: Literal[0] = 0

    @model_validator(mode="after")
    def ordered_frames(self) -> Self:
        if self.timestamps[0] != 0 or any(
            a >= b for a, b in zip(self.timestamps, self.timestamps[1:], strict=False)
        ):
            raise ValueError("Frame timestamps must start at zero and strictly increase.")
        if self.duration <= self.timestamps[-1]:
            raise ValueError("Video duration must include the last frame.")
        return self


class VideoAsset(Record):
    project_id: str
    name: str
    group_id: str
    split: Split
    kind: Literal["video"] = "video"
    source_key: str
    metadata_key: str
    width: int
    height: int
    frames: int
    duration: float
    revision: int = 0
    annotation_id: str | None = None
    source_labels: list[str] = Field(default_factory=list)


class TrackKeyframe(Contract):
    frame: int = Field(ge=0)
    # Continuous image edge coordinates: left, top, right, bottom.
    box: list[Coordinate] = Field(min_length=4, max_length=4)
    outside: bool = False
    occluded: bool = False

    @model_validator(mode="after")
    def rectangle(self) -> Self:
        if self.box[0] >= self.box[2] or self.box[1] >= self.box[3]:
            raise ValueError("Track rectangles must have positive width and height.")
        return self


class PolygonKeyframe(Contract):
    frame: int = Field(ge=0)
    points: list[Coordinate] = Field(min_length=6, max_length=4096)
    outside: bool = False
    occluded: bool = False

    @property
    def box(self) -> list[float]:
        return [
            min(self.points[::2]),
            min(self.points[1::2]),
            max(self.points[::2]),
            max(self.points[1::2]),
        ]

    @model_validator(mode="after")
    def polygon(self) -> Self:
        if len(self.points) % 2:
            raise ValueError("Polygon coordinates must be x/y pairs.")
        vertices = list(zip(self.points[::2], self.points[1::2], strict=True))
        area = sum(
            a[0] * b[1] - b[0] * a[1]
            for a, b in zip(vertices, vertices[1:] + vertices[:1], strict=True)
        )
        if abs(area) < 1e-6:
            raise ValueError("Polygon must enclose a nonzero area.")
        return self


class MaskKeyframe(PixelMask):
    """A pixel mask, which may have holes and several parts.

    Like a rectangle it is held until the next keyframe of its track. It is never
    interpolated: CVAT keeps one mask shape on every frame that shows it.
    """

    frame: int = Field(ge=0)
    outside: bool = False
    occluded: bool = False

    @property
    def box(self) -> list[float]:
        return [
            float(self.left),
            float(self.top),
            float(self.left + self.width),
            float(self.top + self.height),
        ]


VideoKeyframe = TrackKeyframe | PolygonKeyframe | MaskKeyframe

# Masks are stored frame by frame, so one track document is bounded in what it may hold.
# SAM 2.1 masks of one instrument on 280 frames of the 720 × 576 sample clip took 280 runs
# a frame, fewer numbers than their polygons. A document at the run limit, those masks
# for eight labels on each of the clip's frames, is 15 MB of JSON; managed CVAT showed it
# five seconds after it was opened and its submission took five seconds.
MAX_MASK_FRAMES = 20_000
MAX_MASK_RUNS = 4_000_000
# A model result is kept as a pixel mask when the largest outer outline of one of its
# frames gets more than this share of the mask's pixels wrong, by filling holes or
# dropping parts. On those 280 frames of one solid instrument the outline was exact on
# 278 and wrong on at most 0.03% of the pixels, from specks at the edge: such a result
# stays a polygon, which is lighter to edit.
MASK_NEEDED = 0.01


def mask_array(mask: PixelMask) -> NDArray[np.bool_]:
    """The mask's rectangle as pixels."""
    return np.repeat(np.arange(len(mask.rle)) % 2 == 1, mask.rle).reshape(mask.height, mask.width)


def mask_pixels(mask: PixelMask, width: int, height: int) -> NDArray[np.bool_]:
    """The mask on a whole frame of this size; what lies outside the frame is dropped."""
    frame = np.zeros((height, width), dtype=bool)
    part = mask_array(mask)[: max(0, height - mask.top), : max(0, width - mask.left)]
    frame[mask.top : mask.top + part.shape[0], mask.left : mask.left + part.shape[1]] = part
    return frame


def mask_keyframe(
    pixels: NDArray[np.bool_],
    frame: int,
    *,
    left: int = 0,
    top: int = 0,
    outside: bool = False,
    occluded: bool = False,
) -> MaskKeyframe:
    """The keyframe of these pixels, cropped to them; `left` and `top` place the array.

    Every reader and writer uses this one encoding, so equal masks are equal keyframes.
    """
    rows, columns = np.flatnonzero(pixels.any(axis=1)), np.flatnonzero(pixels.any(axis=0))
    if not rows.size:
        raise ValueError("A mask needs at least one pixel.")
    crop = pixels[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    flat = crop.ravel()
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], edges, [flat.size]))).tolist()
    return MaskKeyframe(
        frame=frame,
        left=left + int(columns[0]),
        top=top + int(rows[0]),
        width=crop.shape[1],
        height=crop.shape[0],
        rle=[0, *runs] if flat[0] else runs,
        outside=outside,
        occluded=occluded,
    )


# The thresholds below were set from SAM 2.1 (Hiera tiny) runs on synthetic 320 × 240 clips
# of one moving object with known visibility.

# Consecutive frames a tracker may miss its target before the track ends. The tracker found
# the object again after it had been covered for 2 to 48 frames, so the limit is a choice,
# not a model bound: 15 frames is 0.5 s at 30 fps and 0.6 s at 25 fps, long enough for a hand
# or another instrument to cross in front, short enough that a similar object appearing
# later is not adopted and that the person learns of the loss promptly.
TRACKING_PATIENCE = 15
# A mask this many times larger than the largest the track has had cannot be the same
# object one frame later. Confident tracking changed the mask area by under 6% per frame.
# When a cover hid the object the tracker sometimes still scored it as present and its mask
# jumped onto the cover, at 2.3 to 14 times the object's area.
MAX_AREA_GROWTH = 2.0
# The growth limit only applies once the size has settled: an object marked while it was
# still emerging from behind an occluder grew 2.3, 1.6, 1.4, 1.3 and then 1.2 times per
# frame, and was tracked correctly throughout.
SETTLED_GROWTH = 1.25
# A mask under this fraction of the track's largest is a remnant, not the object. Correctly
# tracked masks shrank to 8.6% while sliding behind an occluder and to 1.6% just before the
# object vanished, so only smaller ones are discarded.
MIN_AREA_FRACTION = 0.01

LossReason = Literal["absent", "collapsed", "expanded"]


class TrackingLoss(Contract):
    """Where a tracker stopped following its target. The track ends on the frame before."""

    # First frame without the target.
    frame: int = Field(ge=1)
    reason: LossReason
    # End (exclusive) of the frames the tracker was asked for: [frame, stop) is untracked.
    stop: int = Field(gt=1)
    # Presentation time of `frame` in seconds from the first frame of the clip.
    time: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.stop <= self.frame:
            raise ValueError("A tracking loss lies within the requested frames.")
        return self


class TrackingMonitor:
    """Decides frame by frame whether a tracker still has its target.

    A short absence is bridged. The track ends once the target has been missing for
    `TRACKING_PATIENCE` frames, or is still missing when the requested frames run out.
    """

    def __init__(self) -> None:
        self.largest = 0
        self.last = 0
        self.settled = False
        self.missing = 0
        # Why the first frame of the current absence was rejected.
        self.reason: LossReason | None = None

    def observe(self, area: int) -> LossReason | None:
        """Take one frame's mask area in pixels, zero when the tracker reports no object."""
        reason: LossReason | None = None
        if area <= 0:
            reason = "absent"
        elif self.largest and area < MIN_AREA_FRACTION * self.largest:
            reason = "collapsed"
        elif self.settled and area > MAX_AREA_GROWTH * self.largest:
            reason = "expanded"
        if reason is None:
            self.settled = bool(self.last) and area <= SETTLED_GROWTH * self.last
            self.last = area
            self.largest = max(self.largest, area)
            self.missing, self.reason = 0, None
        else:
            if not self.missing:
                self.reason = reason
            self.missing += 1
        return reason

    @property
    def lost(self) -> bool:
        return self.missing >= TRACKING_PATIENCE


class ObjectTrack(Contract):
    id: str = Field(default_factory=new_id, pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    label_id: int = Field(gt=0, le=255)
    keyframes: list[VideoKeyframe] = Field(min_length=1, max_length=200_000)
    # Where a tracker lost this object, kept while the track still ends there. Its untracked
    # frames are unknown, unlike the frames of an outside keyframe a person or tracker set.
    losses: list[TrackingLoss] = Field(default_factory=list, max_length=1000)

    @model_validator(mode="after")
    def ordered_frames(self) -> Self:
        frames = [key.frame for key in self.keyframes]
        if frames != sorted(set(frames)):
            raise ValueError("A track requires unique keyframes in presentation order.")
        if all(key.outside for key in self.keyframes):
            raise ValueError("A track must have at least one visible keyframe.")
        if len({type(key) for key in self.keyframes}) != 1:
            raise ValueError("A track cannot mix rectangle, polygon and mask keyframes.")
        ended = {key.frame for key in self.keyframes if key.outside}
        lost = [loss.frame for loss in self.losses]
        if lost != sorted(set(lost)) or not set(lost) <= ended:
            raise ValueError("A tracking loss names the outside keyframe that ends its track.")
        return self

    def untracked(self) -> set[int]:
        """Frames a tracker was asked for and could not follow, until the object is shown again."""
        shown = [key.frame for key in self.keyframes if not key.outside]
        result: set[int] = set()
        for loss in self.losses:
            following = next((frame for frame in shown if frame > loss.frame), loss.stop)
            result.update(range(loss.frame, min(loss.stop, following)))
        return result


class TrackDocument(Contract):
    tracks: list[ObjectTrack] = Field(default_factory=list, max_length=1000)
    interpolation: Literal["linear"] = "linear"

    @model_validator(mode="after")
    def identities(self) -> Self:
        if len({track.id for track in self.tracks}) != len(self.tracks):
            raise ValueError("Each tracked instance requires a unique ID.")
        return self

    def untracked(self) -> set[int]:
        return {frame for track in self.tracks for frame in track.untracked()}


class TrackAnnotation(Record):
    project_id: str
    asset_id: str
    revision: int
    parent_id: str | None = None
    tracks_key: str
    created_by: str


class TrackSubmission(Contract):
    base_revision: int = Field(ge=0)
    document: TrackDocument


class VideoImport(Contract):
    name: str = Field(min_length=1, max_length=200, pattern=PRINTABLE)
    group_id: str = Field(min_length=1, max_length=200, pattern=PRINTABLE)
    split: Split = Split.POOL
    labels: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(
        default_factory=list, max_length=31
    )


class VideoRevision(Contract):
    base_revision: int = Field(ge=0)


class VideoDecision(VideoRevision, DecisionRequest):
    # The latest decision the reviewer saw for this revision. Older pages omit it.
    decision_id: str | None = None


class VideoEditorRequest(VideoRevision):
    mode: Literal["annotation", "review"] = "annotation"


class VideoTrackingRequest(VideoRevision):
    spatial_prompt: FramePrompt | None = None
    editor_id: str
    client_id: int | None = Field(ge=0)
    label_id: int = Field(gt=0, le=255)
    seed: VideoKeyframe
    output: Literal["box", "polygon", "mask"] = "box"
    frame_count: int = Field(default=16, ge=1, le=200_000)
    draft_signature: str = Field(pattern=r"^[a-f0-9]{64}$")


class VideoTargetRequest(VideoRevision):
    model_id: str
    target: str = Field(min_length=1, max_length=80)


class VideoInteractiveRequest(VideoRevision):
    editor_id: str
    model_id: str
    label_id: int = Field(gt=0, le=255)
    client_id: int | None = Field(default=None, ge=0)
    # "mask" when the object the inputs belong to is a pixel mask: the result replaces it
    # as one. A polygon result still becomes a mask when it needs one.
    output: Literal["polygon", "mask"] = "polygon"
    frame: int = Field(ge=0)
    frame_count: int = Field(default=1, ge=1, le=200_000)
    spatial_prompt: FramePrompt
    draft_signature: str = Field(pattern=r"^[a-f0-9]{64}$")


class VideoDraftAction(VideoRevision):
    """A local viewer action bound to the exact unsubmitted CVAT draft."""

    project_id: str
    video_id: str
    editor_id: str
    draft_signature: str = Field(pattern=r"^[a-f0-9]{64}$")


class VideoInteractionAction(VideoDraftAction):
    client_action: Literal["video_interaction"] = "video_interaction"
    operation: Literal["mode", "clear"]
    frame: int = Field(ge=0)
    hint_revision: str
    object_key: str
    mode: Literal["positive", "negative", "box", "navigate"] = "navigate"
    target: str = ""
    model_id: str | None = None
    scope: Literal["current_frame", "whole_video"] = "current_frame"
    kind: Literal["all", "point", "box"] = "all"
    polarity: Literal["all", "positive", "negative"] = "all"
    all_objects: bool = False


class ClearVideoAction(VideoDraftAction):
    client_action: Literal["clear_video_annotations"] = "clear_video_annotations"
    label_ids: list[int] = Field(min_length=1)
    client_id: int | None = Field(default=None, ge=0)
    start: int = Field(ge=0)
    stop: int = Field(gt=0)


class EditVideoAction(VideoDraftAction):
    client_action: Literal["video_edit"] = "video_edit"
    operation: Literal["undo", "redo", "save_draft", "submit"]


class VideoFindTrackingRequest(VideoRevision):
    editor_id: str
    model_id: str
    label_id: int = Field(gt=0, le=255)
    # An existing draft track to continue from `frame`; a new track is added without it.
    client_id: int | None = Field(default=None, ge=0)
    prompt: str = Field(default="", max_length=2000)
    output: Literal["box", "polygon"] = "box"
    frame: int = Field(ge=0)
    frame_count: int = Field(default=16, ge=1, le=200_000)
    draft_signature: str = Field(pattern=r"^[a-f0-9]{64}$")


class ToolDetection(Contract):
    status: Literal["found", "not_found", "ambiguous"]
    box: list[Coordinate] | None = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def located(self) -> Self:
        if (self.status == "found") != (self.box is not None):
            raise ValueError("Only a found tool has a box.")
        if self.box is not None:
            TrackKeyframe(frame=0, box=self.box)
        return self


class VideoDetectionProvenance(Contract):
    model_id: str
    model_name: str
    model_version: int
    provider: str
    remote_model: str
    prompt: str


class VideoTrackingProposal(Record):
    project_id: str
    asset_id: str
    request: VideoTrackingRequest
    keyframes: list[VideoKeyframe]
    provider: str = "sam2"
    model_revision: str | None = None
    model_checksum: str | None = None
    detection: VideoDetectionProvenance | None = None
    masks_key: str | None = None
    warnings: list[str] = Field(default_factory=list)
    # Set when the tracker lost its target; the last keyframe then ends the track there.
    loss: TrackingLoss | None = None
