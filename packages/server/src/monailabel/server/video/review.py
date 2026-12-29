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

"""What a reviewer compares a submitted video revision with. Nothing here writes a record."""

from typing import Literal

import numpy as np

from monailabel.core.errors import Conflict, NotFound
from monailabel.core.models import Contract, Project
from monailabel.core.review_units import FrameScope, ReviewUnit, UnitAnnotation
from monailabel.core.video import (
    MaskKeyframe,
    ObjectTrack,
    TrackAnnotation,
    TrackDocument,
    VideoAsset,
    VideoKeyframe,
    VideoTrackingProposal,
    mask_array,
)
from monailabel.server.review_units.video import state
from monailabel.server.storage import Artifacts, Store
from monailabel.server.video.losses import same, shape_on
from monailabel.server.video.models import VideoEditor

# A longer list is not read by a person; the answer says how many were left out.
MAX_PLACES = 200
MAX_PROPOSALS = 200


class LabelChange(Contract):
    label_id: int
    name: str
    # Frames on which the structure is visible now and was not, and the reverse.
    added: int
    removed: int
    # Frames on which it is visible in both revisions and one of its shapes differs.
    changed: int


class ChangedPlace(Contract):
    start: int
    stop: int
    label_ids: list[int]
    # Row, column and frame inside a shape that changed, to look at first.
    position: list[int] | None


class EarlierRevision(Contract):
    kind: Literal["video", "unit"]
    # The video revision whose tracks hold the earlier state.
    revision: int
    tracks: str


class VideoChanges(Contract):
    video_id: str
    revision: int
    unit_id: str | None = None
    scope: FrameScope
    unit: Literal["frames"] = "frames"
    against: EarlierRevision | None
    labels: list[LabelChange]
    places: list[ChangedPlace]
    omitted: int = 0


class RevisionTracks(Contract):
    revision: int
    document: TrackDocument


class StructureCoverage(Contract):
    label_id: int
    name: str
    color: str
    # Tracks carry no answer that a structure is absent or uncertain.
    state: Literal["present", "uninspected"]
    # Frames on which the structure is visible.
    count: int
    tracks: int
    position: list[int] | None


class VideoCoverage(Contract):
    video_id: str
    revision: int
    annotation_id: str | None
    recordable: Literal[False] = False
    structures: list[StructureCoverage]


class ProposalComparison(Contract):
    proposal_id: str
    label_id: int
    name: str
    model: str
    start: int
    stop: int
    # Frames whose proposed shape the revision holds unchanged, and the others.
    kept: int
    changed: int
    places: list[FrameScope]
    omitted: int = 0


class ModelProposals(Contract):
    video_id: str
    revision: int
    proposals: list[ProposalComparison]
    # Results of the same session of which the revision holds no shape: taken back,
    # replaced or redrawn. Which of these it was is not recorded.
    unmatched: int


class ProposalShapes(Contract):
    proposal_id: str
    label_id: int
    keyframes: list[VideoKeyframe]


def visible(track: ObjectTrack, count: int) -> np.ndarray:
    """The frames on which a track shows its object."""
    shown = np.zeros(count, dtype=bool)
    keys = track.keyframes
    for index, key in enumerate(keys):
        if not key.outside:
            shown[key.frame : keys[index + 1].frame if index + 1 < len(keys) else count] = True
    return shown


def differing(first: ObjectTrack | None, second: ObjectTrack | None, count: int) -> np.ndarray:
    """The frames on which one object differs between two revisions.

    The rule is the one that decides which frame ranges a submission sends to review,
    applied to one track, so a summary never names a frame that review left alone.
    """
    changed = np.zeros(count, dtype=bool)
    frames = [[key.frame for key in track.keyframes] if track else [] for track in (first, second)]
    boundaries = sorted({0, count, *frames[0], *frames[1]})
    for start, stop in zip(boundaries, boundaries[1:], strict=False):
        if state(first, frames[0], start) != state(second, frames[1], start):
            changed[start] = True
        if stop > start + 1 and state(first, frames[0], start + 1) != state(
            second, frames[1], start + 1
        ):
            changed[start + 1 : stop] = True
    return changed


def runs(frames: np.ndarray) -> list[FrameScope]:
    """Consecutive marked frames as ranges, in frame order."""
    marked = np.flatnonzero(frames)
    if not marked.size:
        return []
    breaks = np.flatnonzero(np.diff(marked) > 1) + 1
    return [
        FrameScope(start=int(part[0]), stop=int(part[-1]) + 1) for part in np.split(marked, breaks)
    ]


def longest(ranges: list[FrameScope], limit: int) -> tuple[list[FrameScope], int]:
    """At most `limit` ranges in frame order, the longest ones when there are more."""
    if len(ranges) <= limit:
        return ranges, 0
    kept = sorted(ranges, key=lambda item: item.start - item.stop)[:limit]
    return sorted(kept, key=lambda item: item.start), len(ranges) - limit


def middle(key: VideoKeyframe, frame: int, video: VideoAsset) -> list[int]:
    """A pixel of the frame in the middle of a shape, as row, column and frame."""
    if isinstance(key, MaskKeyframe):
        # The middle of a mask's rectangle can lie in a hole: its nearest pixel is taken.
        rows, columns = np.nonzero(mask_array(key))
        nearest = np.argmin((rows - key.height / 2) ** 2 + (columns - key.width / 2) ** 2)
        return [key.top + int(rows[nearest]), key.left + int(columns[nearest]), frame]
    left, top, right, bottom = key.box
    return [
        min(video.height - 1, int((top + bottom) / 2)),
        min(video.width - 1, int((left + right) / 2)),
        frame,
    ]


def site(track: ObjectTrack, frame: int, video: VideoAsset) -> list[int] | None:
    """A pixel of the frame inside the shape a track shows there."""
    shown = state(track, [key.frame for key in track.keyframes], frame)
    if not isinstance(shown, tuple):
        return None
    return middle(shown[1], frame, video)


def compare(
    before: TrackDocument, after: TrackDocument, video: VideoAsset, scope: FrameScope
) -> tuple[dict[int, tuple[int, int, int]], list[ChangedPlace], int]:
    """Per label the frames added, removed and changed within `scope`, and where."""
    count = video.frames
    window = np.zeros(count, dtype=bool)
    window[scope.start : scope.stop] = True
    was: dict[int, np.ndarray] = {}
    now: dict[int, np.ndarray] = {}
    differs: dict[int, np.ndarray] = {}

    def mark(layers: dict[int, np.ndarray], label: int, frames: np.ndarray) -> None:
        layers[label] = layers[label] | frames if label in layers else frames

    for track in before.tracks:
        mark(was, track.label_id, visible(track, count))
    for track in after.tracks:
        mark(now, track.label_id, visible(track, count))
    old = {track.id: track for track in before.tracks}
    new = {track.id: track for track in after.tracks}
    pairs = []
    for identifier in old.keys() | new.keys():
        first, second = old.get(identifier), new.get(identifier)
        if first == second:
            continue
        frames = differing(first, second, count)
        pairs.append((first, second, frames))
        for label in {track.label_id for track in (first, second) if track}:
            mark(differs, label, frames)
    nothing = np.zeros(count, dtype=bool)
    counts: dict[int, tuple[int, int, int]] = {}
    marked: dict[int, np.ndarray] = {}
    for label in was.keys() | now.keys():
        earlier, current = was.get(label, nothing), now.get(label, nothing)
        added = current & ~earlier & window
        removed = earlier & ~current & window
        changed = differs.get(label, nothing) & earlier & current & window
        counts[label] = (int(added.sum()), int(removed.sum()), int(changed.sum()))
        marked[label] = added | removed | changed
    total = nothing.copy()
    for frames in marked.values():
        total |= frames
    ranges, omitted = longest(runs(total), MAX_PLACES)
    places = []
    for item in ranges:
        position = None
        for first, second, frames in pairs:
            if position is None and frames[item.start]:
                # The shape as it is now, or the one that was removed.
                for side in (second, first):
                    position = position or (site(side, item.start, video) if side else None)
        places.append(
            ChangedPlace(
                start=item.start,
                stop=item.stop,
                label_ids=sorted(
                    label
                    for label, frames in marked.items()
                    if frames[item.start : item.stop].any()
                ),
                position=position,
            )
        )
    return counts, places, omitted


def read(artifacts: Artifacts, key: str) -> TrackDocument:
    return TrackDocument.model_validate_json(artifacts.read(key))


def current_revision(store: Store, video: VideoAsset, revision: int) -> TrackAnnotation | None:
    """The submitted revision a review is about; an answer about another one is refused."""
    if video.revision != revision:
        raise Conflict("This video has a newer submitted revision. Reopen it.")
    return store.get(TrackAnnotation, video.annotation_id) if video.annotation_id else None


def revision_tracks(
    store: Store, artifacts: Artifacts, video: VideoAsset, revision: int
) -> RevisionTracks:
    """The tracks of one submitted revision of this video, as they were saved."""
    for annotation in store.list(TrackAnnotation, video.project_id):
        if annotation.asset_id == video.id and annotation.revision == revision:
            return RevisionTracks(
                revision=revision, document=read(artifacts, annotation.tracks_key)
            )
    raise NotFound("Video revision", str(revision))


def changes(
    store: Store,
    artifacts: Artifacts,
    video: VideoAsset,
    revision: int,
    unit_id: str | None = None,
    unit_revision: int | None = None,
) -> VideoChanges:
    """What the revision under review changed: in the whole video, or in one frame range.

    A video is compared with the revision submitted before it. A frame range is compared
    with its own earlier revision, which is older than that when later submissions left
    the range alone.
    """
    annotation = current_revision(store, video, revision)
    scope = FrameScope(start=0, stop=video.frames)
    before = after = None
    against = None
    if unit_id is not None:
        unit = store.get(ReviewUnit, unit_id)
        # Another video's range is not told apart from one that does not exist.
        if unit.asset_id != video.id or not isinstance(unit.scope, FrameScope):
            raise NotFound("ReviewUnit", unit_id)
        if unit.revision != unit_revision or not unit.annotation_id:
            raise Conflict("This review item changed. Reopen its current revision.")
        scope = unit.scope
        current = store.get(UnitAnnotation, unit.annotation_id)
        earlier = next(
            (
                item
                for item in store.list(UnitAnnotation, video.project_id)
                if item.unit_id == unit.id and item.revision == unit.revision - 1
            ),
            None,
        )
        if earlier:
            before, after = read(artifacts, earlier.mask_key), read(artifacts, current.mask_key)
            against = EarlierRevision(
                kind="unit",
                revision=earlier.source_revision,
                tracks=f"/api/videos/{video.id}/revisions/{earlier.source_revision}/tracks",
            )
    elif annotation and annotation.parent_id:
        parent = store.get(TrackAnnotation, annotation.parent_id)
        before, after = read(artifacts, parent.tracks_key), read(artifacts, annotation.tracks_key)
        against = EarlierRevision(
            kind="video",
            revision=parent.revision,
            tracks=f"/api/videos/{video.id}/revisions/{parent.revision}/tracks",
        )
    result = VideoChanges(
        video_id=video.id,
        revision=revision,
        unit_id=unit_id,
        scope=scope,
        against=against,
        labels=[],
        places=[],
    )
    if before is None or after is None:
        # A first submission has nothing earlier to be compared with.
        return result
    counts, places, omitted = compare(before, after, video, scope)
    return result.model_copy(
        update={
            "labels": [
                LabelChange(
                    label_id=label.id,
                    name=label.name,
                    added=counts.get(label.id, (0, 0, 0))[0],
                    removed=counts.get(label.id, (0, 0, 0))[1],
                    changed=counts.get(label.id, (0, 0, 0))[2],
                )
                for label in store.get(Project, video.project_id).labels
                if label.id
            ],
            "places": places,
            "omitted": omitted,
        }
    )


def coverage(store: Store, artifacts: Artifacts, video: VideoAsset) -> VideoCoverage:
    """Which project structures the submitted revision shows, and where each first appears."""
    document = (
        read(artifacts, store.get(TrackAnnotation, video.annotation_id).tracks_key)
        if video.annotation_id
        else TrackDocument()
    )
    structures = []
    for label in store.get(Project, video.project_id).labels:
        if not label.id:
            continue
        tracks = [track for track in document.tracks if track.label_id == label.id]
        shown = np.zeros(video.frames, dtype=bool)
        for track in tracks:
            shown |= visible(track, video.frames)
        # Every track has a frame on which it shows its object.
        first = min(
            (next(key for key in track.keyframes if not key.outside) for track in tracks),
            key=lambda key: key.frame,
            default=None,
        )
        position = middle(first, first.frame, video) if first else None
        structures.append(
            StructureCoverage(
                label_id=label.id,
                name=label.name,
                color=label.color,
                state="present" if tracks else "uninspected",
                count=int(shown.sum()),
                tracks=len(tracks),
                position=position,
            )
        )
    return VideoCoverage(
        video_id=video.id,
        revision=video.revision,
        annotation_id=video.annotation_id,
        structures=structures,
    )


def session_proposals(store: Store, video: VideoAsset) -> list[VideoTrackingProposal]:
    """The model results made in the editor that submitted the current revision, oldest first."""
    if not video.annotation_id:
        return []
    editors = [
        editor.id
        for editor in store.list(VideoEditor, video.project_id)
        if editor.asset_id == video.id and editor.submitted_annotation_id == video.annotation_id
    ]
    found: list[VideoTrackingProposal] = []
    with store.reading() as session:
        for editor in editors:
            rows = session.connection.execute(
                "SELECT data FROM records WHERE kind='VideoTrackingProposal' AND project_id=? "
                "AND json_extract(data, '$.request.editor_id')=? ORDER BY created_at,id",
                (video.project_id, editor),
            ).fetchall()
            found.extend(VideoTrackingProposal.model_validate_json(row[0]) for row in rows)
    return [proposal for proposal in found if proposal.asset_id == video.id]


def model_proposals(
    store: Store, artifacts: Artifacts, video: VideoAsset, revision: int
) -> ModelProposals:
    """How the revision under review differs from the model results it was drawn from.

    Only stored results are read; nothing is predicted. A result belongs to the track
    that still holds one of its shapes, as a tracking loss does.
    """
    annotation = current_revision(store, video, revision)
    document = read(artifacts, annotation.tracks_key) if annotation else TrackDocument()
    names = {label.id: label.name for label in store.get(Project, video.project_id).labels}
    compared = []
    unmatched = 0
    for proposal in session_proposals(store, video):
        shapes = [key for key in proposal.keyframes if not key.outside]
        label = proposal.request.label_id
        kept: set[int] = set()
        for track in document.tracks:
            if track.label_id != label:
                continue
            held = {key.frame for key in shapes if same(key, shape_on(track, key.frame))}
            if len(held) > len(kept):
                kept = held
        if not kept or label not in names:
            unmatched += 1
            continue
        differs = np.zeros(video.frames, dtype=bool)
        differs[np.array([key.frame for key in shapes if key.frame not in kept], dtype=int)] = True
        places, omitted = longest(runs(differs), MAX_PLACES)
        compared.append(
            ProposalComparison(
                proposal_id=proposal.id,
                label_id=label,
                name=names[label],
                model=proposal.detection.model_name if proposal.detection else "SAM 2.1",
                start=shapes[0].frame,
                stop=shapes[-1].frame + 1,
                kept=len(kept),
                changed=len(shapes) - len(kept),
                places=places,
                omitted=omitted,
            )
        )
    return ModelProposals(
        video_id=video.id,
        revision=revision,
        # The newest results are the ones the revision most likely still holds.
        proposals=compared[-MAX_PROPOSALS:],
        unmatched=unmatched,
    )


def proposal_shapes(store: Store, video: VideoAsset, proposal_id: str) -> ProposalShapes:
    """The shapes a stored model result proposed, to draw beside the submitted ones."""
    proposal = store.get(VideoTrackingProposal, proposal_id)
    if proposal.asset_id != video.id:
        raise NotFound("VideoTrackingProposal", proposal_id)
    return ProposalShapes(
        proposal_id=proposal.id,
        label_id=proposal.request.label_id,
        keyframes=proposal.keyframes,
    )
