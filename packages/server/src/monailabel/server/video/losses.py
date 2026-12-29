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

"""Tracking losses outlive a CVAT session, which has nowhere to keep them."""

from monailabel.core.video import (
    MaskKeyframe,
    ObjectTrack,
    PolygonKeyframe,
    TrackDocument,
    TrackingLoss,
    VideoKeyframe,
    VideoTrackingProposal,
)
from monailabel.server.storage import Store
from monailabel.server.video.models import VideoEditor

# CVAT returns the coordinates it was given; the margin only allows a re-encoded decimal.
TOLERANCE = 0.01


def lost_proposals(store: Store, editor: VideoEditor) -> list[VideoTrackingProposal]:
    """Proposals of this editor whose tracker lost its target, oldest first."""
    with store.reading() as session:
        rows = session.connection.execute(
            "SELECT data FROM records WHERE kind='VideoTrackingProposal' AND project_id=? "
            "AND json_extract(data, '$.request.editor_id')=? "
            "AND json_extract(data, '$.loss') IS NOT NULL ORDER BY created_at,id",
            (editor.project_id, editor.id),
        ).fetchall()
    return [VideoTrackingProposal.model_validate_json(row[0]) for row in rows]


def same(first: VideoKeyframe, second: VideoKeyframe | None) -> bool:
    if type(first) is not type(second) or second is None or second.outside:
        return False
    if isinstance(first, MaskKeyframe):
        assert isinstance(second, MaskKeyframe)
        return (first.box, first.rle) == (second.box, second.rle)
    a = first.points if isinstance(first, PolygonKeyframe) else first.box
    b = second.points if isinstance(second, PolygonKeyframe) else second.box
    return len(a) == len(b) and all(abs(x - y) <= TOLERANCE for x, y in zip(a, b, strict=True))


def shape_on(track: ObjectTrack, frame: int) -> VideoKeyframe | None:
    """What a track holds of a proposal's frame: its keyframe there, or the held mask."""
    held = None
    for key in track.keyframes:
        if key.frame > frame:
            break
        held = key
    # Only a mask is held as it is; other shapes are compared keyframe by keyframe.
    if held and (held.frame == frame or isinstance(held, MaskKeyframe)):
        return held
    return None


def restore_losses(
    document: TrackDocument, base: TrackDocument, proposals: list[VideoTrackingProposal]
) -> TrackDocument:
    """Mark the tracks read back from CVAT that still end where a tracker lost them.

    A loss recorded in the revision the editor opened stays with its track. A loss from a
    proposal of this session belongs to the track that carries the proposal's geometry.
    Either is dropped once the track no longer ends at that frame.
    """
    previous = {track.id: track for track in base.tracks}
    tracks = []
    for track in document.tracks:
        ended = {key.frame for key in track.keyframes if key.outside}
        found: dict[int, TrackingLoss] = {
            loss.frame: loss
            for loss in (previous[track.id].losses if track.id in previous else [])
            if loss.frame in ended
        }
        for proposal in proposals:
            loss = proposal.loss
            if (
                loss
                and loss.frame in ended
                and proposal.request.label_id == track.label_id
                and any(
                    same(key, shape_on(track, key.frame))
                    for key in proposal.keyframes
                    if not key.outside
                )
            ):
                found[loss.frame] = loss
        if found:
            track = track.model_copy(update={"losses": [found[frame] for frame in sorted(found)]})
        tracks.append(track)
    return TrackDocument(tracks=tracks)
