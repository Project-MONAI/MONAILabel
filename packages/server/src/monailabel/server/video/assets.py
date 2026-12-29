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

"""Video ingestion, immutable track revisions and independent range submissions."""

import json
import subprocess
from pathlib import Path

from monailabel.core.colors import normalize
from monailabel.core.errors import Conflict, DomainError
from monailabel.core.evaluation import EvaluationReservation
from monailabel.core.models import Asset, DecisionRequest, Project, ReviewDecision, Split, User
from monailabel.core.video import (
    MAX_MASK_FRAMES,
    MAX_MASK_RUNS,
    MaskKeyframe,
    TrackAnnotation,
    TrackDocument,
    TrackSubmission,
    VideoAsset,
    VideoImport,
    VideoMetadata,
    mask_array,
    mask_keyframe,
)
from monailabel.server.evaluation_sets import cohort_split, reserved, training_history
from monailabel.server.labels import imported_labels
from monailabel.server.model_splits import refresh_percentage_sets
from monailabel.server.review_units.decisions import (
    check_reviewer,
    check_seen,
    decide_source_units,
)
from monailabel.server.storage import Artifacts, Store
from monailabel.server.video.models import VideoEditor

MAX_VIDEO_BYTES = 2 * 1024**3
MASK_ORDER = (
    "Put the pixel masks of each label in one track, after the rectangle and polygon tracks "
    "and in label order."
)
MASK_FORM = (
    "Store each pixel mask cropped to its pixels, only where it changes from the keyframe "
    "before it, and end a mask track with a copy of its last mask marked outside."
)


def probe_video(path: Path) -> VideoMetadata:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-fflags",
                "+genpts",
                "-protocol_whitelist",
                "file,pipe",
                "-format_whitelist",
                "mov,matroska,webm,avi",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_streams",
                "-show_entries",
                "stream=width,height,codec_name,duration:stream_side_data=rotation:"
                "frame=best_effort_timestamp_time,duration_time,pkt_duration_time",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            timeout=180,
            check=True,
        )
        raw = json.loads(result.stdout)
        stream = raw["streams"][0]
        rotation = next(
            (item["rotation"] for item in stream.get("side_data_list", []) if "rotation" in item),
            0,
        )
        if rotation % 360:
            raise DomainError("Rotate this video to upright pixels before importing it.")
        frames = raw["frames"]
        times = [float(frame["best_effort_timestamp_time"]) for frame in frames]
        start = times[0]
        times = [value - start for value in times]
        last = frames[-1]
        step = float(last.get("duration_time", last.get("pkt_duration_time", 0)))
        if step <= 0:
            step = times[-1] - times[-2] if len(times) > 1 else 1 / 30
        return VideoMetadata(
            width=stream["width"],
            height=stream["height"],
            timestamps=times,
            duration=times[-1] + step,
            start_time=start,
            codec=stream["codec_name"],
        )
    except FileNotFoundError as exc:
        raise DomainError("Install ffmpeg (including ffprobe) to import videos.") from exc
    except (subprocess.SubprocessError, KeyError, IndexError, ValueError) as exc:
        raise DomainError(
            "Could not read video frames and timestamps. Import a valid video clip."
        ) from exc


class Videos:
    def __init__(self, store: Store, artifacts: Artifacts):
        self.store, self.artifacts = store, artifacts

    def import_file(self, project_id: str, request: VideoImport, path: Path) -> VideoAsset:
        self.store.get(Project, project_id)
        if not path.stat().st_size:
            raise DomainError("Select a nonempty video clip.")
        if path.stat().st_size > MAX_VIDEO_BYTES:
            raise DomainError("Import a nonempty video no larger than 2 GiB.", status=413)
        metadata = probe_video(path)
        source_key = self.artifacts.put_file(path)
        asset = VideoAsset(
            project_id=project_id,
            name=request.name,
            group_id=request.group_id.strip(),
            split=request.split,
            source_key=source_key,
            metadata_key=self.artifacts.put(metadata.model_dump_json().encode(), "json"),
            width=metadata.width,
            height=metadata.height,
            frames=len(metadata.timestamps),
            duration=metadata.duration,
            source_labels=sorted({normalize(name) for name in request.labels}),
        )
        if not asset.group_id:
            raise DomainError("Enter a patient or procedure ID for related clips.")
        with self.store.transaction() as session:
            project, _ = imported_labels(
                session.get(Project, project_id),
                dict(enumerate(request.labels, start=1)),
            )
            session.update(project)
            # Frame exports may also be imported as image assets in this project.
            images = session.list(Asset, project_id)
            videos = session.list(VideoAsset, project_id)
            existing: list[Asset | VideoAsset] = [*images, *videos]
            # Later clips follow a procedure a percentage evaluation set already divided.
            if asset.split == Split.POOL:
                split = cohort_split(session, project_id, asset.group_id, existing)
                if split:
                    asset = asset.model_copy(update={"split": split})
            groups, _ = reserved(session, project_id)
            if asset.group_id in groups and asset.split != Split.VALIDATION:
                raise Conflict("This procedure is reserved for evaluation only.")
            used_groups, _ = training_history(session, project_id)
            if asset.split == Split.VALIDATION and asset.group_id in used_groups:
                raise Conflict("This procedure has already been used for training.")
            for old in existing:
                if old.group_id == asset.group_id and old.split != asset.split:
                    raise Conflict("All clips and images from a procedure must share one split.")
            for old in videos:
                if old.source_key == source_key:
                    if old.group_id != asset.group_id or old.split != asset.split:
                        raise Conflict(
                            "This video already belongs to a different source group or split."
                        )
                    combined = sorted(set(old.source_labels) | set(asset.source_labels))
                    if combined != old.source_labels:
                        old = old.model_copy(update={"source_labels": combined})
                        session.update(old)
                    return old
            session.insert(asset)
            if asset.split == Split.VALIDATION and asset.group_id not in groups:
                session.insert(
                    EvaluationReservation(
                        project_id=project_id, group_id=asset.group_id, image_keys=[]
                    )
                )
        return asset

    def document(self, asset: VideoAsset) -> TrackDocument:
        if not asset.annotation_id:
            return TrackDocument()
        annotation = self.store.get(TrackAnnotation, asset.annotation_id)
        return TrackDocument.model_validate_json(self.artifacts.read(annotation.tracks_key))

    @staticmethod
    def validate(document: TrackDocument, asset: VideoAsset, project: Project) -> None:
        labels = {label.id for label in project.labels if label.id}
        masked: list[int] = []
        shown = runs = 0
        for track in document.tracks:
            if track.label_id not in labels:
                raise DomainError("A track uses a label outside this project.")
            keys = track.keyframes
            if not isinstance(keys[0], MaskKeyframe):
                if masked:
                    raise DomainError(MASK_ORDER)
                continue
            masked.append(track.label_id)
            for index, key in enumerate(keys):
                assert isinstance(key, MaskKeyframe)
                earlier = keys[index - 1] if index else None
                runs += len(key.rle)
                # CVAT returns a mask in one form only, and a revision must come back
                # from CVAT exactly as it was stored.
                if key.outside:
                    exact = (
                        earlier is not None
                        and not earlier.outside
                        and key == earlier.model_copy(update={"frame": key.frame, "outside": True})
                    )
                else:
                    stop = keys[index + 1].frame if index + 1 < len(keys) else asset.frames
                    shown += max(0, stop - key.frame)
                    exact = key == mask_keyframe(
                        mask_array(key),
                        key.frame,
                        left=key.left,
                        top=key.top,
                        occluded=key.occluded,
                    ) and (
                        earlier is None or key != earlier.model_copy(update={"frame": key.frame})
                    )
                if not exact:
                    raise DomainError(MASK_FORM)
        if masked != sorted(set(masked)):
            raise DomainError(MASK_ORDER)
        if shown > MAX_MASK_FRAMES or runs > MAX_MASK_RUNS:
            raise DomainError(
                f"These tracks hold pixel masks on {shown} frames in {runs} runs of pixels. "
                f"One revision keeps at most {MAX_MASK_FRAMES} mask frames and "
                f"{MAX_MASK_RUNS} runs: remove masks, or use polygons for objects without holes."
            )
        for track in document.tracks:
            for key in track.keyframes:
                if (
                    key.frame >= asset.frames
                    or key.box[2] > asset.width
                    or key.box[3] > asset.height
                ):
                    raise DomainError("Track geometry or frame is outside this video.")
            if any(loss.stop > asset.frames for loss in track.losses):
                raise DomainError("A tracking loss extends beyond this video.")

    def submit(
        self,
        asset_id: str,
        request: TrackSubmission,
        user: User,
        decision: DecisionRequest | None = None,
        *,
        editor: VideoEditor | None = None,
    ) -> TrackAnnotation:
        with self.store.transaction() as session:
            asset = session.get(VideoAsset, asset_id)
            if asset.revision != request.base_revision:
                raise Conflict(
                    "This video has a newer submitted revision. Your viewer draft is preserved."
                )
            self.validate(request.document, asset, session.get(Project, asset.project_id))
            if decision:
                # The revision under review is the one being replaced, if there is one.
                reviewed = (
                    session.get(TrackAnnotation, asset.annotation_id)
                    if asset.annotation_id
                    else None
                )
                check_reviewer(session, asset.project_id, reviewed, user.id)
            previous = (
                TrackDocument.model_validate_json(
                    self.artifacts.read(
                        session.get(TrackAnnotation, asset.annotation_id).tracks_key
                    )
                )
                if asset.annotation_id
                else TrackDocument()
            )
            annotation = TrackAnnotation(
                project_id=asset.project_id,
                asset_id=asset.id,
                revision=asset.revision + 1,
                parent_id=asset.annotation_id,
                created_by=user.id,
                tracks_key=self.artifacts.put(request.document.model_dump_json().encode(), "json"),
            )
            session.insert(annotation)
            from monailabel.server.review_units import ReviewUnits

            ReviewUnits(self.store, self.artifacts).submit_frames(
                session, asset, annotation, request.document, previous
            )
            if editor is not None:
                session.update(editor.model_copy(update={"submitted_annotation_id": annotation.id}))
            session.update(
                asset.model_copy(
                    update={
                        "revision": annotation.revision,
                        "annotation_id": annotation.id,
                    }
                )
            )
            if decision:
                session.insert(
                    ReviewDecision(
                        project_id=asset.project_id,
                        asset_id=asset.id,
                        annotation_id=annotation.id,
                        revision=annotation.revision,
                        reviewer_id=user.id,
                        **decision.model_dump(),
                    )
                )
                decide_source_units(session, asset.project_id, asset.id, decision, user.id)
                if decision.verdict == "accepted":
                    refresh_percentage_sets(session, asset.project_id)
        return annotation

    def decide(
        self, asset_id: str, revision: int, request: DecisionRequest, user: User
    ) -> ReviewDecision:
        with self.store.transaction() as session:
            asset = session.get(VideoAsset, asset_id)
            if asset.revision != revision or not asset.annotation_id:
                raise Conflict("Review the current submitted video revision.")
            check_reviewer(
                session,
                asset.project_id,
                session.get(TrackAnnotation, asset.annotation_id),
                user.id,
            )
            check_seen(session, asset.project_id, asset.annotation_id, request, user.id)
            decision = ReviewDecision(
                project_id=asset.project_id,
                asset_id=asset.id,
                annotation_id=asset.annotation_id,
                revision=revision,
                reviewer_id=user.id,
                verdict=request.verdict,
                comment=request.comment,
            )
            session.insert(decision)
            decide_source_units(session, asset.project_id, asset.id, request, user.id)
            if request.verdict == "accepted":
                refresh_percentage_sets(session, asset.project_id)
        return decision
