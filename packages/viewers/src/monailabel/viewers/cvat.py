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

"""CVAT's rectangle, polygon and mask boundary. No workspace persistence or server imports."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from pydantic import ValidationError

from monailabel.core.errors import DomainError
from monailabel.core.models import Label
from monailabel.core.video import (
    MAX_MASK_FRAMES,
    MAX_MASK_RUNS,
    MaskKeyframe,
    ObjectTrack,
    PolygonKeyframe,
    TrackDocument,
    TrackKeyframe,
    VideoAsset,
    VideoKeyframe,
    mask_array,
    mask_keyframe,
)

TOO_MANY_MASKS = (
    f"This draft holds more pixel masks than one revision can keep: at most {MAX_MASK_FRAMES} "
    f"mask frames and {MAX_MASK_RUNS} runs of pixels. Remove masks, or use polygons for the "
    "objects that have no holes. Your CVAT draft has been kept."
)


def validate_url(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise DomainError("CVAT URLs must be HTTP(S) origins without credentials or paths.")
    return value.rstrip("/")


def is_mask(track: ObjectTrack) -> bool:
    return isinstance(track.keyframes[0], MaskKeyframe)


def mask_tracks(document: TrackDocument) -> dict[int, str]:
    """The mask track of each label, which a label's masks in CVAT are read back into."""
    return {track.label_id: track.id for track in document.tracks if is_mask(track)}


def mask_shapes(track: ObjectTrack, label: int, frames: int) -> list[dict[str, Any]]:
    """One CVAT mask shape for every frame on which the track holds a mask."""
    shapes = []
    keys = track.keyframes
    for index, key in enumerate(keys):
        if key.outside or not isinstance(key, MaskKeyframe):
            continue
        points = [*key.rle, key.left, key.top, key.left + key.width - 1, key.top + key.height - 1]
        stop = keys[index + 1].frame if index + 1 < len(keys) else frames
        for frame in range(key.frame, stop):
            shapes.append(
                {
                    "type": "mask",
                    "frame": frame,
                    "label_id": label,
                    "points": points,
                    "group": 0,
                    "source": "manual",
                    "occluded": key.occluded,
                    "outside": False,
                    "z_order": 0,
                    "rotation": 0,
                    "attributes": [],
                    "elements": [],
                }
            )
    return shapes


def encode_tracks(
    document: TrackDocument, labels: dict[int, int], frames: int | None = None
) -> dict[str, Any]:
    """The document as CVAT annotations; `frames` is the clip's length, which masks need."""
    masks = [track for track in document.tracks if is_mask(track)]
    if masks and frames is None:
        raise ValueError("Mask tracks need the number of frames of their video.")
    return {
        "tags": [],
        "shapes": [
            shape
            for track in masks
            for shape in mask_shapes(track, labels[track.label_id], frames or 0)
        ],
        "tracks": [
            {
                "label_id": labels[track.label_id],
                "frame": track.keyframes[0].frame,
                "attributes": [],
                "shapes": [
                    {
                        "type": "polygon" if isinstance(key, PolygonKeyframe) else "rectangle",
                        "frame": key.frame,
                        "points": key.points if isinstance(key, PolygonKeyframe) else key.box,
                        "outside": key.outside,
                        "occluded": key.occluded,
                        "rotation": 0,
                        "attributes": [],
                    }
                    for key in track.keyframes
                    if not isinstance(key, MaskKeyframe)
                ],
            }
            for track in document.tracks
            if not is_mask(track)
        ],
    }


def decode_masks(
    shapes: list[dict[str, Any]],
    labels: dict[int, int],
    identities: dict[int, str],
    namespace: str,
    frames: int,
) -> list[ObjectTrack]:
    """The mask shapes of a draft as one track for each label.

    A mask belongs to its label: the masks of one label on a frame are one mask with
    several parts. Equal masks on consecutive frames become one held keyframe, and an
    outside keyframe ends the track on the first frame without a mask.
    """
    if len(shapes) > MAX_MASK_FRAMES or sum(len(shape["points"]) for shape in shapes) > (
        MAX_MASK_RUNS + 4 * len(shapes)
    ):
        raise DomainError(TOO_MANY_MASKS)
    by_label: dict[int, dict[int, list[dict[str, Any]]]] = {}
    for shape in shapes:
        if (
            shape["type"] != "mask"
            or shape.get("rotation", 0) != 0
            or shape.get("attributes")
            or shape.get("elements")
            or shape.get("outside")
            or not 0 <= shape["frame"] < frames
        ):
            raise ValueError("Use unrotated masks without custom attributes.")
        by_label.setdefault(labels[shape["label_id"]], {}).setdefault(shape["frame"], []).append(
            shape
        )
    tracks = []
    runs = 0
    for label, by_frame in sorted(by_label.items()):
        keys: list[MaskKeyframe] = []
        shown: MaskKeyframe | None = None
        last = -1
        for frame in sorted(by_frame):
            parts = []
            for shape in by_frame[frame]:
                values = [int(value) for value in shape["points"]]
                if values != shape["points"] or len(values) < 5:
                    raise ValueError("A mask is runs of whole pixels and its rectangle.")
                left, top, right, bottom = values[-4:]
                if right < left or bottom < top or sum(values[:-4]) == values[0]:
                    # CVAT keeps a shape whose pixels were all erased; it shows nothing.
                    continue
                parts.append(
                    MaskKeyframe(
                        frame=frame,
                        left=left,
                        top=top,
                        width=right - left + 1,
                        height=bottom - top + 1,
                        rle=values[:-4],
                        occluded=bool(shape.get("occluded")),
                    )
                )
            if not parts:
                continue
            left = min(part.left for part in parts)
            top = min(part.top for part in parts)
            pixels = np.zeros(
                (
                    max(part.top + part.height for part in parts) - top,
                    max(part.left + part.width for part in parts) - left,
                ),
                dtype=bool,
            )
            for part in parts:
                pixels[
                    part.top - top : part.top - top + part.height,
                    part.left - left : part.left - left + part.width,
                ] |= mask_array(part)
            key = mask_keyframe(
                pixels, frame, left=left, top=top, occluded=any(part.occluded for part in parts)
            )
            if shown and frame > last + 1:
                keys.append(shown.model_copy(update={"frame": last + 1, "outside": True}))
                shown = None
            if shown is None or key != shown.model_copy(update={"frame": frame}):
                keys.append(key)
                shown = key
            last = frame
        if shown and last + 1 < frames:
            keys.append(shown.model_copy(update={"frame": last + 1, "outside": True}))
        if keys:
            tracks.append(
                ObjectTrack(
                    id=identities.get(label, f"{namespace}-mask-{label}"),
                    label_id=label,
                    keyframes=list(keys),
                )
            )
            runs += sum(len(key.rle) for key in keys)
    if runs > MAX_MASK_RUNS:
        raise DomainError(TOO_MANY_MASKS)
    return tracks


def decode_tracks(
    payload: dict[str, Any],
    labels: dict[int, int],
    identities: dict[int, str],
    namespace: str,
    frames: int | None = None,
    masks: dict[int, str] | None = None,
) -> TrackDocument:
    """Reject unsupported edits instead of silently discarding annotation data.

    `frames` is the clip's length and `masks` the mask track each label already has; a
    draft with mask shapes cannot be read without the first.
    """
    try:
        if any(payload.get(kind) for kind in ("tags", "intervals")):
            raise ValueError("Use rectangle or polygon tracks and masks, not tags.")
        shapes = payload.get("shapes") or []
        if shapes and frames is None:
            raise ValueError("Mask shapes need the number of frames of their video.")
        tracks = []
        for track in payload["tracks"]:
            if track.get("elements") or track.get("attributes") or track.get("group"):
                raise ValueError("Track attributes, groups and skeletons are not supported.")
            keys: list[VideoKeyframe] = []
            for shape in track["shapes"]:
                if (
                    shape["type"] not in {"rectangle", "polygon"}
                    or shape.get("rotation", 0) != 0
                    or shape.get("attributes")
                    or shape.get("z_order", 0) != 0
                ):
                    raise ValueError("Use unrotated tracks without custom attributes.")
                key_type = PolygonKeyframe if shape["type"] == "polygon" else TrackKeyframe
                keys.append(
                    key_type(
                        frame=shape["frame"],
                        **{"points" if shape["type"] == "polygon" else "box": shape["points"]},
                        outside=shape["outside"],
                        occluded=shape["occluded"],
                    )
                )
            tracks.append(
                ObjectTrack(
                    id=identities.get(track["id"], f"{namespace}-{track['id']}"),
                    label_id=labels[track["label_id"]],
                    keyframes=keys,
                )
            )
        tracks += decode_masks(shapes, labels, masks or {}, namespace, frames or 0)
        return TrackDocument(tracks=tracks)
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise DomainError(
            "CVAT annotations contain unsupported tracks, labels or geometry. "
            "Use unrotated rectangle or polygon tracks with no groups or custom attributes, "
            "and masks drawn with the brush. Your CVAT draft has been kept."
        ) from exc


class CvatClient:
    def __init__(self, url: str, token: str):
        self.url = validate_url(url)
        self.http = httpx.Client(
            base_url=self.url,
            headers={"Authorization": f"Token {token}"},
            timeout=httpx.Timeout(300, connect=10),
            follow_redirects=False,
        )

    def close(self) -> None:
        self.http.close()

    def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self.http.request(method, path, **kwargs)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError("Expected an object")
            return result
        except (httpx.HTTPError, ValueError) as exc:
            # Remote response bodies/URLs can include credentials or private file paths.
            raise DomainError(
                "CVAT request failed. Check the configured service, token and task access. "
                "Existing CVAT annotations have not been replaced.",
                status=502,
            ) from exc

    def wait_ready(self) -> None:
        # The public version endpoint can respond before OPA has loaded its rules.
        # Probe an authenticated read; never retry a potentially committed task write.
        deadline = time.monotonic() + 60
        while True:
            try:
                response = self.http.get("/api/tasks", params={"page_size": 1}, timeout=5)
                if response.status_code < 500:
                    response.raise_for_status()
                    return
            except httpx.HTTPStatusError as exc:
                raise DomainError("CVAT task access was denied. Check its service token.") from exc
            except httpx.TransportError:
                pass
            if time.monotonic() >= deadline:
                raise DomainError(
                    "CVAT is still starting. Retry opening the viewer shortly.", status=503
                )
            time.sleep(1)

    def create_task(self, name: str, labels: list[Label]) -> int:
        self.wait_ready()
        result = self.request(
            "POST",
            "/api/tasks",
            json={
                "name": name[:256],
                "segment_size": 0,
                "overlap": 0,
                "labels": [
                    {"name": label.name, "color": label.color, "type": "any"}
                    for label in labels
                    if label.id
                ],
            },
        )
        return int(result["id"])

    def upload(self, task_id: int, path: Path, name: str) -> str:
        with path.open("rb") as stream:
            result = self.request(
                "POST",
                f"/api/tasks/{task_id}/data/",
                data={"image_quality": "100", "use_zip_chunks": "true"},
                files={"client_files[0]": (Path(name).name, stream, "application/octet-stream")},
            )
        return str(result["rq_id"])

    def wait(self, request_id: str, pause: Callable[[float | None], None]) -> None:
        """Wait for CVAT to finish a request; `pause` gets how far CVAT says it is."""
        for _ in range(600):
            response = self.request("GET", f"/api/requests/{request_id}")
            if response["status"] == "finished":
                return
            if response["status"] in {"failed", "canceled"}:
                raise DomainError("CVAT could not decode this clip. Check the CVAT import logs.")
            done = response.get("progress")
            # Anything but a fraction is not a progress this page can show.
            if isinstance(done, bool) or not isinstance(done, int | float) or not 0 <= done <= 1:
                done = None
            pause(done)
        raise DomainError("CVAT is still preparing this clip. Retry opening it later.")

    def label_map(self, task_id: int, labels: list[Label]) -> dict[int, int]:
        response = self.request("GET", "/api/labels", params={"task_id": task_id, "page_size": 100})
        by_name = {item["name"]: int(item["id"]) for item in response["results"]}
        try:
            return {label.id: by_name[label.name] for label in labels if label.id}
        except KeyError as exc:
            raise DomainError("CVAT task labels do not match this project.") from exc

    def enable_polygon_labels(self, task_id: int) -> None:
        labels = self.request("GET", "/api/labels", params={"task_id": task_id, "page_size": 100})
        for label in labels["results"]:
            if label.get("type") == "rectangle":
                self.request("PATCH", f"/api/labels/{label['id']}", json={"type": "any"})

    def ensure_labels(self, task_id: int, labels: list[Label]) -> dict[int, int]:
        current = self.request("GET", "/api/labels", params={"task_id": task_id, "page_size": 100})
        names = {item["name"] for item in current["results"]}
        missing = [
            {"name": label.name, "color": label.color, "type": "any"}
            for label in labels
            if label.id and label.name not in names
        ]
        if missing:
            # CVAT appends labels without IDs; it deletes only explicitly deleted labels.
            self.request("PATCH", f"/api/tasks/{task_id}", json={"labels": missing})
        return self.label_map(task_id, labels)

    def check_frames(self, task_id: int, asset: VideoAsset) -> None:
        meta = self.request("GET", f"/api/tasks/{task_id}/data/meta")
        if (
            meta["size"] != asset.frames
            or meta["start_frame"] != 0
            or meta["stop_frame"] != asset.frames - 1
            or meta.get("frame_filter")
            or meta.get("deleted_frames")
            or meta.get("included_frames") is not None
            or not meta["frames"]
            or any(
                frame["width"] != asset.width or frame["height"] != asset.height
                for frame in meta["frames"]
            )
        ):
            raise DomainError("CVAT changed the source frame grid. This task cannot be submitted.")

    def job_id(self, task_id: int) -> int:
        result = self.request("GET", "/api/jobs", params={"task_id": task_id})
        jobs = [j for j in result["results"] if j["type"] == "annotation"]
        if len(jobs) != 1 or result.get("next"):
            raise DomainError("The video editor requires one complete annotation job per clip.")
        return int(jobs[0]["id"])

    def annotations(self, task_id: int) -> dict[str, Any]:
        return self.request("GET", f"/api/tasks/{task_id}/annotations")

    def seed(
        self, task_id: int, document: TrackDocument, labels: dict[int, int], frames: int
    ) -> dict[int, str]:
        payload = self.request(
            "PUT",
            f"/api/tasks/{task_id}/annotations",
            json=encode_tracks(document, labels, frames),
        )
        # CVAT's serializer preserves the submitted track order. A mask track has no CVAT
        # track: it is the mask shapes of its label.
        local = [track for track in document.tracks if not is_mask(track)]
        if len(payload["tracks"]) != len(local):
            raise DomainError("CVAT did not preserve the submitted tracks.")
        return {
            remote["id"]: track.id for remote, track in zip(payload["tracks"], local, strict=True)
        }
