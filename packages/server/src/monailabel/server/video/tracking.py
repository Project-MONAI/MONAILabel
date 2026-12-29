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

"""Revision-bound proposals; inference never writes a CVAT draft."""

import io
import json
import subprocess
import zipfile

import numpy as np
from PIL import Image as PILImage
from pydantic import ValidationError

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import Job, ModelRecord, Project
from monailabel.core.ports import ToolDetector, VideoTracker, VideoTrackingResult
from monailabel.core.video import (
    MASK_NEEDED,
    MAX_MASK_RUNS,
    TRACKING_PATIENCE,
    LossReason,
    MaskKeyframe,
    PolygonKeyframe,
    TrackingLoss,
    TrackKeyframe,
    VideoAsset,
    VideoDetectionProvenance,
    VideoFindTrackingRequest,
    VideoInteractiveRequest,
    VideoKeyframe,
    VideoMetadata,
    VideoTrackingProposal,
    VideoTrackingRequest,
    mask_array,
    mask_keyframe,
    mask_pixels,
)
from monailabel.providers.sam import MODELS, propagation_refusal
from monailabel.providers.tool_detection import RemoteToolDetector
from monailabel.providers.video_geometry import (
    box_from_mask,
    mask_png,
    outline_loss,
    polygon_from_mask,
)
from monailabel.providers.vision import VISION_PROVIDERS
from monailabel.server.jobs import JobContext, Jobs, Outcome
from monailabel.server.models import Models
from monailabel.server.storage import Artifacts, Store
from monailabel.server.video.models import VideoEditor

LOSS_REASONS: dict[LossReason, str] = {
    "absent": "it is hidden or has left the view",
    "collapsed": "its mask shrank to almost nothing",
    "expanded": "its mask jumped onto a much larger region",
}


SHAPES: dict[str, type[VideoKeyframe]] = {
    "box": TrackKeyframe,
    "polygon": PolygonKeyframe,
    "mask": MaskKeyframe,
}


def as_masks(
    keyframes: list[VideoKeyframe], masks: dict[int, bytes], always: bool
) -> tuple[list[VideoKeyframe], int] | None:
    """The result as pixel masks, and on how many frames a polygon would not show it.

    Nothing when the result can stay as it is: a polygon result is turned into masks only
    when one of its frames needs one, and a result without stored masks cannot be.
    """
    converted: list[VideoKeyframe] = []
    needing = 0
    try:
        for key in keyframes:
            if key.outside:
                # An outside keyframe repeats the mask it ends, as a polygon's does.
                converted.append(
                    converted[-1].model_copy(update={"frame": key.frame, "outside": True})
                )
                continue
            if isinstance(key, MaskKeyframe):
                converted.append(key)
                continue
            with PILImage.open(io.BytesIO(masks[key.frame])) as image:
                pixels = np.asarray(image.convert("L")) > 0
            needing += outline_loss(pixels.astype(np.uint8)) > MASK_NEEDED
            converted.append(mask_keyframe(pixels, key.frame, occluded=key.occluded))
    except (KeyError, IndexError, OSError):
        # No stored mask for a frame, or one that is not an image: nothing to turn into masks.
        # A request for masks is then refused where the result's shape is checked.
        return None
    except (ValueError, ValidationError) as exc:
        if not always:
            return None
        raise DomainError(
            "A tracked mask is too detailed to keep as a pixel mask. "
            "Track a shorter range or correct the starting mask."
        ) from exc
    if not always and not needing:
        return None
    if sum(len(key.rle) for key in converted if isinstance(key, MaskKeyframe)) > MAX_MASK_RUNS // 2:
        raise DomainError("Mask proposal exceeds the geometry limit. Use a shorter frame range.")
    return converted, needing


def range_refusal(model: ModelRecord) -> str | None:
    """Why this model cannot track a range of frames, when it is a fine-tuned version.

    Tracking runs the base model; a request naming a fine-tuned version is refused
    instead of being answered by other weights. The editor page shows the same sentence
    in place of the control.
    """
    if model.state_key and model.provider in MODELS:
        return propagation_refusal(model.provider, model.name)
    return None


class VideoTracking:
    def __init__(self, store: Store, artifacts: Artifacts, jobs: Jobs, models: Models):
        self.store, self.artifacts, self.jobs = store, artifacts, jobs
        self.models = models
        # A replacement for the built-in SAM 2.1 tracker, which runs when there is none.
        self.provider: VideoTracker | None = None
        self.detector: ToolDetector = RemoteToolDetector(models.credentials)

    def supports(self, model: ModelRecord) -> bool:
        return (
            not self.models.requires_3d(model)
            and not self.models.requires_spatial(model)
            and (model.provider in self.models.providers or model.provider == "monai-unet")
        )

    def validate(
        self,
        video_id: str,
        request: VideoTrackingRequest | VideoFindTrackingRequest | VideoInteractiveRequest,
    ) -> VideoAsset:
        asset = self.store.get(VideoAsset, video_id)
        editor = self.store.get(VideoEditor, request.editor_id)
        if editor.asset_id != asset.id or editor.project_id != asset.project_id or not editor.ready:
            raise DomainError("Choose a ready CVAT editor for this video.")
        if (
            asset.revision != request.base_revision
            or editor.base_revision != asset.revision
            or editor.submitted_annotation_id
        ):
            raise Conflict(
                "This video revision changed. Reload before tracking; your CVAT draft is preserved."
            )
        if request.label_id not in editor.label_map or request.label_id not in {
            label.id for label in self.store.get(Project, asset.project_id).labels
        }:
            raise DomainError("Choose an instrument label in this project.")
        frame = request.seed.frame if isinstance(request, VideoTrackingRequest) else request.frame
        if frame + request.frame_count > asset.frames:
            raise DomainError("Choose a visible tool and a tracking range within the clip.")
        if isinstance(request, VideoTrackingRequest):
            if request.seed.outside:
                raise DomainError("Choose a visible tool to track.")
            if request.seed.box[2] > asset.width or request.seed.box[3] > asset.height:
                raise DomainError("The tool annotation extends beyond the source image.")
        return asset

    def frame(self, asset: VideoAsset, frame: int) -> np.ndarray:
        try:
            decoded = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-fflags",
                    "+genpts",
                    # Match probe_video: a crafted container must not open other inputs.
                    "-protocol_whitelist",
                    "file,pipe",
                    "-format_whitelist",
                    "mov,matroska,webm,avi",
                    "-i",
                    str(self.artifacts.path(asset.source_key)),
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"select=eq(n\\,{frame})",
                    "-frames:v",
                    "1",
                    "-fps_mode",
                    "passthrough",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
                timeout=120,
            )
            return np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(
                asset.height, asset.width, 3
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise DomainError("Could not decode the selected source video frame.") from exc

    def interactive(self, video_id: str, request: VideoInteractiveRequest) -> Job:
        asset = self.validate(video_id, request)
        model = self.models.get(asset.project_id, request.model_id)
        spec = model.interaction
        scope = "frame" if request.frame_count == 1 else "range"
        if scope == "range" and (refusal := range_refusal(model)):
            raise DomainError(refusal)
        if spec is None or scope not in spec.video_scopes:
            raise DomainError("Choose an interactive model supporting this video scope.")
        spatial = request.spatial_prompt
        coordinates = [p.coordinates for p in spatial.points] + (spatial.box or [])
        if any(len(p) != 2 or p[0] >= asset.height or p[1] >= asset.width for p in coordinates):
            raise DomainError("Move or clear hints outside the source video frame.")
        kinds = {"positive_point" if p.positive else "negative_point" for p in spatial.points}
        if spatial.box:
            if any(a >= b for a, b in zip(*spatial.box, strict=True)):
                raise DomainError("Draw a box with nonzero width and height.")
            kinds.add("box")
        if not kinds <= spec.inputs.keys():
            raise DomainError("The selected model does not support these input types.")

        def run(context: JobContext) -> Outcome:
            self.validate(video_id, request)
            self.models.get(asset.project_id, model.id)
            image = self.frame(asset, request.frame).astype(np.float32) / np.float32(255)
            prediction = self.models.spatial_provider(model).predict_prompted(
                image,
                request.label_id,
                model,
                spatial,
                None,
                False,
                lambda value: context.progress(
                    0.05 + value * 0.2, "Segmenting the prompted video frame."
                ),
            )
            context.check_cancelled()
            mask = np.asarray(prediction.mask)
            if mask.shape != (asset.height, asset.width) or not set(np.unique(mask)) <= {
                0,
                request.label_id,
            }:
                raise DomainError("The model returned invalid source-frame segmentation.")
            binary = (mask == request.label_id).astype(np.uint8)
            if not binary.any():
                raise DomainError("No object was segmented. Adjust the points or box and retry.")
            seed: VideoKeyframe
            warnings = []
            if request.output == "mask":
                try:
                    seed = mask_keyframe(binary.astype(bool), request.frame)
                except (ValueError, ValidationError) as exc:
                    raise DomainError(
                        "The segmented mask is too detailed to keep as a pixel mask. "
                        "Adjust the points or box and retry."
                    ) from exc
            else:
                seed, complex_shape = polygon_from_mask(binary, request.frame)
                if complex_shape:
                    warnings = [
                        "The mask has holes or disconnected regions; its editable polygon shows "
                        "the largest outer outline. Original masks are retained."
                    ]
            tracking = VideoTrackingRequest(
                editor_id=request.editor_id,
                base_revision=request.base_revision,
                client_id=request.client_id,
                label_id=request.label_id,
                seed=seed,
                output=request.output,
                frame_count=request.frame_count,
                spatial_prompt=spatial,
                draft_signature=request.draft_signature,
            )
            provenance = VideoDetectionProvenance(
                model_id=model.id,
                model_name=model.name,
                model_version=model.version,
                provider=model.provider,
                remote_model="",
                prompt="Viewer points and box",
            )
            return self.run(asset, tracking, context, provenance, mask_png(binary), warnings)

        return self.jobs.submit(
            "video_interactive",
            asset.project_id,
            {"asset_id": asset.id, **request.model_dump(mode="json")},
            run,
        )

    def start(self, video_id: str, request: VideoTrackingRequest) -> Job:
        if request.client_id is None:
            raise DomainError("Select a rectangle or polygon track, or ask to locate a tool.")
        asset = self.validate(video_id, request)
        return self.jobs.submit(
            "video_tracking",
            asset.project_id,
            {"asset_id": asset.id, **request.model_dump(mode="json")},
            lambda context: self.run(asset, request, context),
        )

    def find(self, video_id: str, request: VideoFindTrackingRequest) -> Job:
        asset = self.validate(video_id, request)
        model = self.models.get(asset.project_id, request.model_id)
        if not self.supports(model):
            raise DomainError(
                "Choose a configured 2D annotation model to locate or segment the tool."
            )

        def run(context: JobContext) -> Outcome:
            self.validate(video_id, request)
            self.models.get(asset.project_id, model.id)
            context.progress(
                0.01, f"Annotating the tool with {model.name} on source frame {request.frame}."
            )
            image = self.frame(asset, request.frame)
            project = self.store.get(Project, asset.project_id)
            label = next(label for label in project.labels if label.id == request.label_id)
            image_float = image.astype(np.float32) / np.float32(255)
            seed: VideoKeyframe | None
            seed_mask = None
            seed_warnings: list[str] = []
            if request.output == "box" and model.provider in VISION_PROVIDERS:
                # Counted before it leaves, like every image sent to a hosted model.
                if self.models.hosted.ready(model, named=True):
                    self.models.hosted.sending(model, "locate", 1, [label.id])
                detection = self.detector.locate(image_float, label, request.prompt, model)
                box = detection.box
                reason = (
                    "could not locate the tool"
                    if detection.status == "not_found"
                    else "found multiple possible tools"
                )
                seed = TrackKeyframe(frame=request.frame, box=box) if box else None
            else:
                if label.id not in self.models.supported_labels(project, model):
                    raise DomainError("The chosen model does not support this tool label.")
                selected_model = self.models.for_labels(model, [label.id])
                mask = self.models.predict(
                    project,
                    selected_model,
                    image_float,
                    "Segment only one visible instance of " + label.name + ". "
                    "Exclude surrounding tissue, image borders and overlays. "
                    "Return no segmentation if absent or ambiguous. " + request.prompt,
                )
                binary = (mask == label.id).astype(np.uint8)
                if not binary.any():
                    seed = None
                elif request.output == "polygon":
                    outline, complex_shape = polygon_from_mask(binary, request.frame)
                    seed = outline
                    seed_mask = mask_png(binary)
                    if complex_shape:
                        seed_warnings.append(
                            "The starting segmentation has holes or disconnected regions; "
                            "its polygon shows the largest outer outline. "
                            "Original masks are retained."
                        )
                else:
                    seed = box_from_mask(binary, request.frame)
                reason = "could not segment a visible tool"
            if seed is None:
                raise DomainError(
                    f"{model.name} {reason}. Choose another frame, describe one tool precisely, "
                    "or draw a starting box or polygon. No track was created."
                )
            tracking = VideoTrackingRequest(
                editor_id=request.editor_id,
                base_revision=request.base_revision,
                client_id=request.client_id,
                label_id=request.label_id,
                seed=seed,
                output=request.output,
                frame_count=request.frame_count,
                draft_signature=request.draft_signature,
            )
            self.validate(video_id, tracking)
            provenance = VideoDetectionProvenance(
                model_id=model.id,
                model_name=model.name,
                model_version=model.version,
                provider=model.provider,
                remote_model=str(model.config.get("model", "")),
                prompt=request.prompt,
            )
            return self.run(asset, tracking, context, provenance, seed_mask, seed_warnings)

        return self.jobs.submit(
            "video_find_tracking",
            asset.project_id,
            {"asset_id": asset.id, **request.model_dump(mode="json")},
            run,
        )

    def run(
        self,
        asset: VideoAsset,
        request: VideoTrackingRequest,
        context: JobContext,
        detection: VideoDetectionProvenance | None = None,
        seed_mask: bytes | None = None,
        seed_warnings: list[str] | None = None,
    ) -> Outcome:
        annotation_only = request.frame_count == 1 and isinstance(
            request.seed, SHAPES[request.output]
        )
        if isinstance(request.seed, MaskKeyframe) and seed_mask is None:
            seed_mask = mask_png(
                mask_pixels(request.seed, asset.width, asset.height).astype(np.uint8)
            )
        if annotation_only:
            context.progress(0.95, "Preparing the single-frame annotation proposal.")
            result = VideoTrackingResult(
                [request.seed], {request.seed.frame: seed_mask} if seed_mask else {}, []
            )
        else:
            tracker = self.provider
            status = "Tracking the selected tool with SAM 2.1."
            if tracker is None:
                # The built-in tracker fetches its weights once. A look at the disk says
                # whether this is the run that does, and starts no download.
                from monailabel.sam.weights import cached

                if not cached("sam2"):
                    status += " This run downloads the model weights first."
            context.progress(0.01, status)
            if tracker is None:
                from monailabel.sam.video import SamVideoTracker

                tracker = SamVideoTracker()
            result = tracker.track(
                self.artifacts.path(asset.source_key),
                asset.width,
                asset.height,
                request.seed,
                request.frame_count,
                context.progress,
                # A tracker draws outlines; its stored masks become the pixel masks below.
                "polygon" if request.output == "mask" else request.output,
                seed_mask,
            )
        keyframes = list(result.keyframes)
        masks = result.masks
        self.validate(asset.id, request)
        start, stop = request.seed.frame, request.seed.frame + request.frame_count
        reason: LossReason | None = result.loss.reason if result.loss else None
        if result.loss is None:
            # A tracker without a signal of its own reports absence as outside keyframes;
            # the same patience then decides whether the object came back or the track ends.
            seen = missing = 0
            for key in keyframes:
                seen += 1
                missing = missing + 1 if key.outside else 0
                if missing >= TRACKING_PATIENCE:
                    break
            if missing:
                keyframes, reason = keyframes[: seen - missing], "absent"
        frames = [key.frame for key in keyframes]
        if reason and not frames:
            raise DomainError(
                "The tracker did not find the tool on the starting frame. "
                "Correct its box or polygon and track again. No track was changed."
            )
        count = len(frames)
        valid = frames == list(range(start, start + count)) and (
            count == request.frame_count
            if reason is None
            # A lost track ends inside the requested frames, on a frame with the target.
            else count < request.frame_count
            and not keyframes[-1].outside
            and (result.loss is None or result.loss.frame == start + count)
        )
        if not valid or any(k.box[2] > asset.width or k.box[3] > asset.height for k in keyframes):
            raise DomainError("The tracker returned invalid source-frame geometry.")
        loss = None
        lost: list[str] = []
        if reason:
            metadata = VideoMetadata.model_validate_json(self.artifacts.read(asset.metadata_key))
            loss = TrackingLoss(
                frame=start + count,
                reason=reason,
                stop=stop,
                time=metadata.timestamps[start + count],
            )
            masks = {frame: content for frame, content in masks.items() if frame < loss.frame}
            # CVAT holds a shape until an outside keyframe: this one ends the track on the
            # last frame with the target, so no later frame shows geometry nobody produced.
            keyframes.append(
                keyframes[-1].model_copy(update={"frame": loss.frame, "outside": True})
            )
            lost = [
                f"Tracking lost the target at frame {loss.frame} ({loss.time:.2f} s): "
                f"{LOSS_REASONS[reason]}. The track ends at frame {loss.frame - 1} and frames "
                f"{loss.frame}–{stop - 1} were not tracked. Go to a later frame where the target "
                "is visible, choose Continue here, correct its shape, and track again."
            ]
        notes = result.warnings or seed_warnings or []
        output = request.output
        if output != "box" and (turned := as_masks(keyframes, masks, output == "mask")):
            keyframes, needing = turned
            if isinstance(seed := request.seed, MaskKeyframe):
                # The frame a person brushed keeps their pixels, as a seed outline is kept.
                own = mask_keyframe(
                    mask_array(seed),
                    seed.frame,
                    left=seed.left,
                    top=seed.top,
                    occluded=seed.occluded,
                )
                keyframes = [
                    own if key.frame == seed.frame and not key.outside else key for key in keyframes
                ]
            # Masks keep every pixel: what a tracker says about its outlines does not apply.
            notes = []
            if output == "polygon":
                notes = [
                    ("1 frame has" if needing == 1 else f"{needing} frames have")
                    + " holes or several parts that an outline cannot show, so the result is a "
                    "pixel mask on every frame. Correct it with CVAT's brush and eraser."
                    + (
                        " The selected polygon track was not changed."
                        if request.client_id is not None
                        and isinstance(request.seed, PolygonKeyframe)
                        else ""
                    )
                ]
            output = "mask"
            if lost:
                # A mask has no track to continue: its label takes the next mask drawn.
                lost = [
                    lost[0].replace(
                        "choose Continue here, correct its shape, and track again.",
                        "draw its mask there with the brush, select it, and track again.",
                    )
                ]
        spec = MODELS["sam2"]
        if any(not isinstance(key, SHAPES[output]) for key in keyframes):
            raise DomainError("The tracker returned the wrong annotation shape.")
        if not isinstance(request.seed, SHAPES[output]):
            # Changing shape adds a new object, preserving the selected native one.
            request = request.model_copy(update={"client_id": None})
        request = request.model_copy(update={"output": output})
        masks_key = None
        if masks:
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr(
                    "metadata.json",
                    json.dumps(
                        {
                            "width": asset.width,
                            "height": asset.height,
                            "frames": sorted(masks),
                            "source_frame_numbers": True,
                        }
                    ),
                )
                for frame, content in masks.items():
                    bundle.writestr(f"{frame:06d}.png", content)
            masks_key = self.artifacts.put(archive.getvalue())
        proposal = VideoTrackingProposal(
            project_id=asset.project_id,
            asset_id=asset.id,
            request=request,
            keyframes=keyframes,
            provider=(detection.provider if detection else "manual") if annotation_only else "sam2",
            model_revision=None if annotation_only else spec.revision,
            model_checksum=None if annotation_only else spec.checksum,
            detection=detection,
            masks_key=masks_key,
            # A tracker given the starting segmentation counts its frame among those it
            # reports on, so the note about that frame alone is for a run without one.
            warnings=lost + notes,
            loss=loss,
        )
        return Outcome(
            result={
                "video_proposal_id": proposal.id,
                **({"tracking_loss": loss.model_dump(mode="json")} if loss else {}),
            },
            records=[proposal],
        )
