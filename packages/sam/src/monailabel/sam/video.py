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

"""Bounded SAM 2 propagation from tool boxes or masks on source frames."""

import io
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage
from PIL import ImageDraw

from monailabel.core import gpu
from monailabel.core.cancellation import turn
from monailabel.core.errors import DomainError
from monailabel.core.ports import Progress, VideoTrackingResult
from monailabel.core.video import (
    PolygonKeyframe,
    TrackingLoss,
    TrackingMonitor,
    TrackKeyframe,
    VideoKeyframe,
)
from monailabel.providers.video_geometry import mask_png, polygon_from_mask
from monailabel.sam.runtime import _LOCK, WAIT, _network

# SAM 2 predicts on every frame whether the object is visible and blanks the mask when that
# logit is not positive. On synthetic clips with known visibility, SAM 2.1 (Hiera tiny) scored
# tracked frames 0.4 to 7.9 and frames without a mask -1.2 to -7.1, so the model's own
# boundary separates them and no stricter value is needed.
OBJECT_SCORE_THRESHOLD = 0.0
# Frames decoded and propagated together. Longer than the tracking patience, so a chunk
# restarted at the last frame with the target always reaches new frames.
CHUNK_FRAMES = 64


class SamVideoTracker:
    def track(
        self,
        source: Path,
        width: int,
        height: int,
        seed: VideoKeyframe,
        frame_count: int,
        progress: Progress,
        output: str = "box",
        seed_mask: bytes | None = None,
    ) -> VideoTrackingResult:
        device = str(gpu.device())
        result: list[VideoKeyframe] = []
        masks: dict[int, bytes] = {}
        complex_frames = 0
        points_total = 0
        carry = None
        if seed_mask:
            with PILImage.open(io.BytesIO(seed_mask)) as seed_image:
                if seed_image.size != (width, height):
                    raise DomainError("Seed mask dimensions do not match the source frame.")
                carry = np.asarray(seed_image.convert("L")) > 0
        elif isinstance(seed, PolygonKeyframe):
            image = PILImage.new("L", (width, height), 0)
            ImageDraw.Draw(image).polygon(
                list(zip(seed.points[::2], seed.points[1::2], strict=True)), fill=1
            )
            carry = np.asarray(image) > 0
        monitor = TrackingMonitor()
        # Frames since the target was last seen; they become outside keyframes if it returns.
        missed: list[int] = []
        with turn(_LOCK, WAIT), torch.inference_mode():
            progress(0.01)
            network = _network("sam2", True, device)
            size = network.image_size
            mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
            last: VideoKeyframe = seed
            end = seed.frame + frame_count
            # The last frame with the target starts each chunk and carries its exact mask,
            # so an absence at a chunk boundary cannot seed the next chunk with nothing.
            chunk_start = seed.frame
            pending = seed.frame
            while pending < end and not monitor.lost:
                first = chunk_start
                count = min(CHUNK_FRAMES, end - first)
                frames = torch.empty((count, 3, size, size), dtype=torch.float32)
                command = [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-fflags",
                    "+genpts",
                    # Match import probing: a crafted container must not open other inputs.
                    "-protocol_whitelist",
                    "file,pipe",
                    "-format_whitelist",
                    "mov,matroska,webm,avi",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"select=between(n\\,{first}\\,{first + count - 1}),scale={size}:{size}",
                    "-frames:v",
                    str(count),
                    "-fps_mode",
                    "passthrough",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "pipe:1",
                ]
                with subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
                ) as process:
                    try:
                        assert process.stdout is not None
                        for index in range(count):
                            raw = process.stdout.read(size * size * 3)
                            if len(raw) != size * size * 3:
                                raise DomainError(
                                    "Could not decode the requested source video frames."
                                )
                            pixels = (
                                np.frombuffer(raw, dtype=np.uint8).reshape(size, size, 3).copy()
                            )
                            frames[index] = (
                                torch.from_numpy(pixels).permute(2, 0, 1) / 255 - mean
                            ) / std
                            progress(0.01 + 0.98 * (pending - seed.frame) / frame_count)
                        if process.wait(timeout=30):
                            raise DomainError("Could not decode the requested source video frames.")
                    finally:
                        if process.poll() is None:
                            process.kill()
                precision = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if device.startswith("cuda") and torch.cuda.is_bf16_supported()
                    else nullcontext()
                )
                with precision:
                    # Tracking state stays on the device: the runtime reads its CPU copies
                    # before their asynchronous transfer completes, which now and then turns
                    # a frame's mask into an empty one and loses the object. A chunk's state
                    # is small.
                    state = network.init_state(
                        frames, height, width, offload_video_to_cpu=True, offload_state_to_cpu=False
                    )
                    try:
                        if carry is not None:
                            network.add_new_mask(state, frame_idx=0, obj_id=1, mask=carry)
                        else:
                            network.add_new_points_or_box(
                                state,
                                frame_idx=0,
                                obj_id=1,
                                box=np.asarray(seed.box, dtype=np.float32),
                            )
                        for index, _, logits in network.propagate_in_video(
                            state, start_frame_idx=0
                        ):
                            number = first + index
                            if number < pending:
                                continue
                            pending = number + 1
                            binary = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)
                            if number == seed.frame:
                                # Keep a supplied segmentation exact on the first frame.
                                if carry is not None:
                                    binary = carry.astype(np.uint8)
                                if binary.any():
                                    monitor.observe(int(binary.sum()))
                            else:
                                outputs = state["output_dict"]
                                score = float(
                                    outputs["non_cond_frame_outputs"][index]["object_score_logits"]
                                    .float()
                                    .max()
                                )
                                visible = score > OBJECT_SCORE_THRESHOLD
                                if monitor.observe(int(binary.sum()) if visible else 0):
                                    missed.append(number)
                                    progress(0.01 + 0.98 * (pending - seed.frame) / frame_count)
                                    if monitor.lost:
                                        break
                                    continue
                            ys, xs = np.where(binary)
                            if len(xs):
                                carry, chunk_start = binary > 0, number
                            key: VideoKeyframe
                            if output == "polygon":
                                if len(xs):
                                    outline, complex_shape = polygon_from_mask(
                                        binary, number, seed.occluded
                                    )
                                    complex_frames += complex_shape
                                    key = outline
                                else:
                                    raise DomainError(
                                        "SAM 2 could not segment the starting tool. Refine the box."
                                    )
                                if number == seed.frame and isinstance(seed, PolygonKeyframe):
                                    key = seed
                            else:
                                key = TrackKeyframe(
                                    frame=number,
                                    box=(
                                        [
                                            float(xs.min()),
                                            float(ys.min()),
                                            float(xs.max() + 1),
                                            float(ys.max() + 1),
                                        ]
                                        if len(xs)
                                        else last.box
                                    ),
                                    occluded=seed.occluded,
                                )
                                if number == seed.frame and isinstance(seed, TrackKeyframe):
                                    key = seed
                            # The target is back: the frames it was missing held no object.
                            for frame in missed:
                                gap = last.model_copy(update={"frame": frame, "outside": True})
                                result.append(gap)
                                if output == "polygon":
                                    assert isinstance(gap, PolygonKeyframe)
                                    masks[frame] = mask_png(np.zeros_like(binary))
                                    points_total += len(gap.points)
                            missed.clear()
                            if isinstance(key, PolygonKeyframe):
                                masks[number] = mask_png(binary)
                                points_total += len(key.points)
                                if points_total > 1_000_000:
                                    raise DomainError(
                                        "Polygon proposal exceeds the geometry limit. "
                                        "Use a shorter frame range."
                                    )
                            last = key
                            result.append(key)
                            progress(0.01 + 0.98 * (pending - seed.frame) / frame_count)
                    finally:
                        network.reset_state(state)
        warnings = (
            [
                ("1 frame contains" if complex_frames == 1 else f"{complex_frames} frames contain")
                + " holes or disconnected regions. Polygons show the largest outer outline; "
                "download the original masks for all pixels."
            ]
            if complex_frames
            else []
        )
        # Still missing after the patience window, or when the requested frames ran out.
        loss = (
            TrackingLoss(frame=missed[0], reason=monitor.reason or "absent", stop=end)
            if missed
            else None
        )
        return VideoTrackingResult(result, masks, warnings, loss)
