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

"""Local image segmentation and bidirectional medical slice propagation.

The upstream runtime is isolated here. Coordinates and returned masks
always refer to the original array; no evaluation labels enter inference.

A project version fine-tuned from a base stores only its trained tensors. It is
served by overlaying them on a fresh copy of the pinned base, which is never written.
"""

import io
import json
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import nullcontext
from functools import cache
from importlib.resources import files
from threading import Lock
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image as PILImage
from pydantic import JsonValue
from sam2.sam2_image_predictor import SAM2ImagePredictor

from monailabel.core import gpu
from monailabel.core.cancellation import turn
from monailabel.core.errors import DomainError
from monailabel.core.models import ModelRecord, SliceScope, SpatialPrompt
from monailabel.core.ports import BinaryArtifacts, Image, Prediction, Progress
from monailabel.providers.sam import MODELS, propagation_refusal
from monailabel.sam.weights import weights

_LOCK = Lock()
# Shown on a request queued behind another one; tracking a long video holds the runtime longest.
WAIT = (
    "Waiting for another SAM 2.1 or MedSAM2 request to finish, such as video tracking. "
    "They run one at a time."
)
# Fine-tuning changes only these modules. The image encoder and the memory modules
# used for propagation stay the pinned base.
TRAINED = ("sam_mask_decoder.", "sam_prompt_encoder.")
DELTA_FORMAT = "sam-delta-v1"
# Fine-tuned networks kept on the device, most recently used last. Guarded by _LOCK.
_DERIVED: OrderedDict[tuple[str, str, str], Any] = OrderedDict()
_DERIVED_LIMIT = 2
# Volumes of up to this many slices keep their tracking state on the device. A slice
# takes about 0.19 MiB at MedSAM2's input size and 0.75 MiB at SAM 2.1's.
DEVICE_STATE_SLICES = 1024


def base(provider: str, video: bool = False) -> Any:
    """A new network on the CPU holding the pinned base weights."""
    config = OmegaConf.load(str(files(__package__).joinpath(f"resources/{provider}.yaml")))
    if video:
        config.model._target_ = "sam2.sam2_video_predictor_npz.SAM2VideoPredictorNPZ"
    model = instantiate(config.model, _recursive_=True)
    model.load_state_dict(
        torch.load(weights(provider), map_location="cpu", weights_only=True)["model"]
    )
    return model.eval()


@cache
def _network(provider: str, video: bool, device: str) -> Any:
    return base(provider, video).to(device)


def trained_tensors(network: Any) -> dict[str, torch.Tensor]:
    return {name: value for name, value in network.state_dict().items() if name.startswith(TRAINED)}


def load_delta(
    network: Any, provider: str, state: Mapping[str, JsonValue], artifacts: BinaryArtifacts
) -> dict[str, Any]:
    """Overlay a version's trained tensors on a network that holds the base weights.

    A checkpoint is project data and is not trusted: only tensors are unpickled, and
    they must be exactly the trained tensors of the base this installation pins.
    """
    spec = MODELS[provider]
    if state.get("format") != DELTA_FORMAT or state.get("provider") != provider:
        raise DomainError(f"This checkpoint is not a fine-tuned {spec.name} version.")
    if state.get("base_sha256") != spec.checksum or state.get("base_revision") != spec.revision:
        raise DomainError(
            f"This version was fine-tuned from different {spec.name} base weights than "
            "this installation uses. Fine-tune the current base model again."
        )
    key = state.get("checkpoint_key")
    if not isinstance(key, str):
        raise DomainError("This fine-tuned version has no saved weights.")
    try:
        saved = torch.load(io.BytesIO(artifacts.read(key)), map_location="cpu", weights_only=True)
    except DomainError:
        raise
    except Exception as error:
        raise DomainError("The fine-tuned weights could not be read safely.") from error
    checkpoint: dict[str, Any] = saved if isinstance(saved, dict) else {}
    values = checkpoint.get("weights")
    expected = trained_tensors(network)
    if not isinstance(values, dict) or set(values) != set(expected):
        raise DomainError("The fine-tuned weights do not match this model's trained modules.")
    for name, value in values.items():
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != expected[name].shape
            or value.dtype != expected[name].dtype
        ):
            raise DomainError(f"The fine-tuned weights have an unexpected tensor for {name}.")
    network.load_state_dict(values, strict=False)
    return checkpoint


def _derived(model: ModelRecord, device: str, artifacts: BinaryArtifacts | None) -> Any:
    key = (model.provider, str(model.state_key), device)
    if key not in _DERIVED:
        if artifacts is None:
            # Answering with the base model would misreport which weights produced the mask.
            raise DomainError(f"{model.name} needs this workspace's storage to load its weights.")
        try:
            state = json.loads(artifacts.read(key[1]))
        except ValueError as error:
            raise DomainError(f"{model.name} has an unreadable training record.") from error
        if not isinstance(state, dict):
            raise DomainError(f"{model.name} has an unreadable training record.")
        network = base(model.provider)
        load_delta(network, model.provider, state, artifacts)
        _DERIVED[key] = network.to(device)
        while len(_DERIVED) > _DERIVED_LIMIT:
            _DERIVED.popitem(last=False)
    _DERIVED.move_to_end(key)
    return _DERIVED[key]


def _rgb(image: Image) -> np.ndarray[Any, np.dtype[np.uint8]]:
    pixels = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    return np.repeat(pixels, 3, axis=-1) if pixels.shape[-1] == 1 else pixels


def _hints(spatial: SpatialPrompt, axes: list[int]) -> tuple[Any, Any, Any]:
    # SAM uses x/y, whereas source image arrays use row/column.
    points = np.array(
        [[p.coordinates[axes[1]], p.coordinates[axes[0]]] for p in spatial.points], dtype=np.float32
    )
    labels = np.array([int(p.positive) for p in spatial.points], dtype=np.int32)
    box = (
        np.array([[p[axes[1]], p[axes[0]]] for p in spatial.box], dtype=np.float32).reshape(4)
        if spatial.box
        else None
    )
    return points if len(points) else None, labels if len(points) else None, box


class SamSegmenter:
    def __init__(self, artifacts: BinaryArtifacts | None = None):
        self.artifacts = artifacts

    def predict_prompted(
        self,
        image: Image,
        label_id: int,
        model: ModelRecord,
        spatial: SpatialPrompt,
        plane: SliceScope | None,
        full_volume: bool,
        progress: Progress,
    ) -> Prediction:
        if model.state_key and full_volume:
            # Propagation uses memory modules that fine-tuning leaves at the base, and it
            # was not trained with the new decoder. Refuse instead of substituting the base.
            raise DomainError(propagation_refusal(model.provider, model.name))
        device = str(gpu.device())
        # One inference at a time; predictors contain mutable image/video state.
        with turn(_LOCK, WAIT), torch.inference_mode():
            progress(0.02)
            network = (
                _derived(model, device, self.artifacts)
                if model.state_key
                else _network(model.provider, full_volume, device)
            )
            progress(0.08)
            precision = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device.startswith("cuda") and torch.cuda.is_bf16_supported()
                else nullcontext()
            )
            with precision:
                if plane:
                    assert plane.window is not None
                    low, high = plane.window
                    pixels = np.clip((image - low) / (high - low), 0, 1)
                    axes = [axis for axis in range(3) if axis != plane.axis]
                else:
                    pixels, axes = image, [0, 1]
                points, labels, box = _hints(spatial, axes)
                if full_volume:
                    assert plane is not None
                    result = self._volume(network, pixels, plane, points, labels, box, progress)
                else:
                    selected = np.take(pixels, plane.index, axis=plane.axis) if plane else pixels
                    predictor = SAM2ImagePredictor(network)
                    predictor.set_image(_rgb(selected))
                    masks, scores, _ = predictor.predict(
                        point_coords=points,
                        point_labels=labels,
                        box=box,
                        multimask_output=box is None,
                    )
                    binary = masks[int(np.argmax(scores))].astype(bool)
                    result = np.zeros(image.shape[:-1], dtype=bool)
                    region: list[slice | int] = [slice(None)] * result.ndim
                    if plane:
                        region[plane.axis] = plane.index
                    result[tuple(region)] = binary
                progress(1)
                return Prediction(np.asarray(result * label_id, dtype=np.uint8))

    @staticmethod
    def _volume(
        network: Any,
        image: Image,
        plane: SliceScope,
        points: Any,
        labels: Any,
        box: Any,
        progress: Progress,
    ) -> Any:
        slices = np.moveaxis(image, plane.axis, 0)
        count, height, width = slices.shape[:3]
        size = network.image_size
        # Input frames stay on the CPU and reach the device one at a time, which bounds
        # device use for long volumes.
        frames = torch.empty((count, 3, size, size), dtype=torch.float32)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        for index, frame in enumerate(slices):
            resized = np.asarray(
                PILImage.fromarray(_rgb(frame)).resize((size, size)), dtype=np.float32
            )
            frames[index] = (torch.from_numpy(resized.copy()).permute(2, 0, 1) / 255 - mean) / std
            progress(0.08 + 0.12 * (index + 1) / count)
        result = np.zeros((count, height, width), dtype=bool)
        # The runtime copies tracking state to the CPU without waiting, then reads the
        # prompt slice's mask from that copy. When anything else is using the device the
        # read comes first, and the slice and all that is tracked from it come out empty
        # or repeat an earlier request. State on the device is never copied. A longer
        # volume keeps its state on the CPU, so device memory stays bounded, and waits for
        # each prompt's copy instead.
        offload = count > DEVICE_STATE_SLICES
        state = network.init_state(
            frames, height, width, offload_video_to_cpu=True, offload_state_to_cpu=offload
        )
        try:
            for reverse in (False, True):
                network.reset_state(state)
                network.add_new_points_or_box(
                    state,
                    frame_idx=plane.index,
                    obj_id=1,
                    points=points,
                    labels=labels,
                    box=box,
                )
                if offload and network.device.type == "cuda":
                    # Fetching each slice's mask below waits for the copies made after this.
                    torch.cuda.synchronize(network.device)
                for index, _, logits in network.propagate_in_video(
                    state, start_frame_idx=plane.index, reverse=reverse
                ):
                    result[index] = (logits[0, 0] > 0).cpu().numpy()
                    done = (
                        count - plane.index + plane.index - index
                        if reverse
                        else index - plane.index + 1
                    )
                    progress(0.2 + 0.79 * min(done / count, 1))
        finally:
            network.reset_state(state)
        return np.moveaxis(result, 0, plane.axis)
