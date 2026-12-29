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

"""Bounded 2D/3D patch training and source-grid inference using MONAI's U-Net.

Only accepted training arrays enter this port. Checkpoints include the preprocessing
recipe, weights, optimizer state, and dependency versions. No model hub is executed.
"""

import io
import math
import threading
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, cast

import monai
import numpy as np
import torch
from monai.data.meta_tensor import MetaTensor
from monai.inferers.utils import sliding_window_inference
from monai.losses.dice import DiceCELoss
from monai.networks.nets.unet import UNet
from monai.transforms.post.dictionary import Invertd
from pydantic import JsonValue
from scipy import ndimage  # type: ignore[import-untyped]

from monailabel.core import gpu
from monailabel.core.cancellation import poll, waiting
from monailabel.core.errors import DomainError
from monailabel.core.models import Label, ModelRecord, TrainingMode
from monailabel.core.ports import (
    IGNORE_LABEL,
    BinaryArtifacts,
    Image,
    Prediction,
    Progress,
    TrainingMask,
    TrainingVolume,
    Volume,
    training_message,
)
from monailabel.core.text import counted
from monailabel.monai.config import UNetConfig
from monailabel.monai.volumes import label_window, prepare_volume, windowed

# Serialize this local runtime's GPU use and its changes to PyTorch RNG/thread state.
_RUNTIME_LOCK = threading.Lock()
# Whether training holds the runtime, so work queued behind it can say what it waits for.
_TRAINING = False
TRAINING_WAIT = (
    "Waiting for a local training run to finish. Local U-Net and VISTA3D models run one at a time."
)
INFERENCE_WAIT = "Waiting for another local U-Net or VISTA3D run to finish."
# A piece of a reviewed mask under this share of its label is a speck, not a piece that a
# prediction has to be allowed to keep.
SPECK = 0.01
# How a version scales intensities: each image by its own mean and spread. One trained on
# CT first cuts every image to a window of its labels, which it keeps with its state.
PER_IMAGE = "per-image-zscore-clip-5"
WINDOWED = "label-window-per-image-zscore-clip-5"
# The share of a crop by which the windows of a prediction overlap, and how a prediction
# made on a resampled grid is put back on the source grid. Both stay with a version. One
# trained before they were kept overlaps by a quarter and takes the nearest voxel.
OVERLAP = 0.5
QUARTER = 0.25
LINEAR = "linear"


@contextmanager
def execution(progress: Progress | None = None) -> Iterator[None]:
    global _TRAINING
    told = ""
    while not _RUNTIME_LOCK.acquire(timeout=0.25):
        reason = TRAINING_WAIT if _TRAINING else INFERENCE_WAIT
        # Training reports progress; inference queued behind it polls its job instead.
        if progress:
            if reason != told:
                training_message(progress, reason)
            progress(0)
        else:
            if reason != told:
                waiting(reason)
            poll()
        told = reason
    _TRAINING = bool(progress)
    threads = torch.get_num_threads()
    try:
        if told and not progress:
            # Inside the try: a job that ended while it waited must release the runtime.
            waiting("")
        torch.set_num_threads(min(threads, 4))
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)
        _RUNTIME_LOCK.release()


def network(config: UNetConfig, classes: int) -> UNet:
    return UNet(
        spatial_dims=config.spatial_dims,
        in_channels=config.in_channels,
        out_channels=classes,
        channels=config.channels,
        strides=(2, 2, 2),
        num_res_units=2,
        norm=("GROUP", {"num_groups": 1}),
    )


def validate_image(image: Image, config: UNetConfig) -> None:
    if image.ndim != config.spatial_dims + 1 or image.shape[-1] != config.in_channels:
        raise DomainError(
            f"This U-Net requires {config.spatial_dims}D images with "
            f"{counted(config.in_channels, 'channel')}."
        )
    if not np.isfinite(image).all():
        raise DomainError("U-Net input contains non-finite intensities.")


def statistics(image: Image) -> tuple[float, float]:
    return float(image.mean(dtype=np.float64)), max(float(image.std(dtype=np.float64)), 1e-6)


def normalize(image: Image, stats: tuple[float, float]) -> Image:
    mean, scale = stats
    return cast(Image, np.clip((np.asarray(image, dtype=np.float32) - mean) / scale, -5, 5))


def left_right(affine: object) -> int | None:
    """The array axis of a volume that runs between the patient's left and right."""
    try:
        matrix = np.asarray(affine, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not matrix[0, :3].any():
        return None
    return int(np.abs(matrix[0, :3]).argmax())


def pieces(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The separate pieces of a binary mask, numbered from 1, and the size of each.

    Pixels that touch at a face, an edge or a corner belong to one piece.
    """
    numbered, count = ndimage.label(mask, structure=np.ones((3,) * mask.ndim, dtype=bool))
    return numbered, np.bincount(numbered.ravel(), minlength=count + 1)[1:]


def piece_count(mask: np.ndarray) -> int:
    """How many separate pieces a reviewed mask of one label has, specks left out."""
    sizes = pieces(mask)[1]
    return int(np.count_nonzero(sizes >= SPECK * sizes.sum()))


def kept_window(state: dict[str, JsonValue] | None) -> tuple[float, float] | None:
    """The window of its labels that a version was trained with, if it was."""
    window = state.get("window") if state else None
    if not isinstance(window, list) or len(window) != 2:
        return None
    low, high = window
    if not isinstance(low, int | float) or not isinstance(high, int | float) or low >= high:
        return None
    return float(low), float(high)


def checkpoint(state: dict[str, JsonValue], artifacts: BinaryArtifacts) -> dict[str, Any]:
    key = state.get("checkpoint_key")
    if not isinstance(key, str) or state.get("format") != "monai-unet-v1":
        raise DomainError("Unsupported U-Net checkpoint format.")
    # Generated tensor/primitive checkpoints only; arbitrary Python objects are never loaded.
    return cast(
        dict[str, Any],
        torch.load(io.BytesIO(artifacts.read(key)), map_location="cpu", weights_only=True),
    )


class ImageUNetTrainer:
    def __init__(self, config: dict[str, JsonValue], artifacts: BinaryArtifacts):
        self.config = UNetConfig.model_validate(config)
        self.artifacts = artifacts

    def train(
        self,
        samples: Iterable[tuple[Image, TrainingMask]],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
    ) -> dict[str, JsonValue]:
        device = gpu.device()
        with execution(progress):
            return self._train(
                samples if isinstance(samples, Sequence) else list(samples),
                label_ids,
                mode,
                parent_state,
                progress,
                device,
            )

    def _train(
        self,
        samples: Sequence[tuple[Image, TrainingMask]],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
        device: torch.device,
        sided: Sequence[int | None] | None = None,
        window: tuple[float, float] | None = None,
    ) -> dict[str, JsonValue]:
        """Train on crops.

        `sided` gives each sample's left-right array axis, if it has one: such a sample
        is not mirrored. `window` gives the intensities to keep of every sample, before
        each is scaled by its own mean and spread.
        """
        if not label_ids or label_ids[0] != 0 or len(set(label_ids)) != len(label_ids):
            raise DomainError("U-Net labels must be unique, with background 0 first.")
        if not samples:
            raise DomainError("U-Net training requires reviewed training volumes.")
        config = self.config
        rng = np.random.default_rng(config.seed)
        torch.set_rng_state(torch.Generator().manual_seed(config.seed).get_state())
        net = network(config, len(label_ids)).to(device)
        optimizer = torch.optim.Adam(
            net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        prior_steps = 0
        # The most separate pieces any training mask has of each label.
        most: dict[int, int] = {}
        if parent_state is not None:
            previous = UNetConfig.model_validate(parent_state["config"])
            if (
                previous.channels != config.channels
                or previous.spatial_dims != config.spatial_dims
                or previous.in_channels != config.in_channels
                or parent_state["label_ids"] != label_ids
            ):
                raise DomainError("Parent U-Net architecture and ordered labels must match.")
            if mode == TrainingMode.CONTINUE and (
                previous.spacing != config.spacing
                or previous.intensity_window != config.intensity_window
            ):
                raise DomainError(
                    "Continued U-Net training must retain its preprocessing settings."
                )
            saved = checkpoint(parent_state, self.artifacts)
            net.load_state_dict(saved["weights"], strict=True)
            if mode == TrainingMode.CONTINUE:
                optimizer.load_state_dict(saved["optimizer"])
                for group in optimizer.param_groups:
                    group["lr"] = config.learning_rate
                    group["weight_decay"] = config.weight_decay
            prior_steps = int(saved["steps"])
            earlier = parent_state.get("pieces")
            if mode == TrainingMode.CONTINUE and isinstance(earlier, dict):
                # A continued version has seen its parent's training masks too.
                most.update({int(k): int(cast(int, v)) for k, v in earlier.items()})
        loss_function = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)
        lookup = np.zeros(256, dtype=np.int64)
        for index, label in enumerate(label_ids):
            lookup[label] = index
        locations = []
        scales = []
        coverage_locations = []
        seen: set[int] = set()
        for image, mask in samples:
            progress(0.01)
            validate_image(image, config)
            if image.shape[:-1] != mask.shape:
                raise DomainError("Training mask geometry does not match its image.")
            scales.append(statistics(windowed(image, window) if window else image))
            valid = np.flatnonzero(mask != IGNORE_LABEL) if np.any(mask == IGNORE_LABEL) else None
            if valid is not None and not len(valid):
                raise DomainError("A training region has no reviewed pixels.")
            coverage_locations.append(
                rng.choice(
                    valid,
                    min(len(valid), max(16, min(10000, 1_000_000 // len(samples)))),
                    replace=False,
                )
                if valid is not None
                else None
            )
            targets = []
            for label in label_ids[1:]:
                positions = np.flatnonzero(mask == label)
                if len(positions):
                    seen.add(label)
                    if config.pieces == "as-trained":
                        most[label] = max(most.get(label, 0), piece_count(mask == label))
                    # Keep only a bounded set of candidate patch centers per class/case.
                    limit = max(16, min(10000, 1_000_000 // len(samples)))
                    positions = rng.choice(positions, min(len(positions), limit), replace=False)
                    targets.append(positions)
            locations.append(targets)
        if set(label_ids[1:]) - seen:
            raise DomainError(
                "Reviewed training data must contain every selected foreground label."
            )
        size = config.patch_size
        steps = config.epochs * config.steps_per_epoch
        losses = []
        net.train()
        for step in range(steps):
            progress(0.02 + 0.94 * step / steps)
            # The learning rate falls to zero over the run, along half a cosine. The last
            # steps then settle the weights, where a rate held to the end leaves them
            # wherever the last crops pushed them.
            rate = config.learning_rate * 0.5 * (1 + math.cos(math.pi * step / steps))
            for group in optimizer.param_groups:
                group["lr"] = rate
            patches, targets = [], []
            for batch_index in range(config.batch_size):
                progress(0.02 + 0.94 * (step + batch_index / config.batch_size) / steps)
                case = int(rng.integers(len(samples)))
                image, mask = samples[case]
                shape = mask.shape
                if locations[case] and rng.random() < 0.5:
                    candidates = locations[case][int(rng.integers(len(locations[case])))]
                    center = tuple(
                        int(c) for c in np.unravel_index(int(rng.choice(candidates)), shape)
                    )
                else:
                    valid = coverage_locations[case]
                    center = (
                        tuple(int(c) for c in np.unravel_index(int(rng.choice(valid)), shape))
                        if valid is not None
                        else tuple(int(rng.integers(n)) for n in shape)
                    )
                starts = [
                    max(0, min(int(c) - size // 2, n - size))
                    for c, n in zip(center, shape, strict=True)
                ]
                region = tuple(slice(start, start + size) for start in starts)
                patch = image[region]
                patch = normalize(windowed(patch, window) if window else patch, scales[case])
                target = lookup[mask[region]]
                target[mask[region] == IGNORE_LABEL] = IGNORE_LABEL
                padding = [(0, max(0, size - n)) for n in target.shape]
                patch = np.pad(patch, padding + [(0, 0)], mode="edge")
                target = np.pad(target, padding, mode="edge")
                # Image and target undergo identical random axis flips, unless the sample
                # is a body as it lay in a scanner. That one has a head end and a front, and
                # its sides differ: a mirrored liver sits where a spleen does, and a network
                # trained on both marks the liver.
                if not sided or sided[case] is None:
                    for axis in range(config.spatial_dims):
                        if rng.random() < 0.5:
                            patch, target = np.flip(patch, axis), np.flip(target, axis)
                patches.append(np.moveaxis(patch, -1, 0).copy())
                targets.append(target.copy())
            x = torch.from_numpy(np.stack(patches)).to(device)
            y = torch.from_numpy(np.stack(targets)).unsqueeze(1).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            if torch.any(y == IGNORE_LABEL):
                # Compute Dice and cross-entropy only on reviewed pixels.
                valid_pixels = y[:, 0] != IGNORE_LABEL
                selected = logits.movedim(1, -1)[valid_pixels].T.unsqueeze(0)
                loss = loss_function(selected, y[:, 0][valid_pixels].reshape(1, 1, -1))
            else:
                loss = loss_function(logits, y)
            if not torch.isfinite(loss):
                raise DomainError("U-Net training diverged; lower the learning rate and retry.")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if (
                step == 0
                or (step + 1) % max(1, steps // 200) == 0
                or (step + 1) % config.steps_per_epoch == 0
            ):
                training_message(
                    progress,
                    f"Epoch {step // config.steps_per_epoch + 1}/{config.epochs} · "
                    f"step {step % config.steps_per_epoch + 1}/{config.steps_per_epoch} · "
                    f"loss {losses[-1]:.6f}",
                )
        progress(0.98)
        training_message(progress, "Saving checkpoint.")
        output = io.BytesIO()
        torch.save(
            {
                "weights": {k: v.cpu() for k, v in net.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "steps": prior_steps + steps,
            },
            output,
        )
        return {
            "format": "monai-unet-v1",
            "checkpoint_key": self.artifacts.put(output.getvalue()),
            "config": config.model_dump(mode="json"),
            "label_ids": cast(list[JsonValue], list(label_ids)),
            "normalization": WINDOWED if window else PER_IMAGE,
            **({"window": list(window)} if window else {}),
            "overlap": OVERLAP,
            **({"restore": LINEAR} if config.spacing is not None else {}),
            "monai_version": str(monai.__version__),
            "torch_version": str(torch.__version__),
            "device": str(device),
            "steps": prior_steps + steps,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            **(
                {"pieces": {str(label): count for label, count in sorted(most.items())}}
                if config.pieces == "as-trained"
                else {}
            ),
        }


class ImageUNetSegmenter:
    def __init__(self, state: dict[str, JsonValue], artifacts: BinaryArtifacts):
        self.state, self.artifacts = state, artifacts

    def _logits(self, image: Image, model: ModelRecord) -> torch.Tensor:
        device = gpu.device()
        config = UNetConfig.model_validate(self.state["config"])
        validate_image(image, config)
        overlap = self.state.get("overlap")
        with execution(), torch.inference_mode():
            net = network(config, len(model.label_ids)).to(device)
            net.load_state_dict(checkpoint(self.state, self.artifacts)["weights"], strict=True)
            net.eval()
            window = kept_window(self.state)
            values = windowed(image, window) if window else image
            values = normalize(values, statistics(values))
            x = torch.from_numpy(np.moveaxis(values, -1, 0).copy()).unsqueeze(0)
            logits = sliding_window_inference(
                x,
                roi_size=(config.patch_size,) * config.spatial_dims,
                sw_batch_size=1,
                predictor=net,
                overlap=overlap if isinstance(overlap, float) and 0 <= overlap < 1 else QUARTER,
                mode="gaussian",
                sw_device=device,
                device="cpu",
            )
            return cast(torch.Tensor, logits)[0]

    def predict(
        self, image: Image, labels: list[Label], prompt: str, model: ModelRecord
    ) -> Prediction:
        indices = self._logits(image, model).argmax(dim=0).numpy()
        self._keep_pieces(indices, model)
        return Prediction(np.asarray(model.label_ids, dtype=np.uint8)[indices])

    def _keep_pieces(self, indices: np.ndarray, model: ModelRecord) -> None:
        """Give back to the background what lies outside a label's largest pieces.

        Only a version trained with "as-trained" pieces does this, and it keeps of each
        label as many pieces as its training masks had at most.
        """
        most = self.state.get("pieces")
        if UNetConfig.model_validate(self.state["config"]).pieces != "as-trained" or not isinstance(
            most, dict
        ):
            return
        for index, label in enumerate(model.label_ids):
            limit = most.get(str(label))
            if not index or not isinstance(limit, int) or limit < 1:
                continue
            numbered, sizes = pieces(indices == index)
            if len(sizes) > limit:
                kept = 1 + np.argsort(-sizes, kind="stable")[:limit]
                indices[(numbered > 0) & ~np.isin(numbered, kept)] = 0

    @torch.inference_mode()
    def regional_entropy(
        self, image: Image, affine: list[list[float]] | None, model: ModelRecord
    ) -> dict[int, tuple[float, int | None]]:
        gpu.device()
        config = UNetConfig.model_validate(self.state["config"])
        if config.spacing is not None:
            if affine is None:
                raise DomainError("Physical preprocessing requires source geometry.")
            data, _ = prepare_volume(Volume(image, affine), config.spacing, config.intensity_window)
            image = np.asarray(data["image"][0], dtype=np.float32)[..., None]
        logits = self._logits(image, model)
        # Bound temporary memory to spatial maps instead of a second full class tensor.
        normalizer = torch.logsumexp(logits, dim=0)
        entropy = torch.zeros_like(normalizer)
        for channel in logits:
            log_probability = channel - normalizer
            entropy -= log_probability.exp() * log_probability
        if not torch.isfinite(entropy).all():
            raise DomainError("The trained model produced non-finite probabilities.")
        size = tuple(min(32, s) for s in entropy.shape)
        pool = (
            torch.nn.functional.avg_pool3d if entropy.ndim == 3 else torch.nn.functional.avg_pool2d
        )
        result: dict[int, tuple[float, int | None]] = {}
        for channel, label in zip(logits, model.label_ids, strict=True):
            field = entropy * (channel - normalizer).exp() if label else entropy
            patches = pool(field[None, None], size, ceil_mode=True, count_include_pad=False)[0, 0]
            plane = None
            if entropy.ndim == 3 and config.spacing is None:
                k = int(patches.argmax().item()) % patches.shape[2]
                plane = min(entropy.shape[2] - 1, k * size[2] + size[2] // 2)
            result[label] = (float(patches.max().item()), plane)
        return result


class UNetTrainer(ImageUNetTrainer):
    """Volume port adds physical preprocessing and a CT window to the shared trainer."""

    def train_volumes(
        self,
        samples: Iterable[TrainingVolume],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
    ) -> dict[str, JsonValue]:
        device = gpu.device()
        with execution(progress):
            prepared = []
            sided: list[int | None] = []
            for sample in samples:
                progress(0.01)
                if self.config.spacing is None:
                    prepared.append((sample.volume.image, sample.mask))
                    sided.append(left_right(sample.volume.affine))
                    continue
                data, _ = prepare_volume(
                    sample.volume, self.config.spacing, self.config.intensity_window, sample.mask
                )
                prepared.append(
                    (
                        np.asarray(data["image"][0], dtype=np.float32)[..., None],
                        np.asarray(data["label"][0], dtype=np.uint8),
                    )
                )
                # A resampled volume is turned so that its first axis runs left to right.
                sided.append(0)
            window = None
            if self.config.intensity_window is None:
                # The weights of a parent expect the scaling they were trained with, so a
                # version trained from one keeps it. A first version finds its own.
                window = (
                    kept_window(parent_state)
                    if parent_state is not None
                    else label_window(prepared, label_ids[1:], self.config.seed)
                )
            if window:
                training_message(
                    progress,
                    f"These are CT volumes. Training keeps the intensities from {window[0]:.0f} "
                    f"to {window[1]:.0f}, the range that the labels have in them.",
                )
            return self._train(
                prepared, label_ids, mode, parent_state, progress, device, sided, window
            )


class UNetSegmenter(ImageUNetSegmenter):
    """Volume port restores predictions onto the original source geometry."""

    def predict_volume(
        self, volume: Volume, labels: list[Label], prompt: str, model: ModelRecord
    ) -> Prediction:
        gpu.device()
        config = UNetConfig.model_validate(self.state["config"])
        if config.spacing is None:
            return self.predict(volume.image, labels, prompt, model)
        data, transform = prepare_volume(volume, config.spacing, config.intensity_window)
        image = np.asarray(data["image"][0], dtype=np.float32)[..., None]
        shape = volume.image.shape[:-1]

        def restored(values: torch.Tensor, nearest: bool) -> np.ndarray:
            """Values of the resampled grid on the grid of the source volume."""
            back = Invertd(
                "pred", transform, orig_keys="image", nearest_interp=nearest, to_tensor=True
            )({**data, "pred": MetaTensor(values.unsqueeze(0))})["pred"]
            source = np.asarray(back[0].cpu())
            if source.shape != shape:
                raise DomainError("U-Net could not restore the source volume grid.")
            return source

        if self.state.get("restore") != LINEAR:
            result = self.predict(image, labels, prompt, model)
            mask = restored(torch.from_numpy(result.mask.copy()), nearest=True)
            return Prediction(mask.astype(np.uint8))
        # Each label's probability is put back by itself and the labels are decided on the
        # source grid. A label decided on the coarse grid has steps along its outline.
        # The background is what the labels leave of 1, so it needs no pass of its own.
        probabilities = torch.softmax(self._logits(image, model).float(), dim=0)
        indices = np.zeros(shape, dtype=np.uint8)
        best = np.zeros(shape, dtype=np.float32)
        total = np.zeros(shape, dtype=np.float32)
        for index in range(1, len(probabilities)):
            values = restored(probabilities[index], nearest=False).astype(np.float32)
            total += values
            better = values > best
            indices[better] = index
            best[better] = values[better]
        indices[best <= 1 - total] = 0
        self._keep_pieces(indices, model)
        return Prediction(np.asarray(model.label_ids, dtype=np.uint8)[indices])
