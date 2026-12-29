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

"""Fine-tune a pinned SAM base on a project's reviewed masks.

Only the mask decoder and prompt encoder learn. Each example replays what an
annotator does in a viewer: a box or a click on one structure of one image or
slice, then corrective clicks where the mask the model would show is wrong. The
base weights are never written; a version stores its trained tensors and names
the base they belong to.
"""

import io
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from pydantic import JsonValue

from monailabel.core import gpu
from monailabel.core.errors import DomainError
from monailabel.core.models import TrainingMode
from monailabel.core.ports import (
    IGNORE_LABEL,
    BinaryArtifacts,
    Image,
    Progress,
    TrainingMask,
    training_message,
)
from monailabel.core.text import counted
from monailabel.providers.sam import MODELS, VOLUME_TRAINING_ONLY, display_window, windowed
from monailabel.sam import runtime
from monailabel.sam.config import SamTrainConfig

# Corrective clicks after the first prompt. Annotators rarely need more on one object.
CORRECTIONS = 2
# Box noise as in SAM's own training: a tenth of the side, at most 20 input pixels.
BOX_NOISE_FRACTION, BOX_NOISE_PIXELS = 0.1, 20.0
# Bounds on what is held in memory; a default run draws 1,200 examples.
MAX_EXAMPLES, MAX_PLANES_PER_VOLUME = 512, 64
# Mask code for pixels nobody reviewed. Trained structures use 1..254.
UNREVIEWED = 255
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

_TRAINING = Lock()


@dataclass(frozen=True)
class Example:
    """One 2D image and its reviewed mask, no larger than the network input."""

    image: np.ndarray[Any, np.dtype[np.uint8]]  # height × width × 1 or 3
    codes: np.ndarray[Any, np.dtype[np.uint8]]  # 0 background, n the nth structure


def _fit(
    image: np.ndarray[Any, np.dtype[np.uint8]],
    codes: np.ndarray[Any, np.dtype[np.uint8]],
    size: int,
) -> Example:
    # The network resizes every image to its input size, so a larger copy adds nothing.
    height, width = codes.shape
    shape = (min(width, size), min(height, size))
    if shape != (width, height):
        channels = [
            np.asarray(
                PILImage.fromarray(image[..., c]).resize(shape, PILImage.Resampling.BILINEAR)
            )
            for c in range(image.shape[-1])
        ]
        image = np.stack(channels, axis=-1)
        codes = np.asarray(PILImage.fromarray(codes).resize(shape, PILImage.Resampling.NEAREST))
    return Example(np.ascontiguousarray(image), np.ascontiguousarray(codes))


def prepare(
    samples: Sequence[tuple[Image, TrainingMask]],
    targets: list[int],
    volumes_only: bool,
    window: tuple[float, float] | None,
    size: int,
    rng: np.random.Generator,
    progress: Progress,
) -> list[Example]:
    """Collect the images and volume slices that hold a reviewed target structure."""
    chosen = (
        range(len(samples))
        if len(samples) <= MAX_EXAMPLES
        else sorted(int(i) for i in rng.choice(len(samples), MAX_EXAMPLES, replace=False))
    )
    quota = max(1, min(MAX_PLANES_PER_VOLUME, MAX_EXAMPLES // max(1, len(chosen))))
    examples = []
    for index in chosen:
        progress(0.0)
        image, mask = samples[index]
        codes = np.zeros(mask.shape, dtype=np.uint8)
        for number, label in enumerate(targets, start=1):
            codes[mask == label] = number
        codes[mask == IGNORE_LABEL] = UNREVIEWED
        present = (codes > 0) & (codes < UNREVIEWED)
        if image.ndim == 4 and image.shape[-1] == 1:
            # Slices follow the third array axis, the plane volumes are prompted on most.
            slices = np.flatnonzero(present.any(axis=(0, 1)))
            if not len(slices):
                continue
            picks = np.unique(
                np.linspace(0, len(slices) - 1, min(quota, len(slices))).round().astype(int)
            )
            low, high = display_window(image, window)
            for k in slices[picks]:
                pixels = np.rint(windowed(image[:, :, k], low, high) * 255).astype(np.uint8)
                examples.append(_fit(pixels, codes[:, :, k], size))
        elif image.ndim != 3 or image.shape[-1] not in (1, 3):
            raise DomainError("SAM fine-tuning reads 2D images or single-channel volumes.")
        elif volumes_only:
            raise DomainError(VOLUME_TRAINING_ONLY)
        elif present.any():
            pixels = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
            examples.append(_fit(pixels, codes, size))
    return examples


def first_prompt(
    target: np.ndarray[Any, np.dtype[np.bool_]],
    scale: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[list[list[float]], list[int]]:
    """A noisy box (two corner tokens) or one click on the structure, as x/y pixel centers.

    `scale` is network input pixels per image pixel along x and y.
    """
    rows, columns = np.nonzero(target)
    if rng.random() < 0.5:
        corners = []
        for values, pixels, limit in (
            (columns, scale[0], target.shape[1] - 1),
            (rows, scale[1], target.shape[0] - 1),
        ):
            low, high = float(values.min()), float(values.max())
            noise = min(BOX_NOISE_PIXELS / pixels, BOX_NOISE_FRACTION * (high - low + 1))
            corners.append(
                sorted(
                    float(np.clip(edge + rng.uniform(-noise, noise), 0, limit))
                    for edge in (low, high)
                )
            )
        (x0, x1), (y0, y1) = corners
        return [[x0, y0], [x1, y1]], [2, 3]
    pick = int(rng.integers(len(rows)))
    return [[float(columns[pick]), float(rows[pick])]], [1]


def correction(
    shown: np.ndarray[Any, np.dtype[np.bool_]],
    target: np.ndarray[Any, np.dtype[np.bool_]],
    reviewed: np.ndarray[Any, np.dtype[np.bool_]],
    rng: np.random.Generator,
) -> tuple[list[float], int] | None:
    """A click on a reviewed pixel the shown mask gets wrong: positive on a miss, else negative."""
    rows, columns = np.nonzero((shown != target) & reviewed)
    if not len(rows):
        return None
    pick = int(rng.integers(len(rows)))
    return [float(columns[pick]), float(rows[pick])], int(target[rows[pick], columns[pick]])


def mask_loss(
    logits: torch.Tensor, target: torch.Tensor, reviewed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy plus soft Dice per candidate mask, and each mask's actual IoU.

    `logits` is masks × height × width; `target` and `reviewed` are height × width.
    Pixels nobody reviewed carry no loss and do not count towards the IoU.
    """
    wanted = target * reviewed
    entropy = F.binary_cross_entropy_with_logits(logits, wanted.expand_as(logits), reduction="none")
    entropy = (entropy * reviewed).sum((-2, -1)) / reviewed.sum().clamp(min=1)
    probability = logits.sigmoid() * reviewed
    overlap = (probability * wanted).sum((-2, -1))
    dice = 1 - (2 * overlap + 1) / (probability.sum((-2, -1)) + wanted.sum() + 1)
    hard = (logits > 0) & (reviewed > 0)
    union = (hard | (wanted > 0)).sum((-2, -1)).clamp(min=1)
    return entropy + dice, (hard & (wanted > 0)).sum((-2, -1)) / union


def embed(network: Any, images: torch.Tensor) -> list[torch.Tensor]:
    """Image features as inference computes them, without gradients through the encoder."""
    with torch.no_grad():
        output = network.image_encoder(images)
    levels = list(output["backbone_fpn"])
    if network.use_high_res_features_in_sam:
        # These projections belong to the mask decoder and learn with it.
        levels[0] = network.sam_mask_decoder.conv_s0(levels[0])
        levels[1] = network.sam_mask_decoder.conv_s1(levels[1])
    output["backbone_fpn"] = levels
    _, maps, _, sizes = network._prepare_backbone_features(output)
    if network.directly_add_no_mem_embed:
        maps[-1] = maps[-1] + network.no_mem_embed
    batch = images.shape[0]
    return [m.permute(1, 2, 0).reshape(batch, -1, *s) for m, s in zip(maps, sizes, strict=True)]


def decode(
    network: Any,
    maps: list[torch.Tensor],
    coordinates: torch.Tensor,
    kinds: torch.Tensor,
    multimask: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-resolution mask logits and predicted IoU for one image's prompt tokens."""
    sparse, dense = network.sam_prompt_encoder(points=(coordinates, kinds), boxes=None, masks=None)
    masks, quality, _, _ = network.sam_mask_decoder(
        image_embeddings=maps[-1],
        image_pe=network.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=multimask,
        repeat_image=False,
        high_res_features=maps[:-1],
    )
    return masks.float(), quality.float()


@contextmanager
def _turn(progress: Progress) -> Iterator[None]:
    """One fine-tuning run at a time; a cancelled job stops waiting at its next report."""
    told = False
    while not _TRAINING.acquire(timeout=0.25):
        if not told:
            training_message(progress, "Waiting for another SAM fine-tuning run to finish.")
            told = True
        progress(0.0)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        _TRAINING.release()


class SamTrainer:
    def __init__(self, provider: str, config: dict[str, JsonValue], artifacts: BinaryArtifacts):
        self.provider, self.artifacts = provider, artifacts
        self.config = SamTrainConfig.model_validate(config)

    def train(
        self,
        samples: Iterable[tuple[Image, TrainingMask]],
        label_ids: list[int],
        mode: TrainingMode,
        parent_state: dict[str, JsonValue] | None,
        progress: Progress,
    ) -> dict[str, JsonValue]:
        spec, config = MODELS[self.provider], self.config
        targets = label_ids[1:]
        if not targets or label_ids[0] != 0 or len(targets) >= UNREVIEWED:
            raise DomainError("SAM fine-tuning needs background and up to 254 target labels.")
        if mode == TrainingMode.SCRATCH or parent_state is None:
            raise DomainError(
                f"{spec.name} is fine-tuned from its base model or from a version trained "
                "from it. It cannot be trained from scratch."
            )
        from_base = parent_state.get("format") == f"{self.provider}-base-v1"
        if from_base and mode != TrainingMode.FINE_TUNE:
            raise DomainError(f"Create a new model by fine-tuning the read-only {spec.name} base.")
        device = str(gpu.device())
        # Built before taking a turn: a first download must not block other runs.
        network = runtime.base(self.provider)
        saved = (
            None
            if from_base
            else runtime.load_delta(network, self.provider, parent_state, self.artifacts)
        )
        resumed = 0
        if saved and mode == TrainingMode.CONTINUE:
            if not isinstance(saved.get("steps"), int) or not isinstance(
                saved.get("optimizer"), dict
            ):
                raise DomainError("This version cannot be resumed. Fine-tune from it instead.")
            resumed = saved["steps"]
        with _turn(progress):
            torch.manual_seed(config.seed)
            # A resumed run draws new examples instead of repeating its first steps.
            rng = np.random.default_rng([config.seed, resumed])
            size = int(network.image_size)
            training_message(progress, "Preparing prompted examples from reviewed masks.")
            examples = prepare(
                samples if isinstance(samples, Sequence) else list(samples),
                targets,
                spec.volume,
                config.intensity_window,
                size,
                rng,
                progress,
            )
            items = [
                (index, code)
                for index, example in enumerate(examples)
                for code in range(1, len(targets) + 1)
                if np.any(example.codes == code)
            ]
            if {code for _, code in items} != set(range(1, len(targets) + 1)):
                raise DomainError(
                    "Reviewed training data must contain every requested label. "
                    "A missing label cannot be learned from prompts."
                )
            for name, parameter in network.named_parameters():
                parameter.requires_grad_(name.startswith(runtime.TRAINED))
            network.to(device)
            optimizer = torch.optim.AdamW(
                (p for p in network.parameters() if p.requires_grad),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            if saved and mode == TrainingMode.CONTINUE:
                try:
                    optimizer.load_state_dict(saved["optimizer"])
                except (KeyError, TypeError, ValueError, RuntimeError) as error:
                    raise DomainError(
                        "This version cannot be resumed. Fine-tune from it instead."
                    ) from error
                for group in optimizer.param_groups:
                    group["lr"] = config.learning_rate
                    group["weight_decay"] = config.weight_decay
            precision = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device.startswith("cuda") and torch.cuda.is_bf16_supported()
                else nullcontext()
            )
            mean = torch.tensor(MEAN, device=device)[:, None, None]
            std = torch.tensor(STD, device=device)[:, None, None]
            steps = config.epochs * config.steps_per_epoch
            training_message(
                progress,
                f"Fine-tuning the {spec.name} mask decoder on "
                f"{counted(len(examples), 'image or slice', 'images or slices')} holding "
                f"{counted(len(targets), 'label')}.",
            )
            losses = []
            for step in range(steps):
                progress(0.02 + 0.94 * step / steps)
                rows = [items[int(rng.integers(len(items)))] for _ in range(config.batch_size)]
                inputs = []
                for index, _ in rows:
                    pixels = torch.from_numpy(examples[index].image).to(device)
                    pixels = pixels.permute(2, 0, 1).float().expand(3, -1, -1) / 255
                    resized = F.interpolate(
                        pixels[None],
                        (size, size),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )[0]
                    inputs.append((resized - mean) / std)
                optimizer.zero_grad(set_to_none=True)
                with precision:
                    maps = embed(network, torch.stack(inputs))
                objective = torch.zeros((), device=device)
                share = config.batch_size * (CORRECTIONS + 1)
                for row, (index, code) in enumerate(rows):
                    codes = examples[index].codes
                    height, width = codes.shape
                    wanted, reviewed = codes == code, codes != UNREVIEWED
                    target = torch.from_numpy(wanted).to(device, torch.float32)
                    valid = torch.from_numpy(reviewed).to(device, torch.float32)
                    scale = (size / width, size / height)
                    points, kinds = first_prompt(wanted, scale, rng)
                    # Inference asks for several candidate masks unless a box is given.
                    multimask = kinds[0] != 2
                    features = [m[row : row + 1] for m in maps]
                    for turn in range(CORRECTIONS + 1):
                        coordinates = torch.tensor([points], device=device) * torch.tensor(
                            scale, device=device
                        )
                        tokens = torch.tensor([kinds], dtype=torch.int32, device=device)
                        with precision:
                            low, quality = decode(network, features, coordinates, tokens, multimask)
                        logits = F.interpolate(
                            low, (height, width), mode="bilinear", align_corners=False
                        )[0]
                        per_mask, actual = mask_loss(logits, target, valid)
                        # Ambiguous prompts are scored on their best candidate; the
                        # quality head learns to rank all of them.
                        loss = per_mask.min() + F.mse_loss(quality[0], actual.detach())
                        objective = objective + loss / share
                        if turn == CORRECTIONS:
                            break
                        shown = logits[int(quality[0].argmax())] > 0
                        click = correction(shown.cpu().numpy(), wanted, reviewed, rng)
                        if click is None:
                            break
                        points.append(click[0])
                        kinds.append(click[1])
                if not torch.isfinite(objective):
                    raise DomainError("SAM fine-tuning produced a non-finite loss.")
                objective.backward()  # type: ignore[no-untyped-call]
                optimizer.step()
                losses.append(float(objective.detach().cpu()))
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
            training_message(progress, "Saving the fine-tuned weights.")
            optimizer_state = optimizer.state_dict()
            for values in optimizer_state["state"].values():
                for name, value in values.items():
                    if isinstance(value, torch.Tensor):
                        values[name] = value.cpu()
            output = io.BytesIO()
            torch.save(
                {
                    "weights": {
                        name: value.detach().cpu()
                        for name, value in runtime.trained_tensors(network).items()
                    },
                    "optimizer": optimizer_state,
                    "steps": resumed + steps,
                },
                output,
            )
            del network, optimizer, maps, objective
            torch.cuda.empty_cache()
            return {
                "format": runtime.DELTA_FORMAT,
                "provider": self.provider,
                "checkpoint_key": self.artifacts.put(output.getvalue()),
                "config": config.model_dump(mode="json"),
                "label_ids": list(label_ids),
                "trained_modules": [prefix.rstrip(".") for prefix in runtime.TRAINED],
                "base_repository": spec.repository,
                "base_revision": spec.revision,
                "base_sha256": spec.checksum,
                "steps": resumed + steps,
                "initial_loss": losses[0],
                "final_loss": losses[-1],
                "torch_version": str(torch.__version__),
                "device": device,
            }
