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

"""Training recipes: the trainer behind each one and the files its result refers to.

The server and a training worker both build trainers here, so a worker needs no server
code. A recipe's framework is imported only when its trainer is built.
"""

from dataclasses import dataclass, field
from importlib.util import find_spec

from pydantic import JsonValue

from monailabel.core.errors import DomainError
from monailabel.core.ports import BinaryArtifacts, Trainer, VolumeTrainer
from monailabel.providers.sam import MODELS as SAM_MODELS

GAUSSIAN = "pixel-gaussian"
UNET = "monai-unet"
VISTA = "vista3d"
NNUNET = "nnunet-v2"
# Named here because a worker may run without the TotalSegmentator package.
TOTAL = ("totalsegmentator-ct", "totalsegmentator-mr")

# What a result file holds. Each kind is checked differently before it is stored.
WEIGHTS = "weights"
NNUNET_CHECKPOINT = "nnunet-checkpoint"
NNUNET_PLANS = "nnunet-plans"
NNUNET_DATASET = "nnunet-dataset"
NNUNET_FINGERPRINT = "nnunet-fingerprint"
JSON_KINDS = frozenset({NNUNET_PLANS, NNUNET_DATASET, NNUNET_FINGERPRINT})


@dataclass(frozen=True)
class Result:
    """The saved state of a finished run: its format name and the fields that name files."""

    format: str | None
    files: dict[str, str] = field(default_factory=dict)


def result(recipe: str) -> Result:
    if recipe == GAUSSIAN:
        # Its state is the fitted statistics themselves.
        return Result(None)
    if recipe == NNUNET:
        return Result(
            "nnunet-v2-v1",
            {
                "checkpoint_key": NNUNET_CHECKPOINT,
                "plans_key": NNUNET_PLANS,
                "dataset_key": NNUNET_DATASET,
                "fingerprint_key": NNUNET_FINGERPRINT,
            },
        )
    formats = {UNET: "monai-unet-v1", VISTA: "vista3d-v1"}
    formats |= dict.fromkeys(TOTAL, "totalsegmentator-v1")
    formats |= dict.fromkeys(SAM_MODELS, "sam-delta-v1")
    if recipe not in formats:
        raise DomainError(f"Unknown training recipe '{recipe}'.")
    return Result(formats[recipe], {"checkpoint_key": WEIGHTS})


def available() -> list[str]:
    """Recipes whose runtime is installed here."""
    recipes = [GAUSSIAN]
    if find_spec("monailabel.monai") is not None:
        recipes += [UNET, VISTA]
        if find_spec("nnunetv2") is not None:
            recipes.append(NNUNET)
    if find_spec("monailabel.totalsegmentator") is not None:
        recipes += TOTAL
    if find_spec("monailabel.sam") is not None:
        recipes += SAM_MODELS
    return recipes


def trainer(
    recipe: str, config: dict[str, JsonValue], artifacts: BinaryArtifacts
) -> Trainer | VolumeTrainer:
    if recipe == NNUNET:
        from monailabel.monai.nnunet_runtime import NNUNetTrainer

        return NNUNetTrainer(config, artifacts)
    if recipe in TOTAL:
        from monailabel.totalsegmentator.runtime import TotalTrainer

        return TotalTrainer(recipe, config, artifacts)
    if recipe == GAUSSIAN:
        from monailabel.providers.local import GaussianTrainer

        return GaussianTrainer()
    if recipe == VISTA:
        from monailabel.monai.vista_runtime import VistaTrainer

        return VistaTrainer(config, artifacts)
    if recipe in SAM_MODELS:
        from monailabel.sam.training import SamTrainer

        return SamTrainer(recipe, config, artifacts)
    if recipe != UNET:
        raise DomainError(f"Unknown training recipe '{recipe}'.")
    from monailabel.monai.runtime import ImageUNetTrainer, UNetTrainer

    if config.get("spatial_dims") == 2:
        return ImageUNetTrainer(config, artifacts)
    return UNetTrainer(config, artifacts)
