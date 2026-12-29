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

"""The device every local model runtime uses.

Runtimes call `gpu.device()` through this module before they start work, so one rule
and one refusal cover inference, training and the training worker. PyTorch is imported
only when a runtime asks.
"""

from typing import TYPE_CHECKING

from monailabel.core.errors import DomainError

if TYPE_CHECKING:
    import torch

NO_GPU = "MONAI Label needs an NVIDIA GPU, and PyTorch cannot access one."


def device() -> "torch.device":
    """The GPU to run on. `CUDA_VISIBLE_DEVICES` chooses among several."""
    import torch

    if not torch.cuda.is_available():
        raise DomainError(NO_GPU)
    return torch.device("cuda")


def without_device(settings: object) -> object:
    """Recipe settings as this build reads them.

    Earlier builds saved a `device` with every learner, model, job and checkpoint.
    """
    if isinstance(settings, dict) and "device" in settings:
        return {key: value for key, value in settings.items() if key != "device"}
    return settings
