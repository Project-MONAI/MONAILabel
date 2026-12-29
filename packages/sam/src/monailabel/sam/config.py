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

"""Settings for fine-tuning a pinned SAM base, independent of the server and PyTorch."""

from typing import Self

from pydantic import Field, model_validator

from monailabel.core.models import Contract


class SamTrainConfig(Contract):
    # 150 updates of 8 prompted examples adapt the mask decoder to a small project
    # in under a minute on one GPU; more steps mainly help larger projects.
    epochs: int = Field(default=6, ge=1, le=1000)
    steps_per_epoch: int = Field(default=25, ge=1, le=1000)
    batch_size: int = Field(default=8, ge=1, le=32)
    learning_rate: float = Field(default=0.0001, gt=0, le=0.001)
    weight_decay: float = Field(default=0.01, ge=0, le=1)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    # Display window for volume slices. Unset, each volume uses its own 0.5–99.5 percentiles.
    intensity_window: tuple[float, float] | None = None

    @model_validator(mode="after")
    def increasing_window(self) -> Self:
        if self.intensity_window and self.intensity_window[0] >= self.intensity_window[1]:
            raise ValueError("An intensity window needs increasing bounds.")
        return self
