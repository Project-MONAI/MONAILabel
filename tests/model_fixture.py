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


"""Small local checkpoints for disposable viewer and workflow tests."""

import numpy as np

from monailabel.core.models import TrainingMode
from monailabel.providers.local import GaussianTrainer


def gaussian_checkpoint(service, means=(0.0, 1.0), channels=1):
    labels = list(range(len(means)))
    image = np.repeat(np.asarray(means, np.float32)[None, :, None], channels, axis=-1)
    mask = np.asarray([labels], np.uint8)
    state = GaussianTrainer().train(
        [(image, mask)], labels, TrainingMode.SCRATCH, None, lambda _: None
    )
    return service.artifacts.put_json(state)
