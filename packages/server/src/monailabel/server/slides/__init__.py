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

"""Whole slides stay on disk as their source file and are read by region."""

from monailabel.core.errors import DomainError
from monailabel.core.models import Asset

WHOLE_IMAGE = "Whole slides are read by region. Select a region instead of using the whole image."
# The route for ordinary images takes a label map the size of the image.
REGION_WORK = "Submit a region of a whole slide with the label map of that region only."
# Cell types are saved against a revision of the whole image, which a slide does not have.
CELL_TYPES = "Classifying cells on a whole slide is not available."
# Two readers each seal a label map of the whole image.
READINGS = "Independent readings are not available for a whole slide, which is annotated by region."
VOLUME_RECIPE = (
    "This recipe trains on whole 3D volumes. Regions of whole slides train 2D image recipes "
    "such as U-Net."
)


def require_bounded(asset: Asset, refusal: str = WHOLE_IMAGE) -> None:
    """Refuse work that would load every pixel, or a mask the size, of a whole slide."""
    if asset.slide is not None:
        raise DomainError(refusal, code="slide_region_required")
