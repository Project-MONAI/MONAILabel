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

"""The first mask of a label that no local model knows, on a volume.

A hosted vision model is shown single slices. Either it says where the label is and a
local promptable model draws the mask, or it outlines every slice itself. The result is
a pending proposal for a person: nothing here accepts, submits or trains on it.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from monailabel.core.models import Contract, FirstAnnotationMethod

# Evenly spaced slices of a case that are shown first, to find where the label lies.
SEARCH_SLICES = 8
# When none of them shows the label, as many again between them are shown once.
SEARCH_ROUNDS = 2
# Slices whose boxes prompt the local model: the middle of the found extent and the
# points a quarter and three quarters of the way through it.
BOX_SLICES = 3
# One run never sends more images than this, whatever is selected.
MAX_IMAGES = 5000


class SliceLocation(Contract):
    """Where a vision model sees one label on one slice, as a box. It is not a mask."""

    status: Literal["found", "not_found", "unanswered"]
    # First row, first column, last row and last column of the label, all inclusive, in
    # pixels of the slice as it was shown.
    box: tuple[int, int, int, int] | None = None
    # A box that asking again more carefully would not tighten.
    tight: bool = False
    # Why there is no answer, in this application's words and never the model's.
    reason: str = Field(default="", max_length=200)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.status == "found") != (self.box is not None):
            raise ValueError("Only a label that was found has a box.")
        if self.box is not None and (
            min(self.box) < 0 or self.box[0] > self.box[2] or self.box[1] > self.box[3]
        ):
            raise ValueError("A box runs from its first row and column to its last.")
        if self.reason and self.status != "unanswered":
            raise ValueError("Only a slice without an answer carries a reason.")
        if self.tight and self.status != "found":
            raise ValueError("Only a box can be tight.")
        return self


class FirstAnnotation(Contract):
    """How Generate masks makes a first annotation of volumes with a hosted vision model.

    The hosted model and the label are the request's one model and one label.
    """

    method: FirstAnnotationMethod = "locate"
    # The local promptable model that turns boxes into the mask. Omitted: the project's
    # first choice. Unused when the hosted model outlines every slice itself.
    segmenter_id: str | None = None


class FirstAnnotationPlan(Contract):
    """What a first annotation would send, and what makes the pixels, before it runs."""

    method: FirstAnnotationMethod
    cases: int
    # The most images that can leave the server. Each is one slice.
    images: int
    # The most images of any one case.
    images_per_case: int
    label: str
    locator_id: str
    locator: str
    destination: str
    # The model whose output becomes the mask: a local one, or the hosted one that outlines.
    segmenter_id: str
    segmenter: str
    segmenter_provider: str
    # Evenly spaced slices shown first, and once more between them when none shows the label.
    search_slices: int = SEARCH_SLICES
    # Slices whose boxes prompt the local model. Zero when every slice is outlined.
    box_slices: int = 0
