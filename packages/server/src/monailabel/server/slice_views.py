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

"""Which pictures of a mask are looked at, and how a slice of a volume is laid out."""

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from monailabel.core.errors import DomainError
from monailabel.core.geometry import orient_plane
from monailabel.core.label_work import SliceChoice
from monailabel.core.models import PlaneOrientation
from monailabel.core.ports import Mask, MaskSlice

# "A few per label" is at most this many slices of one label.
FEW = 3
# The slices at each end of a label that a person is asked to look at.
END_SLICES = 2
MISMATCH = "The mask does not match its image."


def areas(mask: Mask) -> NDArray[np.int64]:
    """Pixels of every label value on every K slice, as `K×256`. A 2D mask is one slice."""
    if mask.ndim not in {2, 3} or mask.dtype != np.uint8:
        raise DomainError(MISMATCH)
    # One pass over the stored mask; reading it slice by slice would walk the file each time.
    stack = np.ascontiguousarray(np.moveaxis(mask, 2, 0)) if mask.ndim == 3 else mask[None]
    return np.stack([np.bincount(plane.ravel(), minlength=256) for plane in stack])


def choose(sizes: NDArray[np.int64], choice: SliceChoice, flagged: Iterable[int] = ()) -> list[int]:
    """The slices of one label to look at. `sizes` is that label's area on every slice.

    A few per label are the slice where the label is largest and the slices a quarter and
    three quarters of the way through it. Slices that the shape checks flagged take the
    places of those two, so a person is pointed at what already looked wrong. The largest
    slice stays: the stored flags are the first few of a mask and can all lie at one end.
    """
    occupied = [int(index) for index in np.flatnonzero(sizes)]
    if choice == "every" or len(occupied) <= FEW:
        return occupied
    largest = int(np.argmax(sizes))
    # A flag can name a slice without the label, such as a gap. There is nothing to outline.
    marked = sorted(
        {index for index in flagged if 0 <= index < len(sizes) and sizes[index]} - {largest}
    )
    if len(marked) >= FEW:
        marked = [marked[0], marked[-1]]
    first, last = occupied[0], occupied[-1]

    def nearest(share: float) -> int:
        position = first + share * (last - first)
        return min(occupied, key=lambda index: (abs(index - position), index))

    picked = [largest, *marked]
    for index in (nearest(0.25), nearest(0.75)):
        if len(picked) < FEW and index not in picked:
            picked.append(index)
    return sorted(picked)


def ends(sizes: NDArray[np.int64]) -> list[int]:
    """The first and last slices of one label. `sizes` is its area on every slice.

    A generated mask is most often wrong where its label begins and ends, and a picture
    of so little of the label is the hardest to judge.
    """
    occupied = [int(index) for index in np.flatnonzero(sizes)]
    return sorted({*occupied[:END_SLICES], *occupied[-END_SLICES:]})


def layout(affine: list[list[float]] | None) -> tuple[str, PlaneOrientation]:
    """How a K slice is turned for a reader, and what that view is called.

    Slices are shown the way a radiologist reads them: the patient's right on the left
    of an axial or coronal picture, anterior or superior at the top. A volume whose axes
    do not each follow one anatomical direction is shown as it is stored, without a name.
    """
    if not affine:
        return "", PlaneOrientation()
    directions = np.asarray(affine, dtype=float)[:3, :3]
    if directions.shape != (3, 3) or not np.isfinite(directions).all():
        return "", PlaneOrientation()
    # The anatomical axis (right, anterior, superior) that each array axis mostly follows.
    world = [int(np.argmax(np.abs(directions[:, axis]))) for axis in range(3)]
    if sorted(world) != [0, 1, 2]:
        return "", PlaneOrientation()
    down, across = sorted({0, 1, 2} - {world[2]}, reverse=True)
    transpose = world[0] != down
    row_axis, column_axis = (1, 0) if transpose else (0, 1)
    return (
        ("sagittal", "coronal", "axial")[world[2]],
        PlaneOrientation(
            transpose=transpose,
            # The first row and column hold the largest coordinate: top and image-left.
            flip_rows=bool(directions[down, row_axis] > 0),
            flip_columns=bool(directions[across, column_axis] > 0),
        ),
    )


def _box(pixels: NDArray[np.bool_]) -> tuple[int, int, int, int]:
    rows, columns = np.flatnonzero(pixels.any(axis=1)), np.flatnonzero(pixels.any(axis=0))
    return int(rows[0]), int(columns[0]), int(rows[-1]), int(columns[-1])


class Case:
    """One case's image and mask, read once for every picture taken of it."""

    def __init__(self, image: NDArray[Any], mask: Mask, affine: list[list[float]] | None):
        if image.shape[:-1] != mask.shape or mask.ndim not in {2, 3}:
            raise DomainError(MISMATCH)
        # The mask is read into memory once; the image stays on disk and is read by slice.
        self.image, self.mask = image, np.ascontiguousarray(mask)
        self.volume = mask.ndim == 3
        self.name, self.orientation = layout(affine) if self.volume else ("", PlaneOrientation())
        self._boxes: dict[int, tuple[int, int, int, int]] = {}

    def view(
        self,
        label_id: int,
        index: int | None,
        drawn: NDArray[np.bool_] | None = None,
        window: tuple[float, float] | None = None,
    ) -> MaskSlice:
        """The picture of one label: slice `index` of a volume, or the whole 2D image.

        `drawn` stands in for the label on that picture, in source layout, to show a
        correction before it is kept. The picture then covers what was drawn as well, and
        `window` gives the intensities it is shown between, as an earlier picture was.
        """
        if label_id not in self._boxes:
            present = self.mask == label_id
            # Where the label lies anywhere in the case, so every slice shows the same place.
            footprint = present.any(axis=2) if self.volume else present
            if not footprint.any():
                raise DomainError(MISMATCH)
            self._boxes[label_id] = _box(orient_plane(footprint, self.orientation))
        box = self._boxes[label_id]
        if self.volume:
            if index is None or not 0 <= index < self.mask.shape[2]:
                raise DomainError(MISMATCH)
            image = orient_plane(np.asarray(self.image[:, :, index, :]), self.orientation)
            source = self.mask[:, :, index] == label_id
        else:
            image, source = np.asarray(self.image), self.mask == label_id
        if drawn is not None:
            if drawn.shape != source.shape:
                raise DomainError(MISMATCH)
            source = drawn
        label = orient_plane(source, self.orientation)
        if drawn is not None and label.any():
            top, left, bottom, right = _box(label)
            box = (min(box[0], top), min(box[1], left), max(box[2], bottom), max(box[3], right))
        return MaskSlice(image, label, box, self.volume, self.name, window)
