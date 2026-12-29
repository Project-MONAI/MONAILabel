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

"""Where two label maps of one source grid differ, and where a structure lies in one."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage  # type: ignore[import-untyped]

from monailabel.core.geometry import label_counts
from monailabel.core.ports import Mask

Binary = NDArray[np.bool_]
# A viewer lists the places to jump to; a noisy difference must not flood that list.
PLACES = 200


@dataclass(frozen=True)
class Place:
    """One slice of a volume, or one connected area of an image, where a label differs."""

    label_id: int
    added: int
    removed: int
    position: list[int]
    axis: int | None = None
    index: int | None = None
    # Inclusive [[row, column], [row, column]] corners of an area of an image.
    bounds: list[list[int]] | None = None


@dataclass(frozen=True)
class Difference:
    added: dict[int, int]
    removed: dict[int, int]
    places: list[Place] = field(default_factory=list)
    omitted: int = 0


def central(*coordinates: NDArray[np.intp]) -> list[int]:
    """One of the given cells, the nearest to their centre, so a jump lands inside them."""
    distance = sum((axis - axis.mean()) ** 2 for axis in coordinates)
    chosen = int(np.argmin(distance))
    return [int(axis[chosen]) for axis in coordinates]


def volume_changes(
    now: Mask, before: Mask, labels: Iterable[int], axis: int = 2, only: int | None = None
) -> Difference:
    """Per label, the voxels gained and lost, and the slices along `axis` that hold them."""
    kept = sorted(set(labels) - {0})
    current, earlier = np.moveaxis(now, axis, -1), np.moveaxis(before, axis, -1)
    differs = current != earlier
    if only is not None:
        # A proposal for one slice says nothing about the others.
        outside = np.ones(differs.shape[-1], dtype=bool)
        outside[only] = False
        differs[..., outside] = False
    indices = np.flatnonzero(differs.any(axis=(0, 1)))
    gained = np.zeros((len(indices), 256), dtype=np.int64)
    lost = np.zeros_like(gained)
    for row, index in enumerate(indices):
        where = differs[..., index]
        gained[row] = np.bincount(current[..., index][where], minlength=256)
        lost[row] = np.bincount(earlier[..., index][where], minlength=256)
    size = (gained + lost)[:, kept]
    pairs = np.argwhere(size > 0)
    omitted = max(0, len(pairs) - PLACES)
    if omitted:
        # The largest changes, still listed in source order.
        largest = np.argsort(-size[size > 0], kind="stable")[:PLACES]
        pairs = pairs[np.sort(largest)]
    places = []
    for row, column in pairs:
        plane, label = int(indices[row]), kept[column]
        a, b = current[..., plane], earlier[..., plane]
        position = central(*np.nonzero((a != b) & ((a == label) | (b == label))))
        position.insert(axis, plane)
        places.append(
            Place(
                label_id=label,
                added=int(gained[row, label]),
                removed=int(lost[row, label]),
                position=position,
                axis=axis,
                index=plane,
            )
        )
    return Difference(
        added={label: int(gained[:, label].sum()) for label in kept},
        removed={label: int(lost[:, label].sum()) for label in kept},
        places=places,
        omitted=omitted,
    )


def image_changes(
    now: Mask,
    before: Mask,
    labels: Iterable[int],
    within: Binary | None = None,
    origin: tuple[int, int] = (0, 0),
) -> Difference:
    """Per label, the pixels gained and lost, and the connected areas that hold them.

    `origin` is the [row, column] of the first pixel of these label maps in the source
    image, so that a region reports its places where they lie in the image.
    """
    kept = sorted(set(labels) - {0})
    differs = now != before
    if within is not None:
        differs &= within
    gained = np.bincount(now[differs], minlength=256)
    lost = np.bincount(before[differs], minlength=256)
    found: list[tuple[int, Place]] = []
    omitted = 0
    for label in kept:
        if not gained[label] + lost[label]:
            continue
        mine = differs & ((now == label) | (before == label))
        areas, count = ndimage.label(mine, structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(areas.ravel(), minlength=count + 1)[1:]
        chosen = np.argsort(-sizes, kind="stable")[:PLACES]
        omitted += count - len(chosen)
        boxes = ndimage.find_objects(areas)
        for number in sorted(int(n) + 1 for n in chosen):
            box = boxes[number - 1]
            part = areas[box] == number
            added = int(np.count_nonzero(part & (now[box] == label)))
            row, column = central(*np.nonzero(part))
            top, left = box[0].start + origin[0], box[1].start + origin[1]
            found.append(
                (
                    int(sizes[number - 1]),
                    Place(
                        label_id=label,
                        added=added,
                        removed=int(sizes[number - 1]) - added,
                        position=[top + row, left + column],
                        bounds=[
                            [top, left],
                            [box[0].stop - 1 + origin[0], box[1].stop - 1 + origin[1]],
                        ],
                    ),
                )
            )
    if len(found) > PLACES:
        omitted += len(found) - PLACES
        largest = sorted(range(len(found)), key=lambda n: -found[n][0])[:PLACES]
        found = [found[n] for n in sorted(largest)]
    return Difference(
        added={label: int(gained[label]) for label in kept},
        removed={label: int(lost[label]) for label in kept},
        places=sorted((place for _, place in found), key=lambda p: (p.position, p.label_id)),
        omitted=omitted,
    )


def structure_sites(mask: Mask, labels: Iterable[int]) -> dict[int, tuple[int, list[int] | None]]:
    """For each label, how much of it the label map holds and a cell inside it to jump to.

    The cell lies on the slice of a volume, along its third axis, that holds most of the label.
    """
    counts = label_counts(mask)
    kept = [label for label in set(labels) if label and counts[label]]
    sites: dict[int, tuple[int, list[int] | None]] = {
        label: (int(counts[label]), None) for label in labels
    }
    if mask.ndim == 2:
        for label in kept:
            sites[label] = (int(counts[label]), central(*np.nonzero(mask == label)))
        return sites
    if kept:
        areas = np.stack(
            [
                np.bincount(mask[..., index].ravel(), minlength=256)
                for index in range(mask.shape[-1])
            ]
        )
        for label in kept:
            index = int(np.argmax(areas[:, label]))
            position = central(*np.nonzero(mask[..., index] == label))
            sites[label] = (int(counts[label]), [*position, index])
    return sites


def model_part(
    mask: Mask,
    labels: Iterable[int],
    plane: tuple[int, int] | None = None,
    within: tuple[tuple[slice, slice], Binary] | None = None,
) -> Mask:
    """Only what a model wrote into a proposal: its labels, on its slice or in its region.

    The rest of a proposal's label map is the annotation the proposal was made on.
    """
    chosen = np.zeros(256, dtype=bool)
    chosen[[label for label in labels if label]] = True
    kept = chosen[mask]
    if plane is not None:
        axis, index = plane
        outside = np.ones(mask.shape[axis], dtype=bool)
        outside[index] = False
        np.moveaxis(kept, axis, 0)[outside] = False
    if within is not None:
        box, footprint = within
        inside = np.zeros(mask.shape, dtype=bool)
        inside[box] = footprint
        kept &= inside
    return np.where(kept, mask, 0).astype(np.uint8)
