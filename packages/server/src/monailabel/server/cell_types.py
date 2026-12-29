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

"""Cell types of a 2D annotation, checked against the label map they describe.

A cell type names an object by one of its pixels. The label map stays the only record of
where objects are, so nothing here is read by training or evaluation.
"""

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage  # type: ignore[import-untyped]

from monailabel.core.errors import DomainError
from monailabel.core.geometry import region_pixels
from monailabel.core.models import CellType, ImageRegion

MAX_CELL_TYPES = 4096

Objects = dict[tuple[int, int], list[CellType]]


def order(cell: CellType) -> tuple[int, int, int, str]:
    return cell.label_id, cell.y, cell.x, cell.category


def object_keys(cells: list[CellType], mask: NDArray[np.uint8]) -> list[tuple[int, int]]:
    """For each cell type, the object it names: pixels of one label that touch along an edge."""
    keys = [(0, 0)] * len(cells)
    for label_id in {cell.label_id for cell in cells}:
        components = ndimage.label(mask == label_id)[0]
        for index, cell in enumerate(cells):
            if cell.label_id == label_id:
                keys[index] = (label_id, int(components[cell.y, cell.x]))
    return keys


def objects(cells: list[CellType], mask: NDArray[np.uint8]) -> Objects:
    """Cell types by the object they name, each object's in a fixed order."""
    cells = sorted(cells, key=order)
    found: Objects = {}
    for key, cell in zip(object_keys(cells, mask), cells, strict=True):
        found.setdefault(key, []).append(cell)
    return found


def on_label(cell: CellType, mask: NDArray[np.uint8]) -> bool:
    height, width = mask.shape
    return cell.y < height and cell.x < width and bool(mask[cell.y, cell.x] == cell.label_id)


def checked(
    cells: list[CellType], mask: NDArray[np.uint8], labels: dict[int, str]
) -> list[CellType]:
    """One cell type per object of the mask, or the sentence that says what does not match."""
    if len(cells) > MAX_CELL_TYPES:
        raise DomainError(
            f"An annotation holds at most {MAX_CELL_TYPES:,} cell types, and this one has "
            f"{len(cells):,}. Submit fewer classified objects."
        )
    for cell in cells:
        if not on_label(cell, mask):
            name = labels.get(cell.label_id, f"label {cell.label_id}")
            raise DomainError(
                f"The cell type {cell.category} at ({cell.x}, {cell.y}) is not on a {name} "
                "object of the submitted mask. Submit cell types with the mask they describe."
            )
    kept = []
    for (label_id, _), named in objects(cells, mask).items():
        first = named[0]
        other = next((cell for cell in named if cell.category != first.category), None)
        if other:
            raise DomainError(
                f"The cell types {first.category} at ({first.x}, {first.y}) and "
                f"{other.category} at ({other.x}, {other.y}) name the same {labels[label_id]} "
                "object of the submitted mask. Separate the objects, or give the object "
                "one cell type."
            )
        kept.append(first)
    return sorted(kept, key=order)


def carried(cells: list[CellType], mask: NDArray[np.uint8]) -> list[CellType]:
    """The cell types whose object is still there, and still one object with one type."""
    named = objects([cell for cell in cells if on_label(cell, mask)], mask)
    return sorted(
        (found[0] for found in named.values() if len({cell.category for cell in found}) == 1),
        key=order,
    )


def resolve(
    stated: list[CellType] | None,
    saved: list[CellType] | None,
    mask: NDArray[np.uint8],
    covered: NDArray[np.bool_] | None,
    labels: dict[int, str],
) -> list[CellType] | None:
    """The cell types of a new revision with `mask`, replacing one that had `saved`.

    Stated cell types are refused when they do not describe the mask. A client that states
    none does not know of them, so the saved ones stay with the objects that are still
    there. `covered` marks the pixels of a submission by region: as for the mask, only what
    is stated inside it counts, and what was saved outside it is kept.
    """
    if mask.ndim != 2:
        if stated:
            raise DomainError("Cell types describe the objects of a 2D image.")
        return None
    if stated is None:
        return carried(saved or [], mask) or None
    cells = list(stated)
    if covered is not None:
        height, width = mask.shape
        cells = [
            cell for cell in cells if cell.y >= height or cell.x >= width or covered[cell.y, cell.x]
        ] + [cell for cell in saved or [] if not covered[cell.y, cell.x]]
    return checked(cells, mask, labels) or None


def same(
    first: list[CellType] | None, second: list[CellType] | None, mask: NDArray[np.uint8]
) -> bool:
    """Whether two lists give the objects of one mask the same types, whichever pixels name them."""
    if not first and not second:
        return True
    if not first or not second or any(not on_label(cell, mask) for cell in (*first, *second)):
        return False
    cells = [*first, *second]
    keys = object_keys(cells, mask)
    types = [(key, cell.category) for key, cell in zip(keys, cells, strict=True)]
    return set(types[: len(first)]) == set(types[len(first) :])


def within(cells: list[CellType] | None, region: ImageRegion) -> list[CellType] | None:
    """The cell types whose pixel lies in a region of the image."""
    footprint = region_pixels(region)
    return [
        cell
        for cell in cells or []
        if 0 <= cell.x - region.x < region.width
        and 0 <= cell.y - region.y < region.height
        and footprint[cell.y - region.y, cell.x - region.x]
    ] or None
