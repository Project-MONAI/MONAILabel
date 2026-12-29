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

"""Scribbles and lassos as pixels of the source grid; a viewer sends vertices only."""

import numpy as np
from numpy.typing import NDArray

from monailabel.core.errors import DomainError
from monailabel.core.models import PromptStroke

ONE_SLICE = "Draw each scribble or lasso on one source slice."
NO_AREA = "Draw a lasso that encloses an area."
OUTSIDE = "Move or clear hints outside the source image before running inference."


def stroke_slice(stroke: PromptStroke, preferred: int | None = None) -> tuple[int, int] | None:
    """The source axis and index of the slice a 3D stroke was drawn on, if it has one.

    All vertices then share one index along that axis. A straight or single-vertex
    stroke fits more than one axis; the open slice's axis is taken when it is one.
    """
    points = np.rint(np.asarray(stroke.coordinates, dtype=np.float64)).astype(np.int64)
    flat = [axis for axis in range(points.shape[1]) if np.all(points[:, axis] == points[0, axis])]
    if not flat:
        return None
    axis = preferred if preferred in flat else flat[0]
    return axis, int(points[0, axis])


def line_pixels(
    points: NDArray[np.float64], shape: tuple[int, ...], thickness: float
) -> NDArray[np.bool_]:
    """Pixels whose centre lies within half the thickness of the line through the points."""
    pixels = np.zeros(shape, dtype=bool)
    radius = thickness / 2
    reach = int(np.ceil(radius))
    span = np.arange(-reach, reach + 1)
    offsets = np.stack(np.meshgrid(span, span, indexing="ij"), axis=-1).reshape(-1, 2)
    nearest = ~offsets.any(axis=1)
    ends = points[1:] if len(points) > 1 else points
    # One segment at a time keeps the scratch space to the length of that segment.
    for start, end in zip(points[: len(ends)], ends, strict=True):
        steps = max(1, int(np.ceil(np.linalg.norm(end - start) * 2)))
        along = start + (end - start) * np.linspace(0, 1, steps + 1)[:, None]
        cells = np.rint(along)[:, None, :] + offsets[None]
        # The cell a sample falls in always counts, so a thin line stays connected.
        near = (((cells - along[:, None, :]) ** 2).sum(axis=-1) <= radius**2) | nearest
        inside = near & (cells >= 0).all(axis=-1) & (cells < shape).all(axis=-1)
        chosen = cells[inside].astype(np.intp)
        pixels[chosen[:, 0], chosen[:, 1]] = True
    return pixels


def polygon_pixels(points: NDArray[np.float64], shape: tuple[int, ...]) -> NDArray[np.bool_]:
    """Pixels whose centre lies inside the closed outline, by the even-odd rule."""
    pixels = np.zeros(shape, dtype=bool)
    first = max(0, int(np.ceil(points[:, 0].min())))
    last = min(shape[0] - 1, int(np.floor(points[:, 0].max())))
    if first > last:
        return pixels
    rows = np.arange(first, last + 1, dtype=np.float64)[:, None]
    start, end = points, np.roll(points, -1, axis=0)
    # Half-open in the row direction, so a vertex on a row centre is crossed once.
    crossed = (start[:, 0] <= rows) != (end[:, 0] <= rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        column = start[:, 1] + (rows - start[:, 0]) * (end[:, 1] - start[:, 1]) / (
            end[:, 0] - start[:, 0]
        )
    row, edge = np.nonzero(crossed)
    # Each crossing flips every centre at or right of it. Counting modulo 256 keeps parity.
    flips = np.zeros((len(rows), shape[1] + 1), dtype=np.uint8)
    np.add.at(flips, (row, np.clip(np.ceil(column[row, edge]), 0, shape[1]).astype(np.intp)), 1)
    pixels[first : last + 1] = np.cumsum(flips[:, :-1], axis=1, dtype=np.uint8) % 2 == 1
    return pixels


def stroke_pixels(
    stroke: PromptStroke,
    shape: tuple[int, ...],
    *,
    filled: bool,
    thickness: float = 1,
    preferred: int | None = None,
) -> tuple[tuple[int, int] | None, NDArray[np.bool_]]:
    """One stroke on the source grid: the axis and index of its slice, and its pixels there.

    A scribble marks a line of the given thickness. A lasso marks the area its outline
    encloses, with the outline itself. A 2D image is its own slice.
    """
    points = np.asarray(stroke.coordinates, dtype=np.float64)
    if points.shape[1] != len(shape) or np.any(points > np.asarray(shape) - 1):
        raise DomainError(OUTSIDE)
    where = None
    if len(shape) == 3:
        where = stroke_slice(stroke, preferred)
        if where is None:
            raise DomainError(ONE_SLICE)
        shape = tuple(size for axis, size in enumerate(shape) if axis != where[0])
        points = np.delete(points, where[0], axis=1)
    if not filled:
        return where, line_pixels(points, shape, thickness)
    pixels = polygon_pixels(points, shape)
    if not pixels.any():
        raise DomainError(NO_AREA)
    return where, pixels | line_pixels(np.vstack([points, points[:1]]), shape, 1)
