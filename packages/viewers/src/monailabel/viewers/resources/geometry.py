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

"""Voxel-grid operations shared by the standalone Slicer bridge and its tests."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def slicer_reverses_slices(
    source_affine: NDArray[Any], loaded_affine: NDArray[Any], shape: list[int]
) -> bool:
    """Recognize Slicer's lossless K reversal when loading a left-handed grid.

    Keep Slicer's right-handed display grid; masks and prompts use source indices.
    Other geometry changes cannot be mapped by reversing slices and must fail.
    """
    if np.allclose(loaded_affine, source_affine, rtol=0, atol=1e-4):
        return False
    reversal = np.eye(4)
    reversal[2, 2], reversal[2, 3] = -1, shape[2] - 1
    if np.allclose(loaded_affine, source_affine @ reversal, rtol=0, atol=1e-4):
        return True
    raise ValueError("Loaded image geometry does not match its source voxel grid.")


def roi_geometry(
    affine: NDArray[Any], bounds: list[list[int]]
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Convert inclusive source-voxel bounds to an oriented physical box."""
    low, high = np.asarray(bounds, dtype=float)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(affine).all() or np.any(spacing <= 0) or np.any(high < low):
        raise ValueError("ROI geometry is invalid.")
    directions = affine[:3, :3] / spacing
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-5):
        raise ValueError("This ROI needs a volume grid with orthogonal voxel axes.")
    transform = np.eye(4)
    transform[:3, :3] = directions
    transform[:3, 3] = (affine @ np.append((low + high) / 2, 1))[:3]
    # Full voxel edges cover both endpoint slices, even for a one-slice ROI.
    return transform, (high - low + 1) * spacing


def source_slice(
    ras_to_ijk: NDArray[Any], xy_to_ras: NDArray[Any], shape: list[int], window: list[float]
) -> dict[str, Any]:
    xy_to_ijk = ras_to_ijk @ xy_to_ras
    # A source axis must be constant over the displayed plane. Oblique slices need
    # resampling and an inverse transform, which this first bridge does not guess.
    normal = np.cross(xy_to_ijk[:3, 0], xy_to_ijk[:3, 1])
    normal /= np.linalg.norm(normal)
    axis = int(np.argmax(np.abs(normal)))
    if abs(normal[axis]) < 0.99999:
        raise ValueError("Align the view with a source voxel plane before slice annotation.")
    index = int(round(xy_to_ijk[axis, 3]))
    if not 0 <= index < shape[axis]:
        raise ValueError("The selected view is outside the source volume.")
    source_axes = [i for i in range(3) if i != axis]
    horizontal, vertical = xy_to_ijk[:3, 0], -xy_to_ijk[:3, 1]
    column_axis, row_axis = int(np.argmax(np.abs(horizontal))), int(np.argmax(np.abs(vertical)))
    if (
        {column_axis, row_axis} != set(source_axes)
        or abs(horizontal[column_axis]) / np.linalg.norm(horizontal) < 0.99999
        or abs(vertical[row_axis]) / np.linalg.norm(vertical) < 0.99999
    ):
        raise ValueError("Align the in-plane view axes with the source grid before annotation.")
    return {
        "axis": axis,
        "index": index,
        "window": window,
        "orientation": {
            "transpose": row_axis != source_axes[0],
            "flip_rows": bool(vertical[row_axis] < 0),
            "flip_columns": bool(horizontal[column_axis] < 0),
        },
    }


def halve(points: list[list[float]]) -> list[list[float]]:
    """Drop every other vertex of a stroke and keep both of its ends."""
    kept = points[::2]
    return kept if len(points) % 2 else [*kept, points[-1]]


def simplify_stroke(
    points: list[list[float]], tolerance: float = 0.5, limit: int = 256
) -> list[list[float]]:
    """Reduce a freehand stroke to the vertices that keep its shape within the tolerance.

    A mouse reports many more positions than a model input needs, and a curve with fewer
    vertices is one a person can still correct by hand. The stroke keeps its drawing order.
    """
    path = np.asarray(points, dtype=float)
    if len(path) == 0:
        return []
    distinct = np.ones(len(path), dtype=bool)
    distinct[1:] = np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-9
    path = path[distinct]
    keep = np.zeros(len(path), dtype=bool)
    keep[[0, -1]] = True
    spans = [(0, len(path) - 1)]
    while spans:
        first, last = spans.pop()
        if last - first < 2:
            continue
        inner = path[first + 1 : last] - path[first]
        chord = path[last] - path[first]
        length = float(np.linalg.norm(chord))
        if length > 1e-9:
            along = np.clip(inner @ chord / length**2, 0.0, 1.0)
            distance = np.linalg.norm(inner - np.outer(along, chord), axis=1)
        else:
            # A stroke that returns to where it began has no chord to measure from.
            distance = np.linalg.norm(inner, axis=1)
        farthest = int(np.argmax(distance))
        if distance[farthest] > tolerance:
            middle = first + 1 + farthest
            keep[middle] = True
            spans += [(first, middle), (middle, last)]
    kept: list[list[float]] = path[keep].tolist()
    while len(kept) > limit:
        kept = halve(kept)
    return kept


def fit_strokes(
    strokes: list[list[list[float]]], each: int = 256, total: int = 4096
) -> list[list[list[float]]]:
    """Thin strokes to what one request may carry, the longest first."""
    fitted = []
    for stroke in strokes:
        while len(stroke) > each:
            stroke = halve(stroke)
        fitted.append(stroke)
    while sum(len(stroke) for stroke in fitted) > total:
        longest = max(range(len(fitted)), key=lambda index: len(fitted[index]))
        # Three vertices are the fewest that still outline an area.
        if len(fitted[longest]) <= 3:
            raise ValueError("Clear some scribbles or lassos before sending more.")
        fitted[longest] = halve(fitted[longest])
    return fitted


def merge_proposal(
    current: NDArray[np.uint8],
    proposed: NDArray[np.uint8],
    labels: list[int],
    scope: dict[str, Any] | None,
) -> NDArray[np.uint8]:
    """Replace only requested labels/voxels; preserve other unsaved local edits."""
    if current.shape != proposed.shape:
        raise ValueError("Proposal shape differs from the source voxel grid.")
    region: list[slice | int] = [slice(None)] * current.ndim
    if scope:
        region[scope["axis"]] = scope["index"]
    result = current.copy()
    target, source = result[tuple(region)], proposed[tuple(region)]
    target[np.isin(target, labels)] = 0
    selected = np.isin(source, labels)
    if np.any(selected & (target != 0)):
        raise ValueError("Proposal overlaps another locally edited label. Resolve scopes first.")
    target[selected] = source[selected]
    return result


def result_place(
    before: NDArray[np.uint8],
    after: NDArray[np.uint8],
    views: list[tuple[NDArray[Any], int, int]],
) -> list[int] | None:
    """Where to look when no slice view shows what a model's answer put into the mask.

    The result is every voxel that has a label after the answer and had another value before
    it. A view is the matrix from its pixels to source voxels, with its width and height in
    pixels. None when the result is empty or a view shows a voxel of it. Otherwise a voxel
    of the result on the slice of the acquisition where the result is largest: the one
    nearest to the centre of the result on that slice.
    """
    placed = (after != before) & (after != 0)
    if not placed.any():
        return None
    for to_voxels, width, height in views:
        # A view draws, at each of its pixels, the voxel that the pixel lies in.
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pixels = np.stack([x.ravel(), y.ravel(), np.zeros(x.size), np.ones(x.size)])
        voxels = np.rint((np.asarray(to_voxels) @ pixels)[:3]).astype(int)
        within = np.all((voxels >= 0) & (voxels < np.array(placed.shape)[:, None]), axis=0)
        if placed[tuple(voxels[:, within])].any():
            return None
    k = int(np.argmax(np.count_nonzero(placed, axis=(0, 1))))
    found = np.argwhere(placed[:, :, k])
    # A result in two parts has its centre between them, where none of it is.
    i, j = found[np.argmin(((found - found.mean(axis=0)) ** 2).sum(axis=1))]
    return [int(i), int(j), k]


def clear_labels(
    current: NDArray[np.uint8], labels: list[int], scope: dict[str, Any] | None
) -> NDArray[np.uint8]:
    """Clear foreground voxels on the source grid without changing the input mask."""
    if not labels or any(type(label) is not int or not 1 <= label <= 255 for label in labels):
        raise ValueError("Choose foreground labels to clear.")
    region: list[slice | int] = [slice(None)] * current.ndim
    if scope is not None:
        axis, index = scope.get("axis"), scope.get("index")
        if (
            current.ndim != 3
            or type(axis) is not int
            or not 0 <= axis < 3
            or type(index) is not int
            or not 0 <= index < current.shape[axis]
        ):
            raise ValueError("Clear request needs a valid source-volume slice.")
        region[axis] = index
    result = current.copy()
    selected = result[tuple(region)]
    selected[np.isin(selected, labels)] = 0
    return result
