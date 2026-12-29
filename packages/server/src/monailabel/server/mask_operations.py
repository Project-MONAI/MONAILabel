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

"""Preview local source-grid changes without touching the saved annotation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage  # type: ignore[import-untyped]

from monailabel.core.errors import DomainError
from monailabel.core.inspection import Finding, MaskOperation
from monailabel.core.ports import Mask

Binary = NDArray[np.bool_]

# A slice out of line with the slice before it and the slice after it.
DROPPED = "Area at most half of both neighboring slices"
JUMPED = "Area at least twice both neighboring slices"


def planes(mask: Mask, edit: MaskOperation) -> Mask:
    stack = np.moveaxis(mask, edit.axis, 0) if mask.ndim == 3 else mask[None, ...]
    if not 0 <= edit.first <= edit.last < len(stack):
        raise DomainError("Select an inclusive range inside the image.")
    return stack[edit.first : edit.last + 1]


def inspect(mask: Mask, edit: MaskOperation) -> list[Finding]:
    stack = planes(mask, edit)
    areas = np.count_nonzero(stack == edit.label_id, axis=(1, 2))
    occupied = np.flatnonzero(areas)
    if not len(occupied):
        return [Finding(index=edit.first, text="Empty in selected scope")]
    findings = []
    previous = 0

    def size(n: int) -> int:
        """The label's area on a slice of the scope, and nothing outside the scope."""
        return int(areas[n]) if 0 <= n < len(areas) else 0

    for n in range(int(occupied[0]), int(occupied[-1]) + 1):
        index = n + edit.first
        plane = stack[n] == edit.label_id
        area = int(areas[n])

        def flag(text: str, pixels: Binary = plane, source: int = index) -> None:
            point = list(map(int, np.unravel_index(int(np.argmax(pixels)), pixels.shape)))
            if mask.ndim == 3:
                point.insert(edit.axis, source)
            findings.append(Finding(index=source, text=text, position=point))

        if not area:
            if previous:
                flag("Gap between annotated slices", stack[n - 1] == edit.label_id)
        else:
            # A label narrows to nothing at both ends, so its area there halves or doubles
            # from one slice to the next on any good mask. A slice is compared with both
            # neighbors instead: a taper rises or falls and is never out of line with both.
            before, after = size(n - 1), size(n + 1)
            if before and after:
                if 2 * area <= min(before, after):
                    flag(DROPPED)
                # A slice between the first and last slices of a short label is larger than
                # both for the same reason, so a neighbor that is an end does not count.
                elif area >= 2 * max(before, after) and size(n - 2) and size(n + 2):
                    flag(JUMPED)
            if area >= plane.size * 0.9:
                flag("Covers at least 90% of slice")
            regions, count = ndimage.label(plane)
            if count > 1:
                sizes = np.bincount(regions.ravel())[1:]
                flag(
                    f"{count} disconnected regions",
                    regions == (int(sizes.argmin()) + 1),
                )
            holes = ndimage.binary_fill_holes(plane) & ~plane
            if holes.any():
                flag("Enclosed gap", holes)
        previous = area
        if len(findings) >= 200:
            findings.append(Finding(index=index, text="Narrow the range for further checks"))
            break
    return findings


def distance(mask: Binary, spacing: list[float]) -> NDArray[np.float64]:
    return np.asarray(
        ndimage.distance_transform_edt(mask, sampling=spacing)
        - ndimage.distance_transform_edt(~mask, sampling=spacing),
        dtype=np.float64,
    )


def transform(mask: Mask, edit: MaskOperation, affine: list[list[float]] | None) -> Mask:
    result = mask.copy()
    selected = planes(result, edit)
    binary = selected == edit.label_id
    # Single-slice operations are 2D. Multi-slice connected components are 3D.
    target = binary[0] if len(selected) == 1 else binary
    op = edit.operation
    if op == "interpolate":
        if len(binary) < 3 or not binary[0].any() or not binary[-1].any():
            raise DomainError(
                "Choose two annotated endpoints with at least one slice between them."
            )
        spacing = [1.0, 1.0]
        if affine:
            spacing = [
                float(np.linalg.norm(np.asarray(affine)[:3, i])) for i in range(3) if i != edit.axis
            ]
        # Preserve every existing keyframe and interpolate only the empty planes.
        keys = np.flatnonzero(binary.any(axis=(1, 2)))
        for start, end in zip(keys[:-1], keys[1:], strict=True):
            if end - start < 2:
                continue
            left, right = (
                distance(binary[start], spacing),
                distance(binary[end], spacing),
            )
            for i in range(start + 1, end):
                binary[i] = left * (end - i) + right * (i - start) > 0
    elif op in ("largest", "remove"):
        labels, count = ndimage.label(target)
        if count:
            if op == "largest":
                target[:] = labels == (1 + np.bincount(labels.ravel())[1:].argmax())
            else:
                point = list(edit.position or [])
                if len(point) != mask.ndim or any(
                    i >= size for i, size in zip(point, mask.shape, strict=True)
                ):
                    raise DomainError("Pick an object on the image.")
                n = point.pop(edit.axis) - edit.first if mask.ndim == 3 else 0
                if not 0 <= n < len(binary) or not binary[n, point[0], point[1]]:
                    raise DomainError("Pick the target label within the selected range.")
                key = tuple([n, *point] if target.ndim == 3 else point)
                target[labels == labels[key]] = False
    elif op == "fill":
        for plane in binary:
            plane[:] = ndimage.binary_fill_holes(plane)
    elif op == "smooth":
        target[:] = ndimage.median_filter(target, size=3, mode="nearest")
    elif op == "expand":
        target[:] = ndimage.binary_dilation(target)
    elif op == "shrink":
        target[:] = ndimage.binary_erosion(target)
    elif op == "clear":
        target.fill(False)
    else:
        raise DomainError("Choose an edit operation.")
    selected[selected == edit.label_id] = 0
    selected[binary & (selected == 0)] = edit.label_id
    return result
