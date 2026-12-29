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

"""An area of a whole slide that is larger than one region, annotated in tiles.

The area is divided into regions, each within the pixel limit of a region and with a label
map of its own. A model reads one tile at a time with some context around it and writes only
the part of the tile that no other tile writes, so every pixel of the area is labeled once.
"""

from dataclasses import dataclass

from pydantic import Field

from monailabel.core.errors import DomainError
from monailabel.core.models import Contract, ImageRegion, ImageTiling
from monailabel.core.tiling import ImageTile

MAX_AREA_TILES = 4096
# Sixteen regions of the largest size: what one request may leave as label maps to review.
MAX_AREA_PIXELS = 16 * 16_777_216
# The longest side of a region made for an area: a square of it is the pixel limit of a region.
REGION_SIDE = 4096


class SlideArea(Contract):
    """A rectangle on the full-resolution grid of a whole slide."""

    x: int = Field(strict=True, ge=0, le=2**31 - 1)
    y: int = Field(strict=True, ge=0, le=2**31 - 1)
    width: int = Field(strict=True, ge=1, le=2**31 - 1)
    height: int = Field(strict=True, ge=1, le=2**31 - 1)


class SlideAreaRequest(Contract):
    area: SlideArea
    model_id: str | None = None
    label_ids: list[int] | None = Field(default=None, min_length=1, max_length=32)
    prompt: str = Field(default="", max_length=8000)
    image_tiling: ImageTiling = Field(default_factory=ImageTiling)
    # Tiles leave this server only when the person who asked has agreed to it.
    allow_remote: bool = False


@dataclass(frozen=True)
class AreaCell:
    """One region of an area and the tiles that write it, on the slide's grid."""

    region: ImageRegion
    tiles: list[ImageTile]


def tile_count(area: SlideArea, tiling: ImageTiling) -> int:
    step = tiling.tile_size - 2 * tiling.overlap
    return -(-area.width // step) * -(-area.height // step)


def area_cells(area: SlideArea, tiling: ImageTiling) -> list[AreaCell]:
    """The regions that cover an area, row by row, each with its tiles."""
    step = tiling.tile_size - 2 * tiling.overlap
    count = tile_count(area, tiling)
    if count > MAX_AREA_TILES:
        raise DomainError(
            f"This area needs {count:,} tiles of {step} × {step} pixels. One request annotates "
            f"at most {MAX_AREA_TILES:,} tiles: select a smaller area, or use larger tiles.",
            code="slide_area_too_large",
        )
    if area.width * area.height > MAX_AREA_PIXELS:
        raise DomainError(
            f"This area holds {area.width * area.height:,} pixels. One request annotates at "
            f"most {MAX_AREA_PIXELS:,} pixels: select a smaller area.",
            code="slide_area_too_large",
        )

    def spans(length: int) -> list[tuple[int, int]]:
        # Regions of nearly equal size whose borders lie on tile borders.
        steps = -(-length // step)
        regions = -(-steps // (REGION_SIDE // step))
        side = -(-steps // regions) * step
        return [(start, min(start + side, length)) for start in range(0, length, side)]

    def clipped(left: int, top: int, right: int, bottom: int) -> ImageRegion:
        left, top = max(0, left), max(0, top)
        right, bottom = min(area.width, right), min(area.height, bottom)
        return ImageRegion(x=area.x + left, y=area.y + top, width=right - left, height=bottom - top)

    margin = tiling.overlap
    cells = []
    for top, bottom in spans(area.height):
        for left, right in spans(area.width):
            tiles = []
            for y in range(top, bottom, step):
                for x in range(left, right, step):
                    end_x, end_y = min(x + step, right), min(y + step, bottom)
                    tiles.append(
                        ImageTile(
                            # Context also comes from across a border between two regions.
                            read=clipped(x - margin, y - margin, end_x + margin, end_y + margin),
                            write=clipped(x, y, end_x, end_y),
                        )
                    )
            cells.append(AreaCell(region=clipped(left, top, right, bottom), tiles=tiles))
    return cells
