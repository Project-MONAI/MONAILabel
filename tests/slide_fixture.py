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

"""Write tiled pyramidal TIFFs field by field, so tests can also write damaged ones."""

import io
import struct
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import imagecodecs
import numpy as np
from PIL import Image

BYTE, ASCII, SHORT, LONG, RATIONAL, UNDEFINED, LONG8 = 1, 2, 3, 4, 5, 7, 16
WIDTHS = {BYTE: 1, ASCII: 1, SHORT: 2, LONG: 4, RATIONAL: 8, UNDEFINED: 1, LONG8: 8}
CODES = {BYTE: "B", SHORT: "H", LONG: "I", LONG8: "Q"}
NONE, LZW, JPEG, DEFLATE = 1, 5, 7, 8
GRAY, RGB, YCBCR = 1, 2, 6

Tags = dict[int, tuple[int, list[int] | bytes] | None]


class Writer:
    def __init__(self, stream: BinaryIO, *, big: bool = False, order: str = "<"):
        self.stream, self.big, self.order = stream, big, order
        self.pointer = "Q" if big else "I"
        self.inline = 8 if big else 4
        stream.write(b"\0" * (16 if big else 8))

    def blob(self, data: bytes) -> int:
        position = self.stream.tell()
        self.stream.write(data + b"\0" * (len(data) % 2))
        return position

    def directory(self, tags: Tags, following: int = 0) -> int:
        entries = []
        for tag, value in sorted((t, v) for t, v in tags.items() if v is not None):
            kind, values = value
            data = (
                values
                if isinstance(values, bytes)
                else struct.pack(f"{self.order}{len(values)}{CODES[kind]}", *values)
            )
            count = len(data) // WIDTHS[kind]
            if len(data) <= self.inline:
                data = data.ljust(self.inline, b"\0")
            else:
                data = struct.pack(self.order + self.pointer, self.blob(data))
            entries.append(struct.pack(self.order + "HH" + self.pointer, tag, kind, count) + data)
        position = self.stream.tell()
        self.stream.write(
            struct.pack(self.order + ("Q" if self.big else "H"), len(entries))
            + b"".join(entries)
            + struct.pack(self.order + self.pointer, following)
        )
        return position

    def finish(self, first: int) -> None:
        self.stream.seek(0)
        mark = b"II" if self.order == "<" else b"MM"
        if self.big:
            self.stream.write(mark + struct.pack(self.order + "HHHQ", 43, 8, 0, first))
        else:
            self.stream.write(mark + struct.pack(self.order + "HI", 42, first))


def jpeg(tile: np.ndarray, *, stored_rgb: bool = False, quality: int = 90) -> bytes:
    """A baseline JPEG; `stored_rgb` keeps RGB components instead of converting to YCbCr."""
    with io.BytesIO() as stream:
        image = Image.fromarray(tile[..., 0] if tile.shape[-1] == 1 else tile)
        image.save(stream, "JPEG", quality=quality, keep_rgb=stored_rgb)
        return stream.getvalue()


def split_tables(stream: bytes) -> tuple[bytes, bytes]:
    """Move quantization and Huffman tables out of a JPEG, as scanners store tiles."""
    tables, rest, at = b"", b"", 2
    while stream[at + 1] != 0xDA:
        size = 2 + int.from_bytes(stream[at + 2 : at + 4], "big")
        if stream[at + 1] in {0xDB, 0xC4}:
            tables += stream[at : at + size]
        else:
            rest += stream[at : at + size]
        at += size
    return b"\xff\xd8" + tables + b"\xff\xd9", b"\xff\xd8" + rest + stream[at:]


@dataclass
class Level:
    pixels: np.ndarray | None = None
    tile: int = 64
    compression: int = NONE
    predictor: int = 1
    photometric: int | None = None
    shared_tables: bool = False
    # For slides too large to hold: (width, height) and the stored bytes of each tile.
    size: tuple[int, int] | None = None
    stored: Callable[[int, int], bytes] | None = None
    tables: bytes | None = None
    # Replaces fields of the written directory; None removes one.
    tags: Tags = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        if self.pixels is None:
            assert self.size
            return self.size[1], self.size[0], 3
        return self.pixels.shape[0], self.pixels.shape[1], self.pixels.shape[2]

    def colour(self) -> int:
        if self.photometric is not None:
            return self.photometric
        if self.shape[2] == 1:
            return GRAY
        return YCBCR if self.compression == JPEG else RGB

    def encode(self, tile: np.ndarray) -> bytes:
        if self.compression == JPEG:
            data = jpeg(tile, stored_rgb=self.colour() == RGB)
            if self.shared_tables:
                self.tables, data = split_tables(data)
            return data
        if self.predictor == 2:
            tile = np.concatenate([tile[:, :1], np.diff(tile, axis=1)], axis=1)
        raw = tile.tobytes()
        if self.compression == LZW:
            return bytes(imagecodecs.lzw_encode(raw))
        return zlib.compress(raw) if self.compression == DEFLATE else raw

    def tiles(self) -> Iterator[bytes]:
        rows, columns, samples = self.shape
        for row in range(-(-rows // self.tile)):
            for column in range(-(-columns // self.tile)):
                if self.stored:
                    yield self.stored(column, row)
                    continue
                assert self.pixels is not None
                tile = np.zeros((self.tile, self.tile, samples), dtype=np.uint8)
                part = self.pixels[
                    row * self.tile : (row + 1) * self.tile,
                    column * self.tile : (column + 1) * self.tile,
                ]
                tile[: part.shape[0], : part.shape[1]] = part
                yield self.encode(tile)


def write_slide(
    path: Path,
    levels: list[Level],
    *,
    big: bool = False,
    order: str = "<",
    layout: str = "subifd",
    description: str | None = None,
) -> list[int]:
    """Write a pyramid and return where each level's directory starts.

    `layout` is "subifd", where the first image lists its reduced levels, or "pages",
    one image after another as Aperio SVS stores them.
    """
    with path.open("wb") as stream:
        writer = Writer(stream, big=big, order=order)
        directories: list[Tags] = []
        for index, level in enumerate(levels):
            offsets, counts = [], []
            for stored in level.tiles():
                offsets.append(writer.blob(stored))
                counts.append(len(stored))
            rows, columns, samples = level.shape
            tags: Tags = {
                254: (LONG, [1 if index else 0]),
                256: (LONG, [columns]),
                257: (LONG, [rows]),
                258: (SHORT, [8] * samples),
                259: (SHORT, [level.compression]),
                262: (SHORT, [level.colour()]),
                277: (SHORT, [samples]),
                284: (SHORT, [1]),
                322: (SHORT, [level.tile]),
                323: (SHORT, [level.tile]),
                324: (LONG8 if big else LONG, offsets),
                325: (LONG, counts),
            }
            if level.predictor != 1:
                tags[317] = (SHORT, [level.predictor])
            if level.tables:
                tags[347] = (UNDEFINED, level.tables)
            if level.colour() == YCBCR:
                tags[530] = (SHORT, [2, 2])
            if description and not index:
                tags[270] = (ASCII, description.encode() + b"\0")
            tags.update(level.tags)
            directories.append(tags)
        if layout == "subifd":
            positions = [writer.directory(tags) for tags in directories[1:]]
            if positions and 330 not in levels[0].tags:
                directories[0][330] = (LONG8 if big else LONG, positions)
            positions.insert(0, writer.directory(directories[0]))
        else:
            positions, following = [], 0
            for tags in reversed(directories):
                following = writer.directory(tags, following)
                positions.insert(0, following)
        writer.finish(positions[0])
    return positions


def picture(rows: int, columns: int, seed: int = 0, samples: int = 3) -> np.ndarray:
    """Smooth, position-dependent colour with some texture, so a misplaced tile shows."""
    generator = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:columns]
    planes = [
        x * 240 // max(columns - 1, 1),
        y * 240 // max(rows - 1, 1),
        (x + y) * 240 // max(rows + columns - 2, 1),
    ]
    noise = generator.integers(0, 12, (rows, columns, samples))
    return (np.stack(planes[:samples], axis=-1) + noise).astype(np.uint8)


def pyramid(pixels: np.ndarray, levels: int = 3, **options: object) -> list[Level]:
    """The picture and `levels - 1` reductions by two, each stored the same way."""
    return [Level(pixels[:: 2**n, :: 2**n], **options) for n in range(levels)]  # type: ignore[arg-type]


GROUND, INK = (230, 200, 220), (40, 30, 150)


def spots_region(
    x: int, y: int, width: int, height: int, spots: list[tuple[int, int, int]], step: int = 1
) -> np.ndarray:
    """Every `step`-th pixel of a rectangle of a spotted slide: dark in a disc (x, y, radius)."""
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    pixels[:] = GROUND

    def span(centre: int, radius: int, start: int, count: int) -> tuple[int, int]:
        first = max(0, -(-(centre - radius - start) // step))
        return first, min(count, (centre + radius - start) // step + 1)

    for cx, cy, radius in spots:
        left, right = span(cx, radius, x, width)
        top, bottom = span(cy, radius, y, height)
        if left >= right or top >= bottom:
            continue
        rows = (y + np.arange(top, bottom) * step - cy)[:, None]
        columns = (x + np.arange(left, right) * step - cx)[None, :]
        pixels[top:bottom, left:right][rows**2 + columns**2 <= radius**2] = INK
    return pixels


def spotted(
    width: int,
    height: int,
    spots: list[tuple[int, int, int]],
    levels: int = 4,
    tile: int = 256,
    compression: int = LZW,
) -> list[Level]:
    """A slide of any size, written tile by tile: light with a dark disc for each spot."""

    def level(n: int) -> Level:
        scale = 2**n
        encoder = Level(tile=tile, compression=compression)
        plain = encoder.encode(spots_region(0, 0, tile, tile, []))
        side = tile * scale

        def stored(column: int, row: int) -> bytes:
            x, y = column * side, row * side
            near = [
                (cx, cy, r)
                for cx, cy, r in spots
                if cx + r >= x and cx - r < x + side and cy + r >= y and cy - r < y + side
            ]
            return encoder.encode(spots_region(x, y, tile, tile, near, scale)) if near else plain

        return Level(
            size=(-(-width // scale), -(-height // scale)),
            tile=tile,
            compression=compression,
            stored=stored,
        )

    return [level(n) for n in range(levels)]
