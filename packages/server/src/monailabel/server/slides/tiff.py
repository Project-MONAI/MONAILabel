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

"""Structure of a tiled pyramidal TIFF, read without trusting its offsets or counts.

Only the fields a region read needs are interpreted, each in one way. Everything else
in the file is refused or never followed, so no second reader can disagree about it.
"""

import os
import struct
from dataclasses import dataclass, replace

from monailabel.core.errors import DomainError

# A slide has a handful of images. These bound the work a crafted file can ask for.
MAX_IFDS = 64
MAX_TAGS = 256
MAX_SUBIFDS = 32
MAX_LEVELS = 32
MAX_SIDE = 1 << 20
MIN_TILE, MAX_TILE = 16, 4096
MAX_TILES = 1 << 24
MAX_TABLES = 1 << 16
MAX_DESCRIPTION = 1 << 12

# Bytes per value for the field types that are read. Other types are never followed.
WIDTHS = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 13: 4, 16: 8, 18: 8}
CODES = {1: "B", 3: "H", 4: "I", 13: "I", 16: "Q", 18: "Q"}
INTEGERS = frozenset({3, 4, 16})

# Fields that decide where pixels are and how they are decoded.
LAYOUT = frozenset(
    {256, 257, 258, 259, 262, 266, 273, 274, 277, 279, 284, 317, 322, 323, 324, 325}
    | {330, 338, 339, 347}
)

NONE, LZW, JPEG, DEFLATE, DEFLATE_OLD = 1, 5, 7, 8, 32946
COMPRESSIONS = frozenset({NONE, LZW, JPEG, DEFLATE, DEFLATE_OLD})
GRAY, RGB, YCBCR = 1, 2, 6


class Unreadable(DomainError):
    """The file cannot be served as a slide."""

    def __init__(self, reason: str):
        super().__init__(f"This slide cannot be read: {reason}")


class Unsupported(Unreadable):
    """A well-formed image that uses a layout or encoding outside the supported set."""


@dataclass(frozen=True)
class Entry:
    kind: int
    count: int
    # Where the values are: inside the directory entry when they fit, elsewhere otherwise.
    position: int


@dataclass(frozen=True)
class Level:
    width: int
    height: int
    tile_width: int
    tile_height: int
    samples: int
    compression: int
    photometric: int
    predictor: int
    tables: bytes | None
    offsets: Entry
    counts: Entry

    @property
    def across(self) -> int:
        return -(-self.width // self.tile_width)

    @property
    def down(self) -> int:
        return -(-self.height // self.tile_height)

    @property
    def tiles(self) -> int:
        return self.across * self.down

    @property
    def tile_bytes(self) -> int:
        return self.tile_width * self.tile_height * self.samples

    @property
    def stored_limit(self) -> int:
        """The most bytes one stored tile may occupy."""
        if self.compression == NONE:
            return self.tile_bytes
        # No supported codec expands this much; a larger tile is not image data.
        return 2 * self.tile_bytes + 65536


@dataclass(frozen=True)
class Pyramid:
    order: str
    levels: tuple[Level, ...]
    microns_per_pixel: tuple[float, float] | None


class Source:
    """Positional reads of one open file. Safe to share between threads."""

    def __init__(self, descriptor: int, size: int):
        self.descriptor, self.size = descriptor, size

    def read(self, position: int, length: int) -> bytes:
        if position < 0 or length < 0 or position + length > self.size:
            raise Unreadable("it refers to data outside the file.")
        data = os.pread(self.descriptor, length, position)
        if len(data) != length:
            raise Unreadable("the file is shorter than it was when imported.")
        return data


class Directories:
    """Image file directories of one TIFF or BigTIFF."""

    def __init__(self, source: Source):
        self.source = source
        head = source.read(0, 8) if source.size >= 8 else b""
        self.order = {b"II": "<", b"MM": ">"}.get(head[:2], "")
        magic = struct.unpack(self.order + "H", head[2:4])[0] if self.order else 0
        if magic == 42:
            self.big = False
            self.first = struct.unpack(self.order + "I", head[4:8])[0]
        elif magic == 43:
            self.big = True
            size, zero, self.first = struct.unpack(self.order + "HHQ", source.read(4, 12))
            if size != 8 or zero != 0:
                raise Unreadable("its BigTIFF header is invalid.")
        else:
            raise Unreadable("it is not a TIFF file.")
        self.pointer = "Q" if self.big else "I"
        self.pointer_size = 8 if self.big else 4
        self.seen: set[int] = set()

    def directory(self, position: int) -> tuple[dict[int, Entry], int]:
        """Entries by tag and the position of the next directory, zero at the end."""
        # A directory reached twice is a loop, or two images sharing one header.
        if position in self.seen:
            raise Unreadable("its image directories form a loop.")
        if len(self.seen) >= MAX_IFDS + MAX_SUBIFDS:
            raise Unreadable("it has too many image directories.")
        self.seen.add(position)
        count_size = 8 if self.big else 2
        entry_size = 20 if self.big else 12
        (count,) = struct.unpack(
            self.order + ("Q" if self.big else "H"), self.source.read(position, count_size)
        )
        if not 1 <= count <= MAX_TAGS:
            raise Unreadable(f"an image directory has {count:,} fields.")
        start = position + count_size
        block = self.source.read(start, count * entry_size + self.pointer_size)
        entries: dict[int, Entry] = {}
        for index in range(count):
            at = index * entry_size
            tag, kind, values = struct.unpack(
                self.order + "HH" + self.pointer, block[at : at + 4 + self.pointer_size]
            )
            if tag in entries:
                # Readers differ on which copy of a repeated field wins. Some writers
                # repeat the description, which does not change how pixels are read.
                if tag in LAYOUT:
                    raise Unreadable(f"field {tag} is repeated in one image directory.")
                continue
            value = at + 4 + self.pointer_size
            if values * WIDTHS.get(kind, 1) <= self.pointer_size:
                where = start + value
            else:
                (where,) = struct.unpack(
                    self.order + self.pointer, block[value : value + self.pointer_size]
                )
            entries[tag] = Entry(kind, values, where)
        (following,) = struct.unpack(self.order + self.pointer, block[count * entry_size :])
        return entries, following

    def integers(self, entry: Entry, kinds: frozenset[int], most: int) -> tuple[int, ...]:
        if entry.kind not in kinds or not 1 <= entry.count <= most:
            raise Unreadable("a field has an unexpected type or length.")
        data = self.source.read(entry.position, entry.count * WIDTHS[entry.kind])
        return struct.unpack(f"{self.order}{entry.count}{CODES[entry.kind]}", data)

    def one(self, entries: dict[int, Entry], tag: int, default: int | None = None) -> int:
        entry = entries.get(tag)
        if entry is None:
            if default is None:
                raise Unreadable(f"required field {tag} is missing.")
            return default
        return self.integers(entry, INTEGERS, 1)[0]

    def table(self, entry: Entry, kinds: frozenset[int], tiles: int) -> Entry:
        if entry.kind not in kinds or entry.count != tiles:
            raise Unreadable("its tile index does not match the image size.")
        if entry.position + tiles * WIDTHS[entry.kind] > self.source.size:
            raise Unreadable("it refers to data outside the file.")
        return entry

    def level(self, entries: dict[int, Entry]) -> Level:
        width, height = self.one(entries, 256), self.one(entries, 257)
        if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
            raise Unsupported("the image is larger than 1,048,576 pixels on a side.")
        if not {322, 323, 324, 325} <= entries.keys():
            raise Unsupported("the image is stored in strips, not tiles.")
        if entries.keys() & {273, 279}:
            raise Unreadable("an image is stored both in strips and in tiles.")
        tile_width, tile_height = self.one(entries, 322), self.one(entries, 323)
        if not (MIN_TILE <= tile_width <= MAX_TILE and MIN_TILE <= tile_height <= MAX_TILE):
            raise Unsupported(f"tiles must be {MIN_TILE} to {MAX_TILE:,} pixels on a side.")
        samples = self.one(entries, 277, 1)
        compression = self.one(entries, 259, NONE)
        photometric = self.one(entries, 262)
        if compression not in COMPRESSIONS:
            raise Unsupported(
                f"compression {compression} is not supported. "
                "Use JPEG, LZW, Deflate or uncompressed tiles."
            )
        colour = (samples, photometric)
        if colour not in {(1, GRAY), (3, RGB)} and (colour != (3, YCBCR) or compression != JPEG):
            raise Unsupported("tiles must be 8-bit grayscale or RGB without extra channels.")
        bits = entries.get(258)
        if (
            bits is None
            or bits.count != samples
            or set(self.integers(bits, frozenset({3}), 3)) != {8}
        ):
            raise Unsupported("tiles must be 8-bit grayscale or RGB without extra channels.")
        formats = entries.get(339)
        if 338 in entries or (
            formats and set(self.integers(formats, frozenset({3}), samples)) != {1}
        ):
            raise Unsupported("tiles must be 8-bit grayscale or RGB without extra channels.")
        predictor = self.one(entries, 317, 1)
        if predictor not in {1, 2} or (predictor == 2 and compression in {NONE, JPEG}):
            raise Unsupported("its predictor is not supported.")
        if (
            self.one(entries, 284, 1) != 1
            or self.one(entries, 274, 1) != 1
            or self.one(entries, 266, 1) != 1
        ):
            raise Unsupported("separate colour planes, rotation and reversed bits are refused.")
        level = Level(
            width,
            height,
            tile_width,
            tile_height,
            samples,
            compression,
            photometric,
            predictor,
            None,
            entries[324],
            entries[325],
        )
        if level.tiles > MAX_TILES:
            raise Unsupported(f"an image has more than {MAX_TILES:,} tiles.")
        self.table(level.offsets, frozenset({4, 16}), level.tiles)
        self.table(level.counts, INTEGERS, level.tiles)
        tables = entries.get(347)
        if compression != JPEG or tables is None:
            return level
        if tables.kind not in {1, 7} or not 4 <= tables.count <= MAX_TABLES:
            raise Unreadable("its JPEG tables are invalid.")
        return replace(level, tables=self.source.read(tables.position, tables.count))

    def microns(self, entries: dict[int, Entry]) -> tuple[float, float] | None:
        """Pixel size when the file states a plausible one; scanners differ in where."""
        description = entries.get(270)
        if description and description.kind == 2 and description.count:
            text = self.source.read(
                description.position, min(description.count, MAX_DESCRIPTION)
            ).decode("latin-1")
            # The text ends at its terminator, which may directly follow the last value.
            text = text.split("\0", 1)[0]
            if text.startswith("Aperio"):
                for field in text.split("|"):
                    name, _, value = field.partition("=")
                    if name.strip() == "MPP":
                        try:
                            size = float(value)
                        except ValueError:
                            break
                        return (size, size) if 0.01 <= size <= 100 else None
        unit = {2: 25400.0, 3: 10000.0}.get(self.one(entries, 296, 2))
        sizes = []
        for tag in (282, 283):
            entry = entries.get(tag)
            if unit is None or entry is None or entry.kind != 5 or entry.count != 1:
                return None
            over, under = struct.unpack(self.order + "II", self.source.read(entry.position, 8))
            if not over or not under:
                return None
            sizes.append(unit * under / over)
        # 72 dpi and similar defaults are page layout values, not a scanner's pixel size.
        if all(0.01 <= size <= 100 for size in sizes):
            return sizes[0], sizes[1]
        return None


def reduced(base: Level, previous: Level, level: Level) -> bool:
    """Whether `level` is the same picture as `base` at a lower resolution."""
    return (
        level.samples == base.samples
        and level.width < previous.width
        and level.height < previous.height
        # Within a pixel of the same aspect ratio; a thumbnail or label image is not.
        and abs(level.width * base.height - level.height * base.width)
        <= max(base.width, base.height)
    )


def pyramid(source: Source) -> Pyramid:
    directories = Directories(source)
    if not directories.first:
        raise Unreadable("it contains no image.")
    entries, following = directories.directory(directories.first)
    base = directories.level(entries)
    levels = [base]
    candidates: list[dict[int, Entry]] = []
    children = entries.get(330)
    if children is not None:
        # Reduced levels listed by the full-resolution image. Their own lists are not followed.
        for position in directories.integers(children, frozenset({4, 13, 16, 18}), MAX_SUBIFDS):
            candidates.append(directories.directory(position)[0])
    else:
        # One image after another, as Aperio SVS stores its levels among other pictures.
        pages = 1
        while following:
            pages += 1
            if pages > MAX_IFDS:
                raise Unreadable(f"it has more than {MAX_IFDS} images.")
            page, following = directories.directory(following)
            candidates.append(page)
    for candidate in candidates:
        try:
            level = directories.level(candidate)
        except Unsupported:
            continue
        if len(levels) < MAX_LEVELS and reduced(base, levels[-1], level):
            levels.append(level)
    return Pyramid(directories.order, tuple(levels), directories.microns(entries))
