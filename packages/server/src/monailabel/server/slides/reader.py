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

"""Read rectangular regions of a slide; memory follows the region, not the file."""

import os
import struct
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from monailabel.core.errors import DomainError, NotFound
from monailabel.core.models import ImageRegion, SlideInfo, SlideLevel
from monailabel.core.ports import Image
from monailabel.server.slides.codecs import check_tables, decode
from monailabel.server.slides.tiff import (
    CODES,
    WIDTHS,
    Entry,
    Level,
    Source,
    Unreadable,
    pyramid,
)
from monailabel.server.storage import Artifacts

# The largest region one read may assemble, shared with bounded 2D images.
MAX_REGION_PIXELS = 16 * 1024 * 1024
# Tiles decoded from each level when a slide is imported.
SAMPLED_TILES = 16
SCAN_ENTRIES = 1 << 16
OPEN_READERS = 8


class SlideReader:
    """One open slide. Its state never changes, so threads may share it."""

    def __init__(self, path: Path):
        self.descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            self.source = Source(self.descriptor, os.fstat(self.descriptor).st_size)
            self.pyramid = pyramid(self.source)
            for level in self.pyramid.levels:
                if level.tables is not None:
                    check_tables(level.tables)
        except BaseException:
            os.close(self.descriptor)
            raise

    def close(self) -> None:
        os.close(self.descriptor)

    @property
    def info(self) -> SlideInfo:
        return SlideInfo(
            levels=[SlideLevel(width=v.width, height=v.height) for v in self.pyramid.levels],
            microns_per_pixel=self.pyramid.microns_per_pixel,
        )

    def entries(self, entry: Entry, first: int, count: int) -> tuple[int, ...]:
        """Values `first` to `first + count` of a tile index, read from the file."""
        width = WIDTHS[entry.kind]
        data = self.source.read(entry.position + first * width, count * width)
        return struct.unpack(f"{self.pyramid.order}{count}{CODES[entry.kind]}", data)

    def tile(self, level: Level, offset: int, size: int) -> NDArray[np.uint8]:
        # Checked on every read: the index is only as trustworthy as the file on disk.
        if offset < 8 or not 1 <= size <= level.stored_limit:
            raise Unreadable("a tile has an invalid position or size.")
        return decode(level, self.source.read(offset, size))

    def region(self, level: int, x: int, y: int, width: int, height: int) -> NDArray[np.uint8]:
        """RGB pixels of a rectangle given in the pixel grid of `level`."""
        if not 0 <= level < len(self.pyramid.levels):
            raise DomainError(f"Choose a level from 0 to {len(self.pyramid.levels) - 1}.")
        source = self.pyramid.levels[level]
        if (
            min(x, y) < 0
            or min(width, height) < 1
            or x + width > source.width
            or y + height > source.height
        ):
            raise DomainError("The region lies outside this level of the slide.")
        if width * height > MAX_REGION_PIXELS:
            raise DomainError("Select a smaller region.", status=413)
        tile_width, tile_height = source.tile_width, source.tile_height
        result = np.empty((height, width, 3), dtype=np.uint8)
        left, right = x // tile_width, (x + width - 1) // tile_width
        for row in range(y // tile_height, (y + height - 1) // tile_height + 1):
            first, count = row * source.across + left, right - left + 1
            positions = zip(
                self.entries(source.offsets, first, count),
                self.entries(source.counts, first, count),
                strict=True,
            )
            top, bottom = max(y, row * tile_height), min(y + height, (row + 1) * tile_height)
            for column, (offset, size) in enumerate(positions, start=left):
                start = max(x, column * tile_width)
                end = min(x + width, (column + 1) * tile_width)
                # A grayscale tile has one sample, which fills all three channels.
                result[top - y : bottom - y, start - x : end - x] = self.tile(source, offset, size)[
                    top - row * tile_height : bottom - row * tile_height,
                    start - column * tile_width : end - column * tile_width,
                ]
        return result

    def pixels(self, region: ImageRegion) -> Image:
        """Full-resolution pixels of a region as stored, scaled as ordinary images are."""
        stored = self.region(0, region.x, region.y, region.width, region.height)
        return stored.astype(np.float32) / np.float32(255)

    def validate(self) -> None:
        """Check every tile position and decode a sample of tiles from each level."""
        for level in self.pyramid.levels:
            order = self.pyramid.order
            for first in range(0, level.tiles, SCAN_ENTRIES):
                count = min(SCAN_ENTRIES, level.tiles - first)
                offsets, sizes = (
                    np.frombuffer(
                        self.source.read(
                            entry.position + first * WIDTHS[entry.kind],
                            count * WIDTHS[entry.kind],
                        ),
                        dtype=np.dtype(f"{order}u{WIDTHS[entry.kind]}"),
                    ).astype(np.uint64)
                    for entry in (level.offsets, level.counts)
                )
                limit = np.uint64(self.source.size)
                if (
                    (offsets < 8).any()
                    or (offsets > limit).any()
                    or (sizes < 1).any()
                    or (sizes > level.stored_limit).any()
                    # Compared this way round, the sum cannot wrap.
                    or (sizes > limit - np.minimum(offsets, limit)).any()
                ):
                    raise Unreadable(
                        "a tile is empty, oversized or outside the file. "
                        "Export the slide again with every tile written."
                    )
            step = max(1, level.tiles // SAMPLED_TILES)
            for index in sorted({*range(0, level.tiles, step), level.tiles - 1}):
                (offset,) = self.entries(level.offsets, index, 1)
                (size,) = self.entries(level.counts, index, 1)
                self.tile(level, offset, size)


class _Open:
    def __init__(self, reader: SlideReader):
        self.reader, self.users, self.retired = reader, 0, False


class Readers:
    """Recently used slides stay open. A file closes only after its last read ends."""

    def __init__(self, artifacts: Artifacts, capacity: int = OPEN_READERS):
        self.artifacts, self.capacity = artifacts, capacity
        self.lock = Lock()
        self.open: OrderedDict[str, _Open] = OrderedDict()

    @contextmanager
    def reader(self, key: str) -> Iterator[SlideReader]:
        with self.lock:
            entry = self.open.get(key)
            if entry:
                self.open.move_to_end(key)
                entry.users += 1
        if entry is None:
            # Parsed outside the lock: a slow disk must not stall reads of other slides.
            try:
                created = _Open(SlideReader(self.artifacts.path(key)))
            except FileNotFoundError:
                raise NotFound("Artifact", key) from None
            with self.lock:
                entry = self.open.setdefault(key, created)
                self.open.move_to_end(key)
                entry.users += 1
                if entry is not created:
                    created.reader.close()
                while len(self.open) > self.capacity:
                    self._retire(self.open.popitem(last=False)[1])
        try:
            yield entry.reader
        finally:
            with self.lock:
                entry.users -= 1
                if entry.retired and not entry.users:
                    entry.reader.close()

    def _retire(self, entry: _Open) -> None:
        # A descriptor closed during a read could be reused by another file.
        entry.retired = True
        if not entry.users:
            entry.reader.close()

    def close(self) -> None:
        with self.lock:
            while self.open:
                self._retire(self.open.popitem()[1])
