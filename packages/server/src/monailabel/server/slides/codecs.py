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

"""Decode one stored tile without ever producing more than its declared size."""

import zlib
from collections.abc import Iterator

import imagecodecs
import numpy as np
from numpy.typing import NDArray

from monailabel.server.slides.tiff import (
    GRAY,
    JPEG,
    LZW,
    NONE,
    YCBCR,
    Level,
    Unreadable,
    Unsupported,
)

DAMAGED = "a tile is damaged."


def segments(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Marker segments of a JPEG stream up to its first scan or its end.

    The decoder skips bytes it does not understand between segments. This walk refuses
    them, so the frame header found here is the one the decoder will use.
    """
    if data[:2] != b"\xff\xd8":
        raise Unreadable(DAMAGED)
    at = 2
    while True:
        if at + 2 > len(data) or data[at] != 0xFF:
            raise Unreadable(DAMAGED)
        marker = data[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if marker == 0xD9:
            yield marker, b""
            return
        # Restart, start-of-image and reserved markers carry no length and do not belong here.
        if marker < 0xC0 or 0xD0 <= marker <= 0xD8 or at + 4 > len(data):
            raise Unreadable(DAMAGED)
        length = int.from_bytes(data[at + 2 : at + 4], "big")
        if length < 2 or at + 2 + length > len(data):
            raise Unreadable(DAMAGED)
        yield marker, data[at + 4 : at + 2 + length]
        if marker == 0xDA:
            return
        at += 2 + length


def frame(data: bytes) -> tuple[int, int, int]:
    """Rows, columns and components the decoder will allocate for this stream."""
    found = None
    last = 0
    for last, body in segments(data):
        if last in {0xC0, 0xC1}:
            if found is not None or len(body) < 6:
                raise Unreadable(DAMAGED)
            if body[0] != 8:
                raise Unsupported("JPEG tiles must be 8-bit.")
            found = (int.from_bytes(body[1:3], "big"), int.from_bytes(body[3:5], "big"), body[5])
        elif 0xC0 <= last <= 0xCF and last != 0xC4:
            # Progressive and lossless frames buffer a whole tile of coefficients.
            raise Unsupported("JPEG tiles must be baseline, not progressive or lossless.")
    if found is None or last != 0xDA:
        raise Unreadable(DAMAGED)
    return found


def check_tables(data: bytes) -> None:
    """Shared JPEG tables may define quantization and Huffman tables, and nothing else."""
    try:
        for marker, _ in segments(data):
            if marker == 0xD9:
                return
            if marker not in {0xDB, 0xC4, 0xFE} and not 0xE0 <= marker <= 0xEF:
                break
    except Unreadable:
        pass
    raise Unreadable("its JPEG tables are invalid.")


def decode(level: Level, data: bytes) -> NDArray[np.uint8]:
    """One tile as rows by columns by samples."""
    shape = (level.tile_height, level.tile_width, level.samples)
    try:
        if level.compression == JPEG:
            # The stream states its own size. Check it before the decoder allocates.
            if frame(data) != shape:
                raise Unreadable("a JPEG tile differs from the declared tile size.")
            # The TIFF field says how the components are stored, as libtiff reads it.
            modes = imagecodecs.JPEG8.CS
            stored = {GRAY: modes.GRAYSCALE, YCBCR: modes.YCbCr}.get(level.photometric, modes.RGB)
            pixels = imagecodecs.jpeg8_decode(
                data,
                tables=level.tables,
                colorspace=stored,
                outcolorspace=modes.GRAYSCALE if level.samples == 1 else modes.RGB,
            )
        else:
            raw: bytes | bytearray | memoryview
            if level.compression == NONE:
                raw = data
            elif level.compression == LZW:
                # One byte more than a tile holds, so an oversized stream is noticed.
                raw = imagecodecs.lzw_decode(data, out=level.tile_bytes + 1)
            else:
                raw = zlib.decompressobj().decompress(data, level.tile_bytes + 1)
            if len(raw) != level.tile_bytes:
                raise Unreadable("a tile does not decode to its declared size.")
            pixels = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
            if level.predictor == 2:
                pixels = np.cumsum(pixels, axis=1, dtype=np.uint8)
    except Unreadable:
        raise
    except Exception as exc:
        # Codecs raise many types on damaged bytes; none is a server fault.
        raise Unreadable(DAMAGED) from exc
    if pixels.dtype != np.uint8 or pixels.size != level.tile_bytes:
        raise Unreadable(DAMAGED)
    return pixels.reshape(shape)
