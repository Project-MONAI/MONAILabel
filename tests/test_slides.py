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

"""Whole slides: region reads, hostile files, streamed import and whole-image refusals."""

import io
import os
import struct
import subprocess
import tracemalloc
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path

import imagecodecs
import numpy as np
import pytest
import yaml
from chat_fixture import ScriptedChat
from PIL import Image
from slide_fixture import (
    DEFLATE,
    JPEG,
    LONG,
    LZW,
    NONE,
    RGB,
    SHORT,
    YCBCR,
    Level,
    jpeg,
    picture,
    pyramid,
    split_tables,
    write_slide,
)
from starlette.requests import Request

from monailabel.core.errors import DomainError
from monailabel.core.models import (
    AnnotateRequest,
    Asset,
    ClassificationRequest,
    ImageMetadata,
    ImageRegion,
    LearnerCreate,
    Role,
    SelectionRequest,
)
from monailabel.server import slides
from monailabel.server.access import SLIDE_ROUTES
from monailabel.server.batch_annotation import candidates
from monailabel.server.selection_pool import pool
from monailabel.server.service import Services
from monailabel.server.slides import codecs, service, tiff, upload
from monailabel.server.slides.reader import SlideReader
from monailabel.server.slides.service import Readers, max_slide_bytes
from monailabel.viewers import qupath
from monailabel.viewers.provisioning.catalog import Installation

PASSWORD = "test-password-1234"
LABELS = [
    {"id": 0, "name": "Background", "color": "#000000"},
    {"id": 1, "name": "Tumor", "color": "#ff0000"},
]


def read(path: Path, level: int, x: int, y: int, width: int, height: int) -> np.ndarray:
    reader = SlideReader(path)
    try:
        return reader.region(level, x, y, width, height)
    finally:
        reader.close()


def refused(path: Path, match: str) -> None:
    """The file is rejected when it is opened or when its tiles are checked."""
    with pytest.raises(tiff.Unreadable, match=match):
        reader = SlideReader(path)
        try:
            reader.validate()
        finally:
            reader.close()


def descriptors() -> int:
    return len(os.listdir("/proc/self/fd"))


# --- Region reads ---------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["subifd", "pages"])
@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize(
    ("compression", "predictor"), [(NONE, 1), (LZW, 1), (LZW, 2), (DEFLATE, 1), (DEFLATE, 2)]
)
def test_lossless_levels_read_back_the_exact_source_pixels(
    tmp_path, layout, big, order, compression, predictor
):
    source = picture(150, 211)
    path = tmp_path / "slide.tif"
    write_slide(
        path,
        pyramid(source, 3, tile=32, compression=compression, predictor=predictor),
        big=big,
        order=order,
        layout=layout,
    )
    reader = SlideReader(path)
    try:
        reader.validate()
        assert [(v.width, v.height) for v in reader.info.levels] == [
            (211, 150),
            (106, 75),
            (53, 38),
        ]
        for level in range(3):
            expected = source[:: 2**level, :: 2**level]
            rows, columns = expected.shape[:2]
            np.testing.assert_array_equal(reader.region(level, 0, 0, columns, rows), expected)
            # Not aligned to tiles, and ending in the partial tiles at the far corner.
            np.testing.assert_array_equal(
                reader.region(level, 17, 9, columns - 17, rows - 9), expected[9:, 17:]
            )
            np.testing.assert_array_equal(
                reader.region(level, columns - 1, rows - 1, 1, 1), expected[-1:, -1:]
            )
    finally:
        reader.close()


def test_grayscale_tiles_fill_all_three_channels(tmp_path):
    source = picture(70, 90, samples=1)
    path = tmp_path / "gray.tif"
    write_slide(path, pyramid(source, 2, tile=32, compression=LZW))
    np.testing.assert_array_equal(read(path, 0, 5, 3, 80, 60), np.repeat(source, 3, 2)[3:63, 5:85])
    write_slide(path, pyramid(source, 2, tile=32, compression=JPEG))
    with Image.open(path) as reference:
        expected = np.asarray(reference.convert("RGB"))
    np.testing.assert_array_equal(read(path, 0, 0, 0, 90, 70), expected)


@pytest.mark.parametrize("photometric", [YCBCR, RGB])
@pytest.mark.parametrize("shared_tables", [False, True])
@pytest.mark.parametrize("layout", ["subifd", "pages"])
def test_jpeg_tiles_decode_as_libtiff_decodes_them(tmp_path, photometric, shared_tables, layout):
    """Pillow reads these files through libtiff, a reader that shares no code with ours."""
    source = picture(130, 170)
    path = tmp_path / "slide.tif"
    levels = pyramid(
        source,
        2,
        tile=64,
        compression=JPEG,
        photometric=photometric,
        shared_tables=shared_tables,
    )
    write_slide(path, levels, layout=layout)
    reader = SlideReader(path)
    try:
        reader.validate()
        assert (reader.pyramid.levels[0].tables is not None) == shared_tables
        with Image.open(path) as reference:
            expected = np.asarray(reference.convert("RGB"))
            np.testing.assert_array_equal(reader.region(0, 0, 0, 170, 130), expected)
            if layout == "pages":
                reference.seek(1)
                np.testing.assert_array_equal(
                    reader.region(1, 0, 0, 85, 65), np.asarray(reference.convert("RGB"))
                )
        # The colours are the source's, not merely self-consistent: reading stored RGB
        # as YCbCr, or the reverse, is wrong by several times this.
        assert np.abs(expected.astype(int) - source).mean() < 12
    finally:
        reader.close()


def test_a_real_aperio_slide_matches_libtiff():
    path = Path(__file__).parents[1] / "workspace/.cache/datasets/openslide-cmu-small.svs"
    if not path.is_file():
        pytest.skip("The OpenSlide sample has not been downloaded on this computer.")
    reader = SlideReader(path)
    try:
        reader.validate()
        level = reader.info.levels[0]
        assert reader.info.microns_per_pixel == (0.499, 0.499)
        with Image.open(path) as reference:
            expected = np.asarray(reference.convert("RGB"))
        mine = np.concatenate(
            [
                reader.region(0, 0, top, level.width, min(512, level.height - top))
                for top in range(0, level.height, 512)
            ]
        )
        np.testing.assert_array_equal(mine, expected)
    finally:
        reader.close()


def test_pages_that_are_not_levels_are_never_exposed(tmp_path):
    """Aperio stores a thumbnail, a label and a macro photograph among the levels."""
    source = picture(128, 192)
    label = Level(picture(128, 128, seed=5), tile=64)
    strips = Level(source[::4, ::4], tile=32, tags={322: None, 323: None, 324: None, 325: None})
    levels = [Level(source, tile=64), strips, Level(source[::2, ::2], tile=64), label]
    path = tmp_path / "slide.svs"
    write_slide(
        path,
        levels,
        layout="pages",
        description="Aperio Image Library v12\r\n192x128 (64x64) |AppMag = 20|MPP = 0.2520|Top = 1",
    )
    reader = SlideReader(path)
    try:
        assert [(v.width, v.height) for v in reader.info.levels] == [(192, 128), (96, 64)]
        assert reader.info.microns_per_pixel == (0.252, 0.252)
    finally:
        reader.close()


def test_pixel_size_comes_from_plausible_resolution_fields_only(tmp_path):
    source = picture(64, 64)
    path = tmp_path / "slide.tif"

    def microns(over: int, unit: int) -> tuple[float, float] | None:
        resolution = (5, struct.pack("<II", over, 1))
        write_slide(
            path, [Level(source, tags={282: resolution, 283: resolution, 296: (SHORT, [unit])})]
        )
        reader = SlideReader(path)
        try:
            return reader.info.microns_per_pixel
        finally:
            reader.close()

    assert microns(40000, 3) == (0.25, 0.25)
    assert microns(50800, 2) == (0.5, 0.5)
    # 72 dots per inch describes a printed page, not a scanner.
    assert microns(72, 2) is None
    assert microns(40000, 1) is None


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("Aperio Image Library v12\n200x150 [0,0 200x150] (32x32)|AppMag = 20|MPP = 0.4990", 0.499),
        ("Aperio Image Library v12|MPP = 0.2520|Left = 25.6", 0.252),
        # Not a pixel size a scanner produces, and not a number.
        ("Aperio Image Library v12|MPP = 2500", None),
        ("Aperio Image Library v12|MPP = fine", None),
        # Only an Aperio description is read this way.
        ("Scanned elsewhere|MPP = 0.2520", None),
    ],
)
def test_pixel_size_comes_from_an_aperio_description(tmp_path, description, expected):
    path = tmp_path / "slide.svs"
    write_slide(path, [Level(picture(64, 64))], description=description)
    reader = SlideReader(path)
    try:
        assert reader.info.microns_per_pixel == (expected and (expected, expected))
    finally:
        reader.close()


def test_region_requests_are_bounded(tmp_path):
    path = tmp_path / "slide.tif"
    write_slide(path, pyramid(picture(100, 120), 2, tile=32))
    reader = SlideReader(path)
    try:
        for bad in [(2, 0, 0, 1, 1), (-1, 0, 0, 1, 1)]:
            with pytest.raises(DomainError, match="Choose a level from 0 to 1"):
                reader.region(*bad)
        for bad in [
            (0, -1, 0, 4, 4),
            (0, 0, -1, 4, 4),
            (0, 0, 0, 0, 4),
            (0, 0, 0, 4, 0),
            (0, 117, 0, 4, 4),
            (0, 0, 97, 4, 4),
            (1, 0, 0, 61, 1),
        ]:
            with pytest.raises(DomainError, match="outside this level"):
                reader.region(*bad)
    finally:
        reader.close()


def test_threads_share_one_reader(tmp_path):
    source = picture(300, 400)
    path = tmp_path / "slide.tif"
    write_slide(path, pyramid(source, 3, tile=32, compression=LZW, predictor=2))
    reader = SlideReader(path)
    generator = np.random.default_rng(3)
    requests = []
    for _ in range(400):
        level = int(generator.integers(0, 3))
        expected = source[:: 2**level, :: 2**level]
        width, height = int(generator.integers(1, 90)), int(generator.integers(1, 70))
        x = int(generator.integers(0, expected.shape[1] - width + 1))
        y = int(generator.integers(0, expected.shape[0] - height + 1))
        requests.append((level, x, y, width, height))

    def check(request):
        level, x, y, width, height = request
        expected = source[:: 2**level, :: 2**level][y : y + height, x : x + width]
        return np.array_equal(reader.region(*request), expected)

    try:
        with ThreadPoolExecutor(8) as threads:
            assert all(threads.map(check, requests))
    finally:
        reader.close()


def test_open_slides_are_limited_and_close_only_after_their_last_read(tmp_path):
    class Files:
        def path(self, key):
            return tmp_path / f"{key}.tif"

    before = descriptors()
    sources = {str(index): picture(96, 96, seed=index) for index in range(5)}
    for key, source in sources.items():
        write_slide(Files().path(key), pyramid(source, 2, tile=32))
    readers = Readers(Files(), capacity=2)  # type: ignore[arg-type]
    with readers.reader("0") as held:
        for key in ("1", "2", "3"):
            with readers.reader(key) as other:
                np.testing.assert_array_equal(other.region(0, 0, 0, 96, 96), sources[key])
        # Dropped from the open set while in use: its file stays open until this read ends.
        assert list(readers.open) == ["2", "3"]
        assert descriptors() == before + 3
        np.testing.assert_array_equal(held.region(0, 0, 0, 96, 96), sources["0"])
    assert descriptors() == before + 2

    def use(index: int) -> bool:
        key = str(index % 5)
        with readers.reader(key) as reader:
            return np.array_equal(reader.region(1, 0, 0, 48, 48), sources[key][::2, ::2])

    with ThreadPoolExecutor(8) as threads:
        assert all(threads.map(use, range(300)))
    assert len(readers.open) <= 2
    readers.close()
    assert descriptors() == before
    with pytest.raises(DomainError, match="was not found"), readers.reader("missing"):
        pass


# --- Hostile files --------------------------------------------------------------------


def plain(tmp_path: Path, **options) -> tuple[Path, list[int]]:
    path = tmp_path / "slide.tif"
    positions = write_slide(path, pyramid(picture(96, 128), 2, tile=32), **options)
    return path, positions


def patch(path: Path, position: int, data: bytes) -> None:
    with path.open("r+b") as stream:
        stream.seek(position)
        stream.write(data)


def test_files_that_are_not_tiff_are_refused(tmp_path):
    path = tmp_path / "slide.tif"
    for content in (b"", b"II", b"\x89PNG\r\n\x1a\n" + b"\0" * 64, b"II*\0" + b"\0" * 4):
        path.write_bytes(content)
        refused(path, "not a TIFF|no image")
    path.write_bytes(b"II+\0" + struct.pack("<HHQ", 4, 0, 16))
    refused(path, "BigTIFF header")


def test_a_jpeg_tile_larger_than_its_tile_is_refused_before_it_is_decoded(tmp_path):
    huge = jpeg(np.zeros((4000, 4000, 3), dtype=np.uint8))
    level = tiff.Level(64, 64, 64, 64, 3, JPEG, YCBCR, 1, None, None, None)  # type: ignore[arg-type]
    tracemalloc.start()
    try:
        with pytest.raises(tiff.Unreadable, match="differs from the declared tile size"):
            codecs.decode(level, huge)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # The 4000 by 4000 picture would be 48 MiB decoded.
    assert peak < 1024 * 1024
    # In a file, the stored size of a tile is bounded too, so use a smaller oversized tile.
    large = jpeg(np.zeros((1024, 1024, 3), dtype=np.uint8))
    path = tmp_path / "slide.tif"
    write_slide(path, [Level(size=(64, 64), compression=JPEG, stored=lambda c, r: large)])
    refused(path, "differs from the declared tile size")
    write_slide(path, [Level(size=(64, 64), compression=JPEG, stored=lambda c, r: huge)])
    refused(path, "empty, oversized or outside the file")


@pytest.mark.parametrize("compression", [LZW, DEFLATE])
def test_a_tile_that_decompresses_past_its_size_is_stopped_while_decoding(tmp_path, compression):
    zeros = bytes(64 * 1024 * 1024)
    bomb = bytes(imagecodecs.lzw_encode(zeros)) if compression == LZW else zlib.compress(zeros, 9)
    assert len(bomb) < 2 * 256 * 256 * 3
    level = tiff.Level(256, 256, 256, 256, 3, compression, RGB, 1, None, None, None)  # type: ignore[arg-type]
    del zeros
    tracemalloc.start()
    try:
        with pytest.raises(tiff.Unreadable, match="does not decode to its declared size"):
            codecs.decode(level, bomb)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # One tile and one byte were produced, not the 64 MiB the stream holds.
    assert peak < 1024 * 1024
    path = tmp_path / "slide.tif"
    write_slide(
        path,
        [Level(size=(256, 256), tile=256, compression=compression, stored=lambda c, r: bomb)],
    )
    refused(path, "does not decode to its declared size")
    # A stream that ends early is as wrong as one that runs on.
    short = bytes(imagecodecs.lzw_encode(bytes(100))) if compression == LZW else zlib.compress(b"")
    with pytest.raises(tiff.Unreadable, match="does not decode to its declared size"):
        codecs.decode(level, short)


def test_uncompressed_and_oversized_stored_tiles_are_refused(tmp_path):
    path = tmp_path / "slide.tif"
    write_slide(path, [Level(size=(64, 64), stored=lambda c, r: bytes(64 * 64 * 3 + 2))])
    refused(path, "empty, oversized or outside the file")
    write_slide(path, [Level(size=(64, 64), stored=lambda c, r: bytes(64 * 64 * 3 - 2))])
    refused(path, "does not decode to its declared size")
    # No codec expands a tile to several times its pixels; such a tile is never read.
    write_slide(
        path, [Level(size=(64, 64), compression=DEFLATE, stored=lambda c, r: bytes(200000))]
    )
    refused(path, "empty, oversized or outside the file")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        # Markers a decoder would skip or reinterpret.
        (lambda data: data.replace(b"\xff\xc0", b"\xff\xc2", 1), "baseline"),
        (lambda data: data.replace(b"\xff\xc0\x00\x11\x08", b"\xff\xc0\x00\x11\x0c", 1), "8-bit"),
        (lambda data: data[:2] + b"junk" + data[2:], "damaged"),
        (lambda data: data[:20], "damaged"),
        (lambda data: b"\xff\xd8\xff\xd9", "damaged"),
        (lambda data: data[: data.index(b"\xff\xda")] + b"\xff\xd9", "damaged"),
        # A second frame header, which could describe a different size.
        (
            lambda data: (
                data[: data.index(b"\xff\xda")]
                + data[data.index(b"\xff\xc0") : data.index(b"\xff\xc0") + 19]
                + data[data.index(b"\xff\xda") :]
            ),
            "damaged",
        ),
    ],
)
def test_jpeg_streams_must_have_one_plain_frame_header(change, match):
    level = tiff.Level(64, 64, 64, 64, 3, JPEG, YCBCR, 1, None, None, None)  # type: ignore[arg-type]
    good = jpeg(picture(64, 64))
    assert codecs.decode(level, good).shape == (64, 64, 3)
    with pytest.raises(tiff.Unreadable, match=match):
        codecs.decode(level, change(good))


def test_jpeg_tables_may_only_define_tables(tmp_path):
    tables, tile = split_tables(jpeg(picture(64, 64)))
    codecs.check_tables(tables)
    frame = tile[tile.index(b"\xff\xc0") : tile.index(b"\xff\xc0") + 19]
    for bad in (tables[:-2] + frame + b"\xff\xd9", tables[:-2], b"\xff\xd8" + tile[2:], b""):
        with pytest.raises(tiff.Unreadable, match="JPEG tables"):
            codecs.check_tables(bad)
    path = tmp_path / "slide.tif"
    level = Level(picture(64, 64), compression=JPEG, shared_tables=True)
    level.tags[347] = (7, tables[:-2] + frame + b"\xff\xd9")
    write_slide(path, [level])
    refused(path, "JPEG tables")
    level.tags[347] = (7, bytes(70000))
    write_slide(path, [level])
    refused(path, "JPEG tables")


def test_field_counts_are_capped(tmp_path):
    path, positions = plain(tmp_path)
    patch(path, positions[0], struct.pack("<H", 60000))
    refused(path, "60,000 fields")
    patch(path, positions[0], struct.pack("<H", 0))
    refused(path, "0 fields")
    path, positions = plain(tmp_path, big=True)
    patch(path, positions[0], struct.pack("<Q", 1 << 40))
    refused(path, "fields")


def test_image_chains_are_capped_and_loops_are_refused(tmp_path):
    path = tmp_path / "slide.tif"
    small = picture(32, 32)
    write_slide(path, [Level(small, tile=32) for _ in range(tiff.MAX_IFDS)], layout="pages")
    SlideReader(path).close()
    write_slide(path, [Level(small, tile=32) for _ in range(tiff.MAX_IFDS + 1)], layout="pages")
    refused(path, "more than 64 images")
    # The last image names the first as the one that follows it.
    positions = write_slide(path, [Level(small, tile=32) for _ in range(3)], layout="pages")
    fields = struct.unpack("<H", path.read_bytes()[positions[2] : positions[2] + 2])[0]
    patch(path, positions[2] + 2 + fields * 12, struct.pack("<I", positions[0]))
    refused(path, "form a loop")
    patch(path, positions[2] + 2 + fields * 12, struct.pack("<I", positions[2]))
    refused(path, "form a loop")


def test_reduced_level_lists_are_capped_and_not_followed_deeper(tmp_path):
    path = tmp_path / "slide.tif"
    source = picture(96, 128)
    levels = pyramid(source, 3, tile=32)
    # A reduced level with a list of its own, pointing outside the file. It is never read.
    levels[1].tags[330] = (LONG, [0x7FFFFFF0])
    write_slide(path, levels)
    reader = SlideReader(path)
    try:
        reader.validate()
        assert len(reader.info.levels) == 3
    finally:
        reader.close()
    # The same pointer at the top level is followed, and refused.
    levels = pyramid(source, 2, tile=32)
    levels[0].tags[330] = (LONG, [0x7FFFFFF0])
    write_slide(path, levels)
    refused(path, "outside the file")
    levels[0].tags[330] = (LONG, [8] * (tiff.MAX_SUBIFDS + 1))
    write_slide(path, levels)
    refused(path, "unexpected type or length")
    # Two entries naming one directory would repeat a level.
    positions = write_slide(path, pyramid(source, 2, tile=32))
    levels[0].tags[330] = (LONG, [positions[1], positions[1]])
    write_slide(path, levels)
    refused(path, "form a loop")


def field_position(path: Path, directory: int, tag: int, big: bool) -> int:
    """Where the directory entry of `tag` starts."""
    content = path.read_bytes()
    count, entry = (8, 20) if big else (2, 12)
    fields = int.from_bytes(content[directory : directory + count], "little")
    for index in range(fields):
        at = directory + count + index * entry
        if int.from_bytes(content[at : at + 2], "little") == tag:
            return at
    raise AssertionError(f"Field {tag} is not in this directory.")


@pytest.mark.parametrize("big", [False, True])
def test_offsets_outside_the_file_are_refused(tmp_path, big):
    path = tmp_path / "slide.tif"
    pointer = "<Q" if big else "<I"

    def written(tags=None) -> tuple[int, int]:
        level = Level(picture(64, 64), tile=32, tags=tags or {})
        return write_slide(path, [level], big=big)[0], path.stat().st_size

    # The first image directory starts beyond the end, or runs past it.
    for start in (4, -1):
        _, size = written()
        patch(path, 8 if big else 4, struct.pack(pointer, size + start))
        refused(path, "outside the file")
    # A tile index stored beyond the end. Four tiles do not fit inside a directory entry.
    for tag in (324, 325):
        directory, size = written()
        at = field_position(path, directory, tag, big)
        patch(path, at + (12 if big else 8), struct.pack(pointer, size - 8))
        refused(path, "outside the file")
    # Tiles that start or end beyond the end, or inside the header.
    _, size = written()
    for tags in (
        {324: (LONG, [size - 4, size, size + 4, (1 << 32) - 1])},
        {324: (LONG, [0, 4, 7, 2])},
        {325: (LONG, [3072, 3072, 3072, 0])},
        {325: (LONG, [3072, 3072, 3072, size])},
    ):
        written(tags)
        refused(path, "empty, oversized or outside the file")
    # A field whose values are stored beyond the end.
    directory, size = written({258: (SHORT, [8, 8, 8, 8, 8])})
    at = field_position(path, directory, 258, big)
    patch(path, at + (12 if big else 8), struct.pack(pointer, size - 2))
    patch(path, at + 4, struct.pack(pointer, 3))
    refused(path, "8-bit" if big else "outside the file")


def test_a_file_shortened_after_import_fails_the_read_not_the_server(tmp_path):
    path = tmp_path / "slide.tif"
    write_slide(path, pyramid(picture(96, 128), 2, tile=32), layout="pages")
    reader = SlideReader(path)
    try:
        reader.validate()
        os.truncate(path, 2000)
        with pytest.raises(tiff.Unreadable, match="outside the file|shorter"):
            reader.region(0, 0, 0, 128, 96)
    finally:
        reader.close()


@pytest.mark.parametrize(
    ("tags", "match"),
    [
        ({322: None, 323: None, 324: None, 325: None}, "strips, not tiles"),
        ({273: (LONG, [8]), 279: (LONG, [8])}, "both in strips and in tiles"),
        ({258: (SHORT, [16, 16, 16])}, "8-bit grayscale or RGB"),
        ({258: (SHORT, [8])}, "8-bit grayscale or RGB"),
        ({258: None}, "8-bit grayscale or RGB"),
        ({277: (SHORT, [4]), 258: (SHORT, [8] * 4)}, "8-bit grayscale or RGB"),
        ({338: (SHORT, [1])}, "8-bit grayscale or RGB"),
        ({339: (SHORT, [3, 3, 3])}, "8-bit grayscale or RGB"),
        ({262: (SHORT, [YCBCR])}, "8-bit grayscale or RGB"),
        ({262: (SHORT, [3])}, "8-bit grayscale or RGB"),
        ({262: None}, "required field 262"),
        ({259: (SHORT, [33003])}, "compression 33003 is not supported"),
        ({259: (SHORT, [6])}, "compression 6 is not supported"),
        ({284: (SHORT, [2])}, "separate colour planes"),
        ({274: (SHORT, [6])}, "separate colour planes"),
        ({266: (SHORT, [2])}, "separate colour planes"),
        ({317: (SHORT, [3])}, "predictor"),
        ({317: (SHORT, [2])}, "predictor"),
        ({322: (SHORT, [8])}, "tiles must be 16 to 4,096 pixels"),
        ({323: (LONG, [8192])}, "tiles must be 16 to 4,096 pixels"),
        ({256: (LONG, [1 << 21])}, "larger than 1,048,576 pixels"),
        ({257: (LONG, [0])}, "larger than 1,048,576 pixels"),
        ({256: (LONG, [64, 64])}, "unexpected type or length"),
        ({256: (2, b"64\0")}, "unexpected type or length"),
        # More or fewer index entries than the image has tiles.
        ({324: (LONG, [8, 8, 8, 8, 8])}, "tile index does not match"),
        ({325: (LONG, [3072] * 3)}, "tile index does not match"),
        ({324: (SHORT, [8, 8, 8, 8])}, "tile index does not match"),
    ],
)
def test_first_images_outside_the_supported_set_are_refused(tmp_path, tags, match):
    path = tmp_path / "slide.tif"
    write_slide(path, [Level(picture(64, 64), tile=32, tags=tags)])
    refused(path, match)


def test_a_repeated_layout_field_is_refused_but_a_repeated_description_is_not(tmp_path):
    path, positions = plain(tmp_path)
    content = path.read_bytes()
    fields = struct.unpack("<H", content[positions[0] : positions[0] + 2])[0]
    entries = [
        content[positions[0] + 2 + n * 12 : positions[0] + 14 + n * 12] for n in range(fields)
    ]
    tags = [struct.unpack("<H", entry[:2])[0] for entry in entries]
    # Turn the subfile type into a second copy of another field.
    patch(path, positions[0] + 2 + tags.index(254) * 12, entries[tags.index(257)])
    refused(path, "field 257 is repeated")
    patch(path, positions[0] + 2 + tags.index(254) * 12, struct.pack("<HHI4s", 270, 2, 2, b"a\0"))
    patch(path, positions[0] + 2 + tags.index(284) * 12, struct.pack("<HHI4s", 270, 2, 2, b"b\0"))
    SlideReader(path).close()


def test_tile_counts_are_capped_before_anything_is_read(tmp_path):
    path = tmp_path / "slide.tif"
    level = Level(picture(64, 64), tile=32)
    level.tags.update({256: (LONG, [1 << 20]), 257: (LONG, [1 << 20]), 322: (SHORT, [16])})
    level.tags[323] = (SHORT, [16])
    write_slide(path, [level])
    refused(path, "more than 16,777,216 tiles")


def test_levels_must_shrink_and_keep_the_picture_shape(tmp_path):
    source = picture(128, 192)
    path = tmp_path / "slide.tif"
    square = Level(picture(64, 64, seed=2), tile=32)
    same = Level(source, tile=32)
    gray = Level(picture(64, 96, samples=1), tile=32)
    deep = Level(source[::4, ::4].astype(np.uint16).view(np.uint8)[:, :, :3], tile=32)
    deep.tags[258] = (SHORT, [16, 16, 16])
    levels = [Level(source, tile=64), same, square, gray, deep, Level(source[::2, ::2], tile=32)]
    for layout in ("subifd", "pages"):
        write_slide(path, levels, layout=layout)
        reader = SlideReader(path)
        try:
            assert [(v.width, v.height) for v in reader.info.levels] == [(192, 128), (96, 64)]
        finally:
            reader.close()


# --- Import ---------------------------------------------------------------------------


@pytest.fixture
def small_limits(monkeypatch):
    """Let pictures of a few thousand pixels count as too large to decode whole."""
    monkeypatch.setattr(service, "MAX_IMAGE_PIXELS", 5000)


@pytest.fixture
def project(client):
    return client.post("/api/projects", {"name": "Slides", "labels": LABELS})


def stored(http) -> list[str]:
    root = http.app.state.services.artifacts.root
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


def send(http, project, content, name="slide.tif", **params):
    return http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": name, **params},
        content=content,
    )


def slide_bytes(tmp_path, source=None, **options) -> tuple[bytes, np.ndarray]:
    source = picture(150, 200) if source is None else source
    path = tmp_path / "upload.tif"
    write_slide(path, pyramid(source, 3, tile=32, compression=LZW), **options)
    return path.read_bytes(), source


@pytest.fixture
def slide(http, project, tmp_path, small_limits):
    content, source = slide_bytes(tmp_path)
    response = send(http, project, content)
    assert response.status_code == 201, response.text
    return response.json(), source


def tile(http, asset, **params):
    return http.get(f"/api/assets/{asset['id']}/slide/region", params=params)


def test_a_pyramid_too_large_to_decode_is_imported_as_a_slide(http, project, slide):
    asset, source = slide
    assert asset["kind"] == "image2d" and asset["spatial_shape"] == [150, 200]
    assert asset["slide"] == {
        "levels": [
            {"width": 200, "height": 150},
            {"width": 100, "height": 75},
            {"width": 50, "height": 38},
        ],
        "microns_per_pixel": None,
    }
    # The source file is the only stored copy: no decoded array exists.
    assert asset["image_key"] == asset["source_key"] and asset["image_key"].endswith(".bin")
    assert stored(http) == [f"{asset['image_key'][:2]}/{asset['image_key']}"]
    root = http.app.state.services.artifacts.root
    assert (root / asset["image_key"][:2] / asset["image_key"]).stat().st_mode & 0o777 == 0o600
    listed = http.get(f"/api/projects/{project['id']}/assets").json()
    assert [a["id"] for a in listed] == [asset["id"]] and listed[0]["slide"] == asset["slide"]


def test_a_repeated_upload_returns_the_same_slide(http, project, tmp_path, small_limits):
    content, _ = slide_bytes(tmp_path)
    first = send(http, project, content, group_id="patient-1", split="train").json()
    again = send(http, project, content, group_id="patient-1", split="train")
    assert again.status_code == 201 and again.json()["id"] == first["id"]
    assert len(http.get(f"/api/projects/{project['id']}/assets").json()) == 1
    # The grouping rules of ordinary images apply to slides.
    crossed = send(http, project, content, group_id="patient-1", split="validation")
    assert crossed.status_code == 409
    assert stored(http) == [f"{first['image_key'][:2]}/{first['image_key']}"]


def test_a_refused_slide_leaves_nothing_in_storage(http, project, tmp_path, small_limits):
    source = picture(150, 200)
    path = tmp_path / "upload.tif"
    # Valid structure, but a tile that does not decode: found when tiles are checked.
    level = Level(source, tile=32, compression=DEFLATE)
    write_slide(path, [level, Level(source[::4, ::4], tile=32)])
    content = bytearray(path.read_bytes())
    content[8:40] = bytes(32)
    response = send(http, project, bytes(content))
    assert response.status_code == 422
    assert "Whole slides must be tiled pyramidal TIFF" in response.json()["detail"]
    # One level only: nothing small enough to show as an overview.
    write_slide(path, [Level(source, tile=32)])
    response = send(http, project, path.read_bytes())
    assert response.status_code == 422 and "pyramidal tiled TIFF" in response.json()["detail"]
    # A split conflict is found after the file was moved into storage.
    good, _ = slide_bytes(tmp_path, picture(150, 200, seed=4))
    assert send(http, project, good, group_id="patient-1", split="train").status_code == 201
    other, _ = slide_bytes(tmp_path, picture(150, 200, seed=5))
    assert send(http, project, other, group_id="patient-1", split="validation").status_code == 409
    assert len(stored(http)) == 1
    assert len(http.get(f"/api/projects/{project['id']}/assets").json()) == 1


def test_slide_size_limit_is_a_setting(http, project, tmp_path, small_limits, monkeypatch):
    monkeypatch.setattr(upload, "MAX_FILE_BYTES", 2000)
    monkeypatch.setattr(service, "MAX_FILE_BYTES", 2000)
    content, _ = slide_bytes(tmp_path)
    assert len(content) > 20000
    http.app.state.services.slides.max_bytes = 20000
    for body in (content, iter([content[:9000], content[9000:]])):
        response = send(http, project, body)
        assert response.status_code == 413
        assert response.json()["detail"] == "Slide file exceeds 19.53 KiB."
    assert stored(http) == []
    # Only a TIFF may pass the ordinary limit; other bytes stop there, whatever the name.
    response = send(http, project, iter([b"x" * 1500, b"x" * 1500]))
    assert (
        response.status_code == 413 and response.json()["detail"] == "Image file exceeds 128 MiB."
    )
    assert send(http, project, b"").status_code == 422
    assert stored(http) == []
    http.app.state.services.slides.max_bytes = len(content)
    assert send(http, project, content).status_code == 201
    # Zero turns streamed slides off: the file is then held to the ordinary image limits.
    http.app.state.services.slides.max_bytes = 0
    monkeypatch.setattr("monailabel.server.uploads.MAX_FILE_BYTES", 2000)
    other, _ = slide_bytes(tmp_path, picture(150, 200, seed=9))
    assert send(http, project, other).status_code == 413


def test_the_import_page_can_ask_how_large_a_slide_may_be(http, client, project):
    path = f"/api/projects/{project['id']}/slide-capabilities"
    slides = http.app.state.services.slides
    assert slides.max_bytes == 16 * 1024**3
    assert http.get(path).json() == {"max_bytes": 16 * 1024**3}
    # A smaller setting still lets a TIFF be as large as an ordinary image file.
    slides.max_bytes = 1000
    assert http.get(path).json() == {"max_bytes": 128 * 1024**2}
    slides.max_bytes = 0
    assert http.get(path).json() == {"max_bytes": 0}
    client.post("/api/auth/users", {"username": "outsider", "password": PASSWORD})
    http.cookies.clear()
    assert http.get(path).status_code == 401
    client.post("/api/auth/login", {"username": "outsider", "password": PASSWORD})
    assert http.get(path).status_code == 403


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 16 * 1024**3), ("", 16 * 1024**3), (" 1048576 ", 1048576), ("0", 0)],
)
def test_slide_size_setting_values(monkeypatch, value, expected):
    monkeypatch.delenv("MONAILABEL_MAX_SLIDE_BYTES", raising=False)
    if value is not None:
        monkeypatch.setenv("MONAILABEL_MAX_SLIDE_BYTES", value)
    assert max_slide_bytes() == expected


def test_compose_passes_the_slide_limit_only_when_it_is_set():
    compose = Path(__file__).parents[1] / "compose.yaml"
    environment = yaml.safe_load(compose.read_text())["services"]["monailabel"]["environment"]
    assert "MONAILABEL_MAX_SLIDE_BYTES" in environment
    assert environment["MONAILABEL_MAX_SLIDE_BYTES"] is None


@pytest.mark.parametrize("value", ["-1", "16GiB", "1.5", "sixteen"])
def test_the_server_does_not_start_with_an_invalid_slide_limit(tmp_path, monkeypatch, value):
    monkeypatch.setenv("MONAILABEL_MAX_SLIDE_BYTES", value)
    with pytest.raises(ValueError, match="MONAILABEL_MAX_SLIDE_BYTES must be a whole number"):
        Services(tmp_path / "workspace", chat_provider=ScriptedChat())


def test_free_disk_space_is_checked_before_and_while_receiving(
    http, project, tmp_path, small_limits, monkeypatch
):
    monkeypatch.setattr(upload, "MAX_FILE_BYTES", 2000)
    monkeypatch.setattr(service, "MAX_FILE_BYTES", 2000)
    monkeypatch.setattr(upload, "SPACE_CHECK", 4000)
    content, _ = slide_bytes(tmp_path)
    free = [upload.RESERVE + len(content) - 1]
    asked = []

    class Usage:
        @property
        def free(self):
            asked.append(len(stored(http)))
            return free[0]

    monkeypatch.setattr(upload.shutil, "disk_usage", lambda root: Usage())
    # A declared length is refused before a single byte is stored.
    response = send(http, project, content)
    assert response.status_code == 507 and "free disk space" in response.json()["detail"]
    assert asked == [0] and stored(http) == []
    # Without a declared length, the upload stops once it has used the space above the reserve.
    free[0] = upload.RESERVE - 1
    response = send(http, project, iter([content[:9000], content[9000:]]))
    assert response.status_code == 507 and stored(http) == []
    assert "content-length" not in response.request.headers
    free[0] = upload.RESERVE + len(content)
    assert send(http, project, content).status_code == 201
    # An ordinary small image never needed the reserve.
    free[0] = 0
    picture_file = io.BytesIO()
    Image.fromarray(picture(8, 8)).save(picture_file, "TIFF")
    assert send(http, project, picture_file.getvalue(), name="small.tif").status_code == 201


def test_only_a_current_manager_may_upload_a_slide(
    http, client, project, tmp_path, small_limits, monkeypatch
):
    content, _ = slide_bytes(tmp_path)
    path = f"/api/projects/{project['id']}/assets/upload"
    owner = http.get("/api/auth/me").json()["id"]
    cross = http.post(
        path, params={"name": "a.tif"}, content=content, headers={"Origin": "https://evil.test"}
    )
    assert cross.status_code == 403
    changed = http.post(
        path, params={"name": "a.tif"}, content=content, headers={"X-Workspace-User": "other"}
    )
    assert changed.status_code == 409 and changed.json()["code"] == "account_changed"
    current = http.post(
        path, params={"name": "a.tif"}, content=content, headers={"X-Workspace-User": owner}
    )
    assert current.status_code == 201
    user = client.post("/api/auth/users", {"username": "second", "password": PASSWORD})
    client.request(
        "PUT",
        f"/api/projects/{project['id']}/members",
        {"user_id": user["id"], "roles": ["annotator"]},
    )
    services = http.app.state.services
    before = stored(http)
    http.cookies.clear()
    assert http.post(path, params={"name": "b.tif"}, content=content).status_code == 401
    client.post("/api/auth/login", {"username": "second", "password": PASSWORD})
    assert http.post(path, params={"name": "b.tif"}, content=content).status_code == 403
    services.auth.add_member(project["id"], user["id"], [Role.MANAGER])
    original = Request.stream

    async def stream(self):
        async for block in original(self):
            yield block
        # The manager role is withdrawn while the slide is still arriving.
        services.auth.add_member(project["id"], user["id"], [Role.ANNOTATOR])

    monkeypatch.setattr(Request, "stream", stream)
    other, _ = slide_bytes(tmp_path, picture(150, 200, seed=8))
    late = http.post(path, params={"name": "b.tif"}, content=other)
    assert late.status_code == 403, late.text
    assert stored(http) == before
    assert [a.name for a in services.store.list(Asset, project["id"])] == ["a.tif"]


def test_an_interrupted_upload_is_removed_when_the_server_starts(tmp_path):
    data = tmp_path / "workspace"
    # A scripted assistant: the default one would prepare a local model service.
    services = Services(data, chat_provider=ScriptedChat())
    services.close()
    leftover = data / "artifacts" / "tmpab12cd_x"
    leftover.write_bytes(b"II*\0" + bytes(100))
    orphan = data / "artifacts" / "ab" / ("ab" * 32 + ".bin")
    orphan.parent.mkdir()
    orphan.write_bytes(b"II*\0" + bytes(100))
    Services(data, chat_provider=ScriptedChat()).close()
    assert not leftover.exists() and not orphan.exists()


def test_upload_temporary_files_use_the_names_the_cleanup_removes(
    http, project, tmp_path, small_limits, monkeypatch
):
    from monailabel.server.deletion import TEMPORARY

    seen = []
    original = service.Slides.import_file

    def import_file(self, project_id, request, path, digest):
        seen.append((path.parent, path.name, path.stat().st_mode & 0o777))
        return original(self, project_id, request, path, digest)

    monkeypatch.setattr(service.Slides, "import_file", import_file)
    content, _ = slide_bytes(tmp_path)
    assert send(http, project, content).status_code == 201
    [(parent, name, mode)] = seen
    assert parent == http.app.state.services.artifacts.root
    assert TEMPORARY.fullmatch(name) and mode == 0o600


# --- Ordinary images are unchanged ----------------------------------------------------


def test_ordinary_images_and_small_slides_import_exactly_as_before(http, client, project, tmp_path):
    services = http.app.state.services
    source = picture(90, 120)
    files = {}
    for name, kind in [("plain.png", "PNG"), ("photo.jpg", "JPEG"), ("strips.tif", "TIFF")]:
        with io.BytesIO() as stream:
            Image.fromarray(source).save(stream, kind)
            files[name] = stream.getvalue()
    # Pyramids small enough to decode whole, as the pathology quickstart imports them.
    for name, layout in [("pyramid.tiff", "subifd"), ("scan.svs", "pages"), ("UPPER.TIF", "pages")]:
        path = tmp_path / name
        write_slide(
            path,
            pyramid(picture(90, 120, seed=len(files)), 2, tile=32, compression=JPEG),
            layout=layout,
        )
        files[name] = path.read_bytes()
    reference = client.post("/api/projects", {"name": "Reference", "labels": LABELS})
    for name, content in files.items():
        response = send(http, project, content, name=name)
        assert response.status_code == 201, response.text
        asset = response.json()
        # The same call the route made before slides existed.
        expected = services.datasets.import_content(
            reference["id"], ImageMetadata(name=name), content
        )
        assert asset["slide"] is None
        assert asset["image_key"] == expected.image_key and asset["image_key"].endswith(".npy")
        assert asset["source_key"] == expected.source_key
        assert asset["spatial_shape"] == [90, 120] and asset["kind"] == "image2d"
        assert asset["group_id"] == expected.group_id
        with Image.open(io.BytesIO(content)) as decoded:
            pixels = np.asarray(decoded.convert("RGB"), dtype=np.float32) / 255
        np.testing.assert_array_equal(services.artifacts.array(asset["image_key"]), pixels)
        assert http.get(f"/api/assets/{asset['id']}/image").content == content
        assert tile(http, asset, x=0, y=0, width=8, height=8).status_code == 404
    assert not [name for name in stored(http) if "tmp" in name]
    # Records written before slides existed have no slide field, and act as before.
    with services.store.transaction() as session:
        session.connection.execute(
            "UPDATE records SET data=json_remove(data, '$.slide') WHERE kind='Asset'"
        )
        assert (
            '"slide"'
            not in session.connection.execute(
                "SELECT data FROM records WHERE kind='Asset' AND id=?", (asset["id"],)
            ).fetchone()[0]
        )
    assert http.get(f"/api/assets/{asset['id']}").json() == asset
    saved = http.post(
        f"/api/assets/{asset['id']}/review-mask?base_revision=0&covered_labels=0&covered_labels=1",
        content=np.ones((90, 120), dtype=np.uint8).tobytes(),
    )
    assert saved.status_code == 201, saved.text
    np.testing.assert_array_equal(services.artifacts.array(saved.json()["mask_key"]), 1)


def test_ordinary_refusals_are_unchanged_for_tiff_names(http, project, tmp_path, monkeypatch):
    assert send(http, project, b"not an image").status_code == 422
    assert "Could not read this image" in send(http, project, b"II*\0junk").json()["detail"]
    # A large picture that is not a pyramid still meets the pixel limit.
    monkeypatch.setattr("monailabel.server.data.MAX_IMAGE_PIXELS", 5000)
    monkeypatch.setattr(service, "MAX_IMAGE_PIXELS", 5000)
    with io.BytesIO() as stream:
        Image.fromarray(picture(150, 200)).save(stream, "TIFF")
        response = send(http, project, stream.getvalue())
    assert response.status_code == 422
    assert response.json()["detail"] == "Image exceeds the local service pixel limit."
    assert stored(http) == []


# --- Region endpoint ------------------------------------------------------------------


def test_region_tiles_are_private_jpeg_of_the_requested_pixels(http, slide):
    asset, source = slide
    response = tile(http, asset, level=0, x=40, y=30, width=120, height=90)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "content-disposition" not in response.headers
    with Image.open(io.BytesIO(response.content)) as decoded:
        assert decoded.format == "JPEG" and decoded.size == (120, 90)
        pixels = np.asarray(decoded.convert("RGB")).astype(int)
    assert np.abs(pixels - source[30:120, 40:160]).mean() < 8
    # Level 0 is the default; other levels use their own pixel grid.
    assert tile(http, asset, x=40, y=30, width=120, height=90).content == response.content
    response = tile(http, asset, level=2, x=0, y=0, width=50, height=38)
    with Image.open(io.BytesIO(response.content)) as decoded:
        pixels = np.asarray(decoded.convert("RGB")).astype(int)
    assert np.abs(pixels - source[::4, ::4]).mean() < 8


def test_region_requests_are_validated(http, slide):
    for params, status, match in [
        ({"level": 3, "x": 0, "y": 0, "width": 8, "height": 8}, 422, "Choose a level from 0 to 2"),
        ({"level": -1, "x": 0, "y": 0, "width": 8, "height": 8}, 422, ""),
        ({"level": 99, "x": 0, "y": 0, "width": 8, "height": 8}, 422, ""),
        ({"level": "top", "x": 0, "y": 0, "width": 8, "height": 8}, 422, ""),
        ({"x": 0, "y": 0, "width": 201, "height": 8}, 422, "outside this level"),
        ({"x": 193, "y": 0, "width": 8, "height": 8}, 422, "outside this level"),
        ({"x": 0, "y": 143, "width": 8, "height": 8}, 422, "outside this level"),
        ({"level": 2, "x": 0, "y": 0, "width": 51, "height": 8}, 422, "outside this level"),
        ({"x": -1, "y": 0, "width": 8, "height": 8}, 422, ""),
        ({"x": 0, "y": 0, "width": 0, "height": 8}, 422, ""),
        ({"x": 0, "y": 0, "width": 8}, 422, ""),
        ({"x": 0, "y": 0, "width": 4097, "height": 1}, 422, ""),
        # The output is capped whatever the slide could supply.
        ({"x": 0, "y": 0, "width": 2049, "height": 2048}, 413, "at most 2048 by 2048"),
        ({"x": 0, "y": 0, "width": 4096, "height": 1025}, 413, "at most 2048 by 2048"),
    ]:
        response = tile(http, slide[0], **params)
        assert response.status_code == status, (params, response.text)
        assert match in str(response.json()["detail"]), params


def test_region_tiles_follow_project_access(http, client, project, slide):
    asset, _ = slide
    params = {"x": 0, "y": 0, "width": 16, "height": 16}
    other = client.post("/api/projects", {"name": "Other", "labels": LABELS})
    users = {}
    for name in ("reader", "outsider"):
        users[name] = client.post("/api/auth/users", {"username": name, "password": PASSWORD})
    for target, name in ((project, "reader"), (other, "outsider")):
        client.request(
            "PUT",
            f"/api/projects/{target['id']}/members",
            {"user_id": users[name]["id"], "roles": ["reviewer"]},
        )
    http.cookies.clear()
    assert tile(http, asset, **params).status_code == 401
    assert http.get(f"/api/assets/{asset['id']}/image").status_code == 401
    client.post("/api/auth/login", {"username": "reader", "password": PASSWORD})
    assert tile(http, asset, **params).status_code == 200
    # A member of another project names this project's slide.
    client.post("/api/auth/login", {"username": "outsider", "password": PASSWORD})
    assert tile(http, asset, **params).status_code == 403
    assert http.get(f"/api/assets/{asset['id']}").status_code == 403
    assert http.get(f"/api/assets/{asset['id']}/image").status_code == 403
    assert tile(http, {"id": "0" * 32}, **params).status_code == 404


def test_the_slide_source_is_sent_from_disk_under_a_safe_name(
    http, project, tmp_path, small_limits, monkeypatch
):
    content, _ = slide_bytes(tmp_path)
    asset = send(http, project, content, name='a"; filename=evil.svs').json()
    monkeypatch.setattr(
        type(http.app.state.services.artifacts),
        "read",
        lambda self, key: pytest.fail("A slide must not be read into memory."),
    )
    response = http.get(f"/api/assets/{asset['id']}/image")
    assert response.status_code == 200 and response.content == content
    assert response.headers["content-disposition"] == f'attachment; filename="{asset["id"]}.svs"'
    assert response.headers["cache-control"] == "no-store"


# --- A gigapixel slide ----------------------------------------------------------------


def test_a_multi_gigapixel_slide_is_imported_and_read_within_bounded_memory(
    http, project, tmp_path
):
    """The real limits apply here: 2.1 gigapixels in a file smaller than an ordinary image."""
    colours = [(200, 30, 40), (20, 160, 60), (30, 60, 220), (230, 220, 40), (120, 20, 160)]
    tiles = [
        jpeg(np.full((1024, 1024, 3), colour, dtype=np.uint8), quality=60) for colour in colours
    ]
    decoded = [np.asarray(Image.open(io.BytesIO(data)).convert("RGB")) for data in tiles]
    sizes = [(50000 >> n, 42000 >> n) for n in range(5)]
    assert sizes[0][0] * sizes[0][1] > 2_000_000_000

    def choose(level):
        return lambda column, row: tiles[(column * 3 + row * 2 + level) % len(tiles)]

    path = tmp_path / "giga.svs"
    write_slide(
        path,
        [
            Level(size=size, tile=1024, compression=JPEG, stored=choose(level))
            for level, size in enumerate(sizes)
        ],
        layout="pages",
        big=True,
    )
    with path.open("rb") as stream:
        response = send(http, project, stream.read(), name="giga.svs")
    path.unlink()
    assert response.status_code == 201, response.text
    asset = response.json()
    assert asset["spatial_shape"] == [42000, 50000]
    assert [tuple(level.values()) for level in asset["slide"]["levels"]] == sizes
    services = http.app.state.services
    tracemalloc.start()
    try:
        # Four tiles around a corner far from the start of the file.
        with services.slides.readers.reader(asset["source_key"]) as reader:
            pixels = reader.region(0, 48 * 1024 - 700, 40 * 1024 - 600, 1400, 1200)
        response = tile(
            http, asset, level=0, x=50000 - 2048, y=42000 - 2048, width=2048, height=2048
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert response.status_code == 200
    assert peak < 64 * 1024 * 1024
    for (column, row), part in {
        (47, 39): pixels[:600, :700],
        (48, 39): pixels[:600, 700:],
        (47, 40): pixels[600:, :700],
        (48, 40): pixels[600:, 700:],
    }.items():
        expected = decoded[(column * 3 + row * 2) % len(tiles)]
        np.testing.assert_array_equal(part, expected[: part.shape[0], : part.shape[1]])
    response = tile(http, asset, level=4, x=0, y=0, width=1024, height=1024)
    with Image.open(io.BytesIO(response.content)) as overview:
        assert np.abs(np.asarray(overview.convert("RGB")).astype(int) - decoded[4]).mean() < 3
    # Whole-image work is refused without touching the 2.1 gigapixels.
    with pytest.raises(DomainError, match="Select a region"):
        services.artifacts.array(asset["image_key"])


# --- Whole-image paths refuse ---------------------------------------------------------


def test_every_route_keyed_by_an_image_refuses_a_slide_unless_listed(http, slide):
    asset, _ = slide
    checked = 0
    routes = {
        (method.upper(), path)
        for path, methods in http.app.openapi()["paths"].items()
        for method in methods
        if "{asset_id}" in path
    }
    for method, path in sorted(routes - SLIDE_ROUTES):
        target = (
            path.replace("{asset_id}", asset["id"])
            .replace("{version}", "new")
            .replace("{pair_id}", "p")
            .replace("{number}", "1")
            .replace("{path}", "studies")
        )
        # A body far smaller than a mask: the refusal comes before it is read.
        response = http.request(method, target, content=b"\0" * 16)
        assert response.status_code == 422, (method, path, response.text)
        assert response.json()["code"] == "slide_region_required", (method, path)
        assert "hole slide" in response.json()["detail"], (method, path)
        checked += 1
    assert checked >= 20
    # Every listed route exists, so a renamed route cannot stay allowed by accident.
    assert routes >= SLIDE_ROUTES
    assert http.get(f"/api/assets/{asset['id']}").json()["revision"] == 0
    assert http.get(f"/api/assets/{asset['id']}/annotations").json() == []
    assert http.get(f"/api/assets/{asset['id']}/mask-draft?mode=annotation").json()["draft"] is None


def test_refusals_say_what_to_do(http, client, slide):
    asset, _ = slide
    whole = "Whole slides are read by region. Select a region instead of using the whole image."
    response = http.post(f"/api/assets/{asset['id']}/annotate", json={"label_ids": [1]})
    assert response.status_code == 422 and response.json()["detail"] == whole
    mask = http.post(
        f"/api/assets/{asset['id']}/review-mask?base_revision=0&covered_labels=0",
        content=b"\0" * (150 * 200),
    )
    assert mask.status_code == 422 and mask.json()["detail"] == whole
    regions = http.post(
        f"/api/assets/{asset['id']}/region-submissions",
        files={"metadata": (None, "{}"), "mask": ("mask.bin", b"\0")},
    )
    assert regions.status_code == 422
    assert regions.json()["detail"] == (
        "Submit a region of a whole slide with the label map of that region only."
    )
    # Slides open in QuPath only.
    for name, match in (
        ("ohif", "OHIF requires a 3D volume"),
        ("slicer", "Use Slicer for volumes"),
    ):
        response = http.post(f"/api/assets/{asset['id']}/viewer?name={name}")
        assert response.status_code == 422 and match in response.json()["detail"]
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0


def test_services_refuse_a_slide_before_reading_it(http, slide, monkeypatch):
    asset, _ = slide
    services = http.app.state.services
    monkeypatch.setattr(
        SlideReader, "region", lambda *a, **k: pytest.fail("No slide pixels may be read.")
    )
    with pytest.raises(DomainError, match="Select a region instead of using the whole image"):
        services.annotations.annotate(asset["id"], AnnotateRequest(label_ids=[1]))
    region = ImageRegion(x=0, y=0, width=32, height=32)
    # A region is checked against the project before any of its pixels are read.
    with pytest.raises(DomainError, match="Select a model"):
        services.annotations.annotate(
            asset["id"], AnnotateRequest(label_ids=[1], image_region=region)
        )
    with pytest.raises(DomainError, match="Classifying cells on a whole slide is not available"):
        services.classifications.classify(
            asset["id"],
            ClassificationRequest(
                base_revision=0,
                categories=["Tumor", "Stroma"],
                objects=[{"id": "a", "label_id": 1, "region": region}],
            ),
        )
    with pytest.raises(DomainError, match="Select a region") as refusal:
        services.artifacts.array(asset["image_key"])
    assert refusal.value.status == 422 and refusal.value.code == "slide_region_required"
    with pytest.raises(DomainError, match="Select a region"):
        slides.require_bounded(Asset.model_validate(asset))
    assert services.store.list(Asset, asset["project_id"])[0].revision == 0


def test_project_wide_work_skips_slides_instead_of_failing(http, client, project, slide):
    asset, _ = slide
    services = http.app.state.services
    with io.BytesIO() as stream:
        Image.fromarray(picture(40, 60, seed=3)).save(stream, "PNG")
        ordinary = send(http, project, stream.getvalue(), name="ordinary.png").json()
    with services.store.transaction() as session:
        assert [a.id for a in candidates(session, project["id"])] == [ordinary["id"]]
        ranked = pool(session, project["id"], SelectionRequest())
    assert [a.id for a in ranked.assets] == [ordinary["id"]]
    assert ranked.excluded["Whole slide"] == 1
    # A training setup reads the channel layout of every image; a slide has no array.
    learner = services.learning.create(
        project["id"], LearnerCreate(name="Tumor", recipe="monai-unet", label_ids=[0, 1])
    )
    assert learner.config["spatial_dims"] == 2 and learner.config["in_channels"] == 3
    # Export copies the slide file itself; removal and cleanup need no pixels.
    job = client.post(
        f"/api/projects/{project['id']}/exports", {"asset_ids": [asset["id"], ordinary["id"]]}
    )
    exported = client.wait(job["id"])
    archive = services.artifacts.path(exported["archive_key"])
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        assert f"samples/{asset['id']}/image/slide.tif" in names
        slide_file = services.artifacts.path(asset["source_key"])
        assert bundle.read(f"samples/{asset['id']}/image/slide.tif") == slide_file.read_bytes()
    removed = client.request("DELETE", f"/api/assets/{asset['id']}")
    assert removed["asset_ids"] == [asset["id"]]
    assert tile(http, asset, x=0, y=0, width=8, height=8).status_code == 404


# --- QuPath ---------------------------------------------------------------------------


def test_the_qupath_extension_registers_the_slide_reader(tmp_path, monkeypatch):
    built = []

    def run(command, **options):
        # Stands in for QuPath compiling the extension sources.
        built.append(Path(command[2]).name)
        if built[-1] == "build.groovy":
            package = Path(command[-1]) / "org/monailabel/qupath"
            package.mkdir(parents=True)
            (package / "SlideServerBuilder.class").write_bytes(b"\xca\xfe\xba\xbe")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(qupath.subprocess, "run", run)
    jar = qupath.prepare_extension(
        Installation("qupath", "/opt/QuPath/bin/QuPath", "cache", "0.7.1"), tmp_path
    )
    assert built == ["build.groovy", "install.groovy"]
    service = "META-INF/services/qupath.lib.images.servers.ImageServerBuilder"
    with zipfile.ZipFile(jar) as archive:
        # Without this entry QuPath cannot reopen a saved project that shows a slide.
        assert archive.read(service).decode() == "org.monailabel.qupath.SlideServerBuilder\n"
        assert "org/monailabel/qupath/SlideServerBuilder.class" in archive.namelist()
        extension = archive.read("META-INF/services/qupath.lib.gui.extensions.QuPathExtension")
        assert extension.decode() == "org.monailabel.qupath.MonaiLabelExtension\n"
    resources = files("monailabel.viewers").joinpath("resources")
    source = resources.joinpath("qupath/SlideServer.groovy").read_text()
    assert "package org.monailabel.qupath" in source
    assert "class SlideServerBuilder implements ImageServerBuilder<BufferedImage>" in source
    # The browser desktop builds the same archive inside its container.
    desktop = resources.joinpath("desktop/entrypoint.py").read_text()
    assert f'"{service}"' in desktop and '"org.monailabel.qupath.SlideServerBuilder\\n"' in desktop


def test_a_slide_is_offered_only_to_qupath_and_its_panel_can_connect(http, project, slide):
    asset, _ = slide
    for name in ("ohif", "slicer"):
        refused = http.post(f"/api/assets/{asset['id']}/viewer", params={"name": name})
        assert refused.status_code == 422 and "QuPath" in refused.json()["detail"], refused.text
    # Everything the QuPath panel reads before it shows the image.
    for path in (
        f"/api/projects/{project['id']}",
        f"/api/assets/{asset['id']}",
        f"/api/projects/{project['id']}/models?asset_id={asset['id']}",
        f"/api/projects/{project['id']}/permissions",
        f"/api/assets/{asset['id']}/mask-draft?mode=annotation",
        f"/api/projects/{project['id']}/review-units",
        f"/api/projects/{project['id']}/decisions",
    ):
        response = http.get(path)
        assert response.status_code == 200, (path, response.text)
