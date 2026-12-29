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

"""Import whole slides and serve their regions from a few open files."""

import io
import os
from pathlib import Path
from threading import Lock

from PIL import Image as PILImage

from monailabel.core.errors import DomainError
from monailabel.core.models import Asset, ImageMetadata
from monailabel.server.data import MAX_FILE_BYTES, MAX_IMAGE_PIXELS, Datasets
from monailabel.server.slides.reader import Readers, SlideReader
from monailabel.server.slides.tiff import Unreadable
from monailabel.server.storage import Artifacts

MAX_SLIDE_BYTES = 16 * 1024 * 1024 * 1024
# Display tiles: enough for a viewer's largest tile, far less than a region a model reads.
MAX_TILE_SIDE = 4096
MAX_TILE_PIXELS = 2048 * 2048
FORMATS = (
    "Whole slides must be tiled pyramidal TIFF, BigTIFF or Aperio SVS files with 8-bit "
    "JPEG, LZW, Deflate or uncompressed tiles."
)


def max_slide_bytes() -> int:
    """The configured size limit of one slide file; zero keeps every import bounded."""
    # An empty value, as a Compose file passes for an unset variable, keeps the default.
    value = os.environ.get("MONAILABEL_MAX_SLIDE_BYTES", "").strip()
    if not value:
        return MAX_SLIDE_BYTES
    if not value.isdecimal():
        raise ValueError("MONAILABEL_MAX_SLIDE_BYTES must be a whole number of bytes.")
    return int(value)


def size_text(size: int) -> str:
    for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if size >= scale:
            return f"{size / scale:.4g} {unit}"
    return f"{size} bytes"


class Slides:
    def __init__(self, datasets: Datasets, artifacts: Artifacts):
        self.datasets, self.artifacts = datasets, artifacts
        self.max_bytes = max_slide_bytes()
        self.readers = Readers(artifacts)
        # Serializes the move into storage with the record that makes the file reachable.
        self.registering = Lock()

    def close(self) -> None:
        self.readers.close()

    def import_file(
        self, project_id: str, request: ImageMetadata, path: Path, digest: str
    ) -> Asset:
        """Register an upload that was streamed to `path`, as a slide when it is one.

        A file within the limits of an ordinary image is imported exactly as before
        unless it is a pyramid too large to decode whole.
        """
        size = path.stat().st_size
        bounded = size <= MAX_FILE_BYTES
        try:
            reader = SlideReader(path)
        except Unreadable as refusal:
            if bounded:
                return self.datasets.import_content(project_id, request, path.read_bytes())
            raise DomainError(f"{refusal} {FORMATS}") from refusal
        try:
            info = reader.info
            pixels = info.levels[0].width * info.levels[0].height
            if bounded and pixels <= MAX_IMAGE_PIXELS:
                return self.datasets.import_content(project_id, request, path.read_bytes())
            smallest = info.levels[-1]
            if smallest.width * smallest.height > MAX_IMAGE_PIXELS:
                raise DomainError(
                    "This image has no reduced-resolution levels small enough to preview. "
                    "Save it as a pyramidal tiled TIFF and import it again."
                )
            try:
                reader.validate()
            except Unreadable as refusal:
                raise DomainError(f"{refusal} {FORMATS}") from refusal
        finally:
            reader.close()
        with self.registering:
            created = not self.artifacts.path(f"{digest}.bin").exists()
            key = self.artifacts.adopt(path, digest)
            try:
                return self.datasets.register(
                    project_id,
                    request,
                    Asset(
                        project_id=project_id,
                        name=request.name,
                        group_id=request.group_id or f"image:{key}",
                        split=request.split,
                        image_key=key,
                        spatial_shape=[info.levels[0].height, info.levels[0].width],
                        source_key=key,
                        slide=info,
                    ),
                )
            except BaseException:
                # A refused import must not keep gigabytes that no record names.
                if created:
                    self.artifacts.path(key).unlink(missing_ok=True)
                raise

    def region(self, asset: Asset, level: int, x: int, y: int, width: int, height: int) -> bytes:
        """A display tile. It is re-encoded; models read the stored pixels instead."""
        if asset.slide is None or asset.source_key is None:
            raise DomainError("This image is not a whole slide.", status=404)
        if max(width, height) > MAX_TILE_SIDE or width * height > MAX_TILE_PIXELS:
            raise DomainError("Request a tile of at most 2048 by 2048 pixels.", status=413)
        with self.readers.reader(asset.source_key) as reader:
            pixels = reader.region(level, x, y, width, height)
        with io.BytesIO() as stream:
            PILImage.fromarray(pixels).save(stream, "JPEG", quality=90)
            return stream.getvalue()
