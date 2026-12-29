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

"""Offline verification for MONAI Label dataset ZIPs. Never extract or display source data."""

import hashlib
import hmac
from collections import Counter
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from monailabel.core.models import Label
from monailabel.core.review_units import FrameScope, RegionScope, UnitScope

try:
    from lzma import LZMAError
except ImportError:  # A Python built without liblzma cannot open such members at all.
    LZMAError = CompressionError  # type: ignore[assignment,misc]


class FileRecord(BaseModel):
    path: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


class Verdict(BaseModel):
    verdict: Literal["accepted", "changes_requested", "pending"]
    annotation_id: str | None = None
    asset_id: str | None = None
    revision: int | None = None


class Reference(BaseModel):
    id: str
    revision: int = Field(ge=1)
    file: str
    covered_labels: list[int] = Field(default_factory=list)
    review: Verdict
    scope: UnitScope | None = None


class Sample(BaseModel):
    id: str
    group_id: str = Field(min_length=1)
    kind: Literal["image2d", "volume3d", "video"]
    image: str
    split: Literal["train", "validation", "pool"]
    spatial_shape: list[int] = Field(default_factory=list, max_length=3)
    affine: list[list[float]] | None = None
    frames: int | None = None
    annotations: list[Reference]
    review_units: list[Reference]


class ReleaseSummary(BaseModel):
    fingerprint: str = Field(pattern="^[0-9a-f]{64}$")
    references: int
    scoped_samples: int
    structures: dict[int, int]


class Manifest(BaseModel):
    schema_version: Literal[1]
    classes: list[Label]
    files: list[FileRecord]
    assets: list[Sample] = Field(min_length=1)
    release: ReleaseSummary | None = None


def sample_issues(sample: Sample, reviewed: bool, coverage: Counter[int]) -> set[str]:
    errors: set[str] = set()
    shape = sample.spatial_shape
    if sample.kind == "video":
        if not sample.frames or sample.frames < 1:
            errors.add("invalid_frame_count")
    elif len(shape) != (3 if sample.kind == "volume3d" else 2) or min(shape) <= 0:
        errors.add("invalid_dimensions")
    elif sample.kind == "volume3d":
        if (
            not sample.affine
            or len(sample.affine) != 4
            or any(len(row) != 4 for row in sample.affine)
        ):
            errors.add("invalid_affine")
        else:
            mat = np.asarray(sample.affine)
            if (
                not np.isfinite(mat).all()
                or np.linalg.matrix_rank(mat[:3, :3]) != 3
                or not np.allclose(mat[3], [0, 0, 0, 1])
            ):
                errors.add("invalid_affine")
    if reviewed:
        if sample.split == "validation":
            errors.add("evaluation_data_in_release")
        if sample.review_units:
            if sample.annotations:
                errors.add("aggregate_in_scoped_release")
        elif len(sample.annotations) != 1 or sample.kind == "video":
            errors.add("missing_current_reference")
    for row in sample.annotations + sample.review_units:
        decision = row.review
        if reviewed and decision.verdict != "accepted":
            errors.add("unaccepted_reference")
        if decision.verdict != "pending" and (
            decision.annotation_id != row.id
            or decision.asset_id != sample.id
            or decision.revision != row.revision
        ):
            errors.add("review_mismatch")
        targets = set(row.covered_labels) - {0}
        if reviewed and (not targets.intersection(coverage) or not targets <= coverage.keys()):
            errors.add("invalid_coverage")
        coverage.update(targets)
    for row in sample.review_units:
        scope = row.scope
        if isinstance(scope, FrameScope):
            if sample.kind != "video" or scope.stop > (sample.frames or 0):
                errors.add("invalid_frame_range")
        elif isinstance(scope, RegionScope):
            region = scope.region
            if (
                sample.kind != "image2d"
                or len(shape) != 2
                or region.x + region.width > shape[1]
                or region.y + region.height > shape[0]
            ):
                errors.add("invalid_region")
        else:
            errors.add("missing_review_scope")
    return errors


def check(archive: ZipFile, issues: Counter[str]) -> dict[str, int | bool]:
    entries = archive.infolist()
    if len({i.filename.casefold() for i in entries}) != len(entries):
        issues["duplicate_member"] += 1
        return {}
    if archive.getinfo("manifest.json").file_size > 64 * 1024 * 1024:
        issues["manifest_too_large"] += 1
        return {}
    manifest = Manifest.model_validate_json(archive.read("manifest.json"))
    release = manifest.release
    coverage: Counter[int] = Counter({label.id: 0 for label in manifest.classes if label.id})
    if len(coverage) + 1 != len(manifest.classes) or not any(
        label.id == 0 for label in manifest.classes
    ):
        issues["invalid_labels"] += 1
    references = 0
    required = []
    seen = set()
    for sample in manifest.assets:
        if sample.id in seen:
            issues["duplicate_sample"] += 1
        seen.add(sample.id)
        issues.update(sample_issues(sample, release is not None, coverage))
        refs = sample.annotations + sample.review_units
        references += len(refs)
        members = [sample.image, *[row.file for row in refs]]
        for name in members:
            if (
                not name.startswith("samples/" + sample.id + "/")
                or "\\" in name
                or any(part in {"", ".", ".."} for part in name.split("/"))
            ):
                issues["invalid_member_path"] += 1
        required.extend(members)
    if release:
        required.append("dataset-card.md")
        if (
            release.references != references
            or release.structures != dict(coverage)
            or release.scoped_samples != sum(bool(a.review_units) for a in manifest.assets)
        ):
            issues["release_counts_mismatch"] += 1
    listed = {row.path for row in manifest.files}
    if (
        len(required) != len(listed)
        or len(listed) != len(manifest.files)
        or listed != set(required)
        or listed | {"manifest.json"} != set(archive.namelist())
    ):
        issues["file_inventory_mismatch"] += 1
    if not issues:
        for row in manifest.files:
            if archive.getinfo(row.path).file_size != row.size_bytes:
                issues["size_mismatch"] += 1
                continue
            with archive.open(row.path) as stream:
                digest = hashlib.sha256()
                while block := stream.read(1024 * 1024):
                    digest.update(block)
                if digest.hexdigest() != row.sha256:
                    issues["checksum_mismatch"] += 1
    return {
        "samples": len(seen),
        "references": references,
        "reviewed_release": release is not None,
        "files": len(listed),
    }


def verify_export(path: Path, expected_sha256: str | None = None) -> dict[str, object]:
    issues: Counter[str] = Counter()
    result: dict[str, object] = {}
    try:
        with path.open("rb") as stream:
            if expected_sha256:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if not expected_sha256.isascii() or not hmac.compare_digest(
                    digest, expected_sha256.lower()
                ):
                    issues["archive_checksum_mismatch"] += 1
            if not issues:
                stream.seek(0)
                with ZipFile(stream) as archive:
                    result.update(check(archive, issues))
    except (
        OSError,
        BadZipFile,
        CompressionError,
        LZMAError,
        RuntimeError,
        KeyError,
        ValidationError,
        EOFError,
        ValueError,
        np.linalg.LinAlgError,
    ):
        issues["unreadable_archive_or_manifest"] += 1
    return {**result, "valid": not issues, "issues": dict(sorted(issues.items()))}
