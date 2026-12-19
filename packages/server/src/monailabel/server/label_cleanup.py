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

"""Remove deleted samples' unused structures without changing surviving label IDs."""

from typing import Any

import numpy as np

from monailabel.core.colors import normalize
from monailabel.core.models import Project
from monailabel.server.storage import Artifacts, Session, referenced_assets

Row = tuple[str, str, dict[str, Any]]


def label_references(value: object, names: dict[str, int]) -> set[int]:
    result: set[int] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "label_id" and isinstance(item, int):
                result.add(item)
            elif key in {
                "label_ids",
                "covered_labels",
                "uncertain_labels",
                "eligible_labels",
            } and isinstance(item, list):
                result.update(v for v in item if isinstance(v, int))
            elif key in {"source_labels", "targets"} and isinstance(item, list):
                result.update(
                    names[normalize(v)]
                    for v in item
                    if isinstance(v, str) and normalize(v) in names
                )
            elif key == "target" and isinstance(item, str) and normalize(item) in names:
                result.add(names[normalize(item)])
            elif key == "labels" and isinstance(item, list):
                result.update(
                    v["id"] for v in item if isinstance(v, dict) and isinstance(v.get("id"), int)
                )
            elif key == "label_mapping" and isinstance(item, dict):
                result.update(v for v in item.values() if isinstance(v, int))
            elif key == "label_map" and isinstance(item, dict):
                # A surviving external editor may have unsaved tracks in any mapped class.
                result.update(int(v) for v in item if str(v).isdigit())
            elif isinstance(item, dict | list):
                result.update(label_references(item, names))
    elif isinstance(value, list):
        for item in value:
            result.update(label_references(item, names))
    return result


def prune_labels(
    session: Session,
    project: Project,
    removed: list[Row],
    remaining: list[Row],
    artifacts: Artifacts,
) -> None:
    names = {normalize(label.name): label.id for label in project.labels}

    def references(rows: list[Row], needed: set[int] | None = None) -> set[int]:
        used: set[int] = set()
        for kind, _, data in rows:
            # Chat transcripts contain historical copies of whole projects. They do
            # not make every old label a live dependency of an unrelated sample.
            if kind in {"Conversation", "ToolExecution", "JobLog"}:
                continue
            if kind == "Job" and not referenced_assets(data):
                continue
            used.update(label_references(data, names))
            if needed is not None and needed <= used:
                return used
            for key in ("mask_key", "fixture_key"):
                if data.get(key):
                    used.update(int(v) for v in np.unique(artifacts.array(data[key])))
            if data.get("tracks_key"):
                used.update(label_references(artifacts.json(data["tracks_key"]), names))
        return used

    foreground = {label.id for label in project.labels if label.id}
    if not foreground:
        return
    # With no samples left, every unused definition is eligible. There is no
    # need to decode masks that are being deleted just to rediscover those IDs.
    candidates = (
        references(removed, foreground) & foreground
        if any(kind in {"Asset", "VideoAsset"} for kind, _, _ in remaining)
        else foreground
    )
    if not candidates:
        return
    obsolete = candidates - references(remaining, candidates)
    labels = [label for label in project.labels if label.id not in obsolete]
    if labels == project.labels:
        return
    session.update(
        project.model_copy(
            update={
                "labels": labels,
                "structure_guide": {
                    k: v for k, v in project.structure_guide.items() if k not in obsolete
                },
                "defaults": {k: v for k, v in project.defaults.items() if k not in obsolete},
                "label_id_high_watermark": max(
                    project.label_id_high_watermark, max(label.id for label in project.labels)
                ),
                "version": project.version + 1,
            }
        )
    )
