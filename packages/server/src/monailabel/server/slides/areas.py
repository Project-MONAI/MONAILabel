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

"""An area of a whole slide, annotated in tiles as one job.

The area becomes a few regions, each with a proposal of its own for a person to correct and
submit. One tile of pixels and one region's label map are in memory at a time, and no
proposal is stored when the job is cancelled or fails.
"""

from collections.abc import Callable

import numpy as np
from pydantic import JsonValue

from monailabel.core.errors import Conflict, DomainError, NotFound
from monailabel.core.models import Asset, Job, Project, Proposal
from monailabel.core.review_units import RegionScope
from monailabel.core.slide_areas import SlideAreaRequest, area_cells
from monailabel.server.image_annotation import TILE_PROMPT
from monailabel.server.jobs import JobContext, Jobs, Outcome
from monailabel.server.models import Models
from monailabel.server.review_units.service import ReviewUnits, overlaps
from monailabel.server.selection import remote_model
from monailabel.server.slides.reader import SlideReader
from monailabel.server.storage import Artifacts, Store


def prepare(
    store: Store, artifacts: Artifacts, models: Models, asset_id: str, request: SlideAreaRequest
) -> Callable[[JobContext], Outcome]:
    """Check everything a person can correct before any tile is read."""
    asset = store.get(Asset, asset_id)
    project = store.get(Project, asset.project_id)
    if asset.slide is None:
        raise DomainError("This image is not a whole slide.")
    area, tiling = request.area, request.image_tiling
    if (
        area.x + area.width > asset.spatial_shape[1]
        or area.y + area.height > asset.spatial_shape[0]
    ):
        raise DomainError("Select an area inside the slide.")
    cells = area_cells(area, tiling)
    with store.reading() as session:
        units = ReviewUnits.for_asset(session, asset.project_id, asset.id)
    for unit in units:
        # A region is revised on its own; an area never replaces one.
        if isinstance(unit.scope, RegionScope) and any(
            overlaps(cell.region, unit.scope.region) for cell in cells
        ):
            raise Conflict(
                f"This area overlaps {unit.name}. Select an area clear of the submitted "
                "regions, or select that region to revise it."
            )
    foreground = [label.id for label in project.labels if label.id]
    label_ids = request.label_ids or foreground
    if not label_ids:
        raise DomainError("Choose at least one label to annotate.")
    if len(set(label_ids)) != len(label_ids) or not set(label_ids) <= set(foreground):
        raise DomainError("Select unique foreground label IDs from this project.")
    assignments: dict[str, list[int]] = {}
    for label in label_ids:
        identifier = request.model_id or project.defaults.get(label) or project.annotation_model_id
        if not identifier:
            raise DomainError(f"Select a model; label {label} has no default.")
        model = models.get(project.id, identifier)
        if models.requires_spatial(model):
            raise DomainError(
                f"{model.name} needs points or a box, so it cannot annotate an area in tiles. "
                "Choose a model that runs without prompts."
            )
        if models.requires_3d(model):
            raise DomainError(f"{model.name} reads volumes. Choose a model for 2D images.")
        if label not in model.label_ids and not models.promptable(model):
            raise DomainError(f"Selected model does not support label {label}.")
        assignments.setdefault(identifier, []).append(label)
    tiles = sum(len(cell.tiles) for cell in cells)
    outside = [
        model.name
        for model in (models.get(project.id, identifier) for identifier in assignments)
        if remote_model(model)
    ]
    if outside and not request.allow_remote:
        raise DomainError(
            f"This area would send {tiles:,} {'tile' if tiles == 1 else 'tiles'} of the slide "
            f"to {', '.join(outside)}, outside this server. Confirm remote processing to go on.",
            code="remote_confirmation_required",
            status=428,
        )

    def work(context: JobContext) -> Outcome:
        chosen = [
            models.for_labels(models.get(project.id, identifier), selected)
            for identifier, selected in assignments.items()
        ]
        steps, done = tiles * len(chosen), 0
        try:
            reader = SlideReader(artifacts.path(asset.image_key))
        except FileNotFoundError:
            raise NotFound("Artifact", asset.image_key) from None
        proposals: list[Proposal] = []
        try:
            for number, cell in enumerate(cells, 1):
                mask = np.zeros((cell.region.height, cell.region.width), dtype=np.uint8)
                for tile in cell.tiles:
                    r, w = tile.read, tile.write
                    # Full-resolution pixels of this tile and its context, never display tiles.
                    supplied = reader.pixels(r)
                    owned = (
                        slice(w.y - r.y, w.y - r.y + w.height),
                        slice(w.x - r.x, w.x - r.x + w.width),
                    )
                    top, left = w.y - cell.region.y, w.x - cell.region.x
                    target = mask[top : top + w.height, left : left + w.width]
                    for model in chosen:
                        detail = (
                            f"Tile {done // len(chosen) + 1} of {tiles} · "
                            f"region {number} of {len(cells)} · {model.name}"
                        )
                        # Also where a cancelled job stops.
                        context.progress(done / steps, detail)
                        try:
                            result = models.predict(
                                project, model, supplied, request.prompt + TILE_PROMPT
                            )[owned]
                        except DomainError as exc:
                            raise DomainError(
                                f"{detail}: {exc}", code=exc.code, status=exc.status
                            ) from exc
                        found = np.isin(result, [x for x in model.label_ids if x in label_ids])
                        if np.any(found & (target != 0) & (target != result)):
                            raise Conflict(
                                "The models of this request label the same pixels differently. "
                                "Annotate their labels separately."
                            )
                        target[found] = result[found]
                        done += 1
                proposals.append(
                    Proposal(
                        project_id=project.id,
                        asset_id=asset.id,
                        # No region of the area is submitted yet.
                        base_revision=0,
                        model_ids=list(assignments),
                        label_ids=label_ids,
                        mask_key=artifacts.put_array(mask),
                        prompt=request.prompt,
                        image_region=cell.region,
                        image_tiling=tiling,
                    )
                )
        finally:
            reader.close()
        summary: dict[str, JsonValue] = {
            "proposal_ids": [proposal.id for proposal in proposals],
            "regions": len(cells),
            "tiles": tiles,
        }
        return Outcome(summary, list(proposals))

    return work


def start(
    store: Store,
    artifacts: Artifacts,
    models: Models,
    jobs: Jobs,
    asset_id: str,
    request: SlideAreaRequest,
    user_id: str,
    key: str | None = None,
) -> Job:
    work = prepare(store, artifacts, models, asset_id, request)
    project_id = store.get(Asset, asset_id).project_id
    payload = request.model_dump(mode="json") | {"asset_id": asset_id, "user_id": user_id}
    return jobs.submit("annotate_area", project_id, payload, work, key)
