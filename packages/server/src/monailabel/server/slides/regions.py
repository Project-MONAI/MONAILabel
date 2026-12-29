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

"""Region work on a whole slide: stored pixels in, label maps the size of the region out.

A slide has no label map of the whole image. Each submitted region is a review unit
with its own revisions, and the slide's revision counts those submissions.
"""

import numpy as np

from monailabel.core.errors import Conflict, DomainError, NotFound
from monailabel.core.geometry import region_pixels
from monailabel.core.models import (
    Asset,
    ImageRegion,
    Project,
    Proposal,
    ReviewDecision,
    SpatialPrompt,
)
from monailabel.core.ports import Image, Mask
from monailabel.core.review_units import (
    RegionReview,
    RegionScope,
    ReviewUnit,
    SlideRegionCorrection,
    SlideRegionSubmission,
    UnitAnnotation,
)
from monailabel.server.review_units.decisions import check_reviewer
from monailabel.server.review_units.service import ReviewUnits, overlaps
from monailabel.server.slides.reader import SlideReader
from monailabel.server.storage import Artifacts, Session, Store


def source_pixels(artifacts: Artifacts, key: str, region: ImageRegion) -> Image:
    """Model input for one region, read from the stored file and never from display tiles."""
    try:
        reader = SlideReader(artifacts.path(key))
    except FileNotFoundError:
        raise NotFound("Artifact", key) from None
    try:
        return reader.pixels(region)
    finally:
        reader.close()


def at_origin(region: ImageRegion) -> ImageRegion:
    """The same footprint in the coordinates of its own pixels."""
    return region.model_copy(update={"x": 0, "y": 0})


def in_region(spatial: SpatialPrompt, region: ImageRegion) -> SpatialPrompt:
    """Points and a box given on the slide, in the coordinates of the region's pixels."""

    def moved(point: list[float]) -> list[float]:
        return [point[0] - region.y, point[1] - region.x]

    return spatial.model_copy(
        update={
            "points": [
                p.model_copy(update={"coordinates": moved(p.coordinates)}) for p in spatial.points
            ],
            "box": [moved(p) for p in spatial.box] if spatial.box else None,
        }
    )


def find_unit(
    units: list[ReviewUnit], asset: Asset, region: ImageRegion, refusal: str
) -> ReviewUnit | None:
    """The review unit of exactly this region. A region may not overlap another."""
    if (
        region.x + region.width > asset.spatial_shape[1]
        or region.y + region.height > asset.spatial_shape[0]
    ):
        raise DomainError(refusal)
    scope = RegionScope(region=region)
    for unit in units:
        if unit.scope == scope:
            return unit
    for unit in units:
        if isinstance(unit.scope, RegionScope) and overlaps(unit.scope.region, region):
            raise Conflict(
                f"This region overlaps {unit.name}. Reopen that region to revise it, "
                "or select a separate region."
            )
    return None


def revision(store: Store, asset: Asset, region: ImageRegion | None) -> int:
    """What a viewer's request is based on. A region of a slide has revisions of its own."""
    if asset.slide is None or region is None:
        return asset.revision
    scope = RegionScope(region=region)
    with store.reading() as session:
        units = ReviewUnits.for_asset(session, asset.project_id, asset.id)
    return next((unit.revision for unit in units if unit.scope == scope), 0)


def check(store: Store, asset: Asset, region: ImageRegion) -> ReviewUnit | None:
    with store.reading() as session:
        return find_unit(
            ReviewUnits.for_asset(session, asset.project_id, asset.id),
            asset,
            region,
            "Select a region inside the source 2D image.",
        )


def begin(
    store: Store, artifacts: Artifacts, asset: Asset, region: ImageRegion
) -> tuple[Image, Mask, int]:
    """Model input, the label map to change and the revision of the region they are from."""
    unit = check(store, asset, region)
    saved = store.get(UnitAnnotation, unit.annotation_id) if unit and unit.annotation_id else None
    mask = (
        artifacts.array(saved.mask_key).copy()
        if saved
        else np.zeros((region.height, region.width), dtype=np.uint8)
    )
    return source_pixels(artifacts, asset.image_key, region), mask, saved.revision if saved else 0


def label_map(
    session: Session, asset: Asset, region: ImageRegion, coverage: list[int], content: bytes
) -> Mask:
    """The label map of one region as it was sent, once it fits the region and the project."""
    if len(content) != region.width * region.height:
        raise DomainError("The mask must hold exactly the pixels of the submitted region.")
    mask = np.frombuffer(content, dtype=np.uint8).reshape(region.height, region.width)
    ids = {label.id for label in session.get(Project, asset.project_id).labels}
    if len(set(coverage)) != len(coverage) or not set(coverage) <= ids:
        raise DomainError("Review coverage must use unique project label IDs.")
    if not {int(value) for value in np.unique(mask)} <= ids:
        raise DomainError("Mask contains IDs outside the project's label definitions.")
    if np.any(mask[~region_pixels(region)]):
        raise DomainError("The mask has labels outside the outline of the submitted region.")
    return mask


def submit(
    store: Store,
    artifacts: Artifacts,
    asset_id: str,
    body: SlideRegionSubmission,
    content: bytes,
    user_id: str,
) -> UnitAnnotation:
    """Save a region's label map as a new revision of that region, for review."""
    region = body.region
    coverage = body.covered_labels
    with store.transaction() as session:
        asset = session.get(Asset, asset_id)
        if asset.slide is None:
            raise DomainError("This image is not a whole slide.")
        mask = label_map(session, asset, region, coverage, content)
        units = ReviewUnits.for_asset(session, asset.project_id, asset.id)
        unit = find_unit(units, asset, region, "The submitted region lies outside the slide.")
        if (unit.revision if unit else 0) != body.base_revision:
            raise Conflict("This region changed. Reopen its current revision before submitting.")
        proposal = None
        if body.proposal_id:
            proposal = session.get(Proposal, body.proposal_id)
            if proposal.editor_owner_id and proposal.editor_owner_id != user_id:
                raise DomainError("This refinement preview is private.", status=403)
            if (
                proposal.asset_id != asset.id
                or proposal.status != "pending"
                or proposal.image_region != region
            ):
                raise Conflict("Proposal is not pending for this region.")
            if proposal.base_revision != body.base_revision:
                raise Conflict("Proposal was generated from an older revision of this region.")
        if unit and unit.annotation_id:
            saved = session.get(UnitAnnotation, unit.annotation_id)
            if set(saved.covered_labels) == set(coverage) and np.array_equal(
                artifacts.array(saved.mask_key), mask
            ):
                return saved
        if unit is None:
            unit = ReviewUnit(
                project_id=asset.project_id,
                asset_id=asset.id,
                name=f"Region {len(units) + 1}",
                scope=RegionScope(region=region),
                label_ids=coverage,
            )
            session.insert(unit)
        annotation = UnitAnnotation(
            project_id=asset.project_id,
            asset_id=asset.id,
            unit_id=unit.id,
            revision=unit.revision + 1,
            source_revision=asset.revision + 1,
            # No label map of the whole slide exists for a region to be cut from.
            source_annotation_id="",
            scope=unit.scope,
            covered_labels=coverage,
            image_key=asset.image_key,
            mask_key=artifacts.put_array(mask),
            created_by=user_id,
        )
        session.insert(annotation)
        session.update(
            unit.model_copy(
                update={
                    "annotation_id": annotation.id,
                    "revision": annotation.revision,
                    "label_ids": coverage,
                }
            )
        )
        session.update(asset.model_copy(update={"revision": annotation.source_revision}))
        if proposal:
            session.update(proposal.model_copy(update={"status": "accepted"}))
    return annotation


def correct(
    store: Store,
    artifacts: Artifacts,
    unit_id: str,
    body: SlideRegionCorrection,
    content: bytes,
    user_id: str,
) -> RegionReview:
    """Accept a submitted region of a slide as its reviewer corrected it.

    The corrected label map becomes the next revision of that region, naming the revision
    it corrects, and Good is recorded on it. With nothing changed, Good is recorded on the
    revision that was reviewed.
    """
    from monailabel.server.model_splits import refresh_percentage_sets

    with store.transaction() as session:
        unit = session.get(ReviewUnit, unit_id)
        asset = session.get(Asset, unit.asset_id)
        if asset.slide is None or not isinstance(unit.scope, RegionScope):
            raise DomainError(
                "Only a region of a whole slide is accepted with corrections here. "
                "Review other regions with Good or Needs changes."
            )
        if unit.revision != body.base_revision or not unit.annotation_id:
            raise Conflict("This review item changed. Reopen its current revision.")
        coverage = body.covered_labels
        mask = label_map(session, asset, unit.scope.region, coverage, content)
        reviewed = session.get(UnitAnnotation, unit.annotation_id)
        previous = next(
            (
                d
                for d in reversed(session.list(ReviewDecision, unit.project_id))
                if d.annotation_id == reviewed.id
            ),
            None,
        )
        if (previous.id if previous else None) != body.decision_id:
            raise Conflict("The review decision changed. Refresh before reviewing.")
        # The revision under review is the one being corrected, not the correction.
        check_reviewer(session, unit.project_id, reviewed, user_id)
        annotation = reviewed
        if set(reviewed.covered_labels) != set(coverage) or not np.array_equal(
            artifacts.array(reviewed.mask_key), mask
        ):
            annotation = UnitAnnotation(
                project_id=asset.project_id,
                asset_id=asset.id,
                unit_id=unit.id,
                revision=unit.revision + 1,
                source_revision=asset.revision + 1,
                source_annotation_id="",
                scope=unit.scope,
                covered_labels=coverage,
                image_key=asset.image_key,
                mask_key=artifacts.put_array(mask),
                created_by=user_id,
                corrects=reviewed.id,
            )
            session.insert(annotation)
            session.update(
                unit.model_copy(
                    update={
                        "annotation_id": annotation.id,
                        "revision": annotation.revision,
                        "label_ids": coverage,
                    }
                )
            )
            session.update(asset.model_copy(update={"revision": annotation.source_revision}))
        decision = ReviewDecision(
            project_id=unit.project_id,
            asset_id=unit.asset_id,
            annotation_id=annotation.id,
            revision=annotation.revision,
            reviewer_id=user_id,
            verdict="accepted",
            comment=body.comment,
        )
        session.insert(decision)
        refresh_percentage_sets(session, unit.project_id)
    return RegionReview(annotation=annotation, decision=decision)
