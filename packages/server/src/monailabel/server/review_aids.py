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

"""What a reviewer reads beside a submitted mask: its changes, a model's mask and its coverage.

Everything here is for looking at. No answer is a mask to save, submit or train on.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from threading import BoundedSemaphore
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, Depends, Path, Query
from fastapi.responses import Response
from numpy.typing import NDArray
from pydantic import Field

from monailabel.core.errors import DomainError, NotFound
from monailabel.core.geometry import region_pixels, region_slice
from monailabel.core.models import (
    Annotation,
    Asset,
    Contract,
    ImageRegion,
    Job,
    Label,
    ModelRecord,
    Project,
    Proposal,
    User,
)
from monailabel.core.ports import Mask
from monailabel.core.review_units import RegionScope, ReviewUnit, UnitAnnotation
from monailabel.server.access import Idempotency, Principal, Service, authorize, check_preview
from monailabel.server.inspection import open_pair
from monailabel.server.mask_changes import (
    Difference,
    image_changes,
    model_part,
    structure_sites,
    volume_changes,
)
from monailabel.server.review_units.preview import current_reference
from monailabel.server.service import Services
from monailabel.server.storage import Artifacts, Session

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])
# Each check holds two label maps of a whole sample in memory.
_checks = BoundedSemaphore(2)
Revision = Annotated[int, Query(ge=1, le=2**31)]


@contextmanager
def checking() -> Iterator[None]:
    if not _checks.acquire(timeout=1):
        raise DomainError("Another mask check is running. Try again shortly.", status=429)
    try:
        yield
    finally:
        _checks.release()


class LabelChange(Contract):
    label_id: int
    name: str
    added: int
    removed: int


class SliceChange(Contract):
    label_id: int
    added: int
    removed: int
    position: list[int]
    axis: int
    index: int


class AreaChange(Contract):
    label_id: int
    added: int
    removed: int
    position: list[int]
    bounds: list[list[int]]


class EarlierRevision(Contract):
    kind: Literal["annotation"] = "annotation"
    annotation_id: str
    revision: int
    mask: str


class EarlierRegion(Contract):
    kind: Literal["unit"] = "unit"
    unit_id: str
    revision: int
    mask: str


class ModelName(Contract):
    id: str
    name: str


class SlicePlane(Contract):
    axis: int
    index: int


class ModelMask(Contract):
    proposal_id: str
    models: list[ModelName]
    label_ids: list[int]
    scope: Literal["full", "slice", "region"]
    slice: SlicePlane | None
    region: ImageRegion | None
    base_revision: int
    created_at: datetime
    mask: str


class ComparedModel(ModelMask):
    kind: Literal["proposal"] = "proposal"


class Changes(Contract):
    revision: int
    unit: Literal["voxels", "pixels"]
    labels: list[LabelChange]
    places: list[SliceChange] | list[AreaChange]
    omitted: int


class AnnotationChanges(Changes):
    annotation_id: str
    against: EarlierRevision | ComparedModel | None


class RegionChanges(Changes):
    unit_id: str
    against: EarlierRegion | None


class ComparisonModel(Contract):
    id: str
    name: str
    label_ids: list[int]


class ModelMasks(Contract):
    asset_id: str
    revision: int
    annotation_id: str | None
    origin: ModelMask | None
    predictions: list[ModelMask]
    models: list[ComparisonModel]


class ComparisonRequest(Contract):
    model_id: str = Field(min_length=1, max_length=64)
    base_revision: int = Field(ge=0)


class StructureCoverage(Contract):
    label_id: int
    name: str
    color: str
    state: Literal["present", "absent", "uncertain", "uninspected"]
    count: int
    position: list[int] | None


class Coverage(Contract):
    asset_id: str
    revision: int
    annotation_id: str | None
    recordable: bool
    structures: list[StructureCoverage]


def structures(project: Project) -> list[Label]:
    return [label for label in project.labels if label.id]


def summary(
    difference: Difference, labels: list[Label]
) -> tuple[list[LabelChange], list[SliceChange] | list[AreaChange]]:
    changes = [
        LabelChange(
            label_id=label.id,
            name=label.name,
            added=difference.added[label.id],
            removed=difference.removed[label.id],
        )
        for label in labels
    ]
    slices: list[SliceChange] = []
    areas: list[AreaChange] = []
    for place in difference.places:
        counts = {"label_id": place.label_id, "added": place.added, "removed": place.removed}
        if place.bounds is not None:
            areas.append(AreaChange(**counts, position=place.position, bounds=place.bounds))
        elif place.axis is not None and place.index is not None:
            slices.append(
                SliceChange(**counts, position=place.position, axis=place.axis, index=place.index)
            )
    return changes, areas or slices


def model_mask(db: Session, proposal: Proposal) -> ModelMask:
    plane = proposal.slice
    return ModelMask(
        proposal_id=proposal.id,
        models=[
            ModelName(id=identifier, name=db.get(ModelRecord, identifier).name)
            for identifier in proposal.model_ids
        ],
        label_ids=proposal.label_ids,
        scope="slice" if plane else "region" if proposal.image_region else "full",
        slice=SlicePlane(axis=plane.axis, index=plane.index) if plane else None,
        region=proposal.image_region,
        base_revision=proposal.base_revision,
        created_at=proposal.created_at,
        mask=f"/api/proposals/{proposal.id}/model-mask.bin",
    )


def footprint(proposal: Proposal, shape: tuple[int, ...]) -> NDArray[np.bool_] | None:
    """Where on the source image a region proposal lies; nothing for any other proposal."""
    if proposal.image_region is None:
        return None
    inside = np.zeros(shape, dtype=bool)
    inside[region_slice(proposal.image_region)] = region_pixels(proposal.image_region)
    return inside


def earlier(db: Session, annotation: Annotation, against: str | None) -> Annotation | None:
    """The revision to compare with: the one named, or the one submitted before this one."""
    revisions = [
        a for a in db.list(Annotation, annotation.project_id) if a.asset_id == annotation.asset_id
    ]
    if against is None:
        older = [a for a in revisions if a.revision < annotation.revision]
        return max(older, key=lambda a: a.revision, default=None)
    # An unknown revision and one of another sample are refused alike, so an
    # identifier from another project tells nothing.
    found = next((a for a in revisions if a.id == against and a.id != annotation.id), None)
    if found is None:
        raise DomainError("Choose another revision of the same sample.")
    return found


def compared(db: Session, annotation: Annotation, identifier: str, user: User) -> Proposal:
    try:
        proposal = db.get(Proposal, identifier)
    except NotFound:
        proposal = None
    if proposal is None or proposal.asset_id != annotation.asset_id:
        raise DomainError("Choose a model mask of the same sample.")
    check_preview(proposal, user)
    return proposal


@router.get("/annotations/{annotation_id}/changes")
def annotation_changes(
    annotation_id: str,
    user: Principal,
    service: Service,
    against: Annotated[str | None, Query(max_length=64)] = None,
    against_proposal: Annotated[str | None, Query(max_length=64)] = None,
) -> AnnotationChanges:
    """What a submitted revision changed from an earlier one, or how it differs from a model."""
    if against and against_proposal:
        raise DomainError("Compare with one earlier revision or one model mask at a time.")
    with service.store.reading() as db:
        annotation = db.get(Annotation, annotation_id)
        asset = db.get(Asset, annotation.asset_id)
        labels = structures(db.get(Project, annotation.project_id))
        proposal = compared(db, annotation, against_proposal, user) if against_proposal else None
        other = None if proposal else earlier(db, annotation, against)
        reference: EarlierRevision | ComparedModel | None = None
        if proposal:
            reference = ComparedModel(**model_mask(db, proposal).model_dump())
            # Outside its own labels a proposal repeats the annotation it was made on.
            labels = [label for label in labels if label.id in proposal.label_ids]
        elif other:
            reference = EarlierRevision(
                annotation_id=other.id,
                revision=other.revision,
                mask=f"/api/annotations/{other.id}/mask.bin",
            )
    volume = asset.kind == "volume3d"
    changes: list[LabelChange] = []
    places: list[SliceChange] | list[AreaChange] = []
    omitted = 0
    source = proposal or other
    if source:
        ids = [label.id for label in labels]
        with checking():
            now = service.artifacts.array(annotation.mask_key)
            before = service.artifacts.array(source.mask_key)
            if not volume:
                within = footprint(proposal, now.shape) if proposal else None
                difference = image_changes(now, before, ids, within)
            elif proposal and proposal.slice:
                plane = proposal.slice
                difference = volume_changes(now, before, ids, plane.axis, plane.index)
            else:
                difference = volume_changes(now, before, ids)
        changes, places = summary(difference, labels)
        omitted = difference.omitted
    return AnnotationChanges(
        annotation_id=annotation.id,
        revision=annotation.revision,
        against=reference,
        unit="voxels" if volume else "pixels",
        labels=changes,
        places=places,
        omitted=omitted,
    )


def region_map(artifacts: Artifacts, reference: UnitAnnotation, slide: bool) -> Mask:
    """Class IDs of a region's bounding rectangle in one of its revisions."""
    mask = artifacts.array(reference.mask_key)
    if slide or not isinstance(reference.scope, RegionScope):
        return mask
    # The stored label map of an ordinary image has the size of the image.
    return mask[region_slice(reference.scope.region)]


def unit_revisions(service: Services, unit: ReviewUnit) -> list[UnitAnnotation]:
    return [a for a in service.store.list(UnitAnnotation, unit.project_id) if a.unit_id == unit.id]


@router.get("/review-units/{unit_id}/changes")
def region_changes(unit_id: str, service: Service, base_revision: Revision) -> RegionChanges:
    """What the revision of a region under review changed from the one before it."""
    unit = service.store.get(ReviewUnit, unit_id)
    current = current_reference(service.store, unit, base_revision)
    if not isinstance(current.scope, RegionScope):
        raise DomainError("Only image regions have a label map to compare.")
    labels = structures(service.store.get(Project, unit.project_id))
    older = [a for a in unit_revisions(service, unit) if a.revision < current.revision]
    previous = max(older, key=lambda a: a.revision, default=None)
    changes: list[LabelChange] = []
    places: list[SliceChange] | list[AreaChange] = []
    omitted = 0
    if previous:
        region = current.scope.region
        slide = service.store.get(Asset, unit.asset_id).slide is not None
        with checking():
            difference = image_changes(
                region_map(service.artifacts, current, slide),
                region_map(service.artifacts, previous, slide),
                [label.id for label in labels],
                region_pixels(region),
                (region.y, region.x),
            )
        changes, places = summary(difference, labels)
        omitted = difference.omitted
    return RegionChanges(
        unit_id=unit.id,
        revision=current.revision,
        against=EarlierRegion(
            unit_id=unit.id,
            revision=previous.revision,
            mask=f"/api/review-units/{unit.id}/revisions/{previous.revision}/region-mask",
        )
        if previous
        else None,
        unit="pixels",
        labels=changes,
        places=places,
        omitted=omitted,
    )


@router.get("/review-units/{unit_id}/revisions/{revision}/region-mask")
def revision_region_mask(
    unit_id: str, revision: Annotated[int, Path(ge=1, le=2**31)], service: Service
) -> Response:
    """Class IDs of a region's own pixels in one of its revisions, to look at beside another."""
    unit = service.store.get(ReviewUnit, unit_id)
    reference = next((a for a in unit_revisions(service, unit) if a.revision == revision), None)
    if reference is None:
        raise NotFound("Review item revision", str(revision))
    if not isinstance(reference.scope, RegionScope):
        raise DomainError("Only image regions have a label map.")
    slide = service.store.get(Asset, unit.asset_id).slide is not None
    mask = region_map(service.artifacts, reference, slide)
    return Response(
        np.where(region_pixels(reference.scope.region), mask, 0).astype(np.uint8).tobytes(),
        media_type="application/octet-stream",
    )


@router.get("/assets/{asset_id}/coverage")
def coverage(asset_id: str, service: Service) -> Coverage:
    """Each project structure in the submitted revision: what was inspected and where it lies."""
    with service.store.reading() as db:
        asset = db.get(Asset, asset_id)
        project = db.get(Project, asset.project_id)
        annotation = db.get(Annotation, asset.annotation_id) if asset.annotation_id else None
        # The coverage form is closed while two readers work on the sample, and a
        # sample submitted as regions is reviewed one region at a time.
        recordable = open_pair(db, asset) is None and not (annotation and annotation.regions)
    labels = structures(project)
    sites: dict[int, tuple[int, list[int] | None]] = {label.id: (0, None) for label in labels}
    if annotation:
        with checking():
            sites = structure_sites(
                service.artifacts.array(annotation.mask_key), [label.id for label in labels]
            )

    def state(label: int) -> Literal["present", "absent", "uncertain", "uninspected"]:
        if annotation is None:
            return "uninspected"
        if label in annotation.uncertain_labels:
            return "uncertain"
        if label not in annotation.covered_labels:
            return "uninspected"
        return "present" if sites[label][0] else "absent"

    return Coverage(
        asset_id=asset.id,
        revision=asset.revision,
        annotation_id=asset.annotation_id,
        recordable=recordable,
        structures=[
            StructureCoverage(
                label_id=label.id,
                name=label.name,
                color=label.color,
                state=state(label.id),
                count=sites[label.id][0],
                position=sites[label.id][1],
            )
            for label in labels
        ],
    )


def comparison_models(service: Services, project: Project, asset: Asset) -> list[ComparisonModel]:
    """Models that segment this sample on their own, without points, a box or a slice plane."""
    models = service.models
    found = []
    for model in models.available(project.id, asset.id):
        labels = sorted(models.supported_labels(project, model))
        if (
            labels
            and not models.requires_spatial(model)
            and not (models.requires_2d(model) and asset.kind == "volume3d")
            and models.configured(model)
        ):
            found.append(ComparisonModel(id=model.id, name=model.name, label_ids=labels))
    return found


def applied_proposal(db: Session, asset: Asset) -> str | None:
    """The model proposal the current revision goes back to, through the edits made since."""
    revisions = {
        a.revision: a for a in db.list(Annotation, asset.project_id) if a.asset_id == asset.id
    }
    by_id = {a.id: a for a in revisions.values()}
    annotation = by_id.get(asset.annotation_id or "")
    while annotation and not annotation.proposal_id:
        # A restored revision continues the one it copies, not the ones in between.
        annotation = (
            by_id.get(annotation.restored_from)
            if annotation.restored_from
            else revisions.get(max((n for n in revisions if n < annotation.revision), default=0))
        )
    return annotation.proposal_id if annotation else None


@router.get("/assets/{asset_id}/model-masks")
def model_masks(asset_id: str, user: Principal, service: Service) -> ModelMasks:
    """The model masks the server holds for a sample. Reading them never runs a model."""
    with service.store.reading() as db:
        asset = db.get(Asset, asset_id)
        project = db.get(Project, asset.project_id)
        started = applied_proposal(db, asset)
        origin = model_mask(db, db.get(Proposal, started)) if started else None
        predictions = [
            model_mask(db, proposal)
            for proposal in reversed(db.list(Proposal, project.id))
            if proposal.asset_id == asset.id and proposal.status == "comparison"
        ]
    return ModelMasks(
        asset_id=asset.id,
        revision=asset.revision,
        annotation_id=asset.annotation_id,
        origin=origin,
        predictions=predictions,
        models=comparison_models(service, project, asset),
    )


@router.post("/assets/{asset_id}/model-masks", status_code=202)
def compare(
    asset_id: str,
    body: ComparisonRequest,
    user: Principal,
    service: Service,
    key: Idempotency = None,
) -> Job:
    """Ask one model for its mask of this sample. The result is kept for comparison only."""
    return service.annotations.compare(asset_id, body.model_id, body.base_revision, user.id, key)


@router.get("/proposals/{proposal_id}/model-mask.bin")
def proposal_model_mask(proposal_id: str, service: Service) -> Response:
    """A proposal's label map with only what its model wrote, to show beside an annotation."""
    proposal = service.store.get(Proposal, proposal_id)
    slide = service.store.get(Asset, proposal.asset_id).slide is not None
    with checking():
        mask = service.artifacts.array(proposal.mask_key)
        plane = proposal.slice
        region = proposal.image_region
        # A region of a whole slide is stored at the size of the region.
        part = model_part(
            mask,
            proposal.label_ids,
            (plane.axis, plane.index) if plane else None,
            (region_slice(region), region_pixels(region)) if region and not slide else None,
        )
    return Response(
        part.tobytes(),
        media_type="application/octet-stream",
    )
