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

"""Proposal generation and revision-checked human review."""

from collections.abc import Callable

import numpy as np
from pydantic import JsonValue

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.geometry import (
    orient_plane,
    region_pixels,
    region_slice,
    restore_plane,
)
from monailabel.core.inspection import Inspection
from monailabel.core.models import (
    AnnotateRequest,
    Annotation,
    Asset,
    DecisionRequest,
    Job,
    Project,
    Proposal,
    RestoreRequest,
    ReviewDecision,
    ReviewRequest,
)
from monailabel.core.ports import Mask
from monailabel.core.tiling import image_tiles
from monailabel.server import cell_types as cell_type_rules
from monailabel.server import spatial_annotation
from monailabel.server.data import validate_mask
from monailabel.server.image_annotation import annotate_tiles
from monailabel.server.inspection import check_submission, save_effort
from monailabel.server.jobs import JobContext, Jobs, Outcome
from monailabel.server.model_splits import refresh_percentage_sets
from monailabel.server.models import Models
from monailabel.server.review_units import ReviewUnits
from monailabel.server.review_units.decisions import (
    check_reviewer,
    check_seen,
    decide_source_units,
)
from monailabel.server.slides import regions as slide_regions
from monailabel.server.slides import require_bounded
from monailabel.server.storage import Artifacts, Session, Store

COMPARISONS = 3


def trim_comparisons(session: Session, asset: Asset) -> None:
    """Keep a sample's newest comparison prediction of each model, COMPARISONS at most.

    Only the records of the others go. Their label maps are reclaimed with other unused
    files at startup, the one time no request can be writing or reading one.
    """
    started = {
        a.proposal_id for a in session.list(Annotation, asset.project_id) if a.asset_id == asset.id
    }
    kept: list[list[str]] = []
    for proposal in reversed(session.list(Proposal, asset.project_id)):
        # A proposal that was offered, applied or rejected is never one of these.
        if (
            proposal.asset_id != asset.id
            or proposal.status != "comparison"
            or proposal.id in started
        ):
            continue
        if len(kept) < COMPARISONS and proposal.model_ids not in kept:
            kept.append(proposal.model_ids)
        else:
            session.connection.execute(
                "DELETE FROM records WHERE kind='Proposal' AND id=?", (proposal.id,)
            )


class Annotations:
    def __init__(self, store: Store, artifacts: Artifacts, models: Models, jobs: Jobs):
        self.store, self.artifacts, self.models, self.jobs = (
            store,
            artifacts,
            models,
            jobs,
        )

    def annotate(self, asset_id: str, request: AnnotateRequest, key: str | None = None) -> Job:
        work = self.prepare(asset_id, request)
        asset = self.store.get(Asset, asset_id)
        payload = request.model_dump(mode="json") | {"asset_id": asset_id}
        return self.jobs.submit("annotate", asset.project_id, payload, work, key)

    def compare(
        self, asset_id: str, model_id: str, base_revision: int, user_id: str, key: str | None = None
    ) -> Job:
        """Run one model on a whole sample, to look at beside its annotation."""
        asset = self.store.get(Asset, asset_id)
        if asset.revision != base_revision:
            raise Conflict("The annotation changed. Reload before comparing.")
        project = self.store.get(Project, asset.project_id)
        model = self.models.get(project.id, model_id)
        if self.models.requires_spatial(model):
            raise DomainError(
                f"{model.name} needs points or a box. Choose a model that runs without prompts."
            )
        if self.models.requires_2d(model) and asset.kind == "volume3d":
            raise DomainError(
                f"{model.name} reads one slice at a time. Choose a model that reads the volume."
            )
        labels = sorted(self.models.supported_labels(project, model))
        if not labels:
            raise DomainError(f"{model.name} segments none of this project's labels.")
        predict = self.prepare(
            asset_id, AnnotateRequest(model_id=model.id, label_ids=labels), comparison=True
        )

        def work(context: JobContext) -> Outcome:
            outcome = predict(context)
            outcome.settle = lambda session: trim_comparisons(session, asset)
            return outcome

        payload: dict[str, JsonValue] = {
            "asset_id": asset_id,
            "model_id": model.id,
            "base_revision": base_revision,
            # Whoever asked may cancel the run, whatever their role.
            "user_id": user_id,
        }
        return self.jobs.submit("model_comparison", project.id, payload, work, key)

    def prepare(
        self, asset_id: str, request: AnnotateRequest, *, comparison: bool = False
    ) -> Callable[[JobContext], Outcome]:
        """Validate once and capture the source revision for single or batch execution."""
        asset = self.store.get(Asset, asset_id)
        project = self.store.get(Project, asset.project_id)
        scope = request.slice
        crop = request.image_region
        if crop is None:
            # A slide is annotated one selected region at a time, never as a whole.
            require_bounded(asset)
        if request.image_tiling and asset.kind != "image2d":
            raise DomainError("Image tiling requires a 2D image.")
        if crop and (
            asset.kind != "image2d"
            or crop.x + crop.width > asset.spatial_shape[1]
            or crop.y + crop.height > asset.spatial_shape[0]
        ):
            raise DomainError("Select a region inside the source 2D image.")
        if asset.slide and crop:
            slide_regions.check(self.store, asset, crop)
        if scope and (asset.kind != "volume3d" or scope.index >= asset.spatial_shape[scope.axis]):
            raise DomainError("Select a valid source-volume slice.")
        if (
            scope
            and scope.window
            and (not np.isfinite(scope.window).all() or scope.window[1] <= scope.window[0])
        ):
            raise DomainError("Slice window must contain finite increasing intensity bounds.")
        label_ids = request.label_ids or [x.id for x in project.labels if x.id]
        if not label_ids:
            raise DomainError("Choose at least one label to annotate.")
        if len(set(label_ids)) != len(label_ids) or not set(label_ids) <= {
            x.id for x in project.labels if x.id
        }:
            raise DomainError("Select unique foreground label IDs from this project.")
        assignments: dict[str, list[int]] = {}
        tiles = (
            image_tiles(
                asset.spatial_shape[0],
                asset.spatial_shape[1],
                request.image_tiling,
            )
            if request.image_tiling
            else []
        )
        for label in label_ids:
            identifier = (
                request.model_id or project.defaults.get(label) or project.annotation_model_id
            )
            if not identifier:
                raise DomainError(f"Select a model; label {label} has no default.")
            model = self.models.get(project.id, identifier)
            if label not in model.label_ids and not self.models.promptable(model):
                raise DomainError(f"Selected model does not support label {label}.")
            if model.provider == "vista3d" and (model.read_only or model.inherit_targets):
                self.models.validate_targets(
                    model, [next(x.name for x in project.labels if x.id == label)]
                )
            if self.models.requires_3d(model) and asset.kind != "volume3d":
                raise DomainError("This model requires a scalar NIfTI volume.")
            if self.models.requires_2d(model):
                if asset.kind == "volume3d" and scope is None:
                    raise DomainError(
                        "This model requires a slice plane. Use Slicer to annotate this slice "
                        "or all slices with an explicit intensity window."
                    )
                if scope and scope.window is None:
                    raise DomainError(
                        "This 2D provider requires an explicit slice intensity window."
                    )
            assignments.setdefault(identifier, []).append(label)

        spatial = None
        spatial_models = [
            self.models.get(project.id, identifier)
            for identifier in assignments
            if self.models.requires_spatial(self.models.get(project.id, identifier))
        ]
        if spatial_models:
            if len(assignments) != 1:
                raise DomainError("Use one spatial annotation model and target per request.")
            spatial = spatial_annotation.validate(asset, request, spatial_models[0], label_ids)
            # Validate optional runtime before creating a job.
            self.models.spatial_provider(spatial_models[0])

        def work(context: JobContext) -> Outcome:
            # Where the selected region lies in `image` and `mask`.
            window, hints, local, base = crop, spatial, request, asset.revision
            if asset.slide and crop:
                # Only the region is read, from the stored file at full resolution, and
                # its label map has the size of the region.
                image, mask, base = slide_regions.begin(self.store, self.artifacts, asset, crop)
                window = slide_regions.at_origin(crop)
                local = request.model_copy(update={"image_region": window})
                hints = slide_regions.in_region(spatial, crop) if spatial else None
            else:
                image = self.artifacts.array(asset.image_key)
                mask = np.zeros(asset.spatial_shape, dtype=np.uint8)
                # A comparison holds the model's output alone, never the saved annotation.
                if asset.annotation_id and not comparison:
                    previous = self.store.get(Annotation, asset.annotation_id)
                    mask = self.artifacts.array(previous.mask_key).copy()
            indices = (
                range(asset.spatial_shape[scope.axis])
                if request.all_slices and scope
                else [scope.index if scope else 0]
            )
            steps = len(indices) * len(assignments)
            completed = 0
            volume_predictions: dict[str, Mask] = {}
            if spatial and hints:
                model = spatial_models[0]
                mask = spatial_annotation.predict(
                    self.models.spatial_provider(model),
                    image,
                    mask,
                    model,
                    local,
                    hints,
                    label_ids[0],
                    lambda fraction: context.progress(fraction, model.name),
                )
            if tiles:
                annotate_tiles(
                    image,
                    mask,
                    project,
                    assignments,
                    label_ids,
                    request,
                    tiles,
                    self.models,
                    context,
                )
            for plane, source_index in enumerate([] if tiles or spatial else indices):
                region: list[slice | int] = [slice(None)] * len(asset.spatial_shape)
                if scope:
                    region[scope.axis] = source_index
                if window:
                    region = [
                        slice(window.y, window.y + window.height),
                        slice(window.x, window.x + window.width),
                    ]
                region_key = tuple(region)
                target = mask[region_key]
                footprint = region_pixels(crop) if crop else np.ones((1,) * target.ndim, dtype=bool)
                target[np.isin(target, label_ids) & footprint] = 0
                input_image = image[region_key]
                if crop and crop.runs is not None:
                    input_image = np.where(footprint[..., None], input_image, 0)
                if scope:
                    input_image = orient_plane(input_image, scope.orientation)
                for identifier, selected_labels in assignments.items():
                    model = self.models.for_labels(
                        self.models.get(project.id, identifier), selected_labels
                    )
                    detail = (
                        f"Slice {plane + 1} of {len(indices)} · {model.name}"
                        if scope
                        else model.name
                    )
                    context.progress(completed / steps, detail)
                    model_image = input_image
                    if scope and scope.window and self.models.requires_2d(model):
                        low, high = scope.window
                        model_image = np.clip((input_image - low) / (high - low), 0, 1)
                    prompt = request.prompt
                    if crop:
                        prompt += (
                            "\nThe input is the selected image crop. Return pixel coordinates "
                            "relative to this crop, not the original image. Segment the targets, "
                            "not the selection outline. Pixels outside an irregular selection "
                            "are blank."
                        )
                    if request.all_slices:
                        prompt += (
                            f"\nThis is source slice {source_index}. Segment only the supplied "
                            "image; return no polygons if the requested structure is absent."
                        )
                    try:
                        if self.models.requires_3d(model) and scope:
                            if identifier not in volume_predictions:
                                volume_predictions[identifier] = self.models.predict(
                                    project, model, image, prompt, asset.affine
                                )
                            result = volume_predictions[identifier][region_key]
                        else:
                            result = self.models.predict(
                                project, model, model_image, prompt, asset.affine
                            )
                    except DomainError as exc:
                        raise DomainError(
                            f"{detail}: {exc}", code=exc.code, status=exc.status
                        ) from exc
                    if scope and not self.models.requires_3d(model):
                        result = restore_plane(result, scope.orientation)
                    selected = np.isin(result, selected_labels) & footprint
                    if np.any(selected & (target != 0) & (target != result)):
                        raise Conflict(
                            "Models or preserved annotations overlap. Review scopes separately."
                        )
                    target[selected] = result[selected]
                    completed += 1
                    context.progress(completed / steps, detail)
            proposal = Proposal(
                project_id=project.id,
                asset_id=asset.id,
                base_revision=base,
                model_ids=list(assignments),
                label_ids=label_ids,
                mask_key=self.artifacts.put_array(mask),
                prompt=request.prompt,
                slice=None if request.all_slices else scope,
                all_slices=request.all_slices,
                volume_plane=scope if request.all_slices else None,
                image_region=crop,
                image_tiling=request.image_tiling,
                spatial_prompt=spatial,
                status="comparison" if comparison else "pending",
            )
            return Outcome({"proposal_id": proposal.id}, [proposal])

        return work

    def review(
        self,
        asset_id: str,
        request: ReviewRequest,
        imported_mask: Mask | None = None,
        decision: DecisionRequest | None = None,
        inspection: Inspection | None = None,
    ) -> Annotation:
        with self.store.transaction() as session:
            asset = session.get(Asset, asset_id)
            project = session.get(Project, asset.project_id)
            if asset.revision != request.base_revision:
                raise Conflict("The annotation changed. Reload before applying this review.")
            ids = {x.id for x in project.labels}
            if (
                len(set(request.covered_labels)) != len(request.covered_labels)
                or not set(request.covered_labels) <= ids
            ):
                raise DomainError("Review coverage must use unique project label IDs.")
            proposal = None
            if request.proposal_id:
                proposal = session.get(Proposal, request.proposal_id)
                if proposal.editor_owner_id and proposal.editor_owner_id != request.reviewer:
                    raise DomainError("This refinement preview is private.", status=403)
                if proposal.asset_id != asset.id or proposal.status != "pending":
                    raise Conflict("Proposal is not pending for this asset.")
                if proposal.base_revision != asset.revision:
                    raise Conflict("Proposal was generated from an older annotation revision.")
            if imported_mask is not None:
                mask = validate_mask(imported_mask, asset, project)
            elif request.mask is not None:
                mask = validate_mask(request.mask, asset, project)
            elif proposal:
                mask = validate_mask(self.artifacts.array(proposal.mask_key), asset, project)
            else:
                raise DomainError("Provide a corrected mask or a pending proposal.")
            covered = None
            if request.regions:
                if asset.kind != "image2d":
                    raise DomainError("Region submission requires a 2D source image.")
                covered = np.zeros(asset.spatial_shape, dtype=bool)
                for region in request.regions:
                    if (
                        region.y + region.height > asset.spatial_shape[0]
                        or region.x + region.width > asset.spatial_shape[1]
                    ):
                        raise DomainError("The submitted region lies outside the source image.")
                    covered[region_slice(region)] |= region_pixels(region)
                saved = (
                    self.artifacts.array(session.get(Annotation, asset.annotation_id).mask_key)
                    if asset.annotation_id
                    else np.zeros(asset.spatial_shape, dtype=np.uint8)
                )
                mask = np.where(covered, mask, saved).astype(np.uint8)
            cell_types = cell_type_rules.resolve(
                request.cell_types,
                session.get(Annotation, asset.annotation_id).cell_types
                if asset.annotation_id
                else None,
                mask,
                covered,
                {label.id: label.name for label in project.labels},
            )
            pair = check_submission(session, asset, inspection, ids, mask)
            coverage = request.covered_labels
            all_labels = set(coverage) == ids
            previous = None
            if decision is not None:
                if decision.verdict != "accepted" or not asset.annotation_id:
                    raise DomainError(
                        "Complete review requires a submitted annotation and a Good decision."
                    )
                if not inspection and not all_labels:
                    raise DomainError(
                        "Good review must cover the complete image and all project labels."
                    )
                if not inspection:
                    # An inspected acceptance has already named the decision it replaces.
                    check_seen(session, project.id, asset.annotation_id, decision, request.reviewer)
                previous = session.get(Annotation, asset.annotation_id).for_project(project)
                # The revision under review is the one being corrected, not the correction.
                check_reviewer(session, project.id, previous, request.reviewer)
                if previous.regions is not None or request.regions is not None:
                    raise DomainError(
                        "Review each submitted region separately in the review queue."
                    )
            unchanged = (
                previous is not None
                and not proposal
                and set(previous.covered_labels) == set(coverage)
                and set(previous.uncertain_labels)
                == set(inspection.uncertain if inspection else [])
                and np.array_equal(mask, self.artifacts.array(previous.mask_key))
                # A changed cell type is a correction even where no pixel changed.
                and cell_type_rules.same(cell_types, previous.cell_types, mask)
            )
            if unchanged and previous is not None:
                annotation = previous
            else:
                annotation = Annotation(
                    project_id=project.id,
                    asset_id=asset.id,
                    revision=asset.revision + 1,
                    mask_key=self.artifacts.put_array(mask),
                    covered_labels=coverage,
                    uncertain_labels=inspection.uncertain if inspection else [],
                    consensus_id=pair.id if pair else None,
                    reviewer=request.reviewer,
                    proposal_id=request.proposal_id,
                    regions=request.regions,
                    cell_types=cell_types,
                )
                session.insert(annotation)
                if pair:
                    session.update(pair.model_copy(update={"annotation_id": annotation.id}))
                # A mask that a person drew from nothing and submitted plainly has no model
                # and no coverage answer. The time and the edits it took are kept all the same.
                measured = request.active_seconds or request.edits
                if not request.regions and (inspection or proposal or previous or measured):
                    save_effort(
                        session,
                        self.artifacts,
                        annotation,
                        # Without a coverage answer the viewer states its time with the mask.
                        inspection
                        or Inspection(
                            base_revision=asset.revision,
                            active_seconds=request.active_seconds,
                            edits=request.edits,
                        ),
                        proposal,
                        mask,
                        previous,
                    )
                if request.regions:
                    ReviewUnits(self.store, self.artifacts).submit_regions(
                        session, asset, annotation, request.regions
                    )
                else:
                    ReviewUnits(self.store, self.artifacts).reconcile_regions(
                        session, asset, annotation
                    )
                session.update(
                    asset.model_copy(
                        update={
                            "revision": annotation.revision,
                            "annotation_id": annotation.id,
                        }
                    )
                )
                if proposal:
                    session.update(proposal.model_copy(update={"status": "accepted"}))
            if decision is not None:
                session.insert(
                    ReviewDecision(
                        project_id=project.id,
                        asset_id=asset.id,
                        annotation_id=annotation.id,
                        revision=annotation.revision,
                        reviewer_id=request.reviewer,
                        verdict=decision.verdict,
                        comment=decision.comment,
                    )
                )
                decide_source_units(session, project.id, asset.id, decision, request.reviewer)
                refresh_percentage_sets(session, project.id)
            return annotation

    def restore(self, asset_id: str, request: RestoreRequest) -> Annotation:
        with self.store.transaction() as session:
            asset = session.get(Asset, asset_id)
            old = session.get(Annotation, request.annotation_id)
            if old.asset_id != asset_id or request.base_revision != asset.revision:
                raise Conflict("Restore requires a revision from this asset and the current base.")
            old = old.for_project(session.get(Project, asset.project_id))
            restored = Annotation(
                project_id=asset.project_id,
                asset_id=asset.id,
                revision=asset.revision + 1,
                mask_key=old.mask_key,
                covered_labels=old.covered_labels,
                uncertain_labels=old.uncertain_labels,
                reviewer=request.reviewer,
                restored_from=old.id,
                regions=old.regions,
                # They describe the mask that is restored with them.
                cell_types=old.cell_types,
            )
            session.insert(restored)
            ReviewUnits(self.store, self.artifacts).reconcile_regions(session, asset, restored)
            session.update(
                asset.model_copy(
                    update={
                        "revision": restored.revision,
                        "annotation_id": restored.id,
                    }
                )
            )
            return restored

    def reject(self, proposal_id: str) -> Proposal:
        with self.store.transaction() as session:
            proposal = session.get(Proposal, proposal_id)
            if proposal.status != "pending":
                raise Conflict("Only pending proposals can be rejected.")
            proposal = proposal.model_copy(update={"status": "rejected"})
            session.update(proposal)
            return proposal
