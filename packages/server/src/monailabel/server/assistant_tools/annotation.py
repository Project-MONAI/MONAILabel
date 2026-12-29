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

"""Annotation tools accept structured intent; geometry comes only from the viewer."""

import re
from typing import Annotated, Literal

from pydantic import Field, model_validator

from monailabel.core.errors import DomainError
from monailabel.core.models import (
    AnnotateRequest,
    AssistantReply,
    BatchAnnotateRequest,
    BoxRequest,
    ClearSegmentsAction,
    Contract,
    ImageTiling,
    LabelColorsUpdate,
    RoiRequest,
)
from monailabel.core.text import counted
from monailabel.core.tiling import image_tiles
from monailabel.providers.spatial import capabilities
from monailabel.server.labels import resolve_labels, update_colors
from monailabel.server.selection import remote_model

from .base import (
    ToolContext,
    ToolRegistry,
    asks_preview,
    asks_submission,
    mentions_model,
    require_clear,
)
from .spatial import asks_one_box, prompt_for
from .workspace import generate_masks

# The words with which a person asks for more than the slice in view.
WHOLE_VOLUME = re.compile(
    r"\b(?:volumes?|whole|entire|full|3-?d|every slice|each slice|throughout|"
    r"all (?:the |of the |\d+ )?slices)\b",
    re.IGNORECASE,
)
NAMED_SLICE = re.compile(r"\bslice\b", re.IGNORECASE)


class AnnotationArgs(Contract):
    targets: list[str] = Field(
        default_factory=list,
        max_length=31,
        description=(
            "Anatomical/segmentation names; empty uses current labels. "
            "Correct obvious typos, e.g. nuclie to nuclei."
        ),
    )
    model_id: str | None = Field(
        default=None,
        description="Exact model ID. Prefer model_name for an explicitly named model.",
    )
    model_name: str | None = Field(
        default=None,
        description="Exact name from available models when the user names a model, e.g. 'SAM 2.1'. "
        "This overrides the viewer selection/default. Omit both name and ID to use selection.",
    )
    scope: Literal["auto", "current_slice", "selected_region", "full"] = "auto"
    tile_size: int | None = Field(
        default=None,
        ge=64,
        le=2048,
        description="Only for the full 2D image; never tile a selected region.",
    )


class BatchAnnotationArgs(Contract):
    limit: int = Field(
        default=5, ge=1, le=100, description="Number of unannotated images, in dataset order."
    )
    targets: list[str] = Field(
        default_factory=list,
        max_length=31,
        description="Label names the user said. They need not be labels of the project yet.",
    )
    model_id: str | None = None
    model_name: str | None = Field(
        default=None,
        description="Exact available name of the model the user named. Omit when none was named.",
    )
    submit_for_review: bool = Field(
        default=False,
        description="True when asked to submit results for review; leaves reviews pending.",
    )


class RegionArgs(Contract):
    target: str = Field(min_length=1, max_length=80)
    model_id: str | None = None
    kind: Literal["box", "roi"] = "box"
    first_slice: int | None = Field(
        default=None, ge=1, description="ROI start, numbered from 1, inclusive."
    )
    last_slice: int | None = Field(
        default=None, ge=1, description="ROI end, numbered from 1, inclusive."
    )

    @model_validator(mode="after")
    def range_valid(self) -> "RegionArgs":
        if self.kind == "roi" and (
            self.first_slice is None
            or self.last_slice is None
            or self.first_slice > self.last_slice
        ):
            raise ValueError("Provide the inclusive first and last slice for a 3D ROI.")
        if self.kind == "box" and (self.first_slice is not None or self.last_slice is not None):
            raise ValueError("Slice ranges require an ROI.")
        return self


class RemoveRegionArgs(Contract):
    target: str = Field(min_length=1, max_length=80)
    all_matches: bool = False
    current_slice: bool = False


class ClearArgs(Contract):
    targets: list[str] = Field(
        default_factory=list,
        max_length=31,
        description="Exact foreground label names. For all annotations, omit targets and set "
        "all_targets=true; never use 'all' as a label.",
    )
    all_targets: bool = Field(
        default=False, description="True only for an explicit request to clear all segments."
    )
    scope: Literal["full", "current_slice", "selected_region"] = "full"


class ColorArgs(Contract):
    targets: list[str] = Field(min_length=1, max_length=31)
    color: Literal["anatomical"] | Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")] = Field(
        default="anatomical",
        description=(
            "Use 'anatomical' to restore the anatomical/default/standard color. "
            "Otherwise convert the requested named color to #RRGGBB."
        ),
    )


class ClassifyArgs(Contract):
    model_id: str | None = None
    categories: list[str] = Field(
        default_factory=lambda: ["Tumor", "Immune", "Stromal"], min_length=2, max_length=16
    )
    selected_only: bool = Field(
        default=False,
        description=(
            "False for 'classify the annotated nuclei'. True ONLY when the current request "
            "explicitly says selected nuclei/objects. An image ROI is not selected nuclei."
        ),
    )


def register(registry: ToolRegistry) -> None:
    ctx = registry.context
    registry.add(
        "annotate",
        (
            "Segment labels in the current sample with an annotation "
            "model. Full means all slices/whole image. Uses exact viewer "
            "crop for selected_region, no tiling. Current_slice needs a "
            "viewer slice."
        ),
        AnnotationArgs,
        lambda a: annotate(ctx, a),
        requires_asset=True,
        action="annotate",
    )
    if not ctx.context.viewer_actions and not ctx.context.video:
        registry.add(
            "annotate_batch",
            "Run segmentation on the first N unannotated images in dataset order, skipping "
            "evaluation-only data and existing annotations/proposals. Use for 'run segmentation "
            "for first 5 images and submit them for review', with submit_for_review=true. "
            "Runs full images/volumes without opening a viewer; needs no current sample. "
            "This job performs inference and optional submission together, never accepts reviews. "
            "targets are the label names the user said; a name that is new to the project "
            "becomes a label. Never ask which images: the count is enough. The job starts "
            "only with a model the user named in model_name. With none named, never choose "
            "one and never ask for one: call this tool without model_name, and it opens "
            "Generate masks for the user to choose the model.",
            BatchAnnotationArgs,
            lambda a: annotate_batch(ctx, a),
            action="annotate",
        )
    registry.add(
        "locate_region",
        (
            "Create an editable bounding box on the current slice, or a "
            "3D ROI across an inclusive slice range using the selected "
            "vision model on EVERY slice. These are outlines, not segmentation "
            "masks."
        ),
        RegionArgs,
        lambda a: locate(ctx, a),
        requires_asset=True,
        action="annotate",
    )
    registry.add(
        "remove_regions",
        (
            "Remove legacy localization ROIs from the current Slicer scene. "
            "For interactive input boxes or points, use edit_spatial_prompts instead. "
            "Does not clear segmentation masks."
        ),
        RemoveRegionArgs,
        lambda a: remove(ctx, a),
        requires_asset=True,
        action="annotate",
    )
    registry.add(
        "clear_segments",
        (
            "Clear segmentation mask pixels/voxels locally in a supported viewer, with undo. "
            "Never use this for boxes, points or input hints; those use edit_spatial_prompts. "
            "Choose named targets or explicitly all_targets. Full means the whole "
            "image/volume; current_slice requires a viewer slice; selected_region clears "
            "only inside the actual QuPath selection. Does not delete "
            "samples, label definitions, projects, or saved revisions."
        ),
        ClearArgs,
        lambda a: clear(ctx, a),
        requires_asset=True,
        action="edit",
    )
    registry.add(
        "set_label_color",
        (
            "Change the shared project display color of existing labels, "
            "without changing segmentation voxels. Use color='anatomical' to restore the "
            "Slicer Generic Anatomy palette. Does not invoke an annotation model."
        ),
        ColorArgs,
        lambda a: set_color(ctx, a),
        action="edit",
    )
    registry.add(
        "classify_objects",
        (
            "Classify annotated nuclei/objects in QuPath into cell types "
            "or user categories, using a vision model. Requests viewer "
            "object capture if needed."
        ),
        ClassifyArgs,
        lambda a: classify(ctx, a),
        requires_asset=True,
        action="annotate",
    )


def annotate(ctx: ToolContext, args: AnnotationArgs) -> AssistantReply:
    asset, project, context, service = ctx.asset, ctx.project, ctx.context, ctx.service
    targets = args.targets or [
        label.name
        for label in project.labels
        if label.id and (not context.label_ids or label.id in context.label_ids)
    ]
    model_id = ctx.model_id(args.model_id, args.model_name, targets=targets)
    if model_id:
        # Before a named target can become a label of the project.
        ctx.require_chosen(service.models.get(project.id, model_id))
    scope = args.scope
    if scope == "auto":
        scope = (
            "selected_region"
            if context.image_region
            else "current_slice"
            if context.slice
            else "full"
        )
    region = context.image_region if scope == "selected_region" else None
    if scope == "selected_region" and region is None:
        raise DomainError(
            "Select one area in QuPath before annotating a region. The "
            "full image was not sent to a model."
        )
    if args.tile_size and (scope != "full" or asset.kind != "image2d"):
        raise DomainError(
            "Tile size applies to a full 2D image or pathology slide; selected "
            "regions are one crop."
        )
    if args.targets:
        names = list(dict.fromkeys(n.strip() for n in args.targets))
        project, labels = resolve_labels(service.store, project.id, names, model_id)
    else:
        labels = context.label_ids or [label.id for label in project.labels if label.id]
    if not labels:
        raise DomainError("Name a label to annotate, for example spleen or liver.")
    model_ids = {
        model_id or project.defaults.get(label) or project.annotation_model_id for label in labels
    }
    if None in model_ids:
        return AssistantReply(
            assistant="model",
            message=(
                "No annotation model is selected for these labels. Open Models, "
                "connect a model, and set its label defaults."
            ),
            data={"form": "model"},
        )
    models = [service.models.get(project.id, str(identifier)) for identifier in model_ids]
    ctx.require_chosen(*models)
    spatial = any(service.models.requires_spatial(m) for m in models)
    # A model that reads one slice at a time annotates a volume with one request per
    # slice. The planner's guess must not send them all: the slice in view is annotated
    # unless the person asked for the volume in their own words.
    slice_wise = not spatial and any(service.models.requires_2d(m) for m in models)
    if (
        scope == "full"
        and asset.kind == "volume3d"
        and context.slice is not None
        and slice_wise
        and not WHOLE_VOLUME.search(ctx.message)
    ):
        scope = "current_slice"
    is_slice = scope == "current_slice"
    slice_volume = (
        scope == "full"
        and asset.kind == "volume3d"
        and (spatial or any(service.models.requires_2d(m) for m in models))
    )
    if (is_slice or slice_volume) and context.slice is None:
        raise DomainError(
            "Select a slice/view and intensity window in Slicer before annotating slices."
        )
    tiling = None
    if scope == "full" and asset.kind == "image2d" and not spatial:
        tiling = ImageTiling(tile_size=args.tile_size) if args.tile_size else context.image_tiling
    spatial_prompt = context.spatial_prompt if spatial else None
    if spatial and context.spatial_objects and spatial_prompt is None:
        if len(labels) != 1 or (asset.kind == "volume3d" and context.slice is None):
            raise DomainError("Choose one target and a source slice for spatial annotation.")
        target = next(label.name for label in project.labels if label.id == labels[0])
        specification = capabilities(models[0])
        spatial_prompt = prompt_for(
            context.spatial_objects,
            context.slice,
            target,
            inputs=specification.inputs if specification else None,
            full_volume=scope == "full"
            and all((cap := capabilities(m)) and cap.prompt_scope == "volume" for m in models),
        )
    job = service.annotations.annotate(
        asset.id,
        AnnotateRequest(
            model_id=model_id,
            label_ids=labels,
            prompt=project.instructions + "\n" + ctx.message,
            slice=context.slice if is_slice or slice_volume else None,
            all_slices=slice_volume,
            image_region=region,
            image_tiling=tiling,
            spatial_prompt=spatial_prompt,
        ),
    )
    slices = asset.spatial_shape[context.slice.axis] if slice_volume and context.slice else 0
    # Said where one slice of several was annotated without the request naming a slice:
    # how to get them all, and what that costs with a model that reads single slices.
    others = (
        asset.spatial_shape[context.slice.axis]
        if is_slice
        and context.slice
        and asset.kind == "volume3d"
        and not spatial
        and not NAMED_SLICE.search(ctx.message)
        else 0
    )
    whole = (
        f" Ask for the whole volume to annotate all {others} slices"
        + (", one request per slice." if slice_wise else ".")
        if others > 1
        else ""
    )
    description = (
        f"the selected {region.width} × {region.height} pixel region as one crop, without tiling"
        if region
        else "the volume using your spatial prompts"
        if slice_volume and spatial
        else "the only slice"
        if slices == 1
        else f"all {slices} slices, one request per slice"
        if slice_volume and context.slice
        else "the selected slice"
        if is_slice
        else "the full image/volume"
    )
    if tiling:
        count = len(image_tiles(asset.spatial_shape[0], asset.spatial_shape[1], tiling))
        description += (
            f" in {counted(count, 'native-resolution tile')}, up to {tiling.tile_size} "
            f"× {tiling.tile_size} pixels"
        )
    return AssistantReply(
        assistant="annotation",
        job_id=job.id,
        message=(
            f"Annotating {description} using {', '.join(m.name for m in models)}. "
            f"You can cancel this job.{whole}"
        ),
        data={"project": project.model_dump(mode="json")},
    )


def annotate_batch(ctx: ToolContext, args: BatchAnnotationArgs) -> AssistantReply:
    project, service = ctx.project, ctx.service
    # Like a single submission, a batch is sent to review only on the user's own words.
    submit = args.submit_for_review and asks_submission(ctx.message)
    if submit:
        service.auth.require(ctx.user, project.id, "edit")
    # Chat starts a batch only with the model that the user's own words name. The
    # project's default, a model that only the planner proposes and a name that no model
    # here has are not that: the person chooses the model in Generate masks.
    asked, missing = None, None
    if args.model_id or args.model_name:
        try:
            proposed = ctx.model_id(args.model_id, args.model_name)
        except DomainError as error:
            if error.code != "invalid_model_selection":
                raise
            proposed, missing = None, args.model_name
        candidate = service.models.get(project.id, proposed) if proposed else None
        if candidate and mentions_model(ctx.message, candidate):
            asked = candidate
    if asked is None or remote_model(asked) or asks_preview(ctx.message):
        # A hosted model that the user named waits for the approval the plan requires.
        return generate_masks(
            ctx,
            args.targets,
            args.limit,
            model=asked,
            missing=missing,
            note="The masks appear in My Work, where you send them to review."
            if asks_submission(ctx.message)
            else "",
        )
    if args.targets:
        project, labels = resolve_labels(service.store, project.id, args.targets, asked.id)
    else:
        labels = ctx.context.label_ids or [label.id for label in project.labels if label.id]
    if not labels:
        raise DomainError("Name a label to annotate, for example spleen or liver.")
    job = service.batch_annotations.start(
        project.id,
        BatchAnnotateRequest(
            limit=args.limit,
            model_id=asked.id,
            label_ids=labels,
            submit_for_review=submit,
            prompt=project.instructions + "\n" + ctx.message,
        ),
        ctx.user.id,
    )
    selected = job.request["asset_ids"]
    assert isinstance(selected, list)
    destination = (
        "submit the results to Reviews as pending"
        if submit
        else "save proposals for viewer review; say “submit for review” to send results to Reviews"
        if args.submit_for_review
        else "save proposals for viewer review"
    )
    return AssistantReply(
        assistant="annotation",
        job_id=job.id,
        message=(
            "Segmenting the first eligible image in dataset order. "
            if len(selected) == 1
            else f"Segmenting the first {len(selected)} eligible images in dataset order. "
        )
        + f"I will {destination}. Evaluation-only cases and existing annotations are skipped. "
        "You can follow progress or cancel in Activity.",
        data={"project": project.model_dump(mode="json")},
    )


def locate(ctx: ToolContext, args: RegionArgs) -> AssistantReply:
    asset, context, model = ctx.asset, ctx.context, ctx.model(args.model_id)
    ctx.require_chosen(model)
    if asset.kind != "volume3d" or context.slice is None:
        raise DomainError("Open the volume in Slicer or OHIF to send its slice context.")
    request: BoxRequest
    if args.kind == "roi":
        if "roi" not in context.viewer_actions:
            raise DomainError("Open this sample in an updated Slicer assistant for 3D ROIs.")
        assert args.first_slice is not None and args.last_slice is not None
        if args.last_slice > asset.spatial_shape[context.slice.axis]:
            raise DomainError("ROI range exceeds the number of slices in the selected view.")
        request = RoiRequest(
            model_id=model.id,
            target=args.target,
            prompt=ctx.message,
            slice=context.slice.model_copy(update={"index": args.first_slice - 1}),
            end_index=args.last_slice - 1,
        )
        # A range of one slice is that slice: there is no "each" and nothing to combine.
        message = f"Locating {args.target} with {model.name} " + (
            f"on slice {args.first_slice} (numbered from 1). Its bounds form an editable 3D ROI."
            if args.first_slice == args.last_slice
            else f"on each of {args.last_slice - args.first_slice + 1} "
            f"slices ({args.first_slice}–{args.last_slice}, numbered from "
            f"1, inclusive). Their combined bounds form an editable 3D ROI."
        )
    else:
        request = BoxRequest(
            model_id=model.id, target=args.target, prompt=ctx.message, slice=context.slice
        )
        message = (
            f"Locating a box for {args.target} on the selected slice using "
            f"{model.name}. This creates an editable viewer outline, separate "
            f"from segmentation masks."
        )
    job = ctx.service.regions.locate(asset.id, request)
    return AssistantReply(assistant="annotation", job_id=job.id, message=message)


def remove(ctx: ToolContext, args: RemoveRegionArgs) -> AssistantReply:
    asset = ctx.asset
    if "remove_regions" not in ctx.context.viewer_actions:
        return AssistantReply(
            assistant="viewer",
            message=(
                "Run this in an updated Slicer assistant. The box lives in "
                "the viewer; update the bridge in place to keep your current "
                "scene and edits."
            ),
        )
    if args.current_slice and ctx.context.slice is None:
        raise DomainError("Select a source slice before removing a box from that slice.")
    return AssistantReply(
        assistant="viewer",
        message=f"Removing the {args.target} box in the current viewer.",
        data={
            "client_action": "remove_regions",
            "project_id": ctx.project_id,
            "asset_id": asset.id,
            "target": args.target,
            "all_matches": args.all_matches and not asks_one_box(ctx.message),
            "slice": ctx.context.slice.model_dump(mode="json")
            if args.current_slice and ctx.context.slice
            else None,
        },
    )


def clear(ctx: ToolContext, args: ClearArgs) -> AssistantReply:
    asset, context, project = ctx.asset, ctx.context, ctx.project
    if "clear_segments" not in context.viewer_actions:
        return AssistantReply(
            assistant="viewer",
            message=(
                "This viewer session does not support clearing segments through chat. "
                "Use its manual editing controls, or save your work and reopen the "
                "sample in an updated viewer. "
                "Saved annotation revisions are unchanged."
            ),
        )
    if args.all_targets and args.targets or not args.all_targets and not args.targets:
        raise DomainError("Choose named labels or explicitly all segments to clear.")
    labels = [label for label in project.labels if label.id]
    if not args.all_targets:
        names = {name.casefold() for name in args.targets}
        if not names <= {label.name.casefold() for label in labels}:
            raise DomainError("Unknown label to clear. Choose an existing segmentation label.")
        labels = [label for label in labels if label.name.casefold() in names]
    if not labels:
        raise DomainError("There are no foreground labels to clear.")
    region = context.image_region if args.scope == "selected_region" else None
    if args.scope == "selected_region" and region is None:
        raise DomainError("Select a supported image region before clearing labels inside it.")
    if region and (
        asset.kind != "image2d"
        or region.x + region.width > asset.spatial_shape[1]
        or region.y + region.height > asset.spatial_shape[0]
    ):
        raise DomainError("Select a region inside the source 2D image.")
    slice_scope = context.slice if args.scope == "current_slice" else None
    if args.scope == "current_slice" and (
        asset.kind != "volume3d"
        or slice_scope is None
        or slice_scope.index >= asset.spatial_shape[slice_scope.axis]
    ):
        raise DomainError("Select a valid source-volume slice before clearing labels on it.")
    require_clear(ctx.message, args.targets, args.scope)
    label_names = ", ".join(label.name for label in labels)
    scope = (
        "on the requested slice"
        if slice_scope
        else "inside the selected region"
        if region
        else "throughout the current volume"
        if asset.kind == "volume3d"
        else "in the current image"
    )
    return AssistantReply(
        assistant="viewer",
        message=(f"Clearing {label_names} {scope}. This is an undoable local edit."),
        data=ClearSegmentsAction(
            project_id=project.id,
            asset_id=asset.id,
            base_revision=asset.revision,
            label_ids=[label.id for label in labels],
            image_region=region,
            slice=slice_scope,
        ).model_dump(mode="json"),
    )


def set_color(ctx: ToolContext, args: ColorArgs) -> AssistantReply:
    project = update_colors(
        ctx.service.store,
        ctx.project.id,
        LabelColorsUpdate(
            targets=args.targets,
            color=None if args.color == "anatomical" else args.color,
            base_version=ctx.project.version,
        ),
    )
    return AssistantReply(
        assistant="annotation",
        message=(
            f"Updated the project color for {', '.join(args.targets)}. "
            "Segmentation voxels are unchanged."
        ),
        data={"project": project.model_dump(mode="json")},
    )


def classify(ctx: ToolContext, args: ClassifyArgs) -> AssistantReply:
    if "classify_objects" not in ctx.context.viewer_actions:
        return AssistantReply(
            assistant="annotation",
            message=(
                "Object classification needs the updated QuPath assistant. "
                "Save your draft and reopen the sample."
            ),
        )
    asset = ctx.asset
    if ctx.context.classification is None:
        return AssistantReply(
            assistant="annotation",
            message=(
                "Preparing the annotated objects for classification. Categories "
                "can be edited in QuPath."
            ),
            data={
                "client_action": "configure_classification",
                "categories": list(args.categories),
                "selected_only": args.selected_only,
                "model_id": ctx.named_model(args.model_id),
            },
        )
    classification = ctx.context.classification.model_copy(
        update={
            "model_id": ctx.named_model(args.model_id)
            or ctx.context.model_id
            or ctx.context.classification.model_id,
            "prompt": ctx.message,
        }
    )
    job = ctx.service.classifications.classify(asset.id, classification)
    return AssistantReply(
        assistant="annotation",
        job_id=job.id,
        message=(
            f"Classifying {counted(len(classification.objects), 'annotated object')} "
            f"into {', '.join(classification.categories)}. Uncertain objects "
            f"may be left unclassified. This creates editable candidate "
            f"classifications; you can cancel the job."
        ),
    )
