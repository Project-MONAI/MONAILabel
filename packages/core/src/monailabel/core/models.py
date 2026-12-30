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

"""Versioned data contracts shared by the API, workers, and clients."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from monailabel.core.colors import default_color
from monailabel.core.gpu import without_device


def new_id() -> str:
    return uuid4().hex


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Record(Contract):
    id: str = Field(default_factory=new_id)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Label(Contract):
    id: int = Field(ge=0, le=255)
    name: str = Field(min_length=1, max_length=80)
    color: str = Field(
        default_factory=lambda data: default_color(data["name"], data["id"]),
        pattern=r"^#[0-9a-fA-F]{6}$",
        description="Optional display override; omit to use the anatomical palette.",
    )


class ProjectCreate(Contract):
    name: str = Field(min_length=1, max_length=120)
    labels: list[Label] = Field(
        default_factory=lambda: [Label(id=0, name="Background", color="#000000")],
        description="Omit to start with only Background. If supplied, include Background with "
        "id=0 and at least one entry; an empty list is invalid.",
        min_length=1,
        max_length=32,
    )
    instructions: str = Field(default="", max_length=8000)

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        ids = [label.id for label in self.labels]
        names = [label.name.casefold() for label in self.labels]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names) or 0 not in ids:
            raise ValueError("Labels require unique IDs/names and label 0 for background.")
        return self


StructureGuide = Annotated[dict[int, Annotated[str, Field(max_length=1000)]], Field(max_length=31)]


class Project(ProjectCreate, Record):
    structure_guide: StructureGuide = Field(default_factory=dict)
    defaults: dict[int, str] = Field(default_factory=dict)
    annotation_model_id: str | None = None
    version: int = 0
    protocol_version: int = 1
    label_id_high_watermark: int = Field(default=0, ge=0, le=255)
    # Off by default so one person can annotate, submit and accept alone.
    different_reviewer_required: bool = False


class ProjectUpdate(Contract):
    structure_guide: StructureGuide | None = None
    name: str = Field(min_length=1, max_length=120)
    instructions: str = Field(default="", max_length=8000)
    base_version: int = Field(ge=0)


class LabelCreate(Contract):
    name: str = Field(min_length=1, max_length=80)
    base_version: int = Field(ge=0)


class LabelColorsUpdate(Contract):
    targets: list[str] = Field(min_length=1, max_length=31)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    base_version: int = Field(ge=0)


class LabelUse(Contract):
    """How far the cases of a project are with one of its labels."""

    label_id: int
    # Cases whose saved mask covers the label, and those of them that are accepted.
    cases: int
    accepted: int


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    POOL = "pool"


class DeleteProjectRequest(Contract):
    confirmation_name: str = Field(min_length=1, max_length=200)


class DeleteAssetsRequest(Contract):
    asset_ids: list[str] = Field(min_length=1, max_length=10000)


class DeletionResult(Contract):
    project_id: str
    asset_ids: list[str]
    project_deleted: bool = False
    storage_cleanup: Literal["next_restart"] = "next_restart"


# File names and group IDs reach response headers, logs and viewer file names.
PRINTABLE = r"^[^\x00-\x1f\x7f]+$"


class ImageMetadata(Contract):
    name: str = Field(min_length=1, max_length=200, pattern=PRINTABLE)
    group_id: str | None = Field(default=None, min_length=1, max_length=200, pattern=PRINTABLE)
    split: Split = Split.POOL
    shared: bool = False


class ImageImport(ImageMetadata):
    image_base64: str = Field(max_length=180_000_000)


class SlideLevel(Contract):
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class SlideInfo(Contract):
    """A whole slide: pixels stay in the source file and are read by region.

    Level 0 is the source resolution and matches the asset's `spatial_shape`.
    """

    levels: list[SlideLevel] = Field(min_length=1, max_length=32)
    microns_per_pixel: tuple[float, float] | None = None


class Asset(Record):
    project_id: str
    name: str
    group_id: str
    split: Split
    image_key: str
    spatial_shape: list[int]
    kind: Literal["image2d", "volume3d"] = "image2d"
    affine: list[list[float]] | None = None
    source_key: str | None = None
    revision: int = 0
    annotation_id: str | None = None
    source_labels: list[str] = Field(default_factory=list)
    # Set for a streamed whole slide; `image_key` then names the source file, not an array.
    slide: SlideInfo | None = None


class DicomSeries(Record):
    project_id: str
    asset_id: str
    study_uid: str
    series_uid: str
    frame_of_reference_uid: str
    instance_uids: list[str]
    source_keys: list[str]
    orthanc_series_id: str = ""
    connection_id: str | None = None
    derived_from_nifti: bool = False
    source_group_id: str | None = None


InteractionInput = Literal[
    "positive_point", "negative_point", "box", "positive_scribble", "negative_scribble", "lasso"
]
# Freehand inputs drawn on one source slice. A lasso always marks a region to include.
STROKE_INPUTS: frozenset[InteractionInput] = frozenset(
    {"positive_scribble", "negative_scribble", "lasso"}
)
STROKE_VERTICES = 4096


class InteractionCapabilities(Contract):
    """Provider-declared input geometry and supported annotation scopes."""

    inputs: dict[InteractionInput, Literal["slice", "volume"]]
    output_scopes: list[Literal["current_slice", "full"]] = Field(min_length=1, max_length=2)
    video_scopes: list[Literal["frame", "range"]] = Field(default_factory=list)
    prompt_scope: Literal["slice", "volume"] = "slice"
    volume_only: bool = False
    intensity_window: bool = True

    @model_validator(mode="after")
    def usable(self) -> Self:
        if not ({"positive_point", "box"} & self.inputs.keys()):
            raise ValueError("An interactive model needs a positive point or box input.")
        if len(set(self.output_scopes)) != len(self.output_scopes):
            raise ValueError("Annotation scopes must be unique.")
        if self.video_scopes and STROKE_INPUTS & self.inputs.keys():
            raise ValueError("Scribbles and lassos are not available for video.")
        return self


class ModelRecord(Record):
    project_id: str | None = None
    name: str
    provider: str
    label_ids: list[int]
    config: dict[str, JsonValue] = Field(default_factory=dict)
    state_key: str | None = None
    learner_id: str | None = None
    parent_id: str | None = None
    snapshot_id: str | None = None
    training_assets: list[str] = Field(default_factory=list)
    training_groups: list[str] = Field(default_factory=list)
    training_revisions: dict[str, int] = Field(default_factory=dict)
    mode: str | None = None
    preset: str | None = None
    connection_mode: Literal["automatic", "manual"] | None = None
    read_only: bool = False
    inherit_targets: bool = False
    unreviewed_training: bool = False
    catalog_group: str = "Other models"
    supported_targets: list[str] | None = None
    # The standard color of each target a model names by itself, for a viewer's label menu.
    target_colors: dict[str, str] | None = None
    interaction: InteractionCapabilities | None = None
    annotation_scopes: list[Literal["current_slice", "full"]] = Field(
        default=["current_slice", "full"], min_length=1, max_length=2
    )
    version: int = 0
    archived: bool = False


class ModelRegister(Contract):
    name: str = Field(min_length=1, max_length=120)
    provider: Literal[
        "http-mask", "openai-polygons", "openai-chat-polygons", "anthropic-polygons", "huggingface"
    ]
    label_ids: list[int] = Field(default_factory=lambda: [0], min_length=1, max_length=32)
    config: dict[str, JsonValue] = Field(default_factory=dict)


class ModelUpdate(Contract):
    name: str = Field(min_length=1, max_length=120)
    base_version: int = Field(ge=0)


class DeleteModelRequest(Contract):
    confirmation_name: str
    base_version: int = Field(ge=0)
    scope: Literal["item", "model"] = "item"
    related_versions: dict[str, int] | None = None


class PlaneOrientation(Contract):
    transpose: bool = False
    flip_rows: bool = False
    flip_columns: bool = False


class SliceScope(Contract):
    axis: int = Field(ge=0, le=2)
    index: int = Field(ge=0)
    window: list[float] | None = Field(default=None, min_length=2, max_length=2)
    orientation: PlaneOrientation = Field(default_factory=PlaneOrientation)


class PromptPoint(Contract):
    coordinates: list[Annotated[float, Field(allow_inf_nan=False, ge=0)]] = Field(
        min_length=2, max_length=3
    )
    positive: bool = True


class PromptStroke(Contract):
    """A freehand stroke drawn on one source slice: its vertices in drawing order.

    A scribble is the line through them. A lasso is the outline they trace, closed
    between its last and first vertex.
    """

    coordinates: list[list[Annotated[float, Field(allow_inf_nan=False, ge=0)]]] = Field(
        min_length=1, max_length=256
    )
    positive: bool = True


class SpatialPrompt(Contract):
    """One object's hints in source array coordinates: row/column or I/J/K.

    Box corners are inclusive voxel/pixel centers. A person's hints come from the
    viewer. A box can also come from a vision model that was shown the picture: a
    tool it located seeds video tracking, and a slice of a generated mask that it
    flagged is drawn again by a local model from the box around its corrected outline.
    What a local model draws from such a box is a proposal for a person and is never
    accepted without one. The chat assistant never supplies coordinates, and when
    annotating they never come from a reference segmentation. Scoring a prompted model
    derives them from the held-out reference under a recorded prompt protocol.
    """

    points: list[PromptPoint] = Field(default_factory=list, max_length=64)
    box: list[list[Annotated[float, Field(allow_inf_nan=False, ge=0)]]] | None = Field(
        default=None, min_length=2, max_length=2
    )
    # Prompts saved by earlier builds hold points and a box only.
    scribbles: list[PromptStroke] = Field(default_factory=list, max_length=128)
    lassos: list[PromptStroke] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def geometry(self) -> Self:
        strokes = [*self.scribbles, *self.lassos]
        coordinates = (
            [point.coordinates for point in self.points]
            + (self.box or [])
            + [vertex for stroke in strokes for vertex in stroke.coordinates]
        )
        if not coordinates or len({len(point) for point in coordinates}) != 1:
            raise ValueError("Provide a box or points with matching source dimensions.")
        if len(coordinates[0]) not in {2, 3}:
            raise ValueError("Spatial hints must use 2D pixels or 3D source voxels.")
        if self.box and any(a > b for a, b in zip(*self.box, strict=True)):
            raise ValueError("Box corners must be ordered from low to high.")
        if any(len(lasso.coordinates) < 3 for lasso in self.lassos):
            raise ValueError("A lasso needs at least three vertices.")
        if sum(len(stroke.coordinates) for stroke in strokes) > STROKE_VERTICES:
            raise ValueError(
                f"Thin the scribbles and lassos to {STROKE_VERTICES} vertices in total."
            )
        included = any(p.positive for p in self.points) or any(s.positive for s in strokes)
        if not self.box and not included:
            raise ValueError(
                "Add an include scribble, a lasso, a positive point or a box."
                if strokes
                else "Include at least one positive point or a box."
            )
        return self


class SpatialObject(Contract):
    """Editable viewer hint, in source IJK coordinates, independent of mask labels."""

    id: str = Field(min_length=1, max_length=160)
    target: str = Field(default="", max_length=80)
    kind: Literal["box", "point", "scribble", "lasso"]
    # Native dragging can leave the image. Keep these hints addressable for removal;
    # SpatialPrompt and provider validation enforce inference bounds separately.
    # One point, two box corners, or the vertices of a scribble or lasso.
    coordinates: list[list[Annotated[float, Field(allow_inf_nan=False)]]] = Field(
        min_length=1, max_length=256
    )
    positive: bool = True
    selected: bool = False

    @model_validator(mode="after")
    def geometry(self) -> Self:
        if len({len(point) for point in self.coordinates}) != 1 or len(self.coordinates[0]) not in {
            2,
            3,
        }:
            raise ValueError("Viewer hints require source row/column or IJK coordinates.")
        if self.kind == "lasso":
            if len(self.coordinates) < 3:
                raise ValueError("A lasso needs at least three vertices.")
        elif self.kind != "scribble" and len(self.coordinates) != (2 if self.kind == "box" else 1):
            raise ValueError("Provide one point or two box corners.")
        if self.kind == "box" and any(a > b for a, b in zip(*self.coordinates, strict=True)):
            raise ValueError("Box corners must be ordered low to high.")
        return self


# The stroke modes carry the name of the model input they draw.
InteractionMode = Literal[
    "positive", "negative", "box", "navigate", "positive_scribble", "negative_scribble", "lasso"
]


class SpatialInteractionAction(Contract):
    client_action: Literal["set_interaction_mode"] = "set_interaction_mode"
    project_id: str
    asset_id: str
    base_revision: int = Field(ge=0)
    slice: SliceScope | None
    expected: list[SpatialObject] = Field(max_length=128)
    mode: InteractionMode
    target: str = Field(default="", max_length=80)
    model_id: str | None = None


class SpatialEditAction(Contract):
    client_action: Literal["edit_spatial_prompts"] = "edit_spatial_prompts"
    project_id: str
    asset_id: str
    base_revision: int = Field(ge=0)
    slice: SliceScope | None
    expected: list[SpatialObject] = Field(max_length=128)
    upsert: list[SpatialObject] = Field(default_factory=list, max_length=128)
    remove: list[str] = Field(default_factory=list, max_length=128)


class BoxRequest(Contract):
    model_id: str
    target: str = Field(min_length=1, max_length=80)
    prompt: str = Field(default="", max_length=8000)
    slice: SliceScope


class RoiRequest(BoxRequest):
    end_index: int = Field(ge=0)  # Inclusive, zero-based source index.


class RegionProposal(Record):
    project_id: str
    asset_id: str
    base_revision: int
    model_id: str
    target: str
    prompt: str
    slice: SliceScope
    end_index: int | None = None  # Set for a 3D ROI; None for a slice-local box.
    detected_slices: int = 0
    bounds: list[list[int]]  # Empty for no target; otherwise two source-IJK corners.


class ImageRegion(Contract):
    """Source-image pixel crop, optionally restricted by row-major [start, stop) runs."""

    x: int = Field(strict=True, ge=0)
    y: int = Field(strict=True, ge=0)
    width: int = Field(strict=True, gt=0)
    height: int = Field(strict=True, gt=0)
    runs: (
        list[tuple[Annotated[int, Field(strict=True)], Annotated[int, Field(strict=True)]]] | None
    ) = Field(default=None, min_length=1, max_length=65536)

    @model_validator(mode="after")
    def validate_runs(self) -> Self:
        area = self.width * self.height
        if area > 16_777_216:
            raise ValueError("Selected region exceeds the 2D pixel limit.")
        previous = 0
        for start, stop in self.runs or []:
            if not previous <= start < stop <= area:
                raise ValueError("Region runs must be ordered, nonoverlapping crop pixel ranges.")
            previous = stop
        return self


class ImageTiling(Contract):
    tile_size: int = Field(default=256, strict=True, ge=64, le=2048)
    overlap: int = Field(default=32, strict=True, ge=0, le=256)

    @model_validator(mode="after")
    def validate_overlap(self) -> Self:
        if self.overlap * 4 > self.tile_size:
            raise ValueError("Tile context on each edge cannot exceed one quarter of tile_size.")
        return self


class ClearSegmentsAction(Contract):
    """A revision-checked local edit; saved annotation revisions remain immutable."""

    client_action: Literal["clear_segments"] = "clear_segments"
    project_id: str
    asset_id: str
    base_revision: int = Field(ge=0)
    label_ids: list[int] = Field(min_length=1)
    image_region: ImageRegion | None = None
    slice: SliceScope | None = None


class ClassificationObject(Contract):
    id: str = Field(min_length=1, max_length=80)
    label_id: int = Field(strict=True, ge=1, le=255)
    region: ImageRegion


class ClassificationRequest(Contract):
    base_revision: int = Field(ge=0)
    model_id: str | None = None
    categories: list[str] = Field(min_length=2, max_length=16)
    objects: list[ClassificationObject] = Field(min_length=1, max_length=128)
    prompt: str = Field(default="", max_length=8000)

    @model_validator(mode="after")
    def validate_objects_and_categories(self) -> Self:
        if len({o.id for o in self.objects}) != len(self.objects):
            raise ValueError("Classification object IDs must be unique.")
        names = [name.strip().casefold() for name in self.categories]
        if any(not name or len(name) > 80 for name in names) or len(set(names)) != len(names):
            raise ValueError("Choose unique, nonempty category names up to 80 characters.")
        return self


class ObjectClassification(Contract):
    object_id: str
    category: str | None  # Null means the model abstained; never invent a category.


class ClassificationProposal(Record):
    project_id: str
    asset_id: str
    base_revision: int
    model_id: str
    request: ClassificationRequest
    results: list[ObjectClassification]


class CellType(Contract):
    """The category of one object of a 2D annotation.

    The object is the connected pixels of `label_id` that hold the pixel at column `x`,
    row `y` of the image. The label map stays the only record of where objects are.
    """

    label_id: int = Field(strict=True, ge=1, le=255)
    x: int = Field(strict=True, ge=0, le=2**31)
    y: int = Field(strict=True, ge=0, le=2**31)
    category: str = Field(min_length=1, max_length=80)

    @model_validator(mode="after")
    def named(self) -> Self:
        if self.category != self.category.strip():
            raise ValueError("Name a cell type without spaces around it.")
        return self


class AnnotateRequest(Contract):
    model_id: str | None = None
    label_ids: list[int] | None = None
    prompt: str = Field(default="", max_length=8000)
    slice: SliceScope | None = None
    all_slices: bool = False
    image_region: ImageRegion | None = None
    image_tiling: ImageTiling | None = None
    spatial_prompt: SpatialPrompt | None = None

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if self.image_region and self.image_tiling:
            raise ValueError("A selected region uses one crop; tiling is for the full image.")
        if (self.image_region or self.image_tiling) and (self.slice or self.all_slices):
            raise ValueError("Choose a 2D image region or a volume slice scope.")
        if self.all_slices and self.slice is None:
            raise ValueError(
                "All-slice annotation requires a slice plane, orientation, and window."
            )
        return self


class BatchAnnotateRequest(Contract):
    limit: int = Field(default=5, ge=1, le=100)
    model_id: str | None = None
    label_ids: list[int] = Field(default_factory=list, max_length=31)
    submit_for_review: bool = False
    prompt: str = Field(default="", max_length=16000)


FirstAnnotationMethod = Literal["locate", "outline"]


class FirstAnnotationRecord(Contract):
    """How the first mask of a label was made with a hosted vision model's help.

    The proposal's `model_ids` name the model that produced the pixels. This names the
    hosted model that was shown slices, and which slices left the server for it.
    """

    method: FirstAnnotationMethod
    locator_id: str
    locator: str = Field(max_length=120)
    # The host that received the slices.
    destination: str = Field(max_length=255)
    # Zero-based source K slices in the order they were sent, one image each. A slice
    # that was sent twice is listed twice.
    sent: list[int]
    # The slices whose boxes prompted the local model. Empty when every slice was outlined.
    prompted: list[int] = Field(default_factory=list)


class Proposal(Record):
    editor_owner_id: str | None = None
    project_id: str
    asset_id: str
    base_revision: int
    model_ids: list[str]
    label_ids: list[int]
    mask_key: str
    prompt: str
    # A comparison is a prediction kept for looking at beside an annotation. Only a
    # pending proposal can be applied, so it is never submitted or trained on.
    status: Literal["pending", "accepted", "rejected", "comparison"] = "pending"
    # The generated mask this one was made from, when a local model drew again the slices
    # that a vision model flagged in it. That mask is rejected and no longer offered.
    corrected_from: str | None = None
    slice: SliceScope | None = None
    all_slices: bool = False
    volume_plane: SliceScope | None = None
    image_region: ImageRegion | None = None
    image_tiling: ImageTiling | None = None
    spatial_prompt: SpatialPrompt | None = None
    # Set when a hosted vision model helped make this whole-case mask.
    first: FirstAnnotationRecord | None = None


Pixel = Annotated[int, Field(strict=True, ge=0, le=255)]


class ReviewRequest(Contract):
    base_revision: int = Field(ge=0)
    proposal_id: str | None = None
    mask: list[JsonValue] | None = None
    covered_labels: list[int] = Field(min_length=1, max_length=32)
    reviewer: str = Field(default="", max_length=120)
    regions: list[ImageRegion] | None = Field(default=None, min_length=1, max_length=1000)
    # Every cell type of the submitted mask, or none stated: then those of the revision
    # this one replaces stay with the objects that are still there.
    cell_types: list[CellType] | None = Field(default=None, max_length=65536)
    # What the viewer measured while the person worked on this sample: the seconds they
    # were active in it and the edits they made. A client that measures neither sends none.
    active_seconds: int = Field(default=0, ge=0, le=604800)
    edits: int = Field(default=0, ge=0, le=1_000_000)


class Annotation(Record):
    uncertain_labels: list[int] = Field(default_factory=list)
    consensus_id: str | None = None
    project_id: str
    asset_id: str
    revision: int
    mask_key: str
    covered_labels: list[int]
    reviewer: str
    proposal_id: str | None = None
    restored_from: str | None = None
    regions: list[ImageRegion] | None = None
    # Categories of objects of this revision's mask; a revision without any has none.
    cell_types: list[CellType] | None = None

    def for_project(self, project: Project) -> Self:
        """Resolve coverage against the current label list without rewriting a revision."""
        ids = {label.id for label in project.labels}
        return self.model_copy(
            update={
                "covered_labels": [i for i in self.covered_labels if i in ids],
                "uncertain_labels": [i for i in self.uncertain_labels if i in ids],
            }
        )


class RestoreRequest(Contract):
    annotation_id: str
    base_revision: int = Field(ge=0)
    reviewer: str = Field(min_length=1, max_length=120)


class VideoFrameSource(Contract):
    """Frame addressing for a sample backed by source video and track documents."""

    index: int = Field(ge=0)
    timestamp: float = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class Sample(Contract):
    asset_id: str
    image_key: str
    mask_key: str
    revision: int
    group_id: str
    split: Split
    decision_id: str | None = None
    affine: list[list[float]] | None = None
    label_source: Literal["reviewed", "model_prediction"] = "reviewed"
    proposal_id: str | None = None
    model_ids: list[str] = Field(default_factory=list)
    annotation_id: str | None = None
    unit_id: str | None = None
    image_region: ImageRegion | None = None
    video_frame: VideoFrameSource | None = None
    # A region of a whole slide: `image_key` names the slide file, and the mask holds
    # only the pixels of `image_region`.
    slide: bool = False


class TrainingSampleFilter(Contract):
    source_ids: list[str] | None = Field(default=None, min_length=1, max_length=100)
    asset_ids: list[str] | None = Field(default=None, min_length=1, max_length=10000)
    limit: int | None = Field(default=None, ge=1, le=10000)


class TrainingSource(Contract):
    id: str
    name: str
    asset_ids: list[str]


class TrainingLabelPolicy(Contract):
    allow_unreviewed_training: bool = False
    note: str = Field(
        default="", max_length=1000, description="Optional note for this training run."
    )


class SnapshotRequest(TrainingLabelPolicy):
    sample_filter: TrainingSampleFilter = Field(default_factory=TrainingSampleFilter)
    label_ids: list[int] | None = None


class Snapshot(Record):
    sample_filter: TrainingSampleFilter = Field(default_factory=TrainingSampleFilter)
    model_split_id: str | None = None
    model_split_version: int | None = None
    evaluation_version_id: str | None = None
    evaluation_requested: bool = True
    project_id: str
    protocol_version: int
    labels: list[Label]
    samples: list[Sample]
    allow_unreviewed_training: bool = False
    authorized_by: str | None = None
    note: str = ""


class TrainingMode(StrEnum):
    SCRATCH = "scratch"
    FINE_TUNE = "fine_tune"
    CONTINUE = "continue"


class LearnerCreate(Contract):
    name: str = Field(min_length=1, max_length=120)
    recipe: str = Field(min_length=1, max_length=80)
    label_ids: list[int] = Field(default_factory=lambda: [0], min_length=1, max_length=32)
    inherit_targets: bool = False
    config: dict[str, JsonValue] = Field(default_factory=dict)
    initial_model_id: str | None = None


class Learner(LearnerCreate, Record):
    evaluation_set_id: str | None = None
    project_id: str
    protocol_version: int
    version: int = 0
    archived: bool = False

    @field_validator("config", mode="before")
    @classmethod
    def stored(cls, settings: object) -> object:
        return without_device(settings)


class LearnerUpdate(ModelUpdate):
    """Rename a training setup without changing its recommended settings."""


class RecipeInfo(Contract):
    id: str
    name: str
    description: str
    available: bool
    default_config: dict[str, JsonValue] = Field(default_factory=dict)
    setup: str = ""
    supported_targets: list[str] | None = None
    target_class_ids: dict[str, int] = Field(default_factory=dict)
    # The standard anatomy color of those supported targets that have one.
    target_colors: dict[str, str] = Field(default_factory=dict)
    documentation_url: str | None = None


class StartTraining(TrainingLabelPolicy):
    sample_filter: TrainingSampleFilter = Field(default_factory=TrainingSampleFilter)
    validation_percentage: int | None = Field(default=None, ge=0, le=50)
    evaluation_set_id: str | None = None
    evaluation_version_id: str | None = None
    config: dict[str, JsonValue] = Field(default_factory=dict)
    snapshot_id: str | None = None
    mode: TrainingMode = TrainingMode.SCRATCH
    parent_model_id: str | None = None
    label_ids: list[int] | None = Field(default=None, min_length=2, max_length=32)

    @model_validator(mode="after")
    def check_parent(self) -> Self:
        if self.snapshot_id and self.sample_filter != TrainingSampleFilter():
            raise ValueError("Sample filters require a new snapshot.")
        if self.validation_percentage is not None and (
            self.evaluation_set_id or self.evaluation_version_id or self.snapshot_id
        ):
            raise ValueError("Choose a model split or existing references, not both.")
        if self.evaluation_set_id and self.evaluation_version_id:
            raise ValueError("Choose an evaluation set or a specific reference version.")
        if (self.mode == TrainingMode.SCRATCH) == (self.parent_model_id is not None):
            raise ValueError("Scratch has no parent; fine-tune and continue require a checkpoint.")
        return self


class TrainRequest(Contract):
    snapshot_id: str
    recipe: str = "pixel-gaussian"
    config: dict[str, JsonValue] = Field(default_factory=dict)
    label_ids: list[int] | None = None
    learner_id: str | None = None
    mode: TrainingMode = TrainingMode.SCRATCH
    parent_model_id: str | None = None
    name: str = Field(default="Project segmenter", min_length=1, max_length=120)

    @model_validator(mode="after")
    def check_parent(self) -> Self:
        if (self.mode == TrainingMode.SCRATCH) == (self.parent_model_id is not None):
            raise ValueError("Scratch training has no parent; fine_tune/continue require a parent.")
        return self


class EvaluateRequest(Contract):
    evaluation_set_id: str | None = None
    evaluation_version_id: str | None = None
    snapshot_id: str | None = None
    candidate_id: str
    baseline_id: str
    label_ids: list[int] | None = Field(default=None, min_length=1)
    min_dice: float = Field(default=0.90, ge=0, le=1)
    min_improvement: float = Field(default=0.001, ge=0, le=1)
    # A model outside this server is sent the held-out images only after this approval.
    allow_remote: bool = False

    @model_validator(mode="after")
    def check_reference(self) -> Self:
        if (
            sum(
                value is not None
                for value in (self.evaluation_set_id, self.evaluation_version_id, self.snapshot_id)
            )
            > 1
        ):
            raise ValueError("Choose one evaluation set, reference version or snapshot.")
        return self


class ModelMetrics(Contract):
    per_class: dict[int, float]
    mean_dice: float


class CaseComparison(Contract):
    asset_id: str
    revision: int
    candidate_dice: float | None
    baseline_dice: float | None
    slice_index: int | None = None
    frame_index: int | None = None
    region: ImageRegion | None = None
    preview_key: str


class Evaluation(Record):
    cases: list[CaseComparison] = Field(default_factory=list)
    evaluation_version_id: str | None = None
    project_id: str
    snapshot_id: str | None
    candidate_id: str
    baseline_id: str
    candidate: ModelMetrics
    baseline: ModelMetrics
    eligible_labels: list[int]
    min_dice: float
    min_improvement: float
    validation_assets: list[str]
    # How prompts were derived for prompted models; unset for automatic models.
    prompt_protocol: str | None = None
    # Fixed display window for volumes; unset, each volume used its own percentiles.
    prompt_window: list[float] | None = None


class TrainingReport(Record):
    evaluation_requested: bool = True
    model_split_id: str | None = None
    model_split_version: int | None = None
    project_id: str
    training_job_id: str
    model_id: str
    snapshot_id: str
    evaluation_version_id: str | None = None
    labels: list[Label]
    validation_assets: list[str] = Field(default_factory=list)
    metrics: ModelMetrics | None = None
    per_class_iou: dict[int, float] = Field(default_factory=dict)
    initial_loss: float | None = None
    final_loss: float | None = None
    error: str | None = None
    # As on Evaluation: set when the score came from prompts derived from the reference.
    prompt_protocol: str | None = None
    prompt_window: list[float] | None = None


class PromoteRequest(Contract):
    evaluation_id: str
    label_ids: list[int] = Field(min_length=1)
    base_version: int = Field(ge=0)


class Promotion(Record):
    project_id: str
    # What the promotion rests on: an evaluation against a baseline, or a New label
    # comparison on held-out cases. One of the two is set.
    evaluation_id: str | None = None
    comparison_id: str | None = None
    model_id: str
    label_ids: list[int]
    previous_defaults: dict[int, str]
    project_version: int
    reverted: bool = False

    @model_validator(mode="after")
    def one_evidence(self) -> Self:
        if (self.evaluation_id is None) == (self.comparison_id is None):
            raise ValueError("A promotion rests on one evaluation or one comparison.")
        return self


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


TERMINAL_STATUSES = frozenset(
    {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INTERRUPTED}
)


class Job(Record):
    project_id: str
    kind: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0
    progress_message: str = ""
    request: dict[str, JsonValue]
    result: dict[str, JsonValue] = Field(default_factory=dict)
    error: str | None = None
    idempotency_key: str | None = None
    log_count: int = 0
    # When it ended, however it ended. None while it is queued or running, and for a job
    # that ended before this was kept.
    finished_at: datetime | None = None
    # The account that started it, by name, where the request says which account asked.
    started_by: str | None = None
    # The label whose New label run started it, automatically or by confirmation.
    label_run: int | None = None


class JobLog(Record):
    project_id: str
    job_id: str
    sequence: int
    level: Literal["info", "error"] = "info"
    message: str


class JobLogPage(Contract):
    entries: list[JobLog]
    next_cursor: int
    truncated: bool = False
    total_lines: int = 0


class SelectionRequest(Contract):
    strategy: Literal[
        "random",
        "disagreement",
        "representative",
        "cold_start",
        "target",
        "hybrid",
        "cost",
        "entropy",
    ] = "random"
    limit: int = Field(default=5, ge=1, le=100)
    model_ids: list[str] = Field(default_factory=list, max_length=2)
    label_ids: list[int] = Field(default_factory=list, max_length=31)
    learner_id: str | None = None
    kind: Literal["image2d", "volume3d"] | None = None
    seed: int = 42


class WorkItem(Contract):
    asset_id: str
    score: float
    reason: str
    revision: int = 0
    label_id: int | None = None
    slice_index: int | None = None
    disagreement: float | None = None
    diversity: float | None = None
    estimated_seconds: int | None = None


class PixelMask(Contract):
    """The pixels of one object on a video frame, in source-frame pixels."""

    # The rectangle around the pixels: its first column and row, and its size.
    left: int = Field(ge=0, lt=8192)
    top: int = Field(ge=0, lt=8192)
    width: int = Field(gt=0, le=8192)
    height: int = Field(gt=0, le=8192)
    # Run lengths over the rectangle row by row, background first, as CVAT writes a mask.
    rle: list[Annotated[int, Field(ge=0)]] = Field(min_length=2, max_length=100_000)

    @model_validator(mode="after")
    def filled(self) -> Self:
        # Only the first run, of background, may be empty: every other run has pixels.
        if sum(self.rle) != self.width * self.height or 0 in self.rle[1:]:
            raise ValueError("Mask runs must fill their rectangle, background first.")
        return self


class VideoPrompt(Contract):
    hint_revision: str | None = Field(default=None, max_length=64)
    object_key: str | None = Field(default=None, max_length=100)
    video_id: str
    editor_id: str
    frame: int = Field(ge=0)
    client_id: int | None = Field(default=None, ge=0)
    # An ended draft track the person chose to continue from this frame.
    continue_client_id: int | None = Field(default=None, ge=0)
    label_id: int | None = Field(default=None, gt=0, le=255)
    available_label_ids: list[int] | None = Field(default=None, max_length=31)
    box: list[float] | None = Field(default=None, min_length=4, max_length=4)
    points: list[float] | None = Field(default=None, min_length=6, max_length=4096)
    # The selected pixel mask, when the selection is one drawn with CVAT's brush.
    mask: PixelMask | None = None
    occluded: bool = False
    draft_signature: str = Field(pattern=r"^[a-f0-9]{64}$")


class AssistantContext(Contract):
    video: VideoPrompt | None = None
    evaluation_set_id: str | None = None
    evaluation_version_id: str | None = None
    viewer_actions: list[str] = Field(default_factory=list, max_length=16)
    learner_id: str | None = None
    asset_id: str | None = None
    model_id: str | None = None
    baseline_id: str | None = None
    snapshot_id: str | None = None
    evaluation_id: str | None = None
    slice: SliceScope | None = None
    image_region: ImageRegion | None = None
    image_tiling: ImageTiling | None = None
    spatial_prompt: SpatialPrompt | None = None
    spatial_objects: list[SpatialObject] = Field(default_factory=list, max_length=128)
    interaction_mode: InteractionMode = "navigate"
    interaction_target: str = Field(default="", max_length=80)
    label_ids: list[int] | None = None
    classification: ClassificationRequest | None = None
    base_revision: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def bounded_strokes(self) -> Self:
        # Each vertex list is bounded on its own; this bounds what one request rasterises.
        vertices = sum(
            len(item.coordinates)
            for item in self.spatial_objects
            if item.kind in {"scribble", "lasso"}
        )
        if vertices > STROKE_VERTICES:
            raise ValueError(
                f"Thin the scribbles and lassos to {STROKE_VERTICES} vertices in total."
            )
        return self


class ViewerInferenceRequest(Contract):
    context: AssistantContext
    scope: Literal["full", "current_slice", "selected_region"] = "full"


class AssistantRequest(Contract):
    message: str = Field(min_length=1, max_length=8000)
    context: AssistantContext = Field(default_factory=AssistantContext)
    conversation_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    continue_tool: str | None = Field(default=None, max_length=200)
    request_id: str = Field(default_factory=new_id, pattern=r"^[a-f0-9]{32}$")


class AssistantReply(Contract):
    assistant: str
    message: str
    job_id: str | None = None
    data: dict[str, JsonValue] = Field(default_factory=dict)
    conversation_id: str | None = None
    tools: list[str] = Field(default_factory=list)


class User(Record):
    username: str
    is_admin: bool = False
    active: bool = True
    # The single sign-on identity that owns this account: the provider's issuer and its
    # subject for the person. Both are unset for an account that signs in with a password.
    sso_issuer: str | None = None
    sso_subject: str | None = None


class Role(StrEnum):
    MANAGER = "manager"
    ANNOTATOR = "annotator"
    REVIEWER = "reviewer"


class Membership(Record):
    project_id: str
    user_id: str
    roles: list[Role] = Field(min_length=1)


class CompleteReview(Contract):
    base_revision: int = Field(ge=1)
    covered_labels: list[int] = Field(min_length=1, max_length=32)
    comment: str = Field(default="", max_length=4000)
    # The reviewer's own time and edits in the viewer, as in a ReviewRequest.
    active_seconds: int = Field(default=0, ge=0, le=604800)
    edits: int = Field(default=0, ge=0, le=1_000_000)


class ReviewDecision(Record):
    project_id: str
    asset_id: str
    annotation_id: str
    revision: int
    reviewer_id: str
    verdict: Literal["accepted", "changes_requested", "pending"]
    comment: str = Field(default="", max_length=4000)


class ReviewTarget(Contract):
    annotation_id: str
    decision_id: str | None = None


class BatchReviewRequest(Contract):
    items: list[ReviewTarget] = Field(min_length=1, max_length=10000)
    verdict: Literal["accepted", "changes_requested", "pending"]
    comment: str = Field(default="", max_length=4000)


class DecisionRequest(Contract):
    verdict: Literal["accepted", "changes_requested", "pending"]
    comment: str = Field(default="", max_length=4000)


class Credential(Record):
    project_id: str
    name: str
