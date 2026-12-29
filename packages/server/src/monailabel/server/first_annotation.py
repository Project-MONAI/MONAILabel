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

"""A first mask of volumes for a label that no local model knows.

A hosted vision model is shown single slices of a case, windowed for display and
without a name. Either it says where the label is and a local promptable model draws
the mask, or it outlines every slice itself. The result is one pending proposal per
case, for a person to inspect. A case whose label is not found, whose boxes disagree
or whose mask comes out empty gets no proposal: nothing is guessed.
"""

from dataclasses import dataclass, field
from typing import Protocol

import httpx
import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from monailabel.core.errors import Cancelled, DomainError
from monailabel.core.first_annotation import (
    BOX_SLICES,
    MAX_IMAGES,
    SEARCH_SLICES,
    FirstAnnotation,
    FirstAnnotationPlan,
    SliceLocation,
)
from monailabel.core.geometry import orient_plane, restore_plane
from monailabel.core.label_work import Unanswered
from monailabel.core.models import (
    TERMINAL_STATUSES,
    AnnotateRequest,
    Asset,
    FirstAnnotationRecord,
    Job,
    Label,
    ModelRecord,
    PlaneOrientation,
    Project,
    Proposal,
    SliceScope,
    SpatialPrompt,
)
from monailabel.core.ports import Image, LabelLocator, Mask
from monailabel.core.text import counted
from monailabel.providers.mask_review import AIR, SOFT_TISSUE
from monailabel.providers.remote import parse_config
from monailabel.providers.sam import display_window, windowed
from monailabel.providers.spatial import capabilities
from monailabel.providers.vision import VISION_PROVIDERS
from monailabel.server import spatial_annotation
from monailabel.server.jobs import JobContext
from monailabel.server.models import Models
from monailabel.server.slice_views import layout
from monailabel.server.storage import Artifacts, Session, Store

# The local models that draw a volume's mask from a box on one slice, first choice first.
SEGMENTERS = ("medsam2", "nninteractive")
# After this many requests in a row that the service does not answer it is taken to be
# down, and no more images are sent.
UNANSWERED_IN_A_ROW = 3
OUTLINE_SLICE = (
    "This is source slice {index}. Segment only the supplied image; return no polygons "
    "if the requested label is absent."
)

ONE_LABEL = "A first annotation is made for one label at a time. Choose one label."
NOT_HOSTED = "A first annotation needs a hosted vision model. Choose one under Model."
PREPARE_ONLY = "A first annotation is part of Generate masks."
NO_SEGMENTER = (
    "Locating a label needs MedSAM2 or nnInteractive in this project to draw the mask. "
    "Add one under Models, or choose Outline every slice under Advanced options."
)
WRONG_SEGMENTER = "Choose MedSAM2 or nnInteractive from this project to draw the mask."
NO_SEGMENTER_USED = "Outlining every slice uses no local model."
LIMIT_REACHED = "The run reached the number of images that its preview stated."
UNANSWERED = "The model did not answer."
NO_MASK = "No mask was generated."

# First row, first column, last row and last column, all inclusive.
Box = tuple[int, int, int, int]


class Halted(DomainError):
    """The hosted service stopped answering, or the run reached what it may send."""


@dataclass(frozen=True)
class FirstPlan:
    """A first annotation as it was previewed: what it sends, and the models it uses."""

    request: FirstAnnotation
    preview: FirstAnnotationPlan
    label: Label
    locator: ModelRecord
    # The local model that draws the mask. None when the hosted model outlines every slice.
    segmenter: ModelRecord | None

    @property
    def identity(self) -> list[JsonValue]:
        """What a confirmed preview stands for: a change in any of it needs a new one."""
        config = parse_config(self.locator)
        segmenter = self.segmenter
        return [
            self.request.model_dump(mode="json"),
            self.label.id,
            self.label.name,
            [self.locator.id, self.locator.version, config.url, config.model],
            [segmenter.id, segmenter.version] if segmenter else None,
            self.preview.images,
        ]


def search(count: int) -> tuple[list[int], list[int]]:
    """The slices shown to find a label: evenly spaced ones, then the ones between them."""
    bands = min(SEARCH_SLICES, count)
    first = sorted({int((band + 0.5) * count / bands) for band in range(bands)})
    between = sorted({int(band * count / bands) for band in range(bands)} - set(first))
    return first, between


def most_images(request: FirstAnnotation, count: int) -> int:
    """The most images of a case with `count` slices that a first annotation can send."""
    first, between = search(count)
    last = count if request.method == "outline" else min(BOX_SLICES, count)
    return len(first) + len(between) + last


def spread(found: list[int]) -> list[int]:
    """The slices whose boxes prompt the local model: the middle and the quarter points."""
    low, high = min(found), max(found)
    return sorted({round(low + share * (high - low)) for share in (0.25, 0.5, 0.75)})


def reach(seen: dict[int, bool], count: int) -> range:
    """Every slice that can hold the label, given where it was and was not seen."""
    found = [index for index, there in seen.items() if there]
    below = [index for index, there in seen.items() if not there and index < min(found)]
    above = [index for index, there in seen.items() if not there and index > max(found)]
    return range(max(below) + 1 if below else 0, min(above) if above else count)


def apart(boxes: dict[int, Box]) -> tuple[int, int] | None:
    """Two neighbouring prompt slices whose boxes do not overlap at all, if there are any.

    A label keeps its place from one slice to the next. Boxes that share nothing say that
    the model took two different things for it.
    """
    order = sorted(boxes)
    for one, other in zip(order, order[1:], strict=False):
        a, b = boxes[one], boxes[other]
        if min(a[2], b[2]) < max(a[0], b[0]) or min(a[3], b[3]) < max(a[1], b[1]):
            return one, other
    return None


def agreed(masks: list[NDArray[np.bool_]]) -> NDArray[np.bool_]:
    """The voxels that more than half of the runs of a local model marked."""
    votes = np.zeros(masks[0].shape, dtype=np.uint8)
    for mask in masks:
        votes += mask
    return np.asarray(votes * 2 > len(masks))


def segmenters(models: list[ModelRecord]) -> list[ModelRecord]:
    """The project's local models that draw a volume's mask from a box, first choice first."""
    able = [
        model
        for model in models
        if not model.archived
        and model.provider in SEGMENTERS
        # A fine-tuned version segments one slice and does not go through a volume.
        and (spec := capabilities(model)) is not None
        and "full" in spec.output_scopes
        and spec.inputs.get("box") == "slice"
    ]
    return sorted(able, key=lambda model: SEGMENTERS.index(model.provider))


def plan(
    session: Session,
    project: Project,
    request: FirstAnnotation,
    locator: ModelRecord,
    label_ids: list[int],
    assets: list[Asset],
) -> FirstPlan:
    """What a first annotation of these cases would send. Nothing is sent or changed."""
    if locator.provider not in VISION_PROVIDERS:
        raise DomainError(NOT_HOSTED)
    if len(label_ids) != 1:
        raise DomainError(ONE_LABEL)
    label = next(label for label in project.labels if label.id == label_ids[0])
    config = parse_config(locator)
    segmenter = None
    if request.method == "locate":
        able = segmenters(session.list(ModelRecord, project.id))
        if request.segmenter_id is None:
            if not able:
                raise DomainError(NO_SEGMENTER)
            segmenter = able[0]
        else:
            segmenter = next((m for m in able if m.id == request.segmenter_id), None)
            if segmenter is None:
                raise DomainError(WRONG_SEGMENTER)
    elif request.segmenter_id is not None:
        raise DomainError(NO_SEGMENTER_USED)
    per_case = [most_images(request, asset.spatial_shape[2]) for asset in assets]
    images = sum(per_case)
    if images > MAX_IMAGES:
        raise DomainError(
            f"These cases could send {images} images, and one run sends at most {MAX_IMAGES}. "
            "Lower the number of cases."
        )
    drawn_by = segmenter or locator
    preview = FirstAnnotationPlan(
        method=request.method,
        cases=len(assets),
        images=images,
        images_per_case=max(per_case, default=0),
        label=label.name,
        locator_id=locator.id,
        locator=locator.name,
        destination=httpx.URL(config.url).host,
        segmenter_id=drawn_by.id,
        segmenter=drawn_by.name,
        segmenter_provider=drawn_by.provider,
        box_slices=BOX_SLICES if segmenter else 0,
    )
    return FirstPlan(request, preview, label, locator, segmenter)


def _restored(box: Box, shape: tuple[int, ...], orientation: PlaneOrientation) -> Box:
    """A box in pixels of a slice as it was shown, as rows and columns of the stored one."""
    shown = np.zeros(orient_plane(np.zeros(shape, dtype=bool), orientation).shape, dtype=bool)
    if box[2] >= shown.shape[0] or box[3] >= shown.shape[1]:
        raise DomainError("The model's box leaves the slice it was shown. " + NO_MASK)
    shown[box[0] : box[2] + 1, box[1] : box[3] + 1] = True
    stored = restore_plane(shown, orientation)
    rows, columns = np.flatnonzero(stored.any(axis=1)), np.flatnonzero(stored.any(axis=0))
    return int(rows[0]), int(columns[0]), int(rows[-1]), int(columns[-1])


def _widened(first: int, last: int, size: int) -> tuple[int, int]:
    """A span of at least two pixels: one pixel is no side of a rectangle to prompt with."""
    if first != last:
        return first, last
    return (first, last + 1) if last + 1 < size else (first - 1, last)


class Shown:
    """One case's volume as a hosted model is shown it: one K slice at a time."""

    def __init__(self, image: NDArray[np.float32], affine: list[list[float]] | None):
        if image.ndim != 4 or image.shape[-1] != 1 or min(image.shape[:2]) < 2:
            raise DomainError("A first annotation reads single-channel volumes. " + NO_MASK)
        self.image = image
        self.count = int(image.shape[2])
        self.name, self.orientation = layout(affine)
        # A CT volume is shown at the abdominal soft-tissue window. It is taken to be CT
        # when it holds values as low as air, which other modalities do not store. Any
        # other volume is shown between its own percentiles.
        self.window = SOFT_TISSUE if float(image.min()) <= AIR else display_window(image, None)

    def picture(self, index: int) -> Image:
        """Slice `index` in [0, 1] at the display window, laid out as it is read."""
        plane = windowed(np.asarray(self.image[:, :, index, :]), *self.window)
        return np.ascontiguousarray(orient_plane(plane, self.orientation))

    def source(self, box: Box) -> Box:
        """A box in pixels of a picture as the rows and columns of the stored volume."""
        return _restored(box, self.image.shape[:2], self.orientation)


@dataclass
class Run:
    """What one run has sent so far, kept in its job so that a stopped run still says it."""

    store: Store
    job_id: str
    plan: FirstAnnotationPlan
    # The provider's own name for the hosted model, as its service is asked for it.
    model_ref: str
    result: dict[str, JsonValue]
    images: int = 0
    cases: set[str] = field(default_factory=set)
    unanswered: int = 0

    def sent(self) -> dict[str, JsonValue]:
        # What left the server, without anything that names a case.
        return {
            "purpose": "first_annotation",
            "model_id": self.plan.locator_id,
            "model": self.plan.locator,
            "model_ref": self.model_ref,
            "destination": self.plan.destination,
            "cases": len(self.cases),
            "images": self.images,
        }

    def leaving(self, asset_id: str) -> None:
        """Count one image before it leaves, so a stopped run never understates it."""
        if self.images >= self.plan.images:
            raise Halted(LIMIT_REACHED)
        self.images += 1
        self.cases.add(asset_id)
        self.result["sent"] = self.sent()
        with self.store.transaction() as session:
            job = session.get(Job, self.job_id)
            if job.status in TERMINAL_STATUSES:
                raise Cancelled()
            session.update(job.model_copy(update={"result": self.result}))

    def answered(self) -> None:
        self.unanswered = 0

    def silent(self, exc: Unanswered) -> None:
        """A request without an answer. A service that is down stops the run."""
        self.unanswered += 1
        if exc.lasting or self.unanswered >= UNANSWERED_IN_A_ROW:
            raise Halted(str(exc)) from exc


@dataclass
class Asked:
    """The requests of one case. Each sends one slice, counted before it leaves."""

    run: Run
    locator: LabelLocator
    planned: FirstPlan
    guide: str
    asset: Asset
    case: Shown
    context: JobContext
    # Source K slices in the order they were sent.
    sent: list[int] = field(default_factory=list)

    def leaving(self, index: int) -> Image:
        """The picture of slice `index`, counted as sent."""
        picture = self.case.picture(index)
        self.run.leaving(self.asset.id)
        self.sent.append(index)
        return picture

    def silent(self, index: int, exc: Unanswered) -> None:
        self.context.log(f"{self.asset.name}: slice K {index} was not answered. {exc}")
        self.run.silent(exc)

    def locate(self, index: int, traced: bool = False) -> SliceLocation:
        """Where the hosted model sees the label on slice `index`."""
        picture = self.leaving(index)
        try:
            answer = self.locator.locate(
                picture,
                self.planned.label,
                self.guide,
                self.planned.locator,
                layout=self.case.name,
                traced=traced,
            )
        except Unanswered as exc:
            self.silent(index, exc)
            return SliceLocation(status="unanswered", reason=UNANSWERED)
        self.run.answered()
        if answer.status == "unanswered":
            self.context.log(f"{self.asset.name}: slice K {index} has no answer. {answer.reason}")
        return answer


class FirstAnnotator(Protocol):
    """One way to make the first mask of a case. It stores and publishes nothing."""

    def annotate(self, asked: Asked) -> tuple[Mask, list[int]]:
        """The case's mask and the slices whose boxes prompted a local model.

        A DomainError says in one sentence why this case gets no mask.
        """
        ...


def find(asked: Asked) -> dict[int, SliceLocation]:
    """Show evenly spaced slices until one holds the label. Every answer, by slice."""
    label = asked.planned.label.name
    answers: dict[int, SliceLocation] = {}
    rounds = search(asked.case.count)
    total = sum(len(slices) for slices in rounds)
    for slices in rounds:
        for index in slices:
            asked.context.progress(
                0.5 * len(answers) / total, f"Finding {label}: slice {len(answers) + 1}"
            )
            answers[index] = asked.locate(index)
        if any(answer.status == "found" for answer in answers.values()):
            break
    return answers


def missing(answers: dict[int, SliceLocation], model: str, label: str) -> DomainError:
    """Why a case whose label was seen on no slice gets no mask."""
    silent = sum(answer.status == "unanswered" for answer in answers.values())
    shown = f"the {counted(len(answers), 'slice')} it was shown"
    if len(answers) == 1:
        # A volume of one slice has no other slices to speak of.
        told = "gave no answer for" if silent else f"did not find {label} on"
        return DomainError(f"{model} {told} {shown}. {NO_MASK}")
    if silent:
        return DomainError(
            f"{model} gave no answer for {silent} of {shown} "
            f"and found {label} on none of the others. {NO_MASK}"
        )
    return DomainError(f"{model} did not find {label} on any of {shown}. " + NO_MASK)


class LocateThenSegment:
    """The hosted model gives boxes on a few slices and a local model draws the mask."""

    def __init__(self, models: Models, planned: FirstPlan):
        assert planned.segmenter is not None
        self.models, self.planned, self.segmenter = models, planned, planned.segmenter

    def annotate(self, asked: Asked) -> tuple[Mask, list[int]]:
        label, hosted = self.planned.label, self.planned.locator.name
        answers = find(asked)
        found = [index for index, answer in answers.items() if answer.status == "found"]
        if not found:
            raise missing(answers, hosted, label.name)
        boxes: dict[int, Box] = {}
        chosen = spread(found)
        for number, index in enumerate(chosen):
            asked.context.progress(
                0.5 + 0.1 * number / len(chosen),
                f"Locating {label.name}: box {number + 1} of {len(chosen)}",
            )
            answer = answers.get(index)
            # A box of the first pass is used as it is only when asking again would not
            # tighten it. A loose box lets a local model spill into what lies next to a
            # large label.
            if answer is None or not answer.tight:
                answer = asked.locate(index, traced=True)
            if answer.box is not None:
                boxes[index] = asked.case.source(answer.box)
        if not boxes:
            raise DomainError(
                f"{hosted} gave no box for {label.name} on the {counted(len(chosen), 'slice')} "
                f"where it was asked for one. {NO_MASK}"
            )
        separate = apart(boxes)
        if separate:
            raise DomainError(
                f"The boxes that {hosted} gave for {label.name} on slices K {separate[0]} and "
                f"K {separate[1]} do not overlap. {NO_MASK}"
            )
        mask = self.segment(asked, boxes)
        if not mask.any():
            raise DomainError(
                f"{self.segmenter.name} drew nothing for {label.name} from the boxes that "
                f"{hosted} gave. {NO_MASK}"
            )
        return mask, sorted(boxes)

    def segment(self, asked: Asked, boxes: dict[int, Box]) -> Mask:
        """One run of the local model for each box. A voxel stays when most runs have it.

        One session that is given every box does worse on a large label than separate
        runs do: each added box pulls the mask towards its own slice.
        """
        asset, case, context = asked.asset, asked.case, asked.context
        model, label_id = self.segmenter, self.planned.label.id
        spec = capabilities(model)
        assert spec is not None
        provider = self.models.spatial_provider(model)
        height, width = asset.spatial_shape[:2]
        runs: list[NDArray[np.bool_]] = []
        for number, (index, box) in enumerate(sorted(boxes.items())):
            rows, columns = _widened(box[0], box[2], height), _widened(box[1], box[3], width)
            request = AnnotateRequest(
                model_id=model.id,
                label_ids=[label_id],
                slice=SliceScope(
                    axis=2,
                    index=index,
                    window=list(case.window) if spec.intensity_window else None,
                ),
                all_slices=True,
                spatial_prompt=SpatialPrompt(
                    box=[[rows[0], columns[0], index], [rows[1], columns[1], index]]
                ),
            )
            hints = spatial_annotation.validate(asset, request, model, [label_id])
            start, share = 0.6 + 0.4 * number / len(boxes), 0.4 / len(boxes)
            message = f"{model.name}: box {number + 1} of {len(boxes)}"

            def progress(
                value: float, start: float = start, share: float = share, message: str = message
            ) -> None:
                context.progress(start + share * value, message)

            progress(0)
            drawn = spatial_annotation.predict(
                provider,
                case.image,
                np.zeros(asset.spatial_shape, dtype=np.uint8),
                model,
                request,
                hints,
                label_id,
                progress,
            )
            context.check_cancelled()
            runs.append(drawn == label_id)
        return np.asarray(agreed(runs) * label_id, dtype=np.uint8)


class OutlineSlices:
    """The hosted model outlines the label on every slice that can hold it."""

    def __init__(self, models: Models, project: Project, planned: FirstPlan):
        self.models, self.project, self.planned = models, project, planned

    def annotate(self, asked: Asked) -> tuple[Mask, list[int]]:
        label, hosted = self.planned.label, self.planned.locator
        answers = find(asked)
        seen = {
            index: answer.status == "found"
            for index, answer in answers.items()
            if answer.status != "unanswered"
        }
        if not any(seen.values()):
            raise missing(answers, hosted.name, label.name)
        slices = reach(seen, asked.case.count)
        model = self.models.for_labels(hosted, [label.id])
        mask = np.zeros(asked.asset.spatial_shape, dtype=np.uint8)
        for number, index in enumerate(slices):
            asked.context.progress(
                0.5 + 0.5 * number / len(slices),
                f"Outlining {label.name}: slice {number + 1} of {len(slices)}",
            )
            picture = asked.leaving(index)
            # The label's guide note goes with its name, as it does when a label is
            # located. The project's instructions stay on the server.
            request = "\n".join(
                part for part in (asked.guide, OUTLINE_SLICE.format(index=index)) if part
            )
            try:
                plane = self.models.predict(
                    self.project, model, picture, request, asked.asset.affine
                )
            except DomainError as exc:
                if exc.code == "provider_error":
                    # The service gave no answer. After a few in a row the run stops.
                    asked.silent(index, Unanswered(str(exc), lasting=False))
                # A mask that lacks a slice is half made: the case gets none.
                raise DomainError(
                    f"Slice K {index}: {exc}", code=exc.code, status=exc.status
                ) from exc
            asked.run.answered()
            mask[:, :, index] = restore_plane(plane, asked.case.orientation)
        if not mask.any():
            # "None of" needs more than one slice.
            where = (
                f"did not outline {label.name} on the 1 slice"
                if len(slices) == 1
                else f"outlined {label.name} on none of the {len(slices)} slices"
            )
            raise DomainError(f"{hosted.name} {where} it was shown. {NO_MASK}")
        return mask, []


class FirstAnnotations:
    def __init__(self, store: Store, artifacts: Artifacts, models: Models):
        self.store, self.artifacts, self.models = store, artifacts, models

    def run(self, planned: FirstPlan, job_id: str, result: dict[str, JsonValue]) -> Run:
        """The tally of one job. Every image of every case is counted in it."""
        return Run(
            self.store, job_id, planned.preview, str(parse_config(planned.locator).model), result
        )

    def annotator(self, planned: FirstPlan, project: Project) -> FirstAnnotator:
        if planned.segmenter is None:
            return OutlineSlices(self.models, project, planned)
        return LocateThenSegment(self.models, planned)

    def proposal(
        self, planned: FirstPlan, project: Project, asset: Asset, run: Run, context: JobContext
    ) -> Proposal:
        """One case of a confirmed plan as a proposal that is not stored yet."""
        if planned.locator.provider not in self.models.locators:
            raise DomainError(NOT_HOSTED)
        asked = Asked(
            run,
            self.models.locators[planned.locator.provider],
            planned,
            project.structure_guide.get(planned.label.id, ""),
            asset,
            Shown(self.artifacts.array(asset.image_key), asset.affine),
            context,
        )
        mask, prompted = self.annotator(planned, project).annotate(asked)
        drawn_by = planned.segmenter or planned.locator
        return Proposal(
            project_id=asset.project_id,
            asset_id=asset.id,
            base_revision=asset.revision,
            # The model that produced the pixels. The record names the hosted one.
            model_ids=[drawn_by.id],
            label_ids=[planned.label.id],
            mask_key=self.artifacts.put_array(mask),
            # The text that went with the label's name.
            prompt=asked.guide,
            first=FirstAnnotationRecord(
                method=planned.request.method,
                locator_id=planned.locator.id,
                locator=planned.locator.name,
                destination=planned.preview.destination,
                sent=asked.sent,
                prompted=prompted,
            ),
        )
