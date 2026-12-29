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

"""A vision model's advice on generated masks, one label and one picture at a time.

Advice is for a person. It is never a review decision and it changes no mask. When a
person asks for it, a local model draws again the slices that the advice flags; what it
draws is a new generated mask for a person, and it is never a review decision either.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from monailabel.core.errors import DomainError
from monailabel.core.models import Contract

Verdict = Literal["looks_right", "needs_correction", "cannot_tell"]
Issue = Literal["leak", "missing_part", "shifted", "not_annotated", "absent_here", "other"]
# Which pictures of a mask are checked: a few per label, or every slice that has the label.
SliceChoice = Literal["few", "every"]
# Every issue can be named once.
ISSUE_LIMIT = 6
NOTE_LIMIT = 400
OUTLINE_LIMIT = 8
POINT_LIMIT = 512


class Outline(Contract):
    """One closed polygon: (column, row) corners in pixels of the picture that was checked."""

    points: list[tuple[float, float]] = Field(min_length=3, max_length=POINT_LIMIT)


class SliceAdvice(Contract):
    """What a reviewer says about one outlined picture of a mask."""

    verdict: Verdict
    issues: list[Issue] = Field(default_factory=list, max_length=ISSUE_LIMIT)
    note: str = Field(default="", max_length=NOTE_LIMIT)
    # Why there is no judgement, in this application's words and never the model's.
    reason: str = Field(default="", max_length=200)
    # Whether the reviewer sees the label on this picture. None without a judgement.
    visible: bool | None = None
    # The label as the reviewer would draw it on a picture that needs correction. It is a
    # proposal for a later correction and, like the rest of the advice, changes nothing.
    corrected_outline: list[Outline] = Field(default_factory=list, max_length=OUTLINE_LIMIT)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.verdict == "looks_right" and self.issues:
            raise ValueError("A picture that looks right has no issues.")
        if len(set(self.issues)) != len(self.issues):
            raise ValueError("Name each issue once.")
        if self.reason and self.verdict != "cannot_tell":
            raise ValueError("Only an answer without a judgement carries a reason.")
        if self.verdict == "cannot_tell" and self.visible is not None:
            raise ValueError("An answer without a judgement says nothing about the label.")
        if self.corrected_outline and (self.verdict != "needs_correction" or not self.visible):
            raise ValueError("Only a visible label that needs correction is drawn again.")
        return self


class Unanswered(DomainError):
    """A reviewer's service gave no answer about one picture.

    `lasting` says that the next picture would fail the same way, as a refused credential
    does and a timeout does not.
    """

    def __init__(self, message: str, *, lasting: bool):
        super().__init__(message, code="provider_error", status=502)
        self.lasting = lasting


# What became of a flagged slice that a local model was asked to correct. A slice is
# changed only when the reviewer passed the new drawing in a second look.
CorrectionOutcome = Literal["corrected", "removed", "kept"]


class SliceCorrection(Contract):
    """The correction tried on one flagged slice of a generated mask."""

    # `corrected`: drawn again by the local model. `removed`: the label was taken off a
    # slice where the reviewer does not see it. `kept`: the slice stays as it was.
    outcome: CorrectionOutcome
    # Why the slice stays as it was, in this application's words.
    reason: str = Field(default="", max_length=200)
    # The box the local model was prompted with, around the reviewer's corrected outline:
    # inclusive source row/column corners. The outline itself is not kept.
    box: list[list[int]] | None = Field(default=None, min_length=2, max_length=2)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if bool(self.reason) != (self.outcome == "kept"):
            raise ValueError("A slice that stays as it was says why, and only such a slice.")
        if self.outcome == "corrected" and self.box is None:
            raise ValueError("A slice is drawn again from a box.")
        return self


class CheckedSlice(SliceAdvice):
    """Advice on one picture of a mask: which label, and where in the case."""

    label_id: int = Field(ge=1, le=255)
    # Zero-based source K slice of a volume; None for a 2D image.
    index: int | None = Field(default=None, ge=0)
    # Only on a flagged slice that a correction could change: what became of it, or why
    # it was left for a person.
    correction: SliceCorrection | None = None


class MaskCheckRequest(Contract):
    proposal_ids: list[str] = Field(min_length=1, max_length=100)
    model_id: str | None = None
    slices: SliceChoice = "few"
    # The local model that draws flagged slices again. Without one the check is advice
    # only and changes nothing.
    correct_with: str | None = None


class LocalModel(Contract):
    model_id: str
    name: str


class MaskCheckPlan(Contract):
    """What a check would send, stated before anything leaves the server."""

    fingerprint: str
    cases: int
    # One request per slice, with one image: the plain picture beside the outlined one.
    slices: int
    # The most images that can leave: every slice once, and every slice that a correction
    # may change once more for its second look.
    images: int
    labels: list[str]
    model_id: str
    model: str
    destination: str
    remote: bool
    # Selected masks whose labels are empty: nothing of them is sent.
    empty: int = 0
    # The project's local models that could correct what is flagged on these masks, and
    # the sentence that says what is needed when there is none.
    correctors: list[LocalModel] = Field(default_factory=list)
    no_corrector: str = ""
    # The local model that will correct flagged slices, when the request names one.
    corrector_id: str | None = None
    corrector: str | None = None
    # Slices that can be sent a second time. The ends of a label are not among them.
    second: int = 0


class RunMaskCheck(Contract):
    request: MaskCheckRequest
    fingerprint: str = Field(pattern="^[a-f0-9]{64}$")
    allow_remote: bool = False
