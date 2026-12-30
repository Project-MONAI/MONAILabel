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

"""Stored evaluations as they are read.

A model's Dice on a case whose scored mask began as a mask of that model is agreement with
itself, however a person changed the mask afterwards. So each side of an evaluation is
read on the other cases. This is the reading that New label makes of its own comparisons,
with the same account of where a mask began, and the evaluation stays as it was stored.
"""

from collections.abc import Iterable

from monailabel.core.evaluation import EvaluationReading, ScoreReading
from monailabel.core.inspection import Correction
from monailabel.core.label_agent import LabelModelFloor, LabelWork
from monailabel.core.models import Annotation, Evaluation, ModelRecord, Proposal
from monailabel.server.storage import Session

Origins = dict[int, dict[tuple[str, int], frozenset[str]]]


def began_as(
    session: Session,
    project_id: str,
    label_id: int,
    wanted: Iterable[tuple[str, int]],
    known: Iterable[Annotation],
    proposals: dict[str, Proposal],
) -> dict[tuple[str, int], frozenset[str]]:
    """The models whose generated mask of a label each revision of a case began as.

    A revision began as a generated mask when that mask was submitted, as it was or after
    a person changed it, and so did every later revision that a person made from it in a
    viewer or by restoring it. However much was changed, the revision stays closer to the
    model that drew first than to any other, so that model's Dice on it is agreement
    with itself. A revision that came in another way, such as an imported mask, begins
    anew. A mask that a local model drew again after a check began as the one it was
    drawn from as well.
    """
    revisions = {(a.asset_id, a.revision): a for a in known}
    every: dict[str, Annotation] = {}
    changed: set[str] = set()
    listed = False

    def stored() -> dict[str, Annotation]:
        # Earlier revisions are read only when a case was changed after its mask was sent.
        if not every:
            every.update({a.id: a for a in session.list(Annotation, project_id)})
            revisions.update({(a.asset_id, a.revision): a for a in every.values()})
        return every

    def by_a_person(annotation: Annotation) -> bool:
        """Whether a person made this revision from the one before: such a revision has
        its time and edits kept, or is a reviewer's correction."""
        nonlocal listed
        if not listed:
            listed = True
            changed.update(c.annotation_id for c in session.list(Correction, project_id))
        return annotation.id in changed

    def makers(proposal: Proposal) -> frozenset[str]:
        found, seen = set(proposal.model_ids), {proposal.id}
        while proposal.corrected_from in proposals and proposal.corrected_from not in seen:
            proposal = proposals[proposal.corrected_from]
            seen.add(proposal.id)
            found.update(proposal.model_ids)
        return frozenset(found)

    def origin(annotation: Annotation | None) -> frozenset[str]:
        seen: set[str] = set()
        while annotation is not None and annotation.id not in seen:
            seen.add(annotation.id)
            proposal = proposals.get(annotation.proposal_id or "")
            if (
                proposal is not None
                and label_id in proposal.label_ids
                and proposal.slice is None
                and proposal.image_region is None
            ):
                return makers(proposal)
            if annotation.restored_from:
                annotation = stored().get(annotation.restored_from)
            elif annotation.revision <= 1:
                break
            elif proposal is not None or by_a_person(annotation):
                # A generated mask of other labels or of one slice, and a person's
                # changes, leave the rest of the label as the revision before had it.
                stored()
                annotation = revisions.get((annotation.asset_id, annotation.revision - 1))
            else:
                break
        return frozenset()

    result: dict[tuple[str, int], frozenset[str]] = {}
    for key in wanted:
        if key not in result:
            if key not in revisions:
                stored()
            result[key] = origin(revisions.get(key))
    return result


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _own(
    evaluation: Evaluation, began: dict[tuple[str, int], frozenset[str]], models: frozenset[str]
) -> set[int]:
    """The cases, by their place, whose scored mask of a label began as a mask of `models`."""
    return {
        index
        for index, case in enumerate(evaluation.cases)
        if models & began.get((case.asset_id, case.revision), frozenset())
    }


def read(
    evaluation: Evaluation, origins: Origins, candidate: frozenset[str], baseline: frozenset[str]
) -> EvaluationReading:
    """One evaluation, given where each scored mask of each label began.

    `candidate` and `baseline` are the models whose masks count as each side's own: the
    model, and for a trained model every version of its training setup. A case that is
    left out for the candidate is no part of the comparison, so the baseline is not read
    on it either. A Dice on some of the cases is the mean of each of those cases' own
    Dice, which an evaluation keeps for a case as a whole: where it scored several
    labels, no label's Dice can be read on a part of the cases.
    """
    labels = list(evaluation.candidate.per_class)
    whole = len(labels) == 1
    count = len(evaluation.cases) or len(set(evaluation.validation_assets))
    ours: dict[int, ScoreReading] = {}
    theirs: dict[int, ScoreReading] = {}
    left_out: set[int] = set()
    baseline_own: set[int] = set()
    for label in labels:
        began = origins.get(label, {})
        skip = _own(evaluation, began, candidate)
        left_out |= skip
        if skip:
            kept = [c for i, c in enumerate(evaluation.cases) if i not in skip]
            measured = [c.candidate_dice for c in kept if c.candidate_dice is not None]
            ours[label] = ScoreReading(
                dice=_mean(measured) if whole else None, cases=len(kept), own=len(skip)
            )
        else:
            ours[label] = ScoreReading(dice=evaluation.candidate.per_class[label], cases=count)
        if label not in evaluation.baseline.per_class:
            continue
        begun = _own(evaluation, began, baseline) - skip
        baseline_own |= begun
        if begun or skip:
            others = [
                c.baseline_dice
                for i, c in enumerate(evaluation.cases)
                if i not in begun
                and i not in skip
                and c.candidate_dice is not None
                and c.baseline_dice is not None
            ]
            theirs[label] = ScoreReading(
                dice=_mean(others) if whole else None, cases=len(others), own=len(begun)
            )
        else:
            theirs[label] = ScoreReading(dice=evaluation.baseline.per_class[label], cases=count)

    def mean(side: dict[int, ScoreReading], stored: float) -> float | None:
        if all(score.cases == count and not score.own for score in side.values()):
            return stored
        return _mean([score.dice for score in side.values() if score.dice is not None])

    # A case's own Dice is of the case as a whole, so a case counts here only where no
    # label's scored mask began as the candidate's.
    each = [
        c.candidate_dice
        for i, c in enumerate(evaluation.cases)
        if i not in left_out and c.candidate_dice is not None
    ]
    return EvaluationReading(
        evaluation_id=evaluation.id,
        cases=count,
        candidate=ours,
        baseline=theirs,
        candidate_mean=mean(ours, evaluation.candidate.mean_dice),
        baseline_mean=mean(theirs, evaluation.baseline.mean_dice),
        candidate_lowest=min(each, default=None),
        candidate_excluded=sorted(left_out),
        baseline_excluded=sorted(left_out | baseline_own),
    )


def readings(
    session: Session, project_id: str, evaluations: list[Evaluation] | None = None
) -> list[EvaluationReading]:
    """Every evaluation of a project as it is read, in the order they are listed."""
    if evaluations is None:
        evaluations = session.list(Evaluation, project_id)
    if not evaluations:
        return []
    models = {m.id: m for m in session.list(ModelRecord, project_id)}

    def family(model_id: str) -> frozenset[str]:
        model = models.get(model_id)
        if model is None or not model.learner_id:
            return frozenset({model_id})
        return frozenset(
            {model_id, *(m.id for m in models.values() if m.learner_id == model.learner_id)}
        )

    proposals = {p.id: p for p in session.list(Proposal, project_id)}
    origins: Origins = {}
    for label in sorted({label for e in evaluations for label in e.candidate.per_class}):
        origins[label] = began_as(
            session,
            project_id,
            label,
            [
                (c.asset_id, c.revision)
                for e in evaluations
                if label in e.candidate.per_class
                for c in e.cases
            ],
            [],
            proposals,
        )
    floors = {
        (floor.id, floor.label_id): floor.case_floor
        for floor in session.list(LabelModelFloor, project_id)
    } | {
        (work.learner_id, work.label_id): work.case_floor
        for work in session.list(LabelWork, project_id)
        if work.learner_id and work.case_floor
    }
    result = []
    for e in evaluations:
        reading = read(e, origins, family(e.candidate_id), family(e.baseline_id))
        candidate = models.get(e.candidate_id)
        for label in e.eligible_labels:
            # The stored pass used every reference. A partial reading is useful
            # for inspection but does not establish a win on independent masks.
            if reading.candidate[label].own or reading.baseline[label].own:
                reading.promotion_blockers[label] = (
                    "A reference began as a mask of one of the compared models. "
                    "Compare on independent references before promoting."
                )
                continue
            if not candidate or not candidate.learner_id:
                continue
            floor = floors.get((candidate.learner_id, label))
            if not floor:
                continue
            # A case score combines all labels and cannot prove one label passed.
            if len(e.candidate.per_class) != 1 or not e.cases:
                reading.promotion_blockers[label] = (
                    "New label requires per-case scores. Compare this label on its own."
                )
            elif reading.candidate_lowest is not None and reading.candidate_lowest < floor:
                reading.promotion_blockers[label] = (
                    f"The lowest held-out Dice ({reading.candidate_lowest:.3f}) is below "
                    f"the New label requirement ({floor:.3f})."
                )
        result.append(reading)
    return result
