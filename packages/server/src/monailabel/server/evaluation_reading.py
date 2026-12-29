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

from monailabel.core.evaluation import EvaluationReading, ScoreReading
from monailabel.core.models import Evaluation, ModelRecord, Proposal
from monailabel.server.label_agent import began_as
from monailabel.server.storage import Session

Origins = dict[int, dict[tuple[str, int], frozenset[str]]]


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
    )


def readings(session: Session, project_id: str) -> list[EvaluationReading]:
    """Every evaluation of a project as it is read, in the order they are listed."""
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
    return [read(e, origins, family(e.candidate_id), family(e.baseline_id)) for e in evaluations]
