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

"""Whole-case acquisition scores. Prediction differences are signals for review, not accuracy."""

import math
import random
from collections import Counter

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]
from scipy.stats import rankdata  # type: ignore[import-untyped]

from monailabel.core.models import Asset, SelectionRequest, WorkItem
from monailabel.core.ports import Image, Mask

Vector = NDArray[np.float64]
FEATURE_METHODS = {"representative", "cold_start", "hybrid", "cost"}
PAIR_METHODS = {"disagreement", "target", "hybrid", "cost"}


def descriptor(image: Image) -> tuple[Vector, float]:
    """Small fixed grid of local means and a two-scale reconstruction residual."""
    shape = image.shape[:-1]
    indices = [np.linspace(0, n - 1, 16, dtype=int) for n in shape]
    grid = image[np.ix_(*indices)].astype(np.float64).mean(axis=-1)
    if grid.ndim == 2:
        grid = np.repeat(grid[..., None], 16, axis=-1)
    lo, hi = np.percentile(grid, (1, 99))
    grid = np.clip((grid - lo) / max(hi - lo, 1e-8), 0, 1)
    blocks = grid.reshape(4, 4, 4, 4, 4, 4)
    means = blocks.mean(axis=(1, 3, 5), keepdims=True)
    error = float(np.mean((blocks - means) ** 2))
    features = means.ravel()
    return features / max(float(np.linalg.norm(features)), 1e-8), error


def disagreement(
    asset: Asset, first: Mask, second: Mask, labels: dict[int, str], *, whole: bool = False
) -> WorkItem:
    """Report the most divergent structure and its highest-difference source K plane."""
    worst = -1.0
    target = index = None
    reason = "Neither mask detected the selected structures. Check for a shared miss."
    for label, name in labels.items():
        left, right = first == label, second == label
        a, b = int(np.count_nonzero(left)), int(np.count_nonzero(right))
        if not a + b:
            continue
        difference = left ^ right
        score = int(np.count_nonzero(difference)) / (a + b)
        if score > worst:
            target, worst = label, score
            reason = (
                f"{name} appears in only one mask"
                if not min(a, b)
                else f"{name} · {score:.1%} Dice disagreement"
            )
            if difference.ndim == 3 and score:
                index = int(np.count_nonzero(difference, axis=(0, 1)).argmax())
    if whole:
        worst = float(np.mean(first != second))
        reason = f"{worst:.2%} of all source pixels or voxels differ"
    return WorkItem(
        asset_id=asset.id,
        revision=asset.revision,
        score=max(0.0, worst),
        disagreement=worst if worst >= 0 else None,
        label_id=target,
        slice_index=index,
        reason=reason,
    )


def normalize(values: Vector) -> Vector:
    spread = float(np.ptp(values))
    return (values - values.min()) / spread if spread > 1e-10 else np.ones_like(values)


def cluster_scores(features: Vector, errors: Vector, budget: int, cold: bool) -> Vector:
    """Local density with CSCS pacing on fixed image descriptors."""
    k = min(21, len(features))
    if k < 2:
        return np.ones(len(features))
    distances = cKDTree(features).query(features, k=k)[0][:, 1:].mean(axis=1)
    typicality = normalize(1 / (distances + 1e-6))
    if not cold:
        return typicality
    difficulty = normalize(errors)
    correlation = (
        float(np.corrcoef(rankdata(typicality), rankdata(difficulty))[0, 1])
        if min(np.ptp(difficulty), np.ptp(typicality)) > 0
        else 0.0
    )
    effective = budget / math.sqrt(len(features))
    weight = 0.5 + correlation / 4 * effective / (1 + effective)
    return (typicality + 0.01) ** (1 - weight) * (difficulty + 0.01) ** weight


def estimate_time(asset: Asset, timings: list[tuple[Asset, int]]) -> int | None:
    """Median of the nearest observed workload sizes, never a guess from missing time."""
    same = [
        (abs(math.log(math.prod(a.spatial_shape) / math.prod(asset.spatial_shape))), t)
        for a, t in timings
        if a.kind == asset.kind
    ]
    if len(same) < 3:
        return None
    # Include equal-size neighbors at the cutoff. Sorting (distance, time) pairs
    # and taking five would favor fast corrections on uniform image grids.
    cutoff = sorted(distance for distance, _ in same)[min(4, len(same) - 1)]
    return int(np.median([time for distance, time in same if distance <= cutoff]))


def choose(
    options: SelectionRequest,
    items: list[WorkItem],
    groups: dict[str, str],
    vectors: list[tuple[Vector, float]],
) -> list[WorkItem]:
    """Greedy coverage with a group constraint and linear memory in pool size."""
    if not items:
        return []
    method = options.strategy
    budget = min(options.limit, len(set(groups.values())))
    scores = np.array([r.score for r in items], dtype=float)
    diversity = np.zeros(len(items))
    reasons = [r.reason for r in items]
    if vectors:
        features = np.stack([f for f, _ in vectors])
        if method in {"cold_start", "representative"}:
            scores = cluster_scores(
                features, np.array([e for _, e in vectors]), budget, method == "cold_start"
            )
            reasons = [
                "Typical appearance and image detail"
                if method == "cold_start"
                else "Representative appearance"
            ] * len(items)
        if method == "cost":
            observed = [r.estimated_seconds for r in items if r.estimated_seconds]
            if observed:
                median = float(np.median(observed))
                # Bound the penalty so difficult and rare cases are still competitive.
                scores *= np.clip(
                    [math.sqrt(median / (r.estimated_seconds or median)) for r in items], 0.5, 2.0
                )
            else:
                reasons = [r + " · too few timed corrections for a cost estimate" for r in reasons]
    selected: list[WorkItem] = []
    unused = set(range(len(items)))
    while unused and len(selected) < budget:
        combined = scores
        if selected and vectors:
            weight = 0.65 if method in {"representative", "cold_start"} else 0.35
            combined = (1 - weight) * scores + weight * diversity
        i = max(unused, key=lambda j: (float(combined[j]), -j))
        item = items[i]
        detail = float(diversity[i]) if selected and vectors else None
        selected.append(
            item.model_copy(
                update={"score": float(combined[i]), "reason": reasons[i], "diversity": detail}
            )
        )
        unused = {j for j in unused if groups[items[j].asset_id] != groups[item.asset_id]}
        if vectors:
            distance = np.clip(1 - features @ features[i], 0, 1)
            diversity = distance if len(selected) == 1 else np.minimum(distance, diversity)
    return selected


def scheduled_entropy(
    options: SelectionRequest,
    items: list[WorkItem],
    groups: dict[str, str],
    scores: list[dict[int, tuple[float, int | None]]],
    accepted: int,
    names: dict[int, str],
) -> list[WorkItem]:
    """Class-stratified power sampling of case-level peak regional entropy."""
    rng = random.Random(options.seed)
    scale = len(items) / max(1, accepted + len(items))
    queues = {
        label: sorted(
            (
                (
                    math.log(max(values[label][0], 1e-12))
                    - scale * math.log(-math.log(max(rng.random(), 1e-12))),
                    i,
                )
                for i, values in enumerate(scores)
                if label in values
            ),
            reverse=False,
        )
        for label in [0, *names]
    }
    counts: Counter[int] = Counter()
    used: set[str] = set()
    result: list[WorkItem] = []
    while queues and len(result) < options.limit:
        for label, queue in list(queues.items()):
            while queue and groups[items[queue[-1][1]].asset_id] in used:
                queue.pop()
            if not queue:
                del queues[label]
        if not queues:
            break
        classes = [k for k in queues if k]
        label = (
            max(classes, key=lambda k: (-counts[k], queues[k][-1][0]))
            if classes and (len(result) % 3 != 2 or 0 not in queues)
            else 0
        )
        _, i = queues[label].pop()
        score, plane = scores[i][label]
        item = items[i]
        result.append(
            item.model_copy(
                update={
                    "score": score,
                    "label_id": label or None,
                    "slice_index": plane,
                    "reason": f"{names.get(label, 'All classes')} · regional entropy {score:.3f}",
                }
            )
        )
        counts[label] += 1
        used.add(groups[item.asset_id])
    return result
