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

"""Verify what a human inspected, independently of the pixels currently visible."""

import numpy as np

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.geometry import label_counts
from monailabel.core.inspection import (
    Correction,
    IndependentReading,
    Inspection,
    ReadingPair,
)
from monailabel.core.models import Annotation, Asset, Proposal, ReviewDecision
from monailabel.core.ports import Mask
from monailabel.server.storage import Artifacts, Session


def check_labels(metadata: Inspection, ids: set[int], mask: Mask) -> None:
    labels = [*metadata.present, *metadata.absent, *metadata.uncertain]
    if not set(labels) <= ids or len(labels) != len(set(labels)):
        raise DomainError("Choose one status per project structure.")
    if not metadata.present and not metadata.absent:
        raise DomainError("Inspect at least one structure or explicitly confirm its absence.")
    counts = label_counts(mask)
    if any(not counts[i] for i in metadata.present) or any(counts[i] for i in metadata.absent):
        raise Conflict("The mask changed. Recheck which structures are present or absent.")


def open_pair(session: Session, asset: Asset) -> ReadingPair | None:
    return next(
        (
            p
            for p in session.list(ReadingPair, asset.project_id)
            if p.asset_id == asset.id
            and p.base_revision == asset.revision
            and not p.annotation_id
            and not p.cancelled
        ),
        None,
    )


def check_submission(
    session: Session,
    asset: Asset,
    metadata: Inspection | None,
    ids: set[int],
    mask: Mask,
) -> ReadingPair | None:
    pair = open_pair(session, asset)
    if pair and (not metadata or pair.id != metadata.pair_id):
        raise Conflict("Independent readings are in progress. Reconcile them before submitting.")
    if not metadata:
        return None
    check_labels(metadata, ids, mask)
    if metadata.pair_id:
        if metadata.accept or metadata.proposal_id:
            raise DomainError("Submit the consensus for separate review without a model proposal.")
        if (
            not pair
            or len(
                [
                    r
                    for r in session.list(IndependentReading, asset.project_id)
                    if r.pair_id == pair.id
                ]
            )
            != 2
        ):
            raise Conflict("Both readers must submit before reconciliation.")
        if set(pair.labels) != ids - {0} or set(metadata.present + metadata.absent) != set(
            pair.labels
        ):
            raise DomainError("Reconcile every structure in the original reading protocol.")
    if metadata.accept:
        last = next(
            (
                d.id
                for d in reversed(session.list(ReviewDecision, asset.project_id))
                if d.annotation_id == asset.annotation_id
            ),
            None,
        )
        if metadata.decision_id != last:
            raise Conflict("The review decision changed. Reload before accepting.")
    return pair


def save_effort(
    session: Session,
    artifacts: Artifacts,
    annotation: Annotation,
    metadata: Inspection,
    proposal: Proposal | None,
    mask: Mask,
    previous: Annotation | None,
) -> None:
    seconds, edits = metadata.active_seconds, metadata.edits
    if previous and not proposal:
        # A reviewer may have corrected the submitted pixels before accepting.
        # Retain the original baseline through this single review transition.
        prior = next(
            (
                r
                for r in session.list(Correction, annotation.project_id)
                if r.annotation_id == previous.id
            ),
            None,
        )
        if prior:
            seconds += prior.active_seconds
            edits += prior.edits
        if previous.proposal_id:
            proposal = session.get(Proposal, previous.proposal_id)
    changes: dict[int, tuple[int, int]] = {}
    if proposal and len(proposal.model_ids) == 1 and not proposal.image_region:
        predicted = artifacts.array(proposal.mask_key)
        if proposal.slice:
            predicted = np.take(predicted, proposal.slice.index, axis=proposal.slice.axis)
            mask = np.take(mask, proposal.slice.index, axis=proposal.slice.axis)
        for label in set(proposal.label_ids).intersection(annotation.covered_labels) - {0}:
            a, b = predicted == label, mask == label
            changes[label] = (
                int(np.count_nonzero(a ^ b)),
                int(np.count_nonzero(a | b)),
            )
    session.insert(
        Correction(
            project_id=annotation.project_id,
            asset_id=annotation.asset_id,
            annotation_id=annotation.id,
            model_id=proposal.model_ids[0] if proposal and changes else None,
            proposal_id=proposal.id if proposal else None,
            changes=changes,
            edits=edits,
            active_seconds=seconds,
        )
    )
