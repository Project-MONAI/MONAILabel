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
from monailabel.core.models import Annotation, Asset, Project, Proposal, ReviewDecision
from monailabel.core.ports import Mask
from monailabel.server.storage import Artifacts, Session


def check_labels(metadata: Inspection, names: dict[int, str], mask: Mask) -> None:
    """Refuse answers that the mask contradicts, naming each label that disagrees."""
    labels = [*metadata.present, *metadata.absent, *metadata.uncertain]
    if not set(labels) <= names.keys() or len(labels) != len(set(labels)):
        raise DomainError("Choose one status for each label of the project.")
    if not metadata.present and not metadata.absent:
        raise DomainError("Inspect at least one label or explicitly confirm its absence.")
    counts = label_counts(mask)
    wrong = [
        f'"{names[i]}" is marked present, but the mask has none of it.'
        for i in metadata.present
        if not counts[i]
    ] + [
        f'"{names[i]}" is marked absent, but the mask contains it.'
        for i in metadata.absent
        if counts[i]
    ]
    if wrong:
        raise Conflict(" ".join(wrong[:3]) + " Recheck which labels are present or absent.")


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
    labels = session.get(Project, asset.project_id).labels
    check_labels(metadata, {label.id: label.name for label in labels if label.id in ids}, mask)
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
            raise DomainError("Reconcile every label in the original reading protocol.")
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
    # What a person changed is measured whichever models made the mask. Only a mask of
    # one model is counted against that model: a mask that a second model corrected
    # belongs to neither alone.
    if proposal and proposal.model_ids and not proposal.image_region:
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
            model_id=proposal.model_ids[0]
            if proposal and changes and len(proposal.model_ids) == 1
            else None,
            proposal_id=proposal.id if proposal else None,
            changes=changes,
            edits=edits,
            active_seconds=seconds,
        )
    )
