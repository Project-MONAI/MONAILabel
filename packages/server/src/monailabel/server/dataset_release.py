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

"""Check the current accepted references before packaging a reviewed dataset."""

import hashlib
import json
from collections import Counter, defaultdict

from monailabel.core.models import Annotation, Contract, Project, ReviewDecision, Split
from monailabel.core.review_units import ReviewUnit, UnitAnnotation
from monailabel.server.evaluation_sets import components, reserved
from monailabel.server.learning_data.cases import cases
from monailabel.server.storage import Session


class Release(Contract):
    fingerprint: str
    asset_ids: list[str]
    groups: int
    references: int
    scoped_samples: int
    structures: dict[int, int]
    excluded: dict[str, int]
    provenance: dict[str, int]
    protocol_version: int
    synthetic: bool


def release(session: Session, project: Project) -> Release:
    """Recompute inside the export guard so an old preview cannot silently change contents."""
    decisions = {d.annotation_id: d for d in session.list(ReviewDecision, project.id)}
    units: dict[str, list[ReviewUnit]] = defaultdict(list)
    for unit in session.list(ReviewUnit, project.id):
        units[unit.asset_id].append(unit)
    held_groups, held_keys = reserved(session, project.id)
    excluded: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    coverage: Counter[int] = Counter({label.id: 0 for label in project.labels if label.id})
    groups = set()
    records = []
    included = []
    scoped = 0
    seen = set()
    for group, related in components(cases(session, project.id)).items():
        if any(
            a.split == Split.VALIDATION or a.group_id in held_groups or a.image_key in held_keys
            for a in related
        ):
            excluded["Reserved for evaluation"] += len(related)
            continue
        for case in related:
            current = units.get(case.id, [])
            ids = [u.annotation_id for u in current] if current else [case.annotation_id]
            if not all(ids):
                excluded["Missing submission"] += 1
                continue
            reviews = [decisions.get(k) for k in ids if k]
            if any(d and d.verdict == "changes_requested" for d in reviews):
                excluded["Changes requested"] += 1
                continue
            if any(not d or d.verdict != "accepted" for d in reviews):
                excluded["Awaiting review"] += 1
                continue
            if not current and case.source.kind == "video":
                excluded["Missing frame review"] += 1
                continue
            refs: list[Annotation | UnitAnnotation] = []
            if current:
                refs.extend(session.get(UnitAnnotation, k) for k in ids if k)
            elif case.annotation_id:
                whole = session.get(Annotation, case.annotation_id)
                if whole.regions:
                    excluded["Missing region review"] += 1
                    continue
                if whole.uncertain_labels:
                    excluded["Unresolved uncertainty"] += 1
                    continue
                refs.append(whole)
            if not refs or any(not coverage.keys() & set(ref.covered_labels) for ref in refs):
                excluded["No current foreground coverage"] += 1
                continue
            if case.image_key in seen:
                excluded["Duplicate source"] += 1
                continue
            seen.add(case.image_key)
            included.append(case.id)
            groups.add(group)
            scoped += int(bool(current))
            for ref, decision in zip(refs, reviews, strict=True):
                assert decision
                coverage.update(coverage.keys() & set(ref.covered_labels))
                if isinstance(ref, UnitAnnotation):
                    source = "Reviewed region or frame range"
                elif ref.consensus_id:
                    source = "Consensus"
                elif ref.restored_from:
                    source = "Restored revision"
                elif ref.proposal_id:
                    source = "Linked model proposal"
                else:
                    source = "No recorded proposal"
                sources[source] += 1
                records.append(
                    (
                        case.id,
                        case.group_id,
                        case.source.name,
                        case.source.revision,
                        case.image_key,
                        ref.id,
                        decision.id,
                    )
                )
    identity = [
        project.id,
        project.version,
        project.protocol_version,
        [label.model_dump() for label in project.labels],
        sorted(records),
        dict(excluded),
    ]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return Release(
        fingerprint=fingerprint,
        asset_ids=included,
        groups=len(groups),
        references=len(records),
        scoped_samples=scoped,
        structures=dict(coverage),
        excluded=dict(excluded),
        provenance=dict(sources),
        protocol_version=project.protocol_version,
        synthetic=project.is_demo,
    )


def dataset_card(report: Release) -> str:
    lines = [
        "# Reviewed dataset",
        "",
        f"Release `{report.fingerprint}`",
        "",
        f"Annotation protocol version {report.protocol_version}.",
        "",
    ]
    if report.synthetic:
        lines += ["Synthetic practice data.", ""]
    lines += [
        f"Includes {len(report.asset_ids)} samples in {report.groups} source groups "
        f"and {report.references} accepted references.",
        "",
        "Coverage is limited to reviewed regions or frame ranges for "
        f"{report.scoped_samples} samples. See `manifest.json` for source geometry, "
        "review decisions, class names, scope, revisions and file checksums.",
        "",
        "## References by label ID",
        "",
        "Counts indicate reviewed coverage. A covered structure may be absent.",
        "",
    ]
    lines.extend(f"- Label {key} — {n}" for key, n in sorted(report.structures.items()))
    lines += ["", "## Recorded annotation sources", ""]
    lines.extend(f"- {key} — {n}" for key, n in report.provenance.items())
    lines += ["", "## Excluded samples", ""]
    lines.extend([f"- {key} — {n}" for key, n in report.excluded.items()] or ["None."])
    lines += [
        "",
        "## Use and limitations",
        "",
        "This export preserves original images and metadata. Check identifiers, "
        "consent, licensing and intended use before sharing. A review decision does "
        "not establish that a dataset is safe to publish. Independent evaluation "
        "sets are excluded. Preserve patient groups and apply each model's own split "
        "when training.",
        "",
    ]
    return "\n".join(lines)
