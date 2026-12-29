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

"""Project labels with stable, never-reused identities for explicit targets."""

from monailabel.core.colors import default_color, normalize
from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import (
    Annotation,
    Asset,
    Label,
    LabelColorsUpdate,
    LabelCreate,
    LabelUse,
    ModelRecord,
    Project,
    ReviewDecision,
)
from monailabel.core.review_units import ReviewUnit, UnitAnnotation
from monailabel.server.models import Models
from monailabel.server.storage import Store


def imported_labels(project: Project, names: dict[int, str]) -> tuple[Project, dict[int, int]]:
    """Map external label values by structure name without changing existing identities."""
    normalized = [normalize(name) for name in names.values()]
    if len(set(normalized)) != len(normalized):
        raise DomainError("Dataset contains ambiguous label names.")
    labels = list(project.labels)
    by_name = {normalize(label.name): label.id for label in labels}
    mapping = {}
    for original, name in names.items():
        clean = normalize(name)
        if clean in by_name and by_name[clean] == 0:
            raise DomainError("A foreground label cannot be named as the background is.")
        if clean not in by_name:
            identifier = max(project.label_id_high_watermark, max(label.id for label in labels)) + 1
            if len(labels) >= 32:
                raise DomainError(
                    "This import would exceed the project's 31 foreground label limit."
                )
            if identifier > 255:
                # Deleted structures keep their IDs so old masks never change meaning.
                raise DomainError(
                    "This project has no unused label IDs left; IDs of deleted labels "
                    "are never reused. Import into a new project."
                )
            labels.append(Label(id=identifier, name=clean.capitalize()))
            by_name[clean] = identifier
        mapping[original] = by_name[clean]
    if labels != project.labels:
        project = project.model_copy(
            update={
                "labels": labels,
                "version": project.version + 1,
                "label_id_high_watermark": max(
                    project.label_id_high_watermark, max(label.id for label in labels)
                ),
            }
        )
    return project, mapping


def prompt_model(store: Store, project: Project, identifier: str | None) -> str | None:
    if identifier:
        return identifier
    if project.annotation_model_id:
        return project.annotation_model_id
    defaults = set(project.defaults.values())
    if len(defaults) == 1:
        return defaults.pop()
    if not defaults:
        models = [
            m
            for m in store.list(ModelRecord, project.id)
            if not m.archived and Models.promptable(m)
        ]
        if len(models) == 1:
            return models[0].id
    return None


def label_names(names: list[str]) -> list[str]:
    """Names as given, each once. "kidney_left" and "Kidney left" are one name."""
    unique: dict[str, str] = {}
    for name in names:
        clean = name.strip()
        if not clean or len(clean) > 80:
            raise DomainError("A label name has 1 to 80 characters.")
        # Match as imports, colors and cleanup do: "kidney_left" is "Kidney left".
        unique.setdefault(normalize(clean), clean)
    return list(unique.values())


def with_labels(project: Project, names: list[str]) -> tuple[Project, list[int], list[str]]:
    """The project as it would be with a label for every name, and nothing saved.

    Returns it with the label IDs of `names`, in their order, and the names of the labels
    it would gain. A plan is made against it before a run is confirmed.
    """
    names = label_names(names)
    existing = {normalize(label.name): label for label in project.labels}
    labels = list(project.labels)
    added = []
    for name in names:
        if normalize(name) in existing:
            continue
        if len(labels) >= 32:
            raise DomainError("This project has reached its 32-label limit.")
        identifier = max(project.label_id_high_watermark, max(label.id for label in labels)) + 1
        if identifier > 255:
            raise DomainError("No uint8 label IDs remain in this project.")
        label = Label(id=identifier, name=name[:1].upper() + name[1:])
        labels.append(label)
        existing[normalize(name)] = label
        added.append(label.name)
    ids = [existing[normalize(name)].id for name in names]
    if not added:
        return project, ids, []
    planned = project.model_copy(
        update={
            "labels": labels,
            "label_id_high_watermark": max(
                project.label_id_high_watermark, max(label.id for label in labels)
            ),
        }
    )
    return planned, ids, added


def resolve_labels(
    store: Store,
    project_id: str,
    names: list[str],
    model_id: str | None,
    *,
    set_defaults: bool = True,
) -> tuple[Project, list[int]]:
    names = label_names(names)
    with store.transaction() as session:
        project = session.get(Project, project_id)
        existing = {normalize(label.name): label for label in project.labels}
        missing = [name for name in names if normalize(name) not in existing]
        if missing:
            if not model_id:
                raise DomainError(
                    "Select a promptable annotation model before adding a new target."
                )
            model = session.get(ModelRecord, model_id)
            if model.archived:
                raise DomainError("This model has been deleted from the active catalog.")
            if model.project_id != project_id:
                raise DomainError("Model belongs to another project.")
            Models.validate_targets(model, missing)
            if len(project.labels) + len(missing) > 32:
                raise DomainError("This project has reached its 32-label limit.")
            labels = list(project.labels)
            defaults = dict(project.defaults)
            for name in missing:
                identifier = (
                    max(project.label_id_high_watermark, max(label.id for label in labels)) + 1
                )
                if identifier > 255:
                    raise DomainError("No uint8 label IDs remain in this project.")
                label = Label(
                    id=identifier,
                    name=name[:1].upper() + name[1:],
                )
                labels.append(label)
                existing[normalize(name)] = label
                if set_defaults:
                    defaults[identifier] = model_id
            project = project.model_copy(
                update={
                    "labels": labels,
                    "defaults": defaults,
                    "version": project.version + 1,
                    "label_id_high_watermark": max(
                        project.label_id_high_watermark, max(label.id for label in labels)
                    ),
                }
            )
            session.update(project)
        return project, [existing[normalize(name)].id for name in names]


def add_label(store: Store, project_id: str, request: LabelCreate) -> Project:
    """Give a project one more label by name. It names no model and starts nothing."""
    name = " ".join(request.name.split())
    if not name:
        raise DomainError("Name the label.")
    with store.transaction() as session:
        project = session.get(Project, project_id)
        if request.base_version != project.version:
            raise Conflict("Project changed. Refresh before adding a label.")
        taken = next(
            (label for label in project.labels if normalize(label.name) == normalize(name)), None
        )
        if taken:
            raise DomainError(f'"{taken.name}" is already a label of this project.')
        if len(project.labels) >= 32:
            raise DomainError("This project has reached its 32-label limit.")
        identifier = (
            max(project.label_id_high_watermark, max(label.id for label in project.labels)) + 1
        )
        if identifier > 255:
            # Deleted labels keep their IDs so old masks never change meaning.
            raise DomainError(
                "This project has no unused label IDs left; IDs of deleted labels are never "
                "reused. Use a new project."
            )
        project = project.model_copy(
            update={
                "labels": [
                    *project.labels,
                    Label(id=identifier, name=name[:1].upper() + name[1:]),
                ],
                "version": project.version + 1,
                "label_id_high_watermark": identifier,
            }
        )
        session.update(project)
        return project


def update_colors(store: Store, project_id: str, request: LabelColorsUpdate) -> Project:
    """Change shared presentation only; masks and label/protocol identities stay intact."""
    with store.transaction() as session:
        project = session.get(Project, project_id)
        if request.base_version != project.version:
            raise Conflict("Project changed. Refresh before updating label colors.")
        targets = {normalize(name) for name in request.targets}
        labels = {normalize(label.name): label for label in project.labels if label.id}
        if not targets <= labels.keys():
            raise DomainError("Choose existing foreground labels to change their colors.")
        updated = [
            label.model_copy(
                update={
                    "color": request.color.lower()
                    if request.color
                    else default_color(label.name, label.id)
                }
            )
            if normalize(label.name) in targets
            else label
            for label in project.labels
        ]
        if updated == project.labels:
            return project
        project = project.model_copy(update={"labels": updated, "version": project.version + 1})
        session.update(project)
        return project


def label_use(store: Store, project_id: str) -> list[LabelUse]:
    """For each label, the cases whose saved mask covers it and those that are accepted.

    A case is one image, volume, slide or video. Where it is annotated in regions or
    ranges, it counts for a label when one of them covers the label, and as accepted
    when each of those is.
    """
    project = store.get(Project, project_id)
    # The latest decision on a revision is the one that holds.
    verdicts = {d.annotation_id: d.verdict for d in store.list(ReviewDecision, project_id)}
    whole = {a.id: a.covered_labels for a in store.list(Annotation, project_id)}
    parts = {a.id: a.covered_labels for a in store.list(UnitAnnotation, project_id)}
    # Each case's current revisions, with the labels that each covers.
    saved: dict[str, list[tuple[str, list[int]]]] = {}
    for unit in store.list(ReviewUnit, project_id):
        if unit.annotation_id:
            saved.setdefault(unit.asset_id, []).append(
                (unit.annotation_id, parts.get(unit.annotation_id, unit.label_ids))
            )
    for asset in store.list(Asset, project_id):
        # A case that is annotated in regions or ranges has no whole mask to count.
        if asset.annotation_id and asset.id not in saved:
            saved[asset.id] = [(asset.annotation_id, whole.get(asset.annotation_id, []))]
    cases: dict[int, int] = {}
    accepted: dict[int, int] = {}
    for revisions in saved.values():
        good: dict[int, bool] = {}
        for revision, labels in revisions:
            for label in labels:
                good[label] = good.get(label, True) and verdicts.get(revision) == "accepted"
        for label, every in good.items():
            cases[label] = cases.get(label, 0) + 1
            accepted[label] = accepted.get(label, 0) + every
    return [
        LabelUse(
            label_id=label.id, cases=cases.get(label.id, 0), accepted=accepted.get(label.id, 0)
        )
        for label in project.labels
        if label.id
    ]
