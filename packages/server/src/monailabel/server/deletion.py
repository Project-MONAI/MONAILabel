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

"""Atomic workspace deletion; shared artifact cleanup runs only before workers start."""

import json
import logging
import re
from typing import Any

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.evaluation import EvaluationReservation, EvaluationSet, EvaluationSetVersion
from monailabel.core.models import (
    TERMINAL_STATUSES,
    Asset,
    DeletionResult,
    Job,
    Learner,
    ModelRecord,
    Project,
    Snapshot,
)
from monailabel.core.video import VideoAsset
from monailabel.server.desktops.models import DesktopSession
from monailabel.server.label_cleanup import prune_labels
from monailabel.server.storage import Artifacts, Session, Store, referenced_assets

logger = logging.getLogger(__name__)
ARTIFACT_KEY = re.compile(r"[0-9a-f]{64}\.(npy|json|bin)")
# Learning history outlives the deletion of files it did not use.
HISTORY = frozenset(
    {"Snapshot", "EvaluationSetVersion", "ModelRecord", "Evaluation", "TrainingReport"}
)
STATUS_TEXT = ("progress_message", "error")
# Names tempfile gives interrupted artifact writes and export builds.
TEMPORARY = re.compile(r"(tmp|export-)[a-z0-9_]{8}")


def strip(value: Any, gone: set[str], assets: set[str]) -> Any:
    """Copy a retained record without removed identifiers or entries about removed files."""
    if isinstance(value, dict):
        return {k: strip(v, gone, assets) for k, v in value.items() if k not in gone}
    if isinstance(value, list):
        return [
            strip(v, gone, assets)
            for v in value
            if not (isinstance(v, str) and v in gone)
            and not (
                isinstance(v, dict)
                and isinstance(v.get("asset_id"), str)
                and v["asset_id"] in assets
            )
        ]
    return value


def mentions(value: object, names: re.Pattern[str]) -> bool:
    if isinstance(value, str):
        return bool(names.search(value))
    if isinstance(value, dict):
        return any(mentions(item, names) for item in value.values())
    return isinstance(value, list) and any(mentions(item, names) for item in value)


class Deletion:
    def __init__(self, store: Store, artifacts: Artifacts):
        self.store, self.artifacts = store, artifacts

    @staticmethod
    def idle(session: Session, project_id: str) -> None:
        if any(not desktop.ended for desktop in session.list(DesktopSession, project_id)):
            raise Conflict("End this project's browser desktops before deleting data.")
        if any(job.status not in TERMINAL_STATUSES for job in session.list(Job, project_id)):
            raise Conflict("Finish or cancel this project's active jobs before deleting data.")

    @staticmethod
    def model_family(
        session: Session,
        project_id: str,
        learner_id: str,
        related_versions: dict[str, int] | None,
    ) -> None:
        """Remove one named project model from both catalogs, retaining its history."""
        learner = session.get(Learner, learner_id)
        if learner.project_id != project_id:
            raise DomainError("Training setup belongs to another project.")
        models = [
            m
            for m in session.list(ModelRecord, project_id)
            if m.learner_id == learner.id and not m.archived
        ]
        records: list[ModelRecord | Learner] = list(models)
        if not learner.archived:
            records.append(learner)
        if related_versions is not None and related_versions != {
            record.id: record.version for record in records
        }:
            raise Conflict("This model or its trained versions changed. Refresh before deleting.")
        if any(model.preset for model in models):
            raise DomainError("Preloaded base models cannot be deleted.")
        ids = {model.id for model in models}
        if any(
            other.id != learner.id and not other.archived and other.initial_model_id in ids
            for other in session.list(Learner, project_id)
        ):
            raise DomainError(
                "Another training setup uses a version of this model as its starting model. "
                "Delete that setup first."
            )
        Deletion.forget_defaults(session, project_id, ids)
        for record in records:
            session.update(
                record.model_copy(update={"archived": True, "version": record.version + 1})
            )

    @staticmethod
    def forget_defaults(session: Session, project_id: str, ids: set[str]) -> None:
        """Clear the project's default wherever it names one of these models.

        A model that is a default can be deleted: no page chooses a default any more, so
        nothing could take its place first. What pointed at it then points at nothing,
        and a request without a model is asked to choose one.
        """
        project = session.get(Project, project_id)
        defaults = {label: model for label, model in project.defaults.items() if model not in ids}
        if project.annotation_model_id not in ids and defaults == project.defaults:
            return
        session.update(
            project.model_copy(
                update={
                    "annotation_model_id": None
                    if project.annotation_model_id in ids
                    else project.annotation_model_id,
                    "defaults": defaults,
                    "version": project.version + 1,
                }
            )
        )

    @staticmethod
    def rows(session: Session, project_id: str) -> list[tuple[str, str, dict[str, Any]]]:
        return [
            (kind, identifier, json.loads(data))
            for kind, identifier, data in session.connection.execute(
                "SELECT kind,id,data FROM records WHERE project_id=?", (project_id,)
            )
        ]

    @staticmethod
    def remove(session: Session, rows: list[tuple[str, str, dict[str, Any]]]) -> None:
        for kind, identifier, _ in rows:
            if kind == "Credential":
                session.connection.execute(
                    "DELETE FROM records WHERE kind='EncryptedCredential' AND id=?", (identifier,)
                )
            if kind == "Conversation":
                # Older receipts did not carry project_id or asset_id.
                session.connection.execute(
                    "DELETE FROM records WHERE kind='ToolExecution' "
                    "AND json_extract(data, '$.conversation_id')=?",
                    (identifier,),
                )
            session.connection.execute(
                "DELETE FROM records WHERE kind=? AND id=?", (kind, identifier)
            )

    def project(self, project_id: str, confirmation_name: str) -> DeletionResult:
        with self.store.transaction() as session:
            project = session.get(Project, project_id)
            if confirmation_name != project.name:
                raise DomainError("Type the project's exact name to confirm deletion.")
            self.idle(session, project_id)
            assets = [*session.list(Asset, project_id), *session.list(VideoAsset, project_id)]
            session.connection.execute(
                "INSERT INTO deleted_resources(kind,id) VALUES('Project',?)", (project_id,)
            )
            self.remove(session, self.rows(session, project_id))
            # The count of images sent to hosted models is kept outside the project's rows,
            # so that deleting samples and jobs leaves it alone. It goes with the project.
            session.connection.execute(
                "DELETE FROM records WHERE kind='HostedUse' AND json_extract(data,'$.project')=?",
                (project_id,),
            )
            session.connection.execute(
                "DELETE FROM records WHERE kind='Project' AND id=?", (project_id,)
            )
        return DeletionResult(
            project_id=project_id, asset_ids=[a.id for a in assets], project_deleted=True
        )

    def assets(self, project_id: str, asset_ids: list[str]) -> DeletionResult:
        identifiers = set(asset_ids)
        with self.store.transaction() as session:
            project = session.get(Project, project_id)
            self.idle(session, project_id)
            videos = {video.id: video for video in session.list(VideoAsset, project_id)}
            assets: list[Asset | VideoAsset] = [
                videos[identifier] if identifier in videos else session.get(Asset, identifier)
                for identifier in identifiers
            ]
            if any(a.project_id != project_id for a in assets):
                raise DomainError("Every selected file must belong to this project.")
            history = [
                sample
                for snapshot in session.list(Snapshot, project_id)
                for sample in snapshot.samples
            ]
            history.extend(
                sample
                for version in session.list(EvaluationSetVersion, project_id)
                for sample in version.samples
            )
            protected = {sample.asset_id for sample in history}
            protected_groups = {sample.group_id for sample in history}
            protected_images = {sample.image_key for sample in history}
            models = session.list(ModelRecord, project_id)
            protected.update(asset_id for model in models for asset_id in model.training_assets)
            protected_groups.update(group for model in models for group in model.training_groups)
            protected.update(
                a.id
                for a in assets
                if a.group_id in protected_groups
                or (isinstance(a, Asset) and a.image_key in protected_images)
            )
            if blocked := [a.name for a in assets if a.id in protected]:
                raise Conflict(
                    "These files or related cases are used by saved evaluation references, "
                    "a snapshot or a trained model: "
                    + ", ".join(sorted(blocked)[:5])
                    + ". They cannot be deleted individually without breaking learning history. "
                    "Unselect them, or delete the entire project to remove its history."
                )
            self.detach_unused_evaluation(session, project_id, assets, identifiers)
            all_rows = self.rows(session, project_id)
            # A run over several files stays, without the removed ones. One that is about
            # a removed file, or stored files built from it (an export), goes with it.
            names = re.compile(
                r"(?<![\w.-])(?:"
                + (
                    "|".join(
                        sorted((re.escape(a.name) for a in assets if a.name), key=len, reverse=True)
                    )
                    or "(?!)"
                )
                + r")(?!\w)"
            )
            shared: set[str] = set()
            for kind, identifier, data in all_rows:
                if kind == "Job" and referenced_assets(data) & identifiers:
                    stripped = strip(data, identifiers, identifiers)
                    others = referenced_assets(stripped)
                    if (
                        others
                        and not others & identifiers
                        and not ARTIFACT_KEY.search(json.dumps(data))
                        # Keep a run only when nothing left in it names a removed file;
                        # its status text is cleared below.
                        and not mentions(
                            {k: v for k, v in stripped.items() if k not in STATUS_TEXT}, names
                        )
                    ):
                        shared.add(identifier)
            rows = [
                row
                for row in all_rows
                if (row[0] in {"Asset", "VideoAsset"} and row[1] in identifiers)
                or (
                    row[0] not in HISTORY
                    and row[1] not in shared
                    and (
                        row[2].get("asset_id") in identifiers
                        if row[0] == "Conversation"
                        else referenced_assets(row[2]) & identifiers
                    )
                )
            ]
            # Receipts, decisions and logs may refer only to another removed record.
            relation_keys = {
                "annotation_id",
                "annotation_ids",
                "source_annotation_id",
                "proposal_id",
                "proposal_ids",
                "job_id",
                "conversation_id",
                "unit_id",
                "editor_id",
            }

            def refers(value: object, removed_ids: set[str]) -> bool:
                if isinstance(value, dict):
                    return any(
                        (key in relation_keys and isinstance(item, str) and item in removed_ids)
                        or (
                            key in relation_keys
                            and isinstance(item, list)
                            and any(isinstance(v, str) and v in removed_ids for v in item)
                        )
                        or (isinstance(item, dict | list) and refers(item, removed_ids))
                        for key, item in value.items()
                    )
                return isinstance(value, list) and any(refers(item, removed_ids) for item in value)

            while True:
                removed_ids = {row[1] for row in rows}
                additional = [
                    row
                    for row in all_rows
                    if row[1] not in removed_ids
                    and row[0] not in HISTORY
                    and row[0] != "Conversation"
                    and row[1] not in shared
                    and refers(row[2], removed_ids)
                ]
                if not additional:
                    break
                rows.extend(additional)
            session.connection.executemany(
                "INSERT INTO deleted_resources(kind,id) VALUES('Asset',?)",
                [(identifier,) for identifier in identifiers],
            )
            self.remove(session, rows)
            # Retained runs and chats lose what was keyed to, or named, a removed file.
            gone = identifiers | removed_ids
            for kind, identifier, data in all_rows:
                updated: dict[str, Any] | None = None
                if identifier in shared:
                    updated = strip(data, gone, identifiers)
                    for key in STATUS_TEXT:
                        if mentions(updated.get(key), names):
                            updated[key] = "" if key == "progress_message" else None
                elif kind == "JobLog" and data.get("job_id") in shared:
                    if mentions(data.get("message"), names):
                        self.remove(session, [(kind, identifier, data)])
                elif kind == "Conversation" and identifier not in removed_ids:
                    turns = data.get("turns") or []
                    kept = [
                        turn
                        for turn in turns
                        if not (referenced_assets(turn) & identifiers or refers(turn, removed_ids))
                    ]
                    if len(kept) != len(turns):
                        kept = [turn for turn in kept if not mentions(turn, names)]
                        updated = data | {"turns": kept}
                        for turn in turns:
                            if turn not in kept:
                                # Its receipt would replay the removed reply on a retry.
                                session.connection.execute(
                                    "DELETE FROM records WHERE kind='ToolExecution' "
                                    "AND json_extract(data, '$.conversation_id')=? "
                                    "AND json_extract(data, '$.request_hash')=?",
                                    (identifier, turn.get("request_hash")),
                                )
                if updated is not None and updated != data:
                    session.connection.execute(
                        "UPDATE records SET data=? WHERE kind=? AND id=?",
                        (json.dumps(updated), kind, identifier),
                    )
            # A retained run is a record, not a reason to keep a structure that only the
            # removed files used, so structures are pruned as if it had gone with them.
            prune_labels(
                session,
                project,
                rows + [row for row in all_rows if row[1] in shared],
                [row for row in self.rows(session, project_id) if row[1] not in shared],
                self.artifacts,
            )
        return DeletionResult(project_id=project_id, asset_ids=sorted(identifiers))

    @staticmethod
    def detach_unused_evaluation(
        session: Session, project_id: str, assets: list[Asset | VideoAsset], identifiers: set[str]
    ) -> None:
        """Remove unused membership, retaining reservations for surviving patient/image aliases."""
        remaining = [a for a in session.list(Asset, project_id) if a.id not in identifiers]
        remaining_groups = {a.group_id for a in remaining}
        remaining_groups.update(
            v.group_id for v in session.list(VideoAsset, project_id) if v.id not in identifiers
        )
        remaining_images = {a.image_key for a in remaining}
        removed_groups = {a.group_id for a in assets} - remaining_groups
        removed_images = {a.image_key for a in assets if isinstance(a, Asset)}
        retained_sets = {
            version.evaluation_set_id for version in session.list(EvaluationSetVersion, project_id)
        } | {learner.evaluation_set_id for learner in session.list(Learner, project_id)}
        for record in session.list(EvaluationSet, project_id):
            if removed_groups.intersection(record.cohort_groups + record.member_groups):
                if (
                    not (set(record.cohort_groups + record.member_groups) - removed_groups)
                    and record.id not in retained_sets
                ):
                    session.connection.execute(
                        "DELETE FROM records WHERE kind='EvaluationSet' AND id=?", (record.id,)
                    )
                    continue
                session.update(
                    record.model_copy(
                        update={
                            "cohort_groups": sorted(set(record.cohort_groups) - removed_groups),
                            "member_groups": sorted(set(record.member_groups) - removed_groups),
                            "version": record.version + 1,
                        }
                    )
                )
        for reservation in session.list(EvaluationReservation, project_id):
            affected = reservation.group_id in removed_groups or removed_images.intersection(
                reservation.image_keys
            )
            if (
                affected
                and reservation.group_id not in remaining_groups
                and not remaining_images.intersection(reservation.image_keys)
            ):
                session.connection.execute(
                    "DELETE FROM records WHERE kind='EvaluationReservation' AND id=?",
                    (reservation.id,),
                )


def cleanup_storage(store: Store, artifacts: Artifacts) -> None:
    """Reclaim unreferenced blobs at startup, under the server's exclusive workspace lock.

    Requests can write a blob before committing its record. Online collection could erase
    that in-flight upload or a shared checkpoint. Follow JSON manifests before deleting any
    bytes, and conservatively retain everything if a reference cannot be inspected.
    """
    # A stopped server leaves partial writes and export builds; nothing else has these names.
    for path in (*artifacts.root.glob("*"), *artifacts.root.glob("[0-9a-f][0-9a-f]/*")):
        if not TEMPORARY.fullmatch(path.name) or path.is_symlink():
            continue
        try:
            if path.name.startswith("tmp"):
                if path.is_file():
                    path.unlink()
            elif (
                path.parent == artifacts.root
                and path.is_dir()
                and {item.name for item in path.iterdir()} <= {"dataset.zip"}
            ):
                (path / "dataset.zip").unlink(missing_ok=True)
                path.rmdir()
        except OSError:
            logger.warning("Deferred removal of an interrupted write until the next restart.")
    with store.transaction() as session:
        records = [json.loads(r[0]) for r in session.connection.execute("SELECT data FROM records")]
    reachable: set[str] = set()
    pending: list[str] = []

    def visit(value: object) -> None:
        if isinstance(value, str) and ARTIFACT_KEY.fullmatch(value) and value not in reachable:
            reachable.add(value)
            if value.endswith(".json"):
                pending.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    try:
        visit(records)
        while pending:
            visit(artifacts.json(pending.pop()))
    except (DomainError, ValueError, OSError):
        logger.warning("Deferred file cleanup: an artifact manifest could not be inspected.")
        return
    removed = 0
    for path in artifacts.root.glob("*/*"):
        if ARTIFACT_KEY.fullmatch(path.name) and path.name not in reachable and path.is_file():
            try:
                path.unlink()
                removed += 1
            except OSError:
                logger.warning("Deferred removal of an unused artifact until the next restart.")
    if removed:
        logger.info("Reclaimed %s unused artifacts.", removed)
