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

import gzip
import io
import json
import subprocess
import threading
import time
import zipfile
import zlib
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import nibabel as nib
import numpy as np
import pydicom
import pytest
from PIL import Image
from volume_fixture import reference_mask

from monailabel.client.verify import verify_export
from monailabel.core.chat import ChatTurn, Conversation, ToolExecution
from monailabel.core.errors import DomainError, NotFound
from monailabel.core.models import (
    Annotation,
    AssistantReply,
    ImageMetadata,
    Job,
    JobLog,
    JobStatus,
    ModelRecord,
    Project,
    Snapshot,
)
from monailabel.core.reference_imports import LabelImportRequest
from monailabel.dicom.series import derived_ct_series, read_series
from monailabel.dicom.web import DicomwebClient
from monailabel.server.data import decode_image
from monailabel.server.deletion import cleanup_storage
from monailabel.server.healthcheck import check
from monailabel.server.jobs import Jobs, Outcome
from monailabel.server.labels import imported_labels
from monailabel.server.reference_imports import decode_labels
from monailabel.server.storage import Artifacts, Store


def png(color="gray", size=(4, 4)):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format="PNG")
    return stream.getvalue()


def imported(service, project_id, name, color, labels=()):
    return service.datasets.import_content(
        project_id, ImageMetadata(name=name), png(color), source_labels=list(labels)
    )


def accept(client, asset):
    mask = reference_mask(asset["id"])
    annotation = client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": 0, "mask": mask, "covered_labels": [0, 1, 2]},
    )
    client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})


def test_deleting_an_unsampled_image_keeps_the_snapshot_a_model_trained_on(http, client, seeded):
    setup, assets = seeded
    prefix = f"/api/projects/{setup['project_id']}"
    service = http.app.state.services
    train = [a for a in assets if a["split"] == "train"][:3]
    for asset in train:
        accept(client, asset)
    # The training dialog sends every selected image plus a sample limit.
    request = {"sample_filter": {"asset_ids": [a["id"] for a in train], "limit": 2}}
    snapshot = client.post(prefix + "/snapshots", request)
    sampled = {s["asset_id"] for s in snapshot["samples"]}
    unsampled = next(a for a in train if a["id"] not in sampled)
    job = client.post(prefix + "/train", {"snapshot_id": snapshot["id"], "name": "Kept"})
    model_id = client.wait(job["id"])["model_id"]
    original = service.store.get(Snapshot, snapshot["id"])

    assert http.delete(f"/api/assets/{unsampled['id']}").status_code == 200

    assert service.store.get(Snapshot, snapshot["id"]) == original
    assert service.store.get(ModelRecord, model_id).snapshot_id == snapshot["id"]
    assert [s["id"] for s in client.get(prefix + "/snapshots")] == [snapshot["id"]]
    # Images the snapshot did sample stay protected.
    assert http.delete(f"/api/assets/{next(iter(sampled))}").status_code == 409


def test_asset_delete_keeps_shared_runs_without_the_removed_file(http, client):
    project = client.post("/api/projects", {"name": "Shared runs"})
    service = http.app.state.services
    tumor = service.dataset_templates.ensure_labels(project["id"], {1: "Tumor"})[1]
    gone = imported(service, project["id"], "removed-scan.png", "gray", ["tumor"])
    kept = imported(service, project["id"], "kept-scan.png", "white")
    both = [gone.id, kept.id]
    done = {"project_id": project["id"], "status": JobStatus.SUCCEEDED}
    source = Job(
        kind="dataset_import",
        request={"template_id": "fixture", "source_checksum": "0" * 64},
        result={"asset_ids": both, "annotation_ids": [], "failed": []},
        **done,
    )
    batch = Job(
        kind="batch_annotate",
        request={"asset_ids": both, "label_ids": [tumor]},
        result={
            "asset_ids": [kept.id],
            "failed": [{"asset_id": gone.id, "name": gone.name, "error": "No output."}],
        },
        progress_message=f"{gone.name}: No output.",
        **done,
    )
    lines = [
        f"Image 1 of 2 · {gone.name}: segmentation started.",
        f"{gone.name}: No output.",
        f"{kept.name}: segmentation completed; proposal saved.",
    ]
    logs = [
        JobLog(project_id=project["id"], job_id=batch.id, sequence=index, message=line)
        for index, line in enumerate(lines)
    ]
    # An export holds the removed image's pixels, so it still goes with the image.
    export = Job(
        kind="dataset_export",
        request={"asset_ids": both},
        result={"archive_key": service.artifacts.put(b"zip"), "filename": "x.zip"},
        **done,
    )
    single = Job(kind="annotate", request={"asset_id": gone.id}, **done)
    # A run that names the removed file where it cannot be cut out goes with the file.
    named = Job(
        kind="dataset_import",
        request={"template_id": "fixture"},
        result={"asset_ids": both, "imported": [gone.name, kept.name]},
        **done,
    )

    def turn(message, data):
        reply = AssistantReply(assistant="fixture", message=message, data=data)
        return ChatTurn(request_id=message, request_hash=message, messages=[], reply=reply)

    conversation = Conversation(
        project_id=project["id"],
        user_id="fixture",
        turns=[
            turn("Opened the first scan.", {"asset_id": gone.id}),
            turn(f"{gone.name} is still pending.", {}),
            turn("Two models are available.", {}),
        ],
    )
    receipts = [
        ToolExecution(
            project_id=project["id"],
            conversation_id=conversation.id,
            request_hash=item.request_hash,
            reply=item.reply,
        )
        for item in conversation.turns[1:]
    ]
    with service.store.transaction() as session:
        for record in (source, batch, *logs, export, single, named, conversation, *receipts):
            session.insert(record)

    assert http.delete(f"/api/assets/{gone.id}").status_code == 200

    store = service.store
    assert store.get(Job, source.id).result["asset_ids"] == [kept.id]
    assert store.get(Job, source.id).request == source.request
    remaining = store.get(Job, batch.id)
    assert remaining.request["asset_ids"] == [kept.id]
    assert remaining.result == {"asset_ids": [kept.id], "failed": []}
    assert remaining.progress_message == ""
    assert [entry.message for entry in service.jobs.logs(batch.id).entries] == lines[2:]
    for job in (export, single, named):
        with pytest.raises(NotFound):
            store.get(Job, job.id)
    chat = store.get(Conversation, conversation.id)
    assert [item.reply.message for item in chat.turns] == ["Two models are available."]
    assert [r.id for r in store.list(ToolExecution, project["id"])] == [receipts[1].id]
    with store.transaction() as session:
        # A retained conversation must still accept its next turn.
        session.update(chat.model_copy(update={"turns": [*chat.turns, turn("Next.", {})]}))
        stored = " ".join(
            row[0]
            for row in session.connection.execute(
                "SELECT data FROM records WHERE project_id=?", (project["id"],)
            )
        )
    assert gone.id not in stored and gone.name not in stored
    # A retained run does not keep a structure that only the removed file used.
    assert [x["name"] for x in client.get(f"/api/projects/{project['id']}")["labels"]] == [
        "Background"
    ]

    # A run that concerned only removed files goes with the last of them.
    assert http.delete(f"/api/assets/{kept.id}").status_code == 200
    assert store.list(Job, project["id"]) == [] and store.list(JobLog, project["id"]) == []


def test_new_artifact_directory_is_private_to_the_server_account(tmp_path):
    workspace = tmp_path / "shared"
    workspace.mkdir(mode=0o755)
    Artifacts(workspace / "artifacts")
    assert (workspace / "artifacts").stat().st_mode & 0o777 == 0o700


def test_startup_cleanup_removes_interrupted_writes_and_unreferenced_blobs(http, client):
    service = http.app.state.services
    project = client.post("/api/projects", {"name": "Cleanup"})
    asset = imported(service, project["id"], "scan.png", "gray")
    root = service.artifacts.root
    orphan = service.artifacts.put(b"left by a failed request")
    partial = [root / "tmpabc12345", service.artifacts.path(asset.image_key).parent / "tmp_x9y8z7w"]
    for path in partial:
        path.write_bytes(b"partial")
    export = root / "export-abcd1234"
    export.mkdir()
    (export / "dataset.zip").write_bytes(b"partial")
    # Only the names this server generates are ever removed.
    foreign = [root / "tmp-notes.txt", root / "export-2024", root / "export-ab12cd34"]
    foreign[0].write_bytes(b"mine")
    foreign[1].mkdir()
    foreign[2].mkdir()
    (foreign[2] / "report.pdf").write_bytes(b"mine")

    cleanup_storage(service.store, service.artifacts)

    assert not any(path.exists() for path in (*partial, export))
    assert not service.artifacts.path(orphan).exists()
    assert all(path.exists() for path in foreign) and (foreign[2] / "report.pdf").exists()
    assert service.artifacts.path(asset.image_key).exists()
    assert service.artifacts.path(asset.source_key).exists()
    assert http.get(f"/api/assets/{asset.id}/image").status_code == 200


def test_reads_do_not_wait_behind_a_writer(http, client):
    store = http.app.state.services.store
    project = client.post("/api/projects", {"name": "Busy"})
    with store.reading() as session:
        assert session.connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    holding, release = threading.Event(), threading.Event()

    def writer():
        with store.transaction() as session:
            current = session.get(Project, project["id"])
            session.update(current.model_copy(update={"name": "Uncommitted"}))
            holding.set()
            release.wait(10)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert holding.wait(5)
        started = time.monotonic()
        assert store.get(Project, project["id"]).name == "Busy"
        assert [p.name for p in store.list(Project)] == ["Busy"]
        store.change_version(project["id"])
        assert time.monotonic() - started < 2
    finally:
        release.set()
        thread.join()
    assert store.get(Project, project["id"]).name == "Uncommitted"


@pytest.fixture
def under_write_lock(http, monkeypatch):
    """Names of artifact reads and writes made while this thread holds the write lock."""
    service = http.app.state.services
    held, calls = threading.local(), []
    original = service.store.transaction

    @contextmanager
    def transaction():
        with original() as session:
            held.open = True
            try:
                yield session
            finally:
                held.open = False

    monkeypatch.setattr(service.store, "transaction", transaction)

    def record(name):
        method = getattr(service.artifacts, name)

        def recorded(*args):
            if getattr(held, "open", False):
                calls.append(name)
            return method(*args)

        monkeypatch.setattr(service.artifacts, name, recorded)

    for name in ("array", "put", "put_array"):
        record(name)
    return calls


def test_snapshot_scans_masks_outside_the_write_lock(http, client, seeded, under_write_lock):
    setup, assets = seeded
    service = http.app.state.services
    asset = next(a for a in assets if a["split"] == "train")
    accept(client, asset)
    identifier = client.get(f"/api/assets/{asset['id']}")["annotation_id"]
    current = service.store.get(Annotation, identifier)
    assert set(np.unique(service.artifacts.array(current.mask_key))) == {0, 1, 2}
    under_write_lock.clear()

    snapshot = service.datasets.snapshot(setup["project_id"], [0, 1])

    assert under_write_lock == []
    (sample,) = snapshot.samples
    # A structure outside the requested labels is still removed from the training mask.
    assert sample.mask_key != current.mask_key
    assert set(np.unique(service.artifacts.array(sample.mask_key))) == {0, 1}
    assert service.datasets.snapshot(setup["project_id"]).samples[0].mask_key == current.mask_key
    assert service.store.get(Snapshot, snapshot.id) == snapshot


def test_reference_import_writes_files_outside_the_write_lock(http, client, under_write_lock):
    project = client.post("/api/projects", {"name": "Pairs"})
    service = http.app.state.services
    stream = io.BytesIO()
    Image.fromarray(np.array([[0, 7], [7, 0]], dtype=np.uint8)).save(stream, format="PNG")

    result = service.reference_imports.import_pair(
        project["id"],
        LabelImportRequest(labels={7: "Spleen"}),
        "case.png",
        png(size=(2, 2)),
        "case-labels.png",
        stream.getvalue(),
        "fixture",
    )

    assert under_write_lock == []
    spleen = next(x["id"] for x in client.get(f"/api/projects/{project['id']}")["labels"][1:])
    mask = service.artifacts.array(service.store.get(Annotation, result.annotation_id).mask_key)
    assert mask.tolist() == [[0, spleen], [spleen, 0]]


def volume(array, cls=nib.Nifti1Image):
    return cls(array, np.eye(4)).to_bytes()


DAMAGED = {
    "pointer.nii": b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12345\n",
    "short.nii.gz": gzip.compress(b"x" * 100),
    "nifti2.nii": volume(np.zeros((4, 4, 4), dtype=np.int16), nib.Nifti2Image),
    "rgb.nii": volume(np.zeros((4, 4, 4), dtype=[("R", "u1"), ("G", "u1"), ("B", "u1")])),
    # A valid gzip header and trailer around a stream that does not inflate.
    "corrupt.nii.gz": gzip.compress(bytes(400))[:10] + b"\xff" * 40 + bytes(8),
}


@pytest.mark.parametrize("name", DAMAGED)
def test_unreadable_volumes_are_rejected_instead_of_failing_the_server(http, client, name):
    project = client.post("/api/projects", {"name": "Uploads"})
    prefix = f"/api/projects/{project['id']}"
    response = http.post(prefix + "/assets/upload", params={"name": name}, content=DAMAGED[name])
    assert response.status_code == 422, response.text
    assert "Could not read this image" in response.json()["detail"]
    good = volume(np.zeros((4, 4, 4), dtype=np.int16))
    asset = http.post(prefix + "/assets/upload", params={"name": "ok.nii"}, content=good).json()
    response = http.post(
        f"/api/assets/{asset['id']}/mask-import",
        params={"name": name, "base_revision": 0},
        content=DAMAGED[name],
    )
    assert response.status_code == 422, response.text
    response = http.post(
        prefix + "/label-imports",
        data={"metadata": json.dumps({"labels": {"1": "Spleen"}})},
        files={"image": ("pair.nii", good), "labels": (name, DAMAGED[name])},
    )
    assert response.status_code == 422, response.text


def test_compressed_volume_with_a_plain_name_is_imported(http, client):
    project = client.post("/api/projects", {"name": "Uploads"})
    content = gzip.compress(volume(np.arange(64, dtype=np.int16).reshape(4, 4, 4)))
    response = http.post(
        f"/api/projects/{project['id']}/assets/upload", params={"name": "ct.nii"}, content=content
    )
    assert response.status_code == 201, response.text
    assert response.json()["spatial_shape"] == [4, 4, 4]
    # The viewer download is still a plain NIfTI.
    image = http.get(f"/api/assets/{response.json()['id']}/image").content
    assert nib.Nifti1Image.from_bytes(image).shape == (4, 4, 4)


def encoded(array, kind):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format=kind)
    return stream.getvalue()


def test_damaged_label_images_are_rejected_whatever_the_decoder_raises(monkeypatch):
    plain = np.zeros((16, 16), dtype=np.uint8)
    # Single-byte damage for which Pillow raised SyntaxError and TypeError, not OSError.
    for name, kind, changes in [
        ("labels.png", "PNG", {36: 1, 64: 29}),
        ("labels.tif", "TIFF", {119: 193}),
    ]:
        content = bytearray(encoded(plain, kind))
        for index, value in changes.items():
            content[index] = value
        for decode in (decode_labels, decode_image):
            try:
                decode(name, bytes(content))
            except DomainError as error:
                assert "Could not read" in str(error)
    for fault in (SyntaxError("broken PNG file"), TypeError("Missing dimensions"), zlib.error()):

        def broken(*args, fault=fault, **kwargs):
            raise fault

        monkeypatch.setattr(Image, "open", broken)
        with pytest.raises(DomainError, match="Could not read the reference label file"):
            decode_labels("labels.png", b"damaged")
        with pytest.raises(DomainError, match="Could not read this image"):
            decode_image("scan.png", b"damaged")


@pytest.mark.parametrize(
    ("array", "kind"),
    [
        (np.linspace(0, 4000, 64, dtype=np.uint16).reshape(8, 8), "PNG"),
        (np.linspace(0, 4000, 64, dtype=np.uint16).reshape(8, 8), "TIFF"),
        (np.linspace(-2.5, 2.5, 64, dtype=np.float32).reshape(8, 8), "TIFF"),
        (np.linspace(0, 90000, 64, dtype=np.int32).reshape(8, 8), "TIFF"),
    ],
)
def test_high_bit_depth_images_keep_their_contrast(array, kind):
    image, affine = decode_image("scan." + kind.lower(), encoded(array, kind))
    assert affine is None and image.shape == (8, 8, 3) and image.dtype == np.float32
    expected = (array - array.min()) / (array.max() - array.min())
    np.testing.assert_allclose(image[..., 0], expected, atol=1e-6)
    np.testing.assert_array_equal(image[..., 0], image[..., 2])
    assert len(np.unique(image)) == 64


def test_flat_and_eight_bit_images_decode_as_before():
    flat, _ = decode_image("flat.png", encoded(np.full((4, 4), 1234, dtype=np.uint16), "PNG"))
    assert flat.shape == (4, 4, 3) and not flat.any()
    gray = np.arange(16, dtype=np.uint8).reshape(4, 4)
    image, _ = decode_image("gray.png", encoded(gray, "PNG"))
    np.testing.assert_allclose(image[..., 1], gray / 255.0, atol=1e-6)


def test_image_import_opens_only_the_documented_formats(monkeypatch):
    def launched(*args, **kwargs):
        raise AssertionError("An uploaded image must not start another program.")

    monkeypatch.setattr(subprocess, "check_call", launched)
    monkeypatch.setattr(subprocess, "Popen", launched)
    postscript = (
        b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 20 10\n%%EndComments\n"
        b"0 0 20 10 rectfill\nshowpage\n%%EOF\n"
    )
    bitmap = encoded(np.zeros((4, 4, 3), dtype=np.uint8), "BMP")
    for content in (postscript, bitmap, encoded(np.zeros((4, 4), dtype=np.uint8), "GIF")):
        with pytest.raises(DomainError, match="Could not read this image"):
            decode_image("scan.png", content)
    for kind in ("PNG", "JPEG", "TIFF"):
        image, _ = decode_image("scan.png", encoded(np.zeros((4, 4, 3), dtype=np.uint8), kind))
        assert image.shape == (4, 4, 3)


def ct_series(seed=0, **changes):
    """A small CT series, optionally with attributes present but empty."""
    voxels = np.arange(60, dtype=np.float32).reshape(5, 4, 3) + seed
    contents = []
    for content in derived_ct_series(voxels, np.eye(4), f"Series {seed}"):
        dataset = pydicom.dcmread(io.BytesIO(content))
        for name, value in changes.items():
            setattr(dataset, name, value)
        stream = io.BytesIO()
        dataset.save_as(stream, enforce_file_format=True)
        contents.append(stream.getvalue())
    return voxels, contents


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "name", ["SliceThickness", "RescaleSlope", "RescaleIntercept", "NumberOfFrames"]
)
def test_empty_optional_dicom_attributes_use_their_defaults(name):
    voxels, contents = ct_series(**{name: None})
    np.testing.assert_array_equal(read_series(contents).image, voxels)
    np.testing.assert_array_equal(read_series(contents[:1]).image, voxels[..., :1])


@pytest.mark.parametrize("name", ["ImagePositionPatient", "PixelSpacing", "Rows", "Modality"])
def test_empty_required_dicom_attributes_are_named(name):
    with pytest.raises(DomainError, match=f"has no {name}"):
        read_series(ct_series(**{name: None})[1])


def test_dicomweb_import_continues_past_a_series_it_cannot_read(http, client, monkeypatch):
    empty, plain, broken = ct_series(0, SliceThickness=None), ct_series(100), ct_series(200)
    remote = {}
    for _, contents in (empty, plain, broken):
        headers = [pydicom.dcmread(io.BytesIO(c), stop_before_pixels=True) for c in contents]
        remote[str(headers[0].SeriesInstanceUID)] = (
            str(headers[0].StudyInstanceUID),
            {str(h.SOPInstanceUID): c for h, c in zip(headers, contents, strict=True)},
        )

    def get(self, path, *, params=None, **kwargs):
        if path == "/series":
            return b"[]", "application/dicom+json"
        parts = path.strip("/").split("/")
        instances = remote[parts[3]][1]
        if path.endswith("/instances"):
            rows = [{"00080018": {"vr": "UI", "Value": [uid]}} for uid in instances]
            page = rows if int((params or {}).get("offset", 0)) == 0 else []
            return json.dumps(page).encode(), "application/dicom+json"
        return instances[parts[-1]], "application/dicom"

    monkeypatch.setattr(DicomwebClient, "get", get)
    from monailabel.server.dicom import connections

    prepare = connections.prepare_series
    last = list(remote)[2]

    def unexpected(artifacts, project_id, url, contents, connection_id=None):
        if str(pydicom.dcmread(io.BytesIO(contents[0])).SeriesInstanceUID) == last:
            raise RuntimeError("decoder fault")
        return prepare(artifacts, project_id, url, contents, connection_id)

    monkeypatch.setattr(connections, "prepare_series", unexpected)
    project = client.post("/api/projects", {"name": "Archive"})
    prefix = f"/api/projects/{project['id']}"
    connection = client.post(
        prefix + "/dicom-connections", {"name": "PACS", "url": "https://pacs.invalid/dicom-web"}
    )
    selection = [{"study_uid": study, "series_uid": uid} for uid, (study, _) in remote.items()]
    job = client.post(
        f"{prefix}/dicom-connections/{connection['id']}/imports", {"series": selection}
    )
    result = client.wait(job["id"])

    # The empty Slice Thickness is unused for a multi-slice series, and a series the
    # reader cannot handle is reported without discarding the ones already imported.
    assert len(result["asset_ids"]) == 2
    assert [item["series_uid"] for item in result["failed"]] == [last]
    assert "decoder fault" not in result["failed"][0]["error"]
    assert len(client.get(prefix + "/assets")) == 2


@pytest.mark.parametrize("poll", ["check_cancelled", "progress", "log", "none"])
def test_shutdown_interrupts_running_work_and_never_starts_queued_jobs(tmp_path, poll):
    store = Store(tmp_path / "db.sqlite")
    jobs = Jobs(store, workers=1)
    started, ran = threading.Event(), []
    model = ModelRecord(project_id="p", name="Unfinished", provider="test", label_ids=[0, 1])

    def running(context):
        started.set()
        deadline = time.monotonic() + (0.3 if poll == "none" else 30)
        while time.monotonic() < deadline:
            if poll == "check_cancelled":
                context.check_cancelled()
            elif poll == "progress":
                context.progress(0.5)
            elif poll == "log":
                context.log("Still working.")
            time.sleep(0.01)
        return Outcome({"model_id": model.id}, [model])

    def queued(context):
        ran.append(context.job_id)
        return Outcome({})

    first = jobs.submit("train", "p", {}, running)
    second = jobs.submit("annotate", "p", {}, queued)
    assert started.wait(5)
    begun = time.monotonic()
    jobs.close()

    assert time.monotonic() - begun < 5
    assert ran == [] and not store.list(ModelRecord)
    for job in (first, second):
        current = store.get(Job, job.id)
        # The same state a restart leaves, so the user sees one outcome either way.
        assert current.status == JobStatus.INTERRUPTED and current.result == {}
        assert current.error == "Server restarted. Submit a new job to retry."
    assert jobs.logs(first.id).entries[-1].message == "Training interrupted by server restart."


def test_verifier_reports_a_damaged_lzma_member_instead_of_crashing(tmp_path):
    path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_LZMA) as archive:
        archive.writestr("manifest.json", json.dumps({"files": list(range(4000))}))
    content = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("manifest.json")
    start = info.header_offset + 30 + len(info.filename) + len(info.extra) + 20
    content[start : start + 40] = bytes(value ^ 0xFF for value in content[start : start + 40])
    path.write_bytes(bytes(content))

    report = verify_export(path)

    assert report == {"valid": False, "issues": {"unreadable_archive_or_manifest": 1}}


def test_launcher_routes_export_verification_to_the_client(monkeypatch):
    import sys

    from monailabel.launcher import main

    calls = []
    arguments = ["verify-export", "dataset.zip", "--sha256", "0" * 64]
    monkeypatch.setattr(sys, "argv", ["monailabel", *arguments])
    monkeypatch.setattr("monailabel.client.cli.main", lambda: calls.append(sys.argv[1:]))
    monkeypatch.setattr("monailabel.server.main.main", lambda: calls.append("server"))
    main()
    assert calls == [arguments]


@pytest.mark.parametrize(
    ("configured", "sent"),
    [
        ("label.example.org", "label.example.org"),
        ("*.example.org, label.example.org", "health.example.org"),
        ("label.example.org, *", None),
        (None, None),
    ],
)
def test_health_probe_uses_a_host_name_the_server_accepts(monkeypatch, configured, sent):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers["Host"])
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("MONAILABEL_HEALTH_PORT", str(server.server_port))
            if configured is None:
                monkeypatch.delenv("MONAILABEL_ALLOWED_HOSTS", raising=False)
            else:
                monkeypatch.setenv("MONAILABEL_ALLOWED_HOSTS", configured)
            check()
        finally:
            server.shutdown()
            thread.join()
    # With a custom allowlist the server refuses Host: 127.0.0.1 unless it is listed.
    assert seen == [sent or f"127.0.0.1:{server.server_port}"]


def test_compose_forwards_host_settings_only_when_they_are_set():
    import pathlib

    import yaml

    compose = pathlib.Path(__file__).parents[1] / "compose.yaml"
    environment = yaml.safe_load(compose.read_text())["services"]["monailabel"]["environment"]
    # An empty string would replace the built-in allowlist and archive address.
    for name in ("MONAILABEL_ALLOWED_HOSTS", "MONAILABEL_ORTHANC_URL"):
        assert name in environment and environment[name] is None


def test_installed_package_check_follows_the_current_api(monkeypatch):
    import os
    import pathlib
    import runpy
    from importlib.metadata import version

    # The release and Docker checks run this flow against the installed package.
    for name in (
        "MONAILABEL_PRELOAD_MODELS",
        "MONAILABEL_DATASETS_DIR",
        "MONAILABEL_TOOLS_DIR",
        "MONAILABEL_ALLOWED_HOSTS",
    ):
        # The script sets these itself; registering them here restores them afterwards.
        monkeypatch.setenv(name, os.environ.get(name, ""))
    script = pathlib.Path(__file__).parents[1] / "scripts/check_installed.py"
    runpy.run_path(str(script))["service"](version("monailabel"))


def test_used_up_structure_ids_are_not_reported_as_the_structure_limit():
    project = Project(name="Recycled", label_id_high_watermark=255)
    with pytest.raises(DomainError, match="no unused label IDs"):
        imported_labels(project, {1: "Spleen"})
    labels = [{"id": i, "name": f"Structure {i}" if i else "Background"} for i in range(32)]
    with pytest.raises(DomainError, match="31 foreground label limit"):
        imported_labels(Project(name="Full", labels=labels), {1: "Spleen"})
