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

import io
import json
from email import policy
from email.parser import BytesParser

import httpx
import nibabel as nib
import numpy as np
import pydicom
import pytest

from monailabel.core.dicom import DicomFilters, DicomSeriesRef
from monailabel.core.errors import DomainError
from monailabel.core.models import DicomSeries
from monailabel.dicom.nifti_view import viewing_series
from monailabel.dicom.series import derived_ct_series
from monailabel.dicom.web import DicomwebClient, endpoint, query


@pytest.mark.parametrize(
    "url", ["http://[", "http://pacs:abc", "https://user:private@pacs", "https://my pacs"]
)
def test_invalid_archive_address_is_rejected_without_echoing_input(url):
    with pytest.raises(DomainError, match="DICOMweb URL") as exc:
        endpoint(url)
    assert url not in str(exc.value)


def archive():
    contents = derived_ct_series(
        np.arange(60, dtype=np.float32).reshape(5, 4, 3), np.eye(4), "Archive fixture"
    )
    first = pydicom.dcmread(io.BytesIO(contents[0]))
    metadata = first.to_json_dict()
    metadata.pop("7FE00010")
    metadata["00201209"] = {"vr": "IS", "Value": [3]}
    ref = DicomSeriesRef(
        study_uid=str(first.StudyInstanceUID), series_uid=str(first.SeriesInstanceUID)
    )
    return contents, metadata, ref


@pytest.fixture
def remote(monkeypatch):
    contents, metadata, ref = archive()
    calls = []

    def get(self, path, *, params=None, **kwargs):
        calls.append((path, params, self.headers))
        if path == "/series":
            rows = [metadata] if int((params or {}).get("offset", 0)) == 0 else []
            return json.dumps(rows).encode(), "application/dicom+json"
        if path.endswith("/instances"):
            rows = [
                {
                    "00080018": {
                        "vr": "UI",
                        "Value": [str(pydicom.dcmread(io.BytesIO(c)).SOPInstanceUID)],
                    }
                }
                for c in contents
            ]
            return json.dumps(
                rows if int(params.get("offset", 0)) == 0 else []
            ).encode(), "application/dicom+json"
        uid = path.rsplit("/", 1)[-1]
        return next(
            c for c in contents if str(pydicom.dcmread(io.BytesIO(c)).SOPInstanceUID) == uid
        ), "application/dicom"

    monkeypatch.setattr(DicomwebClient, "get", get)
    return contents, ref, calls


def test_private_orthanc_credentials_are_never_suggested_in_the_browser(http, client, monkeypatch):
    project = client.post("/api/projects", {"name": "Archive"})
    path = f"/api/projects/{project['id']}/dicom-connections"
    dicom = http.app.state.services.dicom
    monkeypatch.setattr(dicom, "url", "https://pacs.example")
    assert client.get(path)["suggested_url"] == "https://pacs.example/dicom-web"
    monkeypatch.setattr(dicom, "url", "https://user:private@pacs.example")
    assert client.get(path) == {"connections": [], "can_add": True, "suggested_url": ""}


def test_filter_mapping_and_invalid_dates():
    filters = DicomFilters(
        modality="MR",
        date_from="2026-01-02",
        date_to="2026-03-04",
        patient_id="P01",
        patient_name="Smith",
        study_description="Abdomen",
        series_description="T2",
        accession_number="A1",
    )
    params = query(filters)
    assert params["Modality"] == "MR" and params["StudyDate"] == "20260102-20260304"
    assert params["PatientID"] == "P01" and params["PatientName"] == "*Smith*"
    assert params["StudyDescription"] == "*Abdomen*" and params["SeriesDescription"] == "*T2*"
    assert params["AccessionNumber"] == "A1"
    with pytest.raises(ValueError):
        DicomFilters(date_from="2026-03-04", date_to="2026-01-02")
    with pytest.raises(ValueError):
        DicomSeriesRef(study_uid="..", series_uid="1.2")


def test_connect_search_import_and_local_serving_without_origin(client, http, remote, monkeypatch):
    contents, ref, calls = remote
    project = client.post("/api/projects", {"name": "DICOM source"})
    prefix = f"/api/projects/{project['id']}/dicom-connections"
    connection = client.post(
        prefix,
        {
            "name": "Test archive",
            "url": "https://archive.example/dicom-web",
            "authentication": "basic",
            "username": "user",
            "password": "private-password",
        },
    )
    assert "private-password" not in json.dumps(connection)
    assert calls[-1][2]["Authorization"].startswith("Basic ")
    path = prefix + "/" + connection["id"]
    result = client.post(path + "/search", {"modality": "CT"})
    assert len(result["items"]) == 1 and not result["truncated"]
    imported = client.wait(client.post(path + "/imports", {"series": [ref.model_dump()]})["id"])
    assert len(imported["asset_ids"]) == 1 and not imported["failed"]
    asset_id = imported["asset_ids"][0]
    asset = client.get("/api/assets/" + asset_id)
    assert asset["spatial_shape"] == [5, 4, 3]
    assert client.post(path + "/search", {})["items"] == []
    assert (
        client.post(path + "/search", {"import_status": "imported"})["items"][0][
            "imported_asset_id"
        ]
        == asset_id
    )
    retry = client.wait(client.post(path + "/imports", {"series": [ref.model_dump()]})["id"])
    assert retry["skipped_asset_ids"] == [asset_id] and retry["asset_ids"] == []

    def unavailable(*args, **kwargs):
        raise AssertionError("Viewing must not contact the origin")

    monkeypatch.setattr(DicomwebClient, "get", unavailable)
    monkeypatch.setattr(http.app.state.services.dicom, "request", unavailable)
    rows = client.get("/api/dicomweb/studies")
    assert rows[0]["0020000D"]["Value"] == [ref.study_uid]
    base = f"/api/dicomweb/studies/{ref.study_uid}/series/{ref.series_uid}"
    metadata = client.get(base + "/metadata")
    assert len(metadata) == 3
    uid = str(pydicom.dcmread(io.BytesIO(contents[0])).SOPInstanceUID)
    response = http.get(base + f"/instances/{uid}/frames/1")
    assert response.status_code == 200
    mime = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {response.headers['content-type']}\r\n\r\n".encode() + response.content
    )
    frame = list(mime.iter_parts())[0].get_payload(decode=True)
    np.testing.assert_array_equal(
        np.frombuffer(frame, dtype="<i2").reshape(4, 5),
        pydicom.dcmread(io.BytesIO(contents[0])).pixel_array,
    )
    assert http.get(base + "/instances/9.9.9/frames/1").status_code == 403
    assert (
        http.get(f"/api/dicomweb/studies/{ref.study_uid}/series/9.9.9/metadata").status_code == 403
    )
    user = client.post("/api/auth/users", {"username": "outsider", "password": "outsider-password"})
    assert user["id"]
    http.post("/api/auth/login", json={"username": "outsider", "password": "outsider-password"})
    assert http.get(base + "/metadata").status_code == 403
    assert http.post(path + "/search", json={}).status_code == 403


def test_connection_permissions_and_cross_project_ids(client, http, remote):
    first = client.post("/api/projects", {"name": "First"})
    other = client.post("/api/projects", {"name": "Other"})
    connection = client.post(
        f"/api/projects/{first['id']}/dicom-connections",
        {"name": "Archive", "url": "https://archive.example/dicom-web"},
    )
    assert (
        http.post(
            f"/api/projects/{other['id']}/dicom-connections/{connection['id']}/search", json={}
        ).status_code
        == 403
    )
    user = client.post(
        "/api/auth/users", {"username": "annotator", "password": "annotator-password"}
    )
    client.request(
        "PUT",
        f"/api/projects/{first['id']}/members",
        {"user_id": user["id"], "roles": ["annotator"]},
    )
    http.post("/api/auth/login", json={"username": "annotator", "password": "annotator-password"})
    assert http.get(f"/api/projects/{first['id']}/dicom-connections").status_code == 403
    assert (
        http.post(
            f"/api/projects/{first['id']}/dicom-connections",
            json={"name": "Archive", "url": "https://archive.example"},
        ).status_code
        == 403
    )


def test_archive_credentials_are_isolated_from_model_keys(client, http, remote):
    project = client.post("/api/projects", {"name": "Archive"})
    prefix = f"/api/projects/{project['id']}"
    archive = client.post(
        prefix + "/dicom-connections",
        {
            "name": "Archive",
            "url": "https://archive.example/dicom-web",
            "authentication": "bearer",
            "token": "test-only-archive-token",
        },
    )
    identifier = archive["credential_id"]
    assert identifier and client.get(prefix + "/credentials") == []
    model_key = client.post(prefix + "/credentials", {"name": "DICOM · Archive", "api_key": "test"})
    assert client.get(prefix + "/credentials") == [model_key]
    for route, body in [
        ("/credentials", {"name": "Replacement", "api_key": "other", "credential_id": identifier}),
        ("/model-catalog", {"service": "openai", "credential_id": identifier}),
        (
            "/models",
            {
                "name": "Vision",
                "provider": "openai-polygons",
                "config": {"url": "https://example.test", "credential_id": identifier},
            },
        ),
    ]:
        assert http.post(prefix + route, json=body).status_code == 403
    client.post(f"{prefix}/dicom-connections/{archive['id']}/connect")
    assert remote[2][-1][2]["Authorization"] == "Bearer test-only-archive-token"


def test_manager_can_use_saved_archive_but_cannot_choose_server(client, http, remote):
    project = client.post("/api/projects", {"name": "Archive"})
    prefix = f"/api/projects/{project['id']}"
    server = {"name": "Archive", "url": "https://archive.example/dicom-web"}
    archive = client.post(prefix + "/dicom-connections", server)
    account = {"username": "manager", "password": "test-password-1234"}
    user = client.post("/api/auth/users", account)
    client.request("PUT", prefix + "/members", {"user_id": user["id"], "roles": ["manager"]})
    client.post("/api/auth/login", account)
    assert client.get(prefix + "/dicom-connections") == {
        "connections": [archive],
        "can_add": False,
        "suggested_url": "",
    }
    assert http.post(prefix + "/dicom-connections", json=server).status_code == 403
    assert http.post(prefix + "/dicom-series", json={"series_uid": "1.2.3"}).status_code == 403
    assert len(remote[2]) == 1
    client.post(f"{prefix}/dicom-connections/{archive['id']}/connect")
    assert len(remote[2]) == 2


def test_dicomweb_handles_multipart_auth_errors_and_size_bounds():
    contents, _, ref = archive()
    uid = str(pydicom.dcmread(io.BytesIO(contents[0])).SOPInstanceUID)

    def respond(request):
        assert request.headers["Authorization"] == "Bearer test-token"
        if request.url.path.endswith("/instances"):
            return httpx.Response(
                200,
                json=[]
                if request.url.params.get("offset") != "0"
                else [{"00080018": {"Value": [uid]}}],
            )
        body = (
            b"--test\r\nContent-Type: application/dicom\r\n\r\n" + contents[0] + b"\r\n--test--\r\n"
        )
        return httpx.Response(
            200,
            content=body,
            headers={"Content-Type": 'multipart/related; type="application/dicom"; boundary=test'},
        )

    source = DicomwebClient(
        "https://source.example",
        {"Authorization": "Bearer test-token"},
        transport=httpx.MockTransport(respond),
    )
    assert source.instances(ref, lambda part: None) == [contents[0]]
    with pytest.raises(DomainError, match="size limit"):
        source.get("/file", limit=3)
    source = DicomwebClient(
        "https://source.example", transport=httpx.MockTransport(lambda request: httpx.Response(401))
    )
    with pytest.raises(DomainError, match="credentials"):
        source.check()


@pytest.mark.parametrize("floating,reverse", [(False, False), (True, False), (True, True)])
def test_nifti_viewing_copy_preserves_geometry_and_intensity_with_bounded_rounding(
    floating, reverse
):
    image = np.arange(60, dtype=np.float32).reshape(5, 4, 3) - 20
    if floating:
        image = image / 7.1
    affine = np.diag([-0.8, -1.2, -3 if reverse else 3, 1])
    affine[:3, 3] = [125, -90, 35]
    contents = viewing_series(image, affine, "NIfTI case", "case-id", lambda part: None)
    for index, content in enumerate(contents):
        ds = pydicom.dcmread(io.BytesIO(content))
        assert ds.Modality == "OT" and str(ds.SOPClassUID) == "1.2.840.10008.5.1.4.1.1.7"
        restored = ds.pixel_array.T * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        np.testing.assert_allclose(
            restored, image[:, :, index], atol=float(ds.RescaleSlope) / 2 + 1e-6
        )
        lps = np.diag([-1, -1, 1, 1]) @ affine
        np.testing.assert_allclose(ds.ImagePositionPatient, (lps @ [0, 0, index, 1])[:3])
        np.testing.assert_allclose(ds.ImageOrientationPatient, [1, 0, 0, 0, 1, 0])


def opening_window(image):
    """The values a viewing copy shows from black to white when it opens."""
    image = np.asarray(image, dtype=np.float32)
    contents = viewing_series(image, np.eye(4), "Window", "case-id", lambda part: None)
    shown = set()
    for index, content in enumerate(contents):
        ds = pydicom.dcmread(io.BytesIO(content))
        centre, width = float(ds.WindowCenter), float(ds.WindowWidth)
        assert width >= 1
        # DICOM's linear window function, which the viewers apply.
        shown.add((centre - 0.5 - (width - 1) / 2, centre - 0.5 + (width - 1) / 2))
        # The window is the only thing chosen from the data: the values are all there.
        restored = ds.pixel_array.T * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        np.testing.assert_allclose(
            restored, image[:, :, index], atol=float(ds.RescaleSlope) / 2 + 1e-6
        )
    # One window for the whole series.
    (window,) = shown
    return window


def body(air, tissue, bone, shape=(40, 40, 6)):
    """A body of soft tissue with a bone in it, surrounded by air."""
    volume = np.full(shape, air, dtype=np.float32)
    volume[8:32, 8:32, :] = tissue + np.arange(24 * 24 * shape[2]).reshape(24, 24, -1) % 40
    volume[18:22, 18:22, :] = bone
    return volume


def test_nifti_viewing_copy_of_a_ct_opens_in_the_soft_tissue_window():
    # Hounsfield units, whole numbers: air at -1024, soft tissue near 40, bone at 1200.
    assert opening_window(body(-1024, 20, 1200)) == (-160, 239)
    # The padding some scanners write outside the field of view is below air.
    padded = body(-1024, 20, 1200)
    padded[:2] = -3024
    assert opening_window(padded) == (-160, 239)
    # The limits of the rule: air at -900 and something as dense as 200.
    assert opening_window(body(-900, 20, 200)) == (-160, 239)


@pytest.mark.parametrize(
    "volume",
    [
        # A CT stored with an offset, so that air is 0: its values are not Hounsfield units.
        body(0, 1044, 2224),
        # Air and soft tissue only: nothing denser than 200.
        body(-1024, 20, 199),
        # No air around the body.
        body(-899, 20, 1200),
        # Hounsfield values that are not whole numbers, as after resampling.
        body(-1024, 20, 1200) + 0.25,
    ],
    ids=["offset", "no-bone", "no-air", "resampled"],
)
def test_nifti_viewing_copy_that_is_no_hounsfield_ct_opens_on_its_own_values(volume):
    low, high = (float(value) for value in np.percentile(volume, (0.5, 99.5)))
    assert low < high
    assert opening_window(volume) == pytest.approx((low, high), abs=1e-3)
    assert opening_window(volume) != pytest.approx((-160, 239), abs=1)


def test_nifti_viewing_copy_window_leaves_out_a_bright_outlier():
    # An MRI whose tissue reaches 800, with one voxel a scanner artefact made far brighter.
    volume = np.random.default_rng(3).integers(0, 801, (40, 40, 6)).astype(np.float32)
    volume[5, 5, 2] = 30000
    lower, upper = opening_window(volume)
    assert (lower, upper) == pytest.approx(tuple(np.percentile(volume, (0.5, 99.5))), abs=1e-3)
    assert 0 <= lower < 10 and 780 < upper <= 800


def test_nifti_viewing_copy_window_of_values_that_are_not_whole_numbers():
    # Intensities scaled to 0..1: the window is narrower than one unit and still shows them.
    volume = np.random.default_rng(5).random((40, 40, 6), dtype=np.float32)
    lower, upper = opening_window(volume)
    assert (lower, upper) == pytest.approx(tuple(np.percentile(volume, (0.5, 99.5))), abs=1e-6)
    assert 0 < lower < 0.01 and 0.99 < upper < 1
    # A range of a thousandth.
    tiny = volume / 1000
    lower, upper = opening_window(tiny)
    assert (lower, upper) == pytest.approx(tuple(np.percentile(tiny, (0.5, 99.5))), abs=1e-9)
    assert upper - lower > 0.0009


def test_nifti_viewing_copy_window_without_a_spread_of_values():
    # Fewer than one voxel in two hundred differs: both percentiles are the same value,
    # and the window is the full range.
    sparse = np.zeros((40, 40, 6), dtype=np.float32)
    sparse[3, 3, 3] = 100
    assert opening_window(sparse) == (0, 100)
    # Two values only, as in a mask opened as an image.
    binary = np.zeros((40, 40, 6), dtype=np.float32)
    binary[10:30, 10:30, :] = 1
    assert opening_window(binary) == (0, 1)
    # A constant volume has nothing to show; its window is still a valid one.
    assert opening_window(np.full((5, 4, 3), 7, dtype=np.float32)) == (7, 7)
    assert opening_window(np.zeros((5, 4, 3), dtype=np.float32)) == (0, 0)


def test_nifti_ohif_cache_keeps_original_asset_and_reuses_dicom(client, http, monkeypatch):
    monkeypatch.setattr("monailabel.viewers.ohif.OhifManager.ensure", lambda *args: None)
    project = client.post("/api/projects", {"name": "NIfTI in OHIF"})
    source = nib.Nifti1Image(
        np.arange(60, dtype=np.float32).reshape(5, 4, 3) / 3.7, np.eye(4)
    ).to_bytes()
    response = http.post(
        f"/api/projects/{project['id']}/assets/upload", params={"name": "case.nii"}, content=source
    )
    assert response.status_code == 201
    asset = response.json()
    first = client.wait(client.post(f"/api/assets/{asset['id']}/viewer?name=ohif", {})["id"])
    record = client.get(f"/api/assets/{asset['id']}/dicom")
    assert record["derived_from_nifti"]
    again = client.wait(client.post(f"/api/assets/{asset['id']}/viewer?name=ohif", {})["id"])
    assert first["url"] == again["url"]
    assert len(http.app.state.services.store.list(DicomSeries, project["id"])) == 1
    assert client.get(f"/api/assets/{asset['id']}") == asset
    assert http.get(f"/api/assets/{asset['id']}/image").content == source


def test_ohif_study_browser_is_scoped_to_the_selected_asset(client, http, monkeypatch):
    monkeypatch.setattr("monailabel.viewers.ohif.OhifManager.ensure", lambda *args: None)
    source = nib.Nifti1Image(np.zeros((5, 4, 3), dtype=np.float32), np.eye(4)).to_bytes()
    assets, series = [], []
    # The same source may legitimately exist in separate annotation projects.
    for name in ("Annotation", "Comparison"):
        project = client.post("/api/projects", {"name": name})
        asset = http.post(
            f"/api/projects/{project['id']}/assets/upload",
            params={"name": "case.nii"},
            content=source,
        ).json()
        client.wait(client.post(f"/api/assets/{asset['id']}/viewer?name=ohif", {})["id"])
        assets.append(asset)
        series.append(client.get(f"/api/assets/{asset['id']}/dicom"))
    assert len(client.get("/api/dicomweb/studies")) == 2
    for asset, own, other in [(assets[0], series[0], series[1]), (assets[1], series[1], series[0])]:
        base = f"/api/assets/{asset['id']}/dicomweb"
        rows = client.get(base + "/studies")
        assert [r["0020000D"]["Value"][0] for r in rows] == [own["study_uid"]]
        assert len(client.get(base + f"/studies/{own['study_uid']}/metadata")) == 3
        assert http.get(base + f"/studies/{other['study_uid']}/metadata").status_code == 403
        assert client.get(base + "/studies?StudyInstanceUID=" + other["study_uid"]) == []
    client.post("/api/auth/users", {"username": "outsider", "password": "outsider-password"})
    client.post("/api/auth/login", {"username": "outsider", "password": "outsider-password"})
    assert http.get(base + "/studies").status_code == 403
    client.post("/api/auth/logout")
    assert http.get(base + "/studies").status_code == 401


def test_bounded_search_and_nonadvancing_pages(monkeypatch):
    _, row, _ = archive()
    client = DicomwebClient("https://archive.example")

    def pages(path, params):
        start = int(params["offset"])
        return [
            row | {"0020000E": {"vr": "UI", "Value": [f"1.2.{index}"]}}
            for index in range(start, start + 100)
        ]

    monkeypatch.setattr(client, "rows", pages)
    records, truncated = client.search(DicomFilters())
    assert len(records) == 1000 and truncated
    monkeypatch.setattr(client, "rows", lambda *a: [row])
    with pytest.raises(DomainError, match="not advancing"):
        client.search(DicomFilters())


def test_batch_partial_failure_keeps_completed_series(client, http, remote, monkeypatch):
    from monailabel.core.models import Asset

    _, ref, _ = remote
    project = client.post("/api/projects", {"name": "Partial import"})
    prefix = f"/api/projects/{project['id']}/dicom-connections"
    connection = client.post(prefix, {"name": "Archive", "url": "https://archive.example"})
    original = DicomwebClient.instances

    def instances(self, selected, progress):
        if selected.series_uid == "9.9":
            raise DomainError("Archive instance unavailable")
        return original(self, selected, progress)

    monkeypatch.setattr(DicomwebClient, "instances", instances)
    result = client.wait(
        client.post(
            prefix + "/" + connection["id"] + "/imports",
            {
                "series": [ref.model_dump(), {"study_uid": "9.8", "series_uid": "9.9"}],
            },
        )["id"]
    )
    assert len(result["asset_ids"]) == 1 and len(result["failed"]) == 1
    assert len(http.app.state.services.store.list(Asset, project["id"])) == 1


@pytest.mark.parametrize("split", ["pool", "train"])
def test_dicom_duplicate_image_respects_existing_group_and_learning_split(
    client, http, remote, split
):
    from monailabel.dicom.series import read_series

    contents, ref, _ = remote
    project = client.post("/api/projects", {"name": "Same source in two formats"})
    prefix = f"/api/projects/{project['id']}"
    volume = read_series(contents)
    source = nib.Nifti1Image(volume.image, volume.affine).to_bytes()
    response = http.post(
        prefix + "/assets/upload",
        params={"name": "same.nii", "group_id": "known-patient", "split": split},
        content=source,
    )
    assert response.status_code == 201
    connection = client.post(
        prefix + "/dicom-connections", {"name": "Archive", "url": "https://archive.example"}
    )
    result = client.wait(
        client.post(
            prefix + "/dicom-connections/" + connection["id"] + "/imports",
            {"series": [ref.model_dump()]},
        )["id"]
    )
    if split == "train":
        assert not result["asset_ids"] and "learning split" in result["failed"][0]["error"]
    else:
        imported = client.get("/api/assets/" + result["asset_ids"][0])
        assert imported["group_id"] == "known-patient"


@pytest.mark.parametrize("method", ["MANUAL", "SEMIAUTOMATIC"])
def test_reviewed_seg_export_roundtrips_source_instances(http, client, remote, method):
    import highdicom as hd

    _, ref, _ = remote
    project = client.post(
        "/api/projects",
        {
            "name": "SEG",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 3, "name": "First"},
                {"id": 7, "name": "Second"},
            ],
        },
    )
    path = f"/api/projects/{project['id']}/dicom-connections"
    connection = client.post(path, {"name": "Test", "url": "https://archive.example/dicom-web"})
    job = client.post(path + "/" + connection["id"] + "/imports", {"series": [ref.model_dump()]})
    asset = "/api/assets/" + client.wait(job["id"])["asset_ids"][0]
    source = client.get(asset + "/dicom")
    mask = np.zeros((5, 4, 3), np.uint8)
    mask[0, 2, 0] = 3
    mask[2:4, 1:3, 2] = 7
    ann = client.post(
        asset + "/review", {"base_revision": 0, "mask": mask.tolist(), "covered_labels": [0, 3, 7]}
    )
    params = {"annotation_id": ann["id"], "method": method}
    url = asset + "/segmentation.dcm"
    assert http.get(url, params=params).status_code == 409
    client.post("/api/annotations/" + ann["id"] + "/decision", {"verdict": "accepted"})
    response = http.get(url, params=params)
    assert response.status_code == 200, response.text[:180]
    assert response.headers["content-type"] == "application/dicom"
    seg = hd.seg.segread(io.BytesIO(response.content))
    assert seg.FrameOfReferenceUID == source["frame_of_reference_uid"]
    assert seg.StudyInstanceUID == source["study_uid"]
    assert seg.SeriesInstanceUID != source["series_uid"]
    assert [s.SegmentLabel for s in seg.SegmentSequence] == ["First", "Second"]
    frames = seg.get_pixels_by_source_instance(source["instance_uids"])
    for index, label in enumerate((3, 7)):
        assert np.array_equal(frames[..., index].transpose(2, 1, 0), mask == label)
    client.post(
        asset + "/review", {"base_revision": 1, "mask": mask.tolist(), "covered_labels": [0, 3, 7]}
    )
    assert http.get(url, params=params).status_code == 409
