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

"""Submission and review of masks from existing viewers on disposable projects."""

import gzip
import io
import json
import os
import secrets

import httpx
import nibabel as nib
import numpy as np
import pytest
import test_dicom_connections
from conftest import VideoStack
from PIL import Image
from volume_fixture import reference_mask, small_project

from monailabel.client.client import Client
from monailabel.core.models import ModelRecord

pytestmark = pytest.mark.browser_e2e
remote = test_dicom_connections.remote


@pytest.fixture
def workspace(tmp_path, install_test_model):
    from playwright.sync_api import sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            user = client.get("/api/auth/me")
            pid = small_project(client)["project_id"]
            install_test_model(stack.app.state.services, pid)
            prefix = f"/api/projects/{pid}"
            member = client.request(
                "PUT", prefix + "/members", {"user_id": user["id"], "roles": ["manager"]}
            )
            assets = client.get(prefix + "/assets")
            if os.environ.get("MONAILABEL_TEST_NNINTERACTIVE_GPU") == "1":
                with stack.app.state.services.store.transaction() as db:
                    db.insert(
                        ModelRecord(
                            project_id=pid,
                            name="nnInteractive",
                            provider="nninteractive",
                            label_ids=[0],
                        )
                    )
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 950})
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.on("dialog", lambda dialog: dialog.accept())
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                yield stack.url, client, pid, member, assets, page
                assert not errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def save_draft(client, asset, mask, mode="annotation"):
    path = "/api/assets/" + asset["id"] + "/mask-draft?mode=" + mode
    slot = client.get(path)
    response = client.http.post(
        path + "&base_revision=" + str(asset["revision"]),
        content=mask.tobytes(),
        headers={
            "X-Draft-Version": slot["draft"]["id"] if slot["draft"] else "new",
            "X-Draft-Owner": slot["user_id"],
        },
    )
    response.raise_for_status()
    return response.json()


def test_annotator_can_generate_and_send_one_mask(workspace):
    from playwright.sync_api import expect

    url, client, pid, _, _, page = workspace
    prefix = f"/api/projects/{pid}"
    account = {"username": "annotator", "password": secrets.token_urlsafe(18)}
    user = client.post("/api/auth/users", account)
    member = client.request(
        "PUT", prefix + "/members", {"user_id": user["id"], "roles": ["annotator"]}
    )
    available = client.get(prefix + "/agents")["preparable"]
    existing = "/api/assets/" + available[0]
    client.post(
        existing + "/review",
        {
            "base_revision": 0,
            "covered_labels": [0, 1, 2],
            "mask": reference_mask(existing),
        },
    )
    mine = available[-1]
    client.request(
        "PUT",
        prefix + "/assignments",
        {
            "task": "annotate",
            "membership_id": member["id"],
            "targets": [{"asset_id": mine, "previous_id": None}],
        },
    )
    assert page.request.post(url + "/api/auth/login", data=account).ok
    page.goto(url + "/agents?agent=prepare&project=" + pid)
    # An annotator generates masks, and is offered nothing that is a manager's to start.
    expect(page.locator("#page-title")).to_contain_text("Batch segmentation")
    expect(page.locator('[data-action="agent-rank"]')).to_have_count(0)
    page.get_by_role("button", name="Generate masks").click()
    form = page.locator("#action-form")
    form.locator('[name="limit"]').fill("2")
    expect(form).to_contain_text("2 predictions")
    submit = form.locator('button[type="submit"]')
    submit.click()
    rows = page.locator(".mask-row")
    expect(rows).to_have_count(2, timeout=15000)
    expect(page.get_by_role("button", name="Open next")).to_have_count(0)
    sample = rows.first.locator("h3").inner_text()
    assert sample == client.get("/api/assets/" + mine)["name"]
    rows.first.locator("input").check()
    page.get_by_role("button", name="Send to pending review").click()
    expect(form).to_contain_text(sample)
    expect(form.locator(".mask-confirmation > div")).to_have_count(1)
    submit.click()
    expect(page.locator("#content tbody tr").filter(has_text=sample)).to_contain_text(
        "Pending review"
    )
    expect(page.locator("#content tbody tr")).to_have_count(2)
    expect(page.locator('[data-search="review"]')).to_have_value("")
    assert sum(bool(a["annotation_id"]) for a in client.get(prefix + "/assets")) == 2
    page.locator('nav [data-page="work"]').click()
    expect(page.locator("#pending-title span")).to_have_text("2")
    expect(page.locator(".case-assignments")).to_have_count(0)
    expect(rows).to_have_count(1)
    expect(rows).not_to_contain_text(sample)

    # Simulate a viewer saving edits after the user selected an unchanged prediction.
    rows.locator("input").check()
    client.post("/api/auth/login", account)
    (proposal,) = client.get(prefix + "/agents")["generated"]
    draft = client.post(f"/api/proposals/{proposal}/start-draft")
    asset = client.get("/api/assets/" + draft["asset_id"])
    mask = np.zeros(asset["spatial_shape"], np.uint8)
    mask[0, 0, 0] = 1
    save_draft(client, asset, mask)
    page.locator("#refresh").click()
    expect(rows.locator("input")).to_be_disabled()
    expect(rows.locator("input")).not_to_be_checked()
    expect(page.locator('[data-action="agent-send"]')).to_have_count(0)
    expect(page.get_by_role("heading", name="Continue editing")).to_have_count(0)
    rows.get_by_role("button", name="More options").click()
    expect(form.get_by_role("button", name="Suggest edits on nearby slices")).to_be_visible()
    expect(form.get_by_role("button", name="Record checked labels")).to_be_visible()


def test_viewer_draft_coverage_and_pins(workspace, tmp_path):
    from playwright.sync_api import expect

    url, client, pid, _, assets, page = workspace
    asset = assets[0]
    base = "/api/assets/" + asset["id"]
    page.goto(url + f"/datasets?project={pid}")
    row = page.locator(f'tr:has([data-action="sample-details"][data-id="{asset["id"]}"])')
    expect(row.get_by_role("button", name="Slicer", exact=True)).to_be_visible()
    expect(row.get_by_role("button", name="OHIF", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Editor", exact=True)).to_have_count(0)
    row.locator('[data-action="sample-details"]').click()
    page.locator('[data-action="case-location"]').click()
    form = page.locator("#action-form")
    for axis in range(3):
        form.locator(f'[name="pos{axis}"]').fill(str(axis + 1))
    form.locator('[name="structure"]').select_option("1")
    form.locator('[name="note"]').fill("Review this edge <here>")
    form.locator('[name="help"]').check()
    form.locator('[type="submit"]').click()
    page.locator('[data-action="case-pin"]').click()
    expect(form).to_contain_text("Review this edge <here>")
    expect(form).to_contain_text("1, 2, 3")
    form.locator('[type="submit"]').click()
    expect(page.locator('[data-action="case-pin"]')).to_have_count(0)
    mask = np.asarray(reference_mask(base), dtype=np.uint8)
    draft = save_draft(client, asset, mask)
    page.reload()
    page.get_by_role("button", name="More options").click()
    page.get_by_role("button", name="Record checked labels").click()
    form.locator('[name="label1"]').select_option("present")
    form.locator('[name="label2"]').select_option("uncertain")
    page.screenshot(path=tmp_path / "coverage.png")
    form.locator('[type="submit"]').click()
    expect(page.locator("#dialog")).not_to_be_visible()
    saved = client.get(base + "/annotations")[-1]
    assert saved["covered_labels"] == [0, 1]
    assert saved["uncertain_labels"] == [2]
    assert client.get(f"/api/projects/{pid}/drafts")[0]["id"] == draft["id"]
    save_draft(client, client.get(base), mask, mode="review")
    page.goto(url + f"/work?project={pid}")
    page.locator("tr").filter(has_text="Review · Revision").get_by_role(
        "button", name="More options"
    ).click()
    page.get_by_role("button", name="Record checked labels").click()
    for label in [1, 2]:
        form.locator(f'[name="label{label}"]').select_option("present")
    form.locator('[type="submit"]').click()
    expect(page.locator("#dialog")).not_to_be_visible()
    assert client.get(f"/api/projects/{pid}/decisions")[-1]["verdict"] == "accepted"


def test_viewer_proposal_correction_analytics(workspace, tmp_path):
    from playwright.sync_api import expect

    url, client, pid, _, assets, page = workspace
    path = "/api/assets/" + assets[0]["id"]
    proposal = client.wait(client.post(path + "/annotate", {})["id"])
    mask = np.asarray(reference_mask(path), dtype=np.uint8)
    response = client.http.post(
        path + "/review-mask",
        params={
            "proposal_id": proposal["proposal_id"],
            "base_revision": 0,
            "covered_labels": [0, 1, 2],
        },
        content=mask.tobytes(),
    )
    response.raise_for_status()
    mask[0, 0, 0] = 1
    client.http.post(
        path + "/review-complete",
        headers={
            "X-MONAILABEL-REVIEW": json.dumps({"base_revision": 1, "covered_labels": [0, 1, 2]})
        },
        content=mask.tobytes(),
    ).raise_for_status()
    page.goto(url + f"/?project={pid}")
    page.locator('[data-action="work-corrections"]').click()
    expect(page.locator("#action-form")).to_contain_text("Test segmenter")
    page.screenshot(path=tmp_path / "corrections.png")


def test_blind_reader_and_reconciliation(workspace, tmp_path):
    from playwright.sync_api import expect

    url, client, pid, member, assets, page = workspace
    prefix = "/api/projects/" + pid
    creds = {"username": "second-reader", "password": secrets.token_urlsafe(20)}
    user = client.post("/api/auth/users", creds)
    other = client.request(
        "PUT", prefix + "/members", {"user_id": user["id"], "roles": ["annotator"]}
    )
    asset = assets[0]
    mask = np.asarray(reference_mask(asset["id"]), dtype=np.uint8)
    page.goto(url + f"/datasets?project={pid}")
    page.locator(f'[data-action="sample-details"][data-id="{asset["id"]}"]').click()
    page.locator('[data-action="case-pair"]').click()
    form = page.locator("#action-form")
    form.locator('[name="reader1"]').select_option(member["id"])
    form.locator('[name="reader2"]').select_option(other["id"])
    form.locator('[type="submit"]').click()
    page.locator('[data-action="case-read"]').click()
    expect(form.get_by_role("button", name="Slicer", exact=True)).to_be_visible()
    save_draft(client, asset, mask)
    form.get_by_role("button", name="Refresh draft").click()
    expect(form).to_contain_text("Private annotation draft")
    for label in [1, 2]:
        form.locator(f'[name="label{label}"]').select_option("present")
    form.locator('[type="submit"]').click()
    expect(page.locator("#dialog")).not_to_be_visible()
    expect(page.locator('[data-action="case-reconcile"]')).to_have_count(0)
    second = page.context.browser.new_page()
    try:
        assert second.request.post(url + "/api/auth/login", data=creds).ok
        second.goto(url + f"/work?project={pid}")
        second.locator('[data-action="case-read"]').click()
        other_form = second.locator("#action-form")
        expect(other_form).not_to_contain_text("Private annotation draft")
        expect(other_form.get_by_role("link")).to_have_count(0)
        data = nib.Nifti1Image(np.zeros_like(mask), np.array(asset["affine"])).to_bytes()
        other_form.locator('[name="mask"]').set_input_files(
            {"name": "mask.nii.gz", "mimeType": "application/gzip", "buffer": gzip.compress(data)}
        )
        for label in [1, 2]:
            other_form.locator(f'[name="label{label}"]').select_option("absent")
        other_form.locator('[type="submit"]').click()
        expect(second.locator("#dialog")).not_to_be_visible()
        expect(second.locator('[data-action="case-reconcile"]')).to_have_count(0)
    finally:
        second.close()
    page.reload()
    page.locator('[data-action="case-reconcile"]').click()
    for letter, reference in [("A", mask), ("B", np.zeros_like(mask))]:
        with page.expect_download() as download:
            form.get_by_role("link", name="Download " + letter).click()
        result = tmp_path / download.value.suggested_filename
        download.value.save_as(result)
        volume = nib.load(result)
        np.testing.assert_allclose(volume.affine, asset["affine"])
        np.testing.assert_array_equal(np.asarray(volume.dataobj), reference)
    form.locator('[name="mask"]').set_input_files(tmp_path / "reading-A.nii")
    for label in [1, 2]:
        form.locator(f'[name="label{label}"]').select_option("present")
    page.screenshot(path=tmp_path / "reconcile.png")
    form.locator('[type="submit"]').click()
    expect(page.locator("#dialog")).not_to_be_visible()
    assert client.get(prefix + "/decisions") == []
    assert client.get("/api/assets/" + asset["id"] + "/annotations")[-1]["consensus_id"]


def test_2d_label_map_import_and_stale_draft_recovery(workspace):
    from playwright.sync_api import expect

    url, client, pid, _, _, page = workspace
    image = Image.new("RGB", (150, 80), (24, 70, 135))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    asset = client.http.post(
        f"/api/projects/{pid}/assets/upload",
        params={"name": "test.png", "group_id": "slide"},
        content=stream.getvalue(),
    ).json()
    path = "/api/assets/" + asset["id"]
    mask = np.zeros((80, 150), np.uint8)
    mask[40, 75] = 1
    save_draft(client, asset, mask)
    page.goto(url + f"/work?project={pid}")
    page.get_by_role("button", name="More options").click()
    page.get_by_role("button", name="Record checked labels").click()
    form = page.locator("#action-form")
    form.locator('[name="label1"]').select_option("present")
    client.post(
        path + "/review",
        {"base_revision": 0, "covered_labels": [0, 1], "mask": np.zeros_like(mask).tolist()},
    )
    form.locator('[type="submit"]').click()
    expect(form.locator(".form-error")).to_contain_text("revision")
    page.reload()
    page.get_by_role("button", name="More options").click()
    with page.expect_download() as result:
        page.get_by_role("link", name="Download", exact=True).click()
    with Image.open(result.value.path()) as downloaded:
        assert downloaded.size == image.size and downloaded.getpixel((75, 40)) == 1
    page.goto(url + f"/datasets?project={pid}")
    page.locator('[data-search="datasets"]').fill("test.png")
    page.locator(f'[data-action="sample-details"][data-id="{asset["id"]}"]').click()
    form.locator('[data-action="case-import"]').click()
    form.locator('[name="mask"]').set_input_files(
        {"name": "qupath.png", "mimeType": "image/png", "buffer": result.value.path().read_bytes()}
    )
    form.locator('[name="label1"]').select_option("present")
    form.locator('[type="submit"]').click()
    expect(page.locator("#dialog")).not_to_be_visible()
    assert client.get(path)["revision"] == 2


@pytest.mark.skipif(
    os.environ.get("MONAILABEL_TEST_NNINTERACTIVE_GPU") != "1",
    reason="Opt-in local nnInteractive GPU preview",
)
def test_nninteractive_preview_with_signed_hints(workspace):
    url, client, pid, _, assets, page = workspace
    asset = assets[0]
    model = next(
        m for m in client.get(f"/api/projects/{pid}/models") if m["provider"] == "nninteractive"
    )
    channels = np.zeros((2, *asset["spatial_shape"]), np.uint8)
    channels[0, 2, 3, 4] = 1
    channels[1, 2, 3, 5] = 2
    path = "/api/assets/" + asset["id"]
    meta = {
        "model_id": model["id"],
        "label_id": 1,
        "session_id": secrets.token_hex(16),
        "base_revision": 0,
        "points": [[2, 3, 4]],
    }
    response = page.request.post(
        url + path + "/refine", headers={"X-Edit": json.dumps(meta)}, data=channels.tobytes()
    )
    assert response.ok
    result = client.wait(response.json()["id"], timeout=150)
    mask = page.request.get(url + "/api/proposals/" + result["proposal_id"] + "/mask.bin")
    assert mask.ok and len(mask.body()) == channels[0].size
    assert client.get(path)["revision"] == 0


def test_discovery_shortlist_waits_for_confirmed_import(workspace, remote):
    from playwright.sync_api import expect

    url, client, _, _, _, page = workspace
    pid = client.post("/api/projects", {"name": "Discovery"})["id"]
    prefix = f"/api/projects/{pid}"
    client.post(
        prefix + "/dicom-connections",
        {
            "name": "CT collection",
            "url": "https://archive.example/dicom-web",
            "authentication": "none",
        },
    )
    page.goto(url + "/?project=" + pid)
    page.locator('[data-action="agent-acquire"]').click()
    form = page.locator("#action-form")
    submit = form.locator('button[type="submit"]')
    submit.click()
    form.locator('[name="modality"]').select_option("CT")
    form.locator('[name="dicomLimit"]').fill("1")
    form.locator("#dicom-shortlist").click()
    expect(form.locator(".agent-note")).to_contain_text("Suggested series")
    expect(form.locator("[data-dicom-series]")).to_be_checked()
    assert client.get(prefix + "/assets") == []
    with page.expect_response(
        lambda r: r.url.endswith("/imports") and r.request.method == "POST"
    ) as imported:
        submit.click()
    job = imported.value
    assert job.ok, job.text()
    assert len(client.wait(job.json()["id"])["asset_ids"]) == 1
    assert client.get(prefix + "/assets")[0]["spatial_shape"] == [5, 4, 3]


def test_correction_agent_updates_only_selected_slice_and_undoes(workspace):
    from playwright.sync_api import expect

    url, client, pid, _, _, page = workspace
    image = np.arange(16 * 16 * 5, dtype=np.int16).reshape(16, 16, 5)
    uploaded = client.http.post(
        f"/api/projects/{pid}/assets/upload",
        params={"name": "correction.nii"},
        content=nib.Nifti1Image(image, np.eye(4)).to_bytes(),
    )
    uploaded.raise_for_status()
    path = "/api/assets/" + uploaded.json()["id"]
    mask = np.zeros(image.shape, np.uint8)
    mask[4:10, 4:10, :] = 1
    client.post(
        path + "/review", {"base_revision": 0, "mask": mask.tolist(), "covered_labels": [0, 1]}
    )
    mask[3, 4:9, 2] = 1
    save_draft(client, client.get(path), mask)

    def draft():
        current = client.get(path + "/mask-draft?mode=annotation")["draft"]
        result = client.http.get(path + "/drafts/" + current["id"] + "?mode=annotation")
        result.raise_for_status()
        return np.frombuffer(result.content, np.uint8).reshape(mask.shape)

    page.goto(url + "/work?project=" + pid)
    page.get_by_role("button", name="More options").click()
    page.get_by_role("button", name="Suggest edits on nearby slices").click()
    form = page.locator("#action-form")
    form.locator('[name="index"]').fill("2")
    submit = form.locator('button[type="submit"]')
    submit.click()
    expect(form.locator(".agent-preview img")).to_have_count(2)
    expect(form.locator(".agent-preview img").first).not_to_have_js_property("naturalWidth", 0)
    submit.click()
    expect(form.locator(".form-error")).to_contain_text("Select a slice")
    assert np.array_equal(draft(), mask)
    form.locator('[name="selected"][value="3"]').check()
    submit.click()
    undo = form.get_by_label("Undo this update")
    expect(undo).to_be_visible()
    changed = mask.copy()
    changed[3, 4:9, 3] = 1
    assert np.array_equal(draft(), changed)
    undo.check()
    form.get_by_role("button", name="Done").click()
    expect(form).not_to_be_visible()
    assert np.array_equal(draft(), mask)
    assert client.get(path)["revision"] == 1
