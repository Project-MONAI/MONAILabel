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

"""Importing a whole slide from the workspace page."""

import os

import httpx
import pytest
from conftest import VideoStack
from slide_fixture import LZW, picture, pyramid, write_slide

from monailabel.client.client import Client

pytestmark = pytest.mark.browser_e2e

MiB = 1024 * 1024


def test_a_slide_is_imported_listed_and_held_to_the_server_limit(tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    # A picture of a few thousand pixels then counts as too large to decode whole.
    monkeypatch.setattr("monailabel.server.slides.service.MAX_IMAGE_PIXELS", 5000)
    slide = tmp_path / "biopsy.svs"
    write_slide(slide, pyramid(picture(150, 200), 3, tile=32, compression=LZW))
    # Sparse files: the page refuses them by size, so their bytes are never read.
    oversized, photo = tmp_path / "oversized.svs", tmp_path / "photo.png"
    for path, size in ((oversized, 130 * MiB), (photo, 129 * MiB)):
        path.touch()
        os.truncate(path, size)
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            labels = [{"id": 0, "name": "background"}, {"id": 1, "name": "tumor"}]
            project = client.post("/api/projects", {"name": "Slides", "labels": labels})
            stack.app.state.services.slides.max_bytes = 129 * MiB
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 940})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                uploads = []
                page.on(
                    "request",
                    lambda request: (
                        uploads.append(request.url) if "/assets/upload" in request.url else None
                    ),
                )
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/datasets?project=" + project["id"])
                page.locator('[data-action="dataset"]').first.click()
                form = page.locator("#action-form")
                expect(form).to_contain_text("whole slides can be larger")
                form.locator('[name="images"]').set_input_files([oversized, photo])
                form.locator('[type="submit"]').click()
                failures = form.locator("[data-import-status] li")
                expect(failures).to_have_count(2)
                expect(failures.nth(0)).to_have_text(
                    "oversized.svs — Whole slides must be at most 129 MiB."
                )
                expect(failures.nth(1)).to_have_text(
                    "photo.png — Each file must be at most 128 MiB."
                )
                assert uploads == [] and client.get(f"/api/projects/{project['id']}/assets") == []

                form.locator('[name="images"]').set_input_files(slide)
                form.locator('[type="submit"]').click()
                expect(form).not_to_be_visible()
                row = page.locator("tbody tr").filter(has_text="biopsy.svs")
                expect(row).to_contain_text("Whole slide · 150 × 200")
                expect(row.locator('[data-action="viewer"]')).to_have_text("QuPath")
                expect(row.locator('[data-action="ohif"]')).to_have_count(0)
                assert len(uploads) == 1 and errors == []
                asset = client.get(f"/api/projects/{project['id']}/assets")[0]
                assert asset["name"] == "biopsy.svs" and len(asset["slide"]["levels"]) == 3
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_a_slide_offers_region_work_only_and_its_region_is_reviewed_in_the_page(
    tmp_path, monkeypatch
):
    import io
    import json

    import numpy as np
    from PIL import Image
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setattr("monailabel.server.slides.service.MAX_IMAGE_PIXELS", 5000)
    slide = tmp_path / "biopsy.svs"
    write_slide(slide, pyramid(picture(150, 200), 3, tile=32, compression=LZW))
    photo = io.BytesIO()
    Image.fromarray(np.zeros((24, 32, 3), dtype=np.uint8)).save(photo, format="PNG")
    whole = ("case-pair", "case-import", "case-location")
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            labels = [{"id": 0, "name": "background"}, {"id": 1, "name": "tumor"}]
            project = client.post("/api/projects", {"name": "Slides", "labels": labels})
            prefix = f"/api/projects/{project['id']}"
            assets = {}
            for name, content in (
                ("biopsy.svs", slide.read_bytes()),
                ("photo.png", photo.getvalue()),
            ):
                response = http.post(
                    prefix + "/assets/upload", params={"name": name}, content=content
                )
                assert response.status_code == 201, response.text
                assets[name] = response.json()
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 940})
                errors, refusals = [], []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on(
                    "response",
                    lambda response: (
                        refusals.append(response.url) if response.status >= 400 else None
                    ),
                )
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/datasets?project=" + project["id"])
                dialog = page.locator("#dialog")

                def details(name):
                    identifier = assets[name]["id"]
                    page.locator(f'[data-action="sample-details"][data-id="{identifier}"]').click()
                    expect(dialog).to_contain_text(name)

                # The server refuses these for a slide, so the page gives the reason instead.
                details("biopsy.svs")
                expect(dialog).to_contain_text("one region at a time in QuPath")
                for action in whole:
                    expect(dialog.locator(f'[data-action="{action}"]')).to_have_count(0)
                expect(dialog.locator('[data-action="delete-files"]')).to_have_count(1)
                dialog.get_by_role("button", name="Close", exact=True).click()
                details("photo.png")
                expect(dialog).not_to_contain_text("one region at a time")
                for action in whole:
                    expect(dialog.locator(f'[data-action="{action}"]')).to_have_count(1)
                dialog.get_by_role("button", name="Close", exact=True).click()

                # A submitted region is reviewed on the stored pixels of its rectangle.
                region = {"x": 40, "y": 30, "width": 64, "height": 48}
                mask = np.zeros((48, 64), dtype=np.uint8)
                mask[4:20, 6:30] = 1
                metadata = {"region": region, "base_revision": 0, "covered_labels": [0, 1]}
                submitted = http.post(
                    f"/api/assets/{assets['biopsy.svs']['id']}/slide/region-submissions",
                    files={
                        "metadata": (None, json.dumps(metadata)),
                        "mask": ("mask.bin", mask.tobytes()),
                    },
                )
                assert submitted.status_code == 201, submitted.text
                page.reload()
                page.locator('nav [data-page="review"]').click()
                row = page.locator("tbody tr").filter(has_text="biopsy.svs")
                expect(row).to_contain_text("Region 40, 30 · 64 × 48 · Revision 1")
                row.locator('[data-action="review-unit"]').click()
                expect(dialog).to_contain_text("biopsy.svs · Region 1")
                expect(dialog).to_contain_text("Region at 40, 30 · 64 × 48 pixels · Revision 1")
                preview = page.locator("[data-review-inspection] img")
                expect(preview).to_have_js_property("naturalWidth", 64)
                expect(preview).to_have_js_property("naturalHeight", 48)
                # On a laptop the picture sits beside its controls: no scrolling to the decision.
                page.set_viewport_size({"width": 1536, "height": 864})
                assert dialog.evaluate("d => d.scrollHeight <= d.clientHeight")
                assert preview.evaluate("p => p.getBoundingClientRect().width") > 500
                # A tall region is held to the window's height as well.
                preview.evaluate("p => (p.style.aspectRatio = '1 / 2')")
                assert dialog.evaluate("d => d.scrollHeight <= d.clientHeight")
                preview.evaluate("p => (p.style.aspectRatio = '')")
                expect(
                    page.get_by_role("button", name="Save review", exact=True)
                ).to_be_in_viewport(ratio=1)
                page.set_viewport_size({"width": 1440, "height": 940})
                page.get_by_label("Decision", exact=True).select_option("accepted")
                page.get_by_role("button", name="Save review", exact=True).click()
                expect(dialog).not_to_be_visible()
                unit = client.get(prefix + "/review-units")[0]
                decisions = client.get(prefix + "/decisions")
                assert [(d["annotation_id"], d["verdict"]) for d in decisions] == [
                    (unit["annotation_id"], "accepted")
                ]
                page.locator('nav [data-page="datasets"]').click()
                row = page.locator("tbody tr").filter(has_text="biopsy.svs")
                expect(row).to_contain_text("Accepted")
                assert errors == [] and refusals == []
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
