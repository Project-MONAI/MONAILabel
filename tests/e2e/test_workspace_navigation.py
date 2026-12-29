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

"""Workspace navigation, bundled resources and administrator role assignment."""

import httpx
import pytest
from conftest import VideoStack
from volume_fixture import reference_mask, small_project

from monailabel.client.client import Client

pytestmark = pytest.mark.browser_e2e


def test_manager_review_and_removal_while_a_form_is_open(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            admin = Client(http=http)
            admin.post("/api/auth/setup", {"username": stack.username, "password": stack.password})
            manager = {"username": "review-manager", "password": stack.password}
            user = admin.post("/api/auth/users", manager)
            stack.app.state.services.presets.enabled = True
            project = small_project(admin)["project_id"]
            prefix = f"/api/projects/{project}"
            member = admin.request(
                "PUT", prefix + "/members", {"user_id": user["id"], "roles": ["manager"]}
            )
            asset = admin.get(prefix + "/assets")[0]
            path = f"/api/assets/{asset['id']}"
            admin.post(
                path + "/review",
                {
                    "base_revision": 0,
                    "covered_labels": [0, 1, 2],
                    "mask": reference_mask(path),
                },
            )
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                assert page.request.post(stack.url + "/api/auth/login", data=manager).ok
                page.goto(stack.url + f"/reviews?project={project}")
                page.locator("[data-review-selection]").check()
                with page.expect_response("**/review-decisions") as decision:
                    page.locator("[data-review-decision]").select_option("accepted")
                assert decision.value.ok
                assert decision.value.json()[0]["verdict"] == "accepted"

                page.locator('#workspace nav [data-page="datasets"]').click()
                page.locator('#content [data-action="dicom"]').click()
                expect(page.locator("#notice")).to_contain_text("administrator")
                expect(page.locator("#dialog")).not_to_be_visible()

                page.locator('#workspace nav [data-page="models"]').click()
                expect(page.locator("#content")).to_contain_text("Choose a model in your viewer")
                expect(page.locator("[data-model-id]")).to_have_count(6)
                # No model is marked as a default.
                expect(page.locator("#content .badge.Default")).to_have_count(0)
                page.locator('#content [data-action="model"]').click()
                expect(page.locator("#dialog")).to_be_visible()
                expect(page.locator('#dialog [data-id="endpoint"]')).to_have_count(0)
                http.delete(prefix + "/members/" + member["id"]).raise_for_status()
                expect(page.locator("#dialog")).not_to_be_visible(timeout=10000)
                expect(page.locator("#project-select")).to_have_value("")
                assert page.request.get(stack.url + prefix).status == 403
                assert admin.get(prefix + "/decisions")[0]["verdict"] == "accepted"
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_pages_links_model_notices_and_manual_accounts(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    stack.app.state.services.presets.enabled = True
    stack.app.state.services.presets.hosted = {}
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1600, "height": 1000})
                errors, failures = [], []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on(
                    "response",
                    lambda response: (
                        failures.append(response.url) if response.status >= 500 else None
                    ),
                )
                page.goto(stack.url)
                page.get_by_label("Username", exact=True).fill(stack.username)
                page.get_by_label("Password", exact=True).fill(stack.password)
                page.locator("#login-button").click()
                expect(page.locator("#workspace")).to_be_visible()
                response = page.request.post(
                    stack.url + "/api/projects", data={"name": "Navigation"}
                )
                assert response.status == 201
                project = response.json()
                page.reload()
                page.locator("#project-select").select_option(project["id"])
                for name in ("overview", "datasets", "models", "review", "activity", "team"):
                    page.locator(f'#workspace nav [data-page="{name}"]').click()
                    expect(page.locator("#content")).not_to_be_empty()
                    assert "Select a project" not in page.locator("#content").inner_text()

                page.get_by_role("button", name="Create user", exact=True).click()
                form = page.locator("#action-form")
                form.get_by_label("Username", exact=True).fill("manual-reviewer")
                form.get_by_label("Password", exact=True).fill(stack.password)
                form.get_by_role("button", name="Save", exact=True).click()
                expect(page.locator("#dialog")).not_to_be_visible()
                page.get_by_role("button", name="Assign roles", exact=True).click()
                form.get_by_label("User", exact=True).select_option(label="manual-reviewer")
                form.get_by_label("Annotator", exact=True).check()
                form.get_by_label("Reviewer", exact=True).check()
                form.get_by_role("button", name="Save", exact=True).click()
                expect(page.locator("#dialog")).not_to_be_visible()
                # The Accounts table lists the same user; the project row has the role actions.
                row = (
                    page.locator("#content tr")
                    .filter(has_text="manual-reviewer")
                    .filter(has_text="Edit roles")
                )
                expect(row).to_contain_text("Annotator")
                expect(row).to_contain_text("Reviewer")
                members = page.request.get(
                    stack.url + f"/api/projects/{project['id']}/members"
                ).json()
                assert next(
                    member["roles"] for member in members if member["username"] == "manual-reviewer"
                ) == ["annotator", "reviewer"]
                row.get_by_role("button", name="Remove access", exact=True).click()
                form.get_by_role("button", name="Remove access", exact=True).click()
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(row).to_have_count(0)

                page.locator('#workspace nav [data-page="datasets"]').click()
                page.locator('#content [data-action="dicom"]').click()
                expect(page.get_by_label("Server URL (DICOMweb)", exact=True)).to_be_visible()
                page.locator("#close-dialog").click()

                page.locator('#workspace nav [data-page="models"]').click()
                cards = page.locator("[data-model-id]")
                expect(cards).to_have_count(6)
                # The project's menu in the sidebar names the project: the page's title has
                # no line above it that repeats the name.
                expect(page.locator("#breadcrumb")).to_be_hidden()
                widths = cards.evaluate_all(
                    "cards => cards.map(card => card.getBoundingClientRect().width)"
                )
                assert max(widths) - min(widths) < 2
                page.screenshot(path=str(tmp_path / "model-library.png"), full_page=True)
                window = page.locator("#dialog.model-window")
                for model, text in (
                    ("VISTA3D", "noncommercial research/evaluation"),
                    ("MedSAM2", "research and education"),
                ):
                    # A model's terms are in its window, which its card opens.
                    card = cards.filter(has=page.get_by_role("heading", name=model, exact=True))
                    card.get_by_role("button", name=f"Details of {model}", exact=True).click()
                    expect(window.get_by_role("heading", level=2)).to_have_text(model)
                    expect(window).to_contain_text(text)
                    assert window.locator('a[href^="https://huggingface.co/"]').count() >= 1
                    window.get_by_role("button", name="Done", exact=True).click()
                    expect(window).not_to_be_visible()
                interactive = cards.filter(
                    has=page.get_by_role("heading", name="nnInteractive", exact=True)
                )
                interactive.get_by_role(
                    "button", name="Details of nnInteractive", exact=True
                ).click()
                expect(window).to_contain_text("CC BY-NC-SA 4.0")
                expect(window).to_contain_text("Noncommercial")
                assert (
                    window.locator(
                        'a[href="https://creativecommons.org/licenses/by-nc-sa/4.0/"]'
                    ).count()
                    == 1
                )
                page.keyboard.press("Escape")
                expect(window).not_to_be_visible()
                expect(
                    interactive.get_by_role("button", name="Details of nnInteractive", exact=True)
                ).to_be_focused()
                for href in page.locator('a[href^="/"]').evaluate_all(
                    "links => [...new Set(links.map(link => link.getAttribute('href')))]"
                ):
                    assert page.request.get(stack.url + href).ok, href
                schema = page.request.get(stack.url + "/openapi.json")
                assert schema.ok
                identifiers = [
                    operation["operationId"]
                    for methods in schema.json()["paths"].values()
                    for operation in methods.values()
                    if isinstance(operation, dict) and "operationId" in operation
                ]
                assert len(identifiers) == len(set(identifiers))
                assert not errors and not failures
                page.screenshot(path=str(tmp_path / "model-notices.png"))
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_ready_viewer_opens_when_workspace_refresh_fails(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    from monailabel.core.models import Asset

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                page.goto(stack.url + "/?desktop=browser")
                page.get_by_label("Username", exact=True).fill(stack.username)
                page.get_by_label("Password", exact=True).fill(stack.password)
                page.locator("#login-button").click()
                expect(page.locator("#workspace")).to_be_visible()
                project = page.request.post(
                    stack.url + "/api/projects", data={"name": "Viewer recovery"}
                ).json()
                asset = Asset(
                    project_id=project["id"],
                    name="sample.tif",
                    kind="image2d",
                    split="pool",
                    group_id="synthetic",
                    spatial_shape=[16, 16],
                    image_key="fixture",
                )
                with stack.app.state.services.store.transaction() as session:
                    session.insert(asset)
                page.reload()
                page.locator("#project-select").select_option(project["id"])
                page.locator('#workspace nav [data-page="datasets"]').click()
                expect(page.get_by_role("button", name="QuPath", exact=True)).to_be_visible()
                page.route(
                    "**/api/assets/*/viewer?*", lambda route: route.fulfill(json={"id": "ready"})
                )

                def completed(route):
                    page.route(
                        "**/api/projects/*/assets", lambda request: request.abort("connectionreset")
                    )
                    route.fulfill(
                        json={
                            "id": "ready",
                            "kind": "viewer",
                            "status": "succeeded",
                            "progress": 1,
                            "result": {
                                "viewer": "qupath",
                                "url": "/static/viewer-launch.html?ready",
                            },
                        }
                    )

                page.route("**/api/jobs/ready", completed)
                with page.expect_popup() as opened:
                    page.get_by_role("button", name="QuPath", exact=True).click()
                opened.value.wait_for_url("**/viewer-launch.html?ready", timeout=10000)
                expect(page.locator("#messages")).to_contain_text("Cannot reach the server")
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_export_selected_samples(tmp_path):
    import io
    import json
    import zipfile

    from PIL import Image
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1600, "height": 1000})
                page.goto(stack.url)
                page.get_by_label("Username", exact=True).fill(stack.username)
                page.get_by_label("Password", exact=True).fill(stack.password)
                page.locator("#login-button").click()
                expect(page.locator("#workspace")).to_be_visible()
                project = page.request.post(
                    stack.url + "/api/projects", data={"name": "Export samples"}
                ).json()
                stream = io.BytesIO()
                Image.new("RGB", (32, 24), (100, 120, 140)).save(stream, format="PNG")
                response = page.request.post(
                    stack.url + f"/api/projects/{project['id']}/assets/upload?name=sample.png",
                    data=stream.getvalue(),
                    headers={"Content-Type": "application/octet-stream"},
                )
                assert response.status == 201
                asset = response.json()
                page.goto(f"{stack.url}/datasets?project={project['id']}")
                expect(page.locator("#dataset-filter")).to_have_value("shared")
                page.locator(f'[data-file-selection="{asset["id"]}"]').check()
                page.locator('[data-search="datasets"]').fill("another sample")
                expect(page.locator(".selection-bar")).to_contain_text("1 outside this page")
                page.get_by_role("button", name="Show selected", exact=True).click()
                expect(page.locator("#dataset-filter")).to_have_value("selected")
                expect(page.locator("#dataset-filter")).to_be_focused()
                expect(page.locator('[data-search="datasets"]')).to_have_value("")
                expect(page.locator("[data-file-selection]")).to_be_checked()
                page.get_by_role("button", name="Export selected", exact=True).click()
                form = page.locator("#action-form")
                form.get_by_label("Annotation versions").select_option("all")
                form.get_by_role("button", name="Prepare ZIP", exact=True).click()
                link = page.get_by_role("link", name="Download ZIP", exact=True)
                expect(link).to_be_visible(timeout=30000)
                page.screenshot(path=str(tmp_path / "dataset-export.png"))
                with page.expect_download() as result:
                    link.click()
                download = result.value
                assert download.suggested_filename == "Export_samples-dataset.zip"
                with zipfile.ZipFile(download.path()) as archive:
                    manifest = json.loads(archive.read("manifest.json"))
                    assert manifest["annotation_versions"] == "all"
                    assert len(manifest["assets"]) == 1
                    assert archive.read(manifest["assets"][0]["image"]) == stream.getvalue()
                form.get_by_role("button", name="Close", exact=True).click()
                page.locator('#workspace nav [data-page="activity"]').click()
                page.get_by_role("button", name="Details", exact=True).click()
                expect(page.get_by_role("link", name="Download ZIP", exact=True)).to_be_visible()
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_deleting_all_samples_clears_unused_structures_before_next_import(tmp_path):
    import io

    from PIL import Image
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(stack.url)
                page.get_by_label("Username", exact=True).fill(stack.username)
                page.get_by_label("Password", exact=True).fill(stack.password)
                page.route(
                    "**/api/auth/setup", lambda route: route.abort("connectionreset"), times=1
                )
                page.locator("#login-button").click()
                expect(page.locator("#auth-error")).to_contain_text("Cannot reach the server")
                page.locator("#login-button").click()
                expect(page.locator("#workspace")).to_be_visible()
                project = page.request.post(
                    stack.url + "/api/projects",
                    data={
                        "name": "Replace dataset",
                        "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Snare"}],
                    },
                ).json()
                prefix = stack.url + f"/api/projects/{project['id']}"
                stream = io.BytesIO()
                Image.new("RGB", (16, 16), "gray").save(stream, format="PNG")

                def upload(name):
                    response = page.request.post(
                        prefix + "/assets/upload?name=" + name,
                        data=stream.getvalue(),
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    assert response.status == 201
                    return response.json()

                asset = upload("old-image.png")
                page.goto(f"{stack.url}/datasets?project={project['id']}")
                page.get_by_role("checkbox", name="Select old-image.png", exact=True).check()
                page.get_by_role("button", name="Delete selected files", exact=True).click()
                expect(page.locator("#dialog")).to_contain_text(
                    "Deleting the last sample clears the labels that are left unused"
                )
                page.get_by_role("button", name="Delete files", exact=True).click()
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(page.get_by_role("button", name="old-image.png", exact=True)).to_have_count(
                    0
                )
                assert [label["name"] for label in page.request.get(prefix).json()["labels"]] == [
                    "Background"
                ]
                replacement = upload("new-image.png")
                assert replacement["id"] != asset["id"]
                reads = []

                def fetch_samples(route):
                    reads.append(route.request.method)
                    if len(reads) == 1:
                        route.abort("connectionreset")
                    else:
                        route.continue_()

                page.route(prefix + "/assets", fetch_samples)
                page.reload()
                expect(page.get_by_role("button", name="new-image.png", exact=True)).to_be_visible()
                assert reads == ["GET", "GET"]
                assert [label["name"] for label in page.request.get(prefix).json()["labels"]] == [
                    "Background"
                ]
                assert not errors
                page.screenshot(path=str(tmp_path / "replaced-dataset.png"))
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_find_project_by_label_and_reset_project_filters(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 390, "height": 844})
                api = page.request
                api.post(
                    stack.url + "/api/auth/setup",
                    data={"username": stack.username, "password": stack.password},
                )
                url = stack.url + "/api/projects"
                first = api.post(url, data={"name": "Control"}).json()
                second = api.post(
                    url,
                    data={
                        "name": "Study <b>two</b>",
                        "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Liver"}],
                    },
                ).json()
                page.goto(f"{stack.url}/reviews?project={first['id']}")
                page.locator("#review-filter").select_option("accepted")
                page.locator("#mobile-nav").click()
                page.get_by_role("button", name="Find a project").click()
                field = page.get_by_role("searchbox", name="Search projects")
                expect(field).to_be_focused()
                expect(page.locator(".project-results [aria-current]")).to_contain_text("Control")
                field.fill("missing")
                expect(page.locator("#dialog")).to_contain_text("No matches")
                field.fill("LIVER study")
                result = page.locator(".project-results button")
                expect(result).to_have_count(1)
                expect(result).to_contain_text(second["name"])
                expect(result.locator("b")).to_have_count(0)
                field.press("Enter")
                expect(page.locator("#project-select")).to_have_value(second["id"])
                expect(page.locator("#review-filter")).to_have_value("pending")
                expect(page.locator("#mobile-nav")).to_have_attribute("aria-expanded", "false")
                expect(page).to_have_url(f"{stack.url}/reviews?project={second['id']}")
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
