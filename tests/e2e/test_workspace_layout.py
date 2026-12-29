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

"""Sign-in, responsive workspace navigation and annotation controls."""

import httpx
import pytest
from conftest import VideoStack
from volume_fixture import small_project

pytestmark = pytest.mark.browser_e2e


def test_setup_and_compact_workspace(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 390, "height": 844})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(stack.url)
                expect(page.locator("#login-button")).to_have_text("Create administrator account")
                password = page.get_by_label("Password", exact=True)
                expect(password).to_have_attribute("autocomplete", "new-password")
                page.get_by_role("button", name="Show password").click()
                expect(password).to_have_attribute("type", "text")
                page.get_by_role("button", name="Hide password").click()
                page.get_by_label("Username", exact=True).fill(stack.username)
                password.fill(stack.password)
                page.locator("#login-button").click()
                expect(page.locator("#workspace")).to_be_visible()

                with httpx.Client(base_url=stack.url, timeout=30) as http:
                    account = {"username": stack.username, "password": stack.password}
                    assert http.post("/api/auth/login", json=account).is_success
                    project = small_project(http)["project_id"]
                prefix = f"{stack.url}/api/projects/{project}"
                asset = page.request.get(prefix + "/assets").json()[0]
                member = page.request.get(prefix + "/members").json()[0]
                assert page.request.put(
                    prefix + "/assignments",
                    data={
                        "membership_id": member["id"],
                        "task": "annotate",
                        "targets": [{"asset_id": asset["id"], "previous_id": None}],
                    },
                ).ok
                # Recovery must still work if the entry module itself cannot load.
                page.route("**/static/app.js", lambda route: route.abort(), times=1)
                page.goto(f"{stack.url}/?project={project}")
                page.get_by_role("link", name="Reload workspace").click()
                expect(page.locator("#project-select")).to_have_value(project)
                page.locator('.stat[data-page="datasets"]').click()
                expect(page.locator("#dataset-filter")).to_have_value("all")
                expect(page.locator("#select-all-files")).to_be_visible()
                row = page.locator(".compact-table tbody tr").first
                expect(row.locator(".sample-cell")).to_be_visible()
                assert row.evaluate("row => row.getBoundingClientRect().top < innerHeight")
                check = row.locator("[data-file-selection]")
                check.focus()
                page.keyboard.press("Space")
                expect(check).to_be_checked()
                expect(check).to_be_focused()
                page.locator("#toggle-assistant").click()
                expect(page.locator("#chat-input")).to_be_focused()
                assert page.locator("#workspace main").evaluate("main=>main.inert")
                page.keyboard.press("Escape")
                expect(page.locator("#toggle-assistant")).to_be_focused()
                page.locator("#mobile-nav").click()
                page.locator('nav [data-page="work"]').click()
                expect(page.locator("#mobile-nav")).to_have_attribute("aria-expanded", "false")
                expect(page.locator('nav [aria-current="page"]')).to_have_text("My Work")
                task = page.locator('[data-work-mode="annotate"]').first
                expect(task).to_be_visible()
                for width in (390, 320):
                    page.set_viewport_size({"width": width, "height": 844})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    assert task.evaluate("""row => {
                        const cells = [...row.cells].map(td => td.getBoundingClientRect());
                        return cells.every((cell,i) => cell.height > 0 &&
                            (i === 0 || cells[i-1].bottom <= cell.top));
                    }""")
                expect(task.get_by_role("button", name="Slicer", exact=True)).to_be_visible()
                expect(task.get_by_role("button", name="OHIF", exact=True)).to_be_visible()
                expect(page.locator('[data-action="case-editor"]')).to_have_count(0)
                assert page.request.get(stack.url + "/annotate").status == 404
                page.goto(stack.url)
                page.locator("#mobile-nav").click()
                page.locator("#logout").click()
                expect(page.locator("#login-button")).to_have_text("Sign in")
                expect(password).to_have_attribute("autocomplete", "current-password")
                assert not errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
