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

"""The API reference pages run from the server's own files under their page policy."""

import pytest
from conftest import VideoStack

pytestmark = pytest.mark.browser_e2e

# A browser reports what the policy stopped; a unit test cannot see a blocked style or worker.
RECORD_VIOLATIONS = """
window.blocked = [];
document.addEventListener("securitypolicyviolation", (event) =>
  window.blocked.push(`${event.effectiveDirective} ${event.blockedURI}`));
"""


def test_api_reference_pages_work_without_another_host(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                context = browser.new_context(viewport={"width": 1400, "height": 1000})
                setup = context.request.post(
                    stack.url + "/api/auth/setup",
                    data={"username": stack.username, "password": stack.password},
                )
                assert setup.status == 201
                context.add_init_script(RECORD_VIOLATIONS)
                answered, errors = [], []
                context.on("response", lambda response: answered.append(response.url))
                context.on("weberror", lambda error: errors.append(str(error.error)))

                page = context.new_page()
                page.goto(stack.url + "/docs")
                status = page.locator(".opblock", has_text="/api/auth/status").first
                status.click()
                page.get_by_role("button", name="Try it out").click()
                page.get_by_role("button", name="Execute").click()
                expect(page.locator(".responses-table .microlight").first).to_contain_text(
                    "setup_required"
                )
                assert page.evaluate("window.blocked") == []

                page = context.new_page()
                page.goto(stack.url + "/redoc")
                expect(page.get_by_role("heading", name="Change Password")).to_be_visible()
                page.get_by_role("textbox").first.fill("password")
                expect(page.locator('[data-role="search:results"] label').first).to_be_visible()
                # ReDoc always asks for its vendor's logo; the policy stops that one request.
                assert set(page.evaluate("window.blocked")) <= {
                    "img-src https://cdn.redoc.ly/redoc/logo-mini.svg"
                }

                assert errors == []
                assert answered and all(
                    url.startswith((stack.url + "/", "blob:" + stack.url + "/")) for url in answered
                )
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
