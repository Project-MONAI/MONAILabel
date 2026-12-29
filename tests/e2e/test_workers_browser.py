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

"""Training workers on the Team page: add one, see what it reports, revoke it."""

import httpx
import pytest
from conftest import VideoStack

from monailabel.client.client import Client
from monailabel.core import __version__
from monailabel.providers.worker.protocol import PROTOCOL

pytestmark = pytest.mark.browser_e2e


def sign_in(page, stack, username):
    page.goto(stack.url)
    page.get_by_label("Username", exact=True).fill(username)
    page.get_by_label("Password", exact=True).fill(stack.password)
    page.locator("#login-button").click()


def test_an_administrator_adds_and_revokes_a_worker_on_the_team_page(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            admin = Client(http=http)
            admin.post("/api/auth/setup", {"username": stack.username, "password": stack.password})
            admin.post("/api/auth/users", {"username": "worker-member", "password": stack.password})
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                sign_in(page, stack, stack.username)
                expect(page.locator("#workspace")).to_be_visible()
                page.locator('#workspace nav [data-page="team"]').click()
                content, form = page.locator("#content"), page.locator("#action-form")
                expect(content).to_contain_text("Training workers")
                expect(content).to_contain_text("add only machines you control")
                expect(content.locator('[data-action="worker-revoke"]')).to_have_count(0)

                # Adding a worker shows its token once, with the command for this server.
                content.locator('[data-action="worker"]').click()
                expect(page.locator("#dialog-title")).to_have_text("Add a training worker")
                form.get_by_label("Name").fill("gpu <b>box</b>")
                form.get_by_role("button", name="Create worker").click()
                expect(page.locator("#dialog-title")).to_have_text("Token for gpu <b>box</b>")
                token = form.get_by_label("Worker token").input_value()
                assert token.startswith("mlw_") and len(token) > 70
                expect(form.locator("pre")).to_have_text(
                    "read -rs MONAILABEL_WORKER_TOKEN && export MONAILABEL_WORKER_TOKEN\n"
                    f"uv run monailabel worker --server {stack.url}"
                )
                expect(form).to_contain_text(f"this server's version ({__version__})")
                expect(form).to_contain_text("use the address that machine reaches this server")
                form.get_by_role("button", name="Done").click()
                expect(page.locator("#dialog")).not_to_be_visible()
                row = content.locator("tbody tr").filter(has_text="gpu <b>box</b>")
                expect(row).to_contain_text("Never connected")
                expect(row).to_contain_text("Not reported yet")
                # The token is gone from the page, and the name is text.
                assert "mlw_" not in page.content()
                expect(content.locator("td b")).to_have_count(0)

                # The token works on the worker routes; what the worker reports is text too.
                bearer = {"Authorization": f"Bearer {token}"}
                hello = {
                    "protocol": PROTOCOL,
                    "version": __version__,
                    "capabilities": {
                        "recipes": ["monai-unet"],
                        "gpus": [{"name": "<img src=x onerror=alert(1)>", "memory_mb": 49152}],
                        "platform": "Linux aarch64",
                    },
                }
                announced = httpx.post(stack.url + "/api/workers/hello", json=hello, headers=bearer)
                assert announced.status_code == 200
                content.locator('[data-action="worker-refresh"]').click()
                expect(row).to_contain_text("Online")
                expect(row).to_contain_text("monai-unet")
                expect(row).to_contain_text("<img src=x onerror=alert(1)> · 48 GB · Linux aarch64")
                expect(row).to_contain_text("Idle")
                expect(content.locator("td img")).to_have_count(0)

                # Revoking asks first; the token is refused from then on.
                row.locator('[data-action="worker-revoke"]').click()
                expect(page.locator("#dialog-title")).to_have_text("Revoke gpu <b>box</b>?")
                form.get_by_role("button", name="Revoke worker").click()
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(content.locator('[data-action="worker-revoke"]')).to_have_count(0)
                expect(content).to_contain_text("Training workers")
                refused = httpx.post(stack.url + "/api/workers/lease", headers=bearer)
                assert refused.status_code == 401
                assert errors == []

                # Another account sees nothing about workers and is refused by the server.
                page.locator("#account").click()
                form.locator('[data-action="account-sign-out"]').click()
                expect(page.locator("#auth")).to_be_visible()
                sign_in(page, stack, "worker-member")
                expect(page.locator("#workspace")).to_be_visible()
                page.locator('#workspace nav [data-page="team"]').click()
                expect(content).not_to_contain_text("Training workers")
                expect(content.locator('[data-action="worker"]')).to_have_count(0)
                assert page.request.get(stack.url + "/api/worker-tokens").status == 403
                assert errors == []
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
