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

"""Project creation policy, the session list and the different-reviewer setting in the page."""

import httpx
import pytest
from conftest import VideoStack
from volume_fixture import reference_mask, small_project

from monailabel.client.client import Client
from monailabel.core.chat import ChatMessage, ToolCall

pytestmark = pytest.mark.browser_e2e


def sign_in(page, stack, username):
    page.goto(stack.url)
    page.get_by_label("Username", exact=True).fill(username)
    page.get_by_label("Password", exact=True).fill(stack.password)
    page.locator("#login-button").click()


def test_restricted_project_creation_and_the_session_list(tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("MONAILABEL_PROJECT_CREATION", "administrators")
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            admin = Client(http=http)
            admin.post("/api/auth/setup", {"username": stack.username, "password": stack.password})
            admin.post("/api/auth/users", {"username": "policy-member", "password": stack.password})
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                sign_in(page, stack, "policy-member")
                expect(page.locator("#workspace")).to_be_visible()

                # Nothing on the page offers what the server would refuse.
                expect(page.locator("#new-project")).to_be_hidden()
                expect(page.locator("#content")).to_contain_text("administrator creates projects")
                expect(page.locator('#content [data-action="project"]')).to_have_count(0)
                refused = page.request.post(stack.url + "/api/projects", data={"name": "Mine"})
                assert refused.status == 403
                assert "Only administrators can create projects" in refused.json()["detail"]
                assert admin.get("/api/projects") == []

                # Asked in chat, the answer is that sentence and no form opens.
                page.locator("#chat-input").fill("Create a project")
                page.get_by_role("button", name="Send message", exact=True).click()
                expect(page.locator("#messages .assistant-message").last).to_have_text(
                    "Only administrators can create projects on this server. Ask an "
                    "administrator to create the project and give you a role in it."
                )
                expect(page.locator("#dialog")).not_to_be_visible()
                assert stack.app.state.services.assistants.provider.calls == []

                # Each sign-in and token is listed; ending one leaves the page signed in.
                token = page.request.post(stack.url + "/api/auth/token").json()["token"]
                bearer = {"Authorization": f"Bearer {token}"}
                assert httpx.get(stack.url + "/api/auth/me", headers=bearer).status_code == 200
                page.locator("#account").click()
                rows = page.locator("#action-form tbody tr")
                expect(rows).to_have_count(2)
                expect(rows.filter(has_text="This session")).to_contain_text("Password sign-in")
                assert token not in page.locator("#action-form").inner_html()
                rows.filter(has_text="API token").get_by_role("button", name="Sign out").click()
                expect(page.locator("[data-session-status]")).to_contain_text(
                    "Signed out that session"
                )
                expect(rows).to_have_count(1)
                assert httpx.get(stack.url + "/api/auth/me", headers=bearer).status_code == 401
                assert page.request.get(stack.url + "/api/auth/me").ok

                # Ending the session the page uses returns to the sign-in page.
                rows.filter(has_text="This session").get_by_role("button", name="Sign out").click()
                expect(page.locator("#auth")).to_be_visible()
                expect(page.locator("#workspace")).to_be_hidden()
                assert page.request.get(stack.url + "/api/auth/me").status == 401

                # An administrator is offered project creation as before.
                sign_in(page, stack, stack.username)
                expect(page.locator("#workspace")).to_be_visible()
                expect(page.locator("#new-project")).to_be_visible()
                page.locator('#content [data-action="project"]').click()
                expect(page.locator("#dialog")).to_be_visible()
                assert errors == []
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_a_manager_requires_a_different_reviewer_from_the_page(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            admin = Client(http=http)
            admin.post("/api/auth/setup", {"username": stack.username, "password": stack.password})
            manager = {"username": "review-manager", "password": stack.password}
            user = admin.post("/api/auth/users", manager)
            project = small_project(admin)["project_id"]
            prefix = f"/api/projects/{project}"
            admin.request("PUT", prefix + "/members", {"user_id": user["id"], "roles": ["manager"]})
            mine, theirs = admin.get(prefix + "/assets")[:2]

            def submission(asset):
                path = f"/api/assets/{asset['id']}"
                return {
                    "base_revision": 0,
                    "covered_labels": [0, 1, 2],
                    "mask": reference_mask(path),
                }

            admin.post(f"/api/assets/{theirs['id']}/review", submission(theirs))
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=manager).ok
                saved = page.request.post(
                    f"{stack.url}/api/assets/{mine['id']}/review", data=submission(mine)
                )
                assert saved.ok
                saved = {a["id"]: a["annotation_id"] for a in admin.get(prefix + "/assets")}
                own, other = saved[mine["id"]], saved[theirs["id"]]

                # Off by default: every submitted revision can be selected.
                page.goto(stack.url + f"/reviews?project={project}")
                checks = page.locator("[data-review-selection]")
                expect(checks).to_have_count(2)
                expect(page.locator("[data-review-selection]:disabled")).to_have_count(0)

                page.locator("#edit-project").click()
                form = page.locator("#action-form")
                setting = form.get_by_label("Require a different reviewer")
                expect(setting).not_to_be_checked()
                setting.check()
                with page.expect_response("**/review-policy") as policy:
                    form.get_by_role("button", name="Save changes").click()
                assert policy.value.ok
                expect(page.locator("#dialog")).not_to_be_visible()
                assert admin.get(prefix)["different_reviewer_required"] is True

                # The manager's own revision explains itself and cannot be selected.
                blocked = page.locator(f'[data-review-selection="{own}"]')
                expect(blocked).to_be_disabled()
                expect(page.locator("#content tr").filter(has=blocked)).to_contain_text(
                    "You submitted this revision. This project requires a different reviewer."
                )
                # The assistant proposes only the colleague's revision and says what it left.
                stack.app.state.services.assistants.provider.queue.append(
                    ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="preview",
                                name="review_saved_annotations",
                                arguments={"scope": "pending", "verdict": "accepted"},
                            )
                        ],
                    )
                )
                page.locator("#chat-input").fill("Accept all pending reviews")
                page.get_by_role("button", name="Send message", exact=True).click()
                expect(form.locator("[data-review-note]")).to_have_text(
                    "This project requires a different reviewer: "
                    "1 revision you submitted is left for someone else."
                )
                expect(form.locator(".review-targets li")).to_have_count(1)
                expect(form.locator(".review-targets")).to_contain_text(theirs["name"])
                page.locator("#close-dialog").click()
                assert admin.get(prefix + "/decisions") == []

                # Assigning reviews leaves out the case the chosen member submitted.
                page.locator('#workspace nav [data-page="datasets"]').click()
                for case in (mine, theirs):
                    page.locator(f'[data-file-selection="{case["id"]}"]').check()
                page.locator('[data-action="work-assign"]').click()
                form.locator('[name="task"]').select_option("review")
                form.locator('[name="member"]').select_option(label="review-manager")
                with page.expect_response("**/assignments") as assigned:
                    form.locator('[type="submit"]').click()
                assert [a["asset_id"] for a in assigned.value.json()] == [theirs["id"]]
                expect(page.locator("#notice")).to_have_text(
                    "Assigned 1 of 2 cases. 1 left out: review-manager submitted it, "
                    "and this project requires a different reviewer."
                )
                expect(page.get_by_text("Ready for me · 1")).to_be_visible()
                page.locator('#workspace nav [data-page="review"]').click()

                page.locator("#select-page-reviews").check()
                expect(page.locator(".selection-bar")).to_contain_text("1 selected")
                with page.expect_response("**/review-decisions") as decision:
                    page.locator("[data-review-decision]").select_option("accepted")
                assert decision.value.ok
                assert [d["annotation_id"] for d in decision.value.json()] == [other]

                # The server holds the rule whatever the page sends.
                refused = page.request.post(
                    stack.url + prefix + "/review-decisions",
                    data={
                        "items": [{"annotation_id": own, "decision_id": None}],
                        "verdict": "accepted",
                        "comment": "",
                    },
                )
                assert refused.status == 403
                assert "Require a different reviewer" in refused.json()["detail"]
                assert [d["annotation_id"] for d in admin.get(prefix + "/decisions")] == [other]

                page.locator('#workspace nav [data-page="team"]').click()
                expect(page.locator("#content")).to_contain_text(
                    "This project requires a different reviewer"
                )

                # A manager turns it off again and reviews alone as before.
                page.locator("#edit-project").click()
                expect(setting).to_be_checked()
                setting.uncheck()
                with page.expect_response("**/review-policy") as policy:
                    form.get_by_role("button", name="Save changes").click()
                assert policy.value.ok
                expect(page.locator("#dialog")).not_to_be_visible()
                page.locator('#workspace nav [data-page="review"]').click()
                expect(page.locator(f'[data-review-selection="{own}"]')).to_be_enabled()
                page.locator(f'[data-review-selection="{own}"]').check()
                with page.expect_response("**/review-decisions") as decision:
                    page.locator("[data-review-decision]").select_option("accepted")
                assert decision.value.ok
                assert [d["annotation_id"] for d in decision.value.json()] == [own]
                assert errors == []
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
