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

"""Run the dashboard from project setup to a checked release without external inference."""

from uuid import uuid4

import httpx
import pytest
from conftest import VideoStack

from monailabel.client.client import Client
from monailabel.core.chat import ChatMessage, ToolCall

pytestmark = pytest.mark.browser_e2e


def test_dashboard_agents_and_release(tmp_path, install_test_model):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 960})
                page.set_default_timeout(9000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/")
                form = page.locator("#action-form")
                close = page.locator("#close-dialog")
                submit = form.locator('button[type="submit"]')
                page.locator('#content [data-action="project"]').click()
                form.locator('[name="name"]').fill("Abdominal volumes")
                form.locator('[name="structures"]').fill("Spleen, Liver")
                submit.click()
                expect(page.locator("#content")).to_contain_text("Add your first samples")
                page.screenshot(path=tmp_path / "first.png")
                expect(page.locator(".annotation-guide")).to_have_count(0)
                page.locator("#edit-project").click()
                form.locator(".guide-editor summary").click()
                form.locator('[name="guide-1"]').fill("Include <visible> tissue only.")
                submit.click()
                expect(form).not_to_be_visible()
                guide = page.locator(".annotation-guide")
                guide.locator("summary").click()
                expect(guide.locator("dd")).to_have_text("Include <visible> tissue only.")
                expect(guide.locator("visible")).to_have_count(0)
                project = client.post("/api/demo")["project_id"]
                prefix = "/api/projects/" + project
                install_test_model(stack.app.state.services, project)
                client.post(
                    prefix + "/learners",
                    {"name": "Train", "recipe": "pixel-gaussian", "label_ids": [0, 1, 2]},
                )
                asset = client.get(prefix + "/assets")[0]
                path = "/api/assets/" + asset["id"]
                saved = client.post(
                    path + "/review",
                    {
                        "base_revision": 0,
                        "covered_labels": [0, 1, 2],
                        "mask": client.get(path + "/fixture")["mask"],
                    },
                )
                page.goto(stack.url + "/?project=" + project)
                planner = stack.app.state.services.assistants.provider

                def preview_review():
                    planner.queue.append(
                        ChatMessage(
                            role="assistant",
                            tool_calls=[
                                ToolCall(
                                    id=uuid4().hex,
                                    name="review_saved_annotations",
                                    arguments={"scope": "all", "verdict": "accepted"},
                                )
                            ],
                        )
                    )
                    page.locator("#chat-input").fill("Mark all saved reviews as good")
                    page.get_by_role("button", name="Send message", exact=True).click()
                    expect(form).to_be_visible()
                    expect(form.locator(".review-targets")).to_contain_text(asset["name"])
                    expect(form.locator(".review-targets")).to_contain_text("Revision 1")
                    expect(submit).to_have_text("Confirm Good")

                preview_review()
                close.click()
                assert client.get(prefix + "/decisions") == []
                preview_review()
                decision = "/api/annotations/" + saved["id"] + "/decision"
                client.post(decision, {"verdict": "changes_requested", "comment": "Check edge"})
                submit.click()
                expect(form.locator(".form-error")).to_contain_text("decision changed")
                close.click()
                assert client.get(prefix + "/decisions")[-1]["verdict"] == "changes_requested"
                preview_review()
                expect(form.locator(".review-targets")).to_contain_text("Needs changes")
                submit.click()
                expect(form).not_to_be_visible()
                assert client.get(prefix + "/decisions")[-1]["verdict"] == "accepted"
                page.goto(stack.url + "/?project=" + project)
                expect(page.locator(".agent-list")).to_be_visible()
                for w in (1440, 1024, 768, 390, 320):
                    page.set_viewport_size({"width": w, "height": 960})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    page.screenshot(path=tmp_path / f"overview-{w}.png", full_page=True)
                page.set_viewport_size({"width": 1440, "height": 960})
                page.locator('[data-action="agent-learn"]').click()
                expect(form).to_contain_text("training groups")
                close.click()
                page.locator('[data-action="reviewed-export"]').click()
                expect(form).to_contain_text("1 eligible")
                submit.click()
                expect(page.locator("#export-progress a")).to_be_visible()
                page.locator("#export-progress summary").click()
                expect(page.locator("#export-progress pre")).to_contain_text(" --sha256 ")
                close.click()
                page.locator('[data-action="agent-rank"]').click()
                form.locator('[name="strategy"]').select_option("hybrid")
                expect(submit).to_be_disabled()
                form.locator('[name="strategy"]').select_option("cold_start")
                expect(form).to_contain_text("0 predictions")
                submit.click()
                expect(page.locator('[data-action="agent-ranked"]')).to_be_visible()
                total = page.locator(".case-ranking tbody tr").count()
                assert total >= 2
                page.locator('[data-action="agent-ranked"]').click()
                expect(form).to_contain_text("ranked cases selected")
                expect(form).to_contain_text("You choose which ones to send to Reviews")
                submit.click()
                masks = page.locator(".generated-masks .mask-row")
                expect(masks.first).to_be_visible(timeout=20000)
                assert masks.count() == total
                expect(page.get_by_text("Ready for me · 0")).to_have_count(0)
                expect(masks.first.get_by_role("button", name="Slicer")).to_be_visible()
                expect(masks.first.get_by_role("button", name="OHIF")).to_be_visible()
                for width in (1440, 768, 390, 320):
                    page.set_viewport_size({"width": width, "height": 820})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.set_viewport_size({"width": 1440, "height": 960})
                page.screenshot(path=tmp_path / "generated.png")
                send = page.locator('[data-action="agent-send"]')
                expect(send).to_be_disabled()
                page.locator("#select-masks").check()
                expect(page.locator(".mask-row input:checked")).to_have_count(total)
                page.locator("#select-masks").uncheck()
                masks.last.locator("input").check()
                sample = masks.last.locator("h3").inner_text()
                send.click()
                expect(form).to_contain_text(sample)
                expect(form).to_contain_text("Test segmenter")
                expect(form).to_contain_text("Structure A")
                close.click()
                assert sum(bool(a["annotation_id"]) for a in client.get(prefix + "/assets")) == 1
                page.locator('nav [data-page="overview"]').click()
                run = page.locator(".agent-result").filter(has_text="Batch").first
                expect(run).to_contain_text("Completed")
                expect(run).to_contain_text(f"{total} masks generated")
                expect(run).not_to_contain_text("planned")
                run.get_by_role("button", name="View results").click()
                expect(form.locator("[data-open-mask]").first).to_be_visible()
                close.click()
                batch = next(
                    j for j in client.get(prefix + "/jobs") if j["kind"] == "batch_annotate"
                )
                proposal = batch["result"]["checks"][0]["proposal_id"]
                client.post(f"/api/proposals/{proposal}/start-draft")
                page.locator('nav [data-page="work"]').click()
                page.locator("#refresh").click()
                expect(masks.first.locator("[data-open-mask]")).to_have_count(0)
                expect(masks).to_have_count(total)
                expect(page.get_by_role("heading", name="Continue editing")).to_have_count(0)
                page.locator('nav [data-page="overview"]').click()
                page.locator('[data-action="agent-compare"]').click()
                expect(form).to_contain_text("1 prediction")
                submit.click()
                page.locator('nav [data-page="overview"]').click()
                compare = page.locator(".agent-result").filter(has_text="Second read")
                expect(compare).to_contain_text("Completed")
                compare.get_by_role("button", name="View results").click()
                expect(form).to_contain_text(asset["name"])
                close.click()
                page.locator('nav [data-page="work"]').click()
                masks.first.locator("input").check()
                masks.last.locator("input").check()
                send.click()
                expect(form).to_contain_text(sample)
                expect(form.locator(".mask-confirmation > div")).to_have_count(2)
                submit.click()
                expect(page.locator("nav [aria-current=page]")).to_have_attribute(
                    "data-page", "review"
                )
                submitted = page.locator("#content tbody tr")
                expect(submitted).to_have_count(2)
                expect(submitted.filter(has_text=sample)).to_contain_text("Pending review")
                current = next(a for a in client.get(prefix + "/assets") if a["name"] == sample)
                assert current["revision"] == 1
                assert not any(
                    d["annotation_id"] == current["annotation_id"]
                    for d in client.get(prefix + "/decisions")
                )
                assert not client.get(prefix + "/drafts")
                page.locator('nav [data-page="work"]').click()
                expect(masks).to_have_count(total - 2)
                assert not errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
