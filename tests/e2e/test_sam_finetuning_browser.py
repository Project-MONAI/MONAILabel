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

"""SAM fine-tuning setup through the real workspace forms."""

import pytest
from conftest import VideoStack

pytestmark = pytest.mark.browser_e2e


def test_sam_setup_starts_from_its_base_with_prompted_settings(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    stack.app.state.services.presets.enabled = True
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                errors = []
                page.on("pageerror", lambda error: errors.append(error.stack))
                page.goto(stack.url)
                page.get_by_label("Username", exact=True).fill(stack.username)
                page.get_by_label("Password", exact=True).fill(stack.password)
                page.locator("#login-button").click()
                expect(page.locator("#workspace")).to_be_visible()
                project = page.evaluate("""async () => (await fetch('/api/projects', {
                    method: 'POST', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({name: 'Prompted setup', labels: [
                        {id: 0, name: 'Background'}, {id: 1, name: 'Lesion'}
                    ]})
                })).json()""")
                page.reload()
                page.locator("#project-select").select_option(project["id"])
                page.locator('#workspace nav [data-page="models"]').click()
                base = page.locator("[data-model-id]").filter(has_text="SAM 2.1").first
                base.get_by_role("button", name="Details").click()
                window = page.locator("#dialog.model-window")
                expect(window).to_contain_text("can be fine-tuned into a project model")
                page.keyboard.press("Escape")
                expect(window).not_to_be_visible()
                page.locator('[data-action="model-tab"][data-id="training"]').click()
                page.get_by_role("button", name="Create model", exact=True).click()
                form = page.locator("#action-form")
                form.get_by_label("Model type", exact=True).select_option("sam2")
                form.get_by_label("Model name", exact=True).fill("Lesion prompts")
                form.get_by_role("button", name="Create model", exact=True).click()
                card = page.locator("[data-learner-id]").filter(has_text="Lesion prompts")
                expect(card).to_contain_text("SAM 2.1 · prompted fine-tuning")
                models = page.evaluate(
                    "async (id) => (await fetch(`/api/projects/${id}/models`)).json()",
                    project["id"],
                )
                preset = next(model for model in models if model["preset"] == "sam2")
                learners = page.evaluate(
                    "async (id) => (await fetch(`/api/projects/${id}/learners`)).json()",
                    project["id"],
                )
                assert [learner["initial_model_id"] for learner in learners] == [preset["id"]]

                card.get_by_role("button", name="Start training", exact=True).click()
                form = page.locator("#action-form")
                # A prompted model always starts from weights, and by default from its base.
                mode = form.get_by_label("How to start training", exact=True)
                expect(mode).to_have_value("fine_tune")
                expect(mode.locator('option[value="scratch"]')).to_have_count(0)
                expect(form.get_by_label("Model to start from", exact=True)).to_have_value(
                    preset["id"]
                )
                form.get_by_text("Training settings (recommended)", exact=True).click()
                expect(form.get_by_label("Epochs", exact=True)).to_have_value("6")
                expect(form.get_by_label("Training steps per epoch", exact=True)).to_have_value(
                    "25"
                )
                expect(form.get_by_label("Batch size", exact=True)).to_have_value("8")
                expect(form.get_by_label("Learning rate", exact=True)).to_have_attribute(
                    "max", "0.001"
                )
                expect(form.locator("[data-training-budget]")).to_have_text(
                    "150 weight updates · 1,200 prompted images or slices"
                )
                page.screenshot(path=str(tmp_path / "sam-fine-tuning.png"))
                page.locator("#close-dialog").click()
                assert not errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
