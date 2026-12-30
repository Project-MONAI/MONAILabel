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

import base64
import gzip
import io
import json
import re
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from uuid import uuid4

import httpx
import nibabel as nib
import numpy as np
import pytest
from conftest import VideoStack
from PIL import Image
from volume_fixture import reference_mask, small_project

from monailabel.client.client import Client
from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.models import ModelRecord, Proposal
from monailabel.core.ports import Prediction
from monailabel.providers.mask_review import GAP

pytestmark = pytest.mark.browser_e2e


@pytest.fixture
def advice_endpoint():
    """A local stand-in for a hosted vision model that answers a mask check."""
    state = SimpleNamespace(calls=[], answers=[])

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.calls.append(payload)
            answer = state.answers[(len(state.calls) - 1) % len(state.answers)]
            if callable(answer):
                answer = answer(payload)
            # A number stands for a service that fails with that status and says nothing.
            failed = isinstance(answer, int)
            content = answer if isinstance(answer, str) else json.dumps(answer)
            body = json.dumps(
                {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            ).encode()
            self.send_response(answer if failed else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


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
                # A project is created without labels: they are named where masks are made.
                expect(form.locator('input[type="text"]')).to_have_count(1)
                expect(form).to_contain_text("You name labels later")
                submit.click()
                expect(page.locator("#content")).to_contain_text("Add your first samples")
                page.screenshot(path=tmp_path / "first.png")
                expect(page.locator(".annotation-guide")).to_have_count(0)
                made = next(
                    p for p in client.get("/api/projects") if p["name"] == "Abdominal volumes"
                )
                assert [label["name"] for label in made["labels"]] == ["Background"]
                # The project's settings hold no label part, and without a label the
                # overview lists none.
                page.locator("#edit-project").click()
                expect(form.locator('[name="name"]')).to_have_value("Abdominal volumes")
                expect(form.locator('input[type="color"], [name="guide"]')).to_have_count(0)
                close.click()
                expect(page.locator(".labels-card")).to_have_count(0)
                for name in ("Spleen", "Liver"):
                    made = client.post(
                        f"/api/projects/{made['id']}/labels",
                        {"name": name, "base_version": made["version"]},
                    )
                page.reload()
                # A label that exists is listed on the overview, and adjusted there.
                card = page.locator(".labels-card")
                expect(card.locator("tbody th")).to_have_text(["Spleen", "Liver"])
                card.get_by_role("button", name="Edit Spleen").click()
                expect(page.locator("#dialog-title")).to_have_text("Spleen")
                form.locator('[name="guide"]').fill("Include <visible> tissue only.")
                submit.click()
                expect(form).not_to_be_visible()
                expect(card.locator(".label-note").first).to_have_text(
                    "Include <visible> tissue only."
                )
                guide = page.locator(".annotation-guide")
                guide.locator("summary").click()
                expect(guide.locator("dd")).to_have_text("Include <visible> tissue only.")
                expect(guide.locator("visible")).to_have_count(0)
                project = small_project(client)["project_id"]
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
                        "mask": reference_mask(path),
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
                # The ranking is shown with Case selection on the Agents page.
                expect(page.locator('[data-action="agent-ranked"]')).to_be_visible()
                expect(page.locator("#page-title")).to_contain_text("Case selection")
                expect(page.locator('.kind[data-agent="select"]')).to_be_visible()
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
                expect(form).to_contain_text("Region A")
                close.click()
                assert sum(bool(a["annotation_id"]) for a in client.get(prefix + "/assets")) == 1
                # The runs of an agent are listed with it on the Agents page.
                page.locator('nav [data-page="overview"]').click()
                expect(page.locator(".agent-history")).to_have_count(0)
                page.locator('nav [data-page="agents"]').click()
                page.locator('.agent-card[data-agent="prepare"] h4 button').click()
                expect(page.locator("#page-title")).to_contain_text("Batch segmentation")
                run = page.locator(".kind .finished-runs tbody tr").first
                expect(run).to_contain_text("Done")
                expect(run).to_contain_text(f"{total} masks")
                expect(run).not_to_contain_text("planned")
                # A run has a page of its own, which leads to its results.
                run.get_by_role("button", name="Open").click()
                page.locator(".job-run").get_by_role("button", name="View results").click()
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
                page.locator('nav [data-page="agents"]').click()
                page.locator('.agent-card[data-agent="compare"] h4 button').click()
                expect(page.locator("#page-title")).to_contain_text("Second read")
                compare = page.locator(".kind .finished-runs tbody tr").first
                expect(compare).to_contain_text("Done")
                compare.get_by_role("button", name="Open").click()
                page.locator(".job-run").get_by_role("button", name="View results").click()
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


class Drawer:
    """Stands in for a local model that draws a label from a box.

    It fills the box where `generated` holds that label or nothing, so that what it draws
    never lies on another label.
    """

    def __init__(self, generated):
        self.generated, self.boxes = generated, []

    def predict_prompted(self, image, label_id, model, spatial, plane, full_volume, progress):
        (top, left, *_), (bottom, right, *_) = spatial.box
        self.boxes.append((plane.index, int(top), int(left), int(bottom), int(right)))
        box = np.zeros(image.shape[:-1], bool)
        box[int(top) : int(bottom) + 1, int(left) : int(right) + 1, plane.index] = True
        free = np.isin(self.generated, (0, label_id))
        return Prediction(np.where(box & free, label_id, 0).astype(np.uint8))


def sent_picture(payload):
    picture = payload["messages"][-1]["content"][-1]["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(picture.split(",", 1)[1])))


def plain_panel(payload):
    """The left panel of the picture in a request: the slice without the annotation."""
    picture = sent_picture(payload)
    return picture.crop((0, 0, (picture.width - GAP) // 2, picture.height)).tobytes()


def flagged_with_outline(payload):
    """An answer that flags the slice and draws the label around the middle of the panel."""
    width, height = sent_picture(payload).size
    panel = (width - GAP) // 2
    left, right, top, bottom = panel * 0.4, panel * 0.6, height * 0.4, height * 0.6
    corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
    return {
        "verdict": "needs_correction",
        "problems": ["missing_part"],
        "label_visible": True,
        "explanation": "Part of the label is left out.",
        "corrected_outline": [{"points": [{"x": x, "y": y} for x, y in corners]}],
    }


def test_a_vision_model_checks_generated_masks(tmp_path, install_test_model, advice_endpoint):
    from playwright.sync_api import expect, sync_playwright

    hostile = '<img src=x onerror="document.title=1"> spills over the upper edge.'
    advice_endpoint.answers = [
        {
            "verdict": "needs_correction",
            "problems": ["leak"],
            "label_visible": True,
            "explanation": hostile,
            "corrected_outline": [
                {"points": [{"x": 1, "y": 1}, {"x": 9, "y": 1}, {"x": 5, "y": 9}]}
            ],
        },
        {
            "verdict": "correct",
            "problems": [],
            "label_visible": True,
            "explanation": "The outline follows the label.",
            "corrected_outline": [],
        },
        "I approve this mask.",
        503,
    ]
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            service = stack.app.state.services
            project = small_project(client)["project_id"]
            prefix = "/api/projects/" + project
            segmenter = install_test_model(service, project)
            body = {"task": "prepare", "options": {"model_ids": [segmenter], "limit": 2}}
            plan = client.post(prefix + "/agents/preview", body)
            client.wait(
                client.post(
                    prefix + "/agents/run", {"request": body, "fingerprint": plan["fingerprint"]}
                )["id"]
            )
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 960})
                page.set_default_timeout(9000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/?project=" + project)
                page.locator('nav [data-page="work"]').click()
                form = page.locator("#action-form")
                close = page.locator("#close-dialog")
                submit = form.locator('button[type="submit"]')
                masks = page.locator(".generated-masks .mask-row")
                expect(masks).to_have_count(2)
                check = page.locator('[data-action="agent-check"]')
                expect(check).to_be_disabled()
                page.locator("#select-masks").check()
                # Without a hosted vision model the page says what to do, and sends nothing.
                check.click()
                expect(page.locator("#notice")).to_contain_text(
                    "No hosted vision model is set up. A manager can add one under Models"
                )
                expect(form).not_to_be_visible()
                with service.store.transaction() as session:
                    session.insert(
                        ModelRecord(
                            project_id=project,
                            name="Stand-in checker",
                            provider="openai-chat-polygons",
                            label_ids=[0],
                            config={"url": advice_endpoint.url, "model": "stand-in"},
                        )
                    )
                page.reload()
                page.locator('nav [data-page="work"]').click()
                page.locator("#select-masks").check()
                expect(page.locator(".mask-row input:checked")).to_have_count(2)
                check.click()
                expect(form).to_contain_text(
                    "It does not accept, reject or submit anything, and it changes a mask only "
                    "if you ask for corrections below."
                )
                # Without a local model that takes a box, the dialog says which is needed.
                expect(form.locator(".check-correction")).to_have_text(
                    "Correcting flagged slices needs a local model that takes a box on a slice: "
                    "SAM 2.1, MedSAM2 or nnInteractive. None is set up in this project for the "
                    "selected cases."
                )
                expect(form.locator('[name="correct"]')).to_have_count(0)
                plan = form.locator(".agent-plan")
                expect(plan).to_contain_text("2 cases · 12 slices · 12 images")
                expect(plan).to_contain_text("Each slice is sent as one image")
                expect(plan).to_contain_text("Sent to Stand-in checker at 127.0.0.1")
                expect(plan).to_contain_text("Region A, Region B")
                form.locator('[name="slices"]').select_option("every")
                expect(plan).not_to_contain_text("12 slices")
                expect(plan).to_contain_text("2 cases · ")
                form.locator('[name="slices"]').select_option("few")
                expect(plan).to_contain_text("2 cases · 12 slices · 12 images")
                approval = form.locator('[name="remote"]')
                expect(plan).to_contain_text(
                    "I approve sending images to Stand-in checker. Charges may apply."
                )
                # The dialog does not submit until the person approves sending images.
                submit.click()
                expect(form).to_be_visible()
                page.screenshot(path=tmp_path / "mask-check-plan.png")
                assert not advice_endpoint.calls
                assert not [j for j in client.get(prefix + "/jobs") if j["kind"] == "mask_check"]
                approval.check()
                submit.click()
                expect(form).not_to_be_visible()
                advice = page.locator(".mask-advice")
                expect(advice.first).to_contain_text(
                    "Advice from Stand-in checker. It did not change or approve this mask.",
                    timeout=20000,
                )
                expect(advice).to_have_count(2)
                # Advice is shown as it arrives. What follows is about the finished check.
                client.wait(
                    next(j for j in client.get(prefix + "/jobs") if j["kind"] == "mask_check")["id"]
                )
                assert len(advice_endpoint.calls) == 12
                # Each request is the question and one image.
                assert all(
                    len(call["messages"][-1]["content"]) == 2 for call in advice_endpoint.calls
                )
                # The model's note is text, and an answer outside the contract is no judgement.
                expect(advice.first).to_contain_text("Needs correction")
                expect(advice.first).to_contain_text("extends into what is next to the label")
                expect(advice.first).to_contain_text("spills over the upper edge.")
                expect(advice.first).to_contain_text("<img src=x")
                expect(page.locator(".mask-advice img")).to_have_count(0)
                assert page.title() != "1"
                # A slice without a judgement, or without an answer, is one to look at.
                expect(advice.first).to_contain_text("Not judged, look at it")
                expect(advice.first).to_contain_text("The model's answer was not valid.")
                expect(advice.first).to_contain_text("The model did not answer.")
                expect(advice.first).not_to_contain_text("I approve this mask")
                expect(advice.first).to_contain_text("Region A · K ")
                expect(advice.first.locator("summary")).to_contain_text(
                    "Vision check · 2 need correction · 2 not judged · 2 look right"
                )
                # The ends of each label are listed for the person, with the reason.
                ends = advice.first.locator(".advice-ends")
                expect(ends).to_contain_text("Look at these yourself: Region A · K ")
                expect(ends).to_contain_text("where this check is weakest")
                # The outline that the model drew is not kept by this check.
                checked = [j for j in client.get(prefix + "/jobs") if j["kind"] == "mask_check"]
                assert len(checked) == 1 and '"points"' not in json.dumps(checked[0])
                # The rows keep their viewer buttons, and nothing was selected or submitted.
                expect(masks.first.get_by_role("button", name="Slicer")).to_be_visible()
                expect(page.locator(".mask-row input:checked")).to_have_count(2)
                assert len(client.get(prefix + "/agents")["generated"]) == 2
                assert not any(a["annotation_id"] for a in client.get(prefix + "/assets"))
                assert client.get(prefix + "/decisions") == []
                for width in (1440, 768, 390, 320):
                    page.set_viewport_size({"width": width, "height": 820})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.set_viewport_size({"width": 1440, "height": 960})
                page.screenshot(path=tmp_path / "mask-check-advice.png", full_page=True)
                # The advice is still there after a reload, and is named in Activity.
                page.reload()
                page.locator('nav [data-page="work"]').click()
                expect(advice).to_have_count(2)
                expect(advice.first).to_contain_text("It did not change or approve this mask.")
                page.locator('nav [data-page="activity"]').click()
                row = page.locator("#content tbody tr").filter(has_text="Mask check")
                expect(row).to_contain_text("Completed")
                expect(row).to_contain_text(
                    "9 of 12 slices answered · 3 need correction · 6 not judged"
                )
                expect(row).to_contain_text("12 images sent to Stand-in checker")
                row.get_by_role("button", name="Details").click()
                expect(form).to_contain_text(
                    "12 images of 2 cases sent to Stand-in checker at 127.0.0.1."
                )
                expect(form).to_contain_text(
                    "It did not change, accept, reject or submit any mask."
                )
                expect(form.locator("img")).to_have_count(0)
                close.click()
                # A mask sent to review takes its advice out of My Work with it.
                page.locator('nav [data-page="work"]').click()
                page.locator("#select-masks").uncheck()
                masks.last.locator("input").check()
                page.locator('[data-action="agent-send"]').click()
                submit.click()
                expect(page.locator("nav [aria-current=page]")).to_have_attribute(
                    "data-page", "review"
                )
                page.locator('nav [data-page="work"]').click()
                expect(masks).to_have_count(1)
                expect(advice).to_have_count(1)
                assert len(advice_endpoint.calls) == 12

                # With a local model that takes a box on a slice, the check can correct
                # what it flags. A slice is flagged here when it is first seen and passes
                # when it is seen again.
                (checked_id,) = client.get(prefix + "/agents")["generated"]
                with service.store.reading() as session:
                    generated = service.artifacts.array(session.get(Proposal, checked_id).mask_key)
                drawer = Drawer(np.asarray(generated))
                service.models.spatial_provider = lambda model: drawer
                with service.store.transaction() as session:
                    session.insert(
                        ModelRecord(
                            project_id=project,
                            name="Stand-in drawer",
                            provider="medsam2",
                            label_ids=[0],
                            preset="medsam2",
                            read_only=True,
                        )
                    )
                good = advice_endpoint.answers[1]
                seen = set()

                def answer(payload):
                    # A corrected slice comes back with the plain panel it had before.
                    plain = plain_panel(payload)
                    first = plain not in seen
                    seen.add(plain)
                    return flagged_with_outline(payload) if first else good

                advice_endpoint.calls.clear()
                page.reload()
                page.locator('nav [data-page="work"]').click()
                masks.first.locator("input").check()
                check.click()
                option = form.locator('[name="correct"]')
                expect(form.locator(".check-correction")).to_have_text(
                    "Correct what it flags, with Stand-in drawer"
                )
                # The correction is off until the person ticks it.
                expect(option).not_to_be_checked()
                expect(plan).to_contain_text("1 case · 6 slices · 6 images")
                expect(submit).to_have_text("Check masks")
                option.check()
                expect(plan).to_contain_text("1 case · 6 slices · up to ")
                expect(submit).to_have_text("Check and correct masks")
                expect(plan).to_contain_text(
                    "A slice that Stand-in drawer corrects is sent once more for its second check"
                )
                expect(plan.locator(".correction-note")).to_have_text(
                    "Stand-in drawer runs on this server. Where Stand-in checker flags a slice, "
                    "Stand-in drawer draws the label again from the box around Stand-in "
                    "checker’s corrected outline, and Stand-in checker looks at the result once "
                    "more. A slice changes only if it passes that second look. A case with a "
                    "changed slice gets a new generated mask in place of this one, for you to "
                    "inspect and submit. The first and last slices of a label are never changed."
                )
                shown = client.post(
                    prefix + "/generated-masks/check/preview",
                    {
                        "proposal_ids": [checked_id],
                        "model_id": next(
                            m["id"]
                            for m in client.get(prefix + "/models")
                            if m["name"] == "Stand-in checker"
                        ),
                        "slices": "few",
                        "correct_with": next(
                            m["id"]
                            for m in client.get(prefix + "/models")
                            if m["name"] == "Stand-in drawer"
                        ),
                    },
                )
                expect(plan).to_contain_text(f"up to {shown['images']} images")
                for width in (1440, 390, 320):
                    page.set_viewport_size({"width": width, "height": 820})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.set_viewport_size({"width": 1440, "height": 960})
                page.screenshot(path=tmp_path / "mask-correction-plan.png")
                # The order of looks is what decides the answers from here on.
                advice_endpoint.answers = [answer]
                form.locator('[name="remote"]').check()
                submit.click()
                expect(form).not_to_be_visible()
                expect(advice.first).to_contain_text(
                    "Nobody has approved this mask.", timeout=20000
                )
                # The line that announces the finished check does not say nothing changed.
                expect(page.locator("#notice")).to_contain_text(
                    "The advice is shown with each mask in My Work. 1 case has a corrected "
                    "mask there, which nobody has approved."
                )
                job = [j for j in client.get(prefix + "/jobs") if j["kind"] == "mask_check"][-1]
                client.wait(job["id"])
                job = client.get("/api/jobs/" + job["id"])
                (entry,) = job["result"]["checks"]
                corrected = [
                    a for a in entry["advice"] if (a.get("correction") or {}).get("outcome")
                ]
                drawn = [a for a in corrected if a["correction"]["outcome"] == "corrected"]
                assert drawn and len(drawer.boxes) == len(corrected)
                # No more images left than the preview stated, and no outline was kept.
                assert job["result"]["sent"]["second"] == len(corrected)
                assert len(advice_endpoint.calls) == 6 + len(corrected) <= shown["images"]
                assert '"points"' not in json.dumps(job)
                # The corrected mask stands where the checked one stood, unselected.
                replaced = entry["correction"]["proposal_id"]
                assert client.get(prefix + "/agents")["generated"] == [replaced] != [checked_id]
                expect(masks).to_have_count(1)
                expect(masks.first.locator(".mask-viewers")).to_have_attribute(
                    "data-open-mask", replaced
                )
                expect(page.locator(".mask-row input:checked")).to_have_count(0)
                plural = "slice" if len(drawn) == 1 else "slices"
                expect(advice.first.locator(".advice-source")).to_have_text(
                    "Advice from Stand-in checker. Where Stand-in checker flagged them, "
                    f"Stand-in drawer drew {len(drawn)} {plural} of this mask again, and "
                    "Stand-in checker passed each change in a second check. "
                    + (
                        f"{len(corrected) - len(drawn)} flagged "
                        f"{'slice stays' if len(corrected) - len(drawn) == 1 else 'slices stay'}"
                        " as generated. "
                        if len(corrected) != len(drawn)
                        else ""
                    )
                    + "The other pixels are as the mask was generated. "
                    "Nobody has approved this mask."
                )
                expect(advice.first.locator("summary")).to_contain_text(
                    f"Vision check · {len(drawn)} corrected"
                )
                expect(advice.first.locator(".advice-corrected")).to_have_count(len(drawn))
                expect(advice.first.locator(".advice-corrected").first).to_contain_text(
                    "Corrected · was: misses part of the label"
                )
                for width in (1440, 390, 320):
                    page.set_viewport_size({"width": width, "height": 820})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.set_viewport_size({"width": 1440, "height": 960})
                page.screenshot(path=tmp_path / "mask-correction-advice.png", full_page=True)
                # Nothing was submitted, and the corrected mask is the person's to send.
                assert not any(
                    a["annotation_id"]
                    for a in client.get(prefix + "/assets")
                    if a["id"] == entry["asset_id"]
                )
                page.locator('nav [data-page="activity"]').click()
                row = page.locator("#content tbody tr").filter(has_text="Mask check").first
                expect(row).to_contain_text(f"{len(drawn)} corrected by Stand-in drawer")
                row.get_by_role("button", name="Details").click()
                expect(form).to_contain_text(
                    "Stand-in drawer corrected flagged slices of 1 case. That case "
                    "has a new generated mask under My Work, in place of the one that was "
                    "checked. Nobody has approved it, and nothing was accepted, rejected or "
                    "submitted."
                )
                close.click()
                page.locator('nav [data-page="work"]').click()
                masks.first.locator("input").check()
                page.locator('[data-action="agent-send"]').click()
                submit.click()
                expect(page.locator("nav [aria-current=page]")).to_have_attribute(
                    "data-page", "review"
                )
                sent = next(
                    a for a in client.get(prefix + "/assets") if a["id"] == entry["asset_id"]
                )
                assert sent["annotation_id"]
                assert not errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


class Filler:
    """Stands in for a local model that draws a volume from a box on one slice.

    It marks the bright voxels inside the box, through every slice.
    """

    def __init__(self):
        self.slices = []

    def predict_prompted(self, image, label_id, model, spatial, plane, full_volume, progress):
        (top, left, *_), (bottom, right, *_) = spatial.box
        self.slices.append((model.name, plane.index, full_volume))
        values = image[..., 0]
        bright = values > values.min() + 0.72 * (values.max() - values.min())
        inside = np.zeros(values.shape, bool)
        inside[int(top) : int(bottom) + 1, int(left) : int(right) + 1, :] = True
        return Prediction((bright & inside).astype(np.uint8) * label_id)


def bright_region(payload):
    """Answers where a label is from the image alone: the bright region of the slice."""
    address = payload["messages"][-1]["content"][-1]["image_url"]["url"]
    shown = np.asarray(Image.open(io.BytesIO(base64.b64decode(address.split(",", 1)[1]))))
    traced = payload["response_format"]["json_schema"]["name"] == "label_outline"
    bright = shown > 200
    # A few bright pixels are noise and no label.
    if bright.sum() < 32:
        return {"outline": []} if traced else {"boxes": []}
    rows, columns = np.flatnonzero(bright.any(axis=1)), np.flatnonzero(bright.any(axis=0))
    top, left = int(rows[0]), int(columns[0])
    bottom, right = int(rows[-1]) + 1, int(columns[-1]) + 1
    if traced:
        corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
        return {"outline": [{"points": [{"x": x, "y": y} for x, y in corners]}]}
    height, width = shown.shape
    box = [
        1000 * top // height,
        1000 * left // width,
        -(-1000 * bottom // height),
        -(-1000 * right // width),
    ]
    return {"boxes": [{"box_2d": box, "label": "label"}]}


def test_a_hosted_model_helps_make_the_first_mask_of_a_volume(
    tmp_path, monkeypatch, install_test_model, advice_endpoint
):
    from playwright.sync_api import expect, sync_playwright

    # A viewer is set up in this test's own directory, and no model weights are read.
    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    advice_endpoint.answers = [bright_region]
    guide = "The brighter of the two regions."
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            service = stack.app.state.services
            project = small_project(client)["project_id"]
            prefix = "/api/projects/" + project
            described = client.get(prefix)
            client.request(
                "PATCH",
                prefix,
                {
                    "name": described["name"],
                    "instructions": described["instructions"],
                    "structure_guide": {"2": guide},
                    "base_version": described["version"],
                },
            )
            # The project's own model segments Region A. No local model knows Region B.
            local = install_test_model(service, project)
            filler = Filler()
            service.models.spatial_provider = lambda model: filler
            with service.store.transaction() as session:
                session.update(
                    session.get(ModelRecord, local).model_copy(update={"label_ids": [0, 1]})
                )
                for record in (
                    ModelRecord(
                        project_id=project,
                        name="Stand-in locator",
                        provider="openai-chat-polygons",
                        label_ids=[0],
                        config={"url": advice_endpoint.url, "model": "stand-in"},
                    ),
                    ModelRecord(
                        project_id=project,
                        name="Stand-in drawer",
                        provider="medsam2",
                        label_ids=[0],
                        preset="medsam2",
                        read_only=True,
                    ),
                ):
                    session.insert(record)
            models = {m["name"]: m["id"] for m in client.get(prefix + "/models")}
            browser = playwright.chromium.launch()
            try:
                context = browser.new_context(viewport={"width": 1440, "height": 960})
                page = context.new_page()
                page.set_default_timeout(9000)
                errors = []
                context.on("page", lambda p: p.on("pageerror", lambda e: errors.append(str(e))))
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/agents?agent=prepare&project=" + project)
                form = page.locator("#action-form")
                close = page.locator("#close-dialog")
                submit = form.locator('button[type="submit"]')
                plan = form.locator(".agent-plan")
                page.get_by_role("button", name="Generate masks").click()
                # The dialog opens as it always did: the local model and what it segments.
                chosen = form.locator('[name="first"]')
                expect(chosen).to_have_value(local)
                expect(form.locator("[data-first] details")).to_have_count(0)
                # The labels are named here. Left empty, they are the project's labels that
                # the model segments.
                expect(form.locator("[data-structures] label")).to_contain_text("Labels")
                expect(form.locator('[name="labels"]')).to_have_value("")
                expect(plan).to_contain_text("5 cases · 5 predictions")
                expect(plan).to_contain_text("Region A")
                # The hosted model is one more choice under Model, and brings one label.
                expect(chosen.locator("option")).to_have_text(
                    ["Test segmenter", "Stand-in locator · Remote · first annotation"]
                )
                chosen.select_option(models["Stand-in locator"])
                expect(form.locator("[data-purpose]")).to_have_text(
                    "For a label that no local model segments yet. A hosted vision model is "
                    "shown single slices of each volume to find the label, and a mask is made "
                    "from what it answers. The masks appear in My Work. You choose which ones "
                    "to send to Reviews."
                )
                expect(form.locator("[data-structures] label")).to_contain_text("Label")
                expect(form.locator('[name="labels"]')).to_have_value("Region B")
                advanced = form.locator("[data-first] details")
                expect(advanced.locator("summary")).to_have_text("Advanced options")
                assert advanced.get_attribute("open") is None
                form.locator('[name="limit"]').fill("2")
                expect(plan).to_contain_text("2 cases · up to 38 images")
                expect(plan).to_contain_text(
                    "Sent to Stand-in locator at 127.0.0.1, with the name and guide note of "
                    "the label: Region B."
                )
                expect(plan).to_contain_text(
                    "Each image is one slice, windowed for display, without a file name or "
                    "identifier. At most 19 images of a case are sent: 8 evenly spaced slices "
                    "to find the label, and 8 more between them when none shows it, then 3 "
                    "slices inside what was found, for the boxes."
                )
                expect(plan).to_contain_text(
                    "Stand-in drawer draws the mask on this server from those boxes. Weight "
                    "terms: research and education only, including fine-tuned versions."
                )
                expect(plan.get_by_role("link", name="Weight terms")).to_have_attribute(
                    "href", re.compile(r"^https://huggingface\.co/wanglab/MedSAM2/")
                )
                expect(plan).to_contain_text(
                    "A case gets no mask when the label is not found, the boxes disagree or "
                    "Stand-in drawer draws nothing. It is listed with the reason and stays for "
                    "a person to annotate. Nothing is accepted or submitted."
                )
                expect(plan).to_contain_text(
                    "I approve sending images to Stand-in locator. Charges may apply."
                )
                # The other method is under Advanced options, and says what it costs.
                advanced.locator("summary").click()
                expect(advanced).to_contain_text(
                    "Outlining asks the hosted model to draw every slice: it sends many more "
                    "images and uses no local model."
                )
                expect(form.locator('[name="segmenter"]')).to_have_value(models["Stand-in drawer"])
                form.locator('[name="method"]').select_option("outline")
                expect(plan).to_contain_text("2 cases · up to 80 images")
                expect(plan).to_contain_text(
                    "Stand-in locator outlines the label on each of those slices, and its "
                    "outlines are the mask. No local model is used."
                )
                expect(form.locator('[name="segmenter"]')).to_be_disabled()
                for width in (1440, 768, 390, 320):
                    page.set_viewport_size({"width": width, "height": 820})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.set_viewport_size({"width": 1440, "height": 960})
                form.locator('[name="method"]').select_option("locate")
                expect(plan).to_contain_text("2 cases · up to 38 images")
                page.screenshot(path=tmp_path / "first-annotation-plan.png")
                # The dialog does not submit until the person approves sending images.
                submit.click()
                expect(form).to_be_visible()
                assert not advice_endpoint.calls
                assert not [
                    j for j in client.get(prefix + "/jobs") if j["kind"] == "batch_annotate"
                ]
                form.locator('[name="remote"]').check()
                submit.click()
                expect(form).not_to_be_visible()
                masks = page.locator(".generated-masks .mask-row")
                expect(masks).to_have_count(2, timeout=30000)
                (job,) = [j for j in client.get(prefix + "/jobs") if j["kind"] == "batch_annotate"]
                job = client.wait(job["id"]) and client.get("/api/jobs/" + job["id"])
                # No more images left than the dialog stated, each alone with its question.
                sent = advice_endpoint.calls
                assert len(sent) == job["result"]["sent"]["images"] == 22 <= 38
                assert all(len(call["messages"][-1]["content"]) == 2 for call in sent)
                questions = [
                    json.loads(call["messages"][-1]["content"][0]["text"]) for call in sent
                ]
                assert {q["label"] for q in questions} == {"Region B"}
                assert {q["guide"] for q in questions} == {guide}
                assert "synthetic" not in json.dumps(sent) and project not in json.dumps(sent)
                # Each row names the local model that drew the mask and how it was located.
                assets = {a["id"]: a for a in client.get(prefix + "/assets")}
                for row, check in zip(masks.all(), job["result"]["checks"], strict=True):
                    first = check["first"]
                    assert len(first["sent"]) == 11 and len(first["prompted"]) == 3
                    expect(row.locator("h3")).to_have_text(assets[check["asset_id"]]["name"])
                    expect(row).to_contain_text("Stand-in drawer · Region B")
                    expect(row).to_contain_text(
                        "Drawn from the boxes that Stand-in locator gave on slices K "
                        f"{first['prompted'][0]}, {first['prompted'][1]} and "
                        f"{first['prompted'][2]}. 11 images sent to 127.0.0.1."
                    )
                    # The mask is where the label is in the case.
                    proposal = client.get("/api/proposals/" + check["proposal_id"])
                    assert proposal["status"] == "pending" and proposal["label_ids"] == [2]
                    assert proposal["model_ids"] == [models["Stand-in drawer"]]
                    mask = np.frombuffer(
                        http.get(f"/api/proposals/{check['proposal_id']}/mask.bin").content,
                        np.uint8,
                    ).reshape(assets[check["asset_id"]]["spatial_shape"])
                    reference = np.asarray(reference_mask(check["asset_id"]), np.uint8)
                    overlap = np.logical_and(mask == 2, reference == 2).sum()
                    assert 2 * overlap / ((mask == 2).sum() + (reference == 2).sum()) > 0.9
                    assert set(np.unique(mask)) == {0, 2}
                assert [(name, full) for name, _, full in filler.slices] == [
                    ("Stand-in drawer", True)
                ] * 6
                # Nothing was accepted or submitted.
                assert not any(a["annotation_id"] for a in assets.values())
                assert client.get(prefix + "/decisions") == []
                expect(page.locator(".mask-row input:checked")).to_have_count(0)
                for width in (1440, 390, 320):
                    page.set_viewport_size({"width": width, "height": 820})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.set_viewport_size({"width": 1440, "height": 960})
                page.screenshot(path=tmp_path / "first-annotation-masks.png", full_page=True)
                # Activity says what left the server.
                page.locator('nav [data-page="activity"]').click()
                row = page.locator("#content tbody tr").filter(has_text="Batch segmentation")
                expect(row).to_contain_text(
                    "2 masks generated · 0 sent to Reviews by this run · 22 images sent to "
                    "Stand-in locator"
                )
                row.get_by_role("button", name="Results").click()
                expect(form).to_contain_text(
                    "22 images of 2 cases sent to Stand-in locator at 127.0.0.1."
                )
                expect(form.locator("[data-open-mask]")).to_have_count(2)
                close.click()

                # A case whose label the hosted model does not find gets no mask, and says so.
                before = len(sent)
                advice_endpoint.answers = [
                    lambda payload: (
                        {"boxes": []} if len(sent) - before <= 16 else bright_region(payload)
                    )
                ]
                page.locator('nav [data-page="agents"]').click()
                page.locator('.agent-card[data-agent="prepare"] h4 button').click()
                page.get_by_role("button", name="Generate masks").click()
                chosen.select_option(models["Stand-in locator"])
                form.locator('[name="limit"]').fill("2")
                expect(plan).to_contain_text("2 cases · up to 38 images")
                form.locator('[name="remote"]').check()
                submit.click()
                expect(form).not_to_be_visible()
                expect(masks).to_have_count(3, timeout=30000)
                second = [j for j in client.get(prefix + "/jobs") if j["kind"] == "batch_annotate"]
                second = next(j for j in second if j["id"] != job["id"])
                second = client.wait(second["id"]) and client.get("/api/jobs/" + second["id"])
                (failure,) = second["result"]["failed"]
                assert failure["error"] == (
                    "Stand-in locator did not find Region B on any of the 16 slices it was "
                    "shown. No mask was generated."
                )
                # Both rounds of the search for the one, and the usual eleven for the other.
                assert len(sent) - before == second["result"]["sent"]["images"] == 27
                page.locator('nav [data-page="activity"]').click()
                row = page.locator("#content tbody tr").filter(has_text="Batch segmentation").first
                expect(row).to_contain_text(
                    "1 mask generated · 0 sent to Reviews by this run · 1 failed · 27 images "
                    "sent to Stand-in locator"
                )
                row.get_by_role("button", name="Results").click()
                expect(form).to_contain_text(f"{failure['name']} · {failure['error']}")
                expect(form).to_contain_text(
                    "A case listed with a reason has no mask. Annotate it in a viewer."
                )
                page.screenshot(path=tmp_path / "first-annotation-failed.png")
                close.click()
                assert not any(
                    a["annotation_id"] or a["revision"] for a in client.get(prefix + "/assets")
                )

                # The mask opens in OHIF as any generated mask does.
                page.locator('nav [data-page="work"]').click()
                opened = job["result"]["checks"][0]
                target = page.locator(f'[data-open-mask="{opened["proposal_id"]}"]')
                with page.expect_popup() as popup:
                    target.get_by_role("button", name="OHIF", exact=True).click()
                viewer = popup.value
                viewer.wait_for_url("**/ohif/**", timeout=1800000)
                expect(viewer.get_by_role("button", name="Send prompt", exact=True)).to_be_enabled(
                    timeout=120000
                )
                expect(viewer.get_by_role("log")).to_contain_text(
                    assets[opened["asset_id"]]["name"]
                )
                expect(viewer.locator(".monailabel-loading")).to_have_text(
                    "Generated mask loaded. Inspect it before submitting.", timeout=60000
                )
                # The viewer opens on its first image, which shows nothing of this label,
                # so it moves to an image that holds the mask.
                shown = """() => {
                    const s = window.services;
                    const viewport = s.cornerstoneViewportService.getCornerstoneViewport(
                        s.viewportGridService.getActiveViewportId()
                    );
                    return viewport.getSliceIndex?.() ?? viewport.getCurrentImageIdIndex();
                }"""
                viewer.wait_for_function(f"() => ({shown})() > 0", timeout=30000)
                dismiss = viewer.get_by_role("button", name="Confirm and hide")
                if dismiss.is_visible():
                    dismiss.click()
                # OHIF holds the label's segment with as many voxels as the mask has.
                figures = """() => {
                    const mask = window.services.segmentationService.getSegmentations().find(
                        (item) => item.segmentationId.startsWith('monailabel:')
                    );
                    return mask?.segments[2]?.cachedStats?.namedStats || null;
                }"""
                viewer.wait_for_function(
                    f"() => Object.keys(({figures})() || {{}}).length", timeout=60000
                )
                stats = viewer.evaluate(figures)
                kept = np.frombuffer(
                    http.get(f"/api/proposals/{opened['proposal_id']}/mask.bin").content, np.uint8
                )
                assert stats["count"]["value"] == int((kept == 2).sum()), stats
                # The image shown holds some of it, whichever way the images are counted.
                volume = kept.reshape(assets[opened["asset_id"]]["spatial_shape"])
                at = viewer.evaluate(shown)
                assert (volume[:, :, at] == 2).any() or (volume[:, :, -1 - at] == 2).any(), at
                viewer.screenshot(path=tmp_path / "first-annotation-ohif.png")
                # Opening it made the person's own draft of that mask, and submitted nothing.
                draft = client.get(f"/api/assets/{opened['asset_id']}/mask-draft?mode=annotation")
                assert draft["draft"]["proposal_id"] == opened["proposal_id"]
                assert draft["draft"]["prepared"] is True
                assert not client.get("/api/assets/" + opened["asset_id"])["annotation_id"]
                assert not errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


SLAB = (16, 16, 16)


def slab(number):
    """A small volume whose label is a bright box. Each has its own brightness."""
    image = np.zeros(SLAB, np.float32)
    start = 3 + number % 3
    image[start : start + 7, 4:12, 4:12] = 1000 + 10 * number
    return image


def slab_label(values, moved=0):
    """The bright box of a slab, moved by `moved` voxels along its thickness."""
    found = values > (values.min() + values.max()) / 2
    return np.roll(found, moved, axis=0).astype(np.uint8)


PASSED = {
    "verdict": "correct",
    "problems": [],
    "label_visible": True,
    "explanation": "The outline follows the label.",
    "corrected_outline": [],
}


def test_new_label_selects_a_vision_model_on_a_shared_gateway(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    from monailabel.providers.catalog import SERVICES

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url) as http, sync_playwright() as playwright:
            client = Client(http=http)
            account = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", account)
            pid = client.post(
                "/api/projects",
                {
                    "name": "Abdomen",
                    "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}],
                },
            )["id"]
            prefix = "/api/projects/" + pid
            path = prefix + "/labels/1/agent"
            image = nib.Nifti1Image(slab(0), np.eye(4))
            assert (
                http.post(
                    prefix + "/assets/upload",
                    params={"name": "scan.nii.gz"},
                    content=gzip.compress(image.to_bytes()),
                ).status_code
                == 201
            )
            # No keys or inference. Only the connection metadata is used in this dialog.
            with stack.app.state.services.store.transaction() as session:
                for name in ("Vision A", "Vision B"):
                    session.insert(
                        ModelRecord(
                            project_id=pid,
                            name=name,
                            provider="openai-chat-polygons",
                            label_ids=[0],
                            config={"url": SERVICES["nvidia"].inference_url, "model": name},
                        )
                    )
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.set_default_timeout(7000)
            assert page.request.post(stack.url + "/api/auth/login", data=account).ok
            page.goto(stack.url + "/agents?agent=label&project=" + pid)
            page.get_by_role("button", name="Start for a label").click()
            form = page.locator("#action-form")
            # Confirm the model with Start, keeping every later step manual.
            form.locator('[name="continues"]').uncheck()
            form.locator(".label-settings summary").click()
            panel = form.locator(".label-sends")
            model = panel.get_by_role("combobox", name="Vision model", exact=True)
            save = form.get_by_role("button", name="Save settings")
            expect(save).to_have_count(0)
            expect(form).not_to_contain_text("Save settings")
            allow = panel.locator('[name="sends"]')
            confirm = panel.locator('[name="confirm_sends"]')
            expect(panel).to_contain_text("NVIDIA gateway")
            expect(panel).to_contain_text("inference-api.nvidia.com")
            expect(allow).not_to_be_checked()
            expect(confirm).to_be_hidden()
            allow.check()
            confirm.check()
            model.select_option(label="Vision B")
            expect(allow).not_to_be_checked()
            expect(confirm).to_be_hidden()
            allow.check()
            expect(confirm).not_to_be_checked()
            expect(panel).to_contain_text("Vision B at inference-api.nvidia.com")
            for width in (390, 1280):
                page.set_viewport_size({"width": width, "height": 900})
                assert panel.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
            confirm.check()
            assert not client.get(path)["sharing_approved"]
            start = form.get_by_role("button", name="Start New label")
            expect(start).to_be_enabled()
            start.scroll_into_view_if_needed()
            page.locator("#dialog").screenshot(path=tmp_path / "start-advanced.png")
            start.click()
            expect(form.locator('.label-steps [aria-current="step"]')).to_have_text(
                "First annotations"
            )
            form.locator(".label-settings summary").click()
            expect(save).to_be_visible()
            expect(panel).to_contain_text("Approved by")
            current = client.get(path)
            assert current["sharing_approved"] and current["hosted"]["name"] == "Vision B"
            model.select_option(label="Vision A")
            expect(panel).to_contain_text("revokes the previous approval")
            save.click()
            expect(panel).to_contain_text("Automatic sharing is off")
            current = client.get(path)
            assert not current["settings"]["sends"] and current["hosted"]["name"] == "Vision A"
            assert not client.get(prefix + "/jobs")
            browser.close()
    finally:
        stack.stop_workspace()


def test_new_label_takes_a_label_to_a_local_model_on_both_routes(
    tmp_path, monkeypatch, advice_endpoint
):
    pytest.importorskip("monailabel.monai")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    # One stand-in for the hosted vision model: it finds the bright box, and it passes
    # every slice of a mask it is asked to check.
    advice_endpoint.answers = [
        lambda payload: (
            PASSED
            if payload["response_format"]["json_schema"]["name"] == "mask_advice"
            else bright_region(payload)
        )
    ]
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=60) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            service = stack.app.state.services
            project = client.post(
                "/api/projects",
                {
                    "name": "Abdomen",
                    "labels": [
                        {"id": 0, "name": "Background"},
                        {"id": 1, "name": "Spleen"},
                    ],
                },
            )["id"]
            prefix = "/api/projects/" + project
            agent = prefix + "/labels/1/agent"
            assets = []
            for number in range(10):
                response = http.post(
                    prefix + "/assets/upload",
                    params={"name": f"scan-{number:02}.nii.gz", "group_id": f"patient-{number:02}"},
                    content=gzip.compress(nib.Nifti1Image(slab(number), np.eye(4)).to_bytes()),
                )
                assert response.status_code == 201, response.text
                assets.append(response.json())
            # The stand-ins: a specialist that knows "Spleen" and lies one voxel off, a
            # trained version that is exact, and a local model that draws from a box.
            predicted = []

            def predict(project, model, image, prompt="", affine=None):
                predicted.append(model.provider)
                moved = 1 if model.provider == "vista3d" else 0
                return slab_label(image[..., 0], moved) * next(i for i in model.label_ids if i)

            filler = Filler()
            service.models.predict = predict
            service.models.spatial_provider = lambda model: filler
            with service.store.transaction() as session:
                for record in (
                    ModelRecord(
                        project_id=project,
                        name="VISTA3D",
                        provider="vista3d",
                        read_only=True,
                        label_ids=[0],
                    ),
                    ModelRecord(
                        project_id=project,
                        name="Stand-in vision",
                        provider="openai-chat-polygons",
                        label_ids=[0],
                        config={"url": advice_endpoint.url, "model": "stand-in"},
                    ),
                    ModelRecord(
                        project_id=project,
                        name="Stand-in drawer",
                        provider="medsam2",
                        label_ids=[0],
                        preset="medsam2",
                        read_only=True,
                    ),
                ):
                    session.insert(record)
            # The smallest network that trains: the test is about the steps, and a manager
            # confirms each of them here.
            client.request(
                "PUT",
                agent + "/settings",
                {
                    "base_version": 0,
                    "continues": False,
                    "recipe_settings": {
                        "patch_size": 16,
                        "channels": [4, 8, 16, 32],
                        "epochs": 1,
                        "steps_per_epoch": 1,
                    },
                },
            )

            def jobs(kind):
                return [j for j in client.get(prefix + "/jobs") if j["kind"] == kind]

            def finished(kind, count=1):
                """Wait for the newest job of a kind and return it."""
                deadline = time.monotonic() + 60
                while len(found := jobs(kind)) < count:
                    assert time.monotonic() < deadline, kind
                    time.sleep(0.1)
                newest = max(found, key=lambda j: j["created_at"])
                client.wait(newest["id"], timeout=300)
                return client.get("/api/jobs/" + newest["id"])

            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1536, "height": 864})
                page.set_default_timeout(9000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/?project=" + project)
                dialog = page.locator("#dialog")
                form = page.locator("#action-form")
                close = page.locator("#close-dialog")
                submit = form.locator('button[type="submit"]')
                plan = form.locator(".agent-plan")
                steps = form.locator(".label-steps")
                current = steps.locator('[aria-current="step"]')

                def open_new_label():
                    page.locator('nav [data-page="overview"]').click()
                    page.get_by_role("button", name="Open New label").click()
                    expect(form.locator(".label-route")).to_be_visible()

                def fits():
                    """The dialog shows whole, without scrolling it."""
                    return page.evaluate(
                        "(() => { const d = document.querySelector('#dialog');"
                        " return d.scrollHeight <= d.clientHeight; })()"
                    )

                # Overview lists New label among the project's agents, in the agent's own
                # words, and with no card of its own.
                card = page.locator(".agent-list .new-label-entry")
                expect(card.locator("h3")).to_have_text("New label")
                expect(card).to_contain_text("from its first annotations to a local model")
                expect(card).to_contain_text("it goes on by itself")
                expect(page.locator(".new-label-card")).to_have_count(0)
                open_new_label()
                expect(page.locator("#dialog-title")).to_have_text("New label")
                expect(form.locator('[name="label"] option')).to_have_text(
                    ["Spleen", "Add a label…"]
                )
                # The known route: the specialist makes the first annotations here.
                expect(form.locator(".label-route")).to_have_text(
                    "First annotations · VISTA3D (local)"
                )
                switch = form.get_by_role("switch", name="Treat as a new label")
                expect(switch).not_to_be_checked()
                expect(form.locator(".label-override-state")).to_have_text(
                    "Skips VISTA3D for annotation and comparison."
                )
                switch.check()
                expect(form.locator(".label-route")).to_contain_text("Stand-in vision at 127.0.0.1")
                expect(submit).to_be_enabled()
                assert not client.get(agent)["settings"]["treat_as_new"]
                switch.uncheck()
                expect(steps.locator("li")).to_have_text(
                    [
                        "Start",
                        "First annotations",
                        "Check with a vision model",
                        "Review by people",
                        "Train a local model",
                        "Compare on held-out cases",
                    ]
                )
                expect(current).to_have_text("Start")
                expect(form.locator(".label-step-sentence")).to_be_hidden()
                expect(plan.locator("strong")).to_have_text("Spleen local model")
                expect(plan.locator(".chip")).to_have_text("U-Net")
                expect(plan).to_contain_text("2 of 10 patient groups")
                expect(plan).to_contain_text("No images sent at Start.")
                expect(plan.locator("details ul")).to_be_hidden()
                plan.get_by_text("Training details").click()
                expect(plan.locator("details ul")).to_contain_text("1 epoch of 1 step")
                plan.get_by_text("Training details").click()
                # Settings stay closed until a manager opens them, and the record too.
                assert form.locator("details.label-settings").get_attribute("open") is None
                assert form.locator("details.label-record").get_attribute("open") is None
                expect(form.locator("details.label-record summary")).to_have_text(
                    "Record · 0 images sent · 0 accepted cases · 0 versions"
                )
                assert fits()
                expect(submit).to_have_text("Start New label")
                submit.click()
                # A step without a job shows where the label stands next.
                expect(current).to_have_text("First annotations")
                held = client.get(agent)["held_out_assets"]
                assert len(held) == 2
                expect(form.locator('[name="limit"]')).to_have_attribute("placeholder", "5")
                form.locator('[name="limit"]').fill("6")
                expect(plan).to_contain_text("6 cases · 2 held out")
                expect(plan).to_contain_text("Nothing leaves this server.")
                expect(form.locator('[name="remote"]')).to_have_count(0)
                expect(submit).to_have_text("Make first annotations")
                submit.click()
                expect(form).not_to_be_visible()
                finished("batch_annotate")
                expect(page.locator(".generated-masks .mask-row")).to_have_count(6, timeout=30000)
                assert predicted == ["vista3d"] * 6 and not advice_endpoint.calls

                # On the known route a check by the hosted model is proposed before people
                # review. Auto-accept is a setting that a manager confirms.
                open_new_label()
                expect(current).to_have_text("Check with a vision model")
                expect(plan).to_contain_text("6 cases · 18 slices · up to 30 images")
                expect(plan).to_contain_text("Nothing is accepted or submitted.")
                settings = form.locator("details.label-settings")
                settings.locator("summary").click()
                expect(settings.locator('[name="batch_size"]')).to_have_value("5")
                settings.locator('[name="batch_size"]').fill("10")
                settings.locator('[name="train_at"]').fill("4")
                settings.locator('[name="min_held_out"]').fill("2")
                # The floor for each held-out case is a setting beside the pooled one.
                floor = settings.get_by_label("Dice every held-out case needs")
                expect(floor).to_have_value("0.7")
                floor.fill("0.6")
                slices = settings.locator('[name="check_slices"]')
                auto = settings.locator('[name="auto_accept"]')
                expect(slices).to_have_value("few")
                auto.check()
                expect(slices).to_be_disabled()
                expect(slices).to_have_value("every")
                auto.uncheck()
                expect(slices).to_be_enabled()
                expect(slices).to_have_value("few")
                auto.check()
                save = settings.get_by_role("button", name="Save settings")
                save.click()
                # Without its confirmation the setting stays off, and the page says why.
                expect(settings.locator("[data-settings-status]")).to_have_text(
                    "Confirm auto-accept. Training cases that pass every check would be "
                    "accepted without a person. Held-out and evaluation-only cases always "
                    "need a person."
                )
                assert client.get(agent)["settings"]["auto_accept"] is False
                assert not advice_endpoint.calls
                settings.locator('[name="confirm_auto_accept"]').check()
                save.click()
                expect(settings.locator("[data-settings-status]")).to_have_text("Settings saved.")
                expect(slices).to_be_disabled()
                expect(slices).to_have_value("every")
                assert client.get(agent)["settings"]["check_slices"] == "few"
                expect(settings).to_contain_text("On since ")
                expect(settings).to_contain_text(f"(UTC), turned on by {stack.username}.")
                saved = client.get(agent)["settings"]
                assert (saved["auto_accept"], saved["train_at"], saved["min_held_out"]) == (
                    True,
                    4,
                    2,
                )
                assert saved["case_floor"] == 0.6
                assert saved["batch_size"] == 10
                settings.locator("summary").click()
                # The preview now says what auto-accept does, and what it costs.
                expect(plan).to_contain_text("6 cases · 48 slices · up to 72 images")
                accepts = plan.locator(".label-accepts")
                # One day in one dialog: the page states it as the server's sentence does.
                on = datetime.fromisoformat(saved["auto_accept_at"])
                since = f"{on.day} {on:%B %Y} (UTC)"
                expect(accepts).to_contain_text(
                    f"Auto-accept has been on since {since}, turned on by {stack.username}."
                )
                expect(settings).to_contain_text(
                    f"On since {since}, turned on by {stack.username}.", use_inner_text=False
                )
                expect(accepts).to_contain_text(
                    "Training cases whose every checked slice passes, the label's first and "
                    "last slices among them, are submitted and accepted without a person. "
                    "Held-out and evaluation-only cases always wait for a person. 4 of these "
                    "6 masks are of training cases. With auto-accept on the check sends every "
                    "annotated slice."
                )
                expect(plan).to_contain_text(
                    "Up to 72 images of 6 cases are sent to Stand-in vision at 127.0.0.1, with "
                    "the name and guide note of the label."
                )
                expect(plan).to_contain_text(
                    "Stand-in drawer runs on this server. Weight terms: research and "
                    "education only, including fine-tuned versions."
                )
                expect(submit).to_have_text("Check and correct masks")
                page.screenshot(path=tmp_path / "new-label-check-auto-accept.png")
                assert fits()
                # Nothing is sent until the manager approves sending images.
                submit.click()
                expect(form).to_be_visible()
                assert not advice_endpoint.calls and not jobs("mask_check")
                form.locator('[name="remote"]').check()
                submit.click()
                expect(form).not_to_be_visible()
                check = finished("mask_check")
                assert check["status"] == "succeeded"
                assert len(advice_endpoint.calls) == check["result"]["sent"]["images"] == 48
                decided = {
                    entry["asset_id"]: entry["auto_accept"] for entry in check["result"]["checks"]
                }
                # The training cases were accepted without a person; the held-out ones wait.
                accepted = sorted(a for a, d in decided.items() if d["accepted"])
                assert accepted == sorted(set(decided) - set(held)) and len(accepted) == 4
                assert {decided[a]["reason"] for a in held} == {
                    "Held-out cases always need a person."
                }
                status = client.get(agent)
                assert status["cases"]["accepted"] == {"total": 4, "held_out": 0}
                assert status["cases"]["generated"] == {"total": 2, "held_out": 2}
                # A person corrects and accepts the held-out cases.
                masks = {p.asset_id: p.id for p in service.store.list(Proposal, project)}
                for asset_id in held:
                    asset = client.get("/api/assets/" + asset_id)
                    number = next(n for n, a in enumerate(assets) if a["id"] == asset_id)
                    annotation = client.post(
                        f"/api/assets/{asset_id}/review",
                        {
                            "base_revision": asset["revision"],
                            "covered_labels": [0, 1],
                            "mask": slab_label(slab(number)).tolist(),
                            "proposal_id": masks[asset_id],
                            "active_seconds": 95,
                            "edits": 4,
                        },
                    )
                    client.post(
                        f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"}
                    )

                # The override: the same label by the other route, with a hosted model's help.
                open_new_label()
                expect(current).to_have_text("Train a local model")
                switch.check()
                expect(form.locator(".label-route")).to_have_text(
                    '"Spleen" is treated as a new label, so VISTA3D is left out and Stand-in '
                    "vision helps make its first annotations, which sends images to 127.0.0.1."
                )
                expect(form.locator(".label-override-state")).to_have_text(
                    "In force: VISTA3D is left out for this label."
                )
                assert client.get(agent)["route"] == "override"
                steps.get_by_label("First annotations").check()
                form.locator('[name="limit"]').fill("2")
                expect(plan).to_contain_text("2 cases · up to 38 images")
                expect(plan).to_contain_text(
                    'Stand-in vision finds "Spleen" on a few slices of 2 cases and Stand-in '
                    "drawer draws the masks on this server."
                )
                expect(plan).to_contain_text(
                    "Up to 38 images of 2 cases are sent to Stand-in vision at 127.0.0.1, with "
                    "the name and guide note of the label. Each image is one slice, windowed "
                    "for display, without a file name or identifier; at most 19 of a case."
                )
                expect(plan).to_contain_text(
                    "Stand-in drawer runs on this server. Weight terms: research and "
                    "education only, including fine-tuned versions."
                )
                expect(plan.get_by_role("link", name="Weight terms")).to_have_attribute(
                    "href", re.compile(r"^https://huggingface\.co/wanglab/MedSAM2/")
                )
                expect(plan).to_contain_text(
                    "I approve sending images to Stand-in vision. Charges may apply."
                )
                expect(submit).to_have_text("Make first annotations")
                page.screenshot(path=tmp_path / "new-label-override-first.png")
                assert fits()
                for width in (1536, 768, 390):
                    page.set_viewport_size({"width": width, "height": 864})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    assert page.evaluate(
                        "(() => { const d = document.querySelector('#dialog');"
                        " return d.scrollWidth <= d.clientWidth; })()"
                    )
                page.screenshot(path=tmp_path / "new-label-override-first-390.png")
                page.set_viewport_size({"width": 1536, "height": 864})
                before = len(advice_endpoint.calls)
                submit.click()
                expect(form).to_be_visible()
                assert len(advice_endpoint.calls) == before
                form.locator('[name="remote"]').check()
                submit.click()
                expect(form).not_to_be_visible()
                first = finished("batch_annotate", 2)
                assert first["status"] == "succeeded", first["error"]
                located = len(advice_endpoint.calls) - before
                assert located == first["result"]["sent"]["images"] <= 38
                assert len(first["result"]["proposal_ids"]) == 2
                assert predicted == ["vista3d"] * 6
                assert {name for name, _, _ in filler.slices} == {"Stand-in drawer"}

                # Enough is accepted: train, and compare on the held-out cases.
                open_new_label()
                expect(current).to_have_text("Train a local model")
                expect(plan).to_contain_text("Trains Spleen local model (U-Net) on 4 accepted")
                expect(plan).to_contain_text("Nothing is sent to a hosted model.")
                expect(submit).to_have_text("Start training")
                submit.click()
                expect(form).not_to_be_visible()
                assert finished("train")["status"] == "succeeded"
                open_new_label()
                expect(current).to_have_text("Compare on held-out cases")
                expect(plan).to_contain_text("2 held-out accepted cases")
                submit.click()
                expect(form).not_to_be_visible()
                # With the specialist left out the version is scored on the held-out cases alone.
                assert finished("label_compare")["status"] == "succeeded"
                assert not jobs("evaluate")
                # The comparison is the last step. New label says how the version scored
                # and that it meets what the run asks, and chooses no model: the project's
                # defaults are as they were, and nothing offers to make or restore one.
                open_new_label()
                version = next(
                    m for m in client.get(prefix + "/models") if m["provider"] == "monai-unet"
                )
                expect(steps.locator("li")).to_have_count(6)
                expect(steps.get_by_label("Make it the default")).to_have_count(0)
                expect(form.locator(".label-default")).to_have_count(0)
                expect(
                    form.get_by_role("button", name="Restore the previous default")
                ).to_have_count(0)
                expect(form.locator("[data-steps]")).to_contain_text(
                    "Spleen local model scored 1.000 on 2 held-out patient groups, which "
                    "meets what this run asks of a local model (0.850, every case 0.600). "
                    "Choose it wherever a model is chosen."
                )
                assert client.get(prefix)["defaults"] == {}
                page.screenshot(path=tmp_path / "new-label-compared.png")
                for width in (1536, 390):
                    page.set_viewport_size({"width": width, "height": 864})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    assert page.evaluate(
                        "(() => { const d = document.querySelector('#dialog');"
                        " return d.scrollWidth <= d.clientWidth; })()"
                    )
                page.screenshot(path=tmp_path / "new-label-compared-390.png")
                page.set_viewport_size({"width": 1536, "height": 864})

                # The record: what left by purpose and host, what each accepted case cost,
                # and how each version scored on held-out cases.
                record = form.locator("details.label-record")
                expect(record.locator("summary")).to_have_text(
                    f"Record · {48 + located} images sent · 6 accepted cases, 4 without a "
                    "person · 1 version"
                )
                record.locator("summary").click()
                rows = record.locator("tbody tr")
                expect(rows.filter(has_text="Check")).to_contain_text("Stand-in vision127.0.0.148")
                expect(rows.filter(has_text="Finding the label")).to_contain_text(
                    f"Stand-in vision127.0.0.1{located}"
                )
                expect(
                    rows.filter(
                        has_text="Accepted by New label, under the auto-accept setting of "
                        + stack.username
                    )
                ).to_have_count(4)
                expect(rows.filter(has_text="held out")).to_have_count(2)
                expect(rows.filter(has_text="held out").first).to_contain_text("1 min 35 s")
                expect(rows.filter(has_text="not measured")).to_have_count(4)
                expect(rows.filter(has_text="Spleen local model")).not_to_contain_text("default")
                expect(rows.filter(has_text="Spleen local model")).to_contain_text(
                    "Dice 1.000 on 2 held-out cases"
                )
                # The lowest case stands beside the Dice that every case needed.
                expect(rows.filter(has_text="Spleen local model")).to_contain_text(
                    " 1.000, needed 0.60"
                )
                record.scroll_into_view_if_needed()
                page.screenshot(path=tmp_path / "new-label-record.png")
                for width in (1536, 390):
                    page.set_viewport_size({"width": width, "height": 864})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.screenshot(path=tmp_path / "new-label-record-390.png")
                page.set_viewport_size({"width": 1536, "height": 864})
                close.click()
                expect(dialog).not_to_be_visible()
                # An automatic decision reads as one in Reviews.
                page.locator('nav [data-page="review"]').click()
                page.locator("#review-filter").select_option("accepted")
                automatic = page.locator("#content tbody tr").filter(
                    has_text="Accepted by New label without a person, under the auto-accept "
                    f"setting of {stack.username}, on since {since}."
                )
                expect(automatic).to_have_count(4)
                expect(automatic.first).to_contain_text(
                    'Stand-in vision passed all 8 annotated slices of "Spleen", its first and '
                    "last slices among them."
                )
                # Models lists the trained model as one card and marks no model as a
                # default. The comparison that New label made is listed in the model's
                # window and where comparisons are looked for.
                page.locator('nav [data-page="models"]').click()
                mine = page.locator(f'[data-model-id="{version["id"]}"]')
                expect(mine.locator("h3")).to_have_text("Spleen local model")
                expect(mine.locator("[data-model-versions]")).to_contain_text("Dice 1.000")
                expect(page.locator("#content .badge.Default")).to_have_count(0)
                expect(
                    page.locator("#content").get_by_role("button", name="Make default")
                ).to_have_count(0)
                mine.get_by_role("button", name="Details of Spleen local model").click()
                window = page.locator("#dialog.model-window")
                found = (
                    "Spleen · Dice 1.000 on 2 held-out cases in 2 patient groups · "
                    f"{on.day} {on:%B %Y} (UTC) · first annotations"
                )
                expect(window.locator("[data-label-comparison]")).to_contain_text(found)
                expect(window.locator(".version-row .dice strong").first).to_have_text("1.000")
                expect(window).not_to_contain_text("No target met the promotion criteria")
                expect(window).not_to_contain_text("is the default for")
                expect(window.get_by_role("button", name="Make default")).to_have_count(0)
                page.screenshot(path=tmp_path / "models-label-version.png")
                page.keyboard.press("Escape")
                expect(window).not_to_be_visible()
                page.locator('[data-action="model-tab"][data-id="evaluation"]').click()
                listed = page.locator(f'[data-evaluated-model="{version["id"]}"]')
                expect(listed).to_contain_text("New label comparison")
                expect(listed.locator("[data-label-comparison]")).to_contain_text(found)
                expect(listed.locator("[data-label-comparison]")).to_contain_text(
                    "Overview → New label → Record has every comparison of the label and "
                    "the score each needed."
                )
                listed.scroll_into_view_if_needed()
                page.screenshot(path=tmp_path / "models-evaluation-comparison.png")
                assert not errors, errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_new_label_says_what_happened_and_shows_the_way(tmp_path, monkeypatch):
    """A manager's walk on the specialist's route, without a hosted vision model."""
    pytest.importorskip("monailabel.monai")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=60) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            service = stack.app.state.services
            project = client.post(
                "/api/projects",
                {
                    "name": "Abdomen",
                    "labels": [
                        {"id": 0, "name": "Background"},
                        {"id": 1, "name": "Spleen"},
                        {"id": 2, "name": "Liver"},
                    ],
                },
            )["id"]
            prefix = "/api/projects/" + project
            agent = prefix + "/labels/1/agent"
            assets = []
            for number in range(10):
                response = http.post(
                    prefix + "/assets/upload",
                    params={"name": f"scan-{number:02}.nii.gz", "group_id": f"patient-{number:02}"},
                    content=gzip.compress(nib.Nifti1Image(slab(number), np.eye(4)).to_bytes()),
                )
                assert response.status_code == 201, response.text
                assets.append(response.json())
            names = {asset["id"]: asset["name"] for asset in assets}
            # The stand-ins: a specialist that lies one voxel off the label, and a trained
            # version that lies two voxels off until the test sets it right.
            off = {"vista3d": 1, "monai-unet": 2}

            def predict(project, model, image, prompt="", affine=None):
                label = next(i for i in model.label_ids if i)
                return slab_label(image[..., 0], off.get(model.provider, 0)) * label

            service.models.predict = predict
            specialist = ModelRecord(
                project_id=project,
                name="VISTA3D",
                provider="vista3d",
                read_only=True,
                label_ids=[0],
            )
            with service.store.transaction() as session:
                session.insert(specialist)
            # The specialist is the project's default, as after a first setup.
            client.request(
                "PUT",
                prefix + "/annotation-model",
                {"model_id": specialist.id, "base_version": client.get(prefix)["version"]},
            )
            client.request(
                "PUT",
                agent + "/settings",
                {
                    "base_version": 0,
                    # A manager confirms each step in this walk.
                    "continues": False,
                    "train_at": 4,
                    "min_held_out": 2,
                    "recipe_settings": {
                        "patch_size": 16,
                        "channels": [4, 8, 16, 32],
                        "epochs": 1,
                        "steps_per_epoch": 1,
                    },
                },
            )
            client.request(
                "PUT", prefix + "/labels/2/agent/settings", {"base_version": 0, "continues": False}
            )

            def jobs(kind):
                return [j for j in client.get(prefix + "/jobs") if j["kind"] == kind]

            def finished(kind, count=1):
                """Wait for the newest job of a kind and return it."""
                deadline = time.monotonic() + 60
                while len(found := jobs(kind)) < count:
                    assert time.monotonic() < deadline, kind
                    time.sleep(0.1)
                newest = max(found, key=lambda j: j["created_at"])
                client.wait(newest["id"], timeout=300)
                return client.get("/api/jobs/" + newest["id"])

            def submitted(asset_id, accept=True):
                """A person submits the case's generated mask, set right, and a reviewer decides."""
                masks = {p.asset_id: p.id for p in service.store.list(Proposal, project)}
                asset = client.get("/api/assets/" + asset_id)
                number = next(n for n, a in enumerate(assets) if a["id"] == asset_id)
                annotation = client.post(
                    f"/api/assets/{asset_id}/review",
                    {
                        "base_revision": asset["revision"],
                        "covered_labels": [0, 1],
                        "mask": slab_label(slab(number)).tolist(),
                        "proposal_id": masks[asset_id],
                    },
                )
                if accept:
                    decide(annotation)
                return annotation

            def decide(annotation):
                client.post(
                    f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"}
                )

            def save_elsewhere(**changes):
                """Another manager saves a setting of the label while the dialog is open."""
                version = client.get(agent)["settings"]["version"]
                client.request("PUT", agent + "/settings", {"base_version": version, **changes})

            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1536, "height": 864})
                page.set_default_timeout(9000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/?project=" + project)
                dialog = page.locator("#dialog")
                form = page.locator("#action-form")
                submit = form.locator('button[type="submit"]')
                plan = form.locator(".agent-plan")
                steps = form.locator(".label-steps")
                current = steps.locator('[aria-current="step"]')
                done = steps.locator("li.done")
                notes = form.locator(".label-note")
                refusal = form.locator(".form-error")
                title = page.locator("#page-title")

                def open_new_label():
                    page.locator('nav [data-page="overview"]').click()
                    page.get_by_role("button", name="Open New label").click()
                    expect(form.locator(".label-route")).to_be_visible()

                def fits():
                    """The dialog shows whole, without scrolling it."""
                    return page.evaluate(
                        "(() => { const d = document.querySelector('#dialog');"
                        " return d.scrollHeight <= d.clientHeight; })()"
                    )

                # A finished step is marked, in a word that is read with its name.
                open_new_label()
                expect(current).to_have_text("Start")
                expect(done).to_have_count(0)
                submit.click()
                expect(current).to_have_text("First annotations")
                expect(done).to_have_count(1)
                expect(done).to_contain_text("Start")
                expect(done.locator(".label-step-done")).to_have_text("✓ done")
                expect(done.locator('[aria-hidden="true"]')).to_have_text("✓")
                assert fits()
                page.screenshot(path=tmp_path / "walk-start-done.png")
                held = client.get(agent)["held_out_assets"]
                assert len(held) == 2
                form.locator('[name="limit"]').fill("6")
                expect(plan).to_contain_text("6 cases · 2 held out")
                submit.click()
                expect(form).not_to_be_visible()
                finished("batch_annotate")
                expect(page.locator(".generated-masks .mask-row")).to_have_count(6, timeout=30000)

                # No hosted vision model is set up: the check is left out, and the dialog
                # says so. People are next, and the dialog shows the way to their masks.
                open_new_label()
                expect(current).to_have_text("Review by people")
                expect(
                    notes.filter(
                        has_text="The check with a vision model is left out, because no hosted "
                        "vision model is set up. It is optional. A manager can add one under "
                        "Models → Add model → Use a hosted vision model."
                    )
                ).to_be_visible()
                expect(
                    notes.filter(
                        has_text=f"Held-out cases that wait for a person: {names[held[0]]} and "
                        f"{names[held[1]]} under Generated masks in My Work."
                    )
                ).to_be_visible()
                way = form.locator(".label-review")
                expect(way.get_by_role("button")).to_have_text(["Open My Work"])
                assert fits()
                page.screenshot(path=tmp_path / "walk-review.png")
                way.get_by_role("button", name="Open My Work").click()
                expect(dialog).not_to_be_visible()
                expect(title).to_have_text("My Work")
                expect(page.locator(".generated-masks .mask-row")).to_have_count(6)
                # A submitted held-out case waits in Reviews, and the dialog leads there too.
                waiting = submitted(held[0], accept=False)
                open_new_label()
                expect(
                    notes.filter(
                        has_text=f"{names[held[1]]} under Generated masks in My Work; "
                        f"{names[held[0]]} in Reviews."
                    )
                ).to_be_visible()
                expect(way.get_by_role("button")).to_have_text(["Open My Work", "Open Reviews"])
                way.get_by_role("button", name="Open Reviews").click()
                expect(dialog).not_to_be_visible()
                expect(title).to_have_text("Reviews")
                expect(
                    page.locator("#content tbody tr").filter(has_text=names[held[0]])
                ).to_have_count(1)
                decide(waiting)
                training = [a["id"] for a in assets if a["id"] not in held]
                generated = {p.asset_id for p in service.store.list(Proposal, project)}
                for asset_id in [held[1], *(a for a in training if a in generated)]:
                    submitted(asset_id)

                # Training is proposed. The start and the review are behind the label; the
                # first annotations are not, while four cases wait for one.
                open_new_label()
                expect(current).to_have_text("Train a local model")
                expect(done).to_have_count(2)
                expect(done.nth(1)).to_contain_text("Review by people")
                # A save says that it saved.
                settings = form.locator("details.label-settings")
                said = settings.locator("[data-settings-status]")
                settings.locator("summary").click()
                expect(said).to_have_text("")
                settings.locator('[name="retrain_growth_percent"]').fill("60")
                save = settings.get_by_role("button", name="Save settings")
                save.click()
                expect(said).to_have_text("Settings saved.")
                assert client.get(agent)["settings"]["retrain_growth_percent"] == 60
                save.scroll_into_view_if_needed()
                page.screenshot(path=tmp_path / "walk-settings-saved.png")
                # Another manager saves meanwhile. This save is not applied: the settings are
                # read again and shown as they are saved, and the dialog says so.
                save_elsewhere(retrain_growth_percent=70)
                settings.locator('[name="train_at"]').fill("5")
                expect(said).to_have_text("")
                save.click()
                expect(said).to_have_text(
                    "These settings changed after they were shown here. They were read again, "
                    "and your changes were not saved."
                )
                expect(settings.locator('[name="train_at"]')).to_have_value("4")
                expect(settings.locator('[name="retrain_growth_percent"]')).to_have_value("70")
                assert client.get(agent)["settings"]["train_at"] == 4
                save.scroll_into_view_if_needed()
                page.screenshot(path=tmp_path / "walk-settings-reloaded.png")
                settings.locator("summary").click()

                # The preview is behind the server once another manager saved a setting. The
                # refusal stays, the dialog shows the plan as it is now, and the same button
                # then confirms that plan.
                expect(plan).to_contain_text("Trains Spleen local model (U-Net) on 4 accepted")
                expect(submit).to_be_enabled()
                save_elsewhere(retrain_growth_percent=50)
                submit.click()
                expect(refusal).to_have_text("The plan changed. Review it and confirm again.")
                expect(submit).to_be_enabled()
                expect(plan).to_contain_text("Trains Spleen local model (U-Net) on 4 accepted")
                expect(refusal).to_have_text("The plan changed. Review it and confirm again.")
                assert not jobs("train")
                page.screenshot(path=tmp_path / "walk-plan-changed.png")
                submit.click()
                expect(form).not_to_be_visible()
                assert finished("train")["status"] == "succeeded"

                # The version is compared and does not meet what the run asks. Cases still
                # wait for a first annotation, and the dialog says the score beside that step.
                open_new_label()
                expect(current).to_have_text("Compare on held-out cases")
                submit.click()
                expect(form).not_to_be_visible()
                assert finished("evaluate")["status"] == "succeeded"
                open_new_label()
                expect(current).to_have_text("First annotations")
                # People set the specialist's masks right for the held-out cases. Those
                # masks began as its own, so its score on them is not one to beat.
                own = (
                    "Their accepted masks began as VISTA3D's own, so VISTA3D has no score of "
                    "its own on them."
                )
                expect(
                    notes.filter(
                        has_text="Spleen local model scored 0.714 on held-out cases, below "
                        f"0.850. {own} It trains again when more cases are accepted."
                    )
                ).to_be_visible()
                expect(steps.locator("li")).to_have_count(6)
                expect(steps.get_by_label("Make it the default")).to_have_count(0)
                expect(done).to_have_count(4)
                # A finished step that can be chosen again is named with the word.
                expect(steps.get_by_role("radio", name="Train a local model done")).to_have_count(1)
                page.screenshot(path=tmp_path / "walk-failed-compare.png")
                # With a floor that the version reaches it meets what the run asks. That is
                # said beside the same step, with why the specialist has no score, and
                # nothing is proposed that would choose a model.
                save_elsewhere(dice_floor=0.7)
                form.locator('[name="label"]').select_option("1")
                expect(current).to_have_text("First annotations")
                meets = "which meets what this run asks of a local model"
                expect(
                    notes.filter(
                        has_text="Spleen local model scored 0.714 on 2 held-out patient groups, "
                        f"{meets} (0.700, every case 0.700). {own} Choose Spleen local model "
                        "wherever a model is chosen."
                    )
                ).to_be_visible()
                expect(notes.filter(has_text="trains again")).to_have_count(0)
                save_elsewhere(dice_floor=0.85)

                # The version draws the label exactly now. Compared again it meets what the
                # run asks at the usual floor too. The run goes on with the model it
                # started with: the specialist annotates two of the cases that wait.
                off["monai-unet"] = 0
                form.locator('[name="label"]').select_option("1")
                steps.get_by_label("Compare on held-out cases").check()
                expect(submit).to_have_text("Compare on held-out cases")
                submit.click()
                expect(form).not_to_be_visible()
                assert finished("evaluate", 2)["status"] == "succeeded"
                open_new_label()
                expect(current).to_have_text("First annotations")
                expect(
                    notes.filter(
                        has_text="Spleen local model scored 1.000 on 2 held-out patient "
                        f"groups, {meets}"
                    )
                ).to_be_visible()
                expect(form.locator(".label-default")).to_have_count(0)
                form.locator('[name="limit"]').fill("2")
                expect(plan).to_contain_text("VISTA3D annotates")
                expect(plan).to_contain_text("2 cases")
                page.screenshot(path=tmp_path / "walk-meets.png")
                submit.click()
                expect(form).not_to_be_visible()
                assert finished("batch_annotate", 2)["status"] == "succeeded"

                # New label chose no model: no default is the version, and the project's
                # default is the one a person set. Models lists both models and marks neither.
                version = next(
                    m for m in client.get(prefix + "/models") if m["provider"] == "monai-unet"
                )
                assert version["id"] not in client.get(prefix)["defaults"].values()
                assert client.get(prefix)["annotation_model_id"] == specialist.id
                page.locator('nav [data-page="models"]').click()
                mine = page.locator(f'[data-model-id="{version["id"]}"]')
                expect(mine.locator("h3")).to_have_text("Spleen local model")
                expect(page.locator(f'[data-model-id="{specialist.id}"]')).to_have_count(1)
                expect(page.locator("#content .badge.Default")).to_have_count(0)
                expect(
                    page.locator("#content").get_by_role("button", name="Make default")
                ).to_have_count(0)
                mine.scroll_into_view_if_needed()
                page.screenshot(path=tmp_path / "walk-models.png")
                mine.get_by_role("button", name="Details of Spleen local model").click()
                window = page.locator("#dialog.model-window")
                expect(window.locator(".version-row")).not_to_have_count(0)
                expect(window).not_to_contain_text("is the default for")
                expect(window.get_by_role("button", name="Make default")).to_have_count(0)
                page.keyboard.press("Escape")
                expect(window).not_to_be_visible()
                page.locator('[data-action="model-tab"][data-id="evaluation"]').click()
                listed = page.locator(f'[data-evaluated-model="{version["id"]}"]')
                expect(listed.locator("h3")).to_have_text("Spleen local model")
                expect(listed).not_to_contain_text("is the default for")
                expect(
                    page.locator("#content").get_by_role("button", name="Promote eligible targets")
                ).to_have_count(0)

                # A second label. A case holds one mask, so the cases that Spleen used are
                # closed to it, and the dialog counts the ones that are open.
                open_new_label()
                expect(form.locator('[name="label"]')).to_have_value("1")
                form.locator('[name="label"]').select_option("2")
                expect(current).to_have_text("Start")
                submit.click()
                expect(current).to_have_text("First annotations")
                expect(form.locator(".label-step-sentence")).to_have_text(
                    '2 of the 10 cases without a mask of "Liver" can get a first annotation '
                    "now. VISTA3D can annotate them on this server."
                )
                expect(plan).to_contain_text("2 cases")
                expect(plan).to_contain_text(
                    "Left out: 6 submitted without this label, 2 with a generated mask of "
                    "another label. A case holds one mask, so one is generated only where "
                    "nothing is submitted or under way."
                )
                expect(form).not_to_contain_text("pool")
                assert fits()
                page.screenshot(path=tmp_path / "walk-second-label.png")
                for width in (1536, 390):
                    page.set_viewport_size({"width": width, "height": 864})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    assert page.evaluate(
                        "(() => { const d = document.querySelector('#dialog');"
                        " return d.scrollWidth <= d.clientWidth; })()"
                    )
                page.screenshot(path=tmp_path / "walk-second-label-390.png")
                page.set_viewport_size({"width": 1536, "height": 864})

                # Closed and opened again, also after the page was loaded again, the
                # dialog shows the label it showed last.
                page.locator("#close-dialog").click()
                expect(dialog).not_to_be_visible()
                open_new_label()
                expect(form.locator('[name="label"]')).to_have_value("2")
                expect(current).to_have_text("First annotations")
                page.reload()
                open_new_label()
                expect(form.locator('[name="label"]')).to_have_value("2")
                assert not errors, errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_new_label_adds_the_first_label_of_a_project(tmp_path, monkeypatch):
    """The way of a first project: made in the page, images imported without labels."""
    pytest.importorskip("monailabel.monai")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=60) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1536, "height": 864})
                page.set_default_timeout(9000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/")
                dialog = page.locator("#dialog")
                form = page.locator("#action-form")
                submit = form.locator('button[type="submit"]')
                plan = form.locator(".agent-plan")
                choice = form.locator('[name="label"]')
                name = form.locator('[name="new_label"]')
                card = page.locator(".new-label-entry")
                # A project made in the page with no structure named has Background alone.
                page.get_by_role("button", name="Create project").first.click()
                form.locator('[name="name"]').fill("First project")
                submit.click()
                expect(dialog).not_to_be_visible()
                [project] = client.get("/api/projects")
                assert [label["name"] for label in project["labels"]] == ["Background"]
                prefix = "/api/projects/" + project["id"]
                # Without a volume there is nothing for New label to work on.
                expect(card).to_have_count(0)
                for number in range(3):
                    response = http.post(
                        prefix + "/assets/upload",
                        params={"name": f"scan-{number:02}.nii.gz", "group_id": f"p-{number:02}"},
                        content=gzip.compress(nib.Nifti1Image(slab(number), np.eye(4)).to_bytes()),
                    )
                    assert response.status_code == 201, response.text
                assert client.get(prefix)["labels"] == project["labels"]
                page.reload()
                page.locator('nav [data-page="overview"]').click()
                # The card is there although the project has no label: here one is added.
                expect(card.locator("h3")).to_have_text("New label")
                card.get_by_role("button", name="Open New label").click()
                expect(page.locator("#dialog-title")).to_have_text("New label")
                expect(choice.locator("option")).to_have_text(["Add a label…"])
                expect(name).to_be_visible()
                expect(name).to_have_value("")
                expect(plan).to_have_text(
                    "Name the label this project should have. Adding it starts nothing: New "
                    "label then says where the label stands and proposes its first step."
                )
                expect(submit).to_have_text("Add label")
                expect(form.locator(".label-route")).to_have_count(0)
                expect(form.locator(".label-steps")).to_have_count(0)
                expect(form.locator(".label-record")).to_be_hidden()
                expect(form.locator(".label-settings")).to_be_hidden()
                page.screenshot(path=tmp_path / "new-label-add.png")
                # An empty name is held back by the field itself: nothing is sent.
                submit.click()
                expect(dialog).to_be_visible()
                assert client.get(prefix)["labels"] == project["labels"]
                name.fill("  spleen ")
                name.press("Enter")
                # The dialog opens again on the label, which stands at its start.
                expect(choice.locator("option")).to_have_text(["Spleen", "Add a label…"])
                expect(choice).to_have_value("1")
                expect(name).to_have_count(0)
                expect(form.locator(".label-route")).to_contain_text("Annotate by hand")
                expect(form.locator('.label-steps [aria-current="step"]')).to_have_text("Start")
                expect(submit).to_have_text("Start New label")
                expect(form.locator(".label-record")).to_be_visible()
                saved = client.get(prefix)
                assert [(label["id"], label["name"]) for label in saved["labels"]] == [
                    (0, "Background"),
                    (1, "Spleen"),
                ]
                # Adding it started nothing.
                assert not client.get(prefix + "/jobs") and not client.get(prefix + "/learners")
                page.screenshot(path=tmp_path / "new-label-added.png")
                # A name the project has is refused where it was typed, and adds nothing.
                choice.select_option("new")
                expect(submit).to_have_text("Add label")
                expect(form.locator(".label-steps")).to_have_count(0)
                name.fill("SPLEEN")
                submit.click()
                expect(form.locator(".form-error")).to_have_text(
                    '"Spleen" is already a label of this project.'
                )
                expect(dialog).to_be_visible()
                assert client.get(prefix)["labels"] == saved["labels"]
                # Back on the label, its start is confirmed like any other step.
                choice.select_option("1")
                expect(submit).to_have_text("Start New label")
                expect(plan.locator(".label-start")).to_contain_text("Automatic")
                batch = form.get_by_role("spinbutton", name="Cases per batch")
                expect(batch).to_have_value("5")
                batch.fill("")
                batch.press_sequentially("10")
                expect(plan.locator(".label-start")).to_contain_text("Up to 10 cases")
                form.locator("details.label-settings summary").click()
                expect(
                    form.get_by_role(
                        "checkbox", name="Automatically fix flagged mask errors", exact=True
                    )
                ).to_be_checked()
                form.locator('[name="train_at"]').fill("3")
                form.locator("details.label-settings summary").click()
                mode = form.locator('[name="continues"]')
                mode.uncheck()
                expect(plan).to_contain_text("Confirm each step")
                mode.check()
                expect(plan).to_contain_text("Automatic")
                expect(plan).to_contain_text("3 accepted groups")
                expect(batch).to_have_value("10")
                agent = prefix + "/labels/1/agent"
                assert client.get(agent)["settings"]["batch_size"] == 5
                assert client.get(agent)["settings"]["train_at"] == 10
                dialog.screenshot(path=tmp_path / "new-label-batch.png")
                recipe = form.get_by_role("combobox", name="Training model")
                modality = form.locator('[name="modality"]')
                expect(modality).to_be_hidden()
                recipe.select_option("nnunet-v2")
                expect(plan).to_contain_text("Choose CT or MRI")
                expect(submit).to_be_disabled()
                modality.select_option("CT")
                expect(plan.locator(".chip")).to_have_text("nnU-Net v2 · CT")
                expect(submit).to_be_enabled()
                dialog.screenshot(path=tmp_path / "nnunet-start.png")
                page.set_viewport_size({"width": 390, "height": 844})
                assert dialog.evaluate("d => d.scrollWidth <= d.clientWidth + 1")
                plan.locator(".label-start").screenshot(path=tmp_path / "batch-preview-mobile.png")
                page.set_viewport_size({"width": 1536, "height": 864})
                recipe.select_option("monai-unet")
                expect(modality).to_be_hidden()
                expect(plan.locator(".chip")).to_have_text("U-Net")
                submit.click()
                expect(form.locator('.label-steps [aria-current="step"]')).to_have_text(
                    "First annotations"
                )
                assert len(client.get(prefix + "/learners")) == 1
                assert client.get(agent)["settings"]["batch_size"] == 10
                assert client.get(agent)["settings"]["train_at"] == 3
                # From here it goes on by itself, under the manager who confirmed Start.
                # This project has no model that could make a first annotation, so it
                # waits for a manager and says what is missing instead of offering a step.
                expect(form.locator('[name="continues"]')).to_be_checked()
                expect(form.locator("#label-going-state")).to_contain_text(
                    f"under {stack.username}’s confirmation"
                )
                expect(plan.locator("strong")).to_have_text("Waiting for a manager")
                expect(plan).to_contain_text(
                    "No hosted vision model is set up. Add one under Models or annotate the "
                    "first cases by hand."
                )
                expect(submit).to_have_text("Close")
                assert not errors, errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_new_label_goes_on_by_itself_and_my_work_follows_it(tmp_path, monkeypatch):
    """A manager starts a label once. New label takes the other steps, people review, and
    My Work, the overview and the dialog say how far it is. The server's own look is not
    running here, so that each of its looks is one the walk asks for."""
    pytest.importorskip("monailabel.monai")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=60) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            service = stack.app.state.services
            project = client.post(
                "/api/projects",
                {
                    "name": "Abdomen",
                    "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}],
                },
            )["id"]
            prefix = "/api/projects/" + project
            agent = prefix + "/labels/1/agent"
            assets = []
            for number in range(10):
                response = http.post(
                    prefix + "/assets/upload",
                    params={"name": f"scan-{number:02}.nii.gz", "group_id": f"patient-{number:02}"},
                    content=gzip.compress(nib.Nifti1Image(slab(number), np.eye(4)).to_bytes()),
                )
                assert response.status_code == 201, response.text
                assets.append(response.json())
            # The stand-ins: a specialist that lies one voxel off the label and a trained
            # version that lies two off, so that the version scores below the floor. `held`
            # keeps a batch running for as long as the walk looks at it.
            off = {"vista3d": 1, "monai-unet": 2}
            held, release = threading.Event(), threading.Event()

            def predict(project, model, image, prompt="", affine=None):
                if held.is_set():
                    release.wait(60)
                label = next(i for i in model.label_ids if i)
                return slab_label(image[..., 0], off.get(model.provider, 0)) * label

            service.models.predict = predict
            specialist = ModelRecord(
                project_id=project,
                name="VISTA3D",
                provider="vista3d",
                read_only=True,
                label_ids=[0],
            )
            with service.store.transaction() as session:
                session.insert(specialist)
            client.request(
                "PUT",
                prefix + "/annotation-model",
                {"model_id": specialist.id, "base_version": client.get(prefix)["version"]},
            )
            # Thresholds that ten small cases reach. "Go on by itself" keeps its default.
            client.request(
                "PUT",
                agent + "/settings",
                {
                    "base_version": 0,
                    "train_at": 4,
                    "min_held_out": 2,
                    "recipe_settings": {
                        "patch_size": 16,
                        "channels": [4, 8, 16, 32],
                        "epochs": 1,
                        "steps_per_epoch": 1,
                    },
                },
            )
            # Someone who reviews in the project and manages nothing.
            person = {"username": "rita", "password": stack.password}
            reviewer = client.post("/api/auth/users", person)
            http.put(
                prefix + "/members", json={"user_id": reviewer["id"], "roles": ["reviewer"]}
            ).raise_for_status()

            def look(wait=True):
                """One look by New label, and the end of the job that its step started."""
                run = service.continuation.advance(project, 1)
                if run is not None and run.job_id and wait:
                    client.wait(run.job_id, timeout=300)
                return run

            def review():
                """People submit every generated mask, set right, and a reviewer accepts."""
                number_of = {asset["id"]: n for n, asset in enumerate(assets)}
                waiting = [
                    p for p in service.store.list(Proposal, project) if p.status == "pending"
                ]
                for proposal in waiting:
                    asset = client.get("/api/assets/" + proposal.asset_id)
                    annotation = client.post(
                        f"/api/assets/{proposal.asset_id}/review",
                        {
                            "base_revision": asset["revision"],
                            "covered_labels": [0, 1],
                            "mask": slab_label(slab(number_of[proposal.asset_id])).tolist(),
                            "proposal_id": proposal.id,
                        },
                    )
                    client.post(
                        f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"}
                    )
                return len(waiting)

            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1536, "height": 864})
                page.set_default_timeout(9000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/?project=" + project)
                dialog = page.locator("#dialog")
                form = page.locator("#action-form")
                submit = form.locator('button[type="submit"]')
                plan = form.locator(".agent-plan")
                current = form.locator('.label-steps [aria-current="step"]')
                switch = form.locator('[name="continues"]')
                said = form.locator("#label-going-state")
                entry = page.locator(".agent-list .new-label-entry")
                lines = entry.locator(".label-going-list li")
                # The label on the Agents page, and the line over its masks in My Work.
                section = page.locator('.run[data-agent="label-1"]')
                row = section
                state = page.locator("#page-title .pill")
                source = page.locator(".generated-masks .agent-source")
                # The run as a row: on the Agents page, and in short on the overview.
                going_row = page.locator('.agent-list .run-row[data-run="label-1"]')

                def check_rows(grid, expected):
                    # Cards in a row share both edges even when only one has a chart.
                    boxes = section.locator(f"{grid} > .run-card").evaluate_all(
                        "cards => cards.map(c => [c.offsetTop, c.offsetHeight])"
                    )
                    rows = {}
                    for top, height in boxes:
                        rows.setdefault(top, []).append(height)
                    assert [len(rows[top]) for top in sorted(rows)] == expected
                    assert all(len(set(heights)) == 1 for heights in rows.values()), rows

                def my_work():
                    page.locator('nav [data-page="work"]').click()
                    expect(page.locator("#page-title")).to_have_text("My Work")

                def agents():
                    page.locator('nav [data-page="agents"]').click()
                    expect(page.locator("#page-title")).to_have_text("Agents")
                    page.locator('.run-row[data-run="label-1"] .run-title button').click()
                    expect(section).to_be_visible()

                def overview():
                    page.locator('nav [data-page="overview"]').click()
                    expect(entry).to_be_visible()

                # Nothing is started: the overview lists New label among the project's
                # agents with no label under it, the Agents page lists it over the four
                # stages with no run, and My Work says nothing of it.
                expect(entry.locator("h3")).to_have_text("New label")
                expect(lines).to_have_count(0)
                page.locator('nav [data-page="agents"]').click()
                listed = page.locator(".agents-page")
                expect(listed.locator(".stage-col h3")).to_contain_text(
                    ["Data", "Annotation", "Quality", "Learning"]
                )
                expect(listed.locator(".autopilot h3")).to_contain_text("New label")
                expect(listed.locator(".run-row")).to_have_count(0)
                expect(listed).to_contain_text("Nothing is at work.")
                my_work()
                expect(page.locator(".agent-source")).to_have_count(0)
                expect(page.locator(".work-agents")).to_contain_text("Agents")
                overview()
                entry.get_by_role("button", name="Open New label").click()
                # Before Start the dialog says what Start leads to, and who it will go on
                # under: the manager who confirms it.
                expect(current).to_have_text("Start")
                expect(switch).to_be_checked()
                expect(said).to_have_text("On. After Start, New label goes on by itself.")
                expect(plan.locator(".label-start dd")).to_have_text(
                    [
                        "Automatic",
                        "Up to 5 cases",
                        "2 of 10 patient groups",
                        "4 accepted groups",
                        "Human review",
                        "Approval required",
                    ]
                )
                dialog.screenshot(path=tmp_path / "start-preview.png")
                submit.click()
                # Started. No step is offered for confirmation: it says what it will do.
                expect(current).to_have_text("First annotations")
                expect(switch).to_be_checked()
                expect(said).to_contain_text(f"under {stack.username}’s confirmation")
                expect(plan.locator("strong")).to_have_text("Working")
                expect(plan).to_contain_text(
                    "New label takes this step itself in a moment: First annotations."
                )
                expect(form.locator('[name="step"]:checked')).to_have_count(0)
                expect(submit).to_have_text("Close")
                page.screenshot(path=tmp_path / "going-started.png")

                # It makes the first annotations. The dialog is open meanwhile and follows
                # the label by itself: the work under way, then the people it waits for.
                held.set()
                first = look(wait=False)
                assert first.action == "first" and first.job_id
                expect(plan.locator("progress")).to_be_visible()
                expect(form.locator(".label-step-working")).to_have_text("under way")
                expect(current).to_have_text("First annotationsunder way")
                page.screenshot(path=tmp_path / "going-working.png")
                release.set()
                client.wait(first.job_id, timeout=300)
                held.clear()
                release.clear()
                expect(plan.locator("strong")).to_have_text("Waiting for review")
                expect(current).to_have_text("Review by people")
                expect(plan).to_contain_text(
                    '5 generated masks and 0 submitted cases of "Spleen" wait for a person'
                )
                expect(plan).to_contain_text(
                    "New label goes on by itself when they are reviewed. 0 of 4 patient groups "
                    "are accepted. Training starts at 4"
                )
                # While people are next it takes nothing, however often it looks.
                assert look() is None
                page.screenshot(path=tmp_path / "going-review.png")

                # My Work is this person's queue. Over the masks one line names the label
                # they come from and what New label does once they are reviewed.
                form.get_by_role("button", name="Open My Work").click()
                expect(dialog).not_to_be_visible()
                expect(page.locator(".generated-masks .mask-row")).to_have_count(5)
                expect(source).to_have_text(
                    "From New label · Spleen. It goes on by itself when these are reviewed."
                )
                expect(
                    page.locator(".label-progress, .agent-history, .case-ranking")
                ).to_have_count(0)
                page.screenshot(path=tmp_path / "going-my-work.png", full_page=True)
                for width in (390, 1536):
                    page.set_viewport_size({"width": width, "height": 864})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                # The line leads to the label on the Agents page, which shows it in full:
                # the switch, the steps, where it stands and what waits for this person.
                source.get_by_role("button", name="New label · Spleen").click()
                expect(page.locator("#page-title")).to_contain_text("New label · Spleen")
                expect(page).to_have_url(re.compile(r"/agents\?.*agent=label-1"))
                expect(state).to_have_text("Waiting for review")
                expect(section.locator(".run-facts")).to_contain_text(f"under {stack.username}")
                expect(section.locator('[name="continues"]')).to_be_checked()
                expect(section.locator('.pipe-step[aria-current="step"]')).to_contain_text(
                    "Review by people"
                )
                expect(section.locator(".handoff.wait strong")).to_have_text(
                    "5 generated masks wait for a person"
                )
                expect(section.locator(".run-happened")).to_contain_text("Made 5 masks")
                expect(section.get_by_role("button", name="Inspect 5 masks")).to_be_visible()
                # No case is submitted yet, so there is nothing to review.
                expect(section.locator('.handoff [data-page="review"]')).to_have_count(0)
                # The parts of the page are kept in its address.
                section.locator('.run-tabs [data-id="cases"]').click()
                expect(page).to_have_url(re.compile(r"agent=label-1&tab=cases"))
                expect(section.locator(".case-table tbody tr")).to_have_count(10)
                expect(
                    section.locator(".case-table tbody tr").filter(has_text="Waits for a person")
                ).to_have_count(5)
                section.locator('.run-tabs [data-id="activity"]').click()
                expect(section.locator('.run-tab[data-tab="activity"]')).to_contain_text(
                    "Made 5 masks"
                )
                section.locator('.run-tabs [data-id="settings"]').click()
                expect(section.locator('.run-tab[data-tab="settings"]')).to_contain_text(
                    "4 accepted patient groups"
                )
                check_rows(".run-settings", [2, 2])
                section.locator('.run-tabs [data-id="overview"]').click()
                expect(section.locator("#run-cases-title")).to_be_visible()
                page.screenshot(path=tmp_path / "going-agents.png", full_page=True)
                for width, rows in [(390, [1] * 5), (1024, [2, 1, 2]), (1920, [3, 2])]:
                    page.set_viewport_size({"width": width, "height": 864})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    check_rows(".run-cards", rows)
                # The address names the label, so a link to it opens the page on it.
                page.goto(stack.url + "/agents?agent=label-1&project=" + project)
                expect(page.locator("#page-title")).to_contain_text("New label · Spleen")
                expect(section.locator('[name="continues"]')).to_be_checked()
                section.get_by_role("button", name="Change batch size").click()
                size = form.get_by_role("spinbutton", name="Cases per batch")
                expect(size).to_have_value("5")
                size.fill("2")
                expect(form.locator("[data-batch-estimate]")).to_have_text(
                    "About 3 rounds for the remaining 5 cases."
                )
                size.fill("10")
                dialog.screenshot(path=tmp_path / "batch-size.png")
                submit.click()
                expect(dialog).not_to_be_visible()
                expect(section.locator(".run-rules")).to_contain_text("Up to 10")
                assert client.get(agent)["settings"]["min_held_out"] == 2
                section.get_by_role("button", name="Stop run").click()
                expect(dialog).to_contain_text("Spleen")
                submit.click()
                expect(state).to_have_text("Stopped")
                page.set_viewport_size({"width": 390, "height": 844})
                expect(section.get_by_role("button", name="Resume run")).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.screenshot(path=tmp_path / "stopped-mobile.png")
                page.set_viewport_size({"width": 1920, "height": 864})
                assert look() is None
                page.locator('nav [data-page="agents"]').click()
                expect(listed.locator('.run-row[data-run="label-1"]')).to_have_count(0)
                stopped = listed.locator('.finished-runs [data-run="label-1"]')
                expect(stopped).to_contain_text("Stopped")
                stopped.get_by_role("button", name="Open").click()
                section.get_by_role("button", name="Resume run").click()
                submit.click()
                expect(state).to_have_text("Waiting for review")
                expect(section.locator(".handoff")).to_contain_text("5 generated masks")
                # The overview shows the run as a row, in short, and says it once.
                overview()
                expect(going_row).to_contain_text("New label · Spleen")
                expect(going_row.locator(".pill")).to_have_text("Waiting for review")
                expect(going_row).to_contain_text("5 generated masks in My Work")
                expect(lines).to_have_count(0)
                expect(page.locator(".new-label-card")).to_have_count(0)
                page.screenshot(path=tmp_path / "going-overview.png", full_page=True)

                # People review. The page hears of it by itself, and New label goes on:
                # it trains, compares, and says where the version stands.
                agents()
                assert review() == 5
                expect(state).to_contain_text("Working", timeout=15000)
                expect(row).to_contain_text("5 patient groups are accepted")
                assert look().action == "train"
                assert look().action == "compare"
                # Below the Dice the run asks for, the line says so and why. The held-out
                # masks began as the specialist's own, so it has no score there.
                expect(row.locator(".run-model .card-note")).to_contain_text(
                    "Spleen local model scored 0.714 on held-out cases, below 0.850. Their "
                    "accepted masks began as VISTA3D's own, so VISTA3D has no score of its own "
                    "on them. It trains again when more cases are accepted.",
                    timeout=15000,
                )
                expect(row.locator('.run-tabs [data-id="model"] b')).to_have_text("1")
                check_rows(".run-cards", [3, 2])
                version = next(
                    m for m in client.get(prefix + "/models") if m["provider"] == "monai-unet"
                )
                assert version["id"] not in client.get(prefix)["defaults"].values()
                page.screenshot(path=tmp_path / "going-compared.png", full_page=True)
                section.locator('.run-made [data-id="accepted"]').click()
                expect(section.locator('.case-chips [aria-pressed="true"]')).to_have_text(
                    "Accepted5"
                )
                expect(section.locator(".case-table tbody tr")).to_have_count(5)
                section.locator('.run-tabs [data-id="overview"]').click()
                section.get_by_role("button", name="All cases", exact=True).click()
                expect(section.locator(".case-table tbody tr")).to_have_count(10)

                # The version is a model of the project like any other: Generate masks
                # offers it by name.
                overview()
                page.locator('.agent-list [data-action="agent-prepare"]').click()
                options = form.locator('[name="first"] option')
                expect(options.filter(has_text="Spleen local model")).to_have_count(1)
                page.locator("#close-dialog").click()
                expect(dialog).not_to_be_visible()

                # It goes on with the cases that have no mask yet. While that work runs,
                # the Agents page and the overview show how far it is, and the page shows
                # the log of the work under way.
                agents()
                held.set()
                second = look(wait=False)
                assert second.action == "first" and second.job_id
                expect(state).to_contain_text("Working", timeout=15000)
                expect(section.locator(".handoff.work")).to_contain_text("Batch segmentation")
                expect(section.locator("#run-log-title")).to_have_text(
                    "Batch segmentation under way"
                )
                expect(section.locator(".run-log progress")).to_be_visible()
                overview()
                expect(going_row.locator(".pill")).to_have_text("Working")
                expect(going_row.locator(".run-bar")).to_contain_text("Batch segmentation")
                release.set()
                client.wait(second.job_id, timeout=300)
                held.clear()
                expect(going_row.locator(".pill")).to_have_text("Waiting for review", timeout=15000)

                # The record lists what it took by itself, and the switch turns that off:
                # then a manager confirms each step, and both pages say so.
                entry.get_by_role("button", name="Open New label").click()
                form.locator(".label-record summary").click()
                taken = form.locator(".label-record tbody").last.locator("tr")
                expect(form.locator(".label-record")).to_contain_text("Steps taken by itself")
                expect(taken).to_have_count(4)
                expect(taken.first).to_contain_text("First annotations")
                expect(taken.first).to_contain_text(stack.username)
                switch.uncheck()
                expect(switch).not_to_be_checked()
                expect(said).to_have_text("Off. A manager confirms each step.")
                assert client.get(agent)["agent"]["on"] is False
                page.locator("#close-dialog").click()
                expect(going_row.locator(".run-meta")).to_contain_text(
                    "confirmed by hand", timeout=15000
                )
                assert look() is None
                # Turned on again, it goes on under whoever turned it on, from then.
                entry.get_by_role("button", name="Open New label").click()
                switch.check()
                expect(said).to_contain_text(f"under {stack.username}’s confirmation")
                assert client.get(agent)["agent"]["on"] is True
                page.locator("#close-dialog").click()
                expect(going_row.locator(".run-meta")).to_contain_text(
                    "goes on by itself", timeout=15000
                )

                # A reviewer follows it too, is led to Reviews once a case is submitted,
                # and is offered nothing that is a manager's.
                waiting = [
                    p for p in service.store.list(Proposal, project) if p.status == "pending"
                ]
                asset = client.get("/api/assets/" + waiting[0].asset_id)
                client.post(
                    f"/api/assets/{asset['id']}/review",
                    {
                        "base_revision": asset["revision"],
                        "covered_labels": [0, 1],
                        "mask": slab_label(
                            slab(next(n for n, a in enumerate(assets) if a["id"] == asset["id"]))
                        ).tolist(),
                        "proposal_id": waiting[0].id,
                    },
                )
                other = browser.new_context(viewport={"width": 1536, "height": 864})
                guest = other.new_page()
                guest.set_default_timeout(9000)
                guest.on("pageerror", lambda error: errors.append(str(error)))
                assert guest.request.post(stack.url + "/api/auth/login", data=person).ok
                guest.goto(stack.url + "/?project=" + project)
                theirs = guest.locator('.agent-list .run-row[data-run="label-1"]')
                expect(theirs.locator(".pill")).to_have_text("Waiting for review")
                expect(
                    guest.locator(".agent-list").get_by_role("button", name="Open New label")
                ).to_have_count(0)
                # A member reads the label on the Agents page, without a manager's controls.
                theirs.locator(".run-title button").click()
                expect(guest.locator("#page-title")).to_contain_text("New label · Spleen")
                mine = guest.locator('.run[data-agent="label-1"]')
                expect(mine).to_contain_text("1 submitted case")
                expect(mine.get_by_role("button", name="Delete run")).to_have_count(0)
                expect(mine.get_by_role("button", name="Stop run")).to_have_count(0)
                expect(mine.get_by_role("button", name=re.compile("Inspect"))).to_have_count(0)
                expect(
                    mine.locator('[name="continues"], .run-tabs, [data-action="agent-label"]')
                ).to_have_count(0)
                mine.locator(".handoff").get_by_role("button", name="Review 1 case").click()
                expect(guest.locator("#page-title")).to_have_text("Reviews")
                other.close()
                agents()
                delete = section.get_by_role("button", name="Delete run")
                delete.click()
                expect(dialog).to_contain_text("Spleen")
                dialog.screenshot(path=tmp_path / "delete-run.png")
                page.locator("#close-dialog").click()
                expect(delete).to_be_visible()
                delete.click()
                submit.click()
                expect(page.locator("#page-title")).to_have_text("Agents")
                expect(listed.locator('[data-run="label-1"]')).to_have_count(0)
                assert "agent=label-1" not in page.url
                assert client.get(agent)["agent"] is None
                assert any(m["id"] == version["id"] for m in client.get(prefix + "/models"))
                my_work()
                expect(page.locator(".generated-masks .mask-row")).to_have_count(4)
                assert not errors, errors
            finally:
                release.set()
                browser.close()
    finally:
        stack.stop_workspace()


def test_generate_masks_names_its_labels_in_a_project_that_has_none(tmp_path, monkeypatch):
    """Images imported without labels, a pretrained model, and the labels named with the run."""
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=60) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            service = stack.app.state.services
            project = client.post("/api/projects", {"name": "Imported volumes"})
            prefix = "/api/projects/" + project["id"]
            for number in range(3):
                response = http.post(
                    prefix + "/assets/upload",
                    params={"name": f"scan-{number:02}.nii.gz", "group_id": f"p-{number:02}"},
                    content=gzip.compress(nib.Nifti1Image(slab(number), np.eye(4)).to_bytes()),
                )
                assert response.status_code == 201, response.text
            vista = ModelRecord(
                project_id=project["id"],
                name="VISTA3D",
                provider="vista3d",
                read_only=True,
                label_ids=[0],
            )
            with service.store.transaction() as session:
                session.insert(vista)
            asked = []

            # Stands in for the pretrained model: the bright box, as the last label asked for.
            def predict(project, model, image, prompt, affine):
                asked.append(model.label_ids)
                values = np.asarray(image)[..., 0] if np.ndim(image) == 4 else np.asarray(image)
                return slab_label(values) * model.label_ids[-1]

            monkeypatch.setattr(service.models, "predict", predict)
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1536, "height": 864})
                page.set_default_timeout(9000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/agents?agent=prepare&project=" + project["id"])
                form = page.locator("#action-form")
                submit = form.locator('button[type="submit"]')
                plan = form.locator(".agent-plan")
                field = form.locator('[name="labels"]')
                choices = form.locator(".label-choices")

                def chip(name):
                    return choices.get_by_role("button", name=name, exact=True)

                # The agent can start: it needs a model and cases, and no label.
                kind = page.locator(".kind-start")
                expect(kind).not_to_contain_text("Cannot start here")
                expect(page.locator("#content .need li.waits")).to_have_count(0)
                expect(page.locator("#content")).to_contain_text(
                    "Generates a mask of the labels you name for each chosen case"
                )
                kind.get_by_role("button", name="Generate masks").click()
                expect(form.locator('[name="first"]')).to_have_value(vista.id)
                # Nothing is named yet, so the list of what the model segments is open.
                expect(form.locator("[data-structures] label")).to_contain_text("Labels")
                expect(field).to_have_value("")
                assert choices.get_attribute("open") is not None
                expect(choices.locator("summary")).to_have_text("What VISTA3D segments · 118")
                expect(plan).to_have_text(
                    "Name the labels for VISTA3D to segment. This project has no label of its "
                    "own that it segments."
                )
                expect(submit).to_be_disabled()
                page.screenshot(path=tmp_path / "labels-empty.png")
                # A name of the list goes into the field, and the plan says it is new.
                chip("Spleen").click()
                expect(field).to_have_value("Spleen")
                expect(chip("Spleen")).to_have_attribute("aria-pressed", "true")
                expect(plan).to_contain_text("3 cases · 3 predictions")
                expect(plan).to_contain_text("New in this project: Spleen.")
                expect(submit).to_be_enabled()
                # The list is long, so it scrolls, and what is typed narrows it at once to
                # the names that contain it, beside the ones already chosen.
                chips = choices.locator(".label-chips")
                assert chips.evaluate("node => node.scrollHeight > node.clientHeight")
                field.fill("Spleen, kid")
                expect(choices.locator(".label-chip:visible")).to_have_text(
                    [
                        "Spleen",
                        "Right kidney",
                        "Left kidney",
                        "Left kidney cyst",
                        "Right kidney cyst",
                    ]
                )
                # Half a name is not asked for: the plan waits for the whole of it.
                expect(plan).to_have_text(
                    "Finish the name you are typing, or choose it from the list."
                )
                expect(submit).to_be_disabled()
                page.screenshot(path=tmp_path / "labels-narrowed.png")
                chip("Right kidney").click()
                expect(field).to_have_value("Spleen, Right kidney")
                expect(choices.locator(".label-chip:visible")).to_have_count(118)
                expect(plan).to_contain_text("New in this project: Spleen, Right kidney.")
                page.screenshot(path=tmp_path / "labels-named.png")
                for width in (1536, 768, 390, 320):
                    page.set_viewport_size({"width": width, "height": 820})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    if width == 390:
                        page.screenshot(path=tmp_path / "labels-named-390.png")
                page.set_viewport_size({"width": 1536, "height": 864})
                # Choosing a name again takes it out. A name can be typed as well, and one
                # that the model does not segment is refused by name before anything runs.
                chip("Right kidney").click()
                expect(field).to_have_value("Spleen")
                field.fill("spleen, unicorn horn")
                expect(plan).to_have_text("VISTA3D cannot segment: Unicorn horn.")
                expect(submit).to_be_disabled()
                expect(chip("Spleen")).to_have_attribute("aria-pressed", "true")
                field.fill("spleen")
                expect(plan).to_contain_text("New in this project: Spleen.")
                # Looking at the plan added nothing.
                assert client.get(prefix)["labels"] == project["labels"]
                form.locator('[name="limit"]').fill("2")
                expect(plan).to_contain_text("2 cases · 2 predictions")
                submit.click()
                expect(form).not_to_be_visible()
                masks = page.locator(".generated-masks .mask-row")
                expect(masks).to_have_count(2, timeout=30000)
                expect(masks.first).to_contain_text("VISTA3D · Spleen")
                saved = client.get(prefix)
                assert [(label["id"], label["name"]) for label in saved["labels"]] == [
                    (0, "Background"),
                    (1, "Spleen"),
                ]
                assert saved["defaults"] == {"1": vista.id}
                assert asked == [[0, 1], [0, 1]]
                page.screenshot(path=tmp_path / "labels-made.png")
                # The next run opens on the project's label, with the rest still on offer.
                page.goto(stack.url + "/agents?agent=prepare&project=" + project["id"])
                page.locator(".kind-start").get_by_role("button", name="Generate masks").click()
                expect(field).to_have_value("")
                assert choices.get_attribute("open") is None
                expect(choices.locator("summary")).to_have_text("What VISTA3D segments · 118")
                expect(form.locator("[data-structures] label")).to_contain_text(
                    "Leave it empty for every label of this project that VISTA3D segments."
                )
                expect(plan).to_contain_text("1 case · 1 prediction")
                expect(plan).to_contain_text("Spleen")
                expect(plan).not_to_contain_text("New in this project")
                assert not errors, errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
