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

"""The OHIF assistant panel in a real browser, on a disposable workspace with fixture models."""

import gzip
import io
import json
import os
import re
import secrets
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import nibabel as nib
import numpy as np
import pytest
from conftest import ROOT, VideoStack
from test_video_cvat import login_workspace

from monailabel.client.client import Client
from monailabel.core.inspection import Correction
from monailabel.core.models import Proposal

pytestmark = pytest.mark.browser_e2e
# Opt-in: run the scribble and lasso check with the real nnInteractive weights on a GPU.
REAL_NNINTERACTIVE = os.environ.get("MONAILABEL_TEST_NNINTERACTIVE_GPU") == "1"
# How a page reports a promise that was rejected and not handled.
REJECTED = "Unhandled rejection: "
# How a browser names the policy when it blocks a script or a style of a page.
BLOCKED = "Content Security Policy"


@pytest.fixture
def ohif(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright

    artifacts = ROOT / "test-results" / ("ohif-features-" + secrets.token_hex(6))
    artifacts.mkdir(parents=True, mode=0o700)
    print(f"OHIF feature artifacts: {artifacts}", flush=True)
    # Without a configured build, provisioning stays in this test's own directory.
    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))
    # These tests use fixture models: a real one must never reach the shared weights.
    if not REAL_NNINTERACTIVE:
        monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    stack = VideoStack(tmp_path, artifacts)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            client.post("/api/auth/setup", {"username": stack.username, "password": stack.password})
            # Scrollbars are drawn and take room, as in a window: headless hides them.
            browser = playwright.chromium.launch(ignore_default_args=["--hide-scrollbars"])
            context = browser.new_context(viewport={"width": 1600, "height": 1050})
            errors = []
            context.on("page", lambda p: p.on("pageerror", lambda e: errors.append(str(e))))
            # OHIF shows a rejected promise as "Something went wrong" and keeps it from the
            # page's errors, so the page reports each one here.
            context.add_init_script(
                "addEventListener('unhandledrejection', (event) => console.error("
                f"'{REJECTED}' + (event.reason?.stack || event.reason)));"
            )
            context.on("console", lambda m: m.text.startswith(REJECTED) and errors.append(m.text))
            # What the page's content policy blocked is reported on the console only.
            context.on("console", lambda m: BLOCKED in m.text and errors.append(m.text))
            try:
                yield SimpleNamespace(
                    stack=stack,
                    client=client,
                    context=context,
                    artifacts=artifacts,
                    services=stack.app.state.services,
                    errors=errors,
                )
                assert not errors
            finally:
                for index, window in enumerate(context.pages):
                    if not window.is_closed():
                        window.screenshot(path=str(artifacts / f"page-{index}.png"))
                context.close()
                browser.close()
    finally:
        stack.stop_workspace()


def add_volume(ohif, project, name, level=100, values=None):
    """A small CT of the project; `level` keeps the files of one project distinct."""
    if values is None:
        values = np.zeros((32, 36, 20), np.int16)
        values[8:24, 9:27, :] = level
    response = ohif.client.http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": name},
        content=gzip.compress(nib.Nifti1Image(values, np.diag([-1.5, 2, 2.5, 1])).to_bytes()),
    )
    response.raise_for_status()
    return response.json()


def volume_project(ohif, monkeypatch, gate=None):
    """One CT with two structures; model runs return a fixed block and can be held."""
    ohif.services.presets.enabled = True
    project = ohif.client.post(
        "/api/projects",
        {
            "name": "Viewer CT",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 1, "name": "Spleen"},
                {"id": 2, "name": "Liver"},
            ],
        },
    )
    asset = add_volume(ohif, project, "Viewer CT.nii.gz")
    runs = []

    def automatic(project, model, image, prompt, affine):
        runs.append(model.name)
        if gate is not None:
            assert gate.wait(60), "The test did not release the model run"
        mask = np.zeros(image.shape[:-1], np.uint8)
        mask[8:17, 9:20, :] = model.label_ids[-1]
        return mask

    monkeypatch.setattr(ohif.services.models, "predict", automatic)
    return project, asset, runs


def open_viewer(ohif, project):
    from playwright.sync_api import expect

    page = ohif.context.new_page()
    login_workspace(page, ohif.stack)
    page.goto(f"{ohif.stack.url}/datasets?project={project['id']}")
    with page.expect_popup() as opened:
        page.get_by_role("button", name="OHIF", exact=True).click()
    viewer = opened.value
    viewer.wait_for_url("**/ohif/**", timeout=1800000)
    expect(viewer.get_by_role("button", name="Send prompt", exact=True)).to_be_enabled(
        timeout=120000
    )
    dismiss = viewer.get_by_role("button", name="Confirm and hide")
    if dismiss.is_visible():
        dismiss.click()
    return viewer


def shown(viewer, asset):
    """Wait until the viewer tab shows `asset`, loaded and ready for work."""
    from playwright.sync_api import expect

    viewer.wait_for_url(lambda url: f"assetId={asset['id']}&" in url, timeout=120000)
    expect(viewer.get_by_role("button", name="Send prompt", exact=True)).to_be_enabled(
        timeout=120000
    )
    expect(viewer.get_by_role("log")).to_contain_text(asset["name"])
    dismiss = viewer.get_by_role("button", name="Confirm and hide")
    if dismiss.is_visible():
        dismiss.click()


def open_sample(ohif, asset, mode, extra=""):
    """Open one sample in OHIF as the web page does: its viewer job, then the address."""
    job = ohif.client.post(f"/api/assets/{asset['id']}/viewer?name=ohif&mode={mode}")
    address = ohif.client.wait(job["id"])["url"]
    viewer = ohif.context.new_page()
    login_workspace(viewer, ohif.stack)
    viewer.goto(ohif.stack.url + address + extra)
    shown(viewer, asset)
    return viewer


def open_tab(ohif, asset, mode, prepare=None):
    """Another tab of the signed-in browser on a sample; `prepare` sees the tab before it loads."""
    job = ohif.client.post(f"/api/assets/{asset['id']}/viewer?name=ohif&mode={mode}")
    viewer = ohif.context.new_page()
    if prepare:
        prepare(viewer)
    viewer.goto(ohif.stack.url + ohif.client.wait(job["id"])["url"])
    shown(viewer, asset)
    return viewer


def waiting_next(ohif, project, mode, current):
    """The sample the server offers this account after `current`, or nothing."""
    answer = ohif.client.get(
        f"/api/projects/{project['id']}/next-sample?viewer=ohif&mode={mode}&current={current['id']}"
    )
    return answer["next"] and answer["next"]["asset_id"]


def submit_mask(ohif, asset, revision=0):
    """Submit a small spleen for review through the API, as another tab would."""
    mask = np.zeros(asset["spatial_shape"], np.uint8)
    mask[8:17, 9:20, :] = 1
    response = ohif.client.http.post(
        f"/api/assets/{asset['id']}/review-mask",
        params={"base_revision": revision, "covered_labels": [0, 1, 2]},
        content=mask.tobytes(),
        headers={"Content-Type": "application/octet-stream"},
    )
    response.raise_for_status()
    return response.json()


def propose(viewer, count):
    """Run the fixture model for the first target label; `count` proposals are then applied."""
    from playwright.sync_api import expect

    viewer.get_by_role("combobox", name="Annotation model").select_option(label="VISTA3D")
    viewer.get_by_role("button", name="Next target label").click()
    viewer.get_by_role("button", name="Update", exact=True).click()
    expect(
        viewer.get_by_role("log").get_by_text("Applied the editable proposal.", exact=False)
    ).to_have_count(count, timeout=60000)


# What OHIF's hotkey manager holds, as the Preferences dialog lists it.
HOTKEYS = """() => Object.values(window.extensionManager._hotkeysManager.hotkeyDefinitions).map(
    (item) => ({
        command: item.commandName,
        action: item.commandOptions?.action,
        label: item.label,
        keys: [].concat(item.keys).join('+'),
    })
)"""
# Whether each viewport draws the editable mask.
MASK_SHOWN = """() => {
    const service = window.services.segmentationService;
    const id = service.getSegmentations().map((item) => item.segmentationId).find(
        (name) => name.startsWith('monailabel:')
    );
    return service.getViewportIdsWithSegmentation(id).map(
        (viewport) => service.getSegmentationRepresentations(viewport, {segmentationId: id})[0]
            .visible
    );
}"""


def test_keyboard_shortcuts(ohif, monkeypatch):
    from playwright.sync_api import expect

    gate = threading.Event()
    gate.set()
    project, asset, runs = volume_project(ohif, monkeypatch, gate)
    viewer = open_viewer(ohif, project)
    log = viewer.get_by_role("log")
    applied = log.get_by_text("Applied the editable proposal.", exact=False)
    update = viewer.get_by_role("button", name="Update", exact=True)
    submit = viewer.get_by_role("button", name="Submit for review", exact=True)
    target = viewer.get_by_label("Target label", exact=True)
    prompt = viewer.get_by_role("textbox", name="Annotation prompt")
    mask = viewer.get_by_role("button", name="Show mask", exact=True)
    assistant_tab = viewer.get_by_role("tab", name="Assistant", exact=True)
    manual_tab = viewer.get_by_role("tab", name="Manual editing", exact=True)
    heading = viewer.locator(".monailabel-panel-heading h3")

    # Registered with OHIF, not beside it: one handler per key, none of them OHIF's.
    hotkeys = viewer.evaluate(HOTKEYS)
    ours = {item["action"]: item for item in hotkeys if item["command"] == "monailabelShortcut"}
    assert {action: item["keys"] for action, item in ours.items()} == {
        "update": "alt+shift+u",
        "submit": "alt+shift+s",
        "next": "alt+shift+n",
        "main-next": "alt+shift+enter",
        "good": "alt+shift+g",
        "changes": "alt+shift+r",
        "previous-label": "alt+shift+[",
        "next-label": "alt+shift+]",
        "mask": "alt+shift+m",
        "prompt": "alt+shift+p",
    }
    assert ours["update"]["label"] == "MONAI Label · Update"
    bound = [item["keys"] for item in hotkeys if item["keys"]]
    assert len(bound) == len(set(bound)), sorted(bound)
    assert len(hotkeys) > len(ours) + 20

    # Each control names its shortcut.
    viewer.get_by_role("combobox", name="Annotation model").select_option(label="VISTA3D")
    for control, keys in [
        (update, "Alt+Shift+U"),
        (submit, "Alt+Shift+S"),
        (mask, "Alt+Shift+M"),
        (prompt, "Alt+Shift+P"),
        (viewer.get_by_role("button", name="Previous target label"), "Alt+Shift+["),
        (viewer.get_by_role("button", name="Next target label"), "Alt+Shift+]"),
    ]:
        expect(control).to_have_attribute("aria-keyshortcuts", keys)
        assert control.get_attribute("title").endswith(f"({keys})")
    expect(viewer.get_by_role("button", name="Send prompt", exact=True)).to_have_attribute(
        "title", "Send prompt (Ctrl+Enter)"
    )

    # Next and previous label, from the image and from the label field itself.
    # The list is the selected model's own targets.
    names = viewer.locator("#monailabel-interaction-labels option").evaluate_all(
        "(options) => options.map((option) => option.value)"
    )
    assert len(names) > 2
    expect(update).to_be_disabled()
    heading.click()
    viewer.keyboard.press("Alt+Shift+KeyU")
    viewer.keyboard.press("Alt+Shift+BracketRight")
    expect(target).to_have_value(names[0])
    viewer.keyboard.press("Alt+Shift+BracketRight")
    expect(target).to_have_value(names[1])
    target.focus()
    viewer.keyboard.press("Alt+Shift+BracketRight")
    expect(target).to_have_value(names[2])
    viewer.keyboard.press("Alt+Shift+BracketLeft")
    expect(target).to_have_value(names[1])
    viewer.keyboard.press("Alt+Shift+BracketLeft")
    viewer.keyboard.press("Alt+Shift+BracketLeft")
    expect(target).to_have_value(names[-1])
    assert runs == []

    # Update straight after typing a label, without leaving the field.
    target.fill("Liver")
    viewer.keyboard.press("Alt+Shift+KeyU")
    expect(applied).to_have_count(1, timeout=60000)
    assert runs == ["VISTA3D"]
    viewer.screenshot(path=str(ohif.artifacts / "shortcuts-update.png"))

    # Typing is text. A chord in the prompt box acts and leaves the text alone.
    heading.click()
    viewer.keyboard.press("Alt+Shift+KeyP")
    expect(prompt).to_be_focused()
    viewer.keyboard.type("usgr mp [] USGR")
    expect(prompt).to_have_value("usgr mp [] USGR")
    assert viewer.evaluate(MASK_SHOWN) == [True]
    expect(mask).to_have_attribute("aria-pressed", "true")
    viewer.keyboard.press("Alt+Shift+KeyM")
    expect(mask).to_have_attribute("aria-pressed", "false")
    assert viewer.evaluate(MASK_SHOWN) == [False]
    assert mask.get_attribute("title") == "Show the mask (Alt+Shift+M)"
    expect(prompt).to_have_value("usgr mp [] USGR")
    expect(prompt).to_be_focused()
    viewer.screenshot(path=str(ohif.artifacts / "shortcuts-mask-hidden.png"))
    prompt.fill("")
    assert runs == ["VISTA3D"] and ohif.client.get(f"/api/assets/{asset['id']}")["revision"] == 0

    # From the manual editing tools: the mask comes back without leaving them,
    # while Update brings the assistant forward so its progress is visible.
    manual_tab.click()
    expect(manual_tab).to_have_attribute("aria-selected", "true")
    viewer.keyboard.press("Alt+Shift+KeyM")
    expect(manual_tab).to_have_attribute("aria-selected", "true")
    assert viewer.evaluate(MASK_SHOWN) == [True]
    gate.clear()
    viewer.keyboard.press("Alt+Shift+KeyU")
    expect(assistant_tab).to_have_attribute("aria-selected", "true")
    expect(update).to_be_disabled()
    # A disabled control ignores its shortcut: no second run, no submission.
    viewer.keyboard.press("Alt+Shift+KeyU")
    viewer.keyboard.press("Alt+Shift+KeyS")
    viewer.wait_for_timeout(500)
    viewer.screenshot(path=str(ohif.artifacts / "shortcuts-busy.png"))
    gate.set()
    expect(applied).to_have_count(2, timeout=60000)
    assert runs == ["VISTA3D", "VISTA3D"]
    assert ohif.client.get(f"/api/assets/{asset['id']}")["revision"] == 0
    expect(viewer.locator("dialog[open]")).to_have_count(0)
    manual_tab.click()
    viewer.keyboard.press("Alt+Shift+KeyP")
    expect(assistant_tab).to_have_attribute("aria-selected", "true")
    expect(prompt).to_be_focused()
    heading.click()

    # Submit. The completion dialog keeps every shortcut out until it is answered.
    viewer.keyboard.press("Alt+Shift+KeyS")
    expect(viewer.get_by_role("heading", name="Annotation submitted")).to_be_visible(timeout=30000)
    assert ohif.client.get(f"/api/assets/{asset['id']}")["revision"] == 1
    viewer.keyboard.press("Alt+Shift+KeyU")
    viewer.keyboard.press("Alt+Shift+KeyS")
    viewer.wait_for_timeout(500)
    viewer.get_by_role("button", name="Keep working").click()
    assert runs == ["VISTA3D", "VISTA3D"]
    assert ohif.client.get(f"/api/assets/{asset['id']}")["revision"] == 1

    # An annotation session has no decision: its shortcuts have no control to press.
    decisions = f"/api/projects/{project['id']}/decisions"
    expect(viewer.locator(".monailabel-review")).to_have_count(0)
    heading.click()
    viewer.keyboard.press("Alt+Shift+KeyG")
    viewer.keyboard.press("Alt+Shift+KeyR")
    viewer.wait_for_timeout(500)
    assert ohif.client.get(decisions) == []
    expect(viewer.get_by_role("dialog")).to_have_count(0)

    # OHIF's Preferences lists them with its own, and a changed key is followed.
    viewer.locator('button[aria-haspopup="menu"].h-full.w-full').click()
    viewer.get_by_role("menuitem", name="Preferences").click()
    preferences = viewer.get_by_role("dialog")
    for label in [
        "Update",
        "Submit for review",
        "Next sample",
        "Submit and next or Good and next",
        "Review as Good",
        "Review as Needs changes",
        "Previous target label",
        "Next target label",
        "Show or hide the mask",
        "Focus the prompt box",
    ]:
        expect(preferences.get_by_text("MONAI Label · " + label, exact=True)).to_be_visible()
    expect(preferences.get_by_text("Increase Brush Size", exact=True)).to_be_visible()
    preferences.get_by_text("MONAI Label · Update", exact=True).scroll_into_view_if_needed()
    viewer.screenshot(path=str(ohif.artifacts / "shortcuts-preferences.png"))
    # OHIF hands keys pressed in a dialog back to the browser.
    viewer.keyboard.press("Alt+Shift+KeyU")
    viewer.wait_for_timeout(300)
    assert runs == ["VISTA3D", "VISTA3D"]
    preferences.get_by_role("button", name="Cancel").click()
    viewer.evaluate(
        """() => {
            const manager = window.extensionManager._hotkeysManager;
            const update = Object.values(manager.hotkeyDefinitions).find(
                (item) => item.commandOptions?.action === 'update'
            );
            manager.setHotkeys([{...update, keys: ['alt+shift+y']}]);
        }"""
    )
    heading.click()
    viewer.keyboard.press("Alt+Shift+KeyU")
    viewer.wait_for_timeout(500)
    assert runs == ["VISTA3D", "VISTA3D"]
    viewer.keyboard.press("Alt+Shift+KeyY")
    expect(applied).to_have_count(3, timeout=60000)
    assert update.get_attribute("title").endswith("(Alt+Shift+Y)")
    expect(update).to_have_attribute("aria-keyshortcuts", "Alt+Shift+Y")
    viewer.close()

    # The decisions belong to a review session, where each names its shortcut.
    viewer = open_tab(ohif, asset, "review")
    heading = viewer.locator(".monailabel-panel-heading h3")
    section = viewer.locator(".monailabel-review summary")
    for name, keys in [("Good", "Alt+Shift+G"), ("Bad / needs changes", "Alt+Shift+R")]:
        control = viewer.get_by_role("button", name=name, exact=True)
        expect(control).to_have_attribute("aria-keyshortcuts", keys)
        assert control.get_attribute("title").endswith(f"({keys})")
    # A decision button folded away in the Review section is not pressed.
    section.click()
    expect(viewer.get_by_label("Review comment")).to_be_hidden()
    heading.click()
    viewer.keyboard.press("Alt+Shift+KeyG")
    viewer.keyboard.press("Alt+Shift+KeyR")
    viewer.wait_for_timeout(500)
    assert ohif.client.get(decisions) == []
    # Opened, a comment can be followed by the decision without leaving the field.
    section.click()
    comment = viewer.get_by_label("Review comment")
    comment.fill("Trim the upper pole")
    viewer.keyboard.press("Alt+Shift+KeyR")
    expect(viewer.get_by_role("heading", name="Review submitted")).to_be_visible(timeout=30000)
    saved = ohif.client.get(decisions)
    assert [(item["verdict"], item["comment"]) for item in saved] == [
        ("changes_requested", "Trim the upper pole")
    ]
    viewer.screenshot(path=str(ohif.artifacts / "shortcuts-decision.png"))
    viewer.get_by_role("button", name="Keep working").click()
    heading.click()
    viewer.keyboard.press("Alt+Shift+KeyG")
    expect(viewer.get_by_role("heading", name="Review submitted")).to_be_visible(timeout=30000)
    assert [item["verdict"] for item in ohif.client.get(decisions)] == [
        "changes_requested",
        "accepted",
    ]
    viewer.get_by_role("button", name="Keep working").click()


NOTHING = "No more samples are waiting for you in this project."


def test_submit_and_next_sample(ohif, monkeypatch):
    from playwright.sync_api import expect

    project, first, _ = volume_project(ohif, monkeypatch)
    others = [add_volume(ohif, project, f"Viewer CT {n}.nii.gz", 100 + n) for n in (2, 3)]
    samples = {asset["id"]: asset for asset in [first, *others]}
    viewer = open_sample(ohif, first, "annotation", "&workspace=w1&returnTo=work")
    asked, leaving = [], []
    viewer.on("request", lambda r: asked.append(r.url) if "/next-sample" in r.url else None)

    def stay(dialog):
        leaving.append(dialog.type)
        dialog.dismiss()

    viewer.on("dialog", stay)
    log = viewer.get_by_role("log")
    heading = viewer.locator(".monailabel-panel-heading h3")
    next_sample = viewer.get_by_role("button", name="Next sample", exact=True)
    submit_next = viewer.get_by_role("button", name="Submit and next", exact=True)
    submit = viewer.get_by_role("button", name="Submit for review", exact=True)
    completed = viewer.get_by_role("heading", name="Annotation submitted")
    draft = "/api/assets/{}/mask-draft?mode=annotation"

    expect(next_sample).to_have_attribute("aria-keyshortcuts", "Alt+Shift+N")
    assert next_sample.get_attribute("title") == (
        "Open the next sample without submitting (Alt+Shift+N)"
    )
    expect(submit_next).to_have_attribute("aria-keyshortcuts", "Alt+Shift+Enter")
    assert submit_next.get_attribute("title") == (
        "Submit the mask in this viewer and open the next sample (Alt+Shift+Enter)"
    )
    viewer.screenshot(path=str(ohif.artifacts / "next-annotation.png"))

    # Next sample right after an edit: the draft is saved first, so nothing is
    # asked, and the tab goes to the sample the server names.
    propose(viewer, 1)
    second = samples[waiting_next(ohif, project, "annotation", first)]
    next_sample.click()
    shown(viewer, second)
    assert leaving == []
    assert "workspace=w1" in viewer.url and "returnTo=work" in viewer.url
    assert ohif.client.get(draft.format(first["id"]))["draft"]["base_revision"] == 0
    assert ohif.client.get(draft.format(second["id"]))["draft"] is None

    # The shortcut does the same; skipping wraps around to the first sample.
    third = samples[waiting_next(ohif, project, "annotation", second)]
    assert {second["id"], third["id"]} == {asset["id"] for asset in others}
    heading.click()
    viewer.keyboard.press("Alt+Shift+KeyN")
    shown(viewer, third)
    assert waiting_next(ohif, project, "annotation", third) == first["id"]
    next_sample.click()
    shown(viewer, first)

    # The saved draft is found again. Submit and next submits it and moves on
    # without the completion dialog.
    viewer.get_by_role("button", name="Restore draft").click()
    expect(viewer.get_by_role("status").filter(has_text="Restored your draft.")).to_be_visible()
    heading.click()
    viewer.keyboard.press("Alt+Shift+Enter")
    viewer.wait_for_url(lambda url: f"assetId={first['id']}&" not in url, timeout=120000)
    assert ohif.client.get(f"/api/assets/{first['id']}")["revision"] == 1
    fourth = samples[waiting_next(ohif, project, "annotation", first)]
    shown(viewer, fourth)
    assert fourth["id"] != first["id"]
    assert leaving == []

    # Edits that cannot be saved are not left silently: the page asks, and
    # declining keeps the sample open.
    def refuse(route):
        if route.request.method == "POST":
            route.abort()
        else:
            route.continue_()

    viewer.route("**/mask-draft**", refuse)
    propose(viewer, 1)
    expect(viewer.get_by_role("status").filter(has_text="Draft not synced")).to_be_visible(
        timeout=30000
    )
    next_sample.click()
    expect(next_sample).to_be_disabled()
    expect(next_sample).to_be_enabled(timeout=30000)
    assert leaving == ["beforeunload"]
    assert f"assetId={fourth['id']}&" in viewer.url
    viewer.unroute("**/mask-draft**")

    # After a plain submit the dialog offers the next sample first.
    submit.click()
    expect(completed).to_be_visible(timeout=30000)
    dialog = viewer.get_by_role("dialog")
    expect(dialog).to_contain_text("Open the next sample, or return to Datasets to choose one.")
    offered = dialog.get_by_role("button", name="Next sample", exact=True)
    expect(offered).to_be_focused()
    viewer.screenshot(path=str(ohif.artifacts / "next-offered.png"))
    last = samples[waiting_next(ohif, project, "annotation", fourth)]
    offered.click()
    shown(viewer, last)
    assert {first["id"], fourth["id"], last["id"]} == set(samples)

    # Nothing else waits: the server's sentence, and the sample stays open.
    next_sample.click()
    expect(log.get_by_text(NOTHING, exact=True)).to_be_visible(timeout=30000)
    assert f"assetId={last['id']}&" in viewer.url
    propose(viewer, 1)
    submit_next.click()
    expect(completed).to_be_visible(timeout=30000)
    expect(dialog.get_by_role("status")).to_have_text(NOTHING)
    expect(dialog.get_by_role("button", name="Next sample")).to_have_count(0)
    expect(dialog.get_by_role("button", name="Return to workspace")).to_be_focused()
    assert ohif.client.get(f"/api/assets/{last['id']}")["revision"] == 1
    viewer.screenshot(path=str(ohif.artifacts / "next-nothing.png"))
    dialog.get_by_role("button", name="Keep working").click()

    # A refused submit stays on the sample and does not ask for the next one.
    submit_mask(ohif, last, 1)
    before, entries = len(asked), log.locator("p").count()
    submit_next.click()
    expect(log.locator("p")).to_have_count(entries + 1, timeout=30000)
    expect(completed).to_have_count(0)
    assert len(asked) == before
    assert ohif.client.get(f"/api/assets/{last['id']}")["revision"] == 2
    assert f"assetId={last['id']}&" in viewer.url


def test_review_decision_and_next(ohif, monkeypatch):
    from playwright.sync_api import expect

    project, first, _ = volume_project(ohif, monkeypatch)
    others = [add_volume(ohif, project, f"Viewer CT {n}.nii.gz", 100 + n) for n in (2, 3)]
    samples = {asset["id"]: asset for asset in [first, *others]}
    submitted = {asset["id"]: submit_mask(ohif, asset) for asset in samples.values()}
    decisions = f"/api/projects/{project['id']}/decisions"
    viewer = open_sample(ohif, first, "review")
    asked = []
    viewer.on("request", lambda r: asked.append(r.url) if "/next-sample" in r.url else None)
    log = viewer.get_by_role("log")
    heading = viewer.locator(".monailabel-panel-heading h3")
    good_next = viewer.get_by_role("button", name="Good and next", exact=True)
    changes_next = viewer.get_by_role("button", name="Needs changes and next", exact=True)
    completed = viewer.get_by_role("heading", name="Review submitted")

    def verdicts(asset):
        return [
            (item["verdict"], item["comment"])
            for item in ohif.client.get(decisions)
            if item["annotation_id"] == submitted[asset["id"]]["id"]
        ]

    # A review session has the decisions with "and next", and no submit.
    expect(good_next).to_have_attribute("aria-keyshortcuts", "Alt+Shift+Enter")
    assert good_next.get_attribute("title") == (
        "Accept the mask shown in this viewer and open the next sample (Alt+Shift+Enter)"
    )
    assert changes_next.get_attribute("title") == (
        "Return the annotation for changes and open the next sample"
    )
    expect(viewer.get_by_role("button", name="Next sample", exact=True)).to_have_attribute(
        "aria-keyshortcuts", "Alt+Shift+N"
    )
    expect(viewer.get_by_role("button", name="Submit and next")).to_have_count(0)
    viewer.screenshot(path=str(ohif.artifacts / "next-review.png"))

    # Needs changes and next records the decision with its comment, then moves on.
    second = samples[waiting_next(ohif, project, "review", first)]
    viewer.get_by_label("Review comment").fill("Trim the upper pole")
    changes_next.click()
    viewer.wait_for_url(lambda url: f"assetId={first['id']}&" not in url, timeout=120000)
    shown(viewer, second)
    assert "mode=review" in viewer.url
    assert verdicts(first) == [("changes_requested", "Trim the upper pole")]

    # The main shortcut of a review is Good and next.
    heading.click()
    viewer.keyboard.press("Alt+Shift+Enter")
    viewer.wait_for_url(lambda url: f"assetId={second['id']}&" not in url, timeout=120000)
    third = samples[({*samples} - {first["id"], second["id"]}).pop()]
    shown(viewer, third)
    assert [verdict for verdict, _ in verdicts(second)] == ["accepted"]

    # A decision that a colleague overtook is refused: the sample stays open,
    # nothing is asked of the queue, and the reviewer decides again.
    ohif.client.post(
        f"/api/annotations/{submitted[third['id']]['id']}/decision",
        {"verdict": "changes_requested", "comment": "From a colleague"},
    )
    before = len(asked)
    good_next.click()
    expect(log.get_by_text("Another reviewer's decision arrived", exact=False)).to_be_visible(
        timeout=30000
    )
    expect(completed).to_have_count(0)
    assert len(asked) == before
    assert f"assetId={third['id']}&" in viewer.url
    assert verdicts(third) == [("changes_requested", "From a colleague")]

    # Decided again, it is saved; nothing is left to review in this project.
    good_next.click()
    expect(completed).to_be_visible(timeout=30000)
    dialog = viewer.get_by_role("dialog")
    expect(dialog.get_by_role("status")).to_have_text(NOTHING)
    expect(dialog.get_by_role("button", name="Next sample")).to_have_count(0)
    assert [verdict for verdict, _ in verdicts(third)] == ["changes_requested", "accepted"]
    assert f"assetId={third['id']}&" in viewer.url
    viewer.screenshot(path=str(ohif.artifacts / "next-review-nothing.png"))


# What a viewer asks the server on behalf of a review: the parts of the review aids
# and the decisions.
REVIEW_READS = re.compile(
    r"^/api/(?:assets|annotations)/[^/]+/(?:changes|model-masks|coverage|pins)$"
    r"|^/api/projects/[^/]+/decisions$"
)
# The words the fixture assistant answers with a review decision.
ACCEPT = "Accept my corrected segmentation"


def watch_review(ohif):
    """What the viewer tabs opened from now on read for a review, and what their chat sends."""
    reads, chats = [], []

    def note(page, request):
        address = urlsplit(request.url).path
        if REVIEW_READS.search(address):
            reads.append((page, address))
        elif request.method == "POST" and address.endswith("/assistant"):
            chats.append((page, request.post_data_json["context"]))

    ohif.context.on("page", lambda page: page.on("request", lambda request: note(page, request)))

    def of_viewers(items):
        # The workspace page reads decisions and pins for its own lists.
        return [item for page, item in items if "/ohif/" in page.url]

    return SimpleNamespace(reads=lambda: of_viewers(reads), chats=lambda: of_viewers(chats))


def ask(viewer, text):
    """Send one prompt to the assistant and wait until the panel is free again."""
    from playwright.sync_api import expect

    send = viewer.get_by_role("button", name="Send prompt", exact=True)
    entries = viewer.get_by_role("log").locator("p").count()
    viewer.get_by_role("textbox", name="Annotation prompt").fill(text)
    send.click()
    expect(viewer.get_by_role("log").locator("p")).not_to_have_count(entries, timeout=60000)
    expect(send).to_be_enabled(timeout=60000)


def test_annotation_session_has_no_review_parts(ohif, monkeypatch):
    """Annotation mode has no review decision and no review aids, whatever the sample holds."""
    from playwright.sync_api import expect

    project, fresh, _ = volume_project(ohif, monkeypatch)
    decisions = f"/api/projects/{project['id']}/decisions"
    seen = watch_review(ohif)

    def only_annotating(viewer, picture, submits=True):
        """The panel is the annotator's: no review part, nothing said or read for one."""
        panel = viewer.locator(".monailabel-assistant")
        expect(panel.locator(".monailabel-panel-heading h3")).to_have_text("Annotation")
        expect(panel.get_by_role("combobox", name="Annotation model")).to_be_visible()
        expect(panel.get_by_role("textbox", name="Annotation prompt")).to_be_visible()
        for name in ("Submit for review", "Submit and next", "Next sample"):
            control = panel.get_by_role("button", name=name, exact=True)
            expect(control).to_have_count(int(submits))
            if submits:
                expect(control).to_be_enabled()
        expect(panel.locator(".monailabel-review")).to_have_count(0)
        expect(panel.locator(".monailabel-aids")).to_have_count(0)
        # Nothing folds in the panel but the annotation guide and the options of Update.
        folding = "details:not(.monailabel-guide):not(.monailabel-update-menu)"
        expect(panel.locator(folding)).to_have_count(0)
        for words in ("Review annotation", "Review aids", "Latest decision", "Pins"):
            expect(panel).not_to_contain_text(words)
        for name in ("Good", "Bad / needs changes", "Good with corrections", "Good and next"):
            expect(panel.get_by_role("button", name=name, exact=True)).to_have_count(0)
        # The heading holds the eye button and nothing that opens a review part.
        expect(panel.locator(".monailabel-panel-heading button")).to_have_count(1)
        expect(panel.locator(".monailabel-aids-status")).to_have_text("")
        # The shortcuts of the decisions have no control to press.
        panel.locator(".monailabel-panel-heading h3").click()
        viewer.keyboard.press("Alt+Shift+KeyG")
        viewer.keyboard.press("Alt+Shift+KeyR")
        viewer.wait_for_timeout(500)
        expect(viewer.get_by_role("dialog")).to_have_count(0)
        assert seen.reads() == []
        viewer.screenshot(path=str(ohif.artifacts / picture))

    # A manager, who may review, opens a fresh sample from Datasets to annotate it.
    viewer = open_viewer(ohif, project)
    only_annotating(viewer, "annotation-fresh.png")
    assert ohif.client.get(decisions) == []

    # Submitted in this session, the sample is still the annotator's: the decision on
    # it is made in a review session.
    propose(viewer, 1)
    viewer.get_by_role("button", name="Submit for review", exact=True).click()
    done = viewer.get_by_role("dialog")
    expect(done.get_by_role("heading", name="Annotation submitted")).to_be_visible(timeout=30000)
    done.get_by_role("button", name="Keep working").click()
    assert ohif.client.get(f"/api/assets/{fresh['id']}")["revision"] == 1
    only_annotating(viewer, "annotation-submitted.png")

    # The assistant is not offered a decision either: the chat names what this viewer
    # can do, and a review is not part of it.
    ask(viewer, ACCEPT)
    expect(viewer.get_by_role("dialog")).to_have_count(0)
    viewer.screenshot(path=str(ohif.artifacts / "annotation-chat.png"))
    (context,) = seen.chats()
    assert "submit" in context["viewer_actions"]
    assert "review_annotation" not in context["viewer_actions"]
    assert ohif.client.get(decisions) == []

    # Next sample opens one that holds an open pin of a colleague: no review part.
    pinned = add_volume(ohif, project, "Pinned CT.nii.gz", 120)
    ohif.client.post(
        f"/api/assets/{pinned['id']}/pins",
        {"base_revision": 0, "position": [12, 14, 6], "message": "Is this the spleen?"},
    )
    assert waiting_next(ohif, project, "annotation", fresh) == pinned["id"]
    viewer.get_by_role("button", name="Next sample", exact=True).click()
    shown(viewer, pinned)
    only_annotating(viewer, "annotation-pinned.png")
    viewer.close()

    # The first sample comes back with a decision and a pin on its submitted revision.
    latest = ohif.client.get(f"/api/assets/{fresh['id']}")
    ohif.client.post(
        f"/api/annotations/{latest['annotation_id']}/decision",
        {"verdict": "changes_requested", "comment": "Trim the upper pole"},
    )
    ohif.client.post(
        f"/api/assets/{fresh['id']}/pins",
        {"base_revision": 1, "position": [10, 12, 4], "message": "Trim here."},
    )
    viewer = open_tab(ohif, fresh, "annotation")
    only_annotating(viewer, "annotation-returned.png")
    viewer.close()

    # The same for an account that reviews and does not annotate: it has nothing to
    # submit here, and decides in a review session.
    viewer = open_tab(
        ohif,
        fresh,
        "annotation",
        lambda tab: tab.route(
            "**/api/projects/*/permissions",
            lambda route: route.fulfill(
                json={
                    "roles": ["reviewer"],
                    "cancellable_annotation_jobs": [],
                    "own_submissions": [],
                }
            ),
        ),
    )
    only_annotating(viewer, "annotation-reviewer.png", submits=False)
    ask(viewer, ACCEPT)
    expect(viewer.get_by_role("dialog")).to_have_count(0)
    context = seen.chats()[-1]
    assert not {"submit", "review_annotation"} & set(context["viewer_actions"])
    assert [item["verdict"] for item in ohif.client.get(decisions)] == ["changes_requested"]
    assert seen.reads() == []


def test_review_session_has_the_decision_and_the_aids(ohif, monkeypatch):
    """Review mode keeps Review annotation open and offers Review aids, folded."""
    from playwright.sync_api import expect

    project, asset, _ = volume_project(ohif, monkeypatch)
    submitted = submit_mask(ohif, asset)
    ohif.client.post(
        f"/api/assets/{asset['id']}/pins",
        {"base_revision": 1, "position": [10, 12, 4], "message": "Check the lower edge."},
    )
    decisions = f"/api/projects/{project['id']}/decisions"
    seen = watch_review(ohif)
    viewer = open_sample(ohif, asset, "review")
    panel = viewer.locator(".monailabel-assistant")
    expect(panel.locator(".monailabel-panel-heading h3")).to_have_text("Review")
    expect(panel.locator(".monailabel-panel-heading button")).to_have_count(1)

    # The decision is open, above the part of the panel that scrolls.
    review = panel.locator("details.monailabel-review")
    expect(review).to_have_attribute("open", "")
    expect(review.locator("summary")).to_have_text("Review annotation")
    expect(review).to_contain_text("Latest decision: Pending review")
    for name in (
        "Good",
        "Bad / needs changes",
        "Good with corrections",
        "Good and next",
        "Needs changes and next",
    ):
        expect(review.get_by_role("button", name=name, exact=True)).to_be_enabled()
    expect(panel.get_by_role("button", name="Submit for review", exact=True)).to_have_count(0)

    # The aids are folded: the session read the latest decision and nothing for them.
    aids = panel.locator("details.monailabel-aids")
    expect(aids.locator("summary")).to_have_text("Review aids")
    assert aids.evaluate("(section) => section.open") is False
    viewer.wait_for_timeout(500)
    assert seen.reads() == [decisions]
    viewer.screenshot(path=str(ohif.artifacts / "review-session.png"))

    # Opened, they read their four parts and list the open pin.
    aids.locator("summary").click()
    expect(aids.get_by_role("region", name="Pins").get_by_role("listitem")).to_contain_text(
        ["Check the lower edge."]
    )
    expect(aids.get_by_role("region", name="What changed")).to_contain_text(
        "This is the first submitted revision."
    )
    sample = f"/api/assets/{asset['id']}"
    assert set(seen.reads()) == {
        decisions,
        f"/api/annotations/{submitted['id']}/changes",
        sample + "/model-masks",
        sample + "/coverage",
        sample + "/pins",
    }
    viewer.screenshot(path=str(ohif.artifacts / "review-session-aids.png"))

    # The assistant may record the reviewer's decision in this viewer.
    ask(viewer, ACCEPT)
    done = viewer.get_by_role("dialog")
    expect(done.get_by_role("heading", name="Review submitted")).to_be_visible(timeout=30000)
    (context,) = seen.chats()
    assert "review_annotation" in context["viewer_actions"]
    assert "submit" not in context["viewer_actions"]
    assert [(item["verdict"], item["annotation_id"]) for item in ohif.client.get(decisions)] == [
        ("accepted", submitted["id"])
    ]
    done.get_by_role("button", name="Keep working").click()
    expect(review).to_contain_text("Latest decision: Good")


def draw(viewer, points):
    """Drag the mouse through `points`, as a person draws one stroke."""
    viewer.mouse.move(*points[0])
    viewer.mouse.down()
    for point in points[1:]:
        viewer.mouse.move(*point, steps=6)
    viewer.mouse.up()
    viewer.wait_for_timeout(300)


def test_scribble_and_lasso_prompts(ohif, monkeypatch):
    from playwright.sync_api import expect
    from test_interactive_segmentation import prepare, queue

    project, asset, calls, _ = prepare(ohif.stack, ohif.client, monkeypatch)
    viewer = open_viewer(ohif, project)
    sent = []
    viewer.on(
        "request",
        lambda r: sent.append(r.post_data_json) if r.url.endswith("/spatial-inference") else None,
    )
    log = viewer.get_by_role("log")
    applied = log.get_by_text("Applied the editable proposal.", exact=False)
    heading = viewer.locator(".monailabel-panel-heading h3")
    models = viewer.get_by_role("combobox", name="Annotation model")
    toolbar = viewer.get_by_role("region", name="Interaction toolbar")
    target = toolbar.get_by_label("Target label", exact=True)
    update = toolbar.get_by_role("button", name="Update", exact=True)
    include = toolbar.get_by_role("button", name="+ Scribble", exact=True)
    exclude = toolbar.get_by_role("button", name="− Scribble", exact=True)
    lasso = toolbar.get_by_role("button", name="Lasso", exact=True)
    strokes = viewer.locator("svg.svg-layer polyline, svg.svg-layer path")
    send = viewer.get_by_role("button", name="Send prompt", exact=True)

    def run(count):
        update.click()
        expect(applied).to_have_count(count, timeout=60000)
        return calls[-1]

    def prompt(text, tool, **arguments):
        queue(ohif.stack, tool, **arguments)
        viewer.get_by_role("textbox", name="Annotation prompt").fill(text)
        send.click()
        expect(send).to_be_enabled(timeout=60000)

    # Only a model that declares the inputs shows the tools.
    declared = {
        model["name"]: model["interaction"]["inputs"]
        for model in ohif.client.get(f"/api/projects/{project['id']}/models")
        if model.get("interaction")
    }
    assert {"positive_scribble", "negative_scribble", "lasso"} <= set(declared["nnInteractive"])
    others = [name for name, inputs in declared.items() if "lasso" not in inputs and inputs]
    assert others
    for name in ["VISTA3D", *others]:
        models.select_option(label=name)
        expect(toolbar).to_be_visible()
        for tool in (include, exclude, lasso):
            expect(tool).to_have_count(0)
    expect(toolbar.get_by_role("button", name="+ Point", exact=True)).to_be_visible()
    models.select_option(label="nnInteractive")
    for tool in (include, exclude, lasso):
        expect(tool).to_be_disabled()
    target.fill("Spleen")
    for tool, title in [
        (include, "Include scribble: draw over tissue to include"),
        (exclude, "Exclude scribble: draw over tissue to exclude"),
        (lasso, "Lasso: draw around the region to include"),
    ]:
        expect(tool).to_be_enabled()
        expect(tool).to_have_attribute("title", title)
        expect(tool).to_have_attribute("aria-pressed", "false")
    viewer.screenshot(path=str(ohif.artifacts / "strokes-toolbar.png"))

    # Drawn with OHIF's freehand tool on the slice shown.
    bounds = viewer.locator("canvas").first.bounding_box()
    x, y = bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] / 2
    include.click()
    expect(include).to_have_attribute("aria-pressed", "true")
    draw(viewer, [(x - 120, y - 90), (x - 60, y - 40), (x - 10, y - 80), (x + 40, y - 30)])
    exclude.click()
    expect(include).to_have_attribute("aria-pressed", "false")
    expect(exclude).to_have_attribute("aria-pressed", "true")
    # A scribble that ends where it began stays a line.
    draw(
        viewer,
        [
            (x + 60, y + 60),
            (x + 110, y + 60),
            (x + 110, y + 110),
            (x + 60, y + 110),
            (x + 61, y + 61),
        ],
    )
    lasso.click()
    # A lasso released away from its start is closed.
    draw(viewer, [(x - 110, y + 20), (x - 40, y + 20), (x - 40, y + 100), (x - 110, y + 100)])
    expect(strokes).to_have_count(3)
    assert strokes.evaluate_all("(lines) => lines.map((line) => line.getAttribute('stroke'))") == [
        "#4de666",
        "#ff4d4d",
        "#ffc757",
    ]
    viewer.screenshot(path=str(ohif.artifacts / "strokes-drawn.png"))

    # Update replays them for the target label: vertices only, on one slice.
    label, spatial, full = run(1)
    assert label == 1 and full
    # In the order they were drawn, which is the order the model replays them in.
    assert [stroke.positive for stroke in spatial.scribbles] == [True, False]
    assert len(spatial.lassos) == 1 and spatial.box is None and not spatial.points
    context = sent[-1]["context"]
    assert context["interaction_mode"] == "lasso"
    assert "stroke_prompts" in context["viewer_actions"]
    assert [(item["kind"], item["positive"]) for item in context["spatial_objects"]] == [
        ("scribble", True),
        ("scribble", False),
        ("lasso", True),
    ]
    drawn = {item["kind"] + str(item["positive"]): item for item in context["spatial_objects"]}
    assert set(drawn) == {"scribbleTrue", "scribbleFalse", "lassoTrue"}
    shape = asset["spatial_shape"]
    for item in drawn.values():
        points = item["coordinates"]
        assert item["target"] == "Spleen"
        assert (3 if item["kind"] == "lasso" else 1) <= len(points) <= 256
        assert len({point[2] for point in points}) == 1 and points[0][2] == int(points[0][2])
        assert all(
            0 <= value <= size - 1
            for point in points
            for value, size in zip(point, shape, strict=True)
        )
        # Thinned to the source grid: neighbours are at least a voxel apart.
        steps = [
            max(abs(a - b) for a, b in zip(first, second, strict=True))
            for first, second in zip(points, points[1:-1], strict=False)
        ]
        assert all(step >= 1 for step in steps), steps
    line, closed = drawn["scribbleFalse"]["coordinates"], drawn["lassoTrue"]["coordinates"]
    assert max(abs(a - b) for a, b in zip(line[0], line[-1], strict=True)) < 1
    assert max(abs(a - b) for a, b in zip(closed[0], closed[-1], strict=True)) >= 1
    (ohif.artifacts / "strokes-sent.json").write_text(json.dumps(context["spatial_objects"]))
    first = sent[-1]["context"]["spatial_objects"]
    run(2)
    assert sent[-1]["context"]["spatial_objects"] == first
    assert [len(calls[-1][1].scribbles), len(calls[-1][1].lassos)] == [2, 1]

    # Each target label keeps its own strokes; only the active label's show.
    target.fill("Liver")
    expect(strokes).to_have_count(0)
    include.click()
    draw(viewer, [(x - 100, y + 140), (x - 20, y + 160), (x + 60, y + 140)])
    expect(strokes).to_have_count(1)
    label, spatial, _ = run(3)
    assert label == 2
    assert [len(spatial.scribbles), len(spatial.lassos)] == [1, 0]
    assert len(sent[-1]["context"]["spatial_objects"]) == 4
    viewer.screenshot(path=str(ohif.artifacts / "strokes-liver.png"))
    target.fill("Spleen")
    expect(strokes).to_have_count(3)
    # The conversation scrolls in the panel's body: the actions below it stay inside the panel.
    box = viewer.get_by_role("button", name="Next sample", exact=True).bounding_box()
    assert box["y"] + box["height"] <= viewer.viewport_size["height"]
    body = viewer.locator(".monailabel-panel-body")
    assert body.evaluate("(body) => body.scrollHeight > body.clientHeight")
    expect(log.locator("p").last).to_be_in_viewport(ratio=1)

    # A model that does not read strokes refuses them by name: what was drawn for
    # the target is never silently left out of a prediction.
    toolbar.get_by_role("button", name="+ Point", exact=True).click()
    viewer.mouse.click(x + 130, y - 150)
    viewer.keyboard.press("Escape")
    before = len(calls)
    models.select_option(label=others[0])
    expect(strokes).to_have_count(3)
    update.click()
    expect(
        log.get_by_text(re.compile(rf"{others[0]} does not accept \w+ (scribble|lasso) inputs\."))
    ).to_be_visible(timeout=30000)
    assert len(calls) == before
    models.select_option(label="nnInteractive")
    expect(strokes).to_have_count(3)

    # Esc stops drawing and keeps the strokes. A line can then be reshaped by
    # dragging it, and a selected one removed with OHIF's Delete Annotation key.
    include.click()
    viewer.keyboard.press("Escape")
    expect(include).to_have_attribute("aria-pressed", "false")
    heading.click()
    draw(viewer, [(x - 90, y - 65), (x - 95, y - 30)])
    run(4)
    edited = {item["id"]: item for item in sent[-1]["context"]["spatial_objects"]}
    before = {item["id"]: item for item in first}
    green = drawn["scribbleTrue"]["id"]
    assert edited[green]["coordinates"] != before[green]["coordinates"]
    for name in ("scribbleFalse", "lassoTrue"):
        identifier = drawn[name]["id"]
        assert edited[identifier]["coordinates"] == before[identifier]["coordinates"]
    viewer.mouse.click(x - 75, y + 20)
    viewer.wait_for_timeout(400)
    viewer.keyboard.press("Backspace")
    expect(strokes).to_have_count(2)
    _, spatial, _ = run(5)
    assert [len(spatial.scribbles), len(spatial.lassos)] == [2, 0]
    viewer.screenshot(path=str(ohif.artifacts / "strokes-edited.png"))

    # The chat switches tools through the typed tool, and the existing clear
    # phrases remove strokes without touching the mask.
    prompt(
        "Switch to exclude scribble.",
        "set_interaction_mode",
        model_name="nnInteractive",
        target="Spleen",
        mode="negative_scribble",
    )
    expect(exclude).to_have_attribute("aria-pressed", "true", timeout=30000)
    prompt("Draw a lasso.", "set_interaction_mode", mode="lasso")
    expect(lasso).to_have_attribute("aria-pressed", "true", timeout=30000)
    prompt(
        "Clear exclude scribbles for spleen.",
        "edit_spatial_prompts",
        operation="clear",
        kind="scribble",
        polarity="negative",
        target="Spleen",
        scope="full",
    )
    expect(log).to_contain_text("Spatial hints updated", timeout=30000)
    expect(lasso).to_have_attribute("aria-pressed", "false")
    expect(strokes).to_have_count(1)
    _, spatial, _ = run(6)
    assert [stroke.positive for stroke in spatial.scribbles] == [True]
    prompt(
        "Clear all spatial hints.",
        "edit_spatial_prompts",
        operation="clear",
        kind="all",
        polarity="all",
        all_targets=True,
        scope="full",
    )
    expect(strokes).to_have_count(0)
    target.fill("Liver")
    expect(strokes).to_have_count(0)

    # With only an exclude scribble the server refuses, and nothing reaches the model.
    exclude.click()
    draw(viewer, [(x - 100, y + 140), (x - 20, y + 160), (x + 60, y + 140)])
    expect(strokes).to_have_count(1)
    before = len(calls)
    update.click()
    expect(
        log.get_by_text(
            "Add a box, a lasso, a positive point or an include scribble for this target",
            exact=False,
        )
    ).to_be_visible(timeout=30000)
    assert len(calls) == before

    # Strokes never become part of the mask, and clearing them erased nothing:
    # the submitted mask is exactly what the model returned for the two labels.
    viewer.get_by_role("button", name="Submit for review", exact=True).click()
    expect(viewer.get_by_role("heading", name="Annotation submitted")).to_be_visible(timeout=30000)
    saved = ohif.client.get(f"/api/assets/{asset['id']}")
    mask = np.frombuffer(
        ohif.client.http.get(f"/api/annotations/{saved['annotation_id']}/mask.bin").content,
        np.uint8,
    ).reshape(shape)
    expected = np.zeros(shape, np.uint8)
    expected[8:14, 9:14, :] = 1
    expected[18:24, 9:14, :] = 2
    assert np.array_equal(mask, expected)


def test_segment_list_of_a_nifti_viewing_copy(ohif, monkeypatch):
    """OHIF's own segment list shows the mask of a NIfTI viewing copy and acts on it."""
    from playwright.sync_api import expect

    project, _, _ = volume_project(ohif, monkeypatch)
    viewer = open_viewer(ohif, project)
    propose(viewer, 1)
    viewer.get_by_role("tab", name="Manual editing").click()
    rows = viewer.locator('[data-cy="data-row"]')
    labels = ohif.client.get(f"/api/projects/{project['id']}")["labels"]
    names = [label["name"] for label in labels if label["id"]]
    assert names[:2] == ["Spleen", "Liver"]
    expect(viewer.locator('[data-cy="data-row-title"]')).to_have_text(names)
    expect(viewer.get_by_text("Segmentation not supported")).to_have_count(0)
    state = """() => {
        const service = window.services.segmentationService;
        const mask = service.getSegmentations().find(
            (item) => item.segmentationId.startsWith('monailabel:')
        );
        return Object.values(mask.segments).map((item) => [item.label, item.locked]);
    }"""
    assert viewer.evaluate(state) == [[name, False] for name in names]

    # Hide and show one structure, lock it, and rename it.
    rows.first.hover()
    rows.first.get_by_role("button", name="Hide").click()
    expect(rows.first.get_by_role("button", name="Show")).to_be_visible()
    rows.first.get_by_role("button", name="Show").click()
    rows.first.hover()
    rows.first.get_by_role("button", name="Actions").click()
    viewer.locator('[data-cy="LockToggle"]').click()
    assert viewer.evaluate(state) == [[name, name == "Spleen"] for name in names]
    rows.first.hover()
    rows.first.get_by_role("button", name="Actions").click()
    viewer.locator('[data-cy="Rename"]').click()
    viewer.locator('[role="dialog"] input').first.fill("Spleen checked")
    viewer.keyboard.press("Enter")
    expect(viewer.locator('[data-cy="data-row-title"]')).to_have_text(
        ["Spleen checked", *names[1:]]
    )
    viewer.screenshot(path=str(ohif.artifacts / "segment-list.png"))


# What the active viewport shows: which image of its stack, in which window, and how many
# voxels of the editable mask lie on that image.
SHOWN = """() => {
    const services = window.services;
    const viewport = services.cornerstoneViewportService.getCornerstoneViewport(
        services.viewportGridService.getActiveViewportId()
    );
    const instance = (id) => decodeURIComponent(id).match(/\\/instances\\/([0-9.]+)/)[1];
    const mask = services.segmentationService.getSegmentations().find(
        (item) => item.segmentationId.startsWith('monailabel:')
    ).representationData.Labelmap;
    const frame = mask.referencedImageIds.map(instance).indexOf(
        instance(viewport.getCurrentImageId())
    );
    const pixels = window.cornerstone.cache.getImage(mask.imageIds[frame])
        .voxelManager.getScalarData();
    const window_ = viewport.getProperties().voiRange;
    return {
        index: viewport.getCurrentImageIdIndex(),
        window: [window_.lower, window_.upper],
        voxels: pixels.reduce((count, value) => count + (value ? 1 : 0), 0),
    };
}"""


def test_model_result_is_brought_into_view(ohif, monkeypatch):
    """A result on other images than the one shown is shown; one on that image moves nothing."""
    from playwright.sync_api import expect

    project, _, _ = volume_project(ohif, monkeypatch)
    # The blocks of the 32 x 36 x 20 volume that each run of the model returns.
    results = [
        # Four images in the middle of the series, most of it on the image 13.
        [np.s_[8:17, 9:20, 12:16], np.s_[8:20, 9:24, 13]],
        # A little beside it on the image 13, and much more on the image 3.
        [np.s_[20:24, 24:32, 13], np.s_[4:28, 4:32, 3]],
        # On every image; the run is for the image shown.
        [np.s_[20:26, 24:32, :]],
    ]

    def automatic(project, model, image, prompt, affine):
        mask = np.zeros(image.shape[:-1], np.uint8)
        for block in results.pop(0):
            mask[block] = model.label_ids[-1]
        return mask

    monkeypatch.setattr(ohif.services.models, "predict", automatic)
    viewer = open_viewer(ohif, project)
    # The series opens on its first image, in the range of its values: 0 to 100.
    assert viewer.evaluate(SHOWN) == {"index": 0, "window": [0, 100], "voxels": 0}
    viewer.get_by_role("combobox", name="Annotation model").select_option(label="VISTA3D")
    applied = viewer.get_by_role("log").get_by_text("Applied the editable proposal.", exact=False)

    def update(scope, count):
        """Run the model for the target label on the image shown or on the volume."""
        viewer.get_by_label("Update options").click()
        viewer.get_by_role("button", name=f"Update {scope}", exact=True).click()
        expect(applied).to_have_count(count, timeout=60000)

    viewer.get_by_role("button", name="Next target label").click()
    update("volume", 1)
    viewer.wait_for_function(f"() => ({SHOWN})().voxels > 0", timeout=30000)
    first = viewer.evaluate(SHOWN)
    # The image that holds the most of the result, 12 x 15 voxels of it, with the mask on it.
    assert first["index"] != 0 and first["voxels"] == 12 * 15
    assert viewer.evaluate(MASK_SHOWN) == [True]
    expect(viewer.locator(".monailabel-place")).to_have_count(1)
    viewer.screenshot(path=str(ohif.artifacts / "result-in-view.png"))

    # The next result changes the image shown too, so the person stays on it.
    viewer.get_by_role("button", name="Next target label").click()
    update("volume", 2)
    assert viewer.evaluate(SHOWN) == {**first, "voxels": 12 * 15 + 4 * 8}
    # So does a result for that image only.
    update("slice", 3)
    assert viewer.evaluate(SHOWN) == {**first, "voxels": 12 * 15 + 6 * 8}
    assert results == []


def test_first_label_names_the_segment_of_its_result(ohif, monkeypatch):
    """In a project without a label the first result brings the label's name and color."""
    from playwright.sync_api import expect
    from test_interactive_segmentation import queue

    ohif.services.presets.enabled = True
    project = ohif.client.post("/api/projects", {"name": "First look"})
    assert [label["id"] for label in project["labels"]] == [0]
    # A CT in Hounsfield units: air around a body with a bone in it.
    values = np.full((32, 36, 20), -1000, np.int16)
    values[4:28, 4:32, :] = 40
    values[14:18, 16:20, :] = 700
    asset = add_volume(ohif, project, "First CT.nii.gz", values=values)

    def automatic(project, model, image, prompt, affine):
        mask = np.zeros(image.shape[:-1], np.uint8)
        mask[8:17, 9:20, 12:16] = model.label_ids[-1]
        return mask

    monkeypatch.setattr(ohif.services.models, "predict", automatic)
    viewer = open_sample(ohif, asset, "annotation")
    # The soft-tissue window, centre 40 and width 400, not the file's range of -1000 to 700.
    assert viewer.evaluate(SHOWN) == {"index": 0, "window": [-160, 239], "voxels": 0}
    viewer.get_by_role("tab", name="Manual editing").click()
    titles = viewer.locator('[data-cy="data-row-title"]')
    expect(titles).to_have_count(1)
    # Segments come from the project's labels only.
    expect(viewer.get_by_role("button", name="Add Segment")).to_have_count(0)
    viewer.get_by_role("tab", name="Assistant").click()

    queue(ohif.stack, "annotate", targets=["spleen"], scope="full")
    ask(viewer, "annotate spleen over full volume")
    expect(viewer.get_by_role("log")).to_contain_text(
        "Applied the editable proposal.", timeout=60000
    )
    labels = ohif.client.get(f"/api/projects/{project['id']}")["labels"]
    assert [label["id"] for label in labels] == [0, 1]
    # The result is shown, and without a reload its segment is the new label.
    viewer.wait_for_function(f"() => ({SHOWN})().voxels > 0", timeout=30000)
    assert viewer.evaluate(SHOWN)["voxels"] == 9 * 11
    segment = """() => {
        const service = window.services.segmentationService;
        const mask = service.getSegmentations().find(
            (item) => item.segmentationId.startsWith('monailabel:')
        );
        const [viewport] = service.getViewportIdsWithSegmentation(mask.segmentationId);
        return {
            names: Object.values(mask.segments).map((item) => item.label),
            color: '#' + service.getSegmentColor(viewport, mask.segmentationId, 1)
                .slice(0, 3).map((part) => part.toString(16).padStart(2, '0')).join(''),
        };
    }"""
    assert viewer.evaluate(segment) == {"names": [labels[1]["name"]], "color": labels[1]["color"]}
    viewer.get_by_role("tab", name="Manual editing").click()
    expect(titles).to_have_text([labels[1]["name"]])
    viewer.screenshot(path=str(ohif.artifacts / "first-label-segment.png"))


def test_saved_mask_opens_while_the_series_loads(ohif, monkeypatch):
    """A review sample opens without an error while its images load, and is measured after."""
    from playwright.sync_api import expect

    project, _, _ = volume_project(ohif, monkeypatch)
    values = np.zeros((32, 36, 80), np.int16)
    values[8:24, 9:27, :] = 140
    asset = add_volume(ohif, project, "Long CT.nii.gz", values=values)
    submit_mask(ohif, asset)
    # A slow connection: after the first images, the rest of the series waits.
    asked, waiting = [], []

    def frame(route):
        asked.append(route)
        if len(asked) > 3 and waiting is not None:
            waiting.append(route)
        else:
            route.continue_()

    ohif.context.route("**/frames/**", frame)
    viewer = open_sample(ohif, asset, "review")
    notice = viewer.get_by_text("Something went wrong")
    # How many figures OHIF holds for the spleen.
    figures = """() => Object.keys(
        window.services.segmentationService.getSegmentations().find(
            (item) => item.segmentationId.startsWith('monailabel:')
        ).segments[1].cachedStats?.namedStats || {}
    ).length"""
    # OHIF measures a mask one second after it changed, and the saved one was just drawn.
    # Its notice of an error goes after a few seconds, so each look is a single one.
    for _ in range(5):
        viewer.wait_for_timeout(500)
        assert notice.count() == 0
    assert waiting and len(asked) < 80
    assert not ohif.errors
    # Figures of a part of the series would be wrong, so there are none yet.
    assert viewer.evaluate(figures) == 0

    held, waiting = waiting, None
    for route in held:
        route.continue_()
    viewer.wait_for_function(figures, timeout=30000)
    viewer.get_by_role("tab", name="Manual editing").click()
    viewer.locator('[data-cy="data-row"]').first.hover()
    card = viewer.locator("[data-radix-popper-content-wrapper]").filter(has_text="Voxel Count")
    # The whole spleen of 9 x 11 x 80 voxels, each 1.5 x 2 x 2.5 mm, over the image's 140.
    expect(card).to_contain_text(re.compile(r"Mean Value\s*140\b.*Voxel Count\s*7920\b", re.S))
    expect(card).to_contain_text(re.compile(r"Volume\s*59400 mm"))
    assert notice.count() == 0
    viewer.screenshot(path=str(ohif.artifacts / "measured-after-loading.png"))


def brush_stroke(viewer, across=0):
    """One stroke of OHIF's brush on the first label, `across` pixels right of the centre."""
    viewer.get_by_role("tab", name="Manual editing").click()
    viewer.locator('[data-cy="data-row"]').first.click()
    viewer.get_by_role("button", name="Brush").click()
    viewer.wait_for_timeout(300)
    bounds = viewer.locator("canvas").first.bounding_box()
    x, y = bounds["x"] + bounds["width"] / 2 + across, bounds["y"] + bounds["height"] / 2
    draw(viewer, [(x - 40, y - 30), (x + 20, y + 10)])
    viewer.get_by_role("tab", name="Assistant").click()


# The viewer counts a second when the person gave input within this many seconds before it.
IDLE = 30
# How long a sample stays open untouched in these checks, on the page's own clock.
AWAY = 900


def test_correction_time_of_a_review(ohif, monkeypatch):
    """A reviewer's time at work and edit count are stored with the corrected mask."""
    from playwright.sync_api import expect

    project, first, _ = volume_project(ohif, monkeypatch)
    second = add_volume(ohif, project, "Viewer CT 2.nii.gz", 102)
    for asset in (first, second):
        submit_mask(ohif, asset)
    totals = f"/api/projects/{project['id']}/corrections"
    # The page's clock is the test's, so that a quarter of an hour passes at once.
    ohif.context.clock.install()
    began = time.monotonic()
    viewer = open_sample(ohif, first, "review")
    saved = viewer.get_by_role("heading", name="Review submitted")

    # Two strokes with the sample left alone in between. The time at work is the first
    # stroke, the cut-off after it and the second stroke: not the time the sample was open.
    brush_stroke(viewer)
    viewer.clock.fast_forward(AWAY * 1000)
    brush_stroke(viewer, 30)
    viewer.get_by_role("button", name="Good and next", exact=True).click()
    shown(viewer, second)
    one = ohif.client.get(totals)
    assert (one["cases"], one["edits"]) == (1, 2)
    assert IDLE <= one["active_seconds"] <= IDLE + time.monotonic() - began < AWAY

    # The next sample starts at zero: one stroke, and five seconds that count.
    began = time.monotonic()
    brush_stroke(viewer)
    viewer.clock.fast_forward(5000)
    sent = time.monotonic()
    viewer.get_by_role("button", name="Good with corrections", exact=True).click()
    expect(saved).to_be_visible(timeout=30000)
    viewer.get_by_role("button", name="Keep working").click()
    two = ohif.client.get(totals)
    assert (two["cases"], two["edits"]) == (2, 3)
    spent = two["active_seconds"] - one["active_seconds"]
    assert 5 <= spent <= 5 + time.monotonic() - began < IDLE

    # A saved mask starts both numbers again. The server adds what a later correction
    # of the same sample took to what it holds: one more stroke, not two, and the time
    # since the mask was saved, with the part of a second that was left over.
    brush_stroke(viewer, 30)
    viewer.get_by_role("button", name="Good with corrections", exact=True).click()
    expect(saved).to_be_visible(timeout=30000)
    three = ohif.client.get(totals)
    assert (three["cases"], three["edits"]) == (2, 4)
    assert 0 <= three["active_seconds"] - two["active_seconds"] <= time.monotonic() - sent + 1


def test_correction_time_of_an_annotation(ohif, monkeypatch):
    """An annotator's time and edits go with each submission and start again on the next sample."""
    from playwright.sync_api import expect

    project, first, _ = volume_project(ohif, monkeypatch)
    second = add_volume(ohif, project, "Viewer CT 2.nii.gz", 102)

    def stored(asset):
        """The edits and the seconds kept with the latest revision of a sample."""
        latest = ohif.client.get(f"/api/assets/{asset['id']}")["annotation_id"]
        return [
            (item.edits, item.active_seconds)
            for item in ohif.services.store.list(Correction, project["id"])
            if item.annotation_id == latest
        ]

    ohif.context.clock.install()
    began = time.monotonic()
    viewer = open_sample(ohif, first, "annotation")
    # A model update that is applied to the mask, then a stroke of the person's own.
    propose(viewer, 1)
    brush_stroke(viewer)
    viewer.clock.fast_forward(AWAY * 1000)
    viewer.get_by_role("button", name="Submit and next", exact=True).click()
    shown(viewer, second)
    [(edits, seconds)] = stored(first)
    assert edits == 2
    assert IDLE <= seconds <= IDLE + time.monotonic() - began < AWAY

    # The next sample starts at zero. What the assistant changes for the person is an
    # edit each: a model update, a clear and its undo, and five seconds that count.
    began = time.monotonic()
    propose(viewer, 1)
    for text, answer in (
        ("Clear segments", "Cleared the requested annotation"),
        ("Undo that.", "Restored the previous mask."),
    ):
        viewer.get_by_role("textbox", name="Annotation prompt").fill(text)
        viewer.get_by_role("button", name="Send prompt", exact=True).click()
        expect(viewer.get_by_role("log")).to_contain_text(answer, timeout=30000)
    viewer.clock.fast_forward(5000)
    submit = viewer.get_by_role("button", name="Submit for review", exact=True)
    submitted = viewer.get_by_role("heading", name="Annotation submitted")
    sent = time.monotonic()
    submit.click()
    expect(submitted).to_be_visible(timeout=30000)
    [(edits, seconds)] = stored(second)
    assert edits == 3
    assert 5 <= seconds <= 5 + time.monotonic() - began < IDLE

    # A saved submission starts both numbers again, and a model update that leaves the
    # mask as it was is no edit of it. The time is the time since the submission, with
    # the part of a second that was left over.
    viewer.get_by_role("button", name="Keep working").click()
    viewer.get_by_role("button", name="Update", exact=True).click()
    expect(
        viewer.get_by_role("log").get_by_text("Applied the editable proposal.", exact=False)
    ).to_have_count(2, timeout=60000)
    submit.click()
    expect(submitted).to_be_visible(timeout=30000)
    assert ohif.client.get(f"/api/assets/{second['id']}")["revision"] == 2
    [(edits, seconds)] = stored(second)
    assert edits == 0
    assert seconds <= time.monotonic() - sent + 1


def test_correction_time_and_proposal_of_a_restored_draft(ohif, monkeypatch):
    """A draft brings its time, its edits and the model's proposal into another browser."""
    from playwright.sync_api import expect

    project, first, _ = volume_project(ohif, monkeypatch)
    second = add_volume(ohif, project, "Viewer CT 2.nii.gz", 102)
    store = ohif.services.store

    def drafted(asset, edits):
        """The annotator's draft of a sample once the viewer saved it with this many edits."""
        slot = f"/api/assets/{asset['id']}/mask-draft?mode=annotation"
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            draft = ohif.client.get(slot)["draft"]
            if draft and draft["edits"] == edits:
                return draft
            time.sleep(0.2)
        raise AssertionError(f"The draft was not saved with {edits} edits: {draft}")

    def stored(asset):
        """The correction record of the latest revision of a sample."""
        latest = ohif.client.get(f"/api/assets/{asset['id']}")["annotation_id"]
        (record,) = [
            item for item in store.list(Correction, project["id"]) if item.annotation_id == latest
        ]
        return record

    # A second browser shares nothing with the first: what it knows of a draft is the server's.
    context = ohif.context.browser.new_context(viewport={"width": 1600, "height": 1050})
    context.on("page", lambda p: p.on("pageerror", lambda e: ohif.errors.append(str(e))))
    other = SimpleNamespace(**{**vars(ohif), "context": context})
    for browser in (ohif.context, context):
        browser.clock.install()

    def opened(browser, asset):
        """A tab of this browser on the sample. The first tab of a browser signs in."""
        if not browser.context.cookies():
            return open_sample(browser, asset, "annotation")
        job = ohif.client.post(f"/api/assets/{asset['id']}/viewer?name=ohif&mode=annotation")
        viewer = browser.context.new_page()
        viewer.goto(ohif.stack.url + ohif.client.wait(job["id"])["url"])
        shown(viewer, asset)
        return viewer

    def restored(asset):
        """Open a sample in the second browser, restore its draft and submit it."""
        began = time.monotonic()
        viewer = opened(other, asset)
        viewer.get_by_role("button", name="Restore draft").click()
        expect(viewer.get_by_role("status").filter(has_text="Restored your draft.")).to_be_visible()
        # One more stroke and five seconds that count, on top of what the draft brought.
        brush_stroke(viewer, 60)
        viewer.clock.fast_forward(5000)
        viewer.get_by_role("button", name="Submit for review", exact=True).click()
        expect(viewer.get_by_role("heading", name="Annotation submitted")).to_be_visible(
            timeout=30000
        )
        viewer.screenshot(path=str(ohif.artifacts / f"restored-{asset['name']}.png"))
        viewer.close()
        return time.monotonic() - began

    # A model update, a stroke, a quarter of an hour away and another stroke. The draft
    # is saved after each change with what the viewer had measured by then.
    viewer = opened(ohif, first)
    propose(viewer, 1)
    brush_stroke(viewer)
    viewer.clock.fast_forward(AWAY * 1000)
    brush_stroke(viewer, 30)
    held = drafted(first, 3)
    assert IDLE <= held["active_seconds"] < AWAY
    proposal = store.get(Proposal, held["proposal_id"])
    assert (proposal.asset_id, proposal.status) == (first["id"], "pending")
    viewer.close()

    spent = restored(first)
    record = stored(first)
    # The revision has the time and the edits of both browsers, and is linked to the model.
    assert record.edits == 4
    assert 5 <= record.active_seconds - held["active_seconds"] <= 5 + spent
    assert (record.proposal_id, [record.model_id]) == (proposal.id, proposal.model_ids)
    assert record.changes
    assert store.get(Proposal, proposal.id).status == "accepted"

    # The same on another sample, whose proposal is rejected while the draft waits. The
    # mask is submitted all the same, with its time, as one that no model made.
    viewer = opened(ohif, second)
    propose(viewer, 1)
    brush_stroke(viewer)
    held = drafted(second, 2)
    viewer.close()
    ohif.client.post(f"/api/proposals/{held['proposal_id']}/reject")
    spent = restored(second)
    record = stored(second)
    assert record.edits == 3
    assert 5 <= record.active_seconds - held["active_seconds"] <= 5 + spent
    assert (record.proposal_id, record.model_id, record.changes) == (None, None, {})
    assert store.get(Proposal, held["proposal_id"]).status == "rejected"
    context.close()


def test_review_aids(ohif, monkeypatch):
    """What changed, the model's mask, structure coverage and pins, in a review session."""
    from PIL import Image
    from playwright.sync_api import expect

    gate = threading.Event()
    gate.set()
    project, asset, runs = volume_project(ohif, monkeypatch, gate)
    shape = asset["spatial_shape"]
    sample = f"/api/assets/{asset['id']}"

    def grid(path):
        return np.frombuffer(ohif.client.http.get(path).content, np.uint8).reshape(shape)

    def parts(viewer):
        aids = viewer.locator("details.monailabel-aids")
        return SimpleNamespace(
            aids=aids,
            status=viewer.locator(".monailabel-aids-status"),
            changed=aids.get_by_role("region", name="What changed"),
            model=aids.get_by_role("region", name="Compare with the model"),
            structures=aids.get_by_role("region", name="Labels"),
            pins=aids.get_by_role("region", name="Pins"),
            log=viewer.get_by_role("log"),
        )

    def states(**found):
        """The structure list, in project order."""
        return [f"{name} · {found.get(name, 'Uninspected')}" for name in names.values()]

    def picture(viewer):
        shot = Image.open(io.BytesIO(viewer.locator("canvas").first.screenshot()))
        return np.asarray(shot.convert("RGB")).astype(int)

    def differing(a, b):
        """How many pixels of two pictures of the image differ clearly."""
        return int((np.abs(a - b).max(axis=2) > 40).sum())

    layers = """() => window.services.segmentationService.getSegmentations().map((item) => [
        item.segmentationId.split(':')[0], item.label,
        Object.values(item.segments).every((segment) => segment.locked),
    ]).sort()"""
    active = """() => {
        const service = window.services.segmentationService;
        const viewport = window.services.viewportGridService.getActiveViewportId();
        return service.getActiveSegmentation(viewport).segmentationId.split(':')[0];
    }"""
    editable = ["monailabel", "MONAI Label", False]
    comparison = ["monailabel-compare", "Comparison (read-only)", True]

    def watch(viewer):
        """What a tab asks the server for the review aids from now on."""
        asked = []
        viewer.on(
            "request",
            lambda r: (
                asked.append(r.url)
                if re.search(r"/(changes|model-masks|coverage|pins)(\?|$)", r.url)
                else None
            ),
        )
        return asked

    viewer = open_viewer(ohif, project)
    asked, proposals = watch(viewer), []
    viewer.on(
        "response",
        lambda r: proposals.append(r.json()) if re.search(r"/api/proposals/\w+$", r.url) else None,
    )
    propose(viewer, 1)
    origin = proposals[-1]
    # The fixture model brought its own structure into the project.
    names = {
        item["id"]: item["name"]
        for item in ohif.client.get(f"/api/projects/{project['id']}")["labels"]
        if item["id"]
    }
    first = origin["label_ids"][-1]
    other, empty = [number for number in names if number != first][:2]
    ui = parts(viewer)

    # An annotation session has no review aids: nothing is read for them and no model
    # runs because the panel is open.
    viewer.wait_for_timeout(500)
    ran = len(runs)
    assert not asked
    expect(ui.aids).to_have_count(0)

    # Review mode on a sample with nothing submitted, which only its address opens. The
    # section is closed until the person opens it, and opening it only reads.
    blank = ohif.context.new_page()
    read = watch(blank)
    blank.goto(viewer.url.replace("mode=annotation", "mode=review"))
    shown(blank, asset)
    early = parts(blank)
    blank.wait_for_timeout(500)
    assert not read
    early.aids.locator("summary").click()
    expect(early.changed).to_contain_text("Nothing is submitted for this sample yet.")
    expect(early.model).to_contain_text("No model mask is stored for this sample.")
    expect(early.structures.get_by_role("listitem")).to_contain_text(states())
    expect(early.pins).to_contain_text("No open pins.")
    expect(early.structures.get_by_role("button", name="Good with coverage")).to_be_disabled()
    assert read and len(runs) == ran
    blank.close()

    # The annotator submits the mask the model's proposal became, for every structure
    # of the project. Submitted, the sample still has no review aids for its annotator.
    viewer.get_by_role("button", name="Submit for review", exact=True).click()
    expect(viewer.get_by_role("heading", name="Annotation submitted")).to_be_visible(timeout=30000)
    viewer.get_by_role("button", name="Keep working").click()
    saved = ohif.client.get(sample + "/annotations")
    assert [
        (item["revision"], item["proposal_id"], sorted(item["covered_labels"])) for item in saved
    ] == [(1, origin["id"], sorted([0, *names]))]
    # The submission sends the person's edit count as well: one applied model update.
    assert [item.edits for item in ohif.services.store.list(Correction, project["id"])] == [1]
    before = grid(f"/api/annotations/{saved[0]['id']}/mask.bin")
    # The proposal was applied to the slice shown.
    held = np.argwhere(before == first)
    k0 = int(held[0][2])
    assert len(held) == 9 * 11 and set(held[:, 2]) == {k0} and k0 + 8 <= shape[2]
    assert not before[before != first].any()
    expect(ui.aids).to_have_count(0)
    assert not asked and len(runs) == ran
    viewer.close()

    # A reviewer opens the first revision: again nothing is read before the section is
    # opened. Every structure was covered, so those the mask has none of are absent.
    viewer = open_tab(ohif, asset, "review")
    ui, asked = parts(viewer), watch(viewer)
    viewer.wait_for_timeout(500)
    assert not asked
    ui.aids.locator("summary").click()
    expect(ui.changed).to_contain_text("This is the first submitted revision.")
    expect(ui.structures.get_by_role("listitem")).to_contain_text(
        states(
            **{
                names[first]: "Present",
                names[other]: "Confirmed absent",
                names[empty]: "Confirmed absent",
            }
        )
    )
    viewer.screenshot(path=str(ohif.artifacts / "aids-coverage.png"))

    # The mask this revision started from is a read-only outline in a layer of its
    # own; the tools stay on the mask that is edited.
    started = ui.model.get_by_role("button", name="Started from VISTA3D")
    expect(started).to_have_attribute("aria-pressed", "false")
    started.click()
    expect(started).to_have_attribute("aria-pressed", "true")
    expect(ui.model).to_contain_text("Against the model mask shown: nothing differs.")
    assert viewer.evaluate(layers) == [editable, comparison]
    assert viewer.evaluate(active) == "monailabel"

    # Only Run for comparison starts a model. Its prediction is listed and shown,
    # in place of the other comparison.
    ui.model.get_by_label("Model to compare with").select_option(label="VISTA3D")
    ui.model.get_by_role("button", name="Run for comparison").click()
    expect(ui.status).to_have_text("Showing the comparison with VISTA3D.", timeout=60000)
    assert len(runs) == ran + 1
    prediction = ui.model.get_by_role("button", name=re.compile(r"^VISTA3D · \d{4}-"))
    expect(prediction).to_have_attribute("aria-pressed", "true")
    expect(started).to_have_attribute("aria-pressed", "false")
    expect(ui.model.get_by_role("listitem").filter(has_text="removed")).to_have_text(
        [f"{names[first]}: 0 added, 1,881 removed"]
    )
    expect(ui.model.get_by_role("list", name="Changed slices").get_by_role("button")).to_have_count(
        19
    )
    assert viewer.evaluate(layers) == [editable, comparison]
    viewer.screenshot(path=str(ohif.artifacts / "aids-model.png"))
    # A comparison is not an edit: no draft is saved for it.
    viewer.wait_for_timeout(2500)
    assert ohif.client.get(sample + "/mask-draft?mode=review")["draft"] is None
    assert ohif.client.get(sample + "/mask-draft?mode=annotation")["draft"] is None
    # A comparison is shown only while the section is open. One that finishes after
    # the section was closed is kept, and listed when the section is opened again:
    # the newest comparison of a model, in place of that model's earlier one.
    earlier = ohif.client.get(sample + "/model-masks")["predictions"]
    before_closing = len(asked)
    gate.clear()
    ui.model.get_by_role("button", name="Run for comparison").click()
    expect(viewer.get_by_role("button", name="Cancel job")).to_be_visible()
    ui.aids.locator("summary").click()
    viewer.wait_for_function(
        "() => window.services.segmentationService.getSegmentations().length === 1"
    )
    gate.set()
    expect(viewer.get_by_role("button", name="Cancel job")).to_have_count(0, timeout=60000)
    assert viewer.evaluate(layers) == [editable]
    ui.aids.locator("summary").click()
    expect(prediction).to_have_count(1)
    kept = ohif.client.get(sample + "/model-masks")["predictions"]
    assert len(earlier) == len(kept) == 1
    assert earlier[0]["proposal_id"] != kept[0]["proposal_id"]
    expect(ui.model.get_by_role("button", pressed=True)).to_have_count(0)
    assert len(asked) > before_closing and len(runs) == ran + 2
    viewer.close()

    # A second revision: part of the first structure leaves its slice, the structure
    # appears three slices on, and another structure appears on two slices further on.
    now = before.copy()
    now[8:11, 9:20, k0] = 0
    now[8:17, 9:20, k0 + 3] = first
    now[20:24, 22:30, k0 + 6 : k0 + 8] = other
    response = ohif.client.http.post(
        sample + "/review-mask",
        params={"base_revision": 1, "covered_labels": [0, first, other]},
        content=now.tobytes(),
        headers={"Content-Type": "application/octet-stream"},
    )
    response.raise_for_status()

    # The browser is signed in already: the review opens as it does from the page.
    viewer = open_tab(ohif, asset, "review")
    ui = parts(viewer)
    position = viewer.get_by_text(re.compile(r"^I:\s*\d+\s*\(\d+/20\)$"))
    ui.aids.locator("summary").click()

    # What changed since the earlier revision, per label, with the changed slices.
    expect(ui.changed).to_contain_text("Since revision 1:")
    # The open section scrolls inside the panel, which stays where OHIF put it.
    tab = viewer.get_by_role("tab", name="Assistant", exact=True)
    top = tab.bounding_box()["y"]
    following = viewer.get_by_role("button", name="Next sample", exact=True)
    following.scroll_into_view_if_needed()
    box = following.bounding_box()
    assert box["y"] + box["height"] <= viewer.viewport_size["height"]
    assert tab.bounding_box()["y"] == top
    expect(ui.changed.get_by_role("listitem").filter(has_text="removed")).to_have_text(
        [
            line
            for _, line in sorted(
                [
                    (first, f"{names[first]}: 99 added, 33 removed"),
                    (other, f"{names[other]}: 64 added, 0 removed"),
                ]
            )
        ]
    )
    slices = ui.changed.get_by_role("list", name="Changed slices")
    places = slices.get_by_role("button")
    expect(places).to_have_count(4)
    # A list this short is shown whole, with no scrolling of its own.
    assert slices.evaluate("(list) => list.scrollHeight <= list.clientHeight")
    assert sorted(places.all_inner_texts()) == sorted(
        [
            f"Slice {k0 + 1} · {names[first]} +0 −33",
            f"Slice {k0 + 4} · {names[first]} +99 −0",
            f"Slice {k0 + 7} · {names[other]} +32 −0",
            f"Slice {k0 + 8} · {names[other]} +32 −0",
        ]
    )
    ui.changed.get_by_role("button", name=f"Slice {k0 + 4} · {names[first]} +99 −0").click()
    expect(position).to_contain_text(f"({k0 + 4}/20)")
    expect(ui.status).to_contain_text(f"Showing Slice {k0 + 4} · I ")
    # The place is marked in the image.
    mark = viewer.locator(".monailabel-place")
    expect(mark).to_have_count(1)
    image, ring = viewer.locator("canvas").first.bounding_box(), mark.bounding_box()
    assert image["x"] < ring["x"] < image["x"] + image["width"]
    assert image["y"] < ring["y"] < image["y"] + image["height"]
    viewer.screenshot(path=str(ohif.artifacts / "aids-changed.png"))
    # The mark goes when another slice is shown.
    viewer.mouse.move(image["x"] + 60, image["y"] + 60)
    viewer.mouse.wheel(0, 120)
    expect(position).not_to_contain_text(f"({k0 + 4}/20)")
    expect(mark).to_have_count(0, timeout=2000)

    # The earlier revision is switched on and off as a read-only outline.
    ui.changed.get_by_role("button", name=f"Slice {k0 + 1} · {names[first]} +0 −33").click()
    expect(position).to_contain_text(f"({k0 + 1}/20)")
    # Left alone, the mark of a jump goes away by itself.
    expect(mark).to_have_count(1)
    expect(mark).to_have_count(0, timeout=10000)
    earlier = ui.changed.get_by_role("button", name="Show revision 1")
    expect(earlier).to_have_attribute("aria-pressed", "false")
    plain = picture(viewer)
    earlier.click()
    expect(earlier).to_have_attribute("aria-pressed", "true")
    assert viewer.evaluate(layers) == [editable, comparison]
    assert viewer.evaluate(active) == "monailabel"
    viewer.wait_for_timeout(500)
    assert differing(picture(viewer), plain) > 200
    viewer.screenshot(path=str(ohif.artifacts / "aids-earlier.png"))
    earlier.click()
    expect(earlier).to_have_attribute("aria-pressed", "false")
    assert viewer.evaluate(layers) == [editable]
    viewer.wait_for_timeout(500)
    assert differing(picture(viewer), plain) < 20
    earlier.click()
    expect(earlier).to_have_attribute("aria-pressed", "true")
    # The viewer's own segment list cannot make the comparison the mask that is edited.
    viewer.get_by_role("tab", name="Manual editing").click()
    viewer.locator('[data-cy="segmentation-select-Labelmap"]').click()
    viewer.get_by_role("option", name="Comparison (read-only)").click()
    viewer.get_by_role("tab", name="Assistant").click()
    expect(ui.status).to_have_text(
        "The comparison is read-only. The tools stay on the MONAI Label mask."
    )
    assert viewer.evaluate(active) == "monailabel"
    assert viewer.evaluate(layers) == [editable, comparison]

    # Structures: the state of the saved revision, and a jump to each one that the
    # mask in the viewer holds.
    expect(ui.structures.get_by_role("listitem")).to_contain_text(
        states(**{names[first]: "Present", names[other]: "Present"})
    )
    ui.structures.get_by_role("button", name=f"Go to {names[empty]}").click()
    expect(ui.status).to_have_text(f"The mask in this viewer has no {names[empty]}.")
    ui.structures.get_by_role("button", name=f"Go to {names[other]}").click()
    expect(position).to_contain_text(re.compile(rf"\(({k0 + 7}|{k0 + 8})/20\)"))

    # Pins: at a place chosen in the image, or at the centre of the slice shown.
    # Choosing the place takes the click before the active tool sees it.
    expect(ui.pins).to_contain_text("No open pins.")
    add = ui.pins.get_by_role("button", name="Add pin")
    expect(add).to_be_disabled()
    ui.pins.get_by_label("Pin comment").fill("Check the lower edge.")
    viewer.evaluate(
        """() => {
            const services = window.services;
            const viewport = services.cornerstoneViewportService.getCornerstoneViewport(
                services.viewportGridService.getActiveViewportId()
            );
            window.toolClicks = 0;
            // Where the viewer's tools listen for the mouse.
            viewport.element.addEventListener('mousedown', () => window.toolClicks++);
        }"""
    )
    choose = ui.pins.get_by_role("button", name="Choose in image")
    choose.click()
    expect(choose).to_have_attribute("aria-pressed", "true")
    x, y = image["x"] + image["width"] / 2, image["y"] + image["height"] / 2
    viewer.mouse.click(x + 40, y)
    expect(choose).to_have_attribute("aria-pressed", "false")
    expect(ui.status).to_contain_text("Pin place: Slice")
    assert viewer.evaluate("window.toolClicks") == 0
    add.click()
    expect(ui.pins.get_by_role("listitem")).to_have_count(1)
    expect(ui.pins.get_by_role("listitem")).to_contain_text("Check the lower edge.")
    stored = ohif.client.get(f"/api/projects/{project['id']}/pins")
    assert [(pin["message"], pin["base_revision"]) for pin in stored] == [
        ("Check the lower edge.", 2)
    ]
    chosen = stored[0]["position"]
    ui.pins.get_by_label("Pin comment").fill("Centre of this slice.")
    ui.pins.get_by_label("Request help").check()
    add.click()
    expect(ui.pins.get_by_role("listitem")).to_have_count(2)
    expect(ui.pins.get_by_role("listitem").last).to_contain_text(
        "Help requested · Centre of this slice."
    )
    expect(ui.pins.get_by_label("Request help")).not_to_be_checked()
    asking = ohif.client.get(f"/api/projects/{project['id']}/pins")[-1]
    centre = asking["position"]
    assert asking["help_requested"]
    assert centre[2] == chosen[2] and centre[1] == chosen[1] and centre[0] != chosen[0]
    # The same click without choosing a place goes to the tools.
    viewer.mouse.click(x + 40, y)
    assert viewer.evaluate("window.toolClicks") == 1
    ui.changed.get_by_role("button", name=f"Slice {k0 + 4} · {names[first]} +99 −0").click()
    expect(position).to_contain_text(f"({k0 + 4}/20)")
    ui.pins.get_by_role("button", name="Go to pin: Check the lower edge.").click()
    expect(position).to_contain_text(f"({chosen[2] + 1}/20)")
    ui.pins.get_by_role("button", name="Resolve pin: Centre of this slice.").click()
    expect(ui.pins.get_by_role("listitem")).to_have_count(1)
    assert [
        bool(pin["resolved_by"]) for pin in ohif.client.get(f"/api/projects/{project['id']}/pins")
    ] == [False, True]
    viewer.screenshot(path=str(ohif.artifacts / "aids-pins.png"))

    # With the earlier revision shown, Good with coverage accepts exactly the
    # submitted mask: a comparison is never saved, submitted or drafted.
    assert viewer.evaluate(layers) == [editable, comparison]
    assert ohif.client.get(sample + "/mask-draft?mode=review")["draft"] is None
    record = ui.structures.get_by_role("button", name="Good with coverage")
    expect(record).to_be_disabled()
    sent = []
    viewer.on(
        "request",
        lambda r: (
            sent.append(json.loads(r.headers["x-edit"])) if r.url.endswith("/inspections") else None
        ),
    )
    # An answer the mask contradicts is named before anything is sent.
    ui.structures.get_by_label(f"Coverage of {names[first]}").select_option("present")
    ui.structures.get_by_label(f"Coverage of {names[other]}").select_option("present")
    ui.structures.get_by_label(f"Coverage of {names[empty]}").select_option("present")
    record.click()
    expect(
        ui.log.get_by_text(f"{names[empty]} is marked present, but the mask has none of it.")
    ).to_be_visible()
    assert not sent and ohif.client.get(f"/api/projects/{project['id']}/decisions") == []
    assert ohif.client.get(sample)["revision"] == 2
    ui.structures.get_by_label(f"Coverage of {names[empty]}").select_option("uncertain")
    record.click()
    expect(viewer.get_by_role("heading", name="Review submitted")).to_be_visible(timeout=30000)
    viewer.get_by_role("button", name="Keep working").click()
    # The coverage form states the reviewer's time and edit count as well: no edit here.
    assert [(edit["accept"], edit["edits"]) for edit in sent] == [(True, 0)]
    assert sent[0]["active_seconds"] >= 0
    latest = ohif.client.get(sample)
    assert np.array_equal(grid(f"/api/annotations/{latest['annotation_id']}/mask.bin"), now)
    decisions = ohif.client.get(f"/api/projects/{project['id']}/decisions")
    assert [(item["verdict"], item["annotation_id"]) for item in decisions] == [
        ("accepted", latest["annotation_id"])
    ]
    expect(ui.structures.get_by_role("listitem")).to_contain_text(
        states(**{names[first]: "Present", names[other]: "Present", names[empty]: "Uncertain"})
    )
    viewer.screenshot(path=str(ohif.artifacts / "aids-accepted.png"))
    viewer.close()

    # An account that may not review reads the same aids in a review session and may
    # pin a place, but is offered no decision: not Good, and not Good with coverage.
    viewer = open_tab(
        ohif,
        asset,
        "review",
        lambda tab: tab.route(
            "**/api/projects/*/permissions",
            lambda route: route.fulfill(
                json={
                    "roles": ["annotator"],
                    "cancellable_annotation_jobs": [],
                    "own_submissions": [],
                }
            ),
        ),
    )
    ui = parts(viewer)
    expect(viewer.locator("details.monailabel-review")).to_have_count(0)
    ui.aids.locator("summary").click()
    expect(ui.structures.get_by_role("listitem")).to_have_count(len(names))
    expect(ui.structures.get_by_role("combobox")).to_have_count(0)
    expect(ui.structures.get_by_role("button", name="Good with coverage")).to_have_count(0)
    expect(ui.pins.get_by_role("listitem")).to_contain_text(["earlier revision"])
    expect(ui.pins.get_by_label("Pin comment")).to_be_visible()


def test_model_and_label_menus(ohif, monkeypatch):
    """A trained model is listed once with its versions, and the named label shows its color."""
    from playwright.sync_api import expect

    from monailabel.core.colors import anatomy_color
    from monailabel.core.models import ModelRecord

    project, asset, runs = volume_project(ohif, monkeypatch)

    def predict(project, model, image, prompt, affine):
        # A model that is not interactive annotates the slice in view, or the volume.
        runs.append(model.name)
        mask = np.zeros(image.shape[:-1], np.uint8)
        mask[8:17, 9:20] = 1
        return mask

    monkeypatch.setattr(ohif.services.models, "predict", predict)
    # One trained model, trained twice. The model is listed under the name of its newest version.
    first, newest = (
        ModelRecord(
            project_id=project["id"],
            name=name,
            provider="pixel-gaussian",
            label_ids=[0, 1, 2],
            learner_id="spleen-setup",
            state_key="checkpoint",
        )
        for name in ("Spleen U-Net first", "Spleen U-Net")
    )
    with ohif.services.store.transaction() as session:
        session.insert(first)
        session.insert(newest)
    viewer = open_viewer(ohif, project)
    models = viewer.get_by_role("combobox", name="Annotation model")
    version = viewer.get_by_role("combobox", name="Model version")
    target = viewer.get_by_label("Target label", exact=True)
    dot = viewer.locator(".monailabel-target .monailabel-label-dot rect")
    assert models.locator("option", has_text="Spleen U-Net").all_inner_texts() == ["Spleen U-Net"]

    # A model with one version has no Version menu.
    models.select_option(label="VISTA3D")
    expect(version).to_have_count(0)
    # The model stands for its newest version until Version chooses another.
    models.select_option(label="Spleen U-Net")
    expect(models).to_have_value(newest.id)
    expect(version).to_have_value(newest.id)
    days = version.locator("option").all_inner_texts()
    assert [text.split(" · ")[0] for text in days] == ["v2", "v1"]
    assert all(re.fullmatch(r"v\d · \d{1,2} [A-Z][a-z]{2} \d{4}", text) for text in days), days
    viewer.screenshot(path=str(ohif.artifacts / "model-version.png"))
    version.select_option(first.id)
    expect(models).to_have_value(first.id)
    expect(models.locator("option:checked")).to_have_text("Spleen U-Net")
    # The chosen version is the model that annotates.
    target.fill("spleen")
    viewer.get_by_role("button", name="Update", exact=True).click()
    expect(
        viewer.get_by_role("log").get_by_text("Applied the editable proposal.", exact=False)
    ).to_have_count(1, timeout=60000)
    assert runs == ["Spleen U-Net first"]
    # It stays chosen while another model is.
    models.select_option(label="VISTA3D")
    models.select_option(label="Spleen U-Net")
    expect(version).to_have_value(first.id)

    # Beside Target label: the color of the project's label, whatever the case it is typed in.
    labels = {
        label["name"]: label["color"]
        for label in ohif.client.get(f"/api/projects/{project['id']}")["labels"]
    }
    expect(dot).to_have_attribute("fill", labels["Spleen"])
    target.fill("Liver")
    expect(dot).to_have_attribute("fill", labels["Liver"])
    # A name that only the model has: the standard color it gets when it becomes a label.
    models.select_option(label="VISTA3D")
    name = next(
        option
        for option in viewer.locator("#monailabel-interaction-labels option").evaluate_all(
            "(options) => options.map((option) => option.value)"
        )
        if "kidney" in option.lower()
    )
    target.fill(name.upper())
    expect(dot).to_have_attribute("fill", anatomy_color(name))
    viewer.screenshot(path=str(ohif.artifacts / "target-label.png"))
    # A name that is neither has no color.
    target.fill("Unnamed thing")
    expect(dot).to_have_count(0)


def test_first_request_names_the_model_the_menu_shows(ohif, monkeypatch):
    """A request before the person touches Model carries the model the menu shows."""
    from playwright.sync_api import expect

    from monailabel.core.models import ModelRecord, Project

    def first_request(viewer, route, act):
        """What the panel sends to `route` for `act`; the test answers in the server's place."""
        answer = {"message": "Stopped by the test.", "conversation_id": "c", "data": {}}
        viewer.route(f"**/{route}", lambda request: request.fulfill(json=answer))
        with viewer.expect_request(lambda r: r.url.endswith("/" + route)) as sent:
            act()
        viewer.unroute(f"**/{route}")
        return sent.value.post_data_json["context"]

    # A project whose default is a hosted model: the menu shows it, and the first prompt names
    # it, so the server takes it for the person's choice and not for a default nobody chose.
    project, asset, runs = volume_project(ohif, monkeypatch)
    prefix = f"/api/projects/{project['id']}"
    hosted = ModelRecord(
        project_id=project["id"],
        name="Hosted vision",
        provider="openai-chat-polygons",
        label_ids=[0],
        config={"url": "http://127.0.0.1:9/v1", "model": "none"},
    )
    with ohif.services.store.transaction() as session:
        session.insert(hosted)
    ohif.client.request(
        "PUT",
        prefix + "/annotation-model",
        {"model_id": hosted.id, "base_version": ohif.client.get(prefix)["version"]},
    )
    viewer = open_viewer(ohif, project)
    models = viewer.get_by_role("combobox", name="Annotation model")
    expect(models.locator("option:checked")).to_have_text("Hosted vision")
    prompt = viewer.get_by_role("textbox", name="Annotation prompt")
    prompt.fill("Annotate spleen on this slice")
    send = viewer.get_by_role("button", name="Send prompt", exact=True)
    assert first_request(viewer, "assistant", send.click)["model_id"] == hosted.id
    viewer.close()

    # A project without a default: the menu shows its first model, and Update names that one.
    other, sample, _ = volume_project(ohif, monkeypatch)
    with ohif.services.store.transaction() as session:
        current = session.get(Project, other["id"])
        session.update(current.model_copy(update={"annotation_model_id": None, "defaults": {}}))
    listed = ohif.client.get(f"/api/projects/{other['id']}/models")
    viewer = open_tab(ohif, sample, "annotation")
    models = viewer.get_by_role("combobox", name="Annotation model")
    expect(models.locator("option:checked")).to_have_text(listed[0]["name"])
    expect(models).to_have_value(listed[0]["id"])
    viewer.get_by_label("Target label", exact=True).fill("spleen")
    update = viewer.get_by_role("button", name="Update", exact=True)
    assert first_request(viewer, "spatial-inference", update.click)["model_id"] == listed[0]["id"]
    assert runs == []


def test_panel_layout(ohif, monkeypatch):
    """On a laptop screen the actions keep their places and one part of the panel scrolls."""
    from PIL import Image
    from playwright.sync_api import expect

    gate = threading.Event()
    gate.set()
    project, asset, runs = volume_project(ohif, monkeypatch, gate)
    other = add_volume(ohif, project, "Second CT.nii.gz", level=120)
    sample = f"/api/assets/{asset['id']}"
    # A 1920 x 1080 screen at a scale of 125%.
    size = {"width": 1536, "height": 864}

    def places(viewer, names):
        """Where each named control is, after checking that the panel shows all of it."""
        frame = viewer.locator(".monailabel-assistant").bounding_box()
        assert frame["y"] + frame["height"] <= size["height"]
        found = {}
        for name in names:
            role = "textbox" if name == "Annotation prompt" else "button"
            box = viewer.get_by_role(role, name=name, exact=True).bounding_box()
            assert frame["y"] <= box["y"], name
            assert box["y"] + box["height"] <= frame["y"] + frame["height"], name
            assert frame["x"] <= box["x"], name
            assert box["x"] + box["width"] <= frame["x"] + frame["width"], name
            found[name] = [round(box[edge]) for edge in ("x", "y", "width", "height")]
        return found

    # What can be scrolled in the panel right now; the prompt box is a field of its own.
    scrolling = """() => {
        const panel = document.querySelector('.monailabel-assistant');
        return [panel, ...panel.querySelectorAll('*')].filter((item) =>
            item.tagName !== 'TEXTAREA' && /auto|scroll/.test(getComputedStyle(item).overflowY)
            && item.scrollHeight > item.clientHeight
        ).map((item) => item.className || item.getAttribute('role'));
    }"""
    ground, thumb = np.array([12, 20, 34]), np.array([71, 85, 105])

    def dark(scroller):
        """The scrollbar of `scroller` as it is drawn: a dark thumb and nothing else."""
        scroller.page.mouse.move(5, 5)  # a thumb under the pointer is lit
        whole, room = scroller.evaluate("(item) => [item.offsetWidth, item.clientWidth]")
        assert whole > room
        picture = Image.open(io.BytesIO(scroller.screenshot())).convert("RGB")
        bar = np.asarray(picture)[:, room:whole].astype(int)
        # The panel's colour, the thumb's, and blends of the two at its round ends.
        assert ((bar >= ground - 2) & (bar <= thumb + 2)).all()
        rows = np.flatnonzero((abs(bar - thumb).max(axis=2) <= 2).any(axis=1))
        # One run of rows is the thumb: no arrow button at either end of the bar.
        assert len(rows) > 8 and rows[-1] - rows[0] + 1 == len(rows)

    def running(viewer, start, names, picture):
        """Where the controls are while a held job runs; the job is released afterwards."""
        gate.clear()
        try:
            start()
            expect(viewer.get_by_role("button", name="Cancel job", exact=True)).to_be_visible()
            viewer.screenshot(path=str(ohif.artifacts / picture))
            return places(viewer, [*names, "Cancel job"])
        finally:
            gate.set()

    # Annotation: the prompt box and the buttons under it.
    viewer = open_sample(ohif, other, "annotation")
    viewer.set_viewport_size(size)
    propose(viewer, 1)
    log, body = viewer.get_by_role("log"), viewer.locator(".monailabel-panel-body")
    cancel = viewer.get_by_role("button", name="Cancel job", exact=True)
    update = viewer.get_by_role("button", name="Update", exact=True)
    applied = log.get_by_text("Applied the editable proposal.", exact=False)
    working = [
        "Annotation prompt",
        "Use microphone",
        "Send prompt",
        "Submit for review",
        "Submit and next",
        "Next sample",
    ]
    before = places(viewer, working)
    viewer.screenshot(path=str(ohif.artifacts / "layout-annotate.png"))

    # A running job: Cancel job has a place of its own and no other control moves.
    during = running(viewer, update.click, working, "layout-job.png")
    assert {name: during[name] for name in working} == before
    expect(applied).to_have_count(2, timeout=60000)
    expect(cancel).to_have_count(0)
    assert places(viewer, working) == before

    # A long conversation scrolls in the body, with the newest message in view,
    # and nothing else in the panel scrolls.
    for count in (3, 4):
        update.click()
        expect(applied).to_have_count(count, timeout=60000)
    assert viewer.evaluate(scrolling) == ["monailabel-panel-body"]
    expect(log.locator("p").last).to_be_in_viewport(ratio=1)
    assert places(viewer, working) == before
    dark(body)
    viewer.close()

    # Review: two revisions that differ on every slice for two structures.
    submit_mask(ohif, asset)
    now = np.zeros(asset["spatial_shape"], np.uint8)
    now[8:17, 9:20, :] = 2
    response = ohif.client.http.post(
        sample + "/review-mask",
        params={"base_revision": 1, "covered_labels": [0, 1, 2]},
        content=now.tobytes(),
        headers={"Content-Type": "application/octet-stream"},
    )
    response.raise_for_status()
    job = ohif.client.post(f"{sample}/viewer?name=ohif&mode=review")
    viewer = ohif.context.new_page()
    viewer.set_viewport_size(size)
    viewer.goto(ohif.stack.url + ohif.client.wait(job["id"])["url"])
    shown(viewer, asset)
    body = viewer.locator(".monailabel-panel-body")
    cancel = viewer.get_by_role("button", name="Cancel job", exact=True)
    deciding = [
        "Good",
        "Bad / needs changes",
        "Good with corrections",
        "Good and next",
        "Needs changes and next",
        "Annotation prompt",
        "Send prompt",
        "Next sample",
    ]
    before = places(viewer, deciding)

    def inside(item):
        """Whether the part of the body that is shown holds all of `item`."""
        frame, box = body.bounding_box(), item.bounding_box()
        end = frame["y"] + frame["height"]
        return frame["y"] - 1 <= box["y"] and box["y"] + box["height"] <= end + 1

    # How many entries of a list its own box shows in full.
    full = """(list) => {
        const frame = list.getBoundingClientRect();
        return [...list.querySelectorAll('button')].filter((entry) => {
            const box = entry.getBoundingClientRect();
            return box.top >= frame.top - 1 && box.bottom <= frame.bottom + 1;
        }).length;
    }"""

    # The body opens at its top, with the model list under the decision, although
    # what it holds is higher than the body and the sample's opening line ends it.
    room, whole, top = body.evaluate("(b) => [b.clientHeight, b.scrollHeight, b.scrollTop]")
    assert whole > room and top == 0
    assert inside(viewer.get_by_role("combobox", name="Annotation model"))

    # Opening Review aids brings the section to the top of the body.
    aids = viewer.locator("details.monailabel-aids")
    aids.locator("summary").click()
    expect(aids).to_contain_text("Since revision 1:")
    viewer.wait_for_function(
        """() => {
            const body = document.querySelector('.monailabel-panel-body');
            const aids = body.querySelector('details.monailabel-aids');
            const gap = aids.getBoundingClientRect().top - body.getBoundingClientRect().top;
            return body.scrollTop > 0 && Math.abs(gap) < 2;
        }"""
    )
    viewer.screenshot(path=str(ohif.artifacts / "layout-review-aids.png"))
    # The decision, the prompt box and Next sample are where they were. The body
    # scrolls and, inside it, only the long list of changed slices.
    assert places(viewer, deciding) == before
    assert viewer.evaluate(scrolling) == ["monailabel-panel-body", "monailabel-aid-places"]
    since = aids.get_by_role("region", name="What changed")
    changed = since.get_by_role("list", name="Changed slices")
    entries = changed.get_by_role("button")
    expect(entries).to_have_count(40)
    dark(body)

    # A jump says where it went on the status line, which has room of its own under
    # the body: nothing that scrolls is behind it. The line is in the page before
    # anything is said, as an announcement needs.
    expect(viewer.locator(".monailabel-aids-status")).to_have_css("display", "block")
    entries.nth(20).click()
    status = viewer.get_by_role("status").filter(has_text="Showing Slice")
    expect(status).to_be_visible()
    frame, line = body.bounding_box(), status.bounding_box()
    assert line["y"] >= frame["y"] + frame["height"]
    assert line["y"] + line["height"] <= before["Annotation prompt"][1]
    assert places(viewer, deciding) == before
    # The list is no higher than the body, so all of it shows at once: five rows of
    # two in full and a part of the rows above and below them.
    changed.evaluate("(list) => list.scrollIntoView({ block: 'nearest' })")
    assert inside(changed)
    assert changed.evaluate(full) >= 10
    dark(changed)
    viewer.screenshot(path=str(ohif.artifacts / "layout-review-slice.png"))

    # A comparison that runs is a job too: the decision stays where it is.
    aids.get_by_role("combobox", name="Model to compare with").select_option(label="VISTA3D")
    compare = aids.get_by_role("button", name="Run for comparison")
    during = running(viewer, compare.click, deciding, "layout-review-job.png")
    assert {name: during[name] for name in deciding} == before
    expect(viewer.locator(".monailabel-aids-status")).to_have_text(
        "Showing the comparison with VISTA3D.", timeout=60000
    )
    expect(cancel).to_have_count(0)
    assert places(viewer, deciding) == before

    # On a higher screen the list stops at eight rows and a part of the ninth.
    viewer.set_viewport_size({"width": 1536, "height": 1100})
    row = entries.first.bounding_box()["height"]
    assert 8 * row <= changed.evaluate("(list) => list.clientHeight") < 10 * row


def ellipsoid(shape, centre, radii):
    grid = np.indices(shape).astype(np.float64)
    return sum(((grid[axis] - centre[axis]) / radii[axis]) ** 2 for axis in range(3)) <= 1


def dice(a, b):
    return 2 * np.count_nonzero(a & b) / max(1, np.count_nonzero(a) + np.count_nonzero(b))


real_model = pytest.mark.skipif(
    not REAL_NNINTERACTIVE, reason="Opt-in local nnInteractive GPU check"
)


def stroke_volume(ohif):
    """A CT with two bright organs, open in OHIF with nnInteractive, and where they show."""
    from PIL import Image
    from playwright.sync_api import expect
    from scipy import ndimage

    ohif.services.presets.enabled = True
    project = ohif.client.post(
        "/api/projects",
        {
            "name": "Stroke CT",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 1, "name": "Spleen"},
                {"id": 2, "name": "Liver"},
            ],
        },
    )
    # Two bright organs in soft tissue, with noise, on a 64 x 72 x 32 grid.
    shape = (64, 72, 32)
    organs = [
        ellipsoid(shape, (20, 36, 16), (10, 18, 9)),
        ellipsoid(shape, (45, 36, 16), (9, 15, 8)),
    ]
    values = np.random.default_rng(7).normal(40, 12, shape)
    values[organs[0]] += 160
    values[organs[1]] += 110
    asset = add_volume(ohif, project, "Stroke CT.nii.gz", values=values.astype(np.int16))
    viewer = open_viewer(ohif, project)
    proposals = []

    def record(response):
        if "/api/proposals/" in response.url and not response.url.endswith("mask.bin"):
            proposals.append(response.json())

    viewer.on("response", record)
    applied = viewer.get_by_role("log").get_by_text("Applied the editable proposal.", exact=False)
    toolbar = viewer.get_by_role("region", name="Interaction toolbar")
    update = toolbar.get_by_role("button", name="Update", exact=True)
    viewer.get_by_role("combobox", name="Annotation model").select_option(label="nnInteractive")

    # Go to the middle slice, where both organs are widest.
    bounds = viewer.locator("canvas").first.bounding_box()
    viewer.mouse.move(bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] / 2)
    position = viewer.get_by_text(re.compile(r"^I:\s*\d+\s*\(\d+/32\)$"))
    for _ in range(40):
        if "(17/32)" in position.inner_text():
            break
        viewer.mouse.wheel(0, 100)
        viewer.wait_for_timeout(150)
    assert "(17/32)" in position.inner_text()

    # Find the organs as a person does: the two large bright areas of the picture. The
    # brighter one is the first organ; viewport text and markers are small and left out.
    picture = np.asarray(Image.open(io.BytesIO(viewer.screenshot())).convert("L")).astype(int)
    left, top = int(bounds["x"]), int(bounds["y"])
    view = picture[top : top + int(bounds["height"]), left : left + int(bounds["width"])]
    areas, count = ndimage.label(view > np.percentile(view, 99.5) / 2)
    sizes = ndimage.sum_labels(np.ones_like(areas), areas, range(1, count + 1))
    found = []
    for index in np.argsort(sizes)[-2:] + 1:
        rows, columns = np.nonzero(areas == index)
        found.append(
            (
                view[areas == index].mean(),
                left + (columns.min() + columns.max()) / 2,
                top + (rows.min() + rows.max()) / 2,
                np.ptp(columns) / 2,
                np.ptp(rows) / 2,
            )
        )
    first, second = (place[1:] for place in sorted(found, reverse=True))

    def run(count, name):
        """Press Update; the strokes the model was given and the voxels it returned."""
        viewer.screenshot(path=str(ohif.artifacts / f"real-{name}-drawn.png"))
        update.click()
        # The first run starts the model's own environment and loads the weights.
        expect(applied).to_have_count(count, timeout=900000 if count == 1 else 180000)
        viewer.screenshot(path=str(ohif.artifacts / f"real-{name}-mask.png"))
        spatial = proposals[-1]["spatial_prompt"]
        assert not spatial["points"] and spatial["box"] is None
        strokes = [scribble["positive"] for scribble in spatial["scribbles"]]
        content = ohif.client.http.get(f"/api/proposals/{proposals[-1]['id']}/mask.bin").content
        return strokes, len(spatial["lassos"]), np.frombuffer(content, np.uint8).reshape(shape)

    def tool(name):
        toolbar.get_by_role("button", name=name, exact=True).click()

    return SimpleNamespace(
        viewer=viewer,
        asset=asset,
        shape=shape,
        organs=organs,
        first=first,
        second=second,
        target=toolbar.get_by_label("Target label", exact=True),
        tool=tool,
        run=run,
    )


@real_model
def test_scribble_and_lasso_with_nninteractive(ohif):
    """An include scribble and a lasso drawn in OHIF segment two organs with the real model."""
    from playwright.sync_api import expect

    case = stroke_volume(ohif)
    viewer, organs = case.viewer, case.organs
    (ax, ay, aw, ah), (bx, by, bw, bh) = case.first, case.second

    # An include scribble through the first organ, on one slice, segments it in 3D.
    case.target.fill("Spleen")
    case.tool("+ Scribble")
    draw(
        viewer,
        [(ax - aw * 0.5, ay - ah * 0.4), (ax, ay + ah * 0.4), (ax + aw * 0.5, ay - ah * 0.4)],
    )
    scribbles, lassos, mask = case.run(1, "scribble")
    assert (scribbles, lassos) == ([True], 0)
    spleen = mask == 1
    assert dice(spleen, organs[0]) > 0.8 and not (spleen & organs[1]).any()

    # A lasso around the second organ segments it for the other label and keeps the first.
    case.target.fill("Liver")
    case.tool("Lasso")
    wide, high = bw * 1.2, bh * 1.12
    draw(
        viewer,
        [
            (bx - wide, by - high),
            (bx + wide, by - high),
            (bx + wide, by + high),
            (bx - wide, by + high),
        ],
    )
    scribbles, lassos, mask = case.run(2, "lasso")
    assert (scribbles, lassos) == ([], 1)
    liver = mask == 2
    assert dice(liver, organs[1]) > 0.8 and not (liver & organs[0]).any()

    # The mask in the viewer holds both results, and that is what Submit saves.
    viewer.get_by_role("button", name="Submit for review", exact=True).click()
    expect(viewer.get_by_role("heading", name="Annotation submitted")).to_be_visible(timeout=60000)
    saved = ohif.client.get(f"/api/assets/{case.asset['id']}")
    content = ohif.client.http.get(f"/api/annotations/{saved['annotation_id']}/mask.bin").content
    mask = np.frombuffer(content, np.uint8).reshape(case.shape)
    assert np.array_equal(mask, np.where(liver, 2, np.where(spleen, 1, 0)))
    overlap = {"scribble": dice(spleen, organs[0]), "lasso": dice(liver, organs[1])}
    (ohif.artifacts / "real-dice.json").write_text(json.dumps(overlap))


@real_model
def test_exclude_scribble_with_nninteractive(ohif):
    """An exclude scribble drawn in OHIF takes an organ out of the real model's result."""
    case = stroke_volume(ohif)
    viewer, organs = case.viewer, case.organs
    (ax, ay, aw, ah), (bx, by, bw, bh) = case.first, case.second

    def held(mask):
        """The share of each organ that the result covers."""
        return [np.count_nonzero(mask & organ) / np.count_nonzero(organ) for organ in organs]

    # A lasso around both organs takes both.
    case.target.fill("Spleen")
    case.tool("Lasso")
    pad = min(aw, bw) * 0.2
    west, east = min(ax - aw, bx - bw) - pad, max(ax + aw, bx + bw) + pad
    north, south = min(ay - ah, by - bh) - pad, max(ay + ah, by + bh) + pad
    draw(viewer, [(west, north), (east, north), (east, south), (west, south)])
    scribbles, lassos, mask = case.run(1, "both")
    assert (scribbles, lassos) == ([], 1)
    before = held(mask == 1)

    # An exclude scribble through the second organ takes it out and keeps the first.
    case.tool("− Scribble")
    draw(
        viewer,
        [
            (bx - bw * 0.4, by - bh * 0.5),
            (bx + bw * 0.4, by - bh * 0.2),
            (bx - bw * 0.4, by + bh * 0.2),
            (bx + bw * 0.4, by + bh * 0.5),
        ],
    )
    scribbles, lassos, mask = case.run(2, "exclude")
    assert (scribbles, lassos) == ([False], 1)
    after = held(mask == 1)
    (ohif.artifacts / "real-exclude.json").write_text(
        json.dumps({"before": before, "after": after})
    )
    assert min(before) > 0.8, before
    assert after[0] > 0.7 and after[1] < 0.1, after
