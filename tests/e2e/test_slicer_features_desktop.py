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

"""The Slicer panel's viewer features in real Slicer, with a browser's keyboard and mouse."""

import gzip
import hashlib
import json
import os
import secrets
import time
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import test_browser_desktop as desktops
from test_video_cvat import login_workspace
from volume_fixture import reference_mask, small_project

from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.inspection import Correction
from monailabel.core.models import ModelRecord, Proposal
from monailabel.core.ports import Prediction
from monailabel.viewers import browser_desktop

pytestmark = pytest.mark.desktop_e2e
# Opt-in: draw the scribbles and the lasso for the real nnInteractive weights on a GPU.
REAL_NNINTERACTIVE = os.environ.get("MONAILABEL_TEST_NNINTERACTIVE_GPU") == "1"
NOTHING = "No more samples are waiting for you in this project."

# The fixture of the desktop suite: a disposable workspace whose desktops report their state.
desktop_stack = desktops.desktop_stack

FEATURE_PROBE = """
# Test observation only; the production bridge above handles all viewer actions.
def observe_aids(dock, center):
    if getattr(dock, 'aids', None) is None:
        # An annotation session has no review aids: whatever of them is in the window.
        names = ('MONAILabelReviewAidsDock', 'monailabel-aids-button',
                 'monailabel-aids-show-button')
        main = slicer.util.mainWindow()
        return {'way_in': None, 'shown': False,
                'widgets': [name for name in names if slicer.util.findChildren(main, name=name)]}
    def rows(widget):
        if not widget.visible:
            return []
        spots = [widget.viewport().mapToGlobal(widget.visualItemRect(widget.item(index)).center())
                 for index in range(widget.count)]
        return [[spot.x(), spot.y()] for spot in spots]
    def texts(widget):
        return [str(widget.itemText(index)) for index in range(widget.count)]
    bar = dock.aids_tabs.tabBar()
    tabs = [bar.mapToGlobal(bar.tabRect(index).center()) for index in range(bar.count)]
    controls = ('aids_earlier', 'aids_model_show', 'aids_models', 'aids_compare',
                'aids_structure_go', 'aids_answer', 'aids_coverage', 'aids_pin_go',
                'aids_pin_resolve', 'aids_pin_pick', 'aids_pin_note', 'aids_pin_add')
    lists = ('aids_places', 'aids_model_places', 'aids_structures', 'aids_pins')
    crosshair = slicer.mrmlScene.GetFirstNodeByClass('vtkMRMLCrosshairNode')
    return {
        'way_in': [str(dock.aids_button.text), center(dock.aids_button)]
                  if dock.aids_button.visible else None,
        'shown': bool(dock.aids_dock.visible),
        'status': str(dock.aids_status.text),
        'tabs': {str(bar.tabText(index)): [spot.x(), spot.y()] for index, spot in enumerate(tabs)},
        'changes': str(dock.aids_changes.text),
        'against': str(dock.aids_against.text),
        'lines': {name: [str(getattr(dock, name).item(index).text())
                         for index in range(getattr(dock, name).count)] for name in lists},
        'rows': {name: rows(getattr(dock, name)) for name in lists},
        'controls': {name: center(getattr(dock, name)) for name in controls
                     if getattr(dock, name).visible and getattr(dock, name).enabled},
        'checked': [name for name in ('aids_button', 'aids_earlier', 'aids_model_show',
                                      'aids_pin_pick') if getattr(dock, name).checked],
        'masks': texts(dock.aids_masks),
        'models': texts(dock.aids_models),
        'model': dock.aids_models.currentIndex,
        'answer': dock.aids_answer.currentIndex,
        'coverage': str(dock.aids_coverage.text),
        'place': dock.aids['place'],
        'note': str(dock.aids_pin_note.text),
        'comparisons': [node.GetName()
                        for node in slicer.util.getNodesByClass('vtkMRMLSegmentationNode')
                        if node.GetAttribute('MONAILabel.Comparison')],
        'crosshair': [round(value, 3) for value in crosshair.GetCrosshairRAS()],
    }

def observe_features():
    dock = slicer.monailabelAssistant
    if not dock.asset or dock.loading or not dock.segmentation:
        return
    def center(widget):
        point = widget.mapToGlobal(qt.QPoint(widget.width // 2, widget.height // 2))
        return [point.x(), point.y()]
    layout = slicer.app.layoutManager()
    focus = qt.QApplication.focusWidget()
    modal = qt.QApplication.activeModalWidget()
    moving = ('save_next_button', 'good_next_button', 'bad_next_button', 'next_button')
    shown = layout.sliceWidget(dock.slice_view)
    corner = shown.sliceView().mapToGlobal(qt.QPoint(0, 0))
    matrix = shown.mrmlSliceNode().GetXYToRAS()
    log = slicer.app.errorLogModel()
    Path('/session/features.json').write_text(json.dumps({
        'asset_id': dock.asset['id'],
        # What turns the mark in Slicer's status bar red: its own warnings and errors.
        'complaints': [str(log.data(log.index(row, 4))) for row in range(log.rowCount())
                       if str(log.data(log.index(row, 2))) not in ('Debug', 'Info')],
        'update_checks': [bool(slicer.app.applicationUpdateManager().autoUpdateCheck),
                          bool(slicer.app.extensionsManagerModel().autoUpdateCheck)],
        # The whole seconds at work on the open sample, and the edits made to it.
        'correction': [int(dock.correction.seconds()), dock.correction.edits],
        'moving_on': {str(getattr(dock, name).text): center(getattr(dock, name))
                      for name in moving
                      if getattr(dock, name).visible and getattr(dock, name).enabled},
        'restore': center(dock.restore_button) if dock.restore_button.visible else None,
        'dialog_text': str(modal.text) if isinstance(modal, qt.QMessageBox) else None,
        'stroke_tool': getattr(dock, 'stroke_tool', None) is not None,
        'strokes': [[stroke_hints.kind(node), node.GetAttribute('MONAILabel.Target'),
                     node.GetAttribute('MONAILabel.Polarity'), node.GetNumberOfControlPoints(),
                     bool(node.GetDisplayNode().GetVisibility())]
                    for node in dock.region_nodes if node.GetScene() and stroke_hints.kind(node)],
        'view': {'origin': [corner.x(), corner.y()], 'height': shown.sliceView().height,
                 'xy_to_ras': [matrix.GetElement(r, c) for r in range(4) for c in range(4)]},
        'busy': bool(dock.future or dock.job_id),
        'update': {'text': str(dock.update_hints.text), 'width': dock.update_hints.width,
                   'needs': dock.update_hints.sizeHint.width(),
                   'below': dock.update_hints.y > dock.hint_buttons['box'].y,
                   'window': slicer.util.mainWindow().width},
        'aids': observe_aids(dock, center),
        'focus': focus.className() if focus else None,
        'prompt_focused': focus is dock.prompt,
        'comment_focused': focus is dock.review_comment,
        'mask_visible': bool(dock.segmentation.GetDisplayNode().GetVisibility()),
        'comment': dock.review_comment.text,
        # What the panel shows of review: the comment and the decisions.
        'review': [name for name in ('review_comment', 'good_button', 'bad_button',
                                     'good_next_button', 'bad_next_button')
                   if getattr(dock, name).visible],
        'shortcuts_enabled': [bool(s.enabled) for s in dock.key_shortcuts.values()],
        'tooltips': {name: panel_shortcuts.plain(getattr(dock, name).toolTip) for name in (
            'update_hints', 'save_button', 'good_button', 'bad_button', 'hint_target',
            'mask_button', 'prompt', *moving)},
        'places': {
            'slice': center(layout.sliceWidget('Red').sliceView()),
            'threed': center(layout.threeDWidget(0).threeDView()),
            'history': center(dock.history),
            'comment': center(dock.review_comment),
            'submit': center(dock.save_button),
        },
    }))
feature_observer = qt.QTimer()
feature_observer.setInterval(300)
feature_observer.timeout.connect(observe_features)
feature_observer.start()
# A person counts as away half a minute after the latest input. Here it is two seconds,
# so that a test can wait for it.
slicer.monailabelAssistant.correction.idle = 2.0
"""


@pytest.fixture
def slicer_desktop(desktop_stack, tmp_path):
    bridge = browser_desktop.RESOURCES / "slicer_bridge.py"
    # Only the copy that the desktop suite stages for its containers is extended.
    assert tmp_path in bridge.parents
    with bridge.open("a") as stream:
        stream.write(FEATURE_PROBE)
    return desktop_stack


class Viewer:
    """A Slicer desktop in a browser tab, with what its probes report."""

    def __init__(self, stack, page, sample):
        from playwright.sync_api import expect

        row = page.locator("#content tr").filter(has_text=sample)
        with page.expect_popup(timeout=10000) as popup:
            row.get_by_role("button", name="Slicer", exact=True).click()
        self.page = popup.value
        self.page.wait_for_url("**/desktop/*", timeout=240000)
        expect(self.page.locator("#display")).to_be_visible()
        self.canvas = desktops.fitted_desktop(self.page)
        session = stack.app.state.services.desktops.runtime.root / self.page.url.rsplit("/", 1)[-1]
        self.report, self.features = session / "observed.json", session / "features.json"
        self.artifacts = stack.artifacts
        self.assistant = stack.app.state.services.assistants.provider

    def state(self, predicate=lambda value: True, timeout=120):
        return desktops.observed(self.report, predicate, self.page, timeout)

    def feature(self, predicate=lambda value: True, timeout=30):
        return desktops.observed(self.features, predicate, self.page, timeout)

    def point(self, native):
        bounds = self.canvas.bounding_box()
        width = int(self.canvas.get_attribute("width"))
        height = int(self.canvas.get_attribute("height"))
        return (
            bounds["x"] + native[0] * bounds["width"] / width,
            bounds["y"] + native[1] * bounds["height"] / height,
        )

    def click(self, native):
        self.page.mouse.click(*self.point(native))

    def press(self, keys):
        self.page.keyboard.press(keys)

    def shot(self, name):
        self.page.screenshot(path=str(self.artifacts / f"{name}.png"), animations="disabled")

    def keep_working(self):
        """Close the dialog that follows a submission or a review."""
        dialog = self.state(lambda value: "Keep working" in value["dialog"], timeout=60)
        self.click(dialog["dialog"]["Keep working"])
        self.state(lambda value: not value["dialog"], timeout=30)

    def ask(self, message, tool=None, **arguments):
        """Type a prompt. With a tool, the scripted assistant answers with that typed call."""
        if tool:
            call = ToolCall(id=secrets.token_hex(8), name=tool, arguments=arguments)
            self.assistant.queue.append(ChatMessage(role="assistant", tool_calls=[call]))
        place = desktops.settled_input(self.report, self.page)
        self.click((place["x"], place["y"]))
        self.page.keyboard.type(message)
        self.page.keyboard.press("Control+Enter")

    def mask_is(self, expected, timeout=60):
        digest = hashlib.sha256(expected.tobytes()).hexdigest()
        return self.state(lambda value: value["mask_sha256"] == digest, timeout)

    def in_view(self):
        """Give a slice view the keyboard, as after any click on the image."""
        self.click(self.feature()["places"]["slice"])
        self.feature(lambda value: value["focus"] == "ctkVTKOpenGLNativeWidget")

    def voxel(self, affine, i, j, k):
        """Where a source voxel of the shown slice is on the desktop."""
        view = self.feature()["view"]
        to_view = np.linalg.inv(np.asarray(view["xy_to_ras"], dtype=float).reshape(4, 4))
        x, y = (to_view @ np.asarray(affine, dtype=float) @ [i, j, k, 1.0])[:2]
        return view["origin"][0] + x, view["origin"][1] + view["height"] - 1 - y

    def drag(self, places):
        """Press, move through these desktop positions and release, as a hand draws."""
        places = [self.point(place) for place in places]
        self.page.mouse.move(*places[0])
        self.page.mouse.down()
        for place in places[1:]:
            self.page.mouse.move(*place, steps=3)
            self.page.wait_for_timeout(30)
        self.page.mouse.up()


def shown(sample):
    """The name of a sample as the panel shows it."""
    return sample["name"].removesuffix(".nii.gz")


def until(check, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.3)
    raise AssertionError("The server did not reach the expected state.")


def desktop_browser(playwright, stack):
    browser = playwright.chromium.launch(
        args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
    )
    context = browser.new_context(viewport={"width": 1600, "height": 1000})
    page = context.new_page()
    login_workspace(page, stack)
    return browser, context, page


def close_browser(browser, context, stack, name):
    for index, window in enumerate(context.pages):
        if not window.is_closed():
            window.screenshot(path=str(stack.artifacts / f"{name}-page-{index}.png"))
    context.close()
    browser.close()


def test_slicer_keyboard_shortcuts_in_a_browser_desktop(slicer_desktop, install_test_model):
    from playwright.sync_api import sync_playwright

    stack, client = slicer_desktop
    project_id = small_project(client)["project_id"]
    install_test_model(stack.app.state.services, project_id)
    asset = client.get(f"/api/projects/{project_id}/assets")[0]
    labels = [label["name"] for label in client.get(f"/api/projects/{project_id}")["labels"][1:]]
    mask = reference_mask(asset["id"])
    client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": 0, "mask": mask, "covered_labels": [0, 1, 2]},
    )

    def revision():
        return client.get(f"/api/assets/{asset['id']}")["revision"]

    def decisions():
        return [d["verdict"] for d in client.get(f"/api/projects/{project_id}/decisions")]

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
        )
        context = browser.new_context(viewport={"width": 1600, "height": 1000})
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project_id}")
            viewer = Viewer(stack, page, asset["name"])
            # A manager annotates here. The decisions of a review are not on this panel.
            opened = viewer.state(lambda v: v["revision"] == 1 and v["mode"] == "annotation")
            assert opened["review_actions"] == []
            features = viewer.feature()
            assert features["review"] == []
            # A clean start leaves Slicer nothing to report, in a desktop that can save
            # Slicer's settings, and Slicer does not ask its servers for updates by itself.
            assert features["complaints"] == []
            assert features["update_checks"] == [False, False]
            assert features["tooltips"]["save_button"].endswith("(Alt+Shift+S)")
            assert features["tooltips"]["update_hints"].endswith("(Alt+Shift+U)")
            places = features["places"]

            # The keyboard is in a slice view, as after any click on the image.
            viewer.click(places["slice"])
            viewer.feature(lambda v: v["focus"] == "ctkVTKOpenGLNativeWidget")
            # Slicer's own keys still act with the panel loaded: f is its next slice.
            before = viewer.state()["slice"]["index"]
            viewer.press("f")
            moved = viewer.state(lambda v: v["slice"]["index"] != before, timeout=15)["slice"]
            for keys, target in (
                ("Alt+Shift+BracketRight", labels[0]),
                ("Alt+Shift+BracketRight", labels[1]),
                ("Alt+Shift+BracketLeft", labels[0]),
            ):
                viewer.press(keys)
                viewer.state(lambda v, t=target: v["interaction_target"] == t, timeout=15)
            assert viewer.state()["slice"] == moved
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: not v["mask_visible"])
            viewer.shot("slicer-shortcut-mask-hidden")
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: v["mask_visible"])
            viewer.press("Alt+Shift+U")
            updated = viewer.state(
                lambda v: "You: Update the selected target segmentation." in v["history"],
                timeout=90,
            )
            outcome = updated["history"].split("Update the selected target segmentation.")[1]
            assert "Proposal applied" in outcome or "returned no target" in outcome, outcome
            assert updated["revision"] == 1
            viewer.shot("slicer-shortcut-update")

            # From a view to the prompt, where typing stays typing.
            viewer.press("Alt+Shift+P")
            viewer.feature(lambda v: v["prompt_focused"] and not any(v["shortcuts_enabled"]))
            viewer.page.keyboard.type("note ")
            for keys in ("Alt+Shift+S", "Alt+Shift+M", "Alt+Shift+G", "Alt+Shift+U"):
                viewer.press(keys)
            typed = viewer.state(lambda v: v["draft"] == "note SMGU", timeout=15)
            assert typed["revision"] == 1 and revision() == 1 and decisions() == []
            assert viewer.feature()["mask_visible"]
            assert typed["history"].count("Update the selected target segmentation.") == 1

            # The 3D view and the panel itself.
            viewer.click(places["threed"])
            viewer.feature(
                lambda v: v["focus"] == "ctkVTKOpenGLNativeWidget" and all(v["shortcuts_enabled"])
            )
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: not v["mask_visible"])
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: v["mask_visible"])
            # The keys of a decision belong to a review session: here they do nothing.
            for keys in ("Alt+Shift+R", "Alt+Shift+G"):
                viewer.press(keys)
            viewer.page.wait_for_timeout(3000)
            quiet = viewer.state()
            assert decisions() == [] and "Review saved" not in quiet["history"]
            assert not quiet["dialog"] and revision() == 1
            viewer.click(places["history"])
            viewer.feature(lambda v: v["focus"] == "QTextBrowser")
            viewer.press("Alt+Shift+S")
            viewer.state(lambda v: v["revision"] == 2, timeout=60)
            assert revision() == 2
            viewer.shot("slicer-shortcut-submit")
            viewer.keep_working()
            # The tooltip of a control names its shortcut.
            viewer.page.mouse.move(*viewer.point(places["submit"]))
            viewer.page.wait_for_timeout(2500)
            viewer.shot("slicer-shortcut-tooltip")

            # The decisions and their keys are a review session's: the same sample, opened
            # from Reviews.
            page.goto(f"{stack.url}/reviews?project={project_id}")
            viewer = Viewer(stack, page, asset["name"])
            viewer.state(
                lambda v: (
                    v["revision"] == 2 and v["mode"] == "review" and len(v["review_actions"]) == 2
                )
            )
            features = viewer.feature(lambda v: "review_comment" in v["review"])
            assert features["tooltips"]["good_button"].endswith("(Alt+Shift+G)")
            assert features["tooltips"]["bad_button"].endswith("(Alt+Shift+R)")
            places = features["places"]
            # Typing in the comment stays typing.
            viewer.click(places["comment"])
            viewer.feature(lambda v: v["comment_focused"])
            viewer.press("Alt+Shift+R")
            viewer.feature(lambda v: v["comment"] == "R")
            assert decisions() == []
            viewer.shot("slicer-shortcut-typing")
            viewer.press("Control+a")
            viewer.page.keyboard.type("Trim the upper pole")
            viewer.feature(lambda v: v["comment"] == "Trim the upper pole")
            viewer.click(places["threed"])
            viewer.feature(
                lambda v: v["focus"] == "ctkVTKOpenGLNativeWidget" and all(v["shortcuts_enabled"])
            )
            viewer.press("Alt+Shift+R")
            viewer.state(lambda v: "Review saved: Needs changes" in v["history"], timeout=60)
            assert decisions() == ["changes_requested"]
            saved = client.get(f"/api/projects/{project_id}/decisions")[-1]
            assert saved["comment"] == "Trim the upper pole"
            viewer.shot("slicer-shortcut-request-changes")
            viewer.keep_working()
            # A review session has no submission: its key does nothing here.
            viewer.click(places["history"])
            viewer.feature(lambda v: v["focus"] == "QTextBrowser")
            viewer.press("Alt+Shift+S")
            viewer.click(places["slice"])
            viewer.feature(lambda v: v["focus"] == "ctkVTKOpenGLNativeWidget")
            viewer.press("Alt+Shift+G")
            viewer.state(lambda v: "Review saved: Good" in v["history"], timeout=60)
            assert decisions() == ["changes_requested", "accepted"] and revision() == 2
            viewer.keep_working()
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"shortcuts-page-{index}.png"))
            context.close()
            browser.close()


def add_volume(client, project_id, name, values, affine):
    response = client.http.post(
        f"/api/projects/{project_id}/assets/upload",
        params={"name": name},
        content=gzip.compress(nib.Nifti1Image(values, affine).to_bytes()),
    )
    response.raise_for_status()
    return response.json()


def queue_project(stack, client, monkeypatch):
    """Three small CTs that wait, and a model whose answer is the bright block of each."""
    service = stack.app.state.services
    project = client.post(
        "/api/projects",
        {
            "name": "Slicer queue",
            "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}],
        },
    )
    samples = {}
    for letter, block in zip(
        "ABC",
        (np.s_[4:13, 7:21, 2:8], np.s_[6:15, 5:19, 3:9], np.s_[8:17, 9:23, 4:10]),
        strict=True,
    ):
        values = np.zeros((24, 28, 12), dtype=np.int16)
        values[block] = 100
        asset = add_volume(
            client, project["id"], f"Queue {letter}.nii.gz", values, np.diag([-1.5, 2, 2.5, 1])
        )
        samples[asset["id"]] = SimpleNamespace(
            name=asset["name"], mask=(values > 0).astype(np.uint8)
        )

    class Threshold:
        def predict(self, image, labels, prompt, model):
            return Prediction((image[..., 0] > 0.5).astype(np.uint8))

    monkeypatch.setattr(service.models.recipes, "segmenter", lambda *_: Threshold())
    with service.store.transaction() as session:
        session.insert(
            ModelRecord(
                project_id=project["id"],
                name="VISTA3D",
                provider="vista3d",
                label_ids=[0, 1],
                read_only=True,
            )
        )
    return project["id"], samples


def test_slicer_submit_and_next_in_a_browser_desktop(slicer_desktop, monkeypatch):
    from playwright.sync_api import sync_playwright

    stack, client = slicer_desktop
    project_id, samples = queue_project(stack, client, monkeypatch)
    restored = []

    def waiting(current):
        """What the server names next for this account, after the sample that is open."""
        query = f"viewer=slicer&mode=annotation&current={current}"
        return client.get(f"/api/projects/{project_id}/next-sample?{query}")["next"]

    def revision(identifier):
        return client.get(f"/api/assets/{identifier}")["revision"]

    def slot(identifier):
        """What the server keeps of this account's draft of a sample, beside its voxels."""
        return client.get(f"/api/assets/{identifier}/mask-draft?mode=annotation")["draft"]

    def draft(identifier):
        held = slot(identifier)
        if not held:
            return None
        path = f"/api/assets/{identifier}/drafts/{held['id']}?mode=annotation"
        return client.http.get(path).content

    def records(identifier):
        with stack.app.state.services.store.reading() as db:
            return [r for r in db.list(Correction, project_id) if r.asset_id == identifier]

    def effort(identifier):
        """The time and the edits that the server keeps with the submitted mask of a sample."""
        return [(record.active_seconds, record.edits) for record in records(identifier)]

    with sync_playwright() as playwright:
        browser, context, page = desktop_browser(playwright, stack)
        try:
            page.goto(f"{stack.url}/datasets?project={project_id}")
            first = next(iter(samples))
            viewer = Viewer(stack, page, samples[first].name)
            viewer.state(lambda v: v["asset_id"] == first)
            features = viewer.feature(lambda v: len(v["moving_on"]) == 2)
            # An annotator moves on with or without submitting. An annotation session has no
            # decision to take and nothing of the review aids.
            assert list(features["moving_on"]) == ["Submit and next", "Next sample"]
            assert features["aids"] == {"way_in": None, "shown": False, "widgets": []}
            assert features["tooltips"]["save_next_button"].endswith("(Alt+Shift+Enter)")
            assert features["tooltips"]["next_button"].endswith("(Alt+Shift+N)")
            viewer.shot("slicer-next-annotator")

            def annotate(identifier):
                viewer.ask(
                    "Segment the spleen in the whole volume using VISTA3D.",
                    "annotate",
                    targets=["spleen"],
                    scope="full",
                    model_name="VISTA3D",
                )
                viewer.mask_is(samples[identifier].mask)

            def arrive(identifier):
                """Work that was left comes back as its draft. Otherwise the model is asked."""
                viewer.state(lambda v: v["asset_id"] == identifier, timeout=90)
                viewer.feature(lambda v: v["asset_id"] == identifier)
                if draft(identifier) is None:
                    annotate(identifier)
                    return
                held = slot(identifier)
                place = viewer.feature(lambda v: v["restore"], timeout=60)["restore"]
                viewer.shot("slicer-next-draft-offered")
                viewer.click(place)
                viewer.mask_is(samples[identifier].mask)
                # The draft brings the time and the edits it was left with. The click was
                # time at work, and restoring the draft is no edit of its own.
                again = viewer.feature(lambda v: v["correction"][0] > held["active_seconds"])
                assert again["correction"][1] == held["edits"]
                restored.append(identifier)

            def ready(name):
                viewer.in_view()
                viewer.feature(lambda v: name in v["moving_on"])

            # Next sample right after an edit: the edit is in the draft before the sample
            # is left, and the sample is not submitted.
            annotate(first)
            # Typing the prompt was time at work, and the model's answer is one edit.
            viewer.feature(lambda v: v["correction"][0] >= 1 and v["correction"][1] == 1)
            second = waiting(first)
            ready("Next sample")
            viewer.press("Alt+Shift+N")
            viewer.state(lambda v: v["asset_id"] == second["asset_id"], timeout=90)
            # Another sample starts from nothing.
            arrived = viewer.feature(lambda v: v["asset_id"] == second["asset_id"])
            began = time.monotonic()
            assert arrived["correction"] == [0, 0]
            assert revision(first) == 0 and draft(first) == samples[first].mask.tobytes()
            # The draft keeps what the panel measured, and the proposal the mask began as.
            left = slot(first)
            (proposal,) = stack.app.state.services.store.list(Proposal, project_id)
            assert left["active_seconds"] >= 1 and left["edits"] == 1
            assert (proposal.asset_id, proposal.status) == (first, "pending")
            assert left["proposal_id"] == proposal.id
            said = viewer.state()["history"]
            assert f"Opening the next sample: {shown(second)}." in said
            viewer.shot("slicer-next-sample")

            # Submit and next: the server has the revision, then the next sample opens
            # without the question whether to exit.
            arrive(second["asset_id"])
            ready("Submit and next")
            # The person looks away for longer than the cut-off: the time stands still.
            viewer.page.wait_for_timeout(4000)
            measured = viewer.feature()["correction"]
            viewer.page.wait_for_timeout(3000)
            assert viewer.feature()["correction"] == measured and measured[1] == 1
            viewer.press("Alt+Shift+Enter")
            until(lambda: revision(second["asset_id"]) == 1)
            # The server keeps what the panel measured with the submitted mask: time at
            # work, which is less than the time the sample was open.
            ((seconds, edits),) = effort(second["asset_id"])
            assert seconds in (measured[0], measured[0] + 1) and edits == 1
            assert 0 < seconds < time.monotonic() - began - 3
            third = waiting(second["asset_id"])
            viewer.state(lambda v: v["asset_id"] == third["asset_id"], timeout=90)
            arrived = viewer.feature(lambda v: v["asset_id"] == third["asset_id"])
            assert arrived["correction"] == [0, 0]
            current = viewer.state()
            assert not current["dialog"]
            assert "Revision 1 saved. Awaiting reviewer acceptance." in current["history"]
            assert f"Opening the next sample: {shown(third)}." in current["history"]
            viewer.shot("slicer-submit-and-next")

            # A plain submission offers the next sample beside exiting and staying.
            arrive(third["asset_id"])
            ready("Submit and next")
            viewer.press("Alt+Shift+S")
            until(lambda: revision(third["asset_id"]) == 1)
            ((seconds, edits),) = effort(third["asset_id"])
            assert seconds > 0 and edits == 1
            # The sample stays open. Its next revision starts from nothing but the moment
            # after the keys that submitted it.
            again = viewer.feature(lambda v: v["correction"][1] == 0)
            assert again["correction"][0] <= 2
            dialog = viewer.state(lambda v: "Keep working" in v["dialog"], timeout=60)["dialog"]
            assert set(dialog) == {"Next sample", "Exit Slicer", "Keep working"}
            viewer.shot("slicer-submitted-offers-next")
            last = waiting(third["asset_id"])
            viewer.click(dialog["Next sample"])
            arrive(last["asset_id"])

            # Nothing else waits: the server's sentence, and the sample stays open.
            assert waiting(last["asset_id"]) is None
            ready("Next sample")
            viewer.press("Alt+Shift+N")
            viewer.state(lambda v: v["history"].rstrip().endswith(NOTHING), timeout=60)
            assert (
                viewer.state()["asset_id"] == last["asset_id"] and revision(last["asset_id"]) == 0
            )
            viewer.shot("slicer-next-nothing-waiting")
            # After the last submission the same sentence comes with the choice to exit.
            ready("Submit and next")
            viewer.click(viewer.feature()["moving_on"]["Submit and next"])
            until(lambda: revision(last["asset_id"]) == 1)
            dialog = viewer.state(lambda v: "Keep working" in v["dialog"], timeout=60)["dialog"]
            assert set(dialog) == {"Exit Slicer", "Keep working"}
            assert viewer.feature(lambda v: v["dialog_text"])["dialog_text"] == NOTHING
            viewer.shot("slicer-next-nothing-left")
            viewer.keep_working()

            # The sample that Next sample left came back with the work done on it. What is
            # kept with its mask counts the time and the edit from before it was left, and
            # names the proposal that the draft began as.
            assert restored == [first] and last["asset_id"] == first
            (kept,) = records(first)
            assert kept.active_seconds > left["active_seconds"] and kept.edits == 1
            assert (kept.proposal_id, [kept.model_id]) == (proposal.id, proposal.model_ids)
            decided = stack.app.state.services.store.get(Proposal, proposal.id)
            assert decided.status == "accepted"
            for identifier, sample in samples.items():
                saved = client.get(f"/api/assets/{identifier}")
                assert saved["revision"] == 1
                path = f"/api/annotations/{saved['annotation_id']}/mask.bin"
                assert client.http.get(path).content == sample.mask.tobytes()
        finally:
            close_browser(browser, context, stack, "next")


def test_slicer_reviewer_decides_and_goes_on_in_a_browser_desktop(slicer_desktop, monkeypatch):
    from playwright.sync_api import sync_playwright

    stack, client = slicer_desktop
    project_id, samples = queue_project(stack, client, monkeypatch)
    for identifier, sample in samples.items():
        client.post(
            f"/api/assets/{identifier}/review",
            {"base_revision": 0, "mask": sample.mask.tolist(), "covered_labels": [0, 1]},
        )

    def waiting(current):
        query = f"viewer=slicer&mode=review&current={current}"
        return client.get(f"/api/projects/{project_id}/next-sample?{query}")["next"]

    def decisions():
        found = client.get(f"/api/projects/{project_id}/decisions")
        return [(decision["verdict"], decision["comment"]) for decision in found]

    with sync_playwright() as playwright:
        browser, context, page = desktop_browser(playwright, stack)
        try:
            page.goto(f"{stack.url}/reviews?project={project_id}")
            first = next(iter(samples))
            viewer = Viewer(stack, page, samples[first].name)
            viewer.state(
                lambda v: (
                    v["asset_id"] == first
                    and v["mode"] == "review"
                    and len(v["review_actions"]) == 2
                )
            )
            features = viewer.feature(lambda v: len(v["moving_on"]) == 3)
            # A reviewer decides and goes on. Enter is the decision that accepts.
            assert list(features["moving_on"]) == [
                "Accept current mask and next",
                "Request changes and next",
                "Next sample",
            ]
            assert features["tooltips"]["good_next_button"].endswith("(Alt+Shift+Enter)")
            assert "Alt+Shift" not in features["tooltips"]["bad_next_button"]
            assert features["tooltips"]["next_button"].endswith("(Alt+Shift+N)")
            viewer.shot("slicer-next-reviewer")

            viewer.in_view()
            viewer.press("Alt+Shift+Enter")
            until(lambda: len(decisions()) == 1)
            assert decisions() == [("accepted", "")]
            second = waiting(first)
            viewer.state(
                lambda v: v["asset_id"] == second["asset_id"] and len(v["review_actions"]) == 2,
                timeout=90,
            )
            current = viewer.state()
            assert not current["dialog"] and "Review saved: Good" in current["history"]
            assert f"Opening the next sample: {shown(second)}." in current["history"]
            viewer.shot("slicer-accept-and-next")

            # The other decision takes its comment along and goes on as well.
            features = viewer.feature(
                lambda v: (
                    v["asset_id"] == second["asset_id"]
                    and "Request changes and next" in v["moving_on"]
                )
            )
            viewer.click(features["places"]["comment"])
            viewer.feature(lambda v: v["comment_focused"])
            viewer.page.keyboard.type("Trim the upper pole")
            viewer.feature(lambda v: v["comment"] == "Trim the upper pole")
            viewer.click(features["moving_on"]["Request changes and next"])
            until(lambda: len(decisions()) == 2)
            assert decisions()[-1] == ("changes_requested", "Trim the upper pole")
            third = waiting(second["asset_id"])
            viewer.state(
                lambda v: v["asset_id"] == third["asset_id"] and len(v["review_actions"]) == 2,
                timeout=90,
            )
            viewer.shot("slicer-request-changes-and-next")

            # The last one that waits: Next sample has nowhere to go and says so.
            assert waiting(third["asset_id"]) is None
            viewer.feature(
                lambda v: v["asset_id"] == third["asset_id"] and "Next sample" in v["moving_on"]
            )
            viewer.in_view()
            viewer.press("Alt+Shift+N")
            viewer.state(lambda v: v["history"].rstrip().endswith(NOTHING), timeout=60)
            assert viewer.state()["asset_id"] == third["asset_id"] and len(decisions()) == 2
            viewer.press("Alt+Shift+Enter")
            until(lambda: len(decisions()) == 3)
            dialog = viewer.state(lambda v: "Keep working" in v["dialog"], timeout=60)["dialog"]
            assert set(dialog) == {"Exit Slicer", "Keep working"}
            assert viewer.feature(lambda v: v["dialog_text"])["dialog_text"] == NOTHING
            viewer.shot("slicer-review-nothing-left")
            viewer.keep_working()
            assert [verdict for verdict, _comment in decisions()] == [
                "accepted",
                "changes_requested",
                "accepted",
            ]
        finally:
            close_browser(browser, context, stack, "review-next")


STROKE_TOOLS = {"+ Scribble", "− Scribble", "Lasso"}


def stroke_project(stack, client, monkeypatch):
    """Two bright spheres in noise, and nnInteractive: its stand-in unless the GPU run is on."""
    service = stack.app.state.services
    service.presets.enabled = True
    project = client.post(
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
    grid = np.stack(np.meshgrid(np.arange(72), np.arange(64), np.arange(40), indexing="ij"))
    spheres = [
        ((grid - np.reshape(center, (3, 1, 1, 1))) ** 2).sum(axis=0) <= radius**2
        for center, radius in (((22, 22, 20), 10), ((50, 42, 20), 9))
    ]
    values = np.random.default_rng(7).normal(-900, 20, grid.shape[1:])
    values[spheres[0] | spheres[1]] += 1100
    asset = add_volume(client, project["id"], "Spheres.nii.gz", values.astype(np.int16), np.eye(4))
    calls = []

    class Outlined:
        """In place of the model: the box around each include stroke, less each exclude one."""

        def predict_prompted(self, image, label, model, spatial, plane, full, progress):
            calls.append((label, spatial, full))
            mask = np.zeros(image.shape[:-1], np.uint8)
            strokes = [*spatial.lassos, *spatial.scribbles]
            for stroke in sorted(strokes, key=lambda item: not item.positive):
                points = np.rint(np.asarray(stroke.coordinates)).astype(int)
                low, high = points.min(axis=0), points.max(axis=0) + 1
                mask[low[0] : high[0], low[1] : high[1], low[2] : high[2]] = (
                    label if stroke.positive else 0
                )
            return Prediction(mask)

    if not REAL_NNINTERACTIVE:
        monkeypatch.setattr(service.models, "spatial_provider", lambda model: Outlined())
    return project, asset, spheres, calls


def drawn(hint):
    """A hint without whether it is the selected one, which follows the last stroke."""
    return {name: value for name, value in hint.items() if name != "selected"}


def overlap(mask, truth):
    return 2 * np.count_nonzero(mask & truth) / max(1, mask.sum() + truth.sum())


def test_slicer_scribble_and_lasso_in_a_browser_desktop(slicer_desktop, monkeypatch):
    """Strokes drawn in Slicer reach the model: a lasso, an include and an exclude scribble.

    With MONAILABEL_TEST_NNINTERACTIVE_GPU=1 the model is the real nnInteractive on a GPU.
    """
    from playwright.sync_api import sync_playwright

    stack, client = slicer_desktop
    project, asset, (first, second), calls = stroke_project(stack, client, monkeypatch)
    service = stack.app.state.services
    affine, shape = asset["affine"], asset["spatial_shape"]
    patience = 900 if REAL_NNINTERACTIVE else 90

    def proposals():
        return {item.id: item for item in service.store.list(Proposal, project["id"])}

    with sync_playwright() as playwright:
        browser, context, page = desktop_browser(playwright, stack)
        try:
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, asset["name"])
            state = viewer.state(lambda v: v["asset_id"] == asset["id"] and bool(v["model_names"]))

            def choose(name):
                viewer.click(viewer.state()["model_selector"])
                viewer.page.keyboard.type(name)
                viewer.press("Enter")
                found = viewer.state(lambda v: v["selected_model"] == name, timeout=30)
                # Qt lays out the toolbar of the model after closing its popup.
                viewer.page.wait_for_timeout(400)
                return found

            def target(name):
                viewer.click(viewer.state()["target_selector"])
                for keys in ("Home", "Shift+End", "Backspace"):
                    viewer.press(keys)
                viewer.page.keyboard.type(name)
                viewer.press("Enter")
                return viewer.state(lambda v: v["interaction_target"] == name, timeout=30)

            def draw(tool, mode, voxels):
                """Take the tool from the toolbar and drag through these voxels of the slice."""
                buttons = viewer.state(lambda v: tool in v["hint_buttons"])["hint_buttons"]
                viewer.click(buttons[tool])
                viewer.state(lambda v: v["interaction_mode"] == mode, timeout=15)
                viewer.feature(lambda v: v["stroke_tool"])
                viewer.drag([viewer.voxel(affine, i, j, index) for i, j in voxels])

            def update(label, press):
                """Run the model on what is drawn. Its proposal, and where it put the label."""
                known = proposals()
                applied = viewer.state()["history"].count("Proposal applied")
                press()
                made = until(lambda: set(proposals()) - set(known), timeout=patience)
                viewer.state(
                    lambda v: v["history"].count("Proposal applied") == applied + 1,
                    timeout=patience,
                )
                (identifier,) = made
                content = client.http.get(f"/api/proposals/{identifier}/mask.bin").content
                mask = np.frombuffer(content, np.uint8).reshape(shape)
                return proposals()[identifier].spatial_prompt, mask == label

            # A model that takes points and a box shows no stroke tool.
            other = next(name for name in state["model_names"] if name.startswith("SAM"))
            state = choose(other)
            assert "+ Point" in state["hint_buttons"]
            assert not STROKE_TOOLS & set(state["hint_buttons"])
            assert not viewer.feature()["update"]["below"]
            state = choose("nnInteractive")
            assert set(state["hint_buttons"]) >= STROKE_TOOLS
            # A smaller desktop leaves the dock its narrowest, without room for Update beside
            # six tools. It is below them with its whole label, and Slicer still fits the desktop.
            viewer.page.set_viewport_size({"width": 1440, "height": 960})
            fitted = viewer.feature(lambda v: v["update"]["window"] < 1500)["update"]
            assert fitted["text"] == "Update volume" and fitted["width"] >= fitted["needs"], fitted
            assert fitted["below"] and fitted["window"] <= 1440, fitted
            viewer.page.set_viewport_size({"width": 1600, "height": 1000})
            viewer.feature(lambda v: v["update"]["window"] > 1500)
            state = target("Spleen")
            axis, index = state["slice"]["axis"], state["slice"]["index"]
            assert axis == 2 and abs(index - 20) <= 1
            viewer.shot("slicer-stroke-tools")

            # A lasso around the first sphere, on the slice that is shown.
            angles = np.linspace(0, 5.9, 28)
            draw("Lasso", "lasso", [(22 + 13 * np.cos(a), 22 + 13 * np.sin(a)) for a in angles])
            state = viewer.state(lambda v: len(v["spatial_objects"]) == 1, timeout=30)
            (lasso,) = map(drawn, state["spatial_objects"])
            ring = np.asarray(lasso["coordinates"])
            assert (lasso["kind"], lasso["target"], lasso["positive"]) == ("lasso", "Spleen", True)
            assert 6 <= len(ring) <= 64 and set(ring[:, 2]) == {index}
            assert np.abs(np.hypot(ring[:, 0] - 22, ring[:, 1] - 22) - 13).max() < 2
            viewer.shot("slicer-stroke-lasso")
            prompt, spleen = update(1, lambda: viewer.click(state["hint_buttons"]["Update"]))
            assert [item.coordinates for item in prompt.lassos] == [lasso["coordinates"]]
            assert prompt.scribbles == [] and prompt.points == [] and prompt.box is None
            if REAL_NNINTERACTIVE:
                # One outline on one slice segments the sphere through the volume.
                assert overlap(spleen, first) > 0.85 and not (spleen & second).any()
            else:
                assert calls[-1][0] == 1 and calls[-1][2] and spleen[11:34, 11:34, index].all()
            state = viewer.state(lambda v: 1 in v["mask_labels"], timeout=60)
            assert state["mask_counts"]["1"] == int(spleen.sum())
            viewer.shot("slicer-stroke-lasso-mask")

            # Another label keeps its own strokes: an include scribble in the second sphere.
            state = target("Liver")
            assert "Spleen" not in state["visible_targets"]
            draw("+ Scribble", "positive_scribble", [(44, 38), (48, 41), (52, 43), (56, 46)])
            state = viewer.state(lambda v: len(v["spatial_objects"]) == 2, timeout=30)
            scribble = state["spatial_objects"][-1]
            assert (scribble["kind"], scribble["target"]) == ("scribble", "Liver")
            # The lasso of the other label is still sent, as it was drawn.
            assert scribble["positive"] is True and drawn(state["spatial_objects"][0]) == lasso
            prompt, whole = update(2, lambda: viewer.press("Alt+Shift+U"))
            assert [item.coordinates for item in prompt.scribbles] == [scribble["coordinates"]]
            assert prompt.lassos == [] and prompt.scribbles[0].positive
            if REAL_NNINTERACTIVE:
                assert overlap(whole, second) > 0.85 and not (whole & first).any()
            else:
                assert calls[-1][0] == 2 and whole[45:56, 39:46, index].all()
            state = viewer.state(lambda v: 2 in v["mask_labels"], timeout=60)
            assert state["mask_counts"]["1"] == int(spleen.sum()), "the other label changed"
            viewer.shot("slicer-stroke-scribble-mask")

            # An exclude scribble takes the part it was drawn in out of the result.
            draw(
                "− Scribble",
                "negative_scribble",
                [(52, 36), (55, 39), (57, 42), (55, 45), (52, 48)],
            )
            state = viewer.state(lambda v: len(v["spatial_objects"]) == 3, timeout=30)
            exclude = state["spatial_objects"][-1]
            assert (exclude["kind"], exclude["target"], exclude["positive"]) == (
                "scribble",
                "Liver",
                False,
            )
            prompt, cut = update(2, lambda: viewer.press("Alt+Shift+U"))
            assert [item.positive for item in prompt.scribbles] == [True, False]
            if REAL_NNINTERACTIVE:
                assert cut[52:].sum() < 0.7 * whole[52:].sum()
                assert cut[:49].sum() > 0.8 * whole[:49].sum()
            else:
                assert cut.sum() < whole.sum() and not cut[53:57, 37:48, index].any()
            viewer.shot("slicer-stroke-exclude-mask")
            assert viewer.feature()["strokes"] == [
                ["lasso", "Spleen", "include", len(lasso["coordinates"]), False],
                ["scribble", "Liver", "include", len(scribble["coordinates"]), True],
                ["scribble", "Liver", "exclude", len(exclude["coordinates"]), True],
            ]

            # The chat picks up a tool and clears what was drawn. It never draws.
            viewer.ask("Draw a lasso on the liver.", "set_interaction_mode", mode="lasso")
            state = viewer.state(lambda v: v["interaction_mode"] == "lasso", timeout=60)
            assert "Activating lasso prompts for Liver." in state["history"]
            assert viewer.feature(lambda v: v["stroke_tool"])["stroke_tool"]
            viewer.ask(
                "Clear the liver scribbles.",
                "edit_spatial_prompts",
                operation="clear",
                kind="scribble",
                polarity="all",
                target="Liver",
            )
            state = viewer.state(lambda v: len(v["spatial_objects"]) == 1, timeout=60)
            assert [drawn(item) for item in state["spatial_objects"]] == [lasso]
            assert state["interaction_mode"] == "navigate"
            assert not viewer.feature(lambda v: not v["stroke_tool"])["stroke_tool"]
            viewer.shot("slicer-stroke-cleared")
            # Nothing of this was submitted.
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0
        finally:
            close_browser(browser, context, stack, "strokes")


def revised_sample(stack, client, install_test_model):
    """The first generated volume, submitted twice, with a colleague's open pin on it."""
    project_id = small_project(client)["project_id"]
    install_test_model(stack.app.state.services, project_id)
    asset = client.get(f"/api/projects/{project_id}/assets")[0]
    first = np.asarray(reference_mask(asset["id"]), dtype=np.uint8)
    # The second revision adds a corner to slice 2 and takes the first structure off slice 5.
    second = first.copy()
    second[0:3, 0:4, 2] = 1
    second[..., 5][second[..., 5] == 1] = 0
    for revision, mask in enumerate((first, second)):
        client.post(
            f"/api/assets/{asset['id']}/review",
            {"base_revision": revision, "mask": mask.tolist(), "covered_labels": [0, 1, 2]},
        )
    # A colleague's pin in the middle of the first structure on slice 6.
    inside = np.argwhere(second[..., 6] == 1)
    marked = [int(value) for value in inside[len(inside) // 2]] + [6]
    client.post(
        f"/api/assets/{asset['id']}/pins",
        {
            "base_revision": 2,
            "position": marked,
            "label_id": 1,
            "message": "Check this edge.",
            "help_requested": False,
        },
    )
    return project_id, asset, first, second, marked


def test_slicer_annotation_session_shows_nothing_of_review(slicer_desktop, install_test_model):
    from playwright.sync_api import sync_playwright

    stack, client = slicer_desktop
    project_id, asset, _first, second, _marked = revised_sample(stack, client, install_test_model)
    # A reviewer returned the second revision.
    submitted = client.get(f"/api/assets/{asset['id']}")["annotation_id"]
    client.post(
        f"/api/annotations/{submitted}/decision",
        {"verdict": "changes_requested", "comment": "Trim the lower pole"},
    )
    reviewing = [
        "review_comment",
        "good_button",
        "bad_button",
        "good_next_button",
        "bad_next_button",
    ]
    prompt = "Accept this segmentation"

    def decisions():
        return [d["verdict"] for d in client.get(f"/api/projects/{project_id}/decisions")]

    with sync_playwright() as playwright:
        browser, context, page = desktop_browser(playwright, stack)
        try:
            # The account is a manager, who may annotate and review. It opens the sample to
            # annotate: the panel has what that needs and nothing of review, although the
            # sample has a submission, an earlier revision and an open pin.
            page.goto(f"{stack.url}/datasets?project={project_id}")
            viewer = Viewer(stack, page, asset["name"])
            opened = viewer.state(lambda v: v["revision"] == 2 and v["mode"] == "annotation")
            viewer.mask_is(second)
            features = viewer.feature(lambda v: len(v["moving_on"]) == 2)
            assert list(features["moving_on"]) == ["Submit and next", "Next sample"]
            assert opened["review_actions"] == [] and features["review"] == []
            assert features["aids"] == {"way_in": None, "shown": False, "widgets": []}
            # Nor is the reviewer's decision told here: the annotator reads it in My Work.
            assert "Latest review decision" not in opened["history"]
            viewer.shot("slicer-annotation-mode-manager")
            # The keys of a decision do nothing.
            viewer.in_view()
            for keys in ("Alt+Shift+G", "Alt+Shift+R"):
                viewer.press(keys)
            viewer.page.wait_for_timeout(3000)
            # Nor is the chat offered a review: asked for one, it records nothing.
            viewer.ask(prompt, "review_annotation", verdict="accepted")
            said = viewer.state(lambda v: f"You: {prompt}" in v["history"], timeout=60)
            answer = said["history"].rsplit(f"You: {prompt}", 1)[1].strip()
            assert answer and "Review saved" not in said["history"] and not said["dialog"]
            assert decisions() == ["changes_requested"]
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 2
            viewer.mask_is(second)
            viewer.shot("slicer-annotation-mode-review-refused")

            # The same sample opened from Reviews: the decisions, the comment and the way in
            # to the review aids are there, and the chat records the decision.
            page.goto(f"{stack.url}/reviews?project={project_id}")
            page.locator("#review-filter").select_option("changes_requested")
            review = Viewer(stack, page, asset["name"])
            review.state(
                lambda v: (
                    v["revision"] == 2 and v["mode"] == "review" and len(v["review_actions"]) == 2
                )
            )
            features = review.feature(
                lambda v: v["aids"]["way_in"] and "pin" in v["aids"]["way_in"][0]
            )
            assert features["review"] == reviewing
            assert features["aids"]["way_in"][0] == "Review aids · 1 open pin"
            assert list(features["moving_on"]) == [
                "Accept current mask and next",
                "Request changes and next",
                "Next sample",
            ]
            review.shot("slicer-review-mode-manager")
            review.ask(prompt)
            review.state(lambda v: "Review saved: Good" in v["history"], timeout=60)
            assert decisions() == ["changes_requested", "accepted"]
            review.keep_working()
        finally:
            close_browser(browser, context, stack, "annotation-mode")


def test_slicer_review_aids_in_a_browser_desktop(slicer_desktop, install_test_model):
    from playwright.sync_api import sync_playwright

    stack, client = slicer_desktop
    project_id, asset, first, second, marked = revised_sample(stack, client, install_test_model)
    names = [label["name"] for label in client.get(f"/api/projects/{project_id}")["labels"][1:]]
    affine = asset["affine"]

    def saved():
        return client.get(f"/api/assets/{asset['id']}")

    def pins():
        return client.get(f"/api/assets/{asset['id']}/pins")

    def stored(kind):
        with stack.app.state.services.store.reading() as db:
            rows = db.connection.execute("SELECT data FROM records WHERE kind=?", (kind,))
            return [json.loads(row[0]) for row in rows.fetchall()]

    def model_jobs():
        """The jobs that ran a model. Opening the desktop is a job of its own."""
        return [job for job in stored("Job") if job["kind"] != "viewer"]

    def world(position):
        return [round(float(value), 3) for value in (np.asarray(affine) @ [*position, 1.0])[:3]]

    with sync_playwright() as playwright:
        browser, context, page = desktop_browser(playwright, stack)
        try:
            # The aids are a reviewer's: the sample is opened from Reviews.
            page.goto(f"{stack.url}/reviews?project={project_id}")
            viewer = Viewer(stack, page, asset["name"])
            viewer.state(lambda v: v["revision"] == 2 and v["mode"] == "review")
            viewer.mask_is(second)

            def aids(check=lambda found: True, timeout=30):
                return viewer.feature(lambda v: check(v["aids"]), timeout)["aids"]

            def press(name, check, timeout=30):
                viewer.click(aids(lambda found: name in found["controls"])["controls"][name])
                return aids(check, timeout)

            def tab(title):
                found = aids()["tabs"]
                viewer.click(next(place for name, place in found.items() if name == title))

            def choose(name, index):
                """Open a list of choices and take one of them with the keyboard."""
                viewer.click(aids(lambda found: name in found["controls"])["controls"][name])
                viewer.page.wait_for_timeout(500)
                for _ in range(index):
                    viewer.press("ArrowDown")
                viewer.press("Enter")

            # The sample has an earlier revision and an open pin: one button leads to the
            # aids, and nothing of them is on screen until it is pressed.
            found = aids(lambda found: found["way_in"] and "pin" in found["way_in"][0])
            assert found["way_in"][0] == "Review aids · 1 open pin" and not found["shown"]
            assert found["comparisons"] == [] and model_jobs() == []
            viewer.shot("slicer-aids-way-in")
            viewer.click(found["way_in"][1])
            found = aids(lambda found: found["shown"] and found["lines"]["aids_places"])
            assert list(found["tabs"]) == ["What changed", "Model", "Labels", "Pins (1)"]

            # What changed, and the slice it changed on.
            assert found["changes"].splitlines()[0] == "Since revision 1:"
            assert f"{names[0]}: 12 voxels added, 87 removed" in found["changes"]
            assert found["lines"]["aids_places"] == [
                f"K 2 · {names[0]} +12 −0",
                f"K 5 · {names[0]} +0 −87",
            ]
            viewer.click(found["rows"]["aids_places"][1])
            found = aids(lambda found: found["status"].startswith("Showing I "))
            place = [int(part) for part in found["status"][8:-1].replace(",", "").split()[1::2]]
            assert place[2] == 5 and first[tuple(place)] == 1 and second[tuple(place)] == 0
            assert found["crosshair"] == world(place)
            viewer.state(lambda v: v["slice"]["index"] == 5, timeout=15)
            viewer.shot("slicer-aids-changed-slice")

            # The earlier revision is an outline beside the mask. The mask stays the viewer's.
            found = press("aids_earlier", lambda found: found["comparisons"])
            assert found["comparisons"] == ["Revision 1 · comparison"]
            assert "aids_earlier" in found["checked"]
            assert found["way_in"][0] == "Review aids · 1 open pin · comparison shown"
            viewer.mask_is(second)
            viewer.shot("slicer-aids-earlier-revision")

            # No model mask is stored, and none was made by opening and reading.
            tab("Model")
            found = aids(lambda found: "aids_compare" in found["controls"])
            assert found["against"] == "No model mask is stored for this sample."
            assert found["models"] == ["Choose a model…", "Test segmenter"]
            assert model_jobs() == [] and stored("Proposal") == []
            # A model runs because the person asks, and its mask is shown, not applied.
            choose("aids_models", 1)
            aids(lambda found: found["model"] == 1)
            found = press(
                "aids_compare",
                lambda found: found["comparisons"] == ["Test segmenter · comparison"],
                timeout=120,
            )
            assert found["status"] == "Showing the comparison with Test segmenter."
            assert found["masks"][0].startswith("Test segmenter · ")
            assert found["against"].startswith("Against the model mask shown:")
            assert "aids_model_show" in found["checked"] and "aids_earlier" not in found["checked"]
            (job,) = model_jobs()
            (made,) = stored("Proposal")
            assert job["kind"] == "model_comparison" and made["status"] == "comparison"
            assert saved()["revision"] == 2
            viewer.mask_is(second)
            assert "Proposal applied" not in viewer.state()["history"]
            viewer.shot("slicer-aids-model-comparison")

            # Pins: the colleague's pin is gone to, one is added where the image is clicked.
            tab("Pins (1)")
            found = aids(lambda found: found["rows"]["aids_pins"])
            where, author = "I {}, J {}, K {}".format(*marked), pins()[0]["author"]
            assert found["lines"]["aids_pins"] == [
                f"Check this edge. — {author} · {where} · {names[0]}"
            ]
            viewer.click(found["rows"]["aids_pins"][0])
            found = press("aids_pin_go", lambda found: found["crosshair"] == world(marked))
            viewer.state(lambda v: v["slice"]["index"] == 6, timeout=15)
            press("aids_pin_pick", lambda found: "aids_pin_pick" in found["checked"])
            chosen = [marked[0] + 3, marked[1] + 2, 6]
            # The probe has the view as it is on the pin's slice.
            viewer.feature(lambda v: abs(v["view"]["xy_to_ras"][11] - world(marked)[2]) < 0.001)
            viewer.click(viewer.voxel(affine, *chosen))
            found = aids(lambda found: found["place"])
            assert found["place"] == chosen and "aids_pin_pick" not in found["checked"]
            viewer.mask_is(second)
            viewer.click(found["controls"]["aids_pin_note"])
            viewer.page.keyboard.type("Is this the edge?")
            aids(lambda found: found["note"] == "Is this the edge?")
            found = press("aids_pin_add", lambda found: len(found["lines"]["aids_pins"]) == 2)
            assert found["status"] == "Pin added at I {}, J {}, K {}.".format(*chosen)
            assert list(found["tabs"])[3] == "Pins (2)" and found["note"] == ""
            added = pins()[1]
            assert added["position"] == chosen and added["base_revision"] == 2
            assert added["message"] == "Is this the edge?" and added["label_id"] is None
            viewer.shot("slicer-aids-pins")
            viewer.click(found["rows"]["aids_pins"][1])
            found = press("aids_pin_resolve", lambda found: len(found["lines"]["aids_pins"]) == 1)
            assert found["status"] == "Pin resolved."
            assert [pin["message"] for pin in pins()] == ["Check this edge."]

            # Coverage answers go to the server with the acceptance of the viewer's mask.
            tab("Labels")
            found = aids(lambda found: found["rows"]["aids_structures"])
            assert found["lines"]["aids_structures"] == [f"{name} · Present" for name in names]
            assert found["coverage"] == "Accept with coverage"
            assert "aids_coverage" not in found["controls"]
            viewer.click(found["rows"]["aids_structures"][0])
            choose("aids_answer", 1)
            aids(lambda found: found["answer"] == 1)
            viewer.click(found["rows"]["aids_structures"][1])
            aids(lambda found: found["answer"] == 0)
            choose("aids_answer", 3)
            found = aids(
                lambda found: found["answer"] == 3 and "aids_coverage" in found["controls"]
            )
            assert found["lines"]["aids_structures"] == [
                f"{names[0]} · Present · your answer: Present",
                f"{names[1]} · Present · your answer: Uncertain",
            ]
            viewer.shot("slicer-aids-coverage")
            viewer.click(found["controls"]["aids_coverage"])
            until(lambda: saved()["revision"] == 3)
            viewer.keep_working()
            # The answers differ from what was submitted, so the acceptance is a revision of
            # its own, and it is the reviewer's Good.
            (decision,) = client.get(f"/api/projects/{project_id}/decisions")
            assert decision["verdict"] == "accepted"
            assert decision["annotation_id"] == saved()["annotation_id"]
            assert "Review saved: Good · revision 3." in viewer.state()["history"]
            path = f"/api/annotations/{saved()['annotation_id']}/mask.bin"
            # What was accepted is the mask of the viewer: no comparison is in it.
            assert client.http.get(path).content == second.tobytes()
            states = client.get(f"/api/assets/{asset['id']}/coverage")["structures"]
            assert [item["state"] for item in states] == ["present", "uncertain"]
            # The comparison belonged to the revision that was left.
            found = aids(
                lambda found: found["comparisons"] == [] and found["lines"]["aids_structures"],
                timeout=60,
            )
            assert found["lines"]["aids_structures"] == [
                f"{names[0]} · Present",
                f"{names[1]} · Uncertain",
            ]
            viewer.shot("slicer-aids-submitted")
        finally:
            close_browser(browser, context, stack, "aids")
