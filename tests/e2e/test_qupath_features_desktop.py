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

"""The QuPath panel's viewer features in real QuPath, with a browser's keyboard and mouse."""

import io
import os
import secrets
import time

import numpy as np
import pytest
import test_browser_desktop as desktops
from PIL import Image
from test_video_cvat import login_workspace

from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.models import ModelRecord, ObjectClassification, Proposal
from monailabel.core.ports import Prediction
from monailabel.server.desktops.models import DesktopSession
from monailabel.viewers import browser_desktop

pytestmark = pytest.mark.desktop_e2e

# The fixture of the desktop suite: a disposable workspace whose desktops report their state.
desktop_stack = desktops.desktop_stack

FEATURE_PROBE = """
        // Test observation only; the production panel handles all viewer actions.
        def hostKeys = null
        def displaced = [false]
        def features = new javafx.animation.Timeline()
        features.cycleCount = javafx.animation.Timeline.INDEFINITE
        features.keyFrames.add(new javafx.animation.KeyFrame(
            javafx.util.Duration.millis(300), { tick ->
            if (!panel?.asset || !panel.imageData) return
            try {
                // A check that waits past the cut-off of the correction clock shortens it.
                def cutOff = new File('/session/correction-idle')
                if (cutOff.exists()) panel.time.idle = cutOff.text.trim() as long
                // And a check of what counts with the sample's image closed closes it: QuPath
                // has no key for View > Multi-view > Close viewer.
                if (new File('/session/close-image').exists() && qupath.imageData != null)
                    qupath.viewer.setImageData(null)
                if (hostKeys == null) {
                    // Every key combination QuPath registered: its menus and its scene.
                    def found = []
                    def walk
                    walk = { items -> items.each { item ->
                        if (item.accelerator) found << item.accelerator
                        if (item instanceof javafx.scene.control.Menu) walk(item.items)
                    } }
                    walk(qupath.menuBar.menus)
                    found.addAll(qupath.stage.scene.accelerators.keySet())
                    def press = { code, shift, control, alt ->
                        new javafx.scene.input.KeyEvent(javafx.scene.input.KeyEvent.KEY_PRESSED,
                            '', '', code, shift, control, alt, false)
                    }
                    hostKeys = [count: found.collect { it.toString() }.unique().size(),
                        taken: PanelShortcuts.KEYS.collectMany { name, code ->
                            found.findAll { it.match(press(code, true, false, true)) }.collect {
                                name + ' = ' + it
                            }
                        },
                        save: found.findAll {
                            it.match(press(javafx.scene.input.KeyCode.S, false, true, false))
                        }.collect { it.toString() }]
                }
                def center = { node ->
                    def b = node.boundsInLocal
                    def p = node.localToScreen(b.minX + b.width / 2, b.minY + b.height / 2)
                    p == null ? null : [p.x, p.y]
                }
                // Where a control is laid out; a focus ring is drawn around that and moves nothing.
                def place = { node ->
                    def b = node.localToScreen(node.layoutBounds)
                    b == null ? null : [Math.round(b.minX), Math.round(b.minY),
                                        Math.round(b.width), Math.round(b.height)]
                }
                def owner = javafx.stage.Window.windows.find { it.focused }?.scene?.focusOwner
                def robot = new javafx.scene.robot.Robot()
                def view = qupath.viewer.view
                // The colors on the screen around three points of each labelled object's
                // outline: the line is two pixels wide, so one pixel has its color unmixed.
                def edges = panel.imageData.hierarchy.annotationObjects.findAll {
                    it.pathClass != null
                }.collect { object ->
                    def roi = object.ROI
                    [cls: object.pathClass.toString(), pixels: [
                        [roi.boundsX, roi.boundsY + roi.boundsHeight / 2],
                        [roi.boundsX + roi.boundsWidth, roi.boundsY + roi.boundsHeight / 2],
                        [roi.boundsX + roi.boundsWidth / 2, roi.boundsY + roi.boundsHeight],
                    ].collect { p ->
                        def at = qupath.viewer.imagePointToComponentPoint(
                            new java.awt.geom.Point2D.Double(p[0] as double, p[1] as double),
                            null, false)
                        def on = view.localToScreen(at.x, at.y)
                        def block = robot.getScreenCapture(
                            null, Math.round(on.x) - 2, Math.round(on.y) - 2, 5, 5, false)
                        def found = [] as Set
                        for (int i = 0; i < (int) block.width; i++)
                            for (int j = 0; j < (int) block.height; j++)
                                found << String.format(
                                    '%06x', block.pixelReader.getArgb(i, j) & 0xffffff)
                        found.toList()
                    }]
                }
                def tips = { control -> control.tooltip?.text }
                // The Review aids window: what it says, what it draws, and where its controls are.
                def aids = panel.aids
                def reviewAids = null
                if (aids.window != null) {
                    // Once, what a window manager may do to a new window: it is moved to the
                    // corner of the screen as soon as it is seen.
                    if (aids.window.showing && !displaced[0]) {
                        displaced[0] = true
                        aids.window.x = 0; aids.window.y = 0
                    }
                    def port = aids.window.scene.root.localToScreen(
                        aids.window.scene.root.boundsInLocal)
                    def inside = { node ->
                        def c = node == null || node.scene == null ? null : center(node)
                        c != null && port != null && c[0] > port.minX && c[0] < port.maxX - 16 &&
                            c[1] > port.minY + 6 && c[1] < port.maxY - 6 ? c : null
                    }
                    def texts = { part -> part.children.collect { node ->
                        node instanceof javafx.scene.control.Labeled ? node.text :
                        node instanceof javafx.scene.control.ListView ? node.items.join(' ; ') :
                        node instanceof javafx.scene.layout.Pane ? node.children.findAll {
                            it instanceof javafx.scene.control.Labeled
                        }.collect { it.text }.join(' | ') : ''
                    } }
                    def list = aids.changed.children.find {
                        it instanceof javafx.scene.control.ListView
                    }
                    def row = list?.localToScreen(list.boundsInLocal)
                    def resolve = aids.pinned.children.collectMany {
                        it instanceof javafx.scene.layout.Pane ? it.children.findAll { b ->
                            b instanceof javafx.scene.control.Button && b.text == 'Resolve'
                        } : []
                    }
                    // The colors on the screen along one line of the image: the right edge of
                    // the earlier revision in the review test, which the current one has moved.
                    def line = [] as Set
                    [28, 32, 36, 40, 44, 48, 52].each { y ->
                        def at = qupath.viewer.imagePointToComponentPoint(
                            new java.awt.geom.Point2D.Double(90d, y as double), null, false)
                        def on = view.localToScreen(at.x, at.y)
                        def block = robot.getScreenCapture(
                            null, Math.round(on.x) - 2, Math.round(on.y) - 2, 5, 5, false)
                        for (int i = 0; i < (int) block.width; i++)
                            for (int j = 0; j < (int) block.height; j++)
                                line << String.format(
                                    '%06x', block.pixelReader.getArgb(i, j) & 0xffffff)
                    }
                    def frame = view.localToScreen(view.boundsInLocal)
                    reviewAids = [showing: aids.window.showing, note: aids.note.text,
                        title: aids.changedTitle.text, changed: texts(aids.changed),
                        compared: texts(aids.compared), structures: texts(aids.structures),
                        pins: texts(aids.pinned), against: aids.against.text,
                        layers: aids.overlay.layers.collectEntries { k, v -> [(k): v.size()] },
                        overlay_pins: aids.overlay.pins, mark: aids.overlay.mark,
                        job: aids.jobId != null, record: aids.recordButton.text,
                        all: panel.imageData.hierarchy.getAllObjects(false).size(),
                        saved: panel.entry.readHierarchy().getAllObjects(false).size(),
                        answers: aids.answerBoxes.collect { id, answer -> answer.value },
                        open: aids.answerBoxes.collect { id, answer -> answer.showing },
                        reads: aids.ticket, displaced: displaced[0],
                        window: [aids.window.x, aids.window.y, aids.window.width,
                                 aids.window.height],
                        line: line.toList(),
                        view: [qupath.viewer.centerPixelX, qupath.viewer.centerPixelY,
                               qupath.viewer.downsampleFactor, frame.minX, frame.width],
                        at: [refresh: inside(aids.refreshButton), earlier: inside(aids.earlier),
                            model: inside(aids.modelShown), run: inside(aids.runButton),
                            place: row == null ? null : [row.minX + 80, row.minY + 13],
                            record: inside(aids.recordButton), pin_text: inside(aids.pinText),
                            pin: inside(aids.pinButton),
                            resolve: resolve ? inside(resolve.first()) : null,
                            answers: aids.answerBoxes.collect { id, answer -> inside(answer) }]]
                }
                // Where each annotation is on the screen, for a mouse to find it.
                def onScreen = { double x, double y ->
                    def at = qupath.viewer.imagePointToComponentPoint(
                        new java.awt.geom.Point2D.Double(x, y), null, false)
                    def on = view.localToScreen(at.x, at.y)
                    [on.x, on.y]
                }
                def chosen = panel.imageData.hierarchy.selectionModel
                def shapes = panel.imageData.hierarchy.annotationObjects.collect { object ->
                    def roi = object.ROI
                    [cls: String.valueOf(object.pathClass),
                     outline: SelectionRegion.guide(object), selected: chosen.isSelected(object),
                     parts: qupath.lib.roi.RoiTools.splitROI(roi).size(),
                     image: [roi.boundsX, roi.boundsY, roi.boundsWidth, roi.boundsHeight],
                     screen: onScreen(roi.boundsX, roi.boundsY) + onScreen(
                         roi.boundsX + roi.boundsWidth, roi.boundsY + roi.boundsHeight)]
                }
                def shownStatus = panel.status.lookup('.text')
                def oneLine = new javafx.scene.text.Text('Ag')
                oneLine.font = panel.status.font
                new File('/session/features.json').text = Backend.json.toJson([
                    busy: panel.busy,
                    focus: owner?.class?.simpleName,
                    // Which control has the keyboard: a button by its text, a field by its name.
                    focus_on: owner instanceof javafx.scene.control.Labeled && owner.text ?
                        owner.text : owner?.id ?: owner?.accessibleText,
                    panel_focused: owner.is(panel.pane),
                    aids_focused: aids.window != null && owner.is(aids.window.scene.root),
                    prompt_focused: owner.is(panel.prompt),
                    comment_focused: owner.is(panel.reviewComment),
                    history_focused: owner.is(panel.history),
                    image_focused: owner.is(view),
                    mask_visible: qupath.overlayOptions.showAnnotations,
                    mask_selected: panel.shortcuts.maskButton.selected,
                    names: qupath.overlayOptions.showNames,
                    tool: String.valueOf(qupath.toolManager.selectedTool?.name),
                    menu_open: qupath.menuBar.menus.any { it.showing },
                    tooltips: [update: tips(panel.updateButton), submit: tips(panel.submitButton),
                        good: tips(panel.goodButton), bad: tips(panel.badButton),
                        mask: tips(panel.shortcuts.maskButton), target: tips(panel.targetChoice),
                        prompt: tips(panel.prompt), send: tips(panel.sendButton)],
                    host: hostKeys,
                    asset_id: panel.asset.id,
                    effort: [seconds: panel.time.seconds(), edits: panel.time.edits,
                        idle: panel.time.idle],
                    image_open: qupath.imageData != null,
                    aids: reviewAids,
                    next: [tips: [next: tips(panel.next.nextButton),
                            submit: tips(panel.next.submitNext), good: tips(panel.next.goodNext),
                            changes: tips(panel.next.changesNext)],
                        shown: [next: panel.next.nextButton.visible,
                            submit: panel.next.submitNext.visible,
                            good: panel.next.goodNext.visible,
                            changes: panel.next.changesNext.visible]],
                    load: [prepared: [panel.preparedButton.disable, tips(panel.preparedButton)],
                        server: [panel.serverButton.disable, tips(panel.serverButton)]],
                    comment: panel.reviewComment.text,
                    // What the panel shows of review: the comment, the decisions and the way in
                    // to the review aids.
                    review: [comment: panel.reviewComment, good: panel.goodButton,
                        bad: panel.badButton, corrected: panel.correctedButton,
                        good_next: panel.next.goodNext, changes_next: panel.next.changesNext,
                        aids: panel.aids.button].findAll { name, node ->
                        PanelShortcuts.shown(node)
                    }.keySet().toList(),
                    draft_text: panel.draftButton.text,
                    status_tip: panel.status.tooltip?.text,
                    status_lines: shownStatus == null ? 0 : Math.round(
                        shownStatus.layoutBounds.height / oneLine.layoutBounds.height) as int,
                    disabled: [update: panel.updateButton.disable,
                        submit: panel.submitButton.disable, good: panel.goodButton.disable,
                        bad: panel.badButton.disable],
                    floating: panel.floating,
                    tab: qupath.analysisTabPane.selectionModel.selectedItem?.text,
                    tabs: qupath.analysisTabPane.lookupAll('.tab').collectEntries { tab ->
                        def label = tab.lookup('.tab-label')
                        label?.text && center(tab) ? [(label.text): center(tab)] : [:]
                    },
                    places: [image: center(view), history: center(panel.history),
                        comment: center(panel.reviewComment), submit: center(panel.submitButton),
                        pop: center(panel.popButton), aids: center(panel.aids.button),
                        changes_next: center(panel.next.changesNext),
                        good_next: center(panel.next.goodNext),
                        draft: center(panel.draftButton), server: center(panel.serverButton)],
                    bounds: [send: panel.sendButton, cancel: panel.cancelButton,
                        draft: panel.draftButton, autosave: panel.autosave,
                        submit: panel.submitButton, comment: panel.reviewComment,
                        good: panel.goodButton, bad: panel.badButton,
                        corrected: panel.correctedButton, prompt: panel.prompt,
                        status: panel.status, update: panel.updateButton,
                        mask: panel.shortcuts.maskButton, target: panel.targetChoice,
                        model: panel.modelChoice, prepared: panel.preparedButton,
                        server: panel.serverButton, next: panel.next.nextButton,
                        submit_next: panel.next.submitNext, aids: panel.aids.button,
                        history: panel.history].collectEntries { name, node ->
                        [(name): place(node)]
                    },
                    classes: qupath.availablePathClasses.findAll { it?.name }.collect {
                        [it.toString(), String.format('%06x', it.color & 0xffffff)]
                    },
                    // The model and label menus: each model's entry, the versions of the chosen
                    // one and the color shown beside the named label.
                    menus: [model: panel.modelChoice.value?.id,
                        listed: panel.modelChoice.items.findAll { !it.heading }.collect { it.id },
                        versions: !panel.versionChoice.visible ? [] :
                            panel.versionChoice.items.collect { it.id },
                        version: panel.versionChoice.value?.id,
                        target: panel.targetChoice.editor.text,
                        targets: panel.targetChoice.items.collect { it },
                        swatch: !panel.targetSwatch.visible ? null :
                            panel.targetSwatch.fill.toString().substring(2, 8)],
                    edges: edges,
                    shapes: shapes,
                    regions: panel.slideRegions.revisions,
                    image_screen: onScreen(0d, 0d) + onScreen(
                        panel.imageData.server.width as double,
                        panel.imageData.server.height as double),
                    waiting: [regions: panel.submissionRegions.size(),
                        proposals: panel.slideRegions.proposals.size(),
                        job: panel.jobId != null],
                ])
            } catch (Throwable problem) {
                new File('/session/features.json').text = Backend.json.toJson(
                    [error: problem.toString()])
            }
        } as javafx.event.EventHandler))
        features.play()
"""


@pytest.fixture
def qupath_desktop(desktop_stack, tmp_path):
    extension = browser_desktop.RESOURCES / "qupath" / "MonaiLabelExtension.groovy"
    # Only the copy that the desktop suite stages for its containers is extended.
    assert tmp_path in extension.parents
    marker = "void show(QuPathGUI qupath) {"
    text = extension.read_text()
    assert text.count(marker) == 1
    extension.write_text(text.replace(marker, marker + FEATURE_PROBE))
    return desktop_stack


class BlockModel:
    """A model that labels the middle of what it is given, for the first label asked for."""

    delay = 0.0

    def predict(self, image, labels, prompt, model):
        time.sleep(self.delay)
        mask = np.zeros(image.shape[:-1], np.uint8)
        rows, columns = mask.shape
        mask[rows // 3 : 2 * rows // 3, columns // 3 : 2 * columns // 3] = next(
            label.id for label in labels if label.id
        )
        return Prediction(mask)


def sample(client, service, name, labels):
    """A project with one small image and a model that answers at once."""
    project = client.post("/api/projects", {"name": name, "labels": labels})
    source = io.BytesIO()
    Image.new("RGB", (256, 256), (220, 170, 190)).save(source, format="PNG")
    response = client.http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": name + ".png"},
        content=source.getvalue(),
        headers={"Content-Type": "application/octet-stream"},
    )
    response.raise_for_status()
    client.post(
        f"/api/projects/{project['id']}/models",
        {
            "name": "Block model",
            "provider": "http-mask",
            "label_ids": [label["id"] for label in labels],
            "config": {"url": "http://unused.test/predict"},
        },
    )
    service.models.providers["http-mask"] = BlockModel()
    return project, response.json()


class Viewer:
    """A QuPath desktop in a browser tab, with what its probes report."""

    def __init__(self, stack, page, name, search=True):
        from playwright.sync_api import expect

        if search:
            page.get_by_placeholder("Search samples, patients, slides or procedures").fill(name)
        row = page.locator("#content tr").filter(has_text=name)
        with page.expect_popup(timeout=10000) as popup:
            row.get_by_role("button", name="QuPath", exact=True).click()
        self.page = popup.value
        self.page.wait_for_url("**/desktop/*", timeout=240000)
        expect(self.page.locator("#display")).to_be_visible()
        self.canvas = desktops.fitted_desktop(self.page)
        self.service = stack.app.state.services
        session = self.service.desktops.runtime.root / self.page.url.rsplit("/", 1)[-1]
        self.report, self.features = session / "observed.json", session / "features.json"
        self.artifacts = stack.artifacts
        # The display takes no input while its "Connecting" cover fades.
        desktops.settled_input(self.report, self.page)

    def state(self, predicate=lambda value: True, timeout=60):
        return desktops.observed(self.report, predicate, self.page, timeout)

    def feature(self, predicate=lambda value: True, timeout=30):
        def reported(value):
            assert "error" not in value, value
            return predicate(value)

        return desktops.observed(self.features, reported, self.page, timeout)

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

    def placed(self):
        """Where the controls are, once a window has stopped moving them."""
        previous, since = None, time.monotonic()

        def still(value):
            nonlocal previous, since
            if value["places"] != previous:
                previous, since = value["places"], time.monotonic()
            return time.monotonic() - since >= 1

        return self.feature(still)["places"]

    def to_image(self):
        """Give the keyboard to the image, as any click on it does."""
        self.click(self.feature()["places"]["image"])
        self.feature(lambda v: v["image_focused"], timeout=15)

    def draw_region(self):
        x, y = self.feature()["places"]["image"]
        self.click((x, y))
        self.press("r")  # QuPath's own rectangle tool.
        self.page.mouse.move(*self.point((x - 50, y - 40)))
        self.page.mouse.down()
        self.page.mouse.move(*self.point((x + 50, y + 40)), steps=10)
        self.page.mouse.up()
        self.state(lambda v: v["selected"] == 1, timeout=15)

    def prompt(self, message, reply=None):
        """Type a request; the scripted assistant answers with `reply`, if it is asked at all."""
        if reply is not None:
            self.service.assistants.provider.queue.append(reply)
        value = desktops.settled_input(self.report, self.page)
        # Typed without the keyboard in the field, the text would go to QuPath's viewer, whose
        # keys are tools: the field is clicked until it reports that it has the keyboard.
        for attempt in range(3):
            self.click((value["x"], value["y"]))
            try:
                self.feature(lambda v: v["prompt_focused"], timeout=5)
                break
            except AssertionError:
                if attempt == 2:
                    raise
                # Kept with the screenshots: a click that the display did not deliver.
                with (self.artifacts / "prompt-clicks.txt").open("a") as notes:
                    notes.write(f"The prompt field did not take click {attempt + 1}.\n")
        self.page.keyboard.type(message)
        self.press("Control+Enter")


def settled_dialog(viewer, header, timeout=30):
    return desktops.settled_dialog(viewer.state, header, timeout)


def choose(viewer, header, choice):
    return desktops.answer_dialog(
        viewer.state, viewer.click, header, choice, viewer.artifacts / "dialog-clicks.txt"
    )


def call(tool, **arguments):
    return ChatMessage(
        role="assistant",
        tool_calls=[ToolCall(id=secrets.token_hex(8), name=tool, arguments=arguments)],
    )


def said(text):
    return ChatMessage(role="assistant", content=text)


def browser_context(playwright):
    browser = playwright.chromium.launch(
        args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
    )
    return browser, browser.new_context(viewport={"width": 1600, "height": 1000})


def test_qupath_keyboard_shortcuts_and_steady_controls(qupath_desktop):
    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
        {"id": 2, "name": "Stroma", "color": "#ff8800"},
    ]
    project, asset = sample(client, service, "Keys", labels)
    # Submitted once, away from the middle of the image, so a reviewer can decide.
    mask = [[1 if 20 <= x < 60 and 20 <= y < 60 else 0 for x in range(256)] for y in range(256)]
    client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": 0, "mask": mask, "covered_labels": [0, 1, 2]},
    )

    def revision():
        return client.get(f"/api/assets/{asset['id']}")["revision"]

    def decisions():
        saved = client.get(f"/api/projects/{project['id']}/decisions")
        return sorted((d["revision"], d["verdict"], d["comment"]) for d in saved)

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, asset["name"])
            opened = viewer.state(
                lambda v: v["revision"] == 1 and "Loaded server revision 1" in v["history"]
            )
            features = viewer.feature()
            # A manager annotates here. The decisions of a review are not on this panel.
            assert opened["mode"] == "annotation" and features["review"] == []

            # Each control names its keys, and QuPath itself uses none of them.
            tips = features["tooltips"]
            for name, keys in (
                ("update", "(Alt+Shift+U)"),
                ("submit", "(Alt+Shift+S)"),
                ("good", "(Alt+Shift+G)"),
                ("bad", "(Alt+Shift+R)"),
                ("mask", "(Alt+Shift+M)"),
                ("target", "(Alt+Shift+[, Alt+Shift+])"),
                ("prompt", "(Alt+Shift+P)"),
                ("send", "(Ctrl+Enter)"),
            ):
                assert tips[name].endswith(keys), tips
            host = features["host"]
            assert host["count"] > 40 and host["taken"] == [], host
            # The same comparison does find a key QuPath has: Ctrl+S.
            assert host["save"], host

            def updates():
                return viewer.state()["history"].count("You: Update")

            # Nothing is chosen as the target yet, so Update is disabled and its key does nothing.
            viewer.to_image()
            assert features["disabled"]["update"] and viewer.state()["target"] == ""
            viewer.press("Alt+Shift+U")
            for keys, target in (
                ("Alt+Shift+BracketRight", "Nuclei"),
                ("Alt+Shift+BracketRight", "Stroma"),
                ("Alt+Shift+BracketRight", "Nuclei"),
                ("Alt+Shift+BracketLeft", "Stroma"),
                ("Alt+Shift+BracketLeft", "Nuclei"),
            ):
                viewer.press(keys)
                viewer.state(lambda v, t=target: v["target"] == t, timeout=15)
            assert updates() == 0
            tool = viewer.feature()["tool"]
            viewer.press("Alt+Shift+M")
            hidden = viewer.feature(lambda v: not v["mask_visible"] and not v["mask_selected"])
            viewer.shot("qupath-shortcut-mask-hidden")
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: v["mask_visible"] and v["mask_selected"])
            # QuPath's own keys act as before, and its Show annotations is the same switch.
            viewer.press("a")
            viewer.feature(lambda v: not v["mask_visible"] and not v["mask_selected"])
            viewer.press("a")
            viewer.feature(lambda v: v["mask_visible"] and v["mask_selected"])
            # Shift before Alt: the menu bar does not take the keyboard when Alt is released.
            for key in ("Shift", "Alt"):
                viewer.page.keyboard.down(key)
            viewer.press("KeyM")
            for key in ("Alt", "Shift"):
                viewer.page.keyboard.up(key)
            after = viewer.feature(lambda v: not v["mask_visible"])
            assert not after["menu_open"] and after["image_focused"] and hidden["image_focused"]
            viewer.press("a")
            after = viewer.feature(lambda v: v["mask_visible"])
            assert after["tool"] == tool and not after["menu_open"]

            # The controls stay where they are whatever the status says.
            image = viewer.feature()["places"]["image"]
            viewer.prompt("Say something short.", said("Noted."))
            viewer.state(lambda v: v["status"] == "Noted.")
            viewer.page.mouse.move(*viewer.point(image))
            short = viewer.feature(lambda v: not v["busy"] and v["status_lines"] == 1)
            viewer.shot("qupath-short-status")
            long = "A long answer wraps over several lines of the panel. " * 8
            viewer.prompt("Say something long.", said(long))
            said_long = viewer.state(lambda v: v["status"].startswith(long[:40]))["status"]
            assert len(said_long) > 400
            viewer.page.mouse.move(*viewer.point(image))
            # Three lines are shown, the whole message is in the tooltip and the conversation.
            wrapped = viewer.feature(
                lambda v: not v["busy"] and v["status_tip"] == said_long and v["status_lines"] == 3
            )
            viewer.shot("qupath-long-status")
            assert wrapped["bounds"] == short["bounds"], (short["bounds"], wrapped["bounds"])
            assert all(wrapped["bounds"].values())
            assert said_long in viewer.state()["history"]
            # Nor does the draft button move its neighbours when an autosave changes its text.
            left, top, width, height = wrapped["bounds"]["autosave"]
            autosave = (left + 8, top + height / 2)
            viewer.click(autosave)
            viewer.page.mouse.move(*viewer.point(image))
            saved = viewer.feature(lambda v: v["draft_text"] == "QuPath draft saved", timeout=15)
            assert wrapped["draft_text"] == "Save QuPath draft"
            assert saved["bounds"] == short["bounds"], (short["bounds"], saved["bounds"])
            viewer.click(autosave)

            # From the image to the prompt, where typing stays typing.
            viewer.to_image()
            viewer.press("Alt+Shift+P")
            enabled = viewer.feature(lambda v: v["prompt_focused"])
            # The keys of Update and Submit would act from the image: their controls are
            # enabled. The decisions are not offered in an annotation session.
            assert enabled["disabled"] == {
                "update": False,
                "submit": False,
                "good": True,
                "bad": True,
            }
            quiet = viewer.state()["history"]
            viewer.page.keyboard.type("note r")
            for keys in ("Alt+Shift+S", "Alt+Shift+M", "Alt+Shift+G", "Alt+Shift+R", "Alt+Shift+U"):
                viewer.press(keys)
            viewer.state(lambda v: v["draft"] == "note r", timeout=15)
            viewer.page.wait_for_timeout(1500)
            typed = viewer.state()
            assert typed["draft"] == "note r" and typed["history"] == quiet
            assert revision() == 1 and decisions() == []
            kept = viewer.feature()
            assert kept["mask_visible"] and kept["prompt_focused"] and kept["tool"] == tool
            viewer.shot("qupath-shortcut-typing")

            # The conversation is read-only: the keys work there. Those of a decision belong
            # to a review session and do nothing here, from the conversation or the image.
            viewer.click(kept["places"]["history"])
            viewer.feature(lambda v: v["history_focused"])
            for keys in ("Alt+Shift+R", "Alt+Shift+G"):
                viewer.press(keys)
            viewer.to_image()
            for keys in ("Alt+Shift+R", "Alt+Shift+G"):
                viewer.press(keys)
            viewer.page.wait_for_timeout(1500)
            assert decisions() == [] and viewer.state()["history"] == quiet
            assert revision() == 1 and updates() == 0

            # The decisions and their keys are a review session's: the same sample, opened
            # from Reviews in a desktop of its own.
            page.goto(f"{stack.url}/reviews?project={project['id']}")
            review = Viewer(stack, page, asset["name"], search=False)
            opened = review.state(lambda v: "Loaded server revision 1" in v["history"])
            assert opened["mode"] == "review"
            image = review.feature()["places"]["image"]
            # The controls of a review stay where they are whatever the status says.
            review.prompt("Say something short.", said("Noted."))
            review.state(lambda v: v["status"] == "Noted.")
            review.page.mouse.move(*review.point(image))
            short = review.feature(lambda v: not v["busy"] and v["status_lines"] == 1)
            review.prompt("Say something long.", said(long))
            review.state(lambda v: v["status"] == said_long)
            review.page.mouse.move(*review.point(image))
            wrapped = review.feature(
                lambda v: not v["busy"] and v["status_tip"] == said_long and v["status_lines"] == 3
            )
            assert wrapped["bounds"] == short["bounds"], (short["bounds"], wrapped["bounds"])
            assert all(wrapped["bounds"].values())
            assert {"comment", "good", "bad", "corrected", "aids"} <= set(wrapped["review"])
            # Typing in the prompt and in the comment stays typing.
            review.to_image()
            review.press("Alt+Shift+P")
            enabled = review.feature(lambda v: v["prompt_focused"])
            # Each of the decisions' keys would act from the image: its control is enabled.
            assert not enabled["disabled"]["good"] and not enabled["disabled"]["bad"]
            silent = review.state()["history"]
            review.page.keyboard.type("note r")
            for keys in ("Alt+Shift+G", "Alt+Shift+R"):
                review.press(keys)
            review.state(lambda v: v["draft"] == "note r", timeout=15)
            review.click(enabled["places"]["comment"])
            review.feature(lambda v: v["comment_focused"])
            review.press("Alt+Shift+R")
            review.page.keyboard.type("Trim the edge")
            review.feature(lambda v: v["comment"] == "Trim the edge")
            review.page.wait_for_timeout(1500)
            assert decisions() == [] and review.state()["history"] == silent
            review.shot("qupath-shortcut-typing-comment")

            # With the panel's tab put away the keys of a decision do nothing.
            review.click(review.feature()["tabs"]["Annotations"])
            review.feature(lambda v: v["tab"] == "Annotations")
            review.to_image()
            for keys in ("Alt+Shift+G", "Alt+Shift+R"):
                review.press(keys)
            review.page.wait_for_timeout(1500)
            assert decisions() == [] and review.state()["history"] == silent
            review.press("Alt+Shift+P")
            review.feature(lambda v: v["tab"] == "MONAI Label" and v["prompt_focused"])

            # The conversation is read-only: the keys work there.
            review.click(review.placed()["history"])
            review.feature(lambda v: v["history_focused"])
            review.press("Alt+Shift+R")
            review.state(lambda v: "Review saved: Needs changes" in v["history"], timeout=60)
            assert decisions() == [(1, "changes_requested", "Trim the edge")]
            review.shot("qupath-shortcut-needs-changes")
            # A review session has no submission: its key does nothing here.
            review.to_image()
            review.press("Alt+Shift+S")
            review.press("Alt+Shift+G")
            review.state(lambda v: "Review saved: Good" in v["history"], timeout=60)
            assert decisions() == [
                (1, "accepted", ""),
                (1, "changes_requested", "Trim the edge"),
            ]
            assert revision() == 1 and "Submitted revision" not in review.state()["history"]
            review.shot("qupath-shortcut-good")
            # Back in the annotation session, which stays as it was.
            viewer.page.bring_to_front()
            assert viewer.state()["history"] == quiet

            # Update and Submit, from the image. While the model runs the controls are disabled,
            # and their keys with them: the target stays, and no second update starts.
            service.models.providers["http-mask"].delay = 3.0
            viewer.draw_region()
            viewer.press("Alt+Shift+U")
            viewer.feature(lambda v: v["busy"] and v["disabled"]["update"], timeout=15)
            viewer.press("Alt+Shift+BracketRight")
            viewer.press("Alt+Shift+U")
            running = viewer.feature()
            viewer.state(lambda v: v["status"].startswith("Applied the labels"), timeout=60)
            assert running["busy"] and viewer.state()["target"] == "Nuclei"
            assert updates() == 1 and revision() == 1
            viewer.shot("qupath-shortcut-update")
            viewer.press("Alt+Shift+S")
            viewer.state(lambda v: v["revision"] == 2, timeout=60)
            assert revision() == 2 and len(decisions()) == 2
            viewer.shot("qupath-shortcut-submit")

            # With the panel's tab put away its keys do nothing, except the one for the prompt.
            viewer.click(viewer.feature()["tabs"]["Annotations"])
            viewer.feature(lambda v: v["tab"] == "Annotations")
            viewer.to_image()
            quiet = viewer.state()["history"]
            for keys in ("Alt+Shift+M", "Alt+Shift+S", "Alt+Shift+G", "Alt+Shift+U"):
                viewer.press(keys)
            viewer.page.wait_for_timeout(1500)
            assert viewer.feature()["mask_visible"] and viewer.state()["history"] == quiet
            assert revision() == 2 and len(decisions()) == 2
            viewer.press("Alt+Shift+P")
            viewer.feature(lambda v: v["tab"] == "MONAI Label" and v["prompt_focused"])

            # Popped out, the panel is a window of its own, and its keys work there too.
            viewer.click(viewer.feature()["places"]["pop"])
            viewer.feature(lambda v: v["floating"])
            viewer.click(viewer.placed()["history"])
            viewer.feature(lambda v: v["history_focused"])
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: not v["mask_visible"] and not v["mask_selected"])
            viewer.shot("qupath-shortcut-popped-out")
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: v["mask_visible"] and v["mask_selected"])
            viewer.click(viewer.placed()["pop"])
            viewer.feature(lambda v: not v["floating"])

            # The tooltip of a control names its keys.
            viewer.page.mouse.move(*viewer.point(viewer.placed()["submit"]))
            viewer.page.wait_for_timeout(2500)
            viewer.shot("qupath-shortcut-tooltip")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"qupath-keys-page-{index}.png"))
            context.close()
            browser.close()


def test_qupath_shows_project_label_colors(qupath_desktop):
    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    service = stack.app.state.services

    class Prompted:
        """Stands for a promptable model, the kind that may add a label to a project."""

        def predict_prompted(self, image, label, model, spatial, plane, full, progress):
            mask = np.zeros(image.shape[:-1], np.uint8)
            rows, columns = mask.shape
            # A block for each label, clear of the other and of the region's own outline.
            top = rows // 10 if label == 1 else rows // 2
            mask[top : top + rows // 4, columns // 10 : columns // 2] = label
            return Prediction(mask)

    # The built-in promptable models are listed for projects created with presets on.
    service.presets.enabled = True
    service.models.spatial_provider = lambda model: Prompted()
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Gland", "color": "#ff00ff"},
    ]
    project, asset = sample(client, service, "Colors", labels)
    prefix = f"/api/projects/{project['id']}"
    promptable = next(
        model["name"]
        for model in client.get(prefix + f"/models?asset_id={asset['id']}")
        if model["provider"] == "sam2"
    )

    def drawn(viewer, name, color, never=()):
        """The object of a label is on the screen in one color and in none of some others."""

        def painted(value):
            blocks = [b for e in value["edges"] if e["cls"] == name for b in e["pixels"]]
            return (
                len(blocks) == 3
                and all(color in block for block in blocks)
                and not any(other in block for other in never for block in blocks)
            )

        return viewer.feature(painted, timeout=30)

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, asset["name"])
            viewer.state(lambda v: v["asset_id"] == asset["id"])
            assert ["Gland", "ff00ff"] in viewer.feature()["classes"]
            # QuPath's own key for its name tags, which would cover the outlines read below.
            viewer.to_image()
            viewer.press("n")
            viewer.feature(lambda v: not v["names"])

            # A proposal is drawn in the label's project color.
            viewer.draw_region()
            viewer.prompt(
                "Annotate gland in the selected region.",
                call("annotate", targets=["Gland"], scope="selected_region", model_name=promptable),
            )
            viewer.state(lambda v: v["status"].startswith("Applied the labels"), timeout=60)
            drawn(viewer, "Gland", "ff00ff")
            viewer.shot("qupath-color-project")

            # A color changed in the project shows in the class list and on the object at once.
            viewer.prompt(
                "Make gland orange.", call("set_label_color", targets=["Gland"], color="#ff8000")
            )
            viewer.state(lambda v: "Updated the project color for Gland" in v["history"])
            recolored = drawn(viewer, "Gland", "ff8000", never=["ff00ff"])
            assert ["Gland", "ff8000"] in recolored["classes"]
            viewer.shot("qupath-color-changed")

            # A label created from chat is listed and drawn in the color the project gave it.
            viewer.prompt(
                "Annotate lumen in the selected region.",
                call("annotate", targets=["Lumen"], scope="selected_region", model_name=promptable),
            )
            viewer.state(
                lambda v: not v["busy"] and v["history"].count("Applied the labels") == 2,
                timeout=60,
            )
            created = {label["name"]: label["color"] for label in client.get(prefix)["labels"]}
            lumen = created["Lumen"].lstrip("#")
            listed = drawn(viewer, "Lumen", lumen)
            assert ["Lumen", lumen] in listed["classes"] and ["Gland", "ff8000"] in listed[
                "classes"
            ]
            drawn(viewer, "Gland", "ff8000", never=["ff00ff"])
            viewer.shot("qupath-color-new-label")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"qupath-colors-page-{index}.png"))
            context.close()
            browser.close()


def test_qupath_lists_a_trained_model_once_and_shows_the_label_color(qupath_desktop):
    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Gland", "color": "#ff00ff"},
    ]
    project, asset = sample(client, service, "Menus", labels)
    prefix = f"/api/projects/{project['id']}"
    # One trained model, trained twice. Its first version is the project's default.
    first, newest = (
        ModelRecord(
            project_id=project["id"],
            name=name,
            provider="pixel-gaussian",
            label_ids=[0, 1],
            learner_id="gland-setup",
            state_key="checkpoint",
        )
        for name in ("Gland model first", "Gland model")
    )
    with service.store.transaction() as session:
        session.insert(first)
        session.insert(newest)
    client.request(
        "PUT",
        prefix + "/annotation-model",
        {"model_id": first.id, "base_version": client.get(prefix)["version"]},
    )
    listed = client.get(prefix + f"/models?asset_id={asset['id']}")

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, asset["name"])
            viewer.state(lambda v: v["asset_id"] == asset["id"])
            # The model's entry stands for the project's default, and Version lists its
            # versions, newest first.
            menus = viewer.feature(lambda v: v["menus"]["model"] == first.id)["menus"]
            assert [m for m in menus["listed"] if m in (first.id, newest.id)] == [first.id]
            assert len(menus["listed"]) == len({m.get("learner_id") or m["id"] for m in listed})
            assert menus["versions"] == [newest.id, first.id] and menus["version"] == first.id
            # The project's only label is named, with its color beside the field.
            assert menus["target"] == "Gland" and menus["targets"] == ["Gland"]
            assert menus["swatch"] == "ff00ff"
            viewer.shot("qupath-model-version")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"qupath-menus-page-{index}.png"))
            context.close()
            browser.close()


def picture(client, project, name, shade):
    """Another small image of a project."""
    source = io.BytesIO()
    Image.new("RGB", (256, 256), shade).save(source, format="PNG")
    response = client.http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": name},
        content=source.getvalue(),
        headers={"Content-Type": "application/octet-stream"},
    )
    response.raise_for_status()
    return response.json()


def submitted(client, asset, mask, revision, labels=(0, 1, 2), **more):
    """A revision of a sample, submitted as its annotator's viewer submits it."""
    body = {"base_revision": revision, "mask": mask.tolist(), "covered_labels": list(labels)}
    response = client.http.post(f"/api/assets/{asset['id']}/review", json=body | more)
    assert response.status_code == 201, response.text
    return response.json()


def session_of(viewer):
    """The server's record of the desktop a viewer runs in."""
    return viewer.service.store.get(DesktopSession, viewer.page.url.rsplit("/", 1)[-1])


def test_qupath_opens_the_next_sample_without_losing_work(qupath_desktop):
    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
    ]
    project, first = sample(client, service, "Queue", labels)
    prefix = f"/api/projects/{project['id']}"
    # A generated mask of the first sample, made its draft as its row in My Work does.
    request = {
        "task": "prepare",
        "options": {
            "model_ids": [client.get(prefix + "/models")[0]["id"]],
            "limit": 1,
            "kind": "image2d",
        },
    }
    plan = client.post(prefix + "/agents/preview", request)
    job = client.post(
        prefix + "/agents/run",
        {"request": request, "fingerprint": plan["fingerprint"], "allow_remote": True},
    )
    while job["status"] in ("queued", "running"):
        time.sleep(0.2)
        job = client.get(f"/api/jobs/{job['id']}")
    assert job["status"] == "succeeded", job
    generated = job["result"]["checks"][0]["proposal_id"]
    client.http.post(f"/api/proposals/{generated}/start-draft").raise_for_status()
    second = picture(client, project, "second.png", (200, 180, 210))
    third = picture(client, project, "third.png", (180, 200, 210))

    def revision(asset):
        return client.get(f"/api/assets/{asset['id']}")["revision"]

    def spoken(viewer):
        return [line for line in viewer.state()["history"].splitlines() if line.strip()]

    def answer(viewer, header, choice):
        return choose(viewer, header, choice)

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, first["name"])
            viewer.state(lambda v: "Loaded editable objects from the prepared mask" in v["history"])
            features = viewer.feature()

            # The new controls name their keys; only the annotator's are shown here.
            tips = features["next"]["tips"]
            assert tips["next"] == (
                "Open the next sample that waits for you, without submitting this one (Alt+Shift+N)"
            )
            assert tips["submit"].endswith("and open the next sample (Alt+Shift+Enter)")
            assert tips["good"].endswith("and open the next sample (Alt+Shift+Enter)")
            assert tips["changes"] == "Return the annotation for changes and open the next sample"
            assert features["next"]["shown"] == {
                "next": True,
                "submit": True,
                "good": False,
                "changes": False,
            }
            assert features["host"]["taken"] == []

            # Load prepared mask keeps its place: disabled, and saying when it can be used,
            # while the generated mask is the one on screen.
            assert features["load"]["prepared"] == [
                True,
                "Available when a generated mask was opened from My Work for this sample"
                " and is not loaded here",
            ]
            assert features["load"]["server"][0] is True
            assert "another revision than the server holds" in features["load"]["server"][1]
            viewer.placed()
            before = viewer.feature()["bounds"]
            assert all(before[name][2] > 0 for name in ("send", "cancel", "draft", "prepared"))
            viewer.draw_region()
            viewer.press("Alt+Shift+U")
            viewer.state(lambda v: v["status"].startswith("Applied"), timeout=90)
            # A proposal arrived: the button can be used, and nothing has moved.
            arrived = viewer.feature(lambda v: v["load"]["prepared"][0] is False)
            assert arrived["load"]["prepared"][1].startswith("Load the generated mask")
            viewer.placed()
            after = viewer.feature()["bounds"]
            moved = {
                name: (before[name], after[name]) for name in before if before[name] != after[name]
            }
            assert not moved, moved
            viewer.shot("qupath-next-proposal-arrived")

            # Next sample: the edits are kept in the draft, and the same QuPath shows the one
            # the server names. The order of the queue is the server's.
            others = {second["id"]: second, third["id"]: third}
            root = viewer.report.parent / "projects" / project["id"]

            def restored(value):
                return (
                    "Restored the saved QuPath draft" in value["history"].rsplit("Opening", 1)[-1]
                )

            viewer.to_image()
            viewer.press("Alt+Shift+N")
            fresh = viewer.state(lambda v: v["asset_id"] in others, timeout=90)
            one = others.pop(fresh["asset_id"])
            (last,) = others.values()
            assert any(f"Opening the next sample: {one['name']}" in line for line in spoken(viewer))
            assert fresh["objects"] == 0 and fresh["dialogs"] == []
            assert session_of(viewer).asset_id == one["id"]
            assert revision(first) == 0 and (root / first["id"] / "project.qpproj").is_file()
            viewer.shot("qupath-next-second")

            # Submit and next, by its key: the region is submitted, then the sample after it
            # opens. The first one, skipped above, comes back after the rest.
            viewer.draw_region()
            viewer.press("Alt+Shift+U")
            viewer.state(lambda v: v["status"].startswith("Applied"), timeout=90)
            viewer.press("Alt+Shift+Enter")
            after_submit = viewer.state(lambda v: v["asset_id"] != one["id"], timeout=90)
            assert revision(one) == 1 and after_submit["dialogs"] == []
            assert any("Submitted 1 region(s)" in line for line in spoken(viewer))
            assert after_submit["asset_id"] == last["id"]
            assert session_of(viewer).asset_id == last["id"]

            # A refused submission keeps the sample open and shows the reason.
            viewer.draw_region()
            viewer.press("Alt+Shift+U")
            viewer.state(lambda v: v["status"].startswith("Applied"), timeout=90)
            elsewhere = np.zeros((256, 256), np.uint8)
            elsewhere[10:20, 10:20] = 1
            submitted(client, last, elsewhere, 0, labels=(0, 1))
            viewer.press("Alt+Shift+Enter")
            refused = viewer.state(lambda v: "Reload before applying" in v["status"], timeout=60)
            assert refused["asset_id"] == last["id"] and revision(last) == 1
            assert session_of(viewer).asset_id == last["id"]
            viewer.shot("qupath-next-refused")

            # A draft that cannot be saved as it is: only the person gives the edits up.
            saved = next((root / last["id"]).rglob("data.qpdata"))
            later = time.time() + 120
            os.utime(saved, (later, later))
            viewer.press("Alt+Shift+N")
            answer(viewer, "Replace the saved QuPath draft?", "Cancel")
            asked = answer(viewer, "Open the next sample without these edits?", "Cancel")
            assert "discards them" in asked["content"]
            stayed = viewer.state(
                lambda v: f"Stayed on {last['name']}." in v["history"], timeout=30
            )
            assert stayed["asset_id"] == last["id"] and stayed["objects"] > 0
            viewer.shot("qupath-next-stayed")
            # Replacing the saved copy keeps them, and the queue wraps around to the first
            # sample, whose draft is as it was left.
            viewer.to_image()
            viewer.press("Alt+Shift+N")
            answer(viewer, "Replace the saved QuPath draft?", "OK")
            back = viewer.state(lambda v: v["asset_id"] == first["id"], timeout=90)
            assert restored(back) and back["objects"] > 0 and back["draft_proposal"]
            assert session_of(viewer).asset_id == first["id"]

            # The last one: it is submitted, and with nothing left the panel stays on it.
            viewer.to_image()
            viewer.press("Alt+Shift+Enter")
            done = viewer.state(
                lambda v: "No more samples are waiting for you in this project." in v["status"],
                timeout=90,
            )
            assert done["asset_id"] == first["id"] and revision(first) == 1
            assert session_of(viewer).asset_id == first["id"]
            viewer.shot("qupath-next-nothing-left")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"qupath-next-page-{index}.png"))
            context.close()
            browser.close()


def test_qupath_annotation_session_shows_nothing_of_review(qupath_desktop):
    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
        {"id": 2, "name": "Stroma", "color": "#ff00ff"},
    ]
    project, asset = sample(client, service, "Mode", labels)
    # Submitted twice. A reviewer returned the second revision, and a colleague left a pin.
    first = np.zeros((256, 256), np.uint8)
    first[20:60, 30:90] = 1
    second = first.copy()
    second[20:60, 90:100] = 1
    submitted(client, asset, first, 0)
    newer = submitted(client, asset, second, 1)
    client.post(
        f"/api/annotations/{newer['id']}/decision",
        {"verdict": "changes_requested", "comment": "Trim the edge"},
    )
    note = {"base_revision": 2, "position": [40, 60], "label_id": 1, "message": "Check this edge."}
    assert client.http.post(f"/api/assets/{asset['id']}/pins", json=note).is_success
    reviewing = ["comment", "good", "bad", "corrected", "good_next", "changes_next", "aids"]
    returned = (2, "changes_requested", "Trim the edge")
    prompt = "Accept this segmentation"

    def decisions():
        saved = client.get(f"/api/projects/{project['id']}/decisions")
        return sorted((d["revision"], d["verdict"], d["comment"]) for d in saved)

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            # The account is a manager, who may annotate and review. It opens the sample to
            # annotate: the panel has what that needs and nothing of review, although the
            # sample has a submission, an earlier revision and an open pin.
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, asset["name"])
            opened = viewer.state(lambda v: "Loaded server revision 2" in v["history"])
            assert opened["mode"] == "annotation"
            # Nor is the reviewer's decision told here: the annotator reads it in My Work.
            assert "Latest review decision" not in opened["history"]
            features = viewer.feature()
            assert features["review"] == [] and features.get("aids") is None
            assert features["next"]["shown"] == {
                "next": True,
                "submit": True,
                "good": False,
                "changes": False,
            }
            # Submit is ready. The decisions are not, also for the code that would press them.
            assert not features["disabled"]["submit"]
            assert features["disabled"]["good"] and features["disabled"]["bad"]
            viewer.shot("qupath-annotation-mode-manager")
            # The keys of a decision do nothing, from the image or from the conversation.
            quiet = viewer.state()["history"]
            viewer.to_image()
            for keys in ("Alt+Shift+G", "Alt+Shift+R"):
                viewer.press(keys)
            viewer.click(features["places"]["history"])
            viewer.feature(lambda v: v["history_focused"])
            for keys in ("Alt+Shift+G", "Alt+Shift+R"):
                viewer.press(keys)
            viewer.page.wait_for_timeout(1500)
            assert viewer.state()["history"] == quiet and decisions() == [returned]
            # Nor is the chat offered a review: asked for one, it records nothing.
            viewer.prompt(prompt, call("review_annotation", verdict="accepted"))
            spoken = viewer.state(lambda v: f"You: {prompt}" in v["history"], timeout=60)
            answer = spoken["history"].rsplit(f"You: {prompt}", 1)[1].strip()
            assert answer.startswith("Assistant: ") and "Review saved" not in spoken["history"]
            assert decisions() == [returned]
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 2
            # Nothing of the review aids was built or read for this session.
            assert viewer.feature().get("aids") is None
            viewer.shot("qupath-annotation-mode-review-refused")

            # The same sample opened from Reviews: the comment, the decisions and the way in
            # to the review aids are there, and the chat records the decision.
            page.goto(f"{stack.url}/reviews?project={project['id']}")
            page.locator("#review-filter").select_option("changes_requested")
            review = Viewer(stack, page, asset["name"], search=False)
            opened = review.state(lambda v: "Loaded server revision 2" in v["history"])
            assert opened["mode"] == "review"
            features = review.feature(lambda v: len(v["review"]) == len(reviewing))
            assert features["review"] == reviewing
            assert not features["disabled"]["good"] and not features["disabled"]["bad"]
            assert features["next"]["shown"] == {
                "next": True,
                "submit": False,
                "good": True,
                "changes": True,
            }
            review.shot("qupath-review-mode-manager")
            review.prompt(prompt)
            review.state(lambda v: "Review saved: Good" in v["history"], timeout=60)
            assert decisions() == [(2, "accepted", ""), returned]
            review.click(review.placed()["aids"])
            read = review.feature(
                lambda v: v.get("aids") and v["aids"]["showing"] and v["aids"]["pins"], timeout=60
            )["aids"]
            assert read["pins"] == [
                f"1. {stack.username} · Nuclei · Check this edge. | Show | Resolve"
            ]
            assert read["record"] == "Good with coverage"
            review.shot("qupath-review-mode-aids")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"qupath-mode-page-{index}.png"))
            context.close()
            browser.close()


def test_qupath_review_aids_decisions_and_next(qupath_desktop, install_test_model):
    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
        {"id": 2, "name": "Stroma", "color": "#ff00ff"},
    ]
    project = client.post("/api/projects", {"name": "Checks", "labels": labels})
    install_test_model(service, project["id"], channels=3)
    whole = picture(client, project, "whole.png", (220, 170, 190))
    other = picture(client, project, "other.png", (200, 180, 210))
    parts = picture(client, project, "parts.png", (180, 200, 210))
    # Two revisions of the first sample: the second moved an edge, cut a corner and added a label.
    first = np.zeros((256, 256), np.uint8)
    first[20:60, 30:90] = 1
    second = first.copy()
    second[20:60, 90:100] = 1
    second[20:30, 30:40] = 0
    second[150:170, 150:180] = 2
    submitted(client, whole, first, 0)
    submitted(client, whole, second, 1)
    submitted(client, other, first, 0)
    regions = [
        {"x": 16, "y": 16, "width": 64, "height": 64},
        {"x": 128, "y": 128, "width": 64, "height": 64},
    ]
    blocks = np.zeros((256, 256), np.uint8)
    blocks[30:50, 30:50] = 1
    blocks[140:160, 140:170] = 2
    submitted(client, parts, blocks, 0, regions=regions)
    pins = f"/api/assets/{whole['id']}/pins"
    note = {"base_revision": 2, "position": [40, 60], "label_id": 1, "message": "Check this edge."}
    assert client.http.post(pins, json=note).is_success
    moved_on = "The server holds another revision than the one shown here."

    def revision(asset):
        return client.get(f"/api/assets/{asset['id']}")["revision"]

    def decisions():
        saved = client.get(f"/api/projects/{project['id']}/decisions")
        return sorted((d["verdict"], d["comment"]) for d in saved)

    def moves(viewer):
        starts = ("Assistant: Opening the next sample", "Assistant: Next region of this sample")
        return [line for line in viewer.state()["history"].splitlines() if line.startswith(starts)]

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/reviews?project={project['id']}")
            viewer = Viewer(stack, page, whole["name"], search=False)
            opened = viewer.state(lambda v: "Loaded server revision 2" in v["history"])
            assert opened["mode"] == "review" and opened["objects"] == 2
            shown = viewer.feature()["next"]["shown"]
            assert shown == {"next": True, "submit": False, "good": True, "changes": True}

            def aids(predicate=lambda value: True, timeout=30):
                return viewer.feature(lambda v: v.get("aids") and predicate(v["aids"]), timeout)[
                    "aids"
                ]

            def steady():
                """The aids once their controls stopped moving: a list read again moves them."""
                previous, since = None, time.monotonic()

                def still(value):
                    nonlocal previous, since
                    if value["at"] != previous:
                        previous, since = value["at"], time.monotonic()
                    return time.monotonic() - since >= 0.8

                return aids(still)

            def reach(name):
                """Scroll the aids window until one of its controls can be clicked."""
                for _ in range(12):
                    found = steady()
                    place = found["at"].get(name)
                    if place and (not isinstance(place[0], list) or all(place)):
                        return place
                    x, y, width, height = found["window"]
                    viewer.page.mouse.move(*viewer.point((x + width / 2, y + height / 2)))
                    above = name in ("refresh", "earlier", "place", "run")
                    viewer.page.mouse.wheel(0, -240 if above else 240)
                    viewer.page.wait_for_timeout(700)
                raise AssertionError(f"{name} cannot be reached: {aids()}")

            # Nothing is read, drawn or started before the reviewer asks for the aids.
            assert viewer.feature().get("aids") is None
            viewer.click(viewer.feature()["places"]["aids"])
            read = aids(lambda a: a["showing"] and a["changed"] and a["pins"], timeout=60)
            assert read["changed"][:4] == [
                "Since revision 1, in pixels:",
                "Nuclei: 400 added, 100 removed",
                "Stroma: 600 added, 0 removed",
                "Show the earlier revision as a read-only outline",
            ]
            assert "Nuclei · 0 added, 100 removed · row 24, column 34" in read["changed"][5]
            assert read["compared"][0] == "No model mask is stored for this sample."
            assert "Nuclei · Present · 2700 pixels" in read["structures"][0]
            assert "Stroma · Present · 600 pixels" in read["structures"][0]
            assert read["pins"] == [
                f"1. {stack.username} · Nuclei · Check this edge. | Show | Resolve"
            ]
            assert read["record"] == "Good with coverage" and read["answers"] == ["", ""]
            assert read["layers"] == {} and read["overlay_pins"] == [[1, 60, 40]]
            assert "00ff00" not in read["line"] and read["all"] == 2
            # This desktop maximizes ordinary windows: the aids keep their size, with their
            # title bar on screen, over the right half of the image. They are put back there
            # when a window manager moves the new window, which the probe did once.
            left, across = read["view"][3], read["view"][4]

            def beside(a):
                x, y, width, height = a["window"]
                small = width < 600 and height < 760 and y >= 0
                return small and left + across / 2 < x and x + width <= left + across + 20

            assert aids(beside)["displaced"]
            viewer.shot("qupath-aids-opened")

            # The earlier revision is drawn over the image, and is no object of it: hiding
            # the annotations leaves it, and a draft saved meanwhile does not contain it.
            viewer.click(reach("earlier"))
            aids(lambda a: a["layers"] == {"earlier": 1} and "00ff00" in a["line"])
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: not v["mask_visible"] and "00ff00" in v["aids"]["line"])
            viewer.shot("qupath-aids-earlier-only")
            viewer.press("Alt+Shift+M")
            viewer.feature(lambda v: v["mask_visible"])

            # A changed place is shown beside the window, not under it.
            viewer.click(aids()["at"]["place"])
            jumped = aids(lambda a: a.get("mark") == [35, 25])
            center_x, _, downsample, left, width = jumped["view"]
            on_screen = left + width / 2 + (35 - center_x) / downsample
            assert left + 20 < on_screen < jumped["window"][0] - 20, jumped

            # Compare with the model: one explicit run, kept for comparison only.
            assert not [p for p in service.store.list(Proposal) if p.asset_id == whole["id"]]
            viewer.click(reach("run"))
            compared = aids(lambda a: a["layers"].get("model", 0) > 0 and not a["job"], timeout=180)
            assert compared["against"].startswith("Against the model mask shown: ")
            assert compared["layers"]["earlier"] == 1 and compared["all"] == 2
            kept = [p for p in service.store.list(Proposal) if p.asset_id == whole["id"]]
            assert [p.status for p in kept] == ["comparison"] and revision(whole) == 2
            viewer.click(viewer.feature()["places"]["draft"])
            viewer.state(lambda v: "Saved QuPath draft" in v["history"], timeout=30)
            assert aids()["saved"] == 2 and viewer.state()["objects"] == 2
            viewer.shot("qupath-aids-compared")

            # A colleague runs the same model again, so the prediction listed here is no longer
            # stored. Asked for, it is not drawn; the list is read again and offers the newer one.
            masks = f"/api/assets/{whole['id']}/model-masks"
            again = {"model_id": client.get(masks)["models"][0]["id"], "base_revision": 2}
            client.wait(client.post(masks, again)["id"])
            assert kept[0].id not in [p["proposal_id"] for p in client.get(masks)["predictions"]]
            viewer.click(reach("model"))
            aids(lambda a: "model" not in a["layers"] and a["note"] == "The comparison is hidden.")
            viewer.click(reach("model"))
            gone = aids(lambda a: a["note"].startswith("That model mask is no longer stored"))
            assert "model" not in gone["layers"] and gone["all"] == 2
            viewer.click(reach("model"))
            aids(lambda a: a["layers"].get("model", 0) > 0 and a["against"].startswith("Against"))

            # A pin at a place of the image, with a comment; then the first pin is resolved.
            viewer.click(reach("pin_text"))
            viewer.page.keyboard.type("Look here")
            viewer.click(reach("pin"))
            aids(lambda a: a["note"].startswith("Click the place in the image"))
            seen = aids()
            center_x, center_y, downsample, left, width = seen["view"]
            image = viewer.feature()["places"]["image"]
            viewer.click(
                (image[0] + (35 - center_x) / downsample, image[1] + (25 - center_y) / downsample)
            )
            added = aids(lambda a: a["note"].startswith("Pin added at row"), timeout=30)
            assert len(added["pins"]) == 2 and added["pins"][1].endswith(
                "Look here | Show | Resolve"
            )
            assert added["all"] == 2 and len(added["overlay_pins"]) == 2
            placed = client.get(pins)[1]
            assert abs(placed["position"][0] - 25) <= 2 and abs(placed["position"][1] - 35) <= 2
            assert placed["base_revision"] == 2 and placed["message"] == "Look here"
            viewer.shot("qupath-aids-pin")
            viewer.click(reach("resolve"))
            aids(lambda a: a["note"] == "Pin resolved." and len(a["pins"]) == 1)
            assert [p["message"] for p in client.get(pins)] == ["Look here"]

            # Coverage, through the server's own rules: an answer the mask contradicts is
            # refused and records nothing; the confirmed answers are accepted as Good.
            def answer_with(index, keys, wanted):
                # The list of answers is a pop-up: it takes the keys once it is open.
                viewer.click(reach("answers")[index])
                aids(lambda a: a["open"][index])
                for key in (*keys, "Enter"):
                    viewer.press(key)
                    viewer.page.wait_for_timeout(150)
                aids(lambda a: a["answers"][index] == wanted and not any(a["open"]))

            for index in range(2):
                answer_with(index, ("ArrowDown", "ArrowDown"), "Confirmed absent")
            viewer.click(reach("record"))
            viewer.state(lambda v: "Recheck which labels are present or absent" in v["status"])
            assert decisions() == [] and revision(whole) == 2
            for index in range(2):
                answer_with(index, ("ArrowUp",), "Present")
            reads = aids()["reads"]
            viewer.click(reach("record"))
            viewer.state(lambda v: "Review saved: Good with coverage · revision 2." in v["history"])
            # What was recorded is read again, without being asked.
            aids(lambda a: a["reads"] > reads and a["note"] == "" and a["changed"])
            assert decisions() == [("accepted", "")] and revision(whole) == 2
            covered = client.get(f"/api/assets/{whole['id']}/coverage")["structures"]
            assert [item["state"] for item in covered] == ["present", "present"]
            viewer.shot("qupath-aids-coverage")

            # A colleague submits a newer revision: nothing is compared with the one on
            # screen any more, no outline stays, and a decision on it is refused.
            def refreshed():
                # Read again, and wait for that reading: the parts are empty while it lasts.
                before = aids()["reads"]
                viewer.click(reach("refresh"))
                return aids(lambda a: a["reads"] > before and a["note"] == "" and a["changed"])

            refreshed()
            viewer.click(reach("earlier"))
            aids(lambda a: a["layers"] == {"earlier": 1})
            third = second.copy()
            third[200:210, 200:210] = 1
            submitted(client, whole, third, 2)
            behind = refreshed()
            assert behind["changed"][0].startswith(moved_on)
            assert behind["compared"][0].startswith(moved_on)
            assert behind["structures"][0].startswith(moved_on)
            assert behind["layers"] == {} and "00ff00" not in behind["line"]
            viewer.shot("qupath-aids-behind")
            # The panel's keys work from this window too. Good and next is refused and stays.
            before = viewer.state()["status"]
            viewer.press("Alt+Shift+Enter")
            viewer.state(lambda v: v["status"] != before, timeout=30)
            assert not viewer.state()["status"].startswith("Review saved")
            assert viewer.state()["asset_id"] == whole["id"] and decisions() == [("accepted", "")]
            assert moves(viewer) == []

            # Next sample goes on without a decision. Good and next decides the other sample
            # and opens what the server names: the item after it, a region of the third
            # sample. The first sample, skipped here, comes back after the rest.
            def moved(count, asset):
                return viewer.state(
                    lambda v: len(moves(viewer)) == count and v["asset_id"] == asset["id"],
                    timeout=90,
                )

            viewer.press("Alt+Shift+N")
            moved(1, other)
            viewer.state(lambda v: "Loaded server revision 1" in v["history"], timeout=60)

            # Each region opens with its outline selected, and the second is shown without
            # loading the image again.
            def beside_aids(scope):
                """A region is shown whole, in the part of the image that the aids leave free."""

                def clear(a):
                    center_x, _, downsample, left, _ = a["view"]
                    middle = left + a["view"][4] / 2
                    start = middle + (scope["x"] - center_x) / downsample
                    end = middle + (scope["x"] + scope["width"] - center_x) / downsample
                    return left < start and end < a["window"][0]

                return aids(clear)

            viewer.press("Alt+Shift+Enter")
            moved(2, parts)
            assert decisions() == [("accepted", "")] * 2
            viewer.state(lambda v: v["selected"] == 1, timeout=60)
            assert "Opening the next sample: parts.png · Region 1" in moves(viewer)[1]
            beside_aids(regions[0])
            viewer.shot("qupath-review-first-region")
            viewer.press("Alt+Shift+Enter")
            second_region = moved(3, parts)
            assert "Next region of this sample: Region 2" in moves(viewer)[2]
            viewer.state(lambda v: v["selected"] == 1, timeout=60)
            assert decisions() == [("accepted", "")] * 3
            assert second_region["history"].count("Connected to Checks · parts.png") == 1
            beside_aids(regions[1])
            viewer.shot("qupath-review-second-region")
            viewer.press("Alt+Shift+Enter")
            moved(4, whole)
            assert decisions() == [("accepted", "")] * 4
            # The first sample was left with a draft of revision 2: nothing is decided on that.
            again = viewer.state(
                lambda v: "Server revision 3 is not shown here" in v["status"], timeout=60
            )
            assert again["objects"] == 2 and session_of(viewer).asset_id == whole["id"]
            viewer.shot("qupath-review-back-at-first")

            # Needs changes and next, with a comment, on the newer revision; then nothing waits.
            viewer.click(viewer.placed()["server"])
            viewer.state(lambda v: "Loaded server revision 3" in v["history"], timeout=60)
            viewer.click(viewer.placed()["comment"])
            viewer.page.keyboard.type("Trim the new block")
            viewer.click(viewer.feature()["places"]["changes_next"])
            done = viewer.state(
                lambda v: "No more samples are waiting for you in this project." in v["status"],
                timeout=90,
            )
            assert done["asset_id"] == whole["id"]
            assert decisions() == [("accepted", "")] * 4 + [
                ("changes_requested", "Trim the new block")
            ]
            viewer.shot("qupath-review-nothing-left")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"qupath-aids-page-{index}.png"))
            context.close()
            browser.close()


def test_qupath_reviewer_corrects_a_region_of_a_slide(qupath_desktop, monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    import slide_fixture
    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    # A picture of a megapixel counts as a slide: too large to decode whole.
    monkeypatch.setattr("monailabel.server.slides.service.MAX_IMAGE_PIXELS", 200000)
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
        {"id": 2, "name": "Stroma", "color": "#ff00ff"},
    ]
    project = client.post("/api/projects", {"name": "Slide review", "labels": labels})
    prefix = f"/api/projects/{project['id']}"
    path = tmp_path / "tissue.tif"
    tissue = slide_fixture.picture(900, 1200, seed=5)
    slide_fixture.write_slide(
        path, slide_fixture.pyramid(tissue, 3, tile=256, compression=slide_fixture.LZW)
    )
    response = client.http.post(
        prefix + "/assets/upload", params={"name": "tissue.tif"}, content=path.read_bytes()
    )
    assert response.status_code == 201 and response.json()["slide"], response.text
    slide = response.json()
    region = {"x": 300, "y": 200, "width": 256, "height": 192}
    first = np.zeros((192, 256), np.uint8)
    first[40:100, 60:140] = 1

    def submit(mask, revision):
        """A revision of the region, as its annotator's viewer submits it."""
        metadata = {"region": region, "base_revision": revision, "covered_labels": [0, 1, 2]}
        response = client.http.post(
            f"/api/assets/{slide['id']}/slide/region-submissions",
            files={"metadata": (None, json.dumps(metadata)), "mask": ("mask.bin", mask.tobytes())},
        )
        assert response.status_code == 201, response.text
        return response.json()

    submitted_first = submit(first, 0)
    # Someone who may review this project and not annotate in it.
    person = {"username": "slide-reviewer", "password": stack.password}
    reviewer = client.post("/api/auth/users", person)
    client.http.put(
        prefix + "/members", json={"user_id": reviewer["id"], "roles": ["reviewer"]}
    ).raise_for_status()

    def unit():
        (found,) = client.get(prefix + "/review-units")
        return found

    def stored(revision):
        response = client.http.get(
            f"/api/review-units/{unit()['id']}/region-mask", params={"base_revision": revision}
        )
        response.raise_for_status()
        return np.frombuffer(response.content, np.uint8).reshape(192, 256)

    def decisions():
        return [
            (d["revision"], d["verdict"], d["comment"], d["reviewer_id"])
            for d in client.get(prefix + "/decisions")
        ]

    def revisions():
        saved = client.get(f"/api/review-units/{unit()['id']}/annotations")
        return [(a["revision"], a["corrects"], a["created_by"]) for a in saved]

    name = unit()["name"]
    edited = (
        "The labels shown in this region differ from its submitted revision. Choose Good with "
        "corrections to accept them as its next revision, or undo your changes before deciding."
    )
    newer = (
        "This region has a newer revision on the server, so your corrections were not saved. "
        "They stay on screen. Choose Load submitted regions to see the current revision: the "
        "objects it replaces are kept in a file."
    )

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, SimpleNamespace(url=stack.url, **person))
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, slide["name"])
            # The submitted region is fetched and shown; the slide itself is read in tiles.
            opened = viewer.state(
                lambda v: f"Loaded {name} · revision 1 · Pending review." in v["history"],
                timeout=120,
            )
            assert opened["mode"] == "review" and opened["objects"] == 2
            assert viewer.feature()["regions"] == {"300:200:256:192:": 1}

            def named(value):
                return {("outline" if s["outline"] else s["cls"]): s for s in value["shapes"]}

            def shapes(predicate=lambda found: True):
                def ready(value):
                    found = named(value)
                    return len(value["shapes"]) == 2 == len(found) and predicate(found)

                return named(viewer.feature(ready))

            def within(shape, across=0.5, down=0.5):
                left, top, right, bottom = shape["screen"]
                return left + (right - left) * across, top + (bottom - top) * down

            def choose(which, at):
                """Select an object as QuPath's Move tool does: with a double click on it."""
                spot = viewer.point(at)
                # The pointer is brought there first: clicks sent at once after a drag were
                # not taken as a double click.
                viewer.page.mouse.move(*spot, steps=4)
                viewer.page.wait_for_timeout(300)
                viewer.page.mouse.dblclick(*spot, delay=40)
                return shapes(
                    lambda found: (
                        found[which]["selected"] and sum(s["selected"] for s in found.values()) == 1
                    )
                )

            def drag(by):
                """Move the selected label object with the mouse."""
                before = shapes()["Nuclei"]
                start = within(before)
                # Pressed at once, this would count as a third click, which selects the next
                # object under the pointer instead.
                viewer.page.wait_for_timeout(900)
                viewer.page.mouse.move(*viewer.point(start))
                viewer.page.mouse.down()
                viewer.page.mouse.move(*viewer.point((start[0] + by[0], start[1] + by[1])), steps=8)
                viewer.page.mouse.up()
                # QuPath takes the movements one by one: its place is read once it rests.
                seen, since = None, time.monotonic()

                def rests(found):
                    nonlocal seen, since
                    if found["Nuclei"]["image"] != seen:
                        seen, since = found["Nuclei"]["image"], time.monotonic()
                    moved = abs(seen[0] - before["image"][0]) > 8
                    return moved and time.monotonic() - since >= 1

                return shapes(rests)["Nuclei"]

            def button(which):
                x, y, width, height = viewer.feature()["bounds"][which]
                viewer.click((x + width / 2, y + height / 2))

            def said(text, timeout=60):
                return viewer.state(lambda v: v["status"] == text, timeout=timeout)

            shown = shapes()
            assert shown["Nuclei"]["image"] == [360, 240, 80, 60]
            viewer.shot("qupath-correct-opened")

            # The reviewer moves the nuclei inside the region, with QuPath's own tool.
            viewer.to_image()
            viewer.press("m")
            choose("Nuclei", within(shown["Nuclei"]))
            moved = drag((45, 30))
            x, y, width, height = moved["image"]
            assert x > 360 and x + width < 556 and y > 240 and y + height < 392
            # Good is about the submitted labels: edited ones are not accepted by it.
            choose("outline", within(shapes()["outline"], 0.9, 0.9))
            button("good")
            said(edited)
            assert decisions() == [] and unit()["revision"] == 1
            viewer.shot("qupath-correct-good-refused")

            # Good with corrections makes them the next revision of the region, with Good on it.
            viewer.click(viewer.placed()["comment"])
            viewer.feature(lambda v: v["comment_focused"], timeout=15)
            viewer.page.keyboard.type("Nuclei were placed too far left.")
            button("corrected")
            said(f"Review saved: Good with corrections · {name} · revision 2 corrects revision 1.")
            assert viewer.feature()["regions"] == {"300:200:256:192:": 2}
            assert viewer.feature()["comment"] == ""
            assert revisions() == [
                (1, None, submitted_first["created_by"]),
                (2, submitted_first["id"], reviewer["id"]),
            ]
            assert decisions() == [
                (2, "accepted", "Nuclei were placed too far left.", reviewer["id"])
            ]
            assert client.get(f"/api/assets/{slide['id']}")["revision"] == 2
            assert viewer.state()["revision"] == 2
            second = stored(2)
            # The labels the server holds are the ones on screen: moved, not redrawn.
            rows, columns = np.nonzero(second)
            assert set(np.unique(second)) == {0, 1} and abs(int(second.sum()) - 4800) < 300
            assert abs(columns.min() + 300 - x) <= 1 and abs(rows.min() + 200 - y) <= 1
            assert shapes()["Nuclei"]["image"] == moved["image"]
            viewer.shot("qupath-correct-saved")
            # The panel now shows that revision and knows its decision: Good applies to it.
            button("good")
            said(f"Review saved: Good · {name} · revision 2.")
            assert [d[:2] for d in decisions()] == [(2, "accepted")] * 2

            # The annotator revises the region meanwhile. A correction of the revision that is
            # still shown here is refused, and what the reviewer drew stays as it is.
            third = np.zeros((192, 256), np.uint8)
            third[120:170, 20:90] = 2
            submit(third, 2)
            choose("Nuclei", within(shapes()["Nuclei"]))
            again = drag((-30, 20))
            choose("outline", within(shapes()["outline"], 0.9, 0.9))
            button("corrected")
            said(newer)
            assert shapes()["Nuclei"]["image"] == again["image"]
            assert viewer.feature()["regions"] == {"300:200:256:192:": 2}
            assert unit()["revision"] == 3 and len(decisions()) == 2 and len(revisions()) == 3
            viewer.shot("qupath-correct-stale-kept")

            # The current revision is loaded over them, with a copy of what it replaced, and
            # is accepted as it is: nothing changed, so no revision is made.
            viewer.click(viewer.placed()["server"])
            loaded = viewer.state(
                lambda v: v["status"].startswith(f"Loaded {name} · revision 3 · Pending review."),
                timeout=60,
            )
            assert "The objects they replaced are kept in" in loaded["status"]
            now = shapes(lambda found: "Stroma" in found)
            assert now["Stroma"]["image"] == [320, 320, 70, 50]
            choose("outline", within(now["outline"], 0.9, 0.3))
            button("corrected")
            said(f"Review saved: Good · {name} · revision 3. Nothing in it was changed.")
            assert unit()["revision"] == 3 and len(revisions()) == 3
            assert decisions()[2:] == [(3, "accepted", "", reviewer["id"])]
            np.testing.assert_array_equal(stored(3), third)
            viewer.shot("qupath-correct-unchanged")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(
                        path=str(stack.artifacts / f"qupath-correct-page-{index}.png")
                    )
            context.close()
            browser.close()


class TileDetector:
    """Labels the dark pixels that have only dark pixels around them, in what it is given."""

    def __init__(self):
        self.delay, self.calls = 0.0, 0

    @staticmethod
    def nuclei(dark):
        from scipy import ndimage

        return ndimage.binary_erosion(dark, np.ones((7, 7), bool), border_value=1)

    def predict(self, image, labels, prompt, model):
        time.sleep(self.delay)
        self.calls += 1
        return Prediction(self.nuclei(image[..., 0] < 0.4).astype(np.uint8))


def test_qupath_annotates_an_area_of_a_slide_in_tiles(qupath_desktop, tmp_path):
    import re

    import slide_fixture
    from playwright.sync_api import sync_playwright
    from scipy import ndimage

    from monailabel.core.models import ImageTiling, ModelRecord
    from monailabel.core.slide_areas import SlideArea, area_cells

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
    ]
    project = client.post("/api/projects", {"name": "Slide areas", "labels": labels})
    prefix = f"/api/projects/{project['id']}"
    # A slide of 182 megapixels, light with dark discs (x, y, radius). The first lies where
    # the four regions of the first area meet, the next two on a border between two of them,
    # one on the area's own edge, and the last two in the second area.
    width, height = 14000, 13000
    spots = [
        (3390, 3150, 420),
        (3380, 1500, 150),
        (1800, 3140, 180),
        (1200, 1100, 60),
        (2500, 900, 35),
        (4600, 1300, 90),
        (5200, 2400, 40),
        (4300, 4500, 120),
        (1500, 4700, 70),
        (2600, 4200, 30),
        (5000, 5000, 55),
        (700, 2600, 100),
        (9000, 9000, 500),
        (11000, 7500, 250),
    ]
    path = tmp_path / "tissue.tif"
    slide_fixture.write_slide(path, slide_fixture.spotted(width, height, spots))
    response = client.http.post(
        prefix + "/assets/upload", params={"name": "tissue.tif"}, content=path.read_bytes()
    )
    assert response.status_code == 201 and response.json()["slide"], response.text
    slide = response.json()
    # A model of this server, and one that counts as remote: its provider is replaced here,
    # so nothing leaves the server.
    detector, remote = TileDetector(), TileDetector()
    local = ModelRecord(
        project_id=project["id"], name="Detector", provider="detector", label_ids=[0, 1]
    )
    with service.store.transaction() as session:
        session.insert(local)
    service.models.providers["detector"] = detector
    hosted = client.post(
        prefix + "/models",
        {
            "name": "Remote detector",
            "provider": "http-mask",
            "label_ids": [0, 1],
            "config": {"url": "http://unused.test/predict"},
        },
    )
    service.models.providers["http-mask"] = remote

    def proposals():
        return service.store.list(Proposal, project["id"])

    def jobs():
        """The area jobs of the project; opening the slide is a job of another kind."""
        found = client.get(prefix + "/jobs")
        return sorted(j["status"] for j in found if j["kind"] == "annotate_area")

    def units():
        return client.get(prefix + "/review-units")

    def expected(area):
        """What the detector answers for the whole area at once."""
        pixels = slide_fixture.spots_region(area.x, area.y, area.width, area.height, spots)
        return TileDetector.nuclei(pixels[..., 0] < 102).astype(np.uint8)

    def assembled(area, found):
        whole = np.full((area.height, area.width), 255, np.uint8)
        for proposal in found:
            r = proposal.image_region
            top, left = r.y - area.y, r.x - area.x
            whole[top : top + r.height, left : left + r.width] = service.artifacts.array(
                proposal.mask_key
            )
        return whole

    typed = (
        "This selection is larger than one region. Choose ▶ Update region to annotate it in "
        "tiles, as several regions."
    )

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, slide["name"])
            opened = viewer.state(lambda v: v["asset_id"] == slide["id"], timeout=120)
            assert opened["mode"] == "annotation" and opened["target"] == "Nuclei"
            assert opened["selected_model"] == "Detector"

            def said(text, timeout=60):
                return viewer.state(lambda v: v["status"] == text, timeout=timeout)

            def shapes(count, timeout=30):
                return viewer.feature(lambda v: len(v["shapes"]) == count, timeout)["shapes"]

            def button(which):
                x, y, w, h = viewer.feature()["bounds"][which]
                viewer.click((x + w / 2, y + h / 2))

            def draw(start, end):
                """Draw a rectangle over part of the slide, given as fractions of it."""
                left, top, right, bottom = viewer.feature()["image_screen"]
                before = len(viewer.feature()["shapes"])
                if not viewer.feature()["image_focused"]:
                    viewer.to_image()
                viewer.press("r")  # QuPath's own rectangle tool.
                corners = [
                    (left + (right - left) * across, top + (bottom - top) * down)
                    for across, down in (start, end)
                ]
                viewer.page.mouse.move(*viewer.point(corners[0]))
                viewer.page.mouse.down()
                viewer.page.mouse.move(*viewer.point(corners[1]), steps=24)
                # The display sends the last movement a moment later; released before it,
                # the rectangle ends where the movement before it was.
                viewer.page.wait_for_timeout(300)
                viewer.page.mouse.up()
                viewer.state(lambda v: v["selected"] == 1, timeout=15)
                (drawn,) = [s for s in shapes(before + 1) if s["selected"]]
                x, y, w, h = drawn["image"]
                # The pixels the outline covers, as the panel takes them.
                right, bottom = min(width, int(np.ceil(x + w))), min(height, int(np.ceil(y + h)))
                return SlideArea(x=int(x), y=int(y), width=right - int(x), height=bottom - int(y))

            def outlines(found):
                return sorted(tuple(int(v) for v in s["image"]) for s in found if s["outline"])

            def cells_of(area):
                cells = area_cells(area, ImageTiling())
                assert area.width * area.height > 16777216 and len(cells) == 4
                regions = sorted(
                    (c.region.x, c.region.y, c.region.width, c.region.height) for c in cells
                )
                return regions, sum(len(c.tiles) for c in cells)

            def parts_of(area, whole):
                """The parts of the objects of an area: the nuclei inside each region, and
                those that reach a border of one."""
                inside = []
                for cell in area_cells(area, ImageTiling()):
                    r = cell.region
                    top, left = r.y - area.y, r.x - area.x
                    found, count = ndimage.label(whole[top : top + r.height, left : left + r.width])
                    edges = np.concatenate([found[0], found[-1], found[:, 0], found[:, -1]])
                    inside.append(count - len(set(np.unique(edges)) - {0}))
                reaching = ndimage.label(whole)[1] - sum(inside)
                assert reaching > 0 and sum(inside) > 0
                return sorted(n for n in [*inside, reaching] if n)

            def done(count, tiles):
                return (
                    f"Annotated the area in {tiles:,} tiles, as {count} region(s) with an outline "
                    "each. An object that crosses a border between two regions is kept whole. "
                    "Correct the objects, then submit the regions for review."
                )

            # An area of about 25 megapixels: more than one region may hold.
            first = draw((0.05, 0.05), (0.42, 0.42))
            regions, tiles = cells_of(first)
            # A typed request does not start minutes of work on it.
            viewer.prompt("Annotate the nuclei here.")
            # The request stays in the field, as after any refusal; it is removed here.
            assert said(typed)["draft"] == "Annotate the nuclei here."
            assert jobs() == [] and not service.assistants.provider.queue
            viewer.shot("qupath-area-drawn")
            field = viewer.state()
            viewer.click((field["x"], field["y"]))
            viewer.feature(lambda v: v["prompt_focused"], timeout=15)
            # A capital letter would reach QuPath as Ctrl+Shift+A, its full-image annotation.
            viewer.press("Control+a")
            viewer.press("Delete")
            viewer.state(lambda v: v["draft"] == "", timeout=15)

            # The area is annotated in tiles as one job, whose tiles the panel shows. Cancel
            # stops it, and nothing here changes.
            detector.delay = 0.2
            viewer.to_image()
            viewer.press("Alt+Shift+U")
            running = viewer.feature(
                lambda v: re.fullmatch(
                    rf"running · Tile \d+ of {tiles} · region \d of 4 · Detector",
                    v["status_tip"] or "",
                ),
                timeout=60,
            )
            assert running["busy"] and running["waiting"]["job"]
            viewer.shot("qupath-area-running")
            button("cancel")
            stopped = said("The annotation of the area was cancelled. Nothing was changed.")
            assert "You: Update Nuclei in the selected area" in stopped["history"]
            assert jobs() == ["cancelled"] and proposals() == []
            (kept,) = shapes(1)
            assert kept["outline"] and kept["selected"]
            assert viewer.feature()["waiting"] == {"regions": 0, "proposals": 0, "job": False}
            partial = detector.calls
            assert 0 < partial < tiles

            # Run to its end, the area is four regions with an outline each. The nuclei
            # inside each region are one object, and those on a border of a region are one
            # more: none is cut or doubled at a border between two tiles or two regions.
            detector.delay = 0.0
            viewer.press("Alt+Shift+U")
            said(done(4, tiles), timeout=180)
            assert detector.calls == partial + tiles
            found = proposals()
            assert len(found) == 4 and all(p.status == "pending" for p in found)
            whole = assembled(first, found)
            np.testing.assert_array_equal(whole, expected(first))
            first_parts = parts_of(first, whole)
            assert sum(first_parts) == ndimage.label(whole)[1] >= 10
            shown = shapes(4 + len(first_parts))
            assert outlines(shown) == regions
            assert sorted(s["parts"] for s in shown if s["cls"] == "Nuclei") == first_parts
            assert not any(s["selected"] for s in shown)
            assert viewer.feature()["waiting"] == {"regions": 4, "proposals": 4, "job": False}
            assert units() == [] and client.get(f"/api/assets/{slide['id']}")["revision"] == 0
            viewer.shot("qupath-area-annotated")

            # Undone, the regions are no longer what Submit would send.
            viewer.prompt("undo")
            said("Restored the previous annotation objects.")
            assert len(shapes(1)) == 1
            assert viewer.feature()["waiting"] == {"regions": 0, "proposals": 0, "job": False}
            viewer.click(viewer.placed()["submit"])
            said(
                "Select the outline of the region to submit. A whole slide is submitted one "
                "region at a time."
            )
            assert units() == []
            # Done again, they are submitted as four regions, each crediting its proposal,
            # with the labels the server proposed: stitching changed no pixel.
            viewer.prompt("redo")
            said("Restored the previous annotation objects.")
            assert sorted(s["parts"] for s in shapes(len(shown)) if s["cls"] == "Nuclei") == (
                first_parts
            )
            viewer.click(viewer.placed()["submit"])
            said("Submitted 4 region(s) of this slide for independent review.", timeout=120)
            submitted = units()
            assert (
                sorted(
                    tuple(u["scope"]["region"][k] for k in ("x", "y", "width", "height"))
                    for u in submitted
                )
                == regions
            )
            assert all(p.status == "accepted" for p in proposals())
            for unit in submitted:
                r = unit["scope"]["region"]
                stored = client.http.get(
                    f"/api/review-units/{unit['id']}/region-mask", params={"base_revision": 1}
                )
                stored.raise_for_status()
                top, left = r["y"] - first.y, r["x"] - first.x
                np.testing.assert_array_equal(
                    np.frombuffer(stored.content, np.uint8).reshape(r["height"], r["width"]),
                    whole[top : top + r["height"], left : left + r["width"]],
                )
            assert viewer.feature()["waiting"] == {"regions": 0, "proposals": 0, "job": False}
            viewer.shot("qupath-area-submitted")

            # Tiles go to a remote model only after the person agreed, in a dialog that says
            # how many and to whom.
            viewer.prompt(
                "Use the Remote detector model.",
                call("select_annotation_model", model_id=hosted["id"]),
            )
            viewer.state(lambda v: v["selected_model"] == "Remote detector", timeout=30)
            second = draw((0.52, 0.52), (0.9, 0.9))
            more_regions, more_tiles = cells_of(second)
            question = (
                f"This area would send {more_tiles:,} tiles of the slide to Remote detector, "
                "outside this server. Confirm remote processing to go on."
            )

            header = "Send tiles of this slide to a remote model?"

            def asked():
                viewer.to_image()
                viewer.press("Alt+Shift+U")
                assert settled_dialog(viewer, header)["content"] == question
                assert len(viewer.state()["dialogs"]) == 1
                viewer.shot("qupath-area-remote-question")

            before = jobs()
            asked()
            choose(viewer, header, "Cancel")
            viewer.state(
                lambda v: (
                    not v["dialogs"]
                    and v["status"] == "Nothing was sent. The area was not annotated."
                ),
                timeout=30,
            )
            assert remote.calls == 0 and jobs() == before and len(proposals()) == 4
            viewer.shot("qupath-area-remote-declined")
            asked()
            choose(viewer, header, "OK")
            said(done(4, more_tiles), timeout=180)
            assert remote.calls == more_tiles and detector.calls == partial + tiles
            later = [p for p in proposals() if p.status == "pending"]
            more = assembled(second, later)
            np.testing.assert_array_equal(more, expected(second))
            parts = sorted(first_parts + parts_of(second, more))
            shown = shapes(8 + len(parts))
            assert outlines(shown) == sorted(regions + more_regions)
            assert sorted(s["parts"] for s in shown if s["cls"] == "Nuclei") == parts
            viewer.shot("qupath-area-remote")

            # An area that already holds work is never replaced, and one that needs more tiles
            # than one request annotates is refused here, with its size and what to do.
            before = jobs()
            draw((0.3, 0.3), (0.7, 0.7))
            viewer.press("Alt+Shift+U")
            said(
                "This area already holds annotations or regions. Select an area clear of them, "
                "or remove them first."
            )
            large = draw((0.02, 0.02), (0.98, 0.98))
            columns, rows = -(-large.width // 192), -(-large.height // 192)
            assert columns * rows > 4096
            viewer.press("Alt+Shift+U")
            said(
                f"This area of {large.width:,} × {large.height:,} pixels needs "
                f"{columns * rows:,} tiles, and one request annotates at most 4,096, for example "
                "12,288 × 12,288 pixels. Select a smaller area, or annotate it in parts."
            )
            assert jobs() == before and remote.calls == more_tiles
            assert not viewer.state()["dialogs"] and len(proposals()) == 8
            viewer.shot("qupath-area-refused")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"qupath-area-page-{index}.png"))
            context.close()
            browser.close()


class SideClassifier:
    """Names what lies in the left half of what it is shown by the first category."""

    def classify(self, image, objects, categories, prompt, model):
        middle = image.shape[1] / 2
        return [
            ObjectClassification(
                object_id=o.id,
                category=categories[o.region.x + o.region.width / 2 >= middle],
            )
            for o in objects
        ]


def test_qupath_keeps_cell_types_with_the_annotation(qupath_desktop):
    from types import SimpleNamespace

    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
        {"id": 2, "name": "Stroma", "color": "#ff8800"},
    ]
    project, asset = sample(client, service, "Cells", labels)
    # No hosted model: the classifier of the sample's own model is this one.
    service.models.classifiers["http-mask"] = SideClassifier()
    mask = np.zeros((256, 256), np.uint8)
    mask[40:90, 30:80] = 1
    mask[150:200, 170:220] = 1
    first = submitted(client, asset, mask, 0)
    assert first["cell_types"] is None
    prefix = f"/api/projects/{project['id']}"
    person = {"username": "cell-reviewer", "password": stack.password}
    reviewer = client.post("/api/auth/users", person)
    client.http.put(
        prefix + "/members", json={"user_id": reviewer["id"], "roles": ["reviewer"]}
    ).raise_for_status()

    def revisions():
        return client.get(f"/api/assets/{asset['id']}/annotations")

    def typed(annotation):
        """Each cell type with the corner of the object of the stored label map that it names."""
        stored = client.http.get(f"/api/annotations/{annotation['id']}/mask.bin").content
        pixels = np.frombuffer(stored, np.uint8).reshape(256, 256)
        found = {}
        for cell in annotation["cell_types"]:
            assert pixels[cell["y"], cell["x"]] == cell["label_id"] == 1
            # The two nuclei share no row and no column.
            found[cell["category"]] = (
                int(np.flatnonzero(pixels[cell["y"]])[0]),
                int(np.flatnonzero(pixels[:, cell["x"]])[0]),
            )
        return found

    def named(value):
        return {s["cls"]: s for s in value["shapes"]}

    def within(shape, across=0.5, down=0.5):
        left, top, right, bottom = shape["screen"]
        return left + (right - left) * across, top + (bottom - top) * down

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        reviewing = None
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, asset["name"])
            viewer.state(lambda v: "Loaded server revision 1." in v["history"])
            assert [s["cls"] for s in viewer.feature()["shapes"]] == ["Nuclei"]

            # The annotator has the nuclei classified, and agrees to the categories.
            viewer.prompt(
                "Classify the annotated nuclei.",
                call("classify_objects", categories=["Tumor", "Immune"]),
            )
            choose(viewer, "Name the categories for these objects", "OK")
            applied = viewer.state(
                lambda v: "Candidate classifications: Tumor: 1, Immune: 1." in v["history"],
                timeout=90,
            )
            assert "Submitting saves these cell types with the annotation." in applied["history"]
            shown = named(viewer.feature(lambda v: len(v["shapes"]) == 2))
            assert shown["Nuclei: Tumor"]["image"] == [30, 40, 50, 50]
            assert shown["Nuclei: Immune"]["image"] == [170, 150, 50, 50]
            viewer.shot("qupath-cell-types-classified")
            # Nothing is saved on the server before the annotation is submitted.
            assert [a["cell_types"] for a in revisions()] == [None]

            x, y, width, height = viewer.feature()["bounds"]["submit"]
            viewer.click((x + width / 2, y + height / 2))
            sentence = "with 2 cell types (Immune: 1, Tumor: 1)."
            viewer.state(
                lambda v: v["status"] == "Submitted revision 2 for reviewer approval " + sentence
            )
            viewer.shot("qupath-cell-types-submitted")
            second = revisions()[1]
            assert second["revision"] == 2 and second["mask_key"] == first["mask_key"]
            assert typed(second) == {"Tumor": (30, 40), "Immune": (170, 150)}
            page.close()

            # Someone who may only review opens the revision: the cell types are shown with it.
            reviewing = browser.new_context(viewport={"width": 1600, "height": 1000})
            page = reviewing.new_page()
            login_workspace(page, SimpleNamespace(url=stack.url, **person))
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, asset["name"])
            loaded = "Loaded server revision 2. It has 2 cell types (Immune: 1, Tumor: 1)."
            opened = viewer.state(lambda v: loaded in v["history"], timeout=120)
            assert opened["mode"] == "review"
            shown = named(viewer.feature(lambda v: len(v["shapes"]) == 2))
            assert shown["Nuclei: Tumor"]["image"] == [30, 40, 50, 50]
            assert shown["Nuclei: Immune"]["image"] == [170, 150, 50, 50]
            viewer.shot("qupath-cell-types-reviewed")

            # The reviewer moves the tumor nucleus with QuPath's own tool and accepts.
            viewer.to_image()
            viewer.press("m")
            spot = viewer.point(within(shown["Nuclei: Tumor"]))
            viewer.page.mouse.move(*spot, steps=4)
            viewer.page.wait_for_timeout(300)
            viewer.page.mouse.dblclick(*spot, delay=40)
            viewer.feature(
                lambda v: (
                    named(v)["Nuclei: Tumor"]["selected"]
                    and sum(s["selected"] for s in v["shapes"]) == 1
                )
            )
            start = within(shown["Nuclei: Tumor"])
            # Pressed at once, this would count as a third click.
            viewer.page.wait_for_timeout(900)
            viewer.page.mouse.move(*viewer.point(start))
            viewer.page.mouse.down()
            viewer.page.mouse.move(*viewer.point((start[0] + 60, start[1] + 30)), steps=8)
            viewer.page.wait_for_timeout(300)
            viewer.page.mouse.up()
            seen, since = None, time.monotonic()

            def rests(value):
                nonlocal seen, since
                place = named(value)["Nuclei: Tumor"]["image"]
                if place != seen:
                    seen, since = place, time.monotonic()
                return seen[0] > 38 and time.monotonic() - since >= 1

            moved = named(viewer.feature(rests))["Nuclei: Tumor"]["image"]
            x, y, width, height = viewer.feature()["bounds"]["good"]
            viewer.click((x + width / 2, y + height / 2))
            viewer.state(lambda v: v["status"] == "Review saved: Good · revision 3 " + sentence)
            viewer.shot("qupath-cell-types-corrected")

            # The correction is the next revision, by the reviewer, with the cell types of its
            # objects: the tumor nucleus where it is now, the immune one as it was.
            saved = revisions()
            assert [(a["revision"], a["reviewer"]) for a in saved] == [
                (1, first["reviewer"]),
                (2, first["reviewer"]),
                (3, reviewer["id"]),
            ]
            assert saved[1] == second
            corrected = typed(saved[2])
            assert corrected["Immune"] == (170, 150)
            assert corrected["Tumor"][0] > 38
            assert all(abs(corrected["Tumor"][axis] - moved[axis]) <= 1 for axis in (0, 1))
            decisions = client.get(prefix + "/decisions")
            assert [(d["revision"], d["verdict"], d["reviewer_id"]) for d in decisions] == [
                (3, "accepted", reviewer["id"])
            ]
        finally:
            for index, window in enumerate(
                [*context.pages, *(reviewing.pages if reviewing else [])]
            ):
                if not window.is_closed():
                    window.screenshot(
                        path=str(stack.artifacts / f"qupath-cell-types-page-{index}.png")
                    )
            if reviewing:
                reviewing.close()
            context.close()
            browser.close()


def test_qupath_keyboard_stays_out_of_fields_nobody_clicked(qupath_desktop):
    """A button is disabled while its work runs. One that was clicked has the keyboard, and
    JavaFX would then give it to the next control: a text field, or a button, nobody chose."""
    from playwright.sync_api import sync_playwright

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
    ]
    project, first = sample(client, service, "Keyboard", labels)
    second = picture(client, project, "second.png", (200, 180, 210))
    third = picture(client, project, "third.png", (180, 200, 210))
    mask = np.zeros((256, 256), np.uint8)
    mask[40:90, 30:80] = 1
    submitted(client, first, mask, 0, labels=(0, 1))
    submitted(client, third, mask, 0, labels=(0, 1))

    def click_button(viewer, name):
        """Press a button of the panel with the mouse, which gives it the keyboard."""
        # Where it is once nothing moves: another sample, or another window, lays the panel out.
        viewer.placed()
        x, y, width, height = viewer.feature()["bounds"][name]
        viewer.click((x + width / 2, y + height / 2))

    def keyboard(viewer, home="image"):
        """Where the keyboard is once the panel has finished and nothing moves it any more."""
        previous, since = None, time.monotonic()

        def rests(value):
            nonlocal previous, since
            now = (value["busy"], value.get("focus"), value.get("focus_on"))
            if now != previous:
                previous, since = now, time.monotonic()
            return not value["busy"] and time.monotonic() - since >= 1

        value = viewer.feature(rests)
        held = (value.get("focus"), value.get("focus_on"), value["comment"])
        assert value[home + "_focused"] and value["comment"] == "", held
        return value

    def lines(viewer):
        return viewer.state()["history"].count("Assistant: ")

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, first["name"])
            viewer.state(lambda v: "Loaded server revision 1." in v["history"])
            viewer.to_image()
            assert viewer.feature()["tool"] == "Move"

            # Submit: the next key is QuPath's own, here the one of its rectangle tool, and
            # is not typed into the review comment.
            click_button(viewer, "submit")
            viewer.state(lambda v: v["status"].startswith("Submitted revision"))
            keyboard(viewer)
            viewer.shot("qupath-keyboard-submitted")
            viewer.press("r")
            viewer.feature(lambda v: v["tool"] == "Rectangle" and v["comment"] == "")
            viewer.press("m")
            viewer.feature(lambda v: v["tool"] == "Move")

            # A field that is typed in keeps the keyboard, though every letter of a target
            # label has the panel look at its controls again.
            x, y, width, height = viewer.feature()["bounds"]["target"]
            viewer.click((x + width / 3, y + height / 2))
            viewer.press("End")
            viewer.page.keyboard.type(" a")
            viewer.state(lambda v: v["target"] == "Nuclei a")
            for _ in range(2):
                viewer.press("Backspace")
            viewer.state(lambda v: v["target"] == "Nuclei")
            assert viewer.feature()["mask_visible"]
            viewer.to_image()

            # Submit and next: the keyboard is in the image of the sample that opens.
            click_button(viewer, "submit_next")
            viewer.state(lambda v: v["asset_id"] == second["id"], timeout=90)
            keyboard(viewer)

            # Next sample, back to the first one, which a colleague has revised and returned.
            changed = mask.copy()
            changed[150:200, 170:220] = 1
            held = client.get(f"/api/assets/{first['id']}")["revision"]
            newer = submitted(client, first, changed, held, labels=(0, 1))
            client.post(
                f"/api/annotations/{newer['id']}/decision",
                {"verdict": "changes_requested", "comment": "One more nucleus."},
            )
            click_button(viewer, "next")
            viewer.state(
                lambda v: (
                    v["asset_id"] == first["id"]
                    and f"Server revision {held + 1} is not shown here" in v["status"]
                ),
                timeout=90,
            )
            keyboard(viewer)

            # Load server revision.
            click_button(viewer, "server")
            viewer.state(
                lambda v: f"Loaded server revision {held + 1}." in v["history"], timeout=60
            )
            keyboard(viewer)
            viewer.shot("qupath-keyboard-loaded")
            page.close()

            # A reviewer's queue: Good and next, with nothing else waiting.
            page = context.new_page()
            page.goto(f"{stack.url}/reviews?project={project['id']}")
            viewer = Viewer(stack, page, third["name"], search=False)
            opened = viewer.state(lambda v: "Loaded server revision 1." in v["history"])
            assert opened["mode"] == "review"
            viewer.to_image()
            viewer.click(viewer.placed()["good_next"])
            viewer.state(
                lambda v: "No more samples are waiting for you in this project." in v["status"],
                timeout=90,
            )
            keyboard(viewer)

            # A review decision, without a comment and with one typed in its field.
            click_button(viewer, "good")
            viewer.state(lambda v: v["status"].startswith("Review saved: Good"))
            keyboard(viewer)
            viewer.click(viewer.placed()["comment"])
            viewer.feature(lambda v: v["comment_focused"], timeout=15)
            viewer.page.keyboard.type("Trim the edge")
            click_button(viewer, "bad")
            viewer.state(lambda v: v["status"].startswith("Review saved: Needs changes"))
            keyboard(viewer)
            decided = client.get(f"/api/projects/{project['id']}/decisions")
            assert sorted(
                (d["verdict"], d["comment"]) for d in decided if d["asset_id"] == third["id"]
            ) == [
                ("accepted", ""),
                ("accepted", ""),
                ("changes_requested", "Trim the edge"),
            ]

            # Popped out, the panel has a window of its own, without the image: the keyboard
            # stays with that window, in none of its controls.
            viewer.click(viewer.placed()["pop"])
            viewer.feature(lambda v: v["floating"])
            before = lines(viewer)
            click_button(viewer, "good")
            viewer.state(lambda v: v["history"].count("Assistant: ") > before, timeout=60)
            keyboard(viewer, "panel")
            viewer.shot("qupath-keyboard-popped-out")
            viewer.click(viewer.placed()["pop"])
            viewer.feature(lambda v: not v["floating"])

            # The Review aids window has a field for a pin's comment below Good with coverage.
            def aids(predicate=lambda value: True, timeout=30):
                return viewer.feature(lambda v: v.get("aids") and predicate(v["aids"]), timeout)[
                    "aids"
                ]

            def reach(name):
                """Scroll the Review aids window until one of its controls can be clicked."""
                previous = None
                for _ in range(16):
                    found = aids()
                    place = found["at"].get(name)
                    if name == "answers":
                        place = place[0] if place else None
                    if place and found["at"] == previous:
                        return place
                    previous = found["at"]
                    if not place:
                        x, y, width, height = found["window"]
                        viewer.page.mouse.move(*viewer.point((x + width / 2, y + height / 2)))
                        viewer.page.mouse.wheel(0, 240)
                    viewer.page.wait_for_timeout(700)
                raise AssertionError(f"{name} cannot be reached: {aids()}")

            viewer.click(viewer.placed()["aids"])
            aids(lambda a: a["showing"] and a["changed"], timeout=60)
            viewer.click(reach("answers"))
            aids(lambda a: a["open"][0])
            for key in ("ArrowDown", "Enter"):
                viewer.press(key)
                viewer.page.wait_for_timeout(150)
            aids(lambda a: a["answers"][0] == "Present" and not any(a["open"]))
            viewer.click(reach("record"))
            viewer.state(
                lambda v: "Review saved: Good with coverage · revision 1." in v["history"],
                timeout=60,
            )
            keyboard(viewer, "aids")
            viewer.shot("qupath-keyboard-aids")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(
                        path=str(stack.artifacts / f"qupath-keyboard-page-{index}.png")
                    )
            context.close()
            browser.close()


def effort(viewer, predicate=lambda found: True, timeout=30):
    return viewer.feature(lambda v: predicate(v["effort"]), timeout)["effort"]


def label(viewer, predicate=lambda shape: True):
    """The one labelled object on screen."""

    def found(value):
        return [shape for shape in value["shapes"] if shape["cls"] == "Nuclei"]

    def ready(value):
        return len(found(value)) == 1 and predicate(found(value)[0])

    return found(viewer.feature(ready))[0]


def move(viewer, by):
    """Move the label with QuPath's own tool: a double click selects it, a drag moves it."""
    before = label(viewer)
    left, top, right, bottom = before["screen"]
    # Near its lower edge, which the model's update of a region in its middle leaves.
    middle = ((left + right) / 2, top + (bottom - top) * 0.88)
    spot = viewer.point(middle)
    viewer.page.mouse.move(*spot, steps=4)
    viewer.page.wait_for_timeout(300)
    viewer.page.mouse.dblclick(*spot, delay=40)
    label(viewer, lambda shape: shape["selected"])
    # Pressed at once, this would count as a third click.
    viewer.page.wait_for_timeout(900)
    viewer.page.mouse.down()
    viewer.page.mouse.move(*viewer.point((middle[0] + by[0], middle[1] + by[1])), steps=8)
    viewer.page.mouse.up()
    return label(viewer, lambda shape: abs(shape["image"][0] - before["image"][0]) > 4)


def update_image(viewer):
    """The model's mask of the whole image, from the menu of Update."""
    viewer.click(viewer.state()["update_options"])
    offered = viewer.state(lambda v: "Update image" in v["menu_actions"])
    viewer.click(offered["menu_actions"]["Update image"])
    viewer.state(lambda v: v["status"].startswith("Added editable annotation objects"), timeout=90)


def opened(viewer, asset, said):
    """Another sample is on screen and the panel has finished loading it."""

    def shown(value):
        return (
            value["asset_id"] == asset["id"]
            and said in value["history"].rsplit("Opening the next sample", 1)[-1]
        )

    return viewer.state(shown, timeout=90)


def test_qupath_states_the_time_and_edits_of_a_correction(qupath_desktop):
    """A mask saved from QuPath goes with the seconds its person worked on that sample and the
    edits they made. The clock stops when they stop, and each sample has its own."""
    from playwright.sync_api import sync_playwright

    from monailabel.core.inspection import Correction

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
    ]
    project, first = sample(client, service, "Effort", labels)
    prefix = f"/api/projects/{project['id']}"
    # A generated mask of the first sample, made its draft as its row in My Work does: what
    # its annotator corrects, and what the server compares the submitted mask with.
    request = {
        "task": "prepare",
        "options": {
            "model_ids": [client.get(prefix + "/models")[0]["id"]],
            "limit": 1,
            "kind": "image2d",
        },
    }
    plan = client.post(prefix + "/agents/preview", request)
    job = client.post(
        prefix + "/agents/run",
        {"request": request, "fingerprint": plan["fingerprint"], "allow_remote": True},
    )
    while job["status"] in ("queued", "running"):
        time.sleep(0.2)
        job = client.get(f"/api/jobs/{job['id']}")
    assert job["status"] == "succeeded", job
    generated = job["result"]["checks"][0]["proposal_id"]
    client.http.post(f"/api/proposals/{generated}/start-draft").raise_for_status()
    others = {
        asset["id"]: asset
        for asset in (
            picture(client, project, "second.png", (200, 180, 210)),
            picture(client, project, "third.png", (180, 200, 210)),
        )
    }
    # The clock counts 30 seconds after the latest input; this check waits past a shorter time.
    unused = {"seconds": 0, "edits": 0, "idle": 2000}

    def record(asset):
        """What the server keeps with the current revision of a sample."""
        annotation = client.get(f"/api/assets/{asset['id']}")["annotation_id"]
        (found,) = [r for r in service.store.list(Correction) if r.annotation_id == annotation]
        return found

    def totals():
        found = client.get(prefix + "/corrections")
        return found["cases"], found["edits"], found["active_seconds"]

    def shortened(viewer):
        (viewer.report.parent / "correction-idle").write_text("2000")
        return effort(viewer, lambda found: found["idle"] == 2000)

    def wander(viewer, seconds):
        """Move the pointer over the image without a button or a key."""
        x, y = viewer.feature()["places"]["image"]
        for step in range(int(seconds * 2)):
            viewer.page.mouse.move(*viewer.point((x + 30 + 12 * (step % 5), y - 70)))
            viewer.page.wait_for_timeout(500)

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, first["name"])
            viewer.state(lambda v: "Loaded editable objects from the prepared mask" in v["history"])
            # A sample that opens with its generated mask is no work of the person yet.
            assert shortened(viewer) == unused

            # One object is moved; then the pointer wanders without a button or a key, which
            # is not work once the cut-off has passed: the clock stands still.
            began = time.monotonic()
            viewer.to_image()
            assert viewer.feature()["tool"] == "Move"
            move(viewer, (45, 30))
            worked = time.monotonic() - began
            effort(viewer, lambda found: found["edits"] == 1)
            wander(viewer, 7)
            rested = effort(viewer)
            viewer.page.wait_for_timeout(1500)
            assert effort(viewer) == rested and rested["edits"] == 1
            assert 1 <= rested["seconds"] <= worked + 3
            waited = time.monotonic() - began
            viewer.shot("qupath-effort-rested")

            # Submit and next: the mask is saved with both numbers, and the sample that opens
            # has a clock of its own.
            viewer.press("Alt+Shift+Enter")
            viewer.state(lambda v: v["asset_id"] in others, timeout=90)
            second = others.pop(viewer.state()["asset_id"])
            (third,) = others.values()
            opened(viewer, second, "Connected to Effort")
            one = record(first)
            assert one.edits == 1 and one.proposal_id == generated and one.changes
            # The keys of the shortcut are input again: at most the cut-off more.
            assert rested["seconds"] <= one.active_seconds <= rested["seconds"] + 2
            assert one.active_seconds <= waited - 4
            assert effort(viewer) == unused

            # The model's mask of the whole image is one edit, and moving its object another.
            # Next sample, without submitting: the time and the edits stay with the draft.
            update_image(viewer)
            effort(viewer, lambda found: found["edits"] == 1)
            viewer.to_image()
            move(viewer, (40, 25))
            left = effort(viewer, lambda found: found["edits"] == 2)
            viewer.press("Alt+Shift+N")
            opened(viewer, third, "Connected to Effort")
            assert effort(viewer) == unused
            update_image(viewer)
            viewer.to_image()
            move(viewer, (40, 25))
            effort(viewer, lambda found: found["edits"] == 2)
            viewer.press("Alt+Shift+Enter")
            opened(viewer, second, "Restored the saved QuPath draft")
            two = record(third)
            assert two.edits == 2 and two.active_seconds >= 1

            # The draft that was left goes on from its time and its edits. It was saved after
            # the keys of the shortcut, each at most the cut-off after the input before it.
            kept = effort(viewer)
            assert kept["edits"] == 2 and left["seconds"] <= kept["seconds"] <= left["seconds"] + 5
            # A selection box is no label, so drawing one is no edit. The model's update of
            # the region it selects is one.
            viewer.draw_region()
            viewer.page.wait_for_timeout(1000)
            assert effort(viewer)["edits"] == 2
            viewer.press("Alt+Shift+U")
            viewer.state(lambda v: v["status"].startswith("Applied"), timeout=90)
            effort(viewer, lambda found: found["edits"] == 3)
            viewer.press("Alt+Shift+S")
            viewer.state(lambda v: v["status"].startswith("Submitted revision 1"), timeout=60)
            three = record(second)
            assert three.edits == 3 and three.active_seconds > kept["seconds"]
            # Saved, both numbers start again for this sample.
            again = effort(viewer)
            assert again["edits"] == 0 and again["seconds"] <= 2
            viewer.shot("qupath-effort-submitted")

            # Managers see the totals of the revisions that are accepted.
            assert totals() == (0, 0, 0)
            annotation = client.get(f"/api/assets/{third['id']}")["annotation_id"]
            client.post(
                f"/api/annotations/{annotation}/decision", {"verdict": "accepted", "comment": ""}
            )
            assert totals() == (1, 2, two.active_seconds)

            # A colleague revises the third sample and returns it. What is done to the draft
            # of the earlier revision is not work on the server's one: loading that starts
            # both numbers again.
            changed = np.zeros((256, 256), np.uint8)
            changed[150:200, 170:220] = 1
            newer = submitted(client, third, changed, 1, labels=(0, 1))
            client.post(
                f"/api/annotations/{newer['id']}/decision",
                {"verdict": "changes_requested", "comment": "One more nucleus."},
            )
            viewer.to_image()
            viewer.press("Alt+Shift+N")
            viewer.state(
                lambda v: (
                    v["asset_id"] == third["id"]
                    and "Server revision 2 is not shown here" in v["status"]
                ),
                timeout=90,
            )
            viewer.to_image()
            move(viewer, (-30, 20))
            effort(viewer, lambda found: found["edits"] == 1 and found["seconds"] >= 1)
            viewer.click(viewer.placed()["server"])
            viewer.state(lambda v: "Loaded server revision 2." in v["history"], timeout=60)
            assert effort(viewer) == unused

            # With the sample's image closed in QuPath, what the person does there is no work
            # on the sample.
            viewer.to_image()
            (viewer.report.parent / "close-image").write_text("")
            viewer.feature(lambda v: not v["image_open"])
            viewer.page.wait_for_timeout(2500)
            closed = effort(viewer)
            viewer.click(viewer.feature()["places"]["image"])
            viewer.press("m")
            viewer.page.wait_for_timeout(2500)
            assert effort(viewer) == closed
            page.close()

            # A reviewer corrects the first sample and accepts it: their time and their edit
            # are added to the annotator's.
            page = context.new_page()
            page.goto(f"{stack.url}/reviews?project={project['id']}")
            viewer = Viewer(stack, page, first["name"], search=False)
            assert viewer.state(lambda v: "Loaded server revision 1." in v["history"])["mode"] == (
                "review"
            )
            assert shortened(viewer) == unused
            viewer.to_image()
            move(viewer, (-30, 20))
            reviewed = effort(viewer, lambda found: found["edits"] == 1)
            viewer.placed()
            x, y, width, height = viewer.feature()["bounds"]["corrected"]
            viewer.click((x + width / 2, y + height / 2))
            viewer.state(lambda v: v["status"].startswith("Review saved: Good · revision 2"))
            both = record(first)
            assert both.edits == one.edits + 1
            assert both.active_seconds >= one.active_seconds + max(1, reviewed["seconds"])
            assert totals() == (1, 2, both.active_seconds)

            # Good with coverage, from the review aids, saves the mask as well.
            def aids(predicate=lambda value: True, timeout=30):
                return viewer.feature(lambda v: v.get("aids") and predicate(v["aids"]), timeout)[
                    "aids"
                ]

            def reach(name):
                """Scroll the Review aids window until one of its controls can be clicked."""
                previous = None
                for _ in range(16):
                    found = aids()
                    place = found["at"].get(name)
                    if name == "answers":
                        place = place[0] if place else None
                    if place and found["at"] == previous:
                        return place
                    previous = found["at"]
                    if not place:
                        x, y, width, height = found["window"]
                        viewer.page.mouse.move(*viewer.point((x + width / 2, y + height / 2)))
                        viewer.page.mouse.wheel(0, 240)
                    viewer.page.wait_for_timeout(700)
                raise AssertionError(f"{name} cannot be reached: {aids()}")

            viewer.to_image()
            viewer.press("Alt+Shift+N")
            opened(viewer, second, "Loaded server revision 1.")
            assert effort(viewer) == unused
            viewer.to_image()
            move(viewer, (30, -20))
            effort(viewer, lambda found: found["edits"] == 1)
            viewer.click(viewer.placed()["aids"])
            aids(lambda a: a["showing"] and a["changed"], timeout=60)
            # Work in another window of QuPath counts as well: the answers are given in the
            # review aids, after a pause that stopped the clock.
            reach("answers")
            viewer.page.wait_for_timeout(3000)
            still = effort(viewer)
            viewer.click(reach("answers"))
            aids(lambda a: a["open"][0])
            for key in ("ArrowDown", "Enter"):
                viewer.press(key)
                viewer.page.wait_for_timeout(150)
            aids(lambda a: a["answers"][0] == "Present" and not any(a["open"]))
            effort(viewer, lambda found: found["seconds"] >= still["seconds"] + 2)
            viewer.click(reach("record"))
            viewer.state(
                lambda v: "Review saved: Good with coverage · revision 2." in v["history"],
                timeout=60,
            )
            covered = record(second)
            assert covered.edits == three.edits + 1
            assert covered.active_seconds > three.active_seconds
            assert totals() == (2, 6, both.active_seconds + covered.active_seconds)
            viewer.shot("qupath-effort-reviewed")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"qupath-effort-page-{index}.png"))
            context.close()
            browser.close()


def test_qupath_submits_a_reopened_draft_with_a_proposal_only_while_it_stands(qupath_desktop):
    """A reopened draft brings the proposal its mask began as, with its time and its edits.
    The revision is linked to the model while that proposal stands. Once it does not, the
    mask is submitted all the same, as one that no model made."""
    from playwright.sync_api import sync_playwright

    from monailabel.core.inspection import Correction
    from monailabel.core.models import Proposal

    stack, client = qupath_desktop
    service = stack.app.state.services
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
    ]
    project, first = sample(client, service, "Reopened", labels)
    second = picture(client, project, "second.png", (200, 180, 210))

    def record(asset):
        """What the server keeps with the current revision of a sample."""
        annotation = client.get(f"/api/assets/{asset['id']}")["annotation_id"]
        (found,) = [r for r in service.store.list(Correction) if r.annotation_id == annotation]
        return found

    def pending(asset):
        """The proposal of the model's mask that waits on a sample."""
        (found,) = [
            p
            for p in service.store.list(Proposal)
            if p.asset_id == asset["id"] and p.status == "pending"
        ]
        return found

    def corrected(viewer):
        """The model's mask of the whole image with its object moved: two edits."""
        update_image(viewer)
        viewer.to_image()
        move(viewer, (40, 25))
        return effort(viewer, lambda found: found["edits"] == 2)

    with sync_playwright() as playwright:
        browser, context = browser_context(playwright)
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            viewer = Viewer(stack, page, first["name"])
            viewer.state(lambda v: "Connected to Reopened" in v["history"])

            # Both samples are left as drafts of a corrected model mask.
            left = {first["id"]: corrected(viewer)}
            viewer.press("Alt+Shift+N")
            opened(viewer, second, "Connected to Reopened")
            left[second["id"]] = corrected(viewer)
            rejected, stands = pending(first), pending(second)
            # While its draft waits, the proposal of the first sample is rejected.
            client.post(f"/api/proposals/{rejected.id}/reject")
            viewer.press("Alt+Shift+N")
            opened(viewer, first, "Restored the saved QuPath draft")
            kept = effort(viewer)
            assert kept["edits"] == 2 and kept["seconds"] >= left[first["id"]]["seconds"]

            # Submit and next: the mask is saved with the time and the edits of its draft.
            # Nothing is refused over the proposal, and no model is credited with the mask.
            viewer.press("Alt+Shift+Enter")
            opened(viewer, second, "Restored the saved QuPath draft")
            one = record(first)
            assert (one.proposal_id, one.model_id, one.changes) == (None, None, {})
            assert one.edits == 2 and one.active_seconds >= left[first["id"]]["seconds"]
            assert service.store.get(Proposal, rejected.id).status == "rejected"
            assert client.get(f"/api/assets/{first['id']}")["revision"] == 1

            # The proposal of the second sample still stands: its revision names it.
            kept = effort(viewer)
            assert kept["edits"] == 2 and kept["seconds"] >= left[second["id"]]["seconds"]
            viewer.press("Alt+Shift+S")
            viewer.state(lambda v: v["status"].startswith("Submitted revision 1"), timeout=60)
            two = record(second)
            assert (two.proposal_id, [two.model_id]) == (stands.id, stands.model_ids)
            assert two.changes and two.edits == 2
            assert two.active_seconds >= left[second["id"]]["seconds"]
            assert service.store.get(Proposal, stands.id).status == "accepted"
            viewer.shot("qupath-reopened-proposal")
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(
                        path=str(stack.artifacts / f"qupath-reopened-page-{index}.png")
                    )
            context.close()
            browser.close()
