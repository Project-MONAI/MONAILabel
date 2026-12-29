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

"""Real native viewers, input streaming and reconnects from a browser-only client."""

import contextlib
import errno
import gzip
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import time

import httpx
import nibabel as nib
import numpy as np
import pytest
from conftest import ROOT, VideoStack
from PIL import Image
from test_video_cvat import login_workspace
from volume_fixture import reference_mask, small_project

from monailabel.client.client import Client
from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.models import ModelRecord, Proposal, User
from monailabel.core.ports import Prediction
from monailabel.server.dataset_downloads import Downloads
from monailabel.server.desktops.models import DesktopSession
from monailabel.viewers import browser_desktop

pytestmark = pytest.mark.desktop_e2e

SLICER_PROBE = """
# Test observation only; the production bridge above handles all viewer actions.
import hashlib
import json
from pathlib import Path
def observe_desktop():
    dock = slicer.monailabelAssistant
    if not dock.asset or dock.loading or dock.future or dock.job_id:
        return
    point = dock.prompt.mapToGlobal(qt.QPoint(20, 20))
    def center(widget):
        point = widget.mapToGlobal(qt.QPoint(widget.width // 2, widget.height // 2))
        return [point.x(), point.y()]
    modal = qt.QApplication.activeModalWidget()
    buttons = (
        {str(button.text): center(button) for button in modal.buttons()}
        if isinstance(modal, qt.QMessageBox) else {}
    )
    Path('/session/observed.json').write_text(json.dumps({
        'asset_id': dock.asset['id'], 'revision': dock.asset['revision'],
        'mode': 'review' if dock.review_mode else 'annotation',
        'shared_filesystem': dock.shared_filesystem,
        'mask_labels': [int(x) for x in np.unique(dock.current_mask())],
        'mask_counts': {str(int(x)): int(np.sum(dock.current_mask() == x))
                        for x in np.unique(dock.current_mask())},
        'mask_sha256': hashlib.sha256(dock.current_mask().tobytes()).hexdigest(),
        'slice': dock.current_slice(),
        'draft': dock.prompt.toPlainText(), 'x': point.x(), 'y': point.y(),
        'window_width': slicer.util.mainWindow().width,
        'window_height': slicer.util.mainWindow().height,
        'maximized': bool(slicer.util.mainWindow().maximized),
        'submit': center(dock.save_button), 'dialog': buttons,
        'review_actions': [str(button.text) for button in (dock.good_button, dock.bad_button)
                           if button.visible and button.width >= button.sizeHint.width()],
        'interaction_visible': dock.hint_panel.visible,
        'interaction_target': dock.interaction_target,
        'interaction_mode': dock.interaction_mode,
        'hint_scope': dock.hint_scope_value,
        'model_selector': center(dock.models),
        'selected_model': dock.models.currentText,
        'target_selector': center(dock.hint_target.lineEdit()),
        'model_names': [dock.models.itemText(i) for i in range(dock.models.count)
                        if dock.models.itemData(i)],
        'model_groups': [dock.models.itemText(i) for i in range(dock.models.count)
                         if not dock.models.itemData(i) and dock.models.itemText(i)],
        'group_selectable': [bool(dock.models.model().item(i).isSelectable())
                             for i in range(dock.models.count) if not dock.models.itemData(i)],
        'slice_view_selector': center(dock.views),
        'slice_view': dock.slice_view,
        'slice_view_actions': {
            str(action.data()): [
                dock.view_menu.mapToGlobal(dock.view_menu.actionGeometry(action).center()).x(),
                dock.view_menu.mapToGlobal(dock.view_menu.actionGeometry(action).center()).y(),
            ] for action in dock.view_menu.actions()
        } if dock.view_menu.visible else {},
        'hint_separator_visible': dock.hint_separator.visible,
        'update_menu': [dock.update_hints.mapToGlobal(qt.QPoint(
            dock.update_hints.width - 7, dock.update_hints.height // 2)).x(),
            dock.update_hints.mapToGlobal(qt.QPoint(
            dock.update_hints.width - 7, dock.update_hints.height // 2)).y()],
        'visible_targets': [node.GetAttribute('MONAILabel.Target') for node in dock.region_nodes
                            if node.GetScene() and node.GetDisplayNode().GetVisibility()],
        'scope_actions': {
            str(action.data()): [
                dock.hint_scope_menu.mapToGlobal(dock.hint_scope_menu.actionGeometry(action).center()).x(),
                dock.hint_scope_menu.mapToGlobal(dock.hint_scope_menu.actionGeometry(action).center()).y(),
            ] for action in dock.hint_scope_menu.actions()
        } if dock.hint_scope_menu.visible else {},
        'placing': slicer.app.applicationLogic().GetInteractionNode().GetCurrentInteractionMode(),
        'pending_points': (dock.hint_placement[0].GetNumberOfDefinedControlPoints()
                           if getattr(dock, 'hint_placement', None) else -1),
        'spatial_objects': spatial_hints.inventory(dock)[0],
        'hint_buttons': {str(b.accessibleName): center(b) for b in
                         dock.hint_panel.findChildren(qt.QToolButton) if b.visible},
        'view_center': center(slicer.app.layoutManager().sliceWidget('Red').sliceView()),
        'history': dock.history.toPlainText(),
    }))
desktop_observer = qt.QTimer()
desktop_observer.setInterval(300)
desktop_observer.timeout.connect(observe_desktop)
desktop_observer.start()
"""

QUPATH_PROBE = """
        def observer = new javafx.animation.Timeline()
        observer.cycleCount = javafx.animation.Timeline.INDEFINITE
        observer.keyFrames.add(new javafx.animation.KeyFrame(
            javafx.util.Duration.millis(300), { event ->
            if (!panel?.asset || panel.busy || !panel.imageData) return
            def point = panel.prompt.localToScreen(panel.prompt.width / 2, panel.prompt.height / 2)
            if (point == null) return
            def view = panel.qupath.viewer.view
            def bounds = view.localToScreen(view.boundsInLocal)
            def center = { widget ->
                def p = widget.localToScreen(widget.width / 2, widget.height / 2)
                [p.x, p.y]
            }
            new File('/session/observed.json').text = Backend.json.toJson([
                asset_id: panel.asset.id, revision: panel.asset.revision,
                mode: panel.reviewMode ? 'review' : 'annotation',
                objects: panel.imageData.hierarchy.annotationObjects.size(),
                draft: panel.prompt.text, x: point.x, y: point.y,
                models: panel.modelChoice.items.findAll { it.id }.collect { it.name },
                selected_model: panel.modelChoice.value?.name,
                model_selector: center(panel.modelChoice),
                model_groups: panel.modelChoice.items.findAll { it.heading }.collect { it.name },
                window_width: panel.prompt.scene.window.width,
                window_height: panel.prompt.scene.window.height,
                image_center: [bounds.minX + bounds.width / 2, bounds.minY + bounds.height / 2],
                selected: panel.imageData.hierarchy.selectionModel.selectedObjects.size(),
                target: panel.targetChoice.editor.text,
                input_mode: panel.hints.mode,
                inputs: panel.hints.objects,
                input_buttons: panel.inputTools.children.collectEntries { b ->
                    [(b.userData): center(b)]
                },
                update: center(panel.updateButton),
                update_options: { def p = panel.updateButton.localToScreen(
                    panel.updateButton.width - 8, panel.updateButton.height / 2)
                    [p.x, p.y]
                }(),
                menu_actions: javafx.stage.Window.windows.findAll { it.showing }.collectMany { w ->
                    w.scene.root.lookupAll('.menu-item').toList()
                }.findAll { it.visible && it.localToScreen(0, 0) != null }.collectEntries { item ->
                    def text = item.lookup('.label')?.text
                    text ? [(text): center(item)] : [:]
                },
                target_selector: center(panel.targetChoice.editor),
                status: panel.status.text,
                history: panel.history.text,
                draft_proposal: panel.imageData.getProperty('MONAILabel.ProposalID'),
                dialogs: javafx.stage.Window.windows.findAll {
                    it.showing && it.scene?.root instanceof javafx.scene.control.DialogPane
                }.collect { it.scene.root }.findAll { pane ->
                    pane.buttonTypes.every { pane.lookupButton(it)?.localToScreen(0, 0) != null }
                }.collect { pane ->
                    [header: pane.headerText, content: pane.contentText,
                     buttons: pane.buttonTypes.collectEntries { type ->
                        [(type.text): center(pane.lookupButton(type))]
                    }]
                },
                busy: panel.busy,
            ])
        } as javafx.event.EventHandler))
        observer.play()
"""


@pytest.fixture
def desktop_stack(tmp_path, monkeypatch, request):
    artifacts = ROOT / "test-results" / ("browser-desktop-" + secrets.token_hex(6))
    artifacts.mkdir(parents=True, mode=0o700)
    print(f"Browser desktop artifacts: {artifacts}", flush=True)
    bridges = tmp_path / "bridges"
    shutil.copytree(
        browser_desktop.RESOURCES, bridges, ignore=shutil.ignore_patterns("__pycache__")
    )
    with (bridges / "slicer_bridge.py").open("a") as stream:
        stream.write(SLICER_PROBE)
    extension = bridges / "qupath" / "MonaiLabelExtension.groovy"
    text = extension.read_text().replace(
        "void show(QuPathGUI qupath) {", "void show(QuPathGUI qupath) {" + QUPATH_PROBE
    )
    extension.write_text(text)
    monkeypatch.setattr(browser_desktop, "RESOURCES", bridges)
    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(ROOT / "workspace/.cache/tools"))
    # These checks run desktops as a default installation does: without a network.
    monkeypatch.delenv("MONAILABEL_DESKTOP_NETWORK", raising=False)
    monkeypatch.delenv("MONAILABEL_DESKTOP_BACKEND_URL", raising=False)
    monkeypatch.setenv(
        "MONAILABEL_ALLOWED_HOSTS",
        "localhost,127.0.0.1,desktop.test," + os.environ.get("MONAILABEL_E2E_HOST", ""),
    )
    stack = VideoStack(tmp_path, artifacts)
    stack.https = getattr(request, "param", False)
    stack.start_workspace()
    if stack.https:
        monkeypatch.setenv("SSL_CERT_FILE", str(stack.root / "workspace/.tls/ca.crt"))
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http:
            response = http.post(
                "/api/auth/setup", json={"username": stack.username, "password": stack.password}
            )
            response.raise_for_status()
            if os.environ.get("MONAILABEL_E2E_LAN_ONLY") == "1":
                stack.stop_workspace()
                stack.start_workspace(lan_only=True)
                http.base_url = stack.url
                http.post(
                    "/api/auth/login",
                    json={"username": stack.username, "password": stack.password},
                ).raise_for_status()
            # A non-loopback workspace hostname exercises automatic browser launch.
            stack.url = stack.url.replace(
                "127.0.0.1", os.environ.get("MONAILABEL_E2E_HOST", "desktop.test")
            )
            yield stack, Client(http=http)
    finally:
        service = stack.app.state.services
        for session in service.store.list(DesktopSession):
            runtime = service.desktops.runtime
            try:
                completed = subprocess.run(
                    ["docker", "logs", runtime.name(session.id)], capture_output=True, text=True
                )
                log = completed.stdout + completed.stderr
                (artifacts / f"{session.viewer}.log").write_text(log)
            except Exception:
                pass
            # Serialize teardown with a close-tab timer already removing this container.
            service.desktops.end(session.id, service.store.get(User, session.user_id))
        stack.stop_workspace()


def observed(path, predicate, page, timeout=120):
    deadline = time.monotonic() + timeout
    value = None
    while time.monotonic() < deadline:
        try:
            value = json.loads(path.read_text())
            if predicate(value):
                return value
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        page.wait_for_timeout(300)
    raise AssertionError(f"Native viewer did not reach the expected state: {path}\n{value}")


def settled_dialog(state, header, timeout=30, closing=False):
    """A QuPath dialog once its window has stopped moving: it is placed after it shows.

    `state(predicate, timeout)` waits for what the viewer reports. A dialog that is `closing`
    may be gone instead: None is returned then.
    """
    previous, since = None, time.monotonic()

    def still(value):
        nonlocal previous, since
        found = [d for d in value["dialogs"] if d["header"] == header]
        if found != previous:
            previous, since = found, time.monotonic()
        if closing and not found:
            return True
        return len(found) == 1 and time.monotonic() - since >= 1

    value = state(still, timeout)
    return next((d for d in value["dialogs"] if d["header"] == header), None)


def answer_dialog(state, click, header, choice, notes=None):
    """Answer a QuPath dialog by its button, as a person does."""
    dialog = answered = settled_dialog(state, header)
    for attempt in range(3):
        click(dialog["buttons"][choice])
        try:
            state(lambda v: not any(d["header"] == header for d in v["dialogs"]), 10)
            return answered
        except AssertionError:
            if attempt == 2:
                raise
            # Kept with the screenshots: a click that went to where the dialog was before.
            if notes:
                with notes.open("a") as lines:
                    lines.write(f"{header}: click {attempt + 1} on {choice} did not close it.\n")
        # A busy viewer closes a dialog later than that. It is clicked again only if it stays.
        dialog = settled_dialog(state, header, closing=True)
        if dialog is None:
            return answered


def fitted_desktop(page):
    from playwright.sync_api import expect

    canvas = page.frame_locator("#display").locator("#noVNC_container canvas")
    page.wait_for_function(
        """() => {
            const frame = document.querySelector('#display');
            const bounds = frame.getBoundingClientRect();
            const remote = frame.contentWindow;
            const canvas = frame.contentDocument.querySelector('#noVNC_container canvas');
            return Math.abs(bounds.width - innerWidth) < 1
                && Math.abs(bounds.height - innerHeight) < 1
                && canvas?.width === remote.innerWidth && canvas?.height === remote.innerHeight;
        }""",
        timeout=15000,
    )
    size = canvas.evaluate("({width: innerWidth, height: innerHeight})")
    # Canvas pixel dimensions come from the server's framebuffer, not CSS stretching.
    expect(canvas).to_have_attribute("width", str(size["width"]), timeout=15000)
    expect(canvas).to_have_attribute("height", str(size["height"]), timeout=15000)
    expect(canvas).to_be_visible()
    bounds = canvas.bounding_box()
    viewport = page.evaluate("({width: innerWidth, height: innerHeight})")
    assert bounds["x"] == 0 and bounds["y"] == 0
    assert abs(bounds["width"] - viewport["width"]) < 1
    assert abs(bounds["height"] - viewport["height"]) < 1
    return canvas


def settled_input(path, page):
    previous, since = None, time.monotonic()

    def settled(value):
        nonlocal previous, since
        position = (value["x"], value["y"], value["window_width"], value["window_height"])
        if position != previous:
            previous, since = position, time.monotonic()
        # JavaFX can lay out its split panes after the window resize notification.
        return time.monotonic() - since >= 1

    return observed(path, settled, page, timeout=15)


@pytest.mark.parametrize("viewer", ["Slicer", "QuPath"])
def test_generated_mask_opens_for_inspection(desktop_stack, install_test_model, viewer):
    from playwright.sync_api import sync_playwright

    stack, client = desktop_stack
    pid = small_project(client)["project_id"]
    model = install_test_model(
        stack.app.state.services, pid, channels=3 if viewer == "QuPath" else 1
    )
    prefix = f"/api/projects/{pid}"
    if viewer == "QuPath":
        source = io.BytesIO()
        image = Image.new("RGB", (256, 256), (20, 20, 20))
        image.paste((230, 230, 230), (64, 64, 192, 192))
        image.save(source, format="PNG")
        client.http.post(
            prefix + "/assets/upload",
            params={"group_id": "generated", "name": "Generated.png"},
            content=source.getvalue(),
            headers={"Content-Type": "application/octet-stream"},
        ).raise_for_status()
    kind = "image2d" if viewer == "QuPath" else "volume3d"
    request = {"task": "prepare", "options": {"model_ids": [model], "limit": 1, "kind": kind}}
    plan = client.post(prefix + "/agents/preview", request)
    job = client.post(
        prefix + "/agents/run", {"request": request, "fingerprint": plan["fingerprint"]}
    )
    check = client.wait(job["id"])["checks"][0]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
        )
        try:
            page = browser.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/work?project={pid}")
            with page.expect_popup(timeout=10000) as popup:
                page.locator(".mask-row").get_by_role("button", name=viewer, exact=True).click()
            desktop = popup.value
            desktop.wait_for_url("**/desktop/*", timeout=240000)
            runtime = stack.app.state.services.desktops.runtime
            report = runtime.root / desktop.url.rsplit("/", 1)[-1] / "observed.json"
            (draft,) = client.get(prefix + "/drafts")
            assert draft["prepared"] and draft["proposal_id"] == check["proposal_id"]
            asset_path = "/api/assets/" + check["asset_id"]
            if viewer == "Slicer":
                mask = client.http.get(asset_path + "/drafts/" + draft["id"] + "?mode=annotation")
                mask.raise_for_status()
                assert any(mask.content)
                expected = hashlib.sha256(mask.content).hexdigest()
                state = observed(report, lambda v: v["mask_sha256"] == expected, desktop)
            else:
                state = observed(
                    report,
                    lambda v: v["objects"] > 0 and "Loaded editable objects" in v["history"],
                    desktop,
                )
            assert state["asset_id"] == check["asset_id"] and state["mode"] == "annotation"
            assert state["revision"] == 0 and not client.get(asset_path)["annotation_id"]
        finally:
            browser.close()


@pytest.mark.parametrize(
    "viewer,mode,mobile", [("slicer", "review", False), ("qupath", "annotation", True)]
)
def test_browser_native_viewer(desktop_stack, viewer, mode, mobile, install_test_model):
    from playwright.sync_api import expect, sync_playwright

    stack, client = desktop_stack
    setup = small_project(client)
    project_id = setup["project_id"]
    install_test_model(stack.app.state.services, project_id)
    with stack.app.state.services.store.transaction() as session:
        session.insert(
            ModelRecord(
                project_id=project_id,
                name="VISTA3D",
                provider="vista3d",
                label_ids=[0],
                read_only=True,
            )
        )
    asset = client.get(f"/api/projects/{project_id}/assets")[0]
    if viewer == "qupath":
        source = io.BytesIO()
        Image.new("RGB", (256, 256), (220, 170, 190)).save(source, format="PNG")
        response = client.http.post(
            f"/api/projects/{project_id}/assets/upload",
            params={"group_id": "desktop-slide", "name": "Browser slide.png"},
            content=source.getvalue(),
            headers={"Content-Type": "application/octet-stream"},
        )
        response.raise_for_status()
        asset = response.json()
        mask = [
            [1 if (x - 128) ** 2 + (y - 128) ** 2 < 900 else 0 for x in range(256)]
            for y in range(256)
        ]
    else:
        mask = reference_mask(asset["id"])
    client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": 0, "mask": mask, "covered_labels": [0, 1, 2]},
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
        )
        options = (
            playwright.devices["iPad Pro 11"]
            if mobile
            else {"viewport": {"width": 1600, "height": 1100}}
        )
        context = browser.new_context(**options)
        page = context.new_page()
        errors = []
        context.on("page", lambda p: p.on("pageerror", lambda e: errors.append(str(e))))
        try:
            login_workspace(page, stack)
            page.goto(
                f"{stack.url}/{'reviews' if mode == 'review' else 'datasets'}?project={project_id}"
            )
            if viewer == "qupath":
                page.get_by_placeholder("Search samples, patients, slides or procedures").fill(
                    "Browser slide"
                )
            row = page.locator("#content tr").filter(has_text=asset["name"])
            with page.expect_popup(timeout=10000) as popup:
                row.get_by_role(
                    "button", name="Slicer" if viewer == "slicer" else "QuPath", exact=True
                ).click()
            desktop = popup.value
            desktop.wait_for_url("**/desktop/*", timeout=240000)
            assert desktop.evaluate("isSecureContext") is False
            expect(desktop.locator("header")).not_to_be_visible()
            expect(desktop.locator("#display")).to_be_visible()
            bounds = desktop.locator("#display").bounding_box()
            assert bounds["y"] == 0
            assert abs(bounds["height"] - desktop.evaluate("innerHeight")) < 1
            identifier = desktop.url.rsplit("/", 1)[-1]
            runtime = stack.app.state.services.desktops.runtime
            report = runtime.root / identifier / "observed.json"
            frame = desktop.frame_locator("#display")
            expect(frame.locator("html")).to_have_class(
                re.compile("noVNC_connected"), timeout=30000
            )
            canvas = fitted_desktop(desktop)
            width, height = int(canvas.get_attribute("width")), int(canvas.get_attribute("height"))
            value = observed(
                report,
                lambda v: (
                    v["revision"] == 1
                    and (v.get("objects", 1) > 0)
                    and width - 10 <= v["window_width"] <= width
                    and height - 40 <= v["window_height"] <= height
                ),
                desktop,
            )
            assert value["asset_id"] == asset["id"]
            assert value["mode"] == mode
            if viewer == "slicer":
                assert value["maximized"]
                assert value["shared_filesystem"] is False
                assert value["mask_labels"] == [0, 1, 2]
                assert value["review_actions"] == ["Accept current mask", "Request changes"]
            else:
                assert "VISTA3D" not in value["models"]
                assert value["models"] and "Automatic" not in value["models"]
            value = settled_input(report, desktop)
            bounds = canvas.bounding_box()
            x = bounds["x"] + value["x"] * bounds["width"] / width
            y = bounds["y"] + value["y"] * bounds["height"] / height
            (stack.artifacts / "input-position.json").write_text(
                json.dumps({"native": value, "canvas": bounds, "tap": [x, y]})
            )
            if mobile:
                desktop.touchscreen.tap(x, y)
                frame.locator("#noVNC_control_bar_handle").click()
                expect(frame.locator("#noVNC_keyboard_button")).to_be_visible()
                frame.locator("#noVNC_keyboard_button").click()
                expect(frame.locator("#noVNC_keyboardinput")).to_be_focused()
            else:
                desktop.mouse.click(x, y)
            desktop.keyboard.type("My browser draft")
            observed(report, lambda v: v["draft"] == "My browser draft", desktop, timeout=15)
            if "noVNC_open" not in frame.locator("#noVNC_control_bar").get_attribute("class"):
                frame.locator("#noVNC_control_bar_handle").click()
            frame.locator("#noVNC_clipboard_button").click()
            clipboard = frame.locator("#noVNC_clipboard_text")
            clipboard.fill(" — clipboard α")
            frame.get_by_role("button", name="Paste into viewer", exact=True).click()
            draft = "My browser draft — clipboard α"
            observed(report, lambda v: v["draft"] == draft, desktop, timeout=15)
            desktop.keyboard.press("Control+a")
            desktop.keyboard.press("Control+c")
            expect(clipboard).to_have_value(draft)
            if "noVNC_open" not in frame.locator("#noVNC_control_bar").get_attribute("class"):
                frame.locator("#noVNC_control_bar_handle").click()
            frame.locator("#noVNC_clipboard_button").click()
            frame.get_by_role("button", name="Copy to computer", exact=True).click()
            expect(
                frame.get_by_role("status").filter(has_text="Copied to your computer.")
            ).to_be_visible()
            outside = context.new_page()
            outside.set_content('<textarea aria-label="Computer clipboard"></textarea>')
            outside_text = outside.get_by_role("textbox")
            outside_text.focus()
            outside.keyboard.press("Control+v")
            expect(outside_text).to_have_value(draft)
            outside_text.fill(" + keyboard paste")
            outside.keyboard.press("Control+a")
            outside.keyboard.press("Control+c")
            desktop.bring_to_front()
            frame.locator("#noVNC_clipboard_button").click()
            canvas.focus()
            desktop.keyboard.press("Control+End")
            desktop.keyboard.press("Control+v")
            draft += " + keyboard paste"
            observed(report, lambda v: v["draft"] == draft, desktop, timeout=15)
            outside.close()
            for size in (
                [{"width": 1194, "height": 834}, {"width": 834, "height": 1194}]
                if mobile
                else [{"width": 1920, "height": 1080}, {"width": 1280, "height": 900}]
            ):
                desktop.set_viewport_size(size)
                resized = fitted_desktop(desktop)
                remote = resized.evaluate("({width: innerWidth, height: innerHeight})")
                observed(
                    report,
                    lambda v, remote=remote: (
                        v["draft"] == draft
                        and remote["width"] - 10 <= v["window_width"] <= remote["width"]
                        and remote["height"] - 40 <= v["window_height"] <= remote["height"]
                    ),
                    desktop,
                    timeout=15,
                )
            desktop.screenshot(
                path=str(stack.artifacts / f"{viewer}-browser.png"), animations="disabled"
            )
            desktop.reload()
            expect(desktop.frame_locator("#display").locator("html")).to_have_class(
                re.compile("noVNC_connected"), timeout=30000
            )
            fitted_desktop(desktop)
            observed(report, lambda v: v["draft"] == draft, desktop, timeout=15)
            original_tab = desktop
            result = client.wait(
                client.post(
                    f"/api/assets/{asset['id']}/viewer?name={viewer}&mode={mode}&target=browser"
                )["id"]
            )
            assert result["url"] == f"/desktop/{identifier}"
            if viewer == "qupath":
                stack.app.state.services.assistants.provider.queue.append(
                    ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="open-desktop", name="open_viewer", arguments={"viewer": viewer}
                            )
                        ],
                    )
                )
                # Chat should still open automatically when the browser blocks popups.
                page.evaluate("window.open = () => null")
                if not page.locator("#chat-input").is_visible():
                    page.get_by_role("button", name="Assistant", exact=True).click()
                page.locator("#chat-input").fill("Open this sample in QuPath")
                page.locator('#chat-form [type="submit"]').click()
                page.wait_for_url(stack.url + result["url"], timeout=30000)
                desktop = page
            else:
                desktop = context.new_page()
                desktop.route("**/client/app/ui.js", lambda route: route.abort(), times=1)
                desktop.goto(stack.url + result["url"])
                desktop.frame_locator("#display").get_by_role(
                    "button", name="Reload display"
                ).click()
            expect(desktop.frame_locator("#display").locator("html")).to_have_class(
                re.compile("noVNC_connected"), timeout=30000
            )
            observed(report, lambda v: v["draft"] == draft, desktop, timeout=15)
            original_tab.close()
            expect(desktop.locator("header")).not_to_be_visible()
            desktop.close()
            # Allow the grace period and Docker's bounded removal under I/O load.
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                session = stack.app.state.services.store.get(DesktopSession, identifier)
                if session.ended:
                    break
                time.sleep(0.1)
            assert session.ended, "Closing the last viewer tab did not end its session"
            assert not runtime.running(identifier)
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 1
            assert not errors
        finally:
            for i, window in enumerate(context.pages):
                window.screenshot(path=str(stack.artifacts / f"page-{i}.png"))
                (stack.artifacts / f"page-{i}.html").write_text(window.content())
            (stack.artifacts / "browser-errors.json").write_text(json.dumps(errors))
            context.close()
            browser.close()


def test_slicer_radiology_quickstart_annotate_correct_and_submit(desktop_stack, monkeypatch):
    from playwright.sync_api import sync_playwright

    stack, client = desktop_stack
    service = stack.app.state.services
    project = client.post(
        "/api/projects",
        {
            "name": "Slicer radiology Quickstart",
            "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}],
        },
    )
    values = np.zeros((24, 28, 12), dtype=np.int16)
    values[4:13, 7:21, 2:8] = 100
    response = client.http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "Slicer Quickstart.nii.gz", "group_id": "synthetic-slicer-ct"},
        content=gzip.compress(nib.Nifti1Image(values, np.diag([-1.5, 2, 2.5, 1])).to_bytes()),
    )
    response.raise_for_status()
    asset = response.json()
    calls = []

    class AnnotationFixture:
        def predict(self, image, labels, prompt, model):
            calls.append((model.name, image.shape))
            return Prediction((image[..., 0] > 0.5).astype(np.uint8))

    monkeypatch.setattr(service.models.recipes, "segmenter", lambda *_: AnnotationFixture())
    service.models.providers["openai-chat-polygons"] = AnnotationFixture()
    with service.store.transaction() as session:
        for name, provider in [("VISTA3D", "vista3d"), ("GPT Astra", "openai-chat-polygons")]:
            session.insert(
                ModelRecord(
                    project_id=project["id"],
                    name=name,
                    provider=provider,
                    config={"url": "http://unused.test", "model": "fixture"}
                    if provider == "openai-chat-polygons"
                    else {},
                    label_ids=[0, 1],
                    read_only=True,
                )
            )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
        )
        context = browser.new_context(viewport={"width": 1600, "height": 1100})
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            with page.expect_popup() as opened:
                page.get_by_role("button", name="Slicer", exact=True).click()
            desktop = opened.value
            desktop.wait_for_url("**/desktop/*", timeout=240000)
            canvas = fitted_desktop(desktop)
            identifier = desktop.url.rsplit("/", 1)[-1]
            report = service.desktops.runtime.root / identifier / "observed.json"
            observed(report, lambda value: value["asset_id"] == asset["id"], desktop)

            def prompt(message, tool=None, arguments=None):
                if tool:
                    service.assistants.provider.queue.append(
                        ChatMessage(
                            role="assistant",
                            tool_calls=[
                                ToolCall(id=secrets.token_hex(8), name=tool, arguments=arguments)
                            ],
                        )
                    )
                value = settled_input(report, desktop)
                bounds = canvas.bounding_box()
                desktop.mouse.click(
                    bounds["x"] + value["x"] * bounds["width"] / int(canvas.get_attribute("width")),
                    bounds["y"]
                    + value["y"] * bounds["height"] / int(canvas.get_attribute("height")),
                )
                desktop.keyboard.type(message)
                desktop.keyboard.press("Control+Enter")

            def mask_is(expected):
                digest = hashlib.sha256(expected.tobytes()).hexdigest()
                return observed(
                    report, lambda value: value["mask_sha256"] == digest, desktop, timeout=60
                )

            prompt(
                "Segment the spleen in the whole volume using VISTA3D.",
                "annotate",
                {"targets": ["spleen"], "scope": "full", "model_name": "VISTA3D"},
            )
            full = (values > 0).astype(np.uint8)
            current = mask_is(full)["slice"]
            assert current is not None
            cleared = full.copy()
            selected = [slice(None)] * 3
            selected[current["axis"]] = current["index"]
            cleared[tuple(selected)] = 0
            prompt(
                "Clear the spleen annotation on the current slice.",
                "clear_segments",
                {"targets": ["spleen"], "scope": "current_slice"},
            )
            mask_is(cleared)
            model_calls = len(service.assistants.provider.calls)
            prompt("Undo that.")
            mask_is(full)
            prompt("Redo that.")
            mask_is(cleared)
            assert len(service.assistants.provider.calls) == model_calls
            assert not service.assistants.provider.queue
            prompt(
                "Annotate the spleen on the current slice using GPT Astra.",
                "annotate",
                {"targets": ["spleen"], "scope": "current_slice", "model_name": "GPT Astra"},
            )
            mask_is(full)
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0
            prompt("Submit this annotation for review.", "viewer_edit", {"operation": "submit"})
            observed(report, lambda value: value["revision"] == 1, desktop, timeout=30)
            saved = client.get(f"/api/assets/{asset['id']}")
            content = client.http.get(f"/api/annotations/{saved['annotation_id']}/mask.bin").content
            assert content == full.tobytes()
            assert calls[0] == ("VISTA3D", (*values.shape, 1))
            assert calls[1][0] == "GPT Astra" and len(calls[1][1]) == 3
            desktop.screenshot(path=str(stack.artifacts / "slicer-quickstart-submitted.png"))
        finally:
            for index, window in enumerate(context.pages):
                if not window.is_closed():
                    window.screenshot(path=str(stack.artifacts / f"quickstart-page-{index}.png"))
            context.close()
            browser.close()


def test_slicer_submit_exit_closes_tab_and_returns_blocked_tab(desktop_stack):
    from playwright.sync_api import expect, sync_playwright

    stack, client = desktop_stack
    setup = small_project(client)
    project_id = setup["project_id"]
    asset = client.get(f"/api/projects/{project_id}/assets")[0]
    mask = reference_mask(asset["id"])
    client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": 0, "mask": mask, "covered_labels": [0, 1, 2]},
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
        )
        context = browser.new_context(viewport={"width": 1600, "height": 1000})
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project_id}")
            row = page.locator("#content tr").filter(has_text=asset["name"])
            with page.expect_popup() as opened:
                row.get_by_role("button", name="Slicer", exact=True).click()
            desktop = opened.value
            desktop.wait_for_url("**/desktop/*", timeout=240000)
            canvas = fitted_desktop(desktop)
            identifier = desktop.url.rsplit("/", 1)[-1]
            service = stack.app.state.services
            report = service.desktops.runtime.root / identifier / "observed.json"
            observed(report, lambda value: value["revision"] == 1, desktop)
            value = settled_input(report, desktop)

            # A second, manually opened tab must return to the project if close is blocked.
            copied = context.new_page()
            copied.add_init_script("window.close = () => {}")
            copied.goto(desktop.url)
            fitted_desktop(copied)
            desktop.bring_to_front()

            def click_native(point):
                bounds = canvas.bounding_box()
                width = int(canvas.get_attribute("width"))
                height = int(canvas.get_attribute("height"))
                desktop.mouse.click(
                    bounds["x"] + point[0] * bounds["width"] / width,
                    bounds["y"] + point[1] * bounds["height"] / height,
                )

            click_native(value["submit"])
            dialog = observed(report, lambda value: "Exit Slicer" in value["dialog"], desktop)
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 2
            desktop.screenshot(path=str(stack.artifacts / "slicer-submitted.png"))
            with desktop.expect_event("close", timeout=30000):
                click_native(dialog["dialog"]["Exit Slicer"])
            copied.wait_for_url(f"{stack.url}/datasets?project={project_id}", timeout=30000)
            expect(copied.locator("#workspace")).to_be_visible()
            assert not page.is_closed()
            assert service.store.get(DesktopSession, identifier).ended
            assert not service.desktops.runtime.running(identifier)
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 2
        finally:
            for index, window in enumerate(context.pages):
                window.screenshot(path=str(stack.artifacts / f"exit-page-{index}.png"))
            context.close()
            browser.close()


def test_pathology_quickstart_region_annotation_and_submission(desktop_stack):
    import fcntl

    from playwright.sync_api import sync_playwright

    stack, client = desktop_stack
    service = stack.app.state.services
    service.dataset_templates.downloads = Downloads(ROOT / "workspace/.cache/datasets")

    def chat(message, tool, arguments, project_id=None):
        service.assistants.provider.queue.append(
            ChatMessage(
                role="assistant",
                tool_calls=[ToolCall(id=secrets.token_hex(8), name=tool, arguments=arguments)],
            )
        )
        reply = client.post("/api/assistant", {"message": message, "project_id": project_id})
        return client.wait(reply["job_id"], timeout=120) if reply["job_id"] else reply["data"]

    project = chat('Create a project called "Pathology".', "create_project", {"name": "Pathology"})[
        "project"
    ]
    imported = chat(
        "Import the OpenSlide pathology sample.",
        "import_dataset_template",
        {"template_id": "openslide-cmu-small"},
        project["id"],
    )
    asset = client.get(f"/api/assets/{imported['asset_ids'][0]}")
    client.post(
        f"/api/projects/{project['id']}/models",
        {
            "name": "GPT Astra",
            "provider": "openai-chat-polygons",
            "config": {"url": "http://unused.test", "model": "fixture"},
        },
    )
    predictions = []

    class NucleiFixture:
        def predict(self, image, labels, prompt, model):
            predictions.append(image.shape)
            mask = np.zeros(image.shape[:-1], np.uint8)
            h, w = mask.shape
            mask[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = next(
                label.id for label in labels if label.id
            )
            return Prediction(mask)

    service.models.providers["openai-chat-polygons"] = NucleiFixture()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
        )
        context = browser.new_context(viewport={"width": 1600, "height": 1100})
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            with page.expect_popup() as opened:
                page.get_by_role("button", name="QuPath", exact=True).click()
            desktop = opened.value
            desktop.wait_for_url("**/desktop/*", timeout=240000)
            canvas = fitted_desktop(desktop)
            identifier = desktop.url.rsplit("/", 1)[-1]
            report = service.desktops.runtime.root / identifier / "observed.json"
            observed(report, lambda value: value["asset_id"] == asset["id"], desktop)
            value = settled_input(report, desktop)

            def point(x, y):
                bounds = canvas.bounding_box()
                return (
                    bounds["x"] + x * bounds["width"] / int(canvas.get_attribute("width")),
                    bounds["y"] + y * bounds["height"] / int(canvas.get_attribute("height")),
                )

            x, y = value["image_center"]
            desktop.mouse.click(*point(x, y))
            desktop.keyboard.press("r")  # QuPath's native rectangle tool.
            desktop.mouse.move(*point(x - 50, y - 40))
            desktop.mouse.down()
            desktop.mouse.move(*point(x + 50, y + 40), steps=10)
            desktop.mouse.up()
            observed(report, lambda value: value["selected"] == 1, desktop, timeout=15)

            def prompt(message, tool, arguments):
                service.assistants.provider.queue.append(
                    ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(id=secrets.token_hex(8), name=tool, arguments=arguments)
                        ],
                    )
                )
                value = settled_input(report, desktop)
                desktop.mouse.click(*point(value["x"], value["y"]))
                desktop.keyboard.type(message)
                desktop.keyboard.press("Control+Enter")

            prompt(
                "Segment nuclei in the selected region using GPT Astra.",
                "annotate",
                {"targets": ["nuclei"], "scope": "selected_region", "model_name": "GPT Astra"},
            )
            observed(
                report,
                lambda value: value["status"].startswith("Applied the labels"),
                desktop,
                timeout=60,
            )
            assert len(predictions) == 1
            assert predictions[0][0] < asset["spatial_shape"][0]
            assert predictions[0][1] < asset["spatial_shape"][1]
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0
            # The draft's state is with the image before any save, for QuPath's own prompt on
            # closing. QuPath's Save and Save As save the draft as the panel's button does.
            observed(report, lambda value: value["draft_proposal"], desktop, timeout=15)
            for count, keys in enumerate(["Control+s", "Control+Shift+s"], 1):
                desktop.keyboard.press(keys)
                observed(
                    report,
                    lambda value, count=count: (
                        value["history"].count("Saved QuPath draft.") == count
                        and value["status"].startswith("Saved QuPath draft.")
                    ),
                    desktop,
                    timeout=15,
                )
            draft = next((report.parent / "projects").rglob("data.qpdata"))

            def dialog(header):
                value = observed(
                    report,
                    lambda value: any(shown["header"] == header for shown in value["dialogs"]),
                    desktop,
                    timeout=15,
                )
                return value, next(d for d in value["dialogs"] if d["header"] == header)

            def choose(header, button):
                answer_dialog(
                    lambda predicate, timeout: observed(report, predicate, desktop, timeout),
                    lambda at: desktop.mouse.click(*point(*at)),
                    header,
                    button,
                )

            # A copy saved by another window is replaced only when the person agrees, and a
            # save that was refused is never shown as saved.
            os.utime(draft)
            kept = draft.stat().st_mtime_ns, draft.read_bytes()
            desktop.keyboard.press("Control+s")
            choose("Replace the saved QuPath draft?", "Cancel")
            declined = "QuPath draft not saved. The copy saved outside this assistant was kept."
            observed(
                report,
                lambda value: not value["dialogs"] and value["status"] == declined,
                desktop,
                timeout=15,
            )
            assert (draft.stat().st_mtime_ns, draft.read_bytes()) == kept
            locked = (
                "QuPath draft not saved. Another QuPath window is saving this project. Try again."
            )
            with (draft.parent / ".monailabel-save.lock").open("ab") as held:
                fcntl.lockf(held, fcntl.LOCK_EX)
                desktop.keyboard.press("Control+s")
                choose("Replace the saved QuPath draft?", "OK")
                # They were looking at the image, so QuPath's own Save also says it in a dialog.
                value, shown = dialog("QuPath draft not saved")
                assert shown["content"] == locked and value["status"] == locked
                choose("QuPath draft not saved", "OK")
                observed(report, lambda value: not value["dialogs"], desktop, timeout=15)
            assert (draft.stat().st_mtime_ns, draft.read_bytes()) == kept
            desktop.keyboard.press("Control+s")
            choose("Replace the saved QuPath draft?", "OK")
            observed(
                report,
                lambda value: (
                    not value["dialogs"] and value["history"].count("Saved QuPath draft.") == 3
                ),
                desktop,
                timeout=15,
            )
            assert draft.stat().st_mtime_ns != kept[0]
            prompt("Submit this annotation for review.", "viewer_edit", {"operation": "submit"})
            observed(report, lambda value: value["revision"] == 1, desktop, timeout=30)
            saved = client.get(f"/api/assets/{asset['id']}")
            assert any(
                client.http.get(f"/api/annotations/{saved['annotation_id']}/mask.bin").content
            )
            prefix = f"/api/projects/{project['id']}"
            units = client.get(prefix + "/review-units")
            assert len(units) == 1 and units[0]["scope"]["kind"] == "region"
            region = units[0]["scope"]["region"]
            assert (region["height"], region["width"]) == predictions[0][:2]
            client.post(
                f"/api/review-units/{units[0]['id']}/decision",
                {
                    "base_revision": 1,
                    "verdict": "accepted",
                },
            )
            labels = client.get(prefix)["labels"]
            target = next(label["id"] for label in labels if label["name"].casefold() == "nuclei")
            learner = client.post(
                prefix + "/learners",
                {
                    "name": "Nuclei U-Net",
                    "recipe": "monai-unet",
                    "label_ids": [0, target],
                    "config": {
                        "epochs": 1,
                        "steps_per_epoch": 2,
                        "patch_size": 16,
                        "channels": [4, 8, 16, 32],
                    },
                },
            )
            trained = client.wait(
                client.post(prefix + f"/learners/{learner['id']}/train", {})["id"]
            )
            prompt(
                "Segment nuclei in the selected region using Nuclei U-Net.",
                "annotate",
                {"targets": ["nuclei"], "scope": "selected_region", "model_name": "Nuclei U-Net"},
            )
            proposals = service.store.list(Proposal, project["id"])
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not any(
                p.model_ids == [trained["model_id"]] for p in proposals
            ):
                desktop.wait_for_timeout(100)
                proposals = service.store.list(Proposal, project["id"])
            assert any(p.model_ids == [trained["model_id"]] for p in proposals)
            observed(
                report,
                lambda value: (
                    not value["busy"] and value["status"].startswith("Applied the labels")
                ),
                desktop,
                timeout=60,
            )
        finally:
            for index, window in enumerate(context.pages):
                window.screenshot(path=str(stack.artifacts / f"pathology-page-{index}.png"))
            context.close()
            browser.close()


@pytest.mark.parametrize("desktop_stack", [True], indirect=True)
@pytest.mark.parametrize("viewer,mobile", [("slicer", False), ("qupath", True)])
def test_browser_native_voice_preserves_draft(desktop_stack, viewer, mobile):
    from playwright.sync_api import expect, sync_playwright

    stack, client = desktop_stack
    project = small_project(client)["project_id"]
    asset = client.get(f"/api/projects/{project}/assets")[0]
    if viewer == "qupath":
        image = io.BytesIO()
        Image.new("RGB", (256, 256), (220, 170, 190)).save(image, format="PNG")
        reply = client.http.post(
            f"/api/projects/{project}/assets/upload",
            params={"name": "Voice slide.png", "group_id": "voice-slide"},
            content=image.getvalue(),
        )
        reply.raise_for_status()
        asset = reply.json()
    result = client.wait(
        client.post(f"/api/assets/{asset['id']}/viewer?name={viewer}&target=browser")["id"],
        timeout=240,
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=os.environ.get("MONAILABEL_E2E_BROWSER_CHANNEL"),
            args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"],
        )
        options = (
            playwright.devices["iPad Pro 11"]
            if mobile
            else {"viewport": {"width": 1600, "height": 1000}}
        )
        context = browser.new_context(**options, ignore_https_errors=True)
        context.add_init_script(path=str(ROOT / "tests/e2e/speech_fixture.js"))
        errors = []
        context.on("page", lambda p: p.on("pageerror", lambda e: errors.append(str(e))))
        try:
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(stack.url + result["url"])
            canvas = fitted_desktop(page)
            identifier = result["url"].rsplit("/", 1)[-1]
            report = stack.app.state.services.desktops.runtime.root / identifier / "observed.json"
            observed(report, lambda v: v["asset_id"] == asset["id"], page)
            value = settled_input(report, page)
            bounds = canvas.bounding_box()
            page.mouse.click(
                bounds["x"] + value["x"] * bounds["width"] / int(canvas.get_attribute("width")),
                bounds["y"] + value["y"] * bounds["height"] / int(canvas.get_attribute("height")),
            )
            page.keyboard.type("Existing draft. ")
            frame = page.frame_locator("#display")
            frame.locator("#noVNC_control_bar_handle").click()
            frame.get_by_role("button", name="Dictate a prompt", exact=True).click()
            panel = frame.get_by_role("region", name="Voice input")
            transcript = panel.get_by_role("textbox", name="Dictated prompt")
            record = panel.get_by_role("button", name="Use microphone", exact=True)
            expect(record).to_be_enabled()
            assert panel.evaluate("isSecureContext") is True
            record.click()
            panel.evaluate("speechFixture.result('Annotate the spleen')")
            expect(transcript).to_have_value("Annotate the spleen")
            observed(report, lambda v: v["draft"] == "Existing draft. ", page, timeout=10)
            expect(panel.get_by_role("button", name="Insert into viewer")).to_be_disabled()
            panel.evaluate("speechFixture.end()")
            transcript.fill("Annotate the spleen on this slice.")
            page.screenshot(path=str(stack.artifacts / f"{viewer}-voice-review.png"))
            panel.get_by_role("button", name="Insert into viewer").click()
            observed(
                report,
                lambda v: v["draft"] == "Existing draft. Annotate the spleen on this slice.",
                page,
                timeout=15,
            )
            # Inserting text never sends the prompt or saves annotations.
            assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0
            assert not stack.app.state.services.assistants.provider.calls
            frame.get_by_role("button", name="Dictate a prompt", exact=True).click()
            expect(transcript).to_have_value("")
            record.click()
            panel.evaluate("speechFixture.error('not-allowed')")
            expect(panel.get_by_role("status")).to_contain_text("denied")
            record.click()
            panel.evaluate("speechFixture.result('Keep this draft')")
            frame.get_by_role("button", name="Dictate a prompt", exact=True).click()
            panel.evaluate("speechFixture.result('Discard this late result')")
            frame.get_by_role("button", name="Dictate a prompt", exact=True).click()
            expect(transcript).to_have_value("Keep this draft")
            page.screenshot(path=str(stack.artifacts / f"{viewer}-voice.png"))
            assert not errors
        finally:
            context.close()
            browser.close()


# Runs inside a desktop, as the viewer's account, with what a viewer script could use.
ISOLATION_PROBE = """
import json, os, secrets, socket, ssl, sys, urllib.error, urllib.request

targets, asset = json.loads(sys.argv[1]), sys.argv[2]
report = {'interfaces': sorted(name for _, name in socket.if_nameindex()), 'errors': {}}
for name, (host, port) in targets.items():
    try:
        socket.create_connection((host, port), timeout=5).close()
        report['errors'][name] = None
    except OSError as error:
        report['errors'][name] = error.errno
try:
    socket.getaddrinfo('example.com', 443)
    report['resolved'] = True
except OSError:
    report['resolved'] = False
trust = None
if settings['url'].startswith('https:'):
    trust = ssl.create_default_context(cadata=settings['ca_certificate'])

def call(path, body=None, headers=None):
    request = urllib.request.Request(
        settings['url'] + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Authorization': 'Bearer ' + settings['token'],
                 'Content-Type': 'application/json', **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=30, context=trust) as response:
            return [response.status, json.load(response)]
    except urllib.error.HTTPError as error:
        return [error.code, None]

report['url'] = settings['url']
report['account'] = call('/api/auth/me')
local = {'X-Forwarded-For': '127.0.0.1', 'Forwarded': 'for=127.0.0.1', 'X-Real-IP': '127.0.0.1'}
report['files'] = call('/api/assets/' + asset + '/viewer-files', headers=local)
report['setup'] = call(
    '/api/auth/setup',
    {'username': 'intruder', 'password': secrets.token_urlsafe(32)},
    local,
)
writes = {}
for name, action in {
    'create': lambda: open('/api/other', 'w'),
    'remove': lambda: os.unlink('/api/api.sock'),
    'replace': lambda: os.rename('/api/api.sock', '/api/moved'),
}.items():
    try:
        action()
        writes[name] = None
    except OSError as error:
        writes[name] = error.errno
report['writes'] = writes
print(json.dumps(report))
"""


@pytest.mark.parametrize(
    "desktop_stack,viewer", [(False, "slicer"), (True, "qupath")], indirect=["desktop_stack"]
)
def test_desktop_reaches_only_the_server_api(desktop_stack, viewer, monkeypatch):
    stack, client = desktop_stack
    service = stack.app.state.services
    runtime = service.desktops.runtime
    start, settings = runtime.start, {}

    def launch(identifier, name, configuration, progress):
        # What the desktop is given as launch.json, which the viewer deletes once read.
        settings.update(configuration)
        return start(identifier, name, configuration, progress)

    monkeypatch.setattr(runtime, "start", launch)
    project = small_project(client)["project_id"]
    asset = client.get(f"/api/projects/{project}/assets")[0]
    if viewer == "qupath":
        image = io.BytesIO()
        Image.new("RGB", (256, 256), (220, 170, 190)).save(image, format="PNG")
        reply = client.http.post(
            f"/api/projects/{project}/assets/upload",
            params={"name": "Isolated slide.png", "group_id": "isolated-slide"},
            content=image.getvalue(),
        )
        reply.raise_for_status()
        asset = reply.json()
    targets = {}
    with socket.socket() as listener, socket.socket(type=socket.SOCK_DGRAM) as route:
        # A service on the server's own computer, as a database or Docker's API would be.
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.setblocking(False)
        port = listener.getsockname()[1]
        targets["host loopback"] = ["127.0.0.1", port]
        targets["internet"] = ["1.1.1.1", 443]
        gateway = subprocess.run(
            [
                "docker",
                "network",
                "inspect",
                "bridge",
                "--format",
                "{{range .IPAM.Config}}{{.Gateway}}{{end}}",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if gateway:
            targets["container gateway"] = [gateway, port]
        try:
            # Selects this computer's address on its network without sending anything.
            route.connect(("192.0.2.1", 9))
            targets["local network"] = [route.getsockname()[0], int(stack.url.rsplit(":", 1)[-1])]
        except OSError:
            pass
        result = client.wait(
            client.post(f"/api/assets/{asset['id']}/viewer?name={viewer}&target=browser")["id"],
            timeout=240,
        )
        identifier = result["url"].rsplit("/", 1)[-1]
        name = runtime.name(identifier)
        api = runtime.api_socket(identifier)
        inspected = json.loads(
            subprocess.run(
                ["docker", "inspect", name], capture_output=True, text=True, check=True
            ).stdout
        )[0]
        assert inspected["HostConfig"]["NetworkMode"] == "none"
        assert list(inspected["NetworkSettings"]["Networks"]) == ["none"]
        (mount,) = [m for m in inspected["Mounts"] if m["Destination"] == "/api"]
        assert mount["Source"] == str(api.parent) and mount["RW"] is False
        probe = subprocess.run(
            ["docker", "exec", "-i", name, "python3", "-", json.dumps(targets), asset["id"]],
            # On standard input, so the session token never appears in a process list.
            input=f"settings = {settings!r}\n" + ISOLATION_PROBE,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert probe.returncode == 0, probe.stderr[-2000:]
        report = json.loads(probe.stdout)
        # Nothing but the container's own loopback: no route leaves it.
        assert report["interfaces"] == ["lo"]
        assert report["errors"].pop("host loopback") == errno.ECONNREFUSED
        assert set(report["errors"].values()) == {errno.ENETUNREACH}, report["errors"]
        assert report["resolved"] is False
        with pytest.raises(BlockingIOError):
            listener.accept()
    # The one destination is the server, which answers as this user and nothing more:
    # the request comes from this computer but is not a local one.
    scheme = "https" if stack.https else "http"
    assert report["url"] == f"{scheme}://127.0.0.1:{stack.url.rsplit(':', 1)[-1]}"
    status, account = report["account"]
    assert status == 200 and account["username"] == stack.username
    assert report["files"][0] == 403 and report["setup"][0] == 403
    assert set(report["writes"].values()) == {errno.EROFS}, report["writes"]
    assert [user.username for user in service.store.list(User)] == [stack.username]
    # The viewer works through the same path.
    observation = runtime.root / identifier / "observed.json"
    deadline = time.monotonic() + 180
    loaded = None
    while time.monotonic() < deadline and loaded != asset["id"]:
        time.sleep(0.5)
        with contextlib.suppress(FileNotFoundError, json.JSONDecodeError, KeyError):
            loaded = json.loads(observation.read_text())["asset_id"]
    assert loaded == asset["id"]
    assert api.is_socket()
    client.http.delete(f"/api/desktops/{identifier}").raise_for_status()
    assert not runtime.running(identifier)
    assert not api.parent.exists()
