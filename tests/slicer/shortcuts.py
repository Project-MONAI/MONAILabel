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

"""Run inside a disposable Slicer process with --python-script, without a server.

Compares the panel's keyboard shortcuts with every shortcut Slicer and its Segment Editor
register, then presses the keys on the X display with the keyboard in a slice view, the
3D view, the panel and a text field. The key presses need an X11 display with XTEST.
"""

import ast
import ctypes
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import qt
import slicer

RECORDED = ["refresh", "update_interaction", "save", "review_decision"]


class Keyboard:
    """Press keys as the X server reports a keyboard, so that Qt matches its shortcuts."""

    def __init__(self):
        self.x11 = ctypes.CDLL("libX11.so.6")
        self.xtest = ctypes.CDLL("libXtst.so.6")
        pointer, word = ctypes.c_void_p, ctypes.c_ulong
        self.x11.XOpenDisplay.restype = pointer
        self.x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.x11.XStringToKeysym.restype = word
        self.x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
        self.x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        self.x11.XKeysymToKeycode.argtypes = [pointer, word]
        self.x11.XSync.argtypes = [pointer, ctypes.c_int]
        self.x11.XSetInputFocus.argtypes = [pointer, word, ctypes.c_int, word]
        self.xtest.XTestFakeKeyEvent.argtypes = [pointer, ctypes.c_uint, ctypes.c_int, word]
        self.display = self.x11.XOpenDisplay(None)
        if not self.display:
            raise OSError("No X display")

    def focus(self, window):
        # Without a window manager nothing else gives a window the keyboard.
        window.activateWindow()
        self.x11.XSetInputFocus(self.display, int(window.winId()), 1, 0)
        self.x11.XSync(self.display, 0)
        settle()

    def press(self, *names):
        codes = []
        for name in names:
            code = self.x11.XKeysymToKeycode(self.display, self.x11.XStringToKeysym(name.encode()))
            assert code, name
            codes.append(code)
        for code in codes:
            self.xtest.XTestFakeKeyEvent(self.display, code, 1, 0)
        for code in reversed(codes):
            self.xtest.XTestFakeKeyEvent(self.display, code, 0, 0)
        self.x11.XSync(self.display, 0)
        settle()


def settle(seconds=0.25):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        slicer.app.processEvents()
        time.sleep(0.01)


def registered(own):
    """Every key sequence of Slicer's shortcuts, actions and buttons, without the panel's."""
    found = {}
    for top in qt.QApplication.topLevelWidgets():
        for item in top.findChildren(qt.QShortcut):
            if not any(item is shortcut for shortcut in own):
                found.setdefault(item.key.toString(), []).append("shortcut")
        for item in top.findChildren(qt.QAction):
            for key in item.shortcuts():
                found.setdefault(key.toString(), []).append("action " + item.text)
        for item in top.findChildren(qt.QAbstractButton):
            if item.shortcut.toString():
                found.setdefault(item.shortcut.toString(), []).append("button " + item.text)
    found.pop("", None)
    return found


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its launch call, which each load makes below.
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    code = compile(module, str(bridge), "exec")
    log = []

    def load(generation):
        namespace = {"__file__": str(bridge)}
        exec(code, namespace)
        for name in RECORDED:

            def record(self, *args, name=name, **options):
                log.append((generation, name, *args, *sorted(options.items())))

            setattr(namespace["AnnotationDock"], name, record)
        # Moving on asks the server. Here it is only heard.
        namespace["next_sample"].start = lambda dock, done=None: log.append((generation, "next"))
        namespace["start"]()
        return namespace

    def calls(action):
        log.clear()
        action()
        settle()
        return list(log)

    session = Path(tempfile.mkdtemp(prefix="monailabel-shortcuts-")) / "session.json"
    settings = {"url": "http://127.0.0.1:9", "project_id": "disposable", "mode": "annotation"}
    session.write_text(json.dumps(settings))
    os.environ["MONAILABEL_VIEWER_SESSION"] = str(session)
    namespace = load(1)
    shortcuts = namespace["panel_shortcuts"]
    dock = slicer.monailabelAssistant
    dock.timer.stop()
    main = slicer.util.mainWindow()
    table = {name: keys for name, keys, _control, _tip in shortcuts.SHORTCUTS}

    # The table the four viewers share.
    assert table == {
        "update": "Alt+Shift+U",
        "submit": "Alt+Shift+S",
        "next": "Alt+Shift+N",
        # Both Enter keys of a keyboard.
        "main_next": "Alt+Shift+Return",
        "main_next_keypad": "Alt+Shift+Enter",
        "accept": "Alt+Shift+G",
        "request_changes": "Alt+Shift+R",
        "previous_label": "Alt+Shift+[",
        "next_label": "Alt+Shift+]",
        "mask": "Alt+Shift+M",
        "prompt": "Alt+Shift+P",
    }
    assert set(dock.key_shortcuts) == set(table)
    for name, shortcut in dock.key_shortcuts.items():
        assert shortcut.key.toString() == table[name]
        assert shortcut.context == qt.Qt.WindowShortcut and shortcut.parent() is main
    # The Segment Editor and Markups modules register their keys when they are entered.
    for name in ("SegmentEditor", "Markups", "Data"):
        slicer.util.selectModule(name)
        settle()
    slicer.util.selectModule("SegmentEditor")
    settle()
    others = registered(list(dock.key_shortcuts.values()))
    assert {"Q", "W", "Space", "Ctrl+Z", "Ctrl+S", "Ctrl+3"} <= set(others), sorted(others)
    assert not set(table.values()) & set(others), set(table.values()) & set(others)
    # Slicer leaves the whole Alt+Shift range free. A release that takes part of it shows here.
    assert not [key for key in others if "Alt+Shift" in key], sorted(others)
    for control, expected in {
        "update_hints": "(Alt+Shift+U)",
        "save_button": "(Alt+Shift+S)",
        "save_next_button": "(Alt+Shift+Enter)",
        "next_button": "(Alt+Shift+N)",
        "good_button": "(Alt+Shift+G)",
        "bad_button": "(Alt+Shift+R)",
        "hint_target": "(Alt+Shift+[ previous label, Alt+Shift+] next label)",
        "mask_button": "(Alt+Shift+M)",
        "prompt": "(Alt+Shift+P)",
    }.items():
        tip = shortcuts.plain(getattr(dock, control).toolTip)
        assert tip.endswith(" " + expected) and len(tip) > len(expected) + 10, tip
        assert tip.count("Alt+Shift") == expected.count("Alt+Shift") and "<" not in tip, tip
    # This session annotates: Enter is not the reviewer's button, and one has no shortcut.
    for name in ("good_next_button", "bad_next_button"):
        assert "Alt+Shift" not in shortcuts.plain(getattr(dock, name).toolTip), name
    print("SLICER_SHORTCUTS_SHADOW_NO_SLICER_SHORTCUT_OK", flush=True)

    # An open sample with a submission, in the annotation session of a manager: an account
    # that may annotate and review.
    dock.project = {
        "labels": [
            {"id": 0, "name": "Background", "color": "#000000"},
            {"id": 1, "name": "Spleen", "color": "#9d6ca2"},
            {"id": 2, "name": "Liver", "color": "#dd8265"},
        ],
        "defaults": {},
    }
    dock.asset = {
        "id": "sample",
        "revision": 1,
        "annotation_id": "annotation",
        "spatial_shape": [16, 18, 12],
        "affine": np.eye(4).tolist(),
    }
    dock.volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
    slicer.util.updateVolumeFromArray(dock.volume, np.zeros((12, 18, 16), np.float32))
    dock.segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
    dock.segmentation.CreateDefaultDisplayNodes()
    dock.segmentation.SetReferenceImageGeometryParameterFromVolumeNode(dock.volume)
    dock.sync_labels(dock.segmentation)
    mask = np.zeros((16, 18, 12), np.uint8)
    mask[2:6, 3:10, 3:9] = 1
    dock.apply_mask(mask)
    slicer.util.setSliceViewerLayers(background=dock.volume)
    dock.can_annotate = dock.can_review = True
    dock.available_models = [
        {"id": "model", "name": "Model", "annotation_scopes": ["current_slice", "full"]}
    ]
    dock.models.addItem("Model", "model")
    dock.configure_interaction()
    dock.hint_target.setEditText("Spleen")
    settle()
    controls = (dock.update_hints, dock.save_button, dock.save_next_button, dock.next_button)
    deciding = (dock.good_button, dock.bad_button)
    assert all(control.enabled and control.visible for control in controls)
    assert dock.mask_button.enabled and dock.interaction_target == "Spleen"
    # An annotation session shows nothing of review, whatever the account may do.
    assert not dock.review_mode and not dock.review_comment.visible
    assert not any(control.visible or control.enabled for control in deciding)
    # The buttons that move on are named as in the other viewers, below the ones they extend.
    assert (
        dock.save_next_button.text == "Submit and next" and dock.next_button.text == "Next sample"
    )
    assert dock.good_next_button.text == "Accept current mask and next"
    assert dock.bad_next_button.text == "Request changes and next"
    assert dock.save_button.y < dock.save_next_button.y < dock.next_button.y
    assert not dock.good_next_button.visible and not dock.bad_next_button.visible

    def activated(name):
        return calls(dock.key_shortcuts[name].activated.emit)

    def called_by(button):
        return calls(button.click)

    # Each shortcut does what its control does.
    assert activated("update") == [(1, "update_interaction", False)]
    assert activated("submit") == [(1, "save")]
    assert activated("next") == [(1, "next")]
    moving = [(1, "save", ("and_next", True))]
    assert activated("main_next") == moving and activated("main_next_keypad") == moving
    # The keys of a decision do nothing where no decision is offered.
    assert activated("accept") == [] and activated("request_changes") == []
    for name, target in (
        ("next_label", "Liver"),
        ("next_label", "Spleen"),
        ("previous_label", "Liver"),
        ("previous_label", "Spleen"),
    ):
        assert activated(name) == [] and dock.interaction_target == target, (name, target)
    # A typed label that is not in the list steps to the nearest end.
    dock.hint_target.setEditText("lesion")
    assert activated("next_label") == [] and dock.interaction_target == "Spleen"
    dock.hint_target.setEditText("lesion")
    assert activated("previous_label") == [] and dock.interaction_target == "Liver"
    display = dock.segmentation.GetDisplayNode()
    saved = namespace["volume_drafts"].modification_key(dock.segmentation)
    assert display.GetVisibility()
    activated("mask")
    assert not display.GetVisibility()
    activated("mask")
    assert display.GetVisibility()
    # Hiding the mask is no edit: nothing is saved as a draft because of it.
    assert namespace["volume_drafts"].modification_key(dock.segmentation) == saved
    np.testing.assert_array_equal(dock.current_mask(), mask)
    # A shortcut does nothing while its control is disabled or hidden.
    dock.set_busy(True)
    assert not any(control.enabled for control in controls) and not dock.hint_target.enabled
    for name in ("update", "submit", "next", "main_next", "accept", "request_changes"):
        assert activated(name) == [], name
    assert activated("next_label") == [] and dock.interaction_target == "Liver"
    dock.set_busy(False)
    # The same sample in a review session of the same account: the decision is offered with
    # its comment, and its keys act. Enter is the reviewer's main action.
    dock.review_mode = True
    dock.set_busy(False)
    assert not dock.save_button.visible and not dock.save_next_button.visible
    settle()
    assert dock.review_comment.visible and dock.review_comment.enabled
    assert all(control.visible and control.enabled for control in deciding)
    assert activated("accept") == [(1, "review_decision", "accepted")]
    assert activated("request_changes") == [(1, "review_decision", "changes_requested")]
    assert dock.good_next_button.visible and dock.bad_next_button.visible
    assert dock.good_next_button.enabled and dock.next_button.enabled
    assert dock.review_comment.y < dock.good_button.y
    assert dock.good_button.y == dock.bad_button.y < dock.good_next_button.y
    assert dock.good_next_button.y < dock.bad_next_button.y < dock.next_button.y
    accepting = [(1, "review_decision", "accepted", ("and_next", True))]
    assert activated("main_next") == accepting and activated("main_next_keypad") == accepting
    assert activated("submit") == [] and activated("next") == [(1, "next")]
    assert called_by(dock.bad_next_button) == [
        (1, "review_decision", "changes_requested", ("and_next", True))
    ]
    dock.asset["annotation_id"] = None
    dock.set_busy(False)
    assert not dock.good_next_button.visible
    assert activated("main_next") == [] and activated("next") == [(1, "next")]
    dock.asset["annotation_id"] = "annotation"
    # The queue of a review is the reviewer's.
    dock.can_review = False
    dock.set_busy(False)
    assert not dock.next_button.visible and activated("next") == []
    assert not dock.good_button.visible
    assert activated("accept") == [] and activated("request_changes") == []
    dock.can_review, dock.review_mode = True, False
    dock.set_busy(False)
    assert not dock.good_button.visible and dock.save_button.visible
    dock.segmentation, kept = None, dock.segmentation
    dock.set_busy(False)
    assert not dock.mask_button.enabled
    activated("mask")
    assert display.GetVisibility()
    dock.segmentation = kept
    dock.set_busy(False)
    print("SLICER_SHORTCUTS_FOLLOW_THEIR_CONTROLS_OK", flush=True)

    try:
        keyboard = Keyboard()
    except OSError:
        print("SLICER_SHORTCUT_KEY_PRESSES_SKIPPED_WITHOUT_XTEST", flush=True)
        return
    main.show()
    keyboard.focus(main)
    assert main.isActiveWindow
    layout = slicer.app.layoutManager()
    places = {
        # The widgets that hold the keyboard once the pointer is over a view.
        "slice view": layout.sliceWidget("Red").sliceView().VTKWidget(),
        "3D view": layout.threeDWidget(0).threeDView().VTKWidget(),
        "panel": dock.history,
        "panel button": dock.send_button,
    }

    def chord(key):
        return calls(lambda: keyboard.press("Alt_L", "Shift_L", key))

    for place, widget in places.items():
        widget.setFocus()
        settle()
        assert qt.QApplication.focusWidget() is widget, place
        assert chord("u") == [(1, "update_interaction", False)], place
        assert chord("s") == [(1, "save")], place
        assert chord("n") == [(1, "next")], place
        for key in ("Return", "KP_Enter"):
            assert chord(key) == [(1, "save", ("and_next", True))], (place, key)
        # Enter alone, and with one of the two keys, stays with Slicer.
        for keys in (("Return",), ("Alt_L", "Return"), ("Shift_L", "Return"), ("n",)):
            assert calls(lambda keys=keys: keyboard.press(*keys)) == [], (place, keys)
        # The session annotates: the keys of a decision are the panel's and do nothing.
        assert chord("g") == [] and chord("r") == [], place
        dock.hint_target.setEditText("Spleen")
        assert chord("bracketright") == [] and dock.interaction_target == "Liver", place
        assert chord("bracketleft") == [] and dock.interaction_target == "Spleen", place
        assert chord("m") == [] and not display.GetVisibility(), place
        assert chord("m") == [] and display.GetVisibility(), place
        # The same letters without Alt+Shift are not the panel's.
        for keys in (("u",), ("Alt_L", "u"), ("Shift_L", "u"), ("Control_L", "u")):
            assert calls(lambda keys=keys: keyboard.press(*keys)) == [], (place, keys)
        assert chord("p") == [] and qt.QApplication.focusWidget() is dock.prompt, place
    # Slicer's own view keys still act, and a chord of the panel does not press them.
    places["slice view"].setFocus()
    settle()
    red = layout.sliceWidget("Red").sliceLogic()
    offset = red.GetSliceOffset()
    keyboard.press("f")
    assert red.GetSliceOffset() != offset, "Slicer's next-slice key"
    view = red.GetSliceNode()
    fitted = view.GetFieldOfView()
    view.SetFieldOfView(fitted[0] / 2, fitted[1] / 2, fitted[2])
    zoomed = view.GetFieldOfView()
    assert chord("r") == []
    assert view.GetFieldOfView() == zoomed, "Alt+Shift+R reached Slicer's reset-view key"
    # In a review session the same keys are the reviewer's decision, from a view as well.
    dock.review_mode = True
    dock.set_busy(False)
    settle()
    assert chord("g") == [(1, "review_decision", "accepted")]
    assert chord("r") == [(1, "review_decision", "changes_requested")]
    assert view.GetFieldOfView() == zoomed, "Alt+Shift+R reached Slicer's reset-view key"
    assert chord("s") == []
    for key in ("Return", "KP_Enter"):
        assert chord(key) == [(1, "review_decision", "accepted", ("and_next", True))], key
    dock.review_mode = False
    dock.set_busy(False)
    settle()
    keyboard.press("r")
    assert view.GetFieldOfView() != zoomed, "Slicer's reset-view key"
    # The panel as its own window keeps them too.
    dock.dock.setFloating(True)
    settle()
    keyboard.focus(dock.dock)
    dock.history.setFocus()
    settle()
    assert chord("u") == [(1, "update_interaction", False)]
    dock.dock.setFloating(False)
    settle()
    keyboard.focus(main)
    # A closed panel comes back with the prompt.
    dock.dock.hide()
    places["slice view"].setFocus()
    settle()
    assert chord("u") == [] and chord("s") == []
    assert chord("p") == [] and dock.dock.visible
    assert qt.QApplication.focusWidget() is dock.prompt
    print("SLICER_SHORTCUT_KEYS_WORK_IN_VIEWS_AND_PANEL_OK", flush=True)

    # Typing is never taken: the key goes to the text field, as without the panel.
    for field, text in (
        (dock.prompt, lambda: dock.prompt.toPlainText()),
        (dock.review_comment, lambda: dock.review_comment.text),
        # An editable box holds the keyboard for the line it contains.
        (dock.hint_target, lambda: dock.hint_target.currentText),
    ):
        # The comment of a review is on the panel of a review session only.
        dock.review_mode = field is dock.review_comment
        dock.set_busy(False)
        settle()
        field.setFocus()
        settle()
        assert qt.QApplication.focusWidget() is field, (field, qt.QApplication.focusWidget())
        assert not any(shortcut.enabled for shortcut in dock.key_shortcuts.values())
        before = text()
        target, shown = dock.interaction_target, display.GetVisibility()
        for key in ("u", "s", "g", "r", "m", "p", "bracketright", "n", "Return", "KP_Enter"):
            assert chord(key) == [], key
            assert qt.QApplication.focusWidget() is field, key
        assert display.GetVisibility() == shown
        if field is not dock.hint_target:
            assert dock.interaction_target == target
        assert text() != before, "the keys reached the text field"
        field.clearEditText() if field is dock.hint_target else field.clear()
    places["slice view"].setFocus()
    settle()
    assert all(shortcut.enabled for shortcut in dock.key_shortcuts.values())
    dock.hint_target.setEditText("Spleen")
    assert chord("u") == [(1, "update_interaction", False)]
    print("SLICER_SHORTCUTS_LEAVE_TYPING_ALONE_OK", flush=True)

    # An update in place keeps one shortcut per action, calling the new code once. A panel
    # built before the mask button existed gets it, beside the buttons of its first row,
    # and one built before the buttons that move on gets those, with their shortcuts.
    before = dict(dock.key_shortcuts)
    dock.mask_button.setParent(None)
    del dock.mask_button
    moving_on = ("save_next_button", "good_next_button", "bad_next_button", "next_button")
    for name in moving_on:
        getattr(dock, name).setParent(None)
        delattr(dock, name)
    for name in ("next", "main_next", "main_next_keypad"):
        earlier = dock.key_shortcuts.pop(name)
        earlier.activated.disconnect()
        earlier.setParent(None)
        del before[name]
    updated = load(2)
    dock.timer.stop()
    assert slicer.monailabelAssistant is dock and type(dock) is updated["AnnotationDock"]
    assert all(dock.key_shortcuts[name] is shortcut for name, shortcut in before.items())
    for name, keys in table.items():
        same = [s for s in main.findChildren(qt.QShortcut) if s.key.toString() == keys]
        assert len(same) == 1, name
    dock.set_busy(False)
    places["slice view"].setFocus()
    settle()
    assert chord("u") == [(2, "update_interaction", False)]
    assert chord("n") == [(2, "next")]
    assert chord("Return") == [(2, "save", ("and_next", True))]
    assert dock.save_button.y < dock.save_next_button.y < dock.next_button.y
    assert dock.next_button.visible and not dock.good_next_button.visible
    # The decision of a review session gets its buttons that move on below it.
    dock.review_mode = True
    dock.set_busy(False)
    settle()
    assert chord("Return") == [(2, "review_decision", "accepted", ("and_next", True))]
    assert dock.review_comment.y < dock.good_button.y < dock.good_next_button.y
    assert dock.good_next_button.y < dock.bad_next_button.y < dock.next_button.y
    dock.review_mode = False
    dock.set_busy(False)
    settle()
    assert [getattr(dock, name).text for name in moving_on] == [
        "Submit and next",
        "Accept current mask and next",
        "Request changes and next",
        "Next sample",
    ]
    assert shortcuts.plain(dock.next_button.toolTip).endswith(" (Alt+Shift+N)")
    assert chord("m") == [] and not display.GetVisibility()
    button = dock.mask_button
    assert button.visible and button.enabled and button.toolTip.count("Alt+Shift+M") == 1
    assert dock.edit_button.x < button.x < dock.pop_button.x and button.y == dock.pop_button.y
    button.click()
    assert display.GetVisibility()
    chord("m")
    dock.prompt.setFocus()
    settle()
    assert chord("s") == [] and dock.prompt.toPlainText() == "S"
    print("SLICER_SHORTCUTS_SURVIVE_AN_UPDATE_IN_PLACE_OK", flush=True)


try:
    run()
    slicer.util.exit(0)
except Exception:
    import traceback

    traceback.print_exc()
    slicer.util.exit(1)
