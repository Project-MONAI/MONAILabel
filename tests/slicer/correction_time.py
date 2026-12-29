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

Opens a sample through the panel, changes its segmentation with Slicer's own tools and the
panel's, and works on it with the mouse and the keyboard of the X display. Checks what the
panel counts as edits and as time at work. The input needs an X11 display with XTEST.
"""

import ast
import ctypes
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import qt
import slicer
import vtk

SHAPE = [96, 80, 24]
NOTHING = {"active_seconds": 0, "edits": 0}


class Hands:
    """Move the pointer and press buttons and keys as the X server reports them."""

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
        self.xtest.XTestFakeMotionEvent.argtypes = (
            [pointer, ctypes.c_int] + [ctypes.c_int] * 2 + [word]
        )
        self.xtest.XTestFakeButtonEvent.argtypes = [pointer, ctypes.c_uint, ctypes.c_int, word]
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

    def move(self, x, y):
        self.xtest.XTestFakeMotionEvent(self.display, -1, int(x), int(y), 0)
        self.x11.XSync(self.display, 0)
        settle(0.03)

    def button(self, down, number=1):
        self.xtest.XTestFakeButtonEvent(self.display, number, 1 if down else 0, 0)
        self.x11.XSync(self.display, 0)
        settle(0.06)

    def click(self, x, y):
        self.move(x, y)
        settle(0.1)
        self.button(True)
        self.button(False)

    def wheel(self):
        # The X server reports a turn of the wheel as its fourth and fifth buttons.
        for number in (4, 5):
            self.button(True, number)
            self.button(False, number)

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


def middle(widget):
    place = widget.mapToGlobal(qt.QPoint(widget.width // 2, widget.height // 2))
    return place.x(), place.y()


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its launch call, which each load makes below.
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    code = compile(module, str(bridge), "exec")

    def load():
        namespace = {"__file__": str(bridge)}
        exec(code, namespace)
        namespace["start"]()
        return namespace

    folder = Path(tempfile.mkdtemp(prefix="monailabel-correction-"))
    session = folder / "session.json"
    session.write_text(json.dumps({"url": "http://127.0.0.1:9", "project_id": "disposable"}))
    os.environ["MONAILABEL_VIEWER_SESSION"] = str(session)
    namespace = load()
    timing = namespace["correction_time"]
    dock = slicer.monailabelAssistant
    main = slicer.util.mainWindow()
    main.show()
    layout = slicer.app.layoutManager()
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    # The panel's own timer runs, as it does for a person. Without a server its first
    # request fails, which the panel says in its conversation.
    settle(1.0)
    assert dock.timer.active and dock.correction.report() == NOTHING

    # A sample as the server would hand it over: a volume file and the submitted mask.
    image = np.zeros(SHAPE, np.float32)
    image[30:66, 20:60, 6:18] = 200
    source = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
    slicer.util.updateVolumeFromArray(source, image.transpose(2, 1, 0))
    assert slicer.util.saveNode(source, str(folder / "sample.nii"))
    slicer.mrmlScene.RemoveNode(source)
    dock.project = {
        "labels": [
            {"id": 0, "name": "Background", "color": "#000000"},
            {"id": 1, "name": "Spleen", "color": "#9d6ca2"},
            {"id": 2, "name": "Liver", "color": "#dd8265"},
        ],
        "defaults": {},
    }
    asset = {
        "id": "sample",
        "project_id": "disposable",
        "name": "sample.nii.gz",
        "revision": 1,
        "annotation_id": "annotation",
        "spatial_shape": SHAPE,
        "affine": np.eye(4).tolist(),
    }
    submitted = np.zeros(SHAPE, np.uint8)
    submitted[34:40, 24:30, 10:14] = 2

    def edits(action=None, wait=0.7):
        """How many edits the panel has counted once its timer has seen this done."""
        if action:
            action()
        settle(wait)
        return dock.correction.edits

    # What an earlier sample left on the clock ends when another one is open.
    dock.correction.input()
    dock.correction.edit()
    assert dock.correction.report()["edits"] == 1
    dock.opened((asset, str(folder / "sample.nii"), submitted, None))
    assert dock.correction.report() == NOTHING
    np.testing.assert_array_equal(dock.current_mask(), submitted)
    dock.can_annotate = dock.can_review = True
    dock.set_busy(False)
    # Loading the submitted mask is no edit, and nor is anything Slicer does on its own.
    assert edits(wait=1.5) == 0 and dock.correction.seconds() == 0
    print("SLICER_AN_OPENED_SAMPLE_STARTS_FROM_NOTHING_OK", flush=True)

    # A draft of an earlier session is put back by the panel's own helper.
    drafted = submitted.copy()
    drafted[44:50, 24:30, 10:14] = 1
    recovery = namespace["volume_drafts"].VolumeDraft(dock, submitted)
    recovery.pending = True
    recovery.draft = {
        "id": "v1",
        "base_revision": 1,
        "active_seconds": 75,
        "edits": 6,
        "proposal_id": "p-drafted",
    }
    dock.request = lambda path, body=None, raw=False, headers=None: drafted.tobytes()
    dock.run = lambda work, done: done(work())
    recovery.restore()
    del dock.request, dock.run
    np.testing.assert_array_equal(dock.current_mask(), drafted)
    # The count goes on from the time and the edits the draft was saved with, and the
    # panel knows the proposal its mask began as. Putting it back adds no edit to them.
    assert not recovery.pending and edits() == 6
    assert dock.correction.kept() == {"active_seconds": 75, "edits": 6}
    assert dock.proposal_id == "p-drafted"
    print("SLICER_A_RESTORED_DRAFT_IS_NO_EDIT_OK", flush=True)

    # The next save of the draft says where the count is, and names the proposal.
    saved = []

    def keep(path, body=None, raw=False, headers=None):
        saved.append(path)
        return {"id": "v2", "base_revision": 1}

    dock.request = keep
    recovery.connected, recovery.owner = True, "reader"
    recovery.dirty, recovery.due = True, 0.0
    recovery.tick()
    while recovery.saving is not None:
        recovery.saving.result(timeout=5)
        recovery.tick()
    del dock.request
    assert saved == [
        "/api/assets/sample/mask-draft?mode=annotation&base_revision=1"
        "&active_seconds=75&edits=6&proposal_id=p-drafted"
    ], saved
    print("SLICER_A_DRAFT_KEEPS_TIME_EDITS_AND_PROPOSAL_OK", flush=True)
    # What follows counts from nothing.
    dock.correction.reset()
    dock.proposal_id = None

    node = dock.segmentation
    # Choosing what to edit with, and the state Slicer keeps for Undo, change no voxel.
    dock.editor_node.SetSelectedSegmentID("1")
    assert edits(lambda: dock.editor.setActiveEffectByName("Threshold")) == 0
    effect = dock.editor.activeEffect()
    effect.setParameter("MinimumThreshold", "100")
    effect.setParameter("MaximumThreshold", "300")
    assert edits(dock.editor.saveStateForUndo) == 0
    # A tool's result is one edit, however many voxels it changes.
    assert edits(lambda: effect.self().onApply()) == 1
    assert np.count_nonzero(dock.current_mask() == 1) == 36 * 40 * 12
    assert edits(lambda: dock.editor.setActiveEffect(None)) == 1
    assert edits(dock.editor.undo) == 2
    np.testing.assert_array_equal(dock.current_mask(), drafted)
    assert edits(dock.editor.redo) == 3
    # How the segmentation is shown and named is not its voxels.
    assert edits(node.CreateClosedSurfaceRepresentation, wait=1.5) == 3
    display = node.GetDisplayNode()
    assert edits(lambda: (display.SetVisibility(False), display.SetVisibility(True))) == 3
    assert edits(lambda: node.GetSegmentation().GetSegment("1").SetName("Milz")) == 3
    # A label that the project gained has no voxels yet.
    dock.project["labels"].append({"id": 3, "name": "Kidney", "color": "#00ff00"})
    assert edits(lambda: dock.sync_labels(node)) == 3
    assert node.GetSegmentation().GetNumberOfSegments() == 3
    print("SLICER_ONE_CHANGE_OF_THE_VOXELS_IS_ONE_EDIT_OK", flush=True)

    def signed():
        dock.before_prediction = hashlib.sha256(dock.current_mask().tobytes()).hexdigest()

    # What the person has the chat clear is one edit.
    signed()
    said = dock.clear_segments(
        {"project_id": "disposable", "asset_id": "sample", "base_revision": 1, "label_ids": [1]}
    )
    assert said.startswith("Cleared Spleen") and edits() == 4
    # A model's answer that the person asked for is one edit when it changes the mask.
    answer = np.zeros(SHAPE, np.uint8)
    answer[50:60, 30:50, 8:16] = 2
    proposal = {
        "id": "p1",
        "asset_id": "sample",
        "base_revision": 1,
        "label_ids": [2],
        "all_slices": True,
    }
    signed()
    assert edits(lambda: dock.proposed((proposal, answer))) == 5
    assert np.count_nonzero(dock.current_mask() == 2) == 10 * 20 * 8
    # The same answer again leaves the mask as it is, though Slicer writes it anew.
    signed()
    before = timing.voxels(node)
    assert edits(lambda: dock.proposed((proposal, answer))) == 5
    assert timing.voxels(node) != before and dock.proposal_id == "p1"
    # Telling one state from the next reads no voxel: it costs the timer next to nothing.
    began = time.perf_counter()
    for _ in range(1000):
        timing.voxels(node)
    cost = (time.perf_counter() - began) * 1000
    assert cost < 200, cost
    print("SLICER_PANEL_WRITES_COUNT_AS_THE_PERSON_MEANT_THEM_OK", flush=True)

    try:
        hands = Hands()
    except OSError:
        print("SLICER_CORRECTION_INPUT_SKIPPED_WITHOUT_XTEST", flush=True)
        return
    hands.focus(main)
    red = layout.sliceWidget("Red")
    view, logic = red.sliceView(), red.sliceLogic()
    slicer.util.resetSliceViews()
    logic.SetSliceOffset(12)
    settle(1.0)

    def screen(i, j):
        """Where a voxel of the shown slice is on the display."""
        inverse = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Invert(red.mrmlSliceNode().GetXYToRAS(), inverse)
        x, y = inverse.MultiplyPoint([float(i), float(j), logic.GetSliceOffset(), 1.0])[:2]
        place = view.mapToGlobal(qt.QPoint(int(round(x)), view.height - 1 - int(round(y))))
        return place.x(), place.y()

    def taken(action):
        """Whether the clock took input from the person while this was done."""
        before = (dock.correction.since, dock.correction.until)
        action()
        settle(0.1)
        return (dock.correction.since, dock.correction.until) != before

    dock.correction.reset()
    counted = dock.correction.edits
    # Nobody touches Slicer, or the pointer only moves, over a view and over the panel.
    assert not taken(lambda: settle(1.0))
    assert not taken(lambda: [hands.move(*screen(40 + step, 40)) for step in range(10)])
    assert not taken(lambda: [hands.move(*middle(dock.history)), hands.move(*middle(dock.prompt))])
    assert dock.correction.since is None and dock.correction.seconds() == 0
    # In a slice view: a click, the wheel, a key of Slicer's, a drag.
    assert taken(lambda: hands.click(*screen(50, 50)))
    assert taken(hands.wheel)
    offset = logic.GetSliceOffset()
    assert taken(lambda: hands.press("f")) and logic.GetSliceOffset() != offset
    logic.SetSliceOffset(12)
    hands.move(*screen(40, 40))
    assert taken(lambda: hands.button(True))
    # A drag is input for as long as the button is held, and no longer.
    assert all(taken(lambda step=step: hands.move(*screen(40 + step, 44))) for step in range(1, 6))
    assert taken(lambda: hands.button(False))
    assert not taken(lambda: hands.move(*screen(60, 44)))
    # A key that a shortcut takes never reaches a widget as a key press.
    fired = []
    shortcut = qt.QShortcut(qt.QKeySequence("F9"), main)
    shortcut.connect("activated()", lambda: fired.append("F9"))
    assert taken(lambda: hands.press("F9")) and fired == ["F9"]
    shortcut.setParent(None)
    # A shortcut of the panel is such a key, with two more that are held.
    assert taken(lambda: hands.press("Alt_L", "Shift_L", "m")) and not display.GetVisibility()
    assert taken(lambda: hands.press("Alt_L", "Shift_L", "m")) and display.GetVisibility()
    # In the panel: a button, and typing into the prompt.
    assert taken(lambda: hands.click(*middle(dock.edit_button))) and dock.editor_dock.visible
    assert taken(lambda: hands.click(*middle(dock.prompt)))
    assert taken(lambda: [hands.press(letter) for letter in "abc"])
    assert dock.prompt.toPlainText() == "abc"
    dock.prompt.clear()
    # In Slicer's own Segment Editor, which the panel opened: the button of its brush.
    tool = slicer.util.findChild(dock.editor, "Paint")
    assert tool.visible and dock.editor.activeEffect() is None
    assert taken(lambda: hands.click(*middle(tool)))
    assert dock.editor.activeEffect().name == "Paint"
    dock.editor.setActiveEffect(None)
    # None of it changed a voxel.
    assert edits() == counted
    print("SLICER_INPUT_IS_TAKEN_FROM_VIEWS_PANEL_AND_EDITOR_OK", flush=True)

    # The time at work ends at the cut-off after the latest input, not when the sample
    # is submitted. The cut-off is shortened: nobody waits half a minute here.
    assert dock.correction.idle == 30
    dock.correction.reset()
    dock.correction.idle = 1.0
    began = time.monotonic()
    hands.click(*screen(50, 50))
    settle(2.5)
    for step in range(10):
        hands.move(*screen(40 + step, 40))
    settle(0.5)
    assert time.monotonic() - began > 3 and 1.0 <= dock.correction.seconds() < 1.5
    assert dock.correction.report() == {"active_seconds": 1, "edits": 0}
    dock.correction.reset()
    dock.correction.idle = timing.IDLE
    print("SLICER_TIME_AT_WORK_STOPS_AT_THE_CUT_OFF_OK", flush=True)

    # A stroke of Slicer's brush is one edit, made when the button is released.
    dock.editor_node.SetSelectedSegmentID("1")
    dock.editor.setActiveEffectByName("Paint")
    settle()
    painted = int(np.count_nonzero(dock.current_mask() == 1))
    places = [screen(70 + step, 30 + step % 3) for step in range(0, 20, 2)]
    hands.move(*places[0])
    settle(0.15)
    hands.button(True)
    for place in places[1:]:
        hands.move(*place)
        settle(0.1)
    assert edits() == 0
    hands.button(False)
    assert edits() == 1 and int(np.count_nonzero(dock.current_mask() == 1)) > painted
    assert dock.correction.seconds() > 0
    # A second one, over the other label.
    dock.editor_node.SetSelectedSegmentID("2")
    hands.move(*screen(52, 34))
    hands.button(True)
    hands.move(*screen(56, 36))
    hands.button(False)
    assert edits() == 2
    dock.editor.setActiveEffect(None)
    print("SLICER_A_STROKE_IS_ONE_EDIT_OK", flush=True)

    def heard():
        """How often one key press reaches the clock."""
        calls, counting = [], dock.correction.input
        dock.correction.input = lambda: calls.append(counting())
        dock.prompt.setFocus()
        settle()
        hands.press("x")
        del dock.correction.input
        dock.prompt.clear()
        return len(calls)

    # An update in place goes on from what was counted, with one listener as before.
    once = heard()
    assert once > 0
    earlier = dock.correction
    since, seconds = earlier.since, earlier.seconds()
    updated = load()
    assert slicer.monailabelAssistant is dock and type(dock) is updated["AnnotationDock"]
    assert dock.correction is not earlier
    assert type(dock.correction) is updated["correction_time"].Clock
    assert dock.correction.edits == 2 and dock.correction.since == since
    assert dock.correction.seconds() >= seconds > 0
    assert heard() == once
    # The updated panel counts the next edit, once.
    signed()
    assert edits(lambda: dock.proposed((proposal | {"id": "p2"}, np.zeros(SHAPE, np.uint8)))) == 3
    assert not np.count_nonzero(dock.current_mask() == 2)
    report = dock.correction.report()
    assert report["edits"] == 3 and 0 < report["active_seconds"] < time.monotonic() - began
    print("SLICER_UPDATE_IN_PLACE_KEEPS_THE_COUNT_AND_ONE_LISTENER_OK", flush=True)


try:
    run()
    slicer.util.exit(0)
except Exception:
    import traceback

    traceback.print_exc()
    slicer.util.exit(1)
