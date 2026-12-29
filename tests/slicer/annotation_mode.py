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

A manager opens a sample in an annotation session. It was submitted twice, a reviewer
returned it and a colleague left a pin on it. The panel has what annotating needs and
nothing of review: no decision, no comment, no review aids and no review through the chat,
and nothing is read for them. The same sample in a review session of the same account has
all of it. The key presses need an X11 display with XTEST. Set MONAILABEL_TEST_SCREENSHOTS
to a directory to keep a picture of each panel.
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

SHAPE = [32, 28, 12]
LABELS = [
    {"id": 0, "name": "Background", "color": "#000000"},
    {"id": 1, "name": "Spleen", "color": "#9d6ca2"},
]
RETURNED = {
    "id": "d1",
    "annotation_id": "a2",
    "verdict": "changes_requested",
    "comment": "Trim the lower pole",
    "revision": 2,
}
PIN = {
    "id": "pin-a",
    "position": [12, 10, 5],
    "label_id": 1,
    "message": "Is this the pole?",
    "help_requested": True,
    "author": "alice",
    "can_resolve": True,
    "current": True,
}
AIDS = ("MONAILabelReviewAidsDock", "monailabel-aids-button", "monailabel-aids-show-button")
REFUSED = (
    "Review decisions are recorded in review mode. Open this sample from Reviews to decide "
    "on it. Nothing was recorded here."
)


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

    def chord(self, key):
        codes = []
        for name in ("Alt_L", "Shift_L", key):
            code = self.x11.XKeysymToKeycode(self.display, self.x11.XStringToKeysym(name.encode()))
            assert code, name
            codes.append(code)
        for code in codes:
            self.xtest.XTestFakeKeyEvent(self.display, code, 1, 0)
        for code in reversed(codes):
            self.xtest.XTestFakeKeyEvent(self.display, code, 0, 0)
        self.x11.XSync(self.display, 0)
        settle(1)


def settle(seconds=0.25):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        slicer.app.processEvents()
        time.sleep(0.01)


class Server:
    """The answers of a server about the sample. Its assistant always answers with a review."""

    def __init__(self):
        self.calls, self.prompts, self.decisions, self.accepted = [], [], [dict(RETURNED)], []

    def decide(self, verdict, comment, seen):
        assert seen == self.decisions[-1]["id"], (seen, self.decisions)
        number = len(self.decisions) + 1
        self.decisions.append(
            dict(RETURNED, id=f"d{number}", verdict=verdict, comment=comment),
        )
        return self.decisions[-1]

    def answer(self, path, body, raw, headers):
        route = path.partition("?")[0]
        self.calls.append(("GET" if body is None else "POST", route))
        if route == "/api/assets/sample/pins" and body is None:
            return [dict(PIN)]
        if route == "/api/projects/disposable/decisions":
            return [dict(decision) for decision in self.decisions]
        if route == "/api/projects/disposable/assistant":
            self.prompts.append(body)
            # A server that does not look at what the viewer offers, or an answer that was
            # on its way: the review arrives whatever the session is.
            return {
                "conversation_id": "conversation",
                "message": "Recording the review decision in your viewer.",
                "data": {
                    "client_action": "review_annotation",
                    "project_id": "disposable",
                    "asset_id": "sample",
                    "base_revision": 2,
                    "annotation_id": "a2",
                    "verdict": "accepted",
                    "comment": "From the chat",
                },
            }
        if route == "/api/assets/sample/review-complete":
            review = json.loads(headers["X-MONAILABEL-REVIEW"])
            self.accepted.append((body, review))
            self.decide("accepted", review["comment"], review["decision_id"])
            return {"id": "a2", "revision": 2}
        if route == "/api/annotations/a2/decision":
            return self.decide(body["verdict"], body["comment"], body["decision_id"])
        error = RuntimeError("Not found: " + path)
        error.status = 404
        raise error


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its launch call, which each load makes below.
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    code = compile(module, str(bridge), "exec")
    shots = os.environ.get("MONAILABEL_TEST_SCREENSHOTS")
    server, completed = Server(), []

    def load():
        namespace = {"__file__": str(bridge)}
        exec(code, namespace)
        dock_type = namespace["AnnotationDock"]
        # No server: the project is set below, and the answers above stand for its routes.
        dock_type.refresh = lambda self: None
        dock_type.request = lambda self, path, body=None, raw=False, headers=None: server.answer(
            path, body, raw, headers
        )
        # The dialog after a decision waits for a person.
        dock_type.submission_complete = lambda self, title, text, offer_next=True: completed.append(
            (title, text)
        )
        namespace["start"]()
        return namespace

    def shot(name):
        if shots:
            settle(0.4)
            slicer.util.mainWindow().grab().save(str(Path(shots) / f"slicer-{name}.png"))

    def said():
        return dock.history.toPlainText()

    def reads():
        return [route for method, route in server.calls if method == "GET"]

    def sent():
        return [route for method, route in server.calls if method == "POST"]

    def ask(text):
        """Send a prompt as a person does and wait for what the answer does."""
        dock.prompt.setPlainText(text)
        dock.send_button.click()
        for _ in range(40):
            settle()
            if not (dock.future or dock.job_id):
                break
        settle(0.5)
        return set(server.prompts[-1]["context"]["viewer_actions"])

    session = Path(tempfile.mkdtemp(prefix="monailabel-annotation-mode-")) / "session.json"
    settings = {"url": "http://127.0.0.1:9", "project_id": "disposable", "mode": "annotation"}
    session.write_text(json.dumps(settings))
    os.environ["MONAILABEL_VIEWER_SESSION"] = str(session)
    namespace = load()
    dock = slicer.monailabelAssistant
    main = slicer.util.mainWindow()
    main.show()
    modules = slicer.util.findChild(main, "PanelDockWidget")

    # The sample as a manager's panel holds it once it is open: its second revision, which
    # a reviewer returned.
    dock.project = {"id": "disposable", "labels": LABELS, "defaults": {}}
    dock.asset = {
        "id": "sample",
        "project_id": "disposable",
        "revision": 2,
        "annotation_id": "a2",
        "spatial_shape": SHAPE,
        "affine": np.eye(4).tolist(),
    }
    image = np.zeros(SHAPE, np.float32)
    image[4:28, 4:24, 2:10] = 120
    dock.volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "sample")
    slicer.util.updateVolumeFromArray(dock.volume, image.transpose(2, 1, 0))
    dock.volume.CreateDefaultDisplayNodes()
    dock.segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "sample mask")
    dock.segmentation.CreateDefaultDisplayNodes()
    dock.segmentation.SetReferenceImageGeometryParameterFromVolumeNode(dock.volume)
    dock.sync_labels(dock.segmentation)
    mask = np.zeros(SHAPE, np.uint8)
    mask[8:20, 8:18, 3:8] = 1
    dock.apply_mask(mask)
    dock.editor.setSegmentationNode(dock.segmentation)
    dock.editor.setSourceVolumeNode(dock.volume)
    slicer.util.setSliceViewerLayers(background=dock.volume)
    slicer.util.resetSliceViews()
    dock.context["asset_id"] = "sample"
    dock.can_annotate = dock.can_review = True
    dock.decision = dict(RETURNED)
    dock.sample_name.setText("sample · revision 2")
    dock.set_busy(False)
    namespace["review_aids"].opened(dock)
    settle(2)

    # An annotation session: what annotating needs is on the panel.
    deciding = (dock.review_comment, dock.good_button, dock.bad_button)
    moving = (dock.good_next_button, dock.bad_next_button)
    assert not dock.review_mode
    for control in (dock.save_button, dock.save_next_button, dock.next_button):
        assert control.visible and control.enabled, control.text
    # Nothing of review is: no decision, no comment, and neither way in to the review aids.
    assert not any(control.visible for control in (*deciding, *moving))
    assert dock.aids is None
    for name in AIDS:
        assert slicer.util.findChildren(main, name=name) == [], name
    assert len(main.tabifiedDockWidgets(modules)) == 0
    dock.sample_options.setChecked(True)
    settle()
    offered = [button.text for button in dock.sample_panel.findChildren(qt.QPushButton)]
    assert dock.sample_panel.visible and offered and "Review aids and pins" not in offered, offered
    dock.sample_options.setChecked(False)
    # Nothing was read for them either, not even the number of open pins.
    assert server.calls == [], server.calls
    shot("annotation-mode-panel")

    # The keys of a decision do nothing, from their shortcuts and from the keyboard.
    for name in ("accept", "request_changes"):
        dock.key_shortcuts[name].activated.emit()
        settle(0.5)
    try:
        keyboard = Keyboard()
    except OSError:
        keyboard = None
        print("SLICER_ANNOTATION_MODE_KEY_PRESSES_SKIPPED_WITHOUT_XTEST", flush=True)
    view = slicer.app.layoutManager().sliceWidget("Red").sliceView().VTKWidget()
    if keyboard:
        keyboard.focus(main)
        view.setFocus()
        settle()
        assert qt.QApplication.focusWidget() is view
        for key in ("g", "r"):
            keyboard.chord(key)
    assert server.calls == [] and completed == [] and dock.decision == RETURNED

    # The chat is not offered a review. An answer that asks for one all the same is refused
    # in the conversation, and nothing is recorded.
    actions = ask("Accept this segmentation")
    assert "submit" in actions and "review_annotation" not in actions, actions
    assert said().rstrip().endswith(REFUSED), said()[-400:]
    assert sent() == ["/api/projects/disposable/assistant"] and reads() == [], server.calls
    assert server.accepted == [] and server.decisions == [RETURNED] and completed == []
    assert dock.decision == RETURNED and dock.asset["revision"] == 2
    np.testing.assert_array_equal(dock.current_mask(), mask)
    print("SLICER_ANNOTATION_SESSION_SHOWS_NOTHING_OF_REVIEW_OK", flush=True)

    # The same sample in a review session of the same account. A session keeps the mode it
    # was opened with, so the panel is told here, and the bridge is loaded again as an
    # update in place does: that builds what a review session has.
    dock.review_mode = True
    updated = load()
    assert slicer.monailabelAssistant is dock and type(dock) is updated["AnnotationDock"]
    dock.set_busy(False)
    updated["review_aids"].opened(dock)
    settle(2)
    assert not dock.save_button.visible and not dock.save_next_button.visible
    for control in (*deciding, *moving, dock.next_button):
        assert control.visible and control.enabled, control.objectName
    # The review aids have their way in below the name of the sample, with its open pin.
    assert dock.aids_button.visible and dock.aids_button.text == "Review aids · 1 open pin"
    assert dock.sample_name.y < dock.aids_button.y < dock.review_comment.y
    for name in AIDS:
        assert len(slicer.util.findChildren(main, name=name)) == 1, name
    beside = [widget.objectName for widget in main.tabifiedDockWidgets(modules)]
    assert beside == ["MONAILabelReviewAidsDock"] and not dock.aids_dock.visible, beside
    offered = [button.text for button in dock.sample_panel.findChildren(qt.QPushButton)]
    assert "Review aids and pins" in offered, offered
    # Only the number of open pins was read for them.
    assert reads() == ["/api/assets/sample/pins"], server.calls
    shot("review-mode-panel")

    # The chat is offered the review, and its answer is the reviewer's decision.
    actions = ask("Accept this segmentation")
    assert "review_annotation" in actions and "submit" not in actions, actions
    ((payload, review),) = server.accepted
    np.testing.assert_array_equal(np.frombuffer(payload, np.uint8).reshape(SHAPE), mask)
    assert review["decision_id"] == "d1" and review["comment"] == "From the chat", review
    assert completed == [("Review submitted", "Review saved: Good · revision 2.")]
    assert dock.decision == server.decisions[-1] and said().count(REFUSED) == 1

    # And the keys of a decision act, with the comment that was typed.
    dock.review_comment.setText("Lower pole again")
    if keyboard:
        view.setFocus()
        settle()
        keyboard.chord("r")
    else:
        dock.key_shortcuts["request_changes"].activated.emit()
    for _ in range(20):
        settle()
        if len(completed) == 2:
            break
    assert [decision["verdict"] for decision in server.decisions] == [
        "changes_requested",
        "accepted",
        "changes_requested",
    ], server.decisions
    assert server.decisions[-1]["comment"] == "Lower pole again"
    assert completed[1:] == [
        (
            "Review submitted",
            "Review saved: Needs changes · revision 2. "
            "Segmentation edits are not included in this decision.",
        )
    ]
    assert dock.review_comment.text == ""
    print("SLICER_REVIEW_SESSION_OF_THE_SAME_SAMPLE_HAS_ALL_OF_REVIEW_OK", flush=True)


try:
    run()
    slicer.util.exit(0)
except Exception:
    import traceback

    traceback.print_exc()
    slicer.util.exit(1)
