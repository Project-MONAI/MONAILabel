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

Opens the review aids of a review session over answers that are written here, and checks
in the scene and in the rendered slice view what they show: the dock beside the module
panel, the jumps, a comparison as an outline that no editor lists or changes, a place
chosen with the mouse of the X display, and an update in place. At the end the panel is
an annotation session that an earlier release gave the aids: the update takes them away.
The mouse needs an X11 display with XTEST. Set MONAILABEL_TEST_SCREENSHOTS to a directory
to keep pictures of the steps.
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
import vtk
from vtk.util.numpy_support import vtk_to_numpy

SHAPE = [96, 80, 24]
LABELS = [
    {"id": 0, "name": "Background", "color": "#000000"},
    {"id": 1, "name": "Spleen", "color": "#9d6ca2"},
    {"id": 2, "name": "Liver", "color": "#dd8265"},
]
ROLE = "Your project role does not allow this action."


class Mouse:
    """Move and press the pointer as the X server reports a mouse."""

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

    def button(self, down):
        self.xtest.XTestFakeButtonEvent(self.display, 1, 1 if down else 0, 0)
        self.x11.XSync(self.display, 0)
        settle(0.06)

    def click(self, x, y):
        self.move(x, y)
        settle(0.15)
        self.button(True)
        self.button(False)
        settle()

    def drag(self, places):
        self.move(*places[0])
        settle(0.15)
        self.button(True)
        for place in places[1:]:
            self.move(*place)
        self.button(False)
        settle()

    def key(self, name):
        code = self.x11.XKeysymToKeycode(self.display, self.x11.XStringToKeysym(name.encode()))
        assert code, name
        self.xtest.XTestFakeKeyEvent(self.display, code, 1, 0)
        self.xtest.XTestFakeKeyEvent(self.display, code, 0, 0)
        self.x11.XSync(self.display, 0)
        settle()


def settle(seconds=0.25):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        slicer.app.processEvents()
        time.sleep(0.01)


def refusal(status, message):
    error = RuntimeError(message)
    error.status = status
    return error


def differences(mask, other, names):
    """What the server says about two label maps: counts for each label and changed slices."""
    labels, places = [], []
    for label, name in names.items():
        added, removed = (mask == label) & (other != label), (mask != label) & (other == label)
        labels.append(
            {
                "label_id": label,
                "name": name,
                "added": int(added.sum()),
                "removed": int(removed.sum()),
            }
        )
    for k in range(mask.shape[2]):
        for label in names:
            added = (mask[:, :, k] == label) & (other[:, :, k] != label)
            removed = (mask[:, :, k] != label) & (other[:, :, k] == label)
            voxels = np.argwhere(added | removed)
            if len(voxels):
                i, j = voxels[len(voxels) // 2]
                places.append(
                    {
                        "label_id": label,
                        "added": int(added.sum()),
                        "removed": int(removed.sum()),
                        "position": [int(i), int(j), k],
                        "axis": 2,
                        "index": k,
                    }
                )
    return labels, places


class Server:
    """The answers of a server about one sample that was submitted twice."""

    def __init__(self, earlier, edited, model):
        self.calls, self.pins, self.added, self.resolved, self.submitted = [], [], [], [], []
        self.revision, self.annotation, self.polls, self.compared = 1, "a1", 0, []
        self.edited, self.refuse, self.decisions = edited, {}, []
        names = {label["id"]: label["name"] for label in LABELS if label["id"]}
        labels, places = differences(edited, earlier, names)
        self.changes = {
            "a1": {"annotation_id": "a1", "revision": 1, "against": None, "labels": []},
            "a2": {
                "annotation_id": "a2",
                "revision": 2,
                "against": {
                    "kind": "annotation",
                    "annotation_id": "a1",
                    "revision": 1,
                    "mask": "/api/annotations/a1/mask.bin",
                },
                "labels": labels,
                "places": places,
            },
            "a3": {
                "annotation_id": "a3",
                "revision": 3,
                "against": {
                    "kind": "annotation",
                    "annotation_id": "a2",
                    "revision": 2,
                    "mask": "/api/annotations/a2/mask.bin",
                },
                "labels": [dict(item, added=0, removed=0) for item in labels],
            },
        }
        self.files = {
            "/api/annotations/a1/mask.bin": earlier.tobytes(),
            "/api/annotations/a2/mask.bin": edited.tobytes(),
        }
        self.models = {}
        for identifier, name in (("p-origin", "VISTA3D"), ("p-made", "U-Net v3")):
            self.files[f"/api/proposals/{identifier}/model-mask.bin"] = model.tobytes()
            labels, places = differences(edited, model, {1: names[1]})
            entry = {
                "proposal_id": identifier,
                "models": [{"id": "m-" + name, "name": name}],
                "label_ids": [1],
                "scope": "full",
                "slice": None,
                "region": None,
                "base_revision": 0 if identifier == "p-origin" else 2,
                "created_at": "2026-03-04T10:15:00Z",
                "mask": f"/api/proposals/{identifier}/model-mask.bin",
            }
            self.models[identifier] = (entry, labels, places)
        self.predictions = []

    def answer(self, path, body, raw, headers):
        route, _, query = path.partition("?")
        self.calls.append(("GET" if body is None else "POST", path))
        for fragment, error in self.refuse.items():
            if fragment in path:
                raise error
        if raw and route in self.files:
            return self.files[route]
        asset = {"asset_id": "sample", "revision": self.revision, "annotation_id": self.annotation}
        if route.endswith("/changes"):
            found = dict(self.changes[route.split("/")[3]])
            if query:
                entry, labels, places = self.models[query.removeprefix("against_proposal=")]
                found |= {"against": entry | {"kind": "proposal"}, "labels": labels}
                found["places"] = places
            return {"unit": "voxels", "places": [], "omitted": 0} | found
        if route.endswith("/model-masks") and body is None:
            return asset | {
                "origin": self.models["p-origin"][0],
                "predictions": [self.models[key][0] for key in self.predictions],
                "models": [
                    {"id": "m-U-Net v3".replace(" ", "-"), "name": "U-Net v3", "label_ids": [1]}
                ],
            }
        if route.endswith("/model-masks"):
            if body["base_revision"] != self.revision:
                raise refusal(409, "The annotation changed. Reload before comparing.")
            self.compared.append(body)
            return {"id": "job", "kind": "model_comparison", "status": "queued", "progress": 0}
        if route == "/api/jobs/job":
            self.polls += 1
            job = {"id": "job", "kind": "model_comparison", "status": "running", "progress": 0.5}
            if self.polls < 3:
                return job
            self.predictions = ["p-made"]
            return job | {"status": "succeeded", "progress": 1, "result": {"proposal_id": "p-made"}}
        if route.endswith("/coverage"):
            return asset | {
                "recordable": True,
                "structures": [
                    {
                        "label_id": 1,
                        "name": "Spleen",
                        "state": "present",
                        "count": 1,
                        "position": None,
                    },
                    {"label_id": 2, "name": "Liver", "state": "uninspected", "count": 0},
                ],
            }
        if route.endswith("/resolve-pin"):
            self.resolved.append(route.split("/")[5])
            self.pins = [pin for pin in self.pins if pin["id"] != self.resolved[-1]]
            return {}
        if route.endswith("/pins"):
            if body is not None:
                if body["base_revision"] != self.revision:
                    raise refusal(409, "The source revision changed. Reload before commenting.")
                self.added.append(body)
                self.pins.append(
                    body
                    | {
                        "id": f"pin-{len(self.added)}",
                        "author": "reader",
                        "can_resolve": True,
                        "current": True,
                    }
                )
            return list(self.pins)
        if route.endswith("/inspections"):
            edit = json.loads(headers["X-Edit"])
            self.submitted.append((body, edit))
            self.revision, self.annotation = 3, "a3"
            if edit.get("accept"):
                # Accepting records Good for the revision that the corrections made.
                self.decisions.append(
                    {
                        "id": "d1",
                        "annotation_id": "a3",
                        "verdict": "accepted",
                        "comment": edit["comment"],
                    }
                )
            return {"id": "a3", "revision": 3}
        if route.endswith("/decisions"):
            return list(self.decisions)
        raise refusal(404, "Not found: " + path)


def lines(widget):
    return [widget.item(index).text() for index in range(widget.count)]


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its launch call, which each load makes below.
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    code = compile(module, str(bridge), "exec")
    shots = os.environ.get("MONAILABEL_TEST_SCREENSHOTS")
    completed = []

    earlier = np.zeros(SHAPE, np.uint8)
    earlier[30:46, 20:40, 8:12] = 1
    edited = np.zeros(SHAPE, np.uint8)
    edited[30:50, 20:40, 8:14] = 1
    edited[60:70, 50:60, 10:12] = 2
    model = np.zeros(SHAPE, np.uint8)
    model[26:50, 24:44, 8:14] = 1
    model[60:70, 50:60, 10:12] = 2
    server = Server(earlier, edited, model)

    def load():
        namespace = {"__file__": str(bridge)}
        exec(code, namespace)
        dock_type = namespace["AnnotationDock"]
        # No server: the project is set below, and the answers above stand for its routes.
        dock_type.refresh = lambda self: None
        dock_type.request = lambda self, path, body=None, raw=False, headers=None: server.answer(
            path, body, raw, headers
        )
        # The dialog after a submission waits for a person.
        dock_type.submission_complete = lambda self, title, text, offer_next=True: completed.append(
            (title, text)
        )
        namespace["start"]()
        return namespace

    def shot(name):
        if shots:
            settle(0.4)
            slicer.util.mainWindow().grab().save(str(Path(shots) / f"slicer-aids-{name}.png"))

    session = Path(tempfile.mkdtemp(prefix="monailabel-aids-")) / "session.json"
    settings = {"url": "http://127.0.0.1:9", "project_id": "disposable", "mode": "review"}
    session.write_text(json.dumps(settings))
    os.environ["MONAILABEL_VIEWER_SESSION"] = str(session)
    namespace = load()
    aids = namespace["review_aids"]
    dock = slicer.monailabelAssistant
    main = slicer.util.mainWindow()
    main.show()
    layout = slicer.app.layoutManager()
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)

    # An open sample that a reviewer may correct: its first submitted revision, without
    # pins and without a decision.
    dock.project = {"labels": LABELS, "defaults": {}}
    dock.asset = {
        "id": "sample",
        "project_id": "disposable",
        "revision": 1,
        "annotation_id": "a1",
        "spatial_shape": SHAPE,
        "affine": np.eye(4).tolist(),
    }
    image = np.zeros(SHAPE, np.float32)
    image[20:76, 10:70, 4:20] = 120
    dock.volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "sample")
    slicer.util.updateVolumeFromArray(dock.volume, image.transpose(2, 1, 0))
    dock.volume.CreateDefaultDisplayNodes()
    dock.segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "sample mask")
    dock.segmentation.CreateDefaultDisplayNodes()
    dock.segmentation.SetReferenceImageGeometryParameterFromVolumeNode(dock.volume)
    dock.sync_labels(dock.segmentation)
    dock.apply_mask(edited)
    dock.editor.setSegmentationNode(dock.segmentation)
    dock.editor.setSourceVolumeNode(dock.volume)
    slicer.util.setSliceViewerLayers(background=dock.volume)
    slicer.util.resetSliceViews()
    dock.context["asset_id"] = "sample"
    assert dock.review_mode
    dock.can_annotate, dock.can_review, dock.decision = False, True, None
    dock.set_busy(False)
    aids.opened(dock)
    red = layout.sliceWidget("Red")
    view = red.sliceView()
    settle(1.5)
    slicer.util.resetSliceViews()
    settle(0.5)

    def away(place):
        """How far each slice view is from showing a point, along its own normal."""
        distances = []
        for name in ("Yellow", "Green", "Red"):
            plane = slicer.util.arrayFromVTKMatrix(
                layout.sliceWidget(name).mrmlSliceNode().GetSliceToRAS()
            )
            distances.append(
                abs(float((np.asarray(place, dtype=float) - plane[:3, 3]) @ plane[:3, 2]))
            )
        return distances

    def offset():
        return round(red.sliceLogic().GetSliceOffset(), 3)

    def gets():
        return [path for method, path in server.calls if method == "GET"]

    def posts():
        return [path for method, path in server.calls if method == "POST"]

    # A reviewer has the way in below the name of the sample. Until it is used the dock is
    # put away, and only the number of open pins was asked for.
    assert server.calls == [("GET", "/api/assets/sample/pins")], server.calls
    assert dock.aids_button.visible and dock.aids_button.text == "Review aids"
    assert dock.aids_button.y > dock.sample_name.y and not dock.aids_dock.visible
    # The decision of a review session is below, with its comment.
    for control in (dock.review_comment, dock.good_button, dock.bad_button):
        assert control.visible and control.enabled
    assert not dock.save_button.visible
    modules = slicer.util.findChild(main, "PanelDockWidget")
    beside = [widget.objectName for widget in main.tabifiedDockWidgets(modules)]
    assert beside == ["MONAILabelReviewAidsDock"], beside
    assert dock.aids_dock.windowTitle == "MONAI Label · Review aids"
    assert main.dockWidgetArea(dock.aids_dock) == qt.Qt.LeftDockWidgetArea
    crosshair = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
    assert crosshair.GetCrosshairMode() == crosshair.NoCrosshair
    shot("nothing-new")

    # The second revision has an earlier one, and two colleagues left pins.
    server.revision, server.annotation = 2, "a2"
    server.pins = [
        {
            "id": "pin-a",
            "position": [40, 30, 9],
            "label_id": 1,
            "message": "Check the <b>lower</b> pole.",
            "help_requested": True,
            "author": "alice",
            "can_resolve": False,
            "current": False,
        },
        {
            "id": "pin-b",
            "position": [64, 54, 11],
            "label_id": None,
            "message": "Is this liver?",
            "help_requested": False,
            "author": "bob",
            "can_resolve": True,
            "current": True,
        },
    ]
    dock.asset.update(revision=2, annotation_id="a2")
    settle(1)
    assert dock.aids_button.visible and dock.aids_button.text == "Review aids · 2 open pins"
    assert not dock.aids_dock.visible and len(server.calls) == 2
    shot("way-in")
    print("SLICER_REVIEW_AIDS_STAY_OUT_OF_THE_WAY_OK", flush=True)

    # The way in shows the dock in front of the module panel and reads the four answers.
    dock.aids_button.click()
    settle(1.5)
    assert dock.aids_dock.visible and dock.aids_visible and dock.aids_button.checked
    assert not dock.aids_dock.visibleRegion().isEmpty() and modules.visibleRegion().isEmpty()
    assert gets()[2:] == [
        "/api/annotations/a2/changes",
        "/api/assets/sample/model-masks",
        "/api/assets/sample/coverage",
        "/api/assets/sample/pins",
    ], gets()
    assert posts() == []
    tabs = [dock.aids_tabs.tabText(index) for index in range(dock.aids_tabs.count)]
    assert tabs == ["What changed", "Model", "Labels", "Pins (2)"], tabs
    assert dock.aids_changes.text.splitlines() == [
        "Since revision 1:",
        "Spleen: 1,120 voxels added, 0 removed",
        "Liver: 200 voxels added, 0 removed",
    ], dock.aids_changes.text
    changed = lines(dock.aids_places)
    assert changed[0] == "K 8 · Spleen +80 −0" and changed[-1] == "K 13 · Spleen +400 −0", changed
    assert dock.aids_earlier.text == "Show revision 1" and not dock.aids_earlier.checked
    assert lines(dock.aids_structures) == ["Spleen · Present", "Liver · Uninspected"]
    assert lines(dock.aids_pins) == [
        "Help requested · Check the <b>lower</b> pole. — alice · I 40, J 30, K 9 · Spleen "
        "· earlier revision",
        "Is this liver? — bob · I 64, J 54, K 11",
    ], lines(dock.aids_pins)
    # Reading moved nothing and shows no comparison.
    assert crosshair.GetCrosshairMode() == crosshair.NoCrosshair
    assert slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLSegmentationNode") == 1
    shot("what-changed")

    # A changed slice is shown in the three views, with Slicer's crosshair on the place.
    place = server.changes["a2"]["places"][len(changed) - 1]["position"]
    assert place == [40, 20, 13] and min(away(place)) >= 1, away(place)
    dock.aids_places.setCurrentRow(len(changed) - 1)
    settle()
    assert max(away(place)) < 0.01 and offset() == 13, away(place)
    assert list(crosshair.GetCrosshairRAS()) == [float(value) for value in place]
    assert crosshair.GetCrosshairMode() == crosshair.ShowBasic
    assert dock.aids_status.text == "Showing I {}, J {}, K {}.".format(*place)
    shot("changed-slice")

    try:
        mouse = Mouse()
    except OSError:
        print("SLICER_REVIEW_AIDS_MOUSE_SKIPPED_WITHOUT_XTEST", flush=True)
        return
    mouse.focus(main)

    def row_place(widget, index):
        widget.scrollToItem(widget.item(index))
        settle()
        centre = widget.visualItemRect(widget.item(index)).center()
        spot = widget.viewport().mapToGlobal(centre)
        return spot.x(), spot.y()

    # A click on the row that is selected goes back to its slice, also when it is zoomed away.
    red.sliceLogic().SetSliceOffset(3)
    node = red.mrmlSliceNode()
    node.SetXYZOrigin(400, 0, 0)
    node.UpdateMatrices()
    settle()
    assert offset() == 3 and not aids.inside(node, [float(value) for value in place])
    mouse.click(*row_place(dock.aids_places, len(changed) - 1))
    assert max(away(place)) < 0.01 and offset() == 13, away(place)
    assert aids.inside(node, [float(value) for value in place])
    # Another row is selected with the mouse, as a person does.
    mouse.click(*row_place(dock.aids_places, 0))
    assert offset() == 8 and dock.aids_places.currentRow == 0, offset()
    dock.aids_places.setCurrentRow(len(changed) - 1)
    slicer.util.resetSliceViews()
    red.sliceLogic().SetSliceOffset(13)
    settle()
    print("SLICER_REVIEW_AIDS_READ_AND_JUMP_OK", flush=True)

    def tinted(color):
        """How many pixels of the red slice view have about this color."""
        view.forceRender()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(view.renderWindow())
        grab.Update()
        picture = grab.GetOutput()
        values = vtk_to_numpy(picture.GetPointData().GetScalars())[:, :3].astype(int)
        return int((np.abs(values - np.asarray(color) * 255).sum(axis=1) < 80).sum())

    def comparisons():
        return [
            node
            for node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
            if node.GetAttribute("MONAILabel.Comparison")
        ]

    def held(node):
        """The voxels of each segment of a node, in the order of the source grid."""
        segments = node.GetSegmentation()
        names = [segments.GetNthSegmentID(index) for index in range(segments.GetNumberOfSegments())]
        return {
            name: slicer.util.arrayFromSegmentBinaryLabelmap(node, name, dock.volume)
            .transpose(2, 1, 0)
            .copy()
            for name in names
        }

    def said(since):
        """What Slicer wrote to its message log after a number of entries."""
        log = slicer.app.errorLogModel()
        return [log.logEntryDescription(row) for row in range(since, log.logEntryCount())]

    def selectable():
        """The segmentations that Slicer's selectors of the Segment Editor offer."""
        offered = []
        for selector in slicer.util.findChildren(dock.editor, className="qMRMLNodeComboBox"):
            offered += [selector.nodeFromIndex(index) for index in range(selector.nodeCount())]
        return [node for node in offered if node and node.IsA("vtkMRMLSegmentationNode")]

    # The earlier revision is drawn beside the mask as an outline in one color.
    plain = tinted(aids.EARLIER)
    # Nothing in the view has its color, also not the crosshair on the place that is shown.
    assert plain == 0 and crosshair.GetCrosshairMode() == crosshair.ShowBasic
    heard = slicer.app.errorLogModel().logEntryCount()
    dock.aids_earlier.click()
    settle(1.5)
    (overlay,) = comparisons()
    assert overlay is dock.aids_overlay and overlay.GetName() == "Revision 1 · comparison"
    assert dock.aids_earlier.checked and dock.aids_button.text.endswith("· comparison shown")
    assert dock.aids_status.text == "Showing a read-only outline for comparison."
    display = overlay.GetDisplayNode()
    assert display.GetVisibility2DOutline() and not display.GetVisibility2DFill()
    assert not display.GetVisibility3D()
    # Only the labels that the earlier revision has are in it.
    assert list(held(overlay)) == ["1"]
    np.testing.assert_array_equal(held(overlay)["1"], (earlier == 1).astype(np.uint8))
    # Slice 13 has none of the earlier revision. Slice 10 has its outline.
    assert tinted(aids.EARLIER) == plain, (tinted(aids.EARLIER), plain)
    red.sliceLogic().SetSliceOffset(10)
    settle()
    outlined = tinted(aids.EARLIER)
    assert outlined > plain + 100, (outlined, plain)
    shot("earlier-revision")
    # No editor of Slicer offers it, and a saved scene does not hold it.
    assert overlay.GetHideFromEditors() and not overlay.GetSaveWithScene()
    offered = {node.GetID() for node in selectable()}
    assert offered == {dock.segmentation.GetID()}, offered
    assert dock.editor.segmentationNode().GetID() == dock.segmentation.GetID()
    # Slicer has nothing to report about a node that it does not list.
    about = [line for line in said(heard) if "comparison" in line or "ubject hierarchy" in line]
    assert about == [], about
    # What is edited and submitted is the person's own mask, with the comparison beside it.
    np.testing.assert_array_equal(dock.current_mask(), edited)
    comparison = held(overlay)

    def screen(i, j):
        """Where a voxel of the shown slice is on the display."""
        ras = [float(i), float(j), red.sliceLogic().GetSliceOffset(), 1.0]
        inverse = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Invert(red.mrmlSliceNode().GetXYToRAS(), inverse)
        x, y = inverse.MultiplyPoint(ras)[:2]
        spot = view.mapToGlobal(qt.QPoint(int(round(x)), view.height - 1 - int(round(y))))
        return spot.x(), spot.y()

    # Painting over the outline changes the mask, never the comparison.
    dock.editor_node.SetSelectedSegmentID("2")
    dock.editor.setActiveEffectByName("Paint")
    settle()
    mouse.drag([screen(34, 60), (screen(40, 60)), screen(46, 60)])
    painted = dock.current_mask()
    assert np.count_nonzero(painted == 2) > np.count_nonzero(edited == 2)
    for identifier, voxels in held(overlay).items():
        np.testing.assert_array_equal(voxels, comparison[identifier])
    assert tinted(aids.EARLIER) == outlined
    shot("painted-beside-comparison")
    # Switched off, it leaves the scene.
    dock.aids_earlier.click()
    settle()
    assert comparisons() == [] and dock.aids_overlay is None and not dock.aids_earlier.checked
    assert tinted(aids.EARLIER) == plain
    np.testing.assert_array_equal(dock.current_mask(), painted)
    print("SLICER_COMPARISON_IS_AN_OUTLINE_BESIDE_THE_MASK_OK", flush=True)

    # The model's mask is another outline, and one comparison is shown at a time.
    dock.aids_tabs.setCurrentIndex(1)
    assert [dock.aids_masks.itemText(i) for i in range(dock.aids_masks.count)] == [
        "Started from VISTA3D"
    ]
    cyan = tinted(aids.MODEL)
    assert cyan == 0
    dock.aids_earlier.click()
    settle(1)
    dock.aids_model_show.click()
    settle(1.5)
    (overlay,) = comparisons()
    assert overlay.GetName() == "VISTA3D · comparison" and dock.aids_model_show.checked
    assert not dock.aids_earlier.checked
    assert tinted(aids.MODEL) > cyan + 100, (tinted(aids.MODEL), cyan)
    assert tinted(aids.EARLIER) == plain, (tinted(aids.EARLIER), plain)
    # Its labels share one label map, and each segment is the voxels of its own label.
    for label, voxels in held(overlay).items():
        np.testing.assert_array_equal(voxels, (model == int(label)).astype(np.uint8))
    assert list(held(overlay)) == ["1", "2"]
    assert dock.aids_against.text.splitlines()[0] == "Against the model mask shown:"
    assert lines(dock.aids_model_places)[0].startswith("K 8 · Spleen +")
    shot("model-mask")
    # No model has run: opening, reading and showing only asked for what is stored.
    assert posts() == [] and dock.job_id is None

    # A model runs when the person asks for a comparison, and its mask is never applied.
    assert dock.aids_models.itemText(0) == "Choose a model…"
    dock.aids_compare.click()
    assert dock.aids_status.text == "Choose a model first." and posts() == []
    dock.aids_models.setCurrentIndex(1)
    dock.aids_compare.click()
    settle(0.5)
    assert server.compared == [{"model_id": "m-U-Net-v3", "base_revision": 2}], server.compared
    assert dock.job_id == "job" and dock.cancel_button.visible
    assert not dock.aids_compare.enabled and not dock.aids_pin_add.enabled
    for _ in range(40):
        settle(0.25)
        if dock.job_id is None and dock.aids_task is None:
            break
    settle(0.5)
    assert dock.job_id is None and not dock.cancel_button.visible
    (overlay,) = comparisons()
    assert overlay.GetAttribute("MONAILabel.Comparison") == "p-made"
    assert overlay.GetName() == "U-Net v3 · comparison"
    assert dock.aids_status.text == "Showing the comparison with U-Net v3."
    assert dock.aids_masks.count == 2 and dock.aids_masks.currentIndex == 1
    assert dock.aids_model_show.checked and dock.aids_compare.enabled
    assert dock.proposal_id is None and "Proposal applied" not in dock.history.toPlainText()
    np.testing.assert_array_equal(dock.current_mask(), painted)
    shot("model-comparison")
    dock.aids_model_show.click()
    settle()
    assert comparisons() == []
    print("SLICER_MODEL_IS_COMPARED_ONLY_WHEN_ASKED_AND_NEVER_APPLIED_OK", flush=True)

    # Pins: go to one, add one at a place that is clicked in a view, resolve what may be.
    dock.aids_tabs.setCurrentIndex(3)
    settle()
    assert not dock.aids_pin_go.enabled and not dock.aids_pin_resolve.enabled
    mouse.click(*row_place(dock.aids_pins, 0))
    assert dock.aids_pin_go.enabled and not dock.aids_pin_resolve.enabled
    dock.aids_pin_go.click()
    settle()
    assert max(away([40, 30, 9])) < 0.01 and offset() == 9, away([40, 30, 9])
    assert list(crosshair.GetCrosshairRAS()) == [40.0, 30.0, 9.0]
    red.sliceLogic().SetSliceOffset(11)
    settle()
    # The brush is in the hand. The click that chooses a place must not paint.
    assert dock.editor_node.GetActiveEffectName() == "Paint"
    dock.aids_pin_pick.click()
    settle()
    assert dock.aids_pin_pick.checked and dock.aids_pick is not None
    mouse.click(*screen(24, 62))
    assert dock.aids_pick is None and not dock.aids_pin_pick.checked
    assert dock.aids["place"] == [24, 62, 11], dock.aids["place"]
    assert dock.aids_pin_place.text == "Place: I 24, J 62, K 11"
    np.testing.assert_array_equal(dock.current_mask(), painted)
    # It waited for one click: the next one is the brush's again.
    mouse.click(*screen(24, 66))
    assert dock.aids["place"] == [24, 62, 11]
    repainted = dock.current_mask()
    assert repainted[24, 66, 11] == 2 and painted[24, 66, 11] == 0
    dock.editor.setActiveEffect(None)
    dock.aids_pin_add.click()
    assert dock.aids_status.text == "Write a comment or a question." and posts()[-1].endswith(
        "/model-masks"
    )
    dock.aids_pin_note.setText("Is this the adrenal?")
    dock.aids_pin_help.setChecked(True)
    dock.aids_pin_add.click()
    settle(1)
    assert server.added == [
        {
            "base_revision": 2,
            "position": [24, 62, 11],
            "label_id": None,
            "message": "Is this the adrenal?",
            "help_requested": True,
        }
    ], server.added
    assert dock.aids_status.text == "Pin added at I 24, J 62, K 11."
    assert dock.aids_pin_note.text == "" and not dock.aids_pin_help.checked
    assert dock.aids_tabs.tabText(3) == "Pins (3)" and dock.aids_button.text.endswith("3 open pins")
    assert lines(dock.aids_pins)[2] == (
        "Help requested · Is this the adrenal? — reader · I 24, J 62, K 11"
    )
    shot("pins")
    # Escape in a view stops waiting, and so does the button.
    for stop in (
        lambda: (view.VTKWidget().setFocus(), settle(), mouse.key("Escape")),
        dock.aids_pin_pick.click,
        lambda: (dock.aids_pin_pick.setFocus(), settle(), mouse.key("Escape")),
    ):
        dock.aids_pin_pick.click()
        settle()
        assert dock.aids_pick is not None
        stop()
        settle()
        assert dock.aids_pick is None and not dock.aids_pin_pick.checked
        assert dock.aids_status.text == "No place was chosen." and dock.aids["place"] is None
    # Without a clicked place the pin goes to the middle of the selected view.
    dock.aids_pin_note.setText("Middle")
    dock.aids_pin_add.click()
    settle(1)
    middle = aids.centre(dock)
    assert server.added[-1]["position"] == middle and middle[2] == 11, (server.added[-1], middle)
    mouse.click(*row_place(dock.aids_pins, 1))
    assert dock.aids_pin_resolve.enabled
    dock.aids_pin_resolve.click()
    settle(1)
    assert server.resolved == ["pin-b"] and dock.aids_status.text == "Pin resolved."
    assert len(lines(dock.aids_pins)) == 3 and dock.aids_tabs.tabText(3) == "Pins (3)"
    server.refuse["/pins"] = refusal(403, ROLE)
    dock.aids_pin_note.setText("Refused")
    dock.aids_pin_add.click()
    settle(1)
    assert dock.aids_status.text == ROLE and dock.aids_pin_note.text == "Refused"
    del server.refuse["/pins"]
    dock.aids_pin_note.clear()
    print("SLICER_PINS_ARE_PLACED_WITH_ONE_CLICK_AND_RESOLVED_OK", flush=True)

    # An update in place keeps the dock and its comparison, and its controls act once.
    dock.aids_tabs.setCurrentIndex(0)
    dock.aids_earlier.click()
    settle(1)
    dock.aids_pin_pick.click()
    settle()
    (overlay,) = comparisons()
    assert dock.aids_pick is not None
    updated = load()
    settle(1.5)
    assert slicer.monailabelAssistant is dock and type(dock) is updated["AnnotationDock"]
    aids = updated["review_aids"]
    assert dock.aids_pick is None and not dock.aids_pin_pick.checked
    mouse.click(*screen(24, 62))
    assert dock.aids["place"] is None
    assert len(slicer.util.findChildren(main, name="MONAILabelReviewAidsDock")) == 1
    assert len(slicer.util.findChildren(main, name="monailabel-aids-button")) == 1
    assert len(slicer.util.findChildren(main, name="monailabel-aids-show-button")) == 1
    assert comparisons() == [overlay] and dock.aids_earlier.checked and dock.aids_dock.visible
    # What it shows was read again by the release that runs now.
    assert gets()[-4:] == [
        "/api/annotations/a2/changes",
        "/api/assets/sample/model-masks",
        "/api/assets/sample/coverage",
        "/api/assets/sample/pins",
    ], gets()[-6:]
    count = len(server.calls)
    dock.aids_refresh.click()
    settle(1)
    assert len(server.calls) == count + 4, server.calls[count:]
    dock.aids_earlier.click()
    settle()
    assert comparisons() == [] and not dock.aids_earlier.checked
    print("SLICER_REVIEW_AIDS_SURVIVE_AN_UPDATE_IN_PLACE_OK", flush=True)

    # Coverage answers go with the acceptance of the mask that is in the viewer.
    dock.aids_tabs.setCurrentIndex(2)
    dock.aids_earlier.click()
    settle(1)
    assert len(comparisons()) == 1
    assert dock.aids_coverage.visible and dock.aids_coverage.text == "Accept with coverage"
    assert not dock.aids_coverage.enabled and not dock.aids_answer.enabled
    mouse.click(*row_place(dock.aids_structures, 0))
    assert dock.aids_answer.enabled
    dock.aids_structure_go.click()
    settle()
    assert dock.aids_status.text == "Showing I 39, J 39, K 8.", dock.aids_status.text
    dock.aids_answer.setCurrentIndex(1)
    assert lines(dock.aids_structures)[0] == "Spleen · Present · your answer: Present"
    assert dock.aids_coverage.enabled and dock.aids_structures.currentRow == 0
    dock.aids_structures.setCurrentRow(1)
    dock.aids_answer.setCurrentIndex(2)
    dock.aids_coverage.click()
    assert dock.aids_status.text == "Liver is marked absent, but the mask still has it."
    assert server.submitted == []
    dock.aids_answer.setCurrentIndex(3)
    assert dock.aids_status.text == ""
    dock.review_comment.setText("Lower pole checked")
    shot("coverage")
    dock.aids_coverage.click()
    settle(1.5)
    ((payload, edit),) = server.submitted
    # The two brush strokes above are the edits of this sample, kept through the update.
    assert edit.pop("edits") == 2 and edit.pop("active_seconds") > 0, edit
    # It accepts the mask and names the decision the reviewer saw: none was made before.
    assert edit == {
        "base_revision": 2,
        "present": [1],
        "absent": [],
        "uncertain": [2],
        "accept": True,
        "decision_id": None,
        "comment": "Lower pole checked",
    }, edit
    # The comparison that is shown is not in what was accepted.
    np.testing.assert_array_equal(np.frombuffer(payload, np.uint8).reshape(SHAPE), repainted)
    assert completed == [("Review submitted", "Review saved: Good · revision 3.")]
    assert dock.asset["revision"] == 3
    assert dock.decision == server.decisions[0] and dock.review_comment.text == ""
    # It belonged to the revision that was left.
    assert comparisons() == [] and dock.aids["answers"] == {}
    assert dock.aids_changes.text == "Since revision 2: nothing differs.", dock.aids_changes.text
    shot("accepted")
    print("SLICER_COVERAGE_IS_ACCEPTED_WITH_THE_VIEWERS_OWN_MASK_OK", flush=True)

    # An annotation session shows nothing of review. A panel that an earlier release gave
    # the aids loses them when the bridge is updated in place, with what they showed.
    dock.aids_earlier.click()
    settle(1)
    assert len(comparisons()) == 1 and dock.aids_dock.visible
    dock.review_mode, dock.can_annotate = False, True
    count = len(server.calls)
    updated = load()
    settle(1.5)
    assert slicer.monailabelAssistant is dock and type(dock) is updated["AnnotationDock"]
    assert dock.aids is None and comparisons() == [] and dock.aids_overlay is None
    for name in (
        "MONAILabelReviewAidsDock",
        "monailabel-aids-button",
        "monailabel-aids-show-button",
    ):
        assert slicer.util.findChildren(main, name=name) == [], name
    assert dock.aids_dock is None and dock.aids_button is None and dock.aids_show_button is None
    assert crosshair.GetCrosshairMode() == crosshair.NoCrosshair
    # The module panel has its place to itself again, and the timer reads nothing for them.
    assert len(main.tabifiedDockWidgets(modules)) == 0 and not modules.visibleRegion().isEmpty()
    dock.set_busy(False)
    settle(1.5)
    assert len(server.calls) == count, server.calls[count:]
    for control in (dock.review_comment, dock.good_button, dock.bad_button):
        assert not control.visible
    assert dock.save_button.visible and dock.save_button.enabled
    np.testing.assert_array_equal(dock.current_mask(), repainted)
    # The panel kept no name for a control that went with the dock, so the next update in
    # place has none of them to connect.
    assert [name for name in vars(dock) if name.startswith("aids") and getattr(dock, name)] == []
    load()
    settle(1)
    assert slicer.monailabelAssistant is dock and dock.aids is None and dock.aids_dock is None
    assert len(server.calls) == count, server.calls[count:]
    shot("annotation-session")
    print("SLICER_UPDATE_IN_PLACE_TAKES_THE_AIDS_FROM_AN_ANNOTATION_SESSION_OK", flush=True)


try:
    run()
    slicer.util.exit(0)
except Exception:
    import traceback

    traceback.print_exc()
    slicer.util.exit(1)
