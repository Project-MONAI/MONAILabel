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

Draws scribbles and a lasso in a slice view with the mouse of the X display, edits them
with Slicer's own markups handles and checks what the panel would send for them. The
mouse needs an X11 display with XTEST. Set MONAILABEL_TEST_SCREENSHOTS to a directory
to keep pictures of the steps.
"""

import ast
import ctypes
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import qt
import slicer
import vtk

SHAPE = [96, 80, 24]
STROKES = ("positive_scribble", "negative_scribble", "lasso")
NNINTERACTIVE = {
    "id": "nninteractive",
    "name": "nnInteractive",
    "interaction": {
        "inputs": {
            "positive_point": "volume",
            "negative_point": "volume",
            "box": "slice",
            "positive_scribble": "slice",
            "negative_scribble": "slice",
            "lasso": "slice",
        },
        "output_scopes": ["current_slice", "full"],
    },
}
SAM = {
    "id": "sam",
    "name": "SAM 2.1",
    "interaction": {
        "inputs": {"positive_point": "slice", "negative_point": "slice", "box": "slice"},
        "output_scopes": ["current_slice"],
    },
}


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


def whole(dock):
    """Update is as wide as its label needs, inside the panel."""
    update = dock.update_hints
    fits = update.x + update.width <= dock.hint_panel.width
    return fits and update.width == update.sizeHint.width()


def below(dock):
    """Update is under the row of the prompt tools instead of at its end."""
    box = dock.hint_buttons["box"]
    return dock.update_hints.y >= box.y + box.height


def tool_row(dock):
    rows = dock.hint_panel.layout()
    rows = [rows.itemAt(index).layout() for index in range(rows.count())]
    return next(row for row in rows if row and row.indexOf(dock.hint_buttons["box"]) >= 0)


def last_in_row(dock):
    """What the row of the prompt tools ends with on screen."""
    row = tool_row(dock)
    widgets = [row.itemAt(index).widget() for index in range(row.count())]
    return [widget for widget in widgets if widget and widget.visible][-1]


def placed(dock):
    update = dock.update_hints
    return update.x, update.y, update.width, update.sizeHint.width(), dock.hint_panel.width


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its launch call, which each load makes below.
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    code = compile(module, str(bridge), "exec")
    sent = []
    shots = os.environ.get("MONAILABEL_TEST_SCREENSHOTS")

    def load():
        namespace = {"__file__": str(bridge)}
        exec(code, namespace)
        dock_type = namespace["AnnotationDock"]
        # No server: a request is kept instead of sent, and nothing answers it.
        dock_type.refresh = lambda self: None
        dock_type.request = lambda self, path, body=None, raw=False, headers=None: sent.append(
            (path, body)
        )
        dock_type.run = lambda self, work, callback: work()
        namespace["start"]()
        return namespace

    def shot(name):
        if shots:
            settle(0.4)
            slicer.util.mainWindow().grab().save(str(Path(shots) / f"slicer-strokes-{name}.png"))

    session = Path(tempfile.mkdtemp(prefix="monailabel-strokes-")) / "session.json"
    session.write_text(json.dumps({"url": "http://127.0.0.1:9", "project_id": "disposable"}))
    os.environ["MONAILABEL_VIEWER_SESSION"] = str(session)
    namespace = load()
    hints, strokes = namespace["spatial_hints"], namespace["stroke_hints"]
    dock = slicer.monailabelAssistant
    dock.timer.stop()
    main = slicer.util.mainWindow()
    main.show()
    layout = slicer.app.layoutManager()
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    slicer.util.findChild(main, "PanelDockWidget").hide()

    # An open sample that a manager may annotate: a bright block in a dark volume.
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
        "spatial_shape": SHAPE,
        "affine": np.eye(4).tolist(),
    }
    image = np.zeros(SHAPE, np.float32)
    image[30:66, 20:60, 6:18] = 200
    dock.volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "sample")
    slicer.util.updateVolumeFromArray(dock.volume, image.transpose(2, 1, 0))
    dock.volume.CreateDefaultDisplayNodes()
    dock.segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
    dock.segmentation.CreateDefaultDisplayNodes()
    dock.segmentation.SetReferenceImageGeometryParameterFromVolumeNode(dock.volume)
    dock.sync_labels(dock.segmentation)
    mask = np.zeros(SHAPE, np.uint8)
    mask[34:40, 24:30, 10:14] = 2
    dock.apply_mask(mask)
    dock.editor.setSegmentationNode(dock.segmentation)
    dock.editor.setSourceVolumeNode(dock.volume)
    slicer.util.setSliceViewerLayers(background=dock.volume)
    slicer.util.resetSliceViews()
    dock.context["asset_id"] = "sample"
    dock.can_annotate = dock.can_review = True
    dock.available_models = [SAM, NNINTERACTIVE]
    dock.models.blockSignals(True)
    for model in dock.available_models:
        dock.models.addItem(model["name"], model["id"])
    dock.models.blockSignals(False)
    red = layout.sliceWidget("Red")
    view, logic = red.sliceView(), red.sliceLogic()
    settle(1)
    # The whole slice with a margin around it, once the layout has its size.
    slicer.util.resetSliceViews()
    width, height, depth = red.mrmlSliceNode().GetFieldOfView()
    red.mrmlSliceNode().SetFieldOfView(width * 1.25, height * 1.25, depth)
    logic.SetSliceOffset(12)
    settle(1)

    def choose(model):
        dock.models.blockSignals(True)
        dock.models.setCurrentIndex(dock.models.findData(model["id"]))
        dock.models.blockSignals(False)
        dock.select_interaction_model()
        settle()

    def shown():
        return {key: button.visible for key, button in dock.hint_buttons.items()}

    # A tool is offered when the selected model declares its input, and not otherwise.
    choose(SAM)
    assert shown() == {
        "positive_point": True,
        "negative_point": True,
        "box": True,
        "positive_scribble": False,
        "negative_scribble": False,
        "lasso": False,
    }, shown()
    try:
        hints.place(dock, "scribble", True)
        raise AssertionError("a model without scribbles started the scribble tool")
    except ValueError as error:
        assert str(error) == "The selected model does not accept this input."
    choose(NNINTERACTIVE)
    assert all(shown().values()), shown()
    order = [dock.hint_buttons[key].x for key in ("positive_point", "negative_point", "box")]
    order += [dock.hint_buttons[key].x for key in STROKES]
    assert order == sorted(order) and len(set(order)) == len(order), order
    # The dock at its narrowest has no room for Update beside six tools: it is below them
    # with its whole label. Beside the three tools of the other model it stays in their row.
    scope, wide, panel = dock.hint_scope_value, dock.dock.width, dock.layout.parentWidget()
    main.resizeDocks([dock.dock], [1], qt.Qt.Horizontal)
    for value in ("current_slice", "full"):
        dock.set_hint_scope(value)
        settle()
        assert panel.width == panel.minimumWidth == 340, (value, panel.width, panel.minimumWidth)
        assert whole(dock) and below(dock), (value, placed(dock))
        assert dock.update_hints.x == dock.views.x, placed(dock)
        assert last_in_row(dock) == dock.hint_buttons["lasso"]
        assert all(button.width == 28 for button in dock.hint_buttons.values())
        assert last_in_row(dock).x + 28 <= dock.hint_panel.width, placed(dock)
    # The tools are out of sight while no model is selected, and Qt then puts off their layout.
    dock.hint_panel.hide()
    choose(SAM)
    assert whole(dock) and not below(dock), placed(dock)
    assert last_in_row(dock) == dock.update_hints
    choose(NNINTERACTIVE)
    assert whole(dock) and below(dock) and dock.hint_scope_value == scope, placed(dock)
    # The tools do not move while the dock is resized.
    main.resizeDocks([dock.dock], [wide], qt.Qt.Horizontal)
    settle()
    assert whole(dock) and below(dock), placed(dock)
    tips = [namespace["panel_shortcuts"].plain(dock.hint_buttons[key].toolTip) for key in STROKES]
    assert tips == [
        "Include scribble: drag over tissue to include",
        "Exclude scribble: drag over tissue to exclude",
        "Lasso: drag around the tissue to include",
    ], tips
    # Without a target label no tool can be used, as for points and boxes.
    assert not any(dock.hint_buttons[key].enabled for key in STROKES)
    dock.hint_target.setEditText("Spleen")
    settle()
    assert all(dock.hint_buttons[key].enabled for key in STROKES)
    print("SLICER_STROKE_TOOLS_FOLLOW_THE_MODEL_OK", flush=True)

    try:
        mouse = Mouse()
    except OSError:
        print("SLICER_STROKE_DRAWING_SKIPPED_WITHOUT_XTEST", flush=True)
        return
    mouse.focus(main)

    def screen(i, j):
        """Where a voxel of the shown slice is on the display."""
        ras = [float(i), float(j), logic.GetSliceOffset(), 1.0]
        inverse = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Invert(red.mrmlSliceNode().GetXYToRAS(), inverse)
        x, y = inverse.MultiplyPoint(ras)[:2]
        place = view.mapToGlobal(qt.QPoint(int(round(x)), view.height - 1 - int(round(y))))
        return place.x(), place.y()

    def drag(voxels):
        mouse.drag([screen(i, j) for i, j in voxels])

    def nodes():
        return [node for node in dock.region_nodes if node.GetScene()]

    def listed():
        return hints.inventory(dock)[0]

    def painted():
        return dock.current_mask()

    wave = [(22 + step, 40 + 12 * np.sin(step / 6)) for step in range(0, 44)]
    loop = [(48 + 16 * np.cos(a), 40 + 14 * np.sin(a)) for a in np.linspace(0, 5.9, 60)]

    # A brush that is in the hand is put down: the drag draws a hint and paints nothing.
    dock.editor_node.SetSelectedSegmentID("1")
    dock.editor.setActiveEffectByName("Paint")
    settle()
    assert dock.editor_node.GetActiveEffectName() == "Paint"
    dock.hint_buttons["positive_scribble"].click()
    settle()
    assert dock.interaction_mode == "positive_scribble"
    assert dock.hint_buttons["positive_scribble"].checked
    assert dock.editor_node.GetActiveEffectName() == ""
    drag(wave)
    (scribble,) = nodes()
    assert scribble.GetClassName() == "vtkMRMLMarkupsCurveNode"
    assert scribble.GetName() == "Spleen · include scribble"
    attributes = {
        name: scribble.GetAttribute("MONAILabel." + name)
        for name in ("Kind", "Polarity", "Target", "AssetID", "ProjectID")
    }
    assert attributes == {
        "Kind": "scribble",
        "Polarity": "include",
        "Target": "Spleen",
        "AssetID": "sample",
        "ProjectID": "disposable",
    }, attributes
    np.testing.assert_array_equal(painted(), mask)
    (item,) = listed()
    assert set(item) == {"id", "target", "kind", "coordinates", "positive", "selected"}
    assert (item["kind"], item["positive"], item["target"]) == ("scribble", True, "Spleen")
    vertices = np.asarray(item["coordinates"])
    # Far fewer vertices than the mouse reported, and still the drawn wave within a voxel.
    assert 4 <= len(vertices) <= 24 and vertices.shape[1] == 3, vertices.shape
    assert scribble.GetNumberOfControlPoints() == len(vertices)
    assert np.all(vertices[:, 2] == 12), vertices[:, 2]
    assert np.all(np.diff(vertices[:, 0]) > 0), "the drawing order is kept"
    assert abs(vertices[0, 0] - 22) < 1.5 and abs(vertices[-1, 0] - 65) < 1.5, vertices
    drawn = 40 + 12 * np.sin((np.linspace(vertices[0, 0], vertices[-1, 0], 200) - 22) / 6)
    along = np.interp(np.linspace(vertices[0, 0], vertices[-1, 0], 200), *vertices[:, :2].T)
    assert np.abs(drawn - along).max() < 1.5, np.abs(drawn - along).max()
    shot("include-scribble")

    # The tool stays in the hand for the next stroke, also on another slice.
    logic.SetSliceOffset(13)
    settle()
    drag([(30, 60), (40, 62), (50, 60)])
    assert len(nodes()) == 2 and dock.interaction_mode == "positive_scribble"
    second = [item for item in listed() if item["coordinates"][0][2] == 13]
    assert len(second) == 1 and len(second[0]["coordinates"]) == 3
    logic.SetSliceOffset(12)
    settle()

    dock.hint_buttons["negative_scribble"].click()
    settle()
    assert dock.interaction_mode == "negative_scribble"
    assert not dock.hint_buttons["positive_scribble"].checked
    drag([(26, 22), (36, 24), (46, 22)])
    exclude = nodes()[-1]
    assert exclude.GetName() == "Spleen · exclude scribble"
    assert exclude.GetAttribute("MONAILabel.Polarity") == "exclude"
    assert [item["positive"] for item in listed() if item["id"] == exclude.GetID()] == [False]
    assert (
        exclude.GetDisplayNode().GetSelectedColor() != scribble.GetDisplayNode().GetSelectedColor()
    )

    dock.hint_buttons["lasso"].click()
    settle()
    assert dock.interaction_mode == "lasso"
    # With the button still down the outline is on the slice, and it is no hint yet.
    before = listed()
    places = [screen(i, j) for i, j in loop]
    mouse.move(*places[0])
    settle(0.15)
    mouse.button(True)
    for place in places[1:30]:
        mouse.move(*place)
    settle()
    unfinished = dock.selected_hint()
    assert strokes.kind(unfinished) == "lasso" and unfinished.GetNumberOfControlPoints() > 10
    assert unfinished not in nodes() and len(listed()) == len(before)
    # Slicer selected it when it was made, so no earlier hint is the selected one.
    assert listed() == [{**item, "selected": False} for item in before]
    for place in places[30:]:
        mouse.move(*place)
    mouse.button(False)
    settle()
    lasso = nodes()[-1]
    assert lasso == unfinished
    assert lasso.GetClassName() == "vtkMRMLMarkupsClosedCurveNode"
    assert (
        lasso.GetAttribute("MONAILabel.Kind") == "lasso"
        and not lasso.GetDisplayNode().GetFillVisibility()
    )
    (outline,) = [item for item in listed() if item["kind"] == "lasso"]
    ring = np.asarray(outline["coordinates"])
    assert outline["positive"] is True and 6 <= len(ring) <= 40, len(ring)
    # The server closes the outline: its first vertex is not sent again.
    assert np.linalg.norm(ring[0] - ring[-1]) > 1 and np.all(ring[:, 2] == 12)
    radius = np.hypot((ring[:, 0] - 48) / 16, (ring[:, 1] - 40) / 14)
    assert np.abs(radius - 1).max() < 0.12, radius
    # A click that encloses nothing leaves no lasso behind, and says why.
    before = len(nodes())
    drag([(80, 70), (80, 70)])
    assert len(nodes()) == before
    assert "Draw a lasso that encloses an area." in dock.history.toPlainText()
    # A stroke that leaves the image follows its edge.
    dock.hint_buttons["positive_scribble"].click()
    settle()
    drag([(90, 10), (99, 10), (104, 10)])
    outside = [item for item in listed() if np.asarray(item["coordinates"])[:, 0].max() > 90]
    assert len(outside) == 1, [item["coordinates"] for item in listed()]
    assert np.asarray(outside[0]["coordinates"])[:, 0].max() == SHAPE[0] - 1, outside
    np.testing.assert_array_equal(painted(), mask)
    shot("scribbles-and-lasso")
    print("SLICER_STROKES_ARE_DRAWN_ON_ONE_SLICE_AND_KEPT_AS_CURVES_OK", flush=True)

    # With the tool still in the hand, a vertex under the cursor is dragged, not drawn over.
    count = len(nodes())
    index = scribble.GetNumberOfControlPoints() // 2
    position = [0.0, 0.0, 0.0]
    scribble.GetNthControlPointPositionWorld(index, position)
    mouse.move(*screen(position[0] + 3, position[1] + 3))
    drag(
        [(position[0], position[1]), (position[0], position[1] - 4), (position[0], position[1] - 8)]
    )
    moved = [0.0, 0.0, 0.0]
    scribble.GetNthControlPointPositionWorld(index, moved)
    assert len(nodes()) == count, "the drag drew a new stroke"
    assert abs(moved[1] - (position[1] - 8)) < 1.5 and abs(moved[0] - position[0]) < 1.5, (
        position,
        moved,
    )
    edited = next(item for item in listed() if item["id"] == scribble.GetID())
    assert abs(edited["coordinates"][index][1] - (position[1] - 8)) < 1.5
    # A markup of the person's own is no hint of this sample: a stroke that starts on it
    # is drawn, and the markup stays where it was put.
    chosen = slicer.modules.markups.logic().GetActiveListID()
    own = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Own")
    own.AddControlPoint(vtk.vtkVector3d(70.0, 64.0, 12.0))
    slicer.modules.markups.logic().SetActiveListID(slicer.mrmlScene.GetNodeByID(chosen))
    settle()
    count = len(nodes())
    mouse.move(*screen(73, 67))
    drag([(70, 64), (76, 68), (82, 64)])
    kept = [0.0, 0.0, 0.0]
    own.GetNthControlPointPositionWorld(0, kept)
    assert kept == [70.0, 64.0, 12.0], kept
    assert len(nodes()) == count + 1, "the drag drew no stroke"
    slicer.mrmlScene.RemoveNode(nodes()[-1])
    slicer.mrmlScene.RemoveNode(own)
    settle()
    # Each label keeps its own strokes, and only those of the active label are shown.
    dock.hint_target.setEditText("Liver")
    settle()
    assert dock.interaction_mode == "navigate" and strokes.kind(lasso) == "lasso"
    assert not any(node.GetDisplayNode().GetVisibility() for node in nodes())
    dock.hint_buttons["lasso"].click()
    settle()
    drag([(20, 60), (34, 58), (36, 70), (22, 72)])
    liver = nodes()[-1]
    assert liver.GetAttribute("MONAILabel.Target") == "Liver"
    assert liver.GetDisplayNode().GetVisibility()
    assert {item["target"] for item in listed()} == {"Spleen", "Liver"}
    shot("another-label")
    dock.hint_target.setEditText("Spleen")
    settle()
    assert not liver.GetDisplayNode().GetVisibility()
    assert scribble.GetDisplayNode().GetVisibility() and lasso.GetDisplayNode().GetVisibility()
    # A stroke is saved with the scene, with what the panel needs to know about it.
    bundle = session.parent / "scene.mrb"
    assert slicer.util.saveScene(str(bundle))
    with zipfile.ZipFile(bundle) as archive:
        scene = next(
            archive.read(name).decode() for name in archive.namelist() if name.endswith(".mrml")
        )
        files = [name for name in archive.namelist() if name.endswith(".mrk.json")]
    assert "MONAILabel.Kind:scribble" in scene and "MONAILabel.Kind:lasso" in scene
    assert "MONAILabel.Polarity:exclude" in scene and "MONAILabel.Target:Liver" in scene
    assert len(files) == len(nodes()), files
    # Deleting a stroke in Slicer takes it out of what is sent.
    slicer.mrmlScene.RemoveNode(exclude)
    assert exclude.GetID() is None or exclude.GetID() not in [item["id"] for item in listed()]
    assert not [item for item in listed() if item["kind"] == "scribble" and not item["positive"]]
    print("SLICER_STROKES_STAY_EDITABLE_AND_PER_TARGET_OK", flush=True)

    def tool_down():
        settle()
        down = dock.interaction_mode == "navigate" and dock.stroke_tool is None
        return down and not any(button.checked for button in dock.hint_buttons.values())

    def draws():
        count = len(nodes())
        drag([(70, 30), (76, 34), (82, 30)])
        added = len(nodes()) - count
        if added:
            slicer.mrmlScene.RemoveNode(nodes()[-1])
        return bool(added)

    # The tool is put down by its own button, by Escape in the view or the panel, by a
    # Segment Editor effect and by a mouse mode of Slicer's own: placing a markup, or
    # adjusting window and level. Slicer then has its mouse.
    display = dock.volume.GetDisplayNode()
    contrast = display.GetAutoWindowLevel(), display.GetWindow(), display.GetLevel()
    for name, put_down in (
        ("button", lambda: dock.hint_buttons["positive_scribble"].click()),
        (
            "Escape in the view",
            lambda: (view.VTKWidget().setFocus(), settle(), mouse.key("Escape")),
        ),
        ("Escape in the panel", lambda: dock.hint_escape.activated.emit()),
        ("effect", lambda: dock.editor.setActiveEffectByName("Paint")),
        (
            "placement",
            lambda: (
                slicer.app.applicationLogic()
                .GetInteractionNode()
                .SetCurrentInteractionMode(slicer.vtkMRMLInteractionNode.Place)
            ),
        ),
        (
            "window and level",
            lambda: (
                slicer.app.applicationLogic()
                .GetInteractionNode()
                .SetCurrentInteractionMode(slicer.vtkMRMLInteractionNode.AdjustWindowLevel)
            ),
        ),
        ("another slice view", lambda: dock.select_slice_view("Yellow")),
    ):
        dock.editor.setActiveEffect(None)
        slicer.app.applicationLogic().GetInteractionNode().SetCurrentInteractionMode(
            slicer.vtkMRMLInteractionNode.ViewTransform
        )
        dock.select_slice_view("Red")
        dock.hint_buttons["positive_scribble"].click()
        settle()
        assert dock.interaction_mode == "positive_scribble" and draws(), name
        put_down()
        assert tool_down(), name
        if name not in ("effect", "placement"):
            assert not draws(), name
        if name == "window and level":
            # The same drag now changes the contrast, as Slicer's mouse mode says.
            assert (display.GetWindow(), display.GetLevel()) != contrast[1:], name
            display.SetAutoWindowLevel(contrast[0])
            display.SetWindowLevel(*contrast[1:])
    slicer.app.applicationLogic().GetInteractionNode().SetCurrentInteractionMode(
        slicer.vtkMRMLInteractionNode.ViewTransform
    )
    dock.select_slice_view("Red")
    dock.editor_node.SetSelectedSegmentID("1")
    dock.editor.setActiveEffectByName("Paint")
    settle()
    drag([(70, 30), (76, 34), (82, 30)])
    assert np.count_nonzero(painted() == 1) > 0, "the brush paints again"
    dock.editor.undo()
    dock.editor.setActiveEffect(None)
    settle()
    np.testing.assert_array_equal(painted(), mask)
    # Nothing is drawn while a request is on its way.
    dock.hint_buttons["positive_scribble"].click()
    settle()
    dock.job_id = "job"
    assert not draws()
    dock.job_id = None
    assert draws()
    print("SLICER_STROKE_TOOL_IS_PUT_DOWN_AND_LEAVES_SLICER_ITS_MOUSE_OK", flush=True)

    # Update sends the strokes with the other hints, as the viewer contract describes them.
    sent.clear()
    dock.update_interaction()
    ((path, body),) = sent
    assert path == "/api/projects/disposable/spatial-inference" and body["scope"] == "full"
    context = body["context"]
    assert "stroke_prompts" in context["viewer_actions"] and len(context["viewer_actions"]) <= 16
    assert context["interaction_mode"] == "positive_scribble"
    assert context["interaction_target"] == "Spleen" and context["slice"]["index"] == 12
    assert context["spatial_objects"] == listed()
    # In the order of drawing, which is the order the model replays them in.
    drawn = [node.GetID() for node in nodes()]
    assert [item["id"] for item in context["spatial_objects"]] == drawn and drawn != sorted(drawn)
    kinds = sorted((item["kind"], item["target"]) for item in context["spatial_objects"])
    assert kinds == [
        ("lasso", "Liver"),
        ("lasso", "Spleen"),
        ("scribble", "Spleen"),
        ("scribble", "Spleen"),
        ("scribble", "Spleen"),
    ], kinds
    for item in context["spatial_objects"]:
        points = np.asarray(item["coordinates"])
        assert (3 if item["kind"] == "lasso" else 1) <= len(points) <= 256
        assert (
            np.ptp(points[:, 2]) == 0
            and np.all(points >= 0)
            and np.all(points <= np.array(SHAPE) - 1)
        )
    json.dumps(body)

    def action(name, **fields):
        return {
            "message": "Done.",
            "data": {
                "client_action": name,
                "project_id": "disposable",
                "asset_id": "sample",
                "base_revision": 1,
                "expected": listed(),
                "slice": dock.current_slice(),
                **fields,
            },
        }

    def answer(reply):
        dock.before_prediction = namespace["hashlib"].sha256(painted().tobytes()).hexdigest()
        dock.replied(reply)
        settle()

    # The chat tool switches to a stroke tool by the name of its mode.
    for mode in STROKES:
        answer(action("set_interaction_mode", mode=mode, target="Spleen", model_id="nninteractive"))
        assert dock.interaction_mode == mode and dock.hint_buttons[mode].checked, mode
        assert dock.stroke_tool is not None and draws(), mode
    answer(action("set_interaction_mode", mode="navigate", target="Spleen"))
    assert tool_down() and not draws()
    # Removing boxes leaves a lasso alone: it is a hint and no box.
    count = len(nodes())
    text = dock.remove_regions(
        {"asset_id": "sample", "project_id": "disposable", "target": "Spleen", "all_matches": True}
    )
    assert text.startswith("No Spleen bounding box") and len(nodes()) == count, text
    # The clear phrases of the chat remove the strokes that the server names.
    scribbles = [item["id"] for item in listed() if item["kind"] == "scribble"]
    answer(action("edit_spatial_prompts", remove=scribbles, upsert=[]))
    assert sorted(item["kind"] for item in listed()) == ["lasso", "lasso"]
    assert dock.region_nodes == nodes() and scribble.GetScene() is None
    np.testing.assert_array_equal(painted(), mask)
    # Vertices added by hand are thinned to what one stroke and one request may carry.
    for row in range(20):
        long = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", "long")
        for name, value in (("Kind", "scribble"), ("Target", "Spleen"), ("AssetID", "sample")):
            long.SetAttribute("MONAILabel." + name, value)
        for step in range(600):
            long.AddControlPoint(vtk.vtkVector3d(10 + step * 0.1, 5 + row, 12))
        dock.region_nodes.append(long)
    thinned = [item["coordinates"] for item in listed() if item["kind"] == "scribble"]
    assert len(thinned) == 20 and max(map(len, thinned)) <= 256
    assert sum(map(len, thinned)) <= 4096 and min(map(len, thinned)) >= 100
    assert all(points[0][0] == 10 and abs(points[-1][0] - 69.9) < 1e-3 for points in thinned)
    for node in nodes():
        if node.GetName().startswith("long"):
            slicer.mrmlScene.RemoveNode(node)
    print("SLICER_STROKES_ARE_SENT_WITHIN_THE_CONTRACT_AND_CLEARED_BY_CHAT_OK", flush=True)

    # An update in place puts the tool down and keeps the strokes. A panel that was built
    # before the stroke tools existed gets them, after the box.
    dock.hint_buttons["lasso"].click()
    settle()
    assert dock.stroke_tool is not None
    kept = [item for item in listed()]
    for key in STROKES:
        dock.hint_buttons.pop(key).setParent(None)
    updated = load()
    dock.timer.stop()
    hints = updated["spatial_hints"]
    assert slicer.monailabelAssistant is dock and type(dock) is updated["AnnotationDock"]
    assert dock.stroke_tool is None and dock.interaction_mode == "navigate"
    assert listed() == kept
    dock.configure_interaction()
    settle()
    assert all(dock.hint_buttons[key].visible for key in STROKES)
    order = [dock.hint_buttons[key].x for key in ("box", *STROKES)]
    assert order == sorted(order) and len(set(order)) == len(order), order
    assert whole(dock) and below(dock), placed(dock)
    dock.hint_buttons["positive_scribble"].click()
    settle()
    assert dock.interaction_mode == "positive_scribble" and draws()
    dock.hint_buttons["positive_scribble"].click()
    assert tool_down()
    # A panel whose release left Update beside six tools has it below them after the update.
    row = tool_row(dock)
    dock.hint_panel.layout().removeWidget(dock.update_hints)
    row.itemAt(row.count() - 2).widget().show()
    row.insertWidget(row.count() - 1, dock.update_hints)
    main.resizeDocks([dock.dock], [1], qt.Qt.Horizontal)
    settle()
    assert last_in_row(dock) == dock.update_hints and not whole(dock), placed(dock)
    load()
    dock.timer.stop()
    settle()
    assert whole(dock) and below(dock), placed(dock)
    assert last_in_row(dock) == dock.hint_buttons["lasso"]
    print("SLICER_STROKES_SURVIVE_AN_UPDATE_IN_PLACE_OK", flush=True)


try:
    run()
    slicer.util.exit(0)
except Exception:
    import traceback

    traceback.print_exc()
    slicer.util.exit(1)
