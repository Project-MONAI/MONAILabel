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

"""The Slicer panel's viewer features, driven without Slicer.

`tests/slicer/shortcuts.py` repeats the keyboard checks inside Slicer with real key presses,
and `tests/slicer/stroke_prompts.py` draws the scribbles and lassos there with a real mouse.
"""

import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import test_viewer_drafts_slicer as drafts
import test_viewer_prompt_strokes as server_strokes
from test_viewer_drafts_slicer import BRIDGE, Signal, failure, load_bridge
from volume_fixture import reference_mask

# The draft helper over a server that follows the rules of the draft slot.
viewer = drafts.viewer
# The server's own stand-in for the isolated nnInteractive process.
model_process = server_strokes.worker

HELPERS = (
    "correction_time",
    "geometry",
    "next_sample",
    "panel_shortcuts",
    "review_aids",
    "review_answers",
    "spatial_hints",
    "stroke_hints",
    "volume_drafts",
    "volume_files",
)
KINDS = {
    "QPushButton": {"QAbstractButton", "QWidget"},
    "QPlainTextEdit": {"QPlainTextEdit", "QWidget"},
    "QTextBrowser": {"QTextBrowser", "QTextEdit", "QWidget"},
    "QLineEdit": {"QLineEdit", "QWidget"},
    "QComboBox": {"QComboBox", "QWidget"},
    "QDoubleSpinBox": {"QDoubleSpinBox", "QAbstractSpinBox", "QWidget"},
    "ctkVTKOpenGLNativeWidget": {"QOpenGLWidget", "QWidget"},
}


class Widget:
    """A Qt widget with the state the shortcuts read: its class, properties, tooltip and focus."""

    def __init__(self, kind="QPushButton", tip="", **properties):
        self.kind, self.properties, self.toolTip = kind, properties, tip
        self.enabled = self.visible = True
        self.clicked, self.clicks, self.focused = Signal(), 0, 0
        self.items, self.currentText, self.selected = [], "", []
        self.checked = self.checkable = False

    @property
    def count(self):
        return len(self.items)

    def inherits(self, name):
        return name == self.kind or name in KINDS[self.kind]

    # Qt's own name for reading a property by its name.
    def property(self, name):  # noqa: A003
        return self.properties.get(name)

    def setToolTip(self, text):
        # Slicer stores a plain tooltip as an escaped paragraph.
        self.toolTip = text if text.startswith("<") else "<p>" + text.replace("&", "&amp;") + "</p>"

    def setObjectName(self, name):
        self.name = name

    def setEnabled(self, enabled):
        self.enabled = enabled

    def setCheckable(self, checkable):
        self.checkable = checkable

    def setChecked(self, checked):
        self.checked = checked

    def hide(self):
        self.visible = False

    def click(self):
        self.clicks += 1

    def setFocus(self):
        self.focused += 1

    def itemText(self, index):
        return self.items[index]

    def setCurrentIndex(self, index):
        self.currentText = self.items[index]
        self.selected.append(index)


class Shortcut:
    every: list["Shortcut"] = []

    def __init__(self, key, parent):
        self.key, self.owner, self.enabled, self.deleted = key, parent, True, False
        self.activated = Signal()
        self.every.append(self)

    def setKey(self, key):
        self.key = key

    def setContext(self, context):
        self.context = context

    def setAutoRepeat(self, repeat):
        self.repeat = repeat

    def setEnabled(self, enabled):
        self.enabled = enabled

    def deleteLater(self):
        self.deleted = True


@pytest.fixture
def panel(monkeypatch):
    """The loaded bridge with Qt doubles that keep what the shortcuts read and change."""
    slicer, qt = ModuleType("slicer"), ModuleType("qt")
    main, focus = Widget("QWidget"), [None]
    application = SimpleNamespace(focusChanged=Signal(), focusWidget=lambda: focus[0])
    slicer.util = SimpleNamespace(mainWindow=lambda: main)
    qt.QShortcut, qt.QKeySequence, qt.QPushButton = Shortcut, str, lambda text: Widget()
    qt.Qt = SimpleNamespace(WindowShortcut="window")
    qt.QApplication = SimpleNamespace(instance=lambda: application, focusWidget=lambda: focus[0])
    for name, module in (("slicer", slicer), ("qt", qt), ("vtk", ModuleType("vtk"))):
        monkeypatch.setitem(sys.modules, name, module)
    for name in HELPERS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(Shortcut, "every", [])
    namespace = load_bridge()
    shown = []
    dock = SimpleNamespace(
        update_hints=Widget(tip="Update the selected target on this slice or the whole volume"),
        save_button=Widget(tip="Submit the complete annotation for review"),
        save_next_button=Widget(tip="Submit for review and open the next sample"),
        good_next_button=Widget(tip="Accept and open the next sample"),
        bad_next_button=Widget(tip="Return and open the next sample"),
        next_button=Widget(tip="Open the next sample"),
        good_button=Widget(tip="Accept the segmentation, including your corrections"),
        bad_button=Widget(tip="Return the annotation without submitting local edits"),
        hint_target=Widget("QComboBox", tip="Choose a label & annotate", editable=True),
        mask_button=Widget(tip="Show or hide the mask in every view"),
        prompt=Widget("QPlainTextEdit"),
        segmentation=None,
        dock=SimpleNamespace(
            show=lambda: shown.append("show"),
            raise_=lambda: shown.append("raise"),
            isFloating=lambda: False,
        ),
    )

    def focused(widget):
        earlier, focus[0] = focus[0], widget
        application.focusChanged.emit(earlier, widget)

    yield SimpleNamespace(
        shortcuts=namespace["panel_shortcuts"],
        dock=dock,
        main=main,
        application=application,
        focus=focused,
        shown=shown,
    )
    for name in HELPERS:
        sys.modules.pop(name, None)


def test_slicer_shortcuts_are_the_chords_the_four_viewers_share(panel):
    table = {name: keys for name, keys, _control, _tip in panel.shortcuts.SHORTCUTS}
    assert table == {
        "update": "Alt+Shift+U",
        "submit": "Alt+Shift+S",
        "next": "Alt+Shift+N",
        # The mode's main action and next, on both Enter keys.
        "main_next": "Alt+Shift+Return",
        "main_next_keypad": "Alt+Shift+Enter",
        "accept": "Alt+Shift+G",
        "request_changes": "Alt+Shift+R",
        "previous_label": "Alt+Shift+[",
        "next_label": "Alt+Shift+]",
        "mask": "Alt+Shift+M",
        "prompt": "Alt+Shift+P",
    }
    installed = panel.shortcuts.install(panel.dock)
    assert {name: shortcut.key for name, shortcut in installed.items()} == table
    for shortcut in installed.values():
        # Active in the main window and its floating panel, not in dialogs or other windows.
        assert shortcut.owner is panel.main and shortcut.context == "window"
        assert shortcut.enabled and shortcut.repeat is False


def test_slicer_shortcut_is_named_once_in_the_tooltip_of_its_control(panel):
    dock, shortcuts = panel.dock, panel.shortcuts
    for _ in range(3):
        # An update in place describes the controls again.
        shortcuts.install(dock)
        tips = {
            name: shortcuts.plain(control.toolTip)
            for name, control in vars(dock).items()
            if isinstance(control, Widget)
        }
        assert tips["update_hints"] == (
            "Update the selected target on this slice or the whole volume (Alt+Shift+U)"
        )
        assert tips["save_button"] == "Submit the complete annotation for review (Alt+Shift+S)"
        assert tips["good_button"].endswith("your corrections (Alt+Shift+G)")
        assert tips["bad_button"].endswith("local edits (Alt+Shift+R)")
        assert tips["hint_target"] == (
            "Choose a label & annotate (Alt+Shift+[ previous label, Alt+Shift+] next label)"
        )
        assert tips["mask_button"] == "Show or hide the mask in every view (Alt+Shift+M)"
        assert tips["prompt"] == "Type a request for the assistant (Alt+Shift+P)"
        assert tips["next_button"] == "Open the next sample (Alt+Shift+N)"
        # Enter is the main action of the session's mode: here, of an annotator.
        assert tips["save_next_button"] == (
            "Submit for review and open the next sample (Alt+Shift+Enter)"
        )
        assert tips["good_next_button"] == "Accept and open the next sample"
        assert tips["bad_next_button"] == "Return and open the next sample"


def test_slicer_shortcut_does_what_its_control_does_and_nothing_when_it_cannot(panel):
    dock, shortcuts = panel.dock, panel.shortcuts
    shortcuts.install(dock)
    buttons = {
        "update": dock.update_hints,
        "submit": dock.save_button,
        "accept": dock.good_button,
        "request_changes": dock.bad_button,
        "mask": dock.mask_button,
        "next": dock.next_button,
        "main_next": dock.save_next_button,
    }
    for name, button in buttons.items():
        shortcuts.activate(dock, name)
        assert [b.clicks for b in buttons.values()] == [int(b is button) for b in buttons.values()]
        button.clicks = 0
        for state in ("enabled", "visible"):
            setattr(button, state, False)
            shortcuts.activate(dock, name)
            assert button.clicks == 0, (name, state)
            setattr(button, state, True)
    # The prompt shortcut also brings a closed panel back.
    shortcuts.activate(dock, "prompt")
    assert panel.shown == ["show", "raise"] and dock.prompt.focused == 1


@pytest.mark.parametrize("key", ["main_next", "main_next_keypad"])
def test_slicer_enter_shortcut_is_the_main_action_of_the_mode_and_next(panel, key):
    dock, shortcuts = panel.dock, panel.shortcuts
    choices = (dock.save_next_button, dock.good_next_button, dock.bad_next_button)
    # An annotator submits and goes on.
    shortcuts.install(dock)
    shortcuts.activate(dock, key)
    assert [button.clicks for button in choices] == [1, 0, 0]
    # A reviewer accepts and goes on. Requesting changes has no chord of its own.
    dock.review_mode = True
    shortcuts.install(dock)
    shortcuts.activate(dock, key)
    assert [button.clicks for button in choices] == [1, 1, 0]
    tips = {
        name: shortcuts.plain(getattr(dock, name).toolTip) for name in vars(dock) if "next" in name
    }
    assert tips == {
        "save_next_button": "Submit for review and open the next sample",
        "good_next_button": "Accept and open the next sample (Alt+Shift+Enter)",
        "bad_next_button": "Return and open the next sample",
        "next_button": "Open the next sample (Alt+Shift+N)",
    }
    # Nothing to accept yet, or a request on its way: the chord does nothing.
    for state in ("enabled", "visible"):
        setattr(dock.good_next_button, state, False)
        shortcuts.activate(dock, key)
        setattr(dock.good_next_button, state, True)
    assert [button.clicks for button in choices] == [1, 1, 0]


def test_slicer_label_shortcuts_step_through_the_labels_and_wrap(panel):
    dock, shortcuts = panel.dock, panel.shortcuts
    box = dock.hint_target
    box.items = ["", "Spleen", "Liver", "Kidney"]
    for step, start, expected in (
        ("next_label", "Spleen", "Liver"),
        ("next_label", "Kidney", "Spleen"),
        ("previous_label", "Spleen", "Kidney"),
        ("previous_label", "liver ", "Spleen"),
        # Nothing chosen, or a typed label that is not listed: the nearest end.
        ("next_label", "", "Spleen"),
        ("previous_label", "", "Kidney"),
        ("next_label", "lesion", "Spleen"),
        ("previous_label", "lesion", "Kidney"),
    ):
        box.currentText = start
        shortcuts.activate(dock, step)
        assert box.currentText == expected, (step, start)
    box.enabled = False
    shortcuts.activate(dock, "next_label")
    assert box.currentText == "Kidney"
    box.enabled, box.items = True, [""]
    shortcuts.activate(dock, "next_label")
    assert box.currentText == "Kidney"


@pytest.mark.parametrize(
    "kind,properties,typing",
    [
        ("QPlainTextEdit", {}, True),
        ("QLineEdit", {}, True),
        ("QLineEdit", {"readOnly": True}, False),
        ("QTextBrowser", {"readOnly": True}, False),
        ("QDoubleSpinBox", {}, True),
        # An editable box holds the keyboard for the line it contains.
        ("QComboBox", {"editable": True}, True),
        ("QComboBox", {"editable": False}, False),
        ("QPushButton", {}, False),
        ("ctkVTKOpenGLNativeWidget", {}, False),
    ],
)
def test_slicer_shortcuts_are_off_while_a_text_field_has_the_keyboard(
    panel, kind, properties, typing
):
    dock, shortcuts = panel.dock, panel.shortcuts
    installed = shortcuts.install(dock)
    field = Widget(kind, **properties)
    assert shortcuts.typing(field) is typing and not shortcuts.typing(None)
    panel.focus(field)
    # A disabled shortcut leaves the key to the field, so nothing typed is taken.
    assert all(shortcut.enabled is not typing for shortcut in installed.values())
    shortcuts.activate(dock, "submit")
    shortcuts.activate(dock, "prompt")
    assert dock.save_button.clicks == int(not typing) and dock.prompt.focused == int(not typing)
    panel.focus(Widget("ctkVTKOpenGLNativeWidget"))
    assert all(shortcut.enabled for shortcut in installed.values())


def test_slicer_update_in_place_keeps_one_shortcut_per_action(panel):
    dock, shortcuts = panel.dock, panel.shortcuts
    first = dict(shortcuts.install(dock))
    # Another listener of the application's focus signal is not this panel's to remove.
    heard = []
    panel.application.focusChanged.connect(lambda old, now: heard.append(now))
    # The earlier release also had an action that this one has dropped.
    dock.key_shortcuts["retired"] = retired = Shortcut("Alt+Shift+X", panel.main)
    retired.activated.connect(lambda: None)
    second = shortcuts.install(dock)
    assert second == first and all(second[name] is first[name] for name in first)
    assert len(Shortcut.every) == len(first) + 1
    assert retired.deleted and not retired.enabled and not retired.activated.handlers
    assert len(panel.application.focusChanged.handlers) == 2
    field = Widget("QLineEdit")
    panel.focus(field)
    assert heard == [field] and not any(shortcut.enabled for shortcut in second.values())


def test_slicer_mask_shortcut_hides_and_shows_without_touching_the_mask(panel):
    dock, shortcuts = panel.dock, panel.shortcuts
    shown = [True]
    display = SimpleNamespace(
        GetVisibility=lambda: shown[0], SetVisibility=lambda value: shown.__setitem__(0, value)
    )
    shortcuts.toggle_mask(dock)
    shortcuts.refresh(dock)
    assert not dock.mask_button.enabled
    dock.segmentation = SimpleNamespace(GetScene=lambda: True, GetDisplayNode=lambda: display)
    shortcuts.refresh(dock)
    assert dock.mask_button.enabled
    shortcuts.toggle_mask(dock)
    assert shown == [False]
    shortcuts.toggle_mask(dock)
    assert shown == [True]
    # A segmentation that left the scene is not touched.
    dock.segmentation = SimpleNamespace(GetScene=lambda: None, GetDisplayNode=lambda: display)
    shortcuts.toggle_mask(dock)
    assert shown == [True]


# Scribble and lasso hints. A slice view whose pixel (x, y) shows voxel (x, y, 5) of a
# source grid that is neither at the origin nor isotropic.
AFFINE = np.array([[0.5, 0, 0, 10], [0, 0.5, 0, -4], [0, 0, 2, 3], [0, 0, 0, 1]], dtype=float)
XY_TO_RAS = np.array([[0.5, 0, 0, 10], [0, 0.5, 0, -4], [0, 0, 1, 13], [0, 0, 0, 1]], dtype=float)
SHAPE = [64, 48, 12]
STROKE_INPUTS = ("positive_scribble", "negative_scribble", "lasso")
LINEAGE = {
    "vtkMRMLMarkupsFiducialNode": {"vtkMRMLMarkupsFiducialNode"},
    "vtkMRMLMarkupsCurveNode": {"vtkMRMLMarkupsCurveNode"},
    "vtkMRMLMarkupsClosedCurveNode": {"vtkMRMLMarkupsClosedCurveNode", "vtkMRMLMarkupsCurveNode"},
}


def off_line(points, line):
    """How far each point is from a line through these vertices, at most."""
    points, line = np.asarray(points, dtype=float), np.asarray(line, dtype=float)
    start, along = line[:-1], np.diff(line, axis=0)
    lengths = np.maximum((along**2).sum(axis=1), 1e-12)
    offsets = points[:, None, :] - start[None, :, :]
    place = np.clip((offsets * along).sum(axis=2) / lengths, 0, 1)
    nearest = start[None] + place[..., None] * along[None]
    return float(np.linalg.norm(points[:, None, :] - nearest, axis=2).min(axis=1).max())


class Matrix:
    """A vtkMatrix4x4 as far as the hints use one."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def MultiplyPoint(self, point):
        return tuple(float(value) for value in self.values @ np.asarray(point, dtype=float))


class Observed:
    """The observer list of a VTK object, with the flag that keeps an event from the rest."""

    def __init__(self):
        self.observers, self.tags = {}, 0

    def AddObserver(self, event, handler, priority=0.0):
        self.tags += 1
        flag = SimpleNamespace(aborted=0)
        flag.SetAbortFlag = lambda value: setattr(flag, "aborted", value)
        self.observers[self.tags] = (event, handler, priority, flag)
        return self.tags

    def RemoveObserver(self, tag):
        del self.observers[tag]

    def GetCommand(self, tag):
        return self.observers[tag][3]

    def notify(self, event):
        """Deliver an event by priority. Whether Slicer's own handlers would still get it."""
        for _event, handler, _priority, flag in sorted(
            (o for o in list(self.observers.values()) if o[0] == event), key=lambda o: -o[2]
        ):
            flag.aborted = 0
            handler(self, event)
            if flag.aborted:
                return False
        return True


class Interactor(Observed):
    """The mouse and keyboard of one slice view."""

    def __init__(self):
        super().__init__()
        self.position, self.held, self.key = (0, 0), set(), ""

    def GetEventPosition(self):
        return self.position

    def GetShiftKey(self):
        return int("Shift" in self.held)

    def GetControlKey(self):
        return int("Control" in self.held)

    def GetAltKey(self):
        return int("Alt" in self.held)

    def GetKeySym(self):
        return self.key

    def mouse(self, event, x, y):
        self.position = (x, y)
        return self.notify(event)

    def drag(self, places):
        """Press, move and release. Which of the events were left to Slicer."""
        left = [self.mouse("press", *places[0])]
        left += [self.mouse("move", *place) for place in places[1:]]
        return [*left, self.mouse("release", *places[-1])]


class Display:
    ComponentNone, ComponentControlPoint = 0, 1

    def __init__(self):
        self.visible, self.hovered, self.settings = True, self.ComponentNone, {}

    def GetVisibility(self):
        return self.visible

    def SetVisibility(self, visible):
        self.visible = visible

    def GetActiveComponentType(self):
        return self.hovered

    def __getattr__(self, name):
        if not name.startswith("Set"):
            raise AttributeError(name)
        return lambda *values: self.settings.__setitem__(name[3:], values)


class Markup:
    """A markups node: its class, its attributes and its control points in world space."""

    PositionDefined = 1

    def __init__(self, scene, kind, name, identifier):
        self.scene, self.kind, self.name, self.identifier = scene, kind, name, identifier
        self.attributes, self.points, self.labels, self.display = {}, [], {}, Display()

    def IsA(self, name):
        return name in LINEAGE[self.kind]

    def GetClassName(self):
        return self.kind

    def GetID(self):
        return self.identifier

    def GetName(self):
        return self.name

    def GetScene(self):
        return self.scene

    def GetDisplayNode(self):
        return self.display

    def GetParentTransformNode(self):
        return None

    def SetAttribute(self, name, value):
        self.attributes[name] = value

    def GetAttribute(self, name):
        return self.attributes.get(name)

    def AddControlPoint(self, position):
        self.points.append([float(value) for value in position])
        return len(self.points) - 1

    def RemoveAllControlPoints(self):
        self.points = []

    def GetNumberOfControlPoints(self):
        return len(self.points)

    def GetNthControlPointPositionStatus(self, index):
        return self.PositionDefined

    def GetNthControlPointPositionWorld(self, index, position):
        position[:] = self.points[index]

    def GetNthControlPointID(self, index):
        return str(index + 1)

    def GetNthControlPointLabel(self, index):
        return self.labels.get(index, "positive 1")

    def SetCurveTypeToLinear(self):
        self.linear = True

    def StartModify(self):
        return 0

    def EndModify(self, state):
        pass


class Scene:
    def __init__(self):
        self.nodes, self.made = [], 0
        self.select = lambda node: None

    def AddNewNodeByClass(self, kind, name=""):
        self.made += 1
        self.nodes.append(Markup(self, kind, name, f"{kind}{self.made}"))
        # As in Slicer: a new markup is the selected one at once.
        self.select(self.nodes[-1])
        return self.nodes[-1]

    def RemoveNode(self, node):
        self.nodes.remove(node)
        node.scene = None

    def place(self, kind, voxels, **attributes):
        """A markup as an earlier stroke, box or point list left it, at these source voxels."""
        node = self.AddNewNodeByClass(kind, kind)
        for name, value in attributes.items():
            node.SetAttribute("MONAILabel." + name, value)
        for voxel in voxels:
            node.AddControlPoint((AFFINE @ np.array([*voxel, 1.0]))[:3])
        return node


@pytest.fixture
def strokes(monkeypatch):
    """The hint helpers over a scene, a slice view and a panel that they can draw in."""
    slicer, qt, vtk = ModuleType("slicer"), ModuleType("qt"), ModuleType("vtk")
    scene, interactor, cursors, later = Scene(), Interactor(), [], []
    view = SimpleNamespace(
        interactor=lambda: interactor,
        setViewCursor=lambda cursor: cursors.append(cursor),
        unsetViewCursor=lambda: cursors.append(None),
    )
    widget = SimpleNamespace(
        sliceView=lambda: view,
        mrmlSliceNode=lambda: SimpleNamespace(GetXYToRAS=lambda: Matrix(XY_TO_RAS)),
    )
    interaction = Observed()
    interaction.Place, interaction.ViewTransform, interaction.mode = 1, 2, 2
    interaction.AdjustWindowLevel = 4
    interaction.InteractionModeChangedEvent = "mode"
    interaction.GetCurrentInteractionMode = lambda: interaction.mode
    interaction.SetPlaceModePersistence = lambda persistent: None

    def set_mode(mode):
        interaction.mode = mode
        interaction.notify("mode")

    interaction.SetCurrentInteractionMode = set_mode
    active = [None]
    scene.select = lambda node: active.__setitem__(0, node)
    slicer.mrmlScene = scene
    slicer.app = SimpleNamespace(
        layoutManager=lambda: SimpleNamespace(sliceWidget=lambda name: widget),
        applicationLogic=lambda: SimpleNamespace(GetInteractionNode=lambda: interaction),
    )
    slicer.modules = SimpleNamespace(
        markups=SimpleNamespace(
            logic=lambda: SimpleNamespace(
                GetActiveListID=lambda: active[0],
                SetActiveListID=lambda node: active.__setitem__(0, node),
            )
        )
    )
    vtk.vtkVector3d = lambda *values: values
    vtk.vtkCommand = SimpleNamespace(
        LeftButtonPressEvent="press",
        MouseMoveEvent="move",
        LeftButtonReleaseEvent="release",
        KeyPressEvent="key",
        ModifiedEvent="modified",
    )
    qt.Qt = SimpleNamespace(CrossCursor="cross")
    qt.QCursor = lambda shape: shape
    # What the hints defer runs when the test lets the event loop turn.
    qt.QTimer = SimpleNamespace(singleShot=lambda delay, work: later.append(work))
    for name, module in (("slicer", slicer), ("qt", qt), ("vtk", vtk)):
        monkeypatch.setitem(sys.modules, name, module)
    for name in HELPERS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace = load_bridge()
    hints = namespace["spatial_hints"]
    editor_node = Observed()
    editor_node.effect = ""
    editor_node.GetActiveEffectName = lambda: editor_node.effect
    scope, errors = [{"axis": 2, "index": 5}], []
    dock = SimpleNamespace(
        asset={"id": "sample", "spatial_shape": SHAPE},
        project_id="project",
        volume=SimpleNamespace(GetParentTransformNode=lambda: None),
        region_nodes=[],
        slice_view="Red",
        future=None,
        job_id=None,
        loading=False,
        can_annotate=True,
        can_review=False,
        interaction_mode="navigate",
        interaction_target="Spleen",
        hint_specification={
            "inputs": dict.fromkeys(("positive_point", "negative_point", "box"), "slice")
            | dict.fromkeys(STROKE_INPUTS, "slice")
        },
        hint_panel=SimpleNamespace(show=lambda: None, visible=True),
        hint_buttons={
            key: Widget() for key in ("positive_point", "negative_point", "box", *STROKE_INPUTS)
        },
        editor=SimpleNamespace(setActiveEffect=lambda effect: setattr(editor_node, "effect", "")),
        editor_node=editor_node,
        stroke_tool=None,
        current_slice=lambda: scope[0],
        source_matrix=lambda inverse=False: Matrix(np.linalg.inv(AFFINE) if inverse else AFFINE),
        # As Slicer answers: a node that left the scene is no longer the active one.
        selected_hint=lambda: active[0] if active[0] and active[0].GetScene() else None,
        select_hint=lambda node: active.__setitem__(0, node),
        configure_interaction=lambda: None,
        report_error=errors.append,
    )

    def turn():
        while later:
            later.pop(0)()

    def listed():
        return hints.inventory(dock)[0]

    yield SimpleNamespace(
        hints=hints,
        strokes=namespace["stroke_hints"],
        geometry=namespace["geometry"],
        dock_type=namespace["AnnotationDock"],
        dock=dock,
        scene=scene,
        mouse=interactor,
        interaction=interaction,
        editor_node=editor_node,
        cursors=cursors,
        scope=scope,
        errors=errors,
        turn=turn,
        listed=listed,
    )
    for name in HELPERS:
        sys.modules.pop(name, None)


def test_slicer_stroke_tools_have_the_names_of_the_viewer_contract(strokes):
    hints = strokes.hints
    assert hints.TOOLS == {
        "positive": ("point", True),
        "negative": ("point", False),
        "box": ("box", True),
        "positive_scribble": ("scribble", True),
        "negative_scribble": ("scribble", False),
        "lasso": ("lasso", True),
    }
    inputs = {mode: hints.input_key(mode) for mode in hints.TOOLS}
    assert inputs == {
        "positive": "positive_point",
        "negative": "negative_point",
        "box": "box",
        # A stroke mode has the name of the model input it needs.
        "positive_scribble": "positive_scribble",
        "negative_scribble": "negative_scribble",
        "lasso": "lasso",
    }
    for mode, (kind, positive) in hints.TOOLS.items():
        assert hints.mode_of(kind, positive) == mode and hints.tool(inputs[mode]) == (
            kind,
            positive,
        )
    # A box and a lasso only ever mark tissue to include.
    assert hints.mode_of("box", False) == "box" and hints.mode_of("lasso", False) == "lasso"
    assert tuple(key for key, _title, _tip in strokes.strokes.BUTTONS) == STROKE_INPUTS
    # The icon file is shared with OHIF: it keeps its entries and has one for each new tool.
    icons = json.loads(BRIDGE.with_name("interaction-icons.json").read_text())
    assert {"positive", "negative", "box", "update", *STROKE_INPUTS} <= set(icons)
    assert all(isinstance(path, str) and path.startswith("M") for path in icons.values())


def test_slicer_stroke_tools_are_added_once_after_the_box(strokes):
    dock = strokes.dock
    for key in STROKE_INPUTS:
        del dock.hint_buttons[key]
    update = Widget()
    widgets = [Widget(), *dock.hint_buttons.values(), update]
    row = SimpleNamespace(
        indexOf=lambda widget: widgets.index(widget) if widget in widgets else -1,
        insertWidget=lambda index, widget: widgets.insert(index, widget),
    )
    items = [SimpleNamespace(layout=lambda: None), SimpleNamespace(layout=lambda: row)]
    dock.hint_panel.layout = lambda: SimpleNamespace(
        count=lambda: len(items), itemAt=lambda index: items[index]
    )
    made = []

    def hint_button(title, icon):
        made.append((title, icon))
        return Widget()

    dock.hint_button = hint_button
    for _ in range(2):
        # An update in place asks again.
        strokes.strokes.add_controls(dock)
    assert made == [
        ("+ Scribble", "positive_scribble"),
        ("− Scribble", "negative_scribble"),
        ("Lasso", "lasso"),
    ]
    assert list(dock.hint_buttons) == ["positive_point", "negative_point", "box", *STROKE_INPUTS]
    assert widgets[1:] == [*dock.hint_buttons.values(), update]
    for key, tip in zip(
        STROKE_INPUTS,
        (
            "Include scribble: drag over tissue to include",
            "Exclude scribble: drag over tissue to exclude",
            "Lasso: drag around the tissue to include",
        ),
        strict=True,
    ):
        button = dock.hint_buttons[key]
        # Hidden until the selected model declares the input.
        assert button.checkable and not button.visible and tip in button.toolTip


def test_slicer_draws_a_stroke_on_the_slice_that_is_shown(strokes):
    dock, hints, mouse = strokes.dock, strokes.hints, strokes.mouse
    # Without a tool the mouse is Slicer's.
    assert mouse.drag([(4, 4), (9, 9)]) == [True, True, True] and not strokes.scene.nodes
    hints.place(dock, "scribble", True)
    assert dock.interaction_mode == "positive_scribble" and strokes.cursors == ["cross"]
    assert [key for key, button in dock.hint_buttons.items() if button.checked] == [
        "positive_scribble"
    ]
    # A move without the button down is no stroke.
    assert mouse.mouse("move", 3, 3) and not strokes.scene.nodes
    wave = [(8 + step / 4, 20 + 10 * np.sin(step / 24)) for step in range(160)]
    assert mouse.drag(wave) == [False] * 161, "Slicer also acted on the drag"
    (node,) = dock.region_nodes
    assert node.kind == "vtkMRMLMarkupsCurveNode" and node.name == "Spleen · include scribble"
    assert node.linear and node.attributes == {
        "MONAILabel.Kind": "scribble",
        "MONAILabel.Polarity": "include",
        "MONAILabel.Target": "Spleen",
        "MONAILabel.AssetID": "sample",
        "MONAILabel.ProjectID": "project",
    }
    assert node.display.settings["SelectedColor"] == (0.3, 0.9, 0.4)
    assert node.display.settings["FillVisibility"] == (False,)
    # Its vertices have handles once it is finished.
    assert node.display.settings["GlyphScale"] == (1.5,) and dock.selected_hint() is node
    (item,) = strokes.listed()
    assert item == {
        "id": node.GetID(),
        "target": "Spleen",
        "kind": "scribble",
        "coordinates": item["coordinates"],
        "positive": True,
        "selected": True,
    }
    vertices = np.asarray(item["coordinates"])
    assert 4 <= len(vertices) <= 16 and len(vertices) == len(node.points)
    assert np.all(vertices[:, 2] == 5) and np.all(np.diff(vertices[:, 0]) > 0)
    np.testing.assert_allclose(vertices[[0, -1], :2], [wave[0], wave[-1]], atol=1e-4)
    # Fewer vertices than the mouse reported, and still the drawn line within a voxel.
    assert off_line(wave, vertices[:, :2]) <= 1

    # The tool stays for the next stroke, on the slice that is shown then.
    strokes.scope[0] = {"axis": 2, "index": 7}
    mouse.drag([(10, 30), (20, 32), (30, 30)])
    assert len(dock.region_nodes) == 2 and dock.interaction_mode == "positive_scribble"
    assert [point[2] for point in strokes.listed()[-1]["coordinates"]] == [7, 7, 7]
    # One click is a scribble of one vertex.
    mouse.drag([(40, 40)])
    assert strokes.listed()[-1]["coordinates"] == [[40, 40, 7]]
    # A stroke that leaves the image follows its edge.
    mouse.drag([(60, 10), (70, 10), (70, -9)])
    assert strokes.listed()[-1]["coordinates"] == [[60, 10, 7], [63, 10, 7], [63, 0, 7]]

    hints.place(dock, "scribble", False)
    mouse.drag([(10, 10), (20, 12), (30, 10)])
    exclude = dock.region_nodes[-1]
    assert exclude.name == "Spleen · exclude scribble"
    assert exclude.attributes["MONAILabel.Polarity"] == "exclude"
    assert exclude.display.settings["SelectedColor"] == (1.0, 0.3, 0.3)
    assert strokes.listed()[-1]["positive"] is False


def test_slicer_draws_a_lasso_as_an_outline_that_the_server_closes(strokes):
    dock, mouse = strokes.dock, strokes.mouse
    strokes.hints.place(dock, "lasso", True)
    assert dock.interaction_mode == "lasso"
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    places = [(30 + 14 * np.cos(a), 24 + 12 * np.sin(a)) for a in angles]
    # With the button still down the outline is on the slice, and it is no hint yet:
    # an Update or a prompt now sends what was finished before.
    assert not mouse.mouse("press", *places[0])
    assert not any(mouse.mouse("move", *place) for place in places[1:60])
    (unfinished,) = strokes.scene.nodes
    assert dock.selected_hint() is unfinished and len(unfinished.points) > 20
    assert strokes.listed() == [] and dock.region_nodes == []
    assert not any(mouse.mouse("move", *place) for place in places[60:])
    assert not mouse.mouse("release", *places[-1])
    (node,) = dock.region_nodes
    assert node is unfinished
    assert node.kind == "vtkMRMLMarkupsClosedCurveNode" and node.name == "Spleen · lasso"
    assert node.attributes["MONAILabel.Kind"] == "lasso"
    (item,) = strokes.listed()
    ring = np.asarray(item["coordinates"])
    assert (item["kind"], item["positive"]) == ("lasso", True) and 8 <= len(ring) <= 40
    # The first vertex is not repeated at the end.
    assert np.linalg.norm(ring[0] - ring[-1]) > 0.5 and np.all(ring[:, 2] == 5)
    assert np.abs(np.hypot((ring[:, 0] - 30) / 14, (ring[:, 1] - 24) / 12) - 1).max() < 0.06
    # A click, or a line that goes out and back, encloses nothing: no lasso is kept.
    for places in ([(5, 5)], [(5, 5), (25, 5), (5, 5)], [(5, 5), (15, 5), (25, 5)]):
        strokes.errors.clear()
        assert mouse.drag(places) == [False] * (len(places) + 1)
        assert strokes.errors == ["Draw a lasso that encloses an area."], places
        assert len(dock.region_nodes) == 1 and len(strokes.scene.nodes) == 1


def test_slicer_stroke_tool_leaves_the_mouse_to_slicer_when_it_must(strokes):
    dock, mouse = strokes.dock, strokes.mouse
    strokes.hints.place(dock, "scribble", True)
    places = [(10, 10), (20, 14), (30, 10)]
    # A request on its way, Slicer's own drags with a modifier, and a vertex of a placed
    # hint under the cursor, which the drag then moves.
    held = strokes.scene.place("vtkMRMLMarkupsCurveNode", [[1, 1, 5]], Kind="scribble")
    dock.region_nodes.append(held)
    for name, setup, restore in (
        (
            "request",
            lambda: setattr(dock, "future", object()),
            lambda: setattr(dock, "future", None),
        ),
        ("job", lambda: setattr(dock, "job_id", "job"), lambda: setattr(dock, "job_id", None)),
        (
            "loading",
            lambda: setattr(dock, "loading", True),
            lambda: setattr(dock, "loading", False),
        ),
        ("Shift", lambda: mouse.held.add("Shift"), mouse.held.clear),
        ("Control", lambda: mouse.held.add("Control"), mouse.held.clear),
        ("Alt", lambda: mouse.held.add("Alt"), mouse.held.clear),
        (
            "vertex",
            lambda: setattr(held.display, "hovered", Display.ComponentControlPoint),
            lambda: setattr(held.display, "hovered", Display.ComponentNone),
        ),
    ):
        setup()
        assert mouse.drag(places) == [True] * 4, name
        assert dock.region_nodes == [held] and len(strokes.scene.nodes) == 1, name
        restore()
    # The vertex of a hint that is hidden with its label takes no drag.
    held.display.hovered, held.display.visible = Display.ComponentControlPoint, False
    assert mouse.drag(places) == [False] * 4 and len(dock.region_nodes) == 2
    # A view that shows no source slice cannot take a stroke: the tool is put down.
    strokes.scope[0] = None
    assert mouse.mouse("press", 10, 10) and strokes.errors == ["Select a source slice first."]
    strokes.turn()
    assert dock.stroke_tool is None and dock.interaction_mode == "navigate"
    assert not mouse.observers and len(dock.region_nodes) == 2


@pytest.mark.parametrize(
    "ending", ["button", "escape", "effect", "placement", "window_level", "update", "target"]
)
def test_slicer_stroke_tool_is_put_down_and_takes_its_unfinished_stroke(strokes, ending):
    dock, hints, mouse = strokes.dock, strokes.hints, strokes.mouse
    hints.place(dock, "lasso", True)
    assert len(mouse.observers) == 4 and len(strokes.interaction.observers) == 1
    assert len(strokes.editor_node.observers) == 1
    # A stroke is under way when the tool is put down.
    mouse.mouse("press", 10, 10)
    mouse.mouse("move", 20, 12)
    assert len(strokes.scene.nodes) == 1 and not dock.region_nodes
    if ending == "button":
        # The panel does this for the tool's own button and for Escape in the panel.
        hints.cancel_placement(dock)
    elif ending == "escape":
        mouse.key = "Escape"
        mouse.notify("key")
    elif ending == "effect":
        strokes.editor_node.effect = "Paint"
        strokes.editor_node.notify("modified")
    elif ending == "placement":
        strokes.interaction.SetCurrentInteractionMode(strokes.interaction.Place)
    elif ending == "window_level":
        # A mouse mode of Slicer's own takes the drags, as a placement does.
        strokes.interaction.SetCurrentInteractionMode(strokes.interaction.AdjustWindowLevel)
    elif ending == "update":
        # An update in place starts with the helper of the new release.
        strokes.strokes.stop(dock)
        hints.cancel_placement(dock)
    else:
        hints.place(dock, "scribble", True)
        hints.cancel_placement(dock)
    strokes.turn()
    assert dock.stroke_tool is None and dock.interaction_mode == "navigate"
    assert not any(button.checked for button in dock.hint_buttons.values())
    assert not mouse.observers and not strokes.interaction.observers
    assert not strokes.editor_node.observers and strokes.cursors[-1] is None
    assert not strokes.scene.nodes and not dock.region_nodes
    assert mouse.drag([(10, 10), (20, 14), (30, 10)]) == [True] * 4 and not strokes.scene.nodes
    # Keys other than Escape, and a segment editor without an effect, change nothing.
    hints.place(dock, "scribble", True)
    mouse.key = "f"
    mouse.notify("key")
    strokes.editor_node.notify("modified")
    strokes.turn()
    assert dock.interaction_mode == "positive_scribble" and dock.stroke_tool is not None


def test_slicer_stroke_tool_needs_a_model_that_declares_it(strokes):
    dock, hints = strokes.dock, strokes.hints
    for key in STROKE_INPUTS:
        del dock.hint_specification["inputs"][key]
    for kind, positive in (("scribble", True), ("scribble", False), ("lasso", True)):
        with pytest.raises(ValueError, match="The selected model does not accept this input."):
            hints.place(dock, kind, positive)
    assert dock.stroke_tool is None and not strokes.mouse.observers
    assert dock.interaction_mode == "navigate"


def test_slicer_lists_strokes_with_the_other_hints_of_the_sample(strokes):
    dock, scene = strokes.dock, strokes.scene
    spleen = {"Target": "Spleen", "AssetID": "sample", "ProjectID": "project"}
    scribble = scene.place(
        "vtkMRMLMarkupsCurveNode", [[4, 4, 5], [9, 6.5, 5], [12, 4, 5]], Kind="scribble", **spleen
    )
    exclude = scene.place(
        "vtkMRMLMarkupsCurveNode", [[20, 20, 5]], Kind="scribble", Polarity="exclude", **spleen
    )
    lasso = scene.place(
        "vtkMRMLMarkupsClosedCurveNode",
        [[30, 10, 6], [40, 10, 6], [40, 20, 6], [30, 20, 6]],
        Kind="lasso",
        **{**spleen, "Target": "Liver"},
    )
    box = scene.place(
        "vtkMRMLMarkupsClosedCurveNode", [[1, 2, 5], [8, 2, 5], [8, 9, 5], [1, 9, 5]], **spleen
    )
    points = scene.place("vtkMRMLMarkupsFiducialNode", [[3, 3, 5]], **spleen)
    # Not hints of this sample: another sample's stroke, a curve without the mark, a lasso
    # that lost vertices and a stroke that left the scene.
    other = scene.place(
        "vtkMRMLMarkupsCurveNode", [[1, 1, 5]], Kind="scribble", **{**spleen, "AssetID": "other"}
    )
    plain = scene.place("vtkMRMLMarkupsCurveNode", [[1, 1, 5], [2, 2, 5]], **spleen)
    broken = scene.place(
        "vtkMRMLMarkupsClosedCurveNode", [[1, 1, 5], [2, 2, 5]], Kind="lasso", **spleen
    )
    removed = scene.place("vtkMRMLMarkupsCurveNode", [[1, 1, 5]], Kind="scribble", **spleen)
    scene.RemoveNode(removed)
    dock.region_nodes = [scribble, exclude, lasso, box, points, other, plain, broken, removed]
    dock.select_hint(lasso)
    listed, handles = strokes.hints.inventory(dock)
    # In the order they were drawn, which is the order the model replays strokes in. The
    # names Slicer gives its nodes would put the lasso first, and a tenth stroke second.
    assert [item["id"] for item in listed] == [
        scribble.GetID(),
        exclude.GetID(),
        lasso.GetID(),
        box.GetID(),
        points.GetID() + ":" + points.GetNthControlPointID(0),
    ]
    assert [item["id"] for item in listed] != sorted(item["id"] for item in listed)
    found = {item["id"]: item for item in listed}
    assert found[scribble.GetID()] == {
        "id": scribble.GetID(),
        "target": "Spleen",
        "kind": "scribble",
        "coordinates": [[4, 4, 5], [9, 6.5, 5], [12, 4, 5]],
        "positive": True,
        "selected": False,
    }
    assert found[exclude.GetID()]["positive"] is False
    assert found[lasso.GetID()] == {
        "id": lasso.GetID(),
        "target": "Liver",
        "kind": "lasso",
        "coordinates": [[30, 10, 6], [40, 10, 6], [40, 20, 6], [30, 20, 6]],
        "positive": True,
        "selected": True,
    }
    # A closed curve without the mark stays the box it always was.
    assert found[box.GetID()]["kind"] == "box"
    assert found[box.GetID()]["coordinates"] == [[1, 2, 5], [8, 9, 5]]
    assert sorted(item["kind"] for item in listed) == [
        "box",
        "lasso",
        "point",
        "scribble",
        "scribble",
    ]
    # The chat's clear phrases name hints by these ids. A stroke goes as a whole.
    assert handles[scribble.GetID()] == (scribble, None) and handles[lasso.GetID()] == (lasso, None)
    assert strokes.strokes.kind(box) is None and strokes.strokes.kind(plain) is None
    assert strokes.strokes.kind(lasso) == "lasso" and strokes.strokes.kind(exclude) == "scribble"
    # Only the strokes of the active label are shown, like its points and boxes.
    strokes.hints.show_target(dock, "liver")
    assert [node.display.visible for node in (scribble, exclude, lasso, box)] == [
        False,
        False,
        True,
        False,
    ]
    strokes.hints.show_target(dock)
    assert all(node.display.visible for node in (scribble, exclude, lasso, box))


def test_slicer_sends_no_more_stroke_vertices_than_a_request_may_carry(strokes):
    dock, scene = strokes.dock, strokes.scene
    for row in range(20):
        dock.region_nodes.append(
            scene.place(
                "vtkMRMLMarkupsCurveNode",
                [[step * 0.1, row, 5] for step in range(600)],
                Kind="scribble",
                Target="Spleen",
            )
        )
    short = scene.place("vtkMRMLMarkupsCurveNode", [[1, 30, 5], [2, 31, 5]], Kind="scribble")
    dock.region_nodes.append(short)
    listed = {item["id"]: item["coordinates"] for item in strokes.listed()}
    assert len(listed) == 21 and listed[short.GetID()] == [[1, 30, 5], [2, 31, 5]]
    long = [points for identifier, points in listed.items() if identifier != short.GetID()]
    lengths = [len(points) for points in long]
    assert max(lengths) <= 256 and sum(lengths) + 2 <= 4096 and min(lengths) >= 100
    for points in long:
        # A thinned stroke keeps its ends and its order.
        assert points[0][0] == 0 and points[-1][0] == pytest.approx(59.9)
        assert all(a[0] < b[0] for a, b in zip(points, points[1:], strict=False))
    # The same strokes give the same list, so a reply can be checked against it.
    assert strokes.listed() == strokes.listed()


def test_slicer_stroke_is_reduced_to_the_vertices_that_keep_its_shape(strokes):
    simplify = strokes.geometry.simplify_stroke
    xs = np.linspace(0, 100, 4000)
    wave = np.stack([xs, 30 + 20 * np.sin(xs / 9), np.full_like(xs, 7)], axis=1)
    kept = np.asarray(simplify(wave.tolist()))
    assert 10 <= len(kept) <= 80 and np.all(np.diff(kept[:, 0]) > 0)
    np.testing.assert_array_equal(kept[[0, -1]], wave[[0, -1]])
    assert off_line(wave, kept) <= 0.5 + 1e-9
    # A straight drag is its two ends, a resting mouse one vertex, and nothing stays nothing.
    assert simplify([[0, 0, 7], [1, 1, 7], [2, 2, 7], [9, 9, 7]]) == [[0, 0, 7], [9, 9, 7]]
    assert simplify([[3, 4, 7]] * 5) == [[3, 4, 7]] and simplify([]) == []
    # A loop that returns to its start keeps its outline.
    angles = np.linspace(0, 2 * np.pi, 400)
    loop = np.stack([40 + 10 * np.cos(angles), 40 + 10 * np.sin(angles), np.zeros(400)], axis=1)
    ring = np.asarray(simplify(loop.tolist()))
    assert 8 <= len(ring) <= 40
    assert np.abs(np.hypot(ring[:, 0] - 40, ring[:, 1] - 40) - 10).max() < 1e-6
    # However ragged the drag, a stroke has at most the vertices one hint may carry.
    ragged = np.random.default_rng(7).uniform(0, 500, (5000, 3))
    for limit in (256, 64):
        capped = simplify(ragged.tolist(), tolerance=0.0, limit=limit)
        assert limit / 2 < len(capped) <= limit
        assert capped[0] == ragged[0].tolist() and capped[-1] == ragged[-1].tolist()


def test_slicer_strokes_are_thinned_longest_first_to_fit_a_request(strokes):
    fit = strokes.geometry.fit_strokes

    def stroke(length, row):
        return [[float(step), float(row), 3.0] for step in range(length)]

    given = [stroke(700, 0), stroke(9, 1), stroke(256, 2), stroke(1, 3), stroke(3, 4)]
    fitted = fit(given)
    # Only the stroke over the limit of one hint is touched.
    assert [len(points) for points in fitted] == [176, 9, 256, 1, 3] and fitted[1:] == given[1:]
    assert fitted[0][0] == given[0][0] and fitted[0][-1] == given[0][-1]
    many = fit([stroke(256, row) for row in range(40)])
    lengths = [len(points) for points in many]
    assert sum(lengths) <= 4096 and max(lengths) - min(lengths) <= 128 and min(lengths) >= 64
    # The longest is halved first, then the next longest, until the request fits.
    assert [len(points) for points in fit(given, total=300)] == [89, 9, 129, 1, 3]
    with pytest.raises(ValueError, match="Clear some scribbles or lassos before sending more."):
        fit([stroke(3, row) for row in range(40)], total=100)


def test_slicer_finds_a_result_where_it_is_largest_unless_a_view_shows_it(strokes):
    place = strokes.geometry.result_place

    def axial(k, corner=(0, 0), zoom=1.0, size=(40, 30)):
        """A view of slice k, whose pixel (x, y) lies in voxel (x, y) / zoom + corner."""
        step = 1 / zoom
        rows = [[step, 0, 0, corner[0]], [0, step, 0, corner[1]], [0, 0, 1, k], [0, 0, 0, 1]]
        return np.array(rows), *size

    def coronal(j):
        return np.array([[1.0, 0, 0, 0], [0, 0, 1, j], [0, 1, 0, 0], [0, 0, 0, 1]]), 40, 12

    def sagittal(i):
        return np.array([[0, 0, 1.0, i], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]), 30, 12

    empty = np.zeros((40, 30, 12), np.uint8)
    result = empty.copy()
    result[10:14, 8:12, 5] = 1
    result[8:17, 6:15, 7] = 1
    result[10:14, 8:12, 9] = 1
    # No view shows any of it: the middle of the slice on which it is largest.
    away = [axial(2), coronal(25), sagittal(35)]
    assert place(empty, result, away) == [12, 10, 7]
    assert place(empty, result, []) == [12, 10, 7]
    # One view that shows part of it is enough to leave every view where it is.
    assert place(empty, result, [axial(5), coronal(25), sagittal(35)]) is None
    assert place(empty, result, [axial(2), coronal(14), sagittal(35)]) is None
    assert place(empty, result, [axial(2), coronal(25), sagittal(16)]) is None
    # A view shows the slice that its plane lies in, also between two slice centres.
    assert place(empty, result, [axial(5.6)]) == [12, 10, 7]
    assert place(empty, result, [axial(6.6)]) is None
    # A view of the right slice that was moved or zoomed away from the result shows none of it.
    assert place(empty, result, [axial(7, corner=(17, 0))]) == [12, 10, 7]
    assert place(empty, result, [axial(7, corner=(16, 0))]) is None
    assert place(empty, result, [axial(7, corner=(30, 20), zoom=8)]) == [12, 10, 7]
    assert place(empty, result, [axial(7, corner=(10, 8), zoom=8)]) is None
    # An empty result, the same answer again and one that only removed voxels move nothing.
    for before, after in ((empty, empty), (result, result), (result, empty)):
        assert place(before, after, away) is None
    # What the mask held before is not the result, however much of it a view shows.
    earlier = empty.copy()
    earlier[20:30, 10:20, 2] = 2
    later = earlier.copy()
    later[30:33, 3:6, 10] = 1
    assert place(earlier, later, away) == [31, 4, 10]
    # A voxel that changed its label is part of the result.
    relabelled = earlier.copy()
    relabelled[20:22, 10:12, 2] = 1
    assert place(earlier, relabelled, away) is None
    assert place(earlier, relabelled, [axial(4)]) == [20, 10, 2]
    # Two separate parts on the largest slice: the place is on one of them, not between.
    parts = empty.copy()
    parts[4:8, 10:14, 7] = 1
    parts[30:34, 10:14, 7] = 1
    parts[14:19, 10:15, 3] = 1
    found = place(empty, parts, away)
    assert found == [7, 11, 7] and parts[tuple(found)] == 1
    # The larger part draws the place to itself.
    parts[30:35, 10:14, 7] = 1
    assert place(empty, parts, away) == [30, 11, 7]


def bridge_dock(strokes, **state):
    """The panel itself, as far as a prompt and its reply need it."""
    dock = strokes.dock_type.__new__(strokes.dock_type)
    sent, messages = [], []
    values = dict(
        context={},
        conversation_id=None,
        conversation_asset_id=None,
        asset=None,
        volume=None,
        project={"id": "project", "defaults": {}, "labels": []},
        project_id="project",
        can_annotate=True,
        can_review=False,
        review_mode=False,
        interaction_mode="lasso",
        interaction_target="Spleen",
        hint_specification=None,
        hint_scope_value="current_slice",
        models=SimpleNamespace(currentData=None, findData=lambda value: -1),
        prompt=SimpleNamespace(toPlainText=lambda: "Clear the scribbles.", clear=lambda: None),
        hint_target=SimpleNamespace(
            blockSignals=lambda blocked: None, setEditText=lambda text: None
        ),
        current_slice=lambda: None,
        selected_hint=lambda: None,
        append_message=lambda role, text: messages.append(text),
        request=lambda path, body=None: sent.append((path, body)),
        run=lambda work, callback: work(),
    )
    vars(dock).update(values | state)
    return dock, sent, messages


def test_slicer_says_one_voxel_and_one_slice_of_one(strokes, monkeypatch):
    import hashlib

    mask = np.zeros((4, 4, 3), np.uint8)
    mask[1, 1, 1] = 1
    segmentation = object()
    dock, _sent, messages = bridge_dock(
        strokes,
        asset={"id": "sample", "revision": 2, "affine": AFFINE.tolist()},
        volume=SimpleNamespace(GetParentTransformNode=lambda: None),
        project={
            "id": "project",
            "defaults": {},
            "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}],
        },
        current_mask=lambda: mask,
        before_prediction=hashlib.sha256(mask.tobytes()).hexdigest(),
        segmentation=segmentation,
        editor=SimpleNamespace(
            segmentationNode=lambda: segmentation, saveStateForUndo=lambda: None
        ),
        apply_mask=lambda updated, edit=True: None,
        proposal_id=None,
        region_nodes=[],
        select_hint=lambda node: None,
    )
    # The scene has no slice view to bring the answer into.
    views = SimpleNamespace(getNodesByClass=lambda kind: [])
    monkeypatch.setattr(sys.modules["slicer"], "util", views, raising=False)
    sample = {"project_id": "project", "asset_id": "sample", "base_revision": 2}
    assert dock.clear_segments(sample | {"label_ids": [1]}) == (
        'Cleared Spleen throughout the volume (1 voxel). Say "undo" to restore. '
        "This is a local edit until you submit."
    )
    dock.proposed(({"id": "p1", "label_ids": [1], "all_slices": True} | sample, mask))
    assert messages[-1] == (
        "Proposal applied to all slices: 1 labeled voxel. Inspect the colored overlay and "
        "correct it in Segment Editor before submission."
    )
    # A ROI over a range of one slice names that slice.
    region = {"slice": {"index": 2}, "end_index": 2, "target": "spleen", "bounds": None}
    dock.roi_proposed(region)
    assert messages[-1] == "No spleen was detected on slice 3. No ROI was added."
    monkeypatch.setattr(
        sys.modules["vtk"],
        "vtkMatrix4x4",
        lambda: SimpleNamespace(SetElement=lambda i, j, value: None),
        raising=False,
    )
    add = strokes.scene.AddNewNodeByClass

    def add_roi(kind, name=""):
        node = add(kind, name)
        node.SetAndObserveObjectToNodeMatrix = node.SetSize = lambda *values: None
        return node

    strokes.scene.AddNewNodeByClass = add_roi
    found = {"bounds": [[1, 1, 2], [2, 2, 2]], "asset_id": "sample", "id": "r1"}
    dock.roi_proposed(region | found | {"detected_slices": 1})
    assert messages[-1] == (
        "Added an editable spleen ROI spanning slice 3 (numbered from 1). Target detected on "
        "1 of 1 slice; width and height enclose all detections. Save the Slicer scene to "
        "retain ROI edits. ROIs are not segmentation labels."
    )
    dock.roi_proposed(region | found | {"end_index": 4, "detected_slices": 2})
    assert messages[-1].startswith(
        "Added an editable spleen ROI spanning slices 3–5 (numbered from 1). Target detected "
        "on 2 of 3 slices; width"
    )


def test_slicer_tells_the_assistant_that_it_draws_strokes(strokes):
    for state in ({}, {"can_annotate": False, "can_review": True, "review_mode": True}):
        dock, sent, _messages = bridge_dock(strokes, **state)
        dock.send_prompt()
        ((path, body),) = sent
        assert path == "/api/projects/project/assistant"
        actions = body["context"]["viewer_actions"]
        # Without this the chat tool refuses the stroke modes, as it does for an older viewer.
        assert "stroke_prompts" in actions and len(actions) == len(set(actions)) <= 16
        assert {"edit_spatial_prompts", "set_interaction_mode"} <= set(actions)
        assert body["context"]["interaction_mode"] == "lasso"


@pytest.mark.parametrize(
    "state, offered",
    [
        # A manager has both roles. What the chat may do follows the session, not the roles.
        ({"can_annotate": True, "can_review": True}, {"submit"}),
        ({"can_annotate": False, "can_review": True}, set()),
        ({"can_annotate": True, "can_review": True, "review_mode": True}, {"review_annotation"}),
        ({"can_annotate": True, "can_review": False, "review_mode": True}, set()),
    ],
)
def test_slicer_offers_the_chat_a_review_decision_in_review_mode_only(strokes, state, offered):
    dock, sent, _messages = bridge_dock(strokes, **state)
    dock.send_prompt()
    ((_path, body),) = sent
    assert set(body["context"]["viewer_actions"]) & {"submit", "review_annotation"} == offered


def test_slicer_refuses_a_review_reply_that_reaches_an_annotation_session(strokes):
    import hashlib

    mask = np.zeros((4, 4, 3), np.uint8)
    reply = {
        "message": "Recording the review decision in your viewer.",
        "data": {
            "client_action": "review_annotation",
            "project_id": "project",
            "asset_id": "sample",
            "base_revision": 2,
            "annotation_id": "a2",
            "verdict": "changes_requested",
            "comment": "Trim the pole",
        },
    }
    dock, sent, messages = bridge_dock(
        strokes,
        can_review=True,
        asset={"id": "sample", "project_id": "project", "revision": 2, "annotation_id": "a2"},
        current_mask=lambda: mask,
        before_prediction=hashlib.sha256(mask.tobytes()).hexdigest(),
        decision=None,
    )
    dock.replied(reply)
    assert messages == [
        "Review decisions are recorded in review mode. Open this sample from Reviews to decide "
        "on it. Nothing was recorded here."
    ]
    assert sent == [] and dock.decision is None
    # The same reply in a review session of the same account is the reviewer's decision.
    dock.review_mode = True
    dock.replied(reply)
    assert sent == [
        (
            "/api/annotations/a2/decision",
            {"verdict": "changes_requested", "comment": "Trim the pole", "decision_id": None},
        )
    ]
    assert len(messages) == 1


def test_slicer_chat_picks_up_a_stroke_tool_by_the_name_of_its_mode(strokes):
    dock, _sent, messages = bridge_dock(strokes)
    placed = []
    strokes.hints.place = lambda dock, kind, positive: placed.append((kind, positive))
    strokes.hints.check = lambda dock, expected, scope: {}
    dock.checked_edit_mask = lambda action: None
    for mode, tool in strokes.hints.TOOLS.items():
        dock.replied(
            {
                "message": "Draw on the slice.",
                "data": {
                    "client_action": "set_interaction_mode",
                    "mode": mode,
                    "target": "Liver",
                    "expected": [],
                    "slice": {"axis": 2, "index": 5},
                },
            }
        )
        assert placed[-1] == tool and dock.interaction_target == "Liver"
    assert len(placed) == 6 and messages == ["Draw on the slice."] * 6


def test_slicer_chat_clears_strokes_and_box_removal_leaves_a_lasso(strokes):
    dock, scene, hints = strokes.dock, strokes.scene, strokes.hints
    spleen = {"Target": "Spleen", "AssetID": "sample", "ProjectID": "project"}
    scribble = scene.place(
        "vtkMRMLMarkupsCurveNode", [[4, 4, 5], [9, 6, 5]], Kind="scribble", **spleen
    )
    lasso = scene.place(
        "vtkMRMLMarkupsClosedCurveNode",
        [[30, 10, 5], [40, 10, 5], [40, 20, 5]],
        Kind="lasso",
        **spleen,
    )
    box = scene.place(
        "vtkMRMLMarkupsClosedCurveNode", [[1, 2, 5], [8, 2, 5], [8, 9, 5], [1, 9, 5]], **spleen
    )
    dock.region_nodes = [scribble, lasso, box]
    dock.checked_edit_mask = lambda action: None
    hints.place(dock, "scribble", True)
    action = {
        "expected": strokes.listed(),
        "slice": dict(strokes.scope[0]),
        "remove": [scribble.GetID()],
        "upsert": [],
    }
    text = hints.apply(dock, action)
    assert "1 removed" in text and dock.region_nodes == [lasso, box]
    assert scribble.GetScene() is None and dock.stroke_tool is None
    # Hints that changed since the request are never cleared by its reply.
    with pytest.raises(RuntimeError, match="spatial hints or their selection changed"):
        hints.apply(dock, action)
    # "Remove the spleen boxes" is about boxes: the lasso is a closed curve but a hint.
    panel = strokes.dock_type.__new__(strokes.dock_type)
    vars(panel).update(
        can_annotate=True,
        asset={"id": "sample"},
        project_id="project",
        region_nodes=[lasso, box],
        volume=SimpleNamespace(GetParentTransformNode=lambda: None),
    )
    request = {
        "asset_id": "sample",
        "project_id": "project",
        "target": "Spleen",
        "all_matches": True,
    }
    assert panel.remove_regions(request) == "Removed 1 Spleen bounding box."
    assert panel.region_nodes == [lasso] and lasso.GetScene() is scene


@pytest.mark.parametrize("scope", ["current_slice", "full"])
def test_slicer_strokes_reach_the_model_of_a_real_server_and_chat_follows(
    strokes, http, client, model_process, scope
):
    import gzip

    import nibabel as nib

    from monailabel.core.chat import ChatMessage, ToolCall

    hints, mouse, tools = strokes.hints, strokes.mouse, strokes.dock
    services = http.app.state.services
    services.presets.enabled = True
    project = client.post(
        "/api/projects",
        {
            "name": "Slicer strokes",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 1, "name": "Spleen"},
                {"id": 2, "name": "Liver"},
            ],
        },
    )
    upload = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "strokes.nii.gz"},
        content=gzip.compress(nib.Nifti1Image(np.zeros(SHAPE, np.int16), AFFINE).to_bytes()),
    )
    assert upload.status_code == 201, upload.text
    asset = upload.json()
    assert asset["spatial_shape"] == SHAPE and np.allclose(asset["affine"], AFFINE)
    models = {m["provider"]: m for m in client.get(f"/api/projects/{project['id']}/models")}
    # The declaration of the server decides which tools the panel has.
    vars(tools).update(asset=asset, project_id=project["id"])
    tools.hint_specification = models["sam2"]["interaction"]
    with pytest.raises(ValueError, match="The selected model does not accept this input."):
        hints.place(tools, "lasso", True)
    tools.hint_specification = models["nninteractive"]["interaction"]
    for key in STROKE_INPUTS:
        assert tools.hint_specification["inputs"][key] == "slice"

    # Drawn with the tools, in this order, on the slice that is shown.
    hints.place(tools, "scribble", True)
    mouse.drag([(30, 6), (30, 12), (30, 18)])
    hints.place(tools, "lasso", True)
    mouse.drag([(20, 10), (40, 10), (40, 30), (20, 30)])
    hints.place(tools, "scribble", False)
    mouse.drag([(50, 40), (56, 40)])
    tools.interaction_target = "Liver"
    hints.place(tools, "lasso", True)
    mouse.drag([(2, 2), (8, 2), (8, 8), (2, 8)])
    tools.interaction_target = "Spleen"
    hints.cancel_placement(tools)
    include, lasso, exclude, liver = tools.region_nodes
    # One more of an earlier slice, as the scene keeps it.
    above = strokes.scene.place(
        "vtkMRMLMarkupsCurveNode",
        [[12, 3, 7], [12, 9, 7]],
        Kind="scribble",
        Polarity="include",
        Target="Spleen",
        AssetID=asset["id"],
        ProjectID=project["id"],
    )
    tools.region_nodes.append(above)
    drawn = {item["id"]: item for item in strokes.listed()}
    assert list(drawn) == [node.GetID() for node in (include, lasso, exclude, liver, above)]

    shown = {"axis": 2, "index": 5, "window": [0, 100]}
    panel, sent, messages = bridge_dock(
        strokes,
        **vars(tools)
        | dict(
            project=client.get(f"/api/projects/{project['id']}"),
            context={"asset_id": asset["id"]},
            current_slice=lambda: dict(shown),
            current_mask=lambda: np.zeros(SHAPE, np.uint8),
            checked_edit_mask=lambda action: None,
            models=SimpleNamespace(
                currentData=models["nninteractive"]["id"],
                findData=lambda value: 0,
                setCurrentIndex=lambda index: None,
            ),
            hint_scope_value=scope,
            interaction_mode="navigate",
        ),
    )
    panel.send_prompt(spatial_update=True)
    ((path, body),) = sent
    assert path == f"/api/projects/{project['id']}/spatial-inference" and body["scope"] == scope
    assert body["context"]["spatial_objects"] == list(drawn.values())
    result = client.wait(client.post(path, body)["job_id"])
    recorded = client.get("/api/proposals/" + result["proposal_id"])["spatial_prompt"]

    def as_recorded(node):
        item = drawn[node.GetID()]
        return {"coordinates": item["coordinates"], "positive": item["positive"]}

    # The server records the vertices it was sent: those of the target, of the open slice
    # or of the volume, in the order of drawing.
    whole = scope == "full"
    assert recorded["lassos"] == [as_recorded(lasso)]
    assert recorded["scribbles"] == [as_recorded(n) for n in (include, exclude, *[above][:whole])]
    assert recorded["box"] is None and recorded["points"] == []
    # The model is given each stroke as its own pixels: what includes first.
    (given,) = model_process
    assert given[0] == recorded
    assert [(kind, positive) for kind, positive, _voxels in given[1]] == [
        ("lasso", True),
        ("scribble", True),
        ("scribble", False),
        *[("scribble", True)][:whole],
    ]
    filled, line, excluded = (voxels for _kind, _positive, voxels in given[1][:3])
    assert {k for _i, _j, k in filled | line | excluded} == {5}
    assert (30, 20, 5) in filled and (25, 25, 5) in filled and (45, 20, 5) not in filled
    assert {(30, j, 5) for j in range(6, 19)} <= line and (53, 40, 5) in excluded
    assert client.get("/api/assets/" + asset["id"])["revision"] == 0

    def ask(words, name, arguments):
        services.assistants.provider.queue.append(
            ChatMessage(
                role="assistant", tool_calls=[ToolCall(id=name, name=name, arguments=arguments)]
            )
        )
        panel.prompt = SimpleNamespace(toPlainText=lambda: words, clear=lambda: None)
        sent.clear()
        panel.send_prompt()
        ((path, body),) = sent
        reply = client.post(path, body)
        # The hints come back as they were sent, so the panel knows nothing changed since.
        assert reply["data"]["expected"] == body["context"]["spatial_objects"]
        panel.replied(reply)
        return reply["data"]

    # The chat tool picks up a stroke tool by the name of its mode.
    for mode, words in (
        ("positive_scribble", "include scribble"),
        ("negative_scribble", "exclude scribble"),
        ("lasso", "lasso"),
    ):
        data = ask("Switch the tool.", "set_interaction_mode", {"mode": mode})
        assert data["mode"] == mode and data["target"] == "Spleen"
        assert panel.interaction_mode == mode and panel.stroke_tool is not None
        assert messages[-1] == (
            f"Activating {words} prompts for Spleen. "
            "Click or draw in the viewer, then press Update."
        )
    # And its clear phrases remove what the server names, whole strokes at a time.
    data = ask(
        "Clear the spleen scribbles.",
        "edit_spatial_prompts",
        {"operation": "clear", "kind": "scribble", "polarity": "all", "target": "Spleen"},
    )
    assert data["remove"] == [include.GetID(), exclude.GetID()] and data["upsert"] == []
    assert panel.region_nodes == [lasso, liver, above] and include.GetScene() is None
    assert panel.stroke_tool is None and "2 removed" in messages[-1]
    data = ask(
        "Clear every hint.",
        "edit_spatial_prompts",
        {
            "operation": "clear",
            "kind": "all",
            "polarity": "all",
            "all_targets": True,
            "scope": "full",
        },
    )
    assert data["remove"] == [node.GetID() for node in (lasso, liver, above)]
    assert panel.region_nodes == [] and hints.inventory(panel)[0] == []


# Submit and next, Next sample.
NOTHING = "No more samples are waiting for you in this project."


class Column:
    """The panel's vertical layout: widgets, and rows of widgets."""

    def __init__(self, *items):
        self.items = list(items)

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        item = self.items[index]
        return SimpleNamespace(layout=lambda: item if isinstance(item, Column) else None)

    def indexOf(self, widget):
        return self.items.index(widget) if widget in self.items else -1

    def insertWidget(self, index, widget):
        self.items.insert(index, widget)

    def addWidget(self, widget):
        self.items.append(widget)


class Samples(Widget):
    """The list of the project's samples, by their ids."""

    @property
    def currentData(self):
        return self.currentText or None

    def findData(self, value):
        return self.items.index(value) if value in self.items else -1

    def addItem(self, name, value):
        self.items.append(value)


@pytest.fixture
def queue(monkeypatch, tmp_path):
    """The panel over a server that keeps a queue of samples, with no Slicer behind it."""
    slicer, qt = ModuleType("slicer"), ModuleType("qt")
    qt.QPushButton = lambda text: Widget(tip="", text=text)
    for name, module in (("slicer", slicer), ("qt", qt), ("vtk", ModuleType("vtk"))):
        monkeypatch.setitem(sys.modules, name, module)
    for name in HELPERS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace = load_bridge()
    s = SimpleNamespace(
        moving=namespace["next_sample"],
        dock_type=namespace["AnnotationDock"],
        calls=[],
        messages=[],
        opened=[],
        completed=[],
        asked=[],
        answers=[],
        refuse={},
        waiting=[
            {"asset_id": "second", "name": "case-2.nii.gz"},
            {"asset_id": "third", "name": "case-3.nii.gz"},
        ],
        message=NOTHING,
    )

    def request(path, body=None, raw=False, headers=None):
        route = path.split("?")[0]
        s.calls.append((route, body if not isinstance(body, bytes) else "mask"))
        for part, error in s.refuse.items():
            if part in route:
                raise error
        if route.endswith("/next-sample"):
            s.queries = dict(pair.split("=") for pair in path.split("?")[1].split("&"))
            rest = [item for item in s.waiting if item["asset_id"] != s.queries.get("current")]
            answer = {"viewer": "slicer", "mode": s.queries["mode"], "remaining": 0, "next": None}
            if rest:
                return answer | {"next": rest[0], "remaining": len(rest) - 1, "message": None}
            return answer | {"message": s.message}
        if route.endswith("/viewer-session"):
            return {"asset_id": route.split("/")[3], "mode": body["mode"], "desktop_id": None}
        if route.endswith(("/review-mask", "/review-complete")):
            return {"id": "submitted", "revision": 2}
        if route.endswith("/decision"):
            return {"id": "decision", "revision": 1, "verdict": body["verdict"]}
        if route.endswith("/decisions"):
            return []
        if route.endswith("/image"):
            return b"nifti"
        identifier = route.split("/")[3]
        return {"id": identifier, "name": identifier, "revision": 0, "annotation_id": None}

    def run(work, callback):
        # As the panel's timer does: a failed request is reported and nothing follows it.
        try:
            callback(work())
        except Exception as error:
            dock.loading = False
            dock.report_error(error)

    def confirm(text, title):
        s.asked.append(text)
        return s.answers.pop(0)

    def opened(result):
        dock.asset = result[0]
        s.opened.append(result[0]["id"])

    def completed(title, text, offer_next=True):
        s.completed.append((title, text, offer_next))

    combo = Samples("QComboBox")
    dock = s.dock_type.__new__(s.dock_type)
    vars(dock).update(
        project_id="project",
        project={"labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}]},
        asset={"id": "first", "project_id": "project", "revision": 1, "annotation_id": "a1"},
        session_asset="first",
        future=None,
        job_id=None,
        can_annotate=True,
        can_review=True,
        proposal_id=None,
        decision=None,
        assets=combo,
        temporary=SimpleNamespace(name=str(tmp_path)),
        review_comment=SimpleNamespace(text="Checked", clear=lambda: None),
        request=request,
        run=run,
        confirm=confirm,
        opened=opened,
        submission_complete=completed,
        set_busy=lambda busy: None,
        current_mask=lambda: np.zeros((2, 2, 2), np.uint8),
        append_message=lambda role, text: s.messages.append(text),
    )
    s.dock = dock
    s.routes = lambda: [route for route, _body in s.calls]
    yield s
    for name in HELPERS:
        sys.modules.pop(name, None)


def test_slicer_next_buttons_sit_below_the_ones_they_extend(queue):
    dock = SimpleNamespace(
        save_button=Widget(), good_button=Widget(), bad_button=Widget(), review_comment=Widget()
    )
    review = Column(dock.good_button, dock.bad_button)
    dock.layout = Column(Widget(), dock.save_button, dock.review_comment, review)
    for _ in range(2):
        # An update in place asks again and adds nothing twice.
        queue.moving.add_controls(dock)
    names = ("save_next_button", "good_next_button", "bad_next_button", "next_button")
    save, good, bad, skip = (getattr(dock, name) for name in names)
    assert dock.layout.items[1:] == [
        dock.save_button,
        save,
        dock.review_comment,
        review,
        good,
        bad,
        skip,
    ]
    # The words the four viewers share, and a reviewer's decision buttons plus "and next".
    assert [button.properties["text"] for button in (save, good, bad, skip)] == [
        "Submit and next",
        "Accept current mask and next",
        "Request changes and next",
        "Next sample",
    ]
    assert [button.name for button in (save, good, bad, skip)] == [
        "monailabel-save-next",
        "monailabel-good-next",
        "monailabel-bad-next",
        "monailabel-next",
    ]
    assert all(button.toolTip for button in (save, good, bad, skip))


@pytest.mark.parametrize(
    "state,usable",
    [
        # An annotator in an annotation session: submit and go on, or skip.
        ({"can_annotate": True}, {"save_next_button", "next_button"}),
        # A reviewer in a review session, on a submitted sample.
        (
            {"can_review": True, "review_mode": True, "reviewable": True},
            {"good_next_button", "bad_next_button", "next_button"},
        ),
        # Nothing was submitted yet: a reviewer can only move on.
        ({"can_review": True, "review_mode": True}, {"next_button"}),
        # The queue is the one of the session's mode: a decision moves on only in a review.
        ({"can_review": True, "reviewable": True}, set()),
        (
            {"can_annotate": True, "can_review": True, "reviewable": True},
            {"save_next_button", "next_button"},
        ),
        ({"can_annotate": True, "review_mode": True}, set()),
        ({}, set()),
    ],
)
def test_slicer_next_buttons_follow_the_role_and_the_mode(queue, state, usable):
    names = ("save_next_button", "good_next_button", "bad_next_button", "next_button")
    dock = SimpleNamespace(
        can_annotate=state.get("can_annotate", False),
        can_review=state.get("can_review", False),
        review_mode=state.get("review_mode", False),
        leaving=None,
        **{name: Widget() for name in names},
    )
    for button in (getattr(dock, name) for name in names):
        button.setVisible = lambda shown, button=button: setattr(button, "visible", shown)
    reviewable = state.get("reviewable", False)
    queue.moving.refresh(dock, False, reviewable)
    found = {name for name in names if getattr(dock, name).enabled and getattr(dock, name).visible}
    assert found == usable
    # Nothing can be pressed while a request is on its way or a draft is being saved.
    for busy, leaving in ((True, None), (False, {"since": 0})):
        dock.leaving = leaving
        queue.moving.refresh(dock, busy, reviewable)
        assert not any(getattr(dock, name).enabled for name in names)
        assert {name for name in names if getattr(dock, name).visible} == usable


@pytest.mark.parametrize("review", [False, True])
def test_slicer_next_sample_opens_what_the_server_names(queue, review):
    dock = queue.dock
    dock.review_mode = review
    mode = "review" if review else "annotation"
    queue.moving.start(dock)
    # The server is asked in the session's mode, told what is open, and then told what
    # this viewer is about to show before anything of it is loaded.
    assert queue.queries == {"viewer": "slicer", "mode": mode, "current": "first"}
    assert queue.calls[:3] == [
        ("/api/projects/project/next-sample", None),
        ("/api/assets/second/viewer-session", {"mode": mode}),
        ("/api/assets/second", None),
    ]
    assert queue.opened == ["second"] and dock.session_asset == "second" and not queue.asked
    assert queue.messages == ["Opening the next sample: case-2. 1 more waiting."]
    # The sample list may be older than the answer: the sample is added to it.
    assert dock.assets.items == ["second"] and dock.assets.selected == [0]
    queue.moving.start(dock)
    assert queue.queries["current"] == "second" and queue.opened == ["second", "third"]
    assert queue.messages[-1] == "Opening the next sample: case-3."
    # Opening the same sample again asks for no new session.
    queue.calls.clear()
    dock.open_selected()
    assert "/api/assets/third/viewer-session" not in queue.routes()
    assert queue.opened[-1] == "third"


def test_slicer_says_what_the_server_says_when_nothing_is_waiting(queue):
    dock = queue.dock
    queue.waiting, queue.message = [], "Nothing is waiting, says the server."
    queue.moving.start(dock)
    assert queue.messages == ["Nothing is waiting, says the server."]
    assert queue.routes() == ["/api/projects/project/next-sample"]
    assert queue.opened == [] and dock.asset["id"] == "first" and not queue.completed
    # After a submission the same sentence comes with the choice to exit or keep working.
    queue.moving.start(dock, done="Annotation submitted")
    assert queue.completed == [
        ("Annotation submitted", "Nothing is waiting, says the server.", False)
    ]
    assert len(queue.messages) == 1


@pytest.mark.parametrize(
    "route,status,sentence",
    [
        ("/next-sample", 403, "Your project role does not allow this action."),
        ("/next-sample", 401, "Sign in again."),
        ("/viewer-session", 403, "Your project role does not allow this action."),
        ("/viewer-session", 404, "Asset 'second' was not found."),
        (
            "/viewer-session",
            409,
            "This desktop was opened for annotation. "
            "Open the sample from the web page to review it.",
        ),
        ("/viewer-session", 422, "Submit an annotation before opening it for review."),
    ],
)
def test_slicer_stays_on_the_sample_when_the_server_refuses_the_next(
    queue, route, status, sentence
):
    dock = queue.dock
    queue.refuse[route] = failure(status, sentence)
    queue.moving.start(dock)
    # The refusal is shown as it is, and nothing of another sample was asked for or loaded.
    assert queue.messages[-1] == sentence and queue.opened == []
    assert dock.asset["id"] == "first" and dock.session_asset == "first" and not dock.loading
    # The list of samples names no sample that was not opened.
    assert dock.assets.items == [] and dock.assets.selected == []
    assert not [
        r
        for r in queue.routes()
        if r.startswith("/api/assets/second") and r != "/api/assets/second/viewer-session"
    ]
    # Without the refusal the same request goes through.
    queue.refuse.clear()
    queue.moving.start(dock)
    assert queue.opened == ["second"]


def test_slicer_submit_and_next_moves_on_only_after_the_submission(queue):
    dock = queue.dock
    dock.save(and_next=True)
    assert queue.routes()[:3] == [
        "/api/assets/first/review-mask",
        "/api/projects/project/next-sample",
        "/api/assets/second/viewer-session",
    ]
    assert queue.queries["current"] == "first" and queue.opened == ["second"]
    # No question whether to exit: the next sample opens.
    assert queue.completed == [] and queue.messages == [
        "Revision 2 saved. Awaiting reviewer acceptance.",
        "Opening the next sample: case-2. 1 more waiting.",
    ]
    # A refused submission stays where it is and asks for nothing else.
    queue.calls.clear()
    queue.refuse["/review-mask"] = failure(409, "This sample has a newer revision. Reload it.")
    dock.save(and_next=True)
    assert queue.routes() == ["/api/assets/second/review-mask"] and queue.opened == ["second"]
    assert queue.messages[-1] == "This sample has a newer revision. Reload it."
    # A plain submit still offers what can follow, and the next sample is one of the offers.
    queue.refuse.clear()
    dock.save()
    assert queue.completed == [
        ("Annotation submitted", "Revision 2 saved. Awaiting reviewer acceptance.", True)
    ]
    assert queue.opened == ["second"]
    # The last submission of the queue says so.
    queue.waiting = []
    dock.save(and_next=True)
    assert queue.completed[-1] == ("Annotation submitted", NOTHING, False)


@pytest.mark.parametrize("verdict", ["accepted", "changes_requested"])
def test_slicer_decision_and_next_moves_on_only_after_the_decision(queue, verdict):
    dock = queue.dock
    dock.review_mode = True
    sent = (
        "/api/assets/first/review-complete"
        if verdict == "accepted"
        else "/api/annotations/a1/decision"
    )
    dock.review_decision(verdict, and_next=True)
    routes = queue.routes()
    assert routes[0] == sent and "/api/projects/project/next-sample" in routes
    assert routes.index("/api/projects/project/next-sample") < routes.index(
        "/api/assets/second/viewer-session"
    )
    assert queue.queries == {"viewer": "slicer", "mode": "review", "current": "first"}
    assert queue.opened == ["second"] and queue.completed == []
    assert queue.messages[0].startswith("Review saved: ")
    # A decision that the server refuses is not followed by another sample.
    queue.calls.clear()
    dock.asset["annotation_id"], dock.decision = "a2", None
    queue.refuse["/decision" if verdict != "accepted" else "/review-complete"] = failure(
        422, "Review each submitted region separately."
    )
    dock.review_decision(verdict, and_next=True)
    assert "/api/projects/project/next-sample" not in queue.routes()
    assert queue.opened == ["second"]
    assert queue.messages[-1] == "Review each submitted region separately."


def moving_over_drafts(viewer, queue):
    """The panel's moving on, over the real draft helper and its slot."""
    dock, slot, asked = viewer.dock, viewer.dock.request, []

    def request(path, body=None, headers=None, raw=False):
        if "/next-sample" in path:
            asked.append(path)
            return {"next": {"asset_id": "second", "name": "case-2.nii.gz"}, "remaining": 0}
        return slot(path, body, headers=headers, raw=raw)

    vars(dock).update(
        project_id="project",
        future=None,
        job_id=None,
        loading=False,
        leaving=None,
        request=request,
        set_busy=lambda busy: None,
        append_message=lambda role, text: None,
        confirm=lambda text, title: (queue.asked.append(text), queue.answers.pop(0))[1],
        open_asset=lambda identifier, name, confirmed=False: queue.opened.append(
            (identifier, confirmed)
        ),
    )

    def ticks(count=6):
        for _ in range(count):
            viewer.ticks(count=1)
            queue.moving.tick(dock)

    return dock, asked, ticks


def test_slicer_saves_edits_as_a_draft_before_it_leaves_the_sample(viewer, queue):
    dock, asked, ticks = moving_over_drafts(viewer, queue)
    dock.recovery = recovery = viewer.start()
    # An edit that the draft helper has not even noticed yet, and Next sample at once.
    viewer.mask.flat[0] = 1
    viewer.key += 1
    assert recovery.unsaved() and viewer.draft is None
    queue.moving.start(dock)
    assert asked == [] and dock.leaving
    ticks()
    # The edit is in the draft on the server before the server is asked what is next.
    assert viewer.draft is not None and viewer.content == viewer.mask.tobytes()
    assert len(asked) == 1 and queue.opened == [("second", False)] and not queue.asked
    assert dock.leaving is None and not recovery.unsaved()
    # With nothing unsaved the server is asked at once.
    queue.moving.start(dock)
    assert len(asked) == 2 and dock.leaving is None


@pytest.mark.parametrize("paused", ["earlier draft", "server down", "slot unknown"])
def test_slicer_asks_before_leaving_edits_that_cannot_be_saved(viewer, queue, paused):
    dock, asked, ticks = moving_over_drafts(viewer, queue)
    earlier = {"id": "earlier", "base_revision": 3} if paused == "earlier draft" else None
    if paused == "slot unknown":
        viewer.error = failure(500, "The server is restarting.")
    dock.recovery = recovery = viewer.start(earlier)
    if paused == "server down":
        viewer.error = failure(500, "The server is restarting.")
    viewer.mask.flat[0] = 1
    viewer.key += 1
    for answer in (False, True):
        queue.answers.append(answer)
        queue.moving.start(dock)
        ticks()
        assert dock.leaving is None and recovery.unsaved()
        assert queue.asked[-1] == (
            "Recent edits to this sample are not in your saved draft. "
            "Opening a sample now discards them."
        )
    # Declined: the sample stays and the server is not asked. Agreed: the next one opens
    # without the same question again.
    assert len(queue.asked) == 2 and len(asked) == 1 and queue.opened == [("second", True)]
    # The earlier draft that paused saving is still the one on the server.
    assert viewer.draft == earlier


def test_slicer_does_not_take_a_submitted_mask_for_unsaved_edits(viewer, queue):
    dock, asked, _ticks = moving_over_drafts(viewer, queue)
    dock.recovery = recovery = viewer.start()
    viewer.mask.flat[0] = 1
    viewer.key += 1
    # Submitted before the draft helper looked at the edit: nothing of it can be lost.
    recovery.submitted(viewer.mask.tobytes())
    assert recovery.unsaved() and not queue.moving.unsaved(dock)
    queue.moving.start(dock, done="Annotation submitted")
    assert len(asked) == 1 and queue.opened == [("second", False)] and not queue.asked
    # A later edit is one again.
    viewer.mask.flat[1] = 1
    viewer.key += 1
    assert queue.moving.unsaved(dock)


def test_slicer_draft_flush_sends_edits_without_waiting_for_a_pause(viewer):
    recovery = viewer.start()
    viewer.mask.flat[0] = 1
    viewer.key += 1
    assert recovery.flush() and viewer.draft is None
    # No second and a half of quiet is needed.
    viewer.ticks()
    assert viewer.content == viewer.mask.tobytes() and not recovery.unsaved()
    before = len(viewer.requests)
    assert recovery.flush()
    viewer.ticks()
    assert len(viewer.requests) == before, "nothing to send, nothing sent"
    # Saving that is paused stays paused: the earlier draft is the person's to give up.
    paused = viewer.start({"id": "earlier", "base_revision": 3})
    viewer.key += 1
    assert not paused.flush()
    viewer.ticks()
    assert viewer.draft == {"id": "earlier", "base_revision": 3}


@pytest.mark.parametrize(
    "state,choice,buttons",
    [
        ({}, "Next sample", ["Next sample", "Exit Slicer", "Keep working"]),
        ({}, "Keep working", ["Next sample", "Exit Slicer", "Keep working"]),
        ({}, "Exit Slicer", ["Next sample", "Exit Slicer", "Keep working"]),
        # The server has just said that nothing waits.
        ({"offer_next": False}, "Keep working", ["Exit Slicer", "Keep working"]),
        # A reviewer who decided in an annotation session has no queue there.
        ({"can_annotate": False}, "Keep working", ["Exit Slicer", "Keep working"]),
        (
            {"review_mode": True, "can_review": False},
            "Keep working",
            ["Exit Slicer", "Keep working"],
        ),
        ({"review_mode": True}, "Next sample", ["Next sample", "Exit Slicer", "Keep working"]),
    ],
)
def test_slicer_offers_the_next_sample_when_a_submission_is_complete(
    queue, monkeypatch, state, choice, buttons
):
    dock, shown, started, exits = queue.dock, [], [], []

    class Dialog:
        Information = ActionRole = AcceptRole = RejectRole = object()

        def __init__(self, parent):
            self.buttons, self.settings = [], {}
            shown.append(self)

        def __getattr__(self, name):
            # Titles, texts and the default buttons: kept for the assertions below.
            return lambda *values: self.settings.__setitem__(name, values)

        def addButton(self, text, role):
            self.buttons.append(text)
            return text

        def exec(self):
            assert not timer["active"], "the timer starts other work behind the dialog"

        def clickedButton(self):
            return choice

    timer = {"active": True}
    qt, slicer = sys.modules["qt"], sys.modules["slicer"]
    qt.QMessageBox, qt.Qt = Dialog, SimpleNamespace(PlainText=0)
    slicer.util = SimpleNamespace(mainWindow=lambda: None, exit=lambda: exits.append(1))
    monkeypatch.setattr(queue.moving, "start", lambda dock, done=None: started.append(done))
    del dock.submission_complete
    vars(dock).update(
        recovery=None,
        review_mode=state.get("review_mode", False),
        can_annotate=state.get("can_annotate", True),
        can_review=state.get("can_review", True),
        timer=SimpleNamespace(
            stop=lambda: timer.update(active=False), start=lambda: timer.update(active=True)
        ),
    )
    dock.submission_complete(
        "Annotation submitted", "Revision 2 saved.", **{"offer_next": state.get("offer_next", True)}
    )
    (dialog,) = shown
    assert dialog.buttons == buttons
    assert dialog.settings["setText"] == ("Revision 2 saved.",)
    assert dialog.settings["setEscapeButton"] == ("Keep working",)
    assert queue.messages == ["Revision 2 saved."]
    # The choice is followed only after the dialog is gone.
    assert started == (["Annotation submitted"] if choice == "Next sample" else [])
    assert exits == ([1] if choice == "Exit Slicer" else [])
    assert timer["active"] == (choice != "Exit Slicer")


def test_slicer_walks_the_queue_of_a_real_server_and_takes_its_refusals(
    queue, http, client, seeded
):
    setup, volumes = seeded
    project_id = setup["project_id"]
    dock, messages, opened = queue.dock, queue.messages, queue.opened
    masks = {
        volume["id"]: np.asarray(reference_mask(volume["id"]), dtype=np.uint8) for volume in volumes
    }

    def request(path, body=None, raw=False, headers=None):
        if body is None:
            response = http.get(path)
        elif isinstance(body, bytes):
            response = http.post(path, content=body, headers=headers)
        else:
            response = http.post(path, json=body)
        if not response.is_success:
            raise failure(response.status_code, response.json()["detail"])
        return response.content if raw else response.json()

    def waiting(mode, current=None):
        query = {"viewer": "slicer", "mode": mode} | ({"current": current} if current else {})
        return http.get(f"/api/projects/{project_id}/next-sample", params=query).json()

    first = volumes[0]["id"]
    vars(dock).update(
        request=request,
        project_id=project_id,
        project=client.get(f"/api/projects/{project_id}"),
        asset=client.get(f"/api/assets/{first}"),
        session_asset=first,
        current_mask=lambda: masks[dock.asset["id"]],
    )
    assert len(volumes) >= 3 and dock.asset["revision"] == 0

    # Next sample skips without submitting, in the order the server gives, and comes round.
    expected = waiting("annotation", first)["next"]["asset_id"]
    queue.moving.start(dock)
    assert opened == [expected] and dock.asset["id"] == expected != first
    assert client.get(f"/api/assets/{first}")["revision"] == 0
    seen = [first, expected]
    while len(seen) <= len(volumes):
        queue.moving.start(dock)
        seen.append(dock.asset["id"])
    assert seen[-1] == first and sorted(seen[:-1]) == sorted(masks)

    # Submit and next submits this sample and opens one that still waits.
    dock.save(and_next=True)
    assert client.get(f"/api/assets/{first}")["revision"] == 1
    assert dock.asset["id"] not in (first, None) and queue.completed == []
    assert messages[-2] == "Revision 1 saved. Awaiting reviewer acceptance."
    # Until none is left. The server's sentence then comes with the choice to exit.
    for _ in range(len(volumes) - 1):
        dock.save(and_next=True)
    assert [client.get(f"/api/assets/{identifier}")["revision"] for identifier in masks] == [
        1
    ] * len(masks)
    assert queue.completed == [("Annotation submitted", NOTHING, False)]
    last = dock.asset["id"]
    queue.moving.start(dock)
    assert messages[-1] == NOTHING and dock.asset["id"] == last

    # A reviewer accepts and goes on, and requests changes and goes on.
    dock.review_mode, dock.decision = True, None
    queue.completed.clear()
    reviewed = dock.asset["id"]
    dock.review_decision("accepted", and_next=True)
    decisions = client.get(f"/api/projects/{project_id}/decisions")
    assert [(d["verdict"], d["comment"]) for d in decisions] == [("accepted", "Checked")]
    assert dock.asset["id"] != reviewed and dock.asset["annotation_id"]
    assert waiting("review", dock.asset["id"])["remaining"] == len(volumes) - 3
    dock.decision = None
    dock.review_decision("changes_requested", and_next=True)
    assert len(client.get(f"/api/projects/{project_id}/decisions")) == 2
    assert queue.completed == [] or queue.completed == [("Review submitted", NOTHING, False)]

    # What the server refuses is said as it says it, and the open sample stays.
    other = client.post("/api/projects", {"name": "Another project"})
    upload = http.post(
        f"/api/projects/{other['id']}/assets/upload",
        params={"name": "elsewhere.nii.gz"},
        content=http.get(f"/api/assets/{first}/image").content,
    )
    assert upload.status_code == 201, upload.text
    stays = dock.asset["id"]
    for identifier, sentence in (
        # Nothing was submitted for it, so there is nothing to review.
        (upload.json()["id"], "Submit an annotation before opening it for review."),
        ("no-such-sample", "Asset 'no-such-sample' was not found."),
    ):
        calls = len(opened)
        dock.open_asset(identifier)
        assert messages[-1] == sentence, messages[-1]
        assert len(opened) == calls and dock.asset["id"] == stays and not dock.loading
        assert dock.session_asset == stays
    # An account that may not review gets no review queue.
    reader = client.post(
        "/api/auth/users", {"username": "reader", "password": "test-password-1234"}
    )
    client.request(
        "PUT",
        f"/api/projects/{project_id}/members",
        {"user_id": reader["id"], "roles": ["annotator"]},
    )
    signed = http.post(
        "/api/auth/login", json={"username": "reader", "password": "test-password-1234"}
    )
    assert signed.status_code == 200, signed.text
    queue.moving.start(dock)
    assert messages[-1] == "Your project role does not allow this action."
    assert dock.asset["id"] == stays


class Menu:
    """A Qt combo box as the panel's menus use it: entries with a text, data and an icon."""

    def __init__(self, panel=None):
        self.entries, self.currentIndex, self.hidden, self.panel = [], -1, False, panel
        self.typed, self.cursorPosition = "", 0

    count = property(lambda self: len(self.entries))
    currentData = property(lambda self: self.itemData(self.currentIndex))
    text = property(lambda self: self.typed)

    def clear(self):
        self.entries, self.currentIndex = [], -1

    def addItem(self, *arguments):
        icon = None if isinstance(arguments[0], str) else arguments[0]
        text, *data = arguments[icon is not None :]
        self.entries.append(SimpleNamespace(text=text, data=data[0] if data else None, icon=icon))
        if self.currentIndex < 0:
            self.setCurrentIndex(0)

    def insertSeparator(self, index):
        self.entries.insert(index, SimpleNamespace(text="—", data=None, icon=None))

    def model(self):
        # A heading: an entry that cannot be chosen, in bold.
        heading = SimpleNamespace(
            setEnabled=lambda enabled: None,
            setSelectable=lambda selectable: None,
            font=lambda: SimpleNamespace(setBold=lambda bold: None),
            setFont=lambda font: None,
        )
        return SimpleNamespace(item=lambda index: heading)

    def itemData(self, index):
        return self.entries[index].data if 0 <= index < self.count else None

    def setItemData(self, index, value):
        self.entries[index].data = value

    def findData(self, value):
        return next((i for i, e in enumerate(self.entries) if e.data == value and value), -1)

    def findText(self, text, flags=None):
        named = (i for i, e in enumerate(self.entries) if e.text.casefold() == text.casefold())
        return next(named, -1)

    def setCurrentIndex(self, index):
        # Qt writes the entry's own text into an editable menu and moves the cursor to its end.
        changed, self.currentIndex = index != self.currentIndex, index
        self.typed = self.entries[index].text if 0 <= index < self.count else ""
        self.cursorPosition = len(self.typed)
        if changed and self.panel and not getattr(self, "blocked", False):
            self.panel()

    def setEditText(self, text):
        self.typed, self.cursorPosition = text, len(text)

    def setCursorPosition(self, position):
        self.cursorPosition = position

    def lineEdit(self):
        return self

    def blockSignals(self, blocked):
        self.blocked = blocked

    def setVisible(self, shown):
        self.hidden = not shown


def test_slicer_lists_a_trained_model_once_and_each_label_behind_its_color(monkeypatch):
    slicer, qt = ModuleType("slicer"), ModuleType("qt")
    qt.QColor = lambda *color: color[0] if len(color) == 1 else None
    filled = []

    class Square:
        def __init__(self, width, height):
            assert (width, height) == (12, 12)

        def fill(self, color):
            self.color = color
            filled.append(color)

    class Icon(tuple):
        Selected, Active = "selected", "active"

        def __new__(cls, square):
            icon = super().__new__(cls, ("icon", square.color))
            icon.modes = []
            return icon

        def addPixmap(self, square, mode):
            assert square.color == self[1]
            self.modes.append(mode)

    qt.QPixmap, qt.QIcon = Square, Icon
    outlined = []
    qt.QPainter = lambda square: SimpleNamespace(
        setPen=outlined.append, drawRect=lambda *box: outlined.append(box), end=lambda: None
    )
    qt.Qt = SimpleNamespace(MatchFixedString=8)
    for name, module in (("slicer", slicer), ("qt", qt), ("vtk", ModuleType("vtk"))):
        monkeypatch.setitem(sys.modules, name, module)
    for name in HELPERS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace = load_bridge()
    dock = object.__new__(namespace["AnnotationDock"])
    configured = []
    dock.select_interaction_model = lambda *args: configured.append(dock.models.currentData)
    dock.models, dock.model_versions, dock.version_label = Menu(), Menu(), Menu()
    dock.project = {
        "labels": [
            {"id": 0, "name": "Background", "color": "#000000"},
            # The project's own color for a name the model also has a standard color for.
            {"id": 1, "name": "liver", "color": "#123456"},
        ]
    }
    trained = [
        {
            "id": f"unet-{day}",
            "name": "Spleen U-Net",
            "learner_id": "setup",
            "created_at": f"2026-12-0{day}T09:00:00Z",
        }
        for day in (1, 2, 3)
    ]
    vista = {
        "id": "vista",
        "name": "VISTA3D",
        "catalog_group": "Radiology segmentation",
        "supported_targets": ["Left kidney", "Liver", "Lesion"],
        "target_colors": {"Left kidney": "#b95d39", "Liver": "#dd8265"},
    }
    other = {"id": "other", "name": "Other U-Net", "learner_id": "other-setup"}
    dock.list_models([vista, *trained, other])
    listed = [(entry.text, entry.data) for entry in dock.models.entries]
    assert listed == [
        ("Radiology segmentation", None),
        ("VISTA3D", "vista"),
        ("—", None),
        ("Trained models", None),
        # Once, standing for its newest version.
        ("Spleen U-Net", "unet-3"),
        ("Other U-Net", "other"),
    ]

    def versions():
        return [(entry.text, entry.data) for entry in dock.model_versions.entries]

    # A model with one version has no Version menu.
    dock.models.setCurrentIndex(dock.model_index("vista"))
    dock.show_versions()
    assert versions() == [] and dock.model_versions.hidden and dock.version_label.hidden
    # The versions of the chosen model, newest first, with the day each was trained.
    dock.models.setCurrentIndex(dock.model_index("unet-3"))
    dock.show_versions()
    assert versions() == [
        ("v3 · 3 Dec 2026", "unet-3"),
        ("v2 · 2 Dec 2026", "unet-2"),
        ("v1 · 1 Dec 2026", "unet-1"),
    ]
    assert not dock.model_versions.hidden and not dock.version_label.hidden
    assert dock.model_versions.currentData == "unet-3"
    # Choosing a version makes the model's entry stand for it, and the panel follow it.
    dock.model_versions.setCurrentIndex(2)
    dock.select_version()
    assert dock.models.currentData == "unet-1" and configured == ["unet-1"]
    assert dock.model_versions.currentData == "unet-1"
    dock.select_version()
    assert configured == ["unet-1"]
    # A reply or the project's default names a version by its id: the same entry.
    index = dock.models.currentIndex
    assert dock.model_index("unet-2") == index and dock.models.currentData == "unet-2"
    assert dock.model_versions.currentData == "unet-2"
    assert dock.model_index("other") == index + 1 and dock.model_index("gone") == -1
    assert namespace["version_day"](4, {"created_at": None}) == "v4"

    # Target label: the project's color first, then the model's standard color, else none.
    assert dock.target_colors(vista) == {"left kidney": "#b95d39", "liver": "#123456"}
    icon = namespace["color_icon"]("#b95d39")
    assert icon == ("icon", "#b95d39") and filled == ["#b95d39"]
    # The same color is drawn on the row under the pointer, which Qt would tint.
    assert icon.modes == ["selected", "active"]
    box = dock.hint_target = Menu()
    box.addItem("")
    for name in vista["supported_targets"]:
        box.addItem(namespace["color_icon"](dock.target_colors(vista).get(name.casefold())), name)
    # The entry for no label has no icon. A name without a color has the outline of a square.
    assert outlined == ["#9aa9b9", (0, 0, 11, 11)]
    assert [entry.icon for entry in box.entries] == [
        None,
        ("icon", "#b95d39"),
        ("icon", "#123456"),
        ("icon", None),
    ]
    # The color beside the field is that of the label typed there, in the typed spelling.
    box.setEditText("left kidney")
    box.cursorPosition = 4
    dock.show_target_color("left kidney")
    assert (box.currentIndex, box.typed, box.cursorPosition) == (1, "left kidney", 4)
    # A name that is no entry shows no color, and the typed text stays.
    box.setEditText("Left kidney stone")
    dock.show_target_color("Left kidney stone")
    assert (box.currentIndex, box.typed) == (0, "Left kidney stone")
    assert box.entries[box.currentIndex].icon is None
    # Naming a label of the list that has no color shows the empty square.
    box.setEditText("lesion")
    dock.show_target_color("lesion")
    assert (box.currentIndex, box.typed) == (3, "lesion")
