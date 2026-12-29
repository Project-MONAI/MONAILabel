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

"""Scribble and lasso hints drawn in a Slicer slice view. Loaded in Slicer's Python.

A stroke is a markups curve on one source slice: Slicer shows it as a line, never as part
of the segmentation, saves it with the scene and lets its vertices be dragged or deleted.
"""

import geometry
import qt
import slicer
import vtk

# Model input, button title, tooltip. The icon has the name of the input.
BUTTONS = (
    ("positive_scribble", "+ Scribble", "Include scribble: drag over tissue to include"),
    ("negative_scribble", "− Scribble", "Exclude scribble: drag over tissue to exclude"),
    ("lasso", "Lasso", "Lasso: drag around the tissue to include"),
)
COLORS = {
    ("scribble", True): (0.3, 0.9, 0.4),
    ("scribble", False): (1.0, 0.3, 0.3),
    ("lasso", True): (1.0, 0.78, 0.34),
}
# Ahead of Slicer's own mouse handling and the Segment Editor's, so that a drag draws.
PRIORITY = 10.0
# A drag is reduced as it grows, so a long one stays quick to draw and to show.
PENDING = 512


def add_controls(dock):
    """Add the stroke tools after the box. Also runs on an in-place update."""
    buttons = dock.hint_buttons
    layout = dock.hint_panel.layout()
    rows = [layout.itemAt(index).layout() for index in range(layout.count())]
    row = next((r for r in rows if r and r.indexOf(buttons["box"]) >= 0), None)
    for key, title, tip in BUTTONS:
        if key in buttons:
            continue
        button = dock.hint_button(title, key)
        button.setCheckable(True)
        button.setToolTip(tip)
        # A tool appears when the selected model declares its input.
        button.hide()
        if row is None:
            layout.addWidget(button)
        else:
            row.insertWidget(max(row.indexOf(b) for b in buttons.values()) + 1, button)
        buttons[key] = button


def kind(node):
    """Whether a markup is a scribble or a lasso. A closed curve without the mark is a box."""
    value = node.GetAttribute("MONAILabel.Kind")
    return value if value in ("scribble", "lasso") and node.IsA("vtkMRMLMarkupsCurveNode") else None


def positive(node):
    return node.GetAttribute("MONAILabel.Polarity") != "exclude"


def encloses(points, axis):
    """Whether the outline through these source vertices has an area on its slice."""
    if len(points) < 3:
        return False
    a, b = (index for index in range(3) if index != axis)
    following = points[1:] + points[:1]
    doubled = sum(p[a] * q[b] - q[a] * p[b] for p, q in zip(points, following, strict=True))
    return abs(doubled) > 1e-6


def show(node, points, to_world):
    """Give the curve these source vertices, in one update of its views."""
    changing = node.StartModify()
    node.RemoveAllControlPoints()
    for point in points:
        node.AddControlPoint(vtk.vtkVector3d(*to_world.MultiplyPoint([*point, 1.0])[:3]))
    node.EndModify(changing)


class Drawing:
    """A stroke tool held in the selected slice view: every drag there adds one stroke."""

    def __init__(self, dock, kind, positive, target, cancel):
        self.dock, self.kind, self.positive, self.target = dock, kind, positive, target
        self.cancel = cancel
        widget = slicer.app.layoutManager().sliceWidget(dock.slice_view)
        self.view = widget.sliceView()
        self.slice_node = widget.mrmlSliceNode()
        self.interactor = self.view.interactor()
        self.node = None
        self.points = []
        self.scope = None
        self.tags = {
            name: self.interactor.AddObserver(event, handler, PRIORITY)
            for name, event, handler in (
                ("press", vtk.vtkCommand.LeftButtonPressEvent, self.press),
                ("move", vtk.vtkCommand.MouseMoveEvent, self.move),
                ("release", vtk.vtkCommand.LeftButtonReleaseEvent, self.release),
                ("key", vtk.vtkCommand.KeyPressEvent, self.key),
            )
        }
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        self.watched = [
            (
                interaction,
                interaction.AddObserver(interaction.InteractionModeChangedEvent, self.displaced),
            ),
            (
                dock.editor_node,
                dock.editor_node.AddObserver(vtk.vtkCommand.ModifiedEvent, self.displaced),
            ),
        ]
        self.view.setViewCursor(qt.QCursor(qt.Qt.CrossCursor))

    def stop(self):
        for tag in self.tags.values():
            self.interactor.RemoveObserver(tag)
        for node, tag in self.watched:
            node.RemoveObserver(tag)
        self.tags, self.watched = {}, []
        self.view.unsetViewCursor()
        self.discard()

    def discard(self):
        node, self.node = self.node, None
        if node is not None and node.GetScene():
            slicer.mrmlScene.RemoveNode(node)

    def leave(self):
        # The event that is being delivered ends before its observers are removed.
        qt.QTimer.singleShot(0, lambda: self.cancel() if self.dock.stroke_tool is self else None)

    def displaced(self, caller=None, event=None):
        """Another tool took the mouse: a mouse mode of Slicer's or a Segment Editor effect."""
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        if (
            # Placing a markup and adjusting window and level are drags of Slicer's own.
            interaction.GetCurrentInteractionMode() != interaction.ViewTransform
            or self.dock.editor_node.GetActiveEffectName()
        ):
            self.leave()

    def swallow(self, name):
        # Slicer and the Segment Editor would otherwise act on the same drag.
        self.interactor.GetCommand(self.tags[name]).SetAbortFlag(1)

    def grabbed(self):
        """A vertex of a placed hint is under the cursor: the drag moves it."""
        for node in self.dock.region_nodes:
            display = node.GetDisplayNode() if node.GetScene() else None
            if (
                display
                and display.GetVisibility()
                and display.GetActiveComponentType() == display.ComponentControlPoint
            ):
                return True
        return False

    def key(self, caller, event):
        if caller.GetKeySym() == "Escape":
            self.discard()
            self.leave()

    def press(self, caller, event):
        dock = self.dock
        # Slicer's own drags with a modifier key stay Slicer's.
        if caller.GetShiftKey() or caller.GetControlKey() or caller.GetAltKey():
            return
        if dock.future or dock.job_id or dock.loading or self.grabbed():
            return
        scope = dock.current_slice()
        if scope is None:
            dock.report_error("Select a source slice first.")
            self.leave()
            return
        self.scope = scope
        self.to_source = dock.source_matrix(inverse=True)
        self.to_world = dock.source_matrix()
        self.points = []
        self.node = self.create()
        self.extend(caller)
        self.swallow("press")

    def move(self, caller, event):
        if self.node is None:
            return
        self.extend(caller)
        if len(self.points) >= PENDING:
            self.points = geometry.simplify_stroke(self.points)
            show(self.node, self.points, self.to_world)
        self.swallow("move")

    def release(self, caller, event):
        if self.node is None:
            return
        self.extend(caller, end=True)
        self.swallow("release")
        node, self.node = self.node, None
        points = geometry.simplify_stroke(self.points)
        if self.kind == "lasso" and not encloses(points, self.scope["axis"]):
            slicer.mrmlScene.RemoveNode(node)
            self.dock.report_error("Draw a lasso that encloses an area.")
            return
        show(node, points, self.to_world)
        node.GetDisplayNode().SetGlyphScale(1.5)
        self.dock.region_nodes.append(node)
        self.dock.select_hint(node)

    def extend(self, caller, end=False):
        x, y = caller.GetEventPosition()
        world = self.slice_node.GetXYToRAS().MultiplyPoint([x, y, 0.0, 1.0])
        shape = self.dock.asset["spatial_shape"]
        # A stroke that leaves the image follows its edge.
        point = [
            min(max(value, 0.0), size - 1.0)
            for value, size in zip(self.to_source.MultiplyPoint(world)[:3], shape, strict=True)
        ]
        # The view shows one source slice, and the stroke belongs to exactly that slice.
        point[self.scope["axis"]] = float(self.scope["index"])
        if self.points:
            step = max(abs(a - b) for a, b in zip(point, self.points[-1], strict=True))
            # Positions closer than a voxel add nothing, except where the stroke ends.
            if step < (1e-6 if end else 1):
                return
        self.points.append(point)
        self.node.AddControlPoint(vtk.vtkVector3d(*self.to_world.MultiplyPoint([*point, 1.0])[:3]))

    def create(self):
        dock = self.dock
        closed = self.kind == "lasso"
        title = "lasso" if closed else "include scribble" if self.positive else "exclude scribble"
        node = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLMarkupsClosedCurveNode" if closed else "vtkMRMLMarkupsCurveNode",
            (self.target or "Prompt") + " · " + title,
        )
        node.SetCurveTypeToLinear()
        for name, value in {
            "Kind": self.kind,
            "Polarity": "include" if self.positive else "exclude",
            "Target": self.target,
            "AssetID": dock.asset["id"],
            "ProjectID": dock.project_id,
        }.items():
            node.SetAttribute("MONAILabel." + name, value)
        display = node.GetDisplayNode()
        color = COLORS[(self.kind, self.positive)]
        display.SetSelectedColor(*color)
        display.SetColor(*color)
        display.SetPropertiesLabelVisibility(False)
        display.SetPointLabelsVisibility(False)
        display.SetFillVisibility(False)
        display.SetLineThickness(0.4)
        # A line while it is drawn; its vertices get their handles when it is finished.
        display.SetGlyphScale(0.0)
        return node


def start(dock, kind, positive, target, cancel):
    """Hold a stroke tool until it is put down. `cancel` ends the panel's interaction mode."""
    stop(dock)
    # A brush would paint under the stroke, and a native placement would take the clicks.
    dock.editor.setActiveEffect(None)
    interaction = slicer.app.applicationLogic().GetInteractionNode()
    interaction.SetPlaceModePersistence(False)
    interaction.SetCurrentInteractionMode(interaction.ViewTransform)
    dock.stroke_tool = Drawing(dock, kind, positive, target, cancel)


def unfinished(dock):
    """The stroke that is being drawn now, if any."""
    tool = getattr(dock, "stroke_tool", None)
    return tool.node if tool is not None else None


def stop(dock):
    tool = getattr(dock, "stroke_tool", None)
    dock.stroke_tool = None
    if tool is not None:
        tool.stop()
