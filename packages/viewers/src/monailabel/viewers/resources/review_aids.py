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

"""Review aids of the Slicer panel. Loaded in Slicer's Python.

What changed since the earlier revision, the model's mask, structure coverage and pins of
the open sample, in a dock of their own. They belong to review mode: an annotation session
has no way in and no dock, and reads nothing for them. A comparison is a segmentation node
that Slicer's editors do not list: it is looked at beside the mask and is never part of
what is edited, saved as a draft or submitted. Until the dock is shown only the number of
open pins is read, and no model runs unless the person asks for a comparison.
"""

import json
import time

import numpy as np
import qt
import review_answers as answers
import slicer
import spatial_hints
import vtk

# One color for a whole comparison, unlike the label colors of the mask and unlike the
# crosshair that Slicer draws on a place the aids go to.
EARLIER, MODEL = (0.98, 0.33, 0.88), (0.13, 0.83, 0.93)
# Ahead of the hint tools and of Slicer's own mouse handling, for the one click it waits for.
PRIORITY = 20.0
TITLES = ("What changed", "Model", "Labels", "Pins")
# The server checks two masks at a time. A read it sent away is tried again this often.
RETRIES, WAIT = 3, 1.0
BUSY = 429
# Control, signal and the action that follows it. The panel connects them, so that an
# update in place leaves every control with the action of the release that is running.
SIGNALS = (
    ("aids_button", "clicked", "show"),
    ("aids_show_button", "clicked", "bring"),
    ("aids_dock", "visibilityChanged", "shown"),
    ("aids_refresh", "clicked", "refresh"),
    ("aids_places", "currentRowChanged", "go_to_change"),
    # A click on the row that is already selected goes back to its slice.
    ("aids_places", "clicked", "go_to_change"),
    ("aids_earlier", "clicked", "toggle_earlier"),
    ("aids_masks", "currentIndexChanged", "choose_mask"),
    ("aids_model_show", "clicked", "toggle_model"),
    ("aids_model_places", "currentRowChanged", "go_to_difference"),
    ("aids_model_places", "clicked", "go_to_difference"),
    ("aids_compare", "clicked", "compare"),
    ("aids_structures", "currentRowChanged", "select_structure"),
    ("aids_structure_go", "clicked", "go_to_structure"),
    ("aids_answer", "currentIndexChanged", "answer"),
    ("aids_coverage", "clicked", "submit_coverage"),
    ("aids_pins", "currentRowChanged", "select_pin"),
    ("aids_pin_go", "clicked", "go_to_pin"),
    ("aids_pin_resolve", "clicked", "resolve_pin"),
    ("aids_pin_pick", "clicked", "pick_place"),
    ("aids_pin_add", "clicked", "add_pin"),
    ("aids_escape", "activated", "cancel_pick"),
)


def fresh(key=None):
    """The aids of one revision of one sample, before anything of it was read."""
    return {
        "key": key,
        # The server's answers, each with its value or the sentence that refused it.
        "read": None,
        "stale": True,
        "retries": 0,
        "again": None,
        "peeked": False,
        "open_pins": 0,
        # The comparison that is shown, and how the mask differs from a model's.
        "shown": None,
        "against": None,
        "answers": {},
        "place": None,
        "job": None,
        # What the lists show, and what is selected in them.
        "rows": {},
        "mask": None,
        "structure": -1,
        "pin": -1,
    }


def text_label():
    label = qt.QLabel("")
    # Names and comments come from the project and its people. Never render them as markup.
    label.setTextFormat(qt.Qt.PlainText)
    label.setWordWrap(True)
    return label


def button(dock, name, text, tip, checkable=False):
    control = qt.QPushButton(text)
    control.setObjectName("monailabel-" + name.replace("_", "-"))
    control.setToolTip(tip)
    control.setCheckable(checkable)
    setattr(dock, name, control)
    return control


def row(layout, *widgets):
    line = qt.QHBoxLayout()
    for widget in widgets:
        line.addWidget(widget)
    layout.addLayout(line)
    return line


def retire(dock):
    """Leave an annotation session without the aids, also one an earlier release gave them."""
    if getattr(dock, "aids", None) is not None:
        hide_overlay(dock)
        unmark(dock)
    for name in ("aids_dock", "aids_show_button", "aids_button"):
        control = getattr(dock, name, None)
        if control is not None:
            # Nothing of it is heard again, also not that it was hidden.
            control.blockSignals(True)
            control.hide()
            if name == "aids_dock":
                slicer.util.mainWindow().removeDockWidget(control)
            # Out of the window at once. Qt deletes it when the work under way has ended.
            control.setParent(None)
            control.deleteLater()
    # The controls of the dock go with it: the panel keeps no name for a widget that is gone,
    # so a later update in place finds none of them to connect.
    for name in [name for name in vars(dock) if name.startswith("aids_")]:
        setattr(dock, name, None)
    dock.aids = dock.aids_dock = dock.aids_button = dock.aids_show_button = None


def add_controls(dock):
    """Add the way in and the dock with its four tabs. Also runs on an in-place update."""
    # A click that is waited for and a read that is on its way belong to the earlier release.
    stop_pick(dock)
    dock.aids_task = None
    if not dock.review_mode:
        retire(dock)
        return
    if getattr(dock, "aids", None) is None:
        dock.aids = fresh()
        dock.aids_visible, dock.aids_overlay, dock.aids_crosshair = False, None, None
    dock.aids["stale"] = True
    if getattr(dock, "aids_dock", None) is not None:
        render(dock)
        return
    main = slicer.util.mainWindow()
    way_in = button(
        dock,
        "aids_button",
        "Review aids",
        "What changed, the model's mask, label coverage and pins of this sample",
        checkable=True,
    )
    way_in.hide()
    index = dock.layout.indexOf(dock.sample_name)
    if index < 0:
        dock.layout.addWidget(way_in)
    else:
        dock.layout.insertWidget(index + 1, way_in)
    # Reachable for a sample that has nothing to look at yet, to add its first pin.
    dock.sample_panel.layout().addWidget(
        button(
            dock,
            "aids_show_button",
            "Review aids and pins",
            "Show the review aids of this sample, where a pin can be added",
        )
    )

    panel = qt.QDockWidget("MONAI Label · Review aids", main)
    panel.setObjectName("MONAILabelReviewAidsDock")
    body = qt.QWidget()
    column = qt.QVBoxLayout(body)
    dock.aids_status = text_label()
    dock.aids_status.setObjectName("monailabel-aids-status")
    row(
        column,
        dock.aids_status,
        button(dock, "aids_refresh", "Refresh", "Read again what the server holds for this sample"),
    ).setStretch(0, 1)
    tabs = qt.QTabWidget()
    dock.aids_tabs = tabs
    column.addWidget(tabs, 1)

    def page(title):
        widget = qt.QWidget()
        tabs.addTab(widget, title)
        return qt.QVBoxLayout(widget)

    def rows(name, title):
        widget = qt.QListWidget()
        widget.setAccessibleName(title)
        widget.setWordWrap(True)
        setattr(dock, name, widget)
        return widget

    def choice(name, title):
        widget = qt.QComboBox()
        widget.setAccessibleName(title)
        setattr(dock, name, widget)
        return widget

    layout = page(TITLES[0])
    dock.aids_changes = text_label()
    layout.addWidget(dock.aids_changes)
    layout.addWidget(rows("aids_places", "Changed slices"), 1)
    layout.addWidget(
        button(
            dock,
            "aids_earlier",
            "Show the earlier revision",
            "Show the earlier revision as a read-only outline",
            checkable=True,
        )
    )

    layout = page(TITLES[1])
    row(
        layout,
        choice("aids_masks", "Model mask"),
        button(
            dock,
            "aids_model_show",
            "Show model mask",
            "Show this model mask as a read-only outline",
            checkable=True,
        ),
    ).setStretch(0, 1)
    dock.aids_against = text_label()
    layout.addWidget(dock.aids_against)
    layout.addWidget(rows("aids_model_places", "Slices that differ from the model"), 1)
    row(
        layout,
        choice("aids_models", "Model to compare with"),
        button(
            dock,
            "aids_compare",
            "Run for comparison",
            "Run this model on the sample and keep its mask for comparison only",
        ),
    ).setStretch(0, 1)

    layout = page(TITLES[2])
    layout.addWidget(rows("aids_structures", "Labels"), 1)
    answer_choice = choice("aids_answer", "Coverage of the selected label")
    for state in ("uninspected", *answers.ANSWERS):
        answer_choice.addItem(answers.COVERAGE[state])
    row(
        layout,
        button(
            dock,
            "aids_structure_go",
            "Go to",
            "Show the slice where the selected label is largest in the mask of this viewer",
        ),
        answer_choice,
    ).setStretch(1, 1)
    layout.addWidget(
        button(
            dock,
            "aids_coverage",
            "Accept with coverage",
            "Accept the mask in this viewer with these coverage answers",
        )
    )
    dock.aids_coverage_note = text_label()
    layout.addWidget(dock.aids_coverage_note)

    layout = page(TITLES[3])
    dock.aids_pins_note = text_label()
    layout.addWidget(dock.aids_pins_note)
    layout.addWidget(rows("aids_pins", "Pins"), 1)
    row(
        layout,
        button(dock, "aids_pin_go", "Go to", "Show the place of the selected pin"),
        button(dock, "aids_pin_resolve", "Resolve", "Resolve the selected pin"),
    )
    dock.aids_pin_note = qt.QLineEdit()
    dock.aids_pin_note.setObjectName("monailabel-aids-pin-note")
    dock.aids_pin_note.setPlaceholderText("Comment or question for this place")
    dock.aids_pin_note.setMaxLength(answers.NOTE_LENGTH)
    layout.addWidget(dock.aids_pin_note)
    dock.aids_pin_help = qt.QCheckBox("Request help")
    layout.addWidget(dock.aids_pin_help)
    dock.aids_pin_place = text_label()
    layout.addWidget(dock.aids_pin_place)
    row(
        layout,
        button(
            dock,
            "aids_pin_pick",
            "Choose in image",
            "Click a place in a slice view for the pin",
            checkable=True,
        ),
        button(dock, "aids_pin_add", "Add pin", "Add a pin with this comment at the place"),
    )

    panel.setWidget(body)
    # In a slice view Escape reaches the click that is waited for. Here it needs a shortcut.
    dock.aids_escape = qt.QShortcut(qt.QKeySequence("Escape"), panel)
    dock.aids_escape.setContext(qt.Qt.WidgetWithChildrenShortcut)
    main.addDockWidget(qt.Qt.LeftDockWidgetArea, panel)
    modules = slicer.util.findChild(main, "PanelDockWidget")
    if modules:
        # Beside Slicer's module panel, so that manual editing keeps the room below it.
        main.tabifyDockWidget(modules, panel)
    panel.hide()
    dock.aids_dock = panel
    render(dock)


def busy(dock):
    return bool(dock.future or dock.job_id or dock.loading or dock.aids_task)


def say(dock, text):
    dock.aids_status.setText(text)


def value(dock, name):
    """An answer of the last read. None when it was refused or nothing was read yet."""
    read = dock.aids["read"]
    return read[name].get("value") if read else None


def refused(dock, name):
    read = dock.aids["read"]
    return read[name].get("error") if read else None


def part(load):
    """Each answer is read on its own, so one refusal does not hide the others."""
    try:
        return {"value": load()}
    except Exception as error:
        return {"error": str(error), "status": getattr(error, "status", None)}


def may_comment(dock):
    """Whether this account may add a pin or ask a model for a comparison."""
    return bool(dock.can_annotate or dock.can_review)


def may_record(dock):
    """Whether this account may accept the mask in the viewer, with coverage answers."""
    return bool(dock.can_review and dock.asset and dock.asset.get("annotation_id"))


def offer(dock):
    """Show both ways in to an account that may review."""
    state, asset = dock.aids, dock.asset
    wanted = bool(asset) and bool(dock.can_review)
    text = "Review aids"
    if state["open_pins"]:
        text += f" · {state['open_pins']} open pin" + ("s" if state["open_pins"] > 1 else "")
    if state["shown"]:
        text += " · comparison shown"
    dock.aids_button.setText(text)
    dock.aids_button.setVisible(wanted)
    dock.aids_show_button.setVisible(bool(dock.can_review))
    dock.aids_show_button.setEnabled(bool(asset))


def fill(dock, name, lines):
    """Replace the rows of a list. A list with the same rows keeps the row that is selected."""
    state = dock.aids
    if state["rows"].get(name) == lines:
        return False
    widget = getattr(dock, name)
    # Filling a list selects nothing, so nothing in the views moves.
    widget.blockSignals(True)
    widget.clear()
    for line in lines:
        widget.addItem(line)
    widget.blockSignals(False)
    state["rows"][name] = list(lines)
    return True


def summary(found, heading):
    lines = answers.change_lines(found)
    text = heading + ("\n" + "\n".join(lines) if lines else " nothing differs.")
    if found["omitted"]:
        more = "slice is" if found["omitted"] == 1 else "slices are"
        text += f"\n{found['omitted']} more changed {more} not listed."
    return text


def stored_masks(dock):
    """The model masks that can be shown: the one the annotation started from comes first."""
    found = value(dock, "masks")
    if not found:
        return []
    listed = []
    if found["origin"]:
        listed.append((found["origin"], "Started from " + found["origin"]["name"]))
    for item in found["predictions"]:
        made = answers.when(item["created_at"])
        listed.append((item, item["name"] + (" · " + made if made else "")))
    return listed


def chosen_mask(dock):
    """The model mask selected in the list. The first one until another is chosen."""
    masks = stored_masks(dock)
    wanted = dock.aids["mask"]
    index = next((i for i, (item, _) in enumerate(masks) if item["proposal_id"] == wanted), 0)
    return (index, masks[index][0]) if masks else (0, None)


def render(dock):
    """Show what was read. Called after every read and every change of the aids."""
    state = dock.aids
    was_read = state["read"] is not None

    found = value(dock, "changes")
    against = found["against"] if found else None
    if refused(dock, "changes"):
        text = refused(dock, "changes")
    elif not was_read:
        text = ""
    elif found is None:
        text = "Nothing is submitted for this sample yet."
    elif against is None:
        text = "This is the first submitted revision."
    else:
        text = summary(found, f"Since revision {against['revision']}:")
    dock.aids_changes.setText(text)
    places = found["places"] if found else []
    fill(dock, "aids_places", [answers.place_name(place, found) for place in places])
    dock.aids_earlier.setVisible(bool(against))
    if against:
        dock.aids_earlier.setText(f"Show revision {against['revision']}")
    dock.aids_earlier.setChecked(state["shown"] == "earlier")

    masks = stored_masks(dock)
    refilled = fill(dock, "aids_masks", [title for _, title in masks])
    index, chosen = chosen_mask(dock)
    state["mask"] = chosen["proposal_id"] if chosen else None
    if refilled and masks:
        dock.aids_masks.blockSignals(True)
        dock.aids_masks.setCurrentIndex(index)
        dock.aids_masks.blockSignals(False)
    compared = (state["against"] or {}).get("value")
    if refused(dock, "masks"):
        text = refused(dock, "masks")
    elif (state["against"] or {}).get("error"):
        text = state["against"]["error"]
    elif compared:
        text = summary(compared, "Against the model mask shown:")
    elif was_read and not masks:
        text = "No model mask is stored for this sample."
    else:
        text = ""
    dock.aids_against.setText(text)
    places = compared["places"] if compared else []
    fill(dock, "aids_model_places", [answers.place_name(place, compared) for place in places])
    for widget in (dock.aids_masks, dock.aids_model_show):
        widget.setVisible(bool(masks))
    dock.aids_model_show.setChecked(bool(chosen) and state["shown"] == chosen["proposal_id"])
    models = (value(dock, "masks") or {}).get("models", [])
    fill(dock, "aids_models", ["Choose a model…", *(model["name"] for model in models)])
    for widget in (dock.aids_models, dock.aids_compare):
        widget.setVisible(bool(models) and may_comment(dock))

    coverage = value(dock, "coverage")
    structures = coverage["structures"] if coverage else []
    lines = [answers.structure_text(s, state["answers"].get(s["label_id"])) for s in structures]
    if fill(dock, "aids_structures", lines):
        state["structure"] = -1
    recordable = bool(coverage and coverage["recordable"])
    for widget in (dock.aids_answer, dock.aids_coverage):
        widget.setVisible(recordable and may_record(dock))
    if refused(dock, "coverage"):
        text = refused(dock, "coverage")
    elif coverage and not recordable:
        text = "Coverage answers cannot be recorded for this sample."
    else:
        text = ""
    dock.aids_coverage_note.setText(text)

    pins = value(dock, "pins")
    labels = (dock.project or {}).get("labels", [])
    if fill(dock, "aids_pins", [answers.pin_text(pin, labels) for pin in pins or []]):
        state["pin"] = -1
    if refused(dock, "pins"):
        text = refused(dock, "pins")
    else:
        text = "No open pins." if pins is not None and not pins else ""
    dock.aids_pins_note.setText(text)
    dock.aids_tabs.setTabText(3, f"Pins ({len(pins)})" if pins else TITLES[3])
    place = state["place"]
    dock.aids_pin_place.setText(
        "Place: "
        + (answers.place_text(place) if place else "the centre of the selected slice view")
    )
    dock.aids_pin_pick.setChecked(getattr(dock, "aids_pick", None) is not None)
    adding = (
        dock.aids_pin_note,
        dock.aids_pin_help,
        dock.aids_pin_place,
        dock.aids_pin_pick,
        dock.aids_pin_add,
    )
    for widget in adding:
        widget.setVisible(may_comment(dock))
    offer(dock)
    refresh_controls(dock, False)


def refresh_controls(dock, waiting):
    """Follow the panel's state. Called whenever it enables or disables its controls."""
    state = getattr(dock, "aids", None)
    if state is None or getattr(dock, "aids_dock", None) is None:
        return
    ready = bool(dock.asset) and not (waiting or busy(dock))
    for name in (
        "aids_refresh",
        "aids_earlier",
        "aids_masks",
        "aids_model_show",
        "aids_models",
        "aids_compare",
        "aids_pin_pick",
        "aids_pin_add",
    ):
        getattr(dock, name).setEnabled(ready)
    structures = (value(dock, "coverage") or {}).get("structures", [])
    selected = ready and 0 <= state["structure"] < len(structures)
    dock.aids_structure_go.setEnabled(selected)
    dock.aids_answer.setEnabled(selected)
    # The server asks for at least one structure that is present or confirmed absent.
    decided = any(chosen in answers.ANSWERS[:2] for chosen in state["answers"].values())
    dock.aids_coverage.setEnabled(ready and decided)
    pin = selected_pin(dock)
    dock.aids_pin_go.setEnabled(ready and pin is not None)
    dock.aids_pin_resolve.setEnabled(ready and bool(pin and pin["can_resolve"]))


def reset(dock, key):
    """Start over for another sample or a newer revision: nothing read or shown is of it."""
    hide_overlay(dock)
    stop_pick(dock)
    unmark(dock)
    dock.aids_task = None
    dock.aids = fresh(key)
    say(dock, "" if key else "Open a sample to see its review aids.")
    render(dock)


def opened(dock):
    """A sample was loaded, also the same one again: its volume is a new node."""
    if getattr(dock, "aids", None) is not None:
        reset(dock, (dock.asset["id"], dock.asset["revision"]))


def background(dock, work, finish):
    """Read without holding the panel: the toolbar and the Segment Editor stay available."""
    dock.aids_task = (dock.executor.submit(work), finish)
    refresh_controls(dock, True)


def act(dock, work, done):
    """Send a change through the panel's worker and say here what the server answers."""

    def attempt():
        try:
            return True, work()
        except Exception as error:
            return False, str(error)

    def finish(result):
        succeeded, found = result
        if succeeded:
            done(found)
        else:
            say(dock, found)
        render(dock)

    dock.run(attempt, finish)


def open_pins(dock, identifier):
    try:
        return len(answers.pins(dock.request(f"/api/assets/{identifier}/pins")))
    except Exception:
        # The count is only named on the way in. The dock says what failed.
        return 0


def counted(dock, found):
    dock.aids["open_pins"] = found


def read(dock, asset):
    """Everything the dock shows for one revision of a sample. Runs in the worker."""
    identifier, revision, annotation = asset["id"], asset["revision"], asset.get("annotation_id")
    path = f"/api/assets/{identifier}"
    return {
        "changes": part(
            lambda: (
                answers.changes(dock.request(f"/api/annotations/{annotation}/changes"), annotation)
                if annotation
                else None
            )
        ),
        "masks": part(
            lambda: answers.model_masks(dock.request(path + "/model-masks"), identifier, revision)
        ),
        "coverage": part(
            lambda: answers.coverage(dock.request(path + "/coverage"), identifier, revision)
        ),
        "pins": part(lambda: answers.pins(dock.request(path + "/pins"))),
    }


def have_read(dock, parts):
    state = dock.aids
    state["read"] = parts
    say(dock, "")
    sent_away = any(found.get("status") == BUSY for found in parts.values())
    if sent_away and state["retries"] < RETRIES:
        state["retries"] += 1
        state["again"] = time.monotonic() + WAIT
    pins = value(dock, "pins")
    if pins is not None:
        state["open_pins"] = len(pins)
    known = {s["label_id"] for s in (value(dock, "coverage") or {}).get("structures", [])}
    state["answers"] = {k: v for k, v in state["answers"].items() if k in known}
    kept = {item["proposal_id"] for item, _ in stored_masks(dock)}
    if (value(dock, "changes") or {}).get("against"):
        kept.add("earlier")
    if state["shown"] and state["shown"] not in kept:
        # The server no longer names what is shown.
        hide_overlay(dock)


def tick(dock):
    """Read what is due and take what a read brought. Called by the panel's timer."""
    state = getattr(dock, "aids", None)
    if state is None:
        return
    asset = dock.asset
    key = (asset["id"], asset["revision"]) if asset else None
    if key != state["key"]:
        # What is still on its way was asked for the sample or revision that was left.
        reset(dock, key)
        state = dock.aids
    task = dock.aids_task
    if task is not None:
        future, finish = task
        if not future.done():
            # Let the worker acquire the GIL between Slicer timer callbacks.
            time.sleep(0.001)
            return
        dock.aids_task = None
        try:
            finish(future.result())
        except Exception as error:
            say(dock, str(error))
        render(dock)
        return
    if state["job"] and dock.job_id != state["job"]:
        # It ended without a mask: the panel has said why.
        state["job"] = None
        say(dock, "The comparison did not finish.")
    if getattr(dock, "aids_pick", None) is not None and dock.interaction_mode != "navigate":
        # A hint tool was taken up, and the next click is its own.
        stop_pick(dock)
        render(dock)
    if not asset or dock.loading or dock.future or dock.job_id or not dock.can_review:
        return
    if state["again"] is not None and time.monotonic() >= state["again"]:
        state["again"], state["stale"] = None, True
    if state["stale"] and dock.aids_visible:
        state["stale"] = False
        state["peeked"] = True
        snapshot = dict(asset)
        if state["read"] is None:
            say(dock, "Reading…")
        background(dock, lambda: read(dock, snapshot), lambda parts: have_read(dock, parts))
    elif not state["peeked"]:
        state["peeked"] = True
        identifier = asset["id"]
        background(dock, lambda: open_pins(dock, identifier), lambda found: counted(dock, found))


def show(dock, wanted=True):
    """Show or put away the dock. A comparison that is shown stays until it is switched off."""
    if wanted:
        dock.aids_dock.show()
        dock.aids_dock.raise_()
    else:
        dock.aids_dock.hide()
    offer(dock)


def bring(dock, _=None):
    show(dock, True)


def shown(dock, visible):
    """The dock came to the front, went behind another tab or was closed."""
    dock.aids_visible = bool(visible)
    dock.aids_button.setChecked(bool(visible))
    offer(dock)


def refresh(dock, _=None):
    dock.aids.update(stale=True, retries=0, again=None)


def inside(node, world):
    """Whether a slice view shows this point of its slice."""
    to_view = vtk.vtkMatrix4x4()
    vtk.vtkMatrix4x4.Invert(node.GetXYToRAS(), to_view)
    x, y = to_view.MultiplyPoint([*world, 1.0])[:2]
    width, height = node.GetDimensions()[:2]
    return 0 <= x < width and 0 <= y < height


def mark(dock, place):
    """Put Slicer's crosshair on a voxel. Its earlier setting returns with the next sample."""
    world = dock.source_matrix().MultiplyPoint([*map(float, place), 1.0])[:3]
    crosshair = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
    if crosshair:
        if dock.aids_crosshair is None:
            dock.aids_crosshair = crosshair.GetCrosshairMode()
        crosshair.SetCrosshairRAS(*world)
        crosshair.SetCrosshairMode(crosshair.ShowBasic)
    return world


def unmark(dock):
    earlier, dock.aids_crosshair = dock.aids_crosshair, None
    crosshair = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
    if crosshair and earlier is not None:
        crosshair.SetCrosshairMode(earlier)


def jump(world):
    """Bring a point of the scene into every slice view. Each view keeps its zoom."""
    for node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
        node.JumpSliceByOffsetting(*world)
        if not inside(node, world):
            # The view was moved or zoomed away from it.
            node.JumpSliceByCentering(*world)


def go(dock, place):
    """Show a voxel in every slice view."""
    if not dock.asset or not dock.volume or dock.loading:
        return
    jump(mark(dock, place))
    say(dock, "Showing " + answers.place_text(place) + ".")


def go_to_change(dock, _=None):
    places = (value(dock, "changes") or {}).get("places", [])
    index = dock.aids_places.currentRow
    if 0 <= index < len(places):
        go(dock, places[index]["position"])


def go_to_difference(dock, _=None):
    places = ((dock.aids["against"] or {}).get("value") or {}).get("places", [])
    index = dock.aids_model_places.currentRow
    if 0 <= index < len(places):
        go(dock, places[index]["position"])


def hide_overlay(dock):
    node, dock.aids_overlay = getattr(dock, "aids_overlay", None), None
    if node is not None and node.GetScene():
        # Its display node leaves the scene with it.
        slicer.mrmlScene.RemoveNode(node)
    dock.aids["shown"] = dock.aids["against"] = None


def comparison(dock, mask, name, color):
    """A node that draws a label map as outlines in one color, and its display node.

    It is complete before it joins the scene. A node that arrives hidden is never offered
    by Slicer's editors and node lists, and a selector that is already open does not
    notice a node that is hidden later.
    """
    from vtk.util.numpy_support import vtk_to_numpy

    node = slicer.vtkMRMLSegmentationNode()
    node.SetName(name)
    node.SetHideFromEditors(True)
    # A saved scene does not hold it.
    node.SetSaveWithScene(False)
    node.SetReferenceImageGeometryParameterFromVolumeNode(dock.volume)
    node.SetAndObserveTransformNodeID(dock.volume.GetTransformNodeID())
    grid = vtk.vtkMatrix4x4()
    dock.volume.GetIJKToRASMatrix(grid)
    if dock.reverses_slices(dock.volume, dock.asset):
        mask = mask[:, :, ::-1]
    # One label map for all segments, as large as the volume and no larger.
    picture = slicer.vtkOrientedImageData()
    picture.SetDimensions(*mask.shape)
    picture.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    picture.SetImageToWorldMatrix(grid)
    # Slicer keeps voxels with the first source axis running fastest.
    vtk_to_numpy(picture.GetPointData().GetScalars())[:] = mask.transpose(2, 1, 0).ravel()
    labelmap = slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName()
    held = {int(found) for found in np.unique(mask)}
    for label in dock.project["labels"]:
        if label["id"] not in held or not label["id"]:
            continue
        segment = slicer.vtkSegment()
        segment.SetName(label["name"])
        segment.SetColor(*color)
        segment.SetLabelValue(label["id"])
        segment.AddRepresentation(labelmap, picture)
        node.GetSegmentation().AddSegment(segment, str(label["id"]))
    display = slicer.vtkMRMLSegmentationDisplayNode()
    display.SetSaveWithScene(False)
    display.SetVisibility2DFill(False)
    display.SetVisibility2DOutline(True)
    display.SetOpacity2DOutline(1.0)
    display.SetSliceIntersectionThickness(2)
    display.SetVisibility3D(False)
    return node, display


def show_overlay(dock, key, mask, name, color):
    """Show a label map beside the mask. It replaces the comparison that was shown."""
    hide_overlay(dock)
    node, display = comparison(dock, mask, name, color)
    node.SetAttribute("MONAILabel.Comparison", key)
    slicer.mrmlScene.AddNode(display)
    node.SetAndObserveDisplayNodeID(display.GetID())
    slicer.mrmlScene.AddNode(node)
    dock.aids_overlay = node
    dock.aids["shown"] = key


def fetch(dock, asset, path, proposal_id=None):
    """A comparison mask and, for a model's, how the annotation differs from it. In the worker."""
    mask = answers.overlay(dock.request(path, raw=True), asset["spatial_shape"])
    annotation = asset.get("annotation_id")
    against = None
    if proposal_id and annotation:
        query = f"/api/annotations/{annotation}/changes?against_proposal={proposal_id}"
        against = part(lambda: answers.changes(dock.request(query), annotation))
    return mask, against


def toggle(dock, key, path, name, color, proposal_id=None):
    if busy(dock) or not dock.asset:
        return
    if dock.aids["shown"] == key:
        hide_overlay(dock)
        say(dock, "The comparison is hidden.")
        return
    asset = dict(dock.asset)

    def loaded(result):
        mask, against = result
        show_overlay(dock, key, mask, name, color)
        dock.aids["against"] = against
        say(dock, "Showing a read-only outline for comparison.")

    background(dock, lambda: fetch(dock, asset, path, proposal_id), loaded)


def toggle_earlier(dock, _=None):
    against = (value(dock, "changes") or {}).get("against")
    if against:
        name = f"Revision {against['revision']} · comparison"
        toggle(dock, "earlier", against["path"], name, EARLIER)
    render(dock)


def choose_mask(dock, _=None):
    masks = stored_masks(dock)
    index = dock.aids_masks.currentIndex
    if 0 <= index < len(masks):
        dock.aids["mask"] = masks[index][0]["proposal_id"]
    render(dock)


def toggle_model(dock, _=None):
    _, item = chosen_mask(dock)
    if item:
        name = item["name"] + " · comparison"
        toggle(dock, item["proposal_id"], item["path"], name, MODEL, item["proposal_id"])
    render(dock)


def compare(dock, _=None):
    """Ask a model for its mask of this sample. The one action here that starts a model."""
    models = (value(dock, "masks") or {}).get("models", [])
    asset = dock.asset
    if busy(dock) or not asset or not may_comment(dock):
        return
    index = dock.aids_models.currentIndex - 1
    if not 0 <= index < len(models):
        say(dock, "Choose a model first.")
        return
    model = models[index]
    body = {"model_id": model["id"], "base_revision": asset["revision"]}

    def started(job):
        # The panel follows the job and offers Cancel, as for any other model run.
        dock.aids["job"] = dock.job_id = job["id"]
        dock.cancel_requested = False
        say(dock, f"Running {model['name']} for comparison. The mask in this viewer is kept.")

    act(dock, lambda: dock.request(f"/api/assets/{asset['id']}/model-masks", body), started)


def compared(dock, job):
    """Take the result of a comparison. True: the job was one, and its mask is not applied."""
    state = getattr(dock, "aids", None)
    if state is None:
        return False
    started_here = bool(state["job"]) and job.get("id") == state["job"]
    if job.get("kind") != "model_comparison" and not started_here:
        return False
    state["job"] = None
    if not dock.asset:
        # No sample is open to show it beside.
        return True
    proposal_id = (job.get("result") or {}).get("proposal_id")
    asset = dict(dock.asset)

    def load():
        path = f"/api/assets/{asset['id']}/model-masks"
        masks = answers.model_masks(dock.request(path), asset["id"], asset["revision"])
        made = next((m for m in masks["predictions"] if m["proposal_id"] == proposal_id), None)
        return masks, made, fetch(dock, asset, made["path"], proposal_id) if made else None

    def loaded(result):
        masks, made, found = result
        if state["read"] is not None:
            state["read"]["masks"] = {"value": masks}
        if made is None:
            say(dock, "The comparison is ready. Refresh to show it.")
            return
        # The person asked for this comparison, so it is shown at once.
        show_overlay(dock, proposal_id, found[0], made["name"] + " · comparison", MODEL)
        state["against"], state["mask"] = found[1], proposal_id
        say(dock, f"Showing the comparison with {made['name']}.")

    background(dock, load, loaded)
    return True


def select_structure(dock, _=None):
    state = dock.aids
    structures = (value(dock, "coverage") or {}).get("structures", [])
    state["structure"] = dock.aids_structures.currentRow
    if 0 <= state["structure"] < len(structures):
        chosen = state["answers"].get(structures[state["structure"]]["label_id"])
        dock.aids_answer.blockSignals(True)
        dock.aids_answer.setCurrentIndex(
            answers.ANSWERS.index(chosen) + 1 if chosen in answers.ANSWERS else 0
        )
        dock.aids_answer.blockSignals(False)
    refresh_controls(dock, False)


def go_to_structure(dock, _=None):
    structures = (value(dock, "coverage") or {}).get("structures", [])
    index = dock.aids["structure"]
    if not 0 <= index < len(structures):
        return
    structure = structures[index]
    try:
        # The mask in this viewer is searched, so edits that are not submitted yet count.
        found = answers.structure_place(dock.current_mask(), structure["label_id"])
    except Exception as error:
        say(dock, str(error))
        return
    if found:
        go(dock, found)
    else:
        say(dock, f"The mask in this viewer has no {structure['name']}.")


def answer(dock, _=None):
    """Keep the coverage answer chosen for the selected structure."""
    state = dock.aids
    structures = (value(dock, "coverage") or {}).get("structures", [])
    if not 0 <= state["structure"] < len(structures):
        return
    structure = structures[state["structure"]]
    index = dock.aids_answer.currentIndex
    before = state["answers"].get(structure["label_id"])
    if 1 <= index <= len(answers.ANSWERS):
        state["answers"][structure["label_id"]] = answers.ANSWERS[index - 1]
    else:
        state["answers"].pop(structure["label_id"], None)
    if state["answers"].get(structure["label_id"]) != before:
        # What was said about the answers as they were no longer holds.
        say(dock, "")
    line = answers.structure_text(structure, state["answers"].get(structure["label_id"]))
    # Only the text of the row changes. The structure stays selected.
    dock.aids_structures.item(state["structure"]).setText(line)
    state["rows"]["aids_structures"][state["structure"]] = line
    refresh_controls(dock, False)


def submit_coverage(dock, _=None):
    """Accept the mask in the viewer with the coverage answers, as the web form does.

    It records Good for the structures that were inspected.
    """
    found, asset = value(dock, "coverage"), dock.asset
    if not found or not found["recordable"] or not asset or busy(dock) or not may_record(dock):
        return
    snapshot = dict(asset)
    if dock.decision is False:
        # It was not read after the last review or an in-place update.
        def read_again(decision):
            dock.decision_read(decision)
            say(dock, "The latest review decision was read again. Check it, then accept again.")

        act(dock, lambda: dock.latest_decision(snapshot), read_again)
        return
    try:
        mask = dock.current_mask()
        seen = dock.decision["id"] if dock.decision else None
        edit = answers.coverage_edit(
            found["structures"],
            dock.aids["answers"],
            mask,
            asset["revision"],
            None,
            {"decision_id": seen, "comment": dock.review_comment.text},
        )
        edit |= dock.correction.report()
    except Exception as error:
        say(dock, str(error))
        return
    payload = mask.tobytes()
    path = f"/api/assets/{asset['id']}/inspections"
    headers = {"X-Edit": json.dumps(edit)}

    def send():
        return dock.submit_mask(path, payload, headers=headers)

    act(
        dock,
        lambda: dock.send_decision(send, snapshot, seen, True),
        lambda result: dock.reviewed(result, True),
    )


def select_pin(dock, _=None):
    dock.aids["pin"] = dock.aids_pins.currentRow
    refresh_controls(dock, False)


def selected_pin(dock):
    pins = value(dock, "pins") or []
    index = dock.aids["pin"]
    return pins[index] if 0 <= index < len(pins) else None


def go_to_pin(dock, _=None):
    pin = selected_pin(dock)
    if pin:
        go(dock, pin["position"])


def listed(dock, pins):
    state = dock.aids
    if state["read"] is not None:
        state["read"]["pins"] = {"value": pins}
    state["open_pins"] = len(pins)


def resolve_pin(dock, _=None):
    pin, asset = selected_pin(dock), dock.asset
    if not pin or not pin["can_resolve"] or not asset or busy(dock):
        return
    identifier = asset["id"]

    def send():
        dock.request(f"/api/projects/{dock.project_id}/pins/{pin['id']}/resolve-pin", {})
        return answers.pins(dock.request(f"/api/assets/{identifier}/pins"))

    def sent(pins):
        listed(dock, pins)
        say(dock, "Pin resolved.")

    act(dock, send, sent)


def voxel(dock, world):
    """The voxel of the source grid at a point of the scene. None outside the image."""
    source = dock.source_matrix(inverse=True).MultiplyPoint([*world[:3], 1.0])
    return answers.nearest(source, dock.asset["spatial_shape"])


def centre(dock):
    """The voxel in the middle of the selected slice view."""
    node = slicer.app.layoutManager().sliceWidget(dock.slice_view).mrmlSliceNode()
    width, height = node.GetDimensions()[:2]
    return voxel(dock, node.GetXYToRAS().MultiplyPoint([width / 2.0, height / 2.0, 0.0, 1.0]))


class Pick:
    """Wait for one click in a slice view and take the voxel under it."""

    def __init__(self, dock, done):
        self.dock, self.done, self.watched = dock, done, []
        layout = slicer.app.layoutManager()
        for name in layout.sliceViewNames():
            widget = layout.sliceWidget(name)
            view, node = widget.sliceView(), widget.mrmlSliceNode()
            interactor = view.interactor()
            tags = {}
            tags["press"] = interactor.AddObserver(
                vtk.vtkCommand.LeftButtonPressEvent,
                lambda caller, event, i=interactor, n=node, t=tags: self.press(caller, i, n, t),
                PRIORITY,
            )
            tags["key"] = interactor.AddObserver(vtk.vtkCommand.KeyPressEvent, self.key, PRIORITY)
            view.setViewCursor(qt.QCursor(qt.Qt.CrossCursor))
            self.watched.append((view, interactor, tags))

    def stop(self):
        for view, interactor, tags in self.watched:
            for tag in tags.values():
                interactor.RemoveObserver(tag)
            view.unsetViewCursor()
        self.watched = []

    def end(self, place, chosen):
        # The event that is being delivered ends before its observers are removed.
        qt.QTimer.singleShot(
            0, lambda: self.done(place, chosen) if self.dock.aids_pick is self else None
        )

    def key(self, caller, event):
        if caller.GetKeySym() == "Escape":
            self.end(None, False)

    def press(self, caller, interactor, node, tags):
        x, y = caller.GetEventPosition()
        place = voxel(self.dock, node.GetXYToRAS().MultiplyPoint([x, y, 0.0, 1.0]))
        # The click chooses a place. No tool of Slicer or of the panel acts on it.
        interactor.GetCommand(tags["press"]).SetAbortFlag(1)
        self.end(place, True)


def stop_pick(dock):
    pick, dock.aids_pick = getattr(dock, "aids_pick", None), None
    if pick is not None:
        pick.stop()


def picked(dock, place, chosen):
    stop_pick(dock)
    if not chosen:
        say(dock, "No place was chosen.")
    elif place is None:
        say(dock, "Choose a location in the image first.")
    else:
        dock.aids["place"] = place
        mark(dock, place)
        say(dock, "Pin place: " + answers.place_text(place) + ".")
    render(dock)


def cancel_pick(dock, _=None):
    if dock.aids_pick is not None:
        picked(dock, None, False)


def pick_place(dock, _=None):
    """Take the next click in a slice view as the place of the pin, or stop waiting for it."""
    if dock.aids_pick is not None:
        cancel_pick(dock)
        return
    if not dock.asset or not dock.volume or busy(dock):
        render(dock)
        return
    # A hint tool that is held would take the same click.
    spatial_hints.cancel_placement(dock)
    dock.aids_pick = Pick(dock, lambda place, chosen: picked(dock, place, chosen))
    say(dock, "Click the place in a slice view, or choose the button again to cancel.")
    render(dock)


def add_pin(dock, _=None):
    asset, state = dock.asset, dock.aids
    if not asset or busy(dock) or not may_comment(dock):
        return
    try:
        body = answers.pin_body(
            asset["revision"],
            state["place"] or centre(dock),
            dock.aids_pin_note.text,
            dock.aids_pin_help.checked,
            asset["spatial_shape"],
        )
    except Exception as error:
        say(dock, str(error))
        return
    identifier = asset["id"]

    def send():
        dock.request(f"/api/assets/{identifier}/pins", body)
        return answers.pins(dock.request(f"/api/assets/{identifier}/pins"))

    def sent(pins):
        dock.aids_pin_note.clear()
        dock.aids_pin_help.setChecked(False)
        state["place"] = None
        listed(dock, pins)
        say(dock, "Pin added at " + answers.place_text(body["position"]) + ".")

    act(dock, send, sent)
