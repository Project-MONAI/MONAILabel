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

"""Keyboard shortcuts of the Slicer panel. Loaded in Slicer's Python; no other dependencies."""

import html
import re

import qt
import slicer

# The letters are the same in the OHIF, QuPath and CVAT panels. Slicer, its Segment
# Editor and its slice views use single keys and Ctrl or Shift combinations, and
# Alt+letter for buttons of its dialogs. None of them uses Alt+Shift.
MAIN = "the main action and next"
# Submit and next for an annotator, Accept current mask and next for a reviewer.
MAIN_CONTROLS = {False: "save_next_button", True: "good_next_button"}
SHORTCUTS = (
    # name, keys, the control whose state it follows, what the tooltip says
    ("update", "Alt+Shift+U", "update_hints", "Alt+Shift+U"),
    ("submit", "Alt+Shift+S", "save_button", "Alt+Shift+S"),
    ("next", "Alt+Shift+N", "next_button", "Alt+Shift+N"),
    # Both Enter keys. The control is the one of the session's mode.
    ("main_next", "Alt+Shift+Return", MAIN, "Alt+Shift+Enter"),
    ("main_next_keypad", "Alt+Shift+Enter", MAIN, ""),
    ("accept", "Alt+Shift+G", "good_button", "Alt+Shift+G"),
    ("request_changes", "Alt+Shift+R", "bad_button", "Alt+Shift+R"),
    ("previous_label", "Alt+Shift+[", "hint_target", "Alt+Shift+[ previous label"),
    ("next_label", "Alt+Shift+]", "hint_target", "Alt+Shift+] next label"),
    ("mask", "Alt+Shift+M", "mask_button", "Alt+Shift+M"),
    ("prompt", "Alt+Shift+P", "prompt", "Alt+Shift+P"),
)
TEXT_INPUTS = ("QLineEdit", "QTextEdit", "QPlainTextEdit", "QAbstractSpinBox")
ADDED = re.compile(r" ?\(Alt\+Shift\+[^()]*\)$")
WRAPPED = re.compile(r"<p>(.*)</p>", re.DOTALL | re.IGNORECASE)


def add_controls(dock):
    """Give the panel the controls that only this module uses. Also runs on an in-place update."""
    if getattr(dock, "mask_button", None) is not None:
        return
    dock.mask_button = qt.QPushButton("Show/hide mask")
    dock.mask_button.setObjectName("monailabel-mask-toggle")
    dock.mask_button.setToolTip("Show or hide the mask in every view")
    for index in range(dock.layout.count()):
        row = dock.layout.itemAt(index).layout()
        if row and row.indexOf(dock.pop_button) >= 0:
            row.insertWidget(row.indexOf(dock.pop_button), dock.mask_button)
            return
    dock.layout.addWidget(dock.mask_button)


def control_name(dock, control):
    """The attribute of the control that a row of the table stands for."""
    return MAIN_CONTROLS[bool(getattr(dock, "review_mode", False))] if control == MAIN else control


def typing(widget):
    """Whether the keys pressed now belong to a text field."""
    if widget is None:
        return False
    if widget.inherits("QComboBox"):
        # An editable box holds the keyboard for the line it contains.
        return bool(widget.property("editable"))
    if not any(widget.inherits(name) for name in TEXT_INPUTS):
        return False
    return not widget.property("readOnly")


def install(dock):
    """Leave one shortcut per action and return them by name. The panel connects them."""
    existing = getattr(dock, "key_shortcuts", None) or {}
    dock.key_shortcuts = {}
    for name, keys, _control, _tip in SHORTCUTS:
        shortcut = existing.pop(name, None)
        if shortcut is None:
            shortcut = qt.QShortcut(qt.QKeySequence(keys), slicer.util.mainWindow())
        else:
            shortcut.setKey(qt.QKeySequence(keys))
        # The panel also takes them while a slice or 3D view has the keyboard, and while
        # it floats. A dialog or another window of Slicer keeps its own keys.
        shortcut.setContext(qt.Qt.WindowShortcut)
        shortcut.setAutoRepeat(False)
        dock.key_shortcuts[name] = shortcut
    for shortcut in existing.values():
        # An action that this release no longer has.
        shortcut.activated.disconnect()
        shortcut.setEnabled(False)
        shortcut.deleteLater()
    describe(dock)
    application = qt.QApplication.instance()
    earlier = getattr(dock, "focus_watch", None)
    if earlier is not None:
        # Only this panel's own handler: other code may listen to the same signal.
        application.focusChanged.disconnect(earlier)

    def focused(old, now):
        # A disabled shortcut leaves the key to the text field that has the cursor.
        for shortcut in dock.key_shortcuts.values():
            shortcut.setEnabled(not typing(now))

    dock.focus_watch = focused
    application.focusChanged.connect(focused)
    focused(None, application.focusWidget())
    return dock.key_shortcuts


def plain(tip):
    """The text of a tooltip. Slicer stores a plain one as an escaped paragraph, to wrap it."""
    text = str(tip or "")
    wrapped = WRAPPED.fullmatch(text)
    return html.unescape(wrapped.group(1)) if wrapped else text


def describe(dock):
    """Name each shortcut in the tooltip of its control."""
    # The control of the other mode names no shortcut.
    tips = {control: [] for control in MAIN_CONTROLS.values()}
    for _name, _keys, control, tip in SHORTCUTS:
        if tip:
            tips.setdefault(control_name(dock, control), []).append(tip)
    for control, parts in tips.items():
        widget = getattr(dock, control, None)
        if widget is None:
            continue
        base = ADDED.sub("", plain(widget.toolTip))
        if not base and control == "prompt":
            base = "Type a request for the assistant"
        widget.setToolTip(f"{base} ({', '.join(parts)})" if parts else base)


def refresh(dock):
    """Follow the panel's state. Called whenever it enables or disables its controls."""
    button = getattr(dock, "mask_button", None)
    if button is not None:
        button.setEnabled(bool(getattr(dock, "segmentation", None)))


def activate(dock, name):
    if typing(qt.QApplication.focusWidget()):
        return
    control = getattr(dock, control_name(dock, {row[0]: row[2] for row in SHORTCUTS}[name]), None)
    if control is None:
        return
    if name == "prompt":
        # The one shortcut that also brings a closed or covered panel back.
        dock.dock.show()
        dock.dock.raise_()
        if dock.dock.isFloating():
            dock.dock.activateWindow()
        control.setFocus()
        return
    # A shortcut does what its control would do now, and nothing when that cannot be used.
    if not control.enabled or not control.visible:
        return
    if name in ("previous_label", "next_label"):
        step_label(dock, -1 if name == "previous_label" else 1)
    else:
        control.click()


def step_label(dock, step):
    """Select the label before or after the current one, around the ends of the list."""
    box = dock.hint_target
    names = [str(box.itemText(index)) for index in range(box.count)]
    choices = [index for index, name in enumerate(names) if name]
    if not choices:
        return
    current = str(box.currentText).strip().casefold()
    position = next(
        (place for place, index in enumerate(choices) if names[index].casefold() == current),
        None,
    )
    if position is None:
        # A typed label that is not in the list: start at the nearest end.
        position = -1 if step > 0 else 0
    box.setCurrentIndex(choices[(position + step) % len(choices)])


def toggle_mask(dock):
    node = dock.segmentation
    if not node or not node.GetScene() or not node.GetDisplayNode():
        return
    display = node.GetDisplayNode()
    display.SetVisibility(not display.GetVisibility())
