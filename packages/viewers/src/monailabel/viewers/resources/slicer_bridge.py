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

"""Run inside 3D Slicer with --python-script. Uses Slicer's bundled Python only.

Network work runs off the UI thread. Volume and segmentation operations run on the
Qt thread. The API uses NIfTI IJK array order; Slicer numpy arrays use KJI.
"""

import contextlib
import hashlib
import html
import importlib
import json
import os
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import qt
import slicer
import vtk

sys.path.insert(0, str(Path(__file__).parent))
import correction_time  # noqa: E402
import geometry  # noqa: E402
import next_sample  # noqa: E402
import panel_shortcuts  # noqa: E402
import review_aids  # noqa: E402
import review_answers  # noqa: E402
import spatial_hints  # noqa: E402
import stroke_hints  # noqa: E402
import volume_drafts  # noqa: E402
import volume_files  # noqa: E402

# Re-executing this bridge upgrades an open scene, including its geometry helpers.
geometry = importlib.reload(geometry)
volume_files = importlib.reload(volume_files)
volume_drafts = importlib.reload(volume_drafts)
stroke_hints = importlib.reload(stroke_hints)
spatial_hints = importlib.reload(spatial_hints)
panel_shortcuts = importlib.reload(panel_shortcuts)
next_sample = importlib.reload(next_sample)
review_answers = importlib.reload(review_answers)
review_aids = importlib.reload(review_aids)
correction_time = importlib.reload(correction_time)
merge_proposal, roi_geometry, source_slice = (
    geometry.merge_proposal,
    geometry.roi_geometry,
    geometry.source_slice,
)
# What the conversation says to a review decision that reaches an annotation session.
NOT_REVIEWING = (
    "Review decisions are recorded in review mode. Open this sample from Reviews to decide "
    "on it. Nothing was recorded here."
)


def color_icon(color):
    """A label's color as the icon of its entry in a menu: an empty square for no color."""
    square = qt.QPixmap(12, 12)
    if color:
        square.fill(qt.QColor(color))
    else:
        # A name that is no label yet and has no standard color: the outline of a square,
        # as the web page draws it, which also keeps the names in one column.
        square.fill(qt.QColor(0, 0, 0, 0))
        painter = qt.QPainter(square)
        painter.setPen(qt.QColor(NO_COLOR))
        painter.drawRect(0, 0, 11, 11)
        painter.end()
    icon = qt.QIcon(square)
    # The row under the pointer keeps the color: Qt would tint its icon with the highlight.
    for mode in (qt.QIcon.Selected, qt.QIcon.Active):
        icon.addPixmap(square, mode)
    return icon


NO_COLOR = "#9aa9b9"


def version_day(number, model):
    """A version in the Version menu: its number and the day it was trained."""
    day = str(model.get("created_at") or "")[:10]
    try:
        year, month, date = (int(part) for part in day.split("-"))
        return f"v{number} · {date} {MONTHS[month - 1]} {year}"
    except (ValueError, IndexError):
        return f"v{number}"


MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def rebind(signal, handler):
    """Leave one handler on a signal. Without an argument, disconnect() removes them all."""
    signal.disconnect()
    signal.connect(handler)


class AnnotationDock:
    review_mode = False
    shared_filesystem = False
    loading = False
    recovery = None
    asset = None
    # The latest review decision of the open sample. False: it has not been read.
    decision = False
    # The sample the server knows this viewer shows. None: the one that is open.
    session_asset = None
    # Set while the open sample waits for its draft before the next one is opened.
    leaving = None

    def __init__(self, settings):
        self.url = settings["url"].rstrip("/")
        self.project_id = settings["project_id"]
        self.token = settings.get("token")
        self.tls_context = ssl.create_default_context(cadata=settings.get("ca_certificate"))
        self.initial_asset = self.session_asset = settings.get("asset_id")
        self.review_mode = settings.get("mode") == "review"
        self.shared_filesystem = settings.get("shared_filesystem", False)
        self.can_annotate = False
        self.can_review = False
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.callback = None
        self.job_id = None
        self.cancel_requested = False
        self.project = None
        self.asset = None
        self.volume = None
        self.segmentation = None
        self.context = {}
        self.conversation_id = None
        self.conversation_asset_id = None
        self.proposal_id = None
        self.region_nodes = []
        self.interaction_mode = "navigate"
        self.interaction_target = ""
        self.before_prediction = None
        self.temporary = tempfile.TemporaryDirectory(prefix="monailabel-slicer-")

        self.build_ui()
        self.timer = qt.QTimer()
        self.timer.setInterval(200)
        self.connect_signals()
        self.refresh()

    def build_ui(self):
        """Keep conversation space independent of the manual segmentation tools."""
        main = slicer.util.mainWindow()
        self.dock = qt.QDockWidget("MONAI Label · Annotation assistant", main)
        self.dock.setObjectName("MONAILabelAssistantDock")
        container = qt.QWidget()
        container.setMinimumWidth(340)
        self.layout = qt.QVBoxLayout(container)
        self.title = qt.QLabel("Connecting to project…")
        self.title.setTextFormat(qt.Qt.PlainText)
        self.title.setWordWrap(True)
        self.layout.addWidget(self.title)
        self.guide_button = qt.QPushButton("Annotation guide")
        self.guide_button.setCheckable(True)
        self.guide_button.hide()
        self.guide = qt.QPlainTextEdit()
        self.guide.setReadOnly(True)
        self.guide.setMaximumHeight(170)
        self.guide.hide()
        self.layout.addWidget(self.guide_button)
        self.layout.addWidget(self.guide)

        toolbar = qt.QHBoxLayout()
        self.edit_button = qt.QPushButton("Manual editing")
        self.edit_button.setCheckable(True)
        toolbar.addWidget(self.edit_button)
        self.pop_button = qt.QPushButton("Pop out")
        toolbar.addWidget(self.pop_button)
        self.layout.addLayout(toolbar)

        self.sample_options = qt.QPushButton("Sample and connection ▸")
        self.sample_options.setCheckable(True)
        self.layout.addWidget(self.sample_options)
        self.sample_panel = qt.QWidget()
        sample_layout = qt.QVBoxLayout(self.sample_panel)
        sample_layout.setContentsMargins(0, 0, 0, 0)
        self.assets = qt.QComboBox()
        sample_layout.addWidget(self.assets)
        self.load_button = qt.QPushButton("Open selected NIfTI")
        sample_layout.addWidget(self.load_button)
        self.refresh_button = qt.QPushButton("Refresh datasets and models")
        sample_layout.addWidget(self.refresh_button)
        self.reload_button = qt.QPushButton("Reload current sample · discard local edits")
        sample_layout.addWidget(self.reload_button)
        self.layout.addWidget(self.sample_panel)
        self.sample_panel.hide()
        self.sample_name = qt.QLabel("No sample open")
        self.sample_name.setWordWrap(True)
        self.layout.addWidget(self.sample_name)

        selectors = qt.QFormLayout()
        self.models = qt.QComboBox()
        self.models.setMaxVisibleItems(24)
        self.models.setToolTip("Used unless your prompt names another registered model")
        selectors.addRow("Model", self.models)
        self.slice_view = "Red"
        self.views = qt.QToolButton()
        self.views.setAccessibleName("Slice view")
        self.views.setFixedSize(38, 30)
        self.views.setPopupMode(qt.QToolButton.InstantPopup)
        self.views.setIconSize(qt.QSize(22, 22))
        self.view_menu = qt.QMenu(self.views)
        self.views.setMenu(self.view_menu)
        for name, color in (("Red", "#e74c3c"), ("Yellow", "#e2bd2a"), ("Green", "#33a86b")):
            square = qt.QPixmap(12, 12)
            square.fill(qt.QColor(color))
            action = self.view_menu.addAction(qt.QIcon(square), name + " view")
            action.setData(name)
            action.setCheckable(True)
        self.select_slice_view("Red")
        self.layout.addLayout(selectors)
        self.add_version_control()
        self.hint_panel = qt.QWidget()
        self.hint_panel.setAccessibleName("Interaction toolbar")
        self.hint_panel.setStyleSheet(
            "QToolButton { padding: 3px; border-radius: 3px; } "
            "QToolButton:checked { background: #d8edf3; border: 1px solid #176b86; }"
        )
        hint_layout = qt.QVBoxLayout(self.hint_panel)
        hint_layout.setContentsMargins(0, 0, 0, 0)
        hint_layout.setSpacing(4)
        self.hint_target = qt.QComboBox()
        self.hint_target.setEditable(True)
        self.hint_target.completer().setCompletionMode(qt.QCompleter.PopupCompletion)
        self.hint_target.completer().setCaseSensitivity(qt.Qt.CaseInsensitive)
        self.hint_target.completer().setFilterMode(qt.Qt.MatchContains)
        self.hint_target.lineEdit().setMaxLength(80)
        self.hint_target.setInsertPolicy(qt.QComboBox.NoInsert)
        self.hint_target.setAccessibleName("Target label")
        self.hint_target.lineEdit().setPlaceholderText("Choose or type a target label")
        self.hint_target.setToolTip("Choose an existing label or type a new label to annotate")
        hint_layout.addWidget(self.hint_target)
        hints = qt.QHBoxLayout()
        hint_layout.addLayout(hints)
        hints.setSpacing(3)
        hints.addWidget(self.views)
        self.hint_separator = qt.QFrame()
        self.hint_separator.setFrameShape(qt.QFrame.VLine)
        self.hint_separator.setFixedHeight(22)
        hints.addWidget(self.hint_separator)
        self.hint_buttons = {}
        for title, kind, positive, icon in (
            ("+ Point", "point", True, "positive"),
            ("− Point", "point", False, "negative"),
            ("Box", "box", True, "box"),
        ):
            button = self.hint_button(title, icon)
            button.setCheckable(True)
            self.hint_buttons[
                "box" if kind == "box" else "positive_point" if positive else "negative_point"
            ] = button
            button.setToolTip(
                "Box: click two opposite corners in the selected view"
                if kind == "box"
                else "Positive point: click tissue to include"
                if positive
                else "Negative point: click tissue to exclude"
            )
            hints.addWidget(button)
        stroke_hints.add_controls(self)
        separator = qt.QFrame()
        separator.setFrameShape(qt.QFrame.VLine)
        separator.setFixedHeight(22)
        hints.addWidget(separator)
        self.hint_scope_value = "current_slice"
        self.update_hints = qt.QToolButton()
        self.update_hints.setAccessibleName("Update")
        self.update_hints.setFixedHeight(30)
        self.update_hints.setToolButtonStyle(qt.Qt.ToolButtonTextBesideIcon)
        self.update_hints.setPopupMode(qt.QToolButton.MenuButtonPopup)
        self.update_hints.setIconSize(qt.QSize(14, 14))
        self.update_hints.setIcon(self.hint_icon("update", accent=True))
        self.update_hints.setStyleSheet(
            "QToolButton { padding: 0 20px 0 6px; border-radius: 3px; font-weight: bold; } "
            "QToolButton:enabled { background: #176b86; color: white; border: 1px solid #176b86; } "
            "QToolButton:hover:enabled { background: #208aa5; }"
        )
        self.hint_scope_menu = qt.QMenu(self.update_hints)
        self.update_hints.setMenu(self.hint_scope_menu)
        self.update_hints.setToolTip("Update the selected target on this slice or the whole volume")
        hints.addWidget(self.update_hints)
        hints.addStretch(1)
        self.layout.addWidget(self.hint_panel)
        self.hint_panel.hide()
        self.hint_escape = qt.QShortcut(qt.QKeySequence("Escape"), self.dock)
        self.hint_escape.setContext(qt.Qt.WidgetWithChildrenShortcut)

        self.conversation = qt.QSplitter(qt.Qt.Vertical)
        self.conversation.setChildrenCollapsible(False)
        self.history = qt.QTextBrowser()
        self.history.setMinimumHeight(160)
        self.history.setStyleSheet("QTextBrowser { padding: 8px; font-size: 13px; }")
        self.conversation.addWidget(self.history)
        self.prompt = qt.QPlainTextEdit()
        self.prompt.setMinimumHeight(90)
        self.prompt.setStyleSheet("QPlainTextEdit { padding: 6px; font-size: 13px; }")
        self.conversation.addWidget(self.prompt)
        self.conversation.setStretchFactor(0, 4)
        self.conversation.setStretchFactor(1, 1)
        self.conversation.setSizes([440, 120])
        self.layout.addWidget(self.conversation, 1)
        self.shortcut = qt.QShortcut(qt.QKeySequence("Ctrl+Return"), self.prompt)
        self.shortcut.setContext(qt.Qt.WidgetShortcut)
        shortcuts = qt.QLabel("Ctrl+Enter to send · Enter for a new line")
        shortcuts.setWordWrap(True)
        shortcuts.setToolTip("Drag the divider above the input to resize the conversation.")
        self.layout.addWidget(shortcuts)
        actions = qt.QHBoxLayout()
        self.send_button = qt.QPushButton("Send prompt")
        actions.addWidget(self.send_button)
        self.cancel_button = qt.QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        actions.addWidget(self.cancel_button)
        self.status = qt.QLabel()
        self.status.setToolTip("Current operation")
        self.status.hide()
        actions.addWidget(self.status)
        self.layout.addLayout(actions)

        self.editor_dock = qt.QDockWidget("MONAI Label · Manual editing", main)
        self.editor_dock.setObjectName("MONAILabelEditorDock")
        self.editor = slicer.qMRMLSegmentEditorWidget()
        self.editor.setMRMLScene(slicer.mrmlScene)
        self.editor_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
        self.editor.setMRMLSegmentEditorNode(self.editor_node)
        scroll = qt.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.editor)
        self.editor_dock.setWidget(scroll)
        main.addDockWidget(qt.Qt.LeftDockWidgetArea, self.editor_dock)
        self.editor_dock.hide()
        self.add_draft_controls()
        self.save_button = qt.QPushButton("Submit for review")
        self.save_button.setToolTip("Submit the complete annotation for review")
        self.layout.addWidget(self.save_button)
        self.review_comment = qt.QLineEdit()
        self.review_comment.setPlaceholderText("Review comment (optional)")
        self.review_comment.setObjectName("monailabel-review-comment")
        self.layout.addWidget(self.review_comment)
        review_row = qt.QHBoxLayout()
        self.good_button = qt.QPushButton("Accept current mask")
        self.bad_button = qt.QPushButton("Request changes")
        self.good_button.setToolTip("Accept the segmentation, including your corrections")
        self.bad_button.setToolTip("Return the annotation without submitting local edits")
        self.good_button.setObjectName("monailabel-review-good")
        self.bad_button.setObjectName("monailabel-review-bad")
        review_row.addWidget(self.good_button)
        review_row.addWidget(self.bad_button)
        self.layout.addLayout(review_row)
        panel_shortcuts.add_controls(self)
        next_sample.add_controls(self)
        review_aids.add_controls(self)
        correction_time.watch(self, qt, slicer)

        self.dock.setWidget(container)
        main.addDockWidget(qt.Qt.RightDockWidgetArea, self.dock)
        main.resizeDocks([self.dock], [440], qt.Qt.Horizontal)
        self.show_welcome()

    def connect_signals(self):
        """Give every signal of the panel one handler, from this release of the bridge.

        This also runs when the bridge is updated in place. A handler connected by the
        release that built the panel would otherwise stay on its control until Slicer
        restarts, without the checks added since.
        """

        def bind(name, signal, handler):
            control = getattr(self, name, None)
            # A panel built by an earlier release may lack a control.
            if control is not None:
                rebind(getattr(control, signal), handler)

        bind("timer", "timeout", self.tick)
        bind("guide_button", "toggled", lambda shown: self.guide.setVisible(shown))
        bind("pop_button", "clicked", self.toggle_floating)
        bind("load_button", "clicked", self.open_selected)
        bind("refresh_button", "clicked", self.refresh)
        bind("reload_button", "clicked", self.open_selected)
        bind("sample_options", "toggled", lambda shown: self.sample_panel.setVisible(shown))
        bind("hint_target", "editTextChanged", self.set_interaction_target)
        bind("update_hints", "clicked", self.update_interaction)
        bind("models", "currentIndexChanged", self.select_interaction_model)
        bind("model_versions", "currentIndexChanged", self.select_version)
        bind("hint_escape", "activated", lambda: spatial_hints.cancel_placement(self))
        bind("shortcut", "activated", self.send)
        bind("send_button", "clicked", self.send)
        bind("cancel_button", "clicked", self.cancel)
        bind("edit_button", "toggled", lambda shown: self.editor_dock.setVisible(shown))
        bind("editor_dock", "visibilityChanged", lambda shown: self.edit_button.setChecked(shown))
        bind("restore_button", "clicked", lambda: self.recovery.restore())
        bind("replace_button", "clicked", self.replace_draft)
        # A click passes its checked state, which is not the wish to move on.
        bind("save_button", "clicked", lambda: self.save())
        bind("good_button", "clicked", lambda: self.review_decision("accepted"))
        bind("bad_button", "clicked", lambda: self.review_decision("changes_requested"))
        bind("save_next_button", "clicked", lambda: self.save(and_next=True))
        bind(
            "good_next_button",
            "clicked",
            lambda: self.review_decision("accepted", and_next=True),
        )
        bind(
            "bad_next_button",
            "clicked",
            lambda: self.review_decision("changes_requested", and_next=True),
        )
        bind("next_button", "clicked", lambda: next_sample.start(self))
        bind(
            "dock",
            "topLevelChanged",
            lambda floating: self.pop_button.setText("Dock panel" if floating else "Pop out"),
        )
        for action in self.view_menu.actions():
            view = action.data()
            rebind(action.triggered, lambda checked=False, v=view: self.select_slice_view(v))
        for key, button in self.hint_buttons.items():
            kind, positive = spatial_hints.tool(key)
            rebind(
                button.clicked,
                lambda checked=False, k=kind, p=positive: self.place_hint(k, p),
            )
        self.connect_scope_actions()
        for name, shortcut in panel_shortcuts.install(self).items():
            rebind(shortcut.activated, lambda n=name: panel_shortcuts.activate(self, n))
        bind("mask_button", "clicked", lambda: panel_shortcuts.toggle_mask(self))
        for name, signal, action in review_aids.SIGNALS:
            bind(name, signal, lambda value=None, a=action: getattr(review_aids, a)(self, value))
        # Starting a running timer restarts it.
        self.timer.start()

    def connect_scope_actions(self):
        for action in self.hint_scope_menu.actions():
            scope = action.data()
            rebind(
                action.triggered, lambda checked=False, v=scope: self.set_hint_scope(v, run=True)
            )

    def show_welcome(self):
        """Give an empty conversation a starting point without replacing chat history."""
        self.prompt.setPlaceholderText(
            "Ask about your review…\nTry “Accept my corrected segmentation”"
            if self.review_mode
            else "Describe your annotation…\nTry “Annotate spleen on this slice”"
        )
        if self.history.toPlainText().strip():
            return
        if self.review_mode:
            guidance = (
                "<p>You’re in <b>review mode</b>. Inspect the segmentation and use "
                "<b>Manual editing</b> to make any corrections.</p>"
                "<p><b>Accept current mask</b> saves your corrections. "
                "<b>Request changes</b> returns the submission with your feedback.</p>"
                "<p><b>Try a review prompt</b></p>"
                "<ul><li>Accept my corrected segmentation</li>"
                "<li>Mark this annotation as needs changes</li></ul>"
                "<p>Your review is saved only when you submit a decision.</p>"
            )
        else:
            guidance = (
                "<p>Describe what you want to annotate. I can help create "
                "editable segmentations, bounding boxes and regions.</p>"
                "<p><b>Try a prompt</b></p>"
                "<ul><li>Annotate spleen on this slice</li>"
                "<li>Annotate liver on all slices</li>"
                "<li>Create a bounding box for spleen on this slice using "
                "<i>the name of a hosted vision model</i></li></ul>"
                "<p>Segmentation uses the selected model. To locate anatomy without coordinates, "
                "name a hosted vision model that this project has, such as GPT Astra, "
                "Claude Fable or Gemini.</p>"
                "<p>Inspect and correct the result, then submit the complete "
                "annotation for review.</p>"
            )
        self.history.setHtml("<h3>Welcome to MONAI Label</h3>" + guidance + "<hr>")

    def append_message(self, role, message):
        """Append a plain chat paragraph without inheriting selected welcome formatting."""
        cursor = qt.QTextCursor(self.history.document)
        cursor.movePosition(qt.QTextCursor.End)
        paragraph = qt.QTextBlockFormat()
        paragraph.setTopMargin(8)
        cursor.insertBlock(paragraph, qt.QTextCharFormat())
        text = html.escape(message).replace("\n", "<br>")
        cursor.insertHtml(f"<b>{html.escape(role)}</b>: {text}")
        self.history.setTextCursor(cursor)
        self.history.ensureCursorVisible()

    def toggle_floating(self):
        floating = not self.dock.isFloating()
        self.dock.setFloating(floating)
        if floating:
            self.dock.resize(560, 800)
        self.dock.show()
        self.prompt.setFocus()

    def add_version_control(self):
        """Give the panel the Version menu of a trained model, in the row below Model."""
        if hasattr(self, "model_versions"):
            return
        self.version_label = qt.QLabel("Version")
        self.model_versions = qt.QComboBox()
        self.model_versions.setAccessibleName("Model version")
        self.model_versions.setToolTip("The version of this trained model that annotates")
        self.version_label.hide()
        self.model_versions.hide()
        # A panel built by an earlier release has the Model row and no Version row.
        for index in range(self.layout.count()):
            form = self.layout.itemAt(index).layout()
            if form and form.indexOf(self.models) >= 0:
                form.addRow(self.version_label, self.model_versions)
                break

    def add_draft_controls(self):
        if not hasattr(self, "restore_button"):
            self.draft_status = qt.QLabel("")
            self.draft_status.setWordWrap(True)
            self.layout.addWidget(self.draft_status)
            self.restore_button = qt.QPushButton("Restore draft")
            self.restore_button.hide()
            self.layout.addWidget(self.restore_button)
        # Messages can quote a segment name or a server reply. Never render them as markup.
        self.draft_status.setTextFormat(qt.Qt.PlainText)
        if not hasattr(self, "replace_button"):
            self.replace_button = qt.QPushButton("Replace with current mask")
            self.replace_button.setToolTip("Delete the earlier draft and save this viewer's mask")
            self.replace_button.hide()
            self.layout.addWidget(self.replace_button)

    def confirm(self, text, title):
        """Ask without the dock timer starting other work behind the dialog."""
        self.timer.stop()
        try:
            return slicer.util.confirmOkCancelDisplay(text, windowTitle=title)
        finally:
            self.timer.start()

    def replace_draft(self):
        # Deleting an earlier draft is always the user's own decision.
        if self.recovery and self.confirm(
            "Replace the earlier draft with the mask in this viewer? "
            "The earlier draft will be deleted.",
            "Replace draft",
        ):
            self.recovery.replace()

    def request(self, path, body=None, raw=False, headers=None):
        binary = isinstance(body, bytes)
        data = body if binary else json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            self.url + path,
            data=data,
            headers={
                "Content-Type": "application/octet-stream" if binary else "application/json",
                "Authorization": f"Bearer {self.token}",
                **(headers or {}),
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=180, context=self.tls_context) as response:
                result = response.read()
        except urllib.error.HTTPError as error:
            try:
                detail = json.loads(error.read()).get("detail", f"HTTP {error.code}")
            except ValueError:
                detail = f"HTTP {error.code}"
            if error.code == 404 and path.endswith("/spatial-inference"):
                detail = (
                    "Restart MONAI Label and reopen the viewer to enable Update. "
                    "Your draft is preserved."
                )
            failure = RuntimeError(str(detail))
            # Draft recovery tells conflicts and expired sessions from network failures.
            failure.status = error.code
            raise failure from error
        return result if raw else json.loads(result)

    def request_mask(self, path, shape):
        content = self.request(path + ".bin", raw=True)
        if len(content) != int(np.prod(shape)):
            raise RuntimeError("Returned mask dimensions do not match the source volume.")
        return np.frombuffer(content, dtype=np.uint8).reshape(shape)

    def report_error(self, error):
        text = str(error)
        self.append_message("Assistant · error", text)

    def cancel(self):
        if self.job_id:
            self.cancel_requested = True
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling…")

    def run(self, work, callback):
        if self.future:
            return
        if not self.job_id:
            self.status.setText("Opening…" if self.loading else "Working…")
        self.set_busy(True)
        self.callback = callback
        self.future = self.executor.submit(work)

    def set_busy(self, busy):
        busy = busy or self.loading
        self.status.setVisible(busy)
        for widget in (self.load_button, self.send_button, self.refresh_button, self.reload_button):
            widget.setEnabled(not busy)
        self.models.setEnabled(not busy)
        self.hint_target.setEnabled(not busy and (self.can_annotate or self.can_review))
        hint_ready = (
            not busy and bool(self.interaction_target) and (self.can_annotate or self.can_review)
        )
        self.update_hints.setEnabled(hint_ready)
        self.views.setEnabled(not busy)
        for button in self.hint_buttons.values():
            button.setEnabled(hint_ready)
        self.restore_button.setEnabled(not busy)
        self.replace_button.setEnabled(not busy)
        self.save_button.setEnabled(not busy and self.can_annotate)
        self.save_button.setVisible(self.can_annotate and not self.review_mode)
        # Annotation mode shows nothing of review, whatever the roles of the account.
        reviewable = (
            self.review_mode
            and self.can_review
            and bool(self.asset and self.asset.get("annotation_id"))
        )
        for widget in (self.good_button, self.bad_button, self.review_comment):
            widget.setEnabled(not busy and reviewable)
            widget.setVisible(reviewable)
        self.cancel_button.setVisible(bool(self.job_id))
        self.cancel_button.setEnabled(bool(self.job_id) and not self.cancel_requested)
        panel_shortcuts.refresh(self)
        next_sample.refresh(self, busy, reviewable)
        review_aids.refresh_controls(self, busy)

    def tick(self):
        if getattr(self, "hint_placement", None):
            interaction = slicer.app.applicationLogic().GetInteractionNode()
            node, _, kind = self.hint_placement
            # Escape exits native placement. Leave completed hints available for Update.
            if interaction.GetCurrentInteractionMode() != interaction.Place and not (
                kind == "box" and node.GetNumberOfDefinedControlPoints() == 2
            ):
                spatial_hints.cancel_placement(self)
        if self.future and not self.future.done():
            # Slicer's Qt loop otherwise holds the GIL between Python callbacks.
            # Yield briefly so background I/O can finish while the UI stays responsive.
            time.sleep(0.001)
        if self.future and self.future.done():
            future, callback = self.future, self.callback
            self.future = None
            try:
                callback(future.result())
            except Exception as error:
                self.loading = False
                self.job_id = None
                self.report_error(error)
            self.set_busy(bool(self.future or self.job_id))
        if self.job_id and self.future is None:
            if self.cancel_requested:
                self.cancel_requested = False
                self.run(
                    lambda: self.request(f"/api/jobs/{self.job_id}/cancel", {}), self.job_updated
                )
            else:
                self.run(lambda: self.request(f"/api/jobs/{self.job_id}"), self.job_updated)
        if self.recovery and not (self.future or self.job_id or self.loading):
            try:
                self.recovery.tick()
            except Exception as error:
                self.draft_status.setText(f"Draft not synced. {error}")
        next_sample.tick(self)
        review_aids.tick(self)
        correction_time.tick(self)

    def refresh(self):
        if self.future or self.job_id:
            return
        self.run(
            lambda: (
                self.request(f"/api/projects/{self.project_id}"),
                self.request(f"/api/projects/{self.project_id}/assets"),
                self.request(f"/api/projects/{self.project_id}/models"),
                self.request(f"/api/projects/{self.project_id}/permissions"),
                self.request("/api/auth/me"),
            ),
            self.refreshed,
        )

    def refreshed(self, result):
        self.project, assets, models, permissions, user = result
        self.available_models = models
        if self.segmentation and self.segmentation.GetScene():
            self.sync_labels(self.segmentation)
        self.can_annotate = bool(set(permissions["roles"]) & {"annotator", "manager"})
        self.can_review = bool(set(permissions["roles"]) & {"reviewer", "manager"})
        self.editor.setEnabled(self.can_annotate or self.can_review)
        mode = "Review" if self.review_mode else "Annotation"
        self.title.setText(f"{self.project['name']} · {mode} · {user['username']}")
        notes = self.project.get("structure_guide", {})
        guidance = [self.project.get("instructions", "")]
        for label in self.project["labels"]:
            if note := notes.get(str(label["id"])):
                guidance.append(f"{label['name']}\n{note}")
        text = "\n\n".join(filter(None, guidance))
        self.guide.setPlainText(text)
        self.guide_button.setVisible(bool(text))
        if not text:
            self.guide_button.setChecked(False)
        selected_asset = self.assets.currentData
        selected_model = self.models.currentData
        self.assets.clear()
        for asset in assets:
            if asset["kind"] == "volume3d":
                self.assets.addItem(f"{asset['name']} · {asset['split']}", asset["id"])
        self.models.blockSignals(True)
        self.list_models(models)
        asset_index = self.assets.findData(selected_asset)
        if asset_index >= 0:
            self.assets.setCurrentIndex(asset_index)
        model_index = self.model_index(selected_model) if selected_model else -1
        if model_index < 0:
            default = self.project.get("annotation_model_id") or next(
                iter(self.project.get("defaults", {}).values()), None
            )
            model_index = self.model_index(default) if default else -1
        if models:
            self.models.setCurrentIndex(
                model_index if model_index >= 0 else self.model_index(models[0]["id"])
            )
        self.models.blockSignals(False)
        self.configure_interaction()
        if not models:
            self.append_message(
                "Assistant",
                "No annotation model is connected. Configure a model in the "
                "web console's Models page, set defaults, then refresh here.",
            )
        if self.initial_asset:
            index = self.assets.findData(self.initial_asset)
            self.initial_asset = None
            if index >= 0:
                self.assets.setCurrentIndex(index)
                self.open_selected()

    def list_models(self, models):
        """Fill Model: a heading for each group, and each model once below its own."""
        self.models.clear()
        # A trained model is listed once. Its entry stands for one of its versions: the
        # newest, until Version or a reply chooses another.
        self.model_families = {}
        for model in models:
            self.model_families.setdefault(model.get("learner_id") or model["id"], []).append(model)
        self.model_chosen = {key: v[-1]["id"] for key, v in self.model_families.items()}
        groups = list(dict.fromkeys(m.get("catalog_group", "Trained models") for m in models))
        for index, group in enumerate(groups):
            if index:
                self.models.insertSeparator(self.models.count)
            self.models.addItem(group)
            heading = self.models.model().item(self.models.count - 1)
            heading.setEnabled(False)
            heading.setSelectable(False)
            font = heading.font()
            font.setBold(True)
            heading.setFont(font)
            for versions in self.model_families.values():
                if versions[0].get("catalog_group", "Trained models") == group:
                    self.models.addItem(versions[-1]["name"], versions[-1]["id"])

    def model_index(self, identifier):
        """Where Model lists a model, with its entry made to stand for this version."""
        for key, versions in getattr(self, "model_families", {}).items():
            if any(model["id"] == identifier for model in versions):
                index = self.models.findData(self.model_chosen[key])
                if index >= 0 and self.model_chosen[key] != identifier:
                    self.models.setItemData(index, identifier)
                    self.model_chosen[key] = identifier
                    if index == self.models.currentIndex:
                        self.show_versions()
                return index
        return self.models.findData(identifier)

    def show_versions(self):
        """List the versions of the chosen model, newest first, when it has several."""
        if not hasattr(self, "model_versions"):
            return
        chosen = self.models.currentData
        versions = next(
            (
                versions
                for versions in getattr(self, "model_families", {}).values()
                if len(versions) > 1 and any(model["id"] == chosen for model in versions)
            ),
            [],
        )
        self.model_versions.blockSignals(True)
        self.model_versions.clear()
        for number, model in reversed(list(enumerate(versions, 1))):
            self.model_versions.addItem(version_day(number, model), model["id"])
        if versions:
            self.model_versions.setCurrentIndex(self.model_versions.findData(chosen))
        self.model_versions.blockSignals(False)
        self.model_versions.setVisible(bool(versions))
        self.version_label.setVisible(bool(versions))

    def select_version(self, *args):
        identifier = self.model_versions.currentData
        if identifier and identifier != self.models.currentData:
            self.model_index(identifier)
            self.select_interaction_model()

    def target_colors(self, model):
        """The color of each label name: the project's, else the model's standard color."""
        colors = {
            name.casefold(): color for name, color in (model.get("target_colors") or {}).items()
        }
        for label in (self.project or {}).get("labels", []):
            if label["id"] and label.get("color"):
                colors[label["name"].casefold()] = label["color"]
        return colors

    def open_selected(self):
        self.open_asset(self.assets.currentData)

    def open_asset(self, identifier, name=None, confirmed=False):
        """Load a sample of the project. `confirmed`: the person gave up unsaved edits."""
        if self.future or self.job_id or self.loading:
            return
        if not identifier:
            return
        if (
            not confirmed
            and next_sample.unsaved(self)
            and not self.confirm(next_sample.UNSAVED, "Unsaved edits")
        ):
            return
        self.loading = True
        mode = "review" if self.review_mode else "annotation"
        shown = self.session_asset or (self.asset or {}).get("id")

        def load():
            if identifier != shown:
                # The server checks that this viewer may show the sample, and a browser
                # desktop is then listed under it. A refusal leaves the open sample.
                self.request(f"/api/assets/{identifier}/viewer-session", {"mode": mode})
                self.session_asset = identifier
            files = (
                self.request(f"/api/assets/{identifier}/viewer-files")
                if self.shared_filesystem
                else {}
            )
            asset = files.get("asset") or self.request(f"/api/assets/{identifier}")
            # Read, and told when the sample opens, in a review session only: a sample
            # opened to annotate shows nothing of review, whatever the account's roles.
            reviewing = self.review_mode and self.can_review
            decision = self.latest_decision(asset) if reviewing else None
            directory = Path(self.temporary.name)
            path = volume_files.local_nifti(files.get("image_path"), directory)
            if path is None:
                # Asset identity also separates equal pixels with different image geometry.
                path = directory / f"{asset['id']}.nii"
                if not path.is_file():
                    content = self.request(f"/api/assets/{identifier}/image", raw=True)
                    path.write_bytes(content)
            mask = None
            if asset["annotation_id"]:
                if files.get("mask_path"):
                    with contextlib.suppress(OSError):
                        mask = np.load(files["mask_path"], mmap_mode="r", allow_pickle=False)
                if mask is None:
                    mask = self.request_mask(
                        f"/api/annotations/{asset['annotation_id']}/mask", asset["spatial_shape"]
                    )
                if mask.dtype != np.uint8 or tuple(mask.shape) != tuple(asset["spatial_shape"]):
                    raise RuntimeError("Saved mask does not match the source volume.")
            return asset, str(path), mask, decision

        def loaded(result):
            try:
                self.opened(result)
                if name is not None:
                    # The list of samples may be older than the server's answer. It names
                    # the sample only once that is open: a refused one is not selected.
                    if self.assets.findData(identifier) < 0:
                        self.assets.addItem(name, identifier)
                    self.assets.setCurrentIndex(self.assets.findData(identifier))
            finally:
                self.loading = False

        self.run(load, loaded)

    def opened(self, result):
        asset, path, mask, decision = result
        volume = None
        segmentation = None
        try:
            volume = slicer.util.loadVolume(path)
            if not volume:
                raise RuntimeError(
                    "Slicer could not load the NIfTI volume. Try reopening the sample."
                )
            name = volume_files.volume_name(asset["name"])
            volume.SetName(name)
            # Native Save must ask for a destination instead of overwriting our input cache.
            volume.GetStorageNode().SetFileName("")
            self.reverses_slices(volume, asset)
            segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
            segmentation.SetName(f"{name} segmentation")
            segmentation.CreateDefaultDisplayNodes()
            segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume)
            self.sync_labels(segmentation)
            if mask is not None:
                self.write_mask(mask, asset, volume, segmentation)
        except Exception:
            for node in (segmentation, volume):
                if node:
                    slicer.mrmlScene.RemoveNode(node)
            raise
        # Keep the previous case and its edits until the replacement is valid.
        spatial_hints.cancel_placement(self)
        for node in (*self.region_nodes, self.segmentation, self.volume):
            if node:
                slicer.mrmlScene.RemoveNode(node)
        self.region_nodes = []
        self.interaction_target = ""
        self.hint_target.setEditText("")
        self.asset, self.volume, self.segmentation = asset, volume, segmentation
        correction_time.opened(self)
        self.decision = decision
        self.editor.setSegmentationNode(self.segmentation)
        self.editor.setSourceVolumeNode(self.volume)
        self.editor.setUndoEnabled(True)
        self.editor.setMaximumNumberOfUndoStates(5)
        slicer.util.setSliceViewerLayers(background=self.volume)
        slicer.util.resetSliceViews()
        self.context["asset_id"] = self.asset["id"]
        self.proposal_id = None
        self.restore_button.hide()
        self.replace_button.hide()
        self.draft_status.setText("")
        self.recovery = None
        can_edit = self.can_review if self.review_mode else self.can_annotate
        if can_edit:
            self.recovery = volume_drafts.VolumeDraft(self, mask)
        self.sample_name.setText(f"{name} · revision {self.asset['revision']}")
        if decision:
            self.append_message(
                "Assistant", "Latest review decision: " + self.describe_decision(decision)
            )
        self.configure_interaction()
        review_aids.opened(self)

    @staticmethod
    def reverses_slices(volume, asset):
        if slicer.util.arrayFromVolume(volume).shape != tuple(reversed(asset["spatial_shape"])):
            raise RuntimeError("Loaded volume geometry differs from the source voxel grid.")
        matrix = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(matrix)
        return geometry.slicer_reverses_slices(
            np.asarray(asset["affine"]),
            slicer.util.arrayFromVTKMatrix(matrix),
            asset["spatial_shape"],
        )

    def source_matrix(self, inverse=False):
        """Map prompt coordinates through the immutable source grid, not display IJK."""
        affine = np.asarray(self.asset["affine"])
        return slicer.util.vtkMatrixFromArray(np.linalg.inv(affine) if inverse else affine)

    def current_mask(self):
        if self.loading:
            raise RuntimeError("Wait for the image and annotation to finish loading.")
        if not self.asset or not self.volume or not self.segmentation:
            raise RuntimeError("Open a sample before annotating or submitting a review.")
        if not self.volume.GetScene() or not self.segmentation.GetScene():
            raise RuntimeError("The image or segmentation was removed. Reopen the sample.")
        if self.volume.GetParentTransformNode() or self.segmentation.GetParentTransformNode():
            raise RuntimeError(
                "Harden or remove transforms before saving to the source voxel grid."
            )
        reverse = self.reverses_slices(self.volume, self.asset)
        # Only project labels have a place in the mask. Never drop other voxels silently.
        segments = self.segmentation.GetSegmentation()
        known = {str(label["id"]) for label in self.project["labels"] if label["id"]}
        for index in range(segments.GetNumberOfSegments()):
            identifier = segments.GetNthSegmentID(index)
            if identifier not in known and np.any(
                slicer.util.arrayFromSegmentBinaryLabelmap(
                    self.segmentation, identifier, self.volume
                )
            ):
                name = segments.GetSegment(identifier).GetName()
                raise RuntimeError(
                    f'Segment "{name}" is not a project label, so its voxels cannot be saved '
                    "or submitted. Paint them with a project label, then remove that segment."
                )
        mask = np.zeros(self.asset["spatial_shape"], dtype=np.uint8)
        for label in self.project["labels"]:
            if label["id"] == 0:
                continue
            kji = slicer.util.arrayFromSegmentBinaryLabelmap(
                self.segmentation, str(label["id"]), self.volume
            )
            if reverse:
                kji = kji[::-1]
            selected = kji.transpose(2, 1, 0) > 0
            if np.any(selected & (mask != 0)):
                raise RuntimeError(
                    "This integration requires mutually exclusive segmentation labels."
                )
            mask[selected] = label["id"]
        return mask

    def sync_labels(self, node):
        """Keep project display colors and IDs consistent without replacing mask data."""
        segments = node.GetSegmentation()
        for label in self.project["labels"]:
            if not label["id"]:
                continue
            identifier = str(label["id"])
            color = tuple(int(label["color"][i : i + 2], 16) / 255 for i in (1, 3, 5))
            segment = segments.GetSegment(identifier)
            if segment:
                segment.SetColor(color)
            else:
                segments.AddEmptySegment(identifier, label["name"], color)

    def apply_mask(self, values, edit=True):
        """Write a mask to the open sample. `edit`: it is a change the person makes now."""
        self.write_mask(values, self.asset, self.volume, self.segmentation)
        if not edit:
            correction_time.settle(self)

    def write_mask(self, values, asset, volume, segmentation):
        mask = np.asarray(values, dtype=np.uint8)
        if tuple(mask.shape) != tuple(asset["spatial_shape"]):
            raise RuntimeError("Mask shape differs from the loaded volume.")
        if self.reverses_slices(volume, asset):
            mask = mask[:, :, ::-1]
        for label in self.project["labels"]:
            if label["id"]:
                slicer.util.updateSegmentBinaryLabelmapFromArray(
                    (mask == label["id"]).astype(np.uint8).transpose(2, 1, 0),
                    segmentation,
                    str(label["id"]),
                    volume,
                )
        segmentation.GetDisplayNode().SetVisibility(True)
        segmentation.GetDisplayNode().SetVisibility2D(True)
        segmentation.GetDisplayNode().SetOpacity2DFill(0.25)
        segmentation.GetDisplayNode().SetOpacity2DOutline(1.0)

    def send(self):
        if self.loading:
            self.append_message("Assistant", "Wait for the image to finish loading.")
            return
        if self.future or self.job_id:
            return
        try:
            self.send_prompt()
        except Exception as error:
            self.report_error(error)

    def send_prompt(self, spatial_update=False):
        message = (
            "Update the selected target segmentation."
            if spatial_update
            else self.prompt.toPlainText().strip()
        )
        if not message:
            return
        self.append_message("You", message)
        if self.asset:
            self.before_prediction = hashlib.sha256(self.current_mask().tobytes()).hexdigest()
        context = dict(self.context)
        context["viewer_actions"] = (
            ["remove_regions", "roi", "box", "edit_spatial_prompts", "set_interaction_mode"]
            # The chat tool offers the scribble and lasso modes only to a viewer that draws them.
            + ["stroke_prompts"]
            + (["clear_segments", "undo", "redo"] if self.can_annotate or self.can_review else [])
            + (["submit"] if self.can_annotate and not self.review_mode else [])
            + (["review_annotation"] if self.can_review and self.review_mode else [])
        )
        if self.asset:
            context["base_revision"] = self.asset["revision"]
        if context.get("asset_id") != self.conversation_asset_id:
            self.conversation_id = None
            self.conversation_asset_id = context.get("asset_id")
        context.pop("slice", None)
        scope = self.current_slice()
        if scope:
            context["slice"] = scope
        context.pop("spatial_prompt", None)
        context["spatial_objects"] = []
        if self.volume and scope:
            context["spatial_objects"], _ = spatial_hints.inventory(self)
        context["interaction_mode"] = self.interaction_mode
        context["interaction_target"] = self.interaction_target
        self.before_spatial = context["spatial_objects"]
        self.before_slice = scope
        if (
            self.volume
            and (not spatial_update or self.hint_specification)
            and self.selected_hint()
            and self.selected_hint().IsA("vtkMRMLMarkupsROINode")
        ):
            context["spatial_prompt"] = self.capture_spatial_hint()
        self.before_legacy_hint = context.get("spatial_prompt")
        self.before_hint_node = self.selected_hint()
        selected_model = self.models.currentData
        if selected_model:
            context["model_id"] = selected_model
        else:
            context.pop("model_id", None)
        defaults = self.project["defaults"]
        if defaults:
            context.setdefault("baseline_id", next(iter(defaults.values())))
        if not spatial_update:
            self.prompt.clear()
        route = "spatial-inference" if spatial_update else "assistant"
        body = (
            {"context": context, "scope": self.hint_scope_value}
            if spatial_update
            else {
                "message": message,
                "context": context,
                "conversation_id": self.conversation_id,
            }
        )
        self.run(
            lambda: self.request(f"/api/projects/{self.project_id}/{route}", body), self.replied
        )

    def selected_hint(self):
        return slicer.mrmlScene.GetNodeByID(slicer.modules.markups.logic().GetActiveListID())

    def select_hint(self, node):
        spatial_hints.observe_selection(node)
        slicer.modules.markups.logic().SetActiveListID(node)

    def show_target_color(self, target):
        """Keep the color beside Target label that of the label named there, or none."""
        box = self.hint_target
        index = max(box.findText(target, qt.Qt.MatchFixedString), 0)
        if index == box.currentIndex:
            return
        # Choosing an entry writes its own spelling and moves the cursor: put both back.
        editor = box.lineEdit()
        text, cursor = editor.text, editor.cursorPosition
        box.blockSignals(True)
        box.setCurrentIndex(index)
        box.setEditText(text)
        editor.setCursorPosition(cursor)
        box.blockSignals(False)

    def set_interaction_target(self, text):
        target = str(text).strip()
        self.show_target_color(target)
        if target != self.interaction_target:
            spatial_hints.cancel_placement(self)
            self.interaction_target = target
        spatial_hints.show_target(self, target)
        self.set_busy(bool(self.future or self.job_id))

    def select_slice_view(self, name):
        self.slice_view = name
        self.views.setToolTip("Slice view: " + name)
        color = {"Red": "#e74c3c", "Yellow": "#e2bd2a", "Green": "#33a86b"}[name]
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">'
            '<path fill="none" stroke="' + color + '" stroke-width="1.8" stroke-linejoin="round" '
            'd="M4 7l8-4 8 4-8 4Z M4 12l8 4 8-4 M4 17l8 4 8-4"/></svg>'
        )
        pixmap = qt.QPixmap()
        pixmap.loadFromData(qt.QByteArray(svg), "SVG")
        self.views.setIcon(qt.QIcon(pixmap))
        for action in self.view_menu.actions():
            action.setChecked(action.data() == name)
        if hasattr(self, "interaction_mode") and hasattr(self, "hint_buttons"):
            spatial_hints.cancel_placement(self)

    def select_interaction_model(self, *args):
        if not self.models.currentData:
            index = self.model_index(getattr(self, "hint_model_id", None))
            if index >= 0:
                self.models.blockSignals(True)
                self.models.setCurrentIndex(index)
                self.models.blockSignals(False)
            return
        spatial_hints.cancel_placement(self)
        self.configure_interaction()
        self.hint_panel.setVisible(bool(self.models.currentData))
        spatial_hints.show_target(
            self, self.interaction_target if self.hint_specification else None
        )

    def hint_icon(self, name, accent=False):
        paths = json.loads((Path(__file__).parent / "interaction-icons.json").read_text())
        icon = qt.QIcon()
        for state, color in (
            (
                qt.QIcon.Off,
                "#ffffff"
                if accent
                else self.hint_panel.palette.color(qt.QPalette.WindowText).name(),
            ),
            (qt.QIcon.On, "#176b86"),
        ):
            svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
                'viewBox="0 0 24 24"><path fill="'
                + (color if name == "update" else "none")
                + '" stroke="'
                + color
                + '" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="'
                + paths[name]
                + '"/></svg>'
            )
            pixmap = qt.QPixmap()
            pixmap.loadFromData(qt.QByteArray(svg), "SVG")
            icon.addPixmap(pixmap, qt.QIcon.Normal, state)
        return icon

    def hint_button(self, title, icon):
        button = qt.QToolButton()
        button.setAccessibleName(title)
        button.setToolTip(title)
        button.setIcon(self.hint_icon(icon))
        button.setIconSize(qt.QSize(20, 20))
        button.setFixedSize(28, 30)
        return button

    def set_hint_scope(self, value, run=False):
        self.hint_scope_value = value
        self.update_hints.setText("Update volume" if value == "full" else "Update slice")
        for action in self.hint_scope_menu.actions():
            action.setChecked(action.data() == value)
        self.place_update()
        if run:
            self.update_interaction()

    def place_update(self):
        """Put Update below the prompt tools when the narrowest panel has no room beside them.

        A row with less room than it needs takes the difference from its widest control,
        which is Update, and Qt then shortens its label. A wider panel would not fit
        beside Slicer's own panels on a small desktop.
        """
        rows = self.hint_panel.layout()
        tools = next(
            row
            for row in (rows.itemAt(index).layout() for index in range(rows.count()))
            if row and row.indexOf(self.hint_buttons["box"]) >= 0
        )
        tools.removeWidget(self.update_hints)
        rows.removeWidget(self.update_hints)
        # What is left of the row ends with the divider before Update and the stretch after it.
        divider = tools.itemAt(tools.count() - 2).widget()
        divider.show()
        # A tool shown or hidden just now is not yet in the size the row remembers.
        tools.invalidate()
        needed = tools.minimumSize().width() + tools.spacing + self.update_hints.sizeHint.width()
        margins = self.layout.contentsMargins()
        room = self.layout.parentWidget().minimumWidth - margins.left() - margins.right()
        if needed > room:
            divider.hide()
            rows.addWidget(self.update_hints)
        else:
            tools.insertWidget(tools.count() - 1, self.update_hints)

    def configure_interaction(self, *args):
        model = next(
            (
                m
                for m in getattr(self, "available_models", [])
                if m["id"] == self.models.currentData
            ),
            None,
        )
        specification = model.get("interaction") if model else None
        self.show_versions()
        self.hint_panel.setToolTip(
            (model["name"] if model else "Spatial prompts")
            + " · "
            + (self.interaction_target or "no target")
        )
        if model is None:
            self.hint_specification = None
            spatial_hints.cancel_placement(self)
            self.hint_panel.hide()
            return
        inputs = specification["inputs"] if specification else {}
        mode = self.interaction_mode
        if mode != "navigate" and spatial_hints.input_key(mode) not in inputs:
            spatial_hints.cancel_placement(self)
        for kind, button in self.hint_buttons.items():
            button.setVisible(kind in inputs)
        self.hint_separator.setVisible(bool(inputs))
        scopes = (
            model.get("annotation_scopes")
            or (specification.get("output_scopes") if specification else None)
            or ["current_slice", "full"]
        )
        self.update_hints.setPopupMode(
            qt.QToolButton.MenuButtonPopup if len(scopes) > 1 else qt.QToolButton.DelayedPopup
        )
        self.update_hints.setMenu(self.hint_scope_menu if len(scopes) > 1 else None)
        self.hint_scope_menu.clear()
        for value in scopes:
            action = self.hint_scope_menu.addAction(
                "Update volume" if value == "full" else "Update slice"
            )
            action.setData(value)
            action.setCheckable(True)
        self.connect_scope_actions()
        changed = getattr(self, "hint_model_id", None) != model["id"]
        self.hint_model_id = model["id"]
        self.set_hint_scope(
            (scopes[-1] if specification else scopes[0])
            if changed or self.hint_scope_value not in scopes
            else self.hint_scope_value
        )
        self.hint_specification = specification
        self.hint_target.blockSignals(True)
        self.hint_target.clear()
        self.hint_target.addItem("")
        targets = model.get("supported_targets")
        if targets is None:
            targets = [
                label["name"] for label in (self.project or {}).get("labels", []) if label["id"]
            ]
        # Each label is listed behind its color: the project's, or the standard color
        # the model's name gets when it becomes a label.
        colors = self.target_colors(model)
        for name in targets:
            # A name without a color keeps its place in the column of names.
            self.hint_target.addItem(color_icon(colors.get(name.casefold())), name)
        self.hint_target.setEditText(self.interaction_target)
        self.show_target_color(self.interaction_target)
        self.hint_target.blockSignals(False)
        self.hint_panel.show()
        self.set_busy(bool(self.future or self.job_id))

    def stop_interaction(self):
        spatial_hints.cancel_placement(self)
        if self.job_id:
            self.cancel()

    def update_interaction(self):
        if self.future or self.job_id or self.loading:
            return
        try:
            self.send_prompt(spatial_update=True)
        except Exception as exc:
            self.report_error(exc)

    def place_hint(self, kind, positive):
        try:
            if self.interaction_mode == spatial_hints.mode_of(kind, positive):
                spatial_hints.cancel_placement(self)
            else:
                spatial_hints.place(self, kind, positive)
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))

    def current_slice(self):
        if not self.volume or self.volume.GetParentTransformNode():
            return None
        matrix = self.source_matrix(inverse=True)
        view = slicer.app.layoutManager().sliceWidget(self.slice_view).mrmlSliceNode()

        def array(m):
            return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])

        display = self.volume.GetDisplayNode()
        level, window = display.GetLevel(), display.GetWindow()
        with contextlib.suppress(ValueError):
            return source_slice(
                array(matrix),
                array(view.GetXYToRAS()),
                self.asset["spatial_shape"],
                [level - window / 2, level + window / 2],
            )
        return None

    def replied(self, reply):
        self.conversation_id = reply.get("conversation_id") or self.conversation_id
        if (
            reply["data"].get("model_id")
            and reply["data"].get("client_action") != "set_interaction_mode"
        ):
            index = self.model_index(reply["data"]["model_id"])
            if index >= 0 and index == self.models.currentIndex:
                # Another version of the chosen model: its entry stays, so no signal says it.
                if getattr(self, "hint_model_id", None) != reply["data"]["model_id"]:
                    self.configure_interaction()
            elif index >= 0:
                self.models.setCurrentIndex(index)
        updated = reply["data"].get("project")
        if updated and updated["id"] == self.project["id"]:
            self.project = updated
            if self.segmentation:
                self.sync_labels(self.segmentation)
        if reply["data"].get("client_action") == "viewer_edit":
            action = reply["data"]
            before = self.checked_edit_mask(action)
            operation = action["operation"]
            if operation == "submit":
                self.save()
            elif operation in {"undo", "redo"}:
                getattr(self.editor, operation)()
                self.sync_labels(self.segmentation)
                changed = not np.array_equal(before, self.current_mask())
                self.proposal_id = None
                text = (
                    f"{'Undid' if operation == 'undo' else 'Redid'} the last segmentation edit."
                    if changed
                    else f"No segmentation change to {operation}."
                )
                self.append_message("Assistant", text)
            else:
                raise RuntimeError("This viewer operation is not supported.")
            return
        if reply["data"].get("client_action") == "set_interaction_mode":
            action = reply["data"]
            self.checked_edit_mask(action)
            spatial_hints.check(self, action["expected"], action["slice"])
            self.interaction_target = action["target"]
            self.hint_target.blockSignals(True)
            self.hint_target.setEditText(self.interaction_target)
            self.hint_target.blockSignals(False)
            if action.get("model_id"):
                index = self.model_index(action["model_id"])
                if index < 0:
                    raise RuntimeError("Refresh the viewer to load the selected model.")
                self.models.setCurrentIndex(index)
                self.configure_interaction()
            if action["mode"] == "navigate":
                self.stop_interaction()
            else:
                spatial_hints.place(self, *spatial_hints.TOOLS[action["mode"]])
            self.append_message("Assistant", reply["message"])
            return
        if reply["data"].get("client_action") == "edit_spatial_prompts":
            text = spatial_hints.apply(self, reply["data"])
            self.append_message("Assistant", reply["message"] + " " + text)
            return
        if reply["data"].get("client_action") == "clear_segments":
            text = self.clear_segments(reply["data"])
            self.append_message("Assistant", text)
            return
        if reply["data"].get("client_action") == "review_annotation":
            if not self.review_mode:
                # This session did not offer the action. Nothing of review is recorded here.
                self.append_message("Assistant", NOT_REVIEWING)
                return
            action = reply["data"]
            if (
                action["asset_id"] != self.asset["id"]
                or action["base_revision"] != self.asset["revision"]
            ):
                raise RuntimeError("Review action belongs to another sample or revision.")
            if self.before_prediction != hashlib.sha256(self.current_mask().tobytes()).hexdigest():
                raise RuntimeError(
                    "The segmentation changed while interpreting the review. Retry it."
                )
            self.review_decision(action["verdict"], action.get("comment", ""))
            return
        if reply["data"].get("client_action") == "remove_regions":
            text = self.remove_regions(reply["data"])
            self.append_message("Assistant", text)
            return
        self.append_message("Assistant", reply["message"])
        self.context.update(
            {
                k: v
                for k, v in reply["data"].items()
                if k in {"model_id", "snapshot_id", "evaluation_id"}
            }
        )
        self.job_id = reply.get("job_id")

    def checked_edit_mask(self, action):
        if not (self.can_annotate or self.can_review):
            raise RuntimeError("Annotation or review permission is required.")
        current = self.current_mask()
        if (
            action["project_id"] != self.project_id
            or action["asset_id"] != self.asset["id"]
            or action["base_revision"] != self.asset["revision"]
        ):
            raise RuntimeError("This edit belongs to another sample or revision. Reload and retry.")
        if self.before_prediction != hashlib.sha256(current.tobytes()).hexdigest():
            raise RuntimeError("The annotation changed during this request. Retry the prompt.")
        if self.editor.segmentationNode() != self.segmentation:
            raise RuntimeError(
                "Select this sample's segmentation in Manual editing before retrying."
            )
        return current

    def clear_segments(self, action):
        current = self.checked_edit_mask(action)
        if action.get("image_region") is not None:
            raise RuntimeError("Clearing a selected image region is not supported in Slicer.")
        ids = action["label_ids"]
        labels = [label for label in self.project["labels"] if label["id"] in ids and label["id"]]
        if not ids or {label["id"] for label in labels} != set(ids):
            raise RuntimeError("Clear request must name existing foreground labels.")
        scope = action.get("slice")
        updated = geometry.clear_labels(current, ids, scope)
        count = int(np.count_nonzero(current != updated))
        names = ", ".join(label["name"] for label in labels)
        where = "on the requested slice" if scope else "throughout the volume"
        if not count:
            return f"No {names} voxels to clear {where}."
        self.editor.saveStateForUndo()
        self.apply_mask(updated)
        self.proposal_id = None
        return (
            f"Cleared {names} {where} ({count:,} {'voxel' if count == 1 else 'voxels'}). "
            'Say "undo" to restore. This is a local edit until you submit.'
        )

    def job_updated(self, job):
        self.status.setText(f"{job['progress']:.0%}" if job["status"] == "running" else "Queued…")
        self.status.setToolTip(job.get("progress_message", ""))
        if job["status"] in {"failed", "cancelled", "interrupted"}:
            self.job_id = None
            raise RuntimeError(job.get("error") or job["status"])
        if job["status"] != "succeeded":
            return
        self.job_id = None
        if review_aids.compared(self, job):
            # A mask made for comparison is shown beside the annotation, never merged into it.
            return
        result = job["result"]
        self.context.update(
            {k: v for k, v in result.items() if k in {"model_id", "snapshot_id", "evaluation_id"}}
        )
        if "region_id" in result:
            identifier = result["region_id"]
            self.run(lambda: self.request(f"/api/regions/{identifier}"), self.region_proposed)
        elif "proposal_id" in result:
            identifier = result["proposal_id"]
            self.run(
                lambda: (
                    self.request(f"/api/proposals/{identifier}"),
                    self.request_mask(
                        f"/api/proposals/{identifier}/mask", self.asset["spatial_shape"]
                    ),
                ),
                self.proposed,
            )
        else:
            self.append_message("Assistant", f"{job['kind'].capitalize()} completed.")

    def region_proposed(self, region):
        if getattr(self, "before_slice", None):
            spatial_hints.check(self, self.before_spatial, self.before_slice)
        if (
            region["asset_id"] != self.asset["id"]
            or region["base_revision"] != self.asset["revision"]
        ):
            raise RuntimeError("Region belongs to another sample or revision.")
        if region.get("end_index") is not None:
            self.roi_proposed(region)
            return
        if not region["bounds"]:
            text = f"No {region['target']} was found on the selected slice. No box was added."
        else:
            low, high = region["bounds"]
            axes = [axis for axis in range(3) if axis != region["slice"]["axis"]]
            matrix = self.source_matrix()
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLMarkupsClosedCurveNode", region["target"] + " · bounding box"
            )
            node.SetAttribute("MONAILabel.Target", region["target"])
            node.SetAttribute("MONAILabel.AssetID", region["asset_id"])
            node.SetAttribute("MONAILabel.ProjectID", self.project_id)
            node.SetAttribute("MONAILabel.RegionID", region["id"])
            node.SetCurveTypeToLinear()
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                corner = list(low)
                corner[axes[0]] = (low, high)[a][axes[0]]
                corner[axes[1]] = (low, high)[b][axes[1]]
                ras = matrix.MultiplyPoint(corner + [1])
                node.AddControlPoint(vtk.vtkVector3d(*ras[:3]))
            node.GetDisplayNode().SetSelectedColor(1.0, 0.78, 0.34)
            node.GetDisplayNode().SetPropertiesLabelVisibility(False)
            self.region_nodes.append(node)
            self.select_hint(node)
            text = (
                f"Added an editable {region['target']} box on the requested slice. "
                "Drag its corners to adjust it. Box edits stay in the Slicer scene; "
                "save the scene to retain them. They are not segmentation training labels."
            )
        self.append_message("Assistant", text)

    def roi_proposed(self, region):
        first, last = region["slice"]["index"] + 1, region["end_index"] + 1
        # A range of one slice is that slice.
        where = f"slice {first}" if first == last else f"slices {first}–{last}"
        if not region["bounds"]:
            text = f"No {region['target']} was detected on {where}. No ROI was added."
        else:
            if self.volume.GetParentTransformNode():
                raise RuntimeError("Harden the volume transform before adding a source-grid ROI.")
            affine = np.asarray(self.asset["affine"])
            orientation, size = roi_geometry(affine, region["bounds"])
            transform = vtk.vtkMatrix4x4()
            for i in range(4):
                for j in range(4):
                    transform.SetElement(i, j, orientation[i, j])
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLMarkupsROINode", f"{region['target']} · ROI {first}–{last}"
            )
            node.SetAndObserveObjectToNodeMatrix(transform)
            node.SetSize(*size)
            for key, value in {
                "Target": region["target"],
                "AssetID": region["asset_id"],
                "ProjectID": self.project_id,
                "RegionID": region["id"],
            }.items():
                node.SetAttribute("MONAILabel." + key, value)
            node.GetDisplayNode().SetSelectedColor(0.3, 0.85, 1.0)
            node.GetDisplayNode().SetPropertiesLabelVisibility(False)
            node.GetDisplayNode().SetHandlesInteractive(True)
            self.region_nodes.append(node)
            self.select_hint(node)
            text = (
                f"Added an editable {region['target']} ROI spanning {where} "
                f"(numbered from 1). Target detected on {region['detected_slices']} of "
                f"{last - first + 1} {'slice' if first == last else 'slices'}; "
                "width and height enclose all detections. "
                "Save the Slicer scene to retain ROI edits. ROIs are not segmentation labels."
            )
        self.append_message("Assistant", text)

    def capture_spatial_hint(self):
        node = self.selected_hint()
        if self.volume.GetParentTransformNode() or node.GetParentTransformNode():
            raise ValueError("Harden volume and markup transforms before using a spatial hint.")
        if node.GetAttribute("MONAILabel.AssetID") not in (None, self.asset["id"]):
            raise ValueError("Select a spatial hint belonging to the current sample.")
        matrix = self.source_matrix(inverse=True)
        if node.IsA("vtkMRMLMarkupsROINode"):
            transform = node.GetObjectToWorldMatrix()
            size = node.GetSize()
            points = [
                matrix.MultiplyPoint(
                    transform.MultiplyPoint([a * size[0] / 2, b * size[1] / 2, c * size[2] / 2, 1])
                )[:3]
                for a in (-1, 1)
                for b in (-1, 1)
                for c in (-1, 1)
            ]
        else:
            points = []
            point_indices = []
            for index in range(node.GetNumberOfControlPoints()):
                if node.GetNthControlPointPositionStatus(index) != node.PositionDefined:
                    continue
                position = [0.0, 0.0, 0.0]
                node.GetNthControlPointPositionWorld(index, position)
                points.append(list(matrix.MultiplyPoint(position + [1]))[:3])
                point_indices.append(index)
        if not points:
            raise ValueError("Place a point or box before running segmentation.")
        shape = np.array(self.asset["spatial_shape"])
        coords = np.clip(np.asarray(points), 0, shape - 1)
        if node.IsA("vtkMRMLMarkupsFiducialNode"):
            return {
                "points": [
                    {
                        "coordinates": point.tolist(),
                        "positive": not node.GetNthControlPointLabel(i)
                        .lower()
                        .startswith(("-", "negative")),
                    }
                    for i, point in zip(point_indices, coords, strict=True)
                ]
            }
        return {"box": [coords.min(axis=0).tolist(), coords.max(axis=0).tolist()]}

    def remove_regions(self, action):
        if not self.can_annotate:
            raise RuntimeError("Annotation permission is required to remove a box.")
        if (
            not self.asset
            or action["asset_id"] != self.asset["id"]
            or action["project_id"] != self.project_id
        ):
            raise RuntimeError("Box removal belongs to another sample or project.")
        target = " ".join(action["target"].casefold().split())
        self.region_nodes = [
            node for node in self.region_nodes if node.GetScene() == slicer.mrmlScene
        ]
        matches = []
        for node in self.region_nodes:
            # A lasso is a closed curve too, and it is a hint, not a box of the annotation.
            if not node.IsA("vtkMRMLMarkupsClosedCurveNode") or stroke_hints.kind(node):
                continue
            # Bridge-owned nodes can identify their target through the generated name,
            # including Slicer's _1 suffixes.
            name = node.GetAttribute("MONAILabel.Target")
            if name is None:
                name = node.GetName().split(" · bounding box", 1)[0]
            if " ".join(name.casefold().split()) != target:
                continue
            if node.GetAttribute("MONAILabel.AssetID") not in (None, self.asset["id"]):
                continue
            if node.GetAttribute("MONAILabel.ProjectID") not in (None, self.project_id):
                continue
            if action.get("slice"):
                if self.volume.GetParentTransformNode():
                    raise RuntimeError(
                        "Harden the volume transform before removing boxes by slice."
                    )
                scope = action["slice"]
                matrix = self.source_matrix(inverse=True)
                on_plane = True
                for index in range(node.GetNumberOfControlPoints()):
                    ras = [0.0, 0.0, 0.0]
                    node.GetNthControlPointPositionWorld(index, ras)
                    ijk = matrix.MultiplyPoint(ras + [1.0])
                    if abs(ijk[scope["axis"]] - scope["index"]) > 0.5:
                        on_plane = False
                if not on_plane:
                    continue
            matches.append(node)
        if not matches:
            return f"No {action['target']} bounding box found in the requested sample/slice."
        if len(matches) > 1 and not action.get("all_matches"):
            return (
                f"Found {len(matches)} {action['target']} boxes. Specify 'in current slice' "
                "or say 'remove all bounding boxes for " + action["target"] + "'."
            )
        for node in matches:
            slicer.mrmlScene.RemoveNode(node)
            self.region_nodes.remove(node)
        noun = "box" if len(matches) == 1 else "boxes"
        return f"Removed {len(matches)} {action['target']} bounding {noun}."

    def proposed(self, result):
        proposal, mask = result
        if proposal.get("spatial_prompt") and getattr(self, "before_slice", None):
            spatial_hints.check(self, self.before_spatial, self.before_slice)
            if getattr(self, "before_legacy_hint", None) and (
                self.selected_hint() != self.before_hint_node
                or self.capture_spatial_hint() != self.before_legacy_hint
            ):
                raise RuntimeError("The selected spatial hint changed during inference. Retry it.")
        if proposal.get("status") == "comparison":
            raise RuntimeError("A mask made for comparison is not applied to the annotation.")
        current = self.current_mask()
        signature = hashlib.sha256(current.tobytes()).hexdigest()
        if signature != self.before_prediction:
            raise RuntimeError(
                "Local edits changed during inference. The proposal was not applied."
            )
        if (
            proposal["asset_id"] != self.asset["id"]
            or proposal["base_revision"] != self.asset["revision"]
        ):
            raise RuntimeError("Proposal belongs to another volume or revision.")
        combined = merge_proposal(
            current,
            np.asarray(mask, dtype=np.uint8),
            proposal["label_ids"],
            None if proposal.get("all_slices") else proposal.get("slice"),
        )
        self.editor.saveStateForUndo()
        # An answer that leaves the mask as it was is not a change the person made.
        self.apply_mask(combined, edit=not np.array_equal(combined, current))
        self.proposal_id = proposal["id"]
        measured = mask
        if proposal.get("slice"):
            scope = proposal["slice"]
            measured = np.take(mask, scope["index"], axis=scope["axis"])
        selected = np.isin(measured, proposal["label_ids"])
        count = int(np.count_nonzero(selected))
        scope = "all slices" if proposal.get("all_slices") else "the requested region"
        text = (
            f"Proposal applied to {scope}: {count:,} labeled "
            f"{'voxel' if count == 1 else 'voxels'}. "
            "Inspect the colored overlay and correct it in Segment Editor before submission."
            if count
            else "The model returned no target on this image. No colored region was added; "
            "check the selected slice, window, and model."
        )
        self.append_message("Assistant", text)
        self.show_result(current, combined)

    def show_result(self, before, after):
        """Bring what a model put into the mask into the slice views when none shows it.

        When a view shows part of it, every view stays where the person has it, so that
        someone who refines the slice on screen is not taken away from it.
        """
        to_voxels = np.linalg.inv(np.asarray(self.asset["affine"]))
        views = [
            (
                to_voxels @ slicer.util.arrayFromVTKMatrix(node.GetXYToRAS()),
                *node.GetDimensions()[:2],
            )
            for node in slicer.util.getNodesByClass("vtkMRMLSliceNode")
            # A view outside the layout shows nobody anything.
            if node.IsMappedInLayout()
        ]
        place = geometry.result_place(before, after, views)
        if place is not None:
            world = self.source_matrix().MultiplyPoint([*map(float, place), 1.0])[:3]
            review_aids.jump(world)

    def submit_mask(self, path, payload, headers=None):
        proposal = volume_drafts.named(path, headers)
        if proposal and not self.proposal_stands(proposal):
            # The mask is the person's work, whatever became of the model's answer. It is
            # submitted as one that began as no proposal, and never refused over the link.
            path, headers = volume_drafts.unnamed(path, headers)
            self.proposal_id = None
        annotation = self.request(path, payload, headers=headers)
        if self.recovery:
            self.recovery.submitted(payload)
        return annotation

    def proposal_stands(self, identifier):
        """Whether a submission of the open sample may name the proposal. Runs in the worker.

        One that came back with a draft may have been decided since, or have been made
        for a revision that is gone. The server refuses a mask that names such a one.
        """
        try:
            found = self.request("/api/proposals/" + urllib.parse.quote(identifier, safe=""))
        except RuntimeError as error:
            # It is gone, or it is another person's preview of a refinement.
            if getattr(error, "status", None) not in {403, 404}:
                raise
            return False
        return volume_drafts.stands(found, self.asset)

    def latest_decision(self, asset):
        """The newest review decision for the sample's annotation, or None."""
        if not asset.get("annotation_id"):
            return None
        # The server lists a project's decisions oldest first.
        decisions = self.request(f"/api/projects/{asset['project_id']}/decisions")
        found = [d for d in decisions if d["annotation_id"] == asset["annotation_id"]]
        return found[-1] if found else None

    @staticmethod
    def describe_decision(decision):
        verdict = {"accepted": "Good", "changes_requested": "Needs changes"}.get(
            (decision or {}).get("verdict"), "Pending review"
        )
        comment = (decision or {}).get("comment")
        return f"{verdict} · {comment}" if comment else verdict

    def send_decision(self, send, asset, seen, accepted):
        """Send a review naming the decision its reviewer saw. Runs in the worker."""
        try:
            result = send()
        except RuntimeError as error:
            if getattr(error, "status", None) != 409:
                raise
            latest = self.latest_decision(asset)
            # Another conflict, such as a newer revision, keeps its own message.
            if (latest or {}).get("id") == seen:
                raise
            # Show the colleague's decision. It is never answered automatically.
            self.decision = latest
            raise RuntimeError(
                "Another reviewer's decision arrived: "
                f"{self.describe_decision(latest)}. Your review was not saved. "
                "Check it, then decide again."
            ) from error
        if not accepted:
            return result, result
        # Good is now the latest decision, on a new annotation if the mask changed.
        try:
            return result, self.latest_decision({**asset, "annotation_id": result["id"]})
        except Exception:
            return result, False

    def review_decision(self, verdict, comment=None, and_next=False):
        if not (self.review_mode and self.can_review):
            return
        if not self.asset or not self.asset.get("annotation_id"):
            return
        try:
            asset = dict(self.asset)
            if self.decision is False:
                # It was not read after the last review or an in-place update.
                self.run(lambda: self.latest_decision(asset), self.decision_read)
                return
            note = self.review_comment.text if comment is None else comment
            identifier = self.asset["id"]
            seen = self.decision["id"] if self.decision else None
            if verdict == "accepted":
                metadata = {
                    "base_revision": self.asset["revision"],
                    "covered_labels": [label["id"] for label in self.project["labels"]],
                    "comment": note,
                    "decision_id": seen,
                    **self.correction.report(),
                }
                payload = self.current_mask().tobytes()
                self.run(
                    lambda: self.send_decision(
                        lambda: self.submit_mask(
                            f"/api/assets/{identifier}/review-complete",
                            payload,
                            headers={"X-MONAILABEL-REVIEW": json.dumps(metadata)},
                        ),
                        asset,
                        seen,
                        True,
                    ),
                    lambda result: self.reviewed(result, True, and_next),
                )
            else:
                annotation_id = self.asset["annotation_id"]
                self.run(
                    lambda: self.send_decision(
                        lambda: self.request(
                            f"/api/annotations/{annotation_id}/decision",
                            {"verdict": "changes_requested", "comment": note, "decision_id": seen},
                        ),
                        asset,
                        seen,
                        False,
                    ),
                    lambda result: self.reviewed(result, False, and_next),
                )
        except Exception as error:
            self.report_error(error)

    def decision_read(self, decision):
        self.decision = decision
        self.append_message(
            "Assistant",
            f"The latest review decision was read again: {self.describe_decision(decision)}. "
            "Check it, then decide again.",
        )

    def reviewed(self, outcome, accepted, and_next=False):
        result, self.decision = outcome
        if accepted:
            self.asset["revision"] = result["revision"]
            self.asset["annotation_id"] = result["id"]
            self.proposal_id = None
            self.correction.submitted()
        text = (
            f"Review saved: {'Good' if accepted else 'Needs changes'} · "
            f"revision {result['revision']}."
        )
        if not accepted:
            text += " Segmentation edits are not included in this decision."
        self.review_comment.clear()
        self.finished("Review submitted", text, and_next)

    def save(self, and_next=False):
        if self.review_mode:
            self.report_error(
                "Choose Accept current mask or Request changes to submit your review."
            )
            return
        if not self.asset:
            return
        try:
            params = {
                "base_revision": self.asset["revision"],
                "covered_labels": [label["id"] for label in self.project["labels"]],
                **self.correction.report(),
            }
            if self.proposal_id:
                params["proposal_id"] = self.proposal_id
            payload = self.current_mask().tobytes()
            query = urllib.parse.urlencode(params, doseq=True)
            identifier = self.asset["id"]
            self.run(
                lambda: self.submit_mask(f"/api/assets/{identifier}/review-mask?{query}", payload),
                lambda annotation: self.saved(annotation, and_next),
            )
        except Exception as error:
            self.report_error(error)

    def saved(self, annotation, and_next=False):
        self.asset["revision"] = annotation["revision"]
        self.asset["annotation_id"] = annotation["id"]
        # A new revision starts without a review decision.
        self.decision = None
        self.proposal_id = None
        self.correction.submitted()
        self.finished(
            "Annotation submitted",
            f"Revision {annotation['revision']} saved. Awaiting reviewer acceptance.",
            and_next,
        )

    def finished(self, title, text, and_next):
        """After the server has persisted a submission: go on, or offer what can follow."""
        if not and_next:
            self.submission_complete(title, text)
            return
        if self.recovery:
            self.recovery.show_status()
        self.append_message("Assistant", text)
        next_sample.start(self, done=title)

    def submission_complete(self, title, text, offer_next=True):
        """Offer the next sample or to exit only after the server has persisted the submission."""
        if self.recovery:
            self.recovery.show_status()
        self.append_message("Assistant", text)
        dialog = qt.QMessageBox(slicer.util.mainWindow())
        dialog.setWindowTitle(title)
        dialog.setIcon(qt.QMessageBox.Information)
        dialog.setTextFormat(qt.Qt.PlainText)
        dialog.setText(text)
        dialog.setInformativeText(
            "Exit 3D Slicer and return to the web workspace?\n\n"
            "Other local edits, boxes and ROIs are not saved by exiting. "
            "Choose Keep working to save those in your scene first."
        )
        # Nothing is offered that the server has just said is not there, or that the
        # account's role has no queue for.
        offer_next = offer_next and next_sample.allowed(self)
        next_button = (
            dialog.addButton("Next sample", qt.QMessageBox.ActionRole) if offer_next else None
        )
        exit_button = dialog.addButton("Exit Slicer", qt.QMessageBox.AcceptRole)
        keep_button = dialog.addButton("Keep working", qt.QMessageBox.RejectRole)
        dialog.setDefaultButton(exit_button)
        dialog.setEscapeButton(keep_button)
        self.timer.stop()
        exit_requested = next_requested = False
        try:
            dialog.exec()
            exit_requested = dialog.clickedButton() == exit_button
            next_requested = offer_next and dialog.clickedButton() == next_button
        finally:
            if not exit_requested:
                self.timer.start()
            dialog.deleteLater()
        if exit_requested:
            slicer.util.exit()
        elif next_requested:
            next_sample.start(self, done=title)


def start():
    existing = getattr(slicer, "monailabelAssistant", None)
    if existing is not None:
        recovery = getattr(existing, "recovery", None)
        if (
            existing.future
            or existing.job_id
            or getattr(existing, "loading", False)
            or getattr(recovery, "saving", None)
        ):
            raise RuntimeError(
                "Wait for the current assistant operation before updating the bridge."
            )
        # A hint being placed is watched by the previous release. Placed hints stay.
        spatial_hints.cancel_placement(existing)
        existing.__class__ = AnnotationDock
        existing.add_version_control()
        existing.add_draft_controls()
        panel_shortcuts.add_controls(existing)
        stroke_hints.add_controls(existing)
        next_sample.add_controls(existing)
        review_aids.add_controls(existing)
        correction_time.watch(existing, qt, slicer)
        if recovery is not None:
            # The open sample keeps its draft state and follows this release's rules.
            volume_drafts.adopt(recovery)
            recovery.show_status()
        existing.connect_signals()
        # The release that built the panel may have left Update beside more tools than fit.
        existing.place_update()
        if hasattr(existing, "corrected_button"):
            # Older panels used two buttons for the same acceptance operation.
            existing.corrected_button.hide()
            existing.good_button.setText("Accept current mask")
            existing.bad_button.setText("Request changes")
        existing.editor.setUndoEnabled(True)
        existing.editor.setMaximumNumberOfUndoStates(5)
        existing.show_welcome()
        text = "Assistant updated in place. Your current volume, boxes, and edits are retained."
        # Move the old footer into the action row when updating an existing session.
        existing.layout.removeWidget(existing.status)
        for index in range(existing.layout.count()):
            row = existing.layout.itemAt(index).layout()
            if row and row.indexOf(existing.send_button) >= 0:
                row.addWidget(existing.status)
                break
        existing.status.setWordWrap(False)
        existing.status.clear()
        existing.status.hide()
        existing.append_message("Assistant", text)
        return
    config = Path(os.environ["MONAILABEL_VIEWER_SESSION"])
    # Retain the dock and timer for the lifetime of this Slicer process.
    slicer.monailabelAssistant = AnnotationDock(json.loads(config.read_text()))
    config.unlink(missing_ok=True)
    slicer.util.mainWindow().showMaximized()


start()
