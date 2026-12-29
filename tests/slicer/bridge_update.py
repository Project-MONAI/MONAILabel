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

Loads the bridge, then loads it again as an in-place update does, and checks with Slicer's
own signals that every control calls the handler of the latest load, once.
"""

import ast
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import slicer

HANDLERS = [
    "tick",
    "toggle_floating",
    "open_selected",
    "refresh",
    "set_interaction_target",
    "update_interaction",
    "select_interaction_model",
    "send",
    "cancel",
    "replace_draft",
    "save",
    "review_decision",
    "select_slice_view",
    "place_hint",
    "set_hint_scope",
]


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its launch call, which each load makes below.
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    code = compile(module, str(bridge), "exec")
    log = []

    def load(generation, real=()):
        namespace = {"__file__": str(bridge)}
        exec(code, namespace)
        dock_type = namespace["AnnotationDock"]
        for name in HANDLERS:
            if name in real:
                continue

            def record(self, *args, name=name, **options):
                log.append((generation, name, *args, *sorted(options.items())))

            setattr(dock_type, name, record)
        # Moving on asks the server. Here it is only heard.
        namespace["next_sample"].start = lambda dock, done=None: log.append((generation, "next"))
        namespace["start"]()
        return namespace

    def called(action):
        log.clear()
        action()
        slicer.app.processEvents()
        return list(log)

    def check(dock, generation):
        # The timer runs. It is stopped here so that only the control under test is heard.
        assert dock.timer.active and dock.timer.interval == 200
        dock.timer.stop()
        for button in (
            dock.pop_button,
            dock.load_button,
            dock.refresh_button,
            dock.reload_button,
            dock.update_hints,
            dock.send_button,
            dock.cancel_button,
            dock.replace_button,
            dock.save_button,
            dock.good_button,
            dock.bad_button,
            dock.save_next_button,
            dock.good_next_button,
            dock.bad_next_button,
            dock.next_button,
            *dock.hint_buttons.values(),
        ):
            # A disabled button ignores a click. What it is connected to is checked here.
            button.setEnabled(True)
        # A recorder takes every argument of the signal, so a click also reports "not checked".
        expected = {
            "pop_button": ("toggle_floating", False),
            "load_button": ("open_selected", False),
            "refresh_button": ("refresh", False),
            "reload_button": ("open_selected", False),
            "update_hints": ("update_interaction", False),
            "send_button": ("send", False),
            "cancel_button": ("cancel", False),
            "replace_button": ("replace_draft", False),
            "save_button": ("save",),
            "good_button": ("review_decision", "accepted"),
            "bad_button": ("review_decision", "changes_requested"),
            "save_next_button": ("save", ("and_next", True)),
            "good_next_button": ("review_decision", "accepted", ("and_next", True)),
            "bad_next_button": ("review_decision", "changes_requested", ("and_next", True)),
            "next_button": ("next",),
        }
        for name, call in expected.items():
            assert called(getattr(dock, name).click) == [(generation, *call)], name
        # A keyboard shortcut presses its control, so it reaches the same handler once.
        for name, control in (
            ("submit", "save_button"),
            ("accept", "good_button"),
            ("next", "next_button"),
            ("main_next", "save_next_button"),
        ):
            getattr(dock, control).setVisible(True)
            call = called(dock.key_shortcuts[name].activated.emit)
            assert call == [(generation, *expected[control])], name
        assert list(dock.hint_buttons) == [
            "positive_point",
            "negative_point",
            "box",
            "positive_scribble",
            "negative_scribble",
            "lasso",
        ]
        for key, call in (
            ("positive_point", ("point", True)),
            ("negative_point", ("point", False)),
            ("box", ("box", True)),
            ("positive_scribble", ("scribble", True)),
            ("negative_scribble", ("scribble", False)),
            ("lasso", ("lasso", True)),
        ):
            assert called(dock.hint_buttons[key].click) == [(generation, "place_hint", *call)]
        for action in dock.view_menu.actions():
            assert called(action.trigger) == [(generation, "select_slice_view", action.data())]
        scopes = dock.hint_scope_menu.actions()
        assert [action.data() for action in scopes] == ["current_slice", "full"]
        for action in scopes:
            assert called(action.trigger) == [
                (generation, "set_hint_scope", action.data(), ("run", True))
            ]
        assert called(lambda: dock.hint_target.setEditText(f"target {generation}")) == [
            (generation, "set_interaction_target", f"target {generation}")
        ]
        index = 1 - dock.models.currentIndex
        assert called(lambda: dock.models.setCurrentIndex(index)) == [
            (generation, "select_interaction_model", index)
        ]
        assert called(dock.shortcut.activated.emit) == [(generation, "send")]
        dock.recovery = SimpleNamespace(restore=lambda: log.append("restore"))
        assert called(dock.restore_button.click) == ["restore"]
        dock.recovery = None
        dock.interaction_mode = "box"
        dock.hint_escape.activated.emit()
        assert dock.interaction_mode == "navigate"
        # The parts of the panel that only show or hide each other.
        for button, shown in (
            (dock.guide_button, dock.guide),
            (dock.sample_options, dock.sample_panel),
            (dock.edit_button, dock.editor_dock),
        ):
            for checked in (True, False):
                button.setChecked(checked)
                assert shown.isHidden() != checked
        dock.dock.setFloating(True)
        assert dock.pop_button.text == "Dock panel"
        dock.dock.setFloating(False)
        assert dock.pop_button.text == "Pop out"
        # One timeout is one tick of the latest load.
        assert called(dock.timer.timeout.emit) == [(generation, "tick")]

    session = Path(tempfile.mkdtemp(prefix="monailabel-bridge-update-")) / "session.json"
    session.write_text(json.dumps({"url": "http://127.0.0.1:9", "project_id": "disposable"}))
    os.environ["MONAILABEL_VIEWER_SESSION"] = str(session)
    try:
        load(1)
        dock = slicer.monailabelAssistant
        dock.available_models = [
            {"id": name, "name": name, "annotation_scopes": ["current_slice", "full"]}
            for name in ("first", "second")
        ]
        for model in dock.available_models:
            dock.models.addItem(model["name"], model["id"])
        dock.configure_interaction()
        check(dock, 1)
        # The release that built a panel may also have connected a signal more than once.
        dock.load_button.clicked.connect(dock.open_selected)
        dock.save_button.clicked.connect(lambda: dock.save())
        for generation in (2, 3):
            # The timer is stopped by the check above. The update starts it again.
            updated = load(generation)
            assert slicer.monailabelAssistant is dock
            assert type(dock) is updated["AnnotationDock"]
            check(dock, generation)
        print("SLICER_UPDATE_IN_PLACE_REBINDS_EVERY_CONTROL_ONCE_OK", flush=True)

        # With the handlers of the last load, leaving unsaved edits asks first.
        load(4, real=("open_selected", "replace_draft"))
        asked, replaced = [], []

        def confirm(text, windowTitle=None):
            assert not dock.timer.active
            asked.append(windowTitle)
            return False

        slicer.util.confirmOkCancelDisplay = confirm
        dock.recovery = SimpleNamespace(unsaved=lambda: True, replace=lambda: replaced.append(1))
        dock.assets.addItem("Next sample", "next")
        for button in (dock.load_button, dock.reload_button, dock.replace_button):
            button.setEnabled(True)
            button.click()
        assert asked == ["Unsaved edits", "Unsaved edits", "Replace draft"]
        assert not dock.loading and not dock.future and replaced == [] and dock.timer.active
        print("SLICER_UPDATE_IN_PLACE_KEEPS_THE_UNSAVED_EDITS_PROMPT_OK", flush=True)
        slicer.util.exit(0)
    except Exception:
        import traceback

        traceback.print_exc()
        slicer.util.exit(1)


run()
