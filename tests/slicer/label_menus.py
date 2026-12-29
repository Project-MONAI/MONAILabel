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

The panel's menus. Model lists a trained model once, with its versions in Version below it.
Target label lists each label behind its color: the project's, or the standard color that a
name of the model gets when it becomes a label. A panel that an earlier release built gets
the Version menu when the bridge is updated in place. Set MONAILABEL_TEST_SCREENSHOTS to a
directory to keep a picture of the panel and of the open label menu.
"""

import ast
import json
import os
import tempfile
from pathlib import Path

import slicer

LABELS = [
    {"id": 0, "name": "Background", "color": "#000000"},
    # The project's own color for a name the model also has a standard color for.
    {"id": 1, "name": "Liver", "color": "#1f6fd0"},
    {"id": 2, "name": "Spleen", "color": "#9d6ca2"},
]
PROJECT = {
    "id": "disposable",
    "name": "Menus",
    "labels": LABELS,
    "defaults": {},
    "annotation_model_id": "unet-2",
}
VISTA = {
    "id": "vista",
    "name": "VISTA3D",
    "catalog_group": "Radiology segmentation",
    "supported_targets": ["Left kidney", "Lesion", "Liver", "Spleen", "Vertebrae L1"],
    "target_colors": {
        "Left kidney": "#b95d39",
        "Liver": "#dd8265",
        "Spleen": "#9d6ca2",
        "Vertebrae L1": "#d4bc66",
    },
}
TRAINED = [
    {
        "id": f"unet-{day}",
        "name": "Spleen U-Net",
        "learner_id": "setup",
        "created_at": f"2026-12-0{day}T09:00:00Z",
        "supported_targets": ["Spleen"],
    }
    for day in (1, 2, 3)
]
OTHER = {"id": "other", "name": "Liver U-Net", "learner_id": "other-setup"}
MODELS = [VISTA, *TRAINED, OTHER]


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its launch call, which each load makes below.
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    code = compile(module, str(bridge), "exec")
    shots = os.environ.get("MONAILABEL_TEST_SCREENSHOTS")

    def load():
        namespace = {"__file__": str(bridge)}
        exec(code, namespace)
        # No server: the project and its models are given to the panel below.
        namespace["AnnotationDock"].refresh = lambda self: None
        namespace["start"]()
        return slicer.monailabelAssistant

    def refreshed(dock):
        dock.refreshed((PROJECT, [], MODELS, {"roles": ["annotator"]}, {"username": "alice"}))
        slicer.app.processEvents()

    def listed(box):
        return [
            (str(box.itemText(index)), box.itemData(index))
            for index in range(box.count)
            if box.itemData(index)
        ]

    def color(box, index):
        icon = box.itemIcon(index)
        if icon.isNull():
            return None
        image = icon.pixmap(12, 12).toImage()
        pixel = image.pixelColor(6, 6)
        if pixel.alpha():
            return pixel.name()
        # A name without a color has the outline of a square, which keeps the names in one column.
        assert image.pixelColor(0, 0).name() == "#9aa9b9" and image.pixelColor(0, 0).alpha() == 255
        return "none"

    def choose(dock, identifier):
        # As a reply does: the model's entry, made to stand for this version.
        dock.models.setCurrentIndex(dock.model_index(identifier))
        slicer.app.processEvents()

    def picture(widget, name):
        if shots:
            slicer.app.processEvents()
            widget.grab().save(str(Path(shots) / name))

    session = Path(tempfile.mkdtemp(prefix="monailabel-label-menus-")) / "session.json"
    session.write_text(json.dumps({"url": "http://127.0.0.1:9", "project_id": "disposable"}))
    os.environ["MONAILABEL_VIEWER_SESSION"] = str(session)
    try:
        dock = load()
        refreshed(dock)
        # A trained model is listed once. The project's default is one of its versions.
        assert listed(dock.models) == [
            ("VISTA3D", "vista"),
            ("Spleen U-Net", "unet-2"),
            ("Liver U-Net", "other"),
        ], listed(dock.models)
        assert dock.models.currentData == "unet-2" and dock.hint_model_id == "unet-2"
        assert not dock.model_versions.isHidden() and not dock.version_label.isHidden()
        assert listed(dock.model_versions) == [
            ("v3 · 3 Dec 2026", "unet-3"),
            ("v2 · 2 Dec 2026", "unet-2"),
            ("v1 · 1 Dec 2026", "unet-1"),
        ], listed(dock.model_versions)
        assert dock.model_versions.currentData == "unet-2"
        assert dock.version_label.text == "Version"
        picture(dock.dock, "model-with-versions.png")
        # Choosing a version makes it the model that annotates.
        dock.model_versions.setCurrentIndex(0)
        slicer.app.processEvents()
        assert dock.models.currentData == "unet-3" and dock.hint_model_id == "unet-3"
        assert dock.model_versions.currentData == "unet-3"
        assert listed(dock.models)[1] == ("Spleen U-Net", "unet-3")
        # A reply that names another version chooses it in the same entry.
        index = dock.models.currentIndex
        dock.replied({"data": {"model_id": "unet-1"}, "message": "Done."})
        slicer.app.processEvents()
        assert dock.models.currentIndex == index and dock.models.currentData == "unet-1"
        assert dock.model_versions.currentData == "unet-1" and dock.hint_model_id == "unet-1"
        # A model with one version has no Version menu.
        for identifier in ("other", "vista"):
            choose(dock, identifier)
            assert dock.models.currentData == identifier and dock.hint_model_id == identifier
            assert dock.model_versions.isHidden() and dock.version_label.isHidden()
            assert dock.model_versions.count == 0
        # Refreshing keeps the chosen version of a model.
        choose(dock, "unet-1")
        refreshed(dock)
        assert dock.models.currentData == "unet-1" and dock.model_versions.currentData == "unet-1"
        # A project without a default: the panel shows its first model, and that model is
        # the one a request names before the person touches Model.
        dock.models.clear()
        dock.refreshed(
            (
                dict(PROJECT, annotation_model_id=None),
                [],
                MODELS,
                {"roles": ["annotator"]},
                {"username": "alice"},
            )
        )
        slicer.app.processEvents()
        assert dock.models.currentText == "VISTA3D" and dock.models.currentData == "vista"
        assert dock.hint_model_id == "vista"
        refreshed(dock)
        choose(dock, "unet-1")
        print("SLICER_LISTS_A_TRAINED_MODEL_ONCE_WITH_ITS_VERSIONS_OK", flush=True)

        # Each label of the model's list is behind its color.
        choose(dock, "vista")
        box = dock.hint_target
        names = [str(box.itemText(index)) for index in range(box.count)]
        assert names == ["", *VISTA["supported_targets"]], names
        assert [color(box, index) for index in range(box.count)] == [
            None,
            "#b95d39",
            # A name with no standard color and no label of the project has none.
            "none",
            # The project's own color comes before the standard one.
            "#1f6fd0",
            "#9d6ca2",
            "#d4bc66",
        ], [color(box, index) for index in range(box.count)]
        # A model without a list of its own offers the project's labels, in their colors.
        choose(dock, "other")
        assert [str(box.itemText(index)) for index in range(box.count)] == ["", "Liver", "Spleen"]
        assert [color(box, index) for index in (1, 2)] == ["#1f6fd0", "#9d6ca2"]
        # The color beside the field follows the name typed there, in the typed spelling.
        choose(dock, "vista")
        box.setEditText("left kidney")
        slicer.app.processEvents()
        assert box.currentIndex == 1 and box.currentText == "left kidney"
        assert dock.interaction_target == "left kidney"
        box.setEditText("Left kidney stone")
        slicer.app.processEvents()
        assert box.currentIndex == 0 and box.currentText == "Left kidney stone"
        assert dock.interaction_target == "Left kidney stone"
        # Choosing from the list names the label as the list spells it.
        box.setCurrentIndex(3)
        slicer.app.processEvents()
        assert box.currentText == "Liver" and dock.interaction_target == "Liver"
        picture(dock.dock, "target-label.png")
        if shots:
            box.showPopup()
            picture(box.view().window(), "target-label-menu.png")
            box.hidePopup()
        print("SLICER_LISTS_EACH_LABEL_BEHIND_ITS_COLOR_OK", flush=True)

        # A panel from before the Version menu gets it with an update in place.
        choose(dock, "unet-1")
        form = dock.models.parentWidget()
        for name in ("model_versions", "version_label"):
            getattr(dock, name).setParent(None)
            delattr(dock, name)
        dock.show_versions()
        assert load() is dock
        assert dock.model_versions.parentWidget() is not None
        assert dock.model_versions.parentWidget() == form
        refreshed(dock)
        assert dock.models.currentData == "unet-1" and not dock.model_versions.isHidden()
        dock.model_versions.setCurrentIndex(1)
        slicer.app.processEvents()
        assert dock.models.currentData == "unet-2" and dock.hint_model_id == "unet-2"
        print("SLICER_UPDATE_IN_PLACE_ADDS_THE_VERSION_MENU_OK", flush=True)
        slicer.util.exit(0)
    except Exception:
        import traceback

        traceback.print_exc()
        slicer.util.exit(1)


run()
