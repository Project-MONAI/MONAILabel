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

"""Run inside a disposable Slicer process with --python-script, without a server."""

import ast
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import slicer


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its application-launch entry point.
    assert isinstance(module.body[-1], ast.Expr)
    assert isinstance(module.body[-1].value, ast.Call)
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    namespace = {"__file__": str(bridge)}
    exec(compile(module, str(bridge), "exec"), namespace)

    try:
        dock = namespace["AnnotationDock"].__new__(namespace["AnnotationDock"])
        dock.project_id = "disposable"
        dock.asset = {
            "id": "sample",
            "revision": 0,
            "spatial_shape": [16, 18, 12],
            "affine": np.eye(4).tolist(),
        }
        dock.project = {
            "labels": [
                {"id": 0, "name": "Background", "color": "#000000"},
                {"id": 1, "name": "Spleen", "color": "#9d6ca2"},
                {"id": 2, "name": "Liver", "color": "#dd8265"},
            ]
        }
        dock.can_annotate, dock.can_review = True, False
        dock.volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
        slicer.util.updateVolumeFromArray(dock.volume, np.zeros((12, 18, 16), np.float32))
        dock.segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        dock.segmentation.CreateDefaultDisplayNodes()
        dock.segmentation.SetReferenceImageGeometryParameterFromVolumeNode(dock.volume)
        dock.sync_labels(dock.segmentation)
        # The window owns the editor, as the panel's scroll area does. An editor that only
        # Python owns is destroyed while the interpreter shuts down, and its destructor then
        # calls the scripted effects, which makes Slicer crash on exit.
        dock.editor = slicer.qMRMLSegmentEditorWidget(slicer.util.mainWindow())
        dock.editor.setMRMLScene(slicer.mrmlScene)
        editor_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
        dock.editor.setMRMLSegmentEditorNode(editor_node)
        dock.editor.setSegmentationNode(dock.segmentation)
        dock.editor.setSourceVolumeNode(dock.volume)
        dock.editor.setUndoEnabled(True)
        original = np.zeros((16, 18, 12), np.uint8)
        original[2:6, 3:10, 3:9] = 1
        original[9:14, 4:14, 2:10] = 2
        dock.apply_mask(original)
        for axis in (0, 1, 2):
            selected = {"axis": axis, "index": 4}
            dock.before_prediction = hashlib.sha256(original.tobytes()).hexdigest()
            dock.clear_segments(
                {
                    "project_id": dock.project_id,
                    "asset_id": dock.asset["id"],
                    "base_revision": 0,
                    "label_ids": [1],
                    "slice": selected,
                }
            )
            expected = original.copy()
            plane = [slice(None)] * 3
            plane[axis] = selected["index"]
            view = expected[tuple(plane)]
            view[view == 1] = 0
            np.testing.assert_array_equal(dock.current_mask(), expected)
            dock.editor.undo()
            np.testing.assert_array_equal(dock.current_mask(), original)
            dock.editor.redo()
            np.testing.assert_array_equal(dock.current_mask(), expected)
            dock.editor.undo()
        print("SLICER_SCOPED_CLEAR_AND_NATIVE_UNDO_OK", flush=True)
        dock.restore_button = SimpleNamespace(setVisible=lambda value: None)
        dock.replace_button = SimpleNamespace(setVisible=lambda value: None)
        dock.draft_status = SimpleNamespace(setText=lambda value: None)
        dock.executor = ThreadPoolExecutor(max_workers=1)
        dock.run = lambda work, done: done(work())
        # A draft states what was measured on the sample and the proposal the mask began as.
        dock.correction = namespace["correction_time"].Clock()
        dock.proposal_id = None
        saved = {}

        def request(path, body=None, headers=None, raw=False):
            if raw:
                return saved["content"]
            if "discard-draft" in path:
                saved.clear()
            elif body is None:
                return {"user_id": "editor", "draft": saved.get("draft")}
            else:
                assert headers["X-Draft-Version"] == "new"
                saved["content"] = body
                saved["draft"] = {"id": "v1", "base_revision": 0}
                return saved["draft"]

        def settle(recovery):
            # One tick starts a request on the worker. A later one applies its result.
            recovery.tick()
            while recovery.saving is not None:
                recovery.saving.result(timeout=5)
                recovery.tick()

        dock.request = request
        recovery = namespace["volume_drafts"].VolumeDraft(dock, original)
        settle(recovery)
        dock.apply_mask(expected)
        recovery.tick()
        assert recovery.due
        recovery.due = 0
        settle(recovery)
        assert saved["content"] == expected.tobytes()
        dock.apply_mask(original)
        recovery = namespace["volume_drafts"].VolumeDraft(dock, original)
        settle(recovery)
        assert recovery.pending
        recovery.restore()
        np.testing.assert_array_equal(dock.current_mask(), expected)
        dock.editor.undo()
        np.testing.assert_array_equal(dock.current_mask(), original)
        recovery.tick()
        recovery.due = 0
        settle(recovery)
        dock.executor.shutdown()
        assert not saved
        print("SLICER_RECOVER_PRIVATE_DRAFT_AND_UNDO_OK", flush=True)
        hints = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode")
        for point in [(1, 2, 3), (4, 5, 6), (7, 8, 9)]:
            hints.AddControlPoint(*point)
        hints.SetNthControlPointLabel(0, "positive")
        hints.UnsetNthControlPointPosition(0)
        hints.SetNthControlPointLabel(1, "negative spleen")
        hints.SetNthControlPointLabel(2, "positive spleen")
        dock.spatial_hint = SimpleNamespace(currentNode=lambda: hints)
        assert dock.capture_spatial_hint() == {
            "points": [
                {"coordinates": [4.0, 5.0, 6.0], "positive": False},
                {"coordinates": [7.0, 8.0, 9.0], "positive": True},
            ]
        }
        print("SLICER_UNDEFINED_HINT_PRESERVES_POINT_LABELS_OK", flush=True)
        slicer.util.exit(0)
    except Exception:
        import traceback

        traceback.print_exc()
        slicer.util.exit(1)


run()
