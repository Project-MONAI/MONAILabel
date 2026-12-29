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

Opens a volume through the panel and applies a model's answer for the whole volume. The
slice views are where the volume opened, on slices without the target, so none of them
shows the answer: the panel brings it into them. An answer that a view already shows part
of, and one that puts nothing into the mask, leave the views where the person has them.
Set MONAILABEL_TEST_SCREENSHOTS to a directory to keep a picture before and after.
"""

import ast
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import slicer

SHAPE = [96, 80, 24]
# Voxels that are not cubes, and a grid that does not start at the origin of the scene.
AFFINE = np.array([[0.8, 0, 0, -30], [0, 0.8, 0, -20], [0, 0, 2.5, 10], [0, 0, 0, 1]])
VIEWS = (("Yellow", 0), ("Green", 1), ("Red", 2))


def settle(seconds=0.25):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        slicer.app.processEvents()
        time.sleep(0.01)


def run():
    root = Path(__file__).resolve().parents[2]
    bridge = root / "packages/viewers/src/monailabel/viewers/resources/slicer_bridge.py"
    module = ast.parse(bridge.read_text(), filename=str(bridge))
    # Load the installed adapter without its launch call, which is made below.
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    namespace = {"__file__": str(bridge)}
    exec(compile(module, str(bridge), "exec"), namespace)
    folder = Path(tempfile.mkdtemp(prefix="monailabel-result-"))
    session = folder / "session.json"
    session.write_text(json.dumps({"url": "http://127.0.0.1:9", "project_id": "disposable"}))
    os.environ["MONAILABEL_VIEWER_SESSION"] = str(session)
    namespace["start"]()
    dock = slicer.monailabelAssistant
    main = slicer.util.mainWindow()
    main.show()
    layout = slicer.app.layoutManager()
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    settle(1.0)
    shots = os.environ.get("MONAILABEL_TEST_SCREENSHOTS")

    def shot(name):
        if shots:
            settle(0.6)
            main.grab().save(str(Path(shots) / f"slicer-{name}.png"))

    # A sample as the server would hand it over: a volume file and no annotation yet.
    image = np.zeros(SHAPE, np.float32)
    image[8:88, 8:72, 2:22] = 60
    image[56:84, 46:74, 16:22] = 200
    source = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
    slicer.util.updateVolumeFromArray(source, image.transpose(2, 1, 0))
    source.SetIJKToRASMatrix(slicer.util.vtkMatrixFromArray(AFFINE))
    assert slicer.util.saveNode(source, str(folder / "sample.nii"))
    slicer.mrmlScene.RemoveNode(source)
    dock.project = {
        "labels": [
            {"id": 0, "name": "Background", "color": "#000000"},
            {"id": 1, "name": "Spleen", "color": "#9d6ca2"},
            {"id": 2, "name": "Liver", "color": "#dd8265"},
        ],
        "defaults": {},
    }
    asset = {
        "id": "sample",
        "project_id": "disposable",
        "name": "sample.nii.gz",
        "revision": 0,
        "annotation_id": None,
        "spatial_shape": SHAPE,
        "affine": AFFINE.tolist(),
    }
    dock.opened((asset, str(folder / "sample.nii"), np.zeros(SHAPE, np.uint8), None))
    dock.can_annotate = True
    dock.set_busy(False)
    settle(1.5)
    nodes = {name: layout.sliceWidget(name).mrmlSliceNode() for name, _axis in VIEWS}
    red = nodes["Red"]

    def planes():
        """The slice of the source grid that each view shows: I of Yellow, J of Green, K of Red."""
        found = []
        for name, axis in VIEWS:
            corner = slicer.util.arrayFromVTKMatrix(nodes[name].GetXYToRAS()) @ [0, 0, 0, 1]
            found.append(round(float((np.linalg.inv(AFFINE) @ corner)[axis]), 3))
        return found

    def held():
        """How far each view is zoomed and where it was moved to sideways."""
        return [
            (tuple(node.GetFieldOfView()), tuple(node.GetXYZOrigin())) for node in nodes.values()
        ]

    def pixel(node, voxel):
        to_view = np.linalg.inv(slicer.util.arrayFromVTKMatrix(node.GetXYToRAS()))
        return (to_view @ AFFINE @ [*voxel, 1.0])[:2]

    def answer(mask, **scope):
        """A model's answer arrives for the mask as it is, as it does after Update or a prompt."""
        proposal = {
            "id": "p1",
            "asset_id": "sample",
            "base_revision": 0,
            "label_ids": [2],
            "all_slices": True,
        }
        dock.before_prediction = hashlib.sha256(dock.current_mask().tobytes()).hexdigest()
        dock.proposed((proposal | scope, mask))
        settle(0.5)

    # The liver the model finds, largest on slice 19. The volume opened in its middle, and
    # none of the three views cuts the liver there.
    liver = np.zeros(SHAPE, np.uint8)
    liver[60:80, 50:70, 16:22] = 2
    liver[56:84, 46:74, 19] = 2
    opened, zoom = planes(), held()
    assert all(node.IsMappedInLayout() for node in nodes.values())
    assert not 55.5 <= opened[0] <= 83.5 and not 45.5 <= opened[1] <= 73.5, opened
    assert not 15.5 <= opened[2] <= 21.5, opened
    shot("result-before")
    answer(liver)
    assert np.count_nonzero(dock.current_mask() == 2) == np.count_nonzero(liver)
    assert "Proposal applied to all slices" in dock.history.toPlainText()
    # Every view is on the middle of the liver's largest slice. Red is offset to slice 19.
    assert planes() == [69, 59, 19], planes()
    assert abs(red.GetSliceOffset() - (AFFINE @ [69, 59, 19, 1])[2]) < 1e-6, red.GetSliceOffset()
    # Each view showed that place already once it was on the slice: none was moved sideways
    # or zoomed.
    assert held() == zoom
    shot("result-shown")
    print("SLICER_RESULT_THAT_NO_VIEW_SHOWS_IS_BROUGHT_INTO_THE_VIEWS_OK", flush=True)

    # The person refines the slice on screen. The answer adds far more on another slice
    # than here, and nobody is taken away from the one they work on.
    more = liver.copy()
    more[40:56, 46:74, 19] = 2
    more[10:90, 10:70, 3] = 2
    answer(more)
    assert np.count_nonzero(dock.current_mask() == 2) == np.count_nonzero(more)
    assert planes() == [69, 59, 19] and held() == zoom
    # The same answer again puts nothing into the mask. Nor does one that takes the label out.
    red.SetSliceOffset((AFFINE @ [0, 0, 8, 1])[2])
    for mask in (more, np.zeros(SHAPE, np.uint8)):
        answer(mask)
        assert planes() == [69, 59, 8] and held() == zoom
    assert not np.any(dock.current_mask() == 2)
    print("SLICER_RESULT_ON_SCREEN_OR_EMPTY_MOVES_NO_VIEW_OK", flush=True)

    # Red alone is in the layout, on the liver's slice and moved far to the side of it.
    # The two views that nobody sees cut the liver, which shows it to nobody.
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    settle(1.0)
    assert red.IsMappedInLayout()
    assert not nodes["Yellow"].IsMappedInLayout() and not nodes["Green"].IsMappedInLayout()
    red.SetSliceOffset((AFFINE @ [0, 0, 19, 1])[2])
    field = red.GetFieldOfView()
    red.SetXYZOrigin(field[0] * 3, 0, 0)
    settle()
    width, height = red.GetDimensions()[:2]
    x, y = pixel(red, [69, 59, 19])
    assert not (0 <= x < width and 0 <= y < height), (x, y)
    answer(liver)
    # The view is moved to the place and keeps its zoom.
    x, y = pixel(red, [69, 59, 19])
    assert abs(x - width / 2) <= 1 and abs(y - height / 2) <= 1, (x, y, width, height)
    assert planes()[2] == 19 and tuple(red.GetFieldOfView()) == tuple(field)
    shot("result-centred")
    print("SLICER_RESULT_BEHIND_A_MOVED_VIEW_IS_CENTRED_IN_IT_OK", flush=True)


try:
    run()
    slicer.util.exit(0)
except Exception:
    import traceback

    traceback.print_exc()
    slicer.util.exit(1)
