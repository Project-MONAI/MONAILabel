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

# /// script
# requires-python = ">=3.12"
# dependencies = ["nninteractive==2.6.0", "nnunetv2==2.8.1", "torch==2.13.0"]
# ///

"""Isolated inference entry point. Inputs and outputs stay on the source IJK grid."""

import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
from scipy import ndimage  # type: ignore[import-untyped]


def refine(root: Path, session: nnInteractiveInferenceSession, result: np.ndarray) -> None:
    # Keep preprocessing warm. Replay only this request so changing or undoing a
    # hint cannot carry interactions from a previous preview into the new one.
    pending = root / "pending.json"
    while True:
        if not pending.exists():
            time.sleep(0.05)
            continue
        request = json.loads(pending.read_text())
        pending.unlink()
        seed, hints = np.load(root / "input.npy", allow_pickle=False)
        session.add_initial_seg_interaction(seed, run_prediction=False)
        actions: list[tuple[Any, Any, bool]] = []
        if request["box"]:
            bounds = [[a, b + 1] for a, b in zip(*request["box"], strict=True)]
            actions.append((session.add_bbox_interaction, bounds, True))
        for positive in (True, False):
            for point in request["points" if positive else "negatives"]:
                actions.append((session.add_point_interaction, tuple(point), positive))
            for code, method in [
                (1, session.add_scribble_interaction),
                (3, session.add_lasso_interaction),
            ]:
                # The hints do not say where one mark ends, so marks that do not touch are
                # taken apart: marks on separate objects sent as one came out partial.
                marks, count = ndimage.label(
                    hints == (code if positive else code + 1), structure=np.ones((3, 3, 3))
                )
                for number in range(1, count + 1):
                    actions.append((method, partial(np.equal, marks, number), positive))
        # The model predicts around its latest interaction only, so each one gets its own
        # prediction: an object marked by an earlier one was otherwise left out.
        for method, value, positive in actions:
            # A mark becomes a volume of its own only while it is replayed.
            method(value() if callable(value) else value, include_interaction=positive)
        np.save(root / "partial.npy", result, allow_pickle=False)
        (root / "partial.npy").replace(root / "mask.npy")


def run(root: Path) -> None:
    request = json.loads((root / "request.json").read_text())
    image = np.load(root / "image.npy", allow_pickle=False)
    session = nnInteractiveInferenceSession(
        device=torch.device("cuda:0"),
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=4,
        do_autozoom=True,
        enable_undo=False,
    )
    session.initialize_from_trained_model_folder(request["weights"], use_fold=0)
    # Our source grid is IJK, unlike Slicer's KJI arrays. Do not reverse prompt axes.
    session.set_image(np.ascontiguousarray(np.moveaxis(image, -1, 0)))
    result = np.zeros(image.shape[:-1], dtype=np.uint8)
    session.set_target_buffer(result)
    if "--persistent" in sys.argv:
        refine(root, session, result)
        return
    spatial = request["spatial"]
    strokes = request.get("strokes", [])
    drawn = np.load(root / "strokes.npz", allow_pickle=False) if strokes else {}

    def stroke_pixels(number: int) -> np.ndarray:
        pixels = np.zeros(result.shape, dtype=bool)
        slices = np.moveaxis(pixels, strokes[number]["axis"], 0)
        slices[strokes[number]["index"]] = drawn[f"arr_{number}"]
        return pixels

    interactions: list[tuple[Any, Any, bool]] = []
    if spatial["box"]:
        bounds = [[round(a), round(b) + 1] for a, b in zip(*spatial["box"], strict=True)]
        interactions.append((session.add_bbox_interaction, bounds, True))
    # Everything to include before any exclusion. Each stroke is its own interaction, as in
    # the model's reference clients: strokes on separate objects sent as one came out partial.
    # Points come before strokes: an object marked by a point that was replayed after a
    # stroke on another object came out partial or missing.
    for positive in (True, False):
        for point in spatial["points"]:
            if point["positive"] == positive:
                location = tuple(round(v) for v in point["coordinates"])
                interactions.append((session.add_point_interaction, location, positive))
        for number, stroke in enumerate(strokes):
            if stroke["positive"] == positive:
                method = (
                    session.add_lasso_interaction
                    if stroke["lasso"]
                    else session.add_scribble_interaction
                )
                interactions.append((method, number, positive))
    for index, (method, value, positive) in enumerate(interactions):
        # A stroke becomes a volume only while it is replayed.
        method(
            stroke_pixels(value) if isinstance(value, int) else value,
            include_interaction=positive,
        )
        temporary = root / "progress.part"
        temporary.write_text(str((index + 1) / len(interactions)))
        temporary.replace(root / "progress")
    np.save(root / "mask.npy", result, allow_pickle=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
