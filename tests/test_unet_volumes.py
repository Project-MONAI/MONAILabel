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

"""How the U-Net recipe scales CT volumes, paces a run and puts a prediction back."""

import json
import math

import numpy as np
import pytest

from monailabel.core.models import ModelRecord, TrainingMode
from monailabel.core.ports import TrainingProgress, TrainingVolume, Volume
from monailabel.server.storage import Artifacts

pytest.importorskip("monailabel.monai")
pytestmark = pytest.mark.filterwarnings(
    "ignore:The cuda.cudart module is deprecated.*:FutureWarning"
)

# One millimetre a voxel, first axis left to right, and 0.8 mm a voxel.
UNIT = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1]]
FINE = [[0.8, 0, 0, 0], [0, 0.8, 0, 0], [0, 0, 0.8, 0], [0, 0, 0, 1]]
SMALL = {"patch_size": 16, "channels": [4, 8, 16, 32], "epochs": 1, "steps_per_epoch": 2}
# What a version's state did not hold before a window, an overlap and a way back were kept.
NEWER = ("window", "overlap", "restore")


def quiet(_):
    return None


def ct(side=24, inside=60.0, seed=0):
    """A CT-like volume: air around a body of fat, and one label of soft tissue in it."""
    rng = np.random.default_rng(seed)
    image = np.full((side,) * 3, -1000, dtype=np.float32)
    image[2:-2, 2:-2, 2:-2] = rng.normal(-90, 10, (side - 4,) * 3)
    mask = np.zeros((side,) * 3, dtype=np.uint8)
    mask[side // 4 : -side // 4, side // 4 : -side // 4, side // 4 : -side // 4] = 1
    image[mask == 1] = rng.normal(inside, 10, int(mask.sum()))
    return image[..., None], mask


def ball(side, centre, radius):
    grid = np.indices((side,) * 3)
    return sum((axis - c) ** 2 for axis, c in zip(grid, centre, strict=True)) <= radius**2


def dice(a, b):
    return 2 * np.logical_and(a, b).sum() / (a.sum() + b.sum())


def before(state):
    """The state of a version trained before these were kept."""
    return {k: v for k, v in state.items() if k not in NEWER} | {
        "normalization": "per-image-zscore-clip-5"
    }


def scaled(image, window=None):
    """An image as a network reads it: cut to a window, if any, then by its mean and spread."""
    if window:
        image = np.clip((image - window[0]) / (window[1] - window[0]), 0, 1)
    mean, spread = float(image.mean(dtype=np.float64)), float(image.std(dtype=np.float64))
    return np.clip((image - mean) / spread, -5, 5)


@pytest.fixture
def given(monkeypatch):
    """Every batch of crops that a network is trained on, and every volume it predicts."""
    from monailabel.monai import runtime

    seen: dict[str, list[np.ndarray]] = {"crops": [], "volumes": []}
    build, real = runtime.network, runtime.sliding_window_inference

    def network(config, classes):
        net = build(config, classes)
        net.register_forward_pre_hook(
            lambda module, args: (
                seen["crops"].append(args[0].cpu().numpy()) if module.training else None
            )
        )
        return net

    def inference(inputs, *args, **kwargs):
        seen["volumes"].append(inputs[0, 0].numpy().copy())
        return real(inputs, *args, **kwargs)

    monkeypatch.setattr(runtime, "network", network)
    monkeypatch.setattr(runtime, "sliding_window_inference", inference)
    return seen


def test_the_window_of_ct_volumes_is_the_range_that_their_labels_have():
    from monailabel.core.ports import IGNORE_LABEL
    from monailabel.monai.volumes import OUTSIDE, READ, label_window, windowed

    image, mask = ct()
    inside = image[..., 0][mask == 1]
    expected = tuple(np.percentile(inside, [OUTSIDE, 100 - OUTSIDE]))
    window = label_window([(image, mask)], [1], 42)
    assert window == pytest.approx(expected)
    assert 25 < window[0] < 45 and 75 < window[1] < 95
    # Unreviewed voxels and the background say nothing about it.
    partly = mask.astype(np.int16)
    partly[:3] = IGNORE_LABEL
    assert label_window([(image, partly)], [1], 42) == pytest.approx(expected)
    # Every label of the model counts, in every volume.
    two = mask.copy()
    two[3:5, 3:5, 3:5] = 2
    low, high = label_window([(image, two)], [1, 2], 42)
    assert low < -60 and high == pytest.approx(expected[1], abs=2)
    denser, _ = ct(inside=200.0, seed=1)
    low, high = label_window([(image, mask), (denser, mask)], [1], 42)
    assert low == pytest.approx(expected[0], abs=5) and high > 200
    # A volume with no value as low as air is no CT, and one such volume is enough.
    assert label_window([(image + 1100, mask)], [1], 42) is None
    assert label_window([(image, mask), (image + 1100, mask)], [1], 42) is None
    # Nothing labelled, or a label of one value only, gives no range.
    assert label_window([(image, np.zeros_like(mask))], [1], 42) is None
    flat = image.copy()
    flat[mask == 1] = 60
    assert label_window([(flat, mask)], [1], 42) is None
    assert label_window([], [1], 42) is None
    # A large label is read in part, the same part for the same seed.
    large, most = ct(side=56)
    assert int(most.sum()) > READ
    full = np.percentile(large[..., 0][most == 1], [OUTSIDE, 100 - OUTSIDE])
    assert label_window([(large, most)], [1], 7) == label_window([(large, most)], [1], 7)
    assert label_window([(large, most)], [1], 7) == pytest.approx(tuple(full), abs=2)

    values = np.asarray([-1000, 20, 60, 100, 3000], dtype=np.float32)
    kept = values.copy()
    np.testing.assert_allclose(windowed(values, (20, 100)), [0, 0, 0.5, 1, 1])
    np.testing.assert_array_equal(values, kept)


@pytest.mark.parametrize("spacing", [None, 2])
def test_unet_trains_and_predicts_ct_volumes_in_the_window_of_their_labels(
    tmp_path, given, spacing
):
    from monailabel.monai.runtime import UNetSegmenter, UNetTrainer
    from monailabel.monai.volumes import prepare_volume

    artifacts = Artifacts(tmp_path)
    image, mask = ct(side=32)
    volume = Volume(image, UNIT)
    messages: list[str] = []
    state = UNetTrainer(SMALL | {"spacing": spacing}, artifacts).train_volumes(
        [TrainingVolume(volume, mask)],
        [0, 1],
        TrainingMode.SCRATCH,
        None,
        TrainingProgress(quiet, messages.append),
    )
    low, high = state["window"]
    assert state["normalization"] == "label-window-per-image-zscore-clip-5"
    assert -200 < low < 50 and 70 < high < 100
    assert [m for m in messages if "CT" in m] == [
        f"These are CT volumes. Training keeps the intensities from {low:.0f} to {high:.0f}, "
        "the range that the labels have in them."
    ]
    # What the network reads of the volume is cut to the window first, and only then
    # scaled by the mean and spread of what is left: air and fat are one value.
    grid = image[..., 0]
    if spacing:
        grid = np.asarray(prepare_volume(volume, spacing, None)[0]["image"][0], dtype=np.float32)
    expected = scaled(grid, (low, high))
    assert not np.array_equal(expected, scaled(grid))
    assert len(given["crops"]) == 2
    assert all(np.isin(crops, expected).all() for crops in given["crops"])
    # The window stays with the version, and all that the version reads is cut to it.
    stored = json.loads(json.dumps(state))
    assert stored["window"] == state["window"]
    model = ModelRecord(name="CT U-Net", provider="monai-unet", label_ids=[0, 1])
    segmenter = UNetSegmenter(stored, artifacts)
    assert segmenter.predict_volume(volume, [], "", model).mask.shape == mask.shape
    assert set(segmenter.regional_entropy(image, UNIT, model)) == {0, 1}
    assert len(given["volumes"]) == 2
    for read in given["volumes"]:
        np.testing.assert_array_equal(read, expected)
    np.testing.assert_array_equal(volume.image, ct(side=32)[0])


def test_unet_scales_other_volumes_and_a_fixed_intensity_range_as_before(tmp_path, given):
    from monailabel.monai.runtime import UNetSegmenter, UNetTrainer
    from monailabel.monai.volumes import prepare_volume

    artifacts = Artifacts(tmp_path)
    image, mask = ct()
    model = ModelRecord(name="U-Net", provider="monai-unet", label_ids=[0, 1])
    # No value as low as air: each volume is scaled by its own mean and spread.
    other = Volume(image + 1100, UNIT)
    # A range the setup fixes is applied when a volume is resampled, and no other is found.
    fixed = SMALL | {"spacing": 2, "intensity_window": [-175, 250]}
    for config, volume in (
        (SMALL, other),
        (SMALL | {"spacing": 2}, other),
        (fixed, other),
        (fixed, Volume(image, UNIT)),
    ):
        given["crops"].clear()
        given["volumes"].clear()
        messages: list[str] = []
        state = UNetTrainer(config, artifacts).train_volumes(
            [TrainingVolume(volume, mask)],
            [0, 1],
            TrainingMode.SCRATCH,
            None,
            TrainingProgress(quiet, messages.append),
        )
        assert "window" not in state and state["normalization"] == "per-image-zscore-clip-5"
        assert state["config"]["intensity_window"] == config.get("intensity_window")
        assert not [m for m in messages if "CT" in m]
        grid = volume.image[..., 0]
        if config.get("spacing"):
            data = prepare_volume(volume, 2, config.get("intensity_window"))[0]
            grid = np.asarray(data["image"][0], dtype=np.float32)
        expected = scaled(grid)
        assert len(given["crops"]) == 2
        assert all(np.isin(crops, expected).all() for crops in given["crops"])
        UNetSegmenter(state, artifacts).predict_volume(volume, [], "", model)
        np.testing.assert_array_equal(given["volumes"][-1], expected)
    # An image or a volume without geometry is trained as it was, whatever its values.
    given["crops"].clear()
    plain = UNetTrainer(SMALL, artifacts).train(
        [(image, mask)], [0, 1], TrainingMode.SCRATCH, None, quiet
    )
    assert "window" not in plain and plain["normalization"] == "per-image-zscore-clip-5"
    assert all(np.isin(crops, scaled(image)).all() for crops in given["crops"])


@pytest.mark.parametrize("mode", [TrainingMode.CONTINUE, TrainingMode.FINE_TUNE])
def test_a_version_trained_from_another_keeps_the_scaling_of_its_parent(tmp_path, given, mode):
    from monailabel.monai.runtime import UNetTrainer

    artifacts = Artifacts(tmp_path)
    image, mask = ct()
    trainer = UNetTrainer(SMALL, artifacts)
    state = trainer.train_volumes(
        [TrainingVolume(Volume(image, UNIT), mask)], [0, 1], TrainingMode.SCRATCH, None, quiet
    )
    # Volumes whose label is denser would give another window to a first version.
    other = ct(inside=300.0, seed=3)[0]
    denser = [TrainingVolume(Volume(other, UNIT), mask)]
    fresh = trainer.train_volumes(denser, [0, 1], TrainingMode.SCRATCH, None, quiet)
    assert fresh["window"][0] > state["window"][1]
    given["crops"].clear()
    child = trainer.train_volumes(denser, [0, 1], mode, state, quiet)
    assert child["window"] == state["window"] and child["steps"] == 4
    assert child["normalization"] == "label-window-per-image-zscore-clip-5"
    expected = scaled(other, state["window"])
    assert all(np.isin(crops, expected).all() for crops in given["crops"])
    # A parent from before windows were kept was scaled volume by volume, and so is
    # what is trained from it, on CT as well.
    given["crops"].clear()
    child = trainer.train_volumes(denser, [0, 1], mode, before(state), quiet)
    assert "window" not in child and child["normalization"] == "per-image-zscore-clip-5"
    assert all(np.isin(crops, scaled(other)).all() for crops in given["crops"])
    assert not np.isin(given["crops"][0], expected).all()


def test_a_version_from_before_windows_were_kept_predicts_as_it_did(tmp_path, monkeypatch):
    import torch
    from monai.data.meta_tensor import MetaTensor
    from monai.inferers.utils import sliding_window_inference
    from monai.transforms.post.dictionary import Invertd

    from monailabel.core import gpu
    from monailabel.monai import runtime
    from monailabel.monai.config import UNetConfig
    from monailabel.monai.volumes import prepare_volume

    artifacts = Artifacts(tmp_path)
    image, mask = ct(side=40)
    mask *= 7
    volume = Volume(image, UNIT)
    config = SMALL | {"spacing": 2, "steps_per_epoch": 40, "learning_rate": 0.01}
    trained = runtime.UNetTrainer(config, artifacts).train_volumes(
        [TrainingVolume(volume, mask)], [0, 7], TrainingMode.SCRATCH, None, quiet
    )
    assert trained["overlap"] == 0.5 and trained["restore"] == "linear"
    old = before(trained)
    assert not set(old) & set(NEWER)
    model = ModelRecord(name="Earlier U-Net", provider="monai-unet", label_ids=[0, 7])

    # What such a version did, written out: each volume scaled by its own mean and spread,
    # windows that overlap by a quarter, labels decided on the resampled grid and each
    # voxel of the scan given its nearest one.
    settings = UNetConfig.model_validate(old["config"])
    data, transform = prepare_volume(volume, 2, None)
    values = np.asarray(data["image"][0], dtype=np.float32)[..., None]
    mean, spread = float(values.mean(dtype=np.float64)), float(values.std(dtype=np.float64))
    values = np.clip((values - mean) / spread, -5, 5)
    net = runtime.network(settings, 2).to(gpu.device())
    net.load_state_dict(runtime.checkpoint(old, artifacts)["weights"])
    net.eval()
    with torch.inference_mode():
        logits = sliding_window_inference(
            torch.from_numpy(np.moveaxis(values, -1, 0).copy()).unsqueeze(0),
            roi_size=(16, 16, 16),
            sw_batch_size=1,
            predictor=net,
            overlap=0.25,
            mode="gaussian",
            sw_device=gpu.device(),
            device="cpu",
        )[0]
    coarse = np.asarray([0, 7], dtype=np.uint8)[logits.argmax(dim=0).numpy()]
    data["pred"] = MetaTensor(torch.from_numpy(coarse).unsqueeze(0))
    expected = np.asarray(
        Invertd("pred", transform, orig_keys="image", nearest_interp=True, to_tensor=True)(data)[
            "pred"
        ][0],
        dtype=np.uint8,
    )
    assert 0 < np.count_nonzero(expected) < expected.size

    overlaps: list[float] = []
    real = runtime.sliding_window_inference

    def inference(*args, **kwargs):
        overlaps.append(kwargs["overlap"])
        return real(*args, **kwargs)

    monkeypatch.setattr(runtime, "sliding_window_inference", inference)
    result = runtime.UNetSegmenter(old, artifacts).predict_volume(volume, [], "", model).mask
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)
    assert overlaps == [0.25]
    entropy = runtime.UNetSegmenter(old, artifacts).regional_entropy(image, UNIT, model)
    assert overlaps == [0.25, 0.25] and set(entropy) == {0, 7}
    # The same weights, read as a version of today is: by its window, with half a crop of
    # overlap, and decided on the grid of the scan.
    newer = runtime.UNetSegmenter(trained, artifacts).predict_volume(volume, [], "", model).mask
    assert overlaps[-1] == 0.5
    assert newer.shape == expected.shape and not np.array_equal(newer, expected)


def test_a_resampled_prediction_is_decided_on_the_grid_of_the_scan(tmp_path, monkeypatch):
    import torch

    from monailabel.monai.runtime import UNetSegmenter

    # Two labels on a scan of 0.8 mm voxels that the model reads at 2 mm: label 3 as a
    # large ball and a small one far from it, label 7 as a ball beside the large one.
    side = 48
    large, stray = ball(side, (15, 15, 20), 9.3), ball(side, (40, 40, 40), 3.3)
    other = ball(side, (33, 15, 20), 7.3)
    truth = np.zeros((side,) * 3, dtype=np.uint8)
    truth[large | stray] = 3
    truth[other] = 7
    # The image stands for what a network would say: the share of label 3 in a voxel as a
    # positive value and the share of label 7 as a negative one.
    image = (large | stray).astype(np.float32) - other.astype(np.float32)

    def logits(self, values, model):
        share = torch.from_numpy(values[..., 0])
        first, second = share.clamp(min=0), (-share).clamp(min=0)
        return torch.stack([1 - first - second, first, second]).clamp(min=1e-6).log()

    monkeypatch.setattr(UNetSegmenter, "_logits", logits)
    model = ModelRecord(name="Two labels", provider="monai-unet", label_ids=[0, 3, 7])
    config = SMALL | {"spacing": 2}
    volume = Volume(image[..., None], FINE)

    def predict(state):
        return UNetSegmenter(state, Artifacts(tmp_path)).predict_volume(volume, [], "", model).mask

    nearest = predict({"config": config})
    linear = predict({"config": config, "restore": "linear"})
    assert nearest.shape == linear.shape == truth.shape
    assert linear.dtype == np.uint8 and set(np.unique(linear)) == {0, 3, 7}
    for label in (3, 7):
        # Decided on the coarse grid, an outline moves in steps of that grid.
        assert dice(linear == label, truth == label) > 0.93
        assert dice(linear == label, truth == label) > dice(nearest == label, truth == label) + 0.03
    # A voxel goes to the background where that is likelier than any label.
    near = ball(side, (15, 15, 20), 12) | ball(side, (40, 40, 40), 6) | ball(side, (33, 15, 20), 10)
    assert not np.any(linear[~near]) and not np.any(linear[other] == 3)
    # The pieces a version keeps are counted on the grid of the scan too.
    kept = predict(
        {"config": config | {"pieces": "as-trained"}, "pieces": {"3": 1}, "restore": "linear"}
    )
    assert not np.any(kept[stray]) and np.any(linear[stray])
    np.testing.assert_array_equal(kept[~stray], linear[~stray])
    # A version that reads the scan's own grid has nothing to put back.
    whole = predict({"config": SMALL, "restore": "linear"})
    assert whole.shape == truth.shape and dice(whole == 3, truth == 3) > 0.99


def test_a_trained_state_says_how_its_version_is_to_be_read(tmp_path):
    from monailabel.monai.runtime import UNetTrainer

    artifacts = Artifacts(tmp_path)
    image, mask = ct()
    volume = [TrainingVolume(Volume(image + 1100, UNIT), mask)]
    resampled = UNetTrainer(SMALL | {"spacing": 2}, artifacts).train_volumes(
        volume, [0, 1], TrainingMode.SCRATCH, None, quiet
    )
    assert resampled["overlap"] == 0.5 and resampled["restore"] == "linear"
    # Without a spacing a version reads the grid of the scan, and puts nothing back.
    for state in (
        UNetTrainer(SMALL, artifacts).train_volumes(
            volume, [0, 1], TrainingMode.SCRATCH, None, quiet
        ),
        UNetTrainer(SMALL, artifacts).train(
            [(image, mask)], [0, 1], TrainingMode.SCRATCH, None, quiet
        ),
    ):
        assert state["overlap"] == 0.5 and "restore" not in state
    # A version continued from an earlier one is read as today's are, scaled as its parent.
    continued = UNetTrainer(SMALL | {"spacing": 2}, artifacts).train_volumes(
        volume, [0, 1], TrainingMode.CONTINUE, before(resampled), quiet
    )
    assert continued["overlap"] == 0.5 and continued["restore"] == "linear"


def test_a_window_that_is_no_range_is_not_read_from_a_state():
    from monailabel.monai.runtime import kept_window

    assert kept_window({"window": [-150, 170.5]}) == (-150.0, 170.5)
    for window in (None, [], [1], [1, 2, 3], [5, 5], [9, 1], ["1", "2"], "label", {"low": 1}):
        assert kept_window({"window": window}) is None
    assert kept_window({}) is None and kept_window(None) is None


def test_the_learning_rate_of_a_run_falls_to_nothing_along_half_a_cosine(tmp_path):
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    from monailabel.monai.runtime import UNetTrainer

    artifacts = Artifacts(tmp_path)
    image, mask = ct()
    rates: list[float] = []
    hook = register_optimizer_step_pre_hook(
        lambda optimizer, *_: rates.append(optimizer.param_groups[0]["lr"])
    )
    try:
        config = SMALL | {"epochs": 2, "steps_per_epoch": 4, "learning_rate": 0.01}
        state = UNetTrainer(config, artifacts).train(
            [(image, mask)], [0, 1], TrainingMode.SCRATCH, None, quiet
        )
        expected = [0.01 * 0.5 * (1 + math.cos(math.pi * step / 8)) for step in range(8)]
        assert rates == pytest.approx(expected)
        assert rates[0] == 0.01 and rates[4] == pytest.approx(0.005) and 0 < rates[-1] < 0.001
        assert rates == sorted(rates, reverse=True)
        # A run that continues starts again from its own rate.
        rates.clear()
        UNetTrainer(config | {"epochs": 1, "learning_rate": 0.002}, artifacts).train(
            [(image, mask)], [0, 1], TrainingMode.CONTINUE, state, quiet
        )
        assert rates == pytest.approx(
            [0.002 * 0.5 * (1 + math.cos(math.pi * step / 4)) for step in range(4)]
        )
    finally:
        hook.remove()
