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

"""SAM fine-tuning: prompted examples, decoder-only versions, and the box-v1 score.

CPU tests replace the pinned base with a small network built from the real
prompt encoder and mask decoder, so no weights are downloaded. The opt-in GPU
test fine-tunes the real models.
"""

import gzip
import io
import os
import pickle

import nibabel as nib
import numpy as np
import pytest
import test_videos
import torch
from chat_fixture import call
from PIL import Image
from sam2.modeling import sam2_base
from sam2.modeling.sam.mask_decoder import MaskDecoder
from sam2.modeling.sam.prompt_encoder import PromptEncoder
from sam2.modeling.sam.transformer import TwoWayTransformer
from test_model_splits import add_cases, setup

from monailabel.core.errors import Cancelled, DomainError
from monailabel.core.models import (
    AnnotateRequest,
    Asset,
    Evaluation,
    ModelRecord,
    Project,
    SliceScope,
    Snapshot,
    SpatialPrompt,
    TrainingMode,
)
from monailabel.core.ports import IGNORE_LABEL, Prediction, TrainingProgress
from monailabel.core.video import VideoInteractiveRequest
from monailabel.providers.sam import (
    MODELS,
    PROMPT_PROTOCOL,
    VOLUME_TRAINING_ONLY,
    display_window,
    planes,
    tight_box,
)
from monailabel.providers.spatial import capabilities
from monailabel.sam import runtime, training
from monailabel.sam.config import SamTrainConfig
from monailabel.sam.runtime import SamSegmenter
from monailabel.sam.training import SamTrainer
from monailabel.server import spatial_annotation
from monailabel.server.storage import Artifacts

SIZE, WIDTH = 64, 32
FAST = {"epochs": 1, "steps_per_epoch": 2, "batch_size": 2}
BASE = {"format": "sam2-base-v1"}
# The top five rows of an 8×8 crop; its last three rows were never reviewed.
REGION = {"x": 2, "y": 2, "width": 8, "height": 8, "runs": [[0, 40]]}

clip = test_videos.clip
video = test_videos.video


class Encoder(torch.nn.Module):
    """Feature maps at strides 4, 8 and 16, as the real trunk and neck return."""

    def __init__(self):
        super().__init__()
        self.levels = torch.nn.ModuleList(
            torch.nn.Conv2d(3, WIDTH, stride, stride) for stride in (4, 8, 16)
        )

    def forward(self, images):
        maps = [level(images) for level in self.levels]
        return {"backbone_fpn": maps, "vision_pos_enc": [torch.zeros_like(m) for m in maps]}


class TinySam(torch.nn.Module):
    """The parts of the base model that image prompts use, at a size a CPU trains."""

    image_size = SIZE
    num_feature_levels = 3
    use_high_res_features_in_sam = True
    directly_add_no_mem_embed = True
    forward_image = sam2_base.SAM2Base.forward_image
    _prepare_backbone_features = sam2_base.SAM2Base._prepare_backbone_features

    def __init__(self):
        super().__init__()
        self.image_encoder = Encoder()
        self.no_mem_embed = torch.nn.Parameter(torch.zeros(1, 1, WIDTH))
        # Stands for the propagation modules, which fine-tuning must leave alone.
        self.memory_attention = torch.nn.Linear(4, 4)
        self.sam_prompt_encoder = PromptEncoder(
            embed_dim=WIDTH,
            image_embedding_size=(SIZE // 16, SIZE // 16),
            input_image_size=(SIZE, SIZE),
            mask_in_chans=4,
        )
        self.sam_mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=1, embedding_dim=WIDTH, mlp_dim=64, num_heads=2),
            transformer_dim=WIDTH,
            iou_head_depth=2,
            iou_head_hidden_dim=WIDTH,
            use_high_res_features=True,
            iou_prediction_use_sigmoid=True,
            pred_obj_scores=True,
            pred_obj_scores_mlp=True,
            use_multimask_token_for_obj_ptr=True,
        )

    @property
    def device(self):
        return next(self.parameters()).device


def tiny_base(provider, video=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return TinySam().eval()


@pytest.fixture
def tiny(monkeypatch):
    """Serve and train the stand-in network instead of the pinned weights."""
    monkeypatch.setattr(runtime, "base", tiny_base)
    cached = runtime._network
    cached.cache_clear()
    runtime._DERIVED.clear()
    # Tensors this small run several times faster without thread hand-offs.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
    cached.cache_clear()
    runtime._DERIVED.clear()


def squares(count, size=40, seed=0):
    """Images holding one bright square (label 1) and one dim square (label 2)."""
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(count):
        image = np.full((size, size, 1), 0.2, np.float32)
        mask = np.zeros((size, size), np.int16)
        r, c = (int(v) for v in rng.integers(2, size // 2 - 12, 2))
        image[r : r + 10, c : c + 10] = 0.9
        mask[r : r + 10, c : c + 10] = 1
        r, c = (int(v) for v in rng.integers(size // 2, size - 12, 2))
        image[r : r + 10, c : c + 10] = 0.6
        mask[r : r + 10, c : c + 10] = 2
        samples.append((image, mask))
    return samples


def volumes(count, seed=0):
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(count):
        image = rng.normal(-800, 20, (24, 28, 6, 1)).astype(np.float32)
        mask = np.zeros((24, 28, 6), np.int16)
        image[6:16, 8:20, 2:5] = 60
        mask[6:16, 8:20, 2:5] = 1
        samples.append((image, mask))
    return samples


def fine_tune(artifacts, samples=None, labels=(0, 1, 2), provider="sam2", **config):
    return SamTrainer(provider, FAST | config, artifacts).train(
        squares(6) if samples is None else samples,
        list(labels),
        TrainingMode.FINE_TUNE,
        {"format": f"{provider}-base-v1"},
        lambda _: None,
    )


def version(artifacts, state, provider="sam2", name="Tuned"):
    return ModelRecord(
        project_id="p",
        name=name,
        provider=provider,
        label_ids=[0, 1, 2],
        state_key=artifacts.put_json(state),
    )


def saved(artifacts, state):
    return torch.load(
        io.BytesIO(artifacts.read(state["checkpoint_key"])), map_location="cpu", weights_only=True
    )


def stored(artifacts, checkpoint):
    output = io.BytesIO()
    torch.save(checkpoint, output)
    return artifacts.put(output.getvalue())


def test_box_protocol_takes_only_a_tight_box_and_a_stated_window():
    target = np.zeros((9, 11), bool)
    assert tight_box(target) is None
    target[2:5, 3:8] = True
    target[6, 1] = True
    assert tight_box(target) == [[2.0, 1.0], [6.0, 7.0]]
    assert SpatialPrompt(box=tight_box(target))  # a valid viewer-style prompt

    volume = np.linspace(-1000, 1000, 6 * 5 * 4, dtype=np.float32).reshape(6, 5, 4, 1)
    low, high = display_window(volume, None)
    assert (low, high) == tuple(float(v) for v in np.percentile(volume, [0.5, 99.5]))
    assert display_window(volume, [-100, 300]) == (-100.0, 300.0)
    # A constant volume still has a usable window.
    assert display_window(np.zeros((2, 2, 2, 1)), None) == (0.0, 1.0)
    slices = list(planes(volume, [-100, 300]))
    assert [index for index, _ in slices] == [0, 1, 2, 3]
    for index, plane in slices:
        assert plane.shape == (6, 5, 1) and plane.min() >= 0 and plane.max() <= 1
        expected = np.clip((volume[:, :, index] + 100) / 400, 0, 1)
        np.testing.assert_allclose(plane, expected, rtol=1e-6)
    image = np.random.default_rng(0).random((7, 8, 3), dtype=np.float32)
    ((index, plane),) = planes(image, None)
    assert index is None and plane is not None and np.array_equal(plane, image)
    with pytest.raises(DomainError):
        list(planes(np.zeros((4, 4, 4, 3), np.float32), None))


def test_simulated_prompts_are_seeded_and_stay_on_the_structure():
    target = np.zeros((40, 60), bool)
    target[10:30, 20:50] = True
    scale = (SIZE / 60, SIZE / 40)

    def draws(seed):
        rng = np.random.default_rng(seed)
        return [training.first_prompt(target, scale, rng) for _ in range(40)]

    assert draws(3) == draws(3) and draws(3) != draws(4)
    kinds = {tuple(kind) for _, kind in draws(3)}
    assert kinds == {(1,), (2, 3)}
    for points, kind in draws(3):
        if kind == [1]:
            ((x, y),) = points
            assert target[int(y), int(x)]
            continue
        (x0, y0), (x1, y1) = points
        # Noise is a tenth of each side, never more than 20 input pixels.
        assert abs(x0 - 20) <= 3 and abs(x1 - 49) <= 3 and abs(y0 - 10) <= 2 and abs(y1 - 29) <= 2
        assert 0 <= x0 < x1 <= 59 and 0 <= y0 < y1 <= 39
    # A one-pixel structure at the border still gives an ordered box inside the image.
    dot = np.zeros((5, 5), bool)
    dot[0, 4] = True
    for points, kind in (
        training.first_prompt(dot, (1, 1), np.random.default_rng(s)) for s in range(20)
    ):
        assert all(0 <= x <= 4 and 0 <= y <= 4 for x, y in points)
        if kind == [2, 3]:
            assert points[0][0] <= points[1][0] and points[0][1] <= points[1][1]


def test_correction_clicks_mark_errors_only_where_someone_reviewed():
    target = np.zeros((6, 6), bool)
    target[1:4, 1:4] = True
    reviewed = np.ones((6, 6), bool)
    rng = np.random.default_rng(0)
    assert training.correction(target, target, reviewed, rng) is None
    missed = target.copy()
    missed[1, 1] = False
    assert training.correction(missed, target, reviewed, rng) == ([1.0, 1.0], 1)
    extra = target.copy()
    extra[5, 0] = True
    assert training.correction(extra, target, reviewed, rng) == ([0.0, 5.0], 0)
    reviewed[5, 0] = False
    assert training.correction(extra, target, reviewed, rng) is None


def test_unreviewed_pixels_carry_no_loss_or_gradient():
    target = torch.zeros(8, 8)
    target[2:6, 2:6] = 1
    reviewed = torch.ones(8, 8)
    reviewed[:, 6:] = 0
    logits = torch.randn(3, 8, 8, generator=torch.Generator().manual_seed(0))
    changed = logits.clone()
    changed[:, :, 6:] = 50
    first, first_iou = training.mask_loss(logits, target, reviewed)
    second, second_iou = training.mask_loss(changed, target, reviewed)
    assert torch.equal(first, second) and torch.equal(first_iou, second_iou)
    assert first.shape == (3,) and not torch.equal(first[0], first[1])
    probe = logits.clone().requires_grad_(True)
    training.mask_loss(probe, target, reviewed)[0].sum().backward()
    assert torch.count_nonzero(probe.grad[:, :, 6:]) == 0
    assert torch.count_nonzero(probe.grad[:, :, :6]) > 0
    perfect = torch.where(target > 0, 30.0, -30.0)[None]
    loss, iou = training.mask_loss(perfect, target, reviewed)
    assert loss.item() < 0.05 and iou.item() == 1


def test_examples_are_reviewed_slices_at_a_window_and_bounded_in_size(monkeypatch):
    rng = np.random.default_rng(0)
    image, mask = volumes(1)[0]
    mask[:, :, 4] = IGNORE_LABEL
    examples = training.prepare([(image, mask)], [1], True, None, SIZE, rng, lambda _: None)
    # Slices 2 and 3 hold reviewed pixels of the structure; slice 4 was never reviewed.
    assert len(examples) == 2
    low, high = display_window(image, None)
    expected = np.rint(np.clip((image[:, :, 2] - low) / (high - low), 0, 1) * 255)
    assert np.array_equal(examples[0].image, expected.astype(np.uint8))
    assert examples[0].codes.dtype == np.uint8 and set(np.unique(examples[0].codes)) == {0, 1}
    fixed = training.prepare([(image, mask)], [1], True, (-100, 100), SIZE, rng, lambda _: None)
    assert fixed[0].image.max() == 204 and fixed[0].image.min() == 0
    # Labels outside this run become background; unreviewed pixels keep their own code.
    region, covered = squares(1)[0]
    covered[:5] = IGNORE_LABEL
    (example,) = training.prepare([(region, covered)], [2], False, None, SIZE, rng, lambda _: None)
    assert set(np.unique(example.codes)) == {0, 1, training.UNREVIEWED}
    assert np.array_equal(example.codes == 1, covered == 2)
    # An image larger than the network input is stored at the input size.
    large = np.zeros((100, 300, 3), np.float32), np.ones((100, 300), np.int16)
    (example,) = training.prepare([large], [1], False, None, SIZE, rng, lambda _: None)
    assert example.image.shape == (SIZE, SIZE, 3) and example.codes.shape == (SIZE, SIZE)
    # A volume contributes a bounded, evenly spread set of slices.
    monkeypatch.setattr(training, "MAX_PLANES_PER_VOLUME", 3)
    tall = np.zeros((8, 8, 20, 1), np.float32), np.ones((8, 8, 20), np.int16)
    assert len(training.prepare([tall], [1], True, None, SIZE, rng, lambda _: None)) == 3
    with pytest.raises(DomainError, match="medical volumes"):
        training.prepare(squares(1), [1], True, None, SIZE, rng, lambda _: None)
    with pytest.raises(DomainError, match="single-channel"):
        training.prepare(
            [(np.zeros((4, 4, 4, 3), np.float32), np.ones((4, 4, 4), np.int16))],
            [1],
            False,
            None,
            SIZE,
            rng,
            lambda _: None,
        )


def test_default_settings_are_a_short_run_and_reject_bad_values():
    config = SamTrainConfig()
    assert config.epochs * config.steps_per_epoch == 150 and config.batch_size == 8
    assert config.learning_rate == 0.0001 and config.intensity_window is None
    for bad in (
        {"learning_rate": 0.01},
        {"intensity_window": [5, 5]},
        {"device": "cuda"},
        {"batch_size": 0},
    ):
        with pytest.raises(ValueError):
            SamTrainConfig.model_validate(bad)


def test_fine_tuning_changes_only_the_decoder_and_lowers_the_loss(tmp_path, tiny):
    artifacts = Artifacts(tmp_path)
    messages = []
    progress = TrainingProgress(lambda value: None, messages.append)
    state = SamTrainer(
        "sam2",
        {"epochs": 4, "steps_per_epoch": 10, "batch_size": 4, "learning_rate": 0.001},
        artifacts,
    ).train(squares(8), [0, 1, 2], TrainingMode.FINE_TUNE, dict(BASE), progress)
    spec = MODELS["sam2"]
    assert state["format"] == "sam-delta-v1" and state["provider"] == "sam2"
    assert state["base_sha256"] == spec.checksum and state["base_revision"] == spec.revision
    assert state["base_repository"] == spec.repository and state["label_ids"] == [0, 1, 2]
    assert state["steps"] == 40 and state["final_loss"] < state["initial_loss"]
    assert state["trained_modules"] == ["sam_mask_decoder", "sam_prompt_encoder"]
    assert any("Epoch 4/4" in message for message in messages)
    checkpoint = saved(artifacts, state)
    base = tiny_base("sam2").state_dict()
    trained = {name for name in base if name.startswith(runtime.TRAINED)}
    assert set(checkpoint["weights"]) == trained and checkpoint["steps"] == 40
    assert not any(name.startswith(("image_encoder", "memory_attention")) for name in trained)
    assert any(not torch.equal(checkpoint["weights"][name], base[name]) for name in trained)
    network = tiny_base("sam2")
    runtime.load_delta(network, "sam2", state, artifacts)
    loaded = network.state_dict()
    for name, value in base.items():
        expected = checkpoint["weights"][name] if name in trained else value
        assert torch.equal(loaded[name], expected), name
    # The same seed and data give the same version.
    again = SamTrainer(
        "sam2",
        {"epochs": 4, "steps_per_epoch": 10, "batch_size": 4, "learning_rate": 0.001},
        artifacts,
    ).train(squares(8), [0, 1, 2], TrainingMode.FINE_TUNE, dict(BASE), lambda _: None)
    assert again["initial_loss"] == state["initial_loss"]
    assert again["checkpoint_key"] == state["checkpoint_key"]


def test_training_starts_from_the_base_or_a_version_never_from_scratch(tmp_path, tiny):
    artifacts = Artifacts(tmp_path)
    trainer = SamTrainer("sam2", FAST, artifacts)
    samples = squares(4)

    def run(mode, parent):
        return trainer.train(samples, [0, 1, 2], mode, parent, lambda _: None)

    with pytest.raises(DomainError, match="cannot be trained from scratch"):
        run(TrainingMode.SCRATCH, dict(BASE))
    with pytest.raises(DomainError, match="cannot be trained from scratch"):
        run(TrainingMode.FINE_TUNE, None)
    with pytest.raises(DomainError, match="read-only SAM 2.1 base"):
        run(TrainingMode.CONTINUE, dict(BASE))
    with pytest.raises(DomainError, match="every requested label"):
        trainer.train(samples, [0, 1, 3], TrainingMode.FINE_TUNE, dict(BASE), lambda _: None)
    with pytest.raises(DomainError, match="background"):
        trainer.train(samples, [1, 2], TrainingMode.FINE_TUNE, dict(BASE), lambda _: None)
    first = run(TrainingMode.FINE_TUNE, dict(BASE))
    assert first["steps"] == 2
    # Fine-tuning a version starts a new step count; continuing adds to it.
    assert run(TrainingMode.FINE_TUNE, first)["steps"] == 2
    resumed = run(TrainingMode.CONTINUE, first)
    assert resumed["steps"] == 4 and saved(artifacts, resumed)["steps"] == 4
    assert resumed["checkpoint_key"] != first["checkpoint_key"]
    checkpoint = saved(artifacts, first)
    checkpoint.pop("optimizer")
    stripped = first | {"checkpoint_key": stored(artifacts, checkpoint)}
    with pytest.raises(DomainError, match="cannot be resumed"):
        run(TrainingMode.CONTINUE, stripped)
    assert run(TrainingMode.FINE_TUNE, stripped)["steps"] == 2
    checkpoint["optimizer"] = {"state": {}, "param_groups": []}
    with pytest.raises(DomainError, match="cannot be resumed"):
        run(TrainingMode.CONTINUE, first | {"checkpoint_key": stored(artifacts, checkpoint)})


def test_medsam2_fine_tunes_on_volume_slices_only(tmp_path, tiny, monkeypatch):
    artifacts = Artifacts(tmp_path)
    with pytest.raises(DomainError, match="medical volumes"):
        fine_tune(artifacts, squares(2), provider="medsam2")
    state = fine_tune(
        artifacts, volumes(2), labels=(0, 1), provider="medsam2", intensity_window=[-200, 200]
    )
    assert state["provider"] == "medsam2" and state["config"]["intensity_window"] == [-200, 200]
    assert state["base_sha256"] == MODELS["medsam2"].checksum
    # A MedSAM2 version is not a SAM 2.1 version, even with identical tensors.
    with pytest.raises(DomainError, match="not a fine-tuned SAM 2.1"):
        runtime.load_delta(tiny_base("sam2"), "sam2", state, artifacts)


def test_a_run_says_how_many_images_and_structures_it_learns_from(tmp_path, tiny):
    def said(samples, labels):
        messages = []
        SamTrainer("sam2", FAST, Artifacts(tmp_path)).train(
            samples,
            labels,
            TrainingMode.FINE_TUNE,
            dict(BASE),
            TrainingProgress(lambda _: None, messages.append),
        )
        return messages

    # One image holding one structure is counted as one of each.
    one = [(image, (mask == 1).astype(mask.dtype)) for image, mask in squares(1)]
    decoder = "Fine-tuning the SAM 2.1 mask decoder on "
    assert decoder + "1 image or slice holding 1 label." in said(one, [0, 1])
    assert decoder + "2 images or slices holding 2 labels." in said(squares(2), [0, 1, 2])


def test_cancellation_publishes_nothing_and_frees_the_trainer(tmp_path, tiny):
    artifacts = Artifacts(tmp_path)
    reports = []

    def progress(value):
        reports.append(value)
        if value > 0.4:
            raise Cancelled("cancelled")

    with pytest.raises(Cancelled):
        SamTrainer("sam2", FAST | {"steps_per_epoch": 6}, artifacts).train(
            squares(4), [0, 1, 2], TrainingMode.FINE_TUNE, dict(BASE), progress
        )
    assert max(reports) < 0.98
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]
    # The cancelled run released its turn.
    assert fine_tune(artifacts)["steps"] == 2


def executed():
    executed.ran = True


class Payload:
    def __reduce__(self):
        return executed, ()


def test_a_version_loads_only_the_exact_trained_tensors_of_its_base(tmp_path, tiny, monkeypatch):
    artifacts = Artifacts(tmp_path)
    state = fine_tune(artifacts)
    good = saved(artifacts, state)
    weights = good["weights"]
    name = next(iter(weights))

    def tampered(**changes):
        return state | {"checkpoint_key": stored(artifacts, good | changes)}

    refused = {
        "unknown key": tampered(
            weights=weights | {"image_encoder.levels.0.weight": torch.zeros(WIDTH, 3, 4, 4)}
        ),
        "missing key": tampered(weights={k: v for k, v in weights.items() if k != name}),
        "shape": tampered(weights=weights | {name: torch.zeros(3, 5)}),
        "dtype": tampered(weights=weights | {name: weights[name].double()}),
        "not a tensor": tampered(weights=weights | {name: [1.0, 2.0]}),
        "no weights": tampered(weights=None),
        "other base checksum": state | {"base_sha256": "0" * 64},
        "other base revision": state | {"base_revision": "main"},
        "no base": {k: v for k, v in state.items() if k != "base_sha256"},
        "other format": state | {"format": "sam-delta-v0"},
        "other provider": state | {"provider": "medsam2"},
        "no checkpoint": {k: v for k, v in state.items() if k != "checkpoint_key"},
        "missing artifact": state | {"checkpoint_key": "0" * 64},
        "not a checkpoint": state | {"checkpoint_key": artifacts.put(b"not a checkpoint")},
        "code in the pickle": state | {"checkpoint_key": artifacts.put(pickle.dumps(Payload()))},
        "not a mapping": state | {"checkpoint_key": stored(artifacts, [1, 2])},
    }
    # The base model must never answer for a version that cannot be loaded.
    monkeypatch.setattr(runtime, "_network", lambda *_: pytest.fail("base was substituted"))
    image = squares(1)[0][0]
    prompt = SpatialPrompt(box=[[2, 2], [20, 20]])
    executed.ran = False
    for case, bad in refused.items():
        network = tiny_base("sam2")
        before = {k: v.clone() for k, v in network.state_dict().items()}
        with pytest.raises(DomainError):
            runtime.load_delta(network, "sam2", bad, artifacts)
        assert all(torch.equal(v, before[k]) for k, v in network.state_dict().items()), case
        with pytest.raises(DomainError):
            SamSegmenter(artifacts).predict_prompted(
                image, 1, version(artifacts, bad), prompt, None, False, lambda _: None
            )
    assert not executed.ran and not runtime._DERIVED
    for broken in (b"{", b"[]"):
        record = ModelRecord(
            project_id="p", name="x", provider="sam2", label_ids=[0, 1], state_key="k"
        )
        record = record.model_copy(update={"state_key": artifacts.put(broken, "json")})
        with pytest.raises(DomainError, match="unreadable training record"):
            SamSegmenter(artifacts).predict_prompted(
                image, 1, record, prompt, None, False, lambda _: None
            )
    assert runtime.load_delta(tiny_base("sam2"), "sam2", state, artifacts)["steps"] == 2


def test_a_version_answers_one_image_and_refuses_propagation(tmp_path, tiny, monkeypatch):
    artifacts = Artifacts(tmp_path)
    tuned = version(artifacts, fine_tune(artifacts))
    base = ModelRecord(
        project_id="p", name="SAM 2.1", provider="sam2", label_ids=[0], read_only=True
    )
    image = squares(1)[0][0]
    prompt = SpatialPrompt(box=[[2, 2], [20, 20]])
    from_base = SamSegmenter().predict_prompted(image, 1, base, prompt, None, False, lambda _: None)
    monkeypatch.setattr(runtime, "_network", lambda *_: pytest.fail("base was substituted"))
    built = []
    monkeypatch.setattr(runtime, "base", lambda *a: built.append(a) or tiny_base(*a))
    progress = []
    result = SamSegmenter(artifacts).predict_prompted(
        image, 1, tuned, prompt, None, False, progress.append
    )
    assert result.mask.shape == (40, 40) and set(np.unique(result.mask)) <= {0, 1}
    assert progress[-1] == 1 and from_base.mask.shape == result.mask.shape
    # The version is kept ready; a second prompt does not rebuild it.
    SamSegmenter(artifacts).predict_prompted(image, 2, tuned, prompt, None, False, lambda _: None)
    assert len(built) == 1
    volume = volumes(1)[0][0]
    plane = SliceScope(axis=2, index=3, window=[-200, 200])
    seed = SpatialPrompt(box=[[6, 8, 3], [15, 19, 3]])
    on_slice = SamSegmenter(artifacts).predict_prompted(
        volume, 1, tuned, seed, plane, False, lambda _: None
    )
    assert on_slice.mask.shape == (24, 28, 6) and not on_slice.mask[:, :, [0, 1, 2, 4, 5]].any()
    with pytest.raises(DomainError, match="Use SAM 2.1 to propagate"):
        SamSegmenter(artifacts).predict_prompted(
            volume, 1, tuned, seed, plane, True, lambda _: None
        )
    with pytest.raises(DomainError, match="workspace's storage"):
        runtime._DERIVED.clear()
        SamSegmenter().predict_prompted(image, 1, tuned, prompt, None, False, lambda _: None)
    # Only two versions stay on the device.
    for _ in range(3):
        other = version(artifacts, fine_tune(artifacts, seed=len(runtime._DERIVED) + 5))
        SamSegmenter(artifacts).predict_prompted(
            image, 1, other, prompt, None, False, lambda _: None
        )
    assert len(runtime._DERIVED) == 2


def test_version_capabilities_are_slice_and_frame_only():
    def record(provider, key=None):
        return ModelRecord(
            project_id="p", name="Tuned", provider=provider, label_ids=[0, 1], state_key=key
        )

    assert capabilities(record("sam2")).video_scopes == ["frame", "range"]
    assert capabilities(record("medsam2")).output_scopes == ["current_slice", "full"]
    tuned = capabilities(record("sam2", "key"))
    assert tuned.output_scopes == ["current_slice"] and tuned.video_scopes == ["frame"]
    assert tuned.inputs == capabilities(record("sam2")).inputs
    medical = capabilities(record("medsam2", "key"))
    assert medical.output_scopes == ["current_slice"] and medical.video_scopes == []
    assert medical.volume_only
    # Other spatial providers are unaffected by a stored state.
    assert capabilities(record("nninteractive", "key")).output_scopes == ["current_slice", "full"]
    asset = Asset(
        project_id="p",
        name="volume",
        group_id="g",
        split="pool",
        kind="volume3d",
        spatial_shape=[24, 28, 6],
        image_key="image",
        source_key="source",
    )
    request = AnnotateRequest(
        slice=SliceScope(axis=2, index=3, window=[0, 1]),
        spatial_prompt=SpatialPrompt(box=[[6, 8, 3], [15, 19, 3]]),
    )
    assert spatial_annotation.validate(asset, request, record("medsam2", "key"), [1])
    everywhere = request.model_copy(update={"all_slices": True})
    assert spatial_annotation.validate(asset, everywhere, record("medsam2"), [1])
    with pytest.raises(DomainError, match="Use MedSAM2 to propagate"):
        spatial_annotation.validate(asset, everywhere, record("medsam2", "key"), [1])
    with pytest.raises(DomainError, match="Use SAM 2.1 to propagate"):
        spatial_annotation.validate(asset, everywhere, record("sam2", "key"), [1])


class Boxes:
    """Fills the prompted box, shrunk by `inset` pixels; records every prompt."""

    def __init__(self, inset=lambda model: 0):
        self.inset, self.calls = inset, []

    def predict_prompted(self, image, label, model, spatial, plane, full, progress):
        self.calls.append((model.id, label, image.shape, spatial.box, plane, full))
        (r0, c0), (r1, c1) = ([int(v) for v in corner] for corner in spatial.box)
        inset = self.inset(model)
        mask = np.zeros(image.shape[:-1], np.uint8)
        mask[r0 + inset : r1 + 1 - inset, c0 + inset : c1 + 1 - inset] = label
        return Prediction(mask)


def workspace(client, http):
    service = http.app.state.services
    service.presets.enabled = True
    prefix = setup(client)
    models = {m["provider"]: m for m in client.get(prefix + "/models") if m["preset"]}
    return service, prefix, prefix.rsplit("/", 1)[-1], models


def sam_learner(client, prefix, base, name="Organ prompts", labels=(0, 1, 2), **config):
    return client.post(
        prefix + "/learners",
        {
            "name": name,
            "recipe": base["provider"],
            "label_ids": list(labels),
            "initial_model_id": base["id"],
            "config": FAST | config,
        },
    )


def job_log(client, job_id):
    return " ".join(entry["message"] for entry in client.get(f"/api/jobs/{job_id}/logs")["entries"])


def start(client, prefix, learner, parent, mode="fine_tune", **options):
    job = client.post(
        prefix + f"/learners/{learner['id']}/train",
        {"mode": mode, "parent_model_id": parent} | options,
    )
    result = client.wait(job["id"])
    model = next(m for m in client.get(prefix + "/models") if m["id"] == result["model_id"])
    return model, client.get(f"/api/jobs/{job['id']}/training-report")


def test_recipe_trains_a_version_with_lineage_and_a_prompted_report(client, http, tiny):
    service, prefix, pid, models = workspace(client, http)
    base = models["sam2"]
    recipes = {r["id"]: r for r in client.get(prefix + "/recipes")}
    assert recipes["sam2"]["available"] and recipes["sam2"]["default_config"]["epochs"] == 6
    assert "research and education" in recipes["medsam2"]["description"]
    assert "research" not in recipes["sam2"]["description"]
    add_cases(client, http, prefix, 0, 10)
    body = {"name": "No base", "recipe": "sam2", "label_ids": [0, 1, 2]}
    rejected = http.post(prefix + "/learners", json=body)
    assert rejected.status_code == 422 and "Select the SAM 2.1 base model" in rejected.text
    wrong = http.post(
        prefix + "/learners", json=body | {"initial_model_id": models["medsam2"]["id"]}
    )
    assert wrong.status_code == 422 and "requested training recipe" in wrong.text
    learner = sam_learner(client, prefix, base)
    assert learner["initial_model_id"] == base["id"] and learner["config"]["batch_size"] == 2
    route = prefix + f"/learners/{learner['id']}/train"
    for refused, reason in (
        ({}, "Choose which one to start from"),
        ({"mode": "scratch", "parent_model_id": base["id"]}, "Scratch has no parent"),
        ({"mode": "fine_tune"}, "require a checkpoint"),
        ({"mode": "continue", "parent_model_id": base["id"]}, "Fine-tune the read-only base"),
        (
            {"mode": "fine_tune", "parent_model_id": models["medsam2"]["id"]},
            "Parent must use this recipe",
        ),
        (
            {"mode": "fine_tune", "parent_model_id": base["id"], "config": {"patch_size": 32}},
            "run settings",
        ),
    ):
        response = http.post(route, json=refused)
        assert response.status_code == 422 and reason in response.text, response.text
    assert not [m for m in client.get(prefix + "/models") if m["learner_id"]]

    model, report = start(client, prefix, learner, base["id"], validation_percentage=20)
    assert model["provider"] == "sam2" and model["parent_id"] == base["id"]
    assert model["mode"] == "fine_tune" and model["learner_id"] == learner["id"]
    assert model["label_ids"] == [0, 1, 2] and model["state_key"] and not model["read_only"]
    assert len(model["training_assets"]) == 8 and model["snapshot_id"]
    assert not model["unreviewed_training"] and model["catalog_group"] == "Trained models"
    assert model["interaction"]["output_scopes"] == ["current_slice"]
    assert model["interaction"]["video_scopes"] == ["frame"]
    state = service.artifacts.json(model["state_key"])
    assert state["format"] == "sam-delta-v1" and state["base_sha256"] == MODELS["sam2"].checksum
    assert report["prompt_protocol"] == PROMPT_PROTOCOL and report["prompt_window"] is None
    assert report["error"] is None and 0 <= report["metrics"]["mean_dice"] <= 1
    assert len(report["validation_assets"]) == 2
    assert not set(report["validation_assets"]) & set(model["training_assets"])
    assert report["final_loss"] is not None
    logs = job_log(client, report["training_job_id"])
    assert "Prompt protocol box-v1" in logs and "Fine-tuning the SAM 2.1 mask decoder" in logs
    assert "Evaluation complete under box-v1 prompts. Mean Dice" in logs

    # The base is untouched and still usable; the version continues from itself.
    fresh = next(m for m in client.get(prefix + "/models") if m["id"] == base["id"])
    assert fresh["state_key"] is None and fresh["read_only"] and fresh["version"] == base["version"]
    assert fresh["interaction"]["video_scopes"] == ["frame", "range"]
    resumed, _ = start(client, prefix, learner, model["id"], mode="continue")
    assert resumed["parent_id"] == model["id"] and resumed["mode"] == "continue"
    assert service.artifacts.json(resumed["state_key"])["steps"] == 4
    assert set(resumed["training_assets"]) == set(model["training_assets"])
    # Held-out cases stay out of every later run of this model.
    assert not set(report["validation_assets"]) & set(resumed["training_assets"])


def test_every_catalog_branch_handles_a_fine_tuned_version(client, http, tiny):
    service, prefix, pid, models = workspace(client, http)
    add_cases(client, http, prefix, 0, 4)
    learner = sam_learner(client, prefix, models["sam2"])
    tuned, _ = start(client, prefix, learner, models["sam2"]["id"])
    version_record = service.models.get(pid, tuned["id"])
    base = service.models.get(pid, models["sam2"]["id"])
    project = client.get(prefix)
    assert service.models.configured(version_record) and service.models.configured(base)
    assert service.models.configured(service.models.get(pid, models["medsam2"]["id"]))
    assert service.models.requires_spatial(version_record)
    assert service.models.promptable(version_record)
    image = np.zeros((8, 8, 3), np.float32)
    with pytest.raises(DomainError, match="probability output"):
        service.models.regional_entropy(version_record, image, None)
    with pytest.raises(DomainError, match="requires viewer spatial prompts"):
        service.models.predict(service.store.get(Project, pid), version_record, image)
    with pytest.raises(DomainError, match="segment from viewer prompts"):
        service.models.recipes.segmenter("sam2", {})
    assert isinstance(service.models.spatial_provider(version_record), SamSegmenter)
    assert service.models.spatial_provider(version_record).artifacts is service.artifacts
    # Automatic annotation never picks a prompted model on its own.
    assert project["annotation_model_id"] != tuned["id"]
    stream = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), 90, np.uint8)).save(stream, format="PNG")
    asset = http.post(
        prefix + "/assets/upload", params={"name": "new.png"}, content=stream.getvalue()
    ).json()
    response = http.post(
        f"/api/assets/{asset['id']}/annotate", json={"model_id": tuned["id"], "label_ids": [1]}
    )
    assert response.status_code == 422 and "spatial hint" in response.text
    prompted = client.wait(
        client.post(
            f"/api/assets/{asset['id']}/annotate",
            {
                "model_id": tuned["id"],
                "label_ids": [1],
                "spatial_prompt": {"box": [[1, 1], [3, 3]], "points": []},
            },
        )["id"]
    )
    assert client.get("/api/proposals/" + prompted["proposal_id"])["model_ids"] == [tuned["id"]]


def test_fine_tuned_version_is_compared_with_its_base_and_promoted(client, http, tiny, monkeypatch):
    service, prefix, pid, models = workspace(client, http)
    base = models["sam2"]
    add_cases(client, http, prefix, 0, 10)
    learner = sam_learner(client, prefix, base)
    tuned, _ = start(client, prefix, learner, base["id"], validation_percentage=20)
    # The version fills its box; the base loses a one-pixel rim.
    provider = Boxes(lambda model: 0 if model.state_key else 1)
    monkeypatch.setattr(service.models, "spatial_provider", lambda model: provider)
    pair = {"candidate_id": tuned["id"], "baseline_id": base["id"], "min_dice": 0.9}
    ready = client.post(prefix + "/evaluate/preview", pair)
    assert ready["blocker"] is None and ready["sample_count"] == 2 and ready["label_ids"] == [1, 2]
    job = client.post(prefix + "/evaluate", pair)
    result = client.wait(job["id"])
    evaluation = client.get("/api/evaluations/" + result["evaluation_id"])
    assert evaluation["prompt_protocol"] == PROMPT_PROTOCOL and evaluation["prompt_window"] is None
    assert evaluation["candidate"]["mean_dice"] == 1
    assert evaluation["baseline"]["mean_dice"] == pytest.approx(2 / 10)
    assert evaluation["eligible_labels"] == [1, 2] and len(evaluation["cases"]) == 2
    logs = job_log(client, job["id"])
    assert "Prompt protocol box-v1: one tight box" in logs and "percentile" in logs
    assert client.get(f"/api/jobs/{job['id']}")["progress_message"] == (
        "Mean Dice was 1.0000 for the candidate and 0.2000 for the baseline under box-v1 prompts."
    )
    # Each held-out image is prompted once per structure and model, from the reference.
    assert len(provider.calls) == 2 * 2 * 2
    assert {(prompt[1], str(prompt[3])) for prompt in provider.calls} == {
        (1, "[[1.0, 1.0], [3.0, 3.0]]"),
        (2, "[[4.0, 4.0], [6.0, 6.0]]"),
    }
    assert all(prompt[4] is None and prompt[5] is False for prompt in provider.calls)
    # Chat lists the comparison with the protocol it was measured under.
    service.assistants.provider.queue = [
        call("load_skill", name="monailabel-workspace"),
        call("inspect_workspace", collection="evaluations"),
    ]
    reply = http.post(prefix + "/assistant", json={"message": "List the model comparisons"})
    assert reply.status_code == 200, reply.text
    assert "0.200 mean Dice under box-v1 prompts" in reply.json()["message"]

    # Promotion follows the usual rule: the baseline must be the current default.
    project = client.get(prefix)
    request = {
        "evaluation_id": evaluation["id"],
        "label_ids": [1],
        "base_version": project["version"],
    }
    assert http.post(prefix + "/promote", json=request).status_code == 409
    project = http.put(
        prefix + "/defaults",
        json={"model_id": base["id"], "label_ids": [1, 2], "base_version": project["version"]},
    ).json()
    promotion = client.post(prefix + "/promote", request | {"base_version": project["version"]})
    project = client.get(prefix)
    assert project["defaults"]["1"] == tuned["id"] and project["defaults"]["2"] == base["id"]
    rolled = client.post(f"/api/promotions/{promotion['id']}/rollback", {})
    assert rolled["defaults"]["1"] == base["id"]

    # A result recorded under another protocol, or across model kinds, cannot promote.
    stored_evaluation = service.store.get(Evaluation, evaluation["id"])
    automatic = ModelRecord(
        project_id=pid, name="Automatic", provider="pixel-gaussian", label_ids=[0, 1, 2]
    )
    variants = [
        stored_evaluation.model_copy(update={"id": "older-protocol", "prompt_protocol": "box-v0"}),
        stored_evaluation.model_copy(update={"id": "no-protocol", "prompt_protocol": None}),
        stored_evaluation.model_copy(update={"id": "mixed", "baseline_id": automatic.id}),
    ]
    with service.store.transaction() as session:
        session.insert(automatic)
        for variant in variants:
            session.insert(variant)
    for variant in variants:
        response = http.post(
            prefix + "/promote",
            json=request | {"evaluation_id": variant.id, "base_version": rolled["version"]},
        )
        assert response.status_code == 422 and "prompt protocol" in response.text, variant.id
    assert client.get(prefix)["defaults"]["1"] == base["id"]


def test_prompted_and_automatic_models_are_never_scored_together(
    client, http, tiny, install_test_model
):
    service, prefix, pid, models = workspace(client, http)
    add_cases(client, http, prefix, 0, 10)
    learner = sam_learner(client, prefix, models["sam2"])
    tuned, _ = start(client, prefix, learner, models["sam2"]["id"], validation_percentage=20)
    automatic = install_test_model(service, pid, channels=3)
    before = service.store.change_version(pid)
    for candidate, baseline in ((tuned["id"], automatic), (automatic, models["sam2"]["id"])):
        pair = {"candidate_id": candidate, "baseline_id": baseline}
        blocker = client.post(prefix + "/evaluate/preview", pair)["blocker"]
        assert "measured differently and cannot be compared" in blocker
        assert "Compare a fine-tuned version with its base model" in blocker
        response = http.post(prefix + "/evaluate", json=pair)
        assert response.status_code == 422 and blocker in response.text
    # nnInteractive has no prompt protocol and stays unavailable for scoring.
    pair = {"candidate_id": tuned["id"], "baseline_id": models["nninteractive"]["id"]}
    assert (
        "automatic unprompted evaluation is unavailable"
        in client.post(prefix + "/evaluate/preview", pair)["blocker"]
    )
    # MedSAM2 reads volumes, so a comparison on these 2D cases is refused before any job.
    pair = {"candidate_id": tuned["id"], "baseline_id": models["medsam2"]["id"]}
    jobs = len(client.get(prefix + "/jobs"))
    blocker = client.post(prefix + "/evaluate/preview", pair)["blocker"]
    assert blocker == "MedSAM2 reads medical volumes; these cases are 2D images."
    response = http.post(prefix + "/evaluate", json=pair)
    assert response.status_code == 422 and blocker in response.text
    assert len(client.get(prefix + "/jobs")) == jobs and not client.get(prefix + "/evaluations")
    assert service.store.change_version(pid) == before

    scorer = service.scorer

    def record(name, window=None, provider="sam2"):
        return ModelRecord(
            project_id=pid,
            name=name,
            provider=provider,
            label_ids=[0, 1],
            state_key="k",
            config={"intensity_window": window},
        )

    assert scorer.prompt_protocol(record("a", provider="pixel-gaussian")) == (None, None)
    assert scorer.prompt_protocol(record("a"), record("b")) == (PROMPT_PROTOCOL, None)
    # A version's fixed window applies to the base it is compared with.
    assert scorer.prompt_protocol(record("a", [-100, 300]), record("b")) == (
        PROMPT_PROTOCOL,
        [-100.0, 300.0],
    )
    assert scorer.prompt_protocol(record("a", [-100, 300]), record("b", [-100, 300]))[1] == [
        -100.0,
        300.0,
    ]
    with pytest.raises(DomainError, match="different intensity windows"):
        scorer.prompt_protocol(record("a", [-100, 300]), record("b", [0, 80]))
    assert "fixed intensity window -100 to 300" in scorer.describe(PROMPT_PROTOCOL, [-100, 300])
    assert "0.5 to 99.5 percentile" in scorer.describe(PROMPT_PROTOCOL, None)


def add_volumes(client, http, prefix, count):
    """Accepted single-channel volumes holding label 1 on three K slices."""
    assets = []
    for number, (image, mask) in enumerate(volumes(count)):
        content = gzip.compress(nib.Nifti1Image(image[..., 0], np.eye(4)).to_bytes())
        response = http.post(
            prefix + "/assets/upload", params={"name": f"scan-{number}.nii.gz"}, content=content
        )
        assert response.status_code == 201, response.text
        annotation = client.post(
            f"/api/assets/{response.json()['id']}/review",
            {"base_revision": 0, "covered_labels": [0, 1], "mask": mask.tolist()},
        )
        client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})
        assets.append(response.json())
    return assets


def test_a_volume_model_is_refused_on_2d_cases_before_any_job(client, http, tiny):
    service, prefix, pid, models = workspace(client, http)
    medical = models["medsam2"]
    flat = add_cases(client, http, prefix, 0, 4)
    learner = sam_learner(client, prefix, medical, name="Organ slices", labels=(0, 1))
    route = prefix + f"/learners/{learner['id']}"
    body = {"mode": "fine_tune", "parent_model_id": medical["id"]}

    def state():
        return service.store.change_version(pid), len(client.get(prefix + "/jobs"))

    # Reviewed 2D images cannot train a model that reads volumes.
    before = state()
    assert client.post(route + "/readiness", body)["blocker"] == VOLUME_TRAINING_ONLY
    response = http.post(route + "/train", json=body)
    assert response.status_code == 422 and VOLUME_TRAINING_ONLY in response.text
    assert state() == before

    # Volumes can, but not with 2D references as the held-out score.
    add_volumes(client, http, prefix, 3)
    references = client.post(
        prefix + "/evaluation-sets",
        {"name": "Flat references", "asset_ids": [a["id"] for a in flat], "percentage": 100},
    )
    scored = body | {"evaluation_set_id": references["id"]}
    reason = "Organ slices reads medical volumes; these cases are 2D images."
    before = state()
    assert client.post(route + "/readiness", scored)["blocker"] == reason
    response = http.post(route + "/train", json=scored)
    assert response.status_code == 422 and reason in response.text
    assert state() == before

    # Without that score the run trains on the volumes alone.
    job = client.post(route + "/train", body | {"validation_percentage": 0})
    version = service.models.get(pid, client.wait(job["id"])["model_id"])
    assert len(version.training_assets) == 3 and not set(version.training_assets) & {
        a["id"] for a in flat
    }
    report = client.get(f"/api/jobs/{job['id']}/training-report")
    assert report["metrics"] is None and report["error"] is None

    # Comparing the version with its base on the 2D references is refused the same way.
    pair = {
        "candidate_id": version.id,
        "baseline_id": medical["id"],
        "evaluation_set_id": references["id"],
    }
    before = state()
    assert client.post(prefix + "/evaluate/preview", pair)["blocker"] == reason
    response = http.post(prefix + "/evaluate", json=pair)
    assert response.status_code == 422 and reason in response.text
    assert state() == before and not client.get(prefix + "/evaluations")


def watch_training(monkeypatch):
    """Record the examples a run prepares and check each loss ignores unreviewed pixels."""
    examples, unreviewed = [], []
    prepare, mask_loss = training.prepare, training.mask_loss

    def prepared(*arguments):
        result = prepare(*arguments)
        examples.extend(result)
        return result

    def checked(logits, target, reviewed):
        result = mask_loss(logits, target, reviewed)
        # Whatever the network answers where nobody reviewed, the loss and IoU are the same.
        elsewhere = torch.where(reviewed > 0, logits, 5 - logits)
        for value, other in zip(result, mask_loss(elsewhere, target, reviewed), strict=True):
            assert torch.allclose(value, other)
        unreviewed.append(int((reviewed == 0).sum()))
        return result

    monkeypatch.setattr(training, "prepare", prepared)
    monkeypatch.setattr(training, "mask_loss", checked)
    return examples, unreviewed


def test_accepted_regions_fine_tune_on_reviewed_pixels_of_training_cases_only(
    client, http, tiny, monkeypatch
):
    service, prefix, pid, models = workspace(client, http)
    shades = {}
    for number in range(5):
        mask = np.zeros((16, 16), np.uint8)
        mask[3:6, 4:8] = 1
        # Drawn below the reviewed rows and outside the region: never a training label.
        mask[8:10, 4:8] = 1
        mask[12:15, 12:15] = 1
        pixels = np.full((16, 16, 3), 20 + 10 * number, np.uint8)
        pixels[mask == 1] = 200
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, format="PNG")
        response = http.post(
            prefix + "/assets/upload",
            params={"name": f"slide-{number}.png", "group_id": f"slide-{number}"},
            content=stream.getvalue(),
        )
        assert response.status_code == 201, response.text
        shades[response.json()["id"]] = 20 + 10 * number
        client.post(
            f"/api/assets/{response.json()['id']}/review",
            {
                "base_revision": 0,
                "regions": [REGION],
                "covered_labels": [0, 1],
                "mask": mask.tolist(),
            },
        )
    units = client.get(prefix + "/review-units")
    assert len(units) == 5
    for unit in units[:4]:
        client.post(
            f"/api/review-units/{unit['id']}/decision",
            {"base_revision": unit["revision"], "verdict": "accepted"},
        )
    learner = sam_learner(client, prefix, models["sam2"], name="Region prompts", labels=(0, 1))
    examples, unreviewed = watch_training(monkeypatch)
    model, report = start(client, prefix, learner, models["sam2"]["id"], validation_percentage=25)

    # Three accepted regions train, one is held out, and the pending one is in neither.
    pending = units[4]["asset_id"]
    held_out = report["validation_assets"]
    assert len(held_out) == 1 and len(model["training_assets"]) == 3
    assert not {pending, *held_out} & set(model["training_assets"])
    assert report["prompt_protocol"] == PROMPT_PROTOCOL and report["error"] is None
    snapshot = service.store.get(Snapshot, model["snapshot_id"])
    assert all(sample.image_region and sample.unit_id for sample in snapshot.samples)
    # The trainer saw the three training crops and nothing of the other two images.
    assert len(examples) == 3
    assert {int(example.image[0, 0, 0]) for example in examples} == {
        shades[asset] for asset in model["training_assets"]
    }
    for example in examples:
        assert example.image.shape == (8, 8, 3) and example.codes.shape == (8, 8)
        assert (example.codes[5:] == training.UNREVIEWED).all()
        assert set(np.unique(example.codes[:5])) == {0, 1}
        assert (example.codes[1:4, 2:6] == 1).all() and (example.codes == 1).sum() == 12
    # Every loss was computed with the 24 unreviewed pixels of its crop left out.
    assert unreviewed and set(unreviewed) == {24}


def test_accepted_frame_ranges_fine_tune_on_their_reviewed_frames(
    client, http, tiny, video, monkeypatch
):
    service = http.app.state.services
    service.presets.enabled = True
    service.presets.ensure(video["project_id"])
    prefix = "/api/projects/" + video["project_id"]
    base = next(m for m in client.get(prefix + "/models") if m["preset"] == "sam2")
    square = [5, 5, 20, 5, 20, 20, 5, 20]
    document = {
        "tracks": [
            {
                "id": "tool",
                "label_id": 1,
                "keyframes": [{"frame": n, "points": square} for n in range(2)]
                + [{"frame": 2, "points": square, "outside": True}],
            }
        ]
    }
    client.post(f"/api/videos/{video['id']}/review", {"base_revision": 0, "document": document})
    (unit,) = client.get(prefix + "/review-units")
    client.post(
        f"/api/review-units/{unit['id']}/decision",
        {"base_revision": unit["revision"], "verdict": "accepted"},
    )
    learner = sam_learner(client, prefix, base, name="Tool prompts", labels=(0, 1))
    examples, unreviewed = watch_training(monkeypatch)
    model, report = start(client, prefix, learner, base["id"], validation_percentage=0)
    assert model["training_assets"] == [video["id"]] and report["metrics"] is None
    snapshot = service.store.get(Snapshot, model["snapshot_id"])
    # Only the two frames of the accepted range are examples; the other four are not.
    assert [sample.video_frame.index for sample in snapshot.samples] == [0, 1]
    assert len(examples) == 2 and unreviewed
    for example in examples:
        assert example.image.shape == (video["height"], video["width"], 3)
        assert example.codes[10, 10] == 1 and example.codes[0, 0] == 0
        assert not (example.codes[30:] == 1).any()


def test_volume_scoring_prompts_each_slice_that_holds_the_structure(client, http, monkeypatch):
    service, prefix, pid, models = workspace(client, http)
    image, reference = volumes(1)[0]
    reference = reference.astype(np.int16)
    reference[4:8, 4:10, 3] = 2
    reference[:, :, 5] = IGNORE_LABEL
    provider = Boxes()
    monkeypatch.setattr(service.models, "spatial_provider", lambda model: provider)
    medical = service.models.get(pid, models["medsam2"]["id"])
    seen = []
    predicted = service.scorer._prompted(
        medical, image, reference, [1, 2], None, lambda: seen.append(1)
    )
    assert predicted.shape == reference.shape and predicted.dtype == np.uint8
    # Slices 2 to 4 hold label 1, slice 3 also holds label 2; slices 0, 1 and 5 get no prompt.
    assert sorted((call[1], call[3][0][0], call[3][1][1]) for call in provider.calls) == [
        (1, 6.0, 19.0),
        (1, 6.0, 19.0),
        (1, 6.0, 19.0),
        (2, 4.0, 9.0),
    ]
    assert all(
        call[2] == (24, 28, 1) and call[4] is None and not call[5] for call in provider.calls
    )
    assert not predicted[:, :, [0, 1, 5]].any() and len(seen) == 6
    # Where the two boxes overlap, the lower label keeps the pixel.
    assert (predicted[6:8, 8:10, 3] == 1).all() and (predicted[4:6, 4:10, 3] == 2).all()
    np.testing.assert_array_equal(predicted[:, :, 2] == 1, reference[:, :, 2] == 1)

    # Both models see the same display window: the volume's percentiles, or a fixed one.
    shown = []

    class Recorder(Boxes):
        def predict_prompted(self, image, *rest):
            shown.append(image.copy())
            return super().predict_prompted(image, *rest)

    monkeypatch.setattr(service.models, "spatial_provider", lambda model: Recorder())
    service.scorer._prompted(medical, image, reference, [1], None, lambda: None)
    low, high = np.percentile(image, [0.5, 99.5])
    np.testing.assert_allclose(
        shown[0], np.clip((image[:, :, 2] - low) / (high - low), 0, 1), rtol=1e-5
    )
    shown.clear()
    service.scorer._prompted(medical, image, reference, [1], [-900.0, 100.0], lambda: None)
    np.testing.assert_allclose(shown[0], np.clip((image[:, :, 2] + 900) / 1000, 0, 1), rtol=1e-5)
    with pytest.raises(DomainError, match="reads medical volumes"):
        service.scorer._prompted(
            medical, squares(1)[0][0], squares(1)[0][1], [1], None, lambda: None
        )

    class Wrong(Boxes):
        def predict_prompted(self, image, label, *rest):
            return Prediction(np.full(image.shape[:-1], label + 1, np.uint8))

    monkeypatch.setattr(service.models, "spatial_provider", lambda model: Wrong())
    with pytest.raises(DomainError, match="invalid geometry or labels"):
        service.scorer._prompted(medical, image, reference, [1], None, lambda: None)


def test_video_range_names_the_base_model_for_a_fine_tuned_version(client, http, monkeypatch):
    service, prefix, pid, models = workspace(client, http)
    tuned = ModelRecord(
        project_id=pid, name="Tuned tools", provider="sam2", label_ids=[0, 1], state_key="k"
    )
    with service.store.transaction() as session:
        session.insert(tuned)

    class Clip:
        id, project_id, height, width = "v", pid, 40, 60

    monkeypatch.setattr(service.video_tracking, "validate", lambda *_: Clip())
    submitted = []
    monkeypatch.setattr(service.jobs, "submit", lambda *a, **k: submitted.append(a) or "job")
    request = VideoInteractiveRequest(
        base_revision=0,
        editor_id="e",
        model_id=tuned.id,
        label_id=1,
        frame=0,
        frame_count=12,
        spatial_prompt=SpatialPrompt(box=[[2, 2], [20, 30]]),
        draft_signature="0" * 64,
    )
    with pytest.raises(DomainError, match="Tuned tools is a fine-tuned version.*Use SAM 2.1"):
        service.video_tracking.interactive("v", request)
    assert not submitted
    # One frame is what a version does; the base still tracks a range.
    assert service.video_tracking.interactive("v", request.model_copy(update={"frame_count": 1}))
    ranged = request.model_copy(update={"model_id": models["sam2"]["id"]})
    assert service.video_tracking.interactive("v", ranged) and len(submitted) == 2


def test_assistant_lists_the_recipe_and_trains_an_existing_setup(client, http, tiny):
    service, prefix, pid, models = workspace(client, http)
    add_cases(client, http, prefix, 0, 4)
    learner = sam_learner(client, prefix, models["sam2"], name="Organ prompts")
    service.assistants.provider.queue = [
        call("load_skill", name="monailabel-workspace"),
        call("inspect_workspace", collection="training_recipes", recipe_id="sam2"),
    ]
    reply = http.post(prefix + "/assistant", json={"message": "How is SAM fine-tuned here?"})
    assert reply.status_code == 200, reply.text
    assert "SAM 2.1 · prompted fine-tuning" in reply.json()["message"]
    service.assistants.provider.queue = [call("start_training", learner_name="Organ prompts")]
    reply = http.post(prefix + "/assistant", json={"message": "Train Organ prompts"})
    assert reply.status_code == 200, reply.text
    result = client.wait(reply.json()["job_id"])
    model = service.models.get(pid, result["model_id"])
    # The automatic mode fine-tunes from the setup's base model.
    assert model.parent_id == models["sam2"]["id"] and model.mode == TrainingMode.FINE_TUNE
    assert model.provider == "sam2" and model.learner_id == learner["id"]


def test_assistant_creates_a_setup_from_the_base_with_the_same_refusals(client, http, tiny):
    service, prefix, pid, models = workspace(client, http)
    add_cases(client, http, prefix, 0, 10)
    planner = service.assistants.provider

    def ask(message, **arguments):
        planner.queue = [
            call("load_skill", name="monailabel-model-training"),
            call("create_learner", **arguments),
        ]
        return http.post(prefix + "/assistant", json={"message": message})

    def setups():
        return {item["name"]: item for item in client.get(prefix + "/learners")}

    # Never from scratch, and never from another model's weights.
    refused = ask(
        "Create a SAM 2.1 model from scratch for spleen",
        recipe="sam2",
        targets=["Spleen"],
        initialization="scratch",
    )
    assert refused.status_code == 422 and "cannot be trained from scratch" in refused.text
    refused = ask(
        "Create a SAM 2.1 model for spleen from MedSAM2",
        recipe="sam2",
        targets=["Spleen"],
        parent_model_id=models["medsam2"]["id"],
    )
    assert refused.status_code == 422 and "requested training recipe" in refused.text
    assert setups() == {}

    # The setup starts from the read-only base, as one made on the Models page does.
    created = ask(
        "Create a SAM 2.1 model Spleen prompts for spleen",
        recipe="sam2",
        name="Spleen prompts",
        targets=["Spleen"],
    )
    assert created.status_code == 200, created.text
    assert "one image or slice" in created.json()["message"] and not created.json()["job_id"]
    setup_ = setups()["Spleen prompts"]
    assert setup_["recipe"] == "sam2" and setup_["label_ids"] == [0, 1]
    assert setup_["initial_model_id"] == models["sam2"]["id"] and not setup_["inherit_targets"]
    assert (
        setup_["config"]
        == client.post(
            prefix + "/learners",
            {
                "name": "From the page",
                "recipe": "sam2",
                "label_ids": [0, 1],
                "initial_model_id": models["sam2"]["id"],
            },
        )["config"]
    )

    # Asked to train now, it fine-tunes from that base on the model's own split.
    started = ask(
        "Create a SAM 2.1 model for liver and train it now with 20% held out",
        recipe="sam2",
        targets=["Liver"],
        start_now=True,
        validation_percentage=20,
    )
    assert started.status_code == 200, started.text
    job = client.get("/api/jobs/" + started.json()["job_id"])
    run = job["request"]
    assert run["name"] == "SAM 2.1 · Liver" and run["label_ids"] == [0, 2]
    assert run["mode"] == "fine_tune" and run["parent_model_id"] == models["sam2"]["id"]
    assert run["config"]["epochs"] * run["config"]["steps_per_epoch"] == 150
    # A run at the default length is stopped here; a cancelled run publishes no version.
    client.post(f"/api/jobs/{job['id']}/cancel", {})
    with pytest.raises(RuntimeError):
        client.wait(job["id"])
    assert not [m for m in client.get(prefix + "/models") if m["learner_id"]]

    # MedSAM2 reads volumes: the setup is kept, and no run is queued on these 2D cases.
    jobs = len(client.get(prefix + "/jobs"))
    flat = ask(
        "Create a MedSAM2 model for spleen and train it now",
        recipe="medsam2",
        name="Spleen slices",
        targets=["Spleen"],
        start_now=True,
    )
    assert flat.status_code == 200, flat.text
    assert VOLUME_TRAINING_ONLY in flat.json()["message"] and not flat.json()["job_id"]
    assert setups()["Spleen slices"]["initial_model_id"] == models["medsam2"]["id"]
    assert len(client.get(prefix + "/jobs")) == jobs


def blobs(count, seed, size=160, contrast=0.07):
    """Low-contrast blobs: the base model's box masks spill past their faint boundary."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(count):
        field = gaussian_filter(rng.standard_normal((size, size)), 14)
        yy, xx = np.mgrid[:size, :size]
        cy, cx = rng.uniform(0.35, 0.65, 2) * size
        radius = rng.uniform(0.16, 0.24) * size
        shape = np.hypot(yy - cy, xx - cx) + 260 * field
        target = shape < radius
        image = gaussian_filter(0.45 + contrast * target, 2)
        image = image + 0.08 * rng.standard_normal(target.shape)
        samples.append((np.clip(image, 0, 1).astype(np.float32), target.astype(np.uint8)))
    return samples


@pytest.mark.skipif(
    os.environ.get("MONAILABEL_TEST_SAM_GPU") != "1", reason="Opt-in SAM fine-tuning GPU check"
)
@pytest.mark.parametrize("provider", ["sam2", "medsam2"])
def test_gpu_fine_tuning_improves_on_the_base_under_box_v1(client, http, provider, device_rule):
    assert torch.cuda.is_available()
    runtime._network.cache_clear()
    runtime._DERIVED.clear()
    service = http.app.state.services
    service.presets.enabled = True
    project = client.post(
        "/api/projects",
        {
            "name": "Faint lesions",
            "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Lesion"}],
        },
    )
    prefix = "/api/projects/" + project["id"]
    base = next(m for m in client.get(prefix + "/models") if m["preset"] == provider)
    volume = MODELS[provider].volume
    cases = 12 if volume else 30
    for number in range(cases):
        if volume:
            planes_ = blobs(8, 100 + number, 128, 0.045)
            image = np.stack([p[0] for p in planes_], axis=-1) * 400 - 200
            mask = np.stack([p[1] for p in planes_], axis=-1)
            content = gzip.compress(nib.Nifti1Image(image.astype(np.float32), np.eye(4)).to_bytes())
            name = f"case-{number}.nii.gz"
        else:
            ((image, mask),) = blobs(1, 100 + number)
            stream = io.BytesIO()
            Image.fromarray(np.rint(image * 255).astype(np.uint8)).save(stream, format="PNG")
            content, name = stream.getvalue(), f"case-{number}.png"
        response = http.post(prefix + "/assets/upload", params={"name": name}, content=content)
        assert response.status_code == 201, response.text
        annotation = client.post(
            f"/api/assets/{response.json()['id']}/review",
            {"base_revision": 0, "covered_labels": [0, 1], "mask": mask.tolist()},
        )
        client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})
    learner = client.post(
        prefix + "/learners",
        {
            "name": "Lesion prompts",
            "recipe": provider,
            "label_ids": [0, 1],
            "initial_model_id": base["id"],
        },
    )
    assert learner["config"]["epochs"] * learner["config"]["steps_per_epoch"] == 150
    job = client.post(
        prefix + f"/learners/{learner['id']}/train",
        {"mode": "fine_tune", "parent_model_id": base["id"], "validation_percentage": 20},
    )
    result = client.wait(job["id"], timeout=1800)
    report = client.get(f"/api/jobs/{job['id']}/training-report")
    assert report["prompt_protocol"] == PROMPT_PROTOCOL and report["error"] is None
    assert report["final_loss"] < report["initial_loss"]
    tuned = service.models.get(project["id"], result["model_id"])
    state = service.artifacts.json(tuned.state_key)
    weights = saved(service.artifacts, state)["weights"]
    reference = runtime.base(provider).state_dict()
    assert set(weights) == {n for n in reference if n.startswith(runtime.TRAINED)}
    assert any(not torch.equal(weights[n], reference[n]) for n in weights)
    evaluation = client.wait(
        client.post(
            prefix + "/evaluate",
            {"candidate_id": tuned.id, "baseline_id": base["id"], "min_dice": 0.5},
        )["id"],
        timeout=1800,
    )
    scores = client.get("/api/evaluations/" + evaluation["evaluation_id"])
    assert scores["prompt_protocol"] == PROMPT_PROTOCOL
    before, after = scores["baseline"]["mean_dice"], scores["candidate"]["mean_dice"]
    print(
        f"\n{MODELS[provider].name} box-v1 mean Dice on {len(set(scores['validation_assets']))} "
        f"held-out cases: base {before:.3f} -> fine-tuned {after:.3f}; "
        f"loss {report['initial_loss']:.3f} -> {report['final_loss']:.3f}"
    )
    assert after == pytest.approx(report["metrics"]["mean_dice"], abs=1e-6)
    assert after > before + 0.02 and scores["eligible_labels"] == [1]
    # The version answers a slice or image and leaves propagation to its base.
    with pytest.raises(DomainError, match=f"Use {MODELS[provider].name} to propagate"):
        SamSegmenter(service.artifacts).predict_prompted(
            np.zeros((8, 8, 4, 1), np.float32),
            1,
            tuned,
            SpatialPrompt(box=[[1, 1, 1], [5, 5, 1]]),
            SliceScope(axis=2, index=1, window=[0, 1]),
            True,
            lambda _: None,
        )
    runtime._network.cache_clear()
    runtime._DERIVED.clear()
