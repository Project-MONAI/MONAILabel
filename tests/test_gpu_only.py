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

"""Every local model runs on the GPU: one refusal without one, and no way to choose the CPU."""

import json

import nibabel as nib
import numpy as np
import pytest
from volume_fixture import reference_mask, small_project

from monailabel.core import gpu
from monailabel.core.errors import DomainError
from monailabel.core.models import Label, Learner, ModelRecord, SpatialPrompt, TrainingMode
from monailabel.core.ports import TrainingVolume, Volume
from monailabel.core.video import TrackKeyframe
from monailabel.server.storage import Artifacts
from monailabel.totalsegmentator.catalog import MODELS as TOTAL_MODELS
from monailabel.totalsegmentator.catalog import targets as total_targets

pytest.importorskip("monailabel.monai")
pytestmark = pytest.mark.filterwarnings(
    "ignore:The cuda.cudart module is deprecated.*:FutureWarning"
)
REFUSAL = "MONAI Label needs an NVIDIA GPU, and PyTorch cannot access one."
# What earlier builds saved with every setup, model, checkpoint and job.
SAVED = ["cpu", "auto", "cuda"]
SPLEEN = Label(id=5, name="Spleen", color="#00ff00")
OVERRIDE = (
    "Only this recipe's run settings can be overridden; architecture and output classes are fixed."
)


def refused(call):
    with pytest.raises(DomainError) as error:
        call()
    assert str(error.value) == REFUSAL


def unreachable(what):
    return lambda *_, **__: pytest.fail(f"{what} before the refusal.")


def cube(shape=(16, 16, 16), label=1):
    mask = np.zeros(shape, np.uint8)
    mask[4:12, 4:12, 4:12] = label
    return Volume(mask.astype(np.float32)[..., None], np.eye(4).tolist()), mask


def test_the_rule_is_the_gpu_and_the_same_sentence_without_one(device_rule, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert gpu.device() == torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    refused(gpu.device)
    assert gpu.NO_GPU == REFUSAL


def test_this_suite_replaces_the_rule_so_it_runs_alike_with_and_without_a_gpu():
    import torch

    assert gpu.device() == torch.device("cpu")


def test_unet_refuses_training_and_inference_before_any_work(tmp_path, no_gpu, monkeypatch):
    from monailabel.monai import runtime

    monkeypatch.setattr(runtime, "network", unreachable("A network was built"))
    monkeypatch.setattr(runtime, "prepare_volume", unreachable("A volume was resampled"))
    artifacts, (volume, mask) = Artifacts(tmp_path), cube()
    volumes = runtime.UNetTrainer({"patch_size": 16, "spacing": 2}, artifacts)
    images = runtime.ImageUNetTrainer({"spatial_dims": 2, "in_channels": 3}, artifacts)
    scratch = ([0, 1], TrainingMode.SCRATCH, None, lambda _: None)
    refused(lambda: volumes.train([(volume.image, mask)], *scratch))
    refused(lambda: volumes.train_volumes([TrainingVolume(volume, mask)], *scratch))
    refused(lambda: images.train([(np.zeros((16, 16, 3), np.float32), mask[0])], *scratch))
    model = ModelRecord(name="U-Net", provider="monai-unet", label_ids=[0, 1])
    segmenter = runtime.UNetSegmenter({"config": {"patch_size": 16, "spacing": 2}}, artifacts)
    refused(lambda: segmenter.predict(volume.image, [], "", model))
    refused(lambda: segmenter.predict_volume(volume, [], "", model))
    refused(lambda: segmenter.regional_entropy(volume.image, volume.affine, model))


def test_vista3d_refuses_before_its_weights_are_fetched(tmp_path, no_gpu, monkeypatch):
    from monailabel.monai import vista_runtime as runtime

    monkeypatch.setattr(runtime, "load_base", unreachable("The base weights were fetched"))
    artifacts, (volume, mask) = Artifacts(tmp_path), cube((32, 32, 32), 5)
    model = ModelRecord(name="VISTA3D", provider="vista3d", read_only=True, label_ids=[0, 5])
    refused(
        lambda: runtime.VistaSegmenter({}, artifacts).predict_volume(volume, [SPLEEN], "", model)
    )
    trainer = runtime.VistaTrainer({"patch_size": 32, "label_mapping": {"5": 3}}, artifacts)
    refused(
        lambda: trainer.train_volumes(
            [TrainingVolume(volume, mask)],
            [0, 5],
            TrainingMode.FINE_TUNE,
            {"format": "vista3d-base-v1"},
            lambda _: None,
        )
    )


@pytest.mark.parametrize("provider", list(TOTAL_MODELS))
def test_totalsegmentator_refuses_before_weights_and_its_worker(
    tmp_path, no_gpu, monkeypatch, provider
):
    import monailabel.totalsegmentator.runtime as runtime

    monkeypatch.setattr(runtime, "pretrained_weights", unreachable("Weights were fetched"))
    monkeypatch.setattr(runtime, "run_worker", unreachable("The worker was started"))
    volume, mask = cube(label=5)
    model = ModelRecord(name=provider, provider=provider, label_ids=[0, 5], read_only=True)
    refused(
        lambda: runtime.TotalSegmenter(provider, {}, None).predict_volume(
            volume, [SPLEEN], "", model
        )
    )
    trainer = runtime.TotalTrainer(
        provider, {"label_mapping": {5: total_targets(provider)["spleen"]}}, None
    )
    refused(
        lambda: trainer.train_volumes(
            [TrainingVolume(volume, mask)],
            [0, 5],
            TrainingMode.FINE_TUNE,
            {"format": f"{provider}-base-v1"},
            lambda _: None,
        )
    )


def test_the_totalsegmentator_worker_states_the_refusal_as_one_line(tmp_path, monkeypatch):
    import monailabel.totalsegmentator.runtime as runtime

    # The worker is its own process: the rule there is the product's, with no GPU to see.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    request = {"operation": "predict", "provider": "totalsegmentator-ct", "base": str(tmp_path)}
    with pytest.raises(DomainError) as error:
        runtime.run_worker(tmp_path, request | {"config": {}}, lambda _: None)
    assert str(error.value) == f"TotalSegmentator worker failed: {REFUSAL}\n"
    assert not (tmp_path / "config").exists()


def test_nnunet_refuses_before_volumes_are_exported(tmp_path, no_gpu, monkeypatch):
    from monailabel.monai import nnunet_runtime as runtime

    monkeypatch.setattr(runtime, "export_dataset", unreachable("Volumes were exported"))
    monkeypatch.setattr(runtime, "restore", unreachable("A checkpoint was restored"))
    monkeypatch.setattr(runtime, "run_worker", unreachable("The worker was started"))
    artifacts, (volume, mask) = Artifacts(tmp_path), cube()
    trainer = runtime.NNUNetTrainer({"modality": "CT"}, artifacts)
    refused(
        lambda: trainer.train_volumes(
            [TrainingVolume(volume, mask)], [0, 1], TrainingMode.SCRATCH, None, lambda _: None
        )
    )
    model = ModelRecord(name="nnU-Net", provider="nnunet-v2", label_ids=[0, 1])
    segmenter = runtime.NNUNetSegmenter({"label_ids": [0, 1]}, artifacts)
    refused(lambda: segmenter.predict_volume(volume, [], "", model))


def test_sam_refuses_prompts_tracking_and_fine_tuning_before_weights(tmp_path, no_gpu, monkeypatch):
    from monailabel.sam import runtime, training, video

    monkeypatch.setattr(runtime, "base", unreachable("The base weights were loaded"))
    monkeypatch.setattr(runtime, "_network", unreachable("A network was built"))
    monkeypatch.setattr(video, "_network", unreachable("A network was built"))
    model = ModelRecord(project_id="p", name="SAM 2.1", provider="sam2", label_ids=[0, 1])
    image = np.zeros((32, 32, 3), np.float32)
    prompt = SpatialPrompt(box=[[2, 2], [20, 20]])
    refused(
        lambda: runtime.SamSegmenter().predict_prompted(
            image, 1, model, prompt, None, False, lambda _: None
        )
    )
    seed = TrackKeyframe(frame=0, box=[0, 10, 12, 18])
    refused(
        lambda: video.SamVideoTracker().track(
            tmp_path / "clip.mp4", 64, 48, seed, 4, lambda _: None
        )
    )
    trainer = training.SamTrainer("sam2", {}, Artifacts(tmp_path))
    refused(
        lambda: trainer.train(
            [(image[..., :1], np.zeros((32, 32), np.int16))],
            [0, 1],
            TrainingMode.FINE_TUNE,
            {"format": "sam2-base-v1"},
            lambda _: None,
        )
    )


@pytest.mark.parametrize("device", SAVED)
def test_saved_settings_that_name_a_device_validate_without_it(http, device):
    from monailabel.monai.config import UNetConfig
    from monailabel.monai.vista_config import VistaConfig
    from monailabel.totalsegmentator.config import TotalConfig

    recipes = http.app.state.services.models.recipes
    for recipe, contract in (
        ("monai-unet", UNetConfig),
        ("vista3d", VistaConfig),
        ("totalsegmentator-ct", TotalConfig),
        ("totalsegmentator-mr", TotalConfig),
    ):
        saved = contract().model_dump(mode="json") | {"device": device, "epochs": 3}
        current = contract(epochs=3).model_dump(mode="json")
        assert "device" not in current
        assert contract.model_validate(saved).model_dump(mode="json") == current
        assert recipes.validate(recipe, saved) == current
        assert "device" not in recipes.catalog[recipe].default_config
        # Any other unknown setting is still refused.
        with pytest.raises(ValueError, match="Extra inputs"):
            contract.model_validate(saved | {"devices": device})
        stored = Learner(
            project_id="p", protocol_version=1, name="Saved", recipe=recipe, config=saved
        )
        assert stored.config == current
        assert (
            Learner.model_validate_json(
                json.dumps(stored.model_dump(mode="json") | {"config": saved})
            ).config
            == current
        )


def rewrite(store, kind, identifier, change):
    """Edit a stored record as an earlier build left it, past this build's contracts."""
    where = " FROM records WHERE kind=? AND id=?"
    with store.transaction() as session:
        (data,) = session.connection.execute("SELECT data" + where, (kind, identifier)).fetchone()
        record = json.loads(data)
        change(record)
        session.connection.execute(
            "UPDATE records SET data=? WHERE kind=? AND id=?",
            (json.dumps(record), kind, identifier),
        )
        return json.loads(
            session.connection.execute("SELECT data" + where, (kind, identifier)).fetchone()[0]
        )


@pytest.fixture
def reviewed(client, http):
    """A project with accepted training and held-out cases, and a small U-Net setup for it."""
    service = http.app.state.services
    prefix = f"/api/projects/{small_project(client)['project_id']}"
    setup = {
        "name": "Small U-Net",
        "recipe": "monai-unet",
        "label_ids": [label["id"] for label in client.get(prefix)["labels"]],
        "config": {"patch_size": 16, "channels": [4, 8, 16, 32], "epochs": 1, "steps_per_epoch": 1},
    }
    assets = client.get(prefix + "/assets")
    for split in ("train", "validation"):
        asset = next(a for a in assets if a["split"] == split)
        mask = reference_mask(asset["id"])
        annotation = client.post(
            f"/api/assets/{asset['id']}/review",
            {"base_revision": 0, "covered_labels": [0, 1, 2], "mask": mask},
        )
        client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})
    return service, prefix, setup, assets


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_a_unet_workspace_saved_with_a_device_lists_trains_continues_and_segments(
    client, reviewed, device
):
    service, prefix, setup, assets = reviewed
    learner = client.post(prefix + "/learners", setup)

    def with_device(record):
        record["config"]["device"] = device

    assert (
        rewrite(service.store, "Learner", learner["id"], with_device)["config"]["device"] == device
    )
    assert client.get(prefix + "/learners") == [learner]
    route = prefix + f"/learners/{learner['id']}/train"
    started = client.post(route, {})
    first = service.store.get(ModelRecord, client.wait(started["id"])["model_id"])
    assert first.config == learner["config"]

    # The run an earlier build left behind: its model, checkpoint record and job name a device.
    state = service.artifacts.json(first.state_key)
    state["config"]["device"] = device

    def saved_model(record):
        record["config"]["device"] = device
        record["state_key"] = service.artifacts.put_json(state)

    def saved_job(record):
        record["request"]["config"]["device"] = device

    assert (
        rewrite(service.store, "ModelRecord", first.id, saved_model)["config"]["device"] == device
    )
    assert rewrite(service.store, "Job", started["id"], saved_job)["request"]["config"]["device"]
    assert first.id in {model["id"] for model in client.get(prefix + "/models")}
    assert started["id"] in {job["id"] for job in client.get(prefix + "/jobs")}
    assert client.get(f"/api/jobs/{started['id']}/training-report")["model_id"] == first.id
    again = client.wait(client.post(route, {"mode": "continue", "parent_model_id": first.id})["id"])
    continued = service.store.get(ModelRecord, again["model_id"])
    assert continued.parent_id == first.id and continued.config == learner["config"]
    resumed = service.artifacts.json(continued.state_key)
    assert resumed["steps"] == 2 and "device" not in resumed["config"]
    pool = next(a for a in assets if a["split"] == "pool")
    output = client.wait(
        client.post(f"/api/assets/{pool['id']}/annotate", {"model_id": first.id})["id"]
    )
    assert client.get(f"/api/proposals/{output['proposal_id']}")["model_ids"] == [first.id]


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_a_vista3d_version_saved_with_a_device_trains_continues_and_segments(
    tmp_path, monkeypatch, device
):
    import torch

    from monailabel.monai import vista_runtime as runtime

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Conv3d(1, 1, 1)

        def set_auto_grad(self, **kwargs):
            pass

        def forward(self, x, class_vector, transpose=False):
            return self.layer(x).repeat(len(class_vector), 1, 1, 1, 1)

    monkeypatch.setattr(runtime, "vista3d132", Network)
    monkeypatch.setattr(runtime, "load_base", lambda net: None)
    artifacts, (volume, mask) = Artifacts(tmp_path), cube((32, 32, 32), 5)
    saved = {"device": device, "patch_size": 32, "epochs": 1, "steps_per_epoch": 1}
    saved["label_mapping"] = {"5": 3}
    sample = [TrainingVolume(volume, mask)]
    state = runtime.VistaTrainer(saved, artifacts).train_volumes(
        sample, [0, 5], TrainingMode.FINE_TUNE, {"format": "vista3d-base-v1"}, lambda _: None
    )
    assert "device" not in state["config"]
    earlier = state | {"config": state["config"] | {"device": device}}
    continued = runtime.VistaTrainer(saved, artifacts).train_volumes(
        sample, [0, 5], TrainingMode.CONTINUE, earlier, lambda _: None
    )
    assert continued["steps"] == 2 and "device" not in continued["config"]
    model = ModelRecord(name="Spleen", provider="vista3d", label_ids=[0, 5], config=saved)
    result = runtime.VistaSegmenter(earlier, artifacts).predict_volume(volume, [SPLEEN], "", model)
    assert result.mask.shape == mask.shape and set(np.unique(result.mask)) <= {0, 5}


@pytest.mark.parametrize("device", ["cpu", "auto"])
@pytest.mark.parametrize("provider", list(TOTAL_MODELS))
def test_a_totalsegmentator_version_saved_with_a_device_trains_continues_and_segments(
    tmp_path, monkeypatch, provider, device
):
    import monailabel.totalsegmentator.runtime as runtime

    spleen = total_targets(provider)["spleen"]
    requests = []

    def worker(directory, request, progress):
        requests.append(request)
        if request["operation"] == "train":
            (directory / "trained.pt").write_bytes(b"weights")
        else:
            source = nib.load(directory / "image.nii.gz")
            found = np.full(source.shape, spleen, np.uint8)
            nib.save(nib.Nifti1Image(found, source.affine), directory / "mask.nii.gz")

    monkeypatch.setattr(runtime, "pretrained_weights", lambda *_: tmp_path)
    monkeypatch.setattr(runtime, "run_worker", worker)
    artifacts, (volume, mask) = Artifacts(tmp_path / "artifacts"), cube(label=5)
    saved = {"device": device, "epochs": 1, "steps_per_epoch": 1, "label_mapping": {"5": spleen}}
    sample = [TrainingVolume(volume, mask)]
    state = runtime.TotalTrainer(provider, saved, artifacts).train_volumes(
        sample, [0, 5], TrainingMode.FINE_TUNE, {"format": f"{provider}-base-v1"}, lambda _: None
    )
    earlier = state | {"config": state["config"] | {"device": device}}
    continued = runtime.TotalTrainer(provider, saved, artifacts).train_volumes(
        sample, [0, 5], TrainingMode.CONTINUE, earlier, lambda _: None
    )
    model = ModelRecord(name="Spleen", provider=provider, label_ids=[0, 5], config=saved)
    result = runtime.TotalSegmenter(provider, earlier, artifacts).predict_volume(
        volume, [SPLEEN], "", model
    )
    assert np.all(result.mask == 5)
    assert [request["operation"] for request in requests] == ["train", "train", "predict"]
    # The worker is told no device: it has one rule.
    assert all("device" not in request["config"] for request in requests)
    assert "device" not in state["config"] and "device" not in continued["config"]


def test_a_request_cannot_name_a_device(client, http, reviewed):
    _, prefix, setup, _ = reviewed
    for device in SAVED:
        named = setup | {"config": setup["config"] | {"device": device}}
        response = http.post(prefix + "/learners", json=named)
        assert response.status_code == 422
        assert response.json()["detail"] == "Models run on the GPU. Remove the device setting."
    assert client.get(prefix + "/learners") == []
    learner = client.post(prefix + "/learners", setup)
    assert "device" not in learner["config"]
    route = prefix + f"/learners/{learner['id']}"
    for device in SAVED:
        override = {"config": {"device": device}}
        response = http.post(route + "/train", json=override)
        assert response.status_code == 422
        assert response.json()["detail"] == OVERRIDE
        preview = client.post(route + "/readiness", override)
        assert not preview["ready"] and preview["blocker"] == OVERRIDE
        snapshot = client.post(prefix + "/snapshots")
        direct = {
            "snapshot_id": snapshot["id"],
            "recipe": "monai-unet",
            "learner_id": learner["id"],
            "config": learner["config"] | {"device": device},
        }
        response = http.post(prefix + "/train", json=direct)
        assert response.status_code == 422
        assert response.json()["detail"] == "Models run on the GPU. Remove the device setting."
    assert not [job for job in client.get(prefix + "/jobs") if job["kind"] == "train"]
    for recipe in client.get(prefix + "/recipes"):
        assert "device" not in recipe["default_config"], recipe["id"]
