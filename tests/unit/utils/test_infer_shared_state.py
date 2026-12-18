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

import importlib.util
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
from monai.transforms import Resized

from monailabel.interfaces.tasks.infer_v2 import InferType
from monailabel.tasks.infer.basic_infer import BasicInferTask
from monailabel.tasks.scoring.epistemic import EpistemicScoring

BASE_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))


class _Task(BasicInferTask):
    def pre_transforms(self, data=None):
        return []

    def post_transforms(self, data=None):
        return []


class TestCheckpointCache(unittest.TestCase):
    """The network kept for a device is the one of the checkpoint file that the request selected."""

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_models_"))
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)

    def _checkpoint(self, name, value, mtime):
        network = torch.nn.Linear(1, 1)
        torch.nn.init.constant_(network.weight, value)
        torch.nn.init.constant_(network.bias, 0.0)
        path = os.path.join(self.base, name)
        torch.save(network.state_dict(), path)
        os.utime(path, (mtime, mtime))
        return path

    @staticmethod
    def _weight(network):
        return float(network.weight.detach().flatten()[0])

    def test_checkpoint_loaders_explicitly_request_weights(self):
        path = self._checkpoint("model.pt", 1.0, 1_700_000_000)
        network = torch.nn.Linear(1, 1)
        task = _Task(
            path=path, network=network, type=InferType.SEGMENTATION, labels=None, dimension=3, description="test"
        )
        with patch.object(torch, "load", wraps=torch.load) as load:
            task._get_network("cpu", {})
            EpistemicScoring(path)._load_model(path, network)
        self.assertEqual(load.call_count, 2)
        for call in load.call_args_list:
            self.assertIs(call.kwargs.get("weights_only"), True)

    def test_another_checkpoint_with_the_same_timestamp_is_loaded(self):
        default = self._checkpoint("model.pt", 1.0, 1_700_000_000)
        self._checkpoint("other.pt", 2.0, 1_700_000_000)  # same modification time
        task = _Task(
            path=default,
            network=torch.nn.Linear(1, 1),
            type=InferType.SEGMENTATION,
            labels=None,
            dimension=3,
            description="test",
            config={"model_filename": ["model.pt", "other.pt"]},
        )

        first = task._get_network("cpu", {"model_filename": "model.pt"})
        self.assertEqual(self._weight(first), 1.0)
        other = task._get_network("cpu", {"model_filename": "other.pt"})
        self.assertEqual(self._weight(other), 2.0)
        self.assertEqual(self._weight(task._get_network("cpu", {"model_filename": "model.pt"})), 1.0)

        # the same file is still served from the cache
        again = task._get_network("cpu", {"model_filename": "model.pt"})
        self.assertIs(again, task._get_network("cpu", {"model_filename": "model.pt"}))


class TestDeepgrowPipelineState(unittest.TestCase):
    """The resize depth of the deepgrow pipeline belongs to a request, not to the shared task object."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(BASE_DIR, "sample-apps", "radiology", "lib", "infers", "deepgrow_pipeline.py")
        spec = importlib.util.spec_from_file_location("deepgrow_pipeline_under_test", path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_deepgrow_"))
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)

    @staticmethod
    def _resize_size(transforms):
        resized = [t for t in transforms if isinstance(t, Resized)][0]
        return tuple(resized.resizer.spatial_size)

    def _label(self, depth):
        data = np.zeros((16, 16, depth), dtype=np.uint8)
        data[4:10, 4:10, :] = 1
        path = os.path.join(self.base, f"label_{depth}.nii.gz")
        nib.save(nib.Nifti1Image(data, np.eye(4)), path)
        return path

    def test_resize_depth_is_taken_from_the_request(self):
        task = self.module.InferDeepgrowPipeline(path=None, model_3d=None)
        self.assertEqual(self._resize_size(task.pre_transforms()), (256, 256))
        self.assertEqual(self._resize_size(task.pre_transforms({"model_size": (7, 256, 256)})), (7, 256, 256))
        self.assertEqual(self._resize_size(task.pre_transforms({"model_size": (3, 256, 256)})), (3, 256, 256))
        self.assertEqual(self._resize_size(task.pre_transforms({})), (256, 256))

    def test_a_request_does_not_change_the_shared_task(self):
        seen = []

        def second_stage(_self, request):
            seen.append(tuple(request["model_size"]))
            return "", {}

        for depth in (5, 9):
            label = self._label(depth)
            task = self.module.InferDeepgrowPipeline(path=None, model_3d=lambda request, f=label: (f, {}))
            with patch.object(BasicInferTask, "__call__", second_stage):
                task({"image": "image.nii.gz", "foreground": []})
            self.assertEqual(task.model_size, (256, 256))  # as constructed
        self.assertEqual(seen, [(5, 256, 256), (9, 256, 256)])

        # one task object, two images: each request carries its own depth
        task = self.module.InferDeepgrowPipeline(path=None, model_3d=None)
        seen.clear()
        for depth in (4, 6):
            task.model_3d = lambda request, f=self._label(depth): (f, {})
            with patch.object(BasicInferTask, "__call__", second_stage):
                task({"image": "image.nii.gz", "foreground": []})
        self.assertEqual(seen, [(4, 256, 256), (6, 256, 256)])
        self.assertEqual(task.model_size, (256, 256))


if __name__ == "__main__":
    unittest.main()
