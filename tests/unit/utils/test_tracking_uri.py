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

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from monailabel.app import app
from monailabel.config import settings
from monailabel.endpoints import train
from monailabel.tasks.train.basic_train import BasicTrainTask
from monailabel.utils.others.generic import UnsafeConfigValueError, path_to_sqlite_uri


class TestTrainingTrackingPolicy(unittest.TestCase):
    @patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", False)
    @patch.object(train, "app_instance")
    @patch.object(train.AsyncTask, "run", return_value=({"queued": True}, None))
    def test_overrides_rejected_before_queueing_any_training(self, run, instance):
        instance.return_value.info.return_value = {"trainers": ["first", "second"]}
        client = TestClient(app)
        self.addCleanup(client.close)
        for value in ("https://other.example.org", ["untrusted"], {}):
            fields = {"tracking_uri": value}
            for url, body in (("/train/first", fields), ("/train/", fields), ("/train/", {"second": fields})):
                with self.subTest(url=url, body=body):
                    self.assertEqual(client.post(url, json=body).status_code, 400)
        run.assert_not_called()
        for value in ("", None):
            self.assertEqual(client.post("/train/first", json={"tracking_uri": value}).status_code, 200)
        self.assertEqual(run.call_count, 2)

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        stub = type("Stub", (BasicTrainTask,), {m: lambda *args: None for m in BasicTrainTask.__abstractmethods__})
        self.task = stub(directory, tracking_uri="https://tracking.example.org")

    def _training_context(self):
        request = dict(self.task.config(), device="cpu", multi_gpu=False, run_id="test", tracking="mlflow")
        # Stop once the context is ready, before invoking any model or tracking client.
        with patch.object(self.task, "partition_datalist", side_effect=StopIteration) as partition:
            with self.assertRaises(StopIteration):
                self.task.train(0, 1, request, [])
        return partition.call_args.args[0]

    @patch.object(settings, "MONAI_LABEL_TRACKING_ENABLED", True)
    def test_basic_training_keeps_tracking_destination_private(self):
        self.assertNotIn("tracking_uri", self.task.info()["config"])
        with self.assertRaises(UnsafeConfigValueError):
            self.task({"tracking_uri": "https://other.example.org"}, MagicMock())
        context = self._training_context()
        self.assertEqual(context.tracking, "mlflow")
        self.assertEqual(context.tracking_uri, "https://tracking.example.org")
        self.task._tracking_uri = ""
        context = self._training_context()
        self.assertEqual(context.tracking_uri, path_to_sqlite_uri(os.path.join(context.output_dir, "mlruns.db")))

    @patch.object(settings, "MONAI_LABEL_TRACKING_ENABLED", False)
    def test_basic_training_cannot_reenable_disabled_tracking(self):
        self.assertIsNone(self._training_context().tracking)


class TestDefaultTrackingUri(unittest.TestCase):
    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_tracking_"))

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    def test_path_to_sqlite_uri(self):
        self.assertEqual(path_to_sqlite_uri("/data/model/mlruns.db"), "sqlite:////data/model/mlruns.db")
        relative = path_to_sqlite_uri("mlruns.db")
        self.assertTrue(relative.startswith("sqlite:///"))
        self.assertTrue(relative.endswith("/mlruns.db"))

    def test_default_uri_is_accepted_by_the_installed_mlflow_handler(self):
        """The default tracking URI must work with the MONAI/MLflow versions a fresh install resolves to."""
        from monai.handlers import MLFlowHandler

        uri = path_to_sqlite_uri(os.path.join(self.base, "output", "mlruns.db"))
        os.makedirs(os.path.join(self.base, "output"))
        handler = MLFlowHandler(tracking_uri=uri, experiment_name="monailabel_test", close_on_complete=True)
        self.assertEqual(handler.tracking_uri, uri)


if __name__ == "__main__":
    unittest.main()
