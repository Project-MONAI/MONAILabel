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

import io
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import BackgroundTasks, HTTPException, UploadFile

from monailabel.endpoints import batch_infer, datastore, infer, train, wsi_infer
from monailabel.interfaces.app import MONAILabelApp
from monailabel.interfaces.datastore import DatastoreUser, current_user
from monailabel.interfaces.exception import ImageNotFoundException
from monailabel.interfaces.tasks.batch_infer import BatchInferTask
from monailabel.interfaces.utils import app as worker
from monailabel.utils.async_tasks import utils as task_utils


class TestRequestInputs(unittest.TestCase):
    def setUp(self):
        self.app = MONAILabelApp.__new__(MONAILabelApp)
        self.app._infers_threadpool = None
        self.task = MagicMock(return_value=(None, {}))
        self.task.config.return_value = {}
        self.app._infers = {"example": self.task}
        self.app.info = MagicMock(return_value={})
        self.ds = MagicMock()
        self.app.datastore = MagicMock(return_value=self.ds)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name, "case.nii.gz")
        self.path.write_bytes(b"example")
        self.ds.get_image_uri.return_value = str(self.path)
        for module in (infer, wsi_infer):
            patcher = patch.object(module, "app_instance", return_value=self.app)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _infer(self, image, params=None, wsi=False):
        if wsi:
            return wsi_infer.run_wsi_inference(
                BackgroundTasks(), "example", image=image, wsi=wsi_infer.WSIInput(params=params or {})
            )
        return infer.run_inference(
            BackgroundTasks(), "example", image=image, file=None, label=None, params=json.dumps(params or {})
        )

    def test_http_inputs_are_datastore_ids_even_when_a_file_exists(self):
        self.ds.get_image_uri.return_value = ""
        for wsi in (False, True):
            with self.subTest(wsi=wsi), self.assertRaises(ImageNotFoundException):
                self._infer(str(self.path), wsi=wsi)
            self.ds.get_image_uri.assert_called_with(str(self.path))
        self.task.assert_not_called()

    def test_datastore_lookup_and_slicer_label_name(self):
        self._infer("case", {"label": "liver/segment: 1"})
        args = self.task.call_args.args[0]
        self.assertEqual(args["image"], str(self.path))
        self.assertEqual(args["label_name"], "liver/segment: 1")
        self.assertNotIn("label", args)

    def test_class_names_do_not_become_local_label_files(self):
        for wsi in (False, True):
            self._infer("case", {"label": "example.nii"}, wsi)
            args = self.task.call_args.args[0]
            self.assertEqual(args["label_name"], "example.nii")
            self.assertNotIn("label", args)

    def test_multipart_label_is_the_only_label_file(self):
        upload = UploadFile(io.BytesIO(b"annotation"), filename="mask.nii.gz")
        infer.run_inference(
            BackgroundTasks(), "example", image="case", params='{"label": "spleen"}', file=None, label=upload
        )
        args = self.task.call_args.args[0]
        self.addCleanup(os.unlink, args["label"])
        self.assertEqual(Path(args["label"]).read_bytes(), b"annotation")
        self.assertEqual(args["label_name"], "spleen")

    def test_local_python_calls_and_uploads_can_still_use_files(self):
        self.app.infer({"model": "example", "image": str(self.path)})
        self.assertEqual(self.task.call_args.args[0]["image"], str(self.path))
        tasks = BackgroundTasks()
        upload = UploadFile(io.BytesIO(b"example"), filename="case.nii.gz")
        infer.run_inference(tasks, "example", params="{}", file=upload, label=None)
        saved = self.task.call_args.args[0]["image"]
        self.addCleanup(os.unlink, saved)
        self.assertEqual(Path(saved).read_bytes(), b"example")
        self.ds.get_image_uri.assert_not_called()

    def test_params_cannot_replace_the_input(self):
        for param in (
            {"image": "other"},
            {"session": {}},
            {"label": ["example.nii"]},
            {"label_tag": "a/b"},
        ):
            for wsi in (False, True):
                with self.subTest(params=param, wsi=wsi), self.assertRaises(HTTPException) as ctx:
                    self._infer("case", param, wsi)
                self.assertEqual(ctx.exception.status_code, 400)
            with self.assertRaises(HTTPException):
                batch_infer.run("example", params=param)
        self.task.assert_not_called()

    def test_parallel_batch_keeps_the_caller_identity(self):
        user = DatastoreUser("batch-owner", True)
        token = current_user.set(user)
        try:
            request = {"images": ["first", "second"], "multi_gpu": False, "device": "cpu", "max_workers": 2}
            result = BatchInferTask()(request, self.ds, lambda *_: {"user": current_user.get()})
            self.assertEqual([v["user"] for v in result.values()], [user, user])
        finally:
            current_user.reset(token)

    def test_background_batch_identity_is_separate_from_task_parameters(self):
        owner = DatastoreUser("original author", True)
        method = "batch_infer"
        process = MagicMock(returncode=0)
        process.poll.return_value = 0
        request = {"batch_user": "untrusted", "model": "example"}
        with (
            patch.dict(task_utils.background_processes, {method: {}}),
            patch.dict(task_utils.background_tasks, {method: []}),
            patch.dict(task_utils.background_executors),
            patch.object(task_utils.subprocess, "Popen", return_value=process) as start,
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            task_utils.background_executors[method] = executor
            token = current_user.set(owner)
            try:
                status = task_utils.run_background_task(request, method)
            finally:
                current_user.reset(token)
        self.assertNotIn(owner.username, str(status))
        cmd = start.call_args.args[0]
        seen = []
        with patch.object(sys, "argv", cmd[2:]), patch.object(worker, "app_instance") as application:
            application.return_value.batch_infer.side_effect = lambda _: seen.append(current_user.get())
            worker.run_main()
        self.assertEqual(seen, [owner])
        self.assertIsNone(current_user.get())

    def test_batch_uses_the_datastore_for_each_id(self):
        self.ds.get_image_uri.return_value = ""
        request = {"images": [str(self.path)], "model": "example", "multi_gpu": False, "device": "cpu"}
        with self.assertRaises(ImageNotFoundException):
            BatchInferTask()(request, self.ds, self.app.infer)
        self.task.assert_not_called()

    def test_bad_label_tag_rejected_before_upload(self):
        with self.assertRaises(HTTPException) as exc:
            datastore.save_label(BackgroundTasks(), "case", tag="nested/tag")
        self.assertEqual(exc.exception.status_code, 400)

    @patch.object(train.AsyncTask, "run", return_value=({"queued": True}, None))
    @patch.object(train, "app_instance")
    def test_external_datasets_are_reserved_for_server_configuration(self, app, run):
        app.return_value.info.return_value = {"trainers": ["one", "two"]}
        for key in ("train_ds", "val_ds"):
            for value in ("examples.json", [{"image": "example.nii"}]):
                for call, params in (
                    (train.run, {key: value}),
                    (train.run, {"two": {key: value}}),
                    (lambda p: train.run_model("one", p), {key: value}),
                ):
                    with self.assertRaises(HTTPException) as exc:
                        call(params)
                    self.assertEqual(exc.exception.status_code, 400)
        run.assert_not_called()
        self.assertEqual(train.run_model("one", {"val_split": 0.3}), {"queued": True})
        run.assert_called_once()
