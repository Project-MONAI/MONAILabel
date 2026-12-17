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

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from monailabel.app import app
from monailabel.config import settings
from monailabel.datastore.local import LocalDatastore
from monailabel.endpoints import datastore, infer
from monailabel.endpoints.user.auth import User, get_current_user
from monailabel.interfaces.app import MONAILabelApp
from monailabel.main import Main


class TestServerBinding(unittest.TestCase):
    def test_bind_defaults_and_explicit_override(self):
        for auth, expected in ((False, "127.0.0.1"), (True, "0.0.0.0")):
            with patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", auth):
                parser = Main().args_parser()
                self.assertEqual(parser.parse_args(["start_server"]).host, expected)
                args = parser.parse_args(["start_server", "--host", "::1"])
                self.assertEqual(args.host, "::1")


class TestDatastorePermissions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "case.nii.gz"
        self.image.write_bytes(b"study")
        self.ds = LocalDatastore(tmp.name)
        self.instance = MONAILabelApp.__new__(MONAILabelApp)
        self.instance.datastore = MagicMock(return_value=self.ds)
        self.instance.on_save_label = MagicMock(return_value={})
        self.instance.info = MagicMock(return_value={})
        self.as_user("alice")
        for patcher in (
            patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", True),
            patch.dict(app.dependency_overrides, {get_current_user: lambda: self.user}),
            patch.object(datastore, "app_instance", return_value=self.instance),
            patch.object(infer, "app_instance", return_value=self.instance),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def as_user(self, name, admin=False, annotate=True):
        roles = [settings.MONAI_LABEL_AUTH_ROLE_USER]
        if annotate:
            roles.append(settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR)
        if admin:
            roles.append(settings.MONAI_LABEL_AUTH_ROLE_ADMIN)
        self.user = User(username=name, roles=roles)

    def save(self, tag="final", content=b"original", filename="label.nii.gz"):
        return self.client.put(
            "/datastore/label",
            params={"image": "case", "tag": tag},
            files={"label": (filename, content)},
            data={"params": json.dumps({"owner": "bob", "user": "bob"})},
        ).status_code

    def test_shared_read_and_author_only_changes(self):
        self.assertEqual(self.save(), 200)
        self.assertEqual(self.save(content=b"revision"), 200)
        self.as_user("bob")
        query = "?label=case&tag=final"
        self.assertEqual(self.client.get("/datastore/label" + query).content, b"revision")
        self.assertEqual(self.save(), 403)
        self.assertEqual(self.save(filename="new.nrrd"), 403)
        for endpoint in ("label/info", "updatelabelinfo"):
            self.assertEqual(self.client.put("/datastore/" + endpoint + query, data={"info": "{}"}).status_code, 403)
        self.assertEqual(self.save(tag="review"), 200)
        self.as_user("admin", admin=True)
        self.assertEqual(self.save(), 200)
        self.as_user("alice")
        self.assertEqual(self.save(), 200)
        self.assertEqual(self.client.put("/datastore/label/info" + query, data={"info": "{}"}).status_code, 200)

    def test_unverified_legacy_owner_requires_admin(self):
        self.ds.save_label("case", str(self.image), "final", {"user": "alice"})
        self.assertEqual(self.save(), 403)
        self.as_user("admin", admin=True)
        self.assertEqual(self.save(), 200)
        self.as_user("alice")
        self.assertEqual(self.save(), 403)

    def test_stale_worker_cannot_bypass_first_save(self):
        other = LocalDatastore(str(self.root))
        self.assertEqual(self.save(), 200)
        self.instance.datastore.return_value = other
        self.as_user("bob")
        self.assertEqual(self.save(), 403)
        self.assertEqual(other.get_label("case", "final").read(), b"original")

    def test_image_replacement_preserves_labels(self):
        self.assertEqual(self.save(), 200)
        self.as_user("bob")
        upload = {"file": ("case.nii.gz", b"replacement")}
        self.assertEqual(self.client.put("/datastore/image", files=upload).status_code, 403)
        self.assertEqual(self.image.read_bytes(), b"study")
        self.as_user("admin", admin=True)
        self.assertEqual(self.client.put("/datastore/image", files=upload).status_code, 200)
        self.assertEqual(self.ds.get_label("case", "final").read(), b"original")

    def test_inference_uses_the_same_author_check(self):
        self.assertEqual(self.save(), 200)
        self.as_user("bob")
        task = MagicMock(return_value=(str(self.image), {}))
        task.config.return_value = {}
        self.instance._infers = {"example": task}
        self.instance._infers_threadpool = None
        response = self.client.post(
            "/infer/example?image=case", data={"params": json.dumps({"save_label": True, "label_tag": "final"})}
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.ds.get_label("case", "final").read(), b"original")

    def test_download_role_and_invalid_upload(self):
        self.assertEqual(self.save(filename="label.unsupported"), 400)
        self.assertEqual(self.save(), 200)
        self.assertEqual(self.client.get("/datastore/dataset?limit_cases=0").status_code, 422)
        self.as_user("viewer", annotate=False)
        self.assertEqual(self.client.get("/datastore/dataset").status_code, 403)
        self.assertEqual(self.save(), 403)

    def test_label_replacement_cannot_change_another_records_file(self):
        self.ds.add_image("case.review", str(self.image), {})
        self.assertEqual(self.save(), 200)
        self.as_user("bob")
        response = self.client.put("/datastore/label?image=case.review", files={"label": ("mask.json", b"review")})
        self.assertEqual(response.status_code, 200)
        self.as_user("alice")
        self.assertEqual(self.save(filename="mask.review.json"), 403)
        self.assertEqual(self.ds.get_label("case.review", "final").read(), b"review")
        self.assertEqual(self.ds.get_label("case", "final").read(), b"original")

    def test_empty_tag_and_null_metadata_use_defaults(self):
        url = "/datastore/label?image=case&tag="
        files = {"label": ("label.nii.gz", b"label")}
        for invalid in ("[]", "1", "invalid"):
            self.assertEqual(self.client.put(url, data={"params": invalid}, files=files).status_code, 400)
        self.assertEqual(self.client.put(url, data={"params": "null"}, files=files).status_code, 200)
        self.assertEqual(self.ds.get_label_info("case", "final")["user"], "alice")
        self.as_user("bob")
        self.assertEqual(self.save(), 403)

    def test_local_mode_preserves_shared_edits(self):
        with patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", False):
            self.assertEqual(self.save(), 200)
            self.as_user("other")
            self.assertEqual(self.save(), 200)
