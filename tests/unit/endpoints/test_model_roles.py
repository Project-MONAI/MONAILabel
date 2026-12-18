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

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from monailabel.app import app
from monailabel.config import settings
from monailabel.endpoints import model
from monailabel.endpoints.user.auth import RBAC, User, get_current_user


def _roles(route):
    return [d.call.roles for d in route.dependant.dependencies if isinstance(d.call, RBAC)]


class TestModelEndpointRoles(unittest.TestCase):
    """Model files are loaded by the server, so every /model operation is restricted to administrators."""

    def test_all_model_routes_require_admin(self):
        routes = [r for r in model.router.routes if hasattr(r, "dependant")]
        self.assertEqual(
            {(m, r.path) for r in routes for m in r.methods},
            {
                ("GET", "/model/{model}"),
                ("GET", "/model/info/{model}"),
                ("PUT", "/model/{model}"),
                ("DELETE", "/model/{model}"),
            },
        )
        for route in routes:
            with self.subTest(methods=sorted(route.methods), path=route.path):
                self.assertEqual(_roles(route), [settings.MONAI_LABEL_AUTH_ROLE_ADMIN])


class TestModelUploads(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.target = Path(folder.name) / "model.pt"
        self.target.write_bytes(b"original")
        self.digest = hashlib.sha256(b"approved").hexdigest()
        self.user = User(username="admin", roles=[settings.MONAI_LABEL_AUTH_ROLE_ADMIN])
        self.enterContext(patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", True))
        self.enterContext(patch.object(settings, "MONAI_LABEL_MODEL_UPLOAD_SHA256", {}))
        self.enterContext(patch.dict(app.dependency_overrides, {get_current_user: lambda: self.user}))
        self.instance = self.enterContext(patch.object(model, "app_instance")).return_value
        self.instance.model_file.return_value = str(self.target)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def upload(self, data=b"approved"):
        return self.client.put("/model/seg", files={"file": ("client.pt", data)})

    def assert_original(self):
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])
        self.assertEqual(self.target.read_bytes(), b"original")

    def test_requires_auth_admin_and_model_specific_approval(self):
        self.assertEqual(self.upload().status_code, 403)
        settings.MONAI_LABEL_MODEL_UPLOAD_SHA256["other"] = self.digest
        self.assertEqual(self.upload().status_code, 403)
        settings.MONAI_LABEL_MODEL_UPLOAD_SHA256["seg"] = self.digest
        with patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", False):
            self.assertEqual(self.upload().status_code, 403)
        self.user.roles = [settings.MONAI_LABEL_AUTH_ROLE_USER]
        self.assertEqual(self.upload().status_code, 403)
        self.instance.model_file.assert_not_called()
        self.assert_original()

    def test_digest_is_checked_before_atomic_replacement(self):
        settings.MONAI_LABEL_MODEL_UPLOAD_SHA256["seg"] = self.digest.upper()
        self.assertEqual(self.upload(b"different").status_code, 400)
        self.assert_original()
        response = self.upload()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["checksum"], f"SHA256:{self.digest}")
        self.assertEqual(self.target.read_bytes(), b"approved")
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_failed_replacement_cleans_up_verified_upload(self):
        settings.MONAI_LABEL_MODEL_UPLOAD_SHA256["seg"] = self.digest
        with patch.object(model.os, "replace", side_effect=PermissionError("model is in use")) as replace:
            with self.assertRaises(PermissionError):
                self.upload()
        replace.assert_called_once()
        self.assert_original()

    def test_interrupted_upload_preserves_existing_model(self):
        settings.MONAI_LABEL_MODEL_UPLOAD_SHA256["seg"] = self.digest
        with patch.object(model.shutil, "copyfileobj", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.upload()
        self.assert_original()


if __name__ == "__main__":
    unittest.main()
