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
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi import BackgroundTasks, HTTPException, UploadFile
from fastapi.responses import FileResponse

from monailabel.config import settings
from monailabel.endpoints import infer, session, wsi_infer
from monailabel.endpoints.user.auth import User
from monailabel.utils.sessions import Sessions

ALICE = User(username="alice", roles=[settings.MONAI_LABEL_AUTH_ROLE_USER])
BOB = User(username="bob", roles=[settings.MONAI_LABEL_AUTH_ROLE_USER, settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR])
ADMIN = User(username="root", roles=[settings.MONAI_LABEL_AUTH_ROLE_ADMIN])


class TestSessionOwner(unittest.TestCase):
    """With authentication enabled a session (an uploaded image) is for the user who created it."""

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_sessions_"))
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)
        self.sessions = Sessions(os.path.join(self.base, "store"), 3600)

        self.instance = MagicMock()
        self.instance.sessions.return_value = self.sessions
        self.instance.info.return_value = {}
        self.instance.infer.return_value = {"params": {}}
        self.instance.infer_wsi.return_value = {"params": {}}

        for ctx in (
            patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", True),
            patch.object(session, "app_instance", return_value=self.instance),
            patch.object(infer, "app_instance", return_value=self.instance),
            patch.object(wsi_infer, "app_instance", return_value=self.instance),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def _add(self, owner):
        path = os.path.join(self.base, f"image_{owner or 'nobody'}.nii.gz")
        with open(path, "wb") as fp:
            fp.write(b"image of " + owner.encode())
        session_id, _ = self.sessions.add_session(path, owner=owner)
        return session_id

    def _assert_not_found(self, call):
        with self.assertRaises(HTTPException) as ctx:
            call()
        self.assertEqual(ctx.exception.status_code, 404)

    def test_create_records_the_user(self):
        def upload():
            return [UploadFile(file=io.BytesIO(b"data"), filename="image.nii.gz")]

        created = session.create_session(BackgroundTasks(), files=upload(), user=ALICE)
        self.assertEqual(created["session_info"]["owner"], "alice")
        self.assertEqual(self.sessions.get_session(created["session_id"]).owner, "alice")
        # the owner is read back from the store (e.g. after a restart), not only from memory
        self.assertEqual(Sessions(self.sessions.store_path, 3600).get_session(created["session_id"]).owner, "alice")

        with patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", False):
            created = session.create_session(BackgroundTasks(), files=upload(), user=ALICE)
        self.assertEqual(created["session_info"]["owner"], "")

    def test_image_is_only_sent_to_the_owner(self):
        session_id = self._add("alice")
        self.assertEqual(session.get_session(session_id, user=ALICE)["owner"], "alice")
        response = session.get_session(session_id, image=True, user=ALICE)
        self.assertIsInstance(response, FileResponse)
        with open(response.path, "rb") as fp:
            self.assertEqual(fp.read(), b"image of alice")

        for user in (BOB, None):
            self._assert_not_found(lambda: session.get_session(session_id, user=user))
            self._assert_not_found(lambda: session.get_session(session_id, image=True, user=user))
        # exactly as for an id that does not exist
        self._assert_not_found(lambda: session.get_session("does-not-exist", user=BOB))

        self.assertIsInstance(session.get_session(session_id, image=True, user=ADMIN), FileResponse)

    def test_only_the_owner_can_keep_a_session_alive_or_delete_it(self):
        session_id = self._add("alice")
        info = self.sessions.get_session(session_id, update_ts=False)
        info.last_access_ts = 100
        self.sessions._write_meta_info(session_id, info)

        self._assert_not_found(lambda: session.get_session(session_id, update_ts=True, user=BOB))
        self._assert_not_found(lambda: session.remove_session(session_id, user=BOB))
        info = self.sessions.get_session(session_id, update_ts=False)
        self.assertIsNotNone(info)
        self.assertEqual(info.last_access_ts, 100)
        self.assertTrue(os.path.exists(info.image))

        session.get_session(session_id, update_ts=True, user=ALICE)
        self.assertGreater(self.sessions.get_session(session_id, update_ts=False).last_access_ts, 100)
        session.remove_session(session_id, user=ALICE)
        self.assertIsNone(self.sessions.get_session(session_id, update_ts=False))

    def _infer_request(self, user, session_id, wsi=False, image=""):
        self.instance.infer.reset_mock()
        self.instance.infer_wsi.reset_mock()
        if wsi:
            wsi_infer.run_wsi_inference(BackgroundTasks(), "model", image=image, session_id=session_id, user=user)
            return self.instance.infer_wsi.call_args.args[0]
        infer.run_inference(
            BackgroundTasks(),
            "model",
            image=image,
            session_id=session_id,
            params="{}",
            file=None,
            label=None,
            user=user,
        )
        return self.instance.infer.call_args.args[0]

    def test_inference_runs_on_a_session_only_for_its_owner(self):
        session_id = self._add("alice")
        image = self.sessions.get_session(session_id, update_ts=False).image
        info = self.sessions.get_session(session_id, update_ts=False)
        info.last_access_ts = 100
        self.sessions._write_meta_info(session_id, info)

        for wsi in (False, True):
            for user in (BOB, None):
                # as for a session that does not exist: nothing to run on
                self._assert_not_found(lambda: self._infer_request(user, session_id, wsi))
                self._assert_not_found(lambda: self._infer_request(user, "does-not-exist", wsi))
                self.instance.infer.assert_not_called()
                self.instance.infer_wsi.assert_not_called()

                # with an image of the datastore in the same request, that image is used and not the session
                request = self._infer_request(user, session_id, wsi, image="img1")
                self.assertEqual(request["image"], "img1")
                self.assertNotIn("session", request)
            self.assertEqual(self.sessions.get_session(session_id, update_ts=False).last_access_ts, 100)

        for wsi in (False, True):
            for user in (ALICE, ADMIN):
                request = self._infer_request(user, session_id, wsi)
                self.assertEqual(request["image"], image)
                self.assertEqual(request["session"]["name"], session_id)
        self.assertGreater(self.sessions.get_session(session_id, update_ts=False).last_access_ts, 100)

    def test_session_without_an_owner_is_for_the_admin_only(self):
        session_id = self._add("")
        self._assert_not_found(lambda: session.get_session(session_id, user=BOB))
        self._assert_not_found(lambda: session.remove_session(session_id, user=BOB))
        self.assertEqual(session.get_session(session_id, user=ADMIN)["name"], session_id)

    def test_without_authentication_nothing_changes(self):
        session_id = self._add("")
        with patch.object(settings, "MONAI_LABEL_AUTH_ENABLE", False):
            self.assertEqual(session.get_session(session_id)["name"], session_id)
            self.assertEqual(session.get_session(session_id, user=BOB)["name"], session_id)
            image = self.sessions.get_session(session_id, update_ts=False).image
            self.assertEqual(self._infer_request(None, session_id)["image"], image)
            session.remove_session(session_id)
        self.assertIsNone(self.sessions.get_session(session_id, update_ts=False))


if __name__ == "__main__":
    unittest.main()
