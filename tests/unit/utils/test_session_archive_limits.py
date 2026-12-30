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
import tarfile
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from monailabel.config import settings
from monailabel.utils.sessions import Sessions, safe_unpack_archive

MB = 1024 * 1024


class TestArchiveLimits(unittest.TestCase):
    """A small upload must not be able to fill the disk when it is extracted (PUT /session?uncompress=true)."""

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_archive_"))
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)
        self.extract_dir = os.path.join(self.base, "out")
        os.makedirs(self.extract_dir)

    def _zip(self, members):
        archive = os.path.join(self.base, "upload.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, data in members.items():
                zf.writestr(name, data)
        return archive

    def _tar(self, members, mode="w:gz"):
        archive = os.path.join(self.base, "upload.tar.gz" if mode.endswith("gz") else "upload.tar")
        with tarfile.open(archive, mode) as tf:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return archive

    def _extracted(self):
        return sorted(
            os.path.relpath(os.path.join(r, f), self.extract_dir) for r, _, fs in os.walk(self.extract_dir) for f in fs
        )

    def test_archive_that_expands_over_the_size_limit_is_refused(self):
        members = {"a.bin": b"\0" * (3 * MB), "b.bin": b"\0" * (3 * MB)}  # 6 MB that compress to a few KB
        for archive in (self._zip(members), self._tar(members), self._tar(members, "w")):
            if not archive.endswith(".tar"):
                self.assertLess(os.path.getsize(archive), 100 * 1024)
            with self.assertRaisesRegex(ValueError, "expands to"):
                safe_unpack_archive(archive, self.extract_dir, max_size=5 * MB)
            self.assertEqual(self._extracted(), [], archive)  # nothing is written before the check

    def test_archive_with_too_many_members_is_refused(self):
        members = {f"f{i:03d}.txt": b"x" for i in range(25)}
        for archive in (self._zip(members), self._tar(members)):
            with self.assertRaisesRegex(ValueError, "25 members|members"):
                safe_unpack_archive(archive, self.extract_dir, max_files=20)
            self.assertEqual(self._extracted(), [], archive)

    def test_archive_within_the_limits_is_extracted(self):
        members = {"a.bin": b"\0" * MB, "dir/b.txt": b"hello"}
        for archive in (self._zip(members), self._tar(members)):
            shutil.rmtree(self.extract_dir)
            os.makedirs(self.extract_dir)
            safe_unpack_archive(archive, self.extract_dir, max_size=2 * MB, max_files=2)
            self.assertEqual(self._extracted(), ["a.bin", os.path.join("dir", "b.txt")])

    def test_zero_means_no_limit(self):
        archive = self._zip({f"f{i}.bin": b"\0" * MB for i in range(3)})
        safe_unpack_archive(archive, self.extract_dir, max_size=0, max_files=0)
        self.assertEqual(len(self._extracted()), 3)

    def test_limits_come_from_the_settings(self):
        self.assertGreater(settings.MONAI_LABEL_SESSION_ARCHIVE_MAX_SIZE, 0)
        self.assertGreater(settings.MONAI_LABEL_SESSION_ARCHIVE_MAX_FILES, 0)

        archive = self._zip({"a.bin": b"\0" * (2 * MB)})
        with patch.object(settings, "MONAI_LABEL_SESSION_ARCHIVE_MAX_SIZE", MB):
            with self.assertRaises(ValueError):
                safe_unpack_archive(archive, self.extract_dir)
        with patch.object(settings, "MONAI_LABEL_SESSION_ARCHIVE_MAX_FILES", 1):
            with self.assertRaises(ValueError):
                safe_unpack_archive(self._zip({"a": b"1", "b": b"2"}), self.extract_dir)
        self.assertEqual(self._extracted(), [])

    def test_session_upload_over_the_limit_creates_no_session(self):
        sessions = Sessions(os.path.join(self.base, "store"), 3600)
        archive = self._zip({"a.bin": b"\0" * (2 * MB)})
        with patch.object(settings, "MONAI_LABEL_SESSION_ARCHIVE_MAX_SIZE", MB):
            with self.assertRaises(ValueError):
                sessions.add_session(archive, uncompress=True)
        self.assertFalse(os.path.isdir(sessions.store_path) and os.listdir(sessions.store_path))

        session_id, info = sessions.add_session(archive, uncompress=True)
        self.assertEqual(os.listdir(info.image), ["a.bin"])


if __name__ == "__main__":
    unittest.main()
