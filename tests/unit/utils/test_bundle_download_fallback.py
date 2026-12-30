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
from unittest.mock import patch

from monailabel.config import settings
from monailabel.utils.others import generic
from monailabel.utils.others.generic import get_bundle_models

NAME = "spleen_ct_segmentation"


class TestBundleDownloadFallback(unittest.TestCase):
    """The model zoo can list a version before its files can be downloaded: the server still has to start."""

    def setUp(self):
        self.app_dir = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_bundles_"))
        self.addCleanup(shutil.rmtree, self.app_dir, ignore_errors=True)
        self.model_dir = os.path.join(self.app_dir, "model")
        self.versions = ["0.5.9", "0.6.0", "0.6.1", "0.6.2"]
        self.downloadable = {"0.5.9", "0.6.0", "0.6.1"}
        self.tried = []

        for ctx in (
            patch.object(settings, "MONAI_ZOO_SOURCE", "monaihosting"),
            patch.object(generic, "get_all_bundles_list", return_value=[(NAME, self.versions[-1])]),
            patch.object(generic, "get_bundle_versions", side_effect=self._versions),
            patch.object(generic, "download", side_effect=self._download),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def _versions(self, name, *args, **kwargs):
        return {"latest_version": self.versions[-1], "all_versions": list(self.versions)}

    def _download(self, name, version=None, bundle_dir=None, **kwargs):
        version = version or self.versions[-1]
        self.tried.append(version)
        target = os.path.join(bundle_dir, name)
        os.makedirs(os.path.join(target, "configs"), exist_ok=True)
        if version not in self.downloadable:
            with open(os.path.join(target, "partial.tmp"), "w") as fp:
                fp.write("incomplete")
            raise RuntimeError(f"HTTP Error 404: Not Found ({name} {version})")
        with open(os.path.join(target, "configs", "metadata.json"), "w") as fp:
            fp.write('{"version": "%s"}' % version)

    def _version_on_disk(self, path):
        with open(os.path.join(path, "configs", "metadata.json")) as fp:
            return fp.read()

    def test_latest_version_is_used_when_it_can_be_downloaded(self):
        self.downloadable.add("0.6.2")
        bundles = get_bundle_models(self.app_dir, {"models": NAME})
        self.assertEqual(bundles, {NAME: os.path.join(self.model_dir, NAME)})
        self.assertEqual(self.tried, ["0.6.2"])
        self.assertIn("0.6.2", self._version_on_disk(bundles[NAME]))

    def test_version_before_it_is_used_when_the_latest_is_not_available(self):
        with self.assertLogs(generic.logger, level="WARNING") as logs:
            bundles = get_bundle_models(self.app_dir, {"models": NAME})
        self.assertEqual(self.tried, ["0.6.2", "0.6.1"])
        self.assertIn("0.6.1", self._version_on_disk(bundles[NAME]))
        # what the failed download left behind is gone
        self.assertFalse(os.path.exists(os.path.join(bundles[NAME], "partial.tmp")))
        self.assertTrue(any("using version 0.6.1" in line for line in logs.output), logs.output)

    def test_error_is_raised_when_no_recent_version_can_be_downloaded(self):
        self.downloadable.clear()
        self.downloadable.add("0.5.9")  # too far back: three versions are tried
        with self.assertRaisesRegex(RuntimeError, "404"):
            get_bundle_models(self.app_dir, {"models": NAME})
        self.assertEqual(self.tried, ["0.6.2", "0.6.1", "0.6.0"])
        # nothing is left that the next start would take for a downloaded bundle
        self.assertFalse(os.path.exists(os.path.join(self.model_dir, NAME)))

    def test_requested_version_is_not_replaced_by_another_one(self):
        with self.assertRaisesRegex(RuntimeError, "404"):
            get_bundle_models(self.app_dir, {"models": f"{NAME}_v0.6.2"})
        self.assertEqual(self.tried, ["0.6.2"])

        bundles = get_bundle_models(self.app_dir, {"models": f"{NAME}_v0.6.0"})
        self.assertEqual(self.tried, ["0.6.2", "0.6.0"])
        self.assertIn("0.6.0", self._version_on_disk(bundles[f"{NAME}_v0.6.0"]))

    def test_bundle_that_is_already_there_is_not_downloaded(self):
        os.makedirs(os.path.join(self.model_dir, NAME))
        get_bundle_models(self.app_dir, {"models": NAME})
        self.assertEqual(self.tried, [])


if __name__ == "__main__":
    unittest.main()
