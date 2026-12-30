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
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from cachetools import TTLCache

from monailabel.datastore.dsa import DSADatastore
from monailabel.datastore.xnat import XNATDatastore
from monailabel.interfaces.exception import ImageNotFoundException

EXPERIMENT = """<?xml version="1.0" encoding="UTF-8"?>
<xnat:MRSession ID="{id}" project="{project}" label="session1" xmlns:xnat="http://nrg.wustl.edu/xnat">
  <xnat:sharing>{shares}</xnat:sharing>
  <xnat:subject_ID>{subject}</xnat:subject_ID>
  <xnat:scans>{scans}</xnat:scans>
</xnat:MRSession>
"""


def experiment(id, project, subject, scans=("1", "2"), shared_with=()):
    return EXPERIMENT.format(
        id=id,
        project=project,
        subject=subject,
        shares="".join(f'<xnat:share label="x" project="{p}"/>' for p in shared_with),
        scans="".join(f'<xnat:scan ID="{s}" type="T1"/>' for s in scans),
    ).encode()


class TestXnatProjectScope(unittest.TestCase):
    """The server works for the allowed projects; the XNAT account it uses can usually see more."""

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_xnat_"))
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)
        self.experiments = {
            "E_OWN": experiment("E_OWN", "Allowed", "S1"),
            "E_OTHER": experiment("E_OTHER", "Other", "S9"),
            "E_SHARED": experiment("E_SHARED", "Other", "S9", shared_with=("Allowed",)),
        }
        self.label = os.path.join(self.base, "label.nrrd")
        with open(self.label, "wb") as fp:
            fp.write(b"label")

        ds = object.__new__(XNATDatastore)
        ds.api_url = "http://xnat"
        ds.projects = {"Allowed"}
        ds.asset_path = ""
        ds.cache_path = os.path.join(self.base, "cache")
        ds._confirmed = TTLCache(maxsize=16, ttl=600)
        ds._confirmed_lock = threading.Lock()
        ds._request_get = MagicMock(side_effect=self._get)
        ds._request_put_file = MagicMock()
        self.ds = ds

    def _get(self, url):
        prefix = "http://xnat/data/experiments/"
        if url.startswith(prefix):
            content = self.experiments.get(url[len(prefix) :].split("?")[0])
            if content:
                return SimpleNamespace(ok=True, status_code=200, content=content)
        return SimpleNamespace(ok=False, status_code=404, reason="Not Found", content=b"")

    def _urls(self):
        return [c.args[0] for c in self.ds._request_get.call_args_list]

    def test_label_is_not_uploaded_to_an_experiment_of_another_project(self):
        # an allowed project name in front of the experiment of another project
        for image_id in ("Allowed/S9/E_OTHER/1", "Allowed/S1/E_OTHER/1"):
            with self.assertRaisesRegex(ValueError, "not in project"):
                self.ds.save_label(image_id, self.label, "final", {})
        self.ds._request_put_file.assert_not_called()

    def test_label_is_uploaded_to_an_experiment_of_the_project(self):
        self.assertEqual(self.ds.save_label("Allowed/S1/E_OWN/2", self.label, "final", {}), "Allowed/S1/E_OWN/2")
        args = self.ds._request_put_file.call_args.args
        self.assertEqual(args[:2], ("E_OWN", "2"))

        # shared into the allowed project by its owner
        self.ds.save_label("Allowed/S9/E_SHARED/1", self.label, "final", {})
        self.assertEqual(self.ds._request_put_file.call_count, 2)

    def test_subject_scan_and_experiment_have_to_match(self):
        for image_id, message in (
            ("Allowed/S2/E_OWN/1", "not of subject"),
            ("Allowed/S1/E_OWN/7", "no scan"),
            ("Allowed/S1/E_MISSING/1", "experiment not found"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                self.ds.save_label(image_id, self.label, "final", {})
        self.ds._request_put_file.assert_not_called()

    def test_reads_are_limited_in_the_same_way(self):
        with self.assertRaises(ValueError):
            self.ds.get_image_info("Allowed/S9/E_OTHER/1")
        self.assertEqual(self.ds.get_image_uri("Allowed/S9/E_OTHER/1"), "")
        # only the experiment was looked up: nothing was requested or downloaded for the scan
        self.assertTrue(all("/data/experiments/E_OTHER" in u for u in self._urls()), self._urls())
        self.assertFalse(os.path.exists(self.ds.cache_path))

    def test_project_outside_the_allow_list_is_refused_without_a_request(self):
        with self.assertRaises(ValueError):
            self.ds.save_label("Other/S9/E_OTHER/1", self.label, "final", {})
        self.ds._request_get.assert_not_called()
        self.ds._request_put_file.assert_not_called()

    def test_confirmed_id_is_remembered(self):
        self.ds._check_scan("Allowed", "S1", "E_OWN", "1")
        self.ds._check_scan("Allowed", "S1", "E_OWN", "1")
        self.assertEqual(self.ds._request_get.call_count, 1)
        with self.assertRaises(ValueError):  # a refusal is not remembered as confirmed
            self.ds._check_scan("Allowed", "S1", "E_OTHER", "1")
        with self.assertRaises(ValueError):
            self.ds._check_scan("Allowed", "S1", "E_OTHER", "1")


class TestDsaFolderScope(unittest.TestCase):
    """With folders configured, items outside them are not reachable with the server's API key."""

    FOLDER = "0123456789abcdef01234567"
    OTHER = "89abcdef0123456701234567"
    ITEM = "621e94e2b6881a7a4bef5170"

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_dsa_"))
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)

    def _dsa(self, folders, item_folder, found_by_text=True):
        ds = object.__new__(DSADatastore)
        ds.api_url = "http://dsa/api/v1"
        ds.folders = set(folders)
        ds.asset_store_path = ""
        ds.cache_path = os.path.join(self.base, "cache")
        os.makedirs(ds.cache_path, exist_ok=True)
        item = {"_id": self.ITEM, "name": "slide.svs", "folderId": item_folder, "largeImage": {"fileId": self.ITEM}}

        def get(path, parameters=None, **kwargs):
            parameters = parameters or {}
            if path == "item" and parameters.get("folderId") == item_folder:
                return [item]
            if path == "item" and "text" in parameters and found_by_text:
                return [item]
            return []

        ds.gc = MagicMock()
        ds.gc.get.side_effect = get
        ds.gc.getItem.return_value = item
        ds.gc.listCollection.return_value = []
        return ds

    def test_item_id_outside_the_folders_is_not_found(self):
        ds = self._dsa({self.FOLDER}, item_folder=self.OTHER)
        with self.assertRaises(ImageNotFoundException):
            ds.get_image_info(self.ITEM)
        with self.assertRaises(ImageNotFoundException):
            ds.get_image(self.ITEM, {})
        with self.assertRaises(ImageNotFoundException):
            ds.get_image(self.ITEM, {"location": [0, 0], "size": [64, 64]})
        with self.assertRaises(ImageNotFoundException):
            ds.get_label(self.ITEM, "final")
        with self.assertRaises(ImageNotFoundException):
            ds.get_annotations_by_image_id(self.ITEM)
        self.assertEqual(ds.get_image_uri(self.ITEM), "")
        self.assertEqual(ds.get_label_uri(self.ITEM, "final"), "")
        # the item was looked up, and then nothing else was requested for it
        ds.gc.get.assert_not_called()
        ds.gc.downloadItem.assert_not_called()

    def test_item_name_is_only_searched_in_the_folders(self):
        ds = self._dsa({self.FOLDER}, item_folder=self.OTHER)
        with self.assertRaises(ImageNotFoundException):
            ds.get_image_info("slide")
        self.assertEqual(ds.get_image_uri("slide.svs"), "")
        for call in ds.gc.get.call_args_list:
            self.assertEqual(call.kwargs["parameters"].get("folderId"), self.FOLDER, call)
        ds.gc.getItem.assert_not_called()

    def test_item_inside_the_folders_is_found_by_id_and_by_name(self):
        ds = self._dsa({self.FOLDER, self.OTHER}, item_folder=self.FOLDER)
        for image_id in (self.ITEM, "slide.svs", "slide"):
            self.assertEqual(ds.get_image_info(image_id)["_id"], self.ITEM)
            self.assertEqual(ds.get_image_uri(image_id), f"http://dsa/api/v1/item/{self.ITEM}")
        self.assertEqual(ds.get_label_uri(self.ITEM, "final"), f"http://dsa/api/v1/annotation/item/{self.ITEM}")

    def test_without_folders_every_item_is_in_scope(self):
        ds = self._dsa(set(), item_folder=self.OTHER)
        self.assertEqual(ds.get_image_info(self.ITEM)["_id"], self.ITEM)
        self.assertEqual(ds.get_image_info("slide")["_id"], self.ITEM)  # found by the search in the whole system


if __name__ == "__main__":
    unittest.main()
