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
import os
import shutil
import tempfile
import unittest
import zipfile
from unittest.mock import MagicMock, patch

from pydicom.dataset import Dataset

from monailabel.config import settings
from monailabel.datastore.dicom import DICOMWebDatastore
from monailabel.datastore.local import LocalDatastore
from monailabel.interfaces.datastore import DefaultLabelTag
from monailabel.interfaces.exception import ImageNotFoundException, LabelNotFoundException

CT1, CT2, MR1, MR2 = "1.2.826.0.1.1", "1.2.826.0.1.2", "1.2.826.0.1.3", "1.2.826.0.1.4"
SEG_OF_CT1, SEG_OF_MR1 = "1.2.826.0.1.11", "1.2.826.0.1.13"
STUDY = "1.2.826.0.1.100"


def series(uid, modality, refers_to=None):
    ds = Dataset()
    ds.SeriesInstanceUID = uid
    ds.StudyInstanceUID = STUDY
    ds.Modality = modality
    if refers_to:
        ref = Dataset()
        ref.SeriesInstanceUID = refers_to
        ds.ReferencedSeriesSequence = [ref]
    return ds


class TestDICOMWebSearchFilter(unittest.TestCase):
    """The search filter is the set of series the deployment works on: a request can not name a series outside it."""

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_dicomweb_filter_"))
        self.pacs = {
            CT1: series(CT1, "CT"),
            MR1: series(MR1, "MR"),
            SEG_OF_CT1: series(SEG_OF_CT1, "SEG", refers_to=CT1),
            SEG_OF_MR1: series(SEG_OF_MR1, "SEG", refers_to=MR1),
        }

        self.client = MagicMock()
        self.client.base_url = "http://pacs.invalid/dicom-web"
        self.client.search_for_series.side_effect = self._search
        self.client.retrieve_series_metadata.side_effect = lambda study, uid: [self.pacs[uid].to_json_dict()]

        self.datastore = self._datastore({"Modality": "CT"})
        self.image_root = os.path.realpath(self.datastore._datastore.image_path())
        self.label_file = os.path.join(self.base, "label.nii.gz")
        with open(self.label_file, "wb") as fp:
            fp.write(b"label")

        patcher = patch("monailabel.datastore.dicom.dicom_web_download_series")
        self.download = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        observer = getattr(self.datastore, "_observer", None)
        if observer is not None:
            observer.stop()
            observer.join()
        shutil.rmtree(self.base, ignore_errors=True)

    def _datastore(self, search_filter):
        return DICOMWebDatastore(
            self.client,
            search_filter=search_filter,
            cache_path=os.path.join(self.base, "cache"),
            convert_to_nifti=False,
        )

    def _search(self, search_filters=None, **kwargs):
        wanted = search_filters or {}
        found = [ds for ds in self.pacs.values() if all(str(ds.get(k)) == v for k, v in wanted.items())]
        return [ds.to_json_dict() for ds in found]

    def _cache(self, uid, root=None):
        path = os.path.join(root or self.image_root, uid)
        os.makedirs(path)
        with open(os.path.join(path, "1.dcm"), "wb") as fp:
            fp.write(b"dicom")
        return path

    def _assert_nothing_fetched(self):
        self.download.assert_not_called()
        self.client.retrieve_series.assert_not_called()

    def test_series_outside_the_filter_is_not_fetched(self):
        self.assertEqual(self.datastore.list_images(), [CT1])
        with self.assertRaises(ImageNotFoundException):
            self.datastore.get_image_uri(MR1)
        self._assert_nothing_fetched()
        self.assertFalse(os.path.exists(os.path.join(self.image_root, MR1)))

    def test_series_outside_the_filter_is_not_served_from_the_cache(self):
        self._cache(MR1)  # e.g. fetched before the filter was enforced, or by another deployment on this cache
        with self.assertRaises(ImageNotFoundException):
            self.datastore.get_image_uri(MR1)
        self._assert_nothing_fetched()

    def test_series_that_does_not_exist_gives_the_same_answer(self):
        with self.assertRaises(ImageNotFoundException) as unknown:
            self.datastore.get_image_uri("1.2.826.0.1.999")
        with self.assertRaises(ImageNotFoundException) as outside:
            self.datastore.get_image_uri(MR1)
        self.assertEqual(unknown.exception.msg.replace("1.2.826.0.1.999", "X"), outside.exception.msg.replace(MR1, "X"))

    def test_series_inside_the_filter_is_served_and_fetched(self):
        cached = self._cache(CT1)
        self.assertEqual(self.datastore.get_image_uri(CT1), cached)
        self.download.assert_not_called()

        self.pacs[CT2] = series(CT2, "CT")
        self.datastore.get_image_uri(CT2)
        self.assertEqual(self.download.call_args.args[1], CT2)

    def test_series_that_arrived_after_the_list_was_read_is_looked_up(self):
        self.assertEqual(self.datastore.list_images(), [CT1])  # now cached
        self.pacs[CT2] = series(CT2, "CT")
        self.pacs[MR2] = series(MR2, "MR")
        self.assertEqual(self.datastore.list_images(), [CT1])

        self.datastore.get_image_uri(CT2)
        self.assertEqual(self.download.call_count, 1)
        with self.assertRaises(ImageNotFoundException):
            self.datastore.get_image_uri(MR2)
        self.assertEqual(self.download.call_count, 1)

    def test_label_is_not_saved_for_a_series_outside_the_filter(self):
        self._cache(MR1)
        with (
            patch("monailabel.datastore.dicom.nifti_to_dicom_seg") as to_seg,
            patch("monailabel.datastore.dicom.dicom_web_upload_dcm") as upload,
        ):
            for tag in (DefaultLabelTag.FINAL, DefaultLabelTag.ORIGINAL):
                with self.assertRaises(ImageNotFoundException):
                    self.datastore.save_label(MR1, self.label_file, tag, {})
            to_seg.assert_not_called()
            upload.assert_not_called()
        self.client.store_instances.assert_not_called()

    def test_image_info_is_only_given_for_series_inside_the_filter(self):
        with patch.object(LocalDatastore, "get_image_info", return_value={"PatientID": "p1"}):
            self.assertEqual(self.datastore.get_image_info(CT1), {"PatientID": "p1"})
            self.assertEqual(self.datastore.get_image_info(MR1), {})

    def test_label_series_follows_the_image_it_refers_to(self):
        label_root = self.datastore._datastore.label_path(DefaultLabelTag.FINAL)
        for label_id in (SEG_OF_MR1, CT1, MR1, "1.2.826.0.1.999"):  # SEG of an outside series, not a SEG, unknown
            self._cache(label_id, label_root)  # even if it is in the cache already
            with self.assertRaises(LabelNotFoundException, msg=label_id):
                self.datastore.get_label_uri(label_id, DefaultLabelTag.FINAL)
        self._assert_nothing_fetched()

        self.assertEqual(
            self.datastore.get_label_uri(SEG_OF_CT1, DefaultLabelTag.FINAL), os.path.join(label_root, SEG_OF_CT1)
        )
        self.assertEqual(self.download.call_args.args[1], SEG_OF_CT1)

    def test_cached_entries_outside_the_filter_are_not_listed_or_served(self):
        # two series in the local cache, one of them cached before the filter was enforced
        for uid in (CT1, MR1):
            image = os.path.join(self.base, f"{uid}.nii.gz")
            with open(image, "wb") as fp:
                fp.write(b"image")
            LocalDatastore.add_image(self.datastore, uid, image, {"PatientID": f"patient-of-{uid}"})
            LocalDatastore.save_label(
                self.datastore, uid, self.label_file, "original", {"PatientID": f"patient-of-{uid}"}
            )

        listed = self.datastore.json()["objects"]
        self.assertEqual(list(listed), [CT1])
        self.assertNotIn(MR1, str(self.datastore.json()))

        self.assertEqual(self.datastore.get_image_info(CT1)["PatientID"], f"patient-of-{CT1}")
        self.assertEqual(self.datastore.get_image_info(MR1), {})
        self.assertEqual(self.datastore.get_label_info(CT1, "original")["PatientID"], f"patient-of-{CT1}")
        self.assertEqual(self.datastore.get_label_info(MR1, "original"), {})

        self.assertTrue(os.path.isfile(self.datastore.get_label_uri(CT1, "original")))
        with self.assertRaises(LabelNotFoundException):
            self.datastore.get_label_uri(MR1, "original")
        with self.assertRaises(LabelNotFoundException):
            self.datastore.get_label(MR1, "original")

        with patch.object(settings, "MONAI_LABEL_DICOMWEB_SEARCH_FILTER_ENFORCE", False):
            self.assertEqual(sorted(self.datastore.json()["objects"]), sorted([CT1, MR1]))
            self.assertTrue(os.path.isfile(self.datastore.get_label_uri(MR1, "original")))

    def test_filter_can_be_used_for_listing_only(self):
        cached = self._cache(MR1)
        with patch.object(settings, "MONAI_LABEL_DICOMWEB_SEARCH_FILTER_ENFORCE", False):
            self.assertEqual(self.datastore.get_image_uri(MR1), cached)
            self.assertEqual(self.datastore.list_images(), [CT1])

    def test_training_and_archive_use_the_same_filter_as_the_listing(self):
        ds = self.datastore
        for uid in (MR1, CT1):
            LocalDatastore.add_image(ds, uid, self.label_file, {"patient": uid})
            LocalDatastore.save_label(ds, uid, self.label_file, "final", {})
        # Simulate an existing cache while the remote download has nothing to add.
        with patch.object(ds, "_download_labeled_data"):
            for full_path in (True, False):
                pairs = ds.datalist(full_path)
                self.assertEqual(len(pairs), 1)
                self.assertIn(CT1, pairs[0]["image"])
                self.assertIn(CT1, pairs[0]["label"])
            filename = ds.get_dataset_archive(None)
            self.addCleanup(os.unlink, filename)
            with zipfile.ZipFile(filename) as archive:
                self.assertNotIn(MR1, str(archive.namelist()))
                self.assertEqual(list(json.loads(archive.read("metadata.json"))["objects"]), [CT1])
            with patch.object(settings, "MONAI_LABEL_DICOMWEB_SEARCH_FILTER_ENFORCE", False):
                self.assertEqual(len(ds.datalist()), 2)

    def test_empty_filter_is_every_series(self):
        observer = getattr(self.datastore, "_observer", None)
        if observer is not None:
            observer.stop()
            observer.join()
        self.datastore = self._datastore({})
        cached = self._cache(MR1)
        self.assertEqual(self.datastore.get_image_uri(MR1), cached)
        self.client.search_for_series.assert_not_called()


if __name__ == "__main__":
    unittest.main()
