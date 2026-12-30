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
from pathlib import Path
from unittest.mock import patch

from monailabel.datastore.local import LocalDatastore
from monailabel.interfaces.exception import DatastorePermissionError


class TestLocalDatastorePathConfinement(unittest.TestCase):
    """Image/label IDs and label tags must resolve inside the datastore image/labels directories."""

    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="monailabel_ds_confine_")
        self.studies = os.path.join(self.base, "studies")
        os.makedirs(self.studies, exist_ok=True)
        self.datastore = LocalDatastore(self.studies)

        self.image_file = os.path.join(self.base, "image.nii.gz")
        with open(self.image_file, "wb") as f:
            f.write(b"image")

        self.image_id = "image_1"
        self.datastore.add_image(self.image_id, self.image_file, {})

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    def test_add_image_rejects_id_outside_image_dir(self):
        outside = os.path.realpath(os.path.join(self.base, "other.nii.gz"))
        with self.assertRaises(ValueError):
            self.datastore.add_image("../../other", self.image_file, {})
        self.assertFalse(os.path.exists(outside))

    def test_add_image_accepts_plain_id(self):
        image_id = self.datastore.add_image("image_2", self.image_file, {})
        self.assertEqual(image_id, "image_2")
        self.assertTrue(os.path.exists(os.path.join(self.studies, "image_2.nii.gz")))

    def test_save_label_rejects_tag_outside_labels_dir(self):
        outside = os.path.realpath(os.path.join(self.base, "labels", "final", "other.nii.gz"))
        with self.assertRaises(ValueError):
            self.datastore.save_label(self.image_id, self.image_file, "../../labels/final/other", {})
        self.assertFalse(os.path.exists(outside))

    def test_save_label_rejects_image_id_outside_labels_dir(self):
        # an existing datastore entry whose ID does not resolve inside the labels directory
        self.datastore._datastore.objects["../../other"] = self.datastore._datastore.objects[self.image_id]
        outside = os.path.realpath(os.path.join(self.base, "other.nii.gz"))
        with self.assertRaises(ValueError):
            self.datastore.save_label("../../other", self.image_file, "final", {})
        self.assertFalse(os.path.exists(outside))

    def test_save_label_accepts_plain_input(self):
        label_id = self.datastore.save_label(self.image_id, self.image_file, "final", {})
        self.assertEqual(label_id, self.image_id)
        self.assertTrue(os.path.exists(os.path.join(self.studies, "labels", "final", "image_1.nii.gz")))

    def test_rejects_non_filename_tags_before_creating_directories(self):
        for tag in ("", ".", "..", "a/b", "a\\b", "x:y"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                self.datastore.save_label(self.image_id, self.image_file, tag, {})

    def test_invalid_index_is_rejected_before_use(self):
        index = Path(self.studies, "datastore_v2.json")
        for field in ("id", "ext", "tag", "labels_dir"):
            data = self.datastore.json()
            obj = data["objects"][self.image_id]
            if field == "id":
                data["objects"]["nested/id"] = obj
            elif field == "ext":
                obj["image"]["ext"] = "/file"
            elif field == "tag":
                obj["labels"]["nested/tag"] = obj["image"]
            else:
                data["labels_dir"] = os.path.join(self.base, "outside")
            index.write_text(json.dumps(data))
            with self.subTest(field=field), self.assertRaises(ValueError):
                LocalDatastore(self.studies, read_only=True)
        self.assertFalse(os.path.exists(os.path.join(self.base, "outside")))

    def test_file_replaced_by_link_after_indexing(self):
        ds = self.datastore
        ds.save_label(self.image_id, self.image_file, "final", {})
        image = Path(ds.get_image_uri(self.image_id))
        label = Path(ds.get_label_uri(self.image_id, "final"))
        for path in (image, label):
            path.unlink()
            try:
                path.symlink_to(self.image_file)
            except OSError as exc:
                self.skipTest(f"Symbolic links unavailable: {exc}")
            for operation in (
                ds.datalist,
                lambda: ds.get_dataset_archive(None),
                lambda: ds.remove_image(self.image_id),
            ):
                with self.assertRaises(ValueError):
                    operation()
            if path == image:
                with self.assertRaises(ValueError):
                    ds.get_image_uri(self.image_id)
                with self.assertRaises(ValueError):
                    ds.get_image_info(self.image_id)
            else:
                with self.assertRaises(ValueError):
                    ds.get_label_uri(self.image_id, "final")
                with self.assertRaises(ValueError):
                    ds.remove_label(self.image_id, "final")
            self.assertTrue(image.exists() and label.exists())
            self.assertEqual(Path(self.image_file).read_bytes(), b"image")
            path.unlink()
            path.write_bytes(b"image")

    def test_distinct_records_must_have_distinct_files(self):
        ds = self.datastore
        other = self.image_id + ".review"
        ds.add_image(other, self.image_file, {})
        label = Path(self.base, "label.json")
        label.write_bytes(b"review")
        ds.save_label(other, str(label), "final", {})
        ds.save_label(self.image_id, self.image_file, "final", {})
        with self.assertRaises(DatastorePermissionError):
            ds._write_destination(self.image_id, ".review.json", "final")
        self.assertEqual(ds.get_label(other, "final").read(), b"review")
        self.assertEqual(ds.get_label(self.image_id, "final").read(), b"image")

    def test_failed_copy_preserves_original_and_allows_retry(self):
        ds = self.datastore

        def fail(source, destination):
            Path(destination).write_bytes(b"partial")
            raise OSError("copy interrupted")

        with patch("monailabel.datastore.local.shutil.copy", side_effect=fail):
            with self.assertRaises(OSError):
                ds.add_image(self.image_id, self.image_file, {})
            with self.assertRaises(OSError):
                ds.save_label(self.image_id, self.image_file, "final", {})
        self.assertEqual(ds.get_image(self.image_id).read(), b"image")
        self.assertEqual(list(Path(self.studies, "labels", "final").iterdir()), [])
        ds.save_label(self.image_id, self.image_file, "final", {})
        self.assertEqual(ds.get_label(self.image_id, "final").read(), b"image")

    def test_delete_is_persisted_without_waiting_for_a_watcher(self):
        ds = self.datastore
        label = Path(self.base, "label.bin")
        label.write_bytes(b"annotation")
        ds.save_label(self.image_id, str(label), "final", {})
        with patch.object(ds, "_auto_reload", True):
            ds.remove_label(self.image_id, "final")
            other = LocalDatastore(self.studies, read_only=True)
            self.assertFalse(other.get_labels_by_image_id(self.image_id))
            ds.remove_image(self.image_id)
            self.assertFalse(LocalDatastore(self.studies, read_only=True).list_images())

    def test_file_without_an_id_is_not_indexed(self):
        Path(self.studies, ".nii.gz").write_bytes(b"no id")
        self.datastore.refresh()
        self.assertEqual(LocalDatastore(self.studies).list_images(), [self.image_id])

    def test_archive_reloads_and_holds_the_index_lock_during_copy(self):
        ds = self.datastore
        other = LocalDatastore(self.studies)
        other.save_label(self.image_id, self.image_file, "final", {})
        write = zipfile.ZipFile.write

        def checked_write(archive, filename, **kwargs):
            self.assertTrue(ds._lock.is_locked)
            return write(archive, filename, **kwargs)

        with patch.object(zipfile.ZipFile, "write", checked_write):
            archive = ds.get_dataset_archive(None)
        self.addCleanup(os.unlink, archive)
        self.assertFalse(ds._lock.is_locked)

    def test_limit_precedes_validation_of_unselected_paths(self):
        ds = self.datastore
        ds.add_image("second", self.image_file, {})
        for key in (self.image_id, "second"):
            ds.save_label(key, self.image_file, "final", {})
        path = Path(ds.get_label_uri("second", "final"))
        path.unlink()
        try:
            path.symlink_to(self.image_file)
        except OSError:
            self.skipTest("symlinks unavailable")
        archive = ds.get_dataset_archive(1)
        self.addCleanup(os.unlink, archive)
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(list(json.loads(z.read("metadata.json"))["objects"]), [self.image_id])
        with self.assertRaises(ValueError):
            ds.get_dataset_archive(None)

    def test_archive_metadata_matches_selected_pairs(self):
        ds = self.datastore
        ds.add_image("second", self.image_file, {})
        for key in (self.image_id, "second"):
            ds.save_label(key, self.image_file, "final", {})
        archive = ds.get_dataset_archive(1)
        self.addCleanup(os.unlink, archive)
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(list(json.loads(z.read("metadata.json"))["objects"]), [self.image_id])
            self.assertEqual(len(z.namelist()), 3)


if __name__ == "__main__":
    unittest.main()
