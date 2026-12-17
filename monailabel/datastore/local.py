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

import copy
import fnmatch
import io
import json
import logging
import os
import pathlib
import shutil
import tempfile
import time
import zipfile
from itertools import islice
from typing import Any, Dict, List, Optional, Tuple

from filelock import FileLock
from pydantic import BaseModel
from watchdog.events import PatternMatchingEventHandler
from watchdog.observers import Observer
from watchdog.observers.polling import PollingObserver

from monailabel.interfaces.datastore import Datastore, DefaultLabelTag, current_user
from monailabel.interfaces.exception import DatastorePermissionError, ImageNotFoundException, LabelNotFoundException
from monailabel.utils.others.generic import UnsafeRequestError, file_ext, is_plain_filename

logger = logging.getLogger(__name__)


class DataModel(BaseModel):
    ext: str = ""
    info: Dict[str, Any] = {}


class LabelModel(DataModel):
    # Never infer ownership from mutable annotation metadata or legacy "user" fields.
    owner: str = ""


class ImageLabelModel(BaseModel):
    image: DataModel
    labels: Dict[str, LabelModel] = {}  # tag => label

    def tags(self):
        return self.labels.keys()


class LocalDatastoreModel(BaseModel):
    name: str
    description: str
    images_dir: str = ""
    labels_dir: str = "labels"
    objects: Dict[str, ImageLabelModel] = {}

    # will be ignored while saving...
    base_path: str = ""

    def tags(self):
        tags = set()
        for v in self.objects.values():
            tags.update(v.tags())
        return tags

    def filter_by_tag(self, tag: str) -> Dict[str, ImageLabelModel]:
        return {k: v for k, v in self.objects.items() if v.labels.get(tag)}

    def label(self, id: str, tag: str):
        obj = self.objects.get(id)
        return obj.labels.get(tag) if obj else None

    def image_path(self):
        return os.path.join(self.base_path, self.images_dir) if self.base_path else self.images_dir

    def label_path(self, tag):
        path = os.path.join(self.labels_dir, tag) if tag else self.labels_dir
        return os.path.join(self.base_path, path) if self.base_path else path

    def labels_path(self):
        path = self.labels_dir
        return {tag: os.path.join(path, tag) if self.base_path else path for tag in self.tags()}


class LocalDatastore(Datastore):
    """
    Class to represent a datastore local to the MONAI-Label Server

    Attributes
    ----------
    `name: str`
        The name of the datastore

    `description: str`
        The description of the datastore
    """

    # Remote datastores that use a local cache enforce their own access policy.
    _local_ownership = True

    def __init__(
        self,
        datastore_path: str,
        images_dir: str = ".",
        labels_dir: str = "labels",
        datastore_config: str = "datastore_v2.json",
        extensions=("*.nii.gz", "*.nii"),
        auto_reload=False,
        read_only=False,
    ):
        """
        Creates a `LocalDataset` object

        Parameters:

        `datastore_path: str`
            a string to the directory tree of the desired dataset

        `datastore_config: str`
            optional file name of the dataset configuration file (by default `dataset.json`)
        """
        self._datastore_path = datastore_path
        self._datastore_config_path = self._confine_path(os.path.join(datastore_path, datastore_config), datastore_path)
        self._extensions = [extensions] if isinstance(extensions, str) else extensions
        self._ignore_event_count = 0
        self._ignore_event_config = False
        self._config_ts = 0
        self._auto_reload = auto_reload

        logging.getLogger("filelock").setLevel(logging.ERROR)

        logger.info(f"Auto Reload: {auto_reload}; Extensions: {self._extensions}")

        os.makedirs(self._datastore_path, exist_ok=True)

        self._lock = FileLock(os.path.join(datastore_path, ".lock"))
        self._datastore: LocalDatastoreModel = LocalDatastoreModel(
            name="new-dataset", description="New Dataset", images_dir=images_dir, labels_dir=labels_dir
        )
        self._validate_index(self._datastore)
        self._init_from_datastore_file(throw_exception=True)

        os.makedirs(self._datastore.image_path(), exist_ok=True)
        os.makedirs(self._datastore.label_path(None), exist_ok=True)
        os.makedirs(self._label_dir(DefaultLabelTag.FINAL), exist_ok=True)
        os.makedirs(self._label_dir(DefaultLabelTag.ORIGINAL), exist_ok=True)

        # reconcile the loaded datastore file with any existing files in the path
        if not read_only:
            self._reconcile_datastore()

        if auto_reload:
            logger.info("Start observing external modifications on datastore (AUTO RELOAD)")
            # Image Dir
            include_patterns = [f"{self._datastore.image_path()}{os.path.sep}{ext}" for ext in [*extensions]]

            # Label Dir(s)
            label_dirs = self._datastore.labels_path()
            label_dirs[DefaultLabelTag.FINAL] = self._datastore.label_path(DefaultLabelTag.FINAL)
            label_dirs[DefaultLabelTag.ORIGINAL] = self._datastore.label_path(DefaultLabelTag.ORIGINAL)
            for label_dir in label_dirs.values():
                include_patterns.extend(f"{label_dir}{os.path.sep}{ext}" for ext in [*extensions])

            # Config
            include_patterns.append(self._datastore_config_path)

            self._handler = PatternMatchingEventHandler(patterns=include_patterns)
            self._handler.on_created = self._on_any_event
            self._handler.on_deleted = self._on_any_event
            self._handler.on_modified = self._on_modify_event

            try:
                self._ignore_event_count = 0
                self._ignore_event_config = False
                self._observer = PollingObserver() if self._is_on_mount(self._datastore.image_path()) else Observer()
                self._observer.schedule(self._handler, recursive=True, path=self._datastore_path)
                self._observer.start()
            except OSError as e:
                logger.error(
                    "Failed to start File watcher. "
                    "Local datastore will not update if images and labels are moved from datastore location."
                )
                logger.error(str(e))

    def name(self) -> str:
        """
        Dataset name (if one is assigned)

        Returns:
            name (str): Dataset name as string
        """
        return self._datastore.name

    def set_name(self, name: str):
        """
        Sets the dataset name in a standardized format (lowercase, no spaces).

            Parameters:
                name (str): Desired dataset name
        """
        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            self._datastore.name = name
            self._update_datastore_file()

    def description(self) -> str:
        """
        Gets the description field for the dataset

        :return description: str
        """
        return self._datastore.description

    def set_description(self, description: str):
        """
        Set a description for the dataset

        :param description: str
        """
        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            self._datastore.description = description
            self._update_datastore_file()

    def _to_id(self, file: str) -> Tuple[str, str]:
        ext = file_ext(file)
        extensions = [e.replace("*", "") for e in self._extensions]
        for e in extensions:
            if file.endswith(e):
                ext = e
        return (file[: -len(ext)] if ext else file), ext

    def _filename(self, id: str, ext: str) -> str:
        return id + ext

    @staticmethod
    def _check_info(info, max_depth: int = 16) -> None:
        """Client supplied image/label info is stored in the datastore file: it has to be readable again.

        Deeply nested values and strings that are not valid UTF-8 (lone surrogates) can be written but not parsed,
        which would leave the datastore unusable for every task and for the next server start.
        """
        stack = [(info, 0)]
        while stack:
            value, depth = stack.pop()
            if depth > max_depth:
                raise ValueError("Invalid info: too deeply nested")
            if isinstance(value, dict):
                stack.extend((k, depth + 1) for k in value.keys())
                stack.extend((v, depth + 1) for v in value.values())
            elif isinstance(value, (list, tuple)):
                stack.extend((v, depth + 1) for v in value)
            elif isinstance(value, str):
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError:
                    raise ValueError("Invalid info: text is not valid unicode")

    @staticmethod
    def _confine_path(dest: str, allowed_base: str) -> str:
        """Resolve ``dest`` and require it to stay inside ``allowed_base``.

        IDs and tags are concatenated into filesystem paths, so the resolved
        destination is checked before use. Raises :class:`ValueError` if
        it is not inside the allowed directory.
        """
        dest = os.path.realpath(dest)
        allowed_base = os.path.realpath(allowed_base)
        try:
            inside = os.path.commonpath([dest, allowed_base]) == allowed_base
        except ValueError:
            # e.g. Windows paths on different drives have no common path
            inside = False
        if not inside:
            raise UnsafeRequestError("Path outside the datastore directory")
        return dest

    def _validate_index(self, model: LocalDatastoreModel) -> None:
        """Check an index before installing it, including on a live reload."""
        model.base_path = self._datastore_path
        self._confine_path(model.image_path(), self._datastore_path)
        self._confine_path(model.label_path(None), self._datastore_path)
        for key, obj in model.objects.items():
            if not is_plain_filename(key) or not is_plain_filename(self._filename(key, obj.image.ext)):
                raise UnsafeRequestError("Invalid image in datastore index")
            for tag, label in obj.labels.items():
                if not is_plain_filename(tag) or not is_plain_filename(self._filename(key, label.ext)):
                    raise UnsafeRequestError("Invalid label in datastore index")

    def _label_dir(self, tag: str) -> str:
        if not is_plain_filename(tag):
            raise UnsafeRequestError("Invalid label tag")
        root = self._confine_path(self._datastore.label_path(None), self._datastore_path)
        path = os.path.join(root, tag)
        if os.path.islink(path):
            raise UnsafeRequestError("Invalid label directory")
        return self._confine_path(path, root)

    def _object_path(self, key: str, ext: str, tag: Optional[str] = None) -> str:
        """Check each use, since files can change after the index was loaded."""
        name = self._filename(key, ext)
        if not is_plain_filename(key) or not is_plain_filename(name):
            raise UnsafeRequestError("Invalid datastore file name")
        root = (
            self._label_dir(tag)
            if tag is not None
            else self._confine_path(self._datastore.image_path(), self._datastore_path)
        )
        path = os.path.join(root, name)
        if os.path.islink(path) or os.path.isdir(path):
            raise UnsafeRequestError("Expected a regular datastore file")
        return self._confine_path(path, root)

    def _write_destination(self, key: str, ext: str, tag: Optional[str] = None) -> str:
        """A destination may belong to only one record, even with compound extensions."""
        dest = self._object_path(key, ext, tag)
        name = os.path.normcase(os.path.basename(dest))
        for other, obj in self._datastore.objects.items():
            if other == key:
                continue
            record = obj.image if tag is None else obj.labels.get(tag)
            if record and os.path.normcase(self._filename(other, record.ext)) == name:
                raise DatastorePermissionError("This file belongs to a different datastore record")
        return dest

    @staticmethod
    def _copy_file(source: str, dest: str) -> None:
        # Stage on the same filesystem. A failed copy must leave the old file intact
        # and must not create an unowned file that blocks a retry.
        fd, staged = tempfile.mkstemp(dir=os.path.dirname(dest))
        os.close(fd)
        try:
            shutil.copy(source, staged)
            os.replace(staged, dest)
        finally:
            pathlib.Path(staged).unlink(missing_ok=True)

    def _to_bytes(self, file):
        return io.BytesIO(pathlib.Path(file).read_bytes())

    def _dataset_objects(self) -> Dict[str, ImageLabelModel]:
        return self._datastore.filter_by_tag(DefaultLabelTag.FINAL)

    def _dataset_pairs(self, limit_cases: Optional[int] = None) -> Dict[str, Dict[str, str]]:
        tag = DefaultLabelTag.FINAL
        objects = self._dataset_objects()
        limit = min(limit_cases, len(objects)) if limit_cases is not None else len(objects)
        return {
            key: {
                "image": self._object_path(key, obj.image.ext),
                "label": self._object_path(key, obj.labels[tag].ext, tag),
            }
            for key, obj in islice(objects.items(), limit)
        }

    def datalist(self, full_path=True) -> List[Dict[str, Any]]:
        """Return the image and final label pairs available for training."""
        pairs = list(self._dataset_pairs().values())
        if not full_path:
            root = os.path.realpath(self._datastore_path)
            pairs = [{k: os.path.relpath(v, root) for k, v in pair.items()} for pair in pairs]
        return pairs

    def get_image(self, image_id: str, params=None) -> Any:
        """
        Retrieve image object based on image id

        :param image_id: the desired image's id
        :param params: any optional params
        :return: return the "image"
        """
        uri = self.get_image_uri(image_id)
        return self._to_bytes(uri) if uri else None

    def get_image_uri(self, image_id: str) -> str:
        """
        Retrieve image uri based on image id

        :param image_id: the desired image's id
        :return: return the image uri
        """
        obj = self._datastore.objects.get(image_id)
        return self._object_path(image_id, obj.image.ext) if obj else ""

    def get_image_info(self, image_id: str) -> Dict[str, Any]:
        """
        Get the image information for the given image id

        :param image_id: the desired image id
        :return: image info as a list of dictionaries Dict[str, Any]
        """
        obj = self._datastore.objects.get(image_id)
        info = copy.deepcopy(obj.image.info) if obj else {}
        if obj:
            info["path"] = self._object_path(image_id, obj.image.ext)
        return info

    def get_label(self, label_id: str, label_tag: str, params=None) -> Any:
        """
        Retrieve image object based on label id

        :param label_id: the desired label's id
        :param label_tag: the matching label's tag
        :param params: any optional params
        :return: return the "label"
        """
        uri = self.get_label_uri(label_id, label_tag)
        return self._to_bytes(uri) if uri else None

    def get_label_uri(self, label_id: str, label_tag: str) -> str:
        """
        Retrieve label uri based on image id

        :param label_id: the desired label's id
        :param label_tag: the matching label's tag
        :return: return the label uri
        """
        label = self._datastore.label(label_id, label_tag)
        return self._object_path(label_id, label.ext, label_tag) if label else ""

    def get_labels_by_image_id(self, image_id: str) -> Dict[str, str]:
        """
        Retrieve all label ids for the given image id

        :param image_id: the desired image's id
        :return: label ids mapped to the appropriate `LabelTag` as Dict[LabelTag, str]
        """
        obj = self._datastore.objects.get(image_id)
        return {tag: image_id for tag in obj.labels} if obj else {}

    def get_label_by_image_id(self, image_id: str, tag: str) -> str:
        """
        Retrieve label id for the given image id and tag

        :param image_id: the desired image's id
        :param tag: matching tag name
        :return: label id
        """
        return self.get_labels_by_image_id(image_id).get(tag, "")

    def get_label_info(self, label_id: str, label_tag: str) -> Dict[str, Any]:
        """
        Get the label information for the given label id

        :param label_id: the desired label id
        :param label_tag: the matching label tag
        :return: label info as a list of dictionaries Dict[str, Any]
        """
        label = self._datastore.label(label_id, label_tag)
        info: Dict[str, Any] = label.info if label else {}
        return info

    def get_labeled_images(self, label_tag: Optional[str] = None, labels: Optional[List[str]] = None) -> List[str]:
        """
        Get all images that have a corresponding label

        :return: list of image ids List[str]
        """
        return [k for k, v in self._datastore.objects.items() if v.labels.get(DefaultLabelTag.FINAL)]

    def get_unlabeled_images(self, label_tag: Optional[str] = None, labels: Optional[List[str]] = None) -> List[str]:
        """
        Get all images that have no corresponding label

        :return: list of image ids List[str]
        """
        return [k for k, v in self._datastore.objects.items() if not v.labels.get(DefaultLabelTag.FINAL)]

    def list_images(self) -> List[str]:
        """
        Return list of image ids available in the datastore

        :return: list of image ids List[str]
        """
        return list(self._datastore.objects.keys())

    def get_dataset_archive(self, limit_cases: Optional[int]) -> str:
        """
        Retrieve ZIP archive of the full dataset containing images,
        labels and metadata

        :param limit_cases: limit the included cases to this number
        :return: path to ZIP archive of the full dataset
        """
        if limit_cases is not None and limit_cases < 1:
            raise UnsafeRequestError("limit_cases must be positive")

        # Keep the index, metadata and file contents consistent across server workers.
        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            pairs = self._dataset_pairs(limit_cases)
            if not pairs:
                raise ImageNotFoundException("No labeled cases to export")
            return self._write_archive(pairs)

    def _write_archive(self, pairs: Dict[str, Dict[str, str]]) -> str:
        # Metadata is subject to the same scope and case limit as the files.
        metadata = self._datastore.model_dump_json(
            exclude={"base_path"},
            include={"name": True, "description": True, "images_dir": True, "labels_dir": True, "objects": set(pairs)},
        )
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            try:
                with zipfile.ZipFile(temp_file, mode="w") as archive:
                    for pair in pairs.values():
                        for key, path in pair.items():
                            archive.write(path, arcname=os.path.join(key, os.path.basename(path)))
                    archive.writestr("metadata.json", metadata)
            except Exception:
                temp_file.close()
                os.unlink(temp_file.name)
                raise
            return temp_file.name

    def _on_any_event(self, event):
        if self._ignore_event_count:
            logger.debug(f"Ignoring event by count: {self._ignore_event_count} => {event}")
            self._ignore_event_count = max(self._ignore_event_count - 1, 0)
            return

        logger.debug(f"Event: {event}")
        self.refresh()

    def _on_modify_event(self, event):
        # handle modify events only for config path; rest ignored
        if event.src_path != self._datastore_config_path:
            return

        if self._ignore_event_config:
            self._ignore_event_config = False
            return

        self._init_from_datastore_file()

    def refresh(self):
        """
        Refresh the datastore based on the state of the files on disk
        """
        self._reconcile_datastore()

    def add_image(self, image_id: str, image_filename: str, image_info: Dict[str, Any]) -> str:
        id, image_ext = self._to_id(os.path.basename(image_filename))
        if not image_id:
            image_id = id

        logger.info(f"Adding Image: {image_id} => {image_filename}")
        name = self._filename(image_id, image_ext)
        self._check_info(image_info)

        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            existing = self._datastore.objects.get(image_id)
            dest = self._write_destination(image_id, image_ext)
            user = current_user.get() if self._local_ownership else None
            if user and not user.is_admin and (existing or os.path.exists(dest)):
                raise DatastorePermissionError("Only an administrator can replace an existing image")
            self._copy_file(image_filename, dest)

            image_info = image_info if image_info else {}
            image_info["ts"] = int(time.time())
            # image_info["checksum"] = file_checksum(dest)
            image_info["name"] = name

            image = DataModel(info=image_info, ext=image_ext)
            if existing:
                existing.image = image
            else:
                self._datastore.objects[image_id] = ImageLabelModel(image=image)
            self._update_datastore_file()
        logger.debug("Released the lock!")
        return image_id

    def remove_image(self, image_id: str) -> None:
        logger.info(f"Removing Image: {image_id}")

        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            obj = self._datastore.objects.get(image_id)
            if not obj:
                raise ImageNotFoundException(f"Image {image_id} not found")

            # Validate the entire set first, before removing even one label.
            image = self._object_path(image_id, obj.image.ext)
            labels = [self._object_path(image_id, label.ext, tag) for tag, label in obj.labels.items()]
            for path in [*labels, image]:
                pathlib.Path(path).unlink(missing_ok=True)

            del self._datastore.objects[image_id]
            self._update_datastore_file()

    def _check_label_owner(self, label: Optional[LabelModel], dest: str = "") -> str:
        user = current_user.get() if self._local_ownership else None
        if label or (dest and os.path.exists(dest)):
            owner = label.owner if label else ""
            if user and not user.is_admin and (not owner or owner != user.username):
                raise DatastorePermissionError("Only the label author or an administrator can change this label")
            return owner
        return user.username if user else ""

    def save_label(self, image_id: str, label_filename: str, label_tag: str, label_info: Dict[str, Any]) -> str:
        """
        Save a label for the given image id and return the newly saved label's id

        :param image_id: the image id for the label
        :param label_filename: the path to the label file
        :param label_tag: the tag for the label
        :param label_info: additional info for the label
        :return: the label id for the given label filename
        """
        logger.info(f"Saving Label for Image: {image_id}; Tag: {label_tag}; Info: {label_info}")
        _, label_ext = self._to_id(os.path.basename(label_filename))
        self._check_info(label_info)
        name = self._filename(image_id, label_ext)
        if not is_plain_filename(label_tag):
            raise UnsafeRequestError("Invalid label tag")
        with self._lock:
            # Reload under the same lock as the check and write, including across server workers.
            self._init_from_datastore_file(throw_exception=True)
            obj = self._datastore.objects.get(image_id)
            if not obj:
                raise ImageNotFoundException(f"Image {image_id} not found")
            dest = self._write_destination(image_id, label_ext, label_tag)
            label = obj.labels.get(label_tag)
            owner = self._check_label_owner(label, dest)
            if label and label.ext != label_ext and os.path.exists(dest):
                raise DatastorePermissionError("The new label format would replace an existing file")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            self._copy_file(label_filename, dest)

            label_info = label_info if label_info else {}
            label_info["ts"] = int(time.time())
            # label_info["checksum"] = file_checksum(dest)
            label_info["name"] = name

            obj.labels[label_tag] = LabelModel(info=label_info, ext=label_ext, owner=owner)
            logger.info(f"Label Info: {label_info}")
            self._update_datastore_file()
        logger.debug("Release the lock!")
        return image_id

    def remove_label(self, label_id: str, label_tag: str) -> None:
        logger.info(f"Removing label: {label_id} => {label_tag}")
        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            label = self._datastore.label(label_id, label_tag)
            if label:
                pathlib.Path(self._object_path(label_id, label.ext, label_tag)).unlink(missing_ok=True)
                del self._datastore.objects[label_id].labels[label_tag]
                self._update_datastore_file()

    def update_image_info(self, image_id: str, info: Dict[str, Any]) -> None:
        """
        Update (or create a new) info tag for the desired image

        :param image_id: the id of the image we want to add/update info
        :param info: a dictionary of custom image information Dict[str, Any]
        """
        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            obj = self._datastore.objects.get(image_id)
            if not obj:
                raise ImageNotFoundException(f"Image {image_id} not found")

            self._check_info(info)
            obj.image.info.update(info)
            self._update_datastore_file()

    def update_label_info(self, label_id: str, label_tag: str, info: Dict[str, Any]) -> None:
        """
        Update (or create a new) info tag for the desired label

        :param label_id: the id of the label we want to add/update info
        :param label_tag: the matching label tag
        :param info: a dictionary of custom label information Dict[str, Any]
        """
        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            label = self._datastore.label(label_id, label_tag)
            if not label:
                raise LabelNotFoundException(f"Label: {label_id} Tag: {label_tag} not found")

            self._check_info(info)
            self._check_label_owner(label)
            label.info.update(info)
            self._update_datastore_file()

    def _list_files(self, path, patterns):
        files = os.listdir(path)

        filtered = dict()
        for pattern in patterns:
            matching = fnmatch.filter(files, pattern)
            for file in matching:
                dest = os.path.join(path, file)
                if is_plain_filename(file) and not os.path.islink(dest) and os.path.isfile(dest):
                    filtered[file] = file
        return filtered

    def _reconcile_datastore(self):
        with self._lock:
            self._init_from_datastore_file(throw_exception=True)
            self._reconcile_files()

    def _reconcile_files(self):
        logger.debug("reconcile datastore...")
        invalidate = 0
        invalidate += self._remove_non_existing()
        invalidate += self._add_non_existing_images()

        labels_dir = self._confine_path(self._datastore.label_path(None), self._datastore_path)
        logger.debug(f"Labels Dir {labels_dir}")

        tags = [e.name for e in os.scandir(labels_dir) if e.is_dir(follow_symlinks=False) and is_plain_filename(e.name)]
        logger.debug(f"Label Tags: {tags}")
        for tag in tags:
            invalidate += self._add_non_existing_labels(tag)

        invalidate += self._remove_non_existing()

        logger.info(f"Invalidate count: {invalidate}")
        if invalidate:
            logger.debug("Save datastore file to disk")
            self._update_datastore_file()
        else:
            logger.debug("No changes needed to flush to disk")

    def _add_non_existing_images(self) -> int:
        invalidate = 0
        self._init_from_datastore_file()

        local_images = self._list_files(
            self._confine_path(self._datastore.image_path(), self._datastore_path), self._extensions
        )

        image_ids = list(self._datastore.objects.keys())
        for image_file in local_images:
            image_id, image_ext = self._to_id(image_file)
            if not is_plain_filename(image_id):
                continue
            if image_id not in image_ids:
                logger.info(f"Adding New Image: {image_id} => {image_file}")

                name = self._filename(image_id, image_ext)
                image_info = {
                    "ts": int(time.time()),
                    # "checksum": file_checksum(os.path.join(self._datastore.image_path(), name)),
                    "name": name,
                }

                invalidate += 1
                self._datastore.objects[image_id] = ImageLabelModel(image=DataModel(info=image_info, ext=image_ext))

        return invalidate

    def _add_non_existing_labels(self, tag) -> int:
        invalidate = 0
        self._init_from_datastore_file()

        local_labels = self._list_files(self._label_dir(tag), self._extensions)

        image_ids = list(self._datastore.objects.keys())
        for label_file in local_labels:
            label_id, label_ext = self._to_id(label_file)

            obj = self._datastore.objects.get(label_id)
            if not obj or label_id not in image_ids:
                logger.warning(f"IGNORE:: No matching image exists for '{label_id}' to add [{label_file}]")
                continue

            if not obj.labels.get(tag):
                logger.info(f"Adding New Label: {tag} => {label_id} => {label_file}")

                name = self._filename(label_id, label_ext)
                label_info = {
                    "ts": int(time.time()),
                    # "checksum": file_checksum(os.path.join(self._datastore.label_path(tag), name)),
                    "name": name,
                }

                self._datastore.objects[label_id].labels[tag] = LabelModel(info=label_info, ext=label_ext)
                invalidate += 1

        return invalidate

    def _remove_non_existing(self) -> int:
        invalidate = 0
        self._init_from_datastore_file()

        objects: Dict[str, ImageLabelModel] = {}
        for image_id, obj in self._datastore.objects.items():
            if not os.path.isfile(self._object_path(image_id, obj.image.ext)):
                logger.info(f"Removing non existing Image Id: {image_id}")
                invalidate += 1
            else:
                labels: Dict[str, LabelModel] = {}
                for tag, label in obj.labels.items():
                    if not os.path.isfile(self._object_path(image_id, label.ext, tag)):
                        logger.info(f"Removing non existing Label Id: '{image_id}' for '{tag}'")
                        invalidate += 1
                    else:
                        labels[tag] = label
                obj.labels.clear()
                obj.labels.update(labels)
                objects[image_id] = obj

        self._datastore.objects.clear()
        self._datastore.objects.update(objects)
        return invalidate

    def _init_from_datastore_file(self, throw_exception=False):
        try:
            with self._lock:
                logger.debug("Acquired the lock!")
                if os.path.exists(self._datastore_config_path):
                    ts = os.stat(self._datastore_config_path).st_mtime_ns
                    if self._config_ts != ts:
                        logger.debug(f"Reload Datastore; old ts: {self._config_ts}; new ts: {ts}")
                        with open(self._datastore_config_path) as fp:
                            model = LocalDatastoreModel.model_validate_json(fp.read())
                        self._validate_index(model)
                        self._datastore = model
                        self._config_ts = ts
            logger.debug("Release the Lock...")
        except ValueError as e:
            logger.error(f"+++ Failed to load datastore => {e}")
            if throw_exception:
                raise e

    def _update_datastore_file(self):
        with self._lock:
            self._ignore_event_config = True
            # Serialize first so a failure leaves the previous index intact.
            content = json.dumps(self._datastore.model_dump(exclude={"base_path"}), indent=2, default=str)
            with open(self._datastore_config_path, "w") as f:
                f.write(content)
            self._config_ts = os.stat(self._datastore_config_path).st_mtime_ns

    def _is_on_mount(self, path):
        while True:
            if path == os.path.dirname(path):
                return False
            elif os.path.ismount(path):
                return True
            path = os.path.dirname(path)

    def status(self) -> Dict[str, Any]:
        tags: dict = {}
        for obj in self._datastore.objects.values():
            for tag, _ in obj.labels.items():
                tags[tag] = tags.get(tag, 0) + 1

        return {
            "total": len(self.list_images()),
            "completed": len(self.get_labeled_images()),
            "label_tags": tags,
        }

    def json(self):
        return self._datastore.model_dump(exclude={"base_path"})
