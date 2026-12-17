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
import logging
import os
import pathlib
import shutil
import tempfile
from contextlib import contextmanager
from enum import Enum
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.background import BackgroundTasks
from fastapi.responses import FileResponse

from monailabel.config import RBAC_ADMIN, RBAC_ANNOTATOR, RBAC_USER, settings
from monailabel.endpoints.user.auth import RBAC, User
from monailabel.interfaces.app import MONAILabelApp
from monailabel.interfaces.datastore import Datastore, DefaultLabelTag
from monailabel.interfaces.utils.app import app_instance
from monailabel.utils.others.generic import (
    UnsafeRequestError,
    check_image_file,
    file_checksum,
    get_mime_type,
    is_plain_filename,
    remove_file,
)

logger = logging.getLogger(__name__)
train_tasks: List = []
train_process: Dict = dict()

router = APIRouter(
    prefix="/datastore",
    tags=["Datastore"],
    responses={404: {"description": "Not found"}},
)


class ResultType(str, Enum):
    train = "train"
    stats = "stats"
    all = "all"


def datastore(output: Optional[ResultType] = None):
    d: Datastore = app_instance().datastore()
    output = output if output else ResultType.stats

    logger.debug(f"output type: {output}")
    if output == ResultType.all:
        return d.json()
    if output == ResultType.train:
        return d.datalist()
    return d.status()


# image file types accepted by PUT /datastore/image, in addition to MONAI_LABEL_DATASTORE_FILE_EXT
IMAGE_EXTENSIONS = (
    ".nii.gz",
    ".nii",
    ".nrrd",
    ".mha",
    ".dcm",
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".svs",
    ".ndpi",
    ".npy",
)


@contextmanager
def _upload(upload: UploadFile, suffix: str, name: str):
    # Clean up rejected writes too. Response background tasks only run on success.
    if not is_plain_filename("upload" + suffix):
        raise HTTPException(status_code=400, detail=f"Invalid {name} file name")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "upload" + suffix)
        with open(path, "wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        try:
            check_image_file(path, name)
        except UnsafeRequestError as e:
            raise HTTPException(status_code=400, detail=str(e))
        yield path


def _upload_params(params: str, user: Optional[str]) -> Dict[str, Any]:
    try:
        parsed = json.loads(params) if params else {}
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid upload metadata")
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="Upload metadata must be an object")
    if user:
        parsed["user"] = user
    return parsed


def add_image(
    background_tasks: BackgroundTasks,
    image: Optional[str] = None,
    params: str = Form("{}"),
    file: UploadFile = File(...),
    user: Optional[str] = None,
):
    logger.info(f"Image: {image}; File: {file}; params: {params}")
    file_ext = "".join(pathlib.Path(file.filename).suffixes) if file.filename else ".nii.gz"

    image_id = image if image else os.path.basename(file.filename).replace(file_ext, "")
    # The image ID (given, or taken from the file name) and the extension become the file name in the datastore:
    # a plain, visible name with one of the datastore's image extensions (never e.g. ".env" or "x.py").
    image_id = os.path.basename(image_id)
    if not is_plain_filename(image_id) or image_id.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid image ID")
    allowed = tuple(e.lstrip("*").lower() for e in settings.MONAI_LABEL_DATASTORE_FILE_EXT) + IMAGE_EXTENSIONS
    if not f"{image_id}{file_ext}".lower().endswith(allowed):
        raise HTTPException(status_code=400, detail=f"Invalid image file extension: {file_ext!r}")
    instance: MONAILabelApp = app_instance()
    save_params = _upload_params(params, user)
    with _upload(file, file_ext, "image") as image_file:
        image_id = instance.datastore().add_image(image_id, image_file, save_params)
    return {"image": image_id}


def remove_image(id: str, user: Optional[str] = None):
    logger.info(f"Removing Image: {id} by {user}")
    instance: MONAILabelApp = app_instance()
    instance.datastore().remove_image(id)
    return {}


def save_label(
    background_tasks: BackgroundTasks,
    image: str,
    params: str = Form("{}"),
    tag: str = DefaultLabelTag.FINAL.value,
    label: UploadFile = File(...),
    user: Optional[str] = None,
):
    logger.info(f"Saving Label for {image} for tag: {tag} by {user}")
    tag = tag or DefaultLabelTag.FINAL.value
    if not is_plain_filename(tag):
        raise HTTPException(status_code=400, detail="Invalid label tag")
    file_ext = "".join(pathlib.Path(label.filename).suffixes) if label.filename else ".nii.gz"
    allowed = tuple(e.lstrip("*").lower() for e in settings.MONAI_LABEL_DATASTORE_FILE_EXT) + IMAGE_EXTENSIONS
    if not file_ext.lower().endswith(allowed + (".json", ".xml", ".csv", ".bin", ".geojson")):
        raise HTTPException(status_code=400, detail="Invalid label file extension")

    instance: MONAILabelApp = app_instance()
    save_params = _upload_params(params, user)
    with _upload(label, file_ext, "label") as label_file:
        label_id = instance.datastore().save_label(image, label_file, tag, save_params)
    res = instance.on_save_label(image, label_id)
    res = res if res else {}
    res.update(
        {
            "image": image,
            "label": label_id,
        }
    )
    return res


def remove_label(id: str, tag: str, user: Optional[str] = None):
    logger.info(f"Removing Label: {id} by {user}")
    instance: MONAILabelApp = app_instance()
    instance.datastore().remove_label(id, tag)
    return {}


CHECKSUM_ALGORITHMS = ("SHA256", "SHA512", "MD5")


def parse_checksum(check_sum: str):
    """Split ``[ALGO:]HEXDIGEST`` (default algorithm SHA256) into ``(ALGO, hexdigest)``, as written by file_checksum."""
    algo, sep, digest = check_sum.strip().partition(":")
    if not sep:
        algo, digest = "SHA256", algo
    return algo.upper(), digest.lower()


def download_image(image: str, check_only=False, check_sum=None):
    instance: MONAILabelApp = app_instance()
    image = instance.datastore().get_image_uri(image)

    if not os.path.isfile(image):
        logger.error(f"Image NOT Found or is a directory: {image}")
        raise HTTPException(status_code=404, detail="Image NOT Found or is a directory")

    if check_only:
        if check_sum:
            algo, digest = parse_checksum(check_sum)
            if algo not in CHECKSUM_ALGORITHMS:
                raise HTTPException(status_code=400, detail=f"Unsupported checksum algorithm: {algo}")
            if file_checksum(image, algo=algo) != f"{algo}:{digest}":
                raise HTTPException(status_code=404, detail="Image NOT Found (checksum failed)")
        return {}
    return FileResponse(image, media_type=get_mime_type(image), filename=os.path.basename(image))


def download_label(label: str, tag: str, check_only=False):
    instance: MONAILabelApp = app_instance()
    label = instance.datastore().get_label_uri(label, tag)
    if not os.path.isfile(label):
        logger.error(f"Label NOT Found or is a directory: {label}")
        raise HTTPException(status_code=404, detail="Label NOT Found or is a directory")

    if check_only:
        return {}
    return FileResponse(label, media_type=get_mime_type(label), filename=os.path.basename(label))


def get_image_info(image: str):
    instance: MONAILabelApp = app_instance()
    return instance.datastore().get_image_info(image)


def update_image_info(image: str, info: str = Form("{}"), user: Optional[str] = None):
    logger.info(f"Update Image Info: {image} by {user}")

    instance: MONAILabelApp = app_instance()
    i = json.loads(info)
    if user:
        i["user"] = user
    return instance.datastore().update_image_info(image, i)


def get_label_info(label: str, tag: str):
    instance: MONAILabelApp = app_instance()
    return instance.datastore().get_label_info(label, tag)


def update_label_info(label: str, tag: str, info: str = Form("{}"), user: Optional[str] = None):
    logger.info(f"Update Label Info: {label} for {tag} by {user}")

    instance: MONAILabelApp = app_instance()
    i = json.loads(info)
    if user:
        i["user"] = user
    return instance.datastore().update_label_info(label, tag, i)


def download_dataset(background_tasks: BackgroundTasks, limit_cases: Optional[int] = None):
    instance: MONAILabelApp = app_instance()
    path = instance.datastore().get_dataset_archive(limit_cases)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="ZIP archive NOT Found")
    # the archive is a temporary copy of the whole dataset: remove it once it has been sent
    background_tasks.add_task(remove_file, path)
    return FileResponse(path, media_type=get_mime_type(path), filename="dataset.zip")


@router.get("/", summary=f"{RBAC_USER}Get All Images/Labels from datastore")
async def api_datastore(
    output: Optional[ResultType] = None,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER)),
):
    return datastore(output)


@router.put("/", summary=f"{RBAC_ANNOTATOR}Upload new Image", include_in_schema=False, deprecated=True)
@router.put("/image", summary=f"{RBAC_ANNOTATOR}Upload new Image")
async def api_add_image(
    background_tasks: BackgroundTasks,
    image: Optional[str] = None,
    params: str = Form("{}"),
    file: UploadFile = File(...),
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR)),
):
    return add_image(background_tasks, image, params, file, user.username)


@router.delete(
    "/", summary=f"{RBAC_ADMIN}Remove Image and corresponding labels", include_in_schema=False, deprecated=True
)
@router.delete("/image", summary=f"{RBAC_ADMIN}Remove Image and corresponding labels")
async def api_remove_image(id: str, user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ADMIN))):
    return remove_image(id, user.username)


@router.head("/image", summary=f"{RBAC_USER}Check If Image Exists")
async def api_check_image(
    image: str,
    check_sum: Optional[str] = None,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER)),
):
    return download_image(image, check_only=True, check_sum=check_sum)


@router.get("/image", summary=f"{RBAC_USER}Download Image")
async def api_download_image(image: str, user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER))):
    return download_image(image)


@router.get("/image/info", summary=f"{RBAC_USER}Get Image Info")
async def api_get_image_info(image: str, user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER))):
    return get_image_info(image)


@router.put("/image/info", summary=f"{RBAC_ANNOTATOR}Update Image Info")
async def api_put_image_info(
    image: str,
    info: str = Form("{}"),
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR)),
):
    return update_image_info(image, info, user.username)


@router.put("/label", summary=f"{RBAC_ANNOTATOR}Save Finished Label")
async def api_save_label(
    background_tasks: BackgroundTasks,
    image: str,
    params: str = Form("{}"),
    tag: str = DefaultLabelTag.FINAL.value,
    label: UploadFile = File(...),
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR)),
):
    return save_label(background_tasks, image, params, tag, label, user.username)


@router.delete("/label", summary=f"{RBAC_ADMIN}Remove Label")
async def api_remove_label(id: str, tag: str, user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ADMIN))):
    return remove_label(id, tag, user.username)


@router.head("/label", summary=f"{RBAC_USER}Check If Label Exists")
async def api_check_label(image: str, tag: str, user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER))):
    return download_label(image, tag, check_only=True)


@router.get("/label", summary=f"{RBAC_USER}Download Label")
async def api_download_label(label: str, tag: str, user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER))):
    return download_label(label, tag)


@router.get("/label/info", summary=f"{RBAC_USER}Get Label Info")
async def api_get_label_info(label: str, tag: str, user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER))):
    return get_label_info(label, tag)


@router.put("/label/info", summary=f"{RBAC_ANNOTATOR}Update Label Info")
async def api_put_label_info(
    label: str,
    tag: str,
    info: str = Form("{}"),
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR)),
):
    return update_label_info(label, tag, info, user.username)


@router.put("/updatelabelinfo", summary=f"{RBAC_ANNOTATOR}Update label info", include_in_schema=False, deprecated=True)
async def api_update_label_info(
    label: str,
    tag: str,
    params: str = Form("{}"),
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR)),
):
    return update_label_info(label, tag, params, user.username)


@router.get("/dataset", summary=f"{RBAC_ANNOTATOR}Download full dataset as ZIP archive")
async def api_download_dataset(
    background_tasks: BackgroundTasks,
    limit_cases: Optional[int] = Query(None, gt=0),
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR)),
):
    return download_dataset(background_tasks, limit_cases)
