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
from enum import Enum
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.background import BackgroundTasks
from fastapi.responses import FileResponse, Response
from requests_toolbelt import MultipartEncoder

from monailabel.config import RBAC_USER, settings
from monailabel.datastore.dicom import DICOMWebDatastore
from monailabel.datastore.utils.convert import binary_to_image, nifti_to_dicom_seg
from monailabel.endpoints.session import session_for_user
from monailabel.endpoints.user.auth import RBAC, User, can_annotate
from monailabel.interfaces.app import MONAILabelApp
from monailabel.interfaces.datastore import DatastoreImageId
from monailabel.interfaces.utils.app import app_instance
from monailabel.utils.others.generic import UnsafeRequestError, get_mime_type, is_plain_filename, remove_file

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/infer",
    tags=["Infer"],
    responses={
        404: {"description": "Not found"},
        200: {
            "description": "OK",
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "points": {
                                "type": "string",
                                "description": "Reserved for future; Currently it will be empty",
                            },
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": "The result NIFTI image which will have segmentation mask",
                            },
                        },
                    },
                    "encoding": {
                        "points": {"contentType": "text/plain"},
                        "file": {"contentType": "application/octet-stream"},
                    },
                },
                "application/json": {"schema": {"type": "string", "example": "{}"}},
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
                "application/dicom": {"schema": {"type": "string", "format": "binary"}},
            },
        },
    },
)


class ResultType(str, Enum):
    image = "image"
    json = "json"
    all = "all"
    dicom_seg = "dicom_seg"


def send_response(datastore, result, output, background_tasks):
    res_img = result.get("file") if result.get("file") else result.get("label")
    res_tag = result.get("tag")
    res_json = result.get("params")

    if res_img:
        if not os.path.exists(res_img):
            res_img = datastore.get_label_uri(res_img, res_tag)
        else:
            background_tasks.add_task(remove_file, res_img)

    if output == "json":
        return res_json

    if output == "image":
        return FileResponse(res_img, media_type=get_mime_type(res_img), filename=os.path.basename(res_img))

    if output == "dicom_seg":
        res_dicom_seg = result.get("dicom_seg")
        if res_dicom_seg is None:
            raise HTTPException(status_code=500, detail="Error processing inference")
        else:
            return FileResponse(res_dicom_seg, media_type="application/dicom", filename=os.path.basename(res_dicom_seg))

    res_fields = dict()
    res_fields["params"] = (None, json.dumps(res_json), "application/json")
    if res_img and os.path.exists(res_img):
        res_fields["image"] = (os.path.basename(res_img), open(res_img, "rb"), get_mime_type(res_img))
    else:
        logger.info(f"Return only Result Json as Result Image is not available: {res_img}")
        return res_json

    return_message = MultipartEncoder(fields=res_fields)
    return Response(content=return_message.to_string(), media_type=return_message.content_type)


def parse_infer_params(params):
    """Only the endpoint selects the image, uploaded files and session."""
    if not isinstance(params, dict) or "image" in params or "session" in params:
        raise HTTPException(status_code=400, detail="Use the image, file or session_id input for inference")
    if "label_tag" in params and not is_plain_filename(params["label_tag"]):
        raise HTTPException(status_code=400, detail="Invalid label tag")
    # Slicer sends the active segment name in JSON. Keep names separate from the
    # label file consumed by image readers, including for a bare filename.
    params = params.copy()
    label = params.pop("label", None)
    if label is not None and label != "":
        if not is_plain_filename(label):
            raise HTTPException(status_code=400, detail="Upload label files as multipart data")
        params["label_name"] = label
    return params


def run_inference(
    background_tasks: BackgroundTasks,
    model: str,
    image: str = "",
    session_id: str = "",
    params: str = Form("{}"),
    file: UploadFile = File(None),
    label: UploadFile = File(None),
    output: Optional[ResultType] = None,
    can_save_label: bool = True,
    user: Optional[User] = None,
):
    request: Dict[str, Any] = {"model": model, "image": DatastoreImageId(image)}

    if not file and not image and not session_id:
        raise HTTPException(status_code=500, detail="Neither Image nor File not Session ID input is provided")

    p = parse_infer_params(json.loads(params) if params else {})
    instance: MONAILabelApp = app_instance()
    request.update(instance.info().get("config", {}).get("infer", {}))
    request.update(p)

    if file:
        file_ext = "".join(pathlib.Path(file.filename).suffixes) if file.filename else ".nii.gz"
        image_file = tempfile.NamedTemporaryFile(suffix=file_ext).name

        with open(image_file, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            request["image"] = image_file
            background_tasks.add_task(remove_file, image_file)

    if label:
        file_ext = "".join(pathlib.Path(label.filename).suffixes) if label.filename else ".nii.gz"
        label_file = tempfile.NamedTemporaryFile(suffix=file_ext).name

        with open(label_file, "wb") as buffer:
            shutil.copyfileobj(label.file, buffer)
            background_tasks.add_task(remove_file, label_file)

        # if binary file received, e.g. scribbles from OHIF - then convert using reference image
        if file_ext == ".bin":
            image_uri = instance.datastore().get_image_uri(image)
            label_file = binary_to_image(image_uri, label_file)

        request["label"] = label_file

    # saving the result as a label of the image is a datastore write: same role as PUT /datastore/label
    if not can_save_label:
        request["save_label"] = False

    if session_id:
        # only the user who created the session (or an admin) can run inference on its image
        session = session_for_user(instance.sessions(), session_id, user, update_ts=True)
        if session:
            request["image"] = session.image
            request["session"] = session.to_json()
        elif not request.get("image"):
            raise HTTPException(status_code=404, detail=f"Session ({session_id}) Not Found")

    logger.info(f"Infer Request: {request}")
    try:
        result = instance.infer(request)
    except UnsafeRequestError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if result is None:
        raise HTTPException(status_code=500, detail="Failed to execute infer")

    # Dicom Seg Integration
    if output == "dicom_seg":
        dicom_seg_file = None
        if not isinstance(instance.datastore(), DICOMWebDatastore):
            raise HTTPException(status_code=500, detail="DICOM SEG format is not supported in a non-DICOM datastore")
        elif p.get("label_info") is None:
            raise HTTPException(status_code=404, detail="Parameters for DICOM SEG inference cannot be empty!")
        # Transform image uri to id (similar to _to_id in local datastore)
        image_uri = instance.datastore().get_image_uri(image)
        suffixes = [".nii", ".nii.gz", ".nrrd"]
        image_path = [image_uri.replace(suffix, "") for suffix in suffixes if image_uri.endswith(suffix)][0]
        res_img = result.get("file") if result.get("file") else result.get("label")
        dicom_seg_file = nifti_to_dicom_seg(image_path, res_img, p.get("label_info"))
        result["dicom_seg"] = dicom_seg_file

    return send_response(instance.datastore(), result, output, background_tasks)


@router.post("/{model}", summary=f"{RBAC_USER}Run Inference for supported model")
async def api_run_inference(
    background_tasks: BackgroundTasks,
    model: str,
    image: str = "",
    session_id: str = "",
    params: str = Form("{}"),
    file: UploadFile = File(None),
    label: UploadFile = File(None),
    output: Optional[ResultType] = None,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER)),
):
    return run_inference(
        background_tasks, model, image, session_id, params, file, label, output, can_annotate(user), user
    )
