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

import logging
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse

from monailabel.config import RBAC_ADMIN, settings
from monailabel.endpoints.user.auth import RBAC, User
from monailabel.interfaces.app import MONAILabelApp
from monailabel.interfaces.utils.app import app_instance
from monailabel.utils.others.generic import file_checksum, file_ext, get_mime_type

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/model",
    tags=["Model"],
    responses={404: {"description": "Not found"}},
)


def model_info(model: str):
    instance: MONAILabelApp = app_instance()
    info = instance.model_info(model)
    if not info:
        raise HTTPException(status_code=404, detail=f"Model File NOT Found for {model}")
    return info


def download_model(model: str):
    logger.info(f"Download model file for: {model}")

    instance: MONAILabelApp = app_instance()
    file = instance.model_file(model)
    if not file or not os.path.exists(file):
        raise HTTPException(status_code=404, detail=f"Model File NOT Found for {model}")

    filename = f"{model}{file_ext(file)}"
    return FileResponse(file, media_type=get_mime_type(file), filename=filename)


def update_model(model: str, file: UploadFile):
    expected = settings.MONAI_LABEL_MODEL_UPLOAD_SHA256.get(model)
    if not settings.MONAI_LABEL_AUTH_ENABLE or not expected:
        raise HTTPException(status_code=403, detail="Model uploads are disabled for this model")

    destination = app_instance().model_file(model, validate=False)
    if not destination:
        raise HTTPException(status_code=404, detail="Model file is not configured")

    # Never deserialize an upload to decide whether to trust it. This also covers TorchScript models.
    # A subdirectory keeps the unverified upload out of the selectable model filenames.
    # Keep it on the same filesystem so publication is atomic.
    with tempfile.TemporaryDirectory(dir=Path(destination).parent) as staging:
        staged = Path(staging) / "upload"
        with staged.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        checksum = file_checksum(staged)
        if checksum != f"SHA256:{expected.lower()}":
            raise HTTPException(status_code=400, detail="Model file does not match the configured SHA-256")
        modified_time = int(staged.stat().st_mtime)
        os.replace(staged, destination)
        return {"checksum": checksum, "modified_time": modified_time}


def delete_model(model: str):
    logger.info(f"Delete model file for: {model}")

    instance: MONAILabelApp = app_instance()
    file = instance.model_file(model)
    if not file or not os.path.exists(file):
        raise HTTPException(status_code=404, detail=f"Model File NOT Found for {model}")

    shutil.move(file, f"{file}.{datetime.now().strftime('%Y%m%d_%H%M%S')}.deleted")
    return {}


@router.get("/{model}", summary=f"{RBAC_ADMIN}Download Latest Model Weights")
async def api_download_model(
    model: str,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ADMIN)),
):
    return download_model(model)


@router.get("/info/{model}", summary=f"{RBAC_ADMIN}Get CheckSum/Details for the Latest Model File")
async def api_model_info(
    model: str,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ADMIN)),
):
    return model_info(model)


@router.put("/{model}", summary=f"{RBAC_ADMIN}Upload/Update Model File")
def api_update_model(
    model: str,
    file: UploadFile,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ADMIN)),
):
    return update_model(model, file)


@router.delete("/{model}", summary=f"{RBAC_ADMIN}Delete Model File")
async def api_delete_model(
    model: str,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_ADMIN)),
):
    return delete_model(model)
