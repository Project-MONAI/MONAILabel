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
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.background import BackgroundTasks
from fastapi.responses import FileResponse

from monailabel.config import RBAC_USER, settings
from monailabel.endpoints.user.auth import RBAC, User
from monailabel.interfaces.app import MONAILabelApp
from monailabel.interfaces.utils.app import app_instance
from monailabel.utils.others.generic import get_basename, get_mime_type, remove_file
from monailabel.utils.sessions import Sessions

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/session",
    tags=["Session"],
    responses={404: {"description": "Not found"}},
)


def can_access_session(session_info, user: Optional[User]) -> bool:
    """With authentication enabled a session belongs to the user who created it; the admin role may use any."""
    if not settings.MONAI_LABEL_AUTH_ENABLE:
        return True
    if user is None:
        return False
    if settings.MONAI_LABEL_AUTH_ROLE_ADMIN in user.roles:
        return True
    return bool(session_info.owner) and session_info.owner == user.username


def session_for_user(sessions: Optional[Sessions], session_id: str, user: Optional[User], update_ts: bool = False):
    """The session ``session_id`` if ``user`` may use it; None otherwise, exactly as for an unknown id.

    A session id is not a secret (it is part of urls and logs), so knowing one is not enough to read, use,
    keep alive or delete the image that another user uploaded.
    """
    if sessions is None:
        return None

    session_info = sessions.get_session(session_id, update_ts=False)
    if session_info is None:
        return None
    if not can_access_session(session_info, user):
        logger.warning(f"Session {session_id} is not accessible for user: {user.username if user else None}")
        return None
    if update_ts:
        session_info = sessions.get_session(session_id, update_ts=True)
    return session_info


def get_session(session_id: str, update_ts: bool = False, image: bool = False, user: Optional[User] = None):
    instance: MONAILabelApp = app_instance()
    sessions: Sessions = instance.sessions()
    if sessions is None:
        logger.error("Session Feature is Not Enabled")
        raise HTTPException(status_code=406, detail="Session Feature is Not Enabled")

    session_info = session_for_user(sessions, session_id, user, update_ts=update_ts)
    if session_info:
        if image:
            return FileResponse(
                session_info.image,
                media_type=get_mime_type(session_info.image),
                filename=get_basename(session_info.image),
            )
        return session_info.to_json()
    raise HTTPException(status_code=404, detail=f"Session ({session_id}) Not Found")


def create_session(
    background_tasks: BackgroundTasks,
    uncompress: bool = False,
    expiry: int = 0,
    files: List[UploadFile] = File(...),
    user: Optional[User] = None,
):
    instance: MONAILabelApp = app_instance()
    sessions: Sessions = instance.sessions()
    if sessions is None:
        logger.error("Session Feature is Not Enabled")
        raise HTTPException(status_code=406, detail="Session Feature is Not Enabled")

    logger.info(f"Uncompress: {uncompress}; Expiry: {expiry}")
    logger.info(f"Request Files: {files}")

    received_dir = tempfile.NamedTemporaryFile().name
    os.makedirs(received_dir, exist_ok=True)

    input_image = ""
    total_files = 0
    for f in files:
        basename = get_basename(f.filename) if f.filename else tempfile.NamedTemporaryFile().name
        input_image = os.path.join(received_dir, basename)
        with open(input_image, "wb") as fb:
            shutil.copyfileobj(f.file, fb)

        total_files += 1
        logger.info(f"{total_files} => {f} => {input_image}")

    if total_files > 1:
        logger.info(f"Input has multiple files; Saving ALL into: {received_dir}")
        input_image = received_dir

    try:
        owner = user.username if user and settings.MONAI_LABEL_AUTH_ENABLE else ""
        session_id, session_info = sessions.add_session(input_image, expiry, uncompress, owner=owner)
    except ValueError as e:
        logger.error(f"Failed to create session: {e}")
        remove_file(received_dir)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception:
        remove_file(received_dir)
        raise
    background_tasks.add_task(remove_file, received_dir)

    if total_files == 0:
        raise HTTPException(status_code=404, detail="Image(s) Not Found")

    logger.info(f"Session ID: {session_id}; Info: {session_info.to_str()}")
    return {"session_id": session_id, "session_info": session_info.to_json()}


def remove_session(session_id: str, user: Optional[User] = None):
    instance: MONAILabelApp = app_instance()
    sessions: Sessions = instance.sessions()
    if sessions is None:
        logger.error("Session Feature is Not Enabled")
        raise HTTPException(status_code=406, detail="Session Feature is Not Enabled")

    session_info = session_for_user(sessions, session_id, user)
    if session_info:
        sessions.remove_session(session_id)
        return session_info.to_json()
    raise HTTPException(status_code=404, detail="Session Not Found")


@router.get("/{session_id}", summary=f"{RBAC_USER}Get Session ID")
async def api_get_session(
    session_id: str,
    update_ts: bool = False,
    image: bool = False,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER)),
):
    return get_session(session_id, update_ts, image, user)


@router.put("/", summary=f"{RBAC_USER}Create new session with Image")
async def api_create_session(
    background_tasks: BackgroundTasks,
    uncompress: bool = False,
    expiry: int = 0,
    files: List[UploadFile] = File(...),
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER)),
):
    return create_session(background_tasks, uncompress, expiry, files, user)


@router.delete("/{session_id}", summary=f"{RBAC_USER}Delete Session")
async def api_remove_session(
    session_id: str,
    user: User = Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER)),
):
    return remove_session(session_id, user)
