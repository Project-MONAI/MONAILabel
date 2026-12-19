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

"""Project import, source metadata, and authenticated DICOMweb reads for OHIF."""

import io
from contextlib import suppress
from threading import BoundedSemaphore
from typing import Literal

import pydicom
from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from pydantic import Field, SecretStr

from monailabel.core.dicom import DicomConnection, DicomFilters, DicomImportSelection, DicomSearch
from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import (
    Annotation,
    Asset,
    Contract,
    DicomSeries,
    Job,
    Project,
    ReviewDecision,
)
from monailabel.dicom.seg import Method, encode_seg
from monailabel.dicom.web import endpoint
from monailabel.server.access import Administrator, Principal, Service, authorize
from monailabel.server.dicom.read import dicom_response

router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


class ConnectDicom(Contract):
    name: str = Field(min_length=1, max_length=120)
    url: str = Field(min_length=1, max_length=2000)
    authentication: Literal["none", "basic", "bearer"] = "none"
    username: str = Field(default="", max_length=200)
    password: SecretStr = SecretStr("")
    token: SecretStr = SecretStr("")


class Connections(Contract):
    connections: list[DicomConnection]
    can_add: bool
    suggested_url: str


@router.get("/projects/{project_id}/dicom-connections")
def connections(project_id: str, service: Service, user: Principal) -> Connections:
    suggested = ""
    if user.is_admin:
        # The private Orthanc configuration may contain embedded credentials.
        with suppress(DomainError):
            suggested = endpoint(service.dicom.url) + "/dicom-web"
    return Connections(
        connections=service.store.list(DicomConnection, project_id),
        can_add=user.is_admin,
        suggested_url=suggested,
    )


@router.post("/projects/{project_id}/dicom-connections", status_code=201)
def connect(
    project_id: str, body: ConnectDicom, service: Service, user: Administrator
) -> DicomConnection:
    return service.dicom_connections.connect(
        project_id,
        body.name,
        body.url,
        body.authentication,
        body.username,
        body.password.get_secret_value(),
        body.token.get_secret_value(),
    )


@router.post("/projects/{project_id}/dicom-connections/{connection_id}/connect")
def reconnect(project_id: str, connection_id: str, service: Service) -> DicomConnection:
    connection = service.dicom_connections.get(project_id, connection_id)
    service.dicom_connections.client(connection).check()
    return connection


@router.post("/projects/{project_id}/dicom-connections/{connection_id}/search")
def search(
    project_id: str, connection_id: str, body: DicomFilters, service: Service
) -> DicomSearch:
    return service.dicom_connections.search(project_id, connection_id, body)


@router.post("/projects/{project_id}/dicom-connections/{connection_id}/imports", status_code=202)
def import_selection(
    project_id: str,
    connection_id: str,
    body: DicomImportSelection,
    service: Service,
) -> Job:
    return service.dicom_connections.import_selection(project_id, connection_id, body)


class ImportSeries(Contract):
    series_uid: str = Field(min_length=1, max_length=64)


@router.post("/projects/{project_id}/dicom-series", status_code=202)
def import_series(
    project_id: str, body: ImportSeries, service: Service, user: Administrator
) -> Job:
    return service.dicom.import_series(project_id, body.series_uid)


@router.get("/projects/{project_id}/dicom-series")
def project_series(project_id: str, service: Service) -> list[DicomSeries]:
    return service.store.list(DicomSeries, project_id)


@router.get("/assets/{asset_id}/dicom")
def asset_series(asset_id: str, service: Service) -> DicomSeries:
    return service.dicom.for_asset(asset_id)


_export_slot = BoundedSemaphore(1)


@router.get("/assets/{asset_id}/segmentation.dcm")
def export_seg(asset_id: str, annotation_id: str, method: Method, service: Service) -> Response:
    if not _export_slot.acquire(timeout=1):
        raise DomainError("Another SEG export is running. Try again shortly.", status=429)
    try:
        return _export_accepted(asset_id, annotation_id, method, service)
    finally:
        _export_slot.release()


def _export_accepted(
    asset_id: str, annotation_id: str, method: Method, service: Service
) -> Response:
    source = service.dicom.for_asset(asset_id)
    if source.derived_from_nifti:
        raise DomainError("DICOM SEG export needs the original imported DICOM series.")

    def check_accepted() -> None:
        with service.store.transaction() as session:
            asset = session.get(Asset, asset_id)
            decisions = [
                d
                for d in session.list(ReviewDecision, asset.project_id)
                if d.annotation_id == annotation_id and d.asset_id == asset_id
            ]
            if (
                asset.annotation_id != annotation_id
                or not decisions
                or decisions[-1].verdict != "accepted"
            ):
                raise Conflict("Select the current accepted annotation to export DICOM SEG.")

    check_accepted()
    annotation = service.store.get(Annotation, annotation_id)
    if annotation.regions:
        raise DomainError("DICOM SEG export requires a whole-volume annotation.")
    project = service.store.get(Project, source.project_id)
    headers = [
        pydicom.dcmread(io.BytesIO(service.artifacts.read(key)), stop_before_pixels=True)
        for key in source.source_keys
    ]
    content = encode_seg(
        source, headers, service.artifacts.array(annotation.mask_key), project.labels, method
    )
    check_accepted()
    return Response(
        content,
        media_type="application/dicom",
        headers={"Content-Disposition": 'attachment; filename="segmentation.dcm"'},
    )


@router.get("/assets/{asset_id}/dicomweb/{path:path}")
def asset_dicomweb(asset_id: str, path: str, request: Request, service: Service) -> Response:
    # The viewer edits this one asset. Related-study searches must stay in that scope,
    # even when derived files in other projects reuse synthetic patient metadata.
    source = service.dicom.for_asset(asset_id)
    return dicom_response(path, dict(request.query_params), [source], service.artifacts)


@router.get("/dicomweb/{path:path}")
def dicomweb(path: str, request: Request, service: Service, user: Principal) -> Response:
    all_series = service.store.list(DicomSeries)
    allowed = [s for s in all_series if service.auth.roles(user, s.project_id)]
    return dicom_response(path, dict(request.query_params), allowed, service.artifacts)
