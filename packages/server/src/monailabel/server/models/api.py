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

"""Project model management, defaults and hosted provider catalogs."""

from fastapi import APIRouter, Depends
from pydantic import Field

from monailabel.core.models import (
    Contract,
    DeleteModelRequest,
    ModelRecord,
    ModelRegister,
    ModelUpdate,
    Project,
)
from monailabel.server.access import Administrator, Service, authorize
from monailabel.server.models.catalog import (
    CatalogRequest,
    ImportModelRequest,
    ModelCatalog,
    ProviderChangeRequest,
    ServiceInfo,
)

router = APIRouter(prefix="/api/projects/{project_id}", dependencies=[Depends(authorize)])


@router.get("/models")
def models(project_id: str, service: Service, asset_id: str | None = None) -> list[ModelRecord]:
    return service.models.available(project_id, asset_id)


@router.post("/models", status_code=201)
def register_model(
    project_id: str, body: ModelRegister, service: Service, user: Administrator
) -> ModelRecord:
    """Manual endpoints are administrator-controlled. Managers can import from the catalog."""
    return service.models.register(project_id, body)


class DefaultModelRequest(Contract):
    model_id: str
    base_version: int = Field(ge=0)


@router.put("/annotation-model")
def set_annotation_model(project_id: str, body: DefaultModelRequest, service: Service) -> Project:
    return service.models.set_default(project_id, body.model_id, body.base_version)


class DefaultsRequest(Contract):
    model_id: str
    label_ids: list[int] = Field(min_length=1)
    base_version: int = Field(ge=0)


@router.put("/defaults")
def set_defaults(project_id: str, body: DefaultsRequest, service: Service) -> Project:
    return service.models.set_default(
        project_id, body.model_id, body.base_version, label_ids=body.label_ids
    )


@router.patch("/models/{model_id}")
def update_model(
    project_id: str, model_id: str, body: ModelUpdate, service: Service
) -> ModelRecord:
    return service.models.update(project_id, model_id, body)


@router.delete("/models/{model_id}")
def delete_model(
    project_id: str, model_id: str, body: DeleteModelRequest, service: Service
) -> ModelRecord:
    return service.models.delete(project_id, model_id, body)


@router.get("/model-services")
def services(project_id: str, service: Service) -> list[ServiceInfo]:
    return service.model_catalogs.services(project_id)


@router.post("/model-catalog")
def catalog(project_id: str, body: CatalogRequest, service: Service) -> ModelCatalog:
    return service.model_catalogs.list_models(project_id, body)


@router.post("/model-import", status_code=201)
def import_model(project_id: str, body: ImportModelRequest, service: Service) -> ModelRecord:
    return service.model_catalogs.import_model(project_id, body)


@router.get("/models/{model_id}/model-services")
def preset_services(project_id: str, model_id: str, service: Service) -> list[ServiceInfo]:
    return service.model_catalogs.preset_services(project_id, model_id)


@router.post("/models/{model_id}/model-catalog")
def preset_catalog(
    project_id: str, model_id: str, body: CatalogRequest, service: Service
) -> ModelCatalog:
    return service.model_catalogs.preset_catalog(project_id, model_id, body)


@router.post("/models/{model_id}/provider")
def change_provider(
    project_id: str, model_id: str, body: ProviderChangeRequest, service: Service
) -> ModelRecord:
    return service.model_catalogs.change_provider(project_id, model_id, body)
