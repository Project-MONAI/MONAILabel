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

"""New label, for a project's managers. A preview starts nothing and changes nothing."""

from fastapi import APIRouter, Depends

from monailabel.core.label_agent import (
    LabelCase,
    LabelPreview,
    LabelProgress,
    LabelRecord,
    LabelRun,
    LabelRunTarget,
    LabelSettingsUpdate,
    LabelStatus,
    LabelStepRequest,
    LabelWork,
    RunLabelStep,
)
from monailabel.core.models import Role
from monailabel.server.access import LABEL_AGENT, Idempotency, Principal, Service, authorize

# The prefix is the one `authorize` reserves for managers, so a route added here is theirs too.
router = APIRouter(prefix=LABEL_AGENT, dependencies=[Depends(authorize)])
# Where New label stands with the project's started labels is for everyone who works in
# the project: it is what My Work and the overview show. It reads and changes nothing.
progress = APIRouter(dependencies=[Depends(authorize)])


@progress.get("/api/projects/{project_id}/label-agents")
def started(project_id: str, service: Service, user: Principal) -> list[LabelProgress]:
    # A generated mask is counted as this account's only where it may submit one.
    annotates = {Role.MANAGER, Role.ANNOTATOR} & service.auth.roles(user, project_id)
    return service.label_agent.started(project_id, user.id if annotates else None)


@router.get("")
def status(project_id: str, label_id: int, service: Service, user: Principal) -> LabelStatus:
    return service.label_agent.status(project_id, label_id, user.id)


@router.put("/settings")
def save_settings(
    project_id: str, label_id: int, body: LabelSettingsUpdate, service: Service, user: Principal
) -> LabelWork:
    return service.label_agent.save(project_id, label_id, body, user.id)


@router.post("/preview")
def preview(
    project_id: str, label_id: int, body: LabelStepRequest, service: Service, user: Principal
) -> LabelPreview:
    return service.label_agent.plan(project_id, label_id, body, user.id).preview


@router.post("/run")
def run(
    project_id: str,
    label_id: int,
    body: RunLabelStep,
    service: Service,
    user: Principal,
    key: Idempotency = None,
) -> LabelRun:
    return service.label_agent.run(project_id, label_id, body, user.id, key)


@router.post("/stop")
def stop(
    project_id: str, label_id: int, body: LabelRunTarget, service: Service, user: Principal
) -> LabelWork:
    return service.label_agent.control(project_id, label_id, body, "stop", user.id)


@router.post("/resume")
def resume(
    project_id: str, label_id: int, body: LabelRunTarget, service: Service, user: Principal
) -> LabelWork:
    return service.label_agent.control(project_id, label_id, body, "resume", user.id)


@router.delete("")
def delete_run(
    project_id: str, label_id: int, body: LabelRunTarget, service: Service, user: Principal
) -> dict[str, bool]:
    service.label_agent.control(project_id, label_id, body, "delete", user.id)
    return {"deleted": True}


@router.get("/record")
def record(project_id: str, label_id: int, service: Service) -> LabelRecord:
    return service.label_agent.record(project_id, label_id)


@router.get("/cases")
def cases(project_id: str, label_id: int, service: Service) -> list[LabelCase]:
    return service.label_agent.cases(project_id, label_id)
