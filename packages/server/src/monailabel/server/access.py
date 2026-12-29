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

"""HTTP authentication and centralized resource access checks."""

from typing import Annotated, cast

from fastapi import Depends, Header, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from monailabel.core.errors import DomainError
from monailabel.core.models import (
    Annotation,
    Asset,
    ClassificationProposal,
    Evaluation,
    Job,
    Promotion,
    Proposal,
    RegionProposal,
    User,
)
from monailabel.core.review_units import ReviewUnit
from monailabel.core.video import VideoAsset
from monailabel.providers.worker.protocol import API as WORKER_API
from monailabel.server.service import Services
from monailabel.server.slides import REGION_WORK, WHOLE_IMAGE
from monailabel.server.workers.tokens import bearer


def services(request: Request) -> Services:
    return cast(Services, request.app.state.services)


Service = Annotated[Services, Depends(services)]
Idempotency = Annotated[str | None, Header(alias="Idempotency-Key", max_length=200)]


def request_token(request: Request) -> str | None:
    values = request.headers.getlist("authorization")
    if not values:
        return request.cookies.get("monailabel_session")
    scheme, _, token = values[0].partition(" ")
    if len(values) != 1 or scheme.lower() != "bearer" or not token.strip():
        raise DomainError("Provide a single bearer token.", status=401)
    return token.strip()


def principal(request: Request, service: Service) -> User:
    user = service.auth.authenticate(request_token(request))
    # A page that another account opened must reload before it acts for this one.
    if any(
        request.headers.get(header, user.id) != user.id
        for header in ("x-workspace-user", "x-editor-user")
    ):
        raise DomainError(
            "Account changed. Reload before submitting.", code="account_changed", status=409
        )
    return user


Principal = Annotated[User, Depends(principal)]


class RequestBodyGuard:
    """Limit anonymous input before FastAPI buffers and parses JSON request bodies."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            await self.app(scope, receive, send)
            return

        remaining = 8192

        async def guarded_receive() -> Message:
            nonlocal remaining
            message = await receive()
            if remaining >= 0 and message["type"] == "http.request":
                remaining -= len(message.get("body", b""))
                if remaining < 0:
                    if scope["path"].startswith("/api/auth/"):
                        raise HTTPException(413, "Account requests cannot exceed 8 KiB.")
                    # Only authenticated calls can contain larger payloads. Route
                    # dependencies still check the session and project after parsing.
                    request = Request(scope)
                    try:
                        if scope["path"].startswith(WORKER_API + "/"):
                            # A worker presents its own token there; a session is not one.
                            workers = services(request).workers
                            await run_in_threadpool(workers.authenticate, bearer(request))
                        else:
                            await run_in_threadpool(principal, request, services(request))
                    except DomainError as exc:
                        raise HTTPException(exc.status, str(exc)) from None
            return message

        await self.app(scope, guarded_receive, send)


# These authenticated routes either have no project or filter by membership
# themselves. A new resource parameter must never silently skip authorization.
WORKSPACE_ROUTES = {
    ("GET", "/api/health"),
    ("GET", "/api/projects"),
    ("POST", "/api/projects"),
    ("POST", "/api/assistant"),
    ("GET", "/api/assistant/status"),
    ("GET", "/api/dicomweb/{path:path}"),
}


# New label trains, changes a label's default model and can send images out of the
# server, so every route under it is a manager's, whatever its method or name.
LABEL_AGENT = "/api/projects/{project_id}/labels/{label_id}/agent"


# A whole slide has no pixel array or full-size mask to load. A route keyed by an
# image must be listed here before it can act on a slide; every other one refuses.
SLIDE_ROUTES = {
    ("GET", "/api/assets/{asset_id}"),
    ("DELETE", "/api/assets/{asset_id}"),
    ("GET", "/api/assets/{asset_id}/image"),
    ("GET", "/api/assets/{asset_id}/slide/region"),
    ("POST", "/api/assets/{asset_id}/slide/region-submissions"),
    ("POST", "/api/assets/{asset_id}/slide/area-annotations"),
    ("GET", "/api/assets/{asset_id}/annotations"),
    ("GET", "/api/assets/{asset_id}/mask-draft"),
    # A pin is a position and a comment: it reads no pixels.
    ("GET", "/api/assets/{asset_id}/pins"),
    ("POST", "/api/assets/{asset_id}/pins"),
    ("POST", "/api/assets/{asset_id}/assign-train"),
    ("POST", "/api/assets/{asset_id}/assign-validation"),
    ("POST", "/api/assets/{asset_id}/viewer"),
    ("POST", "/api/assets/{asset_id}/viewer-session"),
}


def check_preview(proposal: Proposal, user: User) -> None:
    """A refinement preview belongs to the person who asked for it until it is accepted."""
    if (
        proposal.editor_owner_id
        and proposal.editor_owner_id != user.id
        and proposal.status != "accepted"
    ):
        raise DomainError("This refinement preview is private.", status=403)


def authorize(request: Request, service: Service, user: Principal) -> None:
    params = request.path_params
    project_id = params.get("project_id")
    slide = False
    for key, model in (
        ("unit_id", ReviewUnit),
        ("video_id", VideoAsset),
        ("asset_id", Asset),
        ("annotation_id", Annotation),
        ("proposal_id", Proposal),
        ("evaluation_id", Evaluation),
        ("promotion_id", Promotion),
        ("job_id", Job),
        ("region_id", RegionProposal),
        ("classification_id", ClassificationProposal),
    ):
        if key in params:
            record = service.store.get(model, params[key])
            if isinstance(record, Proposal):
                check_preview(record, user)
            if isinstance(
                record,
                (
                    Asset,
                    Annotation,
                    Proposal,
                    Evaluation,
                    Promotion,
                    Job,
                    RegionProposal,
                    ClassificationProposal,
                    VideoAsset,
                    ReviewUnit,
                ),
            ):
                project_id = record.project_id
                slide = isinstance(record, Asset) and record.slide is not None
            break
    # Only a literal part of the registered route may select a permission.
    # Request path components can also be project and resource identifiers.
    route = request.scope["route"].path
    if project_id is None:
        if (request.method, route) in WORKSPACE_ROUTES:
            return
        raise DomainError("Project access is required.", status=403)
    endpoint = route.rsplit("/", 1)[-1]
    action = "read"
    if request.method not in {"GET", "HEAD"}:
        if endpoint in {
            "review",
            "review-mask",
            "restore",
            "start-draft",
            "annotate",
            "viewer-inference",
            "spatial-inference",
            "reject",
            "mask-import",
            "refine",
            "readings",
            "region-submissions",
            "area-annotations",
        }:
            action = "annotate"
        elif endpoint in {"decision", "review-complete", "review-decisions"}:
            action = "review"
        elif endpoint in {
            "correction-preview",
            "mask-draft",
            "inspections",
            "mask-operation",
            "model-masks",
            "pins",
            "resolve-pin",
            "discard-draft",
            "label-colors",
            "cvat-submit",
            "track",
            "find-and-track",
            "interactive",
            "target",
        }:
            action = "edit"
        # Cancelling is decided by the job: its kind and who started it.
        elif endpoint not in {
            "assistant",
            "viewer",
            "viewer-session",
            "editor",
            "exports",
            "cancel",
        }:
            action = "manage"
    if endpoint in {
        "corrections",
        "credentials",
        "members",
        "model-services",
        "dicom-connections",
    }:
        action = "manage"
    if route in {
        "/api/projects/{project_id}/agents",
        "/api/projects/{project_id}/agents/preview",
        "/api/projects/{project_id}/agents/run",
        # Whoever may generate masks may ask a vision model for advice on them.
        "/api/projects/{project_id}/generated-masks/check",
        "/api/projects/{project_id}/generated-masks/check/preview",
    }:
        # The handlers additionally require management for ranking and second reads.
        action = "annotate"
    if route.startswith(LABEL_AGENT):
        action = "manage"
    service.auth.require(user, project_id, action)
    if slide and (request.method, route) not in SLIDE_ROUTES:
        raise DomainError(
            REGION_WORK if route == "/api/assets/{asset_id}/region-submissions" else WHOLE_IMAGE,
            code="slide_region_required",
        )


def administrator(user: Principal) -> User:
    if not user.is_admin:
        raise DomainError("Administrator access is required.", status=403)
    return user


Administrator = Annotated[User, Depends(administrator)]
