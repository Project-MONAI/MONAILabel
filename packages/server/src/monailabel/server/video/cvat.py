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

"""Same-origin CVAT viewer with project-scoped access to its private service."""

import re
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from monailabel.core.errors import DomainError
from monailabel.core.models import Project, User
from monailabel.core.video import VideoAsset
from monailabel.server.access import Principal, Service
from monailabel.server.network import read_limited
from monailabel.server.service import Services
from monailabel.server.video.models import VideoEditor
from monailabel.server.video.tracking import range_refusal

MAX_ANNOTATION_BYTES = 32 * 1024 * 1024

router = APIRouter()
STATIC = Path(__file__).parents[1] / "static"


def binding(
    service: Services, user: User, kind: str, identifier: int, write: bool = False
) -> VideoEditor:
    for editor in reversed(service.store.list(VideoEditor)):
        if editor.ready and getattr(editor, kind + "_id") == identifier:
            service.auth.require(
                user,
                editor.project_id,
                ("review" if editor.mode == "review" else "annotate") if write else "read",
            )
            service.store.get(VideoAsset, editor.asset_id)
            client = service.video_editors.configured()
            if editor.server_url == client.url:
                return editor
    raise DomainError("This CVAT task does not belong to an available workspace video.", status=404)


@router.get("/cvat/editor/{editor_id}")
def panel(editor_id: str, service: Service, user: Principal) -> FileResponse:
    editor = service.store.get(VideoEditor, editor_id)
    service.auth.require(user, editor.project_id)
    if not service.video_editors.managed:
        raise DomainError("This workspace uses an external CVAT viewer.", status=404)
    return FileResponse(STATIC / "cvat.html")


@router.get("/api/cvat/editors/{editor_id}")
def editor_info(editor_id: str, service: Service, user: Principal) -> dict[str, Any]:
    editor = service.store.get(VideoEditor, editor_id)
    service.auth.require(user, editor.project_id)
    asset = service.store.get(VideoAsset, editor.asset_id)
    project = service.store.get(Project, editor.project_id)
    models = [
        model
        for model in service.models.available(project.id)
        if service.video_tracking.supports(model)
        or (model.interaction and model.interaction.video_scopes)
    ]
    return {
        "editor": editor.model_dump(mode="json"),
        "video": asset.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
        "roles": sorted(service.auth.roles(user, project.id)),
        "detection_models": [model.model_dump(mode="json") for model in models],
        # By model: the answer a request to track a range would get, shown instead of it.
        "range_refusals": {
            model.id: refusal for model in models if (refusal := range_refusal(model))
        },
    }


@router.get("/api/cvat/editors/{editor_id}/health")
def editor_health(editor_id: str, service: Service, user: Principal) -> dict[str, str | None]:
    """Why the editor cannot be used right now, or nothing when it can."""
    editor = service.store.get(VideoEditor, editor_id)
    service.auth.require(user, editor.project_id)
    if not service.video_editors.managed:
        raise DomainError("This workspace uses an external CVAT viewer.", status=404)
    try:
        service.video_editors.require_healthy()
        service.video_editors.require_space()
    except DomainError as problem:
        if problem.status not in {503, 507}:
            raise
        # The reason names no server path, and the Activity page shows the same sentence
        # to every member of the project.
        return {"problem": str(problem)}
    return {"problem": None}


@router.get("/tasks/{task_id}/jobs/{job_id}")
def native(task_id: int, job_id: int, service: Service, user: Principal) -> HTMLResponse:
    editor = binding(service, user, "job", job_id)
    if editor.task_id != task_id or not service.video_editors.managed:
        raise DomainError("Unknown workspace CVAT task.", status=404)
    page = (service.video_editors.manager.dist / "index.html").read_text()
    page = page.replace(
        "<head>",
        '<head><script src="/static/cvat-bridge.js"></script>'
        # A module: it shares the table of shortcuts with the page around CVAT.
        '<script type="module" src="/static/cvat-frame-keys.js"></script>'
        '<link rel="stylesheet" href="/static/cvat-native.css">',
        1,
    )
    return HTMLResponse(page)


@router.get("/assets/{path:path}")
def resource(path: str, service: Service) -> FileResponse:
    root = (service.video_editors.manager.dist / "assets").resolve()
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise DomainError("Unknown CVAT resource.", status=404)
    return FileResponse(candidate)


@router.api_route(
    "/cvat-api/{path:path}",
    methods=["GET", "HEAD", "POST", "PATCH", "PUT", "DELETE"],
    include_in_schema=False,
)
async def proxy(path: str, request: Request, service: Service, user: Principal) -> Response:
    if not service.video_editors.managed:
        raise DomainError("The managed CVAT viewer is not enabled.", status=404)
    upstream_path = path
    path = path.rstrip("/")
    method = request.method
    query = dict(request.query_params)
    if query.pop("org", ""):
        raise DomainError("External CVAT organizations are not available.", status=400)
    if query.get("format") == "json":
        query.pop("format")
    empty: dict[str, Any] = {"count": 0, "next": None, "previous": None, "results": []}
    if method == "GET" and path == "users/self":
        return JSONResponse(
            {
                "id": 1,
                "username": user.username,
                "first_name": "",
                "last_name": "",
                "email": "",
                "groups": ["user"],
                "is_staff": False,
                "is_superuser": False,
                "is_active": True,
            }
        )
    if method == "GET" and path in {
        "organizations",
        "invitations",
        "requests",
        "issues",
        "comments",
        "projects",
        "users",
        "growth",
    }:
        return JSONResponse(empty)
    if method in {"GET", "HEAD"} and path in {"lambda/functions", "user-agreements"}:
        return JSONResponse([])
    if method == "GET" and path == "server/plugins":
        return JSONResponse({"GIT_INTEGRATION": False, "ANALYTICS": False, "MODELS": False})
    if method == "POST" and path == "events":
        return JSONResponse({})
    # Never forward caller-controlled URLs, storage locations or organization contexts.
    if set(query) - {
        "id",
        "task_id",
        "job_id",
        "page",
        "page_size",
        "type",
        "quality",
        "number",
        "index",
        "action",
        "scheme",
    }:
        raise DomainError("Unsupported CVAT query.", status=400)
    allowed = method == "GET" and path in {
        "server/about",
        "server/health",
        "server/annotation/formats",
        "server/user-agreements",
        "schema",
    }
    match = re.fullmatch(r"(tasks|jobs)/(\d+)(?:/(annotations|data|data/meta))?", path)
    if match:
        kind, identifier, operation = match.groups()
        permitted = (
            {"type", "quality", "number", "index"}
            if operation == "data"
            else {"action"}
            if operation == "annotations"
            else set()
        )
        if set(query) - permitted:
            raise DomainError("Unsupported CVAT task query.", status=400)
        await run_in_threadpool(binding, service, user, kind[:-1], int(identifier), method != "GET")
        allowed = method == "GET" or (
            kind == "jobs" and operation == "annotations" and method in {"PUT", "PATCH"}
        )
    elif method == "GET" and path in {"labels", "jobs", "tasks"}:
        keys = {"labels": {"task_id", "job_id"}, "tasks": {"id"}, "jobs": {"id", "task_id"}}[path]
        references = set(query) & {"id", "task_id", "job_id"}
        if (
            len(references) > 1
            or references - keys
            or set(query)
            - keys
            - ({"page", "page_size", "type"} if path == "jobs" else {"page", "page_size"})
        ):
            raise DomainError("Choose exactly one workspace task or job.", status=400)
        reference = next(
            ((key, query[key]) for key in ("job_id", "task_id", "id") if key in query), None
        )
        if reference:
            key, identifier = reference
            kind = path[:-1] if key == "id" else key.removesuffix("_id")
            if kind not in {"job", "task"} or not identifier.isdecimal():
                raise DomainError("Choose a workspace CVAT task.", status=400)
            await run_in_threadpool(binding, service, user, kind, int(identifier))
            allowed = True
        else:
            return JSONResponse(empty)
    if not allowed:
        raise DomainError(
            "This CVAT operation is not available in the workspace viewer.", status=403
        )
    body = await read_limited(
        request, MAX_ANNOTATION_BYTES, "CVAT annotation request exceeds 32 MiB."
    )
    client = await run_in_threadpool(service.video_editors.configured)
    if method != "GET":
        # CVAT's database can stop in the middle of a save when its disk fills up; a
        # refused save leaves the draft open in the browser.
        await run_in_threadpool(service.video_editors.require_space, len(body), "save again")
    try:
        upstream = await run_in_threadpool(
            client.http.request,
            method,
            "/api/" + upstream_path,
            params=query,
            content=body,
            headers={
                "Content-Type": request.headers.get("content-type", "application/json"),
                **{
                    name: request.headers[name]
                    for name in ("range", "if-range")
                    if name in request.headers
                },
            },
        )
    except httpx.HTTPError as exc:
        raise DomainError(
            "The managed CVAT service is unavailable. Your saved draft is preserved.", status=503
        ) from exc
    if upstream.status_code >= 400:
        raise DomainError(
            "CVAT could not complete this operation. Your saved draft is preserved.",
            status=upstream.status_code,
        )
    return Response(
        upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
        headers={
            name: upstream.headers[name]
            for name in (
                "x-checksum",
                "x-updated-date",
                "x-chunk-size",
                "x-media-offset",
                "content-range",
                "accept-ranges",
            )
            if name in upstream.headers
        },
    )
