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

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import RequestResponseEndpoint
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response

from monailabel.core import __version__
from monailabel.core.chat import ChatProvider
from monailabel.core.errors import DomainError
from monailabel.providers.chat.config import CoordinatorConfig
from monailabel.server.access import RequestBodyGuard
from monailabel.server.accounts_api import router as accounts_router
from monailabel.server.agent_api import router as agent_router
from monailabel.server.api import router
from monailabel.server.collaboration import router as collaboration_router
from monailabel.server.console_api import router as console_router
from monailabel.server.correction_preview import router as correction_router
from monailabel.server.desktops.api import router as desktop_router
from monailabel.server.dicom.api import router as dicom_router
from monailabel.server.drafts import router as drafts_router
from monailabel.server.inspection_api import router as inspection_router
from monailabel.server.learning_api import router as learning_router
from monailabel.server.models.api import router as model_router
from monailabel.server.network import allowed_hosts, same_origin
from monailabel.server.reference_api import router as reference_router
from monailabel.server.review_units.api import router as review_unit_router
from monailabel.server.service import Services
from monailabel.server.video.api import router as video_router
from monailabel.server.video.cvat import router as cvat_router
from monailabel.server.viewer_site import router as viewer_router
from monailabel.server.work import router as work_router
from monailabel.server.workspace import workspace_dir


def create_app(
    data_dir: Path | None = None,
    *,
    chat_provider: ChatProvider | None = None,
    coordinator: CoordinatorConfig | None = None,
) -> FastAPI:
    directory = data_dir or workspace_dir()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = Services(
            directory, chat_provider=chat_provider, coordinator=coordinator
        )
        try:
            yield
        finally:
            app.state.services.close()

    app = FastAPI(title="MONAI Label", version=__version__, lifespan=lifespan)
    app.add_middleware(RequestBodyGuard)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=allowed_hosts(),
    )

    @app.middleware("http")
    async def browser_boundary(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method not in {"GET", "HEAD", "OPTIONS"} and (
            ("origin" in request.headers and not same_origin(request))
            or request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse(
                status_code=403, content={"detail": "Cross-origin writes are disabled."}
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
        )
        if request.url.path in {"/docs", "/redoc"}:
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
                "style-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
                "img-src 'self' https://fastapi.tiangolo.com; frame-ancestors 'none'"
            )
        if request.url.path.startswith("/ohif/"):
            response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
            response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                "connect-src 'self' blob:; worker-src 'self' blob:; font-src 'self' data:; "
                "frame-ancestors 'none'"
            )
        if request.url.path.startswith(("/tasks/", "/cvat/", "/assets/", "/desktop")):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                "connect-src 'self' blob:; worker-src 'self' blob:; font-src 'self' data:; "
                "frame-src 'self'; frame-ancestors 'self'"
            )
        if request.url.path.startswith("/desktop"):
            # Safari does not consistently include WebSocket URLs in CSP 'self'.
            display_origin = request.base_url.replace(
                scheme="wss" if request.url.scheme == "https" else "ws"
            )
            response.headers["Content-Security-Policy"] = response.headers[
                "Content-Security-Policy"
            ].replace("connect-src 'self'", f"connect-src 'self' {display_origin}")
        if request.url.path.startswith(("/api", "/cvat-api", "/tasks/", "/cvat/", "/desktop")):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(DomainError)
    async def domain_error(request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content={"code": exc.code, "detail": str(exc)},
            headers={"Retry-After": "60"} if exc.code == "login_throttled" else None,
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Validation errors must never echo password or API-key input values.
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
                    for error in exc.errors()
                ]
            },
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    for page in ("work", "datasets", "models", "reviews", "activity", "team"):
        app.add_api_route(f"/{page}", index, methods=["GET"], include_in_schema=False)

    @app.get("/static/speech.js", include_in_schema=False)
    def speech() -> Response:
        source = files("monailabel.viewers").joinpath("resources/ohif/extension/src/speech.js")
        return Response(source.read_text(), media_type="text/javascript")

    app.include_router(accounts_router)
    app.include_router(agent_router)
    app.include_router(inspection_router)
    app.include_router(collaboration_router)
    app.include_router(work_router)
    app.include_router(drafts_router)
    app.include_router(correction_router)
    app.include_router(router)
    app.include_router(console_router)
    app.include_router(dicom_router)
    app.include_router(learning_router)
    app.include_router(model_router)
    app.include_router(reference_router)
    app.include_router(viewer_router)
    app.include_router(video_router)
    app.include_router(review_unit_router)
    app.include_router(cvat_router)
    app.include_router(desktop_router)
    app.mount(
        "/static",
        StaticFiles(directory=Path(__file__).parent / "static"),
        name="static",
    )
    return app
