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

"""Worker routes, and the administrator routes that register and revoke workers.

Every route under `/api/workers` takes a worker token and nothing else, checks it
before reading the request body, and reads that body itself within a stated limit.
"""

import hashlib
import hmac
import json
import re
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from monailabel.core import __version__
from monailabel.core.errors import DomainError
from monailabel.core.models import Contract
from monailabel.providers.worker.protocol import (
    API,
    MESSAGE_BYTES,
    STATE_BYTES,
    Completion,
    Failure,
    Heartbeat,
    HeartbeatReply,
    Hello,
    Welcome,
    array_blocks,
)
from monailabel.server.access import Administrator, Service
from monailabel.server.network import read_limited
from monailabel.server.workers import admission
from monailabel.server.workers.service import WorkerInfo
from monailabel.server.workers.tokens import TrainingWorker, bearer

router = APIRouter(prefix=API)
admin = APIRouter(prefix="/api/worker-tokens")


def worker(request: Request, service: Service) -> TrainingWorker:
    return service.workers.authenticate(bearer(request))


Worker = Annotated[TrainingWorker, Depends(worker)]


async def message[M: BaseModel](request: Request, model: type[M], limit: int = MESSAGE_BYTES) -> M:
    raw = await read_limited(request, limit, "The worker message is too large.")

    def constant(name: str) -> None:
        raise ValueError(name)

    try:
        return model.model_validate(json.loads(raw, parse_constant=constant))
    except (ValueError, ValidationError, RecursionError) as error:
        # The reason would repeat what the worker sent.
        raise DomainError(
            "The worker sent a message this server does not accept.", code="worker_message_invalid"
        ) from error


@router.post("/hello")
async def hello(request: Request, worker: Worker, service: Service) -> Welcome:
    announced = await message(request, Hello)
    return await run_in_threadpool(service.workers.hello, worker, announced)


@router.post("/lease")
def lease(worker: Worker, service: Service) -> Response:
    offer = service.workers.lease(worker)
    if offer is None:
        return Response(status_code=204)
    return JSONResponse(offer.model_dump(mode="json"))


@router.get("/tasks/{lease}/samples/{index}/{part}")
def sample(
    lease: str,
    index: int,
    part: Literal["image", "mask", "affine"],
    worker: Worker,
    service: Service,
) -> Response:
    image, mask, affine = service.workers.sample(worker, lease, index)
    if part == "affine":
        return JSONResponse({"affine": affine})
    return StreamingResponse(
        array_blocks(image if part == "image" else mask), media_type="application/octet-stream"
    )


@router.get("/tasks/{lease}/artifacts/{key}")
def artifact(lease: str, key: str, worker: Worker, service: Service) -> FileResponse:
    return FileResponse(
        service.workers.artifact(worker, lease, key), media_type="application/octet-stream"
    )


@router.post("/tasks/{lease}/progress")
async def progress(
    lease: str, request: Request, worker: Worker, service: Service
) -> HeartbeatReply:
    beat = await message(request, Heartbeat)
    return await run_in_threadpool(service.workers.heartbeat, worker, lease, beat)


@router.put("/tasks/{lease}/results/{name}")
async def upload(
    lease: str, name: str, request: Request, worker: Worker, service: Service
) -> dict[str, str]:
    declared = request.headers.get("x-content-sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", declared):
        raise admission.refuse("State the SHA-256 of the file in X-Content-SHA256.")
    kind, path = await run_in_threadpool(service.workers.expect, worker, lease, name)
    try:
        limit = admission.limit(kind)
        length = request.headers.get("content-length", "0")
        if not length.isdecimal() or int(length) > limit:
            raise DomainError("The file is larger than this server accepts.", status=413)
        digest, size = hashlib.sha256(), 0
        try:
            with path.open("xb") as stream:
                async for block in request.stream():
                    size += len(block)
                    if size > limit:
                        raise DomainError(
                            "The file is larger than this server accepts.", status=413
                        )
                    digest.update(block)
                    await run_in_threadpool(stream.write, block)
            if not hmac.compare_digest(digest.hexdigest(), declared):
                raise admission.refuse("The received file does not match its stated SHA-256.")
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        key = await run_in_threadpool(service.workers.admit, worker, lease, name, path, declared)
    finally:
        service.workers.received(path, lease, name)
    return {"key": key}


@router.post("/tasks/{lease}/complete")
async def complete(
    lease: str, request: Request, worker: Worker, service: Service
) -> dict[str, bool]:
    completion = await message(request, Completion, STATE_BYTES)
    await run_in_threadpool(service.workers.complete, worker, lease, completion)
    return {"accepted": True}


@router.post("/tasks/{lease}/fail")
async def fail(lease: str, request: Request, worker: Worker, service: Service) -> dict[str, bool]:
    failure = await message(request, Failure)
    await run_in_threadpool(service.workers.fail, worker, lease, failure)
    return {"accepted": True}


class NewWorker(Contract):
    name: str = Field(min_length=1, max_length=80)


class CreatedWorker(Contract):
    worker: WorkerInfo
    # Shown once: the server keeps only a hash of it.
    token: str
    # The worker must be given the server's own certificate authority.
    local_ca: bool
    # The version the worker machine must run.
    version: str


@admin.get("")
def workers(user: Administrator, service: Service) -> list[WorkerInfo]:
    return service.workers.registered()


@admin.post("", status_code=201)
def create_worker(
    body: NewWorker, request: Request, user: Administrator, service: Service
) -> CreatedWorker:
    info, token = service.workers.create(body.name, user)
    return CreatedWorker(
        worker=info,
        token=token,
        local_ca=bool(getattr(request.app.state, "local_ca_certificate", None)),
        version=__version__,
    )


@admin.delete("/{worker_id}")
def revoke_worker(worker_id: str, user: Administrator, service: Service) -> dict[str, bool]:
    service.workers.revoke(worker_id)
    return {"revoked": True}
