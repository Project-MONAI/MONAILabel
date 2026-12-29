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

"""Worker tokens: a registered worker and the credential only it holds.

A worker token is not a session. It names a `TrainingWorker` record, and the worker
routes are the only place that reads it.
"""

import hashlib
import hmac
import secrets
from datetime import datetime

from fastapi import Request
from pydantic import Field

from monailabel.core.errors import DomainError, NotFound
from monailabel.core.models import Record
from monailabel.providers.worker.protocol import Capabilities
from monailabel.server.storage import Session

PREFIX = "mlw"
REFUSED = "A valid worker token is required."


class TrainingWorker(Record):
    name: str = Field(min_length=1, max_length=80)
    # SHA-256 of the token's secret part. The token itself is shown once and never stored.
    secret_hash: str
    created_by: str
    last_seen_at: datetime | None = None
    # As the worker last announced them.
    version: str = ""
    capabilities: Capabilities | None = None


def refused() -> DomainError:
    return DomainError(REFUSED, code="worker_token_required", status=401)


def secret_hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def mint(name: str, created_by: str) -> tuple[TrainingWorker, str]:
    """A new worker and its token. The record id in the token finds it without a scan."""
    secret = secrets.token_urlsafe(32)
    worker = TrainingWorker(name=name, secret_hash=secret_hash(secret), created_by=created_by)
    return worker, f"{PREFIX}_{worker.id}_{secret}"


def bearer(request: Request) -> str:
    """The token of a worker request. A session cookie is never read here."""
    values = request.headers.getlist("authorization")
    scheme, _, token = values[0].partition(" ") if len(values) == 1 else ("", "", "")
    if scheme.lower() != "bearer" or not token.strip():
        raise refused()
    return token.strip()


def verify(session: Session, token: str) -> TrainingWorker:
    prefix, _, rest = token.partition("_")
    identifier, _, secret = rest.partition("_")
    try:
        if prefix != PREFIX or not identifier or not secret:
            raise NotFound("TrainingWorker", "")
        worker: TrainingWorker | None = session.get(TrainingWorker, identifier)
    except NotFound:
        worker = None
    # Compare even for an unknown worker, so the answer takes the same time either way.
    expected = worker.secret_hash if worker else secret_hash("")
    matches = hmac.compare_digest(secret_hash(secret), expected)
    if worker is None or not matches:
        raise refused()
    return worker
