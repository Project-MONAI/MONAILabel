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

"""Workspace HTTP host, origin and request size checks."""

import io
import os
import socket
from contextlib import suppress

from starlette.requests import HTTPConnection, Request

from monailabel.core.errors import DomainError


def same_origin(connection: HTTPConnection) -> bool:
    """Compare a single browser Origin with the public HTTP origin, including port."""
    scheme = connection.scope["scheme"]
    scheme = {"ws": "http", "wss": "https"}.get(scheme, scheme)
    hosts = connection.headers.getlist("host")
    origins = connection.headers.getlist("origin")
    if len(hosts) != 1 or len(origins) != 1:
        return False
    return origins[0].lower() == f"{scheme}://{hosts[0]}".lower()


def allowed_hosts() -> list[str]:
    configured = os.environ.get("MONAILABEL_ALLOWED_HOSTS")
    if configured is not None:
        return [host.strip() for host in configured.split(",") if host.strip()]

    names = {"localhost", "127.0.0.1", "[::1]", "testserver", socket.gethostname().lower()}
    names.add(socket.getfqdn().lower())
    for name in tuple(names - {"testserver", "[::1]"}):
        with suppress(OSError):
            names.update(
                str(address[4][0]) for address in socket.getaddrinfo(name, None, socket.AF_INET)
            )
    # A hostname can resolve only to loopback. UDP connect selects the default
    # interface without sending a packet to this documentation-only address.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            names.add(probe.getsockname()[0])
    except OSError:
        pass
    return sorted(names)


async def read_limited(request: Request, limit: int, message: str) -> bytes:
    length = request.headers.get("content-length")
    if length is not None:
        try:
            size = int(length)
        except ValueError as exc:
            raise DomainError("Invalid Content-Length.", status=400) from exc
        if size < 0:
            raise DomainError("Invalid Content-Length.", status=400)
        if size > limit:
            raise DomainError(message, status=413)
    with io.BytesIO() as stream:
        async for block in request.stream():
            if stream.tell() + len(block) > limit:
                raise DomainError(message, status=413)
            stream.write(block)
        return stream.getvalue()
