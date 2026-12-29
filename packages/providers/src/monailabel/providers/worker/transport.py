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

"""The worker's connection to its server.

The token and the training data go to one origin only. That origin uses HTTPS unless it
is this machine, and a redirect is an error, never followed.
"""

import hashlib
import ipaddress
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from monailabel.providers.worker.protocol import API


class WorkerError(Exception):
    """A failed call. The worker reports it and carries on."""


class Refused(WorkerError):
    """The server will not work with this worker. It stops."""


class HelloRequired(WorkerError):
    """The server restarted and no longer knows what this worker can run."""


class LeaseEnded(WorkerError):
    """The run was cancelled, finished elsewhere or taken back."""


def loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def server_origin(value: str, *, insecure: bool = False) -> str:
    """The server's origin, refused unless the token would travel encrypted or stay local."""
    try:
        url = httpx.URL(value.strip())
    except httpx.InvalidURL as error:
        raise WorkerError(f"'{value}' is not a server address.") from error
    if url.scheme not in {"http", "https"} or not url.host:
        raise WorkerError("Give the server address as https://host[:port].")
    if url.userinfo or url.query or url.fragment or url.path not in {"", "/"}:
        raise WorkerError("Give only the server's address: https://host[:port].")
    if url.scheme == "http" and not loopback(url.host) and not insecure:
        raise WorkerError(
            f"Refusing plain HTTP to {url.host}: the worker token and the training data "
            "would cross the network unencrypted. Use https://, or pass --insecure-http "
            "on a network you trust."
        )
    return f"{url.scheme}://{url.netloc.decode('ascii')}"


class Connection:
    def __init__(
        self,
        url: str,
        token: str,
        *,
        ca_file: Path | None = None,
        insecure: bool = False,
        client: httpx.Client | None = None,
    ):
        self.origin = server_origin(url, insecure=insecure)
        if not token.strip():
            raise WorkerError("The worker token is empty.")
        self.authorization = {"Authorization": f"Bearer {token.strip()}"}
        # Proxy settings in the environment are ignored: the token goes to the server only.
        # Every request also refuses redirects itself, whatever client it was given.
        self.client = client or httpx.Client(
            verify=str(ca_file) if ca_file else True,
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(30.0),
        )

    def close(self) -> None:
        self.client.close()

    def _url(self, path: str) -> str:
        return f"{self.origin}{API}{path}"

    def _check(self, response: httpx.Response) -> None:
        status = response.status_code
        if status < 300:
            return
        if status < 400:
            raise Refused(
                f"{self.origin} answered with a redirect. The worker does not follow "
                "redirects, so its token is sent nowhere else. Use the address the "
                "server itself listens on."
            )
        try:
            body = response.json()
        except ValueError:
            body = {}
        body = body if isinstance(body, dict) else {}
        code, detail = body.get("code"), str(body.get("detail", ""))[:500]
        if status == 401:
            raise Refused("The server refused this worker's token. It may have been revoked.")
        if code == "worker_incompatible":
            raise Refused(detail)
        if code == "hello_required":
            raise HelloRequired(detail)
        if code in {"lease_ended", "lease_unknown"}:
            raise LeaseEnded(detail)
        raise WorkerError(f"The server answered {status}: {detail or 'no detail'}")

    def call(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        """One JSON call. Returns the parsed reply, or None when the server sent no content."""
        try:
            response = self.client.request(
                method,
                self._url(path),
                json=body,
                headers=self.authorization,
                follow_redirects=False,
            )
        except httpx.HTTPError as error:
            raise WorkerError(f"Cannot reach {self.origin}: {type(error).__name__}.") from error
        self._check(response)
        return response.json() if response.content else None

    def download(self, path: str, target: Path) -> str:
        """Stream a file to disk. Returns its SHA-256."""
        digest = hashlib.sha256()
        try:
            with (
                self.client.stream(
                    "GET",
                    self._url(path),
                    headers=self.authorization,
                    timeout=httpx.Timeout(30.0, read=600.0),
                    follow_redirects=False,
                ) as response,
                target.open("wb") as stream,
            ):
                if response.status_code >= 300:
                    response.read()
                self._check(response)
                for block in response.iter_bytes():
                    digest.update(block)
                    stream.write(block)
        except httpx.HTTPError as error:
            raise WorkerError(f"Cannot reach {self.origin}: {type(error).__name__}.") from error
        return digest.hexdigest()

    def upload(self, path: str, source: Path) -> None:
        """Send a file with its SHA-256. The server checks it before it answers."""
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()

        def blocks() -> Iterator[bytes]:
            with source.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    yield block

        try:
            response = self.client.put(
                self._url(path),
                content=blocks(),
                headers=self.authorization
                | {"X-Content-SHA256": digest, "Content-Length": str(source.stat().st_size)},
                # The server loads a checkpoint to check it before it replies.
                timeout=httpx.Timeout(30.0, read=2400.0, write=600.0),
                follow_redirects=False,
            )
        except httpx.HTTPError as error:
            raise WorkerError(f"Cannot reach {self.origin}: {type(error).__name__}.") from error
        self._check(response)
