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

"""Give a browser desktop without a network this server's API, and nothing else."""

import asyncio
import logging
import os
import socket
import stat
import threading
from collections.abc import Coroutine
from contextlib import suppress
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv6Address, ip_address
from pathlib import Path
from typing import Any, TypeVar

from starlette.types import ASGIApp, Receive, Scope, Send

from monailabel.core.errors import DomainError

logger = logging.getLogger(__name__)
T = TypeVar("T")

# Relayed connections leave from this loopback address and no other, so the server can
# tell a desktop from a person or a proxy on this computer. Nothing else uses it.
RELAY_ADDRESS = "127.77.76.1"
# Open connections per desktop. A viewer uses a few; the rest are refused.
CONNECTIONS = 64
BLOCK = 65536
UNAVAILABLE = "The desktop could not be connected to the server. Check the server logs."


@dataclass(frozen=True)
class Listener:
    """Where this server itself accepted a connection."""

    scheme: str
    host: str
    port: int


@dataclass
class Relay:
    path: Path
    server: asyncio.AbstractServer | None = None
    connections: set[asyncio.Task[None]] = field(default_factory=set)
    closed: bool = False


def _ipv4(host: str) -> IPv4Address | None:
    try:
        address = ip_address(host)
    except ValueError:
        return None
    # A dual-stack listener reports an IPv4 peer as ::ffff:a.b.c.d.
    if isinstance(address, IPv6Address):
        return address.ipv4_mapped
    return address


def relayed(host: str) -> bool:
    return _ipv4(host) == IPv4Address(RELAY_ADDRESS)


async def exchange(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    server_reader: asyncio.StreamReader,
    server_writer: asyncio.StreamWriter,
) -> None:
    """Copy bytes both ways until the server side ends; the caller closes both."""

    async def send() -> None:
        try:
            while data := await client_reader.read(BLOCK):
                server_writer.write(data)
                await server_writer.drain()
            # A client that has finished sending still receives its response.
            if server_writer.can_write_eof():
                server_writer.write_eof()
        except OSError:
            server_writer.transport.abort()

    sending = asyncio.ensure_future(send())
    try:
        while data := await server_reader.read(BLOCK):
            client_writer.write(data)
            await client_writer.drain()
    finally:
        sending.cancel()


def _listen(path: Path) -> socket.socket:
    """Listen on ``path`` in a directory that only the server account can change."""
    if not hasattr(os, "O_PATH"):
        raise OSError("Desktop API sockets require Linux")
    directory = os.open(path.parent, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        status = os.fstat(directory)
        if status.st_uid != os.getuid() or stat.S_IMODE(status.st_mode) & 0o077:
            raise PermissionError(f"{path.parent} is not private to the server account")
        # A server that stopped without warning leaves its socket behind.
        with suppress(FileNotFoundError):
            os.unlink(path.name, dir_fd=directory)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            # Through the descriptor the address stays within the short socket path limit.
            listener.bind(f"/proc/self/fd/{directory}/{path.name}")
            os.chmod(path.name, 0o600, dir_fd=directory)
            listener.listen(CONNECTIONS)
            listener.setblocking(False)
        except BaseException:
            listener.close()
            raise
        return listener
    finally:
        os.close(directory)


class ApiRelays:
    """One Unix socket per desktop, relayed byte for byte to this server's own listener.

    TLS, when the server uses it, stays between the viewer and the server. The relay
    connects only to the address the server accepted a connection on, never to one a
    request names.
    """

    def __init__(self) -> None:
        self.listener: Listener | None = None
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._relays: dict[str, Relay] = {}
        self._closed = False

    def note(self, scope: Scope) -> None:
        """Remember the address of the server's listener from an accepted connection."""
        server = scope.get("server")
        if not server or not isinstance(server[1], int):
            # A server on a Unix socket has no address to relay to.
            return
        try:
            address = ip_address(server[0])
        except ValueError:
            # Only an in-process client reports a name; a socket reports an address.
            address = IPv4Address("127.0.0.1")
        if isinstance(address, IPv6Address):
            if address.ipv4_mapped is None:
                # The relay's own address exists only in IPv4.
                return
            address = address.ipv4_mapped
        if address.is_unspecified:
            address = IPv4Address("127.0.0.1")
        scheme = "https" if scope.get("scheme") in {"https", "wss"} else "http"
        listener = Listener(scheme, str(address), server[1])
        if listener != self.listener:
            self.listener = listener

    def _call(self, work: Coroutine[Any, Any, T]) -> T:
        with self._lock:
            if self._closed:
                work.close()
                raise DomainError("The server is stopping.", status=503)
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(
                    target=self._loop.run_forever, name="desktop-api-relay", daemon=True
                )
                self._thread.start()
            loop = self._loop
        return asyncio.run_coroutine_threadsafe(work, loop).result(timeout=30)

    def open(self, identifier: str, path: Path) -> None:
        """Listen for one desktop. Its container reads the directory and cannot change it."""
        try:
            self._call(self._open(identifier, path))
        except (OSError, TimeoutError):
            logger.exception("Could not listen for desktop %s", identifier)
            raise DomainError(UNAVAILABLE, status=503) from None

    def close(self, identifier: str) -> None:
        """Stop listening for a desktop, drop its connections and remove its socket."""
        with self._lock:
            if self._loop is None or self._closed:
                return
        try:
            self._call(self._close(identifier))
        except Exception:
            # Ending a desktop continues: its token is revoked and its container removed.
            logger.exception("Could not close the API socket of desktop %s", identifier)

    def shutdown(self) -> None:
        """Close every socket. Desktops that keep running are served again after a restart."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._close_all(), loop).result(timeout=30)
        except Exception:
            logger.exception("Could not close the desktop API sockets")
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=10)
            if not thread.is_alive():
                loop.close()

    async def _open(self, identifier: str, path: Path) -> None:
        await self._close(identifier)
        listener = _listen(path)
        relay = Relay(path)

        async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await self._serve(relay, reader, writer)

        try:
            relay.server = await asyncio.start_unix_server(serve, sock=listener)
        except BaseException:
            listener.close()
            raise
        self._relays[identifier] = relay

    async def _close(self, identifier: str) -> None:
        relay = self._relays.pop(identifier, None)
        if relay is None:
            return
        # A connection accepted just before this is turned away when it starts.
        relay.closed = True
        if relay.server is not None:
            relay.server.close()
        connections = list(relay.connections)
        for connection in connections:
            connection.cancel()
        await asyncio.gather(*connections, return_exceptions=True)
        with suppress(OSError):
            relay.path.unlink()

    async def _close_all(self) -> None:
        for identifier in list(self._relays):
            await self._close(identifier)

    async def _connect(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        target = self.listener
        if target is None:
            raise ConnectionRefusedError("The server has not accepted an IPv4 connection yet")
        connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            connection.setblocking(False)
            # Never from the default address: the server would take the desktop for a
            # person on this computer. Without this address there is no connection.
            connection.bind((RELAY_ADDRESS, 0))
            await asyncio.wait_for(
                asyncio.get_running_loop().sock_connect(connection, (target.host, target.port)),
                timeout=10,
            )
            return await asyncio.open_connection(sock=connection)
        except BaseException:
            connection.close()
            raise

    async def _serve(
        self, relay: Relay, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        connection = asyncio.current_task()
        assert connection is not None
        server_writer = None
        try:
            if relay.closed or len(relay.connections) >= CONNECTIONS:
                return
            relay.connections.add(connection)
            server_reader, server_writer = await self._connect()
            await exchange(reader, writer, server_reader, server_writer)
        except (OSError, TimeoutError):
            # Either side may leave at any time; the viewer sees a closed connection.
            logger.debug("A desktop API connection ended early", exc_info=True)
        finally:
            relay.connections.discard(connection)
            writer.close()
            if server_writer is not None:
                server_writer.close()


class RelayBoundary:
    """Recognise a desktop's connections before anything trusts a loopback peer."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in {"http", "websocket"}:
            client = scope.get("client")
            if client and relayed(client[0]):
                # A desktop is neither this computer's user nor a proxy. Without a peer
                # address no check takes it for one, and its headers name no other client.
                scope["client"] = None
            services = getattr(scope["app"].state, "services", None)
            if services is not None:
                services.desktops.relays.note(scope)
        await self.app(scope, receive, send)
