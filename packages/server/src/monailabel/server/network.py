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

"""Workspace HTTP host, origin, reverse-proxy and request size checks."""

import io
import os
import socket
from collections.abc import Iterable, Sequence
from contextlib import suppress
from ipaddress import IPv4Address, IPv4Network, IPv6Address, IPv6Network, ip_address, ip_network

from starlette.requests import HTTPConnection, Request
from starlette.types import ASGIApp, Receive, Scope, Send

from monailabel.core.errors import DomainError

Address = IPv4Address | IPv6Address
Network = IPv4Network | IPv6Network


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

    names = {"localhost", "127.0.0.1", "[::1]", socket.gethostname().lower()}
    names.add(socket.getfqdn().lower())
    for name in tuple(names - {"[::1]"}):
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


def _address(host: str) -> Address | None:
    try:
        address = ip_address(host.strip())
    except ValueError:
        return None
    # A dual-stack listener reports an IPv4 peer as ::ffff:a.b.c.d.
    if isinstance(address, IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped
    return address


def proxy_networks(values: Iterable[str] | None = None) -> tuple[Network, ...]:
    """Parse the trusted proxies: the only peers whose forwarded headers are believed.

    Command-line values apply first, then ``MONAILABEL_TRUSTED_PROXIES``, then this
    machine's loopback addresses. A mistake stops the server; it never widens or
    silently drops what is trusted.
    """
    source = "--trusted-proxy"
    if values is None:
        source = "MONAILABEL_TRUSTED_PROXIES"
        values = [os.environ.get(source, "127.0.0.1,::1")]
    items = [item.strip() for value in values for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError(f"{source} is empty. List proxy addresses or networks, or use none.")
    if any(item.lower() == "none" for item in items):
        if len(items) > 1:
            raise ValueError(f"{source}: use none alone, without other addresses.")
        return ()
    proxies: list[Network] = []
    for item in items:
        try:
            network = ip_network("0.0.0.0/0" if item == "*" else item)
        except ValueError as error:
            raise ValueError(
                f"{source}: {error}. Use IP addresses or CIDR networks such as 10.0.0.5 "
                "or 172.18.0.0/16, or none to ignore forwarded headers."
            ) from None
        if network.prefixlen == 0:
            # Any client could then report the address the server believes.
            raise ValueError(
                f"{source}: {item} trusts every address. List the proxy addresses or networks."
            )
        address = network.network_address
        if isinstance(address, IPv6Address) and address.ipv4_mapped and network.prefixlen >= 96:
            network = IPv4Network((int(address.ipv4_mapped), network.prefixlen - 96))
        proxies.append(network)
    return tuple(proxies)


def hsts_enabled() -> bool:
    """HSTS binds the whole host name, on every port, so it is sent only on request."""
    configured = os.environ.get("MONAILABEL_HSTS", "").strip()
    if configured not in {"", "0", "1"}:
        raise ValueError("MONAILABEL_HSTS must be 1 or 0.")
    return configured == "1"


def _trusted(address: Address | None, proxies: Sequence[Network]) -> bool:
    return address is not None and any(address in network for network in proxies)


def _hop(entry: str) -> Address | None:
    """Read one X-Forwarded-For entry: an address, optionally with a port."""
    host, port = entry.strip(), None
    if host.startswith("["):
        host, _, rest = host[1:].partition("]")
        if rest and not rest.startswith(":"):
            return None
        port = rest[1:] if rest else None
    elif host.count(":") == 1:
        host, _, port = host.partition(":")
    if port is not None and not (port.isascii() and port.isdigit()):
        return None
    return _address(host)


def forwarded_client(peer: str, forwarded: Iterable[str], proxies: Sequence[Network]) -> str:
    """Resolve the client address of a connection accepted from ``peer``.

    Each proxy appends the address it accepted, so the header is read from the right.
    The client is the first address that is not a trusted proxy; entries left of it
    were supplied by that client and are never used. When every entry is a trusted
    proxy, the client is the one the nearest proxy named.
    """
    connected = _address(peer)
    if connected is None or not _trusted(connected, proxies):
        return peer
    reporter, nearest = connected, None
    for entry in reversed([entry for value in forwarded for entry in value.split(",")]):
        hop = _hop(entry)
        # Nothing left of an unreadable entry can be attributed to a proxy. Loopback
        # named by a proxy on another machine is that machine, not this one.
        if hop is None or (hop.is_loopback and not reporter.is_loopback):
            break
        if not _trusted(hop, proxies):
            return str(hop)
        nearest = nearest or hop
        reporter = hop
    return str(nearest) if nearest else peer


class ForwardedHeaders:
    """Apply X-Forwarded-For and X-Forwarded-Proto, from trusted proxies only.

    The launcher turns off the web server's own handling of these headers, so this
    is the one place that reads them and it still sees the socket peer.
    """

    def __init__(self, app: ASGIApp, proxies: Sequence[Network]):
        self.app = app
        self.proxies = tuple(proxies)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        peer = scope.get("client")
        if (
            scope["type"] in {"http", "websocket"}
            and peer
            and _trusted(_address(peer[0]), self.proxies)
        ):
            forwarded, scheme = [], ""
            for name, value in scope["headers"]:
                if name == b"x-forwarded-for":
                    forwarded.append(value.decode("latin-1"))
                elif name == b"x-forwarded-proto":
                    scheme = value.decode("latin-1").strip().lower()
            client = forwarded_client(peer[0], forwarded, self.proxies)
            if client != peer[0]:
                scope["client"] = (client, 0)
            if scheme in {"http", "https", "ws", "wss"}:
                secure = "s" if scheme in {"https", "wss"} else ""
                scope["scheme"] = ("ws" if scope["type"] == "websocket" else "http") + secure
        await self.app(scope, receive, send)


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
