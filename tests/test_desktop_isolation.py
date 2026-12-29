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

"""A browser desktop has no network: it reaches this server's API and nothing else."""

import json
import os
import socket
import socketserver
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from chat_fixture import ScriptedChat
from fastapi import Request
from volume_fixture import small_project

from monailabel.core.errors import DomainError
from monailabel.server.app import create_app
from monailabel.server.console_api import local_desktop
from monailabel.server.desktops.models import DesktopSession
from monailabel.server.desktops.relay import (
    CONNECTIONS,
    RELAY_ADDRESS,
    ApiRelays,
    Listener,
    RelayBoundary,
)
from monailabel.server.desktops.sessions import DesktopSessions
from monailabel.server.tls import ensure_local_certificate
from monailabel.viewers.browser_desktop import RESOURCES, BrowserDesktop, local_name

OWNER = {"username": "owner", "password": "test-password-1234"}


@pytest.fixture(autouse=True)
def default_desktop_settings(monkeypatch):
    """The defaults are under test, whatever the developer's shell exports."""
    monkeypatch.delenv("MONAILABEL_DESKTOP_NETWORK", raising=False)
    monkeypatch.delenv("MONAILABEL_DESKTOP_BACKEND_URL", raising=False)


@pytest.fixture
def sockets():
    """A private directory with a path short enough for a client to connect to."""
    with tempfile.TemporaryDirectory(prefix="monai-api-") as directory:
        os.chmod(directory, 0o700)
        yield Path(directory)


@pytest.fixture
def relays():
    relays = ApiRelays()
    yield relays
    relays.shutdown()


@contextmanager
def serving(app, **options):
    """Serve on a real loopback socket, with forwarded headers handled as the launcher does."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    options = {"proxy_headers": False, **options}
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, **options))
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started, "The disposable server did not start"
        yield listener.getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(timeout=30)


def through(path, url, **options):
    """An HTTP client inside a desktop: every connection goes to its API socket."""
    verify = options.pop("verify", True)
    transport = httpx.HTTPTransport(uds=str(path), verify=verify)
    return httpx.Client(transport=transport, base_url=url, timeout=30, **options)


class Peers(socketserver.ThreadingTCPServer):
    """A listener that answers each connection with the address it came from."""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.server.peers.append(self.client_address)
            self.request.sendall(f"{self.client_address[0]}\n".encode())
            while data := self.request.recv(65536):
                self.request.sendall(data)

    def __init__(self):
        self.peers = []
        super().__init__(("127.0.0.1", 0), self.Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()


@pytest.fixture
def peers():
    with Peers() as server:
        yield server
        server.shutdown()


def connect(path):
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.settimeout(10)
        connection.connect(str(path))
    except OSError:
        connection.close()
        raise
    return connection


def line(connection):
    data = b""
    while not data.endswith(b"\n"):
        block = connection.recv(1)
        if not block:
            break
        data += block
    return data


def test_relay_passes_bytes_both_ways_from_its_own_address(relays, sockets, peers):
    relays.listener = Listener("http", "127.0.0.1", peers.server_address[1])
    path = sockets / "api.sock"
    relays.open("viewer", path)
    status = path.lstat()
    assert stat.S_ISSOCK(status.st_mode) and stat.S_IMODE(status.st_mode) == 0o600
    with connect(path) as connection:
        # Never the default loopback address, which the server takes for a local person.
        assert line(connection) == f"{RELAY_ADDRESS}\n".encode()
        connection.sendall(b"request bytes, unchanged \x00\xff")
        # A client that has finished sending still receives the whole answer.
        connection.shutdown(socket.SHUT_WR)
        answer = b""
        while block := connection.recv(65536):
            answer += block
        assert answer == b"request bytes, unchanged \x00\xff"
    assert [peer[0] for peer in peers.peers] == [RELAY_ADDRESS]


def test_ending_a_desktop_closes_its_listener_connections_and_socket(relays, sockets, peers):
    relays.listener = Listener("http", "127.0.0.1", peers.server_address[1])
    first, second = sockets / "first.sock", sockets / "second.sock"
    relays.open("first", first)
    relays.open("second", second)
    with connect(first) as connection, connect(second) as other:
        assert line(connection) and line(other)
        relays.close("first")
        assert not first.exists()
        assert connection.recv(1) == b""
        with pytest.raises(OSError):
            connect(first)
        # Another desktop is unaffected, and ending twice is harmless.
        relays.close("first")
        other.sendall(b"still open\n")
        assert line(other) == b"still open\n"
    relays.shutdown()
    assert not second.exists()
    with pytest.raises(DomainError, match="stopping"):
        relays.open("third", sockets / "third.sock")
    assert not list(sockets.iterdir())
    relays.close("second")


def test_relay_reaches_nothing_before_the_server_has_a_listener(relays, sockets):
    path = sockets / "api.sock"
    relays.open("viewer", path)
    with connect(path) as connection:
        assert connection.recv(1) == b""


def test_relay_replaces_a_socket_left_by_a_stopped_server(relays, sockets, peers):
    relays.listener = Listener("http", "127.0.0.1", peers.server_address[1])
    path = sockets / "api.sock"
    with socket.socket(socket.AF_UNIX) as stale:
        stale.bind(str(path))
    relays.open("viewer", path)
    with connect(path) as connection:
        assert line(connection) == f"{RELAY_ADDRESS}\n".encode()
    # Opening again for the same desktop leaves one listener, not two.
    relays.open("viewer", path)
    with connect(path) as connection:
        assert line(connection) == f"{RELAY_ADDRESS}\n".encode()


def test_relay_limits_the_connections_of_one_desktop(relays, sockets, peers):
    relays.listener = Listener("http", "127.0.0.1", peers.server_address[1])
    path = sockets / "api.sock"
    relays.open("viewer", path)
    connections = [connect(path) for _ in range(CONNECTIONS)]
    try:
        assert all(line(connection) for connection in connections)
        with connect(path) as refused:
            assert refused.recv(1) == b""
        connections.pop().close()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with connect(path) as connection:
                if line(connection):
                    break
            time.sleep(0.05)
        else:
            pytest.fail("A closed connection did not free its place")
    finally:
        for connection in connections:
            connection.close()


@pytest.mark.parametrize("claimed", ["shared", "link", "missing", "other_account"])
def test_relay_listens_only_in_a_directory_private_to_the_server(
    relays, sockets, tmp_path, monkeypatch, claimed
):
    directory = sockets / "viewer-api"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    if claimed == "shared":
        directory.mkdir()
        directory.chmod(0o750)
    elif claimed == "link":
        directory.symlink_to(elsewhere)
    elif claimed == "other_account":
        directory.mkdir(mode=0o700)
        uid = os.getuid()
        monkeypatch.setattr("monailabel.server.desktops.relay.os.getuid", lambda: uid + 1)
    with pytest.raises(DomainError, match="could not be connected"):
        relays.open("viewer", directory / "api.sock")
    assert not list(elsewhere.iterdir())
    assert claimed in {"link", "missing"} or not list(directory.iterdir())


def test_relay_binds_below_a_path_longer_than_a_socket_address(relays, tmp_path, peers):
    relays.listener = Listener("http", "127.0.0.1", peers.server_address[1])
    directory = tmp_path / ("long-" * 30) / "viewer-api"
    directory.mkdir(parents=True, mode=0o700)
    path = directory / "api.sock"
    assert len(str(path)) > 108
    relays.open("viewer", path)
    entry = os.open(path, os.O_PATH)
    try:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(10)
            connection.connect(f"/proc/self/fd/{entry}")
            assert line(connection) == f"{RELAY_ADDRESS}\n".encode()
    finally:
        os.close(entry)
    relays.close("viewer")
    assert not path.exists()


@pytest.mark.parametrize(
    "server,scheme,expected",
    [
        (("127.0.0.1", 8123), "http", Listener("http", "127.0.0.1", 8123)),
        (("192.0.2.10", 8123), "https", Listener("https", "192.0.2.10", 8123)),
        (("192.0.2.10", 8123), "wss", Listener("https", "192.0.2.10", 8123)),
        # A dual-stack listener that accepted an IPv4 connection.
        (("::ffff:192.0.2.10", 8123), "http", Listener("http", "192.0.2.10", 8123)),
        (("0.0.0.0", 8123), "http", Listener("http", "127.0.0.1", 8123)),
        # The relay's own address exists only in IPv4; a Unix socket has no port.
        (("::1", 8123), "http", None),
        (("2001:db8::10", 8123), "http", None),
        (("/run/server.sock", None), "http", None),
        (None, "http", None),
    ],
)
def test_relay_target_is_the_address_the_server_accepted_a_connection_on(server, scheme, expected):
    relays = ApiRelays()
    relays.note(
        {
            "type": "http",
            "scheme": scheme,
            "server": server,
            # Nothing a request says about itself moves the target.
            "client": ("203.0.113.9", 4000),
            "headers": [(b"host", b"internal.example:5432"), (b"x-forwarded-proto", b"https")],
        }
    )
    assert relays.listener == expected
    known = Listener("http", "127.0.0.1", 8000)
    relays.listener = known
    relays.note({"type": "http", "scheme": "http", "server": ("::1", 9000)})
    assert relays.listener == known


def boundary(client, **scope):
    """The scope the application sees for a connection from ``client``."""
    seen = {}

    async def application(scope, receive, send):
        seen.update(scope)

    scope = {
        "type": "http",
        "scheme": "http",
        "path": "/",
        "headers": [(b"host", b"localhost")],
        "client": client,
        "app": SimpleNamespace(state=SimpleNamespace()),
        **scope,
    }
    import asyncio

    asyncio.run(RelayBoundary(application)(scope, None, None))
    return seen


@pytest.mark.parametrize(
    "address,kept,local",
    [
        (RELAY_ADDRESS, False, False),
        ("::ffff:" + RELAY_ADDRESS, False, False),
        ("127.0.0.1", True, True),
        ("::1", True, True),
        ("127.77.76.2", True, True),
        ("192.0.2.10", True, False),
    ],
)
def test_relayed_connections_have_no_peer_address(address, kept, local, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":42")
    monkeypatch.delenv("MONAILABEL_NATIVE_VIEWERS", raising=False)
    monkeypatch.setattr("monailabel.server.console_api.sys.platform", "linux")
    seen = boundary((address, 40000))
    assert seen["client"] == ((address, 40000) if kept else None)
    # A desktop that asks for a viewer gets another desktop, never a window on the host.
    assert local_desktop(Request(seen)) is local
    assert boundary((address, 40000), type="websocket")["client"] == seen["client"]
    assert boundary(None)["client"] is None


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    def create(**settings):
        for name, value in settings.items():
            monkeypatch.setenv(name, value)
        return create_app(tmp_path / "workspace", chat_provider=ScriptedChat())

    return create


@pytest.mark.parametrize(
    "listen,tls,expected",
    [
        (("0.0.0.0", 8123), True, Listener("https", "127.0.0.1", 8123)),
        (("192.0.2.7", 8000), False, Listener("http", "192.0.2.7", 8000)),
        # An IPv6-only server has no address the relay can connect from.
        (("::", 8000), False, None),
        (None, False, None),
    ],
)
def test_launcher_address_serves_desktops_before_any_request(workspace, listen, tls, expected):
    from starlette.testclient import TestClient

    app = workspace()
    app.state.direct_tls = tls
    if listen:
        app.state.listen = listen
    with TestClient(app):
        # No request has been made: a desktop that outlived a restart is served already.
        assert app.state.services.desktops.relays.listener == expected


@pytest.mark.parametrize(
    "settings,options",
    [
        ({}, {}),
        # Uvicorn's own handling, and a server that trusts every loopback address as a
        # proxy, would let a local peer name the client it speaks for.
        ({}, {"proxy_headers": True, "forwarded_allow_ips": "127.0.0.1,::1"}),
        ({"MONAILABEL_TRUSTED_PROXIES": "127.0.0.0/8,::1"}, {}),
    ],
)
def test_desktop_requests_are_never_treated_as_local(workspace, sockets, settings, options):
    app = workspace(**settings)
    with serving(app, **options) as port:
        url = f"http://127.0.0.1:{port}"
        relays = app.state.services.desktops.relays
        with httpx.Client(base_url=url) as local:
            assert local.get("/api/auth/status").json() == {"setup_required": True}
            assert relays.listener == Listener("http", "127.0.0.1", port)
            path = sockets / "api.sock"
            relays.open("viewer", path)
            with through(path, url) as desktop:
                assert desktop.get("/api/auth/status").json() == {"setup_required": True}
                # The first administrator is created by a person at this computer.
                for claim in ({}, {"x-forwarded-for": "127.0.0.1"}, {"x-forwarded-for": "::1"}):
                    refused = desktop.post("/api/auth/setup", json=OWNER, headers=claim)
                    assert refused.status_code == 403, refused.text
                assert local.post("/api/auth/setup", json=OWNER).status_code == 201
                token = local.post("/api/auth/token").json()["token"]
                bearer = {"Authorization": f"Bearer {token}"}
                assert desktop.get("/api/auth/me", headers=bearer).json()["username"] == "owner"

                project = small_project(local)["project_id"]
                asset = local.get(f"/api/projects/{project}/assets").json()[0]["id"]
                files = f"/api/assets/{asset}/viewer-files"
                assert local.get(files).status_code == 200
                # Host paths are for a viewer that shares this computer's files.
                for claim in ({}, {"x-forwarded-for": "127.0.0.1"}):
                    refused = desktop.get(files, headers=bearer | claim)
                    assert refused.status_code == 403, refused.text

                # Failed sign-ins from desktops never use up this computer's allowance,
                # whatever address each one claims.
                wrong = {"username": "owner", "password": "not-the-password"}
                for attempt in range(8):
                    claim = {"x-forwarded-for": f"203.0.113.{attempt}"}
                    assert (
                        desktop.post("/api/auth/login", json=wrong, headers=claim).status_code
                        == 401
                    )
                throttled = desktop.post(
                    "/api/auth/login", json=wrong, headers={"x-forwarded-for": "203.0.113.99"}
                )
                assert throttled.status_code == 429
                assert local.post("/api/auth/login", json=wrong).status_code == 401
                assert local.post("/api/auth/login", json=OWNER).status_code == 200
            relays.close("viewer")
            assert not path.exists()


@pytest.mark.parametrize("certificate", ["generated", "own"])
def test_tls_stays_between_the_viewer_and_the_server(
    workspace, sockets, tmp_path, monkeypatch, certificate
):
    monkeypatch.setenv("MONAILABEL_ALLOWED_HOSTS", "label.example.test,localhost,127.0.0.1")
    local = ensure_local_certificate(tmp_path / "workspace", "127.0.0.1")
    app = workspace()
    authority = local.authority.read_text()
    tls = {"ssl_certfile": str(local.certificate), "ssl_keyfile": str(local.key)}
    with serving(app, **tls) as port:
        desktops = app.state.services.desktops
        trust = ssl.create_default_context(cafile=str(local.authority))
        with httpx.Client(base_url=f"https://127.0.0.1:{port}", verify=trust) as direct:
            assert direct.get("/api/auth/status").status_code == 200
        assert desktops.relays.listener == Listener("https", "127.0.0.1", port)
        if certificate == "generated":
            url = desktops.viewer_url(f"https://127.0.0.1:{port}", authority)
            assert url == f"https://127.0.0.1:{port}"
        else:
            # The port a browser names is not where the relay connects.
            url = desktops.viewer_url("https://label.example.test:5432", None)
            assert url == f"https://label.example.test:{port}"
        path = sockets / "api.sock"
        desktops.relays.open("viewer", path)
        # The viewer checks the server's certificate for the name it was given.
        with through(path, url, verify=trust) as desktop:
            assert desktop.get("/api/auth/status").json() == {"setup_required": True}
            assert desktop.post("/api/auth/setup", json=OWNER).status_code == 403
        with (
            through(path, f"https://other.example.test:{port}", verify=trust) as other,
            pytest.raises(httpx.ConnectError),
        ):
            other.get("/api/auth/status")


def sessions(tmp_path, monkeypatch, listener=None, **settings):
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    desktops = DesktopSessions(SimpleNamespace(list=lambda kind: []), None, tmp_path)
    desktops.relays.listener = listener
    return desktops


PLAIN = Listener("http", "192.0.2.10", 8123)
SECURE = Listener("https", "192.0.2.10", 8123)


@pytest.mark.parametrize(
    "listener,allowed,backend,authority,expected",
    [
        # Plain HTTP and the generated certificate: any accepted loopback name will do.
        (PLAIN, None, "http://192.0.2.10:8123", None, "http://127.0.0.1:8123"),
        (SECURE, None, "https://192.0.2.10:8123", "ca", "https://127.0.0.1:8123"),
        (PLAIN, "*", "http://192.0.2.10:8123", None, "http://127.0.0.1:8123"),
        (PLAIN, "label.example.org,localhost", "http://x", None, "http://localhost:8123"),
        (PLAIN, "192.0.2.10,label.example.org", "http://x", None, "http://label.example.org:8123"),
        (SECURE, "b.example.org,a.example.org", "https://x", "ca", "https://a.example.org:8123"),
        # The administrator's certificate: the name the browser used, on the server's port.
        (SECURE, None, "https://localhost", None, "https://localhost:8123"),
        (
            SECURE,
            "label.example.org",
            "https://label.example.org",
            None,
            "https://label.example.org:8123",
        ),
        (
            SECURE,
            "*.example.org",
            "https://label.example.org:5432",
            None,
            "https://label.example.org:8123",
        ),
    ],
)
def test_viewer_address_passes_the_host_and_certificate_checks(
    tmp_path, monkeypatch, listener, allowed, backend, authority, expected
):
    monkeypatch.delenv("MONAILABEL_ALLOWED_HOSTS", raising=False)
    settings = {"MONAILABEL_ALLOWED_HOSTS": allowed} if allowed else {}
    desktops = sessions(tmp_path, monkeypatch, listener, **settings)
    url = desktops.viewer_url(backend, authority)
    assert url == expected
    # The desktop runtime accepts what the server chose.
    name, port = BrowserDesktop.forwarding({"url": url})
    assert (name, port) == (expected.split("//")[1].split(":")[0], 8123)


@pytest.mark.parametrize(
    "listener,allowed,backend,authority,message",
    [
        (None, None, "http://127.0.0.1:8123", None, "IPv4"),
        (PLAIN, "192.0.2.10", "http://192.0.2.10:8123", None, "Add localhost"),
        (PLAIN, "*.example.org,[::1]", "http://192.0.2.10:8123", None, "Add localhost"),
        (SECURE, "192.0.2.10", "https://192.0.2.10:8123", "ca", "Add localhost"),
        # With the administrator's certificate no other name is known to match it.
        (SECURE, None, "https://192.0.2.10:8123", None, "certificate covers"),
        (SECURE, None, "https://[2001:db8::10]:8123", None, "certificate covers"),
        (SECURE, "label.example.org", "https://other.example.org", None, "certificate covers"),
        (SECURE, "*", "https://bad_name.example.org", None, "certificate covers"),
    ],
)
def test_viewer_address_is_refused_when_no_name_would_pass(
    tmp_path, monkeypatch, listener, allowed, backend, authority, message
):
    monkeypatch.delenv("MONAILABEL_ALLOWED_HOSTS", raising=False)
    settings = {"MONAILABEL_ALLOWED_HOSTS": allowed} if allowed else {}
    desktops = sessions(tmp_path, monkeypatch, listener, **settings)
    with pytest.raises(DomainError, match=message):
        desktops.viewer_url(backend, authority)


def test_host_network_is_an_explicit_choice(tmp_path, monkeypatch):
    desktops = sessions(tmp_path, monkeypatch, None, MONAILABEL_DESKTOP_NETWORK="host")
    assert desktops.viewer_url("https://192.0.2.10:8123", None) == "https://192.0.2.10:8123"
    for value in ("bridge", "hots", "none,host"):
        monkeypatch.setenv("MONAILABEL_DESKTOP_NETWORK", value)
        with pytest.raises(DomainError, match="must be none or host"):
            desktops.viewer_url("http://127.0.0.1:8123", None)
    for value in ("", "none", " None "):
        monkeypatch.setenv("MONAILABEL_DESKTOP_NETWORK", value)
        assert desktops.runtime.isolated


@pytest.mark.parametrize(
    "host,accepted",
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("label.example.org", True),
        ("xn--bcher-kva.example", True),
        ("127.0.0.2", False),
        ("192.0.2.10", False),
        ("0", False),
        ("::1", False),
        ("", False),
        ("*.example.org", False),
        ("Label.example.org", False),
        ("label.example.org.", False),
        ("-label.example.org", False),
        ("label example", False),
        ("label:127.0.0.1", False),
        ("label\n127.0.0.1", False),
        ("a" * 64 + ".example", False),
    ],
)
def test_only_a_plain_name_or_loopback_stands_for_the_server_in_a_desktop(host, accepted):
    assert local_name(host) is accepted


def runtime_fixture(tmp_path, monkeypatch, serve_api=None):
    """The real container arguments with Docker, images and viewers replaced."""
    monkeypatch.setenv("MONAILABEL_DESKTOP_SOCKET_DIR", str(tmp_path))
    runtime = BrowserDesktop(tmp_path / "sessions", "fixture", tmp_path / "tools")
    runtime.serve_api = serve_api
    return docker(runtime, tmp_path, monkeypatch)


def docker(runtime, tmp_path, monkeypatch):
    executable = tmp_path / "tools/slicer/Slicer"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.touch()
    runtime.viewers.root = tmp_path / "tools"
    runtime.calls, runtime.containers = [], set()

    def run(*args, **kwargs):
        runtime.calls.append(args)
        if args[0] == "run":
            identifier = args[args.index("--name") + 1].rsplit("-", 1)[-1]
            runtime.containers.add(identifier)
            (runtime.root / identifier / "started").touch()
            runtime.socket(identifier).touch()
        elif args[0] == "rm":
            runtime.containers.discard(args[-1].rsplit("-", 1)[-1])
        elif args[0] == "ps":
            identifier = args[-1].removeprefix("name=^/").removesuffix("$").rsplit("-", 1)[-1]
            return "container" if identifier in runtime.containers else ""
        return ""

    monkeypatch.setattr(runtime, "prepare", lambda progress: "fixture-image")
    monkeypatch.setattr(
        runtime.viewers,
        "ensure",
        lambda *args, **kwargs: SimpleNamespace(executable=str(executable)),
    )
    monkeypatch.setattr(runtime, "run", run)
    monkeypatch.setattr(runtime, "save_log", lambda identifier: None)
    return runtime


def arguments(runtime):
    return next(call for call in runtime.calls if call[0] == "run")


def options(arguments, name):
    return [arguments[i + 1] for i, value in enumerate(arguments) if value == name]


@pytest.mark.parametrize(
    "url,port,mapped",
    [
        ("http://127.0.0.1:8123", 8123, []),
        ("https://localhost:8443", 8443, []),
        ("https://label.example.org", 443, ["label.example.org:127.0.0.1"]),
        ("http://label.example.org", 80, ["label.example.org:127.0.0.1"]),
    ],
)
def test_desktop_container_has_no_network_and_reads_its_api_socket(
    tmp_path, monkeypatch, url, port, mapped
):
    served = []

    def serve(identifier, path):
        # The server listens before the container exists, in a directory of its own.
        assert not runtime.calls
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        served.append((identifier, path))

    runtime = runtime_fixture(tmp_path, monkeypatch, serve)
    runtime.start("viewer", "slicer", {"url": url, "token": "secret"}, lambda message: None)
    run = arguments(runtime)
    assert options(run, "--network") == ["none"]
    assert "host" not in run
    assert options(run, "--add-host") == mapped
    api = runtime.api_socket("viewer")
    assert served == [("viewer", api)]
    volumes = options(run, "--volume")
    assert f"{api.parent}:/api:ro" in volumes
    # The desktop writes its session and display directories, and none that holds the API.
    writable = [volume.split(":")[0] for volume in volumes if volume.endswith(":rw")]
    assert writable == [str(runtime.root / "viewer"), str(runtime.socket("viewer").parent)]
    assert all(not api.is_relative_to(directory) for directory in writable)
    assert json.loads((runtime.root / "viewer/runtime.json").read_text())["api"] == {
        "port": port,
        "socket": "/api/api.sock",
    }
    assert json.loads((runtime.root / "viewer/launch.json").read_text())["url"] == url
    for hardening in ("--read-only", "--init"):
        assert hardening in run
    assert options(run, "--cap-drop") == ["ALL"]
    runtime.stop("viewer")
    assert not api.parent.exists()


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "http://192.0.2.10:8123",
        "http://127.0.0.2:8123",
        "http://[::1]:8123",
        "http://169.254.169.254",
        "http://label_example:8123",
        "http://label.example.org:99999",
        "http://label.example.org:port",
        "ftp://label.example.org",
        "label.example.org:8123",
        "http://:8123",
    ],
)
def test_isolated_desktop_refuses_a_server_address_it_could_not_map(tmp_path, monkeypatch, url):
    runtime = runtime_fixture(tmp_path, monkeypatch, lambda identifier, path: None)
    monkeypatch.setattr(runtime, "prepare", lambda progress: pytest.fail("provisioned"))
    configuration = {} if url is None else {"url": url}
    with pytest.raises(DomainError, match="host name or 127.0.0.1"):
        runtime.start("viewer", "slicer", configuration, lambda message: None)
    assert not runtime.calls and not (runtime.root / "viewer").exists()


def test_isolated_desktop_does_not_start_without_its_api_or_a_known_network(tmp_path, monkeypatch):
    runtime = runtime_fixture(tmp_path, monkeypatch)
    configuration = {"url": "http://127.0.0.1:8123"}
    with pytest.raises(DomainError, match="Nothing serves the API"):
        runtime.start("viewer", "slicer", configuration, lambda message: None)
    runtime.serve_api = lambda identifier, path: None
    monkeypatch.setenv("MONAILABEL_DESKTOP_NETWORK", "bridge")
    with pytest.raises(DomainError, match="must be none or host"):
        runtime.start("viewer", "slicer", configuration, lambda message: None)
    assert not runtime.calls and not (runtime.root / "viewer").exists()

    def unavailable(identifier, path):
        raise DomainError("The desktop could not be connected to the server.", status=503)

    monkeypatch.delenv("MONAILABEL_DESKTOP_NETWORK")
    runtime.serve_api = unavailable
    with pytest.raises(DomainError, match="could not be connected"):
        runtime.start("viewer", "slicer", configuration, lambda message: None)
    assert not runtime.calls


def test_host_network_desktop_has_no_api_socket(tmp_path, monkeypatch):
    runtime = runtime_fixture(tmp_path, monkeypatch, lambda *_: pytest.fail("served"))
    monkeypatch.setenv("MONAILABEL_DESKTOP_NETWORK", "host")
    runtime.start("viewer", "slicer", {"url": "http://192.0.2.10:8123"}, lambda message: None)
    run = arguments(runtime)
    assert options(run, "--network") == ["host"]
    assert not options(run, "--add-host")
    assert not any(":/api" in volume for volume in options(run, "--volume"))
    assert "api" not in json.loads((runtime.root / "viewer/runtime.json").read_text())
    assert not runtime.api_socket("viewer").parent.exists()


@pytest.fixture
def desktops(http, tmp_path, monkeypatch, sockets):
    """Desktop sessions with their real lifecycle and Docker replaced."""
    desktops = http.app.state.services.desktops
    desktops.runtime.sockets = sockets / "desktops"
    docker(desktops.runtime, tmp_path, monkeypatch)
    return desktops


def launch(http, client, asset):
    job = client.post(f"/api/assets/{asset['id']}/viewer?target=browser")
    return client.wait(job["id"])["url"].rsplit("/", 1)[-1]


def test_api_socket_lives_exactly_as_long_as_its_desktop(http, client, seeded, desktops, peers):
    runtime, relays = desktops.runtime, desktops.relays
    first = launch(http, client, seeded[1][0])
    second = launch(http, client, seeded[1][1])
    configuration = json.loads((runtime.root / first / "launch.json").read_text())
    assert configuration["url"] == "http://127.0.0.1:80"
    assert desktops.auth.authenticate(configuration["token"]).username == "owner"
    relays.listener = Listener("http", "127.0.0.1", peers.server_address[1])
    for identifier in (first, second):
        with connect(runtime.api_socket(identifier)) as connection:
            assert line(connection) == f"{RELAY_ADDRESS}\n".encode()
    with connect(runtime.api_socket(second)) as connection:
        assert line(connection)
        assert http.delete(f"/api/desktops/{first}").status_code == 204
        assert not runtime.api_socket(first).parent.exists()
        assert first not in runtime.containers
        connection.sendall(b"the other desktop keeps its API\n")
        assert line(connection) == b"the other desktop keeps its API\n"
    # A desktop whose container exited on its own is ended when it is next looked at.
    runtime.containers.discard(second)
    assert http.get(f"/api/desktops/{second}").status_code == 410
    assert not runtime.api_socket(second).parent.exists()
    assert not list(runtime.sockets.iterdir())


@pytest.mark.parametrize("failure", ["run", "not_ready"])
def test_failed_start_leaves_no_api_socket(http, client, seeded, desktops, monkeypatch, failure):
    runtime = desktops.runtime
    run = runtime.run

    def failing(*args, **kwargs):
        if args[0] == "run":
            identifier = args[args.index("--name") + 1].rsplit("-", 1)[-1]
            # The server was already listening for this desktop.
            assert stat.S_ISSOCK(runtime.api_socket(identifier).lstat().st_mode)
            if failure == "run":
                raise DomainError("Browser desktop setup failed.", status=503)
            return ""
        return run(*args, **kwargs)

    monkeypatch.setattr(runtime, "run", failing)
    job = client.post(f"/api/assets/{seeded[1][0]['id']}/viewer?target=browser")
    with pytest.raises(RuntimeError, match="setup failed|could not start"):
        client.wait(job["id"])
    (desktop,) = desktops.store.list(DesktopSession)
    assert desktop.ended
    assert not runtime.api_socket(desktop.id).parent.exists()
    assert not list(runtime.sockets.iterdir())


def test_viewer_address_refusal_starts_nothing(http, client, seeded, desktops, monkeypatch):
    monkeypatch.setenv("MONAILABEL_ALLOWED_HOSTS", "192.0.2.10")
    job = client.post(f"/api/assets/{seeded[1][0]['id']}/viewer?target=browser")
    with pytest.raises(RuntimeError, match="Add localhost"):
        client.wait(job["id"])
    # No token, session or container exists for a desktop that could not reach the server.
    assert not desktops.store.list(DesktopSession)
    assert not desktops.runtime.calls


def test_server_stop_removes_sockets_and_restart_serves_running_desktops(
    http, client, seeded, desktops, tmp_path, peers
):
    runtime = desktops.runtime
    identifier = launch(http, client, seeded[1][0])
    ended = launch(http, client, seeded[1][1])
    assert http.delete(f"/api/desktops/{ended}").status_code == 204
    path = runtime.api_socket(identifier)
    assert stat.S_ISSOCK(path.lstat().st_mode)
    desktops.close()
    # The container keeps running with its read-only view of an empty directory.
    assert not path.exists() and path.parent.is_dir()
    assert identifier in runtime.containers

    restarted = DesktopSessions(desktops.store, desktops.auth, tmp_path)
    try:
        assert restarted.runtime.api_socket(identifier) != path
        assert not restarted.relays._relays
        restarted.runtime.sockets = runtime.sockets
        restarted.restore()
        assert list(restarted.relays._relays) == [identifier]
        restarted.relays.listener = Listener("http", "127.0.0.1", peers.server_address[1])
        with connect(path) as connection:
            assert line(connection) == f"{RELAY_ADDRESS}\n".encode()
    finally:
        restarted.close()
    assert not path.exists()


def test_container_forwarder_gives_the_viewer_a_loopback_address(workspace, sockets):
    """The script inside the container, the relay and the server, without Docker."""
    app = workspace()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        inside = probe.getsockname()[1]
    with serving(app) as port:
        relays = app.state.services.desktops.relays
        httpx.get(f"http://127.0.0.1:{port}/api/auth/status").raise_for_status()
        path = sockets / "api.sock"
        relays.open("viewer", path)
        forwarder = subprocess.Popen(
            [sys.executable, str(RESOURCES / "desktop/api_forward.py"), str(inside), str(path)]
        )
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    socket.create_connection(("127.0.0.1", inside), timeout=1).close()
                    break
                except OSError:
                    assert forwarder.poll() is None and time.monotonic() < deadline
                    time.sleep(0.05)
            # The viewer keeps an ordinary URL; the port is the one it was given.
            with httpx.Client(base_url=f"http://localhost:{inside}") as viewer:
                assert viewer.get("/api/auth/status").json() == {"setup_required": True}
                assert viewer.post("/api/auth/setup", json=OWNER).status_code == 403
                large = viewer.post("/api/auth/login", content=b"x" * 200_000)
                assert large.status_code in {413, 422}
            relays.close("viewer")
            # The forwarder outlives a closed relay and reports it as a closed connection.
            with pytest.raises(httpx.HTTPError):
                httpx.get(f"http://127.0.0.1:{inside}/api/auth/status", timeout=10)
            assert forwarder.poll() is None
        finally:
            forwarder.terminate()
            forwarder.wait(timeout=10)
