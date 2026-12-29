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

"""Reverse-proxy trust, HSTS and the locally served API reference."""

import base64
import hashlib
import re
import socket
import threading
import time
from contextlib import contextmanager
from html.parser import HTMLParser
from pathlib import Path

import httpx
import pytest
import uvicorn
import yaml
from chat_fixture import ScriptedChat
from fastapi import Request
from fastapi.testclient import TestClient

from monailabel.server import main, network
from monailabel.server.app import create_app

PASSWORD = "test-password-1234"
OWNER = {"username": "owner", "password": PASSWORD}
LOOPBACK = ["127.0.0.1", "::1"]
PROXY = "10.0.0.5"
STATIC = Path(network.__file__).parent / "static"


def edge_app(directory, proxies=None, **settings):
    app = create_app(
        directory,
        chat_provider=ScriptedChat(),
        trusted_proxies=None if proxies is None else network.proxy_networks(proxies),
        **settings,
    )

    @app.get("/edge-probe")
    def probe(request: Request) -> dict[str, str]:
        return {"client": request.client.host, "scheme": request.url.scheme}

    return app


def peer(app, address, **options):
    return TestClient(app, client=(address, 50000), **options)


def seen(app, address, **headers):
    return peer(app, address).get("/edge-probe", headers=headers).json()


@pytest.mark.parametrize(
    "trusted,address,forwarded,client",
    [
        # Nothing is taken from a peer that is not a trusted proxy.
        (LOOPBACK, "203.0.113.9", ["127.0.0.1"], "203.0.113.9"),
        ([PROXY], "127.0.0.1", ["198.51.100.1"], "127.0.0.1"),
        (LOOPBACK, "testclient", ["127.0.0.1"], "testclient"),
        (["none"], "127.0.0.1", ["203.0.113.9"], "127.0.0.1"),
        # The proxy's own entry wins over anything the client wrote to its left.
        ([PROXY], PROXY, ["203.0.113.9"], "203.0.113.9"),
        ([PROXY], PROXY, ["127.0.0.1, 198.51.100.1, 203.0.113.9"], "203.0.113.9"),
        ([PROXY], PROXY, ["198.51.100.1", "203.0.113.9"], "203.0.113.9"),
        ([PROXY, "10.0.0.6"], PROXY, ["198.51.100.1, 203.0.113.9, 10.0.0.6"], "203.0.113.9"),
        (["172.18.0.0/16"], "172.18.0.2", ["203.0.113.9"], "203.0.113.9"),
        (LOOPBACK, "::1", ["203.0.113.9"], "203.0.113.9"),
        # When every entry is a trusted proxy the nearest one counts, never the left-most.
        ([*LOOPBACK, "172.18.0.0/16"], "172.18.0.2", ["127.0.0.1, 172.18.0.7"], "172.18.0.7"),
        ([*LOOPBACK, "172.18.0.0/16"], "127.0.0.1", ["127.0.0.1, 172.18.0.7"], "172.18.0.7"),
        (LOOPBACK, "127.0.0.1", ["127.0.0.1"], "127.0.0.1"),
        # Loopback named by a proxy on another machine is not this machine.
        ([*LOOPBACK, PROXY], PROXY, ["127.0.0.1"], PROXY),
        ([PROXY], PROXY, ["203.0.113.9, ::1"], PROXY),
        (["127.0.0.1", PROXY], "127.0.0.1", ["::1, 10.0.0.5"], PROXY),
        (["127.0.0.1", PROXY], "127.0.0.1", ["203.0.113.9, 127.0.0.1, 10.0.0.5"], PROXY),
        # Named by a proxy on this machine, it is.
        (["127.0.0.1"], "127.0.0.1", ["::1"], "::1"),
        (LOOPBACK, "127.0.0.1", ["::1, 127.0.0.1"], "127.0.0.1"),
        # Ports, brackets and a dual-stack listener's IPv4-mapped peer.
        ([PROXY], PROXY, ["203.0.113.9:4711"], "203.0.113.9"),
        ([PROXY], PROXY, ["[2001:db8::7]:4711"], "2001:db8::7"),
        ([PROXY], "::ffff:10.0.0.5", ["203.0.113.9"], "203.0.113.9"),
        (["::ffff:10.0.0.5"], PROXY, ["203.0.113.9"], "203.0.113.9"),
        # Nothing left of an unreadable entry is used.
        ([PROXY], PROXY, ["203.0.113.9, unknown"], PROXY),
        ([PROXY, "10.0.0.6"], PROXY, ["203.0.113.9, 1.2.3.4:x, 10.0.0.6"], "10.0.0.6"),
        ([PROXY], PROXY, ["203.0.113.9,"], PROXY),
        ([PROXY], PROXY, [], PROXY),
    ],
)
def test_client_is_the_nearest_address_that_is_not_a_trusted_proxy(
    trusted, address, forwarded, client
):
    proxies = network.proxy_networks(trusted)
    assert network.forwarded_client(address, forwarded, proxies) == client


def test_forwarded_headers_from_an_untrusted_peer_are_ignored(tmp_path):
    app = edge_app(tmp_path)
    spoofed = {"x-forwarded-for": "127.0.0.1", "x-forwarded-proto": "https"}
    assert seen(app, "203.0.113.9", **spoofed) == {"client": "203.0.113.9", "scheme": "http"}
    with peer(app, "203.0.113.9") as remote:
        # First-administrator setup stays limited to the server's own machine.
        assert remote.post("/api/auth/setup", json=OWNER, headers=spoofed).status_code == 403
        assert remote.get("/api/auth/status").json() == {"setup_required": True}


def test_trusted_proxy_supplies_the_client_address(tmp_path):
    app = edge_app(tmp_path, [PROXY])
    assert seen(app, PROXY, **{"x-forwarded-for": "203.0.113.9"})["client"] == "203.0.113.9"
    # An address the client wrote itself stays to the left of the proxy's and is not used.
    chain = {"x-forwarded-for": "127.0.0.1, 198.51.100.1, 203.0.113.9"}
    assert seen(app, PROXY, **chain)["client"] == "203.0.113.9"
    # Naming a proxy replaces the loopback default.
    assert seen(app, "127.0.0.1", **{"x-forwarded-for": "203.0.113.9"})["client"] == "127.0.0.1"


def test_sign_in_throttle_follows_the_client_behind_a_trusted_proxy(tmp_path):
    with peer(edge_app(tmp_path, [*LOOPBACK, PROXY]), "127.0.0.1") as local:
        assert local.post("/api/auth/setup", json=OWNER).status_code == 201
        proxy = peer(local.app, PROXY)
        wrong = {"username": "owner", "password": "wrong-password-0000"}
        attacker = {"x-forwarded-for": "203.0.113.9"}
        statuses = [
            proxy.post("/api/auth/login", json=wrong, headers=attacker).status_code
            for _ in range(9)
        ]
        assert statuses == [401] * 8 + [429]
        # Rotating a made-up left-most address does not give the attacker a new allowance.
        rotated = {"x-forwarded-for": "198.51.100.77, 203.0.113.9"}
        assert proxy.post("/api/auth/login", json=OWNER, headers=rotated).status_code == 429
        # Another person behind the same proxy is not locked out with them.
        other = {"x-forwarded-for": "203.0.113.20"}
        assert proxy.post("/api/auth/login", json=OWNER, headers=other).status_code == 200


def test_remote_client_behind_a_trusted_proxy_cannot_pass_as_loopback(tmp_path):
    with peer(edge_app(tmp_path, [*LOOPBACK, PROXY, "172.18.0.0/16"]), "127.0.0.1") as local:
        attempts = [
            # Through a proxy on the server's own machine.
            ("127.0.0.1", "203.0.113.9"),
            ("127.0.0.1", "127.0.0.1, 203.0.113.9"),
            ("::1", "::1, 203.0.113.9"),
            # Through a proxy on another machine, including a client on that machine.
            (PROXY, "203.0.113.9"),
            (PROXY, "127.0.0.1, 203.0.113.9"),
            (PROXY, "127.0.0.1"),
            (PROXY, "::1"),
            # From inside a trusted network, where the left-most entry is the client's own.
            ("172.18.0.2", "127.0.0.1, 172.18.0.7"),
            ("127.0.0.1", "127.0.0.1, 172.18.0.7"),
        ]
        for address, forwarded in attempts:
            response = peer(local.app, address).post(
                "/api/auth/setup", json=OWNER, headers={"x-forwarded-for": forwarded}
            )
            assert response.status_code == 403, (address, forwarded)
        assert local.get("/api/auth/status").json() == {"setup_required": True}
        # A browser on the server's machine still works through a proxy on that machine.
        through_proxy = local.post(
            "/api/auth/setup", json=OWNER, headers={"x-forwarded-for": "127.0.0.1"}
        )
        assert through_proxy.status_code == 201


def test_none_turns_forwarding_off(tmp_path):
    app = edge_app(tmp_path, ["none"])
    forwarded = {"x-forwarded-for": "203.0.113.9", "x-forwarded-proto": "https"}
    assert seen(app, "127.0.0.1", **forwarded) == {"client": "127.0.0.1", "scheme": "http"}
    with peer(app, "127.0.0.1") as proxy:
        assert proxy.post("/api/auth/setup", json=OWNER).status_code == 201
        wrong = {"username": "owner", "password": "wrong-password-0000"}
        for _ in range(8):
            proxy.post("/api/auth/login", json=wrong, headers=forwarded)
        # Every client now shares the proxy's address, so they share its allowance too.
        other = {"x-forwarded-for": "203.0.113.20"}
        assert proxy.post("/api/auth/login", json=OWNER, headers=other).status_code == 429


@pytest.mark.parametrize(
    "value",
    [
        "*",
        "0.0.0.0/0",
        "::/0",
        "proxy.example",
        "localhost",
        "10.0.0.5/8",
        "10.0.0.256",
        "10.0.0.5:8080",
        "10.0.0.5 10.0.0.6",
        "none,10.0.0.5",
        "",
        " , ",
    ],
)
def test_malformed_trusted_proxies_are_refused(tmp_path, monkeypatch, value):
    with pytest.raises(ValueError, match="--trusted-proxy"):
        network.proxy_networks([value])
    monkeypatch.setenv("MONAILABEL_TRUSTED_PROXIES", value)
    with pytest.raises(ValueError, match="MONAILABEL_TRUSTED_PROXIES"):
        create_app(tmp_path)
    # The launcher stops before it creates a workspace or listens.
    monkeypatch.delenv("MONAILABEL_TRUSTED_PROXIES")
    monkeypatch.setattr("sys.argv", ["monailabel-server", "--trusted-proxy", value])
    monkeypatch.setattr(main, "configure_workspace", lambda _: pytest.fail("workspace opened"))
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 2


def test_trusted_proxies_default_to_loopback_and_follow_the_environment(monkeypatch):
    monkeypatch.delenv("MONAILABEL_TRUSTED_PROXIES", raising=False)
    assert [str(n) for n in network.proxy_networks()] == ["127.0.0.1/32", "::1/128"]
    monkeypatch.setenv("MONAILABEL_TRUSTED_PROXIES", " 10.0.0.5, 172.18.0.0/16 ,fd00::/8")
    assert [str(n) for n in network.proxy_networks()] == [
        "10.0.0.5/32",
        "172.18.0.0/16",
        "fd00::/8",
    ]
    monkeypatch.setenv("MONAILABEL_TRUSTED_PROXIES", "None")
    assert network.proxy_networks() == ()


def test_compose_passes_proxy_and_hsts_settings_only_when_set():
    compose = Path(__file__).parents[1] / "compose.yaml"
    environment = yaml.safe_load(compose.read_text())["services"]["monailabel"]["environment"]
    # An empty proxy list is refused at start, so neither key may carry an empty default.
    for name in ("MONAILABEL_TRUSTED_PROXIES", "MONAILABEL_HSTS"):
        assert name in environment and environment[name] is None


def launch(monkeypatch, directory, *args):
    """Run the launcher up to the point where it would start listening."""
    started = {}
    monkeypatch.setattr("sys.argv", ["monailabel-server", "--data-dir", str(directory), *args])
    monkeypatch.setattr(main, "configure_workspace", lambda _: directory)
    monkeypatch.setattr(
        main,
        "create_app",
        lambda data_dir, *, coordinator, **settings: started.setdefault(
            "app", create_app(data_dir, chat_provider=ScriptedChat(), **settings)
        ),
    )
    monkeypatch.setattr(main.uvicorn, "run", lambda app, **options: started.update(options))
    main.main()
    return started


def test_launcher_flags_override_the_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MONAILABEL_TRUSTED_PROXIES", "none")
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    monkeypatch.delenv("MONAILABEL_HSTS", raising=False)
    started = launch(
        monkeypatch,
        tmp_path,
        "--hsts",
        "--trusted-proxy",
        "10.0.0.5,10.0.0.6",
        "--trusted-proxy",
        "172.18.0.0/16",
    )
    # Uvicorn's own forwarded-header handling stays off; the app applies the list.
    assert started["proxy_headers"] is False
    assert "FORWARDED_ALLOW_IPS" not in capsys.readouterr().out
    app = started["app"]
    for proxy in ("10.0.0.5", "10.0.0.6", "172.18.0.9"):
        forwarded = {"x-forwarded-for": "203.0.113.9", "x-forwarded-proto": "https"}
        response = peer(app, proxy).get("/", headers=forwarded)
        assert response.headers["strict-transport-security"] == "max-age=31536000"
    assert "strict-transport-security" not in peer(app, "10.0.0.7").get("/").headers


@contextmanager
def serving(app, **options):
    """Serve on a real loopback socket; the test client never sets a socket peer."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", **options))
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started, "The disposable server did not start"
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


def test_running_server_takes_no_forwarded_address_from_other_peers(tmp_path, monkeypatch, capsys):
    with socket.socket() as second:
        try:
            second.bind(("127.0.0.2", 0))
        except OSError:
            pytest.skip("This machine has no second loopback address to connect from.")
    # Uvicorn itself would follow this variable and accept the left-most address from anyone.
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    monkeypatch.delenv("MONAILABEL_TRUSTED_PROXIES", raising=False)
    started = launch(monkeypatch, tmp_path)
    assert "FORWARDED_ALLOW_IPS is not used" in capsys.readouterr().out
    options = {k: v for k, v in started.items() if k not in {"app", "host", "port"}}
    spoofed = {"x-forwarded-for": "127.0.0.1"}
    with serving(started["app"], **options) as url:
        # 127.0.0.2 is not a trusted proxy, so its claim to be 127.0.0.1 is not believed.
        transport = httpx.HTTPTransport(local_address="127.0.0.2")
        with httpx.Client(base_url=url, transport=transport) as other:
            assert other.post("/api/auth/setup", json=OWNER, headers=spoofed).status_code == 403
        with httpx.Client(base_url=url) as local:
            # The default trusts a proxy on this machine to name a remote client.
            remote = {"x-forwarded-for": "127.0.0.1, 203.0.113.9"}
            assert local.post("/api/auth/setup", json=OWNER, headers=remote).status_code == 403
            assert local.post("/api/auth/setup", json=OWNER).status_code == 201


def hsts(app, address="203.0.113.9", scheme="https", **headers):
    client = peer(app, address, base_url=f"{scheme}://testserver")
    return client.get("/", headers=headers).headers.get("strict-transport-security")


def test_hsts_is_off_unless_requested(tmp_path, monkeypatch):
    monkeypatch.delenv("MONAILABEL_HSTS", raising=False)
    assert hsts(edge_app(tmp_path)) is None
    monkeypatch.setenv("MONAILABEL_HSTS", "0")
    assert hsts(edge_app(tmp_path)) is None


def test_hsts_is_sent_over_https_only(tmp_path, monkeypatch):
    app = edge_app(tmp_path, hsts=True)
    # One host name, one year: no includeSubDomains and no preload.
    assert hsts(app) == "max-age=31536000"
    assert hsts(app, scheme="http") is None
    monkeypatch.setenv("MONAILABEL_HSTS", "1")
    from_environment = edge_app(tmp_path)
    assert hsts(from_environment) == "max-age=31536000"
    assert hsts(from_environment, scheme="http") is None
    # API answers, static files and refusals carry it as well as pages.
    with peer(app, "203.0.113.9", base_url="https://testserver") as client:
        for path in ("/api/auth/status", "/docs", "/static/app.js", "/missing"):
            header = client.get(path).headers["strict-transport-security"]
            assert header == "max-age=31536000", path


def test_hsts_follows_the_forwarded_scheme_from_a_trusted_proxy_only(tmp_path):
    app = edge_app(tmp_path, [PROXY], hsts=True)
    https = {"x-forwarded-proto": "https"}
    assert hsts(app, PROXY, "http", **https) == "max-age=31536000"
    assert seen(app, PROXY, **https)["scheme"] == "https"
    # Anyone else can send the header; it does not turn plain HTTP into HTTPS.
    assert hsts(app, "203.0.113.9", "http", **https) is None
    assert hsts(app, "127.0.0.1", "http", **https) is None
    assert hsts(edge_app(tmp_path, ["none"], hsts=True), PROXY, "http", **https) is None
    # TLS ends at the proxy, and the proxy reports a client that used plain HTTP.
    assert hsts(app, PROXY, "https", **{"x-forwarded-proto": "http"}) is None
    # An unclear value leaves the connection's own scheme in place.
    assert hsts(app, PROXY, "http", **{"x-forwarded-proto": "https, http"}) is None
    assert hsts(app, PROXY, "https", **{"x-forwarded-proto": "ftp"}) == "max-age=31536000"


def test_forwarded_https_marks_the_session_cookie_secure(tmp_path):
    with peer(edge_app(tmp_path), "127.0.0.1") as local:
        plain = local.post("/api/auth/setup", json=OWNER)
        assert plain.status_code == 201 and "secure" not in plain.headers["set-cookie"].lower()
        forwarded = {"x-forwarded-for": "203.0.113.9", "x-forwarded-proto": "https"}
        login = local.post("/api/auth/login", json=OWNER, headers=forwarded)
        assert login.status_code == 200 and "; secure" in login.headers["set-cookie"].lower()


@pytest.mark.parametrize("value", ["yes", "true", "2", "on"])
def test_unclear_hsts_setting_is_refused(tmp_path, monkeypatch, value):
    monkeypatch.setenv("MONAILABEL_HSTS", value)
    with pytest.raises(ValueError, match="MONAILABEL_HSTS"):
        create_app(tmp_path)
    monkeypatch.setattr("sys.argv", ["monailabel-server"])
    monkeypatch.setattr(main, "configure_workspace", lambda _: pytest.fail("workspace opened"))
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 2


class Page(HTMLParser):
    """Collect everything a page can load or run."""

    def __init__(self, text):
        super().__init__()
        self.values: list[str] = []
        self.links: list[str] = []
        self.inline: list[str] = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        names = dict(attrs)
        self.values += [value or "" for value in names.values()]
        self.links += [names[name] for name in ("src", "href") if name in names]
        if tag == "style" or (tag == "script" and "src" not in names):
            self.inline.append(tag)
        self.inline += [name for name in names if name == "style" or name.startswith("on")]


@pytest.mark.parametrize("path", ["/docs", "/redoc"])
def test_api_reference_loads_only_this_servers_files(http, path):
    anonymous = TestClient(http.app)
    assert anonymous.get(path).status_code == 401
    response = http.get(path)
    assert response.status_code == 200
    page = Page(response.text)
    # No inline script, style or event handler, so the page needs no inline permission.
    assert page.inline == []
    # Neither an absolute nor a scheme-relative URL: nothing comes from another host.
    assert page.links and all("//" not in value for value in page.values), page.values
    assert all(link.startswith("/static/") for link in page.links)
    assert any(link.endswith(".js") for link in page.links)
    for link in page.links:
        asset = http.get(link)
        kind = "text/css" if link.endswith(".css") else "text/javascript"
        assert asset.status_code == 200 and asset.content, link
        assert asset.headers["content-type"].startswith(kind), link
        assert asset.headers["x-content-type-options"] == "nosniff"
    assert "/openapi.json" in response.text + http.get("/static/api-docs.js").text


def test_api_reference_policy_names_no_other_host(http):
    workspace = http.get("/").headers["content-security-policy"]
    # Swagger UI runs under the same policy as the workspace itself.
    assert http.get("/docs").headers["content-security-policy"] == workspace
    redoc = http.get("/redoc").headers["content-security-policy"]
    for policy in (workspace, redoc):
        assert "http" not in policy and "*" not in policy and "unsafe" not in policy
    directives = dict(item.strip().split(" ", 1) for item in redoc.split(";"))
    assert directives["default-src"] == directives["script-src"] == "'self'"
    # ReDoc gets two exact style blocks by hash, one of them empty, and nothing wider.
    styles = directives["style-src"].split()
    empty = base64.b64encode(hashlib.sha256(b"").digest()).decode()
    assert styles[0] == "'self'" and f"'sha256-{empty}'" in styles
    assert all(re.fullmatch(r"'sha256-[A-Za-z0-9+/]{43}='", item) for item in styles[1:])
    assert directives["worker-src"] == "blob:"


def test_swagger_ui_does_not_report_this_server_to_a_public_validator(http):
    script = http.get("/static/api-docs.js").text
    assert "validatorUrl: null" in script
    assert 'url: "/openapi.json"' in script


def test_vendored_browser_files_match_their_recorded_hashes():
    vendor = STATIC / "vendor"
    table = (vendor / "README.md").read_text()
    recorded = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", table, re.M))
    served = {
        path.relative_to(vendor).as_posix()
        for path in vendor.rglob("*")
        if path.suffix in {".js", ".mjs", ".css"}
    }
    # Every file a browser can load is listed, and none was reformatted after download.
    assert served and served <= recorded.keys()
    for name, checksum in recorded.items():
        assert hashlib.sha256((vendor / name).read_bytes()).hexdigest() == checksum, name
