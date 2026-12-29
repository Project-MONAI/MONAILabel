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

"""The OHIF build uses a suitable Node from PATH or installs the pinned release itself."""

import hashlib
import io
import json
import re
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from monailabel.core.errors import DomainError
from monailabel.viewers.ohif import NODE_MAJOR, OhifManager, bundled_corepack, node_version
from monailabel.viewers.provisioning.catalog import release

# Stands in for a Node executable: answers the two probes, and as the build recipe
# records which Node ran it and which one package scripts would find by name.
# It refuses to run when it can see a credential from the server's environment.
NODE = """#!{python}
import json, os, shutil, sys
from pathlib import Path

arguments = sys.argv[1:]
if "{version}" == "broken" or "EXAMPLE_API_KEY" in os.environ:
    sys.exit(1)
if arguments == ["--version"]:
    print("{version}")
elif arguments == ["-p", "process.execPath"]:
    print(Path(__file__).resolve())
else:
    source = Path(arguments[1])
    (source / "platform/app/dist").mkdir(parents=True, exist_ok=True)
    (source / "platform/app/dist/index.html").write_text("built")
    run = {{"node": str(Path(__file__).resolve()), "by_name": shutil.which("node")}}
    with (source.parent / "builds.jsonl").open("a") as log:
        log.write(json.dumps(run) + "\\n")
"""
SPEC = release("node", "Linux", "x86_64")
PYTHON = sys.executable


def fake_node(directory: Path, version: str, corepack: bool = True) -> Path:
    node = directory / "bin/node"
    node.parent.mkdir(parents=True)
    node.write_text(NODE.format(python=PYTHON, version=version))
    node.chmod(0o755)
    if corepack:
        # The layout of official archives and of the Docker image.
        entry = directory / "lib/node_modules/corepack/dist/corepack.js"
        entry.parent.mkdir(parents=True)
        entry.touch()
        (node.parent / "corepack").symlink_to("../lib/node_modules/corepack/dist/corepack.js")
    return node


def node_archive(tmp_path: Path, version: str = "v24.24.0", **unsafe: str) -> bytes:
    """An official-style archive, optionally with one member that must be refused."""
    fake_node(tmp_path / "staged", version)
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:xz") as bundle:
        bundle.add(tmp_path / "staged", arcname="node-v24.24.0-linux-x64")
        for kind, target in unsafe.items():
            member = tarfile.TarInfo("node-v24.24.0-linux-x64/bin/npm")
            if kind == "name":
                member.name = target
                bundle.addfile(member, io.BytesIO())
            else:
                member.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
                member.linkname = target
                bundle.addfile(member)
    return stream.getvalue()


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A Linux x86_64 machine with Git and no prepared OHIF build or Node anywhere."""
    path = tmp_path / "path"
    path.mkdir()
    (path / "git").touch(mode=0o755)
    monkeypatch.setenv("PATH", str(path))
    # The server's interpreter lives in an environment of its own, off PATH; a real
    # Node that setup.sh linked into this project's environment must not be picked up.
    (tmp_path / "environment/bin").mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "environment/bin/python"))
    monkeypatch.setenv("EXAMPLE_API_KEY", "credential")
    monkeypatch.delenv("MONAILABEL_OHIF_DIST", raising=False)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")

    def network(*arguments, **options):
        raise AssertionError("Unit tests must not reach the network.")

    monkeypatch.setattr(httpx, "stream", network)
    return path


def path_node(machine: Path, version: str, corepack: bool = True) -> Path:
    node = fake_node(machine / "installed", version, corepack)
    (machine / "node").symlink_to(node)
    return node


def interpreter_node(tmp_path: Path, version: str, corepack: bool = True) -> tuple[Path, Path]:
    """Link a Node beside the interpreter as setup.sh does; returns the link and its target."""
    node = fake_node(tmp_path / "setup", version, corepack)
    link = Path(sys.executable).parent / "node"
    link.symlink_to(node)
    return link, node


def serve(monkeypatch, content: bytes = b"", *, checksum: str | None = None, status: int = 200):
    """Pin the given archive and serve it in place of nodejs.org; returns the requested URLs."""
    spec = replace(SPEC, checksum=checksum or hashlib.sha256(content).hexdigest())
    monkeypatch.setattr("monailabel.viewers.ohif.release", lambda name: spec)
    calls = []

    def stream(method, url, **options):
        calls.append(url)
        transport = httpx.MockTransport(lambda request: httpx.Response(status, content=content))
        return httpx.Client(transport=transport).stream(method, url)

    monkeypatch.setattr(httpx, "stream", stream)
    return calls


def builds(root: Path) -> list[dict]:
    log = root / "ohif/builds.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def assert_nothing_installed(root: Path) -> None:
    assert not list(root.rglob("installation.json"))
    assert not [path for path in root.rglob("*") if path.name == "node" and path.is_file()]
    assert not builds(root) and not (root / "ohif/build.json").exists()


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ("v24.24.0", (24, 24, 0)),
        ("v9.11.2", (9, 11, 2)),
        ("v100.0.1", (100, 0, 1)),
        ("v25.0.0-nightly20250101", (25, 0, 0)),
        ("24.24.0", None),
        ("not a version", None),
        ("broken", None),
    ],
)
def test_node_version_is_what_the_executable_reports(tmp_path, reported, expected):
    assert node_version(str(fake_node(tmp_path, reported))) == expected
    assert node_version(str(tmp_path / "missing")) is None


def test_corepack_must_ship_beside_the_node_that_runs(tmp_path):
    bundled = fake_node(tmp_path / "bundled", "v24.24.0")
    alone = fake_node(tmp_path / "alone", "v26.1.0", corepack=False)
    shim = tmp_path / "shims/node"
    shim.parent.mkdir()
    shim.symlink_to(bundled)
    # A shell wrapper named corepack is not the entry point the recipe can run with this Node.
    (alone.parent / "corepack").write_text("#!/bin/sh\n")
    assert bundled_corepack(str(bundled)) and bundled_corepack(str(shim))
    assert not bundled_corepack(str(alone))
    assert not bundled_corepack(str(tmp_path / "missing"))


def test_recent_path_node_with_corepack_builds_without_a_download(tmp_path, machine, monkeypatch):
    node = path_node(machine, f"v{NODE_MAJOR}.0.0")
    # PATH is consulted first, even when the environment has a suitable Node of its own.
    interpreter_node(tmp_path, "v24.24.0")
    calls = serve(monkeypatch)
    root = tmp_path / "tools"
    manager = OhifManager(root)
    assert manager.node(lambda _: None) == (str(machine / "node"), False)
    dist = manager.ensure(lambda _: None)
    assert (dist / "index.html").read_text() == "built"
    assert builds(root) == [{"node": str(node), "by_name": str(machine / "node")}]
    assert f"with {machine / 'node'}\n" in (root / "ohif/build.log").read_text()
    assert calls == [] and not (root / "node").exists()


@pytest.mark.parametrize(
    ("version", "corepack"),
    [
        (None, True),
        ("v22.22.3", True),
        # "9" sorts after "24" as text; the comparison has to be numeric.
        ("v9.99.0", True),
        ("broken", True),
        ("v26.1.0", False),
    ],
)
def test_unsuitable_path_node_installs_the_pinned_release_once(
    tmp_path, machine, monkeypatch, version, corepack
):
    if version:
        path_node(machine, version, corepack)
    calls = serve(monkeypatch, node_archive(tmp_path))
    root = tmp_path / "tools"
    messages: list[str] = []
    dist = OhifManager(root).ensure(messages.append)
    managed = root / f"node/{SPEC.version}-Linux-x86_64/node-v24.24.0-linux-x64/bin/node"
    assert (dist / "index.html").read_text() == "built"
    # The recipe and the scripts it starts by name both run the managed Node.
    assert builds(root) == [{"node": str(managed), "by_name": str(managed)}]
    assert f"with {managed}\n" in (root / "ohif/build.log").read_text()
    assert bundled_corepack(str(managed))
    assert calls == [SPEC.url]
    assert any(f"pinned Node.js {SPEC.version}" in message for message in messages)
    assert any(message.startswith("Downloading verified Node.js") for message in messages)

    assert OhifManager(root).ensure(messages.append) == dist
    assert messages[-1].startswith("Reusing OHIF") and len(builds(root)) == 1
    (root / "ohif/build.json").unlink()
    OhifManager(root).ensure(messages.append)
    assert len(builds(root)) == 2 and calls == [SPEC.url]
    assert any(message.startswith("Reusing cached Node.js") for message in messages)
    # Project members read these on the Activity page: none names a server path.
    assert not any(str(tmp_path) in message for message in messages)


@pytest.mark.parametrize("on_path", [None, "v22.22.3"])
def test_node_beside_the_interpreter_builds_without_a_download(
    tmp_path, machine, monkeypatch, on_path
):
    if on_path:
        path_node(machine, on_path)
    link, node = interpreter_node(tmp_path, f"v{NODE_MAJOR}.24.0")
    calls = serve(monkeypatch)
    root = tmp_path / "tools"
    manager = OhifManager(root)
    assert manager.node(lambda _: None) == (str(link), True)
    dist = manager.ensure(lambda _: None)
    assert (dist / "index.html").read_text() == "built"
    # It is not on PATH, so the build leads PATH with it for the scripts started by name.
    assert builds(root) == [{"node": str(node), "by_name": str(link)}]
    assert f"with {link}\n" in (root / "ohif/build.log").read_text()
    assert calls == [] and not (root / "node").exists()


@pytest.mark.parametrize(
    ("version", "corepack"), [("v22.22.3", True), ("broken", True), ("v26.1.0", False)]
)
def test_unsuitable_node_beside_the_interpreter_is_skipped(
    tmp_path, machine, monkeypatch, version, corepack
):
    interpreter_node(tmp_path, version, corepack)
    calls = serve(monkeypatch, node_archive(tmp_path))
    root = tmp_path / "tools"
    OhifManager(root).ensure(lambda _: None)
    managed = root / f"node/{SPEC.version}-Linux-x86_64/node-v24.24.0-linux-x64/bin/node"
    assert builds(root) == [{"node": str(managed), "by_name": str(managed)}]
    assert calls == [SPEC.url]


def test_concurrent_requests_share_one_download_and_build(tmp_path, machine, monkeypatch):
    calls = serve(monkeypatch, node_archive(tmp_path))
    root = tmp_path / "tools"
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: OhifManager(root).ensure(lambda _: None), range(4)))
    assert len(set(results)) == 1 and len(calls) == 1 and len(builds(root)) == 1


def test_checksum_mismatch_is_refused(tmp_path, machine, monkeypatch):
    calls = serve(monkeypatch, node_archive(tmp_path), checksum="0" * 64)
    root = tmp_path / "tools"
    with pytest.raises(DomainError, match="checksum mismatch") as refused:
        OhifManager(root).ensure(lambda _: None)
    assert f"Node {NODE_MAJOR}+" in str(refused.value)
    assert "MONAILABEL_OHIF_DIST" in str(refused.value)
    assert len(calls) == 1
    assert_nothing_installed(root)


@pytest.mark.parametrize(
    "unsafe",
    [
        {"name": "../escape"},
        {"name": "/escape"},
        {"symlink": "../../../escape"},
        {"symlink": "/etc/hostname"},
        {"hardlink": "../../escape"},
    ],
)
def test_unsafe_archive_member_is_refused(tmp_path, machine, monkeypatch, unsafe):
    serve(monkeypatch, node_archive(tmp_path, **unsafe))
    root = tmp_path / "tools"
    with pytest.raises(DomainError, match="unsafe path|unpacked safely") as refused:
        OhifManager(root).ensure(lambda _: None)
    assert "MONAILABEL_OHIF_DIST" in str(refused.value)
    assert not list(tmp_path.rglob("escape"))
    assert_nothing_installed(root)


@pytest.mark.parametrize("failure", ["unreachable", "proxy"])
def test_offline_machine_gets_both_remedies(tmp_path, machine, monkeypatch, failure):
    path_node(machine, "v22.22.3")
    calls = serve(monkeypatch, status=503)
    if failure == "unreachable":

        def unreachable(method, url, **options):
            calls.append(url)
            raise httpx.ConnectError("Temporary failure in name resolution")

        monkeypatch.setattr(httpx, "stream", unreachable)
    root = tmp_path / "tools"
    with pytest.raises(DomainError) as refused:
        OhifManager(root).ensure(lambda _: None)
    message = str(refused.value)
    assert message.startswith(f"Could not download Node.js {SPEC.version} to build OHIF.")
    assert f"Install Node {NODE_MAJOR}+ with Corepack" in message
    assert "set MONAILABEL_OHIF_DIST to a prepared build" in message
    assert refused.value.status == 503 and len(calls) == 1
    assert_nothing_installed(root)


@pytest.mark.parametrize(
    ("system", "architecture"),
    [("Darwin", "arm64"), ("Windows", "AMD64"), ("Linux", "riscv64")],
)
def test_unsupported_platform_keeps_the_manual_requirement(
    tmp_path, machine, monkeypatch, system, architecture
):
    calls: list[tuple] = []
    monkeypatch.setattr("platform.system", lambda: system)
    monkeypatch.setattr("platform.machine", lambda: architecture)
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: calls.append(a))
    root = tmp_path / "tools"
    path_node(machine, "v22.22.3")
    with pytest.raises(
        DomainError,
        match=rf"OHIF setup needs Node {NODE_MAJOR}\+, Git and Corepack, or MONAILABEL_OHIF_DIST\.",
    ):
        OhifManager(root).ensure(lambda _: None)
    assert calls == []
    assert_nothing_installed(root)
    # A recent Node is still handed to the recipe, which resolves Corepack as before.
    (machine / "node").unlink()
    recent = fake_node(machine / "recent", "v26.1.0", corepack=False)
    (machine / "node").symlink_to(recent)
    assert OhifManager(root).node(lambda _: None) == (str(machine / "node"), False)
    # A suitable Node beside the interpreter needs no pinned release for the platform.
    link, _ = interpreter_node(tmp_path, "v24.24.0")
    assert OhifManager(root).node(lambda _: None) == (str(link), True)
    assert calls == []


def test_managed_node_that_cannot_run_is_reported(tmp_path, machine, monkeypatch):
    serve(monkeypatch, node_archive(tmp_path, version="broken"))
    root = tmp_path / "tools"
    with pytest.raises(DomainError, match="does not run on this system") as refused:
        OhifManager(root).ensure(lambda _: None)
    assert "MONAILABEL_OHIF_DIST" in str(refused.value)
    assert not builds(root) and not (root / "ohif/build.json").exists()


def test_missing_git_is_reported_before_any_download(tmp_path, machine, monkeypatch):
    (machine / "git").unlink()
    calls = serve(monkeypatch, node_archive(tmp_path))
    root = tmp_path / "tools"
    with pytest.raises(DomainError, match="needs Git") as refused:
        OhifManager(root).ensure(lambda _: None)
    assert "MONAILABEL_OHIF_DIST" in str(refused.value)
    assert calls == []
    assert_nothing_installed(root)


@pytest.mark.parametrize(("machine_name", "archive"), [("x86_64", "x64"), ("aarch64", "arm64")])
def test_pinned_node_release_is_official_and_satisfies_the_recipe(machine_name, archive):
    spec = release("node", "Linux", machine_name)
    assert spec is not None and spec.archive == "tar" and spec.build is None
    assert int(spec.version.split(".")[0]) >= NODE_MAJOR
    name = f"node-v{spec.version}-linux-{archive}.tar.xz"
    assert spec.url == f"https://nodejs.org/dist/v{spec.version}/{name}"
    assert spec.algorithm == "sha256" and re.fullmatch(r"[0-9a-f]{64}", spec.checksum)
    # setup.sh installs the same release; keep the two pins together.
    setup = (Path(__file__).parents[1] / "setup.sh").read_text()
    assert f"version={spec.version}" in setup and f"checksum={spec.checksum}" in setup
    assert release("node", "Darwin", machine_name) is None
    assert release("node", "Windows", machine_name) is None
