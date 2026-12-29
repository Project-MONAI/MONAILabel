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

"""Provision browser desktop assets and isolated native viewer containers."""

import contextlib
import hashlib
import itertools
import json
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from socket import AF_UNIX, SOCK_STREAM
from socket import socket as Connection
from urllib.parse import urlsplit

import httpx
from filelock import FileLock, Timeout

from monailabel.core.errors import DomainError
from monailabel.viewers.manager import ViewerManager
from monailabel.viewers.provisioning.desktop import extract

RESOURCES = Path(str(files("monailabel.viewers").joinpath("resources")))
NOVNC_VERSION = "1.6.0"
NOVNC_SHA256 = "5066103959ef4e9b10f37e5a148627360dd8414e4cf8a7db92bdbd022e728aaa"
HOST_NAME = re.compile(
    r"(?=.{1,253}\Z)[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*"
)
# A folder of staged bridge files, named by the hash of its contents.
BRIDGES = re.compile(r"bridges-[0-9a-f]{20}")
logger = logging.getLogger(__name__)


def local_name(host: str) -> bool:
    """Whether a desktop without a network can use ``host`` for its own loopback."""
    if host == "127.0.0.1":
        return True
    # Only a name can be mapped. Digits and dots alone would be read as an address.
    return bool(HOST_NAME.fullmatch(host)) and not host.replace(".", "").isdigit()


class BrowserDesktop:
    def __init__(
        self,
        root: Path,
        namespace: str,
        tools: Path | None = None,
        *,
        serve_api: Callable[[str, Path], None] | None = None,
    ):
        self.root = root.resolve()
        self.namespace = namespace
        # Called with a desktop's identifier and API socket path before its container
        # starts; the caller listens there for as long as the desktop runs.
        self.serve_api = serve_api
        self.viewers = ViewerManager(tools)
        self.dist = self.viewers.root / "desktop" / f"novnc-{NOVNC_VERSION}"
        socket_root = Path(os.environ.get("MONAILABEL_DESKTOP_SOCKET_DIR", tempfile.gettempdir()))
        self.sockets = socket_root / ("monailabel-desktop-" + namespace)

    @staticmethod
    def run(*args: str, timeout: int = 60) -> str:
        try:
            result = subprocess.run(
                ["docker", *args], capture_output=True, text=True, timeout=timeout
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DomainError(
                "Browser desktop requires a running Docker service on Linux.", status=503
            ) from exc
        if result.returncode:
            # Docker logs can include private session paths and application output.
            logger.error("Browser desktop Docker %s failed: %s", args[0], result.stderr[-4000:])
            raise DomainError(
                "Browser desktop setup failed. Check Docker and the server logs.", status=503
            )
        return result.stdout.strip()

    def prepare(self, progress: Callable[[str], None]) -> str:
        if (
            platform.system() != "Linux"
            or platform.machine().casefold() not in {"x86_64", "aarch64", "arm64"}
            or not shutil.which("docker")
        ):
            raise DomainError(
                "Browser desktop requires Docker on a Linux x86_64 or ARM64 server.", status=503
            )
        context = RESOURCES / "desktop"
        digest = hashlib.sha256(
            b"".join(p.read_bytes() for p in sorted(context.iterdir()) if p.is_file())
        )
        image = "monailabel-desktop:" + digest.hexdigest()[:20]
        cache = self.viewers.root / "desktop"
        cache.mkdir(parents=True, exist_ok=True)
        with FileLock(str(cache / "setup.lock"), timeout=900):
            if not self.run("image", "ls", "-q", image):
                progress("Preparing browser desktop; the first launch downloads its runtime.")
                self.run("build", "--tag", image, str(context), timeout=900)
            if not (self.dist / "vnc.html").is_file():
                progress("Preparing the browser display client.")
                with tempfile.TemporaryDirectory(dir=cache) as temporary:
                    archive = Path(temporary) / "novnc.tar.gz"
                    url = (
                        f"https://codeload.github.com/novnc/noVNC/tar.gz/refs/tags/v{NOVNC_VERSION}"
                    )
                    response = httpx.get(url, follow_redirects=True, timeout=60)
                    response.raise_for_status()
                    if hashlib.sha256(response.content).hexdigest() != NOVNC_SHA256:
                        raise DomainError("The browser display client checksum did not match.")
                    archive.write_bytes(response.content)
                    extract(archive, Path(temporary) / "unpacked", "tar.gz")
                    (Path(temporary) / "unpacked" / f"noVNC-{NOVNC_VERSION}").rename(self.dist)
        return image

    def name(self, identifier: str) -> str:
        return f"monailabel-desktop-{self.namespace}-{identifier}"

    def socket(self, identifier: str) -> Path:
        return self.sockets / identifier / "rfb.sock"

    def api_socket(self, identifier: str) -> Path:
        # Beside the display directory, not inside it: the desktop can write that one
        # and only read this one.
        return self.sockets / (identifier + "-api") / "api.sock"

    @property
    def isolated(self) -> bool:
        """Desktops have no network unless the deployment asks for the server's."""
        value = os.environ.get("MONAILABEL_DESKTOP_NETWORK", "").strip().lower() or "none"
        if value not in {"none", "host"}:
            # An unrecognised value never selects the less isolated mode.
            raise DomainError("MONAILABEL_DESKTOP_NETWORK must be none or host.", status=503)
        return value == "none"

    @staticmethod
    def forwarding(configuration: dict[str, object]) -> tuple[str, int]:
        """The name and port at which an isolated desktop's viewer expects the server."""
        try:
            url = urlsplit(str(configuration.get("url", "")))
            host, port = url.hostname or "", url.port or {"http": 80, "https": 443}[url.scheme]
        except (KeyError, ValueError):
            host, port = "", 0
        if not port or not local_name(host):
            raise DomainError(
                "An isolated desktop needs the server's URL with a host name or 127.0.0.1.",
                status=503,
            )
        return host, port

    def private_sockets(self, create: bool = False) -> None:
        # The name is predictable and the default parent is shared. Another local
        # account that created it first could replace a display socket.
        status = None
        try:
            if create:
                self.sockets.mkdir(parents=True, exist_ok=True, mode=0o700)
            status = self.sockets.lstat()
        except FileNotFoundError:
            if not create:
                return
        except OSError:
            pass
        try:
            # Any account that can write the parent could swap the directory after this
            # check. A sticky parent such as /tmp lets each rename only its own entries.
            parent = self.sockets.parent.stat()
            fixed = parent.st_uid in {0, os.getuid()} and (
                not parent.st_mode & 0o002 or bool(parent.st_mode & stat.S_ISVTX)
            )
        except OSError:
            fixed = False
        if (
            status is None
            or not fixed
            or not stat.S_ISDIR(status.st_mode)
            or status.st_uid != os.getuid()
            or stat.S_IMODE(status.st_mode) & 0o077
        ):
            logger.error("Desktop socket directory %s is not private to this account", self.sockets)
            raise DomainError(
                "The desktop socket directory is not private to the server account. "
                "Check the server logs.",
                status=503,
            )

    def display_socket(self, identifier: str) -> Connection:
        """Connect to a desktop's display server, and to nothing put in its place."""
        self.private_sockets()
        unavailable = DomainError("The desktop display is unavailable.", status=503)
        if not hasattr(os, "O_PATH"):
            raise unavailable
        # The viewer can write this directory. Hold the entry itself, never a link's
        # target: a link to another service's socket would be relayed to the browser.
        entry = os.open(self.socket(identifier), os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            status = os.fstat(entry)
            if not stat.S_ISSOCK(status.st_mode) or status.st_uid != os.getuid():
                logger.error("Desktop %s display socket was replaced", identifier)
                raise unavailable
            connection = Connection(AF_UNIX, SOCK_STREAM)
            try:
                connection.connect(f"/proc/self/fd/{entry}")
                connection.setblocking(False)
            except BaseException:
                connection.close()
                raise
            return connection
        finally:
            os.close(entry)

    def running(self, identifier: str) -> bool:
        return bool(self.run("ps", "-q", "--filter", f"name=^/{self.name(identifier)}$"))

    def start(
        self,
        identifier: str,
        viewer: str,
        configuration: dict[str, object],
        progress: Callable[[str], None],
    ) -> None:
        self.private_sockets(create=True)
        # Decided before anything is provisioned or created.
        access = self.forwarding(configuration) if self.isolated else None
        if access and self.serve_api is None:
            raise DomainError("Nothing serves the API to isolated desktops.", status=503)
        image = self.prepare(progress)
        installation = self.viewers.ensure(viewer, progress=progress)
        executable = Path(installation.executable).resolve()
        installation_root = executable.parent if viewer == "slicer" else executable.parent.parent
        # Docker on the host cannot bind-mount files from the server container's
        # site-packages. Stage the bridges in the shared tool cache instead.
        digest = hashlib.sha256()
        sources = sorted(
            p for p in RESOURCES.rglob("*") if p.is_file() and "__pycache__" not in p.parts
        )
        for source in sources:
            digest.update(source.relative_to(RESOURCES).as_posix().encode())
            digest.update(source.read_bytes())
        bridges = self.viewers.root / "desktop" / ("bridges-" + digest.hexdigest()[:20])
        bridges.parent.mkdir(parents=True, exist_ok=True)
        directory = self.root / identifier
        directory.mkdir(parents=True, mode=0o700)
        os.chmod(directory, 0o700)
        self.socket(identifier).parent.mkdir(mode=0o700)
        runtime: dict[str, object] = {
            "viewer": viewer,
            "executable": "/viewer/" + executable.relative_to(installation_root).as_posix(),
        }
        network = ["--network", "none"]
        if access is None:
            # The deployment chose the server's own network for its desktops.
            network = ["--network", "host"]
        elif self.serve_api is not None:
            name, port = access
            api = self.api_socket(identifier)
            api.parent.mkdir(mode=0o700)
            self.serve_api(identifier, api)
            # The container has loopback only. A forwarder inside it listens where the
            # viewer expects the server and passes each connection to this socket.
            runtime["api"] = {"port": port, "socket": "/api/" + api.name}
            network += ["--volume", f"{api.parent}:/api:ro"]
            if name not in {"127.0.0.1", "localhost"}:
                network += ["--add-host", f"{name}:127.0.0.1"]
        for filename, value in {"launch.json": configuration, "runtime.json": runtime}.items():
            with (directory / filename).open("x") as stream:
                os.chmod(stream.fileno(), 0o600)
                json.dump(value, stream)
        settings: list[str] = []
        if viewer == "slicer":
            # Slicer keeps a release's settings in a folder of its installation, which every
            # desktop shares and none can write. Each desktop gets an empty one of its own
            # in memory, gone with its container. Docker cannot make the folder it mounts on.
            release = installation_root / "slicer.org"
            with contextlib.suppress(OSError):
                release.mkdir(exist_ok=True)
            if release.is_dir():
                owner = f"uid={os.getuid()},gid={os.getgid()},mode=0700"
                settings = ["--tmpfs", f"/viewer/slicer.org:rw,nosuid,size=16m,{owner}"]
            # Left to itself, Slicer asks its own servers at start for a newer release and
            # for the extension catalogue. Nobody at this desktop asked for either.
            profile = directory / ".config" / "slicer.org"
            profile.mkdir(parents=True)
            (profile / "Slicer.ini").write_text(
                "[ApplicationUpdate]\nAutoUpdateCheck=false\n\n[Extensions]\nAutoUpdateCheck=false\n"
            )
        progress("Starting the private viewer desktop.")
        container = (
            "run",
            "-d",
            "--name",
            self.name(identifier),
            "--init",
            *network,
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,size=1g",
            "--shm-size",
            "1g",
            "--pids-limit",
            "512",
            "--memory",
            os.environ.get("MONAILABEL_DESKTOP_MEMORY", "8g"),
            "--cpus",
            os.environ.get("MONAILABEL_DESKTOP_CPUS", "4"),
            "--log-opt",
            "max-size=10m",
            "--log-opt",
            "max-file=2",
            "--volume",
            f"{directory}:/session:rw",
            "--volume",
            f"{self.socket(identifier).parent}:/connection:rw",
            "--volume",
            f"{installation_root}:/viewer:ro",
            "--volume",
            f"{bridges}:/bridges:ro",
            *settings,
            image,
        )
        # Held until the container exists. Until then only this lock tells a server of
        # another build, which removes the folders it finds unused, that this one is in use.
        with FileLock(str(bridges) + ".lock", timeout=60):
            fresh = not bridges.exists()
            if fresh:
                with tempfile.TemporaryDirectory(dir=bridges.parent) as temporary:
                    staged = Path(temporary) / "bridges"
                    shutil.copytree(RESOURCES, staged, ignore=shutil.ignore_patterns("__pycache__"))
                    staged.rename(bridges)
            self.run(*container)
        if fresh:
            self.remove_unused_bridges(bridges)
        for _ in range(180):
            progress("Waiting for the native viewer to become ready.")
            if not self.running(identifier):
                raise DomainError(
                    "The desktop could not start. Check its container log and retry.", status=503
                )
            if self.socket(identifier).exists() and (directory / "started").exists():
                return
            time.sleep(1)
        raise DomainError(
            "The viewer desktop did not become ready within three minutes.", status=503
        )

    def remove_unused_bridges(self, current: Path) -> None:
        """Remove the bridge folders of earlier builds that no desktop uses.

        Called once a container mounts ``current``. Whatever cannot be listed, locked or
        removed is kept, and no failure here reaches the desktop that is starting.
        """
        try:
            names = set()
            with os.scandir(current.parent) as entries:
                for entry in entries:
                    name = entry.name.removesuffix(".lock")
                    if name != current.name and BRIDGES.fullmatch(name):
                        names.add(name)
            # A folder's lock stays open while it is examined, so a few at a time.
            for batch in itertools.batched(sorted(names), 32):
                self.remove_bridges(current, batch)
        except Exception:
            logger.warning("Unused desktop bridge folders were kept", exc_info=True)

    def remove_bridges(self, current: Path, names: tuple[str, ...]) -> None:
        with contextlib.ExitStack() as held:
            free = []
            for name in names:
                folder, lock = current.with_name(name), current.with_name(name + ".lock")
                # Only a real folder and a real file under these names are a build's.
                if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
                    continue
                if lock.is_symlink() or (lock.exists() and not lock.is_file()):
                    continue
                try:
                    # A server that stages a folder holds its lock until a container mounts it.
                    held.enter_context(FileLock(str(lock), timeout=0))
                except (Timeout, OSError):
                    continue
                free.append((folder, lock))
            if not free:
                return
            # Asked with the locks held: a desktop that started from one of these folders
            # before its lock was taken here is in this list.
            listed = self.run("ps", "--all", "--no-trunc", "--format", "{{.Mounts}}", timeout=15)
            mounted = set(BRIDGES.findall(listed))
            if current.name not in mounted:
                # A list without this desktop's own folder does not show what is in use.
                raise DomainError("Docker did not list the bridge folder of a started desktop.")
            for folder, lock in free:
                if folder.name in mounted:
                    continue
                try:
                    if folder.is_dir():
                        with tempfile.TemporaryDirectory(
                            dir=folder.parent, ignore_cleanup_errors=True
                        ) as temporary:
                            # Under its name a folder is whole or gone: a start that finds
                            # it there uses it as it is.
                            folder.rename(Path(temporary) / folder.name)
                    lock.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove the bridge folder %s", folder, exc_info=True)

    def stop(self, identifier: str) -> None:
        if self.run("ps", "-aq", "--filter", f"name=^/{self.name(identifier)}$"):
            self.save_log(identifier)
            self.run("rm", "-f", self.name(identifier))
        (self.root / identifier / "launch.json").unlink(missing_ok=True)
        shutil.rmtree(self.socket(identifier).parent, ignore_errors=True)
        shutil.rmtree(self.api_socket(identifier).parent, ignore_errors=True)

    def save_log(self, identifier: str) -> None:
        try:
            output = subprocess.run(
                ["docker", "logs", "--tail", "200", self.name(identifier)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            # The native viewer can write to its session directory. Replace the log
            # atomically so a viewer-created symlink cannot redirect a host write.
            with tempfile.TemporaryDirectory(dir=self.root) as temporary:
                log = Path(temporary) / "runtime.log"
                log.write_text(output.stdout + output.stderr)
                log.chmod(0o600)
                log.replace(self.root / identifier / "runtime.log")
        except (OSError, subprocess.SubprocessError):
            logger.warning("Could not save the browser desktop log", exc_info=True)
