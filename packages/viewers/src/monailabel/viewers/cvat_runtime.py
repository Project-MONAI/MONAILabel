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

"""Prepare a private CVAT runtime and its pinned browser distribution."""

import contextlib
import hashlib
import json
import logging
import os
import platform
import re
import secrets
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import httpx
from filelock import FileLock
from platformdirs import user_cache_path

from monailabel.core.errors import DomainError

VERSION = "2.86.0"
RESOURCES = Path(str(files("monailabel.viewers").joinpath("resources/cvat")))
SOURCE_REVISION = "ee5330af56ee8441f7067577688112250239a0a9"
# A refusal is shown in the page and listed on the Activity page for every project member,
# so it names a place in words. Its path is written here, for the administrator.
logger = logging.getLogger(__name__)
# Free space kept for CVAT's database and decoded frames, and for the workspace.
RESERVE = 1024 * 1024 * 1024
# Replaced in tests, which never fill a disk.
disk_usage = shutil.disk_usage
# The passwords of the stack's database, job queue and cache. None has a default: the
# Compose file refuses to start without them.
CREDENTIALS = (
    "MONAILABEL_CVAT_POSTGRES_PASSWORD",
    "MONAILABEL_CVAT_REDIS_PASSWORD",
    "MONAILABEL_CVAT_KVROCKS_PASSWORD",
)
# The first Compose release that writes a file into a container from the Compose file,
# which is how CVAT's scheduler is kept from showing its password as an argument.
COMPOSE_MINIMUM = (2, 23, 1)
# Where the passwords are kept, as a refusal names it.
STORED = "the file credentials.env in the CVAT folder of MONAI Label's cache on the server"
RENEW = (
    "To have new passwords generated, delete that file and open the editor again. "
    "Saved drafts are kept."
)
# The services the workspace starts; Compose adds the ones they depend on.
STARTED = ["server", "importer", "chunks", "utilities"]
# What each image is, as a step of the start-up names it. The name of an image can be
# an address in an operator's own registry, which a page does not show.
PARTS = {
    "cvat/server": "the CVAT server",
    "postgres": "CVAT's database",
    "redis": "CVAT's job queue",
    "apache/kvrocks": "CVAT's cache",
    "openpolicyagent/opa": "CVAT's permission service",
}
INTERFACE = "CVAT's browser interface"
# The lines `docker pull` prints for a layer of an image.
LAYER = re.compile(
    r"([0-9a-f]{12,64}): (Pulling fs layer|Download complete|Already exists|Pull complete)"
)


def image_part(image: str) -> str:
    """The words for an image of the stack. Only the server's image can be replaced."""
    name = re.sub(r"(@sha256:[0-9a-f]+|:[^/:]+)$", "", image)
    name = name.removeprefix("docker.io/").removeprefix("library/")
    return PARTS.get(name, PARTS["cvat/server"])


def layer_progress(lines: list[str]) -> tuple[int, int, int]:
    """How many of an image's layers `docker pull` has downloaded and unpacked, of how many.

    Only counted: its output also names registries and is shown nowhere.
    """
    layers: dict[str, int] = {}
    for line in lines:
        found = LAYER.fullmatch(line.strip())
        if not found:
            continue
        if found[2] == "Pulling fs layer":
            layers.setdefault(found[1], 0)
        elif found[1] in layers:
            # A layer Docker already has needs neither step.
            layers[found[1]] = max(layers[found[1]], 1 if found[2] == "Download complete" else 2)
    states = list(layers.values())
    return sum(state > 0 for state in states), states.count(2), len(states)


def new_credentials() -> dict[str, str]:
    return {name: secrets.token_urlsafe(32) for name in CREDENTIALS}


def stack_credentials(path: Path) -> dict[str, str]:
    """The stack's passwords, generated the first time and read back ever after.

    Compose reads them from this file, so they are in no command line. A file that
    another account could have read or written is refused rather than trusted.
    """
    found = _stored_credentials(path)
    if found is not None:
        return found
    values = new_credentials()
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=".credentials-")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as output:
            output.write("".join(f"{key}={value}\n" for key, value in values.items()))
            output.flush()
            os.fsync(output.fileno())
        # A link appears complete or not at all, and never replaces passwords that a
        # running stack already uses.
        with contextlib.suppress(FileExistsError):
            os.link(temporary, path)
    finally:
        temporary.unlink()
    stored = _stored_credentials(path)
    if stored is None:
        raise _refused(path, "could not be saved", "Open the editor again.")
    return stored


def _refused(path: Path, problem: str, advice: str = RENEW) -> DomainError:
    # The log gets the path and nothing read from the file.
    logger.warning("CVAT's service passwords %s: %s", problem, path)
    return DomainError(
        f"CVAT's service passwords {problem}. They are kept in {STORED}. {advice}", status=503
    )


def _stored_credentials(path: Path) -> dict[str, str] | None:
    try:
        # A link is not followed, and a pipe put in the file's place cannot stall the read.
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise _refused(path, "cannot be read safely") from error
    try:
        details = os.fstat(descriptor)
        if (
            not stat.S_ISREG(details.st_mode)
            or details.st_uid != os.geteuid()
            or details.st_mode & 0o077
        ):
            raise _refused(
                path,
                "must be in a file that only the account running MONAI Label can read or change",
            )
        text = os.read(descriptor, 4096).decode("ascii", "replace")
    finally:
        os.close(descriptor)
    values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    if set(values) != set(CREDENTIALS) or not all(
        re.fullmatch(r"[A-Za-z0-9_-]{32,}", value) for value in values.values()
    ):
        # The values are never quoted in the refusal.
        raise _refused(path, "are incomplete")
    return values


@dataclass(frozen=True)
class HealthProblem:
    """One failing check of CVAT's health endpoint, in words safe to show an annotator."""

    reason: str
    advice: str
    # A resource limit, which waiting for a service to start does not clear.
    lasting: bool = False


RESTART = "Check that Docker is running and wait a minute"
# The place of the stack's volumes, as a refusal names it.
CVAT_DATA = "CVAT's data (Docker's data directory)"
FREE_DATA = f"Free space on the disk that holds {CVAT_DATA}"
SERVICES = {
    "DatabaseBackend": "its database is not answering",
    "Cache backend": "its cache is not answering",
    "OPAHealthCheck": "its permission service is not answering",
    "MigrationsHealthCheck": "its database is still being prepared",
}


def health_problems(payload: object) -> list[HealthProblem]:
    """Read the answer of CVAT's `/api/server/health/?format=json`.

    CVAT's own text names container hosts and internal addresses, so each known check is
    put in our words and an unknown one is named without its text.
    """
    if not isinstance(payload, dict):
        return []
    problems: list[HealthProblem] = []
    for name, status in payload.items():
        if not isinstance(name, str) or not isinstance(status, str) or status == "working":
            continue
        if name.startswith("DiskUsage"):
            full = re.search(r"(\d+(?:\.\d+)?)% disk usage exceeds (\d+(?:\.\d+)?)%", status)
            reason = (
                f"the disk holding its data is {full[1]}% full (CVAT's limit is {full[2]}%)"
                if full
                else "the disk holding its data is too full"
            )
            problem = HealthProblem(reason, FREE_DATA, True)
        elif name.startswith("MemoryUsage"):
            low = re.search(r"(\d[\d.,]*) MB available RAM below (\d[\d.,]*) MB", status)
            reason = (
                f"the server has only {low[1]} MB of memory available (CVAT needs {low[2]} MB)"
                if low
                else "the server is short of memory"
            )
            problem = HealthProblem(reason, "Close other programs on the server", True)
        else:
            known = next((text for key, text in SERVICES.items() if name.startswith(key)), None)
            check = re.sub(r"[^A-Za-z0-9 _.:\[\]-]", "", name)[:60]
            problem = HealthProblem(known or f"its {check} check reports a problem", RESTART)
        if problem not in problems:
            problems.append(problem)
    return problems


def unhealthy(problems: list[HealthProblem]) -> str:
    """The sentence shown in place of CVAT's own "services are not healthy" page."""
    first = next((p for p in problems if p.lasting), problems[0])
    reasons = " and ".join(p.reason for p in problems)
    return (
        f"CVAT stopped accepting work because {reasons}. "
        f"{first.advice}, then open the editor again."
    )


def require_space(
    places: Iterable[tuple[str, Path | None]],
    incoming: int = 0,
    retry: str = "open the editor again",
) -> None:
    """Refuse editor work that would leave under 1 GiB free where its data is written.

    The rule is absolute: a large disk that is mostly full still has room to work.
    """
    needed = incoming + RESERVE
    for holds, directory in places:
        if directory is None:
            continue
        try:
            free = disk_usage(directory).free
        except OSError:
            # A directory this account cannot read is one it cannot measure.
            continue
        if free < needed:
            # Written for a refusal only: this runs on every save.
            logger.warning(
                "The video editor needs %.1f GiB free and %s has %.1f GiB free.",
                needed / 1024**3,
                directory,
                free / 1024**3,
            )
            raise DomainError(
                f"The video editor needs {needed / 1024**3:.1f} GiB free on the disk that "
                f"holds {holds}, and that disk has {free / 1024**3:.1f} GiB free. "
                f"Free space there, then {retry}. Saved drafts are kept.",
                status=507,
            )


def image_environment() -> dict[str, str]:
    """Compose and UI extraction must select the same native images."""
    if platform.system() != "Linux" or platform.machine().lower() not in {"aarch64", "arm64"}:
        return {}
    signature = hashlib.sha256((RESOURCES / "Dockerfile.ui-arm64").read_bytes()).hexdigest()[:12]
    return {
        "MONAILABEL_CVAT_SERVER_IMAGE": (
            f"monailabel-cvat-server:{VERSION}-arm64-{SOURCE_REVISION[:8]}"
        ),
        "MONAILABEL_CVAT_UI_IMAGE": f"monailabel-cvat-ui:{VERSION}-arm64-{signature}",
    }


class CvatManager:
    def __init__(self, root: Path, namespace: str):
        self.root = root / "cvat" / namespace
        self.project = "monailabel-managed-cvat-" + namespace
        self.dist = self.root / f"ui-{VERSION}"
        # Known once the stack has been started by this process.
        self.url: str | None = None
        self.data_root: Path | None = None

    def health(self) -> list[HealthProblem]:
        """What the running stack's own health check reports; empty when it has no complaint."""
        if not self.url:
            return []
        try:
            response = httpx.get(
                self.url + "/api/server/health/", params={"format": "json"}, timeout=10
            )
            payload = response.json()
        except httpx.TransportError:
            return [HealthProblem("it is not answering", RESTART)]
        except ValueError:
            return []
        problems = health_problems(payload)
        if any(problem.advice == FREE_DATA for problem in problems):
            logger.warning(
                "CVAT reports a full disk. Docker keeps its data in %s.",
                self.data_root or "a directory that is not on this machine",
            )
        return problems

    @classmethod
    def _data_root(cls) -> Path | None:
        """The local directory in which Docker keeps the stack's volumes, if there is one.

        A remote daemon or one inside a virtual machine has no such directory here.
        """
        try:
            value = cls._run(["docker", "info", "--format", "{{.DockerRootDir}}"]).stdout.strip()
        except (DomainError, OSError, subprocess.SubprocessError):
            return None
        path = Path(value)
        return path if value and path.is_absolute() and path.is_dir() else None

    @staticmethod
    def _environment(environment: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD"))
            and k not in {"MONAILABEL_CVAT_API_PORT", "MONAILABEL_CVAT_UI_PORT"}
        }
        env.update(image_environment())
        env.update(environment or {})
        return env

    @classmethod
    def _run(
        cls, args: list[str], *, input: str | None = None, environment: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            args,
            input=input,
            capture_output=True,
            text=True,
            timeout=600,
            env=cls._environment(environment),
        )
        if result.returncode:
            # Neither provisioning stdin nor upstream logs belong in an API error.
            raise DomainError(
                "CVAT setup failed. Check that Docker is running and can pull images."
            )
        return result

    @classmethod
    def _stream(cls, args: list[str], line: Callable[[str], None], timeout: float = 1800) -> None:
        """Run a command that reports as it goes, handing over each line it prints.

        `line` may raise, as it does when the job that waits for the command is
        cancelled: the command is then stopped.
        """
        process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=cls._environment(),
        )
        timer = threading.Timer(timeout, process.kill)
        timer.start()
        try:
            for text in process.stdout or ():
                line(text)
            code = process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
            process.wait()
            if process.stdout:
                process.stdout.close()
        if code:
            raise DomainError(
                "CVAT setup failed. Check that Docker is running and can pull images."
            )

    @classmethod
    def _present(cls, image: str) -> bool:
        try:
            cls._run(["docker", "image", "inspect", image])
        except DomainError:
            return False
        return True

    @classmethod
    def _download(cls, images: dict[str, str], progress: Callable[[str], None]) -> None:
        """Fetch the images Docker does not have, saying which one and how far it is.

        `images` gives each image with the words for it. Compose would fetch them
        when it starts the stack, and would say nothing until the last one is here.
        """
        missing = [image for image in images if not cls._present(image)]
        for number, image in enumerate(missing, 1):
            step = f"Downloading {images[image]} (image {number} of {len(missing)})"
            progress(step + ".")
            lines: list[str] = []
            shown = (0, 0)

            def line(text: str, step: str = step, lines: list[str] = lines) -> None:
                nonlocal shown
                lines.append(text)
                downloaded, unpacked, total = layer_progress(lines)
                # Docker lists the layers first: their number is known once one arrives.
                if (downloaded, unpacked) != shown:
                    shown = (downloaded, unpacked)
                    # A large image is unpacked for a while after its last layer arrived.
                    rest = f", {unpacked} unpacked." if downloaded == total else "."
                    progress(f"{step}: {downloaded} of {total} layers downloaded{rest}")

            cls._stream(["docker", "pull", image], line)

    @classmethod
    def _require_compose(cls) -> None:
        version = re.search(
            r"(\d+)\.(\d+)\.(\d+)", cls._run(["docker", "compose", "version", "--short"]).stdout
        )
        if version and tuple(int(part) for part in version.groups()) < COMPOSE_MINIMUM:
            needed = ".".join(str(part) for part in COMPOSE_MINIMUM)
            raise DomainError(
                f"The CVAT viewer needs Docker Compose {needed} or newer, and this server "
                f"has {version[0]}. Update Docker Compose, then open the editor again.",
                status=503,
            )

    @classmethod
    def prepare_images(
        cls, download: bool = True, progress: Callable[[str], None] = print
    ) -> list[str]:
        if not shutil.which("docker"):
            raise DomainError("Install Docker with Compose to prepare CVAT.", status=503)
        cls._require_compose()
        command = [
            "docker",
            "compose",
            "-p",
            "monailabel-cvat-download",
            "-f",
            str(RESOURCES / "compose.yaml"),
        ]
        # Listing and pulling images starts nothing, so these values protect nothing. They
        # only satisfy the Compose file, which has no password of its own.
        unused = new_credentials()
        images = sorted(
            set(cls._run([*command, "config", "--images"], environment=unused).stdout.split())
        )
        if download:
            if native := image_environment():
                cls._build_native_images(native, progress)
                cls._run([*command, "pull", "--policy", "missing"], environment=unused)
            else:
                cls._run([*command, "pull"], environment=unused)
        else:
            cls._run(["docker", "image", "inspect", *images])
        return images

    @classmethod
    def _build_native_images(cls, images: dict[str, str], progress: Callable[[str], None]) -> None:
        cache = (
            Path(
                os.environ.get("MONAILABEL_TOOLS_DIR", str(user_cache_path("monailabel") / "tools"))
            )
            / "cvat-builds"
        )
        cache.mkdir(parents=True, exist_ok=True)
        with FileLock(str(cache / "build.lock"), timeout=1800):
            for variable, image in images.items():
                if cls._run(["docker", "image", "ls", "-q", image]).stdout.strip():
                    architecture = cls._run(
                        ["docker", "image", "inspect", "--format", "{{.Architecture}}", image]
                    ).stdout.strip()
                    if architecture != "arm64":
                        raise DomainError(
                            f"Cached CVAT image {image} is not ARM64. Remove or retag that "
                            "image before preparing the native viewer."
                        )
                    continue
                progress("Building native ARM64 CVAT; the first setup can take several minutes.")
                command = ["docker", "build", "--platform", "linux/arm64", "--tag", image]
                if variable == "MONAILABEL_CVAT_SERVER_IMAGE":
                    command += [f"https://github.com/cvat-ai/cvat.git#{SOURCE_REVISION}"]
                else:
                    command += ["-f", str(RESOURCES / "Dockerfile.ui-arm64"), str(RESOURCES)]
                log = cache / ("server.log" if variable.endswith("SERVER_IMAGE") else "ui.log")
                try:
                    with log.open("w") as output:
                        subprocess.run(
                            command,
                            stdout=output,
                            stderr=subprocess.STDOUT,
                            check=True,
                            timeout=1800,
                        )
                except (OSError, subprocess.SubprocessError) as error:
                    logger.warning("Native CVAT build failed. Its output is in %s.", log)
                    raise DomainError(
                        "Native CVAT build failed. The server log names the file with its output."
                    ) from error

    def ensure(self, username: str, password: str, progress: Callable[[str], None]) -> str:
        if not shutil.which("docker"):
            raise DomainError("Install Docker with Compose to prepare the CVAT viewer.", status=503)
        self._require_compose()
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.stat().st_uid == os.geteuid():
            # Nothing here is for another account: the passwords, the port, the interface.
            self.root.chmod(0o700)
        with FileLock(str(self.root / "setup.lock"), timeout=600):
            configuration = self.root / "runtime.json"
            if configuration.exists():
                port = int(json.loads(configuration.read_text())["port"])
            else:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                configuration.write_text(json.dumps({"port": port, "version": VERSION}))
            environment = self.root / "compose.env"
            environment.write_text(f"MONAILABEL_CVAT_API_PORT={port}\n")
            credentials = self.root / "credentials.env"
            stack_credentials(credentials)
            compose = [
                "docker",
                "compose",
                "--env-file",
                str(environment),
                "--env-file",
                str(credentials),
                "-p",
                self.project,
                "-f",
                str(RESOURCES / "compose.yaml"),
            ]
            progress("Checking which of CVAT's images Docker already has.")
            if image_environment():
                self.prepare_images(progress=progress)
            images = self._run([*compose, "config", "--images", *STARTED]).stdout.split()
            self._download({image: image_part(image) for image in images}, progress)
            progress("Starting CVAT's services.")
            self._run([*compose, "up", "-d", *STARTED])
            self.data_root = self._data_root()
            url = f"http://127.0.0.1:{port}"
            started = time.monotonic()
            deadline = started + 180
            with httpx.Client(base_url=url, timeout=5) as http:
                while time.monotonic() < deadline:
                    try:
                        response = http.get("/api/server/about")
                        if response.status_code == 200:
                            if response.json()["version"] != VERSION:
                                raise DomainError(
                                    "The managed CVAT version does not match its viewer."
                                )
                            break
                    except httpx.TransportError:
                        pass
                    progress(
                        "Waiting for CVAT to prepare its database and start "
                        f"({int(time.monotonic() - started)} s)."
                    )
                    time.sleep(1)
                else:
                    raise DomainError(
                        "CVAT did not become ready. Check Docker and retry opening it."
                    )
            progress("Checking MONAI Label's account in CVAT.")
            code = (
                "from django.contrib.auth import get_user_model\n"
                f"username, password = {username!r}, {password!r}\n"
                "if not get_user_model().objects.filter(username=username).exists():\n"
                "    get_user_model().objects.create_superuser(username, '', password)\n"
            )
            self._run(
                [*compose, "exec", "-T", "server", "python", "manage.py", "shell"], input=code
            )
            if not (self.dist / "index.html").is_file():
                ui_image = image_environment().get(
                    "MONAILABEL_CVAT_UI_IMAGE", f"cvat/ui:v{VERSION}"
                )
                self._download({ui_image: INTERFACE}, progress)
                progress(f"Unpacking {INTERFACE}.")
                container = "monailabel-cvat-ui-" + secrets.token_hex(8)
                temporary = self.root / ("ui-" + secrets.token_hex(8))
                self._run(["docker", "create", "--name", container, ui_image])
                try:
                    temporary.mkdir()
                    self._run(
                        ["docker", "cp", f"{container}:/usr/share/nginx/html/.", str(temporary)]
                    )
                    if not (temporary / "index.html").is_file():
                        raise DomainError("The CVAT image did not contain its browser interface.")
                    temporary.rename(self.dist)
                finally:
                    self._run(["docker", "rm", container])
                    shutil.rmtree(temporary, ignore_errors=True)
            self.url = url
            return url
