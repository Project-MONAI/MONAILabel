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

"""OHIF runtime adapter: reuse a prepared distribution or invoke the separate Node builder."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path

import httpx
from filelock import FileLock
from platformdirs import user_cache_path

from monailabel.core.errors import DomainError
from monailabel.viewers.provisioning.catalog import release
from monailabel.viewers.provisioning.desktop import DesktopProvisioner

_RESOURCES = Path(str(files("monailabel.viewers").joinpath("resources")))
_RECIPE = json.loads((_RESOURCES / "installers/ohif.json").read_text())
VERSION: str = _RECIPE["version"]
COMMIT: str = _RECIPE["commit"]
NODE_MAJOR: int = _RECIPE["node_major"]
_REMEDY = (
    f"Install Node {NODE_MAJOR}+ with Corepack, or set MONAILABEL_OHIF_DIST to a prepared build."
)


def _environment() -> dict[str, str]:
    # Node and the package scripts it starts never need provider or repository credentials.
    return {
        k: v
        for k, v in os.environ.items()
        if k not in {"GITHUB_TOKEN", "GH_TOKEN"}
        and not k.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD"))
    }


def _answer(node: str, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            [node, *arguments], env=_environment(), capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return None if result.returncode else result.stdout.strip()


def node_version(node: str) -> tuple[int, int, int] | None:
    """The release this executable reports when run; None when it is not a working Node."""
    match = re.match(r"v(\d+)\.(\d+)\.(\d+)", _answer(node, "--version") or "")
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def bundled_corepack(node: str) -> bool:
    """Whether Corepack ships beside this Node, where the build recipe looks first."""
    executable = _answer(node, "-p", "process.execPath")
    if not executable:
        return False
    directory = Path(executable).parent
    candidates = (
        directory / "corepack",
        directory / "node_modules/corepack/dist/corepack.js",
        directory.parent / "lib/node_modules/corepack/dist/corepack.js",
    )
    return any(path.exists() and path.resolve().suffix == ".js" for path in candidates)


def _recent(node: str) -> bool:
    version = node_version(node)
    return version is not None and version[0] >= NODE_MAJOR


class OhifManager:
    def __init__(self, root: Path | None = None):
        self.root = root or Path(
            os.environ.get("MONAILABEL_TOOLS_DIR", str(user_cache_path("monailabel") / "tools"))
        )
        self.source = self.root / "ohif" / f"source-v{VERSION}"
        self.prepared = os.environ.get("MONAILABEL_OHIF_DIST")
        self.dist = Path(self.prepared) if self.prepared else self.source / "platform/app/dist"

    def node(self, progress: Callable[[str], None] = print) -> tuple[str, bool]:
        """The Node for the build, and whether its directory must lead the build's PATH."""
        found = shutil.which("node")
        recent = found is not None and _recent(found)
        if found and recent and bundled_corepack(found):
            return found, False
        # setup.sh links its pinned Node beside the interpreter; a server started by that
        # interpreter's path does not have it on PATH.
        beside = str(Path(sys.executable).parent / "node") if sys.executable else None
        if beside and beside != found and _recent(beside) and bundled_corepack(beside):
            return beside, True
        spec = release("node")
        if spec is None:
            if found and recent:
                # No pinned release for this platform; the recipe then finds Corepack on PATH.
                return found, False
            raise DomainError(
                f"OHIF setup needs Node {NODE_MAJOR}+, Git and Corepack, or MONAILABEL_OHIF_DIST."
            )
        progress(
            f"Found no Node {NODE_MAJOR}+ with Corepack; using the pinned Node.js {spec.version}"
        )
        try:
            installed = DesktopProvisioner(self.root).install("Node.js", spec, progress=progress)
        except httpx.HTTPError as error:
            raise DomainError(
                f"Could not download Node.js {spec.version} to build OHIF. "
                f"Check the network connection and retry. {_REMEDY}",
                status=503,
            ) from error
        except tarfile.TarError as error:
            raise DomainError(
                f"The Node.js {spec.version} archive could not be unpacked safely. {_REMEDY}"
            ) from error
        except DomainError as error:
            raise DomainError(f"Node.js setup for OHIF failed: {error} {_REMEDY}") from error
        node = installed.executable
        if not _recent(node) or not bundled_corepack(node):
            raise DomainError(
                f"The managed Node.js {spec.version} does not run on this system. {_REMEDY}"
            )
        return node, True

    def ensure(self, progress: Callable[[str], None] = print) -> Path:
        if self.prepared:
            if not (self.dist / "index.html").is_file():
                raise DomainError(
                    "MONAILABEL_OHIF_DIST must contain a prepared MONAI Label OHIF build."
                )
            # Setup progress is shown to project members: it names no server path.
            progress("Reusing the configured OHIF distribution")
            return self.dist
        resources = _RESOURCES / "ohif"
        build = _RESOURCES / "installers/ohif-build.mjs"
        digest = hashlib.sha256()
        for path in sorted(resources.rglob("*")):
            if path.is_file():
                digest.update(str(path.relative_to(resources)).encode())
                digest.update(path.read_bytes())
        digest.update((_RESOURCES / "interaction-icons.json").read_bytes())
        digest.update(build.read_bytes())
        digest.update((_RESOURCES / "installers/ohif.json").read_bytes())
        signature = digest.hexdigest()
        self.source.parent.mkdir(parents=True, exist_ok=True)
        manifest = self.source.parent / "build.json"
        with FileLock(str(self.source.parent / "build.lock"), timeout=1800):
            if (
                manifest.exists()
                and (self.dist / "index.html").exists()
                and json.loads(manifest.read_text()).get("extension_hash") == signature
            ):
                progress(f"Reusing OHIF {VERSION}")
                return self.dist
            if not shutil.which("git"):
                raise DomainError(
                    "OHIF setup needs Git to fetch the pinned OHIF sources. "
                    "Install Git, or set MONAILABEL_OHIF_DIST to a prepared build."
                )
            node, leads = self.node(progress)
            log = self.source.parent / "build.log"
            env = _environment()
            if leads:
                # Package scripts start `node` by name; keep them off an older one on PATH.
                paths = [str(Path(node).parent), env.get("PATH")]
                env["PATH"] = os.pathsep.join(path for path in paths if path)
            progress("Preparing OHIF using its pinned Node build recipe")
            with log.open("ab") as output:
                # A failed build is diagnosed from this log; record which Node ran it.
                output.write(f"Building OHIF {VERSION} with {node}\n".encode())
                output.flush()
                result = subprocess.run(
                    [node, str(build), str(self.source), str(resources)],
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                )
            if result.returncode or not (self.dist / "index.html").exists():
                raise DomainError(f"OHIF setup failed. See {log}.")
            manifest.write_text(
                json.dumps(
                    {"version": VERSION, "commit": COMMIT, "extension_hash": signature}, indent=2
                )
                + "\n"
            )
            return self.dist
