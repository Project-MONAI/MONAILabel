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

"""Thin desktop adapter: request provisioning, then launch an authenticated viewer session."""

import json
import os
import subprocess
from collections.abc import Callable, Collection
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

from platformdirs import user_cache_path, user_data_path

from monailabel.core.errors import DomainError
from monailabel.viewers.provisioning.catalog import Installation, ToolSpec, release
from monailabel.viewers.provisioning.desktop import DesktopProvisioner

# Kept as convenient explicit profiles for callers/tests; release data lives in JSON.
SLICER_LINUX = release("slicer", "Linux", "x86_64")
QUPATH_LINUX = release("qupath", "Linux", "x86_64")


def _private_file(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


class ViewerManager:
    def __init__(self, root: Path | None = None, spec: ToolSpec | None = None):
        self.root = root or Path(
            os.environ.get("MONAILABEL_TOOLS_DIR", str(user_cache_path("monailabel") / "tools"))
        )
        self.spec = spec
        self.provisioner = DesktopProvisioner(self.root)

    def ensure(
        self,
        viewer: str = "slicer",
        *,
        download: bool = True,
        progress: Callable[[str], None] = print,
    ) -> Installation:
        selected = viewer.casefold().replace(" ", "")
        selected = {"3dslicer": "slicer", "3d-slicer": "slicer"}.get(selected, selected)
        if selected not in {"slicer", "qupath"}:
            raise DomainError("Choose 3D Slicer or QuPath for a desktop launch.")
        return self.provisioner.ensure(
            selected, spec=self.spec, download=download, progress=progress
        )

    def launch(
        self,
        installation: Installation,
        url: str,
        project_id: str,
        *,
        asset_id: str | None = None,
        mode: str = "annotation",
        shared_filesystem: bool = False,
        token: str | None = None,
        ca_certificate: str | None = None,
        secret_env: Collection[str] = (),
    ) -> dict[str, str | int]:
        if installation.viewer == "qupath":
            from monailabel.viewers.qupath import prepare_extension

            prepare_extension(installation, self.root)
        sessions = self.root / "sessions"
        sessions.mkdir(mode=0o700, parents=True, exist_ok=True)
        session_id = uuid4().hex
        config = sessions / f"{session_id}.json"
        with open(config, "x", opener=_private_file) as stream:
            json.dump(
                {
                    "url": url.rstrip("/"),
                    "project_id": project_id,
                    "asset_id": asset_id,
                    "mode": mode,
                    "shared_filesystem": shared_filesystem,
                    "token": token,
                    "ca_certificate": ca_certificate,
                },
                stream,
            )
        bridge = str(files("monailabel.viewers").joinpath("resources", "slicer_bridge.py"))
        log = sessions / f"{session_id}.log"
        # The viewer needs desktop settings and its own session, not provider credentials.
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in secret_env
            and not key.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD"))
        }
        env["MONAILABEL_VIEWER_SESSION"] = str(config)
        env["MONAILABEL_QUPATH_DATA"] = os.environ.get(
            "MONAILABEL_QUPATH_DATA", str(user_data_path("monailabel") / "qupath" / "projects")
        )
        command = (
            [installation.executable, "--quiet"]
            if installation.viewer == "qupath"
            else [installation.executable, "--no-splash", "--python-script", bridge]
        )
        try:
            with open(log, "xb", opener=_private_file) as output:
                process = subprocess.Popen(
                    command,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            # A successful spawn can still fail during Qt display initialization.
            try:
                status = process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                status = None
            if status:
                name = "3D Slicer" if installation.viewer == "slicer" else "QuPath"
                raise DomainError(
                    f"{name} exited during startup. Check the server's desktop display "
                    "or open Datasets with ?desktop=browser and retry.",
                    status=503,
                )
        except Exception:
            config.unlink(missing_ok=True)
            raise
        return {"pid": process.pid, "log": str(log), "executable": installation.executable}
