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

"""Supporting services and decoders accept only what the workspace itself needs."""

import base64
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from monailabel.core.errors import DomainError
from monailabel.server.dicom.api import endpoint
from monailabel.server.dicom.service import Dicom
from monailabel.server.video import assets, tracking

ROOT = Path(__file__).resolve().parents[1]


def test_tracking_decodes_frames_with_the_import_whitelist(tmp_path, monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=bytes(2 * 2 * 3))

    monkeypatch.setattr(subprocess, "run", run)
    service = SimpleNamespace(artifacts=SimpleNamespace(path=lambda key: tmp_path / key))
    asset = SimpleNamespace(source_key="clip.mp4", width=2, height=2)
    assert tracking.VideoTracking.frame(service, asset, 0).shape == (2, 2, 3)
    # Only the probe's command line is compared.
    with pytest.raises(DomainError):
        assets.probe_video(tmp_path / "clip.mp4")
    decode, probe = commands

    def limits(command):
        source = command.index("-i") if "-i" in command else len(command)
        return {
            option: command[command.index(option) + 1]
            for option in ("-protocol_whitelist", "-format_whitelist")
            if option in command[:source]
        }

    assert limits(decode) == limits(probe)
    assert limits(decode) == {
        "-protocol_whitelist": "file,pipe",
        "-format_whitelist": "mov,matroska,webm,avi",
    }


def test_orthanc_example_requires_credentials_from_the_environment():
    service = yaml.safe_load((ROOT / "deploy/dicom/compose.yaml").read_text())["services"]
    environment = service["orthanc"]["environment"]
    assert environment["ORTHANC__AUTHENTICATION_ENABLED"] == "true"
    users = environment["ORTHANC__REGISTERED_USERS"]
    # Compose refuses to start without both values; none is stored in the example.
    assert "${MONAILABEL_ORTHANC_USER:?" in users
    assert "${MONAILABEL_ORTHANC_PASSWORD:?" in users
    assert all(port.startswith("127.0.0.1:") for port in service["orthanc"]["ports"])


def test_orthanc_credentials_come_from_the_configured_url(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        url = f"http://importer:fixture-value@127.0.0.1:{server.server_port}"
        monkeypatch.setenv("MONAILABEL_ORTHANC_URL", url)
        dicom = Dicom(SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
        dicom.request("GET", "/system")
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert seen == ["Basic " + base64.b64encode(b"importer:fixture-value").decode()]
    # The workspace then suggests no DICOMweb address instead of exposing them.
    with pytest.raises(DomainError):
        endpoint(dicom.url)
