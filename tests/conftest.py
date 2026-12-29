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

import json
import shutil
import subprocess

import httpx
import pytest
from chat_fixture import ScriptedChat
from fastapi.testclient import TestClient
from model_fixture import gaussian_checkpoint
from volume_fixture import small_project

from monailabel.client.client import Client
from monailabel.core import gpu
from monailabel.core.models import ModelRecord, Project
from monailabel.providers.catalog import discovery
from monailabel.providers.catalog.presets import HOSTED_PRESETS, resolve_presets
from monailabel.server.app import create_app


@pytest.fixture
def catalog_http(monkeypatch):
    """Exercise the real catalog adapter without contacting paid model services."""

    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            discovery, "Client", lambda **kwargs: httpx.Client(transport=transport, **kwargs)
        )

    return install


@pytest.fixture
def preset_ids():
    return {
        "nvidia-astra": "gpt-6-astra",
        "claude-fable": "claude-fable-5-2",
        "gemini-flash": "gemini-3.8-flash",
    }


@pytest.fixture
def hosted_presets(http, catalog_http, monkeypatch, preset_ids):
    monkeypatch.setenv("NV_INFERENCE_API_KEY", "test-key-never-sent")
    catalog_http(
        lambda request: httpx.Response(
            200,
            json={
                "data": [{"id": ("gateway/provider/" + preset_ids[s.key])} for s in HOSTED_PRESETS],
            },
        )
    )
    presets = http.app.state.services.presets
    presets.enabled = True
    presets.hosted = resolve_presets()
    return presets


def pytest_addoption(parser):
    parser.addoption(
        "--browser-e2e", action="store_true", help="Run disposable workspace browser tests."
    )
    parser.addoption(
        "--desktop-e2e", action="store_true", help="Run disposable browser desktop tests."
    )
    parser.addoption(
        "--video-e2e", action="store_true", help="Run disposable CVAT browser integration tests."
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--browser-e2e"):
        skip = pytest.mark.skip(reason="Use --browser-e2e with the e2e dependency group.")
        for item in items:
            if "browser_e2e" in item.keywords:
                item.add_marker(skip)
    if not config.getoption("--desktop-e2e"):
        skip = pytest.mark.skip(reason="Use --desktop-e2e with the e2e dependency group.")
        for item in items:
            if "desktop_e2e" in item.keywords:
                item.add_marker(skip)
    if not config.getoption("--video-e2e"):
        skip = pytest.mark.skip(reason="Use --video-e2e with the e2e dependency group.")
        for item in items:
            if "video_e2e" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def page_node(tmp_path_factory):
    """A Node.js that can run the page's own modules, or a skip that says why not.

    The page's modules are ES modules in `.js` files. Node reads such a file as an ES
    module by itself only from 20.19 and 22.7, so an older Node is asked and not assumed.
    """
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to run the page's own code.")
    probe = tmp_path_factory.mktemp("page-node") / "probe.js"
    probe.write_text("export const loaded = true;\n")
    asked = subprocess.run(
        [node, "--input-type=module", "-e", f"await import({json.dumps(probe.as_uri())});"],
        capture_output=True,
        text=True,
    )
    if asked.returncode:
        version = subprocess.run([node, "--version"], capture_output=True, text=True)
        pytest.skip(
            f"Node {version.stdout.strip() or 'here'} does not load the page's modules; "
            "use Node 22.7 or later."
        )
    return node


DEVICE_RULE = gpu.device


def cpu_device():
    import torch

    return torch.device("cpu")


@pytest.fixture(autouse=True)
def tiny_networks_on_the_cpu(monkeypatch):
    """Run the runtimes' logic on the CPU, here and where there is no GPU alike.

    The product has no such setting: this replaces its one device rule for the test.
    """
    monkeypatch.setattr(gpu, "device", cpu_device)


@pytest.fixture
def device_rule(monkeypatch):
    """The product's own rule, for its refusal and for the opt-in GPU tests."""
    monkeypatch.setattr(gpu, "device", DEVICE_RULE)


@pytest.fixture
def no_gpu(device_rule, monkeypatch):
    """The product's own rule on a machine where PyTorch cannot access a GPU."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(autouse=True)
def private_tools(request, monkeypatch, tmp_path):
    """Keep viewer provisioning out of the person's own tools folder.

    A test that follows a viewer launch to its result would otherwise build or download
    into the default cache. The viewer suites provision there on purpose.
    """
    if not {"browser_e2e", "desktop_e2e", "video_e2e"} & set(request.keywords):
        monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))


@pytest.fixture(autouse=True)
def isolated_presets(monkeypatch, tmp_path):
    monkeypatch.setenv("MONAILABEL_PRELOAD_MODELS", "0")
    monkeypatch.setenv("MONAILABEL_DATASETS_DIR", str(tmp_path / "download-cache"))


@pytest.fixture(autouse=True)
def testserver_host(monkeypatch):
    """Starlette's test client sends Host: testserver, which a real server refuses."""
    from monailabel.server import app, network

    monkeypatch.setattr(app, "allowed_hosts", lambda: [*network.allowed_hosts(), "testserver"])


@pytest.fixture
def http(tmp_path):
    with TestClient(
        create_app(tmp_path, chat_provider=ScriptedChat()), client=("127.0.0.1", 50000)
    ) as http:
        response = http.post(
            "/api/auth/setup", json={"username": "owner", "password": "test-password-1234"}
        )
        assert response.status_code == 201, response.text
        yield http


@pytest.fixture
def client(http):
    return Client(http=http)


@pytest.fixture
def install_test_model():
    """Supply a deterministic CPU checkpoint only in disposable test projects."""

    def install(service, project_id, *, channels=1):
        model = ModelRecord(
            project_id=project_id,
            name="Test segmenter",
            provider="pixel-gaussian",
            label_ids=[0, 1, 2],
            state_key=gaussian_checkpoint(service, (0.1, 0.5, 0.9), channels=channels),
        )
        with service.store.transaction() as session:
            session.insert(model)
            project = session.get(Project, project_id)
            session.update(project.model_copy(update={"defaults": {1: model.id, 2: model.id}}))
        return model.id

    return install


@pytest.fixture
def seeded(client, http, install_test_model):
    setup = small_project(client)
    setup["baseline_id"] = install_test_model(http.app.state.services, setup["project_id"])
    assets = client.get(f"/api/projects/{setup['project_id']}/assets")
    return setup, assets
