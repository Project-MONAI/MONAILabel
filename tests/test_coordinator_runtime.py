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

"""Managed serving budgets and cache safety without starting a GPU runtime."""

import argparse
import json
import runpy
import subprocess
import sys
import time
import types
from dataclasses import dataclass

import httpx
import pytest
from pydantic import ValidationError

from monailabel.core.chat import ChatMessage
from monailabel.core.errors import DomainError
from monailabel.providers.chat.config import CoordinatorConfig
from monailabel.server.coordinator_runtime import CoordinatorRuntime


@pytest.mark.parametrize("failure", [False, True])
def test_openai_readiness_requires_a_real_tool_call_without_local_services(
    tmp_path, monkeypatch, failure
):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path / "unused"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.delenv("NV_INFERENCE_API_KEY", raising=False)
    runtime = CoordinatorRuntime(CoordinatorConfig(provider="openai", model="gpt-6-astra"))

    def forbidden(*args, **kwargs):
        raise AssertionError("Hosted assistants must not provision or reuse local model services")

    monkeypatch.setattr(runtime, "_provision", forbidden)
    monkeypatch.setattr(runtime, "_reuse_lightning", forbidden)
    monkeypatch.setattr("shutil.which", forbidden)
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        assert runtime.state == "starting"
        if failure:
            return httpx.Response(429, json={"error": {"type": "insufficient_quota"}})
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "ready1",
                        "name": "readiness_probe",
                        "arguments": '{"status":"ready"}',
                    }
                ],
            },
        )

    runtime.http.transport = httpx.MockTransport(respond)
    with pytest.raises(DomainError):
        runtime.complete([ChatMessage(role="user", content="Create a project")], [])
    runtime.start()
    runtime.thread.join(timeout=5)
    assert runtime.state == ("error" if failure else "ready")
    assert len(calls) == 1
    assert calls[0]["tool_choice"] == "required"
    assert not runtime.cache.exists()
    if failure:
        assert "insufficient credit or quota" in runtime.detail
    runtime.close()


@pytest.mark.parametrize("architecture", ["aarch64", "arm64"])
@pytest.mark.parametrize("variant,fraction", [("lightning", 0.30), ("4b", 0.15), ("9b", 0.25)])
def test_shared_memory_budgets_and_bounded_concurrency(
    tmp_path, monkeypatch, architecture, variant, fraction
):
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: architecture)
    runtime = CoordinatorRuntime(CoordinatorConfig(variant=variant))
    executable, args = runtime._engine("/cache/snapshot", tmp_path)
    assert runtime.memory_fraction == fraction
    if variant == "lightning":
        assert executable == "python"
        assert args[args.index("--mem-fraction-static") + 1] == str(fraction)
        assert args[args.index("--max-running-requests") + 1] == "4"
        assert args[args.index("--cuda-graph-max-bs-decode") + 1] == "4"
        assert args[args.index("--context-length") + 1] == "32768"
    else:
        assert executable == "vllm"
        assert args[args.index("--gpu-memory-utilization") + 1] == str(fraction)
        assert args[args.index("--max-num-seqs") + 1] == "4"
        assert args[args.index("--kv-cache-memory-bytes") + 1] == "1073741824"
        assert "--enforce-eager" in args


def test_discrete_gpu_default_and_explicit_override(monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    assert CoordinatorRuntime(CoordinatorConfig()).memory_fraction == 0.8
    monkeypatch.setenv("MONAILABEL_ASSISTANT_GPU_MEMORY_UTILIZATION", "0.4")
    assert CoordinatorRuntime(CoordinatorConfig.from_env()).memory_fraction == 0.4
    for invalid in [0, 1, -0.1, float("nan")]:
        with pytest.raises(ValidationError):
            CoordinatorConfig(gpu_memory_utilization=invalid)


def test_arm_local_timeout_covers_reasoning_without_overriding_user_choice(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="4b"))
    assert runtime.config.timeout == runtime.http.config.timeout == 240
    assert CoordinatorRuntime(CoordinatorConfig(timeout=90)).config.timeout == 90
    hosted = CoordinatorConfig(provider="openai", model="test")
    assert CoordinatorRuntime(hosted).config.timeout == 180
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    assert CoordinatorRuntime(CoordinatorConfig()).config.timeout == 90


def test_read_only_shared_hub_does_not_receive_downloads(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    monkeypatch.setenv("HF_HOME", str(shared))
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path / "private"))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="4b"))
    snapshot = (
        shared
        / "hub"
        / ("models--" + runtime.profile.repository.replace("/", "--"))
        / "snapshots"
        / runtime.profile.revision
    )
    snapshot.mkdir(parents=True)
    assert runtime._hub() == shared
    monkeypatch.setattr("os.access", lambda path, mode: path != shared)
    assert runtime._hub() == runtime.cache / "huggingface"


def test_changed_budget_does_not_reuse_or_remove_cached_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="4b", gpu_memory_utilization=0.2))
    calls = []

    def inspect(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps(
                [
                    {
                        "Config": {"Labels": {"monailabel.coordinator": "old-recipe"}},
                        "State": {"Running": True},
                    }
                ]
            ),
        )

    monkeypatch.setattr(subprocess, "run", inspect)
    with pytest.raises(RuntimeError, match="configuration differs"):
        runtime._provision()
    assert calls == [["docker", "inspect", runtime.name]]


def test_managed_runtime_supports_host_uids_absent_from_container(tmp_path, monkeypatch):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("os.getuid", lambda: 2002)
    monkeypatch.setattr("os.getgid", lambda: 2002)
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="4b"))
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 1)
    )
    monkeypatch.setattr(runtime, "_hub", lambda: tmp_path)
    monkeypatch.setattr(runtime, "_download", lambda *args: None)
    monkeypatch.setattr(runtime, "local_key", lambda: "test-runtime-key")
    monkeypatch.setattr(runtime, "_ready", lambda: True)
    calls = []
    monkeypatch.setattr(runtime, "_run", lambda command, **kwargs: calls.append(command))
    runtime._provision()
    command = calls[0]
    assert command[command.index("--user") + 1] == "2002:2002"
    environment = dict(
        command[index + 1].split("=", 1)
        for index, value in enumerate(command)
        if value == "--env" and "=" in command[index + 1]
    )
    assert environment["USER"] == environment["LOGNAME"] == "monailabel"
    for key in ("HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT"):
        assert environment[key].startswith("/cache")
    assert f"{tmp_path}:/cache" in command


@pytest.mark.parametrize("settings", [{"gpu": "1"}, {"gpu_memory_utilization": 0.4}])
def test_explicit_serving_settings_do_not_silently_reuse_a_shared_service(settings):
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="lightning", **settings))
    assert not runtime._reuse_lightning()


def readiness_response(name="readiness_probe", arguments=None):
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [
                        {
                            "id": "probe",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(
                                    {"status": "ready"} if arguments is None else arguments
                                ),
                            },
                        }
                    ]
                },
            }
        ]
    }


@pytest.mark.parametrize("failure", [None, "crash", "wrong_tool", "wrong_arguments"])
def test_shared_model_metadata_does_not_mark_failed_generation_ready(monkeypatch, failure):
    runtime = CoordinatorRuntime(CoordinatorConfig())
    calls = []

    def respond(request):
        calls.append(request.url.path)
        assert runtime.state == "starting"
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": runtime.profile.repository})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "shared-lightning"}]})
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "shared-lightning"
        assert payload["tool_choice"] == "required"
        assert [tool["function"]["name"] for tool in payload["tools"]] == ["readiness_probe"]
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        if failure == "crash":
            return httpx.Response(500, text="private upstream details")
        return httpx.Response(
            200,
            json=readiness_response(
                name="create_project" if failure == "wrong_tool" else "readiness_probe",
                arguments={"status": "wrong"} if failure == "wrong_arguments" else None,
            ),
        )

    client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: client(
            *args, **{**kwargs, "transport": httpx.MockTransport(respond)}
        ),
    )
    monkeypatch.setattr(runtime.stopping, "wait", lambda _: True)
    runtime.prepare()
    assert calls == ["/get_model_info", "/v1/models", "/v1/chat/completions"]
    assert runtime.state == ("error" if failure else "ready")
    if failure:
        assert "tool-calling readiness check" in runtime.detail
        assert "private upstream details" not in runtime.detail


def test_managed_model_retries_generation_during_startup_without_executing_tools(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="4b"))
    monkeypatch.setattr(runtime, "_provision", lambda: None)
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/docker")
    waits = []
    monkeypatch.setattr(runtime.stopping, "wait", lambda seconds: waits.append(seconds))
    calls = []

    def respond(request):
        assert runtime.state == "starting"
        assert runtime.detail == "Checking coordinator tool calling."
        assert request.headers["authorization"].startswith("Bearer ")
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=readiness_response())

    runtime.http.transport = httpx.MockTransport(respond)
    runtime.prepare()
    assert runtime.state == "ready"
    assert len(calls) == 2
    assert waits == [2]
    assert runtime.http.config.max_tokens == 4096
    assert runtime.http.config.thinking is None


# A generated key can begin with a dash, which an argument parser reads as an option.
@pytest.mark.parametrize(
    "key", ["test-only-key-that-must-not-be-logged", "-test-only-key-with-a-leading-dash"]
)
def test_lightning_startup_repr_does_not_log_the_runtime_key(tmp_path, monkeypatch, key):
    monkeypatch.setenv("VLLM_API_KEY", key)

    @dataclass
    class ServerArgs:
        api_key: str

    module = types.ModuleType("sglang.srt.server_args")
    module.ServerArgs = ServerArgs
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", module)
    observed = []
    monkeypatch.setattr(
        runpy, "run_module", lambda *args, **kwargs: observed.append(repr(ServerArgs(key)))
    )
    monkeypatch.setattr(sys, "argv", ["launcher", "--port", "8000"])
    runtime = CoordinatorRuntime(CoordinatorConfig())
    _, args = runtime._engine("/cache/snapshot", tmp_path)
    exec(args[1], {})
    assert len(observed) == 1
    assert "api_key='<redacted>'" in observed[0]
    assert key not in observed[0]
    # The key is the value of its option in one argument, whatever its first character.
    parser = argparse.ArgumentParser()
    parser.add_argument("--port")
    parser.add_argument("--api-key")
    assert parser.parse_args(sys.argv[1:]).api_key == key


def stopped_runtime(runtime, monkeypatch, tmp_path, command):
    """A stopped container of this configuration, made with `command` after its image."""
    monkeypatch.setattr(runtime, "_hub", lambda: tmp_path)
    monkeypatch.setattr(runtime, "_download", lambda *args: None)
    monkeypatch.setattr(runtime, "local_key", lambda: "test-runtime-key")
    monkeypatch.setattr(runtime, "_ready", lambda: True)
    calls = []
    labels = {}

    def run(command_line, **kwargs):
        calls.append(command_line)
        if command_line[:2] == ["docker", "run"]:
            labels["made"] = command_line[command_line.index("--label") + 1].split("=", 1)[1]
        return ""

    monkeypatch.setattr(runtime, "_run", run)
    # The label of this configuration is the one a first start gives its container.
    monkeypatch.setattr(
        subprocess, "run", lambda line, **kwargs: subprocess.CompletedProcess(line, 1)
    )
    runtime._provision()
    calls.clear()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda line, **kwargs: subprocess.CompletedProcess(
            line,
            0,
            json.dumps(
                [
                    {
                        "Config": {
                            "Labels": {"monailabel.coordinator": labels["made"]},
                            "Entrypoint": command[:1],
                            "Cmd": command[1:],
                        },
                        "State": {"Running": False},
                    }
                ]
            ),
        ),
    )
    return calls


@pytest.mark.parametrize("variant", ["lightning", "4b"])
def test_a_stopped_runtime_with_this_builds_command_is_started_again(
    tmp_path, monkeypatch, variant
):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant=variant))
    snapshot = (
        "/cache/hub/models--"
        + runtime.profile.repository.replace("/", "--")
        + "/snapshots/"
        + runtime.profile.revision
    )
    executable, args = runtime._engine(snapshot, tmp_path)
    calls = stopped_runtime(runtime, monkeypatch, tmp_path, [executable, *args])
    runtime._provision()
    assert calls == [["docker", "start", runtime.name]]


@pytest.mark.parametrize("difference", ["arguments", "program"])
def test_a_stopped_runtime_made_with_another_start_command_is_replaced(
    tmp_path, monkeypatch, difference
):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="lightning"))
    snapshot = (
        "/cache/hub/models--"
        + runtime.profile.repository.replace("/", "--")
        + "/snapshots/"
        + runtime.profile.revision
    )
    executable, args = runtime._engine(snapshot, tmp_path)
    # As an earlier build made it: the key as an argument of its own, or another program.
    earlier = (
        [executable, "-c", "earlier launcher", "--port", "8000"]
        if difference == "arguments"
        else ["python3", *args]
    )
    calls = stopped_runtime(runtime, monkeypatch, tmp_path, earlier)
    runtime._provision()
    assert calls[0] == ["docker", "rm", runtime.name]
    assert calls[1][:3] == ["docker", "run", "--detach"]
    assert calls[1][calls[1].index("--name") + 1] == runtime.name
    assert "'--api-key='+os.environ['VLLM_API_KEY']" in calls[1][calls[1].index("-c") + 1]
    assert len(calls) == 2


# What the pinned engines print when a start has too little GPU memory: the wording is
# from the source in their images, the figures in it are examples.
NO_STATE_CACHE = (
    "RuntimeError: Not enough GPU memory for hybrid (mamba/linear-attention) state cache. "
    "Computed max_mamba_cache_size=0 (total_rest_memory=-1.37 GB, "
    "mamba_cache_per_req=257.81 MB). Try: (1) reduce --max-running-requests, "
    "(2) increase --mem-fraction-static, (3) reduce --speculative-num-draft-tokens, or "
    "(4) use GPUs with more memory."
)
STATE_CACHE_TOO_SMALL = (
    "RuntimeError: Hybrid (mamba/linear-attention) state cache is too small to serve "
    "any requests. max_mamba_cache_size=1, mamba_ratio=2, resulting max_num_reqs=0. "
    "Try: (1) reduce --max-running-requests, (2) increase --mem-fraction-static, or "
    "(3) use GPUs with more memory."
)
WEIGHTS_FILL_THE_SHARE = (
    "ValueError: Loaded weights leave no GPU memory for the KV cache under "
    "--mem-fraction-static=0.8. Raise --mem-fraction-static above 0.912 "
    "(minimum viable = 1 - available/pre = 0.9020). If using speculative "
    "decoding, draft weights are now counted."
)
SHARE_NOT_FREE = (
    "ValueError: Free memory on device cuda:0 (14.21/23.99 GiB) on startup is less than "
    "desired GPU memory utilization (0.8, 19.19 GiB). Decrease GPU memory utilization or "
    "reduce GPU memory used by other processes."
)
OUT_OF_MEMORY = (
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 226.00 MiB. GPU 0 has "
    "a total capacity of 23.99 GiB of which 87.50 MiB is free."
)
# The server gives vLLM a fixed cache size, so this one is about the context length.
CONTEXT_NEEDS_MORE_CACHE = (
    "ValueError: To serve at least one request with the models's max seq len (16384), "
    "(1.87 GiB KV cache is needed, which is larger than the available KV cache memory "
    "(1.0 GiB). Try increasing `gpu_memory_utilization` or decreasing `max_model_len`"
)
HOSTED = "a hosted assistant (--assistant openai, anthropic or gemini)"
SMALLER = "--assistant-variant 4b (about 11 GB)"
OTHER_GPU = "another GPU (--assistant-gpu)"


def failed_start(
    runtime, monkeypatch, tmp_path, engine_log, *, stream="stderr", running=False, machine="x86_64"
):
    """A first start whose engine writes `engine_log` and exits; returns the Docker calls."""
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: machine)
    monkeypatch.setattr(runtime, "_hub", lambda: tmp_path)
    monkeypatch.setattr(runtime, "_download", lambda *args: None)
    monkeypatch.setattr(runtime, "local_key", lambda: "test-runtime-key")
    monkeypatch.setattr(runtime, "_ready", lambda: False)
    monkeypatch.setattr(runtime.stopping, "wait", lambda _: False)
    monkeypatch.setattr(
        runtime,
        "_run",
        lambda line, **kwargs: (
            json.dumps([{"State": {"Running": running}}]) if line[1] == "inspect" else ""
        ),
    )
    calls = []

    def docker(line, **kwargs):
        calls.append(line)
        if line[1] != "logs":
            return subprocess.CompletedProcess(line, 1)
        if isinstance(engine_log, Exception):
            raise engine_log
        streams = {"stdout": "INFO: Loading the model.\n", "stderr": ""}
        streams[stream] += engine_log
        return subprocess.CompletedProcess(line, 0, **streams)

    monkeypatch.setattr(subprocess, "run", docker)
    return calls


@pytest.mark.parametrize(
    "variant,settings,machine,engine_log,needs_and_ways",
    [
        (
            "lightning",
            {},
            "x86_64",
            NO_STATE_CACHE,
            f"It needs about 27 GB free. Use {SMALLER}, {OTHER_GPU}",
        ),
        (
            "lightning",
            {},
            "x86_64",
            STATE_CACHE_TOO_SMALL,
            f"It needs about 27 GB free. Use {SMALLER}, {OTHER_GPU}",
        ),
        (
            "lightning",
            {"gpu": "1", "gpu_memory_utilization": 0.5},
            "x86_64",
            WEIGHTS_FILL_THE_SHARE,
            "It needs about 43 GB free at its 50% share. Use a larger share "
            f"(--assistant-gpu-memory-utilization), {SMALLER}",
        ),
        (
            "lightning",
            {"gpu_memory_utilization": 0.9},
            "x86_64",
            NO_STATE_CACHE,
            f"It needs about 24 GB free at its 90% share. Use {SMALLER}, {OTHER_GPU}",
        ),
        (
            "lightning",
            {},
            "aarch64",
            NO_STATE_CACHE,
            "It needs about 72 GB free at its 30% share. Use a larger share "
            f"(--assistant-gpu-memory-utilization), {SMALLER}",
        ),
        ("9b", {}, "x86_64", OUT_OF_MEMORY, f"It holds about 21 GB. Use {SMALLER}, {OTHER_GPU}"),
        (
            "4b",
            {},
            "x86_64",
            OUT_OF_MEMORY,
            f"It holds about 11 GB. Free memory on that GPU, or use {OTHER_GPU}",
        ),
    ],
)
def test_a_start_without_enough_gpu_memory_says_what_it_needs_and_the_ways_out(
    tmp_path, monkeypatch, variant, settings, machine, engine_log, needs_and_ways
):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant=variant, **settings))
    # Either stream of the engine may carry it.
    stream = "stdout" if variant == "4b" else "stderr"
    calls = failed_start(runtime, monkeypatch, tmp_path, engine_log, stream=stream, machine=machine)
    with pytest.raises(RuntimeError) as failure:
        runtime._provision()
    model = {
        "lightning": "Nemotron Lightning",
        "9b": "Nemotron Nano 9B",
        "4b": "Nemotron Nano 4B",
    }[variant]
    # The engine's own text is searched, never repeated.
    assert str(failure.value) == (
        f"{model} did not start: GPU {runtime.config.gpu} has too little free memory. "
        f"{needs_and_ways} or {HOSTED}. Engine log: docker logs {runtime.name}"
    )
    # Only what this start wrote is read.
    since = calls[-1][3]
    assert calls[-1] == ["docker", "logs", "--since", since, "--tail", "2000", runtime.name]
    assert 0 <= time.time() - int(since) < 60


@pytest.mark.parametrize("variant,holds", [("4b", 11), ("9b", 21)])
def test_a_share_larger_than_the_free_memory_is_told_apart(tmp_path, monkeypatch, variant, holds):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant=variant))
    failed_start(runtime, monkeypatch, tmp_path, SHARE_NOT_FREE)
    with pytest.raises(RuntimeError) as failure:
        runtime._provision()
    assert str(failure.value) == (
        f"Nemotron Nano {variant.upper()} did not start: GPU 0 has less free memory than its "
        f"80% share. It holds about {holds} GB at any share. Free memory on that GPU, or use "
        f"a smaller share (--assistant-gpu-memory-utilization) or {HOSTED}. "
        f"Engine log: docker logs {runtime.name}"
    )


@pytest.mark.parametrize(
    "variant,engine_log",
    [
        ("lightning", ""),
        ("lightning", "OSError: [Errno 98] address already in use"),
        ("4b", CONTEXT_NEEDS_MORE_CACHE),
        ("4b", subprocess.TimeoutExpired("docker logs", 30)),
        ("lightning", FileNotFoundError("docker")),
    ],
)
def test_a_start_that_failed_for_another_reason_keeps_its_message(
    tmp_path, monkeypatch, variant, engine_log
):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant=variant))
    failed_start(runtime, monkeypatch, tmp_path, engine_log)
    with pytest.raises(RuntimeError) as failure:
        runtime._provision()
    assert str(failure.value) == (
        f"Coordinator did not become ready. Inspect with: docker logs {runtime.name}"
    )


def test_an_engine_that_is_still_running_is_not_read_for_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="lightning"))
    calls = failed_start(runtime, monkeypatch, tmp_path, NO_STATE_CACHE, running=True)
    # The half hour a start is given has passed by the first look at the engine.
    clock = iter(range(0, 1_000_000, 2000))
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    with pytest.raises(RuntimeError, match="did not become ready"):
        runtime._provision()
    assert [line[1] for line in calls] == ["inspect"]


def test_the_workspace_footer_is_given_the_memory_advice(tmp_path, monkeypatch):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path))
    runtime = CoordinatorRuntime(CoordinatorConfig(variant="lightning"))
    failed_start(runtime, monkeypatch, tmp_path, NO_STATE_CACHE)
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/docker")
    # No shared Lightning service on this machine.
    monkeypatch.setattr(runtime, "_reuse_lightning", lambda: False)
    runtime.prepare()
    assert runtime.status()["state"] == "error"
    assert runtime.status()["message"] == (
        "Nemotron Lightning did not start: GPU 0 has too little free memory. It needs about "
        f"27 GB free. Use {SMALLER}, {OTHER_GPU} or {HOSTED}. "
        f"Engine log: docker logs {runtime.name}"
    )
