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

"""Checks on what a worker returns, before any of it is stored.

A worker is less trusted than the server. Each returned file is checked for its kind
while it is still outside the artifact store, and the result state may refer only to
the files that passed.
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import JsonValue, ValidationError

from monailabel.core.errors import DomainError
from monailabel.providers.recipes import (
    JSON_KINDS,
    NNUNET,
    NNUNET_DATASET,
    NNUNET_FINGERPRINT,
    NNUNET_PLANS,
    result,
)
from monailabel.providers.worker.protocol import TaskSpec
from monailabel.server.workers.checkpoint_probe import REFUSED
from monailabel.server.workers.nnunet_files import Fingerprint, Plans, dataset

ARTIFACT_KEY = re.compile(r"[0-9a-f]{64}\.(npy|json|bin)")
CHECKPOINT_BYTES = 8 * 1024**3
JSON_BYTES = 16 * 1024**2
# A multi-gigabyte checkpoint is read once, on one thread.
PROBE_SECONDS = 1800.0
# What the checking process needs to start; nothing it could give away.
ENVIRONMENT = ("PATH", "HOME", "LANG", "LC_ALL", "PYTHONPATH", "VIRTUAL_ENV", "TMPDIR")


def refuse(reason: str) -> DomainError:
    return DomainError(reason, code="worker_result_refused")


def limit(kind: str) -> int:
    return JSON_BYTES if kind in JSON_KINDS else CHECKPOINT_BYTES


def suffix(kind: str) -> str:
    return "json" if kind in JSON_KINDS else "bin"


@lru_cache(maxsize=1)
def nnunet_version() -> str | None:
    try:
        return version("nnunetv2")
    except PackageNotFoundError:
        return None


def check_checkpoint(kind: str, path: Path) -> None:
    """Load the file where nothing but tensors and plain values can be built."""
    environment = {name: os.environ[name] for name in ENVIRONMENT if name in os.environ}
    with tempfile.TemporaryFile("w+") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "monailabel.server.workers.checkpoint_probe", kind, str(path)],
            env=environment | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
            stdout=output,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            code: int | None = process.wait(timeout=PROBE_SECONDS)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if code == 0:
            return
        output.seek(0)
        # Only the checker's own sentence is repeated; other output can quote the file.
        reasons = [line for line in output.read()[-4000:].splitlines() if line.startswith(REFUSED)]
    detail = reasons[-1].removeprefix(REFUSED) if reasons else "it could not be read safely."
    raise refuse(f"The checkpoint was refused: {detail}")


def parse(path: Path) -> Any:
    def constant(name: str) -> None:
        raise ValueError(name)

    try:
        return json.loads(path.read_bytes(), parse_constant=constant)
    except (ValueError, RecursionError) as error:
        raise refuse("A returned file is not valid JSON.") from error


def check_file(kind: str, path: Path, task: TaskSpec) -> None:
    """Raise unless this file is what a run of the task can return for this kind."""
    if kind not in JSON_KINDS:
        check_checkpoint(kind, path)
        return
    if kind == NNUNET_DATASET:
        expected = dataset(task.label_ids, task.config.get("modality"), task.samples)
        if parse(path) != expected:
            raise refuse("The nnU-Net dataset description does not match this run.")
        return
    model = Plans if kind == NNUNET_PLANS else Fingerprint
    assert kind in {NNUNET_PLANS, NNUNET_FINGERPRINT}
    parse(path)
    try:
        model.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise refuse(
            "The nnU-Net plan or fingerprint has fields or values this server does not accept."
        ) from error


def plain(value: object, depth: int = 0) -> None:
    """Bounded JSON without a reference to any stored file."""
    if depth > 12:
        raise refuse("The result is nested too deeply.")
    if isinstance(value, dict):
        for key, item in value.items():
            if len(key) > 200:
                raise refuse("The result has an oversized field name.")
            plain(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            plain(item, depth + 1)
    elif isinstance(value, str) and (len(value) > 4000 or ARTIFACT_KEY.fullmatch(value)):
        raise refuse("The result refers to a file that this run did not return.")


def check_state(
    task: TaskSpec, state: dict[str, JsonValue], files: dict[str, str]
) -> dict[str, JsonValue]:
    """The result state, if it describes this run and only the files admitted for it."""
    expected = result(task.recipe)
    if set(files) != set(expected.files):
        missing = ", ".join(sorted(set(expected.files) - set(files)))
        raise refuse(f"The run did not return every result file: {missing}.")
    for field, key in files.items():
        if state.get(field) != key:
            raise refuse(f"The result names another file for '{field}' than the one returned.")
    plain({name: value for name, value in state.items() if name not in files})
    if state.get("format") != expected.format:
        raise refuse("The result is not in this recipe's format.")
    # What the server asked for is what the saved model must record.
    if expected.format and state.get("config") != task.config:
        raise refuse("The result records other settings than this run was given.")
    if "label_ids" in state and state["label_ids"] != task.label_ids:
        raise refuse("The result records other targets than this run was given.")
    if "provider" in state and state["provider"] != task.recipe:
        raise refuse("The result belongs to another recipe.")
    if task.recipe == NNUNET and state.get("nnunet_version") != nnunet_version():
        raise refuse("The worker trained with another nnU-Net version than this server runs.")
    return state
