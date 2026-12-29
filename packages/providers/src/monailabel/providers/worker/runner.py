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

"""The worker loop: lease one run, train it with the recipe's own trainer, return the result.

A run's samples and parent files are kept in a private directory for the length of the
run and removed when it ends, however it ends.
"""

import hashlib
import math
import platform
import re
import shutil
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast, overload

from pydantic import JsonValue

from monailabel.core import __version__, gpu
from monailabel.core.errors import Cancelled, DomainError
from monailabel.core.ports import (
    Trainer,
    TrainingProgress,
    TrainingVolume,
    Volume,
    VolumeTrainer,
)
from monailabel.core.text import counted
from monailabel.providers import recipes
from monailabel.providers.worker.protocol import (
    PROTOCOL,
    Capabilities,
    Gpu,
    Hello,
    Offer,
    TaskSpec,
    Welcome,
    mismatch,
    read_array,
)
from monailabel.providers.worker.transport import (
    Connection,
    HelloRequired,
    LeaseEnded,
    Refused,
    WorkerError,
)

FILE = re.compile(r"[0-9a-f]{64}\.(json|bin)")


def gpus() -> list[Gpu]:
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    return [Gpu(name=d.name[:120], memory_mb=d.total_memory >> 20) for d in devices]


def capabilities(only: Sequence[str] | None = None) -> Capabilities:
    """What this machine can train, for the server to match runs against."""
    names, devices = recipes.available(), gpus()
    if not devices:
        # Only the NumPy baseline trains without an NVIDIA GPU.
        names = [name for name in names if name == recipes.GAUSSIAN]
    versions = {}
    for package in ("torch", "monai", "nnunetv2", "TotalSegmentator"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return Capabilities(
        recipes=[name for name in names if only is None or name in only],
        gpus=devices,
        platform=f"{platform.system()} {platform.machine()}"[:120],
        versions=versions,
    )


class Pulse(threading.Thread):
    """Reports progress while a run trains, and learns from the reply when to stop it."""

    def __init__(self, connection: Connection, task: str, interval: float):
        super().__init__(name="monailabel-worker-pulse", daemon=True)
        self.connection, self.task, self.interval = connection, task, interval
        self.progress = 0.0
        self.messages: deque[str] = deque(maxlen=500)
        self.ended = False
        self._finished = threading.Event()
        self._sending = threading.Lock()

    def check(self) -> None:
        if self.ended:
            raise Cancelled()

    def update(self, value: float) -> None:
        self.check()
        self.progress = min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0

    def say(self, message: str) -> None:
        self.check()
        self.messages.append(message[:1000])

    def beat(self) -> None:
        with self._sending:
            batch = [self.messages.popleft() for _ in range(min(50, len(self.messages)))]
            try:
                reply = self.connection.call(
                    "POST", f"{self.task}/progress", {"progress": self.progress, "messages": batch}
                )
            except (LeaseEnded, Refused):
                self.ended = True
            except WorkerError:
                # The server is unreachable for now; the lines go with the next report.
                self.messages.extendleft(reversed(batch))
            else:
                self.ended = self.ended or bool(reply["cancelled"])

    def run(self) -> None:
        while not self._finished.wait(self.interval):
            self.beat()

    def stop(self) -> None:
        self._finished.set()
        self.join(timeout=60)


class SpoolFiles:
    """The run's checkpoints on local disk: parents fetched on first use, results kept to send."""

    def __init__(self, connection: Connection, task: str, root: Path, readable: Sequence[str]):
        self.connection, self.task, self.root, self.readable = connection, task, root, readable
        root.mkdir(mode=0o700)

    def path(self, key: str) -> Path:
        if not FILE.fullmatch(key):
            raise DomainError("A checkpoint file has an invalid name.")
        return self.root / key

    def put(self, content: bytes, suffix: str = "bin") -> str:
        key = f"{hashlib.sha256(content).hexdigest()}.{suffix}"
        self.path(key).write_bytes(content)
        return key

    def read(self, key: str) -> bytes:
        path = self.path(key)
        if not path.is_file():
            if key not in self.readable:
                raise DomainError("The run asked for a file that is not part of it.")
            partial = path.with_suffix(".part")
            digest = self.connection.download(f"{self.task}/artifacts/{key}", partial)
            if digest != key.partition(".")[0]:
                partial.unlink()
                raise DomainError("A parent checkpoint arrived damaged.")
            partial.replace(path)
        return path.read_bytes()


class SpoolSamples(Sequence[Any]):
    """The run's samples as files in its private directory, mapped when a trainer reads one."""

    def __init__(self, root: Path, size: int, affines: list[list[list[float]]] | None):
        self.root, self.size, self.affines = root, size, affines

    def __len__(self) -> int:
        return self.size

    @overload
    def __getitem__(self, index: int) -> Any: ...

    @overload
    def __getitem__(self, index: slice) -> list[Any]: ...

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.size))]
        if index < 0:
            index += self.size
        if not 0 <= index < self.size:
            raise IndexError(index)
        image = read_array(self.root / f"image-{index}.npy")
        mask = read_array(self.root / f"mask-{index}.npy")
        if self.affines is None:
            return image, mask
        return TrainingVolume(Volume(image, self.affines[index]), mask)


class Worker:
    def __init__(
        self,
        connection: Connection,
        *,
        only: Sequence[str] | None = None,
        spool: Path | None = None,
        report: Callable[[str], None] = print,
    ):
        self.connection, self.only, self.spool, self.report = connection, only, spool, report
        self.poll_seconds, self.heartbeat_seconds = 2.0, 5.0

    def hello(self) -> Welcome:
        """Announce this worker. Either side refuses the other on a different version."""
        announced = Hello(
            protocol=PROTOCOL, version=__version__, capabilities=capabilities(self.only)
        )
        reply = self.connection.call("POST", "/hello", announced.model_dump(mode="json"))
        protocol, server = reply.get("protocol"), reply.get("version")
        if not isinstance(protocol, int) or not isinstance(server, str):
            raise Refused("The server did not answer as a MONAI Label server does.")
        if reason := mismatch("server", protocol, server):
            raise Refused(reason)
        welcome = Welcome.model_validate(reply)
        self.poll_seconds = min(60.0, max(0.05, welcome.poll_seconds))
        self.heartbeat_seconds = min(30.0, max(0.05, welcome.heartbeat_seconds))
        return welcome

    def serve(self, stop: threading.Event) -> None:
        welcome = self.hello()
        announced = capabilities(self.only)
        offered = ", ".join(announced.recipes) or "no recipes"
        self.report(f"Connected to {self.connection.origin} as '{welcome.name}'. Runs: {offered}.")
        if not announced.gpus:
            self.report(f"{gpu.NO_GPU} This worker trains only the intensity baseline.")
        while not stop.is_set():
            try:
                if self.once():
                    continue
            except HelloRequired:
                self.hello()
                continue
            except Refused:
                raise
            except WorkerError as error:
                self.report(f"{error} Trying again.")
                stop.wait(10)
                continue
            stop.wait(self.poll_seconds)

    def once(self) -> bool:
        """Ask for a run and carry it out. False when the server has none for this worker."""
        offer = self.connection.call("POST", "/lease")
        if offer is None:
            return False
        self.work(Offer.model_validate(offer))
        return True

    def work(self, offer: Offer) -> None:
        task, spec = f"/tasks/{offer.lease}", offer.task
        self.report(f"Training {spec.recipe} on {counted(spec.samples, 'sample')}.")
        # Private to this user, like the server's own artifact store.
        root = Path(tempfile.mkdtemp(prefix="monailabel-worker-", dir=self.spool))
        pulse = Pulse(self.connection, task, self.heartbeat_seconds)
        pulse.start()
        try:
            files = SpoolFiles(self.connection, task, root / "files", spec.artifacts)
            state = self.train(spec, task, root, files, pulse)
            for name in spec.results:
                key = state.get(name)
                if not isinstance(key, str) or not files.path(key).is_file():
                    raise DomainError(f"The trainer saved no file for '{name}'.")
                pulse.check()
                self.connection.upload(f"{task}/results/{name}", files.path(key))
            # Deliver the trainer's last lines before the run is closed.
            pulse.beat()
            pulse.check()
            self.connection.call("POST", f"{task}/complete", {"state": state})
            self.report("Run finished and returned.")
        except (Cancelled, LeaseEnded):
            self.report("Run stopped: the server cancelled it or took it back.")
        except Refused:
            raise
        except Exception as error:
            known = isinstance(error, DomainError | WorkerError)
            detail = str(error) if known else f"{type(error).__name__}: {error}"
            self.report(f"Run failed: {detail}")
            with suppress(WorkerError):
                self.connection.call("POST", f"{task}/fail", {"error": detail[:4000] or "Failed."})
        finally:
            pulse.stop()
            shutil.rmtree(root, ignore_errors=True)

    def train(
        self, spec: TaskSpec, task: str, root: Path, files: SpoolFiles, pulse: Pulse
    ) -> dict[str, JsonValue]:
        pulse.say(f"Receiving {counted(spec.samples, 'training sample')}.")
        samples = root / "samples"
        samples.mkdir(mode=0o700)
        affines: list[list[list[float]]] | None = [] if spec.volumes else None
        for index in range(spec.samples):
            pulse.check()
            for part in ("image", "mask"):
                self.connection.download(
                    f"{task}/samples/{index}/{part}", samples / f"{part}-{index}.npy"
                )
            if affines is not None:
                geometry = self.connection.call("GET", f"{task}/samples/{index}/affine")
                affines.append(geometry["affine"])
        progress = TrainingProgress(pulse.update, pulse.say)
        trainer = recipes.trainer(spec.recipe, spec.config, files)
        arguments: tuple[Any, ...] = (
            SpoolSamples(samples, spec.samples, affines),
            spec.label_ids,
            spec.mode,
            spec.parent_state,
            progress,
        )
        if spec.volumes:
            return cast(VolumeTrainer, trainer).train_volumes(*arguments)
        return cast(Trainer, trainer).train(*arguments)
