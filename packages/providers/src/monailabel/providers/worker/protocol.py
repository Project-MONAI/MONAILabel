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

"""What a training worker and its server say to each other.

The server parses everything a worker sends with these contracts, so each field is
bounded. Both sides refuse a peer on another version before any task is offered.
"""

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, JsonValue

from monailabel.core import __version__
from monailabel.core.errors import DomainError
from monailabel.core.models import Contract, TrainingMode

PROTOCOL = 1
API = "/api/workers"
# Request bodies a worker may send: its announcement and heartbeats, then a result state.
MESSAGE_BYTES = 64 * 1024
STATE_BYTES = 1024 * 1024

Recipe = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")]


class Gpu(Contract):
    name: str = Field(min_length=1, max_length=120)
    memory_mb: int = Field(ge=0, le=100_000_000)


class Capabilities(Contract):
    """What a worker can run, as it reports it. Shown to administrators, never trusted."""

    recipes: list[Recipe] = Field(max_length=64)
    gpus: list[Gpu] = Field(default_factory=list, max_length=16)
    platform: str = Field(default="", max_length=120)
    versions: dict[
        Annotated[str, Field(min_length=1, max_length=40)], Annotated[str, Field(max_length=80)]
    ] = Field(default_factory=dict, max_length=16)


class Hello(Contract):
    protocol: int
    version: str = Field(max_length=80)
    capabilities: Capabilities


class Welcome(Contract):
    protocol: int
    version: str
    name: str
    poll_seconds: float
    heartbeat_seconds: float


class TaskSpec(Contract):
    """One training run. Samples and parent files are fetched separately, under the lease."""

    recipe: str
    config: dict[str, JsonValue]
    label_ids: list[int]
    mode: TrainingMode
    parent_state: dict[str, JsonValue] | None
    # Volumes carry source geometry and go to `train_volumes`; other samples to `train`.
    volumes: bool
    samples: int
    # Parent files this lease may read, and the state fields whose files it may return.
    artifacts: list[str]
    results: list[str]


class Offer(Contract):
    lease: str
    task: TaskSpec


class Heartbeat(Contract):
    progress: float = Field(ge=0, le=1)
    messages: list[Annotated[str, Field(max_length=1000)]] = Field(
        default_factory=list, max_length=50
    )


class HeartbeatReply(Contract):
    cancelled: bool


class Completion(Contract):
    state: dict[str, JsonValue]


class Failure(Contract):
    error: str = Field(min_length=1, max_length=4000)


def mismatch(peer: str, protocol: int, version: str) -> str | None:
    """Why this installation cannot work with a peer that announces these, if it cannot."""
    if protocol == PROTOCOL and version == __version__:
        return None
    return (
        f"The {peer} runs MONAI Label {version} with worker protocol {protocol}; this "
        f"installation runs {__version__} with protocol {PROTOCOL}. Install the same "
        "MONAI Label version on the server and on every worker."
    )


def array_blocks(array: NDArray[Any], size: int = 4 * 1024 * 1024) -> Iterator[bytes]:
    """The array as an .npy file, in blocks, so a mapped volume is never copied whole."""
    if array.dtype.hasobject:
        raise DomainError("Only numeric arrays can be sent.")
    header = io.BytesIO()
    np.lib.format.write_array_header_2_0(
        header,
        {
            "descr": np.lib.format.dtype_to_descr(array.dtype),
            "fortran_order": False,
            "shape": array.shape,
        },
    )
    yield header.getvalue()
    flat = (array if array.flags.c_contiguous else np.ascontiguousarray(array)).reshape(-1)
    step = max(1, size // max(1, array.itemsize))
    for start in range(0, flat.size, step):
        yield flat[start : start + step].tobytes()


def read_array(path: Path) -> NDArray[Any]:
    """Map a received .npy file. Pickled content is refused, never loaded."""
    try:
        # Copy-on-write: a trainer may change its view without touching the file.
        return cast(NDArray[Any], np.load(path, mmap_mode="c", allow_pickle=False))
    except (ValueError, OSError, EOFError) as error:
        raise DomainError("A received array is not a plain numeric .npy file.") from error
