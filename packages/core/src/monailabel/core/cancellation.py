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

"""Lets a job runner cancel work that is waiting for a shared local runtime.

Inference ports carry no progress callback, so the runner publishes its
cancellation check for the current thread instead, and may ask to be told what the
work is waiting for. Model packages call `poll()` and `waiting()` while they wait.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

_CHECK: ContextVar[Callable[[], None] | None] = ContextVar("monailabel_cancel_check", default=None)
_NOTICE: ContextVar[Callable[[str], None] | None] = ContextVar(
    "monailabel_wait_notice", default=None
)


@contextmanager
def cancellable(
    check: Callable[[], None], notice: Callable[[str], None] | None = None
) -> Iterator[None]:
    """Within this block, `poll()` calls `check`, which raises to abandon the wait.

    `waiting()` passes its reason to `notice`.
    """
    checking, noticing = _CHECK.set(check), _NOTICE.set(notice)
    try:
        yield
    finally:
        _NOTICE.reset(noticing)
        _CHECK.reset(checking)


def poll() -> None:
    if check := _CHECK.get():
        check()


def waiting(reason: str) -> None:
    """Say what this thread's work is queued behind; an empty reason says it now proceeds."""
    if notice := _NOTICE.get():
        notice(reason)


@contextmanager
def turn(lock: Lock, reason: str) -> Iterator[None]:
    """Hold `lock` for one piece of work; while another holds it, say why and stay cancellable."""
    told = False
    while not lock.acquire(timeout=0.25):
        if not told:
            waiting(reason)
            told = True
        poll()
    try:
        if told:
            # Inside the try: a job that ended while it waited must release the lock.
            waiting("")
        yield
    finally:
        lock.release()
