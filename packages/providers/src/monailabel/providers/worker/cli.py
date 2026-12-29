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

"""`monailabel worker`: train a server's runs on this machine."""

import argparse
import os
import signal
import sys
import threading
from pathlib import Path
from types import FrameType

from monailabel.core import __version__
from monailabel.providers import recipes
from monailabel.providers.worker.runner import Worker
from monailabel.providers.worker.transport import Connection, Refused, WorkerError

TOKEN_VARIABLE = "MONAILABEL_WORKER_TOKEN"
NOTES = f"""\
An administrator creates the worker's token in the server's workspace, under Team.
Pass it in {TOKEN_VARIABLE} or in a file named by --token-file, never on the
command line.

This machine needs MONAI Label at the server's version, for example a checkout of the
same commit set up with `uv sync`. The worker uses the core, providers, monai,
totalsegmentator, sam and sam-runtime packages and their dependencies (PyTorch, MONAI,
nnU-Net, TotalSegmentator). It does not start or import the server.

A run's images and annotations are copied to this machine for the length of the run and
removed afterwards. Training needs an NVIDIA GPU here; CUDA_VISIBLE_DEVICES chooses
among several. A recipe that fine-tunes a pretrained base downloads that base on first
use, into MONAILABEL_MODELS_DIR or the user's cache folder.

example (the first line waits for the pasted token and keeps it out of the shell history):
  read -rs {TOKEN_VARIABLE} && export {TOKEN_VARIABLE}
  monailabel worker --server https://label.example.org:8000
"""


def read_token(path: Path | None) -> str:
    if path is None:
        return os.environ.get(TOKEN_VARIABLE, "")
    lines = path.read_text().split()
    return lines[0] if lines else ""


def say(line: str) -> None:
    # Flushed, so a service log shows each line when it happens.
    print(line, flush=True)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="monailabel worker",
        description="Connect to a MONAI Label server and train the runs it hands out.",
        epilog=NOTES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"MONAI Label {__version__}")
    parser.add_argument(
        "--server",
        required=True,
        metavar="URL",
        help="Server address, https://host[:port]. Plain http:// is accepted for this machine.",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        metavar="PATH",
        help=f"File holding the worker token (default: the {TOKEN_VARIABLE} variable).",
    )
    parser.add_argument(
        "--ca-file",
        type=Path,
        metavar="PATH",
        help=(
            "Certificate authority that signed the server's certificate. For a server "
            "started with --https this is a copy of its workspace's .tls/ca.crt."
        ),
    )
    parser.add_argument(
        "--insecure-http",
        action="store_true",
        help="Allow plain HTTP to another machine. The token and the data travel unencrypted.",
    )
    parser.add_argument(
        "--recipe",
        action="append",
        metavar="ID",
        help=(
            "Offer only this recipe; repeat for more (default: every recipe installed "
            f"here: {', '.join(recipes.available())})."
        ),
    )
    parser.add_argument(
        "--spool-dir",
        type=Path,
        metavar="DIR",
        help="Where each run's data is kept while it trains (default: the system temp folder).",
    )
    args = parser.parse_args(arguments)
    if unknown := sorted(set(args.recipe or []) - set(recipes.available())):
        parser.error(f"Not installed here: {', '.join(unknown)}.")
    if args.ca_file and not args.ca_file.is_file():
        parser.error(f"--ca-file {args.ca_file} is not a file.")
    if args.spool_dir and not args.spool_dir.is_dir():
        parser.error(f"--spool-dir {args.spool_dir} is not a folder.")
    try:
        token = read_token(args.token_file)
    except OSError as error:
        parser.error(f"Cannot read --token-file: {error.strerror}.")
    if not token:
        parser.error(f"Set {TOKEN_VARIABLE} or pass --token-file.")
    try:
        connection = Connection(
            args.server, token, ca_file=args.ca_file, insecure=args.insecure_http
        )
    except WorkerError as error:
        parser.error(str(error))
    stop = threading.Event()

    def interrupt(number: int, frame: FrameType | None) -> None:
        # Raised in the main thread, so a run in progress removes its data before exit.
        stop.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        Worker(connection, only=args.recipe, spool=args.spool_dir, report=say).serve(stop)
    except Refused as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
    except WorkerError as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        say("Worker stopped.")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
