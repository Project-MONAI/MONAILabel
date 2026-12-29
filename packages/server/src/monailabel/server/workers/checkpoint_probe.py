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

"""Private process that decides whether a checkpoint from a worker may be stored.

nnU-Net later reads its checkpoint with full unpickling, which runs whatever a file
asks for. This load admits tensors and plain containers only, so a file that passes
contains nothing else to run. It is read here in full, as later loads read it.
"""

import sys
from typing import Any

REFUSED = "refused: "


def tensors(value: Any) -> bool:
    import torch

    return (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in value.items())
    )


def problem(kind: str, loaded: Any) -> str | None:
    if not isinstance(loaded, dict):
        return "the file is not a saved checkpoint."
    if kind == "nnunet-checkpoint":
        arguments = loaded.get("init_args")
        if not tensors(loaded.get("network_weights")) or not isinstance(
            loaded.get("optimizer_state"), dict
        ):
            return "the file has no nnU-Net network weights and optimizer state."
        # Upstream looks up a trainer class and a plan configuration by these names.
        if (
            loaded.get("trainer_name") != "nnUNetTrainer"
            or not isinstance(arguments, dict)
            or arguments.get("configuration") != "3d_fullres"
        ):
            return "the checkpoint names a trainer or configuration this server does not run."
        return None
    steps = loaded.get("steps")
    if (
        not tensors(loaded.get("weights"))
        or not isinstance(loaded.get("optimizer"), dict)
        or isinstance(steps, bool)
        or not isinstance(steps, int)
    ):
        return "the file has no weights, optimizer state and step count."
    return None


def main() -> None:
    kind, path = sys.argv[1], sys.argv[2]
    import torch

    torch.set_num_threads(1)
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # The reason can quote the file; the caller only needs to know it was refused.
        print(REFUSED + "the file holds more than tensors and plain values.")
        raise SystemExit(1) from None
    reason = problem(kind, loaded)
    if reason:
        print(REFUSED + reason)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
