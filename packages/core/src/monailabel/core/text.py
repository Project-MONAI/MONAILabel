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

"""Wording shared by the messages of every package."""


def counted(count: int, noun: str, plural: str | None = None) -> str:
    """A count with its noun, so one of them never reads as "1 images".

    `plural` is for a noun whose plural is not the noun with an "s".
    """
    return f"{count} {noun if count == 1 else plural or noun + 's'}"
