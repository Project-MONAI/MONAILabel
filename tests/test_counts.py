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

"""One of a thing is counted as one. Sentences with a test of their own are checked there."""

import numpy as np
import pytest
from chat_fixture import request_tool
from test_evaluation_sets import accept_all, project, upload

from monailabel.core.errors import DomainError
from monailabel.core.text import counted
from monailabel.monai.config import UNetConfig
from monailabel.monai.runtime import validate_image
from monailabel.server.dataset_release import Release, dataset_card


def test_one_of_a_thing_is_counted_as_one():
    assert counted(1, "image") == "1 image"
    assert counted(0, "image") == "0 images"
    assert counted(2, "image") == "2 images"
    # A noun whose plural is not the noun with an "s" brings its own.
    assert counted(1, "image or slice", "images or slices") == "1 image or slice"
    assert counted(3, "image or slice", "images or slices") == "3 images or slices"
    assert counted(0, "review queue", "review queue") == "0 review queue"


def test_a_dataset_card_for_one_sample_counts_one_of_each():
    def card(samples):
        return dataset_card(
            Release(
                fingerprint="f" * 64,
                asset_ids=[str(number) for number in range(samples)],
                groups=samples,
                references=samples,
                scoped_samples=samples,
                structures={},
                excluded={},
                provenance={},
                protocol_version=1,
            )
        )

    one = card(1)
    assert "Includes 1 sample in 1 source group and 1 accepted reference." in one
    assert "reviewed regions or frame ranges for 1 sample. See `manifest.json`" in one
    assert "Includes 2 samples in 2 source groups and 2 accepted references." in card(2)
    assert "reviewed regions or frame ranges for 2 samples. See `manifest.json`" in card(2)


def test_a_unet_for_one_channel_asks_for_one_channel():
    image = np.zeros((4, 4, 4), np.float32)
    with pytest.raises(DomainError, match=r"^This U-Net requires 3D images with 1 channel\.$"):
        validate_image(image, UNetConfig())
    with pytest.raises(DomainError, match=r"^This U-Net requires 2D images with 3 channels\.$"):
        validate_image(image, UNetConfig(spatial_dims=2, in_channels=3))


def test_the_assistant_counts_one_sample_and_one_reviewed_case(http, client):
    pid = project(client)
    asset = upload(http, pid, 0).json()
    progress = request_tool(
        http, pid, "Show annotation progress", "inspect_workspace", collection="progress"
    )
    assert progress.json()["message"].splitlines()[0] == (
        "Annotation progress for Evaluation experiment: 0 of 1 sample accepted."
    )
    accept_all(client, pid)
    created = request_tool(
        http,
        pid,
        "Create an evaluation set named Fixed",
        "create_evaluation_set",
        name="Fixed",
        percentage=100,
        auto_update=False,
        asset_ids=[asset["id"]],
    )
    assert created.status_code == 200, created.text
    (record,) = client.get(f"/api/projects/{pid}/evaluation-sets")
    saved = request_tool(
        http,
        pid,
        "Publish Fixed",
        "publish_evaluation_set",
        set_id=record["id"],
        base_version=record["version"],
        label_ids=[0, 1],
    )
    assert saved.json()["message"] == "Evaluation version 1 is ready with 1 reviewed case."
