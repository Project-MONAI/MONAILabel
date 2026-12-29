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

"""The CVAT page is told which models cannot track a range, in the server's words."""

import test_video_tracking_loss as loss_tests

from monailabel.core.models import ModelRecord
from monailabel.providers.sam import propagation_refusal

isolated_cvat = loss_tests.isolated_cvat
clip = loss_tests.clip
video = loss_tests.video
editor = loss_tests.editor


def test_the_page_gets_the_sentence_a_range_request_is_answered_with(http, video, editor):
    service = http.app.state.services
    tuned = ModelRecord(
        project_id=video["project_id"],
        name="Tuned tools",
        provider="sam2",
        label_ids=[0, 1],
        state_key="k",
    )
    base = ModelRecord(
        project_id=video["project_id"], name="SAM 2.1", provider="sam2", label_ids=[0, 1]
    )
    with service.store.transaction() as session:
        session.insert(tuned)
        session.insert(base)
    info = http.get(f"/api/cvat/editors/{editor.id}").json()
    listed = {model["id"]: model for model in info["detection_models"]}
    # The version is offered for single frames, the base model for ranges too.
    assert listed[tuned.id]["interaction"]["video_scopes"] == ["frame"]
    assert listed[base.id]["interaction"]["video_scopes"] == ["frame", "range"]
    sentence = propagation_refusal("sam2", "Tuned tools")
    assert sentence == (
        "Tuned tools is a fine-tuned version and segments one image, region, frame or slice "
        "at a time. Use SAM 2.1 to propagate through a volume or video."
    )
    # Only the version has a refusal, and it is the answer the request itself gets.
    assert info["range_refusals"] == {tuned.id: sentence}
    request = {
        "editor_id": editor.id,
        "base_revision": 0,
        "model_id": tuned.id,
        "label_id": 1,
        "frame": 0,
        "frame_count": 12,
        "spatial_prompt": {"points": [], "box": [[2, 2], [20, 30]]},
        "draft_signature": "a" * 64,
    }
    refused = http.post(f"/api/videos/{video['id']}/interactive", json=request)
    assert refused.status_code == 422 and refused.json()["detail"] == sentence
    assert http.get(f"/api/projects/{video['project_id']}/jobs").json() == []
