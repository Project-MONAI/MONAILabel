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

"""CVAT chat edits are authorized plans, never silent changes to saved tracks."""

import pytest
import test_videos
from chat_fixture import request_tool

from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.server.video.models import VideoEditor

clip = test_videos.clip
cvat = test_videos.cvat
isolated_cvat = test_videos.isolated_cvat
managed_editor = test_videos.managed_editor
video = test_videos.video


def test_workspace_submits_saved_cvat_tracks_and_reviews_only_the_current_revision(
    http, client, video, cvat
):
    path = f"/api/videos/{video['id']}"
    pid = video["project_id"]
    opened = client.wait(client.post(path + "/editor", {"base_revision": 0})["id"])
    args = {"video_id": video["id"], "editor_id": opened["editor_id"]}
    skipped = request_tool(http, pid, "Leave this pending", "submit_video_tracks", **args)
    assert skipped.status_code == 422
    assert client.get(path + "/tracks")["base_revision"] == 0
    submitted = request_tool(http, pid, "Submit saved CVAT tracks", "submit_video_tracks", **args)
    assert submitted.json()["data"]["revision"] == 1, submitted.text
    decision = {"video_id": video["id"], "base_revision": 1, "verdict": "accepted"}
    reject = request_tool(http, pid, "Request changes", "review_video_tracks", **decision)
    assert reject.status_code == 422
    stale = request_tool(
        http, pid, "Accept", "review_video_tracks", **(decision | {"base_revision": 0})
    )
    assert stale.status_code == 409
    approved = request_tool(http, pid, "Accept", "review_video_tracks", **decision)
    assert approved.json()["data"]["revision"] == 1, approved.text
    assert client.get(f"/api/projects/{pid}/decisions")[-1]["verdict"] == "accepted"


def edit(
    http, video, editor, arguments, *, context=None, tool="clear_video_annotations", message=None
):
    http.app.state.services.assistants.provider.queue.append(
        ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="edit", name=tool, arguments=arguments)],
        )
    )
    return http.post(
        f"/api/projects/{video['project_id']}/assistant",
        json={
            "message": message
            or (
                "Clear all annotations on this frame"
                if tool == "clear_video_annotations"
                else "Undo"
            ),
            "context": {
                "base_revision": 0,
                "video": {
                    "video_id": video["id"],
                    "editor_id": editor.id,
                    "frame": 2,
                    "draft_signature": "a" * 64,
                    "client_id": 10,
                    "label_id": 1,
                },
                "viewer_actions": ["clear_video_annotations", "undo", "redo", "submit"],
                **(context or {}),
            },
        },
    )


@pytest.mark.parametrize(
    "scope,count,expected",
    [
        ("current_frame", 1, (2, 3)),
        ("frames", 3, (2, 5)),
        ("whole_video", 1, (0, 6)),
    ],
)
def test_clearing_plans_preserve_requested_scope_without_saving(
    http, client, video, managed_editor, scope, count, expected
):
    editor, calls = managed_editor
    response = edit(
        http,
        video,
        editor,
        {"targets": ["grasper"], "scope": scope, "frame_count": count},
        message="Clear the grasper annotations "
        + {
            "current_frame": "on this frame",
            "frames": "for 3 frames",
            "whole_video": "in the whole video",
        }[scope],
    )
    assert response.status_code == 200, response.text
    reply = response.json()
    action = reply["data"]
    assert reply["tools"] == ["clear_video_annotations"] and reply["job_id"] is None
    assert (action["start"], action["stop"]) == expected
    assert action["label_ids"] == [1] and action["client_id"] is None
    assert action["draft_signature"] == "a" * 64
    assert action["base_revision"] == 0 and action["editor_id"] == editor.id
    assert client.get(f"/api/videos/{video['id']}/tracks")["base_revision"] == 0
    assert not calls


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"targets": ["missing"]},
        {"all_targets": True, "targets": ["Grasper"]},
        {"all_targets": True, "scope": "frames", "frame_count": 5},
        {"all_targets": True, "selected_track": True},
    ],
)
def test_invalid_clear_never_broadens_scope(http, video, managed_editor, args):
    editor, calls = managed_editor
    response = edit(http, video, editor, args)
    assert response.status_code == 422, response.text
    assert not calls


@pytest.mark.parametrize(
    "message",
    ["Clear all input points", "Clear all annotations on this frame", "Clear the selected track"],
)
def test_clear_cannot_expand_to_the_whole_video(http, video, managed_editor, message):
    editor, calls = managed_editor
    response = edit(
        http, video, editor, {"all_targets": True, "scope": "whole_video"}, message=message
    )
    assert response.status_code == 422
    assert "To clear annotations" in response.json()["detail"]
    assert not calls


def test_selected_track_and_stale_session(http, video, managed_editor):
    editor, calls = managed_editor
    response = edit(
        http, video, editor, {"selected_track": True}, message="Clear the selected track"
    )
    assert response.status_code == 200, response.text
    assert response.json()["data"]["client_id"] == 10
    assert (
        edit(http, video, editor, {"all_targets": True}, context={"base_revision": 7}).status_code
        == 409
    )
    with http.app.state.services.store.transaction() as session:
        session.update(editor.model_copy(update={"submitted_annotation_id": "submitted"}))
    assert edit(http, video, editor, {"all_targets": True}).status_code == 409
    assert not calls


def test_reviewer_can_edit_review_draft_only(http, client, video, managed_editor):
    editor, calls = managed_editor
    user = client.post(
        "/api/auth/users", {"username": "reviewer", "password": "test-password-1234"}
    )
    client.request(
        "PUT",
        f"/api/projects/{video['project_id']}/members",
        {"user_id": user["id"], "roles": ["reviewer"]},
    )
    client.post("/api/auth/login", {"username": "reviewer", "password": "test-password-1234"})
    assert edit(http, video, editor, {"all_targets": True}).status_code == 403
    with http.app.state.services.store.transaction() as session:
        session.update(editor.model_copy(update={"mode": "review"}))
    for tool, args in [
        ("clear_video_annotations", {"all_targets": True}),
        ("viewer_edit", {"operation": "undo"}),
    ]:
        response = edit(http, video, editor, args, tool=tool)
        assert response.status_code == 200, response.text
    assert not calls
    assert http.app.state.services.store.get(VideoEditor, editor.id).base_revision == 0
