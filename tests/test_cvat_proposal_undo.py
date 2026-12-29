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

"""What the server does when the CVAT page takes back an applied proposal."""

import json

import pytest
import test_video_tracking_loss as loss_tests
from test_cvat_health import member, sign_in

isolated_cvat = loss_tests.isolated_cvat
clip = loss_tests.clip
video = loss_tests.video
editor = loss_tests.editor
cvat = loss_tests.cvat
wait = loss_tests.wait
FRAMES = loss_tests.FRAMES


def ended_track(http, video, cvat):
    """A submitted track that a tracker lost on frame 10, opened again in a new editor."""
    prefix = f"/api/videos/{video['id']}"
    tracker = loss_tests.ScriptedTracker(loss_tests.absent(*range(10, FRAMES)))
    opened = wait(http, http.post(prefix + "/editor", json={"base_revision": 0}).json())
    _, lost = loss_tests.track(http, video, opened["editor_id"], tracker, start=0, count=30)
    cvat[1]["tracks"] = [
        {
            "id": 41,
            "label_id": 11,
            "frame": 0,
            "attributes": [],
            "shapes": loss_tests.cvat_shapes(lost["keyframes"]),
        }
    ]
    http.post(prefix + "/cvat-submit", json={"editor_id": opened["editor_id"]}).raise_for_status()
    (before,) = http.get(prefix + "/tracks").json()["document"]["tracks"]
    assert before["losses"] == [lost["loss"]]
    reopened = wait(http, http.post(prefix + "/editor", json={"base_revision": 1}).json())
    # Tracking it again from frame 5 loses it on the same frame, over another range.
    _, again = loss_tests.track(
        http, video, reopened["editor_id"], tracker, start=5, count=20, revision=1
    )
    assert again["loss"]["frame"] == 10 and again["loss"] != lost["loss"]
    # A second, unrelated track makes the next revision differ from the first.
    cvat[2]["tracks"].append(
        {
            "id": 42,
            "label_id": 11,
            "frame": 30,
            "attributes": [],
            "shapes": loss_tests.cvat_shapes(
                [
                    {"frame": 30, "box": [1, 2, 30, 40], "outside": False, "occluded": False},
                    {"frame": 31, "box": [1, 2, 30, 40], "outside": True, "occluded": False},
                ]
            ),
        }
    )
    return prefix, reopened["editor_id"], before, again


def test_an_undone_proposal_leaves_the_track_and_its_losses_as_they_were(http, video, cvat):
    prefix, editor_id, before, again = ended_track(http, video, cvat)
    # Applied and taken back in the page: CVAT holds the track exactly as it was opened.
    body = {"editor_id": editor_id, "undone_proposal_ids": [again["id"]]}
    http.post(prefix + "/cvat-submit", json=body).raise_for_status()
    after, _other = http.get(prefix + "/tracks").json()["document"]["tracks"]
    assert json.dumps(after, sort_keys=True) == json.dumps(before, sort_keys=True)


def test_a_proposal_that_stayed_applied_still_marks_where_its_tracker_stopped(http, video, cvat):
    """The same draft without the page's word that the proposal was undone."""
    prefix, editor_id, before, again = ended_track(http, video, cvat)
    for body in (
        {"editor_id": editor_id},
        # Another editor's or an unknown proposal changes nothing.
        {"editor_id": editor_id, "undone_proposal_ids": ["0" * 32, "not-a-proposal"]},
    ):
        response = http.post(prefix + "/cvat-submit", json=body)
        assert response.status_code == 201, response.text
        after, _other = http.get(prefix + "/tracks").json()["document"]["tracks"]
        assert after["keyframes"] == before["keyframes"]
        assert after["losses"] == [again["loss"]]


@pytest.mark.parametrize(
    "undone",
    [["x" * 65], ["a"] * 1001, "all", [None], [{"id": "a"}]],
    ids=["long id", "too many", "not a list", "null", "object"],
)
def test_a_malformed_undone_list_is_refused_before_anything_is_submitted(http, video, cvat, undone):
    prefix, editor_id, _before, _again = ended_track(http, video, cvat)
    response = http.post(
        prefix + "/cvat-submit", json={"editor_id": editor_id, "undone_proposal_ids": undone}
    )
    assert response.status_code == 422
    assert http.get(prefix + "/tracks").json()["base_revision"] == 1


def undo_request(http, video, editor):
    return http.post(
        f"/api/projects/{video['project_id']}/assistant",
        json={
            "message": "Undo that.",
            "context": {
                "base_revision": 0,
                "viewer_actions": ["undo", "redo"],
                "video": {
                    "video_id": video["id"],
                    "editor_id": editor.id,
                    "frame": 0,
                    "client_id": 1,
                    "label_id": 1,
                    "box": [1, 2, 20, 30],
                    "draft_signature": "b" * 64,
                },
            },
        },
    )


def test_undo_from_the_assistant_carries_the_draft_it_was_asked_about(http, video, editor):
    reply = undo_request(http, video, editor)
    assert reply.status_code == 200, reply.text
    action = reply.json()["data"]
    assert action["client_action"] == "video_edit" and action["operation"] == "undo"
    # The page refuses the action when its draft, editor or revision is no longer this one.
    assert action["draft_signature"] == "b" * 64
    assert (action["video_id"], action["editor_id"]) == (video["id"], editor.id)
    assert action["base_revision"] == 0
    # No model was asked: the word itself is the command.
    assert http.app.state.services.assistants.provider.calls == []


def test_undo_from_the_assistant_needs_the_role_that_edits_this_draft(http, client, video, editor):
    pid = video["project_id"]
    member(http, client, pid, "annotator", ["annotator"])
    member(http, client, pid, "reviewer", ["reviewer"])
    member(http, client, pid, "outsider", None)
    sign_in(http, "annotator")
    assert undo_request(http, video, editor).json()["data"]["operation"] == "undo"
    # An annotation draft is not a reviewer's to change.
    for username in ("reviewer", "outsider"):
        sign_in(http, username)
        refused = undo_request(http, video, editor)
        assert refused.status_code == 403, (username, refused.text)
        assert "data" not in refused.json()
    http.post("/api/auth/logout")
    assert undo_request(http, video, editor).status_code == 401


def test_undo_from_the_assistant_is_refused_once_the_editor_was_submitted(http, video, editor):
    with http.app.state.services.store.transaction() as session:
        session.update(editor.model_copy(update={"submitted_annotation_id": "a" * 32}))
    stale = undo_request(http, video, editor)
    assert stale.status_code == 409
    assert "Reopen it; your CVAT draft is preserved." in stale.json()["detail"]


def test_only_the_role_that_edits_the_draft_can_submit_with_an_undone_list(
    http, client, video, cvat
):
    prefix, editor_id, _before, again = ended_track(http, video, cvat)
    pid = video["project_id"]
    member(http, client, pid, "reviewer", ["reviewer"])
    member(http, client, pid, "outsider", None)
    body = {"editor_id": editor_id, "undone_proposal_ids": [again["id"]]}
    for username in ("reviewer", "outsider"):
        sign_in(http, username)
        assert http.post(prefix + "/cvat-submit", json=body).status_code == 403
    http.post("/api/auth/logout")
    assert http.post(prefix + "/cvat-submit", json=body).status_code == 401
