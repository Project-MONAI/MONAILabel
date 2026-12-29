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

"""What a reviewer of a video is told: changes, model proposals and structures."""

import subprocess

import numpy as np
import pytest
import test_videos

from monailabel.core.models import ImageRegion
from monailabel.core.ports import VideoTrackingResult
from monailabel.core.review_units import FrameScope, RegionScope, ReviewUnit
from monailabel.core.video import (
    ObjectTrack,
    TrackDocument,
    TrackKeyframe,
    VideoAsset,
)
from monailabel.server.review_units.video import changed_frames
from monailabel.server.video import review

clip = test_videos.clip
video = test_videos.video
isolated_cvat = test_videos.isolated_cvat
managed_editor = test_videos.managed_editor

PASSWORD = "test-password-1234"


def first():
    """Grasper on frames 0–3 and on frame 5."""
    return test_videos.document()


def second():
    """Its first shape moved, its last frame cleared, and Scissors added on frames 4–5."""
    document = first()
    keys = document["tracks"][0]["keyframes"]
    keys[0] = {"frame": 0, "box": [2, 2, 20, 30]}
    del keys[3]
    document["tracks"].append(
        {
            "id": "instrument-b",
            "label_id": 2,
            "keyframes": [{"frame": 4, "box": [10, 10, 30, 30]}],
        }
    )
    return document


def submit(http, video, document, base):
    response = http.post(
        f"/api/videos/{video['id']}/review", json={"base_revision": base, "document": document}
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
def revised(http, video):
    """A video whose second revision is under review."""
    submit(http, video, first(), 0)
    submit(http, video, second(), 1)
    return video


def ranges(http, video):
    units = http.get(f"/api/projects/{video['project_id']}/review-units").json()
    return {unit["name"]: unit for unit in units if unit["asset_id"] == video["id"]}


def test_a_first_submission_is_compared_with_nothing(http, video):
    path = f"/api/videos/{video['id']}/changes"
    # Nothing is submitted yet.
    empty = http.get(path, params={"base_revision": 0}).json()
    assert empty["against"] is None and empty["labels"] == [] and empty["places"] == []
    submit(http, video, first(), 0)
    answer = http.get(path, params={"base_revision": 1}).json()
    assert answer == {
        "video_id": video["id"],
        "revision": 1,
        "unit_id": None,
        "scope": {"kind": "frames", "start": 0, "stop": 6},
        "unit": "frames",
        "against": None,
        "labels": [],
        "places": [],
        "omitted": 0,
    }


def test_changes_count_frames_per_label_and_name_where_to_look(http, revised):
    answer = http.get(f"/api/videos/{revised['id']}/changes", params={"base_revision": 2}).json()
    assert answer["against"] == {
        "kind": "video",
        "revision": 1,
        "tracks": f"/api/videos/{revised['id']}/revisions/1/tracks",
    }
    # The moved shape changes its own frame and the one interpolated from it.
    assert answer["labels"] == [
        {"label_id": 1, "name": "Grasper", "added": 0, "removed": 1, "changed": 2},
        {"label_id": 2, "name": "Scissors", "added": 2, "removed": 0, "changed": 0},
    ]
    assert answer["places"] == [
        {"start": 0, "stop": 2, "label_ids": [1], "position": [16, 11, 0]},
        {"start": 4, "stop": 6, "label_ids": [1, 2], "position": [20, 20, 4]},
    ]
    assert answer["omitted"] == 0 and answer["scope"] == {"kind": "frames", "start": 0, "stop": 6}
    # The earlier revision is served as it was saved.
    earlier = http.get(answer["against"]["tracks"]).json()
    assert earlier["revision"] == 1
    assert TrackDocument.model_validate(earlier["document"]) == TrackDocument.model_validate(
        first()
    )


def test_a_frame_range_is_compared_with_its_own_earlier_revision(http, revised):
    path = f"/api/videos/{revised['id']}/changes"
    units = ranges(http, revised)
    assert sorted(units) == ["Frames 0–3", "Frames 4–4", "Frames 5–5"]
    touched = units["Frames 0–3"]
    answer = http.get(
        path, params={"base_revision": 2, "unit_id": touched["id"], "unit_revision": 2}
    ).json()
    assert answer["unit_id"] == touched["id"]
    assert answer["scope"] == {"kind": "frames", "start": 0, "stop": 4}
    assert answer["against"] == {
        "kind": "unit",
        "revision": 1,
        "tracks": f"/api/videos/{revised['id']}/revisions/1/tracks",
    }
    # Only what lies inside the range is counted.
    assert answer["labels"] == [
        {"label_id": 1, "name": "Grasper", "added": 0, "removed": 0, "changed": 2},
        {"label_id": 2, "name": "Scissors", "added": 0, "removed": 0, "changed": 0},
    ]
    assert answer["places"] == [{"start": 0, "stop": 2, "label_ids": [1], "position": [16, 11, 0]}]
    # A range submitted for the first time has nothing earlier.
    new = units["Frames 4–4"]
    answer = http.get(
        path, params={"base_revision": 2, "unit_id": new["id"], "unit_revision": 1}
    ).json()
    assert answer["against"] is None and answer["labels"] == [] and answer["places"] == []
    assert answer["scope"] == {"kind": "frames", "start": 4, "stop": 5}


def test_a_range_left_alone_keeps_its_older_comparison(http, revised):
    """A later submission elsewhere does not change what a range is compared with."""
    document = second()
    document["tracks"][1]["keyframes"][0]["box"] = [11, 10, 30, 30]
    submit(http, revised, document, 2)
    touched = ranges(http, revised)["Frames 0–3"]
    assert touched["revision"] == 2
    answer = http.get(
        f"/api/videos/{revised['id']}/changes",
        params={"base_revision": 3, "unit_id": touched["id"], "unit_revision": 2},
    ).json()
    assert answer["against"]["revision"] == 1
    assert answer["labels"][0] == {
        "label_id": 1,
        "name": "Grasper",
        "added": 0,
        "removed": 0,
        "changed": 2,
    }
    # The video as a whole is compared with the revision before it.
    whole = http.get(f"/api/videos/{revised['id']}/changes", params={"base_revision": 3}).json()
    assert whole["against"]["revision"] == 2
    assert whole["places"] == [{"start": 4, "stop": 6, "label_ids": [2], "position": [20, 20, 4]}]


def test_a_stale_or_foreign_review_item_is_refused(http, client, revised, clip):
    path = f"/api/videos/{revised['id']}/changes"
    units = ranges(http, revised)
    touched = units["Frames 0–3"]
    stale = http.get(path, params={"base_revision": 1})
    assert stale.status_code == 409
    assert stale.json()["detail"] == "This video has a newer submitted revision. Reopen it."
    old = http.get(path, params={"base_revision": 2, "unit_id": touched["id"], "unit_revision": 1})
    assert old.status_code == 409
    assert old.json()["detail"] == "This review item changed. Reopen its current revision."
    # A range is named together with its revision.
    for params in ({"unit_id": touched["id"]}, {"unit_revision": 2}):
        assert http.get(path, params={"base_revision": 2, **params}).status_code == 422
    assert (
        http.get(
            path, params={"base_revision": 2, "unit_id": "missing", "unit_revision": 1}
        ).status_code
        == 404
    )
    # A range of another video is not this video's.
    project = client.post("/api/projects", {"name": "Another video project"})
    other = http.post(
        f"/api/projects/{project['id']}/videos/upload",
        params={"name": "clip.mp4", "group_id": "procedure-2", "labels": ["Grasper"]},
        content=clip,
    ).json()
    submit(http, other, first(), 0)
    foreign = ranges(http, other)["Frames 0–3"]
    refused = http.get(
        path, params={"base_revision": 2, "unit_id": foreign["id"], "unit_revision": 1}
    )
    assert refused.status_code == 404
    # Neither is anything that is not a frame range.
    region = ReviewUnit(
        project_id=revised["project_id"],
        asset_id=revised["id"],
        name="Region 1",
        scope=RegionScope(region=ImageRegion(x=0, y=0, width=8, height=8)),
        label_ids=[1],
        revision=1,
        # Everything else about it is in order: only what it covers refuses it.
        annotation_id=touched["annotation_id"],
    )
    with http.app.state.services.store.transaction() as session:
        session.insert(region)
    answer = http.get(path, params={"base_revision": 2, "unit_id": region.id, "unit_revision": 1})
    assert answer.status_code == 404
    assert answer.json()["detail"] == f"ReviewUnit '{region.id}' was not found."


def test_an_earlier_revision_is_read_by_its_number(http, revised, tmp_path):
    path = f"/api/videos/{revised['id']}/revisions"
    assert http.get(path + "/2/tracks").json()["revision"] == 2
    # Another video of the project has revisions of its own, and only those.
    source = "testsrc2=size=64x48:rate=10"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-frames:v", "6"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(tmp_path / "other.mp4")],
        check=True,
        capture_output=True,
    )
    response = http.post(
        f"/api/projects/{revised['project_id']}/videos/upload",
        params={"name": "other.mp4", "group_id": "procedure-2"},
        content=(tmp_path / "other.mp4").read_bytes(),
    )
    assert response.status_code == 201, response.text
    other = response.json()
    submit(http, other, second(), 0)
    others = f"/api/videos/{other['id']}/revisions"
    assert len(http.get(others + "/1/tracks").json()["document"]["tracks"]) == 2
    assert len(http.get(path + "/1/tracks").json()["document"]["tracks"]) == 1
    assert http.get(others + "/2/tracks").status_code == 404
    missing = http.get(path + "/3/tracks")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Video revision '3' was not found."
    # Revision zero is the video before anything was submitted: there is no such record.
    assert http.get(path + "/0/tracks").status_code == 422
    assert http.get(path + "/x/tracks").status_code == 422


def test_structures_of_the_submitted_revision(http, video):
    path = f"/api/videos/{video['id']}/coverage"
    before = http.get(path).json()
    assert before["annotation_id"] is None and before["revision"] == 0
    assert before["recordable"] is False
    assert [(s["name"], s["state"], s["count"], s["position"]) for s in before["structures"]] == [
        ("Grasper", "uninspected", 0, None),
        ("Scissors", "uninspected", 0, None),
    ]
    submit(http, video, first(), 0)
    annotation = submit(http, video, second(), 1)
    after = http.get(path).json()
    assert after["annotation_id"] == annotation["id"] and after["revision"] == 2
    # Tracks hold no answer that a structure is absent, so none can be recorded.
    assert after["recordable"] is False
    assert [
        (s["label_id"], s["state"], s["count"], s["tracks"], s["position"])
        for s in after["structures"]
    ] == [(1, "present", 4, 1, [16, 11, 0]), (2, "present", 2, 1, [20, 20, 4])]
    assert all(s["color"].startswith("#") for s in after["structures"])


class Tracker:
    """Boxes that move one pixel to the right on every frame."""

    def track(
        self, source, width, height, seed, frame_count, progress, output="box", seed_mask=None
    ):
        return VideoTrackingResult(
            [
                TrackKeyframe(frame=seed.frame + i, box=[i + 1, 2, i + 10, 20])
                for i in range(frame_count)
            ],
            {},
            [],
        )


def propose(http, video, editor, label=1, count=3):
    http.app.state.services.video_tracking.provider = Tracker()
    response = http.post(
        f"/api/videos/{video['id']}/track",
        json={
            "editor_id": editor.id,
            "base_revision": 0,
            "client_id": 3,
            "label_id": label,
            "seed": {"frame": 0, "box": [1, 2, 10, 20]},
            "frame_count": count,
            "draft_signature": "a" * 64,
        },
    )
    assert response.status_code == 202, response.text
    return test_videos.wait(http, response.json())["video_proposal_id"]


def submit_from(http, video, editor, document):
    """Submit `document` as the editor's draft, as the editor page does through CVAT."""
    annotation = submit(http, video, document, 0)
    with http.app.state.services.store.transaction() as session:
        session.update(editor.model_copy(update={"submitted_annotation_id": annotation["id"]}))
    return annotation


def corrected():
    """The tracker's boxes on frames 0 and 1, and a redrawn one on frame 2."""
    return {
        "tracks": [
            {
                "id": "tracked",
                "label_id": 1,
                "keyframes": [
                    {"frame": 0, "box": [1, 2, 10, 20]},
                    {"frame": 1, "box": [2, 2, 11, 20]},
                    {"frame": 2, "box": [5, 5, 15, 25]},
                    {"frame": 3, "box": [5, 5, 15, 25], "outside": True},
                ],
            }
        ]
    }


def test_the_revision_is_compared_with_the_model_results_it_holds(http, video, managed_editor):
    editor, calls = managed_editor
    path = f"/api/videos/{video['id']}/model-proposals"
    # Before anything is submitted there is nothing to compare.
    assert http.get(path, params={"base_revision": 0}).json() == {
        "video_id": video["id"],
        "revision": 0,
        "proposals": [],
        "unmatched": 0,
    }
    kept = propose(http, video, editor)
    # A result for another structure that the person took back leaves no shape.
    propose(http, video, editor, label=2)
    submit_from(http, video, editor, corrected())
    answer = http.get(path, params={"base_revision": 1}).json()
    assert answer == {
        "video_id": video["id"],
        "revision": 1,
        "proposals": [
            {
                "proposal_id": kept,
                "label_id": 1,
                "name": "Grasper",
                "model": "SAM 2.1",
                "start": 0,
                "stop": 3,
                "kept": 2,
                "changed": 1,
                "places": [{"kind": "frames", "start": 2, "stop": 3}],
                "omitted": 0,
            }
        ],
        "unmatched": 1,
    }
    # Reading the comparison ran no model and asked CVAT nothing.
    jobs = http.get(f"/api/projects/{video['project_id']}/jobs").json()
    assert sum(job["kind"] == "video_tracking" for job in jobs) == 2
    assert not calls
    shapes = http.get(f"{path}/{kept}").json()
    assert shapes["proposal_id"] == kept and shapes["label_id"] == 1
    assert [key["frame"] for key in shapes["keyframes"]] == [0, 1, 2]
    assert shapes["keyframes"][2]["box"] == [3, 2, 12, 20]
    # The route the editor applies a result from refuses once its draft is submitted.
    assert http.get(f"/api/videos/{video['id']}/tracking-proposals/{kept}").status_code == 409
    assert http.get(path, params={"base_revision": 0}).status_code == 409


def test_results_of_another_editor_or_video_are_not_this_revisions(
    http, client, video, managed_editor, clip
):
    editor, _ = managed_editor
    proposal = propose(http, video, editor)
    # The revision was not submitted from the editor that holds the result.
    submit(http, video, corrected(), 0)
    path = f"/api/videos/{video['id']}/model-proposals"
    assert http.get(path, params={"base_revision": 1}).json()["proposals"] == []
    assert http.get(path, params={"base_revision": 1}).json()["unmatched"] == 0
    other = client.post("/api/projects", {"name": "Another video project"})
    foreign = http.post(
        f"/api/projects/{other['id']}/videos/upload",
        params={"name": "clip.mp4", "group_id": "procedure-9", "labels": ["Grasper"]},
        content=clip,
    ).json()
    refused = http.get(f"/api/videos/{foreign['id']}/model-proposals/{proposal}")
    assert refused.status_code == 404
    assert http.get(f"{path}/missing").status_code == 404


ROUTES = [
    "/changes?base_revision=2",
    "/revisions/1/tracks",
    "/coverage",
    "/model-proposals?base_revision=2",
]


@pytest.mark.parametrize("route", ROUTES)
def test_only_members_of_the_project_read_the_comparisons(http, client, revised, route):
    project_id = revised["project_id"]
    path = f"/api/videos/{revised['id']}{route}"
    accounts = {}
    for name in ("annotator", "reviewer", "stranger"):
        accounts[name] = client.post("/api/auth/users", {"username": name, "password": PASSWORD})
        if name != "stranger":
            client.request(
                "PUT",
                f"/api/projects/{project_id}/members",
                {"user_id": accounts[name]["id"], "roles": [name]},
            )
    sessions = {}
    for name in accounts:
        assert http.post(
            "/api/auth/login", json={"username": name, "password": PASSWORD}
        ).is_success
        sessions[name] = {"Authorization": f"Bearer {http.cookies.get('monailabel_session')}"}
        # Every project role reads submitted tracks; an account without one does not.
        assert http.get(path).status_code == (403 if name == "stranger" else 200)
    assert http.post("/api/auth/login", json={"username": "owner", "password": PASSWORD}).is_success
    # A project the account manages gives it nothing in another one.
    other = client.post("/api/projects", {"name": "Another project"})
    client.request(
        "PUT",
        f"/api/projects/{other['id']}/members",
        {"user_id": accounts["stranger"]["id"], "roles": ["manager"]},
    )
    assert http.get(path, headers=sessions["stranger"]).status_code == 403
    # A removed member and a disabled account are refused with the session they had.
    members = client.get(f"/api/projects/{project_id}/members")
    removed = next(m for m in members if m["user_id"] == accounts["annotator"]["id"])
    assert http.delete(f"/api/projects/{project_id}/members/{removed['id']}").is_success
    assert http.get(path, headers=sessions["annotator"]).status_code == 403
    assert http.put(
        f"/api/auth/users/{accounts['reviewer']['id']}", json={"active": False}
    ).is_success
    assert http.get(path, headers=sessions["reviewer"]).status_code in {401, 403}
    http.cookies.clear()
    assert http.get(path).status_code == 401


def test_model_result_shapes_need_membership_too(http, client, video, managed_editor):
    editor, _ = managed_editor
    proposal = propose(http, video, editor)
    path = f"/api/videos/{video['id']}/model-proposals/{proposal}"
    assert http.get(path).status_code == 200
    client.post("/api/auth/users", {"username": "stranger", "password": PASSWORD})
    assert http.post(
        "/api/auth/login", json={"username": "stranger", "password": PASSWORD}
    ).is_success
    assert http.get(path).status_code == 403
    http.cookies.clear()
    assert http.get(path).status_code == 401


def test_the_comparisons_change_nothing(http, revised):
    """Reading them leaves every record and the revision as they were."""
    store = http.app.state.services.store
    with store.reading() as session:
        before = session.connection.execute(
            "SELECT kind,id,data FROM records ORDER BY kind,id"
        ).fetchall()
    unit = ranges(http, revised)["Frames 0–3"]
    prefix = f"/api/videos/{revised['id']}"
    for route in ROUTES + [f"/changes?base_revision=2&unit_id={unit['id']}&unit_revision=2"]:
        assert http.get(prefix + route).status_code == 200
    with store.reading() as session:
        after = session.connection.execute(
            "SELECT kind,id,data FROM records ORDER BY kind,id"
        ).fetchall()
    assert after == before


def track(identifier, label, *keys):
    return ObjectTrack(
        id=identifier,
        label_id=label,
        keyframes=[
            TrackKeyframe(frame=frame, box=box, outside=outside) for frame, box, outside in keys
        ],
    )


def test_changed_frames_are_the_ones_that_send_a_range_to_review():
    """The summary and the review ranges follow one rule."""
    box, moved = [1, 1, 9, 9], [2, 1, 9, 9]
    before = TrackDocument(
        tracks=[
            track("a", 1, (0, box, False), (6, box, False), (9, box, True)),
            track("b", 2, (3, box, False), (5, box, True)),
            track("c", 1, (10, box, False)),
        ]
    )
    after = TrackDocument(
        tracks=[
            track("a", 1, (0, box, False), (6, moved, False), (9, box, True)),
            track("b", 2, (3, box, False), (4, moved, False), (5, box, True)),
            track("d", 2, (11, box, False)),
        ]
    )
    count = 14
    marked = np.zeros(count, dtype=bool)
    old = {item.id: item for item in before.tracks}
    new = {item.id: item for item in after.tracks}
    for identifier in old.keys() | new.keys():
        marked |= review.differing(old.get(identifier), new.get(identifier), count)
    assert set(np.flatnonzero(marked).tolist()) == changed_frames(before, after, count)
    asset = VideoAsset(
        project_id="p",
        name="clip",
        group_id="g",
        split="pool",
        source_key="s",
        metadata_key="m",
        width=64,
        height=48,
        frames=count,
        duration=1.4,
    )
    counts, places, omitted = review.compare(before, after, asset, FrameScope(start=0, stop=count))
    # Grasper: interpolated frames 1–8 moved, track c removed from frame 10 on.
    # Scissors: frame 4 moved, track d added from frame 11 on.
    assert counts == {1: (0, 4, 8), 2: (3, 0, 1)}
    assert [(place.start, place.stop, place.label_ids) for place in places] == [
        (1, 9, [1, 2]),
        (10, 14, [1, 2]),
    ]
    assert omitted == 0
    # Only the frames of the range asked for are counted.
    counts, places, _ = review.compare(before, after, asset, FrameScope(start=4, stop=6))
    assert counts == {1: (0, 0, 2), 2: (0, 0, 1)}
    assert [(place.start, place.stop) for place in places] == [(4, 6)]


def test_a_long_list_of_places_keeps_the_longest_and_says_how_many_it_left_out():
    scopes = [FrameScope(start=10 * i, stop=10 * i + 1 + i % 3) for i in range(8)]
    kept, omitted = review.longest(scopes, 5)
    assert omitted == 3 and len(kept) == 5
    assert [item.start for item in kept] == sorted(item.start for item in kept)
    # Every range of three frames is kept before any shorter one.
    assert {item.start for item in scopes if item.stop - item.start == 3} <= {
        item.start for item in kept
    }
    assert review.longest(scopes, 8) == (scopes, 0)
