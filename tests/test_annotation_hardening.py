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

"""Regression coverage for label cleanup, concurrent decisions, drafts and video ranges."""

import io
import json
import random
import zlib

import numpy as np
import pytest
from PIL import Image
from starlette.datastructures import UploadFile
from test_viewer_review import submitted

from monailabel.core.errors import DomainError
from monailabel.core.models import (
    Annotation,
    Asset,
    BatchAnnotateRequest,
    Project,
    Role,
    Split,
    User,
)
from monailabel.core.video import ObjectTrack, PolygonKeyframe, TrackDocument, VideoAsset
from monailabel.server.batch_annotation import candidates
from monailabel.server.drafts import put_draft
from monailabel.server.labels import imported_labels, resolve_labels
from monailabel.server.review_units.video import changed_frames

PASSWORD = "test-password-1234"
SQUARE = [1, 1, 20, 1, 20, 20, 1, 20]


def new_project(client):
    return client.post(
        "/api/projects",
        {
            "name": "Hardening",
            "labels": [
                {"id": 0, "name": "Background", "color": "#000000"},
                {"id": 1, "name": "Nuclei", "color": "#00ff00"},
                {"id": 2, "name": "Tissue", "color": "#ff0000"},
            ],
        },
    )


def image(http, project_id, name):
    # Distinct pixels per name: identical images would share one source identity.
    pixels = np.random.default_rng(list(name.encode())).integers(
        0, 255, (12, 16, 3), dtype=np.uint8
    )
    content = io.BytesIO()
    Image.fromarray(pixels).save(content, format="PNG")
    response = http.post(
        f"/api/projects/{project_id}/assets/upload",
        params={"name": name, "group_id": name},
        content=content.getvalue(),
    )
    assert response.status_code == 201, response.text
    return response.json()


def member(client, project_id, username, role):
    user = client.post("/api/auth/users", {"username": username, "password": PASSWORD})
    membership = client.request(
        "PUT", f"/api/projects/{project_id}/members", {"user_id": user["id"], "roles": [role]}
    )
    return user, membership


def sign_in(client, username):
    client.post("/api/auth/login", {"username": username, "password": PASSWORD})


def submit(client, asset, mask, labels=(0, 1, 2)):
    return client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": 0, "mask": mask.tolist(), "covered_labels": list(labels)},
    )


def save_draft(http, asset, user, mask, version="new"):
    return http.post(
        f"/api/assets/{asset['id']}/mask-draft",
        params={"mode": "annotation", "base_revision": 0},
        content=mask.tobytes(),
        headers={"X-Draft-Version": version, "X-Draft-Owner": user["id"]},
    )


def label_ids(client, project_id):
    return [label["id"] for label in client.get(f"/api/projects/{project_id}")["labels"]]


def video_asset(service, project_id, name):
    # Track submission and deletion never decode the source, so this needs no ffmpeg.
    # Like the web import form, it declares no source labels.
    asset = VideoAsset(
        project_id=project_id,
        name=name,
        group_id=name,
        split=Split.POOL,
        source_key=service.artifacts.put(name.encode()),
        metadata_key=service.artifacts.put_json({}),
        width=64,
        height=48,
        frames=6,
        duration=0.6,
    )
    with service.store.transaction() as session:
        session.insert(asset)
    return asset


def track(stop, label=1):
    """One polygon visible from frame 0 until its track ends at `stop`."""
    return {
        "tracks": [
            {
                "id": "t1",
                "label_id": label,
                "keyframes": [
                    {"frame": 0, "points": SQUARE},
                    {"frame": stop, "points": SQUARE, "outside": True},
                ],
            }
        ]
    }


def test_sample_deletion_survives_video_range_reviews(http, client):
    pid = new_project(client)["id"]
    service = http.app.state.services
    videos = [video_asset(service, pid, name) for name in ("one.mp4", "two.mp4")]
    for video in videos:
        client.post(f"/api/videos/{video.id}/review", {"base_revision": 0, "document": track(3)})
    still = image(http, pid, "still.png")
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[1:3, 1:3] = 2
    submit(client, still, mask, (0, 2))
    # A range review points at its track document; cleanup once decoded that as a voxel mask.
    deleted = http.request(
        "DELETE", f"/api/projects/{pid}/assets", json={"asset_ids": [videos[0].id]}
    )
    assert deleted.status_code == 200, deleted.text
    assert [v.id for v in service.store.list(VideoAsset, pid)] == [videos[1].id]
    assert label_ids(client, pid) == [0, 1, 2]
    # The same document is read when the range survives another sample's deletion.
    assert http.request("DELETE", f"/api/assets/{still['id']}").status_code == 200
    assert label_ids(client, pid) == [0, 1]


def test_sample_deletion_keeps_structures_used_by_a_private_draft(http, client):
    pid = new_project(client)["id"]
    owner = client.get("/api/auth/me")
    first, second = image(http, pid, "a.png"), image(http, pid, "b.png")
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    mask[7:9, 7:9] = 2
    submit(client, first, mask)
    edits = np.zeros((12, 16), dtype=np.uint8)
    edits[1:4, 1:4] = 1
    draft = save_draft(http, second, owner, edits)
    assert draft.status_code == 200, draft.text
    assert http.request("DELETE", f"/api/assets/{first['id']}").status_code == 200
    # Only the structure nobody is still working with is removed.
    assert label_ids(client, pid) == [0, 1]
    assert save_draft(http, second, owner, edits, draft.json()["id"]).status_code == 200


def test_sample_deletion_keeps_structures_of_an_open_reading_pair(http, client):
    pid = new_project(client)["id"]
    first, second = image(http, pid, "a.png"), image(http, pid, "b.png")
    readers = [member(client, pid, name, "annotator")[1]["id"] for name in ("reader-a", "reader-b")]
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    mask[7:9, 7:9] = 2
    submit(client, first, mask)
    pair = client.post(
        f"/api/projects/{pid}/pairs",
        {"asset_id": second["id"], "base_revision": 0, "members": readers},
    )
    assert http.request("DELETE", f"/api/assets/{first['id']}").status_code == 200
    assert label_ids(client, pid) == [0, 1, 2]
    sign_in(client, "reader-a")
    reading = http.post(
        f"/api/assets/{second['id']}/pairs/{pair['id']}/readings",
        content=mask.tobytes(),
        headers={"X-Edit": json.dumps({"base_revision": 0, "present": [1, 2]})},
    )
    assert reading.is_success, reading.text


def complete(http, asset, mask, **seen):
    return http.post(
        f"/api/assets/{asset['id']}/review-complete",
        content=mask.tobytes(),
        headers={
            "X-MONAILABEL-REVIEW": json.dumps(
                {"base_revision": 1, "covered_labels": [0, 1, 2], **seen}
            )
        },
    )


def test_viewer_decisions_name_the_decision_they_replace(http, client, seeded):
    setup, asset, mask, annotation = submitted(client, seeded)
    route = f"/api/annotations/{annotation['id']}/decision"
    decisions = f"/api/projects/{setup['project_id']}/decisions"
    first = client.post(route, {"verdict": "changes_requested", "decision_id": None})
    # A viewer that still shows "no decision" is told to reload on either route.
    for stale in (
        http.post(route, json={"verdict": "accepted", "decision_id": None}),
        complete(http, asset, mask, decision_id=None),
    ):
        assert stale.status_code == 409 and "A review decision changed" in stale.text
    assert client.get(decisions) == [first]
    assert complete(http, asset, mask, decision_id=first["id"]).status_code == 201
    accepted = client.get(decisions)[-1]
    assert accepted["verdict"] == "accepted" and accepted["annotation_id"] == annotation["id"]
    assert (
        http.post(route, json={"verdict": "pending", "decision_id": first["id"]}).status_code == 409
    )
    assert (
        http.post(route, json={"verdict": "pending", "decision_id": accepted["id"]}).status_code
        == 201
    )


def test_older_viewers_cannot_accept_over_a_colleagues_change_request(http, client, seeded):
    setup, asset, mask, annotation = submitted(client, seeded)
    pid = setup["project_id"]
    route = f"/api/annotations/{annotation['id']}/decision"
    for name in ("first", "second"):
        member(client, pid, name, "reviewer")
    sign_in(client, "second")
    request = client.post(route, {"verdict": "changes_requested", "comment": "Boundary is wrong"})
    sign_in(client, "first")
    # Without `decision_id` the server cannot tell whether this reviewer saw the request.
    for refused in (http.post(route, json={"verdict": "accepted"}), complete(http, asset, mask)):
        assert refused.status_code == 409 and "requested changes" in refused.text
    assert client.get(f"/api/projects/{pid}/decisions") == [request]
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 1
    acknowledged = http.post(route, json={"verdict": "accepted", "decision_id": request["id"]})
    assert acknowledged.status_code == 201
    # Other transitions from older builds keep working, including withdrawing one's own request.
    sign_in(client, "second")
    assert http.post(route, json={"verdict": "changes_requested"}).status_code == 201
    assert http.post(route, json={"verdict": "accepted"}).status_code == 201


def test_video_decisions_name_the_decision_they_replace(http, client):
    pid = new_project(client)["id"]
    service = http.app.state.services
    video = video_asset(service, pid, "clip.mp4")
    client.post(f"/api/videos/{video.id}/review", {"base_revision": 0, "document": track(3)})
    annotation = service.store.get(VideoAsset, video.id).annotation_id
    route = f"/api/videos/{video.id}/decision"

    def latest():
        # Whole-video decisions are also copied to each submitted frame range.
        saved = client.get(f"/api/projects/{pid}/decisions")
        return [d for d in saved if d["annotation_id"] == annotation][-1]

    def decide(verdict, **seen):
        return http.post(route, json={"base_revision": 1, "verdict": verdict, **seen})

    for name in ("first", "second"):
        member(client, pid, name, "reviewer")
    sign_in(client, "second")
    request = decide("changes_requested", decision_id=None)
    assert request.status_code == 200 and latest() == request.json()
    sign_in(client, "first")
    stale = decide("accepted", decision_id=None)
    assert stale.status_code == 409 and "A review decision changed" in stale.text
    # A page that names no decision cannot accept over a colleague's request.
    unseen = decide("accepted")
    assert unseen.status_code == 409 and "requested changes" in unseen.text
    assert latest() == request.json()
    accepted = decide("accepted", decision_id=request.json()["id"])
    assert accepted.status_code == 200 and latest() == accepted.json()
    assert decide("changes_requested").status_code == 200


def test_chat_batch_leaves_colleagues_drafts_and_assignments(http, client, seeded, monkeypatch):
    setup, assets = seeded
    pid = setup["project_id"]
    service = http.app.state.services
    owner = client.get("/api/auth/me")
    bob, membership = member(client, pid, "bob", "annotator")
    client.request(
        "PUT",
        f"/api/projects/{pid}/assignments",
        {
            "task": "annotate",
            "membership_id": membership["id"],
            "targets": [{"asset_id": assets[0]["id"], "previous_id": None}],
        },
    )
    edits = np.zeros(assets[1]["spatial_shape"], dtype=np.uint8)
    edits[10:20, 10:20, 5:8] = 1
    sign_in(client, "bob")
    draft = save_draft(http, assets[1], bob, edits)
    assert draft.status_code == 200, draft.text
    sign_in(client, "owner")
    with service.store.transaction() as session:
        mine = {a.id for a in candidates(session, pid, user_id=owner["id"])}
        his = {a.id for a in candidates(session, pid, user_id=bob["id"])}
    assert not {assets[0]["id"], assets[1]["id"]} & mine and assets[2]["id"] in mine
    # An assignee may still prepare his own case; a draft is never overtaken.
    assert assets[0]["id"] in his and assets[1]["id"] not in his

    original = service.models.predict
    calls = 0

    def predict(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Bob starts editing the first selected case while its segmentation runs.
            with service.store.transaction() as session:
                put_draft(
                    session,
                    session.get(Asset, assets[2]["id"]),
                    session.get(User, bob["id"]),
                    "annotation",
                    zlib.compress(edits.tobytes(), level=1),
                    None,
                )
        return original(*args, **kwargs)

    monkeypatch.setattr(service.models, "predict", predict)
    job = service.batch_annotations.start(
        pid, BatchAnnotateRequest(limit=2, submit_for_review=True), owner["id"]
    )
    assert job.request["asset_ids"] == [assets[2]["id"], assets[3]["id"]]
    result = client.wait(job.id)
    assert result["asset_ids"] == [assets[3]["id"]]
    assert [f["asset_id"] for f in result["failed"]] == [assets[2]["id"]]
    assert "Image changed during segmentation" in result["failed"][0]["error"]
    assert [a.asset_id for a in service.store.list(Annotation, pid)] == [assets[3]["id"]]
    assert all(service.store.get(Asset, a["id"]).revision == 0 for a in assets[:3])
    sign_in(client, "bob")
    assert save_draft(http, assets[1], bob, edits, draft.json()["id"]).status_code == 200
    # With every remaining case assigned to Bob, the owner is told why none is available.
    sign_in(client, "owner")
    with service.store.transaction() as session:
        rest = [a.id for a in candidates(session, pid, user_id=owner["id"])]
    client.request(
        "PUT",
        f"/api/projects/{pid}/assignments",
        {
            "task": "annotate",
            "membership_id": membership["id"],
            "targets": [{"asset_id": identifier, "previous_id": None} for identifier in rest],
        },
    )
    with pytest.raises(DomainError, match="assigned to someone else or have a draft"):
        service.batch_annotations.start(pid, BatchAnnotateRequest(limit=2), owner["id"])


def test_named_targets_match_structures_as_imports_do(http, client):
    pid = client.post("/api/projects", {"name": "Abdomen"})["id"]
    store = http.app.state.services.store
    with store.transaction() as session:
        project, _ = imported_labels(session.get(Project, pid), {1: "kidney_left", 2: "spleen"})
        session.update(project)
    names = [label.name for label in project.labels]
    # No model is offered, so a name treated as new would be refused rather than duplicated.
    resolved, ids = resolve_labels(store, pid, ["kidney_left", "Kidney-Left", " SPLEEN "], None)
    assert ids == [project.labels[names.index("Kidney left")].id, project.labels[-1].id]
    assert resolved.labels == project.labels
    with pytest.raises(DomainError, match="promptable annotation model"):
        resolve_labels(store, pid, ["kidney"], None)


def document(*keys):
    return TrackDocument(
        tracks=[
            ObjectTrack(
                id="t1",
                label_id=1,
                keyframes=[
                    PolygonKeyframe(frame=frame, points=points, outside=outside)
                    for frame, points, outside in keys
                ],
            )
        ]
    )


def test_moving_a_track_end_changes_only_the_frames_it_reveals():
    wide = [2, 2, 30, 2, 30, 30, 2, 30]
    before = document((0, SQUARE, False), (10, SQUARE, True))
    assert changed_frames(before, document((0, SQUARE, False), (20, SQUARE, True)), 30) == set(
        range(10, 20)
    )
    # The hidden end marker's own geometry is never drawn.
    assert changed_frames(before, document((0, SQUARE, False), (10, wide, True)), 30) == set()
    # Interpolating towards a shape differs from holding until the track ends.
    moving = document((0, SQUARE, False), (10, wide, False))
    assert changed_frames(moving, document((0, SQUARE, False), (10, wide, True)), 30) == set(
        range(1, 30)
    )


def drawn(track, frame):
    """What training and previews render: hold a shape unless the next keyframe is visible."""
    if track is None:
        return None
    key = next((k for k in reversed(track.keyframes) if k.frame <= frame), None)
    if key is None or key.outside:
        return None
    following = next((k for k in track.keyframes if k.frame > frame), None)
    points = key.points
    if key.frame != frame and following is not None and not following.outside:
        fraction = (frame - key.frame) / (following.frame - key.frame)
        points = [a + fraction * (b - a) for a, b in zip(points, following.points, strict=True)]
    return track.label_id, tuple(points)


def test_changed_frames_never_miss_a_visible_difference():
    rng = random.Random(7)
    shapes = [SQUARE, [2, 2, 30, 2, 30, 30, 2, 30], [5, 5, 9, 5, 9, 9, 5, 9]]

    def sample(identifier, count):
        frames = sorted(rng.sample(range(count), rng.randint(1, min(5, count))))
        keys = [
            PolygonKeyframe(frame=f, points=rng.choice(shapes), outside=rng.random() < 0.35)
            for f in frames
        ]
        if all(key.outside for key in keys):
            keys[0] = keys[0].model_copy(update={"outside": False})
        return ObjectTrack(id=identifier, label_id=rng.choice([1, 2]), keyframes=keys)

    for _ in range(1000):
        count = rng.randint(3, 14)
        before = TrackDocument(tracks=[sample(i, count) for i in "ab" if rng.random() < 0.8])
        after = TrackDocument(
            tracks=[
                track if rng.random() < 0.3 else sample(track.id, count)
                for track in before.tracks
                if rng.random() < 0.9
            ]
        )
        old = {track.id: track for track in before.tracks}
        new = {track.id: track for track in after.tracks}
        visible = {
            frame
            for frame in range(count)
            for identifier in old.keys() | new.keys()
            if drawn(old.get(identifier), frame) != drawn(new.get(identifier), frame)
        }
        assert visible <= changed_frames(before, after, count)


def test_extending_a_track_keeps_the_accepted_range(http, client):
    pid = new_project(client)["id"]
    video = video_asset(http.app.state.services, pid, "clip.mp4")
    review = f"/api/videos/{video.id}/review"
    client.post(review, {"base_revision": 0, "document": track(3)})
    first = client.get(f"/api/projects/{pid}/review-units")[0]
    assert first["scope"] == {"kind": "frames", "start": 0, "stop": 3}
    accepted = client.post(
        f"/api/review-units/{first['id']}/decision",
        {"base_revision": first["revision"], "verdict": "accepted"},
    )
    client.post(review, {"base_revision": 1, "document": track(5)})
    units = client.get(f"/api/projects/{pid}/review-units")
    assert units[0] == first and len(units) == 2
    assert units[1]["scope"] == {"kind": "frames", "start": 3, "stop": 5}
    assert client.get(f"/api/projects/{pid}/decisions") == [accepted]


def region_upload(http, asset, revision, region):
    return http.post(
        f"/api/assets/{asset['id']}/region-submissions",
        data={
            "metadata": json.dumps(
                {"base_revision": revision, "covered_labels": [0, 1, 2], "regions": [region]}
            )
        },
        files={"mask": ("mask.bin", np.ones((12, 16), dtype=np.uint8).tobytes())},
    )


def test_region_submission_rechecks_the_role_after_upload(http, client, monkeypatch):
    pid = new_project(client)["id"]
    asset = image(http, pid, "a.png")
    user, _ = member(client, pid, "annotator", "annotator")
    sign_in(client, "annotator")
    assert (
        region_upload(http, asset, 0, {"x": 1, "y": 1, "width": 4, "height": 4}).status_code == 201
    )
    service = http.app.state.services
    original = UploadFile.read

    async def read(self, size=-1):
        content = await original(self, size)
        # A manager removes the annotator role while the mask is still arriving.
        service.auth.add_member(pid, user["id"], [Role.REVIEWER])
        return content

    monkeypatch.setattr(UploadFile, "read", read)
    late = region_upload(http, asset, 1, {"x": 8, "y": 5, "width": 4, "height": 4})
    assert late.status_code == 403, late.text
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 1


def test_reordered_coverage_does_not_reset_an_accepted_region(http, client):
    pid = new_project(client)["id"]
    asset = image(http, pid, "a.png")
    body = {
        "base_revision": 0,
        "regions": [{"x": 1, "y": 1, "width": 4, "height": 4}],
        "covered_labels": [0, 1, 2],
        "mask": np.ones((12, 16), dtype=np.uint8).tolist(),
    }
    client.post(f"/api/assets/{asset['id']}/review", body)
    unit = client.get(f"/api/projects/{pid}/review-units")[0]
    accepted = client.post(
        f"/api/review-units/{unit['id']}/decision",
        {"base_revision": unit["revision"], "verdict": "accepted"},
    )
    client.post(
        f"/api/assets/{asset['id']}/review",
        {**body, "base_revision": 1, "covered_labels": [0, 2, 1]},
    )
    assert client.get(f"/api/projects/{pid}/review-units") == [unit]
    assert client.get(f"/api/projects/{pid}/decisions") == [accepted]
