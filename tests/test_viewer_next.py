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

"""A viewer's next sample: the order of My Work and Reviews, per viewer, for one account."""

import io
import json
import subprocess
from importlib.resources import files

import numpy as np
import pytest
import test_desktop_sessions
import test_videos
from PIL import Image
from slide_fixture import LZW, picture, pyramid, write_slide
from volume_fixture import reference_mask, small_project

from monailabel.core.models import User
from monailabel.server.slides import service as slide_service
from monailabel.server.work_queue import places, waiting

clip = test_videos.clip
runtime = test_desktop_sessions.runtime
launch = test_desktop_sessions.launch

PASSWORD = "test-password-1234"
NOTHING = "No more samples are waiting for you in this project."
POLYGON = [1, 1, 20, 1, 20, 20, 1, 20]


def member(client, project_id, name, *roles):
    user = client.post("/api/auth/users", {"username": name, "password": PASSWORD})
    membership = client.request(
        "PUT", f"/api/projects/{project_id}/members", {"user_id": user["id"], "roles": roles}
    )
    return user, membership


def sign_in(http, name):
    response = http.post("/api/auth/login", json={"username": name, "password": PASSWORD})
    assert response.status_code == 200, response.text


def require_other_reviewer(client, project_id):
    prefix = f"/api/projects/{project_id}"
    client.request(
        "PUT",
        prefix + "/review-policy",
        {"different_reviewer_required": True, "base_version": client.get(prefix)["version"]},
    )


def assign(client, project_id, membership, task, *sources):
    return client.request(
        "PUT",
        f"/api/projects/{project_id}/assignments",
        {
            "membership_id": membership["id"],
            "task": task,
            "targets": [{"asset_id": source["id"], "previous_id": None} for source in sources],
        },
    )


def submit(client, asset, revision=0):
    mask = reference_mask(asset["id"])
    return client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": revision, "covered_labels": [0, 1, 2], "mask": mask},
    )


def decide(client, annotation, verdict):
    return client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": verdict})


def track(identifier, start, stop):
    frames = [{"frame": n, "points": POLYGON} for n in range(start, stop)]
    return {
        "id": identifier,
        "label_id": 1,
        "keyframes": [*frames, {"frame": stop, "points": POLYGON, "outside": True}],
    }


def upcoming(http, project_id, viewer, mode, **params):
    response = http.get(
        f"/api/projects/{project_id}/next-sample",
        params={"viewer": viewer, "mode": mode, **params},
    )
    assert response.status_code == 200, response.text
    return response.json()


def key(item):
    return item["asset_id"], item["unit"]["id"] if item["unit"] else None


def walk(http, project_id, viewer, mode):
    """Everything the route offers, by asking for what follows each answer in turn."""
    seen, current = [], {}
    while True:
        item = upcoming(http, project_id, viewer, mode, **current)["next"]
        if item is None or key(item) in map(key, seen):
            return seen
        seen.append(item)
        current = {"current": item["asset_id"]}
        if item["unit"]:
            current["current_unit"] = item["unit"]["id"]


def ids(items):
    return [item["asset_id"] for item in items]


@pytest.fixture
def mixed(client, http, seeded, clip):
    """The generated volumes with a 2D image and a video in the same project."""
    setup, volumes = seeded
    project_id = setup["project_id"]
    content = io.BytesIO()
    Image.fromarray(np.zeros((12, 16, 3), dtype=np.uint8)).save(content, format="PNG")
    image = http.post(
        f"/api/projects/{project_id}/assets/upload",
        params={"name": "tissue.png", "group_id": "tissue-1"},
        content=content.getvalue(),
    )
    assert image.status_code == 201, image.text
    video = http.post(
        f"/api/projects/{project_id}/videos/upload",
        params={"name": "clip.mp4", "group_id": "procedure-1"},
        content=clip,
    )
    assert video.status_code == 201, video.text
    return project_id, volumes, image.json(), video.json()


def test_assigned_work_comes_first_then_unassigned_work_in_dataset_order(
    http, client, seeded, monkeypatch
):
    # The launch job is followed to its answer; preparing the OHIF build is not under test.
    monkeypatch.setattr("monailabel.viewers.ohif.OhifManager.ensure", lambda *args: None)
    setup, volumes = seeded
    project_id = setup["project_id"]
    _, ann = member(client, project_id, "ann", "annotator")
    _, bob = member(client, project_id, "bob", "annotator")
    assign(client, project_id, ann, "annotate", volumes[5], volumes[2])
    assign(client, project_id, bob, "annotate", volumes[7])
    sign_in(http, "ann")
    first = upcoming(http, project_id, "slicer", "annotation")
    assert first["message"] is None and first["remaining"] == len(volumes) - 2
    assert first["next"] == {
        "asset_id": volumes[5]["id"],
        "kind": "volume3d",
        "name": volumes[5]["name"],
        "revision": 0,
        "task": "annotate",
        "status": "unannotated",
        "assigned": True,
        "annotation_id": None,
        "unit": None,
        "same_sample": False,
        # A running Slicer loads the sample itself.
        "open": None,
    }
    items = walk(http, project_id, "slicer", "annotation")
    # Another annotator's assignment is theirs. Evaluation-only samples need labels too.
    rest = [v["id"] for i, v in enumerate(volumes) if i not in {2, 5, 7}]
    assert ids(items) == [volumes[5]["id"], volumes[2]["id"], *rest]
    assert {v["split"] for v in volumes if v["id"] in rest} >= {"train", "validation"}
    assert [item["assigned"] for item in items] == [True, True] + [False] * len(rest)
    # The open sample is never the answer, and the last one wraps to the first.
    after = upcoming(http, project_id, "slicer", "annotation", current=volumes[5]["id"])
    assert after["next"]["asset_id"] == volumes[2]["id"]
    assert after["remaining"] == len(volumes) - 3
    wrapped = upcoming(http, project_id, "slicer", "annotation", current=rest[-1])
    assert wrapped["next"]["asset_id"] == volumes[5]["id"]
    # OHIF opens the same volumes through the page's own launch call.
    ohif = walk(http, project_id, "ohif", "annotation")
    assert ids(ohif) == ids(items)
    assert ohif[0]["open"] == {
        "method": "POST",
        "path": f"/api/assets/{volumes[5]['id']}/viewer?name=ohif&mode=annotation",
        "body": None,
    }
    assert client.wait(client.post(ohif[0]["open"]["path"])["id"])["url"].startswith("/ohif/")


def test_a_submitted_sample_is_followed_by_the_work_after_it(http, client, seeded):
    setup, volumes = seeded
    project_id = setup["project_id"]
    _, ann = member(client, project_id, "ann", "annotator")
    _, bob = member(client, project_id, "bob", "annotator")
    assign(client, project_id, ann, "annotate", volumes[5], volumes[2], volumes[9])
    assign(client, project_id, bob, "annotate", volumes[7])
    sign_in(http, "ann")
    first, second, third = volumes[5], volumes[2], volumes[9]
    rest = [v for i, v in enumerate(volumes) if i not in {2, 5, 7, 9}]
    waits = len(rest) + 3

    def after(volume, **unit):
        answer = upcoming(http, project_id, "slicer", "annotation", current=volume["id"], **unit)
        item = answer["next"]
        return item["asset_id"], item["assigned"], answer["remaining"]

    # Next sample on the first assignment, then Submit and next on the second: the third
    # assignment follows, not the one that was skipped.
    assert after(first) == (second["id"], True, waits - 2)
    # A unit names a region or frame range under review. Sent with a whole sample it
    # changes nothing: the open sample is still passed over.
    assert after(first, current_unit="region") == after(first)
    submit(client, second)
    assert after(second) == (third["id"], True, waits - 2)
    # After the last assignment comes unassigned work, in Datasets order.
    submit(client, third)
    assert after(third) == (rest[0]["id"], False, waits - 3)
    submit(client, rest[0])
    assert after(rest[0]) == (rest[1]["id"], False, waits - 4)
    # Next sample there moves on too; this one returns after the skipped assignment.
    assert after(rest[1]) == (rest[2]["id"], False, waits - 5)
    # A colleague's assignment is never offered and still has its place in Datasets.
    assert volumes.index(rest[5]) == 8
    assert after(volumes[7]) == (rest[5]["id"], False, waits - 4)
    for done, then in zip(rest[2:], rest[3:], strict=False):
        submit(client, done)
        assert after(done)[0] == then["id"]
    # After the last sample of Datasets the queue wraps around to what was skipped:
    # assigned work before unassigned work.
    submit(client, rest[-1])
    assert after(rest[-1]) == (first["id"], True, 1)
    submit(client, first)
    assert after(first) == (rest[1]["id"], False, 0)
    submit(client, rest[1])
    assert upcoming(http, project_id, "slicer", "annotation", current=rest[1]["id"]) == {
        "viewer": "slicer",
        "mode": "annotation",
        "remaining": 0,
        "message": NOTHING,
        "next": None,
    }


def test_a_decided_revision_is_followed_by_the_work_after_it(http, client, seeded):
    setup, volumes = seeded
    project_id = setup["project_id"]
    _, rev = member(client, project_id, "rev", "reviewer")
    saved = {volume["id"]: submit(client, volume) for volume in volumes[:6]}
    assign(client, project_id, rev, "review", volumes[3], volumes[1])
    sign_in(http, "rev")
    order = [volumes[n] for n in (3, 1, 0, 2, 4, 5)]
    assert ids(walk(http, project_id, "slicer", "review")) == [v["id"] for v in order]

    def after(volume, **unit):
        answer = upcoming(http, project_id, "slicer", "review", current=volume["id"], **unit)
        item = answer["next"]
        return item["asset_id"], item["assigned"], answer["remaining"]

    def decided(volume, verdict="accepted"):
        decide(client, saved[volume["id"]], verdict)
        return after(volume)

    # Next sample on the first assignment, then Good and next on the second: unassigned
    # work in Reviews order follows, not the assignment that was skipped.
    assert after(order[0]) == (order[1]["id"], True, 4)
    assert after(order[0], current_unit="region") == after(order[0])
    assert decided(order[1]) == (order[2]["id"], False, 4)
    # A revision that is returned for changes keeps its place as well.
    assert decided(order[2], "changes_requested") == (order[3]["id"], False, 3)
    assert after(order[3]) == (order[4]["id"], False, 2)
    assert decided(order[4]) == (order[5]["id"], False, 2)
    # After the last one in Reviews the queue wraps around to what was skipped.
    assert decided(order[5]) == (order[0]["id"], True, 1)
    assert decided(order[0]) == (order[3]["id"], False, 0)
    decide(client, saved[order[3]["id"]], "accepted")
    done = upcoming(http, project_id, "slicer", "review", current=order[3]["id"])
    assert done["next"] is None and done["message"] == NOTHING
    # A sample with nothing submitted has no place in Reviews: the queue starts at its top.
    sign_in(http, "owner")
    for volume in (volumes[6], volumes[10]):
        submit(client, volume)
    sign_in(http, "rev")
    assert after(volumes[8]) == (volumes[6]["id"], False, 1)
    assert after(volumes[6]) == (volumes[10]["id"], False, 0)


def test_each_viewer_is_offered_only_what_it_opens(http, client, mixed):
    project_id, volumes, image, video = mixed
    volume_ids = {v["id"] for v in volumes}
    for viewer in ("slicer", "ohif"):
        assert set(ids(walk(http, project_id, viewer, "annotation"))) == volume_ids
    (pathology,) = walk(http, project_id, "qupath", "annotation")
    assert pathology["asset_id"] == image["id"] and pathology["kind"] == "image2d"
    assert pathology["open"] is None
    (clip,) = walk(http, project_id, "cvat", "annotation")
    assert clip["asset_id"] == video["id"] and clip["kind"] == "video"
    # CVAT opens one video per editor: the page's launch call, at the revision offered.
    assert clip["open"] == {
        "method": "POST",
        "path": f"/api/videos/{video['id']}/editor",
        "body": {"base_revision": 0, "mode": "annotation"},
    }
    # With its only sample open, a viewer has nothing to move on to.
    done = upcoming(http, project_id, "cvat", "annotation", current=video["id"])
    assert done == {
        "viewer": "cvat",
        "mode": "annotation",
        "remaining": 0,
        "message": NOTHING,
        "next": None,
    }
    assert upcoming(http, project_id, "qupath", "review")["message"] == NOTHING


def test_review_moves_through_regions_and_frame_ranges(http, client, mixed):
    project_id, volumes, image, video = mixed
    whole = submit(client, volumes[3])
    draft = np.ones((12, 16), dtype=np.uint8).tolist()
    for revision, region in enumerate(
        [{"x": 1, "y": 1, "width": 4, "height": 4}, {"x": 8, "y": 5, "width": 4, "height": 4}]
    ):
        client.post(
            f"/api/assets/{image['id']}/review",
            {
                "base_revision": revision,
                "regions": [region],
                "covered_labels": [0, 1, 2],
                "mask": draft,
            },
        )
    document = {"tracks": [track("first", 0, 2)]}
    client.post(f"/api/videos/{video['id']}/review", {"base_revision": 0, "document": document})
    document["tracks"].append(track("second", 3, 5))
    client.post(f"/api/videos/{video['id']}/review", {"base_revision": 1, "document": document})
    units = client.get(f"/api/projects/{project_id}/review-units")
    regions = [u for u in units if u["asset_id"] == image["id"]]
    ranges = [u for u in units if u["asset_id"] == video["id"]]
    assert len(regions) == len(ranges) == 2

    (volume,) = walk(http, project_id, "slicer", "review")
    assert volume["asset_id"] == volumes[3]["id"] and volume["annotation_id"] == whole["id"]
    assert volume["task"] == "review" and volume["status"] == "pending" and not volume["unit"]

    offered = walk(http, project_id, "qupath", "review")
    assert [key(item) for item in offered] == [(image["id"], unit["id"]) for unit in regions]
    assert offered[0]["unit"] == {
        "id": regions[0]["id"],
        "name": "Region 1",
        "revision": regions[0]["revision"],
        "scope": regions[0]["scope"],
    }
    assert offered[0]["annotation_id"] == regions[0]["annotation_id"]

    frames = walk(http, project_id, "cvat", "review")
    assert [key(item) for item in frames] == [(video["id"], unit["id"]) for unit in ranges]
    assert frames[1]["unit"]["scope"] == {"kind": "frames", "start": 3, "stop": 5}
    assert frames[1]["open"]["body"] == {"base_revision": 2, "mode": "review"}
    # The other range of the open video is next, and is marked as the same sample.
    second = upcoming(
        http, project_id, "cvat", "review", current=video["id"], current_unit=ranges[0]["id"]
    )
    assert second["next"]["unit"]["id"] == ranges[1]["id"] and second["next"]["same_sample"]
    assert second["remaining"] == 0
    # Without a range the whole open video is passed over.
    assert upcoming(http, project_id, "cvat", "review", current=video["id"])["next"] is None
    # A decided range is no longer offered.
    client.post(
        f"/api/review-units/{ranges[0]['id']}/decision",
        {"base_revision": ranges[0]["revision"], "verdict": "accepted"},
    )
    (left,) = walk(http, project_id, "cvat", "review")
    assert left["unit"]["id"] == ranges[1]["id"]

    # Two more images wait: one assigned, so first in the queue, and one after the regions.
    def another(name, group):
        content = io.BytesIO()
        Image.fromarray(np.zeros((12, 16, 3), dtype=np.uint8)).save(content, format="PNG")
        added = http.post(
            f"/api/projects/{project_id}/assets/upload",
            params={"name": name, "group_id": group},
            content=content.getvalue(),
        ).json()
        saved = client.post(
            f"/api/assets/{added['id']}/review",
            {"base_revision": 0, "covered_labels": [0, 1, 2], "mask": draft},
        )
        return added, saved

    other, _ = another("other.png", "tissue-2")
    later, whole = another("later.png", "tissue-3")
    owner = client.get(f"/api/projects/{project_id}/members")[0]
    assign(client, project_id, owner, "review", other)
    assert upcoming(http, project_id, "qupath", "review")["next"]["asset_id"] == other["id"]

    def after(asset, unit=None):
        current = {"current": asset["id"]} | ({"current_unit": unit["id"]} if unit else {})
        item = upcoming(http, project_id, "qupath", "review", **current)["next"]
        return key(item), item["same_sample"], item["assigned"]

    def accepted(unit):
        client.post(
            f"/api/review-units/{unit['id']}/decision",
            {"base_revision": unit["revision"], "verdict": "accepted"},
        )
        return after(image, unit)

    first, second = regions
    assert after(other) == ((image["id"], first["id"]), False, False)
    assert after(image, first) == ((image["id"], second["id"]), True, False)
    # After a decision the rest of the open sample comes first, here the region that
    # was skipped.
    assert accepted(second) == ((image["id"], first["id"]), True, False)
    # With nothing left of it the queue goes on to the work after the sample, not back
    # to the assignment at its top, and wraps around to that after the last one.
    assert accepted(first) == ((later["id"], None), False, False)
    decide(client, whole, "accepted")
    assert after(later) == ((other["id"], None), False, True)


def test_review_offers_only_revisions_the_account_may_decide(http, client, seeded):
    setup, volumes = seeded
    project_id = setup["project_id"]
    require_other_reviewer(client, project_id)
    _, ann = member(client, project_id, "ann", "annotator", "reviewer")
    _, rev = member(client, project_id, "rev", "reviewer")
    _, other = member(client, project_id, "other", "reviewer")
    sign_in(http, "ann")
    own = submit(client, volumes[0])
    sign_in(http, "owner")
    theirs = [submit(client, volume) for volume in volumes[1:5]]
    assign(client, project_id, rev, "review", volumes[3])
    assign(client, project_id, other, "review", volumes[2])

    sign_in(http, "ann")
    # The account's own submission is left for another reviewer.
    assert ids(walk(http, project_id, "slicer", "review")) == [
        volumes[1]["id"],
        volumes[4]["id"],
    ]
    sign_in(http, "rev")
    items = walk(http, project_id, "slicer", "review")
    # Its assignment first; the revision assigned to another reviewer is not offered.
    assert ids(items) == [volumes[3]["id"], volumes[0]["id"], volumes[1]["id"], volumes[4]["id"]]
    assert [item["assigned"] for item in items] == [True, False, False, False]
    assert items[1]["annotation_id"] == own["id"]
    decide(client, theirs[2], "accepted")
    decide(client, own, "changes_requested")
    assert ids(walk(http, project_id, "slicer", "review")) == [volumes[1]["id"], volumes[4]["id"]]
    # A sample that needs changes returns to annotation; an accepted one does not.
    sign_in(http, "ann")
    again = upcoming(http, project_id, "slicer", "annotation")["next"]
    assert again["asset_id"] == volumes[0]["id"] and again["status"] == "changes_requested"
    assert again["revision"] == 1 and again["annotation_id"] == own["id"]
    offered = ids(walk(http, project_id, "slicer", "annotation"))
    assert not {volume["id"] for volume in volumes[1:5]} & set(offered)


def test_annotation_leaves_out_samples_that_are_in_use(http, client, seeded):
    setup, volumes = seeded
    project_id = setup["project_id"]
    prefix = f"/api/projects/{project_id}"
    _, ann = member(client, project_id, "ann", "annotator")
    _, bob = member(client, project_id, "bob", "annotator")
    owner = next(
        m for m in client.get(prefix + "/members") if m["id"] not in {ann["id"], bob["id"]}
    )
    pool = [v for v in volumes if v["split"] != "validation"]
    reading, edited = pool[0], pool[1]
    client.post(
        prefix + "/pairs",
        {"asset_id": reading["id"], "base_revision": 0, "members": [owner["id"], bob["id"]]},
    )
    assign(client, project_id, ann, "annotate", reading)
    sign_in(http, "bob")
    slot = f"/api/assets/{edited['id']}/mask-draft?mode=annotation"
    saved = http.post(
        slot + "&base_revision=0",
        content=np.zeros(edited["spatial_shape"], dtype=np.uint8).tobytes(),
        headers={"X-Draft-Version": "new", "X-Draft-Owner": client.get(slot)["user_id"]},
    )
    assert saved.is_success, saved.text
    # The draft's owner still sees the sample; nobody else is sent to it.
    assert edited["id"] in ids(walk(http, project_id, "slicer", "annotation"))
    sign_in(http, "ann")
    body = {
        "task": "prepare",
        "options": {"model_ids": [setup["baseline_id"]], "label_ids": [1], "limit": 1},
    }
    plan = client.post(prefix + "/agents/preview", body)
    job = client.post(prefix + "/agents/run", {"request": body, "fingerprint": plan["fingerprint"]})
    (generated,) = client.wait(job["id"])["asset_ids"]
    (proposal,) = client.get(prefix + "/agents")["generated"]
    offered = ids(walk(http, project_id, "slicer", "annotation"))
    # Open independent readings, another account's saved edits, and a generated mask
    # that waits in My Work each keep a sample out of the queue.
    assert not {reading["id"], edited["id"], generated} & set(offered)
    assert len(offered) == len(volumes) - 3
    # Once the generated mask is turned down the sample is ordinary work again.
    client.post(f"/api/proposals/{proposal}/reject")
    assert generated in ids(walk(http, project_id, "slicer", "annotation"))


def page_state(http, client, project_id, user_id):
    """What the web page loads for the signed-in account before it draws My Work."""
    prefix = f"/api/projects/{project_id}"
    permissions = client.get(prefix + "/permissions")
    manager = "manager" in permissions["roles"]
    return {
        "project": client.get(prefix),
        "user": {"id": user_id},
        "roles": permissions["roles"],
        "own": permissions["own_submissions"],
        "assets": client.get(prefix + "/assets"),
        "videos": client.get(prefix + "/videos"),
        "jobs": client.get(prefix + "/jobs"),
        "decisions": client.get(prefix + "/decisions"),
        "reviewUnits": client.get(prefix + "/review-units"),
        "assignments": client.get(prefix + "/assignments"),
        "drafts": client.get(prefix + "/drafts"),
        "pairs": client.get(prefix + "/pairs"),
        "members": client.get(prefix + "/members") if manager else [],
        "agents": client.get(prefix + "/agents")
        if manager or "annotator" in permissions["roles"]
        else None,
    }


PAGE = """
import { readFileSync } from "node:fs";
const [, , root, input] = process.argv;
const load = (name) => import(new URL(name, root).href);
const { workQueue } = await load("work.js");
const { reviewIndex, reviewItems, reviewStatus, pendingReviews } = await load(
  "review-items.js",
);
const { ownSubmission } = await load("review-controls.js");
const { samples } = await load("workspace-lists.js");
const data = JSON.parse(readFileSync(input, "utf8"));
const state = {
  ...data,
  ...reviewIndex(data.reviewUnits, data.decisions),
  ownSubmissions: new Set(data.own),
};
const latest = (a) => state.decisionsByAnnotation.get(a.annotation_id);
const statusOf = (a) => reviewStatus(state, a, latest);
const row = (a) => [a.source_id || a.id, a.unit_id || null];
console.log(
  JSON.stringify({
    ready: workQueue(state, statusOf).map(({ item, asset }) => [item.task, ...row(asset)]),
    annotate: samples(state)
      .filter((a) => ["unannotated", "changes_requested"].includes(statusOf(a)))
      .map(row),
    review: pendingReviews(state, statusOf)
      .filter((a) => !ownSubmission(state, a))
      .map(row),
    listed: {
      annotate: samples(state).map(row),
      review: reviewItems(state).map(row),
    },
  }),
);
"""


def test_the_server_order_agrees_with_the_page(http, client, mixed, tmp_path, page_node):
    project_id, volumes, image, video = mixed
    prefix = f"/api/projects/{project_id}"
    require_other_reviewer(client, project_id)
    owner = http.app.state.services.store.list(User)[0]
    ann_user, ann = member(client, project_id, "ann", "annotator", "reviewer")
    rev_user, rev = member(client, project_id, "rev", "reviewer")
    lead_user, lead = member(client, project_id, "lead", "manager")
    # A review assigned before its reviewer submitted the sample alone counts as absent.
    assign(client, project_id, ann, "review", volumes[6])
    sign_in(http, "ann")
    submit(client, volumes[0])
    submit(client, volumes[6])
    sign_in(http, "owner")
    needs_changes = submit(client, volumes[1])
    for volume in (volumes[4], volumes[8]):
        submit(client, volume)
    sign_in(http, "lead")
    decide(client, needs_changes, "changes_requested")
    sign_in(http, "owner")
    draft = np.ones((12, 16), dtype=np.uint8).tolist()
    for revision, region in enumerate(
        [{"x": 1, "y": 1, "width": 4, "height": 4}, {"x": 8, "y": 5, "width": 4, "height": 4}]
    ):
        client.post(
            f"/api/assets/{image['id']}/review",
            {
                "base_revision": revision,
                "regions": [region],
                "covered_labels": [0, 1, 2],
                "mask": draft,
            },
        )
    document = {"tracks": [track("first", 0, 2), track("second", 3, 5)]}
    client.post(f"/api/videos/{video['id']}/review", {"base_revision": 0, "document": document})
    # Assignments in an order that differs from the Datasets and Reviews pages.
    assign(client, project_id, ann, "annotate", volumes[9], volumes[1], volumes[3])
    assign(client, project_id, lead, "annotate", volumes[10])
    assign(client, project_id, rev, "review", video, volumes[8], volumes[0])
    assign(client, project_id, ann, "review", image, volumes[4])
    assign(client, project_id, lead, "review", volumes[2])

    script = tmp_path / "page.mjs"
    script.write_text(PAGE)
    static = files("monailabel.server") / "static"
    everyone = {
        "annotate": {
            item["asset_id"]
            for item in client.get(prefix + "/assignments")
            if item["task"] == "annotate"
        },
        "review": {
            item["asset_id"]
            for item in client.get(prefix + "/assignments")
            if item["task"] == "review"
        },
    }
    compared = kept = 0
    for name, user_id, tasks in (
        ("owner", owner.id, ("annotate", "review")),
        ("ann", ann_user["id"], ("annotate", "review")),
        ("rev", rev_user["id"], ("review",)),
        ("lead", lead_user["id"], ("annotate", "review")),
    ):
        sign_in(http, name)
        state = tmp_path / f"{name}.json"
        state.write_text(json.dumps(page_state(http, client, project_id, user_id)))
        result = subprocess.run(
            [page_node, str(script), f"file://{static}/", str(state)],
            check=True,
            capture_output=True,
            text=True,
        )
        page = json.loads(result.stdout)
        for task in tasks:
            with http.app.state.services.store.reading() as session:
                rows = waiting(session, project_id, user_id, task)
                every = places(session, project_id, user_id, task)
            mine = [list(row.key) for row in rows if row.assigned]
            # "Ready for me" on the page is the assigned part, in the same order.
            assert mine == [row[1:] for row in page["ready"] if row[0] == task], (name, task)
            # Unassigned work follows the Datasets page, or the Reviews page.
            assert [list(row.key) for row in rows if not row.assigned] == [
                row for row in page[task] if row[0] not in everyone[task]
            ], (name, task)
            # Work that does not wait keeps its place: behind the account's assignments,
            # everything that Datasets or Reviews lists, in the page's order.
            own = {row.source.id for row in every if row.assigned}
            assert [list(row.key) for row in every if not row.assigned] == [
                row for row in page["listed"][task] if row[0] not in own
            ], (name, task)
            compared += len(rows)
            kept += len(every) - len(rows)
    # The scenario exercises both parts for every account, and work that does not wait.
    assert compared > 20 and kept > 20


def test_next_sample_is_refused_without_the_role_for_the_mode(http, client, seeded):
    setup, volumes = seeded
    project_id = setup["project_id"]
    path = f"/api/projects/{project_id}/next-sample"
    annotation = {"viewer": "slicer", "mode": "annotation"}
    review = {"viewer": "slicer", "mode": "review"}
    submit(client, volumes[0])
    _, ann = member(client, project_id, "ann", "annotator")
    rev_user, _ = member(client, project_id, "rev", "reviewer")
    client.post("/api/auth/users", {"username": "stranger", "password": PASSWORD})
    other = client.post("/api/projects", {"name": "Elsewhere"})

    sign_in(http, "ann")
    assert http.get(path, params=annotation).status_code == 200
    assert http.get(path, params=review).status_code == 403
    # A project the account does not belong to answers nothing, whatever is asked.
    elsewhere = f"/api/projects/{other['id']}/next-sample"
    assert http.get(elsewhere, params=annotation).status_code == 403
    for bad in (
        {"viewer": "paint", "mode": "annotation"},
        {"viewer": "slicer", "mode": "edit"},
        {"viewer": "slicer"},
        annotation | {"current": "x" * 65},
    ):
        assert http.get(path, params=bad).status_code == 422
    sign_in(http, "rev")
    assert http.get(path, params=review).json()["next"]["asset_id"] == volumes[0]["id"]
    assert http.get(path, params=annotation).status_code == 403
    sign_in(http, "stranger")
    for params in (annotation, review):
        assert http.get(path, params=params).status_code == 403

    # A viewer that is already open asks with the credential it was started with.
    viewers = {}
    for name in ("ann", "rev"):
        sign_in(http, name)
        viewers[name] = {"Authorization": f"Bearer {http.cookies.get('monailabel_session')}"}
    sign_in(http, "owner")
    assert http.get(path, params=annotation, headers=viewers["ann"]).status_code == 200
    assert http.get(path, params=review, headers=viewers["rev"]).status_code == 200
    # Removing the member, or disabling the account, ends what it is told.
    assert http.delete(f"/api/projects/{project_id}/members/{ann['id']}").is_success
    assert http.get(path, params=annotation, headers=viewers["ann"]).status_code == 403
    assert http.put(f"/api/auth/users/{rev_user['id']}", json={"active": False}).is_success
    assert http.get(path, params=review, headers=viewers["rev"]).status_code in {401, 403}
    http.cookies.clear()
    assert http.get(path, params=annotation).status_code == 401


def test_a_sample_of_another_project_is_not_revealed_as_the_open_one(http, client, seeded):
    setup, volumes = seeded
    project_id = setup["project_id"]
    other = small_project(client)
    foreign = client.get(f"/api/projects/{other['project_id']}/assets")[0]
    member(client, project_id, "ann", "annotator")
    sign_in(http, "ann")
    assert http.get(f"/api/assets/{foreign['id']}").status_code == 403
    plain = upcoming(http, project_id, "slicer", "annotation")
    # An identifier from elsewhere matches nothing here: the answer is the same as without it.
    assert upcoming(http, project_id, "slicer", "annotation", current=foreign["id"]) == plain
    assert (
        upcoming(http, project_id, "slicer", "annotation", current="missing", current_unit="none")
        == plain
    )
    # A deleted sample has no place any more: the queue starts at its top.
    sign_in(http, "owner")
    gone = {"current": volumes[4]["id"]}
    following = upcoming(http, project_id, "slicer", "annotation", **gone)["next"]
    assert following["asset_id"] == volumes[5]["id"]
    assert http.delete(f"/api/assets/{volumes[4]['id']}").status_code == 200
    top = upcoming(http, project_id, "slicer", "annotation")
    assert upcoming(http, project_id, "slicer", "annotation", **gone) == top
    assert top["next"]["asset_id"] == volumes[0]["id"]


def test_a_native_viewer_checks_a_sample_before_loading_it(http, client, mixed):
    project_id, volumes, image, video = mixed
    submitted = submit(client, volumes[0])
    member(client, project_id, "ann", "annotator")
    member(client, project_id, "rev", "reviewer")
    client.post("/api/auth/users", {"username": "stranger", "password": PASSWORD})

    def check(asset, mode):
        return http.post(f"/api/assets/{asset['id']}/viewer-session", json={"mode": mode})

    sign_in(http, "ann")
    # No browser desktop holds this credential: nothing is recorded.
    assert check(volumes[1], "annotation").json() == {
        "asset_id": volumes[1]["id"],
        "mode": "annotation",
        "desktop_id": None,
    }
    assert check(image, "annotation").status_code == 200
    assert check(volumes[0], "review").status_code == 403
    assert check(volumes[1], "edit").status_code == 422
    # A video is not a sample of Slicer or QuPath.
    assert check(video, "annotation").status_code == 404
    sign_in(http, "rev")
    assert check(volumes[0], "review").json()["asset_id"] == submitted["asset_id"]
    nothing = check(volumes[1], "review")
    assert nothing.status_code == 422
    assert nothing.json()["detail"] == "Submit an annotation before opening it for review."
    sign_in(http, "stranger")
    assert check(volumes[1], "annotation").status_code == 403
    http.cookies.clear()
    assert check(volumes[1], "annotation").status_code == 401


def test_a_whole_slide_is_checked_like_any_other_sample(http, client, tmp_path, monkeypatch):
    # Let a picture of a few thousand pixels count as too large to decode whole.
    monkeypatch.setattr(slide_service, "MAX_IMAGE_PIXELS", 5000)
    project = client.post("/api/projects", {"name": "Slides"})
    path = tmp_path / "slide.tif"
    write_slide(path, pyramid(picture(150, 200), 3, tile=32, compression=LZW))
    slide = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "slide.tif", "group_id": "patient-1"},
        content=path.read_bytes(),
    ).json()
    assert slide["slide"]
    route = f"/api/assets/{slide['id']}/viewer-session"
    assert http.post(route, json={"mode": "annotation"}).json()["desktop_id"] is None
    # Nothing of the slide is submitted yet, so there is nothing to review.
    assert http.post(route, json={"mode": "review"}).status_code == 422
    offered = upcoming(http, project["id"], "qupath", "annotation")["next"]
    assert offered["asset_id"] == slide["id"] and offered["open"] is None


def test_a_browser_desktop_follows_its_viewer_to_another_sample(
    http, client, mixed, runtime, tmp_path
):
    project_id, volumes, image, _ = mixed
    submit(client, volumes[2])
    identifier = launch(client, volumes[0])
    bridge = {"Authorization": f"Bearer {runtime.calls[-1][2]['token']}"}

    def move(asset, mode="annotation", headers=bridge):
        return http.post(
            f"/api/assets/{asset['id']}/viewer-session", json={"mode": mode}, headers=headers
        )

    def shown():
        return http.get(f"/api/desktops/{identifier}").json()["name"]

    assert shown() == volumes[0]["name"]
    moved = move(volumes[1])
    assert moved.status_code == 200, moved.text
    assert moved.json() == {
        "asset_id": volumes[1]["id"],
        "mode": "annotation",
        "desktop_id": identifier,
    }
    assert shown() == volumes[1]["name"] and len(runtime.calls) == 1
    # The desktop is found again from the sample it shows now, not the first one.
    assert launch(client, volumes[1]) == identifier
    assert launch(client, volumes[0]) != identifier

    # A desktop keeps the mode, the viewer and the project it was opened with.
    review = move(volumes[2], "review")
    assert review.status_code == 409
    assert review.json()["detail"] == (
        "This desktop was opened for annotation. Open the sample from the web page to review it."
    )
    kind = move(image)
    assert kind.status_code == 422
    assert kind.json()["detail"] == "Use Slicer for volumes or QuPath for 2D pathology images."
    other = small_project(client)
    foreign = client.get(f"/api/projects/{other['project_id']}/assets")[0]
    elsewhere = move(foreign)
    assert elsewhere.status_code == 409
    assert elsewhere.json()["detail"] == (
        "This desktop shows samples of another project. Open the sample from the web page."
    )
    assert move({"id": "missing"}).status_code == 404
    assert shown() == volumes[1]["name"]
    # The page's own session is no desktop's credential and moves nothing.
    assert move(volumes[3], headers={}).json()["desktop_id"] is None
    assert shown() == volumes[1]["name"]

    # Ending the desktop revokes its viewer's credential.
    assert http.delete(f"/api/desktops/{identifier}").status_code == 204
    assert move(volumes[3]).status_code == 401


def test_the_api_reference_describes_both_routes(http):
    paths = http.get("/openapi.json").json()["paths"]
    following = paths["/api/projects/{project_id}/next-sample"]["get"]
    assert [p["name"] for p in following["parameters"]] == [
        "project_id",
        "viewer",
        "mode",
        "current",
        "current_unit",
    ]
    assert "My Work and Reviews" in following["description"]
    checking = paths["/api/assets/{asset_id}/viewer-session"]["post"]
    assert "before it does" in checking["description"]
    assert checking["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ViewerSession"
    )
