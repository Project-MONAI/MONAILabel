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

"""What a reviewer reads in a viewer beside a submitted mask.

Pins of one sample, what a revision changed, structure coverage and a model's mask. All of
it is for looking at: nothing read here is saved, submitted or trained on.
"""

import json
import subprocess
import threading
from datetime import UTC, datetime
from importlib.resources import files

import numpy as np
import pytest
import test_image_regions
import test_slide_regions
import test_videos
from model_fixture import gaussian_checkpoint
from test_review_units import region_submit
from test_viewer_next import member, sign_in, track
from volume_fixture import reference_mask

from monailabel.core.errors import DomainError
from monailabel.core.models import (
    Annotation,
    Asset,
    ImageRegion,
    Job,
    ModelRecord,
    Proposal,
    SliceScope,
    User,
)
from monailabel.server import review_aids
from monailabel.server.annotation import COMPARISONS, trim_comparisons
from monailabel.server.auth import ANNOTATION_JOBS
from monailabel.server.batch_annotation import candidates, generated_masks
from monailabel.server.jobs import INTERACTIVE_JOBS
from monailabel.server.mask_changes import (
    PLACES,
    image_changes,
    model_part,
    structure_sites,
    volume_changes,
)

region_setup = test_image_regions.region_setup
slide_setup = test_slide_regions.setup
clip = test_videos.clip
video = test_videos.video

ROLE = "Your project role does not allow this action."
PRIVATE = "This refinement preview is private."
WHOLE_SLIDE = "Whole slides are read by region. Select a region instead of using the whole image."
BUSY = "Another mask check is running. Try again shortly."
REGION = {"x": 2, "y": 1, "width": 8, "height": 6}


def refused(response, status, detail):
    assert response.status_code == status, response.text
    assert response.json()["detail"] == detail


def reference(client, asset):
    mask = reference_mask(asset["id"])
    return np.asarray(mask, dtype=np.uint8)


def save(http, asset, mask, revision, labels=(0, 1, 2), **params):
    response = http.post(
        f"/api/assets/{asset['id']}/review-mask",
        params={"base_revision": revision, "covered_labels": list(labels), **params},
        content=mask.tobytes(),
    )
    assert response.status_code == 201, response.text
    return response.json()


def inspect(http, asset, mask, **answers):
    return http.post(
        f"/api/assets/{asset['id']}/inspections",
        content=mask.tobytes(),
        headers={"X-Edit": json.dumps(answers)},
    )


def stored(http):
    """Every record of the workspace, to show what a request left as it was."""
    with http.app.state.services.store.reading() as db:
        return db.connection.execute("SELECT kind,id,data FROM records ORDER BY kind,id").fetchall()


def insert(http, record):
    with http.app.state.services.store.transaction() as db:
        db.insert(record)
    return record


def propose(http, asset, mask, labels, model, **fields):
    """A model proposal as an annotation job stores it, with a label map chosen here."""
    services = http.app.state.services
    return insert(
        http,
        Proposal(
            project_id=asset["project_id"],
            asset_id=asset["id"],
            base_revision=fields.pop("base_revision", 0),
            model_ids=[model],
            label_ids=labels,
            mask_key=services.artifacts.put_array(mask),
            prompt="",
            **fields,
        ),
    )


def shut_out(client, http, project_id, reads, writes=()):
    """Nobody outside a sample's project reads or starts anything about it."""
    other = client.post("/api/projects", {"name": "Elsewhere"})
    member(client, other["id"], "elsewhere", "manager")
    _, gone = member(client, project_id, "gone", "manager")
    assert http.delete(f"/api/projects/{project_id}/members/{gone['id']}").is_success
    before = stored(http)
    for name in ("elsewhere", "gone"):
        sign_in(http, name)
        for path in reads:
            refused(http.get(path), 403, ROLE)
        for path, body in writes:
            refused(http.post(path, json=body), 403, ROLE)
    http.cookies.clear()
    for path in reads:
        assert http.get(path).status_code == 401, path
    for path, body in writes:
        assert http.post(path, json=body).status_code == 401, path
    sign_in(http, "owner")
    kept = [row for row in stored(http) if row[0] != "LoginSession"]
    assert kept == [row for row in before if row[0] != "LoginSession"]


# --- Where two label maps differ -------------------------------------------------------


def test_volume_changes_count_each_label_and_name_the_changed_slices():
    before = np.zeros((6, 5, 4), dtype=np.uint8)
    before[1:4, 1:4, 1] = 1
    before[0:2, 0:2, 3] = 2
    now = before.copy()
    now[1:4, 1:4, 2] = 1  # Label 1 gains a slice.
    now[1, 1, 1] = 0  # It loses one voxel on another.
    now[0, 0, 3] = 1  # A voxel of label 2 becomes label 1.
    now[5, 4, 0] = 3  # Nobody asked about label 3.
    difference = volume_changes(now, before, [0, 1, 2])
    assert difference.added == {1: 10, 2: 0} and difference.removed == {1: 1, 2: 1}
    assert [(p.label_id, p.index, p.added, p.removed) for p in difference.places] == [
        (1, 1, 0, 1),
        (1, 2, 9, 0),
        (1, 3, 1, 0),
        (2, 3, 0, 1),
    ]
    assert [p.position for p in difference.places] == [[1, 1, 1], [2, 2, 2], [0, 0, 3], [0, 0, 3]]
    assert all(p.axis == 2 and p.bounds is None for p in difference.places)
    assert difference.omitted == 0
    same = volume_changes(now, now, [1, 2])
    assert same.added == {1: 0, 2: 0} and same.removed == {1: 0, 2: 0} and not same.places


def test_a_proposal_for_one_slice_is_compared_on_that_slice_only():
    before = np.zeros((4, 5, 6), dtype=np.uint8)
    now = before.copy()
    now[2, 1:3, 2:4] = 1
    now[3, 0, 0] = 1  # On another plane: the proposal says nothing about it.
    difference = volume_changes(now, before, [1], axis=0, only=2)
    assert difference.added == {1: 4} and difference.removed == {1: 0}
    [place] = difference.places
    assert (place.axis, place.index, place.added) == (0, 2, 4)
    assert place.position[0] == 2 and now[tuple(place.position)] == 1
    assert volume_changes(now, before, [1], axis=0).added == {1: 5}


def test_image_changes_name_each_connected_area_where_it_lies():
    before = np.zeros((12, 16), dtype=np.uint8)
    before[1:3, 1:4] = 1
    now = before.copy()
    now[1:3, 4:6] = 1  # Label 1 grows to the right.
    now[1, 1] = 0  # It loses a corner, away from where it grew.
    now[8:10, 10:13] = 2
    now[10, 13] = 2  # Touches the block above at a corner: one area.
    difference = image_changes(now, before, [1, 2])
    assert difference.added == {1: 4, 2: 7} and difference.removed == {1: 1, 2: 0}
    assert [(p.label_id, p.added, p.removed, p.position, p.bounds) for p in difference.places] == [
        (1, 0, 1, [1, 1], [[1, 1], [1, 1]]),
        (1, 4, 0, [1, 4], [[1, 4], [2, 5]]),
        (2, 7, 0, [9, 11], [[8, 10], [10, 13]]),
    ]
    assert all(p.axis is None and p.index is None for p in difference.places)
    # Only inside a footprint, as for a proposal that covers one region of the image.
    within = np.zeros((12, 16), dtype=bool)
    within[8:12, 8:16] = True
    inside = image_changes(now, before, [1, 2], within)
    assert inside.added == {1: 0, 2: 7} and inside.places == difference.places[2:]
    # A region's own label map reports its places where they lie in the image.
    cut = image_changes(now[8:12, 8:16], before[8:12, 8:16], [1, 2], origin=(8, 8))
    assert cut.places == difference.places[2:]


def test_only_the_largest_changes_are_listed_and_the_rest_counted():
    before = np.zeros((3, 3, PLACES + 50), dtype=np.uint8)
    now = before.copy()
    now[0, 0, :] = 1
    now[1, :, -10:] = 1  # The last ten slices change the most.
    difference = volume_changes(now, before, [1])
    assert difference.added == {1: PLACES + 50 + 30} and difference.omitted == 50
    assert [p.index for p in difference.places] == [
        *range(PLACES - 10),
        *range(PLACES + 40, PLACES + 50),
    ]
    flat_before = np.zeros((64, 64), dtype=np.uint8)
    flat = flat_before.copy()
    flat[::2, ::2] = 1  # 1024 separate pixels.
    flat[10:13, 10:13] = 1
    flat[21:61:2, 1:21:2] = 2  # 200 more, of another label.
    areas = image_changes(flat, flat_before, [1, 2])
    assert len(areas.places) == PLACES and areas.omitted == 1024 - 4 + 1 + 200 - PLACES
    assert areas.added == {1: 1024 - 4 + 9, 2: 200}
    assert [10, 10] in [p.bounds[0] for p in areas.places if p.added > 1]
    positions = [p.position for p in areas.places]
    assert positions == sorted(positions)


def test_a_structure_is_located_inside_itself_on_its_largest_slice():
    mask = np.zeros((9, 9, 5), dtype=np.uint8)
    mask[2:4, 2:4, 1] = 1
    mask[1:8, 1:8, 3] = 1
    mask[2:7, 2:7, 3] = 0  # A ring: its centre is not part of it.
    mask[0, 0, 0] = 2
    sites = structure_sites(mask, [1, 2, 3])
    count, position = sites[1]
    assert count == 4 + 24 and position[2] == 3 and mask[tuple(position)] == 1
    assert sites[2] == (1, [0, 0, 0]) and sites[3] == (0, None)
    flat = structure_sites(mask[..., 3], [1, 2])
    assert flat[1][0] == 24 and mask[..., 3][tuple(flat[1][1])] == 1 and flat[2] == (0, None)


def test_only_what_the_model_wrote_is_kept_from_a_proposal():
    mask = np.zeros((4, 6, 3), dtype=np.uint8)
    mask[:, :3] = 1
    mask[:, 3:] = 2
    only = model_part(mask, [0, 2])
    assert np.array_equal(only, np.where(mask == 2, 2, 0)) and only.dtype == np.uint8
    plane = model_part(mask, [2], plane=(2, 1))
    assert not plane[..., 0].any() and not plane[..., 2].any()
    assert np.array_equal(plane[..., 1], only[..., 1])
    footprint = np.array([[True, False], [True, True]])
    part = model_part(mask[..., 0], [1, 2], within=((slice(1, 3), slice(2, 4)), footprint))
    expected = np.zeros((4, 6), dtype=np.uint8)
    expected[1, 2], expected[2, 2], expected[2, 3] = 1, 1, 2
    assert np.array_equal(part, expected)
    assert np.array_equal(mask[:, :3], np.ones((4, 3, 3)))  # The proposal itself is untouched.


# --- Pins of one sample ----------------------------------------------------------------


def pin(http, path, position, revision=0, message="Check this edge.", **fields):
    body = {"base_revision": revision, "position": position, "message": message, **fields}
    return http.post(path + "/pins", json=body)


def test_a_viewer_lists_the_open_pins_of_its_sample(client, http, seeded):
    setup, assets = seeded
    project_id = setup["project_id"]
    asset, other = assets[0], assets[1]
    path = f"/api/assets/{asset['id']}"
    member(client, project_id, "ann", "annotator")
    member(client, project_id, "ann2", "annotator")
    member(client, project_id, "rev", "reviewer")
    assert client.get(path + "/pins") == []
    sign_in(http, "ann")
    first = pin(http, path, [1, 2, 3], label_id=1, help_requested=True).json()
    second = pin(http, path, [4, 5, 6], message="Is this B?").json()
    pin(http, f"/api/assets/{other['id']}", [0, 0, 0])
    listed = client.get(path + "/pins")
    assert [item["id"] for item in listed] == [first["id"], second["id"]]
    assert listed[0] == first | {"author": "ann", "can_resolve": True, "current": True}
    assert (listed[0]["position"], listed[0]["label_id"]) == ([1, 2, 3], 1)
    assert listed[0]["help_requested"] and not listed[1]["help_requested"]
    # Another annotator reads the pins and may not resolve them; a reviewer may.
    sign_in(http, "ann2")
    assert [item["can_resolve"] for item in client.get(path + "/pins")] == [False, False]
    resolve = f"/api/projects/{project_id}/pins/{second['id']}/resolve-pin"
    refused(http.post(resolve), 403, "Only the author or a project reviewer can resolve this pin.")
    sign_in(http, "rev")
    assert [item["can_resolve"] for item in client.get(path + "/pins")] == [True, True]
    assert http.post(resolve).is_success
    # A resolved pin leaves the list unless it is asked for, and cannot be resolved again.
    assert [item["id"] for item in client.get(path + "/pins")] == [first["id"]]
    everything = client.get(path + "/pins?resolved=true")
    assert [item["id"] for item in everything] == [first["id"], second["id"]]
    assert everything[1]["resolved_by"] and not everything[1]["can_resolve"]
    refused(http.post(resolve), 409, "The note is already resolved.")
    # A pin made on an earlier revision says so.
    sign_in(http, "owner")
    save(http, asset, reference(client, asset), 0)
    assert [item["current"] for item in client.get(path + "/pins")] == [False]
    refused(
        pin(http, path, [1, 2, 3]), 409, "The source revision changed. Reload before commenting."
    )
    fresh = pin(http, path, [1, 2, 3], revision=1).json()
    assert [(i["id"], i["current"]) for i in client.get(path + "/pins")] == [
        (first["id"], False),
        (fresh["id"], True),
    ]


def test_pins_are_listed_for_a_video(client, http, video):
    path = f"/api/videos/{video['id']}"
    assert client.get(path + "/pins") == []
    made = pin(http, path, [10, 20, 3], label_id=1).json()
    [listed] = client.get(path + "/pins")
    assert listed == made | {"author": "owner", "can_resolve": True, "current": True}
    assert listed["asset_id"] == video["id"] and listed["position"] == [10, 20, 3]
    document = {"tracks": [track("first", 0, 2)]}
    client.post(f"/api/videos/{video['id']}/review", {"base_revision": 0, "document": document})
    assert [item["current"] for item in client.get(path + "/pins")] == [False]
    client.post(f"/api/projects/{video['project_id']}/pins/{made['id']}/resolve-pin")
    assert client.get(path + "/pins") == []
    assert len(client.get(path + "/pins?resolved=true")) == 1
    shut_out(client, http, video["project_id"], [path + "/pins"])


def test_a_whole_slide_is_pinned_by_its_full_resolution_row_and_column(client, http, slide_setup):
    project, slide, _, _ = slide_setup
    path = f"/api/assets/{slide['id']}"
    assert slide["spatial_shape"] == [150, 200]
    refused(pin(http, path, [150, 0]), 422, "Choose a location on the source grid.")
    made = pin(http, path, [149, 199], label_id=1)
    assert made.status_code == 200, made.text
    [listed] = client.get(path + "/pins")
    assert listed["position"] == [149, 199] and listed["current"] and listed["can_resolve"]
    # A slide's revision goes up with each submitted region.
    assert test_slide_regions.submit(http, slide).status_code == 201
    assert [item["current"] for item in client.get(path + "/pins")] == [False]
    refused(pin(http, path, [1, 1]), 409, "The source revision changed. Reload before commenting.")
    assert pin(http, path, [1, 1], revision=1).is_success
    # A pin needs no pixels. What reads a whole label map still refuses a slide.
    for route in ("/coverage", "/model-masks"):
        response = http.get(path + route)
        refused(response, 422, WHOLE_SLIDE)
        assert response.json()["code"] == "slide_region_required"
    response = http.post(path + "/model-masks", json={"model_id": "m", "base_revision": 1})
    refused(response, 422, WHOLE_SLIDE)
    shut_out(client, http, project["id"], [path + "/pins"])


# --- What a revision changed -----------------------------------------------------------


@pytest.fixture
def revised(client, http, seeded):
    """A generated volume submitted twice. The second revision adds, removes and relabels."""
    setup, assets = seeded
    asset = assets[0]
    first = reference(client, asset)
    assert not first[0:3, 0:4].any() and np.count_nonzero(first[..., 19] == 2) == 51
    second = first.copy()
    second[0:3, 0:4, 2] = 1  # Region A appears on an empty slice.
    second[..., 5][second[..., 5] == 1] = 0  # It leaves the slice it started on.
    second[..., 19][second[..., 19] == 2] = 1  # Region B is relabelled as A on its last one.
    second[0:2, 0:2, 12] = 2
    one = save(http, asset, first, 0)
    two = save(http, asset, second, 1)
    return setup, asset, (one, first), (two, second)


def test_a_reviewer_reads_what_a_revision_changed(client, http, revised):
    setup, asset, (one, first), (two, second) = revised
    before = stored(http)
    changes = client.get(f"/api/annotations/{two['id']}/changes")
    earlier = f"/api/annotations/{one['id']}/mask.bin"
    assert changes["annotation_id"] == two["id"] and changes["revision"] == 2
    assert changes["against"] == {
        "kind": "annotation",
        "annotation_id": one["id"],
        "revision": 1,
        "mask": earlier,
    }
    assert changes["unit"] == "voxels" and changes["omitted"] == 0
    assert changes["labels"] == [
        {"label_id": 1, "name": "Region A", "added": 63, "removed": 87},
        {"label_id": 2, "name": "Region B", "added": 4, "removed": 51},
    ]
    assert [(p["label_id"], p["index"], p["added"], p["removed"]) for p in changes["places"]] == [
        (1, 2, 12, 0),
        (1, 5, 0, 87),
        (2, 12, 4, 0),
        (1, 19, 51, 0),
        (2, 19, 0, 51),
    ]
    for place in changes["places"]:
        where, label = tuple(place["position"]), place["label_id"]
        assert place["axis"] == 2 and where[2] == place["index"]
        assert first[where] != second[where] and label in (first[where], second[where])
    # The earlier revision is read as it was saved, to show beside the current one.
    assert http.get(earlier).content == first.tobytes()
    # The first submission has nothing before it.
    initial = client.get(f"/api/annotations/{one['id']}/changes")
    assert initial["against"] is None and initial["labels"] == [] and initial["places"] == []
    assert initial["unit"] == "voxels" and initial["revision"] == 1
    # Any other revision of the sample can be named, in either direction.
    back = client.get(f"/api/annotations/{one['id']}/changes?against={two['id']}")
    assert back["against"]["revision"] == 2
    assert [(c["added"], c["removed"]) for c in back["labels"]] == [(87, 63), (51, 4)]
    three = save(http, asset, first, 2)
    assert client.get(f"/api/annotations/{three['id']}/changes")["against"]["revision"] == 2
    same = client.get(f"/api/annotations/{three['id']}/changes?against={one['id']}")
    assert same["against"]["revision"] == 1 and same["places"] == []
    assert [(c["added"], c["removed"]) for c in same["labels"]] == [(0, 0), (0, 0)]
    # Reading changed nothing but the third submission.
    after = [row for row in stored(http) if row[1] != three["id"] and row[0] != "Asset"]
    assert after == [row for row in before if row[0] != "Asset"]


def test_changes_are_refused_for_another_sample_and_outside_the_project(client, http, revised):
    setup, asset, (one, _), (two, _) = revised
    other = save(http, seeded_asset(client, setup, 1), reference(client, asset), 0)
    path = f"/api/annotations/{two['id']}/changes"
    same_sample = "Choose another revision of the same sample."
    refused(http.get(path, params={"against": other["id"]}), 422, same_sample)
    refused(http.get(path, params={"against": "unknown"}), 422, same_sample)
    refused(http.get(path, params={"against": two["id"]}), 422, same_sample)
    refused(
        http.get(path, params={"against": one["id"], "against_proposal": "p"}),
        422,
        "Compare with one earlier revision or one model mask at a time.",
    )
    refused(
        http.get("/api/annotations/unknown/changes"), 404, "Annotation 'unknown' was not found."
    )
    # An identifier from another project is refused like an unknown one.
    elsewhere = client.post(
        "/api/projects", {"name": "Second", "labels": [{"id": 0, "name": "Background"}]}
    )
    foreign = insert(
        http,
        Proposal(
            project_id=elsewhere["id"],
            asset_id="another",
            base_revision=0,
            model_ids=[],
            label_ids=[1],
            mask_key=two["mask_key"],
            prompt="",
        ),
    )
    model_mask = "Choose a model mask of the same sample."
    refused(http.get(path, params={"against_proposal": foreign.id}), 422, model_mask)
    refused(http.get(path, params={"against_proposal": "unknown"}), 422, model_mask)
    shut_out(client, http, setup["project_id"], [path, path + f"?against={one['id']}"])


def seeded_asset(client, setup, number):
    return client.get(f"/api/projects/{setup['project_id']}/assets")[number]


def test_a_mask_check_waits_its_turn(client, http, revised):
    setup, asset, _, (two, _) = revised
    held = [review_aids._checks.acquire(timeout=1) for _ in range(2)]
    try:
        assert all(held)
        for path in (
            f"/api/annotations/{two['id']}/changes",
            f"/api/assets/{asset['id']}/coverage",
        ):
            refused(http.get(path), 429, BUSY)
    finally:
        for _ in held:
            review_aids._checks.release()
    assert http.get(f"/api/annotations/{two['id']}/changes").status_code == 200


def test_changes_of_an_image_are_listed_as_areas(client, http, region_setup):
    project, asset, _, _ = region_setup
    first = np.zeros((12, 16), dtype=np.uint8)
    first[2:5, 3:7] = 1
    second = first.copy()
    second[2:5, 7:9] = 1
    second[2, 3] = 0
    second[9:11, 12:15] = 2
    one = save(http, asset, first, 0)
    two = save(http, asset, second, 1)
    changes = client.get(f"/api/annotations/{two['id']}/changes")
    assert changes["unit"] == "pixels" and changes["against"]["annotation_id"] == one["id"]
    assert changes["labels"] == [
        {"label_id": 1, "name": "Nuclei", "added": 6, "removed": 1},
        {"label_id": 2, "name": "Tissue", "added": 6, "removed": 0},
    ]
    assert changes["places"] == [
        {"label_id": 1, "added": 0, "removed": 1, "position": [2, 3], "bounds": [[2, 3], [2, 3]]},
        {"label_id": 1, "added": 6, "removed": 0, "position": [3, 7], "bounds": [[2, 7], [4, 8]]},
        {
            "label_id": 2,
            "added": 6,
            "removed": 0,
            "position": [9, 13],
            "bounds": [[9, 12], [10, 14]],
        },
    ]


# --- What a revision of a region changed -----------------------------------------------


@pytest.fixture
def regions(client, http, region_setup):
    """One region of an image, submitted twice."""
    project, asset, model, _ = region_setup
    first = np.zeros((12, 16), dtype=np.uint8)
    first[2:5, 3:7] = 1
    second = first.copy()
    second[2:5, 7:9] = 1
    second[2, 3] = 0
    second[5, 3:5] = 2
    one = region_submit(client, asset, 0, [REGION], first)
    two = region_submit(client, asset, 1, [REGION], second)
    [unit] = client.get(f"/api/projects/{project['id']}/review-units")
    assert unit["revision"] == 2
    return project, asset, unit, (one, first), (two, second)


def cut(mask, region=REGION):
    rows = slice(region["y"], region["y"] + region["height"])
    return mask[rows, region["x"] : region["x"] + region["width"]]


def test_a_reviewer_reads_what_a_revision_of_a_region_changed(client, http, regions):
    project, asset, unit, (one, first), (two, second) = regions
    path = f"/api/review-units/{unit['id']}"
    before = stored(http)
    changes = client.get(path + "/changes?base_revision=2")
    earlier = path + "/revisions/1/region-mask"
    assert changes["unit_id"] == unit["id"] and changes["revision"] == 2
    assert changes["against"] == {
        "kind": "unit",
        "unit_id": unit["id"],
        "revision": 1,
        "mask": earlier,
    }
    assert changes["unit"] == "pixels" and changes["omitted"] == 0
    assert changes["labels"] == [
        {"label_id": 1, "name": "Nuclei", "added": 6, "removed": 1},
        {"label_id": 2, "name": "Tissue", "added": 2, "removed": 0},
    ]
    # Places lie where they are in the image, not in the region.
    assert changes["places"] == [
        {"label_id": 1, "added": 0, "removed": 1, "position": [2, 3], "bounds": [[2, 3], [2, 3]]},
        {"label_id": 1, "added": 6, "removed": 0, "position": [3, 7], "bounds": [[2, 7], [4, 8]]},
        {"label_id": 2, "added": 2, "removed": 0, "position": [5, 3], "bounds": [[5, 3], [5, 4]]},
    ]
    # Either revision's label map has the size of the region.
    assert http.get(earlier).content == cut(first).tobytes()
    assert http.get(path + "/revisions/2/region-mask").content == cut(second).tobytes()
    assert http.get(path + "/region-mask?base_revision=2").content == cut(second).tobytes()
    assert http.get(earlier).headers["cache-control"] == "no-store"
    refused(
        http.get(path + "/revisions/3/region-mask"),
        404,
        "Review item revision '3' was not found.",
    )
    assert http.get(path + "/revisions/0/region-mask").status_code == 422
    # The revision that was opened must still be the current one.
    stale = "This review item changed. Reopen its current revision."
    refused(http.get(path + "/changes?base_revision=1"), 409, stale)
    assert http.get(path + "/changes").status_code == 422
    # The whole image's own summary agrees, for a viewer that holds the annotation.
    whole = client.get(f"/api/annotations/{two['id']}/changes")
    assert whole["places"] == changes["places"] and whole["labels"] == changes["labels"]
    assert stored(http) == before
    shut_out(
        client,
        http,
        project["id"],
        [path + "/changes?base_revision=2", earlier, f"/api/assets/{asset['id']}/coverage"],
    )


def test_changes_of_an_irregular_region_stay_inside_its_outline(client, http, region_setup):
    project, asset, _, _ = region_setup
    # The left half of the rectangle; another region lies in the right half of it.
    outline = REGION | {"runs": [[row * 8, row * 8 + 4] for row in range(6)]}
    beside = {"x": 6, "y": 1, "width": 4, "height": 6}
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[2:4, 2:5] = 1
    region_submit(client, asset, 0, [outline], mask)
    mask[1:7, 6:10] = 2
    region_submit(client, asset, 1, [beside], mask)
    mask[4, 2:4] = 1
    region_submit(client, asset, 2, [outline], mask)
    units = client.get(f"/api/projects/{project['id']}/review-units")
    unit = next(u for u in units if u["scope"]["region"]["runs"])
    assert unit["revision"] == 2
    path = f"/api/review-units/{unit['id']}"
    changes = client.get(path + "/changes?base_revision=2")
    # What the neighbour submitted in between is not a change of this region.
    assert changes["labels"] == [
        {"label_id": 1, "name": "Nuclei", "added": 2, "removed": 0},
        {"label_id": 2, "name": "Tissue", "added": 0, "removed": 0},
    ]
    assert changes["places"] == [
        {"label_id": 1, "added": 2, "removed": 0, "position": [4, 2], "bounds": [[4, 2], [4, 3]]}
    ]
    shown = np.frombuffer(http.get(path + "/revisions/2/region-mask").content, dtype=np.uint8)
    assert set(np.unique(shown)) == {0, 1} and np.count_nonzero(shown) == 8


def test_the_first_revision_of_a_region_has_nothing_before_it(client, http, region_setup):
    project, asset, _, _ = region_setup
    mask = np.ones((12, 16), dtype=np.uint8)
    region_submit(client, asset, 0, [REGION], mask)
    [unit] = client.get(f"/api/projects/{project['id']}/review-units")
    changes = client.get(f"/api/review-units/{unit['id']}/changes?base_revision=1")
    assert changes["against"] is None and changes["labels"] == [] and changes["places"] == []
    assert changes["unit"] == "pixels" and changes["revision"] == 1


def test_changes_of_a_slide_region_use_its_own_label_maps(client, http, slide_setup):
    project, slide, _, _ = slide_setup
    region = test_slide_regions.REGION
    first = test_slide_regions.local_mask()
    second = first.copy()
    second[30:34, 40:50] = 2
    second[4, 6] = 0
    assert test_slide_regions.submit(http, slide, mask=first).status_code == 201
    saved = test_slide_regions.submit(http, slide, mask=second, revision=1, labels=(0, 1, 2))
    assert saved.status_code == 201, saved.text
    [unit] = client.get(f"/api/projects/{project['id']}/review-units")
    path = f"/api/review-units/{unit['id']}"
    changes = client.get(path + "/changes?base_revision=2")
    assert changes["labels"] == [
        {"label_id": 1, "name": "Nuclei", "added": 0, "removed": 1},
        {"label_id": 2, "name": "Stroma", "added": 40, "removed": 0},
    ]
    top, left = region["y"], region["x"]
    assert [(p["label_id"], p["bounds"]) for p in changes["places"]] == [
        (1, [[top + 4, left + 6], [top + 4, left + 6]]),
        (2, [[top + 30, left + 40], [top + 33, left + 49]]),
    ]
    assert http.get(changes["against"]["mask"]).content == first.tobytes()
    # A model's proposal for the region is read at the size of the region, without the rest.
    proposed = second.copy()
    proposed[10:12, 10:12] = 1
    proposal = propose(
        http, slide, proposed, [1], "model", base_revision=2, image_region=ImageRegion(**region)
    )
    part = http.get(f"/api/proposals/{proposal.id}/model-mask.bin").content
    assert part == np.where(proposed == 1, 1, 0).astype(np.uint8).tobytes()
    shut_out(
        client,
        http,
        project["id"],
        [path + "/changes?base_revision=2", f"/api/proposals/{proposal.id}/model-mask.bin"],
    )


def test_a_frame_range_has_no_label_map_to_compare(client, http, video):
    document = {"tracks": [track("first", 0, 2)]}
    client.post(f"/api/videos/{video['id']}/review", {"base_revision": 0, "document": document})
    [unit] = client.get(f"/api/projects/{video['project_id']}/review-units")
    path = f"/api/review-units/{unit['id']}"
    refused(
        http.get(path + "/changes?base_revision=1"),
        422,
        "Only image regions have a label map to compare.",
    )
    refused(
        http.get(path + "/revisions/1/region-mask"), 422, "Only image regions have a label map."
    )


# --- Structure coverage ----------------------------------------------------------------


def test_structure_coverage_reads_the_submitted_revision(client, http, seeded):
    setup, assets = seeded
    asset = assets[0]
    path = f"/api/assets/{asset['id']}/coverage"
    a = {"label_id": 1, "name": "Region A", "color": "#32d6bb"}
    b = {"label_id": 2, "name": "Region B", "color": "#f6ad55"}
    nothing = {"state": "uninspected", "count": 0, "position": None}
    assert client.get(path) == {
        "asset_id": asset["id"],
        "revision": 0,
        "annotation_id": None,
        "recordable": True,
        "structures": [a | nothing, b | nothing],
    }
    mask = reference(client, asset)
    # The answers of the web form, recorded through its route.
    recorded = inspect(http, asset, mask, base_revision=0, present=[1], uncertain=[2])
    assert recorded.status_code == 201, recorded.text
    before = stored(http)
    read = client.get(path)
    assert read["revision"] == 1 and read["annotation_id"] == recorded.json()["id"]
    first, second = read["structures"]
    assert first | {"position": None} == a | {"state": "present", "count": 4023, "position": None}
    assert second | {"position": None} == b | {
        "state": "uncertain",
        "count": 1817,
        "position": None,
    }
    # The place to jump to lies in the structure, on the slice that holds most of it.
    assert first["position"][2] == 11 and mask[tuple(first["position"])] == 1
    assert second["position"][2] == 12 and mask[tuple(second["position"])] == 2
    assert stored(http) == before
    # A confirmed absence.
    without = np.where(mask == 2, 0, mask).astype(np.uint8)
    assert inspect(http, asset, without, base_revision=1, present=[1], absent=[2]).is_success
    assert client.get(path)["structures"][1] == b | {
        "state": "absent",
        "count": 0,
        "position": None,
    }
    # A submission that covers Region A only leaves B uninspected, with what it holds.
    save(http, asset, mask, 2, labels=(0, 1))
    left = client.get(path)["structures"][1]
    assert (left["state"], left["count"]) == ("uninspected", 1817) and left["position"]
    # Recording stays under the form's rules.
    wrong = inspect(http, asset, mask, base_revision=3, present=[1], absent=[2])
    refused(
        wrong,
        409,
        '"Region B" is marked absent, but the mask contains it. '
        "Recheck which labels are present or absent.",
    )
    missing = inspect(http, asset, without, base_revision=3, present=[1, 2])
    refused(
        missing,
        409,
        '"Region B" is marked present, but the mask has none of it. '
        "Recheck which labels are present or absent.",
    )
    stale = inspect(http, asset, mask, base_revision=2, present=[1, 2])
    assert stale.status_code == 409
    assert client.get(path)["revision"] == 3


def test_coverage_says_when_answers_cannot_be_recorded(client, http, seeded, regions):
    setup, assets = seeded
    project_id = setup["project_id"]
    asset = assets[1]
    path = f"/api/assets/{asset['id']}/coverage"
    assert client.get(path)["recordable"]
    _, first = member(client, project_id, "reader1", "annotator")
    _, second = member(client, project_id, "reader2", "annotator")
    pair = client.post(
        f"/api/projects/{project_id}/pairs",
        {"members": [first["id"], second["id"]], "base_revision": 0, "asset_id": asset["id"]},
    )
    # Two readers are working independently: the form is closed for this sample.
    assert not client.get(path)["recordable"]
    client.post(f"/api/projects/{project_id}/pairs/{pair['id']}/cancel-pair")
    assert client.get(path)["recordable"]
    # A sample submitted as regions is reviewed one region at a time.
    _, image, _, _, (_, mask) = regions
    read = client.get(f"/api/assets/{image['id']}/coverage")
    assert not read["recordable"]
    assert [(s["state"], s["count"]) for s in read["structures"]] == [
        ("present", 17),
        ("present", 2),
    ]
    assert all(mask[tuple(s["position"])] == s["label_id"] for s in read["structures"])


def test_coverage_is_refused_outside_the_project(client, http, seeded):
    setup, assets = seeded
    path = f"/api/assets/{assets[0]['id']}"
    refused(http.get("/api/assets/unknown/coverage"), 404, "Asset 'unknown' was not found.")
    shut_out(
        client,
        http,
        setup["project_id"],
        [path + "/coverage", path + "/pins", path + "/model-masks"],
        [
            (path + "/model-masks", {"model_id": setup["baseline_id"], "base_revision": 0}),
            (path + "/pins", {"base_revision": 0, "position": [1, 1, 1], "message": "Mine."}),
        ],
    )


# --- Compare with the model ------------------------------------------------------------


def test_the_proposal_an_annotation_started_from_is_offered(client, http, seeded):
    setup, assets = seeded
    asset, baseline = assets[0], setup["baseline_id"]
    path = f"/api/assets/{asset['id']}"
    named = {"id": baseline, "name": "Test segmenter"}
    assert client.get(path + "/model-masks") == {
        "asset_id": asset["id"],
        "revision": 0,
        "annotation_id": None,
        "origin": None,
        "predictions": [],
        "models": [named | {"label_ids": [1, 2]}],
    }
    proposal = client.wait(client.post(path + "/annotate", {"label_ids": [1, 2]})["id"])
    proposal = client.get(f"/api/proposals/{proposal['proposal_id']}")
    # A proposal nobody applied is not what an annotation started from.
    assert client.get(path + "/model-masks")["origin"] is None
    applied = client.post(
        path + "/review",
        {"base_revision": 0, "covered_labels": [0, 1, 2], "proposal_id": proposal["id"]},
    )
    origin = client.get(path + "/model-masks")["origin"]
    assert origin == {
        "proposal_id": proposal["id"],
        "models": [named],
        "label_ids": [1, 2],
        "scope": "full",
        "slice": None,
        "region": None,
        "base_revision": 0,
        "created_at": proposal["created_at"],
        "mask": f"/api/proposals/{proposal['id']}/model-mask.bin",
    }
    predicted = http.get(origin["mask"])
    assert predicted.headers["cache-control"] == "no-store"
    assert predicted.content == http.get(f"/api/annotations/{applied['id']}/mask.bin").content
    # The annotator edits and submits again: the model's proposal is still the comparison.
    mask = np.frombuffer(predicted.content, dtype=np.uint8).reshape(asset["spatial_shape"]).copy()
    empty = tuple(np.argwhere(mask == 0)[:12].T)
    mask[empty] = 1
    second = save(http, asset, mask, 1)
    later = client.get(path + "/model-masks")
    assert later["origin"] == origin
    assert (later["revision"], later["annotation_id"]) == (2, second["id"])
    changes = client.get(
        f"/api/annotations/{second['id']}/changes?against_proposal={proposal['id']}"
    )
    assert changes["against"] == origin | {"kind": "proposal"}
    assert changes["labels"] == [
        {"label_id": 1, "name": "Region A", "added": 12, "removed": 0},
        {"label_id": 2, "name": "Region B", "added": 0, "removed": 0},
    ]
    assert sum(place["added"] for place in changes["places"]) == 12
    # A revision restored from before the proposal did not start from it.
    hand = save(http, asset, reference(client, asset), 2)
    assert client.get(path + "/model-masks")["origin"] == origin
    restore = {"annotation_id": applied["id"], "base_revision": 3, "reviewer": "owner"}
    client.post(path + "/restore", restore)
    assert client.get(path + "/model-masks")["origin"] == origin
    fresh = assets[1]
    first = save(http, fresh, reference(client, fresh), 0)
    job = client.post(f"/api/assets/{fresh['id']}/annotate", {"label_ids": [1, 2]})
    other = client.wait(job["id"])["proposal_id"]
    client.post(
        f"/api/assets/{fresh['id']}/review",
        {"base_revision": 1, "covered_labels": [0, 1, 2], "proposal_id": other},
    )
    assert client.get(f"/api/assets/{fresh['id']}/model-masks")["origin"]["proposal_id"] == other
    client.post(
        f"/api/assets/{fresh['id']}/restore",
        {"annotation_id": first["id"], "base_revision": 2, "reviewer": "owner"},
    )
    assert client.get(f"/api/assets/{fresh['id']}/model-masks")["origin"] is None
    assert hand["proposal_id"] is None


def test_a_model_mask_holds_only_what_the_model_wrote(client, http, seeded):
    setup, assets = seeded
    asset, baseline = assets[0], setup["baseline_id"]
    shape = asset["spatial_shape"]
    hand = reference(client, asset)
    hand[hand == 1] = 0  # Region B, drawn by hand.
    save(http, asset, hand, 0)
    # A model then proposes Region A on one slice, on top of what was drawn there.
    assert np.count_nonzero(hand[..., 12] == 2) == 193
    proposed = hand.copy()
    proposed[0:4, 0:4, 12] = 1
    proposed[0:2, 0:2, 9] = 1
    proposal = propose(
        http, asset, proposed, [1], baseline, base_revision=1, slice=SliceScope(axis=2, index=12)
    )
    stored_mask = http.get(f"/api/proposals/{proposal.id}/mask.bin").content
    assert stored_mask == proposed.tobytes()
    part = np.frombuffer(
        http.get(f"/api/proposals/{proposal.id}/model-mask.bin").content, dtype=np.uint8
    ).reshape(shape)
    expected = np.zeros(shape, dtype=np.uint8)
    expected[0:4, 0:4, 12] = 1
    assert np.array_equal(part, expected)
    applied = save(http, asset, proposed, 1, proposal_id=proposal.id)
    origin = client.get(f"/api/assets/{asset['id']}/model-masks")["origin"]
    assert origin["scope"] == "slice" and origin["slice"] == {"axis": 2, "index": 12}
    assert origin["label_ids"] == [1] and origin["base_revision"] == 1
    # The annotator trims the model's slice and draws elsewhere: only the slice is compared.
    edited = proposed.copy()
    edited[0, 0:4, 12] = 0
    edited[10:12, 0:2, 9] = 1
    second = save(http, asset, edited, 2)
    changes = client.get(f"/api/annotations/{second['id']}/changes?against_proposal={proposal.id}")
    assert changes["labels"] == [{"label_id": 1, "name": "Region A", "added": 0, "removed": 4}]
    [place] = changes["places"]
    assert (place["axis"], place["index"], place["removed"]) == (2, 12, 4)
    assert applied["proposal_id"] == proposal.id


def test_a_region_proposal_is_compared_inside_its_region(client, http, region_setup):
    project, asset, model, _ = region_setup
    hand = np.zeros((12, 16), dtype=np.uint8)
    hand[0:2, 0:2] = 1
    save(http, asset, hand, 0)
    region = {"x": 4, "y": 3, "width": 6, "height": 5}
    proposed = hand.copy()
    proposed[4:7, 5:9] = 1
    proposal = propose(
        http, asset, proposed, [1], model["id"], base_revision=1, image_region=region
    )
    part = np.frombuffer(
        http.get(f"/api/proposals/{proposal.id}/model-mask.bin").content, dtype=np.uint8
    ).reshape(12, 16)
    assert np.array_equal(part, np.where(hand == 1, 0, proposed))
    edited = proposed.copy()
    edited[4, 5:9] = 0
    edited[0:2, 0:2] = 0  # Outside the region: not the model's.
    second = save(http, asset, edited, 1)
    changes = client.get(f"/api/annotations/{second['id']}/changes?against_proposal={proposal.id}")
    assert changes["against"]["scope"] == "region" and changes["against"]["region"] == region | {
        "runs": None
    }
    assert changes["labels"] == [{"label_id": 1, "name": "Nuclei", "added": 0, "removed": 4}]
    assert changes["places"] == [
        {"label_id": 1, "added": 0, "removed": 4, "position": [4, 6], "bounds": [[4, 5], [4, 8]]}
    ]


def test_a_private_preview_is_not_shown_to_someone_else(client, http, seeded):
    setup, assets = seeded
    asset = assets[0]
    annotation = save(http, asset, reference(client, asset), 0)
    ann, _ = member(client, setup["project_id"], "ann", "annotator")
    member(client, setup["project_id"], "rev", "reviewer")
    preview = propose(
        http,
        asset,
        reference(client, asset),
        [1],
        setup["baseline_id"],
        base_revision=1,
        editor_owner_id=ann["id"],
    )
    paths = [
        f"/api/proposals/{preview.id}/model-mask.bin",
        f"/api/annotations/{annotation['id']}/changes?against_proposal={preview.id}",
    ]
    sign_in(http, "rev")
    for path in paths:
        refused(http.get(path), 403, PRIVATE)
    listed = client.get(f"/api/assets/{asset['id']}/model-masks")
    assert listed["origin"] is None and listed["predictions"] == []
    sign_in(http, "ann")
    for path in paths:
        assert http.get(path).status_code == 200, path


def test_a_comparison_is_an_explicit_job_and_is_never_applied(client, http, seeded):
    setup, assets = seeded
    project_id, baseline = setup["project_id"], setup["baseline_id"]
    services = http.app.state.services
    # A sample held out for evaluation, already submitted by hand, and one nobody has touched.
    held, untouched = assets[6], assets[9]
    assert (held["split"], untouched["split"]) == ("validation", "pool")
    annotation = save(http, held, reference(client, held), 0)
    path = f"/api/assets/{held['id']}"
    # Region A only, to show that nothing of the saved mask enters the comparison.
    narrow = insert(
        http,
        ModelRecord(
            project_id=project_id,
            name="A only",
            provider="pixel-gaussian",
            label_ids=[0, 1],
            state_key=gaussian_checkpoint(services, (0.1, 0.5)),
        ),
    )
    before = stored(http)
    listed = client.get(path + "/model-masks")
    assert listed["predictions"] == [] and listed["origin"] is None
    assert [(m["name"], m["label_ids"]) for m in listed["models"]] == [
        ("Test segmenter", [1, 2]),
        ("A only", [1]),
    ]
    # Opening the list starts nothing.
    assert stored(http) == before
    response = http.post(path + "/model-masks", json={"model_id": narrow.id, "base_revision": 1})
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "model_comparison" and job["request"] == {
        "asset_id": held["id"],
        "model_id": narrow.id,
        "base_revision": 1,
        "user_id": client.get("/api/auth/me")["id"],
    }
    result = client.wait(job["id"])
    proposal = client.get(f"/api/proposals/{result['proposal_id']}")
    assert proposal["status"] == "comparison" and proposal["editor_owner_id"] is None
    assert (proposal["base_revision"], proposal["label_ids"]) == (1, [1])
    # The run added one job and one stored prediction, and changed nothing else.
    after = stored(http)
    added = {(kind, identifier) for kind, identifier, _ in after} - {
        (kind, identifier) for kind, identifier, _ in before
    }
    assert added == {("Job", job["id"]), ("Proposal", proposal["id"])}
    assert [row for row in after if (row[0], row[1]) not in added] == before
    [prediction] = client.get(path + "/model-masks")["predictions"]
    assert prediction["proposal_id"] == proposal["id"] and prediction["scope"] == "full"
    assert prediction["models"] == [{"id": narrow.id, "name": "A only"}]
    predicted = np.frombuffer(http.get(prediction["mask"]).content, dtype=np.uint8)
    saved = np.frombuffer(http.get(f"/api/annotations/{annotation['id']}/mask.bin").content, "u1")
    assert set(np.unique(predicted)) == {0, 1} and 2 in saved
    assert http.get(f"/api/proposals/{proposal['id']}/mask.bin").content == predicted.tobytes()
    changes = client.get(
        f"/api/annotations/{annotation['id']}/changes?against_proposal={proposal['id']}"
    )
    assert [c["label_id"] for c in changes["labels"]] == [1] and changes["places"]
    # It can be looked at and nothing else: not applied, not edited, not rejected.
    apply = http.post(
        path + "/review",
        json={"base_revision": 1, "covered_labels": [0, 1], "proposal_id": proposal["id"]},
    )
    refused(apply, 409, "Proposal is not pending for this asset.")
    upload = http.post(
        path + "/review-mask",
        params={"base_revision": 1, "covered_labels": [0, 1], "proposal_id": proposal["id"]},
        content=predicted.tobytes(),
    )
    refused(upload, 409, "Proposal is not pending for this asset.")
    refused(
        http.post(f"/api/proposals/{proposal['id']}/start-draft"),
        409,
        "This proposal is no longer current.",
    )
    refused(
        http.post(f"/api/proposals/{proposal['id']}/reject"),
        409,
        "Only pending proposals can be rejected.",
    )
    assert client.get(path)["annotation_id"] == annotation["id"]
    assert client.get(path)["revision"] == 1 and client.get(path)["split"] == "validation"
    # A second run is listed first. Neither holds a sample back from batch work.
    again = http.post(
        f"/api/assets/{untouched['id']}/model-masks",
        json={"model_id": baseline, "base_revision": 0},
    )
    assert again.status_code == 202, again.text
    client.wait(again.json()["id"])
    newer = http.post(path + "/model-masks", json={"model_id": baseline, "base_revision": 1})
    newest = client.wait(newer.json()["id"])["proposal_id"]
    assert [p["proposal_id"] for p in client.get(path + "/model-masks")["predictions"]] == [
        newest,
        proposal["id"],
    ]
    with services.store.reading() as db:
        assert untouched["id"] in {c.id for c in candidates(db, project_id)}
        assert generated_masks(db, project_id, annotation["reviewer"]) == {}
    assert client.get(f"/api/assets/{untouched['id']}")["revision"] == 0


def test_a_comparison_is_refused_before_any_job_starts(client, http, seeded, region_setup):
    setup, assets = seeded
    project_id, baseline = setup["project_id"], setup["baseline_id"]
    asset = assets[0]
    save(http, asset, reference(client, asset), 0)
    path = f"/api/assets/{asset['id']}/model-masks"
    other_project, image, remote, _ = region_setup

    def model(name, provider, labels, **fields):
        record = ModelRecord(
            project_id=fields.pop("project", project_id),
            name=name,
            provider=provider,
            label_ids=labels,
            **fields,
        )
        return insert(http, record).id

    # Each of these is ready to run, so only the reason named below keeps it out.
    trained = http.app.state.services.store.get(ModelRecord, baseline).state_key
    prompted = model("nnInteractive", "nninteractive", [0])
    planar = model(
        "Slice model", "monai-unet", [0, 1], config={"spatial_dims": 2}, state_key=trained
    )
    unrelated = model("Other organ", "pixel-gaussian", [0, 7], state_key=trained)
    volumes = model("Volume model", "nnunet-v2", [0, 1], project=other_project["id"])
    archived = model("Retired", "pixel-gaussian", [0, 1], archived=True)
    model("Untrained", "pixel-gaussian", [0, 1])
    before = stored(http)

    def compare(model_id, revision=1, target=path):
        return http.post(target, json={"model_id": model_id, "base_revision": revision})

    refused(compare(baseline, 0), 409, "The annotation changed. Reload before comparing.")
    refused(
        compare(prompted),
        422,
        "nnInteractive needs points or a box. Choose a model that runs without prompts.",
    )
    refused(
        compare(planar),
        422,
        "Slice model reads one slice at a time. Choose a model that reads the volume.",
    )
    refused(compare(unrelated), 422, "Other organ segments none of this project's labels.")
    refused(compare(remote["id"]), 403, "Model belongs to another project.")
    refused(compare(archived), 422, "This model has been deleted from the active catalog.")
    refused(compare("unknown"), 404, "ModelRecord 'unknown' was not found.")
    refused(
        compare(volumes, 0, f"/api/assets/{image['id']}/model-masks"),
        422,
        "This model requires a scalar NIfTI volume.",
    )
    assert http.post(path, json={"model_id": baseline}).status_code == 422
    assert http.post(path, json={"model_id": baseline, "base_revision": -1}).status_code == 422
    assert stored(http) == before
    # Only models that can run on the sample by themselves are offered.
    assert [m["id"] for m in client.get(path)["models"]] == [baseline]
    offered = client.get(f"/api/assets/{image['id']}/model-masks")["models"]
    assert [m["id"] for m in offered] == [remote["id"]]


def test_every_project_role_may_compare_and_the_job_waits_in_the_interactive_lane(
    client, http, seeded
):
    setup, assets = seeded
    project_id, baseline = setup["project_id"], setup["baseline_id"]
    asset = assets[0]
    path = f"/api/assets/{asset['id']}/model-masks"
    body = {"model_id": baseline, "base_revision": 0}
    member(client, project_id, "ann", "annotator")
    member(client, project_id, "rev", "reviewer")
    jobs = []
    for name in ("rev", "ann"):
        sign_in(http, name)
        response = http.post(path, json=body, headers={"Idempotency-Key": name})
        assert response.status_code == 202, response.text
        repeated = http.post(path, json=body, headers={"Idempotency-Key": name})
        assert repeated.json()["id"] == response.json()["id"]
        jobs.append(response.json()["id"])
        client.wait(jobs[-1])
    assert len(set(jobs)) == 2
    # The same model on the same sample: the later prediction took the place of the earlier.
    [kept] = client.get(path)["predictions"]
    assert kept["proposal_id"] == client.get(f"/api/jobs/{jobs[1]}")["result"]["proposal_id"]
    # A person is waiting on one sample, and an annotator may cancel what they asked for.
    assert "model_comparison" in INTERACTIVE_JOBS & ANNOTATION_JOBS
    assert (
        "model_comparison"
        in client.get(f"/api/projects/{project_id}/permissions")["cancellable_annotation_jobs"]
    )


def test_whoever_asked_for_a_comparison_may_cancel_it(client, http, seeded, monkeypatch):
    setup, assets = seeded
    project_id, baseline = setup["project_id"], setup["baseline_id"]
    services = http.app.state.services
    path = f"/api/assets/{assets[0]['id']}"
    body = {"model_id": baseline, "base_revision": 0}
    asker, _ = member(client, project_id, "rev", "reviewer")
    member(client, project_id, "colleague", "reviewer")
    _, leaving = member(client, project_id, "leaving", "reviewer")
    member(client, project_id, "ann", "annotator")
    # Every model run waits here, so each job is still open when someone tries to cancel it.
    release = threading.Event()
    prepare = services.annotations.prepare

    def held(*arguments, **options):
        work = prepare(*arguments, **options)

        def waiting(context):
            assert release.wait(60)
            return work(context)

        return waiting

    monkeypatch.setattr(services.annotations, "prepare", held)

    def compare(name):
        sign_in(http, name)
        response = http.post(path + "/model-masks", json=body)
        assert response.status_code == 202, response.text
        return response.json()

    def cancel(name, job):
        sign_in(http, name)
        return http.post(f"/api/jobs/{job['id']}/cancel")

    def status(job):
        return client.get(f"/api/jobs/{job['id']}")["status"]

    annotated = http.post(path + "/annotate", json={"model_id": baseline, "label_ids": [1]})
    assert annotated.status_code == 202, annotated.text
    mine, theirs, left = compare("rev"), compare("ann"), compare("leaving")
    assert mine["request"]["user_id"] == asker["id"]
    # Who asked is taken from the session, never from the request.
    sign_in(http, "colleague")
    forged = http.post(path + "/model-masks", json=body | {"user_id": asker["id"]})
    assert forged.status_code == 422
    # A reviewer stops nothing but their own comparison.
    for job in (theirs, annotated.json()):
        refused(cancel("rev", job), 403, ROLE)
    refused(cancel("colleague", mine), 403, ROLE)
    sign_in(http, "owner")
    assert http.delete(f"/api/projects/{project_id}/members/{leaving['id']}").is_success
    refused(cancel("leaving", left), 403, ROLE)
    http.cookies.clear()
    assert http.post(f"/api/jobs/{mine['id']}/cancel").status_code == 401
    sign_in(http, "owner")
    assert {status(job) for job in (mine, theirs, left, annotated.json())} <= {"queued", "running"}
    cancelled = cancel("rev", mine)
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
    # An annotator still stops a colleague's comparison, as any annotation job.
    assert cancel("ann", left).json()["status"] == "cancelled"
    sign_in(http, "owner")
    release.set()
    kept = client.wait(theirs["id"])["proposal_id"]
    client.wait(annotated.json()["id"])
    assert (status(mine), status(left)) == ("cancelled", "cancelled")
    # A cancelled run stores nothing.
    assert [p["proposal_id"] for p in client.get(path + "/model-masks")["predictions"]] == [kept]
    # The chat tool asks the same rule. Asking for a job of another kind gives no such right,
    # and neither does having asked before leaving the project.
    users = {user.username: user for user in services.store.list(User)}
    services.auth.require_cancel(users["rev"], services.store.get(Job, mine["id"]))
    batch = Job(project_id=project_id, kind="batch_annotate", request={"user_id": asker["id"]})
    for user, job in (
        (users["rev"], batch),
        (users["leaving"], services.store.get(Job, left["id"])),
    ):
        with pytest.raises(DomainError, match="does not allow"):
            services.auth.require_cancel(user, job)


def test_a_sample_keeps_its_latest_comparison_of_each_model(client, http, seeded):
    setup, assets = seeded
    project_id, baseline = setup["project_id"], setup["baseline_id"]
    services = http.app.state.services
    asset, neighbour = assets[0], assets[1]
    path = f"/api/assets/{asset['id']}"
    models = [baseline] + [
        insert(
            http,
            ModelRecord(
                project_id=project_id,
                name=f"Model {number}",
                provider="pixel-gaussian",
                label_ids=[0, 1],
                state_key=gaussian_checkpoint(services, (0.1, 0.5)),
            ),
        ).id
        for number in range(COMPARISONS)
    ]

    def compare(model, sample=asset, revision=0):
        response = http.post(
            f"/api/assets/{sample['id']}/model-masks",
            json={"model_id": model, "base_revision": revision},
        )
        assert response.status_code == 202, response.text
        return client.wait(response.json()["id"])["proposal_id"]

    def predictions(sample=asset):
        listed = client.get(f"/api/assets/{sample['id']}/model-masks")["predictions"]
        return [p["proposal_id"] for p in listed]

    # What a comparison must never remove: a pending proposal, a rejected one, the one the
    # revision started from, and the comparison of another sample.
    mask = reference(client, asset)
    pending = propose(http, asset, mask, [1], baseline)
    rejected = propose(http, asset, mask, [1], baseline, status="rejected")
    elsewhere = compare(baseline, neighbour)
    first = compare(models[0])
    again = compare(models[0])
    assert predictions() == [again]
    refused(
        http.get(f"/api/proposals/{first}/model-mask.bin"),
        404,
        f"Proposal '{first}' was not found.",
    )
    others = [compare(model) for model in models[1:COMPARISONS]]
    assert predictions() == [*reversed(others), again]
    # One more model than is kept: the oldest prediction goes.
    last = compare(models[COMPARISONS])
    assert predictions() == [last, *reversed(others)]
    assert len(predictions()) == COMPARISONS and predictions(neighbour) == [elsewhere]
    applied = http.post(
        path + "/review",
        json={"base_revision": 0, "covered_labels": [0, 1], "proposal_id": pending.id},
    )
    assert applied.status_code in (200, 201), applied.text
    newest = compare(models[0], revision=1)
    assert predictions() == [newest, last, others[-1]]
    assert client.get(path + "/model-masks")["origin"]["proposal_id"] == pending.id
    with services.store.reading() as db:
        left = {p.id: p.status for p in db.list(Proposal, project_id) if p.asset_id == asset["id"]}
    assert left == {
        pending.id: "accepted",
        rejected.id: "rejected",
        newest: "comparison",
        last: "comparison",
        others[-1]: "comparison",
    }
    # The label map of a removed prediction is left for the startup sweep of unused files.
    assert services.artifacts.path(services.store.get(Proposal, newest).mask_key).is_file()
    # A prediction a revision points at stays, however old. No route can make this record.
    long_ago = datetime(2020, 1, 1, tzinfo=UTC)
    odd = propose(http, asset, mask, [1], models[1], status="comparison", created_at=long_ago)
    with services.store.transaction() as db:
        sample = db.get(Asset, asset["id"])
        current = db.get(Annotation, sample.annotation_id)
        db.update(current.model_copy(update={"proposal_id": odd.id}))
        trim_comparisons(db, sample)
    assert services.store.get(Proposal, odd.id).status == "comparison"
    assert predictions() == [newest, last, others[-1], odd.id]


def test_the_activity_page_names_the_comparison_job(tmp_path, page_node):
    script = tmp_path / "name.mjs"
    script.write_text(
        'const { jobName } = await import(new URL("ui.js", process.argv[2]).href);'
        'console.log(jobName("model_comparison"));'
    )
    static = files("monailabel.server") / "static"
    result = subprocess.run(
        [page_node, str(script), f"file://{static}/"], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == "Model comparison"
