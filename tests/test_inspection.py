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

"""Coverage, local previews, independent readings and correction measurement."""

import io
import json

import nibabel as nib
import numpy as np
import pytest
from PIL import Image
from volume_fixture import reference_mask

from monailabel.core.evaluation import ModelSplit
from monailabel.core.inspection import MaskOperation
from monailabel.core.models import ModelRecord
from monailabel.server.batch_annotation import candidates
from monailabel.server.mask_operations import inspect, transform


def post(http, url, mask, **meta):
    return http.post(
        url, content=mask.tobytes(), headers={"X-Edit": json.dumps({"base_revision": 0, **meta})}
    )


def actor(client, prefix, username, role="annotator"):
    creds = {"username": username, "password": "test-password-1234"}
    user = client.post("/api/auth/users", creds)
    member = client.request("PUT", prefix + "/members", {"user_id": user["id"], "roles": [role]})
    return creds, member["id"]


def test_inspection_status_controls_reviewed_training(http, client, seeded):
    info, assets = seeded
    base = "/api/assets/" + assets[0]["id"]
    route = base + "/inspections"
    prefix = "/api/projects/" + info["project_id"]
    mask = np.asarray(reference_mask(base), dtype=np.uint8)
    assert http.get("/annotate").status_code == 404
    assert http.get("/static/editor/app.js").status_code == 404
    assert http.get(base + "/pixels").status_code == 404
    assert post(http, route, mask, uncertain=[1]).status_code == 422
    assert post(http, route, mask, present=[1, 1]).status_code == 422
    assert post(http, route, mask, present=[1], uncertain=[1]).status_code == 422
    assert post(http, route, mask, absent=[2]).status_code == 409
    assert post(http, route, mask, present=[5]).status_code == 422
    assert post(http, route, mask, present=[1] * 31, absent=[2]).status_code == 422
    first = post(http, route, mask, present=[1], uncertain=[2], active_seconds=21, edits=4)
    assert first.status_code == 201, first.text
    saved = first.json()
    assert saved["covered_labels"] == [0, 1] and saved["uncertain_labels"] == [2]
    assert post(http, route, mask, present=[1]).status_code == 409
    assert client.get(prefix + "/corrections")["cases"] == 0
    approved = post(http, route, mask, base_revision=1, present=[1], uncertain=[2], accept=True)
    assert approved.json()["id"] == saved["id"]
    assert post(http, route, mask, base_revision=1, present=[1], accept=True).status_code == 409
    snapshot = client.post(prefix + "/snapshots", {"label_ids": [0, 1]})
    assert [a["asset_id"] for a in snapshot["samples"]] == [assets[0]["id"]]
    assert http.post(prefix + "/snapshots", json={"label_ids": [0, 2]}).status_code == 422
    decision = client.get(prefix + "/decisions")[-1]
    mask[mask == 2] = 0
    explicit = post(
        http,
        route,
        mask,
        base_revision=1,
        present=[1],
        absent=[2],
        accept=True,
        decision_id=decision["id"],
    )
    assert explicit.json()["revision"] == 2
    assert len(client.post(prefix + "/snapshots", {"label_ids": [0, 2]})["samples"]) == 1


def test_a_viewer_states_its_time_with_the_mask_on_every_route_that_saves_one(http, client, seeded):
    info, assets = seeded
    prefix = "/api/projects/" + info["project_id"]
    base = "/api/assets/" + assets[0]["id"]
    job = client.post(base + "/annotate", {"model_id": info["baseline_id"]})
    proposal = client.wait(job["id"])["proposal_id"]
    mask = np.frombuffer(
        http.get(f"/api/proposals/{proposal}/mask.bin").content, dtype=np.uint8
    ).copy()
    mask[:4] = 1
    query = (
        f"base_revision=0&covered_labels=0&covered_labels=1&covered_labels=2&proposal_id={proposal}"
    )
    # A time or a count outside what a viewer can have measured is refused, and saves nothing.
    for wrong in ("active_seconds=-1", "active_seconds=604801", "active_seconds=1.5", "edits=-1"):
        refused = http.post(f"{base}/review-mask?{query}&{wrong}", content=mask.tobytes())
        assert refused.status_code == 422, wrong
    submitted = http.post(
        f"{base}/review-mask?{query}&active_seconds=75&edits=6", content=mask.tobytes()
    )
    assert submitted.status_code == 201, submitted.text

    def complete(mask, **stated):
        seen = {"base_revision": 1, "covered_labels": [0, 1, 2], **stated}
        return http.post(
            f"{base}/review-complete",
            content=mask.tobytes(),
            headers={"X-MONAILABEL-REVIEW": json.dumps(seen)},
        )

    assert complete(mask, active_seconds=-1).status_code == 422
    assert complete(mask, edits=1_000_001).status_code == 422
    assert client.get(prefix + "/corrections")["cases"] == 0
    # The reviewer corrects before accepting: both people's time is kept with the result.
    mask[4:8] = 2
    accepted = complete(mask, active_seconds=20, edits=2)
    assert accepted.status_code == 201, accepted.text
    assert accepted.json()["revision"] == 2
    data = client.get(prefix + "/corrections")
    assert (data["cases"], data["active_seconds"], data["edits"]) == (1, 95, 8)
    assert data["models"][0]["active_seconds"] == 95

    # The JSON route takes the same two numbers; a client that measures nothing sends none.
    other = "/api/assets/" + assets[1]["id"]
    job = client.post(other + "/annotate", {"model_id": info["baseline_id"]})
    proposal = client.wait(job["id"])["proposal_id"]
    shape = client.get(other)["spatial_shape"]
    grid = np.frombuffer(
        http.get(f"/api/proposals/{proposal}/mask.bin").content, dtype=np.uint8
    ).reshape(shape)
    body = {
        "base_revision": 0,
        "proposal_id": proposal,
        "covered_labels": [0, 1, 2],
        "mask": grid.tolist(),
    }
    assert http.post(other + "/review", json=body | {"active_seconds": "long"}).status_code == 422
    saved = client.post(other + "/review", body | {"active_seconds": 33, "edits": 1})
    client.post(f"/api/annotations/{saved['id']}/decision", {"verdict": "accepted"})
    data = client.get(prefix + "/corrections")
    assert (data["cases"], data["active_seconds"], data["edits"]) == (2, 128, 9)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_source_planes_connected_components_and_interpolation(axis):
    source = np.zeros((5, 10, 16), np.uint8)
    source[[0, 2, 4], 2:7, 4:10] = 1
    source[0, 4, 6] = 0
    source[2, 8, 12] = 1
    source[1, 4, 6] = 2
    mask = np.moveaxis(source, 0, axis)

    def operation(name, first=0, last=4, position=None):
        return MaskOperation(
            base_revision=0,
            label_id=1,
            operation=name,
            first=first,
            last=last,
            axis=axis,
            position=position,
        )

    findings = inspect(mask, operation("check"))
    assert {f.index for f in findings if "Gap" in f.text} == {1, 3}
    hole = next(f for f in findings if "Enclosed" in f.text)
    assert hole.position[axis] == 0
    point = next(f.position for f in findings if "disconnect" in f.text)
    assert mask[tuple(point)] == 1
    result = np.moveaxis(transform(mask, operation("interpolate"), np.eye(4).tolist()), axis, 0)
    assert np.array_equal(result[::2], source[::2])
    assert result[1, 4, 6] == 2 and result[1, 4, 7] == 1 and result[3, 4, 7] == 1
    assert source[1, 4, 7] == 0
    assert transform(mask, operation("fill"), None)[tuple(hole.position)] == 1
    assert transform(mask, operation("remove", 2, 2, point), None)[tuple(point)] == 0
    for name in ["largest", "shrink", "expand", "smooth", "clear"]:
        changed = np.moveaxis(transform(mask, operation(name, 1, 3), None), axis, 0)
        assert np.array_equal(changed[[0, 4]], source[[0, 4]])
        assert changed[1, 4, 6] == 2


def slice_findings(areas, first=0, last=None, axis=2):
    """What a check finds for a label that covers this many pixels on each slice.

    Every slice holds one piece without a hole and under 90% of the slice, so only the
    findings about areas and gaps can appear.
    """
    source = np.zeros((len(areas), 40, 40), np.uint8)
    for plane, area in zip(source, areas, strict=True):
        plane.flat[:area] = 1
    edit = MaskOperation(
        base_revision=0,
        operation="check",
        label_id=1,
        axis=axis,
        first=first,
        last=len(areas) - 1 if last is None else last,
    )
    return [(f.index, f.text) for f in inspect(np.moveaxis(source, 0, axis), edit)]


@pytest.mark.parametrize(
    "areas",
    [
        # The first and last slices of expert spleen masks, where the area halves or more.
        [0, 94, 692, 1400, 1380, 1390, 1030, 159, 0],
        [0, 51, 983, 1300, 1420, 1399, 0],
        [0, 439, 1101, 1350, 1378, 516, 28, 0],
        # Thin slices: a long taper, steady in the middle.
        [0, 3, 8, 20, 45, 100, 230, 500, 900, 1100, 1150, 1100, 700, 300, 120, 40, 9, 1, 0],
    ],
)
def test_a_label_that_narrows_towards_its_ends_has_no_area_finding(areas):
    for axis in (0, 1, 2):
        assert slice_findings(areas, axis=axis) == []


def test_a_slice_out_of_line_with_both_neighbors_is_found():
    dropped = "Area at most half of both neighboring slices"
    jumped = "Area at least twice both neighboring slices"
    # Most of the label is missing on one slice between two full ones.
    assert slice_findings([0, 100, 600, 1000, 100, 1000, 600, 100, 0]) == [(4, dropped)]
    assert slice_findings([0, 100, 600, 1000, 500, 1000, 600, 100, 0]) == [(4, dropped)]
    assert slice_findings([0, 100, 600, 1000, 501, 1000, 600, 100, 0]) == []
    # One slice is twice the size of the slices around it, inside the label.
    assert slice_findings([0, 100, 300, 400, 1000, 400, 300, 100, 0]) == [(4, jumped)]
    assert slice_findings([0, 100, 300, 400, 1000, 500, 300, 100, 0]) == [(4, jumped)]
    assert slice_findings([0, 100, 300, 400, 999, 500, 300, 100, 0]) == []
    # A step that stays is in line with one neighbor: it may be the anatomy.
    assert slice_findings([0, 100, 400, 400, 1000, 1000, 400, 400, 100, 0]) == []
    # A slice without the label is a gap, as before, and the slices beside it are ends.
    assert slice_findings([0, 100, 600, 1000, 0, 1000, 600, 100, 0]) == [
        (4, "Gap between annotated slices")
    ]
    for axis in (0, 1):
        assert slice_findings([0, 100, 600, 1000, 100, 1000, 600, 100, 0], axis=axis) == [
            (4, dropped)
        ]


def test_a_label_on_a_few_slices_is_not_measured_against_its_first_and_last_slice():
    assert slice_findings([0, 500, 0]) == []
    assert slice_findings([0, 500, 100, 0]) == []
    assert slice_findings([0, 100, 500, 0]) == []
    # The middle of three or four slices is larger than the ends, as in any small object.
    assert slice_findings([0, 100, 500, 100, 0]) == []
    assert slice_findings([0, 100, 500, 450, 100, 0]) == []
    # With a slice of the label on each side that is not an end, a jump is found.
    assert slice_findings([0, 100, 250, 600, 250, 100, 0]) == [
        (3, "Area at least twice both neighboring slices")
    ]
    # A slice smaller than both is never the taper, however short the label.
    assert slice_findings([0, 500, 100, 500, 0]) == [
        (2, "Area at most half of both neighboring slices")
    ]


def test_a_label_cut_off_by_the_first_or_last_slice_is_checked_the_same_way():
    dropped = "Area at most half of both neighboring slices"
    jumped = "Area at least twice both neighboring slices"
    # The label is on every slice: it starts and ends where the volume does.
    assert slice_findings([1000, 1000, 1000, 1000]) == []
    assert slice_findings([400, 1000, 1000, 1000, 450]) == []
    assert slice_findings([1000]) == []
    assert slice_findings([1000, 400]) == []
    # A dropout beside the first or last slice of the volume is still found.
    assert slice_findings([1000, 100, 1000, 1000, 1000]) == [(1, dropped)]
    assert slice_findings([1000, 1000, 1000, 100, 1000]) == [(3, dropped)]
    # The first and last slices of the label are ends even there, and are not a measure.
    assert slice_findings([300, 1000, 300, 300, 300]) == []
    assert slice_findings([300, 300, 300, 1000, 300]) == []
    assert slice_findings([300, 300, 1000, 300, 300]) == [(2, jumped)]
    # A selected range is checked from what it holds; slices outside it are not used.
    areas = [1000, 100, 1000, 1000, 100, 1000, 1000, 100, 1000]
    assert slice_findings(areas) == [(1, dropped), (4, dropped), (7, dropped)]
    assert slice_findings(areas, first=1, last=7) == [(4, dropped)]


def test_2d_edit_draft_and_pin(http, client, seeded):
    info, _ = seeded
    pid = info["project_id"]
    prefix = "/api/projects/" + pid
    pixels = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
    content = io.BytesIO()
    Image.fromarray(pixels).save(content, format="PNG")
    asset = http.post(
        prefix + "/assets/upload",
        params={"name": "sample.png", "group_id": "slide"},
        content=content.getvalue(),
    ).json()
    base = "/api/assets/" + asset["id"]
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[3:6, 4:7] = 1
    mask[4, 5] = 0
    assert (
        post(http, base + "/mask-operation", mask, label_id=1, operation="fill").content[4 * 16 + 5]
        == 1
    )
    assert post(
        http, base + "/mask-operation", mask, label_id=1, operation="remove", position=[3, 4]
    ).content == bytes(mask.size)
    assert (
        post(http, base + "/mask-operation", mask, label_id=1, operation="fill", last=9).status_code
        == 422
    )
    assert (
        post(http, base + "/mask-operation", mask, label_id=3, operation="clear").status_code == 422
    )
    slot = base + "/mask-draft?mode=annotation"
    draft = http.post(
        slot + "&base_revision=0",
        content=mask.tobytes(),
        headers={"X-Draft-Version": "new", "X-Draft-Owner": client.get(slot)["user_id"]},
    ).json()
    path = base + "/drafts/" + draft["id"] + "?mode=annotation"
    assert http.get(path + "&nifti=true").status_code == 422
    assert np.array_equal(
        np.asarray(Image.open(io.BytesIO(http.get(path + "&png=true").content))), mask
    )
    body = {
        "position": [11, 15],
        "message": "Review here",
        "base_revision": 0,
        "label_id": 1,
        "help_requested": True,
    }
    note = client.post(base + "/pins", body)
    assert http.post(base + "/pins", json=body | {"position": [12, 15]}).status_code == 422
    assert http.post(base + "/pins", json=body | {"base_revision": 2}).status_code == 409
    assert (
        http.post(base + "/pins", json=body, headers={"X-Editor-User": "different"}).status_code
        == 409
    )
    upload = base + "/inspections?label_map=true"
    headers = {"X-Edit": json.dumps({"base_revision": 0, "present": [1]})}
    assert http.post(upload, content=content.getvalue(), headers=headers).status_code == 422
    assert http.post(upload, content=b"bad", headers=headers).status_code == 422
    assert http.post(base + "/inspections?draft_id=stale", headers=headers).status_code == 409
    assert (
        http.post(
            base + "/inspections?draft_id=" + draft["id"], content=mask.tobytes(), headers=headers
        ).status_code
        == 413
    )
    other, _ = actor(client, prefix, "other")
    client.post("/api/auth/login", other)
    assert http.get(path + "&png=true").status_code == 409
    assert (
        http.post(base + "/inspections?draft_id=" + draft["id"], headers=headers).status_code == 409
    )
    assert client.get(prefix + "/pins") == [note]
    assert http.post(prefix + "/pins/" + note["id"] + "/resolve-pin").status_code == 403
    assert http.get(prefix + "/corrections").status_code == 403
    assert post(http, base + "/inspections", mask, present=[1], accept=True).status_code == 403


def test_viewer_export_requires_matching_geometry_and_label_ids(http, client, seeded):
    _, assets = seeded
    source = assets[0]
    base = "/api/assets/" + source["id"]
    route = base + "/inspections?label_map=true"
    affine = np.asarray(source["affine"])
    labels = np.ones(source["spatial_shape"], dtype=np.uint16)
    meta = {"base_revision": 0, "present": [1], "absent": [2]}
    headers = {"X-Edit": json.dumps(meta)}

    def submit(mask, matrix):
        data = nib.Nifti1Image(mask, matrix).to_bytes()
        return http.post(route, content=data, headers=headers)

    shifted = affine.copy()
    shifted[0, 3] += 5.0
    assert submit(labels, shifted).status_code == 422
    short = submit(labels[1:], affine)
    assert short.status_code == 422
    # Both sizes are said, where the answer used to be a rule about label IDs.
    whole = source["spatial_shape"]
    assert short.json()["detail"] == (
        f"This label map is {' × '.join(map(str, [whole[0] - 1, *whole[1:]]))} and the image "
        f"is {' × '.join(map(str, whole))}. Export it on the image's own grid."
    )
    large = submit(labels * 257, affine)
    assert large.status_code == 422
    assert large.json()["detail"] == "Use one 8-bit project label ID per source pixel or voxel."
    assert submit(labels * 3, affine).status_code == 422
    assert submit(labels / 2, affine).status_code == 422
    assert http.post(route + "&draft_id=unused", headers=headers).status_code == 422
    assert http.post(route, headers=headers | {"X-Workspace-User": "other"}).status_code == 409
    assert client.get(base)["revision"] == 0
    response = submit(labels, affine)
    assert response.status_code == 201
    assert response.json()["covered_labels"] == [0, 1, 2]
    assert submit(labels, affine).status_code == 409


def test_independent_readings_are_sealed_until_reconciliation(http, client, seeded):
    info, assets = seeded
    pid = info["project_id"]
    prefix = "/api/projects/" + pid
    base = "/api/assets/" + assets[0]["id"]
    route = base + "/inspections"
    a, first = actor(client, prefix, "reader1")
    b, second = actor(client, prefix, "reader2")
    payload = {"members": [first, second], "base_revision": 0, "asset_id": assets[0]["id"]}
    pair = client.post(prefix + "/pairs", payload)
    reads = base + "/pairs/" + pair["id"] + "/readings"
    assert http.post(prefix + "/pairs", json=payload).status_code == 409
    mask = np.asarray(reference_mask(base), dtype=np.uint8)
    assert post(http, route, mask, present=[1, 2]).status_code == 409
    assert post(http, reads, mask, present=[1, 2]).status_code == 403
    with http.app.state.services.store.transaction() as db:
        assert all(c.id != assets[0]["id"] for c in candidates(db, pid))
    client.post("/api/auth/login", a)
    assert client.get(prefix + "/pairs")[0]["mine"]
    assert post(http, reads, mask, present=[1]).status_code == 422
    assert post(http, reads, mask, present=[1, 2]).is_success
    assert post(http, reads, mask, present=[1, 2]).status_code == 409
    assert http.get(reads + "/0").status_code == 403
    assert client.get(base)["revision"] == 0
    client.post("/api/auth/login", dict(a, username="owner"))
    assert http.get(reads + "/0?nifti=true").status_code == 409
    assert post(http, route, mask, present=[1, 2], pair_id=pair["id"]).status_code == 409
    client.post("/api/auth/login", b)
    assert post(http, reads, np.zeros_like(mask), absent=[1, 2]).is_success
    assert http.get(reads + "/0").status_code == 403
    assert http.post(prefix + "/pairs/" + pair["id"] + "/cancel-pair").status_code == 403
    client.post("/api/auth/login", dict(a, username="owner"))
    assert http.get(reads + "/0").content == mask.tobytes()
    assert http.get(reads + "/1").content == bytes(mask.size)
    assert client.get(prefix + "/pairs")[0]["can_reconcile"]
    assert post(http, route, mask, present=[1], pair_id=pair["id"]).status_code == 422
    assert (
        post(http, route, mask, present=[1, 2], pair_id=pair["id"], accept=True).status_code == 422
    )
    result = http.post(
        route + "?label_map=true",
        content=http.get(reads + "/0?nifti=true").content,
        headers={
            "X-Edit": json.dumps({"base_revision": 0, "present": [1, 2], "pair_id": pair["id"]})
        },
    )
    assert result.json()["consensus_id"] == pair["id"]
    assert client.get(prefix + "/decisions") == []
    assert client.get(prefix + "/pairs") == []
    assert http.get(reads + "/0").status_code == 409


def test_seeded_refinement_and_safe_correction_selection(http, client, seeded, monkeypatch):
    info, assets = seeded
    project = info["project_id"]
    prefix = "/api/projects/" + project
    base = "/api/assets/" + assets[0]["id"]
    service = http.app.state.services
    model = ModelRecord(project_id=project, name="Test", provider="nninteractive", label_ids=[0])
    with service.store.transaction() as db:
        db.insert(model)
    channels = np.zeros((2, *assets[0]["spatial_shape"]), np.uint8)
    channels[0, 2, 3, 4] = 1
    channels[1, 2, 3, 5] = 1

    def predict(key, image, request, inputs, progress):
        assert key[-1] == request.session_id and image.shape[:-1] == channels.shape[1:]
        assert np.array_equal(inputs, channels)
        return inputs[0]

    monkeypatch.setattr(service.refinement.worker, "predict", predict)
    body = {"model_id": model.id, "label_id": 2, "session_id": "a" * 32}
    assert (
        post(http, base + "/refine", channels, points=[[100, 200, 300]], **body).status_code == 422
    )
    assert post(http, base + "/refine", channels[:1], **body).status_code == 422
    job = post(http, base + "/refine", channels, **body).json()
    proposal = client.wait(job["id"])["proposal_id"]
    assert (
        http.get("/api/proposals/" + proposal + "/mask.bin").content == (channels[0] * 2).tobytes()
    )
    other, _ = actor(client, prefix, "another")
    client.post("/api/auth/login", other)
    assert http.get("/api/proposals/" + proposal + "/mask.bin").status_code == 403
    assert (
        post(
            http, base + "/inspections", channels[0] * 2, present=[2], proposal_id=proposal
        ).status_code
        == 403
    )
    client.post("/api/auth/login", dict(other, username="owner"))
    mask = channels[0] * 2
    mask[2, 3, 5] = 2
    post(
        http,
        base + "/inspections",
        mask,
        present=[2],
        proposal_id=proposal,
        active_seconds=9,
        edits=3,
    ).raise_for_status()
    post(
        http, base + "/inspections", mask, present=[2], accept=True, base_revision=1
    ).raise_for_status()
    data = client.get(prefix + "/corrections")
    assert data["cases"] == 1 and data["edits"] == 3
    assert data["models"][0]["union"] == 2
    assert data["priorities"][0]["fraction"] == 0.5
    with service.store.transaction() as db:
        db.insert(
            ModelSplit(
                project_id=project, learner_id="other", validation_groups=[assets[0]["group_id"]]
            )
        )
    assert not client.get(prefix + "/corrections")["priorities"]
