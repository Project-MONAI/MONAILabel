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

"""Concurrency, privacy and immutable revision boundaries in My Work."""

import numpy as np
from volume_fixture import reference_mask

from monailabel.core.inspection import MaskOperation
from monailabel.core.models import Annotation, ImageRegion
from monailabel.server.mask_operations import inspect


def test_case_assignments_are_atomic_role_checked_and_removed(http, client, seeded):
    info, assets = seeded
    prefix = "/api/projects/" + info["project_id"]
    account = {"username": "assignee", "password": "test-password-1234"}
    editor = client.post("/api/auth/users", account)
    member = client.request(
        "PUT", prefix + "/members", {"user_id": editor["id"], "roles": ["annotator"]}
    )
    path = prefix + "/assignments"
    body = {
        "membership_id": member["id"],
        "task": "annotate",
        "targets": [{"asset_id": a["id"], "previous_id": None} for a in assets[:2]],
    }
    assert http.put(path, json=body | {"task": "review"}).status_code == 422
    assigned = client.request("PUT", path, body)
    assert len(assigned) == 2
    body["targets"][0]["previous_id"] = assigned[0]["id"]
    assert http.put(path, json=body).status_code == 409
    assert client.get(path) == assigned
    client.post("/api/auth/login", account)
    assert client.get(path) == assigned
    assert http.put(path, json=body).status_code == 403
    client.post("/api/auth/login", account | {"username": "owner"})
    client.request("PUT", prefix + "/members", {"user_id": editor["id"], "roles": ["reviewer"]})
    assert client.get(path) == []


def test_private_drafts_are_revision_checked_and_separate_from_reviews(http, client, seeded):
    info, assets = seeded
    prefix = "/api/projects/" + info["project_id"]
    path = "/api/assets/" + assets[0]["id"]
    url = path + "/mask-draft?mode=annotation"
    slot = client.get(url)
    assert not slot["draft"]
    headers = {"X-Draft-Version": "new", "X-Draft-Owner": slot["user_id"]}
    mask = np.array(reference_mask(path), dtype=np.uint8)

    def save(content, revision=0):
        return http.post(url + "&base_revision=" + str(revision), content=content, headers=headers)

    assert save(b"").status_code == 422
    assert save(mask.tobytes() + b"x").status_code == 413
    assert save(bytes([255]) * mask.size).status_code == 422
    first = save(mask.tobytes()).json()
    assert save(mask.tobytes()).status_code == 409
    headers["X-Draft-Version"] = first["id"]
    draft = save(mask.tobytes()).json()
    assert draft["id"] != first["id"]
    assert client.get(prefix + "/drafts") == [draft]
    assert client.get(path + "/mask-draft?mode=review")["draft"] is None
    target = path + "/drafts/" + draft["id"]
    assert http.get(target + "?mode=annotation").content == mask.tobytes()
    assert not http.app.state.services.store.list(Annotation, info["project_id"])
    account = {"username": "other", "password": "test-password-1234"}
    editor = client.post("/api/auth/users", account)
    client.request("PUT", prefix + "/members", {"user_id": editor["id"], "roles": ["annotator"]})
    client.post("/api/auth/login", account)
    assert client.get(prefix + "/drafts") == []
    assert http.get(target + "?mode=annotation").status_code == 409
    assert http.post(target + "/discard-draft?mode=annotation").status_code == 409
    assert save(mask.tobytes()).status_code == 409
    client.post("/api/auth/login", account | {"username": "owner"})
    ann = client.post(
        path + "/review", {"base_revision": 0, "covered_labels": [0, 1, 2], "mask": mask.tolist()}
    )
    assert http.get(target + "?mode=annotation").status_code == 409
    assert http.get(target + "?mode=annotation&nifti=true").is_success
    headers["X-Draft-Version"] = draft["id"]
    assert save(mask.tobytes(), 1).status_code == 409
    assert http.post(target + "/discard-draft?mode=annotation").is_success
    assert client.get(prefix + "/drafts") == []
    assert client.get(path)["annotation_id"] == ann["id"]
    with http.app.state.services.store.transaction() as db:
        assert db.connection.execute("SELECT count(*) FROM draft_content").fetchone()[0] == 0


def test_deletion_reclaims_assignment_and_private_draft(http, client, seeded):
    info, assets = seeded
    project = "/api/projects/" + info["project_id"]
    member = client.get(project + "/members")[0]
    case = assets[0]
    client.request(
        "PUT",
        project + "/assignments",
        {
            "membership_id": member["id"],
            "task": "annotate",
            "targets": [{"asset_id": case["id"], "previous_id": None}],
        },
    )
    slot = f"/api/assets/{case['id']}/mask-draft?mode=annotation"
    headers = {"X-Draft-Version": "new", "X-Draft-Owner": client.get(slot)["user_id"]}
    mask = np.zeros(case["spatial_shape"], dtype=np.uint8).tobytes()
    assert http.post(slot + "&base_revision=0", content=mask, headers=headers).is_success
    assert http.request("DELETE", project + "/assets", json={"asset_ids": [case["id"]]}).is_success
    assert not client.get(project + "/assignments")
    assert not client.get(project + "/drafts")
    with http.app.state.services.store.transaction() as db:
        assert db.connection.execute("SELECT count(*) FROM draft_content").fetchone()[0] == 0


def test_quality_flags_are_advisory_and_tied_to_revision(client, seeded):
    info, assets = seeded
    path = "/api/assets/" + assets[0]["id"]
    mask = np.zeros(assets[0]["spatial_shape"], dtype=np.uint8)
    mask.flat[[0, -1]] = 1
    body = {"base_revision": 0, "covered_labels": [0, 1, 2], "mask": mask.tolist()}
    first = client.post(path + "/review", body)
    report = client.get("/api/annotations/" + first["id"] + "/quality")
    assert report["structures"][0]["components"] == 2
    assert "Empty" in report["structures"][1]["flags"]
    second = client.post(
        path + "/review", body | {"base_revision": 1, "mask": np.ones_like(mask).tolist()}
    )
    new = client.get("/api/annotations/" + second["id"] + "/quality")
    assert len(new["structures"][0]["flags"]) == 2
    assert new["structures"][0]["previous_count"] == 2
    assert client.get("/api/annotations/" + first["id"] + "/quality") == report
    assert not client.get("/api/projects/" + info["project_id"] + "/decisions")


def test_mask_check_gives_the_slice_findings_beside_the_whole_image(http, client, seeded):
    info, assets = seeded
    service = http.app.state.services
    asset = next(a for a in assets if len(a["spatial_shape"]) == 3)
    rows, columns, depth = asset["spatial_shape"]
    assert depth >= 7 and rows >= 8 and columns >= 8
    mask = np.zeros(asset["spatial_shape"], dtype=np.uint8)
    # One piece in the whole image that is two regions on slice 2 and nearly gone on slice 4.
    mask[1:7, 1:7, 0:7] = 1
    mask[3, 1:7, 2] = 0
    mask[1:7, 1:7, 4] = 0
    mask[1:3, 1:3, 4] = 1
    body = {"base_revision": 0, "covered_labels": [0, 1, 2], "mask": mask.tolist()}
    saved = client.post("/api/assets/" + asset["id"] + "/review", body)
    report = client.get("/api/annotations/" + saved["id"] + "/quality")
    whole = report["structures"][0]
    assert (whole["components"], whole["flags"]) == (1, [])
    assert report["structures"][1]["flags"] == ["Empty"]
    # The slice-by-slice part is what the function behind My Work's shape flags finds.
    stored = service.artifacts.array(service.store.get(Annotation, saved["id"]).mask_key)
    expected = []
    for label in (1, 2):
        found = inspect(
            stored,
            MaskOperation(base_revision=1, operation="check", label_id=label, last=depth - 1),
        )
        expected.append(
            {
                "label_id": label,
                "findings": [f.model_dump(mode="json") for f in found[:5]],
                "count": len(found),
            }
        )
    assert report["slices"] == expected
    assert [(f["index"], f["text"]) for f in report["slices"][0]["findings"]] == [
        (2, "2 disconnected regions"),
        (4, "Area at most half of both neighboring slices"),
    ]
    assert [f["text"] for f in report["slices"][1]["findings"]] == ["Empty in selected scope"]
    # A label with nothing to report has no entry, and the check records no verdict.
    column = np.zeros_like(mask)
    column[1:7, 1:7, :] = 1
    clean = client.post(
        "/api/assets/" + asset["id"] + "/review",
        {"base_revision": 1, "covered_labels": [0, 1], "mask": column.tolist()},
    )
    again = client.get("/api/annotations/" + clean["id"] + "/quality")
    assert [s["name"] for s in again["structures"]] == [whole["name"]]
    assert again["slices"] == []
    assert not client.get("/api/projects/" + info["project_id"] + "/decisions")


def test_mask_check_counts_what_my_work_counted_for_an_unchanged_generated_mask(
    http, client, seeded
):
    info, _ = seeded
    prefix = "/api/projects/" + info["project_id"]
    request = {"task": "prepare", "options": {"model_ids": [info["baseline_id"]], "limit": 2}}
    plan = client.post(prefix + "/agents/preview", request)
    job = client.post(
        prefix + "/agents/run", {"request": request, "fingerprint": plan["fingerprint"]}
    )
    batch = client.wait(job["id"])
    # What My Work lists under each generated mask, and the number it shows.
    shown = {check["proposal_id"]: check["issues"] for check in batch["checks"]}
    assert any(shown.values())
    sent = client.post(
        prefix + "/generated-masks/review",
        {
            "project_version": client.get(prefix)["version"],
            "targets": [{"proposal_id": p, "draft_id": None} for p in batch["proposal_ids"]],
        },
    )
    assert len(sent) == len(shown) == 2
    for annotation_id in sent:
        proposal = http.app.state.services.store.get(Annotation, annotation_id).proposal_id
        report = client.get("/api/annotations/" + annotation_id + "/quality")
        assert report["slices"] == sorted(shown[proposal], key=lambda item: item["label_id"])
        assert sum(item["count"] for item in report["slices"]) == sum(
            item["count"] for item in shown[proposal]
        )


def test_mask_check_still_refuses_an_annotation_of_regions(http, client, seeded):
    info, assets = seeded
    service = http.app.state.services
    record = Annotation(
        project_id=info["project_id"],
        asset_id=assets[0]["id"],
        revision=1,
        mask_key="unused.npy",
        covered_labels=[0, 1],
        reviewer="owner",
        regions=[ImageRegion(x=0, y=0, width=4, height=4)],
    )
    with service.store.transaction() as session:
        session.insert(record)
    refused = http.get("/api/annotations/" + record.id + "/quality")
    assert refused.status_code == 422
    assert refused.json()["detail"] == "Mask checks require whole-image coverage."


def test_structure_guide_uses_live_ids_and_protects_other_settings(http, client, seeded):
    info, _ = seeded
    url = "/api/projects/" + info["project_id"]
    project = client.get(url)
    body = {
        "name": project["name"],
        "base_version": project["version"],
        "instructions": project["instructions"],
    }
    for invalid in ({"0": "Background"}, {"240": "Old"}, {"1": "X" * 1001}):
        assert http.patch(url, json=body | {"structure_guide": invalid}).status_code in (400, 422)
    edited = client.request(
        "PATCH", url, body | {"structure_guide": {"1": " Include edges ", "2": "  "}}
    )
    assert edited["structure_guide"] == {"1": "Include edges"}
    assert http.patch(url, json=body | {"structure_guide": {}}).status_code == 409
    body["base_version"] = edited["version"]
    renamed = client.request("PATCH", url, body | {"name": "Renamed"})
    assert renamed["structure_guide"] == edited["structure_guide"]
    assert renamed["labels"] == project["labels"]
    body["base_version"] = renamed["version"]
    assert client.request("PATCH", url, body | {"structure_guide": {}})["structure_guide"] == {}
