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

"""A reviewer accepts a submitted region of a whole slide with corrections."""

import io
import json
from zipfile import ZipFile

import numpy as np
import test_slide_regions as slides
from PIL import Image
from starlette.datastructures import UploadFile
from test_slide_regions import REGION, local_mask, member, sign_in, submit, units

from monailabel.core.models import Project, Role, Snapshot
from monailabel.core.review_units import FrameScope, ReviewUnit
from monailabel.server.learning_data.arrays import SampleArrays

# A whole slide of a few thousand pixels, in a project with a model that is never called.
setup = slides.setup


def corrected_mask():
    mask = local_mask()
    mask[4:20, 30:40] = 1
    mask[30:40, 10:20] = 2
    return mask


def correct(http, unit, mask=None, revision=1, labels=(0, 1, 2), **extra):
    mask = corrected_mask() if mask is None else mask
    metadata = {"base_revision": revision, "covered_labels": list(labels), **extra}
    return http.post(
        f"/api/review-units/{unit['id']}/review-complete",
        files={
            "metadata": (None, metadata if isinstance(metadata, str) else json.dumps(metadata)),
            "mask": ("mask.bin", bytes(mask) if isinstance(mask, bytes) else mask.tobytes()),
        },
    )


def state(client, project, asset):
    """Everything a refused correction must leave as it was."""
    unit = units(client, project)[0]
    return (
        unit["revision"],
        unit["annotation_id"],
        client.get(f"/api/assets/{asset['id']}")["revision"],
        [d["id"] for d in client.get(f"/api/projects/{project['id']}/decisions")],
        len(client.get(f"/api/review-units/{unit['id']}/annotations")),
    )


def region_mask(http, unit, revision):
    response = http.get(f"/api/review-units/{unit['id']}/region-mask?base_revision={revision}")
    assert response.status_code == 200, response.text
    return np.frombuffer(response.content, np.uint8).reshape(REGION["height"], REGION["width"])


def test_a_corrected_region_is_its_next_revision_and_good_is_recorded_on_it(client, http, setup):
    project, asset, _, _ = setup
    member(client, project, "reviewer", "reviewer")
    first = submit(http, asset, labels=(0, 1, 2)).json()
    unit = units(client, project)[0]
    sign_in(http, "reviewer")
    reviewer = http.get("/api/auth/me").json()["id"]

    response = correct(http, unit, comment="Edge extended, stroma added.")
    assert response.status_code == 201, response.text
    saved = response.json()
    annotation, decision = saved["annotation"], saved["decision"]
    # A new revision of the same region, by the reviewer, that names the one it corrects.
    assert annotation["unit_id"] == unit["id"] and annotation["revision"] == 2
    assert annotation["corrects"] == first["id"] and annotation["created_by"] == reviewer
    assert annotation["scope"] == unit["scope"] and annotation["source_revision"] == 2
    assert annotation["image_key"] == asset["image_key"]
    # Good is recorded on the correction, not on the revision that was opened.
    assert decision["annotation_id"] == annotation["id"] and decision["revision"] == 2
    assert decision["verdict"] == "accepted" and decision["reviewer_id"] == reviewer
    assert decision["comment"] == "Edge extended, stroma added."
    decisions = client.get(f"/api/projects/{project['id']}/decisions")
    assert [d["id"] for d in decisions] == [decision["id"]]

    now = units(client, project)[0]
    assert now["revision"] == 2 and now["annotation_id"] == annotation["id"]
    assert now["label_ids"] == [0, 1, 2]
    # The slide counts the correction as it counts a submission.
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 2
    np.testing.assert_array_equal(region_mask(http, now, 2), corrected_mask())
    # The submitted revision is kept as it was.
    history = client.get(f"/api/review-units/{unit['id']}/annotations")
    assert [(a["revision"], a["corrects"]) for a in history] == [(1, None), (2, first["id"])]
    services = http.app.state.services
    np.testing.assert_array_equal(services.artifacts.array(first["mask_key"]), local_mask())
    # What the correction changed is read like any other revision of the region.
    changes = client.get(f"/api/review-units/{unit['id']}/changes?base_revision=2")
    assert {(c["name"], c["added"], c["removed"]) for c in changes["labels"]} == {
        ("Nuclei", 160, 0),
        ("Stroma", 100, 0),
    }


def test_good_with_nothing_changed_is_recorded_on_the_reviewed_revision(client, http, setup):
    project, asset, _, _ = setup
    first = submit(http, asset, labels=(0, 1, 2)).json()
    unit = units(client, project)[0]
    response = correct(http, unit, mask=local_mask())
    assert response.status_code == 201, response.text
    saved = response.json()
    assert saved["annotation"]["id"] == first["id"] and saved["annotation"]["corrects"] is None
    assert saved["decision"]["annotation_id"] == first["id"] and saved["decision"]["revision"] == 1
    assert units(client, project)[0]["revision"] == 1
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 1
    # The decision that was just saved has to be seen before the next one.
    unseen = correct(http, unit)
    assert unseen.status_code == 409
    assert unseen.json()["detail"] == "The review decision changed. Refresh before reviewing."
    again = correct(http, unit, decision_id=saved["decision"]["id"])
    assert again.status_code == 201 and again.json()["annotation"]["revision"] == 2


def test_a_stale_or_invalid_correction_is_refused_and_changes_nothing(client, http, setup):
    project, asset, _, _ = setup
    assert submit(http, asset, labels=(0, 1, 2)).status_code == 201
    # The annotator revises the region while the reviewer still looks at revision 1.
    revised = local_mask()
    revised[40:44, 40:44] = 1
    assert submit(http, asset, mask=revised, revision=1, labels=(0, 1, 2)).status_code == 201
    unit = units(client, project)[0]
    before = state(client, project, asset)
    assert before[:3] == (2, unit["annotation_id"], 2)

    stale = correct(http, unit, revision=1)
    assert stale.status_code == 409
    assert stale.json()["detail"] == "This review item changed. Reopen its current revision."
    ahead = correct(http, unit, revision=3)
    assert ahead.status_code == 409

    outside = corrected_mask()
    outside[0, 0] = 7
    cases = {
        "a label the project does not have": correct(http, unit, mask=outside, revision=2),
        "another size": correct(http, unit, mask=bytes(REGION["width"]), revision=2),
        "coverage of an unknown label": correct(http, unit, revision=2, labels=(0, 9)),
        "coverage named twice": correct(http, unit, revision=2, labels=(1, 1)),
        "no coverage": correct(http, unit, revision=2, labels=()),
        "no revision": correct(http, unit, revision=0),
        "an unknown field": correct(http, unit, revision=2, verdict="changes_requested"),
    }
    for name, response in cases.items():
        assert response.status_code == 422, (name, response.text)
    assert "exactly the pixels" in cases["another size"].json()["detail"]
    assert (
        "outside the project's label definitions"
        in (cases["a label the project does not have"].json()["detail"])
    )
    missing = http.post(
        f"/api/review-units/{unit['id']}/review-complete",
        files={"metadata": (None, json.dumps({"base_revision": 2, "covered_labels": [0]}))},
    )
    assert missing.status_code == 422
    unknown = correct(http, {"id": "0" * 32}, revision=2)
    assert unknown.status_code == 404
    assert state(client, project, asset) == before


def test_labels_outside_the_outline_of_the_region_are_refused(client, http, setup):
    project, asset, _, _ = setup
    region = REGION | {"runs": [[0, 64 * 40]]}
    assert submit(http, asset, region=region, labels=(0, 1, 2)).status_code == 201
    unit = units(client, project)[0]
    before = state(client, project, asset)
    below = local_mask()
    below[44, 3] = 1
    refused = correct(http, unit, mask=below)
    assert refused.status_code == 422
    assert "outside the outline" in refused.json()["detail"]
    assert state(client, project, asset) == before
    inside = local_mask()
    inside[39, 3] = 1
    assert correct(http, unit, mask=inside).status_code == 201


def test_only_a_region_of_a_slide_is_corrected_in_its_review(client, http, setup, monkeypatch):
    project, asset, _, _ = setup
    sentence = "Only a region of a whole slide is accepted with corrections here."
    # A region of an ordinary image is cut from a label map of the whole image.
    picture = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 180, 210)).save(picture, format="PNG")
    plain = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "plain.png", "group_id": "patient-9"},
        content=picture.getvalue(),
    ).json()
    assert plain["slide"] is None
    whole = np.zeros((64, 64), np.uint8)
    whole[10:20, 10:20] = 1
    area = {"x": 8, "y": 8, "width": 16, "height": 16}
    body = {
        "base_revision": 0,
        "mask": whole.tolist(),
        "covered_labels": [0, 1, 2],
        "regions": [area],
    }
    client.post(f"/api/assets/{plain['id']}/review", body)
    unit = next(u for u in units(client, project) if u["asset_id"] == plain["id"])
    refused = correct(http, unit, mask=np.zeros((16, 16), np.uint8))
    assert refused.status_code == 422 and refused.json()["detail"].startswith(sentence)
    assert units(client, project)[0]["revision"] == 1
    assert client.get(f"/api/projects/{project['id']}/decisions") == []
    # A frame range has no label map at all.
    services = http.app.state.services
    frames = ReviewUnit(
        project_id=project["id"],
        asset_id=asset["id"],
        name="Frames 0–3",
        scope=FrameScope(start=0, stop=4),
        label_ids=[0, 1],
        revision=1,
        annotation_id="unused",
    )
    with services.store.transaction() as session:
        session.insert(frames)
    refused = correct(http, {"id": frames.id}, mask=b"")
    assert refused.status_code == 422 and refused.json()["detail"].startswith(sentence)


def test_only_a_reviewer_of_the_project_corrects_a_region(client, http, setup):
    project, asset, _, _ = setup
    other = client.post("/api/projects", {"name": "Elsewhere", "labels": slides.LABELS})
    member(client, project, "annotator", "annotator")
    reviewer = member(client, project, "reviewer", "reviewer")
    leaving = member(client, project, "leaving", "reviewer")
    member(client, other, "outsider", "manager")
    assert submit(http, asset, labels=(0, 1, 2)).status_code == 201
    unit = units(client, project)[0]
    before = state(client, project, asset)
    membership = next(
        m
        for m in client.get(f"/api/projects/{project['id']}/members")
        if m["user_id"] == leaving["id"]
    )
    client.request("DELETE", f"/api/projects/{project['id']}/members/{membership['id']}")

    for name in ("annotator", "outsider", "leaving"):
        sign_in(http, name)
        refused = correct(http, unit)
        assert refused.status_code == 403, (name, refused.text)
    http.post("/api/auth/logout")
    assert correct(http, unit).status_code == 401
    sign_in(http, "reviewer")
    assert state(client, project, asset) == before
    accepted = correct(http, unit)
    assert accepted.status_code == 201
    assert accepted.json()["annotation"]["created_by"] == reviewer["id"]


def test_a_region_correction_rechecks_the_role_after_upload(client, http, setup, monkeypatch):
    project, asset, _, _ = setup
    reviewer = member(client, project, "reviewer", "reviewer")
    assert submit(http, asset, labels=(0, 1, 2)).status_code == 201
    unit = units(client, project)[0]
    before = state(client, project, asset)
    services = http.app.state.services
    original = UploadFile.read

    async def read(self, size=-1):
        content = await original(self, size)
        # A manager takes the reviewer role away while the mask is still arriving.
        services.auth.add_member(project["id"], reviewer["id"], [Role.ANNOTATOR])
        return content

    monkeypatch.setattr(UploadFile, "read", read)
    sign_in(http, "reviewer")
    late = correct(http, unit)
    assert late.status_code == 403, late.text
    sign_in(http, "owner")
    assert state(client, project, asset) == before


def test_a_required_different_reviewer_applies_to_the_revision_that_is_corrected(
    client, http, setup
):
    project, asset, _, _ = setup
    services = http.app.state.services
    with services.store.transaction() as session:
        record = session.get(Project, project["id"])
        session.update(record.model_copy(update={"different_reviewer_required": True}))
    member(client, project, "second", "reviewer")
    assert submit(http, asset, labels=(0, 1, 2)).status_code == 201
    unit = units(client, project)[0]
    before = state(client, project, asset)
    own = correct(http, unit)
    assert own.status_code == 403 and own.json()["code"] == "different_reviewer_required"
    assert state(client, project, asset) == before
    sign_in(http, "second")
    assert correct(http, unit).status_code == 201


def export(client, http, project, asset, tmp_path):
    job = client.post(
        f"/api/projects/{project['id']}/exports", {"asset_ids": [asset["id"]], "annotations": "all"}
    )
    client.wait(job["id"])
    path = tmp_path / f"export-{job['id']}.zip"
    path.write_bytes(http.get(f"/api/jobs/{job['id']}/export").content)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        references = manifest["assets"][0]["review_units"]
        masks = [
            np.asarray(Image.open(io.BytesIO(archive.read(reference["file"]))))
            for reference in references
        ]
    return references, masks


def test_a_correction_is_exported_and_trained_on_with_its_lineage(client, http, setup, tmp_path):
    project, asset, _, _ = setup
    first = submit(http, asset, labels=(0, 1, 2)).json()
    unit = units(client, project)[0]
    # An export without a correction is written as it was before corrections existed.
    references, _ = export(client, http, project, asset, tmp_path)
    assert len(references) == 1 and "corrects" not in references[0]
    saved = correct(http, unit).json()

    references, masks = export(client, http, project, asset, tmp_path)
    assert [(r["revision"], r.get("corrects"), r["review"]["verdict"]) for r in references] == [
        (1, None, "pending"),
        (2, first["id"], "accepted"),
    ]
    assert "corrects" not in references[0]
    np.testing.assert_array_equal(masks[0], local_mask())
    np.testing.assert_array_equal(masks[1], corrected_mask())

    # The accepted correction, not the revision it replaced, is the reference a model learns.
    prefix = f"/api/projects/{project['id']}"
    record = slides.learner(client, project)
    result = client.wait(client.post(prefix + f"/learners/{record['id']}/train", {})["id"])
    services = http.app.state.services
    snapshot = services.store.get(Snapshot, result["snapshot_id"])
    assert [(s.unit_id, s.revision) for s in snapshot.samples] == [(unit["id"], 2)]
    assert snapshot.samples[0].annotation_id == saved["annotation"]["id"]
    with SampleArrays(services.artifacts, snapshot.samples, [0, 1], lambda: None) as arrays:
        _, mask = arrays[0]
    assert np.count_nonzero(mask == 1) == np.count_nonzero(corrected_mask() == 1)


def test_a_correction_cannot_make_the_server_hold_more_than_its_region(
    http, client, setup, monkeypatch
):
    project, asset, _, _ = setup
    monkeypatch.setattr("monailabel.server.slides.api.METADATA_BYTES", 4096)
    assert submit(http, asset, labels=(0, 1, 2)).status_code == 201
    unit = units(client, project)[0]
    # A body larger than the reviewed region is cut off while it is read.
    large = correct(http, unit, mask=b"\0" * 20000)
    assert large.status_code == 413 and "size of its region" in large.json()["detail"]
    assert units(client, project)[0]["revision"] == 1
