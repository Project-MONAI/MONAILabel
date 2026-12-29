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

"""Cell types are kept with the revision whose objects they describe."""

import gzip
import io
import json
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pytest
import slide_fixture
import test_slide_regions as slides
from PIL import Image

from monailabel.core.models import (
    Annotation,
    CellType,
    ImageRegion,
    ReviewRequest,
    Sample,
    Snapshot,
)
from monailabel.core.review_units import UnitAnnotation
from monailabel.server import cell_types as rules
from monailabel.server.learning_data.arrays import SampleArrays

HEIGHT, WIDTH = 48, 64
# One pixel inside each object of `objects()`.
TUMOR = {"label_id": 1, "x": 9, "y": 7, "category": "Tumor"}
IMMUNE = {"label_id": 1, "x": 34, "y": 8, "category": "Immune"}
FIBROBLAST = {"label_id": 2, "x": 14, "y": 34, "category": "Fibroblast"}
TYPES = [TUMOR, IMMUNE, FIBROBLAST]
# What an annotation entry and a region entry of an export's manifest held before cell types.
ANNOTATION_KEYS = [
    "id",
    "created_at",
    "uncertain_labels",
    "consensus_id",
    "revision",
    "covered_labels",
    "reviewer",
    "proposal_id",
    "restored_from",
    "regions",
    "review",
    "file",
]
UNIT_KEYS = [
    "id",
    "created_at",
    "unit_id",
    "revision",
    "source_revision",
    "source_annotation_id",
    "scope",
    "covered_labels",
    "created_by",
    "name",
    "review",
    "mask_extent",
    "file",
]
CONVENTIONS = ["masks", "volumes", "images", "regions", "video", "coverage", "versions"]


def objects():
    """Three nuclei and a piece of stroma; the fourth nucleus has no cell type."""
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[4:12, 6:14] = 1
    mask[4:12, 30:40] = 1
    mask[20:28, 44:52] = 1
    mask[30:40, 10:20] = 2
    return mask


def add_image(http, project, name="cells", seed=0, split="train"):
    content = io.BytesIO()
    Image.fromarray(slide_fixture.picture(HEIGHT, WIDTH, seed=seed)).save(content, format="PNG")
    response = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": f"{name}.png", "group_id": name, "split": split},
        content=content.getvalue(),
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
def setup(client, http):
    project = client.post("/api/projects", {"name": "Cells", "labels": slides.LABELS})
    return project, add_image(http, project)


def body(mask, cell_types):
    """A mask alone, as every client sent it before, or beside the cell types of its objects."""
    if cell_types is None:
        return {"content": mask.tobytes()}
    stated = cell_types if isinstance(cell_types, str) else json.dumps(cell_types)
    return {"files": {"cell_types": (None, stated), "mask": ("mask.bin", mask.tobytes())}}


def submit(http, asset, mask=None, revision=0, cell_types=None):
    return http.post(
        f"/api/assets/{asset['id']}/review-mask",
        params={"base_revision": revision, "covered_labels": [0, 1, 2]},
        **body(objects() if mask is None else mask, cell_types),
    )


def complete(http, asset, mask=None, revision=1, cell_types=None, **metadata):
    review = {"base_revision": revision, "covered_labels": [0, 1, 2], **metadata}
    return http.post(
        f"/api/assets/{asset['id']}/review-complete",
        headers={"X-MONAILABEL-REVIEW": json.dumps(review)},
        **body(objects() if mask is None else mask, cell_types),
    )


def submit_regions(http, asset, regions, mask=None, revision=0, cell_types=None):
    metadata = {"base_revision": revision, "covered_labels": [0, 1, 2], "regions": regions}
    if cell_types is not None:
        metadata["cell_types"] = cell_types
    mask = objects() if mask is None else mask
    return http.post(
        f"/api/assets/{asset['id']}/region-submissions",
        files={"metadata": (None, json.dumps(metadata)), "mask": ("mask.bin", mask.tobytes())},
    )


def revisions(client, asset):
    return client.get(f"/api/assets/{asset['id']}/annotations")


def state(client, project, asset):
    """Everything a refused request must leave as it was."""
    return (
        client.get(f"/api/assets/{asset['id']}")["revision"],
        [(a["id"], a["cell_types"]) for a in revisions(client, asset)],
        [d["id"] for d in client.get(f"/api/projects/{project['id']}/decisions")],
    )


def test_cell_types_are_stored_with_the_revision_they_were_submitted_with(client, http, setup):
    project, asset = setup
    # The same object named twice with one type is one cell type.
    again = TUMOR | {"x": 12, "y": 10}
    response = submit(http, asset, cell_types=[FIBROBLAST, IMMUNE, again, TUMOR])
    assert response.status_code == 201, response.text
    saved = response.json()
    assert saved["revision"] == 1 and saved["cell_types"] == [TUMOR, IMMUNE, FIBROBLAST]
    assert revisions(client, asset)[0]["cell_types"] == [TUMOR, IMMUNE, FIBROBLAST]
    stored = http.get(f"/api/annotations/{saved['id']}/mask.bin").content
    np.testing.assert_array_equal(np.frombuffer(stored, np.uint8).reshape(HEIGHT, WIDTH), objects())

    # The next revision has the cell types it is submitted with, and the first keeps its own.
    changed = [TUMOR, IMMUNE | {"category": "Tumor"}]
    second = submit(http, asset, revision=1, cell_types=changed).json()
    assert second["revision"] == 2 and second["cell_types"] == changed
    assert [a["cell_types"] for a in revisions(client, asset)] == [
        [TUMOR, IMMUNE, FIBROBLAST],
        changed,
    ]
    # Stating that there are none leaves none.
    assert submit(http, asset, revision=2, cell_types=[]).json()["cell_types"] is None


@pytest.mark.parametrize(
    "cell_types,sentence",
    [
        (
            [TUMOR | {"x": 20}],
            "The cell type Tumor at (20, 7) is not on a Nuclei object of the submitted mask. "
            "Submit cell types with the mask they describe.",
        ),
        (
            [TUMOR | {"label_id": 2}],
            "The cell type Tumor at (9, 7) is not on a Stroma object of the submitted mask.",
        ),
        ([TUMOR | {"x": WIDTH}], f"The cell type Tumor at ({WIDTH}, 7) is not on a Nuclei object"),
        (
            [TUMOR | {"y": HEIGHT}],
            f"The cell type Tumor at (9, {HEIGHT}) is not on a Nuclei object",
        ),
        (
            [TUMOR, TUMOR | {"x": 12, "y": 10, "category": "Immune"}],
            "The cell types Tumor at (9, 7) and Immune at (12, 10) name the same Nuclei object "
            "of the submitted mask. Separate the objects, or give the object one cell type.",
        ),
        ([TUMOR | {"category": " "}], "Give each cell type a project label, a pixel of the image"),
        ([TUMOR | {"category": "x" * 81}], "a category of 1 to 80 characters."),
        ([TUMOR | {"label_id": 0}], "Give each cell type a project label"),
        ([TUMOR | {"x": -1}], "Give each cell type a project label"),
        ([TUMOR | {"outline": []}], "Give each cell type a project label"),
        ("not a list", "Give each cell type a project label"),
    ],
)
def test_cell_types_that_do_not_describe_the_mask_are_refused(
    client, http, setup, cell_types, sentence
):
    project, asset = setup
    before = state(client, project, asset)
    response = submit(http, asset, cell_types=cell_types)
    assert response.status_code == 422, response.text
    assert sentence in response.json()["detail"]
    assert state(client, project, asset) == before
    # A correction is checked in the same way, and records no decision when it is refused.
    assert submit(http, asset, cell_types=[TUMOR]).status_code == 201
    before = state(client, project, asset)
    response = complete(http, asset, cell_types=cell_types)
    assert response.status_code == 422 and sentence in response.json()["detail"]
    assert state(client, project, asset) == before


def test_more_cell_types_than_an_annotation_holds_are_refused(client, http, setup, monkeypatch):
    project, asset = setup
    monkeypatch.setattr(rules, "MAX_CELL_TYPES", 2)
    response = submit(http, asset, cell_types=TYPES)
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "An annotation holds at most 2 cell types, and this one has 3. "
        "Submit fewer classified objects."
    )
    assert state(client, project, asset) == (0, [], [])
    # The parts of a request are bounded while they arrive.
    response = http.post(
        f"/api/assets/{asset['id']}/review-mask",
        params={"base_revision": 0, "covered_labels": [0, 1, 2]},
        files={"cell_types": (None, "[]"), "mask": ("mask.bin", b"\0" * (HEIGHT * WIDTH + 1))},
    )
    assert response.status_code == 422 and "dimensions differ" in response.json()["detail"]
    response = http.post(
        f"/api/assets/{asset['id']}/review-mask",
        params={"base_revision": 0, "covered_labels": [0, 1, 2]},
        files={"mask": ("mask.bin", objects().tobytes())},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "Provide the cell types and the source-grid binary mask."
    assert state(client, project, asset) == (0, [], [])


def test_cell_types_describe_a_2d_image_only(client, http):
    project = client.post("/api/projects", {"name": "Volume", "labels": slides.LABELS})
    volume = np.zeros((4, 5, 3), dtype=np.float32)
    asset = http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "volume.nii.gz", "group_id": "case"},
        content=gzip.compress(nib.Nifti1Image(volume, np.eye(4)).to_bytes()),
    ).json()
    mask = np.ones(asset["spatial_shape"], dtype=np.uint8)
    review = {"base_revision": 0, "mask": mask.tolist(), "covered_labels": [0, 1, 2]}
    response = http.post(
        f"/api/assets/{asset['id']}/review",
        json=review | {"cell_types": [{"label_id": 1, "x": 0, "y": 0, "category": "Tumor"}]},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "Cell types describe the objects of a 2D image."
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 0
    assert client.post(f"/api/assets/{asset['id']}/review", review)["cell_types"] is None


def test_a_client_that_states_no_cell_types_keeps_those_of_objects_still_there(client, http, setup):
    project, asset = setup
    first = submit(http, asset, cell_types=TYPES).json()
    # A person edits the label map in a client that knows nothing of cell types: the tumor
    # nucleus grows, the immune one is erased, and the stroma is as it was.
    edited = objects()
    edited[2:14, 4:16] = 1
    edited[4:12, 30:40] = 0
    second = client.post(
        f"/api/assets/{asset['id']}/review",
        {"base_revision": 1, "mask": edited.tolist(), "covered_labels": [0, 1, 2]},
    )
    assert second["revision"] == 2 and second["cell_types"] == [TUMOR, FIBROBLAST]
    assert revisions(client, asset)[0] == first

    # Two objects of different types joined into one are no longer either of them.
    assert submit(http, asset, revision=2, cell_types=TYPES).status_code == 201
    joined = objects()
    joined[4:12, 14:30] = 1
    fourth = submit(http, asset, mask=joined, revision=3).json()
    assert fourth["cell_types"] == [FIBROBLAST]
    # Good without a change, from such a client, is recorded on the revision it reviewed.
    good = complete(http, asset, mask=joined, revision=4)
    assert good.status_code == 201 and good.json()["id"] == fourth["id"]
    assert len(revisions(client, asset)) == 4


def test_a_reviewers_correction_carries_and_changes_cell_types(client, http, setup):
    project, asset = setup
    slides.member(client, project, "annotator", "annotator")
    slides.member(client, project, "reviewer", "reviewer")
    slides.sign_in(http, "annotator")
    first = submit(http, asset, cell_types=TYPES).json()
    # Submitting is not reviewing.
    before = state(client, project, asset)
    assert complete(http, asset, cell_types=TYPES).status_code == 403
    slides.sign_in(http, "reviewer")
    reviewer = http.get("/api/auth/me").json()["id"]
    assert submit(http, asset, revision=1, cell_types=TYPES).status_code == 403
    # A cell type that was reviewed on an older revision is not applied to this one.
    stale = complete(http, asset, revision=2, cell_types=TYPES)
    assert stale.status_code == 409, stale.text
    assert state(client, project, asset) == before

    # Good with every object typed as it was, whichever of its pixels names it, changes nothing.
    elsewhere = [TUMOR | {"x": 6, "y": 4}, IMMUNE | {"x": 39, "y": 11}, FIBROBLAST]
    good = complete(http, asset, cell_types=elsewhere)
    assert good.status_code == 201, good.text
    assert good.json()["id"] == first["id"] and good.json()["cell_types"] == TYPES
    decision = client.get(f"/api/projects/{project['id']}/decisions")[-1]
    assert decision["annotation_id"] == first["id"] and decision["verdict"] == "accepted"

    # A changed type is a correction although no pixel changed: the next revision, by the
    # reviewer, with Good recorded on it.
    corrected = [TUMOR, IMMUNE | {"category": "Tumor"}, FIBROBLAST]
    response = complete(http, asset, cell_types=corrected, decision_id=decision["id"])
    assert response.status_code == 201, response.text
    second = response.json()
    assert second["revision"] == 2 and second["id"] != first["id"]
    assert second["reviewer"] == reviewer and second["mask_key"] == first["mask_key"]
    assert second["cell_types"] == corrected
    decision = client.get(f"/api/projects/{project['id']}/decisions")[-1]
    assert decision["annotation_id"] == second["id"] and decision["revision"] == 2
    # The reviewed revision is kept as it was submitted.
    assert revisions(client, asset)[0] == first

    # A correction of the label map carries the types of the objects that are still there
    # and drops the one whose object was erased.
    erased = objects()
    erased[30:40, 10:20] = 0
    response = complete(
        http, asset, mask=erased, revision=2, cell_types=corrected[:2], decision_id=decision["id"]
    )
    third = response.json()
    assert third["revision"] == 3 and third["cell_types"] == corrected[:2]
    assert [a["revision"] for a in revisions(client, asset)] == [1, 2, 3]


def inspect(http, asset, cell_types, mask=None, **answers):
    return http.post(
        f"/api/assets/{asset['id']}/inspections",
        headers={"X-Edit": json.dumps({"present": [1, 2]} | answers)},
        **body(objects() if mask is None else mask, cell_types),
    )


def test_a_submission_with_coverage_answers_states_cell_types_too(client, http, setup):
    project, asset = setup
    first = inspect(http, asset, TYPES, base_revision=0)
    assert first.status_code == 201, first.text
    assert first.json()["revision"] == 1 and first.json()["cell_types"] == TYPES
    # A changed type is accepted as a correction, and one that does not match is refused.
    wrong = inspect(http, asset, [TUMOR | {"x": 20}], base_revision=1, accept=True)
    assert wrong.status_code == 422 and "is not on a Nuclei object" in wrong.json()["detail"]
    changed = [TUMOR | {"category": "Immune"}, IMMUNE, FIBROBLAST]
    second = inspect(http, asset, changed, base_revision=1, accept=True)
    assert second.status_code == 201, second.text
    assert second.json()["revision"] == 2 and second.json()["cell_types"] == changed
    decision = client.get(f"/api/projects/{project['id']}/decisions")[-1]
    assert decision["annotation_id"] == second.json()["id"] and decision["verdict"] == "accepted"
    # They go beside a mask of the source grid, not beside an exported file or a draft.
    exported = http.post(
        f"/api/assets/{asset['id']}/inspections",
        params={"label_map": True},
        headers={"X-Edit": json.dumps({"base_revision": 2, "present": [1, 2]})},
        **body(objects(), TYPES),
    )
    assert exported.status_code == 422
    assert exported.json()["detail"] == "Send cell types beside the source-grid mask of the image."
    assert client.get(f"/api/assets/{asset['id']}")["revision"] == 2


def test_cell_types_are_refused_to_people_who_may_not_submit_or_review(client, http, setup):
    project, asset = setup
    assert submit(http, asset, cell_types=TYPES).status_code == 201
    before = state(client, project, asset)
    other = client.post("/api/projects", {"name": "Other", "labels": slides.LABELS})
    slides.member(client, other, "outsider", "manager")
    left = slides.member(client, project, "left", "manager")
    membership = next(
        m
        for m in client.get(f"/api/projects/{project['id']}/members")
        if m["user_id"] == left["id"]
    )
    client.request("DELETE", f"/api/projects/{project['id']}/members/{membership['id']}")
    for name in ("outsider", "left"):
        slides.sign_in(http, name)
        assert submit(http, asset, revision=1, cell_types=TYPES).status_code == 403
        assert complete(http, asset, cell_types=[TUMOR]).status_code == 403
        assert http.get(f"/api/assets/{asset['id']}/annotations").status_code == 403
    http.post("/api/auth/logout")
    assert submit(http, asset, revision=1, cell_types=TYPES).status_code == 401
    assert complete(http, asset, cell_types=[TUMOR]).status_code == 401
    slides.sign_in(http, "owner")
    assert state(client, project, asset) == before


def test_regions_of_an_image_keep_the_cell_types_inside_them(client, http, setup):
    project, asset = setup
    left = {"x": 0, "y": 0, "width": 24, "height": 16}
    right = {"x": 24, "y": 0, "width": 40, "height": 16}
    # What is stated outside the submitted region is left out, like the pixels there.
    first = submit_regions(http, asset, [left], cell_types=TYPES)
    assert first.status_code == 201, first.text
    assert first.json()["cell_types"] == [TUMOR]
    units = slides.units(client, project)
    history = client.get(f"/api/review-units/{units[0]['id']}/annotations")
    assert [u["cell_types"] for u in history] == [[TUMOR]]

    # Another region is added: the first keeps its revision and its cell type.
    second = submit_regions(http, asset, [right], revision=1, cell_types=[IMMUNE])
    assert second.json()["cell_types"] == [TUMOR, IMMUNE]
    units = slides.units(client, project)
    assert [u["revision"] for u in units] == [1, 1]
    store = http.app.state.services.store
    assert [
        [c.category for c in store.get(UnitAnnotation, u["annotation_id"]).cell_types]
        for u in units
    ] == [["Tumor"], ["Immune"]]

    # A changed type in one region is a new revision of that region only.
    both = [TUMOR | {"category": "Stromal"}, IMMUNE]
    third = submit_regions(http, asset, [left, right], revision=2, cell_types=both)
    assert third.json()["cell_types"] == both
    units = slides.units(client, project)
    assert [u["revision"] for u in units] == [2, 1]
    assert store.get(UnitAnnotation, units[0]["annotation_id"]).cell_types[0].category == "Stromal"
    # A region without typed objects has no list.
    below = {"x": 40, "y": 18, "width": 16, "height": 12}
    assert submit_regions(http, asset, [below], revision=3, cell_types=[]).status_code == 201
    unit = slides.units(client, project)[-1]
    assert store.get(UnitAnnotation, unit["annotation_id"]).cell_types is None


def test_a_region_holds_only_the_cell_types_inside_its_outline():
    # The left half of each row of a rectangle of four by two pixels.
    region = ImageRegion(x=10, y=20, width=4, height=2, runs=[(0, 2), (4, 6)])
    inside = CellType(label_id=1, x=11, y=21, category="Tumor")
    cells = [
        inside,
        CellType(label_id=1, x=13, y=21, category="Beside the outline"),
        CellType(label_id=1, x=9, y=20, category="Left of it"),
        CellType(label_id=1, x=11, y=22, category="Below it"),
    ]
    assert rules.within(cells, region) == [inside]
    assert rules.within(cells[1:], region) is None and rules.within(None, region) is None


def test_a_restored_revision_has_its_cell_types(client, http, setup):
    project, asset = setup
    first = submit(http, asset, cell_types=TYPES).json()
    assert (
        submit(http, asset, mask=np.zeros_like(objects()), revision=1, cell_types=[]).json()[
            "cell_types"
        ]
        is None
    )
    restored = client.post(
        f"/api/assets/{asset['id']}/restore",
        {"annotation_id": first["id"], "base_revision": 2, "reviewer": "me"},
    )
    assert restored["revision"] == 3 and restored["restored_from"] == first["id"]
    assert restored["cell_types"] == TYPES


def manifest(client, http, project, assets):
    job = client.post(
        f"/api/projects/{project['id']}/exports",
        {"asset_ids": [a["id"] for a in assets], "annotations": "all"},
    )
    client.wait(job["id"])
    with ZipFile(io.BytesIO(http.get(f"/api/jobs/{job['id']}/export").content)) as archive:
        return archive.read("manifest.json"), sorted(archive.namelist())


def test_cell_types_are_exported_only_with_the_revisions_that_have_them(client, http, setup):
    project, asset = setup
    region = {"x": 0, "y": 0, "width": 24, "height": 16}
    assert submit(http, asset).status_code == 201
    assert submit_regions(http, asset, [region], revision=1).status_code == 201
    # A project that never typed a cell: every entry holds what it held before, in the same
    # order, so its manifest is written as it always was.
    text, files = manifest(client, http, project, [asset])
    assert b"cell_types" not in text and b"cell type" not in text
    exported = json.loads(text)
    entry = exported["assets"][0]
    assert [list(a) for a in entry["annotations"]] == [ANNOTATION_KEYS] * 2
    assert [list(u) for u in entry["review_units"]] == [UNIT_KEYS]
    assert list(exported["conventions"]) == CONVENTIONS

    assert submit_regions(http, asset, [region], revision=2, cell_types=TYPES).status_code == 201
    text, with_types = manifest(client, http, project, [asset])
    exported = json.loads(text)
    entry = exported["assets"][0]
    # Only the revision that has cell types says so; no file is added for them.
    assert [list(a) for a in entry["annotations"]] == [
        ANNOTATION_KEYS,
        ANNOTATION_KEYS,
        ANNOTATION_KEYS[:10] + ["cell_types"] + ANNOTATION_KEYS[10:],
    ]
    assert entry["annotations"][2]["cell_types"] == [TUMOR]
    assert [u.get("cell_types") for u in entry["review_units"]] == [None, [TUMOR]]
    assert list(entry["review_units"][0]) == UNIT_KEYS
    assert list(exported["conventions"]) == [*CONVENTIONS, "cell_types"]
    assert "column x, row y" in exported["conventions"]["cell_types"]
    assert len(with_types) == len(files) + 2


def test_revisions_saved_before_cell_types_existed_are_read_as_they_are(client, http, setup):
    project, asset = setup
    saved = submit(http, asset).json()
    store = http.app.state.services.store
    with store.transaction() as session:
        for kind in ("Annotation", "UnitAnnotation"):
            for identifier, data in session.connection.execute(
                "SELECT id, data FROM records WHERE kind=?", (kind,)
            ).fetchall():
                record = json.loads(data)
                del record["cell_types"]
                session.connection.execute(
                    "UPDATE records SET data=? WHERE id=?", (json.dumps(record), identifier)
                )
    assert store.get(Annotation, saved["id"]).cell_types is None
    assert revisions(client, asset)[0]["cell_types"] is None
    # Such a revision is reviewed, corrected and given cell types like any other.
    assert complete(http, asset).json()["id"] == saved["id"]
    assert complete(http, asset, cell_types=[TUMOR]).json()["cell_types"] == [TUMOR]


class Outline:
    def predict(self, image, labels, prompt, model):
        from monailabel.core.ports import Prediction

        return Prediction(objects())


def test_training_and_evaluation_read_the_label_map_and_never_the_cell_types(client, http, setup):
    project, typed = setup
    # Each image with cell types has a twin with the same pixels and label map and none.
    plain = add_image(http, project, "plain")
    held_typed = add_image(http, project, "held-typed", seed=1, split="validation")
    held_plain = add_image(http, project, "held-plain", seed=1, split="validation")
    for asset, cell_types in ((typed, TYPES), (plain, []), (held_typed, TYPES), (held_plain, [])):
        assert submit(http, asset, cell_types=cell_types).status_code == 201
        assert complete(http, asset, cell_types=cell_types).status_code == 201
    assert [bool(revisions(client, a)[0]["cell_types"]) for a in (typed, plain)] == [True, False]

    # No contract that a trainer or an evaluation reads has a place for them.
    assert "cell_types" not in Sample.model_fields
    assert "cell_types" in ReviewRequest.model_fields
    prefix = f"/api/projects/{project['id']}"
    record = slides.learner(client, project)
    result = client.wait(client.post(prefix + f"/learners/{record['id']}/train", {})["id"])
    services = http.app.state.services
    snapshot = services.store.get(Snapshot, result["snapshot_id"])
    assert "Tumor" not in snapshot.model_dump_json()
    samples = {s.asset_id: s for s in snapshot.samples}
    assert set(samples) == {a["id"] for a in (typed, plain, held_typed, held_plain)}
    assert samples[typed["id"]].mask_key == samples[plain["id"]].mask_key
    ordered = [samples[a["id"]] for a in (typed, plain, held_typed, held_plain)]
    with SampleArrays(services.artifacts, ordered, [0, 1], lambda: None) as arrays:
        (image, mask), (twin_image, twin_mask) = arrays[0], arrays[1]
        (held_image, held_mask), (held_twin_image, held_twin_mask) = arrays[2], arrays[3]
    np.testing.assert_array_equal(image, twin_image)
    np.testing.assert_array_equal(mask, twin_mask)
    np.testing.assert_array_equal(held_image, held_twin_image)
    np.testing.assert_array_equal(held_mask, held_twin_mask)

    # A held-out image scores the same with cell types as its twin without.
    fixture = client.post(
        prefix + "/models",
        {
            "name": "Fixture model",
            "provider": "http-mask",
            "label_ids": [0, 1, 2],
            "config": {"url": "http://unused.test/predict"},
        },
    )
    services.models.providers["http-mask"] = Outline()
    pair = {"candidate_id": result["model_id"], "baseline_id": fixture["id"]}
    # The fixture stands in for a mask service outside the server, which needs approval.
    scored = client.wait(client.post(prefix + "/evaluate", pair | {"allow_remote": True})["id"])
    comparison = client.get("/api/evaluations/" + scored["evaluation_id"])
    assert "Tumor" not in json.dumps(comparison)
    cases = {c["asset_id"]: c for c in comparison["cases"]}
    assert set(cases) == {held_typed["id"], held_plain["id"]}
    for score in ("candidate_dice", "baseline_dice"):
        assert cases[held_typed["id"]][score] == cases[held_plain["id"]][score]
    assert cases[held_typed["id"]]["baseline_dice"] == 1
