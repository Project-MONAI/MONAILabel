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

"""A manager gives a project one more label by name."""

import nibabel as nib
import numpy as np
import pytest

from monailabel.core.colors import default_color
from monailabel.core.models import ImageRegion, Project, ReviewDecision
from monailabel.core.review_units import RegionScope, ReviewUnit, UnitAnnotation

PASSWORD = "test-password-1234"
BACKGROUND = {"id": 0, "name": "Background"}


def create(client, *names, **extra):
    labels = [BACKGROUND, *({"id": i, "name": name} for i, name in enumerate(names, 1))]
    return client.post("/api/projects", {"name": "Labels", "labels": labels} | extra)


def add(http, project, name, version=None):
    return http.post(
        f"/api/projects/{project['id']}/labels",
        json={"name": name, "base_version": project["version"] if version is None else version},
    )


def names(project):
    return [(label["id"], label["name"]) for label in project["labels"]]


def test_a_project_without_a_label_gets_its_first_one(http, client):
    # As the page creates a project when no structure is chosen: Background alone.
    made = client.post("/api/projects", {"name": "Bare"})
    assert names(made) == [(0, "Background")]
    response = add(http, made, "  pancreas   tail ")
    assert response.status_code == 201, response.text
    saved = response.json()
    # One more label, named as it was typed with a capital and single spaces.
    assert names(saved) == [(0, "Background"), (1, "Pancreas tail")]
    assert saved["labels"][1]["color"] == default_color("Pancreas tail", 1)
    assert saved["version"] == made["version"] + 1
    assert saved["label_id_high_watermark"] == 1
    # It names no model and changes nothing else of the project.
    changed = {key for key in saved if saved[key] != made[key]}
    assert changed == {"labels", "version", "label_id_high_watermark"}
    assert client.get(f"/api/projects/{made['id']}") == saved
    # The next one follows it.
    assert names(add(http, saved, "Lesion").json())[-1] == (2, "Lesion")


@pytest.mark.parametrize(
    "name", ["spleen", "SPLEEN", " Spleen ", "left_kidney", "Left-Kidney", "background"]
)
def test_a_name_the_project_has_is_refused(http, client, name):
    made = create(client, "Spleen", "Left kidney")
    response = add(http, made, name)
    assert response.status_code == 422
    taken = {"spleen": "Spleen", "background": "Background"}.get(
        name.strip().lower(), "Left kidney"
    )
    assert response.json()["detail"] == f'"{taken}" is already a label of this project.'
    assert client.get(f"/api/projects/{made['id']}") == made


@pytest.mark.parametrize("name", ["", "   ", "x" * 81])
def test_a_label_needs_a_name_of_at_most_80_characters(http, client, name):
    made = create(client, "Spleen")
    response = add(http, made, name)
    assert response.status_code == 422
    if name.isspace():
        assert response.json()["detail"] == "Name the label."
    assert client.get(f"/api/projects/{made['id']}") == made
    assert add(http, made, "x" * 80).status_code == 201


def test_a_label_is_added_to_the_project_that_was_shown(http, client):
    made = create(client, "Spleen")
    first = add(http, made, "Liver")
    assert first.status_code == 201
    # The page that still shows the earlier project is told to refresh.
    stale = add(http, made, "Kidney")
    assert stale.status_code == 409
    assert stale.json()["detail"] == "Project changed. Refresh before adding a label."
    assert names(client.get(f"/api/projects/{made['id']}")) == names(first.json())


def test_adding_a_label_is_a_managers(http, client):
    made = create(client, "Spleen")
    other = create(client, "Liver")
    path = f"/api/projects/{made['id']}/labels"
    body = {"name": "Lesion", "base_version": made["version"]}
    for username, roles, project in (
        ("annotator", ["annotator"], made),
        ("reviewer", ["reviewer"], made),
        ("both", ["annotator", "reviewer"], made),
        ("elsewhere", ["manager"], other),
        ("manager", ["manager"], made),
    ):
        user = client.post("/api/auth/users", {"username": username, "password": PASSWORD})
        client.request(
            "PUT",
            f"/api/projects/{project['id']}/members",
            {"user_id": user["id"], "roles": roles},
        )
    http.post("/api/auth/logout")
    assert http.post(path, json=body).status_code == 401
    for username in ("annotator", "reviewer", "both", "elsewhere"):
        login = http.post("/api/auth/login", json={"username": username, "password": PASSWORD})
        assert login.status_code == 200
        assert http.post(path, json=body).status_code == 403, username
        http.post("/api/auth/logout")
    http.post("/api/auth/login", json={"username": "owner", "password": PASSWORD})
    assert client.get(f"/api/projects/{made['id']}") == made
    http.post("/api/auth/logout")
    http.post("/api/auth/login", json={"username": "manager", "password": PASSWORD})
    assert http.post(path, json=body).status_code == 201


def test_a_project_holds_31_labels_besides_background(http, client):
    made = create(client, *(f"Label {number}" for number in range(1, 31)))
    full = add(http, made, "One more")
    assert full.status_code == 201
    assert len(full.json()["labels"]) == 32
    refused = add(http, full.json(), "Too many")
    assert refused.status_code == 422
    assert refused.json()["detail"] == "This project has reached its 32-label limit."


def test_the_id_of_a_removed_label_is_never_given_again(http, client):
    made = create(client, "Spleen")
    store = http.app.state.services.store
    # As a cleanup leaves a project whose labels 2 to 7 were removed with their samples.
    with store.transaction() as session:
        project = session.get(Project, made["id"])
        session.update(project.model_copy(update={"label_id_high_watermark": 7}))
    saved = add(http, made, "Lesion").json()
    assert names(saved)[-1] == (8, "Lesion")
    assert saved["label_id_high_watermark"] == 8
    # A mask holds one byte a voxel: after 255 there is no ID left.
    with store.transaction() as session:
        project = session.get(Project, made["id"])
        session.update(project.model_copy(update={"label_id_high_watermark": 255}))
    refused = add(http, saved, "Cyst")
    assert refused.status_code == 422
    assert "no unused label IDs left" in refused.json()["detail"]
    assert names(client.get(f"/api/projects/{made['id']}")) == names(saved)


def use(client, project):
    found = client.get(f"/api/projects/{project['id']}/label-use")
    return {item["label_id"]: (item["cases"], item["accepted"]) for item in found}


def test_a_label_counts_the_cases_whose_saved_mask_covers_it(http, client):
    made = create(client, "Spleen", "Liver", "Lesion")
    assert use(client, made) == {1: (0, 0), 2: (0, 0), 3: (0, 0)}
    assets = []
    for number in range(3):
        image = np.full((6, 6, 6), number, dtype=np.float32)
        response = http.post(
            f"/api/projects/{made['id']}/assets/upload",
            params={"name": f"scan-{number}.nii", "group_id": f"patient-{number}"},
            content=nib.Nifti1Image(image, np.eye(4)).to_bytes(),
        )
        assert response.status_code == 201, response.text
        assets.append(response.json())

    def submit(asset, revision, covered):
        mask = np.zeros((6, 6, 6), dtype=np.uint8)
        mask[1:3, 1:3, 1:3] = 1
        return client.post(
            f"/api/assets/{asset['id']}/review",
            {"base_revision": revision, "covered_labels": covered, "mask": mask.tolist()},
        )

    def decide(annotation, verdict):
        client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": verdict})

    # A submitted mask counts for the labels it covers, whether or not they are in it.
    first = submit(assets[0], 0, [0, 1, 2])
    assert use(client, made) == {1: (1, 0), 2: (1, 0), 3: (0, 0)}
    decide(first, "accepted")
    second = submit(assets[1], 0, [0, 1])
    assert use(client, made) == {1: (2, 1), 2: (1, 1), 3: (0, 0)}
    # The latest decision on a mask is the one that holds.
    decide(second, "changes_requested")
    assert use(client, made) == {1: (2, 1), 2: (1, 1), 3: (0, 0)}
    # A case counts once, by its current revision: a new one is not accepted yet.
    submit(assets[0], 1, [0, 1])
    assert use(client, made) == {1: (2, 0), 2: (0, 0), 3: (0, 0)}
    # Background is no label to count, and another project sees none of this.
    assert 0 not in use(client, made)
    assert use(client, create(client, "Spleen")) == {1: (0, 0)}


def test_a_case_annotated_in_regions_counts_once_and_is_accepted_when_each_region_is(http, client):
    made = create(client, "Tumor", "Stroma")
    image = np.zeros((6, 6, 6), dtype=np.float32)
    asset = http.post(
        f"/api/projects/{made['id']}/assets/upload",
        params={"name": "slide.nii"},
        content=nib.Nifti1Image(image, np.eye(4)).to_bytes(),
    ).json()
    store = http.app.state.services.store
    user = client.get("/api/auth/me")["id"]

    def region(number, covered, verdict=None):
        scope = RegionScope(region=ImageRegion(x=number * 8, y=0, width=8, height=8))
        unit = ReviewUnit(
            project_id=made["id"],
            asset_id=asset["id"],
            name=f"Region {number}",
            scope=scope,
            label_ids=[0, 1, 2],
            revision=1,
        )
        saved = UnitAnnotation(
            project_id=made["id"],
            asset_id=asset["id"],
            unit_id=unit.id,
            revision=1,
            source_revision=1,
            source_annotation_id="",
            scope=scope,
            covered_labels=covered,
            image_key="image",
            mask_key="mask",
            created_by=user,
        )
        with store.transaction() as session:
            session.insert(unit.model_copy(update={"annotation_id": saved.id}))
            session.insert(saved)
            if verdict:
                session.insert(
                    ReviewDecision(
                        project_id=made["id"],
                        asset_id=asset["id"],
                        annotation_id=saved.id,
                        revision=1,
                        reviewer_id=user,
                        verdict=verdict,
                    )
                )

    region(0, [0, 1], "accepted")
    assert use(client, made) == {1: (1, 1), 2: (0, 0)}
    # A second region of the same case: one case still, and no longer wholly accepted.
    region(1, [0, 1, 2])
    assert use(client, made) == {1: (1, 0), 2: (1, 0)}
    region(2, [0, 2], "accepted")
    assert use(client, made) == {1: (1, 0), 2: (1, 0)}


def test_any_member_reads_the_use_of_labels(http, client):
    made = create(client, "Spleen")
    path = f"/api/projects/{made['id']}/label-use"
    reader = client.post("/api/auth/users", {"username": "reader", "password": PASSWORD})
    client.post("/api/auth/users", {"username": "stranger", "password": PASSWORD})
    client.request(
        "PUT",
        f"/api/projects/{made['id']}/members",
        {"user_id": reader["id"], "roles": ["annotator"]},
    )
    http.post("/api/auth/logout")
    assert http.get(path).status_code == 401
    http.post("/api/auth/login", json={"username": "reader", "password": PASSWORD})
    assert http.get(path).json() == [{"label_id": 1, "cases": 0, "accepted": 0}]
    http.post("/api/auth/logout")
    http.post("/api/auth/login", json={"username": "stranger", "password": PASSWORD})
    assert http.get(path).status_code == 403
