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

"""Display changes preserve annotation identities, revisions and training snapshots."""

import colorsys
import re

import pytest
from volume_fixture import reference_mask

from monailabel.core.chat import ChatMessage, ToolCall
from monailabel.core.colors import (
    anatomical_colors,
    anatomy_color,
    default_color,
    shade,
    standard_colors,
)
from monailabel.core.models import Label, ModelRecord, Snapshot


def test_anatomical_defaults_and_explicit_overrides():
    assert Label(id=1, name="Spleen").color == "#9d6ca2"
    assert Label(id=2, name="Liver").color == "#dd8265"
    assert Label(id=0, name="Background").color == "#000000"
    assert Label(id=1, name="Spleen", color="#00ff00").color == "#00ff00"
    assert default_color("kidney_left", 8) == default_color("Left kidney", 2)
    assert default_color("unknown finding", 1) == "#3f9c80"


def test_a_standard_color_is_for_a_name_the_anatomy_table_or_a_family_of_it_has():
    assert anatomy_color("Spleen") == "#9d6ca2"
    assert anatomy_color("kidney_left") == anatomy_color("Left kidney") == "#b96653"
    # A model's own name for an entry of the table.
    assert anatomy_color("lung_upper_lobe_right") == anatomy_color("Superior lobe of right lung")
    assert anatomy_color("Left clavicula") == anatomy_color("left clavicle")
    assert anatomy_color("unknown finding") is None
    # A word inside another word marks no family, and neither does a word of many meanings.
    for name in ("Intervertebral space", "Optic disc", "Trunk", "Lesion", "Cystic duct"):
        assert anatomy_color(name) is None, name
    # Names are kept as they were given, and one without a standard color is left out.
    assert standard_colors(["Spleen", "unknown finding", "liver"]) == {
        "Spleen": "#9d6ca2",
        "liver": "#dd8265",
    }
    # A label is always drawn: without a standard color it gets one by its ID.
    assert default_color("unknown finding", 1) == "#3f9c80"
    assert default_color("Spleen", 4) == "#9d6ca2"


def test_every_name_a_pretrained_model_segments_has_a_standard_color():
    from monailabel.server.recipes import total_targets, vista_targets

    table = set(anatomical_colors().values())
    vocabularies = {
        "vista3d": list(vista_targets()),
        "totalsegmentator-ct": list(total_targets("totalsegmentator-ct")),
        "totalsegmentator-mr": list(total_targets("totalsegmentator-mr")),
    }
    for provider, names in vocabularies.items():
        assert len(names) >= 50, provider
        colors = standard_colors(names)
        assert not [name for name in names if name not in colors], provider
        assert all(re.fullmatch("#[0-9a-f]{6}", color) for color in colors.values())
        # The members of a family are told apart: no two names that the table does not
        # list share a shade.
        shades = [color for color in colors.values() if color not in table]
        assert len(shades) > 20 and len(set(shades)) == len(shades), provider
    # A name the table does not list takes the color of its family there.
    families = {
        "Vertebrae L3": "lumbar vertebral column",
        "vertebrae_T7": "thoracic vertebral column",
        "Vertebrae C2": "cervical vertebral column",
        "Sacrum": "bone",
        "Left rib 5": "ribs",
        "humerus_right": "skeleton of upper limb",
        "Left femur": "skeleton of lower limb",
        "costal_cartilages": "cartilage",
        "intervertebral_discs": "cartilage",
        "Inferior vena cava": "vein",
        "iliac_vena_left": "vein",
        "Right subclavian artery": "artery",
        "Brachiocephalic trunk": "artery",
        "gluteus_medius_left": "muscles of lower limb",
        "Right autochthon": "muscle",
        "Left kidney cyst": "cyst",
        "Lung tumor": "mass",
        "Left atrial appendage": "left atrium",
    }

    def parts(color):
        red, green, blue = (int(color[index : index + 2], 16) / 255 for index in (1, 3, 5))
        return colorsys.rgb_to_hls(red, green, blue)

    for name, family in families.items():
        hue, lightness, saturation = parts(anatomy_color(name))
        base = parts(anatomical_colors()[family])
        # A shade of it: close in hue, as saturated, and not far in lightness.
        assert min(abs(hue - base[0]), 1 - abs(hue - base[0])) < 0.03, name
        assert abs(saturation - base[2]) < 0.02, name
        assert abs(lightness - base[1]) <= 0.21 and 0.29 < lightness < 0.91, name
    # Neighbors are several shades apart, and every member of a row is its own.
    rows = [
        [f"Vertebrae L{number}" for number in range(1, 6)],
        [f"Vertebrae T{number}" for number in range(1, 13)],
        [f"Vertebrae C{number}" for number in range(1, 8)],
        [f"Left rib {number}" for number in range(1, 13)],
        [f"rib_right_{number}" for number in range(1, 13)],
    ]
    for row in rows:
        shades = [anatomy_color(name) for name in row]
        assert len(set(shades)) == len(row), row
        for one, next_one in zip(shades, shades[1:], strict=False):
            assert abs(parts(one)[1] - parts(next_one)[1]) > 0.05, row
    # The same name is the same color however a model spells it, and every time.
    assert (
        anatomy_color("rib_left_3")
        == anatomy_color("Left rib 3")
        == shade(anatomical_colors()["ribs"], "left rib 3")
    )
    assert anatomy_color("vertebrae_L3") == anatomy_color("Vertebrae L3")
    assert anatomy_color("Left rib 3") != anatomy_color("Right rib 3")
    # A name the table lists keeps the table's color.
    assert anatomy_color("Sternum") == anatomical_colors()["sternum"]
    assert anatomy_color("Aorta") == anatomical_colors()["aorta"]
    # A new label gets the color its name showed before it was a label.
    for names in vocabularies.values():
        for number, name in enumerate(names, start=1):
            assert default_color(name, number) == standard_colors([name])[name]
            assert Label(id=number, name=name).color == anatomy_color(name)


def test_names_that_are_no_label_yet_come_with_their_standard_colors(http, client):
    project = client.post("/api/projects", {"name": "Imported volumes"})
    prefix = f"/api/projects/{project['id']}"
    vista = ModelRecord(
        project_id=project["id"], name="VISTA3D", provider="vista3d", read_only=True, label_ids=[0]
    )
    with http.app.state.services.store.transaction() as session:
        session.insert(vista)
    # What a run of Generate masks can name: each name the table has, in its color.
    offered = client.get(prefix + "/agents")["models"][0]
    assert offered["colors"]["Spleen"] == "#9d6ca2"
    assert offered["colors"]["Left kidney"] == anatomy_color("Left kidney")
    # Every name comes with one, also where the table has only its family.
    assert set(offered["colors"]) == set(offered["names"])
    assert offered["colors"]["Vertebrae L5"] == anatomy_color("Vertebrae L5")
    # What a viewer's label menu lists for the model: the same names in the same colors.
    listed = next(m for m in client.get(prefix + "/models") if m["id"] == vista.id)
    assert set(listed["target_colors"]) == set(listed["supported_targets"])
    assert {name.casefold(): color for name, color in listed["target_colors"].items()} == {
        name.casefold(): color for name, color in offered["colors"].items()
    }
    # What a model can be trained for, and what a public dataset holds.
    recipes = {recipe["id"]: recipe for recipe in client.get(prefix + "/recipes")}
    for recipe in ("vista3d", "totalsegmentator-ct"):
        colors = recipes[recipe]["target_colors"]
        assert colors["spleen"] == "#9d6ca2"
        assert set(colors) == set(recipes[recipe]["supported_targets"])
    assert recipes["monai-unet"]["target_colors"] == {}
    templates = client.get(prefix + "/dataset-templates")
    with_targets = [template for template in templates if template["targets"]]
    assert with_targets
    for template in templates:
        assert set(template["target_colors"]) <= set(template["targets"])
    assert any(template["target_colors"] for template in with_targets)
    # Nothing of this is a label of the project.
    assert client.get(prefix)["labels"] == project["labels"]
    # A name that becomes a label is drawn in the color it was offered in.
    for name in ("Vertebrae L5", "Left rib 3", "Spleen"):
        version = client.get(prefix)["version"]
        client.post(prefix + "/labels", {"name": name, "base_version": version})
    added = {label["name"]: label["color"] for label in client.get(prefix)["labels"]}
    for name in ("Vertebrae L5", "Left rib 3", "Spleen"):
        assert added[name].lower() == offered["colors"][name]


def test_color_update_is_revision_checked_presentation_only(client, http, seeded):
    setup, assets = seeded
    project_id = setup["project_id"]
    prefix = f"/api/projects/{project_id}"
    project = client.get(prefix)
    asset = next(item for item in assets if item["split"] == "train")
    annotation = client.post(
        f"/api/assets/{asset['id']}/review",
        {
            "base_revision": 0,
            "mask": reference_mask(asset["id"]),
            "covered_labels": [0, 1, 2],
        },
    )
    client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})
    service = http.app.state.services
    snapshot = service.datasets.snapshot(project_id)
    before_assets = client.get(prefix + "/assets")
    before_models = client.get(prefix + "/models")
    mask_path = f"/api/annotations/{annotation['id']}/mask.bin"
    mask = http.get(mask_path).content
    target = project["labels"][1]
    request = {
        "targets": [target["name"].lower()],
        "color": "#AbCDeF",
        "base_version": project["version"],
    }
    updated = client.request("PATCH", prefix + "/label-colors", request)
    assert updated["labels"][1] == {**target, "color": "#abcdef"}
    assert updated == {
        **project,
        "labels": [project["labels"][0], updated["labels"][1], *project["labels"][2:]],
        "version": project["version"] + 1,
    }
    assert http.patch(prefix + "/label-colors", json=request).status_code == 409
    restored = client.request(
        "PATCH",
        prefix + "/label-colors",
        {**request, "color": None, "base_version": updated["version"]},
    )
    assert restored["labels"][1]["color"] == default_color(target["name"], target["id"])
    assert client.get(prefix + "/assets") == before_assets
    assert client.get(prefix + "/models") == before_models
    assert http.get(mask_path).content == mask
    assert service.store.get(Snapshot, snapshot.id) == snapshot


@pytest.mark.parametrize("target", ["Background", "Unknown organ", " "])
def test_color_updates_reject_nonexistent_foreground_labels(client, http, target):
    project = client.post(
        "/api/projects",
        {
            "name": "Colors",
            "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}],
        },
    )
    prefix = f"/api/projects/{project['id']}"
    reply = http.patch(
        prefix + "/label-colors",
        json={"targets": [target], "color": "#0000ff", "base_version": project["version"]},
    )
    assert reply.status_code == 422
    assert client.get(prefix) == project


def test_color_prompt_persists_for_reviewer_without_inference(client, http):
    project = client.post(
        "/api/projects",
        {
            "name": "Colors",
            "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}],
        },
    )
    prefix = f"/api/projects/{project['id']}"
    reviewer = client.post(
        "/api/auth/users", {"username": "color-reviewer", "password": "test-password-1234"}
    )
    client.request("PUT", prefix + "/members", {"user_id": reviewer["id"], "roles": ["reviewer"]})
    other = client.post("/api/projects", {"name": "Other"})
    http.post(
        "/api/auth/login", json={"username": "color-reviewer", "password": "test-password-1234"}
    )
    http.app.state.services.assistants.provider.queue.append(
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="color",
                    name="set_label_color",
                    arguments={"targets": ["spleen"], "color": "#0000ff"},
                )
            ],
        )
    )
    reply = client.post(prefix + "/assistant", {"message": "change spleen color to blue"})
    assert reply["job_id"] is None
    assert reply["data"]["project"]["labels"][1]["color"] == "#0000ff"
    assert client.get(prefix)["labels"][1]["color"] == "#0000ff"
    assert client.get(prefix + "/jobs") == []
    http.app.state.services.assistants.provider.queue.append(
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="restore",
                    name="set_label_color",
                    arguments={"targets": ["spleen"], "color": "anatomical"},
                )
            ],
        )
    )
    restored = client.post(prefix + "/assistant", {"message": "restore anatomical spleen color"})
    assert restored["data"]["project"]["labels"][1]["color"] == "#9d6ca2"
    assert (
        http.patch(
            f"/api/projects/{other['id']}/label-colors",
            json={"targets": ["Spleen"], "color": "#0000ff", "base_version": other["version"]},
        ).status_code
        == 403
    )
