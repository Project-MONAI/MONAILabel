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

"""What the server says about a sample under review, read strictly and put into words.

The Slicer panel shows these beside the mask: what a revision changed, a model's mask,
structure coverage and pins. A mask read for comparison is looked at only. Nothing here
hands one back to be edited, saved or submitted.
"""

import re
from collections.abc import Sequence
from datetime import datetime, tzinfo
from typing import Any

import numpy as np
from numpy.typing import NDArray

UNREADABLE = "The server's answer could not be read. Reopen the sample."
MOVED = "A newer revision was submitted. Reopen the sample to review it."
# The words of the coverage form in the web page.
COVERAGE = {
    "present": "Present",
    "absent": "Confirmed absent",
    "uncertain": "Uncertain",
    "uninspected": "Uninspected",
}
ANSWERS = ("present", "absent", "uncertain")
NOTE_LENGTH = 1000
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,128}")
# The only masks a comparison is read from, by what the answer names.
MASKS = {
    "annotation": "/api/annotations/{}/mask.bin",
    "proposal": "/api/proposals/{}/model-mask.bin",
}


def must(condition: object) -> None:
    if not condition:
        raise ValueError(UNREADABLE)


def whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def identifier(value: object) -> bool:
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def position(value: object) -> list[int]:
    """Zero-based source indices I, J, K of a voxel."""
    if not isinstance(value, list) or len(value) != 3 or not all(whole(v) for v in value):
        raise ValueError(UNREADABLE)
    return [int(v) for v in value]


def current(answer: Any, asset_id: str, revision: int) -> None:
    """An answer about another revision than the one in the viewer is not shown."""
    must(isinstance(answer, dict) and answer.get("asset_id") == asset_id)
    if answer.get("revision") != revision:
        raise ValueError(MOVED)


def mask_path(kind: object, key: object, mask: object) -> str:
    """Where a comparison mask is read: the revision or proposal named, never another address."""
    if not isinstance(kind, str) or kind not in MASKS or not identifier(key):
        raise ValueError("This comparison cannot be shown in the viewer.")
    path = MASKS[kind].format(key)
    if mask != path:
        raise ValueError("This comparison cannot be shown in the viewer.")
    return path


def overlay(content: bytes, shape: Sequence[int]) -> NDArray[np.uint8]:
    """The label map of a comparison, refused unless it fits the source grid. Read-only."""
    if len(content) != int(np.prod(shape)):
        raise ValueError("The comparison mask does not fit this image.")
    return np.frombuffer(content, dtype=np.uint8).reshape(tuple(shape))


def count(item: Any) -> dict[str, int]:
    must(isinstance(item, dict))
    must(whole(item.get("label_id")) and whole(item.get("added")) and whole(item.get("removed")))
    return {"label_id": item["label_id"], "added": item["added"], "removed": item["removed"]}


def model_name(item: Any) -> str:
    must(isinstance(item, dict) and isinstance(item.get("models"), list))
    return " + ".join(str(model.get("name")) for model in item["models"]) or "Model"


def changes(answer: Any, annotation_id: str) -> dict[str, Any]:
    """What differs from the earlier revision, or from one model mask."""
    must(isinstance(answer, dict) and answer.get("annotation_id") == annotation_id)
    against = answer.get("against")
    if not against:
        return {"against": None, "labels": [], "places": [], "omitted": 0}
    must(isinstance(against, dict))
    kind = against.get("kind")
    key = against.get("proposal_id" if kind == "proposal" else "annotation_id")
    path = mask_path(kind, key, against.get("mask"))
    must(isinstance(answer.get("labels"), list) and isinstance(answer.get("places"), list))
    # An earlier revision is named by its number. A model mask has none.
    must(kind == "proposal" or whole(against.get("revision")))
    omitted = answer.get("omitted")
    return {
        "against": {
            "kind": kind,
            "id": key,
            "revision": against.get("revision") if kind == "annotation" else None,
            "name": model_name(against) if kind == "proposal" else "",
            "path": path,
        },
        "labels": [
            count(item) | {"name": str(item.get("name") or item["label_id"])}
            for item in answer["labels"]
        ],
        "places": [
            count(item) | {"position": position(item.get("position"))} for item in answer["places"]
        ],
        "omitted": omitted if whole(omitted) else 0,
    }


def number(value: int) -> str:
    return f"{value:,}"


def change_lines(found: dict[str, Any]) -> list[str]:
    """One line of the summary for each label that differs."""
    return [
        f"{label['name']}: {number(label['added'])} "
        f"{'voxel' if label['added'] == 1 else 'voxels'} added, "
        f"{number(label['removed'])} removed"
        for label in found["labels"]
        if label["added"] or label["removed"]
    ]


def place_text(place: Sequence[int]) -> str:
    """A voxel as Slicer's Data Probe names it: zero-based source indices."""
    return f"I {place[0]}, J {place[1]}, K {place[2]}"


def place_name(place: dict[str, Any], found: dict[str, Any]) -> str:
    """A changed slice, with what its label gained and lost there."""
    names = {label["label_id"]: label["name"] for label in found["labels"]}
    name = names.get(place["label_id"], f"Label {place['label_id']}")
    return (
        f"K {place['position'][2]} · {name} +{number(place['added'])} −{number(place['removed'])}"
    )


def when(created: str, zone: tzinfo | None = None) -> str:
    """The minute a model mask was made, in the time of this computer. Empty if unreadable."""
    try:
        made = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return ""
    return made.astimezone(zone).strftime("%Y-%m-%d %H:%M") if made.tzinfo else ""


def model_mask(item: Any) -> dict[str, Any]:
    name = model_name(item)
    must(isinstance(item.get("label_ids"), list))
    created = item.get("created_at")
    return {
        "proposal_id": item.get("proposal_id"),
        "name": name,
        "created_at": created if isinstance(created, str) else "",
        "path": mask_path("proposal", item.get("proposal_id"), item.get("mask")),
    }


def model_masks(answer: Any, asset_id: str, revision: int) -> dict[str, Any]:
    """The model masks the server holds for the sample, and the models that can add one."""
    current(answer, asset_id, revision)
    must(isinstance(answer.get("predictions"), list) and isinstance(answer.get("models"), list))
    models = []
    for model in answer["models"]:
        must(isinstance(model, dict) and identifier(model.get("id")))
        models.append({"id": model["id"], "name": str(model.get("name"))})
    return {
        "origin": model_mask(answer["origin"]) if answer.get("origin") else None,
        "predictions": [model_mask(item) for item in answer["predictions"]],
        "models": models,
    }


def coverage(answer: Any, asset_id: str, revision: int) -> dict[str, Any]:
    """Each project structure in the submitted revision, with what was inspected."""
    current(answer, asset_id, revision)
    must(isinstance(answer.get("structures"), list))
    structures = []
    for item in answer["structures"]:
        must(isinstance(item, dict) and whole(item.get("label_id")) and item["label_id"] > 0)
        state = item.get("state")
        structures.append(
            {
                "label_id": item["label_id"],
                "name": str(item.get("name") or item["label_id"]),
                "state": state if state in COVERAGE else "uninspected",
            }
        )
    return {"recordable": answer.get("recordable") is True, "structures": structures}


def structure_text(structure: dict[str, Any], answer: str | None) -> str:
    text = f"{structure['name']} · {COVERAGE[structure['state']]}"
    return f"{text} · your answer: {COVERAGE[answer]}" if answer in ANSWERS else text


def structure_place(mask: NDArray[np.uint8], label_id: int) -> list[int] | None:
    """A voxel of a structure on the slice where it is largest. None when the mask has none.

    The mask is the one in the viewer, so edits that are not submitted yet count.
    """
    found = mask == label_id
    counts = found.sum(axis=(0, 1))
    k = int(np.argmax(counts))
    if not counts[k]:
        return None
    # The voxel in the middle of the structure's voxels on that slice.
    voxels = np.argwhere(found[:, :, k])
    i, j = voxels[(len(voxels) + 1) // 2 - 1]
    return [int(i), int(j), k]


def coverage_edit(
    structures: list[dict[str, Any]],
    answers: dict[int, str],
    mask: NDArray[np.uint8],
    base_revision: int,
    proposal_id: str | None = None,
    review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The coverage answers as the inspection route takes them.

    They are checked against the mask in the viewer first, so that an answer the server
    would refuse is named at once. `review` holds a reviewer's `decision_id` and `comment`:
    the submission then records Good for the inspected structures.
    """
    edit: dict[str, Any] = {
        "base_revision": base_revision,
        "present": [],
        "absent": [],
        "uncertain": [],
    }
    held = {int(value) for value in np.unique(mask)}
    for structure in structures:
        answer = answers.get(structure["label_id"])
        if answer not in ANSWERS:
            continue
        has = structure["label_id"] in held
        if answer == "present" and not has:
            raise ValueError(f"{structure['name']} is marked present, but the mask has none of it.")
        if answer == "absent" and has:
            raise ValueError(f"{structure['name']} is marked absent, but the mask still has it.")
        edit[answer].append(structure["label_id"])
    if not edit["present"] and not edit["absent"]:
        raise ValueError("Mark at least one label present or absent.")
    if proposal_id:
        edit["proposal_id"] = proposal_id
    if review is not None:
        edit |= {
            "accept": True,
            "decision_id": review.get("decision_id"),
            "comment": review.get("comment") or "",
        }
    return edit


def pins(answer: Any) -> list[dict[str, Any]]:
    """The pins of the sample, oldest first as the server lists them."""
    must(isinstance(answer, list))
    found = []
    for item in answer:
        must(isinstance(item, dict) and identifier(item.get("id")))
        label = item.get("label_id")
        found.append(
            {
                "id": item["id"],
                "position": position(item.get("position")),
                "label_id": label if whole(label) and label else None,
                "message": str(item.get("message") or ""),
                "author": str(item.get("author") or ""),
                "help": item.get("help_requested") is True,
                "current": item.get("current") is not False,
                "can_resolve": item.get("can_resolve") is True,
            }
        )
    return found


def pin_text(pin: dict[str, Any], labels: list[dict[str, Any]]) -> str:
    names = {label["id"]: str(label["name"]) for label in labels}
    details = [
        pin["author"],
        place_text(pin["position"]),
        names.get(pin["label_id"], ""),
        "" if pin["current"] else "earlier revision",
    ]
    asked = "Help requested · " if pin["help"] else ""
    return f"{asked}{pin['message']} — " + " · ".join(str(part) for part in details if part)


def nearest(point: Sequence[float], shape: Sequence[int]) -> list[int] | None:
    """The voxel a point of the source grid lies in. None outside the image."""
    place = [int(np.floor(value + 0.5)) for value in point[:3]]
    inside = all(0 <= value < size for value, size in zip(place, shape, strict=True))
    return place if inside else None


def pin_body(
    base_revision: int,
    place: Sequence[int] | None,
    message: str,
    help_requested: bool,
    shape: Sequence[int],
) -> dict[str, Any]:
    """The body of a new pin, refused here as the server would refuse it."""
    text = (message or "").strip()
    if not text:
        raise ValueError("Write a comment or a question.")
    if len(text) > NOTE_LENGTH:
        raise ValueError(f"Keep the comment to {NOTE_LENGTH} characters.")
    if (
        place is None
        or len(place) != len(shape)
        or not all(whole(v) and v < size for v, size in zip(place, shape, strict=True))
    ):
        raise ValueError("Choose a location in the image first.")
    return {
        "base_revision": base_revision,
        "position": [int(value) for value in place],
        "label_id": None,
        "message": text,
        "help_requested": bool(help_requested),
    }
