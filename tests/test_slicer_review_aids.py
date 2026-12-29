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

"""The Slicer panel's review aids, driven without Slicer.

They belong to a review session, so the panel here is a reviewer's. An annotation session
has none of them. `tests/slicer/review_aids.py` repeats inside Slicer what needs a scene:
the dock beside the module panel, the outline of a comparison, the jumps and a place chosen
with the mouse.
"""

import copy
import hashlib
import json
import sys
import time
from concurrent.futures import Future
from datetime import UTC, datetime, timedelta, timezone
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import test_viewer_drafts_slicer as drafts
from test_slicer_features import AFFINE, HELPERS, SHAPE, XY_TO_RAS, Interactor, Matrix
from test_viewer_drafts_slicer import Inline, Signal, failure, load_bridge, worked
from test_viewer_next import member, sign_in
from volume_fixture import reference_mask

from monailabel.viewers.resources import review_answers as answers

# The whole panel on doubles, as an update in place builds it.
bridge, desk = drafts.bridge, drafts.desk

HIDDEN = "This comparison cannot be shown in the viewer."
ROLE = "Your project role does not allow this action."
LABELS = [
    {"id": 0, "name": "Background", "color": "#000000"},
    {"id": 1, "name": "Spleen", "color": "#ff0000"},
    {"id": 2, "name": "Liver", "color": "#00ff00"},
]
CHANGES = {
    "annotation_id": "a2",
    "revision": 2,
    "against": {
        "kind": "annotation",
        "annotation_id": "a1",
        "revision": 1,
        "mask": "/api/annotations/a1/mask.bin",
    },
    "unit": "voxels",
    "labels": [
        {"label_id": 1, "name": "Spleen", "added": 1100, "removed": 0},
        {"label_id": 2, "name": "Liver", "added": 0, "removed": 100},
    ],
    "places": [
        {"label_id": 2, "added": 0, "removed": 100, "position": [35, 25, 5], "axis": 2, "index": 5},
        {
            "label_id": 1,
            "added": 1100,
            "removed": 0,
            "position": [15, 16, 7],
            "axis": 2,
            "index": 7,
        },
    ],
    "omitted": 0,
}
ORIGIN = {
    "proposal_id": "p-origin",
    "models": [{"id": "m1", "name": "VISTA3D"}],
    "label_ids": [1, 2],
    "scope": "full",
    "slice": None,
    "region": None,
    "base_revision": 0,
    "created_at": "2026-03-04T10:15:00Z",
    "mask": "/api/proposals/p-origin/model-mask.bin",
}
LATER = {
    "proposal_id": "p-later",
    "models": [{"id": "m2", "name": "U-Net v3"}],
    "label_ids": [1],
    "scope": "full",
    "slice": None,
    "region": None,
    "base_revision": 2,
    "created_at": "2026-03-05T08:30:00+00:00",
    "mask": "/api/proposals/p-later/model-mask.bin",
}
MODEL_MASKS = {
    "asset_id": "sample",
    "revision": 2,
    "annotation_id": "a2",
    "origin": ORIGIN,
    "predictions": [LATER],
    "models": [{"id": "m2", "name": "U-Net v3", "label_ids": [1]}],
}
AGAINST_MODEL = {
    "annotation_id": "a2",
    "revision": 2,
    "against": LATER | {"kind": "proposal"},
    "unit": "voxels",
    "labels": [{"label_id": 1, "name": "Spleen", "added": 12, "removed": 3}],
    "places": [
        {"label_id": 1, "added": 12, "removed": 3, "position": [11, 12, 4], "axis": 2, "index": 4}
    ],
    "omitted": 0,
}
COVERAGE = {
    "asset_id": "sample",
    "revision": 2,
    "annotation_id": "a2",
    "recordable": True,
    "structures": [
        {
            "label_id": 1,
            "name": "Spleen",
            "color": "#ff0000",
            "state": "present",
            "count": 400,
            "position": [15, 15, 5],
        },
        {
            "label_id": 2,
            "name": "Liver",
            "color": "#00ff00",
            "state": "uninspected",
            "count": 0,
            "position": None,
        },
    ],
}
PINS = [
    {
        "id": "p1",
        "project_id": "project",
        "asset_id": "sample",
        "base_revision": 1,
        "position": [12, 14, 6],
        "label_id": 1,
        "message": "Check the lower pole.",
        "help_requested": True,
        "author_id": "u1",
        "author": "alice",
        "created_at": "2026-03-04T10:15:00Z",
        "resolved_by": None,
        "can_resolve": False,
        "current": False,
    },
    {
        "id": "p2",
        "project_id": "project",
        "asset_id": "sample",
        "base_revision": 2,
        "position": [40, 30, 9],
        "label_id": None,
        "message": "Edge looks ragged <b>here</b>",
        "help_requested": False,
        "author_id": "u2",
        "author": "bob",
        "created_at": "2026-03-05T08:30:00Z",
        "resolved_by": None,
        "can_resolve": True,
        "current": True,
    },
]

PIN_LINES = [
    "Help requested · Check the lower pole. — alice · I 12, J 14, K 6 · Spleen · earlier revision",
    "Edge looks ragged <b>here</b> — bob · I 40, J 30, K 9",
]


def against(**fields):
    return {"against": CHANGES["against"] | fields}


# --- What the server says, read strictly -----------------------------------------------


def test_slicer_reads_what_a_revision_changed():
    unchanged = {"label_id": 3, "name": "Kidney", "added": 0, "removed": 0}
    found = answers.changes(CHANGES | {"labels": [*CHANGES["labels"], unchanged]}, "a2")
    assert found["against"] == {
        "kind": "annotation",
        "id": "a1",
        "revision": 1,
        "name": "",
        "path": "/api/annotations/a1/mask.bin",
    }
    # A structure that did not change has no line.
    assert answers.change_lines(found) == [
        "Spleen: 1,100 voxels added, 0 removed",
        "Liver: 0 voxels added, 100 removed",
    ]
    assert [answers.place_name(place, found) for place in found["places"]] == [
        "K 5 · Liver +0 −100",
        "K 7 · Spleen +1,100 −0",
    ]
    assert [place["position"] for place in found["places"]] == [[35, 25, 5], [15, 16, 7]]
    first = answers.changes(CHANGES | {"against": None, "labels": [], "places": []}, "a2")
    assert first == {"against": None, "labels": [], "places": [], "omitted": 0}
    model = answers.changes(AGAINST_MODEL, "a2")["against"]
    assert model["name"] == "U-Net v3" and model["path"] == "/api/proposals/p-later/model-mask.bin"


@pytest.mark.parametrize(
    "damage, message",
    [
        ({"annotation_id": "a1"}, answers.UNREADABLE),
        ({"labels": None}, answers.UNREADABLE),
        ({"labels": [{"label_id": 1, "added": -1, "removed": 0}]}, answers.UNREADABLE),
        ({"labels": [{"label_id": 1, "added": True, "removed": 0}]}, answers.UNREADABLE),
        ({"places": [{"label_id": 1, "added": 1, "removed": 0}]}, answers.UNREADABLE),
        (
            {"places": [{"label_id": 1, "added": 1, "removed": 0, "position": [1, 2]}]},
            answers.UNREADABLE,
        ),
        (
            {"places": [{"label_id": 1, "added": 1, "removed": 0, "position": [1, 2, 3.5]}]},
            answers.UNREADABLE,
        ),
        (
            {"places": [{"label_id": 1, "added": 1, "removed": 0, "position": [1, -2, 3]}]},
            answers.UNREADABLE,
        ),
        (against(revision=None), answers.UNREADABLE),
        # A comparison is read from the revision the answer names, and from nowhere else.
        (against(mask="https://elsewhere.example/api/annotations/a1/mask.bin"), HIDDEN),
        (against(mask="/api/annotations/a9/mask.bin"), HIDDEN),
        (against(mask="/api/annotations/a1/mask.bin?other=1"), HIDDEN),
        (against(mask="/api/annotations/a1/mask"), HIDDEN),
        (
            against(annotation_id="../../auth/me", mask="/api/annotations/../../auth/me/mask.bin"),
            HIDDEN,
        ),
        (against(kind="unit"), HIDDEN),
        (against(kind=None), HIDDEN),
    ],
)
def test_slicer_does_not_show_an_answer_it_cannot_read(damage, message):
    with pytest.raises(ValueError, match="^" + message.replace(".", r"\.") + "$"):
        answers.changes(CHANGES | damage, "a2")


def test_slicer_reads_a_model_mask_only_from_the_route_of_model_masks():
    found = answers.model_masks(MODEL_MASKS, "sample", 2)
    assert found["origin"]["path"] == "/api/proposals/p-origin/model-mask.bin"
    assert [item["proposal_id"] for item in found["predictions"]] == ["p-later"]
    assert found["models"] == [{"id": "m2", "name": "U-Net v3"}]
    two = ORIGIN | {"models": [{"id": "m1", "name": "VISTA3D"}, {"id": "m2", "name": "SAM 2.1"}]}
    assert answers.model_mask(two)["name"] == "VISTA3D + SAM 2.1"
    # The proposal's own mask also carries the annotation it was made on.
    for path in ("/api/proposals/p-origin/mask.bin", "/api/annotations/p-origin/mask.bin"):
        with pytest.raises(ValueError, match=HIDDEN):
            answers.model_masks(MODEL_MASKS | {"origin": ORIGIN | {"mask": path}}, "sample", 2)
    with pytest.raises(ValueError, match=answers.UNREADABLE):
        answers.model_masks(MODEL_MASKS | {"models": [{"id": "../x", "name": "M"}]}, "sample", 2)
    with pytest.raises(ValueError, match=answers.UNREADABLE):
        answers.model_masks(MODEL_MASKS | {"predictions": None}, "sample", 2)


@pytest.mark.parametrize("read", [answers.model_masks, answers.coverage])
def test_slicer_shows_answers_about_the_open_revision_only(read):
    answer = MODEL_MASKS if read is answers.model_masks else COVERAGE
    read(answer, "sample", 2)
    with pytest.raises(ValueError, match=answers.MOVED):
        read(answer | {"revision": 3}, "sample", 2)
    with pytest.raises(ValueError, match=answers.UNREADABLE):
        read(answer, "another", 2)
    with pytest.raises(ValueError, match=answers.UNREADABLE):
        read([answer], "sample", 2)


def test_slicer_comparison_mask_must_fit_the_image_and_cannot_be_written():
    content = np.arange(24, dtype=np.uint8).tobytes()
    mask = answers.overlay(content, [2, 3, 4])
    assert mask.shape == (2, 3, 4) and mask[1, 2, 3] == 23
    with pytest.raises(ValueError):
        mask[0, 0, 0] = 1
    for wrong in (content[:-1], content + b"\0", b""):
        with pytest.raises(ValueError, match="The comparison mask does not fit this image."):
            answers.overlay(wrong, [2, 3, 4])


def test_slicer_reads_coverage_in_the_words_of_the_web_form():
    found = answers.coverage(COVERAGE, "sample", 2)
    assert found["recordable"] is True
    spleen, liver = found["structures"]
    assert answers.structure_text(spleen, None) == "Spleen · Present"
    assert answers.structure_text(liver, None) == "Liver · Uninspected"
    assert (
        answers.structure_text(liver, "absent")
        == "Liver · Uninspected · your answer: Confirmed absent"
    )
    assert (
        answers.structure_text(spleen, "uncertain") == "Spleen · Present · your answer: Uncertain"
    )
    # Anything but the server's own yes leaves the answers unrecordable.
    assert answers.coverage(COVERAGE | {"recordable": "yes"}, "sample", 2)["recordable"] is False
    unknown = COVERAGE | {"structures": [COVERAGE["structures"][0] | {"state": "guessed"}]}
    assert answers.coverage(unknown, "sample", 2)["structures"][0]["state"] == "uninspected"
    background = COVERAGE | {"structures": [COVERAGE["structures"][0] | {"label_id": 0}]}
    with pytest.raises(ValueError, match=answers.UNREADABLE):
        answers.coverage(background, "sample", 2)


def test_slicer_finds_a_structure_where_it_is_largest_in_the_viewers_mask():
    mask = np.zeros(SHAPE, np.uint8)
    mask[10:12, 10:12, 8] = 1
    mask[2:5, 3:6, 4] = 1
    mask[40, 40, 4] = 2
    # The middle one of its voxels on that slice, which is always inside the structure.
    assert answers.structure_place(mask, 1) == [3, 4, 4]
    assert answers.structure_place(mask, 2) == [40, 40, 4]
    assert answers.structure_place(mask, 3) is None
    ring = np.zeros(SHAPE, np.uint8)
    ring[20:25, 20:25, 3] = 1
    ring[21:24, 21:24, 3] = 0
    place = answers.structure_place(ring, 1)
    assert ring[tuple(place)] == 1


def test_slicer_coverage_answers_are_checked_against_the_mask_before_they_are_sent():
    structures = answers.coverage(COVERAGE, "sample", 2)["structures"]
    mask = np.zeros(SHAPE, np.uint8)
    mask[1, 1, 1] = 1
    edit = answers.coverage_edit(structures, {1: "present", 2: "absent"}, mask, 2, "proposal")
    assert edit == {
        "base_revision": 2,
        "present": [1],
        "absent": [2],
        "uncertain": [],
        "proposal_id": "proposal",
    }
    assert answers.coverage_edit(structures, {1: "present", 2: "uncertain"}, mask, 2) == {
        "base_revision": 2,
        "present": [1],
        "absent": [],
        "uncertain": [2],
    }
    review = answers.coverage_edit(
        structures, {1: "present"}, mask, 2, None, {"decision_id": "d1", "comment": "Checked"}
    )
    assert review == {
        "base_revision": 2,
        "present": [1],
        "absent": [],
        "uncertain": [],
        "accept": True,
        "decision_id": "d1",
        "comment": "Checked",
    }
    first = answers.coverage_edit(structures, {1: "present"}, mask, 2, None, {"decision_id": None})
    assert first["decision_id"] is None and first["comment"] == "" and first["accept"] is True
    for chosen, message in (
        ({1: "absent"}, "Spleen is marked absent, but the mask still has it."),
        ({1: "present", 2: "present"}, "Liver is marked present, but the mask has none of it."),
        ({1: "uncertain", 2: "uncertain"}, "Mark at least one label present or absent."),
        ({}, "Mark at least one label present or absent."),
        # An answer for something that is not a structure of the project is not sent.
        ({7: "present"}, "Mark at least one label present or absent."),
    ):
        with pytest.raises(ValueError, match="^" + message.replace(".", r"\.") + "$"):
            answers.coverage_edit(structures, chosen, mask, 2)


def test_slicer_reads_pins_and_names_them_in_plain_words():
    earlier, current = answers.pins(PINS)
    assert earlier == {
        "id": "p1",
        "position": [12, 14, 6],
        "label_id": 1,
        "message": "Check the lower pole.",
        "author": "alice",
        "help": True,
        "current": False,
        "can_resolve": False,
    }
    assert current["label_id"] is None and current["can_resolve"] is True
    assert answers.pin_text(earlier, LABELS) == PIN_LINES[0]
    assert answers.pin_text(current, LABELS) == PIN_LINES[1]
    for damaged in (
        {"pins": PINS},
        [PINS[0] | {"id": None}],
        [PINS[0] | {"id": "../../auth"}],
        [PINS[0] | {"position": [1, 2]}],
        [PINS[0] | {"position": "1,2,3"}],
        ["p1"],
    ):
        with pytest.raises(ValueError, match=answers.UNREADABLE):
            answers.pins(damaged)
    # Only the server's own yes lets a pin be resolved here.
    assert answers.pins([PINS[1] | {"can_resolve": "true"}])[0]["can_resolve"] is False


def test_slicer_refuses_a_pin_the_server_would_refuse():
    body = answers.pin_body(2, [5, 6, 7], "  Look here  ", 1, SHAPE)
    assert body == {
        "base_revision": 2,
        "position": [5, 6, 7],
        "label_id": None,
        "message": "Look here",
        "help_requested": True,
    }
    assert len(answers.pin_body(2, [5, 6, 7], "x" * 1000, False, SHAPE)["message"]) == 1000
    for place, message, sentence in (
        ([5, 6, 7], "   ", "Write a comment or a question."),
        ([5, 6, 7], "x" * 1001, "Keep the comment to 1000 characters."),
        (None, "Look", "Choose a location in the image first."),
        ([5, 6], "Look", "Choose a location in the image first."),
        ([64, 6, 7], "Look", "Choose a location in the image first."),
        ([5, 6, -1], "Look", "Choose a location in the image first."),
        ([5, 6, 7.5], "Look", "Choose a location in the image first."),
    ):
        with pytest.raises(ValueError, match="^" + sentence.replace(".", r"\.") + "$"):
            answers.pin_body(2, place, message, False, SHAPE)


def test_slicer_names_the_voxel_a_point_lies_in():
    assert answers.nearest([14.6, 3.49, 0.2], SHAPE) == [15, 3, 0]
    assert answers.nearest([-0.5, 0, 0], SHAPE) == [0, 0, 0]
    assert answers.nearest([63.4, 47.4, 11.4, 1.0], SHAPE) == [63, 47, 11]
    for outside in ([-0.6, 0, 0], [63.5, 0, 0], [0, 48, 0], [0, 0, 12]):
        assert answers.nearest(outside, SHAPE) is None
    assert answers.place_text([118, 92, 41]) == "I 118, J 92, K 41"


def test_slicer_dates_a_model_mask_in_the_time_of_the_computer():
    east = timezone(timedelta(hours=5, minutes=30))
    assert answers.when("2026-03-04T22:15:00Z", east) == "2026-03-05 03:45"
    assert answers.when("2026-03-04T22:15:00.123456+00:00", UTC) == "2026-03-04 22:15"
    for unreadable in ("", "yesterday", "2026-03-04T22:15:00"):
        assert answers.when(unreadable, UTC) == ""


# --- The dock, on doubles of Qt and of the scene ----------------------------------------


class Row:
    def __init__(self, text):
        self.words = text

    def text(self):
        return self.words

    def setText(self, text):
        self.words = text


class Widget:
    """A Qt widget that keeps what the aids set on it and answers what they read."""

    def __init__(self, kind="QWidget", *arguments):
        self.kind = kind
        self.text = arguments[0] if arguments and isinstance(arguments[0], str) else ""
        self.visible = self.enabled = True
        self.checked = self.checkable = self.blocked = False
        self.rows, self.titles, self.held, self.tip = [], [], [], ""
        self.currentRow = self.currentIndex = -1
        self.clicked, self.activated, self.visibilityChanged = Signal(), Signal(), Signal()
        self.currentRowChanged, self.currentIndexChanged = Signal(), Signal()
        self.inner = None

    def __getattr__(self, name):
        # Styling and placement that these checks do not read.
        ignored = {"addLayout", "addDockWidget", "removeDockWidget", "deleteLater", "raise_"}
        if name.startswith("set") or name in ignored:
            return lambda *arguments: None
        raise AttributeError(name)

    def lines(self):
        return [row.text() for row in self.rows]

    def setText(self, text):
        self.text = text

    def setToolTip(self, tip):
        self.tip = tip

    def setEnabled(self, enabled):
        self.enabled = bool(enabled)

    def setCheckable(self, checkable):
        self.checkable = checkable

    def setChecked(self, checked):
        self.checked = bool(checked)

    def setVisible(self, visible):
        changed, self.visible = self.visible != bool(visible), bool(visible)
        if changed and self.kind == "QDockWidget":
            self.visibilityChanged.emit(self.visible)

    def show(self):
        self.setVisible(True)

    def hide(self):
        self.setVisible(False)

    def blockSignals(self, blocked):
        self.blocked = blocked

    def clear(self):
        self.rows, self.text, self.currentRow = [], "", -1
        self.setCurrentIndex(-1)

    def addItem(self, text):
        self.rows.append(Row(text))
        if self.kind == "QComboBox" and self.currentIndex < 0:
            self.setCurrentIndex(0)

    def item(self, index):
        return self.rows[index]

    def setCurrentIndex(self, index):
        changed, self.currentIndex = self.currentIndex != index, index
        if changed and not self.blocked:
            self.currentIndexChanged.emit(index)

    def addTab(self, widget, title):
        self.titles.append(title)

    def setTabText(self, index, title):
        self.titles[index] = title

    def addWidget(self, widget, stretch=0):
        self.held.append(widget)

    def insertWidget(self, index, widget):
        self.held.insert(index, widget)

    def indexOf(self, widget):
        return self.held.index(widget) if widget in self.held else -1

    def layout(self):
        self.inner = self.inner or Widget("QVBoxLayout")
        return self.inner


def click(widget):
    """Press a button as a person can: only one that is shown and enabled."""
    assert widget.visible and widget.enabled
    if widget.checkable:
        widget.checked = not widget.checked
    widget.clicked.emit(widget.checked)


def select(widget, index):
    widget.currentRow = index
    widget.currentRowChanged.emit(index)


class Transform(Matrix):
    """A vtkMatrix4x4 that can also be inverted into another."""

    def __init__(self, values=None):
        super().__init__(np.eye(4) if values is None else values)

    @staticmethod
    def Invert(source, target):
        target.values = np.linalg.inv(source.values)


class SliceNode:
    """A slice view: the plane it shows and how many pixels it has."""

    def __init__(self, to_grid, size=(64, 48)):
        self.values, self.size, self.jumps = AFFINE @ np.asarray(to_grid, dtype=float), size, []
        self.mapped = True

    def GetXYToRAS(self):
        return Transform(self.values)

    def GetDimensions(self):
        return (*self.size, 1)

    def IsMappedInLayout(self):
        return self.mapped

    def pixel(self, world):
        return np.linalg.inv(self.values) @ [*world, 1.0]

    def JumpSliceByOffsetting(self, r, a, s):
        self.jumps.append("offset")
        self.values[:, 3] = self.values @ [0.0, 0.0, self.pixel((r, a, s))[2], 1.0]

    def JumpSliceByCentering(self, r, a, s):
        self.jumps.append("centre")
        x, y, z, _ = self.pixel((r, a, s))
        self.values[:, 3] = self.values @ [x - self.size[0] / 2, y - self.size[1] / 2, z, 1.0]

    def middle(self):
        """The voxel in the middle of the view."""
        centre = self.values @ [self.size[0] / 2, self.size[1] / 2, 0.0, 1.0]
        return [round(value) for value in (np.linalg.inv(AFFINE) @ centre)[:3]]


class Picture:
    """A vtkOrientedImageData: voxels with the first axis running fastest, and where they lie."""

    def __init__(self):
        self.shape, self.values, self.grid = None, None, None

    def SetDimensions(self, *shape):
        self.shape = shape

    def AllocateScalars(self, kind, components):
        assert (kind, components) == ("unsigned char", 1)
        self.values = np.zeros(int(np.prod(self.shape)), np.uint8)

    def SetImageToWorldMatrix(self, grid):
        self.grid = np.array(grid.values)

    def GetPointData(self):
        return SimpleNamespace(GetScalars=lambda: self.values)


class Segment:
    def __init__(self, name="", color=(0.0, 0.0, 0.0)):
        self.name, self.color, self.label, self.pictures = name, tuple(color), None, {}

    def GetName(self):
        return self.name

    def SetName(self, name):
        self.name = name

    def SetColor(self, *color):
        self.color = tuple(color[0]) if len(color) == 1 else color

    def SetLabelValue(self, label):
        self.label = label

    def AddRepresentation(self, kind, picture):
        self.pictures[kind] = picture


class Segments:
    def __init__(self):
        self.items = {}

    def GetSegment(self, identifier):
        return self.items.get(identifier)

    def AddEmptySegment(self, identifier, name, color):
        self.items[identifier] = Segment(name, color)

    def AddSegment(self, segment, identifier):
        self.items[identifier] = segment

    def GetNumberOfSegments(self):
        return len(self.items)

    def GetNthSegment(self, index):
        return list(self.items.values())[index]

    def GetNthSegmentID(self, index):
        return list(self.items)[index]


class Display:
    """A display node: how a segmentation is drawn."""

    def __init__(self):
        self.settings, self.joined = {}, None

    def GetID(self):
        return f"display-{id(self)}"

    def __getattr__(self, name):
        if not name.startswith("Set"):
            raise AttributeError(name)
        return lambda value: self.settings.__setitem__(name[3:], value)


class Node:
    """A segmentation node: its segments, their voxels and how it is shown."""

    def __init__(self, scene, kind, name):
        self.scene, self.kind, self.name = scene, kind, name
        self.attributes, self.settings, self.voxels, self.joined = {}, {}, {}, None
        self.segments, self.display, self.reference = Segments(), Display(), None
        self.follows, self.drawn = "unset", None

    def GetScene(self):
        return self.scene if self in self.scene.nodes else None

    def SetAndObserveTransformNodeID(self, identifier):
        self.follows = identifier

    def SetAndObserveDisplayNodeID(self, identifier):
        # Slicer finds a display node by its id in the scene.
        (self.display,) = [
            node
            for node in self.scene.nodes
            if isinstance(node, Display) and node.GetID() == identifier
        ]

    def GetParentTransformNode(self):
        return None

    def SetName(self, name):
        self.name = name

    def SetAttribute(self, name, value):
        self.attributes[name] = value

    def SetHideFromEditors(self, hidden):
        self.settings["hidden"] = hidden

    def SetSaveWithScene(self, saved):
        self.settings["saved"] = saved

    def CreateDefaultDisplayNodes(self):
        pass

    def SetReferenceImageGeometryParameterFromVolumeNode(self, volume):
        self.reference = volume

    def GetSegmentation(self):
        return self.segments

    def GetDisplayNode(self):
        return self.display

    def mask(self):
        """The label map of the node, in source order."""
        held = list(self.segments.items.values())
        if any(segment.pictures for segment in held):
            # Segments that share one label map: each is the voxels with its own value.
            (picture,) = {id(p): p for segment in held for p in segment.pictures.values()}.values()
            kji = picture.values.reshape(picture.shape[::-1])
            return np.where(np.isin(kji, [segment.label for segment in held]), kji, 0).transpose(
                2, 1, 0
            )
        arrays = list(self.voxels.values())
        mask = np.zeros(arrays[0].shape[::-1], np.uint8)
        for identifier, kji in self.voxels.items():
            mask[kji.transpose(2, 1, 0) > 0] = int(identifier)
        return mask


class Scene:
    def __init__(self):
        self.nodes = []
        self.crosshair = SimpleNamespace(NoCrosshair=0, ShowBasic=1, mode=0, ras=None)
        self.crosshair.GetCrosshairMode = lambda: self.crosshair.mode
        self.crosshair.SetCrosshairMode = lambda mode: setattr(self.crosshair, "mode", mode)
        self.crosshair.SetCrosshairRAS = lambda *ras: setattr(self.crosshair, "ras", ras)

    def AddNewNodeByClass(self, kind, name=""):
        return self.AddNode(Node(self, kind, name))

    def AddNode(self, node):
        # What Slicer's open selectors see of a node is how it is when it joins the scene.
        node.joined = dict(node.settings)
        if isinstance(node, Node):
            node.drawn = dict(node.display.settings)
        self.nodes.append(node)
        return node

    def RemoveNode(self, node):
        # A display node leaves the scene with the node it draws.
        self.nodes = [kept for kept in self.nodes if kept not in (node, node.display)]

    def GetFirstNodeByClass(self, kind):
        return self.crosshair if kind == "vtkMRMLCrosshairNode" else None


class Held:
    """A worker whose requests finish when the test lets them."""

    def __init__(self):
        self.waiting = []

    def submit(self, work):
        self.waiting.append((Future(), work))
        return self.waiting[-1][0]

    def release(self):
        while self.waiting:
            future, work = self.waiting.pop(0)
            try:
                future.set_result(work())
            except Exception as error:
                future.set_exception(error)


def sample_masks():
    """The mask of the first revision and the one in the viewer, which is the second."""
    earlier = np.zeros(SHAPE, np.uint8)
    earlier[10:20, 10:20, 4:7] = 1
    earlier[30:40, 20:30, 5] = 2
    edited = earlier.copy()
    edited[10:20, 10:20, 7] = 1
    edited[30:40, 20:30, 5] = 0
    return earlier, edited


@pytest.fixture
def review(monkeypatch):
    """The review aids on a panel, a scene and three slice views, over a server double."""
    slicer, qt, vtk = ModuleType("slicer"), ModuleType("qt"), ModuleType("vtk")
    scene, later, cursors = Scene(), [], []
    # Red shows voxel (x, y, 5) at its pixel (x, y). Green and Yellow cut the other ways.
    nodes = {
        "Red": SliceNode(np.linalg.inv(AFFINE) @ XY_TO_RAS),
        "Green": SliceNode([[1, 0, 0, 0], [0, 0, 1, 24], [0, 1, 0, 0], [0, 0, 0, 1]], (64, 12)),
        "Yellow": SliceNode([[0, 0, 1, 32], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], (48, 12)),
    }
    mice = {name: Interactor() for name in nodes}

    def slice_widget(name):
        view = SimpleNamespace(
            interactor=lambda: mice[name],
            setViewCursor=lambda cursor: cursors.append((name, cursor)),
            unsetViewCursor=lambda: cursors.append((name, None)),
        )
        return SimpleNamespace(sliceView=lambda: view, mrmlSliceNode=lambda: nodes[name])

    main, modules = Widget("QMainWindow"), Widget("QDockWidget")
    main.tabbed = []
    main.tabifyDockWidget = lambda first, second: main.tabbed.append((first, second))
    slicer.mrmlScene = scene
    slicer.vtkMRMLSegmentationNode = lambda: Node(scene, "vtkMRMLSegmentationNode", "")
    slicer.vtkMRMLSegmentationDisplayNode = Display
    slicer.vtkOrientedImageData, slicer.vtkSegment = Picture, Segment
    slicer.vtkSegmentationConverter = SimpleNamespace(
        GetSegmentationBinaryLabelmapRepresentationName=lambda: "Binary labelmap"
    )
    slicer.app = SimpleNamespace(
        layoutManager=lambda: SimpleNamespace(
            sliceViewNames=lambda: list(nodes), sliceWidget=slice_widget
        )
    )
    slicer.util = SimpleNamespace(
        mainWindow=lambda: main,
        findChild=lambda parent, name: modules if name == "PanelDockWidget" else None,
        getNodesByClass=lambda kind: list(nodes.values()) if kind == "vtkMRMLSliceNode" else [],
        vtkMatrixFromArray=Transform,
        arrayFromVTKMatrix=lambda matrix: matrix.values,
        arrayFromSegmentBinaryLabelmap=lambda node, identifier, volume: node.voxels.get(
            identifier, np.zeros(s.shape[::-1], np.uint8)
        ),
        updateSegmentBinaryLabelmapFromArray=lambda array, node, identifier, volume: (
            node.voxels.__setitem__(identifier, np.array(array))
        ),
    )
    vtk.vtkMatrix4x4 = Transform
    vtk.vtkCommand = SimpleNamespace(LeftButtonPressEvent="press", KeyPressEvent="key")
    vtk.VTK_UNSIGNED_CHAR = "unsigned char"
    numpy_support = ModuleType("vtk.util.numpy_support")
    # The scalars of a picture are its voxels themselves, not a copy of them.
    numpy_support.vtk_to_numpy = lambda scalars: scalars
    vtk.util = ModuleType("vtk.util")
    vtk.util.numpy_support = numpy_support
    monkeypatch.setitem(sys.modules, "vtk.util", vtk.util)
    monkeypatch.setitem(sys.modules, "vtk.util.numpy_support", numpy_support)
    for kind in (
        "QLabel",
        "QPushButton",
        "QDockWidget",
        "QWidget",
        "QVBoxLayout",
        "QHBoxLayout",
        "QTabWidget",
        "QListWidget",
        "QComboBox",
        "QLineEdit",
        "QCheckBox",
        "QShortcut",
    ):
        setattr(qt, kind, lambda *arguments, kind=kind: Widget(kind, *arguments))
    qt.Qt = SimpleNamespace(
        PlainText="plain",
        LeftDockWidgetArea="left",
        WidgetWithChildrenShortcut="children",
        CrossCursor="cross",
    )
    qt.QCursor, qt.QKeySequence = (lambda shape: shape), str
    # What the aids defer runs when the test lets the event loop turn.
    qt.QTimer = SimpleNamespace(singleShot=lambda delay, work: later.append(work))
    for name, module in (("slicer", slicer), ("qt", qt), ("vtk", vtk)):
        monkeypatch.setitem(sys.modules, name, module)
    for name in HELPERS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace = load_bridge()
    aids, dock_type = namespace["review_aids"], namespace["AnnotationDock"]
    earlier, edited = sample_masks()
    s = SimpleNamespace(
        aids=aids,
        namespace=namespace,
        scene=scene,
        nodes=nodes,
        mice=mice,
        cursors=cursors,
        main=main,
        modules=modules,
        calls=[],
        messages=[],
        completed=[],
        refuse={},
        shape=SHAPE,
        grid=AFFINE,
        changes=copy.deepcopy(CHANGES),
        against_model={
            "p-later": copy.deepcopy(AGAINST_MODEL),
            "p-origin": AGAINST_MODEL | {"against": ORIGIN | {"kind": "proposal"}},
        },
        model_masks=copy.deepcopy(MODEL_MASKS),
        coverage=copy.deepcopy(COVERAGE),
        pins=copy.deepcopy(PINS),
        mask_files={
            "/api/annotations/a1/mask.bin": earlier.tobytes(),
            "/api/proposals/p-origin/model-mask.bin": earlier.tobytes(),
            "/api/proposals/p-later/model-mask.bin": (earlier == 1).astype(np.uint8).tobytes(),
        },
        jobs={},
        decisions=[],
        submitted=[],
        earlier=earlier,
        edited=edited,
    )

    def request(path, body=None, raw=False, headers=None):
        route, _, query = path.partition("?")
        s.calls.append(("GET" if body is None else "POST", path))
        for fragment, error in s.refuse.items():
            if fragment in path:
                raise error
        if route in s.mask_files and raw:
            return s.mask_files[route]
        if route.endswith("/changes"):
            if query:
                return s.against_model[query.removeprefix("against_proposal=")]
            return s.changes
        if route.endswith("/model-masks"):
            if body is None:
                return s.model_masks
            s.jobs["job"] = {"id": "job", "kind": "model_comparison", "status": "queued"}
            s.compare = body
            return s.jobs["job"]
        if route.startswith("/api/jobs/"):
            return s.jobs[route.split("/")[3]]
        if route.endswith("/coverage"):
            return s.coverage
        if route.endswith("/resolve-pin"):
            s.pins = [pin for pin in s.pins if pin["id"] != route.split("/")[5]]
            return {}
        if route.endswith("/pins"):
            if body is not None:
                added = {"id": f"p{len(s.pins) + 7}", "author": "owner", "can_resolve": True}
                s.pins.append(PINS[1] | body | added)
            return s.pins
        if route.endswith("/inspections"):
            s.submitted.append((body, json.loads(headers["X-Edit"])))
            return {"id": "a3", "revision": 3}
        if route.endswith("/decisions"):
            return s.decisions
        if route.startswith("/api/proposals/"):
            # A submission asks whether the proposal it would name still stands.
            return {
                "id": route.split("/")[3],
                "asset_id": dock.asset["id"],
                "status": "pending",
                "base_revision": dock.asset["revision"],
            }
        raise AssertionError(path)

    dock = dock_type.__new__(dock_type)
    vars(dock).update(
        project_id="project",
        project={"labels": LABELS},
        asset=None,
        volume=None,
        segmentation=None,
        future=None,
        callback=None,
        job_id=None,
        cancel_requested=False,
        loading=False,
        recovery=None,
        can_annotate=False,
        can_review=True,
        review_mode=True,
        proposal_id=None,
        decision=None,
        context={},
        interaction_mode="navigate",
        slice_view="Red",
        stroke_tool=None,
        hint_buttons={},
        executor=Inline(),
        layout=Widget("QVBoxLayout"),
        sample_name=Widget("QLabel"),
        sample_panel=Widget(),
        status=Widget("QLabel"),
        review_comment=Widget("QLineEdit"),
        request=request,
        reverses_slices=lambda volume, asset: False,
        set_busy=lambda busy: aids.refresh_controls(dock, busy),
        append_message=lambda role, text: s.messages.append((role, text)),
        submission_complete=lambda title, text, offer_next=True: s.completed.append(title),
    )
    dock.layout.addWidget(dock.sample_name)
    aids.add_controls(dock)
    # As the panel connects them.
    for name, signal, action in aids.SIGNALS:
        getattr(getattr(dock, name), signal).connect(
            lambda value=None, a=action: getattr(aids, a)(dock, value)
        )

    def open_sample(asset=None, mask=None, **changes):
        """Put a sample in the viewer, as the panel does when it has loaded one."""
        dock.asset = {
            "id": "sample",
            "project_id": "project",
            "revision": 2,
            "annotation_id": "a2",
            "spatial_shape": SHAPE,
            "affine": AFFINE.tolist(),
        } | (asset or {})
        dock.volume = SimpleNamespace(
            GetScene=lambda: True,
            GetParentTransformNode=lambda: None,
            GetTransformNodeID=lambda: None,
            GetIJKToRASMatrix=lambda matrix: setattr(matrix, "values", s.grid.copy()),
        )
        if dock.segmentation:
            scene.RemoveNode(dock.segmentation)
        dock.segmentation = scene.AddNewNodeByClass("vtkMRMLSegmentationNode", "segmentation")
        dock.sync_labels(dock.segmentation)
        dock.write_mask(
            edited if mask is None else mask, dock.asset, dock.volume, dock.segmentation
        )
        vars(dock).update(changes)
        aids.opened(dock)
        ticks()

    def ticks(count=6):
        for _ in range(count):
            dock_type.tick(dock)

    def turn():
        while later:
            later.pop(0)()

    def show():
        click(dock.aids_show_button)
        ticks()

    def sent(method="POST"):
        return [path for kind, path in s.calls if kind == method]

    def overlays():
        return [
            node for node in scene.nodes if isinstance(node, Node) and node is not dock.segmentation
        ]

    s.dock, s.open, s.ticks, s.turn, s.show, s.sent, s.overlays = (
        dock,
        open_sample,
        ticks,
        turn,
        show,
        sent,
        overlays,
    )
    yield s
    for name in HELPERS:
        sys.modules.pop(name, None)


READS = [
    "/api/annotations/a2/changes",
    "/api/assets/sample/model-masks",
    "/api/assets/sample/coverage",
    "/api/assets/sample/pins",
]


def test_slicer_review_aids_have_a_dock_of_their_own_beside_the_module_panel(review):
    dock, aids = review.dock, review.aids
    assert (
        dock.aids_dock.kind == "QDockWidget" and dock.aids_dock.text == "MONAI Label · Review aids"
    )
    assert review.main.tabbed == [(review.modules, dock.aids_dock)]
    assert dock.aids_dock.visible is False
    assert dock.aids_tabs.titles == ["What changed", "Model", "Labels", "Pins"]
    # The way in sits below the name of the sample, and a second one with its options.
    assert dock.layout.held == [dock.sample_name, dock.aids_button]
    assert dock.sample_panel.layout().held == [dock.aids_show_button]
    assert dock.aids_answer.lines() == ["Uninspected", "Present", "Confirmed absent", "Uncertain"]
    # Every control that acts is connected by the panel, so an update in place rebinds it.
    acting = {
        name
        for name, widget in vars(dock).items()
        if name.startswith("aids_")
        and isinstance(widget, Widget)
        and widget.kind in {"QPushButton", "QListWidget", "QComboBox", "QShortcut", "QDockWidget"}
    }
    assert {name for name, _signal, _action in aids.SIGNALS} == acting - {"aids_models"}
    assert all(callable(getattr(aids, action)) for _name, _signal, action in aids.SIGNALS)
    # A second build, as an update in place makes, adds nothing.
    aids.add_controls(dock)
    assert dock.layout.held == [dock.sample_name, dock.aids_button]
    assert len(review.main.tabbed) == 1


@pytest.mark.parametrize(
    "state, pins, text",
    [
        ({"revision": 1, "annotation_id": "a1"}, [], "Review aids"),
        ({"revision": 2}, [], "Review aids"),
        ({"revision": 1, "annotation_id": "a1"}, PINS[:1], "Review aids · 1 open pin"),
        ({"revision": 2}, PINS, "Review aids · 2 open pins"),
    ],
)
def test_slicer_way_in_names_the_open_pins_and_reads_nothing_else(review, state, pins, text):
    review.pins = pins
    review.open(state)
    assert review.dock.aids_button.visible and review.dock.aids_button.text == text
    assert review.dock.aids_show_button.visible and review.dock.aids_show_button.enabled
    # Only the number of open pins was asked for. Nothing else is read, and nothing is run.
    assert review.calls == [("GET", "/api/assets/sample/pins")]
    assert review.dock.aids_dock.visible is False and review.overlays() == []


@pytest.mark.parametrize(
    "roles, shown",
    [
        ({"can_review": True, "can_annotate": False}, True),
        ({"can_review": True, "can_annotate": True}, True),
        # Reviewing is offered where the account may review.
        ({"can_review": False, "can_annotate": True}, False),
    ],
)
def test_slicer_offers_the_aids_to_an_account_that_may_review(review, roles, shown):
    review.open({"revision": 2}, **roles)
    dock = review.dock
    assert dock.aids_button.visible is shown and dock.aids_show_button.visible is shown
    # Nothing is read for an account that has no way in, not even the number of pins.
    assert review.calls == ([("GET", "/api/assets/sample/pins")] if shown else [])
    assert dock.aids_dock.visible is False


def test_slicer_annotation_session_has_no_review_aids(review):
    aids, built = review.aids, len(review.main.tabbed)
    # A manager annotates a sample with a second revision and open pins.
    session = SimpleNamespace(
        review_mode=False,
        can_annotate=True,
        can_review=True,
        asset={"id": "sample", "revision": 2, "annotation_id": "a2"},
        job_id=None,
        request=review.dock.request,
    )
    aids.add_controls(session)
    assert session.aids is None
    # Neither way in, and no dock beside the module panel.
    held = {name: value for name, value in vars(session).items() if name.startswith("aids")}
    assert held == {
        "aids": None,
        "aids_button": None,
        "aids_show_button": None,
        "aids_dock": None,
        "aids_pick": None,
        "aids_task": None,
    }
    assert len(review.main.tabbed) == built
    # What the panel tells the aids does nothing, and nothing is read for them.
    aids.opened(session)
    aids.refresh_controls(session, False)
    for _ in range(6):
        aids.tick(session)
    assert aids.compared(session, {"id": "job", "kind": "model_comparison"}) is False
    assert review.calls == [] and session.aids is None and session.job_id is None


def test_slicer_way_in_stays_quiet_when_the_pins_cannot_be_counted(review):
    review.refuse["/pins"] = failure(403, ROLE)
    review.open({"revision": 1, "annotation_id": "a1"})
    assert review.dock.aids_button.text == "Review aids" and review.dock.aids_status.text == ""
    assert review.messages == []


def test_slicer_reads_the_aids_when_their_dock_is_shown_and_starts_nothing(review):
    dock = review.dock
    review.open()
    review.calls.clear()
    click(dock.aids_button)
    assert dock.aids_dock.visible and dock.aids_button.checked
    review.ticks()
    assert review.calls == [("GET", path) for path in READS]
    assert dock.aids_changes.text.splitlines() == [
        "Since revision 1:",
        "Spleen: 1,100 voxels added, 0 removed",
        "Liver: 0 voxels added, 100 removed",
    ]
    assert dock.aids_places.lines() == ["K 5 · Liver +0 −100", "K 7 · Spleen +1,100 −0"]
    assert dock.aids_earlier.visible and dock.aids_earlier.text == "Show revision 1"
    made = datetime.fromisoformat(LATER["created_at"]).astimezone().strftime("%Y-%m-%d %H:%M")
    assert dock.aids_masks.lines() == ["Started from VISTA3D", "U-Net v3 · " + made]
    assert dock.aids_models.lines() == ["Choose a model…", "U-Net v3"]
    assert dock.aids_structures.lines() == ["Spleen · Present", "Liver · Uninspected"]
    assert dock.aids_pins.lines() == PIN_LINES
    assert dock.aids_tabs.titles[3] == "Pins (2)" and dock.aids_pins_note.text == ""
    # One voxel, and one changed slice that the list has no room for, are counted as one.
    one = {"label_id": 1, "name": "Spleen", "added": 1, "removed": 0}
    review.changes = CHANGES | {"labels": [one], "omitted": 1}
    review.open()
    review.show()
    assert dock.aids_changes.text.splitlines() == [
        "Since revision 1:",
        "Spleen: 1 voxel added, 0 removed",
        "1 more changed slice is not listed.",
    ]
    review.changes = CHANGES | {"omitted": 4}
    review.open()
    review.show()
    assert dock.aids_changes.text.splitlines()[-1] == "4 more changed slices are not listed."
    assert dock.aids_button.text == "Review aids · 2 open pins"
    # Looking is all that happened: no comparison is on, and the views were not moved.
    assert review.overlays() == [] and review.scene.crosshair.ras is None
    assert not dock.aids_earlier.checked and not dock.aids_model_show.checked
    assert all(node.jumps == [] for node in review.nodes.values())
    # Later ticks ask for nothing again. Refresh does, once.
    review.calls.clear()
    review.ticks()
    assert review.calls == []
    review.pins.pop()
    click(dock.aids_refresh)
    review.ticks()
    assert review.calls == [("GET", path) for path in READS]
    assert dock.aids_tabs.titles[3] == "Pins (1)"
    # Putting the dock away keeps what was read.
    click(dock.aids_button)
    assert not dock.aids_dock.visible and not dock.aids_button.checked
    review.ticks()
    assert len(review.calls) == 4


def test_slicer_says_what_a_first_revision_and_an_unsubmitted_sample_have(review):
    dock = review.dock
    review.pins, review.coverage = [], COVERAGE | {"revision": 1}
    review.model_masks = MODEL_MASKS | {"origin": None, "predictions": [], "revision": 1}
    review.changes = CHANGES | {"against": None, "labels": [], "places": []}
    review.open({"revision": 1, "annotation_id": "a2"})
    review.show()
    assert dock.aids_changes.text == "This is the first submitted revision."
    assert dock.aids_places.lines() == [] and not dock.aids_earlier.visible
    assert dock.aids_against.text == "No model mask is stored for this sample."
    assert not dock.aids_masks.visible and not dock.aids_model_show.visible
    assert dock.aids_pins_note.text == "No open pins." and dock.aids_tabs.titles[3] == "Pins"
    # The dock stays open for the next sample, which has nothing submitted.
    review.model_masks = review.model_masks | {"revision": 0, "annotation_id": None}
    review.coverage = COVERAGE | {"revision": 0, "annotation_id": None}
    review.calls.clear()
    review.open({"revision": 0, "annotation_id": None})
    assert [path for _method, path in review.calls] == READS[1:]
    assert dock.aids_changes.text == "Nothing is submitted for this sample yet."
    assert dock.aids_button.visible


def test_slicer_one_refused_answer_does_not_hide_the_others(review):
    dock = review.dock
    review.refuse["/changes"] = failure(403, ROLE)
    review.refuse["/coverage"] = failure(422, "Whole slides are read by region.")
    review.model_masks = MODEL_MASKS | {"revision": 3}
    review.open()
    review.show()
    assert dock.aids_changes.text == ROLE and dock.aids_places.lines() == []
    assert not dock.aids_earlier.visible
    assert dock.aids_coverage_note.text == "Whole slides are read by region."
    assert dock.aids_structures.lines() == [] and not dock.aids_coverage.visible
    # The server has moved on to another revision than the one in the viewer.
    assert dock.aids_against.text == answers.MOVED and dock.aids_masks.lines() == []
    assert len(dock.aids_pins.lines()) == 2
    review.refuse["/pins"] = failure(403, ROLE)
    click(dock.aids_refresh)
    review.ticks()
    assert dock.aids_pins_note.text == ROLE and dock.aids_pins.lines() == []


def test_slicer_asks_again_when_the_server_is_busy_with_other_mask_checks(review, monkeypatch):
    dock, clock = review.dock, [100.0]
    monkeypatch.setattr(
        review.aids, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda wait: None)
    )
    busy = failure(429, "Another mask check is running. Try again shortly.")
    review.refuse["/changes"] = busy
    review.open()
    review.show()
    assert dock.aids_changes.text == str(busy) and len(dock.aids_pins.lines()) == 2
    count = len(review.calls)
    review.ticks()
    assert len(review.calls) == count
    # A moment later the whole read is repeated, and the answer is shown.
    del review.refuse["/changes"]
    clock[0] += review.aids.WAIT
    review.ticks()
    assert len(review.calls) == count + 4 and dock.aids_changes.text.startswith("Since revision 1:")
    clock[0] += 60
    review.ticks()
    assert len(review.calls) == count + 4
    # A server that stays busy is not asked forever.
    review.refuse["/changes"] = busy
    click(dock.aids_refresh)
    for _ in range(10):
        clock[0] += review.aids.WAIT
        review.ticks()
    assert len(review.calls) == count + 4 + 4 * (1 + review.aids.RETRIES)
    assert dock.aids_changes.text == str(busy)


def plane(node, axis):
    """The index of the slice a view shows, along a source axis."""
    return round(float((np.linalg.inv(AFFINE) @ node.values @ [0, 0, 0, 1])[axis]))


def test_slicer_goes_to_a_changed_slice_in_every_view(review):
    dock, scene, nodes = review.dock, review.scene, review.nodes
    review.open()
    review.show()
    assert [plane(nodes[name], axis) for name, axis in (("Red", 2), ("Green", 1))] == [5, 24]
    select(dock.aids_places, 1)
    # Voxel 15, 16, 7 of the source grid, in the coordinates of the scene.
    assert scene.crosshair.ras == (17.5, 4.0, 17.0) and scene.crosshair.mode == 1
    assert [
        plane(nodes[name], axis) for name, axis in (("Red", 2), ("Green", 1), ("Yellow", 0))
    ] == [
        7,
        16,
        15,
    ]
    # A view that already shows the place is not moved sideways.
    assert all(node.jumps == ["offset"] for node in nodes.values())
    assert dock.aids_status.text == "Showing I 15, J 16, K 7."
    select(dock.aids_places, 0)
    assert plane(nodes["Red"], 2) == 5 and dock.aids_status.text == "Showing I 35, J 25, K 5."
    # A click on the row that is selected goes there again, after the person moved away.
    nodes["Red"].JumpSliceByOffsetting(0.0, 0.0, 3.0)
    nodes["Red"].values[0, 3] += 500
    nodes["Red"].jumps.clear()
    dock.aids_places.clicked.emit("index")
    assert plane(nodes["Red"], 2) == 5 and nodes["Red"].jumps == ["offset", "centre"]
    assert nodes["Red"].middle() == [35, 25, 5]
    # Nothing is selected in a list that was filled again, and nothing moves.
    select(dock.aids_places, -1)
    assert dock.aids_status.text == "Showing I 35, J 25, K 5."
    # The crosshair returns to how the person had it when the next sample opens.
    review.open({"id": "other"})
    assert scene.crosshair.mode == 0


@pytest.mark.parametrize("mode", ["annotation", "review"])
def test_slicer_brings_a_model_result_into_the_views_when_none_shows_it(review, mode):
    dock, scene, nodes = review.dock, review.scene, review.nodes
    # A session to annotate has none of the review aids, and needs none of them for this.
    dock.review_mode, dock.can_annotate = mode == "review", True
    review.aids.add_controls(dock)
    assert (dock.aids is None) is (mode == "annotation")
    review.open()
    dock.editor = SimpleNamespace(saveStateForUndo=lambda: None)
    proposal = {
        "id": "p-liver",
        "asset_id": "sample",
        "base_revision": 2,
        "label_ids": [2],
        "all_slices": True,
    }

    def answer(mask, **scope):
        dock.before_prediction = hashlib.sha256(dock.current_mask().tobytes()).hexdigest()
        dock.proposed((proposal | scope, mask))
        return [
            plane(nodes[name], axis) for name, axis in (("Yellow", 0), ("Green", 1), ("Red", 2))
        ]

    def jumps():
        moved = [node.jumps[:] for node in nodes.values()]
        for node in nodes.values():
            node.jumps.clear()
        return moved

    # The views are where the sample opened: on voxel 32, 24, 5. The liver the model finds
    # is in none of them, and is largest on slice 9.
    liver = np.zeros(SHAPE, np.uint8)
    liver[40:50, 30:40, 9] = 2
    liver[42:48, 32:38, 10] = 2
    assert answer(liver) == [44, 34, 9]
    # Each view shows the place already, so none is moved sideways, and each keeps its zoom.
    assert jumps() == [["offset"]] * 3
    assert [node.size for node in nodes.values()] == [(64, 48), (64, 12), (48, 12)]
    # It is no place of the review aids: no crosshair is put there.
    assert scene.crosshair.ras is None and scene.crosshair.mode == 0
    assert np.array_equal(dock.current_mask() == 2, liver == 2)
    # The person refines what is on screen. The answer adds more elsewhere than here, and
    # nobody is taken away from the slice they work on.
    more = liver.copy()
    more[40:50, 40:44, 9] = 2
    more[5:30, 5:30, 1] = 2
    assert answer(more) == [44, 34, 9] and jumps() == [[], [], []]
    # The same answer again, and one that only takes voxels away, move nothing.
    for mask in (more, liver, np.zeros(SHAPE, np.uint8)):
        assert answer(mask) == [44, 34, 9]
    assert jumps() == [[], [], []] and not np.any(dock.current_mask() == 2)
    # An answer for one slice that the person has left since is shown as well.
    one = np.zeros(SHAPE, np.uint8)
    one[10:20, 20:30, 2] = 2
    assert answer(one, all_slices=False, slice={"axis": 2, "index": 2}) == [14, 24, 2]
    assert jumps() == [["offset"]] * 3
    # A view that is not in the layout shows nobody the result, whatever its plane cuts.
    review.open()
    nodes["Red"].JumpSliceByOffsetting(*(AFFINE @ [0, 0, 9, 1])[:3])
    nodes["Red"].values[0, 3] += 500
    nodes["Yellow"].mapped = nodes["Green"].mapped = False
    nodes["Yellow"].JumpSliceByOffsetting(*(AFFINE @ [44, 0, 0, 1])[:3])
    jumps()
    # Red is on the slice, moved away from the liver: it is brought to it.
    assert answer(liver) == [44, 34, 9]
    assert jumps() == [["offset", "centre"], ["offset"], ["offset"]]
    assert nodes["Red"].middle() == [44, 34, 9]


def test_slicer_shows_the_earlier_revision_beside_the_mask_and_never_in_it(review):
    dock, aids = review.dock, review.aids
    review.open()
    review.show()
    edited = dock.current_mask()
    assert np.array_equal(edited, review.edited)
    review.calls.clear()
    click(dock.aids_earlier)
    assert review.calls == [("GET", "/api/annotations/a1/mask.bin")]
    review.ticks()
    (overlay,) = review.overlays()
    assert overlay.name == "Revision 1 · comparison" and overlay is dock.aids_overlay
    assert np.array_equal(overlay.mask(), review.earlier)
    # Slicer's editors and node lists never offer it, and a saved scene does not hold it.
    assert overlay.joined == overlay.settings == {"hidden": True, "saved": False}
    assert overlay.attributes == {"MONAILabel.Comparison": "earlier"}
    shown = overlay.display.settings
    assert shown["SaveWithScene"] is False and overlay.display in review.scene.nodes
    assert shown["Visibility2DFill"] is False and shown["Visibility2DOutline"] is True
    assert shown["Visibility3D"] is False
    # It was complete when it joined the scene: nothing of it is made or changed there.
    assert overlay.drawn == shown and overlay.reference is dock.volume
    # It lies on the voxels of the image and moves with it.
    (picture,) = {
        id(held): held
        for segment in overlay.segments.items.values()
        for held in segment.pictures.values()
    }.values()
    assert picture.shape == tuple(SHAPE) and np.array_equal(picture.grid, AFFINE)
    assert overlay.follows is None
    assert {name: segment.label for name, segment in overlay.segments.items.items()} == {
        "1": 1,
        "2": 2,
    }
    # One color for the comparison, so it is not taken for the mask.
    assert {segment.color for segment in overlay.segments.items.values()} == {aids.EARLIER}
    assert dock.aids_earlier.checked and dock.aids_button.text.endswith("· comparison shown")
    assert dock.aids_status.text == "Showing a read-only outline for comparison."
    # The mask that is edited, saved as a draft and submitted is the person's own.
    assert dock.segmentation is not overlay and np.array_equal(dock.current_mask(), edited)
    assert dock.proposal_id is None and review.sent() == []
    # It stays while the dock is put away, and goes when it is switched off.
    click(dock.aids_button)
    review.ticks()
    assert review.overlays() == [overlay]
    click(dock.aids_show_button)
    click(dock.aids_earlier)
    assert review.overlays() == [] and dock.aids_overlay is None and not dock.aids_earlier.checked
    assert dock.aids_status.text == "The comparison is hidden."
    assert dock.aids_button.text == "Review aids · 2 open pins"
    assert np.array_equal(dock.current_mask(), edited)


def test_slicer_comparison_follows_a_volume_whose_slices_slicer_reversed(review):
    dock = review.dock
    dock.reverses_slices = lambda volume, asset: True
    review.open()
    review.show()
    assert np.array_equal(dock.current_mask(), review.edited)
    click(dock.aids_earlier)
    review.ticks()
    (overlay,) = review.overlays()
    # The node holds the slices in the order of the loaded volume, as the mask's own node does.
    assert np.array_equal(overlay.mask()[:, :, ::-1], review.earlier)
    assert not np.array_equal(overlay.mask(), review.earlier)


@pytest.mark.parametrize("ending", ["accepted", "another sample", "the same sample again"])
def test_slicer_comparison_belongs_to_the_revision_it_was_read_for(review, ending):
    dock = review.dock
    review.open()
    review.show()
    click(dock.aids_earlier)
    review.ticks()
    assert len(review.overlays()) == 1
    if ending == "accepted":
        # The reviewer's corrections were accepted as the next revision.
        dock.reviewed(({"id": "a3", "revision": 3}, None), True)
        review.ticks(1)
    else:
        review.open({"id": "other" if ending == "another sample" else "sample"})
    assert review.overlays() == [] and review.scene.nodes == [dock.segmentation]
    assert dock.aids_overlay is None and dock.aids["shown"] is None
    assert not dock.aids_earlier.checked


def test_slicer_does_not_show_a_comparison_that_does_not_fit_the_image(review):
    dock = review.dock
    review.open()
    review.show()
    review.mask_files["/api/annotations/a1/mask.bin"] = review.earlier.tobytes()[:-1]
    click(dock.aids_earlier)
    review.ticks()
    assert review.overlays() == [] and not dock.aids_earlier.checked
    assert dock.aids_status.text == "The comparison mask does not fit this image."
    # An address other than the earlier revision's own mask is not read at all.
    review.changes = CHANGES | against(mask="/api/annotations/a2/mask.bin")
    review.calls.clear()
    click(dock.aids_refresh)
    review.ticks()
    assert dock.aids_changes.text == HIDDEN and not dock.aids_earlier.visible
    review.aids.toggle_earlier(dock)
    assert [path for _method, path in review.calls] == READS


def test_slicer_shows_a_stored_model_mask_and_how_the_annotation_differs_from_it(review):
    dock, aids = review.dock, review.aids
    review.open()
    review.show()
    review.calls.clear()
    # The first in the list is the mask the annotation started from.
    click(dock.aids_model_show)
    review.ticks()
    assert review.calls == [
        ("GET", "/api/proposals/p-origin/model-mask.bin"),
        ("GET", "/api/annotations/a2/changes?against_proposal=p-origin"),
    ]
    (overlay,) = review.overlays()
    assert overlay.name == "VISTA3D · comparison"
    assert {segment.color for segment in overlay.segments.items.values()} == {aids.MODEL}
    assert dock.aids_model_show.checked
    # Another one is chosen: the button says that it is not the one shown.
    dock.aids_masks.setCurrentIndex(1)
    assert not dock.aids_model_show.checked and review.overlays() == [overlay]
    review.calls.clear()
    click(dock.aids_model_show)
    review.ticks()
    assert review.calls == [
        ("GET", "/api/proposals/p-later/model-mask.bin"),
        ("GET", "/api/annotations/a2/changes?against_proposal=p-later"),
    ]
    # One comparison at a time.
    (overlay,) = review.overlays()
    assert overlay.name == "U-Net v3 · comparison" and dock.aids_model_show.checked
    assert np.array_equal(overlay.mask(), (review.earlier == 1).astype(np.uint8))
    assert dock.aids_against.text == (
        "Against the model mask shown:\nSpleen: 12 voxels added, 3 removed"
    )
    assert dock.aids_model_places.lines() == ["K 4 · Spleen +12 −3"]
    select(dock.aids_model_places, 0)
    assert dock.aids_status.text == "Showing I 11, J 12, K 4."
    # The earlier revision takes its place, and the summary of the model goes with it.
    click(dock.aids_earlier)
    review.ticks()
    (overlay,) = review.overlays()
    assert overlay.name == "Revision 1 · comparison"
    assert not dock.aids_model_show.checked and dock.aids_earlier.checked
    assert dock.aids_against.text == "" and dock.aids_model_places.lines() == []
    # Nothing was started, applied or submitted by any of it.
    assert review.sent() == [] and dock.proposal_id is None and dock.job_id is None
    assert np.array_equal(dock.current_mask(), review.edited)


def test_slicer_says_why_the_difference_from_a_model_cannot_be_read(review):
    dock = review.dock
    review.refuse["against_proposal"] = failure(422, "Choose a model mask of the same sample.")
    review.open()
    review.show()
    click(dock.aids_model_show)
    review.ticks()
    # The mask is still shown. Only its summary is missing.
    assert len(review.overlays()) == 1 and dock.aids_model_show.checked
    assert dock.aids_against.text == "Choose a model mask of the same sample."
    assert dock.aids_model_places.lines() == []


def test_slicer_runs_a_model_for_comparison_only_when_asked(review):
    dock, aids = review.dock, review.aids
    applied = []
    dock.proposed = applied.append
    review.open()
    review.show()
    click(dock.aids_compare)
    assert dock.aids_status.text == "Choose a model first." and review.sent() == []
    dock.aids_models.setCurrentIndex(1)
    click(dock.aids_compare)
    assert review.sent() == ["/api/assets/sample/model-masks"]
    assert review.compare == {"model_id": "m2", "base_revision": 2}
    review.ticks(1)
    # The panel follows the job like any other model run, and nothing else can be started.
    assert dock.job_id == "job" and dock.aids["job"] == "job"
    assert dock.aids_status.text == (
        "Running U-Net v3 for comparison. The mask in this viewer is kept."
    )
    assert not dock.aids_compare.enabled and not dock.aids_pin_add.enabled
    review.ticks(3)
    assert dock.job_id == "job" and review.overlays() == []
    made = LATER | {"proposal_id": "p-made", "mask": "/api/proposals/p-made/model-mask.bin"}
    review.model_masks = MODEL_MASKS | {"predictions": [made, LATER]}
    review.mask_files["/api/proposals/p-made/model-mask.bin"] = review.edited.tobytes()
    review.against_model["p-made"] = AGAINST_MODEL | {"against": made | {"kind": "proposal"}}
    review.calls.clear()
    review.jobs["job"] = {
        "id": "job",
        "kind": "model_comparison",
        "status": "succeeded",
        "progress": 1.0,
        "result": {"proposal_id": "p-made", "model_id": "m2"},
    }
    review.ticks()
    assert dock.job_id is None and dock.aids["job"] is None
    # Its mask is read from the route of model masks and shown beside the annotation.
    assert [path for _method, path in review.calls] == [
        "/api/jobs/job",
        "/api/assets/sample/model-masks",
        "/api/proposals/p-made/model-mask.bin",
        "/api/annotations/a2/changes?against_proposal=p-made",
    ]
    (overlay,) = review.overlays()
    assert overlay.name == "U-Net v3 · comparison" and overlay.attributes == {
        "MONAILabel.Comparison": "p-made"
    }
    assert dock.aids_status.text == "Showing the comparison with U-Net v3."
    assert len(dock.aids_masks.lines()) == 3 and dock.aids_masks.currentIndex == 1
    assert dock.aids_model_show.checked and dock.aids_compare.enabled
    # It never becomes the proposal of the annotation, and the chat keeps its own model.
    assert applied == [] and dock.proposal_id is None and dock.context == {}
    assert np.array_equal(dock.current_mask(), review.edited)
    assert aids.compared(dock, {"id": "other", "kind": "annotation", "result": {}}) is False


@pytest.mark.parametrize(
    "refusal",
    [
        failure(409, "The annotation changed. Reload before comparing."),
        failure(422, "SAM 2.1 needs points or a box. Choose a model that runs without prompts."),
        failure(403, ROLE),
    ],
)
def test_slicer_says_why_a_comparison_was_not_started(review, refusal):
    dock = review.dock
    review.open()
    review.show()
    review.refuse["/model-masks"] = refusal
    dock.aids_models.setCurrentIndex(1)
    click(dock.aids_compare)
    review.ticks()
    assert dock.aids_status.text == str(refusal)
    assert dock.job_id is None and dock.aids["job"] is None and review.overlays() == []
    assert dock.aids_compare.enabled


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_slicer_shows_nothing_for_a_comparison_that_did_not_finish(review, status):
    dock = review.dock
    review.open()
    review.show()
    dock.aids_models.setCurrentIndex(1)
    click(dock.aids_compare)
    review.ticks(2)
    review.jobs["job"] = {"id": "job", "kind": "model_comparison", "status": status, "error": None}
    if status == "failed":
        review.jobs["job"]["error"] = "The model ran out of memory."
    review.ticks()
    assert dock.job_id is None and dock.aids["job"] is None and review.overlays() == []
    assert dock.aids_status.text == "The comparison did not finish."
    expected = "The model ran out of memory." if status == "failed" else "cancelled"
    assert review.messages == [("Assistant · error", expected)]
    assert dock.aids_compare.enabled


def test_slicer_never_applies_a_mask_that_was_made_for_comparison(review):
    dock = review.dock
    review.open()
    applied = []
    dock.apply_mask = applied.append
    dock.editor = SimpleNamespace(saveStateForUndo=lambda: applied.append("undo"))
    proposal = {
        "id": "p-made",
        "status": "comparison",
        "asset_id": "sample",
        "base_revision": 2,
        "label_ids": [1],
    }
    with pytest.raises(RuntimeError, match="A mask made for comparison is not applied"):
        dock.proposed((proposal, np.ones(SHAPE, np.uint8)))
    assert applied == [] and dock.proposal_id is None


def test_slicer_comparison_job_ends_in_the_aids_even_when_it_was_started_elsewhere(review):
    dock = review.dock
    started = []
    dock.run = lambda work, callback: started.append(callback)
    review.open()
    made = LATER | {"proposal_id": "p-made", "mask": "/api/proposals/p-made/model-mask.bin"}
    review.model_masks = MODEL_MASKS | {"predictions": [made]}
    review.mask_files["/api/proposals/p-made/model-mask.bin"] = review.earlier.tobytes()
    review.against_model["p-made"] = AGAINST_MODEL | {"against": made | {"kind": "proposal"}}
    dock.job_id = "elsewhere"
    dock.job_updated(
        {
            "id": "elsewhere",
            "kind": "model_comparison",
            "status": "succeeded",
            "progress": 1.0,
            "result": {"proposal_id": "p-made"},
        }
    )
    # The panel did not fetch it as a proposal to apply.
    assert started == [] and dock.proposal_id is None
    # Without an open sample there is nothing to show it beside, and it is still not applied.
    dock.aids_task, dock.asset, dock.job_id = None, None, "elsewhere"
    review.calls.clear()
    dock.job_updated(
        {
            "id": "elsewhere",
            "kind": "model_comparison",
            "status": "succeeded",
            "progress": 1.0,
            "result": {"proposal_id": "p-made"},
        }
    )
    assert started == [] and dock.aids_task is None and review.calls == []


def test_slicer_records_coverage_answers_with_the_acceptance(review):
    dock = review.dock
    review.open()
    review.show()
    assert dock.aids_coverage.visible and dock.aids_coverage.text == "Accept with coverage"
    assert dock.aids_coverage.tip == "Accept the mask in this viewer with these coverage answers"
    # Nothing is chosen until a structure is selected.
    assert not dock.aids_answer.enabled and not dock.aids_coverage.enabled
    assert not dock.aids_structure_go.enabled
    select(dock.aids_structures, 0)
    assert dock.aids_answer.enabled and dock.aids_answer.currentIndex == 0
    dock.aids_answer.setCurrentIndex(3)
    assert dock.aids_structures.lines()[0] == "Spleen · Present · your answer: Uncertain"
    # Uncertain alone is not a coverage answer the server takes.
    assert not dock.aids_coverage.enabled
    dock.aids_answer.setCurrentIndex(1)
    assert dock.aids_structures.lines()[0] == "Spleen · Present · your answer: Present"
    assert dock.aids_coverage.enabled and dock.aids_structures.currentRow == 0
    select(dock.aids_structures, 1)
    assert dock.aids_answer.currentIndex == 0
    dock.aids_answer.setCurrentIndex(1)
    # The row of the first structure shows its answer again when it is selected.
    select(dock.aids_structures, 0)
    assert dock.aids_answer.currentIndex == 1
    # The mask in the viewer has no liver: what the server would refuse is said at once.
    click(dock.aids_coverage)
    assert dock.aids_status.text == "Liver is marked present, but the mask has none of it."
    assert review.sent() == []
    # Selecting a structure changes no answer, so what was said stays until one changes.
    select(dock.aids_structures, 1)
    assert dock.aids_status.text == "Liver is marked present, but the mask has none of it."
    dock.aids_answer.setCurrentIndex(2)
    assert dock.aids_status.text == ""
    dock.proposal_id = "p-applied"
    review.coverage = COVERAGE | {"revision": 3, "annotation_id": "a3"}
    worked(dock, 47, 5)
    click(dock.aids_coverage)
    review.ticks(1)
    assert review.sent() == ["/api/assets/sample/inspections"]
    ((payload, edit),) = review.submitted
    assert payload == review.edited.tobytes()
    # The time and the edits of the sample go with the mask, as with Accept current mask.
    assert edit == {
        "base_revision": 2,
        "present": [1],
        "absent": [2],
        "uncertain": [],
        "accept": True,
        "decision_id": None,
        "comment": "",
        "active_seconds": 47,
        "edits": 5,
    }
    # The panel goes on as after its own Accept current mask.
    assert dock.asset["revision"] == 3 and dock.asset["annotation_id"] == "a3"
    assert review.completed == ["Review submitted"] and dock.proposal_id is None
    assert dock.correction.report() == {"active_seconds": 0, "edits": 0}
    # The answers were for the revision that was accepted. The new one starts without.
    review.ticks()
    assert dock.aids["answers"] == {} and not dock.aids_coverage.enabled
    assert dock.aids_structures.lines() == ["Spleen · Present", "Liver · Uninspected"]


def test_slicer_goes_to_a_structure_in_the_mask_of_the_viewer(review):
    dock = review.dock
    review.open()
    review.show()
    select(dock.aids_structures, 0)
    click(dock.aids_structure_go)
    # Slices 4 to 7 hold as much of it. The first of them is shown.
    assert (
        dock.aids_status.text == "Showing I 14, J 19, K 4." and plane(review.nodes["Red"], 2) == 4
    )
    select(dock.aids_structures, 1)
    click(dock.aids_structure_go)
    assert dock.aids_status.text == "The mask in this viewer has no Liver."
    assert plane(review.nodes["Red"], 2) == 4


def test_slicer_keeps_the_sample_when_the_server_refuses_the_coverage(review):
    dock = review.dock
    review.open()
    review.show()
    review.refuse["/inspections"] = failure(
        409, "The mask changed. Recheck which labels are present or absent."
    )
    select(dock.aids_structures, 0)
    dock.aids_answer.setCurrentIndex(1)
    worked(dock, 47, 5)
    click(dock.aids_coverage)
    review.ticks()
    assert dock.aids_status.text == (
        "The mask changed. Recheck which labels are present or absent."
    )
    assert dock.asset["revision"] == 2 and review.completed == []
    # The answers are kept for another try, and so is what the sample took so far.
    assert dock.aids["answers"] == {1: "present"} and dock.aids_coverage.enabled
    assert dock.correction.report() == {"active_seconds": 47, "edits": 5}


def test_slicer_reviewer_accepts_with_coverage_naming_the_decision_seen(review):
    dock = review.dock
    review.decisions = [{"id": "d2", "annotation_id": "a3", "verdict": "accepted", "comment": ""}]
    review.open(decision={"id": "d1"})
    review.show()
    dock.review_comment.text = "Lower pole checked"
    assert dock.aids_coverage.visible and dock.aids_coverage.text == "Accept with coverage"
    select(dock.aids_structures, 0)
    dock.aids_answer.setCurrentIndex(1)
    dock.proposal_id = "p-applied"
    worked(dock, 18, 2)
    click(dock.aids_coverage)
    review.ticks(1)
    ((payload, edit),) = review.submitted
    assert payload == review.edited.tobytes()
    assert edit == {
        "base_revision": 2,
        "present": [1],
        "absent": [],
        "uncertain": [],
        "accept": True,
        "decision_id": "d1",
        "comment": "Lower pole checked",
        "active_seconds": 18,
        "edits": 2,
    }
    assert review.completed == ["Review submitted"] and dock.asset["revision"] == 3
    assert dock.correction.report() == {"active_seconds": 0, "edits": 0}
    assert dock.decision == review.decisions[0] and dock.review_comment.text == ""


def test_slicer_reads_an_unknown_decision_before_a_reviewer_accepts_with_coverage(review):
    dock = review.dock
    review.decisions = [{"id": "d7", "annotation_id": "a2", "verdict": "changes_requested"}]
    review.open(decision=False)
    review.show()
    select(dock.aids_structures, 0)
    dock.aids_answer.setCurrentIndex(1)
    click(dock.aids_coverage)
    review.ticks(1)
    # Nothing was sent: the reviewer first sees what a colleague decided.
    assert review.submitted == [] and dock.decision == review.decisions[0]
    assert dock.aids_status.text == (
        "The latest review decision was read again. Check it, then accept again."
    )
    assert "Needs changes" in review.messages[-1][1]
    click(dock.aids_coverage)
    review.ticks(1)
    assert review.submitted[0][1]["decision_id"] == "d7"


def test_slicer_shows_a_colleagues_decision_instead_of_accepting_over_it(review):
    dock = review.dock
    review.decisions = [{"id": "d9", "annotation_id": "a2", "verdict": "changes_requested"}]
    review.refuse["/inspections"] = failure(409, "Another decision was recorded.")
    review.open(decision={"id": "d1"})
    review.show()
    select(dock.aids_structures, 0)
    dock.aids_answer.setCurrentIndex(1)
    click(dock.aids_coverage)
    review.ticks(1)
    assert dock.aids_status.text.startswith("Another reviewer's decision arrived: Needs changes.")
    assert dock.decision == review.decisions[0] and dock.asset["revision"] == 2
    assert review.completed == []


@pytest.mark.parametrize(
    "state, shown, note",
    [
        ({}, True, ""),
        ({"can_annotate": True}, True, ""),
        # An account that may not review accepts nothing, whatever else it may do.
        ({"can_annotate": True, "can_review": False}, False, ""),
        # Nothing is submitted, so there is nothing to accept.
        ({"asset": {"id": "sample", "revision": 0, "annotation_id": None}}, False, ""),
        ({"recordable": False}, False, "Coverage answers cannot be recorded for this sample."),
    ],
)
def test_slicer_coverage_is_recorded_only_where_the_account_may_accept(review, state, shown, note):
    dock, state = review.dock, dict(state)
    review.coverage = COVERAGE | {"recordable": state.pop("recordable", True)}
    review.open()
    review.show()
    # The panel learns of the account's roles, or of the sample, while the dock is open.
    vars(dock).update(
        {name: dock.asset | value if name == "asset" else value for name, value in state.items()}
    )
    review.aids.render(dock)
    assert dock.aids_structures.lines() == ["Spleen · Present", "Liver · Uninspected"]
    assert dock.aids_coverage.visible is shown and dock.aids_answer.visible is shown
    assert dock.aids_coverage_note.text == note
    # The action itself refuses too, whatever the buttons show.
    dock.aids["answers"] = {1: "present"}
    review.aids.submit_coverage(dock)
    review.ticks()
    assert (review.sent() == ["/api/assets/sample/inspections"]) is shown


def test_slicer_goes_to_a_pin_and_resolves_only_what_the_server_allows(review):
    dock = review.dock
    review.open()
    review.show()
    assert not dock.aids_pin_go.enabled and not dock.aids_pin_resolve.enabled
    select(dock.aids_pins, 0)
    # Another person's pin: this account may look at it, not resolve it.
    assert dock.aids_pin_go.enabled and not dock.aids_pin_resolve.enabled
    click(dock.aids_pin_go)
    assert (
        dock.aids_status.text == "Showing I 12, J 14, K 6." and plane(review.nodes["Red"], 2) == 6
    )
    review.aids.resolve_pin(dock)
    review.ticks()
    assert review.sent() == []
    select(dock.aids_pins, 1)
    assert dock.aids_pin_resolve.enabled
    review.calls.clear()
    click(dock.aids_pin_resolve)
    review.ticks()
    assert review.calls == [
        ("POST", "/api/projects/project/pins/p2/resolve-pin"),
        ("GET", "/api/assets/sample/pins"),
    ]
    assert len(dock.aids_pins.lines()) == 1 and dock.aids_tabs.titles[3] == "Pins (1)"
    assert dock.aids_status.text == "Pin resolved." and dock.aids_button.text.endswith("1 open pin")
    # The list was filled again, so nothing is selected.
    assert not dock.aids_pin_go.enabled and not dock.aids_pin_resolve.enabled


def test_slicer_says_why_a_pin_was_not_resolved(review):
    dock = review.dock
    review.open()
    review.show()
    review.refuse["/resolve-pin"] = failure(
        403, "Only the author or a project reviewer can resolve this pin."
    )
    select(dock.aids_pins, 1)
    click(dock.aids_pin_resolve)
    review.ticks()
    assert dock.aids_status.text == "Only the author or a project reviewer can resolve this pin."
    assert len(dock.aids_pins.lines()) == 2 and dock.aids_pin_resolve.enabled


def test_slicer_adds_a_pin_in_the_middle_of_the_selected_view(review):
    dock = review.dock
    review.pins = []
    review.open({"revision": 0, "annotation_id": None})
    review.model_masks = MODEL_MASKS | {"revision": 0}
    review.coverage = COVERAGE | {"revision": 0}
    # Also reachable with the options of the sample, for one with nothing to look at yet.
    assert dock.aids_button.text == "Review aids" and dock.aids_show_button.enabled
    review.show()
    assert dock.aids_dock.visible and dock.aids_pin_place.text == (
        "Place: the centre of the selected slice view"
    )
    click(dock.aids_pin_add)
    assert dock.aids_status.text == "Write a comment or a question." and review.sent() == []
    dock.aids_pin_note.text = "  Is this the adrenal?  "
    dock.aids_pin_help.checked = True
    dock.slice_view = "Green"
    click(dock.aids_pin_add)
    review.ticks()
    assert review.sent() == ["/api/assets/sample/pins"]
    assert review.pins[0] | {"id": "", "author": ""} == PINS[1] | {
        "id": "",
        "author": "",
        "base_revision": 0,
        # The middle of the coronal view that shows row 24.
        "position": [32, 24, 6],
        "label_id": None,
        "message": "Is this the adrenal?",
        "help_requested": True,
    }
    assert dock.aids_status.text == "Pin added at I 32, J 24, K 6."
    assert dock.aids_pin_note.text == "" and dock.aids_pin_help.checked is False
    assert len(dock.aids_pins.lines()) == 1 and dock.aids_button.text == "Review aids · 1 open pin"


def test_slicer_takes_one_click_in_a_slice_view_as_the_place_of_a_pin(review):
    dock, mice = review.dock, review.mice
    review.open()
    review.show()
    held = []
    review.namespace["spatial_hints"].cancel_placement = lambda dock: held.append("put down")
    click(dock.aids_pin_pick)
    # A hint tool that is held would take the same click.
    assert held == ["put down"] and dock.aids_pin_pick.checked
    assert [len(mouse.observers) for mouse in mice.values()] == [2, 2, 2]
    assert review.cursors == [(name, "cross") for name in mice]
    # The click is the aids' own: Slicer and its Segment Editor do not act on it.
    assert mice["Yellow"].mouse("press", 20, 3) is False
    assert dock.aids["place"] is None
    review.turn()
    assert dock.aids["place"] == [32, 20, 3]
    assert dock.aids_pin_place.text == "Place: I 32, J 20, K 3"
    assert dock.aids_status.text == "Pin place: I 32, J 20, K 3."
    assert review.scene.crosshair.ras == (26.0, 6.0, 9.0)
    # It waited for one click. The mouse is Slicer's again.
    assert [len(mouse.observers) for mouse in mice.values()] == [0, 0, 0]
    assert review.cursors[3:] == [(name, None) for name in mice]
    assert not dock.aids_pin_pick.checked and dock.aids_pick is None
    assert mice["Yellow"].mouse("press", 20, 3) is True
    dock.aids_pin_note.text = "Here"
    click(dock.aids_pin_add)
    review.ticks()
    assert review.pins[-1]["position"] == [32, 20, 3] and review.pins[-1]["base_revision"] == 2
    # The next pin starts without a place.
    assert dock.aids["place"] is None and dock.aids_pin_place.text.endswith("selected slice view")
    assert np.array_equal(dock.current_mask(), review.edited)


@pytest.mark.parametrize(
    "ending", ["button", "escape in a view", "escape in the dock", "hint tool", "outside"]
)
def test_slicer_stops_waiting_for_a_place(review, ending):
    dock, mice = review.dock, review.mice
    review.open()
    review.show()
    click(dock.aids_pin_pick)
    said = "No place was chosen."
    if ending == "button":
        click(dock.aids_pin_pick)
    elif ending == "escape in a view":
        mice["Red"].key = "a"
        assert mice["Red"].notify("key") is True and dock.aids_pick is not None
        mice["Red"].key = "Escape"
        mice["Red"].notify("key")
        review.turn()
    elif ending == "escape in the dock":
        dock.aids_escape.activated.emit()
    elif ending == "hint tool":
        dock.interaction_mode = "positive_point"
        review.ticks(1)
        said = "Click the place in a slice view, or choose the button again to cancel."
    else:
        # Beside the image, where the view shows no voxel.
        review.nodes["Red"].values[0, 3] -= 100
        mice["Red"].mouse("press", 5, 5)
        review.turn()
        said = "Choose a location in the image first."
    assert dock.aids_pick is None and not dock.aids_pin_pick.checked
    assert [len(mouse.observers) for mouse in mice.values()] == [0, 0, 0]
    assert dock.aids["place"] is None and dock.aids_status.text == said
    # A click that comes late does nothing.
    review.turn()
    dock.aids_escape.activated.emit()
    assert dock.aids_status.text == said


@pytest.mark.parametrize(
    "refusal",
    [
        failure(409, "The source revision changed. Reload before commenting."),
        failure(403, ROLE),
    ],
)
def test_slicer_keeps_the_comment_when_the_server_refuses_a_pin(review, refusal):
    dock = review.dock
    review.open()
    review.show()
    dock.aids_pin_note.text = "Look here"
    count = len(review.pins)
    review.refuse["/pins"] = refusal
    click(dock.aids_pin_add)
    review.ticks()
    assert dock.aids_status.text == str(refusal) and len(review.pins) == count
    assert dock.aids_pin_note.text == "Look here" and len(dock.aids_pins.lines()) == count


def test_slicer_offers_no_pin_or_comparison_to_an_account_that_may_not_add_one(review):
    dock = review.dock
    review.open()
    review.show()
    # The account lost its roles while the dock was open. What was read stays.
    vars(dock).update(can_annotate=False, can_review=False)
    review.aids.render(dock)
    assert len(dock.aids_pins.lines()) == 2 and dock.aids_places.lines()
    assert not dock.aids_button.visible and not dock.aids_show_button.visible
    for name in ("aids_pin_note", "aids_pin_help", "aids_pin_pick", "aids_pin_add"):
        assert getattr(dock, name).visible is False
    assert not dock.aids_compare.visible and not dock.aids_models.visible
    assert not dock.aids_coverage.visible
    # The actions refuse too, whatever the buttons show.
    dock.aids_pin_note.text = "Look here"
    review.aids.add_pin(dock)
    dock.aids_models.currentIndex = 1
    review.aids.compare(dock)
    review.ticks()
    assert review.sent() == []


def test_slicer_drops_an_answer_that_arrives_for_another_sample(review):
    dock, worker = review.dock, Held()
    review.open()
    dock.executor = worker
    click(dock.aids_show_button)
    review.ticks()
    assert len(worker.waiting) == 1 and dock.aids_status.text == "Reading…"
    # While the read is on its way, the aids take no second request.
    assert not dock.aids_refresh.enabled and not dock.aids_pin_add.enabled
    review.aids.refresh(dock)
    review.ticks()
    assert len(worker.waiting) == 1
    # Another sample is opened before the answer is here.
    review.pins = []
    dock.executor = Inline()
    review.open({"id": "other", "revision": 1, "annotation_id": "b1"})
    worker.release()
    review.ticks()
    assert dock.aids["key"] == ("other", 1)
    assert dock.aids_pins.lines() == [] and dock.aids_pins_note.text == "No open pins."


def test_slicer_drops_a_comparison_that_arrives_after_the_sample_was_accepted(review):
    dock, worker = review.dock, Held()
    review.open()
    review.show()
    dock.executor = worker
    click(dock.aids_earlier)
    assert len(worker.waiting) == 1 and not dock.aids_earlier.enabled
    dock.reviewed(({"id": "a3", "revision": 3}, None), True)
    worker.release()
    dock.executor = Inline()
    review.coverage = COVERAGE | {"revision": 3}
    review.ticks()
    assert review.overlays() == [] and dock.aids["shown"] is None


# --- The hooks of the panel ---------------------------------------------------------------


def test_slicer_panel_tells_the_aids_when_it_is_busy_ticks_and_opens(desk, monkeypatch):
    namespace, dock = desk()
    aids, told = namespace["review_aids"], []
    monkeypatch.setattr(aids, "refresh_controls", lambda dock, busy: told.append(("busy", busy)))
    monkeypatch.setattr(aids, "tick", lambda dock: told.append(("tick",)))
    dock.set_busy(True)
    dock.set_busy(False)
    assert told == [("busy", True), ("busy", False)]
    told.clear()
    type(dock).tick(dock)
    assert told == [("tick",)]
    # A sample that was opened is in place when the aids hear of it.
    monkeypatch.setattr(aids, "opened", lambda dock: told.append(("opened", dock.asset["id"])))
    dock.reverses_slices = lambda volume, asset: False
    dock.sync_labels = lambda node: None
    dock.configure_interaction = lambda: None
    asset = {"id": "source", "name": "ct.nii.gz", "revision": 2, "annotation_id": "a2"}
    told.clear()
    dock.opened((asset, "/tmp/ct.nii", None, None))
    assert told == [("opened", "source")]


def test_slicer_update_in_place_leaves_no_click_or_read_of_the_earlier_aids(desk):
    namespace, dock = desk(mode="review")
    stopped = []
    dock.aids_pick = SimpleNamespace(stop=lambda: stopped.append("pick"))
    dock.aids_task = ("future", "finish", None)
    dock.aids["stale"] = False
    first = dock.aids_dock
    updated, same = desk(mode="review")
    assert same is dock and updated is not namespace
    assert stopped == ["pick"] and dock.aids_pick is None and dock.aids_task is None
    # The dock is kept, and what it shows is read again by the release that runs now.
    assert dock.aids_dock is first and dock.aids["stale"] is True


def test_slicer_annotation_panel_is_built_without_the_aids_and_reads_nothing_for_them(desk):
    namespace, dock = desk()
    assert dock.review_mode is False
    assert dock.aids is None and dock.aids_dock is None
    assert dock.aids_button is None and dock.aids_show_button is None
    # No control of the aids was made, so none is connected.
    made = [name for name in vars(dock) if name.startswith("aids_")]
    assert sorted(made) == [
        "aids_button",
        "aids_dock",
        "aids_pick",
        "aids_show_button",
        "aids_task",
    ]
    # A manager opens a sample with a second revision: the timer reads nothing for the aids.
    asked = []
    dock.request = lambda path, body=None, raw=False, headers=None: asked.append(path)
    dock.can_annotate = dock.can_review = True
    dock.asset = {"id": "source", "revision": 2, "annotation_id": "a2"}
    aids = namespace["review_aids"]
    aids.opened(dock)
    for _ in range(6):
        aids.tick(dock)
    dock.set_busy(False)
    assert asked == [] and dock.aids is None and dock.aids_task is None


def test_slicer_update_in_place_takes_the_aids_from_an_annotation_session(desk):
    # The release that built this panel gave every session the aids.
    _first, dock = desk(mode="review")
    dock.review_mode = False
    removed, overlay = [], SimpleNamespace(GetScene=lambda: None)
    built = {name: getattr(dock, name) for name in ("aids_dock", "aids_show_button", "aids_button")}
    for name, control in built.items():
        control.hide = lambda name=name: removed.append(("hidden", name))
        control.setParent = lambda parent, name=name: removed.append(("out", name, parent))
        control.deleteLater = lambda name=name: removed.append(("deleted", name))
    held = [name for name in vars(dock) if name.startswith("aids_")]
    assert {"aids_refresh", "aids_earlier", "aids_coverage", "aids_pin_add"} < set(held)
    dock.aids_overlay, dock.aids["shown"] = overlay, "earlier"
    dock.aids_pick = SimpleNamespace(stop=lambda: removed.append(("stopped", "pick")))
    second, same = desk()
    assert same is dock and dock.aids is None and dock.aids_overlay is None
    # The dock goes first: hiding it tells nothing that is already gone. Each is out of the
    # window before it is deleted.
    assert removed == [
        ("stopped", "pick"),
        *(
            step
            for name in built
            for step in (("hidden", name), ("out", name, None), ("deleted", name))
        ),
    ]
    # The panel keeps no name for a control that went with the dock: the next update in
    # place has none of them to connect.
    assert [name for name in held if getattr(dock, name) is not None] == []
    _third, again = desk()
    assert again is dock and dock.aids is None and dock.aids_dock is None
    # The panel goes on without them.
    aids = second["review_aids"]
    dock.asset = {"id": "source", "revision": 2, "annotation_id": "a2"}
    aids.opened(dock)
    type(dock).tick(dock)
    dock.set_busy(False)
    assert aids.compared(dock, {"id": "job", "kind": "model_comparison"}) is False


# --- Against the server -------------------------------------------------------------------


def over(http):
    """The panel's request, answered by the server of the test."""

    def request(path, body=None, raw=False, headers=None):
        if body is None:
            response = http.get(path)
        elif isinstance(body, bytes):
            response = http.post(path, content=body, headers=headers or {})
        else:
            response = http.post(path, json=body)
        if not response.is_success:
            raise failure(response.status_code, str(response.json().get("detail")))
        return response.content if raw else response.json()

    return request


def submit(http, asset, mask, revision):
    response = http.post(
        f"/api/assets/{asset['id']}/review-mask",
        params={"base_revision": revision, "covered_labels": [0, 1, 2]},
        content=mask.tobytes(),
    )
    assert response.status_code == 201, response.text
    return response.json()


def records(http, kind):
    with http.app.state.services.store.reading() as db:
        rows = db.connection.execute("SELECT data FROM records WHERE kind=?", (kind,)).fetchall()
    return [json.loads(row[0]) for row in rows]


def test_slicer_review_aids_follow_the_server(review, http, client, seeded):
    setup, assets = seeded
    dock, aids, project_id = review.dock, review.aids, setup["project_id"]
    source = next(asset for asset in assets if asset["kind"] == "volume3d")
    shape = source["spatial_shape"]
    first = np.asarray(reference_mask(source["id"]), dtype=np.uint8)
    second = first.copy()
    second[0:3, 0:4, 2] = 1
    second[..., 5][second[..., 5] == 1] = 0
    one = submit(http, source, first, 0)
    two = submit(http, source, second, 1)
    # The doubles of the scene stand for a volume with this sample's grid.
    review.shape = shape
    vars(dock).update(
        request=over(http),
        project_id=project_id,
        project=client.get(f"/api/projects/{project_id}"),
        can_review=True,
    )
    names = [label["name"] for label in dock.project["labels"] if label["id"]]
    review.open(client.get(f"/api/assets/{source['id']}"), second)
    assert dock.asset["revision"] == 2 and dock.asset["annotation_id"] == two["id"]
    assert dock.aids_button.visible and dock.aids_button.text == "Review aids"
    before = {kind: len(records(http, kind)) for kind in ("Job", "Proposal", "Annotation")}
    review.show()

    # What changed, and the earlier revision beside the mask.
    assert dock.aids_changes.text.splitlines()[0] == "Since revision 1:"
    assert f"{names[0]}: 12 voxels added, 87 removed" in dock.aids_changes.text
    assert dock.aids_places.lines() == [f"K 2 · {names[0]} +12 −0", f"K 5 · {names[0]} +0 −87"]
    select(dock.aids_places, 0)
    place = [int(value) for value in dock.aids_status.text[8:-1].replace(",", "").split()[1::2]]
    assert place[2] == 2 and second[tuple(place)] == 1 and first[tuple(place)] == 0
    click(dock.aids_earlier)
    review.ticks()
    (overlay,) = review.overlays()
    assert np.array_equal(overlay.mask(), first) and overlay.name == "Revision 1 · comparison"
    assert np.array_equal(dock.current_mask(), second)

    # No model has made a mask of it, and opening the aids ran none.
    assert dock.aids_against.text == "No model mask is stored for this sample."
    assert dock.aids_models.lines() == ["Choose a model…", "Test segmenter"]
    assert {kind: len(records(http, kind)) for kind in before} == before

    # A model is run for comparison because the person asks for it.
    dock.aids_models.setCurrentIndex(1)
    click(dock.aids_compare)
    for _ in range(600):
        review.ticks(1)
        if dock.job_id is None and dock.aids_task is None:
            break
        time.sleep(0.02)
    review.ticks()
    assert dock.aids_status.text == "Showing the comparison with Test segmenter.", review.messages
    (made,) = [p for p in records(http, "Proposal") if p["status"] == "comparison"]
    (overlay,) = review.overlays()
    assert overlay.attributes == {"MONAILabel.Comparison": made["id"]}
    model_mask = http.get(f"/api/proposals/{made['id']}/model-mask.bin").content
    assert np.array_equal(overlay.mask(), np.frombuffer(model_mask, np.uint8).reshape(shape))
    assert dock.aids_masks.lines()[0].startswith("Test segmenter · ")
    assert dock.aids_against.text.startswith("Against the model mask shown:")
    # The annotation, its revision and the mask in the viewer are as they were.
    assert client.get(f"/api/assets/{source['id']}")["revision"] == 2
    assert len(records(http, "Annotation")) == before["Annotation"]
    assert dock.proposal_id is None and np.array_equal(dock.current_mask(), second)

    # Pins: added in the middle of the view, listed, and resolved by one who may.
    dock.aids_pin_note.text = "Check the lower pole."
    review.nodes["Red"].values = np.asarray(dock.asset["affine"], dtype=float) @ np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 3], [0, 0, 0, 1]], dtype=float
    )
    review.nodes["Red"].size = (shape[0], shape[1])
    click(dock.aids_pin_add)
    review.ticks()
    (pin,) = client.get(f"/api/assets/{source['id']}/pins")
    middle = [int(np.floor(shape[0] / 2 + 0.5)), int(np.floor(shape[1] / 2 + 0.5)), 3]
    assert pin["position"] == middle and pin["base_revision"] == 2
    assert pin["message"] == "Check the lower pole." and pin["label_id"] is None
    assert dock.aids_pins.lines() == [
        f"Check the lower pole. — owner · I {middle[0]}, J {middle[1]}, K 3"
    ]
    # An annotator who did not write it may read it and not resolve it, also on a panel
    # that was built while the account could still review.
    member(client, project_id, "ann", "annotator")
    sign_in(http, "ann")
    click(dock.aids_refresh)
    review.ticks()
    select(dock.aids_pins, 0)
    assert dock.aids_pin_go.enabled and not dock.aids_pin_resolve.enabled
    dock.aids["read"]["pins"]["value"][0]["can_resolve"] = True
    aids.resolve_pin(dock)
    review.ticks()
    assert dock.aids_status.text == "Only the author or a project reviewer can resolve this pin."
    assert len(client.get(f"/api/assets/{source['id']}/pins")) == 1
    sign_in(http, "owner")
    click(dock.aids_refresh)
    review.ticks()
    select(dock.aids_pins, 0)
    click(dock.aids_pin_resolve)
    review.ticks()
    assert client.get(f"/api/assets/{source['id']}/pins") == []
    assert dock.aids_pins_note.text == "No open pins."

    # Coverage answers go through the rules of the web form, with the acceptance. The
    # reviewer corrected the mask first, so what is accepted is the next revision.
    assert dock.aids_structures.lines() == [f"{name} · Present" for name in names]
    corrected = second.copy()
    corrected[0:2, 0:2, 3] = 1
    dock.write_mask(corrected, dock.asset, dock.volume, dock.segmentation)
    select(dock.aids_structures, 0)
    dock.aids_answer.setCurrentIndex(1)
    select(dock.aids_structures, 1)
    dock.aids_answer.setCurrentIndex(3)
    dock.review_comment.text = "Upper slice added"
    click(dock.aids_coverage)
    review.ticks(1)
    assert review.completed == ["Review submitted"], dock.aids_status.text
    saved = client.get(f"/api/assets/{source['id']}")
    assert saved["revision"] == 3 == dock.asset["revision"]
    assert dock.asset["annotation_id"] == saved["annotation_id"] != two["id"]
    (decision,) = client.get(f"/api/projects/{project_id}/decisions")
    assert decision["annotation_id"] == saved["annotation_id"] and dock.decision == decision
    assert decision["verdict"] == "accepted" and decision["comment"] == "Upper slice added"
    stored = http.get(f"/api/annotations/{saved['annotation_id']}/mask.bin").content
    # What was accepted is the mask of the viewer. No comparison is in it.
    assert stored == corrected.tobytes()
    assert stored not in (first.tobytes(), second.tobytes(), model_mask)
    review.ticks()
    assert review.overlays() == []
    assert dock.aids_structures.lines() == [f"{names[0]} · Present", f"{names[1]} · Uncertain"]
    assert one["id"] != two["id"]

    # Someone else submits a newer revision: the viewer says so and changes nothing.
    submit(http, source, first, 3)
    dock.aids_pin_note.text = "Late"
    click(dock.aids_pin_add)
    review.ticks()
    assert dock.aids_status.text == "The source revision changed. Reload before commenting."
    dock.aids_models.setCurrentIndex(1)
    click(dock.aids_compare)
    review.ticks()
    assert dock.aids_status.text == "The annotation changed. Reload before comparing."
    assert dock.job_id is None
    select(dock.aids_structures, 0)
    dock.aids_answer.setCurrentIndex(1)
    click(dock.aids_coverage)
    review.ticks()
    assert review.completed == ["Review submitted"] and dock.asset["revision"] == 3
    click(dock.aids_refresh)
    review.ticks()
    assert dock.aids_coverage_note.text == answers.MOVED and dock.aids_against.text == answers.MOVED
    assert client.get(f"/api/assets/{source['id']}/pins") == []

    # Someone outside the project reads nothing here.
    other = client.post("/api/projects", {"name": "Elsewhere"})
    member(client, other["id"], "elsewhere", "manager")
    sign_in(http, "elsewhere")
    review.open(dock.asset | {"revision": 4}, first)
    assert dock.aids_button.text == "Review aids"
    review.show()
    assert dock.aids_changes.text == ROLE and dock.aids_against.text == ROLE
    assert dock.aids_coverage_note.text == ROLE and dock.aids_pins_note.text == ROLE
    assert dock.aids_pins.lines() == [] and dock.aids_structures.lines() == []
    dock.aids_pin_note.text = "From outside"
    click(dock.aids_pin_add)
    review.ticks()
    assert dock.aids_status.text == ROLE
    sign_in(http, "owner")
    assert client.get(f"/api/assets/{source['id']}/pins") == []


def test_slicer_reviewer_accepts_with_coverage_on_the_server(review, http, client, seeded):
    setup, assets = seeded
    dock, project_id = review.dock, setup["project_id"]
    source = next(asset for asset in assets if asset["kind"] == "volume3d")
    mask = np.asarray(reference_mask(source["id"]), dtype=np.uint8)
    submitted = submit(http, source, mask, 0)
    names = [label["name"] for label in client.get(f"/api/projects/{project_id}")["labels"][1:]]
    review.shape = source["spatial_shape"]
    vars(dock).update(
        request=over(http), project_id=project_id, project=client.get(f"/api/projects/{project_id}")
    )

    def decisions():
        return client.get(f"/api/projects/{project_id}/decisions")

    def choose():
        review.open(
            client.get(f"/api/assets/{source['id']}"),
            mask,
            review_mode=True,
            can_review=True,
            can_annotate=False,
            decision=None,
        )
        review.show()
        assert dock.aids_coverage.visible and dock.aids_coverage.text == "Accept with coverage"
        select(dock.aids_structures, 0)
        dock.aids_answer.setCurrentIndex(1)
        dock.review_comment.text = "Edges checked"
        click(dock.aids_coverage)
        review.ticks(1)

    # An annotator's panel that offered it all the same is refused by the server.
    member(client, project_id, "ann", "annotator")
    sign_in(http, "ann")
    choose()
    assert dock.aids_status.text == ROLE and review.completed == []
    assert dock.review_comment.text == "Edges checked"
    sign_in(http, "owner")
    assert decisions() == []

    choose()
    assert review.completed == ["Review submitted"], dock.aids_status.text
    (decision,) = decisions()
    assert decision["verdict"] == "accepted" and decision["comment"] == "Edges checked"
    saved = client.get(f"/api/assets/{source['id']}")
    # The mask in the viewer was the submitted one: it is accepted as it is.
    assert decision["annotation_id"] == saved["annotation_id"] == dock.asset["annotation_id"]
    assert saved["revision"] == dock.asset["revision"]
    stored = http.get(f"/api/annotations/{saved['annotation_id']}/mask.bin").content
    assert stored == mask.tobytes() and submitted["id"]
    assert dock.decision == decision and dock.review_comment.text == ""
    review.ticks()
    assert dock.aids_structures.lines()[0] == f"{names[0]} · Present"
