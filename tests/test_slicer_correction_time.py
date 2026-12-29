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

"""The time and the edits that the Slicer panel states with each mask, driven without Slicer.

`tests/slicer/correction_time.py` repeats the counting inside Slicer with a real mouse and
keyboard on real segmentations.
"""

import hashlib
import json
import sys
import urllib.parse
from types import SimpleNamespace

import numpy as np
import pytest
import test_slicer_features as features
import test_slicer_review_aids as aids
import test_viewer_drafts_slicer as drafts
from test_viewer_drafts_slicer import failure, input_events, worked
from volume_fixture import reference_mask

from monailabel.core.inspection import Correction
from monailabel.viewers.resources import correction_time as timing

bridge, desk, reviewer = drafts.bridge, drafts.desk, drafts.reviewer
queue, review = features.queue, aids.review

NOTHING = {"active_seconds": 0, "edits": 0}


class Time:
    """The time a clock reads, which the test moves."""

    def __init__(self):
        self.at = 0.0

    def __call__(self):
        return self.at


def test_clock_counts_the_seconds_within_the_cut_off_after_each_input():
    time = Time()
    clock = timing.Clock(time)
    # Without input no time passes, however long the sample is open.
    time.at = 500
    assert clock.seconds() == 0
    clock.input()
    time.at = 512.5
    assert clock.seconds() == 12.5
    # The person stops. Thirty seconds after the latest input the time stands still.
    clock.input()
    time.at = 542.5
    assert clock.seconds() == 42.5
    time.at = 1000
    assert clock.seconds() == 42.5
    # More input begins another stretch. What lies between the two is not counted.
    clock.input()
    time.at = 1004
    clock.input()
    time.at = 1010.25
    assert clock.seconds() == 52.75
    # Whole seconds are stated, and never one that has not passed.
    assert clock.report() == {"active_seconds": 52, "edits": 0}
    # The cut-off is the clock's own.
    brief = timing.Clock(time, idle=2)
    brief.input()
    time.at += 60
    assert brief.seconds() == 2 and timing.IDLE == 30


def test_clock_counts_an_edit_once_and_not_as_input():
    time = Time()
    clock = timing.Clock(time)
    clock.input()
    # A model answers two minutes after it was asked. The wait is not time at work.
    time.at = 120
    clock.edit()
    time.at = 125
    assert clock.report() == {"active_seconds": 30, "edits": 1}
    clock.edit()
    assert clock.report() == {"active_seconds": 30, "edits": 2}


def test_clock_states_no_more_than_the_server_takes():
    time = Time()
    clock = timing.Clock(time, idle=10_000_000)
    clock.input()
    time.at = timing.MOST_SECONDS + 0.5
    assert clock.report()["active_seconds"] == 604_800
    time.at = 700_000
    clock.edits = timing.MOST_EDITS + 5
    assert clock.report() == {"active_seconds": 604_800, "edits": 1_000_000}
    # What was above them is not carried into the next revision.
    clock.submitted()
    assert clock.report() == NOTHING


def test_clock_starts_again_only_when_the_server_saved_the_submission():
    time = Time()
    clock = timing.Clock(time)
    clock.input()
    time.at = 20
    clock.input()
    clock.edit()
    clock.edit()
    time.at = 25
    assert clock.report() == {"active_seconds": 25, "edits": 2}
    # The server refused it. Nothing is lost, and the work goes on.
    time.at = 30
    clock.input()
    clock.edit()
    time.at = 31
    assert clock.report() == {"active_seconds": 31, "edits": 3}
    # While that submission is on its way, the person goes on as well.
    time.at = 33
    clock.input()
    clock.edit()
    clock.submitted()
    # What was stated is gone. What came after it belongs to the next revision.
    time.at = 34
    assert clock.report() == {"active_seconds": 3, "edits": 1}
    clock.submitted()
    assert clock.report() == NOTHING
    # An answer that comes twice takes nothing twice.
    clock.submitted()
    assert clock.report() == NOTHING
    # Another sample starts from nothing, whatever was on its way.
    clock.input()
    clock.edit()
    time.at = 40
    assert clock.report() == {"active_seconds": 6, "edits": 1}
    clock.reset()
    assert clock.report() == NOTHING
    clock.submitted()
    time.at = 400
    assert clock.report() == NOTHING


class Grid:
    """A segment's binary labelmap: when it last changed, and whether it holds a voxel."""

    def __init__(self, changed, empty=False):
        self.changed, self.empty = changed, empty

    def GetMTime(self):
        return self.changed

    def GetExtent(self):
        return (0, -1, 0, -1, 0, -1) if self.empty else (3, 9, 2, 8, 0, 4)


def segmentation(*grids, scene=True):
    """A segmentation node with one segment for each labelmap. None is a segment without."""
    node = SimpleNamespace(grids=list(grids), GetScene=lambda: scene)

    def segment(index):
        return SimpleNamespace(
            GetRepresentation=lambda name: node.grids[index] if name == "Binary labelmap" else None
        )

    segments = SimpleNamespace(GetNumberOfSegments=lambda: len(node.grids), GetNthSegment=segment)
    node.GetSegmentation = lambda: segments
    return node


def test_voxels_are_told_apart_by_the_labelmaps_that_hold_any():
    assert timing.voxels(None) is None
    # A node that left the scene is no sample either.
    assert timing.voxels(segmentation(Grid(5), scene=None)) is None
    shared = Grid(7)
    node = segmentation(shared, Grid(9), Grid(2, empty=True), None)
    assert timing.voxels(node) == {7, 9}
    # A new label has no voxels yet: it shares the labelmap of others or has an empty one.
    node.grids += [shared, Grid(11, empty=True)]
    assert timing.voxels(node) == {7, 9}
    assert timing.voxels(segmentation()) == frozenset()


def test_one_change_of_the_voxels_is_one_edit():
    spleen, liver = Grid(5), Grid(6)
    dock = SimpleNamespace(segmentation=segmentation(spleen, liver), correction=timing.Clock())

    def ticks(count=3):
        for _ in range(count):
            timing.tick(dock)
        return dock.correction.edits

    timing.opened(dock)
    assert ticks() == 0
    # A stroke.
    spleen.changed = 8
    assert ticks() == 1
    # A tool's result that changes two labels at once.
    spleen.changed, liver.changed = 9, 10
    assert ticks() == 2
    # A label is added and gets its first voxels with the next stroke.
    dock.segmentation.grids.append(Grid(12, empty=True))
    assert ticks() == 2
    dock.segmentation.grids[-1].empty = False
    assert ticks() == 3
    # What is written without the person changing anything is taken as it is.
    spleen.changed = 20
    timing.settle(dock)
    assert ticks() == 3
    # The scene is closed, and a sample is opened into it: neither is an edit.
    kept, dock.segmentation = dock.segmentation, None
    assert ticks() == 3
    dock.segmentation = kept
    assert ticks() == 3
    # Another sample starts from nothing, with its voxels as they were loaded.
    dock.correction.input()
    dock.segmentation = segmentation(Grid(1))
    timing.opened(dock)
    assert ticks() == 0 and dock.correction.report() == NOTHING


def doubles():
    """Qt and Slicer as far as the input listener needs them."""
    qt = SimpleNamespace()
    input_events(qt)
    app = SimpleNamespace(listeners=[])
    app.installEventFilter, app.removeEventFilter = app.listeners.append, app.listeners.remove
    main = object()
    return qt, SimpleNamespace(app=app, util=SimpleNamespace(mainWindow=lambda: main)), main


def test_listener_takes_what_the_person_does_and_no_pointer_that_only_moves():
    qt, slicer, main = doubles()
    dock = SimpleNamespace(segmentation=None)
    timing.watch(dock, qt, slicer)
    (listener,) = slicer.app.listeners
    # The window owns it, so it ends with the window.
    assert listener is dock.correction_listener and listener.parent is main
    time = dock.correction.now = Time()

    def counted(name, buttons=0, sent=False):
        dock.correction.reset()
        time.at += 100
        event = SimpleNamespace(
            type=lambda: getattr(qt.QEvent, name),
            buttons=lambda: buttons,
            spontaneous=lambda: not sent,
        )
        # Every event goes on to where it was going.
        assert listener.eventFilter(None, event) is False
        time.at += 5
        return dock.correction.seconds()

    for name in timing.INPUT:
        assert counted(name) == 5, name
        # Qt sends the same kinds of event itself, as to a list whose entries change.
        assert counted(name, sent=True) == 0, name
    # A key that a shortcut takes is among them, and so is a wheel.
    assert {"KeyPress", "ShortcutOverride", "Wheel", "MouseButtonPress"} <= set(timing.INPUT)
    # A drag is input for as long as a button is held.
    assert counted("MouseMove", buttons=1) == 5
    assert counted("MouseMove", buttons=1, sent=True) == 0
    # A pointer that only moves is not, and nor is what Slicer does by itself.
    for name in ("MouseMove", "Timer", "Paint"):
        assert counted(name) == 0, name


def test_update_in_place_goes_on_counting_with_one_listener():
    qt, slicer, _ = doubles()
    dock = SimpleNamespace(segmentation=segmentation(Grid(3)))
    timing.watch(dock, qt, slicer)
    # The voxels are taken as they are when the counting begins.
    assert dock.correction.report() == NOTHING and dock.correction_voxels == {3}
    first, clock = dock.correction_listener, dock.correction
    time = clock.now = Time()
    clock.input()
    time.at = 9
    clock.edit()
    clock.edit()
    # A stroke that the earlier release had not counted yet.
    dock.segmentation.grids[0].changed = 4

    timing.watch(dock, qt, slicer)
    assert slicer.app.listeners == [dock.correction_listener]
    assert dock.correction_listener is not first and first.deleted
    assert dock.correction is not clock
    dock.correction.now = time
    assert dock.correction.report() == {"active_seconds": 9, "edits": 2}
    timing.tick(dock)
    assert dock.correction.edits == 3
    # The new listener counts on the clock of the panel: the stretch from before the
    # update ended at its cut-off, and a key begins the next.
    press = SimpleNamespace(type=lambda: qt.QEvent.KeyPress, spontaneous=lambda: True)
    time.at = 200
    dock.correction_listener.eventFilter(None, press)
    time.at = 201
    assert dock.correction.report() == {"active_seconds": 31, "edits": 3}

    # A clock of another release may keep other things. What both know is kept.
    dock.correction = SimpleNamespace(edits=4, since=None, legacy=True)
    timing.watch(dock, qt, slicer)
    assert dock.correction.report() == {"active_seconds": 0, "edits": 4}
    assert not hasattr(dock.correction, "legacy") and len(slicer.app.listeners) == 1


class App(drafts.Control):
    """Slicer's application, which keeps the listeners it is given."""

    def __init__(self):
        super().__init__()
        self.listeners = []

    def installEventFilter(self, listener):
        self.listeners.append(listener)

    def removeEventFilter(self, listener):
        self.listeners.remove(listener)


def test_slicer_panel_listens_once_and_keeps_its_count_through_an_update_in_place(desk):
    app = sys.modules["slicer"].app = App()
    first, dock = desk()
    (listener,) = app.listeners
    assert type(dock.correction) is first["correction_time"].Clock
    time = dock.correction.now = Time()
    press = SimpleNamespace(
        type=lambda: sys.modules["qt"].QEvent.MouseButtonPress, spontaneous=lambda: True
    )
    assert listener.eventFilter(None, press) is False
    time.at = 7
    dock.correction.edit()

    second, updated = desk()
    assert updated is dock and app.listeners == [dock.correction_listener]
    assert dock.correction_listener is not listener and listener.deleted
    assert type(dock.correction) is second["correction_time"].Clock
    dock.correction.now = time
    assert dock.correction.report() == {"active_seconds": 7, "edits": 1}
    # Each tick of the panel looks for an edit.
    looked = []
    second["correction_time"].voxels = lambda node: looked.append(node) or frozenset()
    type(dock).tick(dock)
    assert looked == [dock.segmentation]


def carried(dock):
    """Record the two numbers of each request a panel sends, under the name of its route."""
    found, request = [], dock.request

    def recording(path, body=None, raw=False, headers=None):
        route, _, query = path.partition("?")
        stated = None
        if route.endswith("/review-mask"):
            stated = {name: values[-1] for name, values in urllib.parse.parse_qs(query).items()}
        elif route.endswith("/review-complete"):
            stated = json.loads(headers["X-MONAILABEL-REVIEW"])
        elif route.endswith("/decision"):
            stated = body
        if stated is not None:
            numbers = [stated.get(name) for name in ("active_seconds", "edits")]
            found.append((route.rsplit("/", 1)[1], *(n if n is None else int(n) for n in numbers)))
        return request(path, body, raw=raw, headers=headers)

    dock.request = recording
    return found


def test_slicer_states_time_and_edits_with_a_submission_and_starts_again(queue):
    dock, sent = queue.dock, carried(queue.dock)
    time = worked(dock, 41, 3)
    # A refused submission keeps both, and the next one states them again.
    queue.refuse["/review-mask"] = failure(409, "This sample has a newer revision. Reload it.")
    dock.save()
    assert sent == [("review-mask", 41, 3)] and queue.completed == []
    queue.refuse.clear()
    time[0] = 45
    dock.correction.input()
    dock.correction.edit()
    dock.save()
    assert sent[-1] == ("review-mask", 45, 4) and len(queue.completed) == 1
    # The server has them. The next revision of the sample starts from nothing.
    assert dock.correction.report() == NOTHING
    dock.save()
    assert sent[-1] == ("review-mask", 0, 0)
    # Submit and next states them the same way before it moves on.
    worked(dock, 12, 1)
    dock.save(and_next=True)
    assert sent[-1] == ("review-mask", 12, 1) and queue.opened == ["second"]
    assert dock.correction.report() == NOTHING


@pytest.mark.parametrize("and_next", [False, True])
def test_slicer_states_time_and_edits_with_the_mask_a_reviewer_accepts(queue, and_next):
    dock, sent = queue.dock, carried(queue.dock)
    dock.review_mode = True
    worked(dock, 41, 3)
    # A refused acceptance ends nothing.
    queue.refuse["/review-complete"] = failure(422, "Review each submitted region separately.")
    dock.review_decision("accepted", and_next=and_next)
    assert sent == [("review-complete", 41, 3)] and queue.opened == []
    queue.refuse.clear()
    # Request changes saves no mask: nothing is stated, and the count goes on.
    dock.review_decision("changes_requested")
    assert sent[-1] == ("decision", None, None)
    assert dock.correction.report() == {"active_seconds": 41, "edits": 3}
    dock.review_decision("accepted", and_next=and_next)
    assert sent[-1] == ("review-complete", 41, 3)
    assert dock.correction.report() == NOTHING
    assert queue.opened == (["second"] if and_next else [])


def test_slicer_starts_the_time_and_the_edits_again_when_a_sample_opens(bridge, monkeypatch):
    dock, _ = drafts.opening(bridge, monkeypatch)
    asset = {"id": "source", "name": "ct.nii.gz", "revision": 2, "annotation_id": "a2"}
    settled = []
    monkeypatch.setattr(bridge[0].opened.__globals__["correction_time"], "settle", settled.append)
    worked(dock, 41, 3)
    dock.opened((asset, "/tmp/ct.nii", None, None))
    assert dock.correction.report() == NOTHING
    # Edits are counted from the voxels of the sample as it was loaded.
    assert settled == [dock] and dock.asset is asset
    # A sample that could not be loaded leaves the open one and its count as they were.
    worked(dock, 12, 1)
    sys.modules["slicer"].util.loadVolume = lambda path: None
    with pytest.raises(RuntimeError, match="Slicer could not load the NIfTI volume"):
        dock.opened((asset | {"id": "other"}, "/tmp/other.nii", None, None))
    assert dock.correction.report() == {"active_seconds": 12, "edits": 1}
    assert dock.asset is asset and len(settled) == 1


def test_slicer_counts_a_model_answer_that_changed_the_mask_and_no_restored_draft(review):
    dock, slicer = review.dock, sys.modules["slicer"]
    writes, write = [0], slicer.util.updateSegmentBinaryLabelmapFromArray

    def written(*arguments):
        # As in Slicer, every write is a change of the labelmap, whatever it writes.
        writes[0] += 1
        write(*arguments)

    slicer.util.updateSegmentBinaryLabelmapFromArray = written
    review.namespace["correction_time"].voxels = lambda node: node and frozenset(writes)
    review.open()
    worked(dock, 0, 0)
    review.namespace["correction_time"].opened(dock)
    review.ticks()
    assert dock.correction.edits == 0
    dock.editor = SimpleNamespace(saveStateForUndo=lambda: None)
    proposal = {
        "id": "p-applied",
        "asset_id": "sample",
        "base_revision": 2,
        "label_ids": [1],
        "all_slices": True,
    }

    def answer(mask):
        dock.before_prediction = hashlib.sha256(dock.current_mask().tobytes()).hexdigest()
        dock.proposed((proposal, mask))
        review.ticks()
        return dock.correction.edits

    # The model's answer is applied because the person asked for it: one edit.
    assert answer(review.earlier) == 1
    assert np.array_equal(dock.current_mask() == 1, review.earlier == 1)
    # The same answer again leaves the mask as it is.
    assert answer(review.earlier) == 1 and dock.proposal_id == "p-applied"
    # A draft that is put back is the work of an earlier session.
    dock.apply_mask(review.edited, edit=False)
    review.ticks()
    assert dock.correction.edits == 1 and np.array_equal(dock.current_mask(), review.edited)
    # What the person has the chat clear is an edit, like any other write of the panel.
    dock.apply_mask(review.earlier)
    review.ticks()
    assert dock.correction.edits == 2


def test_slicer_time_and_edits_are_kept_by_a_real_server(queue, http, client, seeded):
    setup, volumes = seeded
    project_id, first, other = setup["project_id"], volumes[0]["id"], volumes[1]["id"]
    dock, messages = queue.dock, queue.messages
    # The person has a model segment the first sample, as the panel's Update does.
    job = client.post(f"/api/assets/{first}/annotate", {"model_id": setup["baseline_id"]})
    proposal = client.wait(job["id"])["proposal_id"]
    answer = http.get(f"/api/proposals/{proposal}/mask.bin").content
    masks = {
        first: np.frombuffer(answer, dtype=np.uint8).copy(),
        other: np.asarray(reference_mask(other), dtype=np.uint8),
    }

    def request(path, body=None, raw=False, headers=None):
        if body is None:
            response = http.get(path)
        elif isinstance(body, bytes):
            response = http.post(path, content=body, headers=headers)
        else:
            response = http.post(path, json=body)
        if not response.is_success:
            raise failure(response.status_code, response.json()["detail"])
        return response.content if raw else response.json()

    def totals():
        data = client.get(f"/api/projects/{project_id}/corrections")
        return data["cases"], data["active_seconds"], data["edits"]

    vars(dock).update(
        request=request,
        project_id=project_id,
        project=client.get(f"/api/projects/{project_id}"),
        asset=client.get(f"/api/assets/{first}"),
        current_mask=lambda: masks[dock.asset["id"]],
        proposal_id=proposal,
    )
    # The annotator corrects what the model made and submits it.
    masks[first][:4] = 1
    worked(dock, 75, 6)
    dock.save()
    assert dock.asset["revision"] == 1 and messages == []
    assert dock.correction.report() == NOTHING and totals() == (0, 0, 0)
    # The reviewer corrects it as well before accepting. The server adds the two up.
    masks[first][4:8] = 2
    dock.review_mode, dock.decision = True, None
    worked(dock, 20, 2)
    dock.review_decision("accepted")
    assert dock.asset["revision"] == 2 and messages == []
    assert totals() == (1, 95, 8)

    # More than the server takes is stated as the most it takes, and the mask is saved.
    dock.review_mode, dock.asset = False, client.get(f"/api/assets/{other}")
    time = worked(dock, 40, 0)
    dock.correction.idle, dock.correction.edits = 10_000_000, 1_000_007
    dock.correction.input()
    time[0] = 700_000
    dock.save()
    assert dock.asset["revision"] == 1 and messages == []


def test_clock_states_its_numbers_for_a_draft_without_starting_a_submission():
    time = Time()
    clock = timing.Clock(time)
    clock.input()
    time.at = 25.5
    clock.edit()
    clock.edit()
    assert clock.kept() == {"active_seconds": 25, "edits": 2}
    # A draft is no submission. An answer of the server to one takes nothing off.
    clock.submitted()
    assert clock.kept() == {"active_seconds": 25, "edits": 2}
    # A draft that is saved while a submission is on its way leaves what that one stated.
    assert clock.report() == {"active_seconds": 25, "edits": 2}
    time.at = 28
    clock.input()
    clock.edit()
    time.at = 29
    assert clock.kept() == {"active_seconds": 29, "edits": 3}
    clock.submitted()
    assert clock.kept() == {"active_seconds": 3, "edits": 1}
    # A draft states no more than the server takes either.
    long = timing.Clock(time, idle=10_000_000)
    long.input()
    time.at += 700_000
    long.edits = timing.MOST_EDITS + 5
    assert long.kept() == {"active_seconds": 604_800, "edits": 1_000_000}


def test_clock_goes_on_from_the_numbers_of_a_restored_draft():
    time = Time()
    clock = timing.Clock(time)
    clock.input()
    time.at = 4
    clock.resume({"id": "earlier", "active_seconds": 75, "edits": 6})
    # The seconds in this session count beside them. Putting a draft back is no edit.
    assert clock.kept() == {"active_seconds": 79, "edits": 6}
    time.at = 10
    clock.edit()
    assert clock.report() == {"active_seconds": 85, "edits": 7}
    # The server saved the mask with all of it. The next revision starts from nothing.
    clock.submitted()
    assert clock.report() == NOTHING
    # A draft that kept only one of the two brings that one.
    clock.resume({"active_seconds": 30})
    clock.resume({"edits": 2})
    assert clock.report() == {"active_seconds": 30, "edits": 2}


@pytest.mark.parametrize(
    "draft",
    [
        None,
        "earlier",
        {},
        {"id": "earlier", "base_revision": 3},
        {"active_seconds": -1, "edits": 6},
        {"active_seconds": 604_801, "edits": 6},
        {"active_seconds": 75, "edits": -1},
        {"active_seconds": 75, "edits": 1_000_001},
        {"active_seconds": 75.5, "edits": 6},
        {"active_seconds": "75", "edits": 6},
        {"active_seconds": True, "edits": 6},
        {"active_seconds": None, "edits": 6},
        {"active_seconds": 75, "edits": None},
        {"active_seconds": 75, "edits": [6]},
    ],
)
def test_clock_takes_nothing_from_a_draft_whose_numbers_no_viewer_measured(draft):
    time = Time()
    clock = timing.Clock(time)
    clock.input()
    time.at = 4
    clock.edit()
    # Neither number is taken when one of them cannot be right, and nothing is guessed.
    assert timing.measured(draft) == (0, 0)
    clock.resume(draft)
    assert clock.report() == {"active_seconds": 4, "edits": 1}
    # The most a viewer can have measured is taken.
    clock.resume({"active_seconds": 604_800, "edits": 1_000_000})
    assert clock.edits == 1_000_001 and clock.report()["edits"] == 1_000_000


viewer = drafts.viewer


def stated(viewer):
    """What the latest save of a draft told the server beside the mask."""
    path = next(path for path, headers in reversed(viewer.requests) if headers)
    return dict(urllib.parse.parse_qsl(path.partition("?")[2], keep_blank_values=True))


def test_slicer_draft_keeps_the_time_the_edits_and_the_proposal(viewer):
    viewer.start()
    time = worked(viewer.dock, 75, 6)
    viewer.dock.proposal_id = "p-applied"
    viewer.edit()
    assert stated(viewer) == {
        "mode": "annotation",
        "base_revision": "3",
        "active_seconds": "75",
        "edits": "6",
        "proposal_id": "p-applied",
    }
    # A draft is no submission: the count goes on, and the next save says where it is.
    time[0] = 80
    viewer.dock.correction.edit()
    # The person undid the model's answer. The draft is told that it began as none.
    viewer.dock.proposal_id = None
    viewer.edit(1)
    assert stated(viewer) == {
        "mode": "annotation",
        "base_revision": "3",
        "active_seconds": "80",
        "edits": "7",
        "proposal_id": "",
    }
    assert viewer.dock.correction.report() == {"active_seconds": 80, "edits": 7}


def test_slicer_review_draft_names_no_proposal(viewer):
    viewer.dock.review_mode = True
    viewer.start()
    worked(viewer.dock, 12, 1)
    # A reviewer's submission names none, so the draft of a review keeps none.
    viewer.dock.proposal_id = "p-applied"
    viewer.edit()
    assert stated(viewer) == {
        "mode": "review",
        "base_revision": "3",
        "active_seconds": "12",
        "edits": "1",
        "proposal_id": "",
    }


def test_slicer_goes_on_from_the_time_the_edits_and_the_proposal_of_a_restored_draft(viewer):
    time = worked(viewer.dock, 4, 0)
    earlier = {
        "id": "earlier",
        "base_revision": 3,
        "active_seconds": 75,
        "edits": 6,
        "proposal_id": "p-applied",
    }
    recovery = viewer.start(dict(earlier))
    # A draft that waits to be restored changes nothing.
    assert viewer.dock.correction.kept() == {"active_seconds": 4, "edits": 0}
    assert viewer.dock.proposal_id is None
    recovery.restore()
    # The mask is put back without an edit, and the count goes on from the draft's.
    assert viewer.applied == [False] and viewer.mask.all()
    assert viewer.dock.correction.kept() == {"active_seconds": 79, "edits": 6}
    assert viewer.dock.proposal_id == "p-applied"
    # It is restored once.
    recovery.restore()
    assert viewer.dock.correction.kept() == {"active_seconds": 79, "edits": 6}
    time[0] = 10
    viewer.dock.correction.edit()
    viewer.key += 1
    viewer.mask.flat[0] = 2
    viewer.ticks()
    viewer.ticks(1.5)
    assert viewer.saves() == ["earlier"]
    assert stated(viewer) == {
        "mode": "annotation",
        "base_revision": "3",
        "active_seconds": "85",
        "edits": "7",
        "proposal_id": "p-applied",
    }


@pytest.mark.parametrize(
    "numbers",
    [
        {},
        {"active_seconds": 9_000_000, "edits": 6},
        {"active_seconds": 75, "edits": -2},
        {"active_seconds": "75", "edits": "6"},
    ],
)
def test_slicer_restores_a_draft_without_usable_numbers_from_nothing(viewer, numbers):
    worked(viewer.dock, 4, 1)
    recovery = viewer.start({"id": "earlier", "base_revision": 3, **numbers})
    recovery.restore()
    # The mask of a draft from an earlier release comes back. Its time is not known.
    assert viewer.applied == [False] and viewer.mask.all()
    assert viewer.dock.correction.kept() == {"active_seconds": 4, "edits": 1}
    assert viewer.dock.proposal_id is None


def test_slicer_takes_no_numbers_from_a_draft_it_could_not_restore(viewer):
    worked(viewer.dock, 4, 1)
    viewer.mask.flat[0] = 1
    held = {"id": "earlier", "base_revision": 3, "active_seconds": 75, "edits": 6}
    recovery = viewer.start(held | {"proposal_id": "p-applied"})
    with pytest.raises(RuntimeError, match="Undo local edits before restoring this draft"):
        recovery.restore()
    assert viewer.applied == [] and recovery.pending
    assert viewer.dock.correction.kept() == {"active_seconds": 4, "edits": 1}
    assert viewer.dock.proposal_id is None
    # Nor from one of an older revision, which is not offered.
    viewer.mask.flat[0] = 0
    recovery.draft["base_revision"] = 2
    recovery.restore()
    assert viewer.applied == [] and viewer.dock.correction.edits == 1


def test_a_submission_is_read_for_the_proposal_it_names():
    link = drafts.volume_drafts
    query = "/api/assets/a1/review-mask?base_revision=2&covered_labels=0&covered_labels=1"
    edit = {"base_revision": 2, "answers": {"1": "complete"}, "proposal_id": "p1"}
    coverage = {"X-Edit": json.dumps(edit), "X-Other": "kept"}
    assert link.named(query + "&proposal_id=p1&edits=3", None) == "p1"
    assert link.named("/api/assets/a1/inspections", coverage) == "p1"
    # A submission of a mask that began as none names none.
    assert link.named(query, None) is None
    assert link.named(query + "&proposal_id=", {}) is None
    assert link.named("/api/assets/a1/inspections", {"X-Edit": json.dumps({})}) is None
    assert link.named("/api/assets/a1/review-complete", {"X-MONAILABEL-REVIEW": "{}"}) is None

    # Without the proposal, everything else is as it was stated.
    path, headers = link.unnamed(query + "&proposal_id=p1&edits=3", None)
    assert path == query + "&edits=3" and headers is None
    path, headers = link.unnamed("/api/assets/a1/inspections", coverage)
    assert path == "/api/assets/a1/inspections" and headers["X-Other"] == "kept"
    assert json.loads(headers["X-Edit"]) == {"base_revision": 2, "answers": {"1": "complete"}}
    assert link.named(path, headers) is None and json.loads(coverage["X-Edit"]) == edit

    asset = {"id": "a1", "revision": 2}
    pending = {"id": "p1", "asset_id": "a1", "status": "pending", "base_revision": 2}
    assert link.stands(pending, asset)
    for change in (
        {"asset_id": "a2"},
        {"status": "accepted"},
        {"status": "rejected"},
        {"status": "comparison"},
        {"base_revision": 1},
        {"base_revision": 3},
    ):
        assert not link.stands(pending | change, asset), change
    for missing in (None, [], {}, {"id": "p1"}):
        assert not link.stands(missing, asset)


def answering(dock, proposals):
    """Have a panel's server know these proposals. Returns what each submission names."""
    named, request = [], dock.request

    def answered(path, body=None, raw=False, headers=None):
        route, _, query = path.partition("?")
        if route.startswith("/api/proposals/"):
            found = proposals.get(route.rsplit("/", 1)[1])
            if isinstance(found, Exception):
                raise found
            if found is None:
                raise failure(404, "Proposal not found.")
            return found
        if route.endswith("/review-mask"):
            named.append(urllib.parse.parse_qs(query).get("proposal_id", [None])[-1])
        elif route.endswith("/inspections"):
            named.append(json.loads(headers["X-Edit"]).get("proposal_id"))
        return request(path, body, raw=raw, headers=headers)

    dock.request = answered
    return named


PENDING = {"id": "p1", "asset_id": "first", "status": "pending", "base_revision": 1}


def test_slicer_names_a_proposal_that_still_stands_when_it_submits(queue):
    later = PENDING | {"id": "p2", "base_revision": 2}
    dock, named = queue.dock, answering(queue.dock, {"p1": PENDING, "p2": later})
    dock.proposal_id = "p1"
    worked(dock, 41, 3)
    dock.save()
    assert named == ["p1"] and len(queue.completed) == 1 and queue.messages == []
    assert dock.proposal_id is None and dock.correction.report() == NOTHING
    # The answer about coverage names one the same way: here a model's answer to the
    # revision that was just saved.
    assert dock.asset["revision"] == 2
    dock.proposal_id = "p2"
    edit = {"base_revision": 2, "answers": {}, "proposal_id": "p2"}
    queue.refuse["/inspections"] = failure(422, "Answer for every label.")
    with pytest.raises(RuntimeError, match="Answer for every label"):
        dock.submit_mask("/api/assets/first/inspections", b"mask", {"X-Edit": json.dumps(edit)})
    assert named == ["p1", "p2"] and dock.proposal_id == "p2"


@pytest.mark.parametrize(
    "found",
    [
        PENDING | {"status": "accepted"},
        PENDING | {"status": "rejected"},
        PENDING | {"asset_id": "second"},
        PENDING | {"base_revision": 0},
        failure(403, "This refinement preview is private."),
        None,
    ],
)
def test_slicer_submits_without_a_proposal_that_no_longer_stands(queue, found):
    dock, named = queue.dock, answering(queue.dock, {"p1": found})
    # A draft of an earlier session named it. Since then it was decided or went away.
    dock.proposal_id = "p1"
    sent = carried(dock)
    worked(dock, 41, 3)
    dock.save()
    # The mask is saved with its time. It is said to have begun as no proposal.
    assert named == [None] and sent == [("review-mask", 41, 3)]
    assert len(queue.completed) == 1 and queue.messages == []
    assert dock.proposal_id is None and dock.correction.report() == NOTHING
    # So is one that goes with an answer about coverage.
    dock.proposal_id = "p1"
    edit = {"base_revision": 1, "answers": {}, "proposal_id": "p1", "active_seconds": 5}
    queue.refuse["/inspections"] = failure(422, "Answer for every label.")
    with pytest.raises(RuntimeError, match="Answer for every label"):
        dock.submit_mask("/api/assets/first/inspections", b"mask", {"X-Edit": json.dumps(edit)})
    assert named == [None, None] and dock.proposal_id is None


def test_slicer_sends_no_proposal_it_could_not_ask_about(queue):
    dock = queue.dock
    named = answering(dock, {"p1": failure(503, "The server is starting.")})
    dock.proposal_id = "p1"
    worked(dock, 41, 3)
    dock.save()
    # Nothing is submitted, with or without it: the person tries again.
    assert named == [] and queue.completed == []
    assert queue.messages == ["The server is starting."]
    assert dock.proposal_id == "p1"
    assert dock.correction.report() == {"active_seconds": 41, "edits": 3}


def test_slicer_recovers_when_a_proposal_is_decided_while_the_mask_is_on_its_way(queue):
    proposals = {"p1": PENDING}
    dock, named = queue.dock, answering(queue.dock, proposals)
    dock.proposal_id = "p1"
    worked(dock, 41, 3)
    # It stood when it was asked about, and the server refused it a moment later.
    queue.refuse["/review-mask"] = failure(409, "Proposal is not pending for this asset.")
    dock.save()
    assert named == ["p1"] and queue.completed == []
    assert queue.messages == ["Proposal is not pending for this asset."]
    queue.refuse.clear()
    proposals["p1"] = PENDING | {"status": "rejected"}
    # The person submits again, and the mask goes without it.
    dock.save()
    assert named == ["p1", None] and len(queue.completed) == 1


class Shown:
    """A label or a button of the panel that keeps what it was last told."""

    def __init__(self):
        self.text, self.visible = "", False

    def setText(self, text):
        self.text = text

    def setVisible(self, visible):
        self.visible = visible


def test_slicer_draft_brings_time_and_proposal_through_a_real_server(
    queue, http, client, seeded, monkeypatch
):
    setup, volumes = seeded
    project_id, first, other = setup["project_id"], volumes[0]["id"], volumes[1]["id"]
    dock, messages = queue.dock, queue.messages
    store = http.app.state.services.store
    recovering = drafts.owner(dock.submit_mask)["volume_drafts"]
    key = [0]
    monkeypatch.setattr(recovering, "modification_key", lambda node: key[0])
    masks = {}

    def request(path, body=None, raw=False, headers=None):
        if body is None:
            response = http.get(path)
        elif isinstance(body, bytes):
            response = http.post(path, content=body, headers=headers)
        else:
            response = http.post(path, json=body)
        if not response.is_success:
            raise failure(response.status_code, response.json()["detail"])
        return response.content if raw else response.json()

    def apply_mask(mask, edit=True):
        masks[dock.asset["id"]] = np.array(mask)

    vars(dock).update(
        request=request,
        project_id=project_id,
        project=client.get(f"/api/projects/{project_id}"),
        review_mode=False,
        segmentation=SimpleNamespace(GetScene=lambda: True),
        editor=SimpleNamespace(saveStateForUndo=lambda: None),
        executor=drafts.Inline(),
        draft_status=Shown(),
        restore_button=Shown(),
        replace_button=Shown(),
        current_mask=lambda: masks[dock.asset["id"]].copy(),
        apply_mask=apply_mask,
    )

    def session(identifier):
        """Slicer opens the sample: nothing is counted yet and no proposal is applied."""
        dock.asset = client.get(f"/api/assets/{identifier}")
        masks[identifier] = np.zeros(dock.asset["spatial_shape"], np.uint8)
        dock.proposal_id = None
        time = worked(dock, 0, 0)
        dock.recovery = recovering.VolumeDraft(dock, None)
        dock.recovery.tick()
        dock.recovery.tick()
        return time

    def autosave():
        key[0] += 1
        dock.recovery.tick()
        dock.recovery.due = 0.0
        dock.recovery.tick()
        dock.recovery.tick()
        assert dock.draft_status.text == "Your edits are saved"
        return client.get(f"/api/assets/{dock.asset['id']}/mask-draft?mode=annotation")["draft"]

    def answer(identifier):
        """A model segments the sample and the person applies its answer, as Update does."""
        job = client.post(f"/api/assets/{identifier}/annotate", {"model_id": setup["baseline_id"]})
        proposal = client.wait(job["id"])["proposal_id"]
        made = http.get(f"/api/proposals/{proposal}/mask.bin").content
        masks[identifier] = np.frombuffer(made, np.uint8).reshape(masks[identifier].shape).copy()
        dock.proposal_id = proposal
        return proposal

    def work(time, seconds, edits):
        dock.correction.input()
        time[0] += seconds
        for _ in range(edits):
            dock.correction.edit()

    # The person corrects a model's answer. Slicer saves the draft and is closed.
    time = session(first)
    proposal = answer(first)
    masks[first][:4] = 1
    work(time, 25, 6)
    held = autosave()
    assert (held["active_seconds"], held["edits"], held["proposal_id"]) == (25, 6, proposal)
    assert not held["prepared"]

    # Another session finds the draft. Restoring it brings the count and the proposal back.
    time = session(first)
    assert dock.restore_button.visible and dock.proposal_id is None
    dock.recovery.restore()
    assert masks[first][:4].min() == 1 and dock.proposal_id == proposal
    assert dock.correction.kept() == {"active_seconds": 25, "edits": 6}
    masks[first][4:8] = 2
    work(time, 20, 2)
    dock.save()
    assert dock.asset["revision"] == 1 and messages == []
    # The revision has the time of both sessions and is linked to the model.
    (record,) = store.list(Correction, project_id)
    assert (record.active_seconds, record.edits) == (45, 8)
    assert (record.proposal_id, record.model_id) == (proposal, setup["baseline_id"])
    assert record.changes
    # The draft went with the submission, and the next revision starts from nothing.
    assert client.get(f"/api/assets/{first}/mask-draft?mode=annotation")["draft"] is None
    assert dock.proposal_id is None and dock.correction.report() == NOTHING

    # The same on another sample, whose proposal is rejected while the draft waits.
    time = session(other)
    stale = answer(other)
    masks[other][:4] = 1
    work(time, 15, 3)
    assert autosave()["proposal_id"] == stale
    client.post(f"/api/proposals/{stale}/reject")
    time = session(other)
    dock.recovery.restore()
    assert dock.proposal_id == stale
    work(time, 5, 1)
    dock.save()
    # The mask is submitted all the same, with its time and as one no model made.
    assert dock.asset["revision"] == 1 and messages == []
    record = next(r for r in store.list(Correction, project_id) if r.asset_id == other)
    assert (record.active_seconds, record.edits) == (20, 4)
    assert (record.proposal_id, record.model_id, record.changes) == (None, None, {})
