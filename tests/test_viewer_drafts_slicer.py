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

"""Slicer draft recovery, driven without Slicer or a server."""

import ast
import inspect
import json
import re
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from monailabel.viewers.resources import correction_time, volume_drafts

BRIDGE = Path(volume_drafts.__file__).with_name("slicer_bridge.py")


class Inline:
    """Run the worker's requests at once so every tick is deterministic."""

    def submit(self, work):
        future = Future()
        try:
            future.set_result(work())
        except Exception as error:
            future.set_exception(error)
        return future


def failure(status, message):
    error = RuntimeError(message)
    error.status = status
    return error


@pytest.fixture(params=["inline", "worker"])
def viewer(monkeypatch, request):
    """A fake dock and a server that follows the draft slot rules.

    Every case runs with requests made at once and again on the dock's single worker thread.
    """
    executor = Inline() if request.param == "inline" else ThreadPoolExecutor(max_workers=1)
    s = SimpleNamespace(
        now=0.0,
        key=0,
        mask=np.zeros((2, 2, 2), np.uint8),
        status=[],
        requests=[],
        draft=None,
        revision=3,
        user="reader",
        error=None,
        visible={},
        content=None,
        lose=False,
        applied=[],
    )
    monkeypatch.setattr(volume_drafts, "modification_key", lambda node: s.key)
    monkeypatch.setattr(
        volume_drafts, "time", SimpleNamespace(monotonic=lambda: s.now, sleep=lambda wait: None)
    )

    def serve(path, body=None, headers=None, raw=False):
        s.requests.append((path, headers))
        if s.error:
            raise s.error
        if raw:
            return s.content if s.content is not None else np.ones(8, np.uint8).tobytes()
        if body is None:
            if path == "/api/assets/source":
                return {"id": "source", "revision": s.revision}
            return {"user_id": s.user, "draft": s.draft}
        if "discard-draft" in path:
            if not s.draft or f"/drafts/{s.draft['id']}/" not in path:
                raise failure(409, "This draft has changed or was discarded.")
            s.draft = None
            return {"discarded": True}
        base = int(re.search(r"base_revision=(\d+)", path).group(1))
        if headers["X-Draft-Owner"] != s.user:
            raise failure(409, "Account changed. Reopen the viewer before saving a draft.")
        if base != s.revision:
            raise failure(409, "A newer revision was submitted.")
        if (s.draft["id"] if s.draft else "new") != headers["X-Draft-Version"] or (
            s.draft and s.draft["base_revision"] != base
        ):
            raise failure(409, "A different draft was saved.")
        s.draft = {"id": f"v{len(s.requests)}", "base_revision": base}
        s.content = body
        if s.lose:
            # The server saved the draft, but its reply never arrives.
            s.lose = False
            raise OSError("timed out")
        return s.draft

    def run(work, done):
        done(work())

    def apply_mask(mask, edit=True):
        s.mask = np.array(mask)
        s.applied.append(edit)

    s.dock = SimpleNamespace(
        review_mode=False,
        asset={"id": "source", "revision": 3, "spatial_shape": [2, 2, 2]},
        segmentation=SimpleNamespace(GetScene=lambda: True),
        current_mask=lambda: s.mask.copy(),
        draft_status=SimpleNamespace(setText=s.status.append),
        restore_button=SimpleNamespace(setVisible=lambda v: s.visible.update(restore=v)),
        replace_button=SimpleNamespace(setVisible=lambda v: s.visible.update(replace=v)),
        editor=SimpleNamespace(saveStateForUndo=lambda: None),
        apply_mask=apply_mask,
        proposal_id=None,
        correction=correction_time.Clock(),
        request=serve,
        run=run,
        executor=executor,
    )
    s.saves = lambda: [headers["X-Draft-Version"] for _, headers in s.requests if headers]

    def start(draft=None):
        s.draft = draft
        s.recovery = volume_drafts.VolumeDraft(s.dock, None)
        s.ticks()
        return s.recovery

    def wait():
        # A tick of the idle Slicer timer finds the worker's request finished.
        if s.recovery.saving is not None:
            s.recovery.saving.exception(timeout=5)

    def ticks(seconds=0.0, count=4):
        s.now += seconds
        for _ in range(count):
            wait()
            s.recovery.tick()

    def edit(index=0):
        s.mask.flat[index] = 1
        s.key += 1
        s.ticks()
        s.ticks(1.5)

    s.start, s.ticks, s.edit, s.wait = start, ticks, edit, wait
    yield s
    if request.param == "worker":
        executor.shutdown()


@pytest.mark.parametrize("base_revision", [2, 3])
def test_unrestored_draft_pauses_saving_and_says_so_until_replaced(viewer, base_revision):
    recovery = viewer.start({"id": "earlier", "base_revision": base_revision})
    assert "New edits are not being saved" in viewer.status[-1]
    assert ("Restore it, or replace it" in viewer.status[-1]) == (base_revision == 3)
    assert viewer.visible == {"restore": base_revision == 3, "replace": True}
    viewer.edit()
    viewer.edit(1)
    assert viewer.saves() == [] and viewer.draft["id"] == "earlier"
    assert recovery.unsaved()
    assert "New edits are not being saved" in viewer.status[-1]
    assert not {"Your edits are saved", "Saving your edits…"} & set(viewer.status)

    recovery.replace()
    viewer.ticks()
    assert viewer.saves() == ["new"]
    assert viewer.requests[-2][0].endswith("/drafts/earlier/discard-draft?mode=annotation")
    assert viewer.status[-1] == "Your edits are saved"
    assert viewer.visible == {"restore": False, "replace": False}
    assert not recovery.unsaved()


def test_replace_does_nothing_without_an_earlier_draft(viewer):
    recovery = viewer.start()
    recovery.replace()
    viewer.ticks()
    assert len(viewer.requests) == 1


def test_failed_save_is_retried_with_backoff(viewer):
    recovery = viewer.start()
    viewer.error = OSError("timed out")
    viewer.edit()
    assert viewer.status[-1] == "Draft not synced. timed out Retrying…"
    assert recovery.unsaved()
    sent = len(viewer.requests)
    viewer.ticks(1.9)
    assert len(viewer.requests) == sent
    viewer.ticks(0.2)
    assert len(viewer.requests) == sent + 1
    viewer.ticks(3.9)
    assert len(viewer.requests) == sent + 1
    viewer.error = None
    viewer.ticks(0.2)
    assert viewer.status[-1] == "Your edits are saved"
    # Two refused attempts and the one that reached the server.
    assert viewer.saves() == ["new"] * 3 and viewer.draft["base_revision"] == 3
    assert not recovery.unsaved()


def test_slot_request_is_retried_and_earlier_edits_are_saved(viewer):
    viewer.error = OSError("refused")
    recovery = viewer.start()
    viewer.mask.flat[0] = 1
    viewer.key += 1
    assert viewer.status[-1] == "Draft not synced. refused Retrying…"
    assert len(viewer.requests) == 1
    viewer.error = None
    viewer.ticks(2.1)
    assert recovery.owner == "reader"
    viewer.ticks(1.5)
    assert viewer.status[-1] == "Your edits are saved"


def test_rejected_mask_is_not_resent_until_the_next_edit(viewer):
    viewer.start()
    viewer.error = failure(400, "Draft contains labels outside this project.")
    viewer.edit()
    assert viewer.status[-1] == "Draft not synced. Draft contains labels outside this project."
    sent = len(viewer.requests)
    viewer.ticks(60)
    assert len(viewer.requests) == sent
    viewer.error = None
    viewer.edit(1)
    assert viewer.status[-1] == "Your edits are saved"


def test_conflict_reads_the_slot_and_never_overwrites_another_viewer(viewer):
    recovery = viewer.start()
    viewer.edit()
    viewer.draft = {"id": "other-viewer", "base_revision": 3}
    viewer.edit(1)
    assert viewer.status[-1].startswith("Another viewer saved a different draft.")
    assert "New edits are not being saved" in viewer.status[-1]
    sent = viewer.saves()
    viewer.edit(2)
    viewer.ticks(60)
    assert viewer.saves() == sent and viewer.draft["id"] == "other-viewer"
    assert recovery.unsaved()

    recovery.replace()
    viewer.ticks()
    assert viewer.saves()[-1] == "new" and viewer.status[-1] == "Your edits are saved"


def test_draft_discarded_elsewhere_frees_the_slot(viewer):
    viewer.start()
    viewer.edit()
    viewer.draft = None
    viewer.edit(1)
    viewer.ticks()
    assert viewer.saves()[0] == "new" and viewer.saves()[-1] == "new"
    assert len(viewer.saves()) == 3
    assert viewer.status[-1] == "Your edits are saved"


def test_newer_revision_stops_saving_with_a_lasting_message(viewer):
    recovery = viewer.start()
    viewer.edit()
    viewer.revision = 4
    viewer.edit(1)
    assert viewer.status[-1].startswith("A newer revision was submitted.")
    sent = len(viewer.requests)
    viewer.edit(2)
    viewer.ticks(60)
    assert len(viewer.requests) == sent
    assert viewer.status[-1].startswith("A newer revision was submitted.")
    assert recovery.unsaved()


def test_account_change_keeps_retrying_without_touching_the_other_slot(viewer):
    viewer.start()
    viewer.edit()
    viewer.user = "another"
    viewer.edit(1)
    assert viewer.status[-1] == (
        "Draft not synced. Account changed. Reopen the viewer before saving a draft. Retrying…"
    )
    assert viewer.draft["id"] == "v2"


def test_failed_cleanup_after_submission_is_retried_and_not_reported_as_saved(viewer):
    recovery = viewer.start()
    viewer.edit()
    assert viewer.status[-1] == "Your edits are saved"
    # The submission succeeds, then the connection drops before the draft is removed.
    viewer.revision = 4
    viewer.error = OSError("reset")
    recovery.submitted(viewer.mask.tobytes())
    viewer.dock.asset["revision"] = 4
    recovery.show_status()
    assert viewer.status[-1] == ""
    assert not recovery.pending and not recovery.unsaved()
    viewer.error = None
    viewer.ticks(2.1)
    assert viewer.draft is None
    viewer.edit(1)
    assert viewer.saves()[-1] == "new" and viewer.status[-1] == "Your edits are saved"
    assert viewer.draft["base_revision"] == 4


def test_submission_is_not_mistaken_for_a_newer_revision(viewer):
    recovery = viewer.start()
    viewer.edit()
    # A save meets this viewer's own submission: the conflict is read while it lands.
    viewer.revision = 4
    viewer.mask.flat[1] = 1
    viewer.key += 1
    viewer.ticks(count=1)
    viewer.ticks(1.5, count=2)
    assert recovery.saving is not None
    viewer.wait()
    viewer.draft = None
    recovery.submitted(viewer.mask.tobytes())
    viewer.dock.asset["revision"] = 4
    viewer.ticks()
    assert not recovery.stale and not recovery.pending
    assert viewer.status[-1] == ""
    viewer.edit(2)
    assert viewer.status[-1] == "Your edits are saved"


def test_submission_keeps_an_unrestored_draft_and_stays_paused(viewer):
    recovery = viewer.start({"id": "earlier", "base_revision": 3})
    viewer.edit()
    viewer.revision = 4
    recovery.submitted(viewer.mask.tobytes())
    viewer.dock.asset["revision"] = 4
    recovery.show_status()
    assert viewer.draft["id"] == "earlier" and not recovery.unsaved()
    assert viewer.status[-1].startswith("An older draft is kept in My Work.")
    assert "New edits are not being saved" in viewer.status[-1]
    assert viewer.visible == {"restore": False, "replace": True}


def test_restoring_resumes_saving_over_the_restored_draft(viewer):
    recovery = viewer.start({"id": "earlier", "base_revision": 3})
    recovery.restore()
    assert viewer.mask.all() and not recovery.pending
    # The work of an earlier session is put back. It is not an edit made now.
    assert viewer.applied == [False]
    viewer.key += 1
    viewer.mask.flat[0] = 2
    viewer.ticks()
    viewer.ticks(1.5)
    assert viewer.saves() == ["earlier"] and viewer.status[-1] == "Your edits are saved"


def test_a_save_whose_reply_was_lost_is_recognised_as_this_viewers_own_draft(viewer):
    recovery = viewer.start()
    viewer.lose = True
    viewer.edit()
    assert viewer.status[-1] == "Draft not synced. timed out Retrying…"
    committed = viewer.draft["id"]
    # The retry names the version from before the lost reply, so the server refuses it.
    viewer.ticks(2.1)
    viewer.ticks()
    assert not recovery.pending and not recovery.foreign
    assert viewer.saves() == ["new", "new", committed]
    assert viewer.status[-1] == "Your edits are saved"
    assert not any("Another viewer" in text for text in viewer.status)
    assert viewer.visible == {"restore": False, "replace": False}
    viewer.edit(1)
    assert viewer.status[-1] == "Your edits are saved" and not recovery.unsaved()
    assert viewer.content == viewer.mask.tobytes()


def test_a_cleared_mask_whose_reply_was_lost_is_recognised_too(viewer):
    viewer.mask.flat[0] = 1
    viewer.start()
    viewer.recovery.baseline = volume_drafts.fingerprint(viewer.mask)
    viewer.lose = True
    viewer.mask.flat[0] = 0
    viewer.key += 1
    viewer.ticks()
    viewer.ticks(1.5)
    viewer.ticks(2.1)
    viewer.ticks()
    assert not viewer.recovery.pending and viewer.status[-1] == "Your edits are saved"


def test_a_draft_with_other_content_after_a_lost_reply_is_never_adopted(viewer):
    recovery = viewer.start()
    viewer.lose = True
    viewer.edit()
    # Another viewer of the same account then saved a different mask.
    viewer.draft = {"id": "other-viewer", "base_revision": 3}
    viewer.content = np.full(8, 2, np.uint8).tobytes()
    viewer.ticks(2.1)
    viewer.ticks()
    assert recovery.pending and recovery.foreign
    assert viewer.status[-1].startswith("Another viewer saved a different draft.")
    sent = viewer.saves()
    viewer.edit(1)
    viewer.ticks(60)
    assert viewer.saves() == sent and viewer.draft["id"] == "other-viewer"
    assert viewer.content == np.full(8, 2, np.uint8).tobytes()


def test_retries_continue_after_a_very_long_outage(viewer):
    recovery = viewer.start()
    viewer.error = OSError("refused")
    recovery.failures = 5000
    viewer.edit()
    assert viewer.status[-1] == "Draft not synced. refused Retrying…"
    assert recovery.due == viewer.now + 30
    sent = len(viewer.requests)
    viewer.ticks(29.9)
    assert len(viewer.requests) == sent
    viewer.ticks(0.2)
    assert len(viewer.requests) == sent + 1
    # A viewer that never read its slot spaces that request out the same way.
    viewer.recovery = late = volume_drafts.VolumeDraft(viewer.dock, None)
    late.failures = 5000
    viewer.ticks()
    assert late.reconnect == viewer.now + 30
    sent = len(viewer.requests)
    viewer.ticks(29.9)
    assert len(viewer.requests) == sent
    viewer.error = None
    viewer.ticks(0.2)
    assert late.owner == "reader"


def test_a_submission_queued_behind_a_replace_leaves_no_phantom_draft(viewer):
    recovery = viewer.start({"id": "earlier", "base_revision": 3})
    viewer.mask.flat[0] = 1
    viewer.key += 1
    recovery.replace()
    viewer.ticks(count=1)
    # The dock's worker runs the submission right after the Replace, before the next tick.
    viewer.revision = 4
    submit = viewer.dock.executor.submit(lambda: recovery.submitted(viewer.mask.tobytes()))
    submit.result(timeout=5)
    viewer.dock.asset["revision"] = 4
    assert viewer.draft is None and recovery.pending
    viewer.ticks()
    assert not recovery.pending and not recovery.foreign
    assert viewer.status[-1] == "" and viewer.visible == {"restore": False, "replace": False}
    viewer.edit(1)
    assert viewer.saves() == ["new"] and viewer.status[-1] == "Your edits are saved"
    assert viewer.draft["base_revision"] == 4


def test_a_failed_replace_keeps_the_earlier_draft_and_does_not_claim_to_retry(viewer):
    recovery = viewer.start({"id": "earlier", "base_revision": 3})
    viewer.edit()
    viewer.error = OSError("reset")
    recovery.replace()
    viewer.ticks()
    assert viewer.status[-1] == (
        "Could not replace the earlier draft. reset New edits are still not being saved. Try again."
    )
    assert recovery.pending and viewer.visible["replace"]
    sent = len(viewer.requests)
    viewer.ticks(120)
    assert len(viewer.requests) == sent and viewer.draft["id"] == "earlier"
    assert not any(text.endswith("Retrying…") for text in viewer.status)

    # An earlier draft that changed meanwhile is read again and still never deleted unasked.
    viewer.error = None
    viewer.draft = {"id": "newer", "base_revision": 3}
    recovery.replace()
    viewer.ticks()
    assert recovery.pending and recovery.draft["id"] == "newer" and viewer.draft["id"] == "newer"
    assert "New edits are not being saved" in viewer.status[-1]

    recovery.replace()
    viewer.ticks()
    viewer.ticks()
    assert viewer.status[-1] == "Your edits are saved" and viewer.saves() == ["new"]


class FirstRelease:
    """The state the first release of the helper kept. It has none of this release's methods."""

    def __init__(self, viewer, **state):
        self.dock, self.mode, self.base = viewer.dock, "annotation", "/api/assets/source"
        self.slot = self.base + "/mask-draft?mode=annotation"
        self.baseline, self.owner, self.draft, self.pending = None, "reader", None, False
        self.modified, self.due, self.connected, self.saving = viewer.key, None, True, None
        vars(self).update(state)


def test_an_updated_bridge_continues_the_open_samples_helper(viewer):
    recovery = viewer.start()
    viewer.edit()
    version = viewer.draft["id"]
    # After an in-place update the helper is an object of the class the module defined before.
    recovery.__class__ = type("VolumeDraft", (), {})
    recovery.finish = print
    volume_drafts.adopt(recovery)
    assert type(recovery) is volume_drafts.VolumeDraft and recovery.finish == recovery.saved
    assert recovery.owner == "reader" and not recovery.pending and not recovery.unsaved()
    # It saves over its own draft. It does not find it as an earlier draft to restore.
    viewer.edit(1)
    assert viewer.saves() == ["new", version] and viewer.status[-1] == "Your edits are saved"
    assert viewer.content == viewer.mask.tobytes()


def test_a_helper_of_the_first_release_is_continued_without_trusting_its_last_save(viewer):
    viewer.mask.flat[0] = 1
    viewer.draft = {"id": "saved", "base_revision": 3}
    # Its last save may have failed without a trace, so the mask is sent again.
    viewer.recovery = recovery = FirstRelease(viewer, draft=dict(viewer.draft))
    volume_drafts.adopt(recovery)
    assert recovery.unsaved()
    viewer.ticks()
    assert viewer.saves() == ["saved"] and viewer.content == viewer.mask.tobytes()
    assert viewer.status[-1] == "Your edits are saved" and not recovery.unsaved()

    # It marked the slot as read before the reply came. An unanswered read is repeated.
    viewer.recovery = recovery = FirstRelease(viewer, owner=None)
    volume_drafts.adopt(recovery)
    assert not recovery.connected and not recovery.unsaved()
    viewer.ticks()
    assert recovery.owner == "reader" and recovery.pending

    # A draft it had not restored is still never saved over unasked.
    waiting = dict(viewer.draft)
    viewer.recovery = recovery = FirstRelease(viewer, draft=waiting, pending=True)
    volume_drafts.adopt(recovery)
    recovery.show_status()
    assert viewer.visible == {"restore": True, "replace": True}
    assert "New edits are not being saved" in viewer.status[-1]
    sent = viewer.saves()
    viewer.edit(2)
    assert viewer.saves() == sent and viewer.draft == waiting and recovery.unsaved()
    recovery.replace()
    viewer.ticks()
    assert viewer.saves() == [*sent, "new"] and viewer.status[-1] == "Your edits are saved"


def load_bridge():
    """Execute the Slicer adapter without its launch call and return its namespace."""
    module = ast.parse(BRIDGE.read_text(), filename=str(BRIDGE))
    assert module.body[-1].value.func.id == "start"
    module.body.pop()
    namespace = {"__file__": str(BRIDGE)}
    exec(compile(module, str(BRIDGE), "exec"), namespace)
    # A dock that a test builds without its panel has no clock of its own, and the node
    # doubles have no voxels to tell an edit by. Tests of the clock bring their own.
    timing = namespace["correction_time"]
    timing.voxels = lambda node: None
    namespace["AnnotationDock"].correction = timing.Clock()
    namespace["AnnotationDock"].correction_voxels = None
    return namespace


@pytest.fixture
def bridge(monkeypatch):
    """Load the Slicer adapter with stand-in Slicer modules and no launch."""
    exported = {}
    slicer = ModuleType("slicer")
    slicer.util = SimpleNamespace(
        arrayFromSegmentBinaryLabelmap=lambda node, identifier, volume: exported[identifier],
        arrayFromVolume=lambda volume: np.zeros((2, 2, 2)),
        arrayFromVTKMatrix=lambda matrix: np.eye(4),
    )
    vtk = ModuleType("vtk")
    vtk.vtkMatrix4x4 = lambda: None
    for name, module in (("slicer", slicer), ("qt", ModuleType("qt")), ("vtk", vtk)):
        monkeypatch.setitem(sys.modules, name, module)
    helpers = (
        "correction_time",
        "geometry",
        "next_sample",
        "panel_shortcuts",
        "review_aids",
        "review_answers",
        "spatial_hints",
        "stroke_hints",
        "volume_drafts",
        "volume_files",
    )
    for name in helpers:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace = load_bridge()
    yield namespace["AnnotationDock"], exported
    for name in helpers:
        sys.modules.pop(name, None)


def test_slicer_refuses_to_drop_voxels_in_segments_outside_the_project(bridge):
    dock_type, exported = bridge
    names = {"1": "Spleen", "Segment_1": "Segment_1", "Segment_2": "Empty"}
    segments = SimpleNamespace(
        GetNumberOfSegments=lambda: len(names),
        GetNthSegmentID=lambda index: list(names)[index],
        GetSegment=lambda identifier: SimpleNamespace(GetName=lambda: names[identifier]),
    )
    node = SimpleNamespace(
        GetScene=lambda: True,
        GetParentTransformNode=lambda: None,
        GetIJKToRASMatrix=lambda matrix: None,
        GetSegmentation=lambda: segments,
    )
    dock = dock_type.__new__(dock_type)
    dock.asset = {"spatial_shape": [2, 2, 2], "affine": np.eye(4).tolist()}
    dock.project = {"labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Spleen"}]}
    dock.volume = dock.segmentation = node
    spleen = np.zeros((2, 2, 2), np.uint8)
    spleen[0, 1, 1] = 1
    exported.update({"1": spleen, "Segment_1": np.zeros((2, 2, 2), np.uint8)})
    exported["Segment_2"] = np.zeros((2, 2, 2), np.uint8)
    mask = dock.current_mask()
    assert mask[1, 1, 0] == 1 and mask.sum() == 1

    exported["Segment_1"][1, 0, 0] = 1
    with pytest.raises(RuntimeError, match='Segment "Segment_1" is not a project label'):
        dock.current_mask()


@pytest.fixture
def reviewer(bridge):
    """A review dock whose server follows the decision compare-and-swap."""
    dock = bridge[0].__new__(bridge[0])
    s = SimpleNamespace(dock=dock, sent=[], messages=[], completed=[], refuse=None, offline=False)
    s.decisions = [
        {"id": "d1", "annotation_id": "a1", "verdict": "accepted", "comment": ""},
        {"id": "d2", "annotation_id": "a2", "verdict": "accepted", "comment": "Fine"},
    ]

    def decide(annotation_id, verdict, seen, comment):
        if s.refuse:
            raise failure(409, s.refuse)
        latest = dock.latest_decision({"project_id": "project", "annotation_id": "a2"})
        if (latest or {}).get("id") != seen:
            raise failure(409, "A review decision changed. Refresh reviews and try again.")
        s.decisions.append(
            {
                "id": f"d{len(s.decisions) + 1}",
                "annotation_id": annotation_id,
                "verdict": verdict,
                "comment": comment,
                "revision": 3,
            }
        )
        return s.decisions[-1]

    def request(path, body=None, raw=False, headers=None):
        if path == "/api/projects/project/decisions":
            if s.offline:
                raise OSError("offline")
            return list(s.decisions)
        if path == "/api/annotations/a2/decision":
            s.sent.append(body)
            return decide("a2", body["verdict"], body["decision_id"], body["comment"])
        assert path == "/api/assets/source/review-complete"
        metadata = json.loads(headers["X-MONAILABEL-REVIEW"])
        s.sent.append(metadata)
        decide("a3", "accepted", metadata["decision_id"], metadata["comment"])
        return {"id": "a3", "revision": 4}

    def run(work, callback):
        try:
            callback(work())
        except Exception as error:
            dock.report_error(error)

    dock.review_mode = dock.can_review = True
    dock.asset = {"id": "source", "project_id": "project", "revision": 3, "annotation_id": "a2"}
    dock.project = {"labels": [{"id": 1, "name": "Spleen"}]}
    dock.recovery = None
    dock.request, dock.run = request, run
    dock.current_mask = lambda: np.zeros((2, 2, 2), np.uint8)
    dock.review_comment = SimpleNamespace(text="Checked", clear=lambda: None)
    dock.append_message = lambda role, text: s.messages.append(text)
    dock.submission_complete = lambda title, text: s.completed.append(text)
    dock.decision = dock.latest_decision(dock.asset)
    return s


def test_slicer_reviews_name_the_decision_the_reviewer_loaded(reviewer):
    dock = reviewer.dock
    assert dock.decision["id"] == "d2"
    assert dock.latest_decision({"project_id": "project", "annotation_id": None}) is None
    assert dock.describe_decision(dock.decision) == "Good · Fine"
    assert dock.describe_decision(None) == "Pending review"

    dock.review_decision("changes_requested")
    assert reviewer.sent == [
        {"verdict": "changes_requested", "comment": "Checked", "decision_id": "d2"}
    ]
    assert dock.decision["id"] == "d3" and len(reviewer.completed) == 1

    dock.review_decision("accepted")
    assert reviewer.sent[-1] == {
        "base_revision": 3,
        "covered_labels": [1],
        "comment": "Checked",
        "decision_id": "d3",
        "active_seconds": 0,
        "edits": 0,
    }
    # The accepted revision is a new annotation. Its decision is read for the next review.
    assert dock.asset["annotation_id"] == "a3" and dock.decision["id"] == "d4"
    assert reviewer.messages == []

    reviewer.decisions.clear()
    dock.asset["annotation_id"], dock.decision = "a2", None
    dock.review_decision("changes_requested")
    assert reviewer.sent[-1]["decision_id"] is None


@pytest.mark.parametrize("verdict", ["accepted", "changes_requested"])
def test_slicer_records_no_review_decision_in_an_annotation_session(reviewer, verdict):
    dock = reviewer.dock
    # A manager annotates: the account may review, and this session is not for it.
    dock.review_mode, dock.can_annotate = False, True
    dock.review_decision(verdict)
    dock.review_decision(verdict, "From the chat")
    assert reviewer.sent == [] and reviewer.completed == [] and reviewer.messages == []
    assert dock.decision["id"] == "d2" and len(reviewer.decisions) == 2
    # The same click in a review session of the same account is recorded.
    dock.review_mode = True
    dock.review_decision(verdict)
    assert len(reviewer.sent) == 1 and len(reviewer.completed) == 1


@pytest.mark.parametrize("verdict", ["accepted", "changes_requested"])
def test_slicer_shows_a_colleagues_decision_instead_of_overwriting_it(reviewer, verdict):
    dock = reviewer.dock
    arrived = {
        "id": "d3",
        "annotation_id": "a2",
        "verdict": "changes_requested",
        "comment": "Missed lesion",
    }
    reviewer.decisions.append(arrived)
    dock.review_decision(verdict)
    assert reviewer.messages == [
        "Another reviewer's decision arrived: Needs changes · Missed lesion. "
        "Your review was not saved. Check it, then decide again."
    ]
    # One refused request. The new id is sent only when the reviewer decides again.
    assert [item["decision_id"] for item in reviewer.sent] == ["d2"]
    assert dock.decision == arrived and reviewer.completed == []
    assert len(reviewer.decisions) == 3 and dock.asset["annotation_id"] == "a2"

    dock.review_decision(verdict)
    assert [item["decision_id"] for item in reviewer.sent] == ["d2", "d3"]
    assert len(reviewer.completed) == 1 and len(reviewer.decisions) == 4


def test_slicer_keeps_the_message_of_other_review_conflicts(reviewer):
    dock = reviewer.dock
    reviewer.refuse = "This annotation was superseded. Review the current revision."
    dock.review_decision("changes_requested")
    assert reviewer.messages == [reviewer.refuse]
    assert dock.decision["id"] == "d2" and reviewer.completed == []


def test_slicer_reads_an_unknown_decision_before_any_review_is_sent(reviewer):
    dock = reviewer.dock
    # The accepted revision was saved, but its decision could not be read.
    reviewer.offline = True
    result, decision = dock.send_decision(
        lambda: {"id": "a2", "revision": 3}, dock.asset, "d2", True
    )
    assert result["id"] == "a2" and decision is False
    dock.decision = decision
    dock.review_decision("accepted")
    assert reviewer.sent == [] and reviewer.messages == ["offline"]

    reviewer.offline = False
    dock.review_decision("accepted")
    assert reviewer.sent == [] and dock.decision["id"] == "d2"
    assert reviewer.messages[-1] == (
        "The latest review decision was read again: Good · Fine. Check it, then decide again."
    )
    dock.review_decision("accepted")
    assert [item["decision_id"] for item in reviewer.sent] == ["d2"]
    # A dock updated in place has not read the decision of its open sample either.
    assert type(dock).decision is False


def test_slicer_asks_before_an_action_that_gives_up_work(bridge):
    dock = bridge[0].__new__(bridge[0])
    asked, answers, started, replaced = [], [], [], []
    ticking = [True]
    dock.timer = SimpleNamespace(
        stop=lambda: ticking.__setitem__(0, False), start=lambda: ticking.__setitem__(0, True)
    )

    def confirm(text, windowTitle):
        # A tick behind the dialog could start other work on the dock.
        assert not ticking[0]
        asked.append(windowTitle)
        return answers.pop(0)

    sys.modules["slicer"].util.confirmOkCancelDisplay = confirm
    unsaved = [True]
    dock.future = dock.job_id = None
    dock.assets = SimpleNamespace(currentData="next")
    dock.recovery = SimpleNamespace(unsaved=lambda: unsaved[0], replace=lambda: replaced.append(1))
    dock.run = lambda work, callback: started.append(work)

    # Opening another sample would discard edits that are not in the saved draft.
    answers.append(False)
    dock.open_selected()
    assert asked == ["Unsaved edits"] and started == [] and not dock.loading
    answers.append(True)
    dock.open_selected()
    assert len(started) == 1 and dock.loading
    dock.loading = False
    unsaved[0] = False
    dock.open_selected()
    assert len(asked) == 2 and len(started) == 2

    # Deleting an earlier draft is the user's own decision.
    answers.extend([False, True])
    dock.replace_draft()
    assert replaced == []
    dock.replace_draft()
    assert replaced == [1] and asked[-1] == "Replace draft"
    assert ticking[0]


def test_slicer_reviews_follow_the_server_decision_contract(bridge, http, client, seeded):
    from test_viewer_review import submitted

    setup, source, mask, annotation = submitted(client, seeded)
    dock = bridge[0].__new__(bridge[0])
    messages, completed = [], []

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

    def run(work, callback):
        try:
            callback(work())
        except Exception as error:
            dock.report_error(error)

    dock.review_mode = dock.can_review = True
    dock.asset = client.get(f"/api/assets/{source['id']}")
    dock.project = client.get(f"/api/projects/{setup['project_id']}")
    dock.recovery = None
    dock.request, dock.run = request, run
    dock.current_mask = lambda: mask
    dock.review_comment = SimpleNamespace(text="Checked in Slicer", clear=lambda: None)
    dock.append_message = lambda role, text: messages.append(text)
    dock.submission_complete = lambda title, text: completed.append(text)
    dock.decision = dock.latest_decision(dock.asset)
    assert dock.decision is None

    def decisions():
        return client.get(f"/api/projects/{setup['project_id']}/decisions")

    # A colleague decides after this reviewer opened the sample.
    arrived = client.post(
        f"/api/annotations/{annotation['id']}/decision",
        {"verdict": "changes_requested", "comment": "Boundary is wrong", "decision_id": None},
    )
    for verdict in ("accepted", "changes_requested"):
        dock.decision = None
        dock.review_decision(verdict)
        assert messages[-1] == (
            "Another reviewer's decision arrived: Needs changes · Boundary is wrong. "
            "Your review was not saved. Check it, then decide again."
        )
        assert dock.decision == arrived and decisions() == [arrived] and completed == []
    assert client.get(f"/api/assets/{source['id']}")["revision"] == 1

    # Having read it, the reviewer accepts. The next review names that acceptance.
    dock.review_decision("accepted")
    assert len(completed) == 1 and dock.decision == decisions()[-1]
    assert (
        dock.decision["verdict"] == "accepted" and dock.decision["comment"] == "Checked in Slicer"
    )
    dock.review_decision("changes_requested")
    assert len(completed) == 2 and dock.decision == decisions()[-1]
    assert [d["verdict"] for d in decisions()] == [
        "changes_requested",
        "accepted",
        "changes_requested",
    ]
    assert len(messages) == 2


class Stub:
    """Stands in for any Slicer or Qt object."""

    def __getattr__(self, name):
        return Stub()

    def __call__(self, *args, **kwargs):
        return Stub()


def opening(bridge, monkeypatch):
    """A dock with stand-ins for all that opening a sample touches, and what it says."""
    dock = bridge[0].__new__(bridge[0])
    slicer = sys.modules["slicer"]
    slicer.mrmlScene = Stub()
    for name in ("loadVolume", "setSliceViewerLayers", "resetSliceViews"):
        setattr(slicer.util, name, Stub())
    monkeypatch.setattr(
        bridge[0].opened.__globals__["spatial_hints"], "cancel_placement", lambda dock: None
    )
    messages = []
    for name in ("hint_target", "editor", "restore_button", "replace_button", "draft_status"):
        setattr(dock, name, Stub())
    dock.sample_name = Stub()
    dock.region_nodes, dock.segmentation, dock.volume, dock.context = [], None, None, {}
    dock.can_annotate = dock.can_review = False
    dock.reverses_slices = lambda volume, asset: False
    dock.sync_labels = lambda node: None
    dock.configure_interaction = lambda: None
    dock.append_message = lambda role, text: messages.append(text)
    return dock, messages


def test_slicer_shows_the_latest_decision_when_a_sample_opens(bridge, monkeypatch):
    dock, messages = opening(bridge, monkeypatch)
    asset = {"id": "source", "name": "ct.nii.gz", "revision": 2, "annotation_id": "a2"}

    decision = {"id": "d1", "verdict": "changes_requested", "comment": "Trim the pole"}
    dock.opened((asset, "/tmp/ct.nii", None, decision))
    assert dock.asset is asset and dock.decision == decision
    assert messages == ["Latest review decision: Needs changes · Trim the pole"]
    dock.opened((asset, "/tmp/ct.nii", None, None))
    assert dock.decision is None and len(messages) == 1


@pytest.mark.parametrize(
    ("review_mode", "can_review", "told"),
    [(True, True, True), (False, True, False), (True, False, False), (False, False, False)],
)
def test_slicer_reads_the_latest_decision_in_a_review_session_only(
    bridge, tmp_path, review_mode, can_review, told
):
    """A sample opened to annotate shows nothing of review, whatever the account's roles."""
    dock = bridge[0].__new__(bridge[0])
    asset = {
        "id": "source",
        "project_id": "project",
        "name": "ct.nii.gz",
        "revision": 2,
        "annotation_id": "a2",
        "spatial_shape": [2, 2, 2],
    }
    decision = {"id": "d1", "annotation_id": "a2", "verdict": "accepted", "comment": ""}
    asked, results = [], []

    def request(path, body=None, raw=False, headers=None):
        asked.append(path)
        if path == "/api/projects/project/decisions":
            return [decision]
        return b"image" if raw else asset

    vars(dock).update(
        future=None,
        job_id=None,
        loading=False,
        asset=asset,
        session_asset="source",
        review_mode=review_mode,
        can_review=can_review,
        shared_filesystem=False,
        temporary=SimpleNamespace(name=str(tmp_path)),
        request=request,
        request_mask=lambda path, shape: np.zeros(shape, np.uint8),
        confirm=lambda *args: True,
        recovery=None,
        opened=results.append,
        run=lambda work, callback: callback(work()),
    )
    dock.open_asset("source", confirmed=True)
    ((_, _, _, read),) = results
    assert read == (decision if told else None)
    assert ("/api/projects/project/decisions" in asked) is told


def test_slicer_draft_status_never_renders_markup(bridge):
    qt = sys.modules["qt"]
    formats = []

    class Label(Stub):
        def __init__(self, text=""):
            pass

        def setTextFormat(self, value):
            formats.append(value)

    qt.QLabel, qt.QPushButton, qt.Qt = Label, Stub(), SimpleNamespace(PlainText="plain")
    dock = bridge[0].__new__(bridge[0])
    dock.layout = Stub()
    dock.add_draft_controls()
    assert formats == ["plain"] and isinstance(dock.draft_status, Label)
    # A dock from before this release keeps its label, which is switched to plain text too.
    del dock.replace_button
    dock.add_draft_controls()
    assert formats == ["plain", "plain"] and "replace_button" in vars(dock)


class Signal:
    """A PythonQt signal. As in Slicer, disconnect() without a handler removes them all."""

    every: list["Signal"] = []

    def __init__(self):
        self.handlers = []
        self.every.append(self)

    def connect(self, handler):
        self.handlers.append(handler)

    def disconnect(self, handler=None):
        kept = [] if handler is None else [h for h in self.handlers if h != handler]
        removed, self.handlers = len(kept) != len(self.handlers), kept
        return removed

    def emit(self, *args):
        for handler in list(self.handlers):
            # PythonQt passes a handler as many of the signal's arguments as it takes.
            parameters = list(inspect.signature(handler).parameters.values())
            everything = any(p.kind is p.VAR_POSITIONAL for p in parameters)
            handler(*(args if everything else args[: len(parameters)]))


class Control:
    """A Qt or Slicer object that keeps its signals, its menu actions and its timer."""

    SIGNALS = frozenset(
        {
            "clicked",
            "toggled",
            "triggered",
            "timeout",
            "activated",
            "editTextChanged",
            "currentIndexChanged",
            "currentRowChanged",
            "topLevelChanged",
            "visibilityChanged",
        }
    )

    def __init__(self):
        self.items, self.value, self.calls = [], None, []

    def __getattr__(self, name):
        if name in self.SIGNALS:
            return vars(self).setdefault(name, Signal())
        return Control()

    def __call__(self, *args, **kwargs):
        return Control()

    def addAction(self, *args):
        self.items.append(Control())
        return self.items[-1]

    def actions(self):
        return list(self.items)

    def clear(self):
        self.items = []

    def setData(self, value):
        self.value = value

    def data(self):
        return self.value

    def count(self):
        return 0

    def indexOf(self, item):
        return -1

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")


def input_events(qt):
    """Give a Qt double the event types and the base class that the input listener needs."""
    names = ("None", "Timer", *correction_time.INPUT, "MouseMove", "Paint")
    qt.QEvent = SimpleNamespace(**{name: number for number, name in enumerate(names)})
    qt.QObject = type(
        "QObject",
        (),
        {
            "__init__": lambda self, parent=None: vars(self).update(parent=parent, deleted=False),
            "deleteLater": lambda self: vars(self).update(deleted=True),
        },
    )


def worked(dock, seconds, edits):
    """Give a panel a clock on which the person worked this long and made these edits.

    Returns the time the clock reads, for the test to move.
    """
    time = [0.0]
    dock.correction = clock = correction_time.Clock(lambda: time[0])
    while time[0] < seconds:
        clock.input()
        time[0] = min(time[0] + 20, seconds)
    for _ in range(edits):
        clock.edit()
    return time


def owner(handler):
    """The globals of the loaded bridge that a connected handler belongs to."""
    return getattr(handler, "__func__", handler).__globals__


@pytest.fixture
def desk(bridge, monkeypatch, tmp_path):
    """Slicer and Qt doubles on which the whole panel is built, and a loader of the bridge.

    Each load executes the bridge again in the same Slicer session, as an in-place update does.
    """
    slicer, qt = sys.modules["slicer"], sys.modules["qt"]

    def missing(name):
        if name == "monailabelAssistant":
            raise AttributeError(name)
        return Control()

    slicer.__getattr__, qt.__getattr__ = missing, lambda name: Control()
    slicer.util = Control()
    input_events(qt)
    session = tmp_path / "session.json"
    monkeypatch.setenv("MONAILABEL_VIEWER_SESSION", str(session))
    monkeypatch.setattr(Signal, "every", [])
    docks = []

    def refuse(self, path, body=None, raw=False, headers=None):
        raise RuntimeError("offline")

    def load(patch=None, mode="annotation"):
        settings = {"url": "http://127.0.0.1:9", "project_id": "project", "mode": mode}
        session.write_text(json.dumps(settings))
        namespace = load_bridge()
        dock_type = namespace["AnnotationDock"]
        dock_type.request = refuse
        # Icons are drawn from the palette, which these doubles do not have.
        dock_type.hint_icon = lambda self, name, accent=False: Control()
        # Nor do they have sizes, which decide whether Update fits beside the prompt tools.
        dock_type.place_update = lambda self: None
        # Nor a list of labels to find the named one in, for the color beside the field.
        dock_type.show_target_color = lambda self, target: None
        if patch:
            patch(dock_type)
        namespace["start"]()
        dock = slicer.monailabelAssistant
        if dock not in docks:
            docks.append(dock)
        # The first refresh of a new panel fails here. A tick reports it.
        while dock.future:
            dock.future.exception(timeout=5)
            type(dock).tick(dock)
        return namespace, dock

    yield load
    for dock in docks:
        dock.executor.shutdown()
        dock.temporary.cleanup()


def scopes(dock):
    """Give the panel a model with two scopes, which adds the actions of the Update menu."""
    dock.available_models = [
        {"id": "model", "name": "Model", "annotation_scopes": ["current_slice", "full"]}
    ]
    dock.models.currentData = "model"
    dock.configure_interaction()
    assert [action.data() for action in dock.hint_scope_menu.actions()] == ["current_slice", "full"]


HANDLERS = [
    "tick",
    "toggle_floating",
    "open_selected",
    "refresh",
    "set_interaction_target",
    "update_interaction",
    "select_interaction_model",
    "select_version",
    "send",
    "cancel",
    "replace_draft",
    "save",
    "review_decision",
    "select_slice_view",
    "place_hint",
    "set_hint_scope",
]


def test_slicer_update_in_place_gives_every_control_the_new_handler_once(desk):
    log, aids = [], None

    def recorders(generation):
        def patch(dock_type):
            for name in HANDLERS:

                def record(self, *args, name=name, **options):
                    log.append((generation, name, *args, *sorted(options.items())))

                setattr(dock_type, name, record)

        return patch

    def controls(dock, generation):
        """Every signal of the panel, the arguments Qt sends and the call that must follow."""
        click = (False,)
        yield dock.timer.timeout, (), (generation, "tick")
        yield dock.guide_button.toggled, (True,), ("panel", "guide", True)
        yield dock.pop_button.clicked, click, (generation, "toggle_floating", False)
        yield dock.load_button.clicked, click, (generation, "open_selected", False)
        yield dock.refresh_button.clicked, click, (generation, "refresh", False)
        yield dock.reload_button.clicked, click, (generation, "open_selected", False)
        yield dock.sample_options.toggled, (True,), ("panel", "sample_panel", True)
        yield (
            dock.hint_target.editTextChanged,
            ("spleen",),
            (generation, "set_interaction_target", "spleen"),
        )
        yield dock.update_hints.clicked, click, (generation, "update_interaction", False)
        yield (
            dock.models.currentIndexChanged,
            (1,),
            (generation, "select_interaction_model", 1),
        )
        yield dock.model_versions.currentIndexChanged, (0,), (generation, "select_version", 0)
        yield dock.hint_escape.activated, (), ("panel", "cancel_placement")
        yield dock.shortcut.activated, (), (generation, "send")
        yield dock.send_button.clicked, click, (generation, "send", False)
        yield dock.cancel_button.clicked, click, (generation, "cancel", False)
        yield dock.edit_button.toggled, (True,), ("panel", "editor_dock", True)
        yield dock.editor_dock.visibilityChanged, (True,), ("panel", "edit_button", True)
        yield dock.restore_button.clicked, click, ("panel", "restore")
        yield dock.replace_button.clicked, click, (generation, "replace_draft", False)
        yield dock.save_button.clicked, click, (generation, "save")
        yield dock.good_button.clicked, click, (generation, "review_decision", "accepted")
        yield (
            dock.bad_button.clicked,
            click,
            (generation, "review_decision", "changes_requested"),
        )
        and_next = ("and_next", True)
        yield dock.save_next_button.clicked, click, (generation, "save", and_next)
        yield (
            dock.good_next_button.clicked,
            click,
            (generation, "review_decision", "accepted", and_next),
        )
        yield (
            dock.bad_next_button.clicked,
            click,
            (generation, "review_decision", "changes_requested", and_next),
        )
        yield dock.next_button.clicked, click, ("panel", "next")
        yield dock.dock.topLevelChanged, (True,), ("panel", "pop_button", "Dock panel")
        for action, view in zip(dock.view_menu.actions(), ("Red", "Yellow", "Green"), strict=True):
            yield action.triggered, click, (generation, "select_slice_view", view)
        for key, kind, positive in (
            ("positive_point", "point", True),
            ("negative_point", "point", False),
            ("box", "box", True),
            ("positive_scribble", "scribble", True),
            ("negative_scribble", "scribble", False),
            ("lasso", "lasso", True),
        ):
            yield (
                dock.hint_buttons[key].clicked,
                click,
                (generation, "place_hint", kind, positive),
            )
        for action, scope in zip(
            dock.hint_scope_menu.actions(), ("current_slice", "full"), strict=True
        ):
            yield action.triggered, click, (generation, "set_hint_scope", scope, ("run", True))
        yield dock.mask_button.clicked, click, ("panel", "mask")
        for name, shortcut in dock.key_shortcuts.items():
            yield shortcut.activated, (), ("panel", "shortcut", name)
        sent = {
            "clicked": click,
            "visibilityChanged": (True,),
            "currentRowChanged": (2,),
            "currentIndexChanged": (1,),
            "activated": (),
        }
        for name, signal, action in aids.SIGNALS:
            arguments = sent[signal]
            yield (
                getattr(getattr(dock, name), signal),
                arguments,
                ("aids", action, *(arguments or (None,))),
            )

    def check(namespace, dock, generation):
        nonlocal aids
        aids = namespace["review_aids"]
        # What the panel's own parts do is recorded on the parts.
        for name, method in (
            ("guide", "setVisible"),
            ("sample_panel", "setVisible"),
            ("editor_dock", "setVisible"),
            ("edit_button", "setChecked"),
            ("pop_button", "setText"),
        ):
            setattr(
                getattr(dock, name),
                method,
                lambda *args, name=name: log.append(("panel", name, *args)),
            )
        namespace["spatial_hints"].cancel_placement = lambda dock: log.append(
            ("panel", "cancel_placement")
        )
        dock.recovery = SimpleNamespace(restore=lambda: log.append(("panel", "restore")))
        shortcuts = namespace["panel_shortcuts"]
        shortcuts.toggle_mask = lambda dock: log.append(("panel", "mask"))
        shortcuts.activate = lambda dock, name: log.append(("panel", "shortcut", name))
        namespace["next_sample"].start = lambda dock: log.append(("panel", "next"))
        for action in {action for _name, _signal, action in aids.SIGNALS}:
            setattr(aids, action, lambda dock, value, a=action: log.append(("aids", a, value)))
        checked = []
        for signal, arguments, expected in controls(dock, generation):
            log.clear()
            signal.emit(*arguments)
            assert log == [expected]
            checked.append(signal)
        dock.recovery = None
        # No signal of the panel is left out, and none has a second handler.
        connected = [signal for signal in Signal.every if signal.handlers]
        assert len(connected) == len(checked)
        assert len(checked) == 39 + len(shortcuts.SHORTCUTS) + len(aids.SIGNALS)
        assert all(signal in checked and len(signal.handlers) == 1 for signal in connected)

    # A review session, whose panel has the review aids and their controls as well.
    namespace, dock = desk(recorders(1), mode="review")
    scopes(dock)
    assert dock.timer.calls == ["start"]
    check(namespace, dock, 1)
    for generation in (2, 3):
        namespace, updated = desk(recorders(generation), mode="review")
        assert updated is dock and type(dock) is namespace["AnnotationDock"]
        check(namespace, dock, generation)
        # Starting the running timer again restarts it.
        assert dock.timer.calls == ["start"] * generation


def test_slicer_update_in_place_leaves_no_handler_of_the_earlier_bridge(desk):
    first, dock = desk()
    scopes(dock)
    connected = [signal for signal in Signal.every if signal.handlers]
    assert all(owner(handler) is first for signal in connected for handler in signal.handlers)
    # The release that built a panel may also have connected a signal more than once.
    dock.load_button.clicked.connect(dock.open_selected)
    dock.save_button.clicked.connect(lambda: dock.save())

    second, updated = desk()
    assert updated is dock and second is not first
    assert connected == [signal for signal in Signal.every if signal.handlers]
    for signal in connected:
        (handler,) = signal.handlers
        assert owner(handler) is second
    assert dock.load_button.clicked.handlers == [dock.open_selected]


def test_slicer_asks_about_unsaved_edits_after_an_update_in_place(desk):
    opened = []

    def earlier(dock_type):
        # The release that built the panel opened a sample and replaced a draft without asking.
        dock_type.open_selected = lambda self: opened.append("opened")
        dock_type.replace_draft = lambda self: opened.append("replaced")

    first, dock = desk(earlier)
    # A sample is open. Its helper comes from the earlier release as well.
    edits = [0]
    segment = SimpleNamespace(GetMTime=lambda: edits[0], GetRepresentation=lambda name: None)
    segments = SimpleNamespace(GetNumberOfSegments=lambda: 1, GetNthSegment=lambda index: segment)
    dock.segmentation = SimpleNamespace(GetScene=lambda: True, GetSegmentation=lambda: segments)
    dock.asset = {"id": "source", "revision": 3}
    dock.recovery = recovery = first["volume_drafts"].VolumeDraft(dock, None)
    recovery.connected, recovery.owner = True, "reader"
    recovery.draft = {"id": "earlier", "base_revision": 3}
    recovery.pending = True
    edits[0] += 1

    second, _ = desk()
    asked, answers = [], []

    def confirm(text, windowTitle):
        # The dialog stops the timer, so no tick starts other work behind it.
        assert dock.timer.calls[-1] == "stop"
        asked.append(windowTitle)
        return answers.pop(0)

    sys.modules["slicer"].util.confirmOkCancelDisplay = confirm
    dock.assets.currentData = "next"
    for button in (dock.load_button, dock.reload_button):
        answers.append(False)
        button.clicked.emit(False)
    assert asked == ["Unsaved edits"] * 2 and opened == [] and not dock.loading
    # The helper of the open sample follows the new release too, with what it knew.
    assert type(recovery) is second["volume_drafts"].VolumeDraft and dock.recovery is recovery
    assert (recovery.owner, recovery.draft["id"], recovery.pending) == ("reader", "earlier", True)
    answers.extend([False, True])
    dock.replace_button.clicked.emit(False)
    assert asked[-1] == "Replace draft" and not recovery.replacing
    dock.replace_button.clicked.emit(False)
    assert recovery.replacing and opened == [] and dock.timer.calls[-1] == "start"


def test_slicer_bridge_is_not_updated_while_a_draft_request_is_on_its_way(desk):
    first, dock = desk()
    dock.recovery = SimpleNamespace(saving=Future())
    with pytest.raises(RuntimeError, match="Wait for the current assistant operation"):
        desk()
    # The panel is left as it was, with the handlers it had.
    assert type(dock) is first["AnnotationDock"] and dock.timer.calls == ["start"]
    assert [owner(handler) for handler in dock.timer.timeout.handlers] == [first]
