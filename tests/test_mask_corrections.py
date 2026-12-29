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

"""Flagged slices drawn again by a local model: what changes, what never does, what is kept."""

import io
import json
import re
import time
from dataclasses import dataclass, field
from threading import Event
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from PIL import Image
from test_mask_review import (
    FLAGGED,
    GOOD,
    add_checker,
    answering,
    check,
    generate,
    panels,
    sent,
    settled,
)

from monailabel.core.errors import DomainError
from monailabel.core.geometry import orient_plane
from monailabel.core.inspection import Correction
from monailabel.core.label_work import Outline, SliceAdvice, SliceCorrection
from monailabel.core.models import (
    Annotation,
    Asset,
    FirstAnnotationRecord,
    Job,
    ModelRecord,
    PlaneOrientation,
    Project,
    Proposal,
)
from monailabel.core.ports import MaskSlice, Prediction
from monailabel.providers import mask_review
from monailabel.server import mask_checks
from monailabel.server import mask_corrections as corrections
from monailabel.server.slice_views import Case

SHAPE = (40, 48, 20)
# The label the model says is not there, and its answer once the label was taken off.
ABSENT = {**FLAGGED, "problems": ["absent_here"], "label_visible": False}
GONE = {**GOOD, "label_visible": False}


def generated_mask():
    """Label 1 on K 2 to 17, so K 4 to 15 can be corrected. Label 2 beside it on K 6 to 9."""
    mask = np.zeros(SHAPE, np.uint8)
    mask[10:26, 8:24, 2:18] = 1
    mask[10:26, 30:40, 6:10] = 2
    return mask


@dataclass
class Drawer:
    """Stands in for the local model. It fills the box it is prompted with."""

    calls: list = field(default_factory=list)
    # By slice: "nothing", or the error the model fails with there.
    script: dict = field(default_factory=dict)

    def predict_prompted(self, image, label_id, model, spatial, plane, full_volume, progress):
        index = plane.index if plane else None
        self.calls.append(
            SimpleNamespace(
                label=label_id,
                index=index,
                box=spatial.box,
                points=spatial.points,
                window=plane.window if plane else None,
                axis=plane.axis if plane else None,
                shape=image.shape,
                full=full_volume,
                provider=model.provider,
                labels=model.label_ids,
            )
        )
        act = self.script.get(index)
        if isinstance(act, Exception):
            raise act
        result = np.zeros(image.shape[:-1], np.uint8)
        if act != "nothing":
            (top, left, *_), (bottom, right, *_) = spatial.box
            where = (slice(int(top), int(bottom) + 1), slice(int(left), int(right) + 1))
            result[(*where, index) if plane else where] = label_id
        return Prediction(result)


def add_local(service, project_id, provider="medsam2", name="MedSAM2"):
    """A project's own entry for a pinned local model, as preloading inserts it."""
    model = ModelRecord(
        project_id=project_id,
        name=name,
        provider=provider,
        label_ids=[0],
        preset=provider,
        read_only=True,
    )
    with service.store.transaction() as session:
        session.insert(model)
    return model


@pytest.fixture
def setup(http, client, monkeypatch):
    """One volume with a generated mask, a vision model and a local model to correct with."""
    service = http.app.state.services
    project = client.post(
        "/api/projects",
        {
            "name": "Corrections",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 1, "name": "Liver"},
                {"id": 2, "name": "Spleen"},
            ],
        },
    )
    prefix = "/api/projects/" + project["id"]
    image = np.random.default_rng(7).normal(100, 20, SHAPE).astype(np.float32)
    uploaded = http.post(
        prefix + "/assets/upload",
        params={"name": "case.nii"},
        content=nib.Nifti1Image(image, np.eye(4)).to_bytes(),
    )
    assert uploaded.status_code == 201, uploaded.text
    asset = uploaded.json()
    mask = generated_mask()
    service.models.providers["kept"] = SimpleNamespace(
        predict=lambda image, labels, prompt, model: Prediction(mask.copy())
    )
    generator = ModelRecord(
        project_id=project["id"], name="Generator", provider="kept", label_ids=[0, 1, 2]
    )
    with service.store.transaction() as session:
        session.insert(generator)
        current = session.get(Project, project["id"])
        session.update(current.model_copy(update={"defaults": {1: generator.id, 2: generator.id}}))
    batch = generate(client, prefix, {"baseline_id": generator.id}, limit=1)
    drawer = Drawer()
    monkeypatch.setattr(service.models, "spatial_provider", lambda model: drawer)
    return SimpleNamespace(
        service=service,
        project_id=project["id"],
        prefix=prefix,
        asset=asset,
        mask=mask,
        proposal_id=batch["proposal_ids"][0],
        generator=generator,
        checker=add_checker(service, project["id"]),
        local=add_local(service, project["id"]),
        drawer=drawer,
        case=Case(service.artifacts.array(asset["image_key"]), mask, asset["affine"]),
    )


def outline(case, label, index, box):
    """Panel corners of an outline that covers exactly the source box `box`."""
    view = case.view(label, index)
    panel = mask_review.frame(view)
    top, left, bottom, right = box
    plane = np.zeros(case.mask.shape[:2], bool)
    plane[top : bottom + 1, left : right + 1] = True
    shown = orient_plane(plane, case.orientation)
    rows, columns = np.flatnonzero(shown.any(axis=1)), np.flatnonzero(shown.any(axis=0))
    across = panel.width / (panel.columns.stop - panel.columns.start)
    down = panel.height / (panel.rows.stop - panel.rows.start)
    # Inside the outermost pixels, so rounding to whole pixels gives the box back.
    x0 = (columns[0] + 0.25 - panel.columns.start) * across
    x1 = (columns[-1] + 0.75 - panel.columns.start) * across
    y0 = (rows[0] + 0.25 - panel.rows.start) * down
    y1 = (rows[-1] + 0.75 - panel.rows.start) * down
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [{"points": [{"x": x, "y": y} for x, y in corners]}]


def redraw(case, label, index, box, **changes):
    return {**FLAGGED, "corrected_outline": outline(case, label, index, box), **changes}


def scripted(monkeypatch, answers, **options):
    """Answer the requests in order with `answers`. A number stands for a failing status."""
    fail = {n: status for n, status in enumerate(answers, 1) if isinstance(status, int)}
    return answering(
        monkeypatch,
        lambda n, _: answers[n - 1],
        fail={**fail, **options.pop("fail", {})},
        **options,
    )


def run(client, setup, answers_count=None, **settings):
    plan, job = check(
        client,
        setup.prefix,
        [setup.proposal_id],
        model_id=setup.checker.id,
        slices="every",
        correct_with=setup.local.id,
        **settings,
    )
    return plan, job


def proposals(setup):
    return setup.service.store.list(Proposal, setup.project_id)


BOX = (12, 10, 23, 21)


def test_flagged_slices_are_drawn_again_and_change_only_after_a_second_look(
    http, client, setup, monkeypatch
):
    case, drawer = setup.case, setup.drawer
    wide, tiny = (12, 20, 23, 33), (12, 10, 12, 10)
    drawer.script = {
        11: "nothing",
        13: DomainError("The GPU is in use by training."),
        14: RuntimeError("secret detail"),
    }
    answers = [
        # Every slice is looked at once before anything is drawn.
        redraw(case, 1, 2, BOX),  # K2, an end of the label: never tried.
        GOOD,  # K3, an end.
        redraw(case, 1, 4, BOX),  # K4: to be drawn again.
        redraw(case, 1, 5, BOX),  # K5: to be drawn again.
        ABSENT,  # K6: the label is not there.
        redraw(case, 1, 7, BOX),  # K7: to be drawn again.
        redraw(case, 1, 8, wide),  # K8: the box reaches into the other label.
        FLAGGED,  # K9: no corrected outline.
        redraw(case, 1, 10, tiny),  # K10: an outline of one pixel.
        redraw(case, 1, 11, BOX),  # K11: the local model draws nothing.
        redraw(case, 1, 12, BOX),  # K12: to be drawn again.
        redraw(case, 1, 13, BOX),  # K13: the local model refuses.
        redraw(case, 1, 14, BOX),  # K14: the local model fails.
        ABSENT,  # K15: the label is not there.
        500,  # K16, an end: not answered.
        GOOD,  # K17, an end.
        redraw(case, 2, 6, (12, 30, 23, 39)),  # The other label has only ends.
        GOOD,
        GOOD,
        GOOD,
        # The second looks, in the order of the slices.
        GOOD,  # K4 as it was drawn again passes.
        FLAGGED,  # K5 as it was drawn again is flagged again.
        GONE,  # K6 without the label passes.
        500,  # K7: the second look is not answered.
        {"verdict": "correct"},  # K12: the second answer is not valid.
        {**FLAGGED, "problems": ["not_annotated"]},  # K15: the second look sees the label.
    ]
    calls, _, _ = scripted(monkeypatch, answers)
    plan, job = run(client, setup)
    # Twenty slices, and the twelve that are not at an end of a label can be sent twice.
    assert (plan["slices"], plan["second"], plan["images"]) == (20, 12, 32)
    assert (plan["corrector_id"], plan["corrector"]) == (setup.local.id, "MedSAM2")
    result = client.wait(job["id"])
    assert len(calls) == len(answers) == 26
    assert result["sent"] | {"model_id": "", "model_ref": ""} == {
        "purpose": "mask_check",
        "model_id": "",
        "model": "Checker",
        "model_ref": "",
        "destination": "vision.test",
        "cases": 1,
        "slices": 20,
        "images": 26,
        "second": 6,
    }
    assert result["correction"] == {"model_id": setup.local.id, "model": "MedSAM2"}
    assert (result["planned"], result["answered"]) == (20, 19)
    found = result["checks"][0]
    tried = {(item["label_id"], item["index"]): item.get("correction") for item in found["advice"]}
    at = [[BOX[0], BOX[1]], [BOX[2], BOX[3]]]
    kept = lambda reason, box=at: {"outcome": "kept", "reason": reason, "box": box}  # noqa: E731
    assert tried == {
        (1, 2): None,
        (1, 3): None,
        (1, 4): {"outcome": "corrected", "reason": "", "box": at},
        (1, 5): kept(corrections.FLAGGED_AGAIN),
        (1, 6): {"outcome": "removed", "reason": "", "box": None},
        (1, 7): kept(corrections.NOT_ANSWERED),
        (1, 8): kept(corrections.OVERLAP, [[12, 20], [23, 33]]),
        (1, 9): kept(corrections.NO_OUTLINE, None),
        (1, 10): kept(corrections.SMALL, None),
        (1, 11): kept(corrections.NOTHING),
        (1, 12): kept(corrections.NOT_JUDGED),
        (1, 13): kept("The GPU is in use by training."),
        (1, 14): kept(corrections.FAILED),
        (1, 15): kept(corrections.FLAGGED_AGAIN, None),
        (1, 16): None,
        (1, 17): None,
        (2, 6): None,
        (2, 7): None,
        (2, 8): None,
        (2, 9): None,
    }
    # A slice that was never tried is kept as it always was, without the new field.
    assert "correction" not in found["advice"][0] and found["advice"][0]["verdict"] == (
        "needs_correction"
    )
    # A slice called absent in the middle of a label moves none of its ends.
    assert found["ends"] == [
        {"label_id": 1, "slices": [2, 3, 16, 17]},
        {"label_id": 2, "slices": [6, 7, 8, 9]},
    ]
    # The corrected mask is the generated mask with the two slices that passed.
    old, new = proposals(setup)
    expected = setup.mask.copy()
    expected[:, :, 4][expected[:, :, 4] == 1] = 0
    expected[12:24, 10:22, 4] = 1
    expected[:, :, 6][expected[:, :, 6] == 1] = 0
    corrected = setup.service.artifacts.array(new.mask_key)
    assert corrected.dtype == np.uint8 and np.array_equal(corrected, expected)
    assert np.array_equal(setup.service.artifacts.array(old.mask_key), setup.mask)
    assert found["correction"] == {"proposal_id": new.id, "issues": found["correction"]["issues"]}
    assert (old.id, old.status, old.corrected_from) == (setup.proposal_id, "rejected", None)
    assert new.model_dump(exclude={"id", "created_at", "mask_key"}) == old.model_dump(
        exclude={"id", "created_at", "mask_key"}
    ) | {
        "status": "pending",
        "corrected_from": old.id,
        "model_ids": [setup.generator.id, setup.local.id],
    }
    assert client.get(setup.prefix + "/agents")["generated"] == [new.id]
    # The local model was prompted on the flagged slice only, with the box of the outline,
    # at the contrast the vision model saw it at.
    assert [call.index for call in drawer.calls] == [4, 5, 7, 8, 11, 12, 13, 14]
    for call in drawer.calls:
        top, left, bottom, right = wide if call.index == 8 else BOX
        assert call.box == [[top, left, call.index], [bottom, right, call.index]]
        assert call.window == list(mask_review.display_range(case.view(1, call.index)))
        assert (call.label, call.axis, call.full, call.points) == (1, 2, False, [])
        assert (call.shape, call.provider, call.labels) == ((*SHAPE, 1), "medsam2", [0, 1])
    # The second look shows what the local model drew, in the same presentation.
    first, second = (sent("openai-chat-polygons", calls[n]) for n in (2, 20))
    assert first[:3] == second[:3] and first[3] != second[3]
    plain, annotated, _ = panels(second[3][0])
    drawn = np.flatnonzero((plain != annotated).any(axis=-1).any(axis=0))
    scale = plain.shape[1] // SHAPE[0]
    shown = orient_plane(expected[:, :, 4] == 1, case.orientation)
    columns = np.flatnonzero(shown.any(axis=0))
    assert (drawn[0] // scale, drawn[-1] // scale) == (columns[0], columns[-1])
    # The slice itself is shown exactly as it was the first time: the label that changed
    # does not change the contrast, so the second answer is about the annotation alone.
    assert np.array_equal(plain, panels(first[3][0])[0])
    assert not np.array_equal(annotated, panels(first[3][0])[1])
    # A slice the label was taken off is shown without an annotation, as it was before.
    assert json.loads(sent("openai-chat-polygons", calls[22])[1])["annotation_present"] is False
    before, after = (panels(sent("openai-chat-polygons", calls[n])[3][0]) for n in (4, 22))
    assert np.array_equal(before[0], after[0]) and np.array_equal(after[0], after[1])
    assert not np.array_equal(before[0], before[1])
    # The outline is used and never kept: at most its box is.
    stored = json.dumps(setup.service.store.get(Job, job["id"]).model_dump(mode="json"))
    assert "corrected_outline" not in stored and '"points"' not in stored
    request = client.get(f"/api/jobs/{job['id']}")["request"]
    assert request["correct_with"] == setup.local.id
    assert request["model_versions"] == {setup.checker.id: 0, setup.local.id: 0}
    logs = [entry["message"] for entry in client.get(f"/api/jobs/{job['id']}/logs")["entries"]]
    assert "Sending up to 32 images of 1 case to Checker at vision.test." in logs
    assert "case.nii: 2 slices corrected by MedSAM2 and kept as a new generated mask." in logs
    # One of a thing is counted in the singular.
    assert not any(re.search(r"\b1 (cases|slices|images)\b", line) for line in logs)
    assert not any("secret" in line for line in logs)


def test_a_correction_is_offered_counted_and_approved_before_anything_leaves(
    http, client, setup, monkeypatch
):
    service, prefix = setup.service, setup.prefix
    calls, _, _ = scripted(monkeypatch, [GOOD] * 40)
    body = {"proposal_ids": [setup.proposal_id], "slices": "every"}
    plain = client.post(prefix + "/generated-masks/check/preview", body)
    # A check that corrects nothing counts each slice once and names who could correct.
    assert (plain["slices"], plain["second"], plain["images"]) == (20, 0, 20)
    assert (plain["corrector_id"], plain["corrector"], plain["no_corrector"]) == (None, None, "")
    assert plain["correctors"] == [{"model_id": setup.local.id, "name": "MedSAM2"}]
    plan = client.post(
        prefix + "/generated-masks/check/preview", body | {"correct_with": setup.local.id}
    )
    assert (plan["slices"], plan["second"], plan["images"]) == (20, 12, 32)
    assert plan["fingerprint"] != plain["fingerprint"]
    # The approval of a check is not the approval of a correction.
    mixed = http.post(
        prefix + "/generated-masks/check",
        json={
            "request": body | {"correct_with": setup.local.id},
            "fingerprint": plain["fingerprint"],
            "allow_remote": True,
        },
    )
    assert mixed.status_code == 409 and mixed.json()["detail"] == mask_checks.PLAN_CHANGED
    # Only a local model that takes a box on a slice can correct.
    for other in (setup.checker.id, setup.generator.id, "missing"):
        refused = http.post(
            prefix + "/generated-masks/check/preview", json=body | {"correct_with": other}
        )
        assert refused.status_code == 422 and refused.json()["detail"] == corrections.UNKNOWN
    # A few slices per label: only those that are sent can be sent twice.
    few = client.post(
        prefix + "/generated-masks/check/preview",
        {"proposal_ids": [setup.proposal_id], "correct_with": setup.local.id},
    )
    # Of label 1, K2, K6 and K13 are sent and K2 is an end. Label 2 has only ends.
    assert (few["slices"], few["second"], few["images"]) == (6, 2, 8)
    # The ceiling of one check counts the second looks.
    monkeypatch.setattr(mask_checks, "MAX_SLICES", 31)
    over = http.post(
        prefix + "/generated-masks/check/preview", json=body | {"correct_with": setup.local.id}
    )
    assert over.status_code == 422
    assert over.json()["detail"].startswith(
        "This check could send 32 images and one check sends at most 31."
    )
    assert http.post(prefix + "/generated-masks/check/preview", json=body).status_code == 200
    monkeypatch.setattr(mask_checks, "MAX_SLICES", 1000)
    # A changed local model is another plan.
    with service.store.transaction() as session:
        local = session.get(ModelRecord, setup.local.id)
        session.update(local.model_copy(update={"version": local.version + 1}))
    stale = http.post(
        prefix + "/generated-masks/check",
        json={
            "request": body | {"correct_with": setup.local.id},
            "fingerprint": plan["fingerprint"],
            "allow_remote": True,
        },
    )
    assert stale.status_code == 409 and stale.json()["detail"] == mask_checks.PLAN_CHANGED
    # Without a local model the person is told which one is needed.
    with service.store.transaction() as session:
        local = session.get(ModelRecord, setup.local.id)
        session.update(local.model_copy(update={"archived": True}))
    none = client.post(prefix + "/generated-masks/check/preview", body)
    assert none["correctors"] == [] and none["no_corrector"] == (
        "Correcting flagged slices needs a local model that takes a box on a slice: "
        "SAM 2.1, MedSAM2 or nnInteractive. None is set up in this project for the selected "
        "cases."
    )
    gone = http.post(
        prefix + "/generated-masks/check/preview", json=body | {"correct_with": setup.local.id}
    )
    assert gone.status_code == 422 and gone.json()["detail"] == corrections.UNKNOWN
    assert calls == [] and setup.drawer.calls == [] and len(proposals(setup)) == 1


def test_a_check_without_the_correction_is_what_it_was(http, client, setup, monkeypatch):
    answers = [ABSENT, ABSENT, ABSENT, redraw(setup.case, 1, 5, BOX)] + [FLAGGED] * 16
    calls, _, _ = scripted(monkeypatch, answers)
    plan, job = check(client, setup.prefix, [setup.proposal_id], slices="every")
    result = client.wait(job["id"])
    assert len(calls) == 20 and setup.drawer.calls == []
    assert set(result) == {"sent", "planned", "answered", "checks", "skipped"}
    assert set(result["sent"]) == {
        "purpose",
        "model_id",
        "model",
        "model_ref",
        "destination",
        "cases",
        "slices",
        "images",
    }
    assert result["sent"]["images"] == 20 == plan["images"]
    assert set(result["checks"][0]) == {
        "asset_id",
        "revision",
        "proposal_id",
        "planned",
        "advice",
        "ends",
    }
    assert all("correction" not in item for item in result["checks"][0]["advice"])
    # The slices listed for a person are the ends as generated, whatever was called absent.
    assert result["checks"][0]["ends"] == [
        {"label_id": 1, "slices": [2, 3, 16, 17]},
        {"label_id": 2, "slices": [6, 7, 8, 9]},
    ]
    stored = setup.service.store.get(Job, job["id"])
    assert "correct_with" not in stored.request
    assert stored.request["model_versions"] == {setup.checker.id: 0}
    (only,) = proposals(setup)
    assert (only.id, only.status) == (setup.proposal_id, "pending")


def one_correction(client, setup, monkeypatch, box=BOX, **settings):
    """Check every slice; K4 is flagged, drawn again and passes. The rest look right."""
    # Twenty first looks, then the second look of K4.
    answers = [GOOD, GOOD, redraw(setup.case, 1, 4, box)] + [GOOD] * 17 + [GOOD]
    calls, waiting, release = scripted(monkeypatch, answers, **settings)
    plan, job = run(client, setup)
    return SimpleNamespace(calls=calls, waiting=waiting, release=release, plan=plan, job=job)


def test_a_corrected_mask_stands_where_the_checked_one_stood(http, client, setup, monkeypatch):
    service, prefix = setup.service, setup.prefix
    # The person opened the mask without editing it: that copy is of the checked mask.
    copy = client.post(f"/api/proposals/{setup.proposal_id}/start-draft")
    assert copy["prepared"] is True
    # The label is drawn much smaller on K4, which the shape checks notice.
    done = one_correction(client, setup, monkeypatch, box=(14, 12, 19, 17))
    result = client.wait(done.job["id"])
    old, new = proposals(setup)
    assert result["checks"][0]["correction"]["proposal_id"] == new.id
    # The stale copy went with the mask it copied, so the new mask is what opens.
    assert client.get(prefix + "/drafts") == []
    assert client.get(prefix + "/agents")["generated"] == [new.id]
    stale = http.post(f"/api/proposals/{old.id}/start-draft")
    assert stale.status_code == 409 and "no longer current" in stale.text
    project = client.get(prefix)
    refused = http.post(
        prefix + "/generated-masks/review",
        json={
            "project_version": project["version"],
            "targets": [{"proposal_id": old.id, "draft_id": None}],
        },
    )
    assert refused.status_code == 409
    again = http.post(prefix + "/generated-masks/check/preview", json={"proposal_ids": [old.id]})
    assert again.status_code == 409 and again.json()["detail"] == mask_checks.CHANGED
    opened = client.post(f"/api/proposals/{new.id}/start-draft")
    assert (opened["proposal_id"], opened["prepared"]) == (new.id, True)
    corrected = service.artifacts.array(new.mask_key)
    content = http.get(
        f"/api/assets/{setup.asset['id']}/drafts/{opened['id']}", params={"mode": "annotation"}
    )
    assert content.status_code == 200 and content.content == corrected.tobytes()
    assert not np.array_equal(corrected, setup.mask)
    client.post(
        f"/api/assets/{setup.asset['id']}/drafts/{opened['id']}/discard-draft?mode=annotation"
    )
    # The shape flags of the corrected mask are its own, and a later check reads them.
    flags = result["checks"][0]["correction"]["issues"]
    assert flags == corrections.shape_flags(
        corrected, service.store.get(Asset, new.asset_id), [1, 2]
    )
    with service.store.reading() as session:
        marked = mask_checks.flagged(session, setup.project_id)
    # The generated mask had no flag. The corrected one has one, on the slice where its
    # label is under half of both neighbors; the full slice after it is not flagged.
    assert set(marked) == {new.id} and marked[new.id] == {1: [4]}
    assert marked[new.id] == {
        issue["label_id"]: [finding["index"] for finding in issue["findings"]] for issue in flags
    }
    # A corrected mask can be checked and corrected again, and submitted like any other.
    setup.proposal_id = new.id
    second = one_correction(client, setup, monkeypatch)
    again = client.wait(second.job["id"])
    assert again["checks"][0]["advice"][2]["correction"]["outcome"] == "corrected"
    _, replaced, newest = proposals(setup)
    assert (replaced.id, replaced.status) == (new.id, "rejected")
    assert (newest.corrected_from, newest.status) == (new.id, "pending")
    assert newest.model_ids == [setup.generator.id, setup.local.id]
    assert client.get(prefix + "/agents")["generated"] == [newest.id]
    draft = client.get(prefix + "/drafts")
    assert draft == []
    submitted = client.post(
        prefix + "/generated-masks/review",
        {
            "project_version": project["version"],
            "targets": [{"proposal_id": newest.id, "draft_id": None}],
        },
    )
    annotation = service.store.get(Annotation, submitted[0])
    assert annotation.proposal_id == newest.id and annotation.mask_key == newest.mask_key
    assert service.store.get(Proposal, newest.id).status == "accepted"
    assert [p.status for p in proposals(setup)] == ["rejected", "rejected", "accepted"]
    assert client.get(prefix + "/agents")["generated"] == []


def test_a_person_who_edits_is_never_overridden(http, client, setup, monkeypatch):
    prefix = setup.prefix
    asset_id = setup.asset["id"]
    copy = client.post(f"/api/proposals/{setup.proposal_id}/start-draft")
    edited = setup.mask.copy()
    edited[0, 0, 0] = 1

    def save(version):
        response = http.post(
            f"/api/assets/{asset_id}/mask-draft",
            params={"mode": "annotation", "base_revision": 0},
            content=edited.tobytes(),
            headers={"X-Draft-Version": version, "X-Draft-Owner": copy["user_id"]},
        )
        assert response.status_code == 200, response.text
        return response.json()

    # While the first slice is with the model the person saves an edit.
    done = one_correction(client, setup, monkeypatch, hold=1)
    assert done.waiting.wait(30)
    mine = save(copy["id"])
    done.release.set()
    job = settled(http, done.job["id"], lambda j: j["status"] == "succeeded")
    found = job["result"]["checks"][0]
    # The correction passed its second look and is still not kept: the edit stands.
    assert "correction" not in found
    assert found["advice"][2]["correction"] == {
        "outcome": "kept",
        "reason": corrections.CHANGED,
        "box": [[BOX[0], BOX[1]], [BOX[2], BOX[3]]],
    }
    (only,) = proposals(setup)
    assert (only.id, only.status) == (setup.proposal_id, "pending")
    drafts = client.get(prefix + "/drafts")
    assert [(d["id"], d["prepared"]) for d in drafts] == [(mine["id"], False)]
    logs = [e["message"] for e in client.get(f"/api/jobs/{job['id']}/logs")["entries"]]
    assert "case.nii: the mask or its case changed. The correction was not kept." in logs
    # With saved edits the case is refused before anything is sent.
    sent_before = len(done.calls)
    refused = http.post(
        prefix + "/generated-masks/check/preview",
        json={"proposal_ids": [setup.proposal_id], "correct_with": setup.local.id},
    )
    assert refused.status_code == 422 and refused.json()["detail"] == mask_checks.EDITED
    assert len(done.calls) == sent_before and len(setup.drawer.calls) == 1


def test_a_mask_submitted_meanwhile_is_not_replaced(http, client, setup, monkeypatch):
    service, prefix = setup.service, setup.prefix
    done = one_correction(client, setup, monkeypatch, hold=5)
    assert done.waiting.wait(30)
    project = client.get(prefix)
    submitted = client.post(
        prefix + "/generated-masks/review",
        {
            "project_version": project["version"],
            "targets": [{"proposal_id": setup.proposal_id, "draft_id": None}],
        },
    )
    done.release.set()
    job = settled(http, done.job["id"], lambda j: j["status"] in {"succeeded", "failed"})
    # The check goes on to its end, and what was submitted is as it was submitted.
    assert job["status"] == "succeeded" and len(done.calls) == 21
    assert "correction" not in job["result"]["checks"][0]
    assert job["result"]["checks"][0]["advice"][2]["correction"]["reason"] == corrections.CHANGED
    (only,) = proposals(setup)
    assert (only.id, only.status) == (setup.proposal_id, "accepted")
    annotation = service.store.get(Annotation, submitted[0])
    assert annotation.mask_key == only.mask_key
    assert np.array_equal(service.artifacts.array(annotation.mask_key), setup.mask)
    assert service.store.get(Asset, setup.asset["id"]).annotation_id == annotation.id


def test_effort_on_a_corrected_mask_is_measured_against_no_single_model(
    http, client, setup, monkeypatch
):
    service = setup.service
    done = one_correction(client, setup, monkeypatch)
    client.wait(done.job["id"])
    old, new = proposals(setup)
    edited = service.artifacts.array(new.mask_key).copy()
    edited[0:3, 0:3, 4] = 1
    review = {
        "base_revision": 0,
        "covered_labels": [0, 1, 2],
        "mask": edited.tolist(),
        "active_seconds": 40,
        "edits": 3,
    }
    path = f"/api/assets/{setup.asset['id']}/review"
    # The mask that was replaced can no longer be submitted from a viewer either.
    stale = http.post(path, json=review | {"proposal_id": old.id})
    assert stale.status_code == 409 and "not pending" in stale.text
    annotation = client.post(path, review | {"proposal_id": new.id})
    assert annotation["proposal_id"] == new.id
    (effort,) = service.store.list(Correction, setup.project_id)
    # Two models produced the mask, so the person's changes are not held against one.
    # They are measured all the same: the record of a label reads them.
    assert (effort.proposal_id, effort.model_id) == (new.id, None)
    before = service.artifacts.array(new.mask_key)
    assert effort.changes[1] == (
        int(np.count_nonzero((before == 1) ^ (edited == 1))),
        int(np.count_nonzero((before == 1) | (edited == 1))),
    )
    assert effort.changes[1][0] > 0
    assert (effort.active_seconds, effort.edits) == (40, 3)


def test_a_cancelled_check_keeps_nothing_of_a_half_corrected_case(http, client, setup, monkeypatch):
    case = setup.case
    # K4 passes its second look; the check is cancelled while that of K5 is with the model.
    answers = [GOOD, GOOD, redraw(case, 1, 4, BOX), redraw(case, 1, 5, BOX)] + [GOOD] * 18
    calls, waiting, release = scripted(monkeypatch, answers, hold=22)
    _, job = run(client, setup)
    assert waiting.wait(30)
    running = client.get(f"/api/jobs/{job['id']}")
    advice = running["result"]["checks"][0]["advice"]
    assert advice[2]["correction"]["outcome"] == "corrected" and "correction" not in advice[3]
    assert running["result"]["sent"] | {"model_id": "", "model_ref": ""} == {
        "purpose": "mask_check",
        "model_id": "",
        "model": "Checker",
        "model_ref": "",
        "destination": "vision.test",
        "cases": 1,
        "slices": 20,
        "images": 22,
        "second": 2,
    }
    assert client.post(f"/api/jobs/{job['id']}/cancel")["status"] == "cancelled"
    release.set()
    settled(
        http,
        job["id"],
        lambda j: j["result"]["checks"][0]["advice"][2]["correction"]["outcome"] == "kept",
    )
    time.sleep(0.3)
    stopped = client.get(f"/api/jobs/{job['id']}")
    found = stopped["result"]["checks"][0]
    assert stopped["status"] == "cancelled" and len(calls) == 22
    assert "correction" not in found and len(found["advice"]) == 20
    # Both slices passed their second look, and neither is kept.
    at = [[BOX[0], BOX[1]], [BOX[2], BOX[3]]]
    assert [found["advice"][n]["correction"] for n in (2, 3)] == [
        {"outcome": "kept", "reason": corrections.STOPPED, "box": at}
    ] * 2
    (only,) = proposals(setup)
    assert (only.id, only.status) == (setup.proposal_id, "pending")
    assert client.get(setup.prefix + "/agents")["generated"] == [setup.proposal_id]


def test_nothing_is_drawn_before_every_slice_of_a_case_was_looked_at(
    http, client, setup, monkeypatch
):
    # K4 is flagged. The check is cancelled while K6 is looked at for the first time.
    done = one_correction(client, setup, monkeypatch, hold=5)
    assert done.waiting.wait(30)
    assert client.post(f"/api/jobs/{done.job['id']}/cancel")["status"] == "cancelled"
    done.release.set()
    settled(http, done.job["id"], lambda j: len(j["result"]["checks"][0]["advice"]) == 5)
    time.sleep(0.3)
    stopped = client.get(f"/api/jobs/{done.job['id']}")
    found = stopped["result"]["checks"][0]
    assert stopped["status"] == "cancelled" and len(done.calls) == 5
    # Which slices are a label's first and last is not known yet, so nothing was tried.
    assert setup.drawer.calls == [] and stopped["result"]["sent"]["second"] == 0
    assert [item["verdict"] for item in found["advice"]] == [
        "looks_right",
        "looks_right",
        "needs_correction",
        "looks_right",
        "looks_right",
    ]
    assert all("correction" not in item for item in found["advice"])
    assert "correction" not in found and len(proposals(setup)) == 1


def test_a_check_cancelled_as_its_mask_is_kept_keeps_nothing(http, client, setup, monkeypatch):
    flags = corrections.shape_flags
    waiting, release = Event(), Event()

    def held(*args):
        # Every slice was answered, and the corrected mask is about to be offered.
        waiting.set()
        assert release.wait(30)
        return flags(*args)

    monkeypatch.setattr(corrections, "shape_flags", held)
    done = one_correction(client, setup, monkeypatch)
    assert waiting.wait(30)
    assert client.post(f"/api/jobs/{done.job['id']}/cancel")["status"] == "cancelled"
    release.set()
    stopped = settled(
        http,
        done.job["id"],
        lambda j: j["result"]["checks"][0]["advice"][2]["correction"]["outcome"] == "kept",
    )
    found = stopped["result"]["checks"][0]
    assert stopped["status"] == "cancelled" and len(found["advice"]) == 20
    assert "correction" not in found
    assert found["advice"][2]["correction"]["reason"] == corrections.STOPPED
    (only,) = proposals(setup)
    assert (only.id, only.status) == (setup.proposal_id, "pending")
    assert client.get(setup.prefix + "/agents")["generated"] == [setup.proposal_id]


def test_a_local_model_that_changes_as_the_check_starts_is_not_used(
    http, client, setup, monkeypatch
):
    service = setup.service
    calls, _, _ = scripted(monkeypatch, [GOOD] * 40)
    planned = service.mask_checks.plan
    plans = []

    def retiring(*args):
        plan = planned(*args)
        plans.append(plan)
        if len(plans) == 2:
            # The confirmed plan still holds here. The model is retired before its job is taken.
            with service.store.transaction() as session:
                local = session.get(ModelRecord, setup.local.id)
                session.update(local.model_copy(update={"archived": True}))
        return plan

    monkeypatch.setattr(service.mask_checks, "plan", retiring)
    body = {"proposal_ids": [setup.proposal_id], "slices": "every", "correct_with": setup.local.id}
    plan = client.post(setup.prefix + "/generated-masks/check/preview", body)
    refused = http.post(
        setup.prefix + "/generated-masks/check",
        json={"request": body, "fingerprint": plan["fingerprint"], "allow_remote": True},
    )
    assert refused.status_code == 409 and refused.json()["detail"] == mask_checks.PLAN_CHANGED
    assert len(plans) == 2 and calls == [] and setup.drawer.calls == []
    assert not [j for j in client.get(setup.prefix + "/jobs") if j["kind"] == "mask_check"]


def test_a_service_that_goes_down_keeps_nothing_of_the_case(http, client, setup, monkeypatch):
    case = setup.case
    # K4 to K7 are flagged. K4 passes its second look, and those of the other three are
    # not answered.
    flagged = [redraw(case, 1, index, BOX) for index in (4, 5, 6, 7)]
    answers = [GOOD, GOOD, *flagged] + [GOOD] * 14 + [GOOD, 503, 503, 503]
    calls, _, _ = scripted(monkeypatch, answers)
    _, job = run(client, setup)
    failed = settled(http, job["id"], lambda j: j["status"] == "failed")
    assert len(calls) == 24 and "HTTP 503" in failed["error"]
    assert failed["error"].endswith("20 of 20 slices were answered before the check stopped.")
    found = failed["result"]["checks"][0]
    assert "correction" not in found
    assert [item.get("correction", {}).get("reason") for item in found["advice"]] == [
        None,
        None,
        corrections.STOPPED,
        corrections.NOT_ANSWERED,
        corrections.NOT_ANSWERED,
        corrections.NOT_ANSWERED,
        *[None] * 14,
    ]
    assert failed["result"]["sent"]["images"] == 24 and failed["result"]["sent"]["second"] == 4
    assert len(setup.drawer.calls) == 4
    (only,) = proposals(setup)
    assert (only.id, only.status) == (setup.proposal_id, "pending")
    # A service that goes down during the first looks is asked for nothing more, and
    # nothing is drawn: the flagged slice was never tried.
    calls, _, _ = scripted(monkeypatch, [GOOD, GOOD, redraw(case, 1, 4, BOX), 503, 503, 503])
    _, job = run(client, setup)
    failed = settled(http, job["id"], lambda j: j["status"] == "failed")
    assert len(calls) == 6 and len(setup.drawer.calls) == 4
    assert failed["error"].endswith("3 of 20 slices were answered before the check stopped.")
    found = failed["result"]["checks"][0]
    assert len(found["advice"]) == 6 and all("correction" not in item for item in found["advice"])
    assert failed["result"]["sent"]["images"] == 6 and failed["result"]["sent"]["second"] == 0
    # A refused credential stops at once, in the second look as in the first.
    answers = [GOOD, GOOD, redraw(case, 1, 4, BOX)] + [GOOD] * 17 + [401]
    calls, _, _ = scripted(monkeypatch, answers)
    _, job = run(client, setup)
    failed = settled(http, job["id"], lambda j: j["status"] == "failed")
    assert len(calls) == 21 and "HTTP 401" in failed["error"]
    assert failed["result"]["checks"][0]["advice"][2]["correction"]["reason"] == (
        corrections.NOT_ANSWERED
    )
    assert len(proposals(setup)) == 1


def test_no_more_images_leave_than_the_person_was_shown(http, client, setup, monkeypatch):
    case, service = setup.case, setup.service
    answers = [GOOD, GOOD, redraw(case, 1, 4, BOX), redraw(case, 1, 5, BOX)]
    calls, _, _ = scripted(monkeypatch, answers + [GOOD] * 20)
    planned = service.mask_checks.plan

    def fewer(*args):
        # A plan that was shown with one second look, whatever the masks would allow.
        plan = planned(*args)
        preview = plan.preview.model_copy(update={"second": 1, "images": plan.preview.slices + 1})
        return mask_checks.CheckPlan(
            plan.project, plan.request, plan.model, plan.targets, preview, plan.corrector
        )

    monkeypatch.setattr(service.mask_checks, "plan", fewer)
    plan, job = run(client, setup)
    assert (plan["second"], plan["images"]) == (1, 21)
    failed = settled(http, job["id"], lambda j: j["status"] == "failed")
    assert failed["error"] == "The check reached the number of second looks it was shown."
    # The second correction was drawn and never sent, and the first is not kept either.
    assert len(calls) == 21 and len(setup.drawer.calls) == 2
    assert failed["result"]["sent"]["images"] == 21 == plan["images"]
    advice = failed["result"]["checks"][0]["advice"]
    assert advice[2]["correction"]["reason"] == corrections.STOPPED
    assert "correction" not in advice[3]
    assert len(proposals(setup)) == 1


def test_a_label_is_taken_off_where_the_reviewer_calls_it_absent_or_does_not_see_it(
    http, client, setup, monkeypatch
):
    case = setup.case
    answers = [
        GOOD,
        GOOD,
        {**FLAGGED, "problems": ["other"], "label_visible": False},  # K4: not seen.
        {**FLAGGED, "problems": ["absent_here"]},  # K5: called absent.
        # K6: called absent and drawn. That says two things, so nothing is tried.
        redraw(case, 1, 6, BOX, problems=["absent_here"]),
        *[GOOD] * 15,
        GONE,  # K4 without the label passes.
        GONE,  # K5 without the label passes.
    ]
    calls, _, _ = scripted(monkeypatch, answers)
    _, job = run(client, setup)
    result = client.wait(job["id"])
    advice = result["checks"][0]["advice"]
    gone = {"outcome": "removed", "reason": "", "box": None}
    assert [item.get("correction") for item in advice[2:6]] == [
        gone,
        gone,
        {"outcome": "kept", "reason": corrections.CONTRADICTION, "box": None},
        None,
    ]
    # The local model was never asked, and only the two removals were looked at again.
    assert setup.drawer.calls == [] and len(calls) == 22
    assert result["sent"]["second"] == 2
    _, new = proposals(setup)
    expected = setup.mask.copy()
    for index in (4, 5):
        expected[:, :, index][expected[:, :, index] == 1] = 0
    assert np.array_equal(setup.service.artifacts.array(new.mask_key), expected)


def test_a_label_taken_off_a_slice_needs_a_reviewer_that_no_longer_sees_it(
    http, client, setup, monkeypatch
):
    """A reviewer other than the hosted one could pass a picture and still see the label."""
    looks = []

    class Reviewer:
        def review(self, view, label, prompt, model):
            looks.append(view)
            if len(looks) == 3:
                return SliceAdvice(
                    verdict="needs_correction", issues=["absent_here"], visible=False
                )
            # The last look is the second one of that slice, now without its label.
            return SliceAdvice(verdict="looks_right", visible=True)

    monkeypatch.setitem(setup.service.models.reviewers, "openai-chat-polygons", Reviewer())
    _, job = run(client, setup)
    result = client.wait(job["id"])
    assert len(looks) == 21 and not looks[20].mask.any() and looks[2].mask.any()
    assert all(look.mask.any() for look in looks[:20])
    assert result["checks"][0]["advice"][2]["correction"] == {
        "outcome": "kept",
        "reason": corrections.STILL_SEEN,
        "box": None,
    }
    assert "correction" not in result["checks"][0] and len(proposals(setup)) == 1


def test_the_first_and_last_slices_left_once_the_absent_ones_are_out_stay_for_a_person(
    http, client, setup, monkeypatch
):
    """A mask that runs past its label: the label's true ends are not drawn again either."""
    case, drawer = setup.case, setup.drawer
    assert corrections.ENDS == (
        "It is one of the label's first or last slices once the absent ones are left out."
    )
    answers = [
        ABSENT,  # K2, an end as generated: never tried.
        ABSENT,  # K3, an end as generated.
        ABSENT,  # K4: the label is not there. Outside the ends as generated, so it may go.
        redraw(case, 1, 5, BOX),  # K5: the first slice that is left. It stays for a person.
        redraw(case, 1, 6, BOX),  # K6: the second slice that is left.
        redraw(case, 1, 7, BOX),  # K7: the third. It is drawn again.
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        redraw(case, 1, 12, BOX),  # K12: the third from the end of what is left.
        GOOD,  # K13: among the last two that are left. It passed, and is listed.
        redraw(case, 1, 14, BOX),  # K14: the last slice that is left.
        ABSENT,  # K15: the label is not there.
        ABSENT,  # K16, an end as generated.
        ABSENT,  # K17, an end as generated.
        ABSENT,  # The other label on K6. What it lacks moves no end of the first label.
        GOOD,
        GOOD,
        GOOD,
        # The second looks. None is asked for K5, K6 and K14.
        GONE,  # K4 without the label passes.
        GOOD,  # K7 as it was drawn again passes.
        GOOD,  # K12 as it was drawn again passes.
        {**FLAGGED, "problems": ["not_annotated"]},  # K15: the second look sees the label.
    ]
    calls, _, _ = scripted(monkeypatch, answers)
    plan, job = run(client, setup)
    # What is shown before the check is what the masks would allow at most.
    assert (plan["slices"], plan["second"], plan["images"]) == (20, 12, 32)
    result = client.wait(job["id"])
    assert len(calls) == len(answers) == 24
    assert (result["sent"]["slices"], result["sent"]["second"], result["sent"]["images"]) == (
        20,
        4,
        24,
    )
    found = result["checks"][0]
    tried = {(item["label_id"], item["index"]): item.get("correction") for item in found["advice"]}
    at = [[BOX[0], BOX[1]], [BOX[2], BOX[3]]]
    held = {"outcome": "kept", "reason": corrections.ENDS, "box": None}
    assert {index: tried[1, index] for index in range(2, 18)} == {
        2: None,
        3: None,
        4: {"outcome": "removed", "reason": "", "box": None},
        5: held,
        6: held,
        7: {"outcome": "corrected", "reason": "", "box": at},
        8: None,
        9: None,
        10: None,
        11: None,
        12: {"outcome": "corrected", "reason": "", "box": at},
        13: None,
        14: held,
        15: {"outcome": "kept", "reason": corrections.FLAGGED_AGAIN, "box": None},
        16: None,
        17: None,
    }
    assert [tried[2, index] for index in (6, 7, 8, 9)] == [None] * 4
    # A slice that is held back stays flagged, with what the vision model said about it.
    assert [found["advice"][n]["verdict"] for n in (3, 4, 12)] == ["needs_correction"] * 3
    # They are listed with the ends as generated, for a person to look at.
    assert found["ends"] == [
        {"label_id": 1, "slices": [2, 3, 5, 6, 13, 14, 16, 17]},
        {"label_id": 2, "slices": [6, 7, 8, 9]},
    ]
    # The local model was asked for the two slices further in and for nothing else.
    assert [call.index for call in drawer.calls] == [7, 12]
    _, new = proposals(setup)
    expected = setup.mask.copy()
    expected[:, :, 4][expected[:, :, 4] == 1] = 0
    for index in (7, 12):
        expected[:, :, index][expected[:, :, index] == 1] = 0
        expected[12:24, 10:22, index] = 1
    assert np.array_equal(setup.service.artifacts.array(new.mask_key), expected)


def test_a_few_slices_per_label_are_corrected_as_they_were(http, client, setup, monkeypatch):
    case = setup.case
    # Of label 1, K2, K6 and K13 are sent, and K6, K7 and K8 of label 2, which has only ends.
    answers = [
        ABSENT,  # K2, an end as generated.
        redraw(case, 1, 6, BOX),  # K6: drawn again …
        ABSENT,  # K13: the label is not there …
        GOOD,
        GOOD,
        GOOD,
        GOOD,  # … K6 passes …
        GONE,  # … and K13 without the label passes.
    ]
    calls, _, _ = scripted(monkeypatch, answers)
    plan, job = check(
        client,
        setup.prefix,
        [setup.proposal_id],
        model_id=setup.checker.id,
        correct_with=setup.local.id,
    )
    assert (plan["slices"], plan["second"], plan["images"]) == (6, 2, 8)
    result = client.wait(job["id"])
    found = result["checks"][0]
    assert len(calls) == 8 == result["sent"]["images"]
    assert [item.get("correction", {}).get("outcome") for item in found["advice"]] == [
        None,
        "corrected",
        "removed",
        None,
        None,
        None,
    ]
    # K2 is out, so K3 and K4 are the first two that are left. Neither was sent.
    assert found["ends"] == [
        {"label_id": 1, "slices": [2, 3, 4, 16, 17]},
        {"label_id": 2, "slices": [6, 7, 8, 9]},
    ]
    assert [call.index for call in setup.drawer.calls] == [6]


def test_the_ends_of_a_label_move_in_past_the_slices_called_absent():
    sizes = np.zeros(12, np.int64)
    sizes[2:10] = [5, 9, 9, 1, 9, 9, 9, 3]
    assert corrections.ends_without(sizes, []) == [2, 3, 8, 9]
    assert corrections.ends_without(sizes, [2, 3, 4]) == [5, 6, 8, 9]
    assert corrections.ends_without(sizes, [9]) == [2, 3, 7, 8]
    assert corrections.ends_without(sizes, (index for index in (2, 9, 8))) == [3, 4, 6, 7]
    # A slice in the middle of the label moves nothing, and one beside an end moves one.
    assert corrections.ends_without(sizes, [5, 6]) == [2, 3, 8, 9]
    assert corrections.ends_without(sizes, [3]) == [2, 4, 8, 9]
    # Few slices are left: each is an end once.
    assert corrections.ends_without(sizes, [2, 3, 4, 6, 8, 9]) == [5, 7]
    assert corrections.ends_without(sizes, range(2, 10)) == []
    # The areas belong to the mask and are read again by a later plan.
    assert sizes.tolist() == [0, 0, 5, 9, 9, 1, 9, 9, 9, 3, 0, 0]


def test_a_2d_image_is_corrected_by_a_model_that_reads_2d_images(http, client, monkeypatch):
    service = http.app.state.services
    project = client.post(
        "/api/projects",
        {"name": "Flat", "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Tissue"}]},
    )
    prefix = "/api/projects/" + project["id"]
    stream = io.BytesIO()
    Image.fromarray(np.full((40, 56, 3), 90, np.uint8)).save(stream, format="PNG")
    asset = http.post(
        prefix + "/assets/upload", params={"name": "flat.png"}, content=stream.getvalue()
    )
    assert asset.status_code == 201, asset.text
    mask = np.zeros((40, 56), np.uint8)
    mask[6:30, 8:40] = 1
    service.models.providers["kept"] = SimpleNamespace(
        predict=lambda image, labels, prompt, model: Prediction(mask.copy())
    )
    generator = ModelRecord(
        project_id=project["id"], name="Generator", provider="kept", label_ids=[0, 1]
    )
    with service.store.transaction() as session:
        session.insert(generator)
        current = session.get(Project, project["id"])
        session.update(current.model_copy(update={"defaults": {1: generator.id}}))
    batch = generate(client, prefix, {"baseline_id": generator.id}, limit=1)
    add_checker(service, project["id"])
    volumes_only = add_local(service, project["id"])
    flat = add_local(service, project["id"], "sam2", "SAM 2.1")
    drawer = Drawer()
    monkeypatch.setattr(service.models, "spatial_provider", lambda model: drawer)
    body = {"proposal_ids": batch["proposal_ids"]}
    plain = client.post(prefix + "/generated-masks/check/preview", body)
    # Only the model that reads 2D images is offered for a 2D image.
    assert plain["correctors"] == [{"model_id": flat.id, "name": "SAM 2.1"}]
    refused = http.post(
        prefix + "/generated-masks/check/preview", json=body | {"correct_with": volumes_only.id}
    )
    assert refused.status_code == 422 and refused.json()["detail"] == (
        "MedSAM2 corrects volumes only. Select volumes, or correct with another model."
    )
    case = Case(service.artifacts.array(asset.json()["image_key"]), mask, None)
    box = (10, 12, 25, 35)
    calls, _, _ = scripted(monkeypatch, [redraw(case, 1, None, box), GOOD])
    plan, job = check(client, prefix, batch["proposal_ids"], correct_with=flat.id)
    # A 2D image has no first and last slices: its one picture can be corrected.
    assert (plan["slices"], plan["second"], plan["images"]) == (1, 1, 2)
    result = client.wait(job["id"])
    assert len(calls) == 2 and result["sent"]["images"] == 2
    (call,) = drawer.calls
    assert call.box == [[10, 12], [25, 35]] and call.window is None and call.index is None
    assert (call.provider, call.shape) == ("sam2", (40, 56, 3))
    old, new = service.store.list(Proposal, project["id"])
    expected = np.zeros((40, 56), np.uint8)
    expected[10:26, 12:36] = 1
    assert np.array_equal(service.artifacts.array(new.mask_key), expected)
    assert result["checks"][0]["advice"][0]["correction"] == {
        "outcome": "corrected",
        "reason": "",
        "box": [[10, 12], [25, 35]],
    }
    assert (old.status, new.corrected_from) == ("rejected", old.id)
    # A label called absent on a 2D image has no first and last slices to leave out.
    answers = [ABSENT, {**FLAGGED, "problems": ["not_annotated"]}]
    calls, _, _ = scripted(monkeypatch, answers)
    _, job = check(client, prefix, [new.id], correct_with=flat.id)
    found = client.wait(job["id"])["checks"][0]
    assert len(calls) == 2 and found["ends"] == [] and "correction" not in found
    assert found["advice"][0]["correction"] == {
        "outcome": "kept",
        "reason": corrections.FLAGGED_AGAIN,
        "box": None,
    }


@pytest.mark.parametrize(
    "orientation",
    [
        PlaneOrientation(),
        PlaneOrientation(transpose=True),
        PlaneOrientation(flip_rows=True),
        PlaneOrientation(flip_columns=True),
        PlaneOrientation(transpose=True, flip_rows=True, flip_columns=True),
    ],
)
def test_the_box_of_an_outline_is_whole_source_pixels(orientation):
    source = np.zeros((30, 50), bool)
    source[4:11, 20:41] = True
    shown = orient_plane(source, orientation)
    rows, columns = np.flatnonzero(shown.any(axis=1)), np.flatnonzero(shown.any(axis=0))
    view = MaskSlice(np.zeros((*shown.shape, 1), np.float32), shown, (0, 0, 1, 1), True, "axial")
    # Corners inside the outermost pixels, as (column, row) of the picture shown.
    drawn = Outline(
        points=[
            (columns[0] + 0.4, rows[0] + 0.2),
            (columns[-1] + 0.9, rows[0] + 0.6),
            (columns[-1] + 0.1, rows[-1] + 0.7),
        ]
    )
    assert corrections.prompt_box(view, [drawn], orientation) == (4, 20, 10, 40)
    # Several polygons are one box, and a corner on the picture's edge stays inside it.
    height, width = shown.shape
    far = Outline(points=[(0, 0), (width, 0), (width, height)])
    assert corrections.prompt_box(view, [drawn, far], orientation) == (0, 0, 29, 49)
    # A reviewer's outline that leaves the picture gives a box that stays on it.
    beyond = Outline(points=[(-4.0, -3.0), (width + 5.0, -3.0), (width + 5.0, height + 5.0)])
    assert corrections.prompt_box(view, [beyond], orientation) == (0, 0, 29, 49)
    # An outline that does not span two pixels each way gives no box to prompt with.
    line = Outline(points=[(3.1, 2.0), (3.9, 9.0), (3.5, 5.0)])
    dot = Outline(points=[(3.1, 2.1), (3.9, 2.2), (3.5, 2.9)])
    assert corrections.prompt_box(view, [line], orientation) is None
    assert corrections.prompt_box(view, [dot], orientation) is None
    assert corrections.prompt_box(view, [], orientation) is None


def test_a_drawn_slice_is_pictured_in_place_of_the_stored_one():
    image = np.zeros((20, 24, 6, 1), np.float32)
    mask = np.zeros((20, 24, 6), np.uint8)
    mask[8:12, 10:14, 1:5] = 1
    case = Case(image, mask, None)
    stored = case.view(1, 2)
    assert stored.box == (8, 10, 11, 13) and stored.mask.sum() == 16
    drawn = np.zeros((20, 24), bool)
    drawn[2:10, 12:20] = True
    shown = case.view(1, 2, drawn)
    # The picture covers the label's place in the case and what was drawn.
    assert np.array_equal(shown.mask, drawn) and shown.box == (2, 10, 11, 19)
    assert np.array_equal(shown.image, stored.image)
    assert (shown.volume, shown.layout) == (stored.volume, stored.layout)
    # A slice the label was taken off is pictured where the label is in the case.
    empty = case.view(1, 2, np.zeros((20, 24), bool))
    assert not empty.mask.any() and empty.box == stored.box
    # It is shown between the intensities it is given, and otherwise between its own.
    assert (stored.window, shown.window) == (None, None)
    held = case.view(1, 2, drawn, (-150.0, 250.0))
    assert held.window == (-150.0, 250.0)
    assert mask_review.display_range(held) == (-150.0, 250.0)
    assert mask_review.display_range(shown) != (-150.0, 250.0)
    assert np.array_equal(case.mask, mask) and case.view(1, 2).box == stored.box
    with pytest.raises(DomainError):
        case.view(1, 2, np.zeros((24, 20), bool))


def test_a_corrected_mask_keeps_the_record_of_how_the_checked_one_was_made():
    made = FirstAnnotationRecord(
        method="locate",
        locator_id="vision",
        locator="Locator",
        destination="vision.test",
        sent=[3, 9, 6],
        prompted=[6],
    )
    old = Proposal(
        project_id="project",
        asset_id="asset",
        base_revision=2,
        model_ids=["local"],
        label_ids=[1],
        mask_key="old",
        prompt="Spleen",
        first=made,
    )
    local = ModelRecord(project_id="project", name="Local", provider="medsam2", label_ids=[0])
    new = corrections.successor(old, "new", local.model_copy(update={"id": "local"}))
    # The local model that drew the mask also corrected it: it is named once.
    assert new.model_ids == ["local"] and new.first == made
    assert (new.corrected_from, new.mask_key, new.status) == (old.id, "new", "pending")
    assert new.id != old.id and old.status == "pending"
    assert new.model_dump(exclude={"id", "created_at", "mask_key", "corrected_from"}) == (
        old.model_dump(exclude={"id", "created_at", "mask_key", "corrected_from"})
    )


def test_what_is_kept_of_a_correction_says_one_thing():
    assert SliceCorrection(outcome="corrected", box=[[1, 2], [3, 4]]).reason == ""
    assert SliceCorrection(outcome="removed").box is None
    for wrong in (
        {"outcome": "kept"},
        {"outcome": "corrected", "reason": "why", "box": [[1, 2], [3, 4]]},
        {"outcome": "removed", "reason": "why"},
        {"outcome": "corrected"},
        {"outcome": "kept", "reason": "why", "box": [[1, 2]]},
        {"outcome": "redrawn", "box": [[1, 2], [3, 4]]},
    ):
        with pytest.raises(ValueError):
            SliceCorrection(**wrong)


def test_which_local_models_can_correct():
    def model(provider, **changes):
        return ModelRecord(
            project_id="p", name=provider, provider=provider, label_ids=[0], **changes
        )

    volume = Asset(
        project_id="p",
        name="v",
        kind="volume3d",
        image_key="a" * 64 + ".npy",
        spatial_shape=[4, 4, 4],
        group_id="g",
        split="pool",
    )
    flat = volume.model_copy(update={"kind": "image2d", "spatial_shape": [4, 4]})
    models = [
        model("sam2"),
        model("medsam2"),
        model("nninteractive"),
        model("medsam2", archived=True),
        model("openai-chat-polygons"),
        model("pixel-gaussian"),
        # A fine-tuned version still draws on one slice from a box.
        model("sam2", state_key="b" * 64 + ".json"),
    ]
    able = corrections.able(models)
    assert [m.provider for m in able] == ["sam2", "medsam2", "nninteractive", "sam2"]
    assert [m.name for m in corrections.offered(models, [volume])] == [
        "sam2",
        "medsam2",
        "nninteractive",
        "sam2",
    ]
    assert [m.name for m in corrections.offered(models, [volume, flat])] == ["sam2", "sam2"]
    assert corrections.needed([volume, flat]) == (
        "Correcting flagged slices needs a local model that takes a box on a slice: SAM 2.1. "
        "None is set up in this project for the selected cases."
    )
    with pytest.raises(DomainError, match="corrects volumes only"):
        corrections.chosen(models, models[1].id, [flat])
    assert corrections.chosen(models, models[1].id, [volume]) is models[1]
    with pytest.raises(DomainError, match="takes a box on a slice"):
        corrections.chosen(models, models[3].id, [volume])
