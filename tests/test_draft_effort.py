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

"""What a viewer draft keeps of a person's work, and the time on a mask drawn from nothing.

A draft holds the seconds and the edits its viewer had measured and the proposal its mask
began as. The viewers' own halves are in `test_slicer_correction_time.py`,
`tests/web/ohif-correction-time.mjs` and `tests/qupath/correction_time.groovy`.
"""

import io
import json

import numpy as np
import pytest
from PIL import Image
from test_label_agent import lab  # noqa: F401 - a fixture
from volume_fixture import reference_mask

from monailabel.core.inspection import Correction
from monailabel.core.models import Asset, Proposal, SelectionRequest
from monailabel.server.drafts import MaskDraft
from monailabel.server.selection_pool import pool

COVERAGE = "covered_labels=0&covered_labels=1&covered_labels=2"


class Desk:
    """One annotator's draft slot for a sample, and the masks that go through it."""

    def __init__(self, http, client, seeded, index=0):
        self.http, self.client = http, client
        self.setup, assets = seeded
        self.store = http.app.state.services.store
        self.project = self.setup["project_id"]
        self.asset = assets[index]
        self.base = "/api/assets/" + self.asset["id"]
        self.slot = self.base + "/mask-draft?mode=annotation"
        self.owner = client.get(self.slot)["user_id"]
        self.mask = np.asarray(reference_mask(self.base), dtype=np.uint8)

    def draft(self):
        return self.client.get(self.slot)["draft"]

    def save(self, stated="", version=None, mask=None):
        held = self.draft()
        headers = {
            "X-Draft-Owner": self.owner,
            "X-Draft-Version": version or (held["id"] if held else "new"),
        }
        revision = self.client.get(self.base)["revision"]
        content = (self.mask if mask is None else mask).tobytes()
        return self.http.post(
            f"{self.slot}&base_revision={revision}{stated}", content=content, headers=headers
        )

    def propose(self, base=None):
        """A model's answer for the sample, as a viewer's Update asks for it."""
        job = self.client.post(
            (base or self.base) + "/annotate", {"model_id": self.setup["baseline_id"]}
        )
        return self.client.wait(job["id"])["proposal_id"]

    def submit(self, stated="", base=None):
        revision = self.client.get(base or self.base)["revision"]
        return self.http.post(
            f"{base or self.base}/review-mask?base_revision={revision}&{COVERAGE}{stated}",
            content=self.mask.tobytes(),
        )

    def records(self):
        return self.store.list(Correction, self.project)

    def totals(self):
        return self.client.get(f"/api/projects/{self.project}/corrections")


@pytest.fixture
def desk(http, client, seeded):
    return Desk(http, client, seeded)


def test_a_draft_keeps_the_time_and_the_edits_its_viewer_states(desk):
    saved = desk.save("&active_seconds=75&edits=6")
    assert saved.status_code == 200, saved.text
    assert (saved.json()["active_seconds"], saved.json()["edits"]) == (75, 6)
    # Another session, or another viewer of the same account, reads them with the draft.
    held = desk.draft()
    assert (held["id"], held["active_seconds"], held["edits"]) == (saved.json()["id"], 75, 6)
    (listed,) = desk.client.get(f"/api/projects/{desk.project}/drafts")
    assert (listed["active_seconds"], listed["edits"]) == (75, 6)
    # The next save states where the viewer has got to, and that is what the draft holds.
    desk.mask[:2] = 2
    assert desk.save("&active_seconds=140&edits=9").status_code == 200
    held = desk.draft()
    assert (held["active_seconds"], held["edits"]) == (140, 9)
    # A client that measures nothing, as the page that applies a suggested correction to
    # a draft, states neither number: what the viewer measured stays with the mask.
    desk.mask[:2] = 1
    assert desk.save().status_code == 200
    held = desk.draft()
    assert (held["active_seconds"], held["edits"]) == (140, 9)
    # One number alone replaces only itself.
    assert desk.save("&edits=10").status_code == 200
    assert (desk.draft()["active_seconds"], desk.draft()["edits"]) == (140, 10)


@pytest.mark.parametrize(
    "wrong",
    [
        "active_seconds=-1",
        "active_seconds=604801",
        "active_seconds=1.5",
        "active_seconds=long",
        "edits=-1",
        "edits=1000001",
    ],
)
def test_a_draft_is_refused_with_a_time_or_a_count_no_viewer_can_have_measured(desk, wrong):
    assert desk.save("&active_seconds=20&edits=2").status_code == 200
    before = desk.draft()
    desk.mask[:2] = 2
    assert desk.save("&" + wrong).status_code == 422
    # Nothing of the refused request is kept: neither its numbers nor its mask.
    assert desk.draft() == before
    kept = desk.http.get(f"{desk.base}/drafts/{before['id']}?mode=annotation").content
    assert kept != desk.mask.tobytes()
    # The most a viewer can state is taken.
    assert desk.save("&active_seconds=604800&edits=1000000").status_code == 200


def test_a_draft_from_before_the_numbers_were_kept_holds_none(desk):
    saved = desk.save("&active_seconds=75&edits=6").json()
    # As an earlier release stored it: a record without the two numbers.
    with desk.store.transaction() as session:
        row = session.connection.execute(
            "SELECT data FROM records WHERE kind='MaskDraft' AND id=?", (saved["id"],)
        ).fetchone()
        earlier = json.loads(row[0])
        del earlier["active_seconds"], earlier["edits"]
        session.connection.execute(
            "UPDATE records SET data=? WHERE id=?", (json.dumps(earlier), saved["id"])
        )
    held = desk.draft()
    assert (held["id"], held["active_seconds"], held["edits"]) == (saved["id"], 0, 0)
    # A mask prepared from a generated one is nobody's work yet.
    desk.http.post(f"{desk.base}/drafts/{saved['id']}/discard-draft?mode=annotation")
    prepared = desk.client.post(f"/api/proposals/{desk.propose()}/start-draft")
    assert (prepared["active_seconds"], prepared["edits"], prepared["prepared"]) == (0, 0, True)


def test_a_discarded_draft_takes_its_numbers_with_it(desk):
    saved = desk.save("&active_seconds=75&edits=6").json()
    desk.http.post(f"{desk.base}/drafts/{saved['id']}/discard-draft?mode=annotation")
    assert desk.draft() is None
    # The next draft of the sample starts from what its own viewer states.
    assert desk.save().status_code == 200
    assert (desk.draft()["active_seconds"], desk.draft()["edits"]) == (0, 0)


def test_a_draft_keeps_the_proposal_its_mask_began_as(desk):
    proposal = desk.propose()
    saved = desk.save(f"&proposal_id={proposal}&active_seconds=75&edits=6").json()
    # It is the person's edited copy, not the generated mask itself.
    assert (saved["proposal_id"], saved["prepared"]) == (proposal, False)
    assert desk.draft()["proposal_id"] == proposal
    # A client that states no proposal leaves the one the draft held.
    assert desk.save().json()["proposal_id"] == proposal
    # The submission after a restore names it, and the revision is linked to the model.
    restored = desk.draft()
    desk.mask[:4] = 1
    seconds = restored["active_seconds"] + 20
    stated = f"&proposal_id={restored['proposal_id']}&active_seconds={seconds}&edits=8"
    annotation = desk.submit(stated)
    assert annotation.status_code == 201, annotation.text
    (record,) = desk.records()
    assert (record.proposal_id, record.model_id) == (proposal, desk.setup["baseline_id"])
    assert (record.active_seconds, record.edits) == (95, 8)
    assert record.changes and all(union for _, union in record.changes.values())


def test_a_viewer_that_gave_up_the_model_result_says_so_with_its_next_draft(desk):
    proposal = desk.propose()
    assert desk.save(f"&proposal_id={proposal}").json()["proposal_id"] == proposal
    # Undo took the model's answer away again: the mask began as nothing.
    assert desk.save("&proposal_id=").json()["proposal_id"] is None
    assert desk.draft()["proposal_id"] is None


def test_a_draft_never_names_a_proposal_its_owner_could_not_submit(desk, seeded):
    other = "/api/assets/" + seeded[1][1]["id"]
    elsewhere = desk.propose(other)
    stale = desk.propose()
    desk.client.post(f"/api/proposals/{stale}/reject")
    compared = desk.client.post(
        f"{desk.base}/model-masks", {"model_id": desk.setup["baseline_id"], "base_revision": 0}
    )
    comparison = desk.client.wait(compared["id"])["proposal_id"]
    current = desk.store.get(Proposal, desk.propose())
    private = current.model_copy(update={"id": "private-preview", "editor_owner_id": "colleague"})
    older = current.model_copy(update={"id": "older-revision", "base_revision": 7})
    with desk.store.transaction() as session:
        session.insert(private)
        session.insert(older)
    unusable = (elsewhere, stale, comparison, private.id, older.id, "no-such-proposal", "x" * 64)
    for index, refused in enumerate(unusable):
        # The link is left out. The person's mask is saved all the same.
        desk.mask[:2] = 1 + index % 2
        saved = desk.save(f"&proposal_id={refused}&active_seconds=30&edits=1")
        assert saved.status_code == 200, (refused, saved.text)
        held = desk.draft()
        assert held["proposal_id"] is None and held["active_seconds"] == 30, refused
        kept = desk.http.get(f"{desk.base}/drafts/{held['id']}?mode=annotation").content
        assert kept == desk.mask.tobytes()
    # Nor does such a request replace a link by one that does not stand.
    assert desk.save(f"&proposal_id={current.id}").json()["proposal_id"] == current.id
    assert desk.save(f"&proposal_id={elsewhere}").json()["proposal_id"] is None
    # An identifier of no possible proposal is a malformed request.
    assert desk.save("&proposal_id=" + "x" * 65).status_code == 422
    # The proposals themselves are as they were.
    assert desk.store.get(Proposal, elsewhere).status == "pending"
    assert desk.store.get(Proposal, private.id).editor_owner_id == "colleague"


def test_the_owner_of_a_refinement_preview_keeps_its_link_and_a_colleague_cannot_take_it(
    desk, http, client
):
    current = desk.store.get(Proposal, desk.propose())
    own = current.model_copy(update={"id": "own-preview", "editor_owner_id": desk.owner})
    with desk.store.transaction() as session:
        session.insert(own)
    assert desk.save("&proposal_id=own-preview").json()["proposal_id"] == "own-preview"
    creds = {"username": "colleague", "password": "test-password-1234"}
    user = client.post("/api/auth/users", creds)
    client.request(
        "PUT",
        f"/api/projects/{desk.project}/members",
        {"user_id": user["id"], "roles": ["annotator"]},
    )
    client.post("/api/auth/login", creds)
    theirs = Desk(http, client, (desk.setup, [desk.asset]))
    assert theirs.owner == user["id"] and theirs.draft() is None
    saved = theirs.save("&proposal_id=own-preview")
    assert saved.status_code == 200 and saved.json()["proposal_id"] is None
    # The draft slot is a person's own: the colleague never reads the first one's link.
    with desk.store.reading() as session:
        links = {d.user_id: d.proposal_id for d in session.list(MaskDraft, desk.project)}
    assert links == {desk.owner: "own-preview", user["id"]: None}


def test_time_on_a_mask_drawn_from_nothing_is_kept_and_no_model_is_charged_with_it(desk):
    annotation = desk.submit("&active_seconds=300&edits=12")
    assert annotation.status_code == 201, annotation.text
    (record,) = desk.records()
    assert (record.annotation_id, record.active_seconds, record.edits) == (
        annotation.json()["id"],
        300,
        12,
    )
    # No model made any of it: no model, no proposal and no changed share.
    assert (record.model_id, record.proposal_id, record.changes) == (None, None, {})
    assert desk.totals()["cases"] == 0
    desk.client.post(f"/api/annotations/{record.annotation_id}/decision", {"verdict": "accepted"})
    data = desk.totals()
    # It is time at work on an accepted mask, and nothing more.
    assert (data["cases"], data["active_seconds"], data["edits"]) == (1, 300, 12)
    assert data["models"] == [] and data["priorities"] == []


@pytest.mark.parametrize("stated", ["&active_seconds=300", "&edits=12"])
def test_either_number_alone_is_enough_to_keep_the_work(desk, stated):
    assert desk.submit(stated).status_code == 201
    (record,) = desk.records()
    assert (record.active_seconds, record.edits) == ((300, 0) if "seconds" in stated else (0, 12))


def test_a_plain_submission_that_measured_nothing_writes_no_record(desk):
    assert desk.submit().status_code == 201
    assert desk.submit("&active_seconds=0&edits=0").status_code == 201
    assert desk.records() == []


def test_a_region_of_an_image_keeps_no_time(desk):
    pixels = io.BytesIO()
    Image.fromarray(np.zeros((12, 16, 3), dtype=np.uint8)).save(pixels, format="PNG")
    image = desk.http.post(
        f"/api/projects/{desk.project}/assets/upload",
        params={"name": "sample.png", "group_id": "slide"},
        content=pixels.getvalue(),
    ).json()
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[3:6, 4:7] = 1
    body = {
        "base_revision": 0,
        "covered_labels": [0, 1, 2],
        "mask": mask.tolist(),
        "active_seconds": 40,
        "edits": 3,
        "regions": [{"x": 2, "y": 2, "width": 8, "height": 8}],
    }
    saved = desk.http.post(f"/api/assets/{image['id']}/review", json=body)
    assert saved.status_code == 201, saved.text
    # Regions are submitted and reviewed on their own, and their time is not kept.
    assert desk.records() == []


def test_a_reviewer_who_corrects_a_hand_drawn_mask_adds_to_its_time(desk):
    first = desk.submit("&active_seconds=300&edits=12").json()
    desk.mask[:4] = 2
    accepted = desk.http.post(
        desk.base + "/review-complete",
        content=desk.mask.tobytes(),
        headers={
            "X-MONAILABEL-REVIEW": json.dumps(
                {"base_revision": 1, "covered_labels": [0, 1, 2], "active_seconds": 20, "edits": 2}
            )
        },
    )
    assert accepted.status_code == 201 and accepted.json()["id"] != first["id"]
    data = desk.totals()
    assert (data["cases"], data["active_seconds"], data["edits"]) == (1, 320, 14)
    assert data["models"] == []
    assert len(desk.records()) == 2
    for record in desk.records():
        assert (record.model_id, record.proposal_id, record.changes) == (None, None, {})


def test_cost_ranking_times_only_masks_that_began_as_a_model_proposal(desk, http, client, seeded):
    drawn = desk.submit("&active_seconds=300&edits=12").json()
    client.post(f"/api/annotations/{drawn['id']}/decision", {"verdict": "accepted"})
    other = Desk(http, client, seeded, index=1)
    proposal = other.propose()
    other.mask = np.frombuffer(
        http.get(f"/api/proposals/{proposal}/mask.bin").content, dtype=np.uint8
    ).copy()
    other.mask[:4] = 1
    corrected = other.submit(f"&proposal_id={proposal}&active_seconds=45&edits=3").json()
    client.post(f"/api/annotations/{corrected['id']}/decision", {"verdict": "accepted"})

    def timed(**options):
        with desk.store.reading() as session:
            found = pool(session, desk.project, SelectionRequest(strategy="cost", **options))
        return [(asset.id, seconds) for asset, seconds in found.timings]

    # What a person needs to correct a model's mask is not learned from a mask drawn by hand.
    assert timed() == [(other.asset["id"], 45)]
    assert timed(label_ids=[1]) == [(other.asset["id"], 45)]
    assert desk.totals()["active_seconds"] == 345
    assert desk.store.get(Asset, desk.asset["id"]).annotation_id == drawn["id"]


def test_new_label_lists_a_hand_drawn_case_with_its_time_and_no_model(lab):  # noqa: F811
    made = lab(volumes=10)
    made.start()
    _, training = made.places()
    drawn = made.accept(training[0], active_seconds=300, edits=12)
    made.accept(training[1])
    cases = {case["asset_id"]: case for case in made.record()["corrections"]}
    listed = cases[training[0]]
    assert (listed["seconds"], listed["edits"]) == (300, 12)
    # Nothing says that a model's mask was corrected.
    assert (listed["first_model"], listed["changed"]) == (None, None)
    assert (cases[training[1]]["seconds"], cases[training[1]]["edits"]) == (None, None)
    (record,) = made.store.list(Correction, made.pid)
    assert (record.annotation_id, record.model_id) == (drawn["id"], None)
