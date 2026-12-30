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

"""New label takes one label from its first masks to a local model, one confirmed step at a time."""

import gzip
import io
import json
import time
from datetime import UTC, datetime
from threading import Event
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pytest
from chat_fixture import request_tool
from PIL import Image
from pydantic import ValidationError

from monailabel.core.errors import Cancelled
from monailabel.core.evaluation import EvaluationReservation, ModelSplit
from monailabel.core.label_agent import (
    AUTO_REVIEWER,
    AutoAcceptance,
    CaseDice,
    CheckOutcome,
    LabelComparison,
    LabelCourse,
    LabelStepRequest,
    LabelWork,
    StepTaken,
)
from monailabel.core.label_work import Outline, SliceAdvice, Unanswered
from monailabel.core.models import (
    TERMINAL_STATUSES,
    Annotation,
    Asset,
    CaseComparison,
    Evaluation,
    Job,
    Learner,
    ModelMetrics,
    ModelRecord,
    Project,
    Promotion,
    Proposal,
    ReviewDecision,
    SlideInfo,
    SlideLevel,
    Snapshot,
    Split,
)
from monailabel.core.ports import Prediction
from monailabel.core.video import VideoAsset
from monailabel.server import first_annotation, mask_checks, mask_corrections
from monailabel.server.access import LABEL_AGENT
from monailabel.server.data import nifti_bytes
from monailabel.server.hosted_use import HostedLedger
from monailabel.server.jobs import Outcome
from monailabel.server.label_agent import (
    AUTO_MANAGER_GONE,
    AUTO_NEEDS_PERSON,
    CHECK_LEFT_OUT,
    CONFIRM_AUTO_ACCEPT,
    MASK_CHANGED,
    NEEDS_MODALITY,
    NO_HOSTED,
    NO_SEGMENTER,
    NO_VOLUMES,
    NOTHING_LEAVES,
    PLAN_CHANGED,
    PROJECT_CHANGED,
    SETTINGS_CHANGED,
    SLIDES_AND_VIDEO,
    TRAINING_STAYS,
    VOLUMES_ONLY,
    auto_accept_refusal,
    looked_at,
    outcome_of,
    record_id,
)
from monailabel.server.label_agent_api import router
from monailabel.server.label_training import LONGER

pytest.importorskip("monailabel.monai")
pytestmark = pytest.mark.filterwarnings(
    "ignore:The cuda.cudart module is deprecated.*:FutureWarning"
)

PASSWORD = "test-password-1234"
SHAPE = (16, 16, 16)
# The smallest U-Net that trains: the tests are about the steps, not about the network.
TINY = {"patch_size": 16, "channels": [4, 8, 16, 32], "epochs": 1, "steps_per_epoch": 1}
SPLEEN, LESION = 1, 2


# The slices that hold the label, and the first and last two of them.
SLICES = list(range(4, 12))
ENDS = [4, 5, 10, 11]


def scan(number):
    """A volume whose label is a bright box, seven voxels thick along the first axis.

    Each has its own brightness: two cases with the same image would be one patient. One
    corner voxel of every slice holds the slice's number, for the stand-ins to read.
    """
    image = np.zeros(SHAPE, np.float32)
    image[0, 0, :] = np.arange(SHAPE[2])
    start = 3 + number % 3
    image[start : start + 7, 4:12, 4:12] = 1000 + 10 * number
    return image


def number_of(values):
    """Which volume a picture with source intensities is of. -1 without the bright box."""
    return int(round((float(values.max()) - 1000) / 10)) if values.max() > 500 else -1


class Reader:
    """Stands in for the hosted vision model, behind the counters that the server keeps.

    It answers from the picture it is shown: where the bright box is, and whether a mask
    covers exactly that box.
    """

    def __init__(self):
        self.located = 0
        # The volume and slice of every picture of a mask that it was shown.
        self.looks: list[tuple[int, int]] = []
        # By volume and slice: "pass", "flag", "unsure", "silent", "down", or a function
        # that is called before the honest answer is given.
        self.script: dict[tuple[int, int], object] = {}

    def locate(self, picture, label, prompt, model, *, layout="", traced=False):
        self.located += 1
        found = picture[..., 0] > 0.5
        if not found.any():
            return first_annotation.SliceLocation(status="not_found")
        rows, columns = np.flatnonzero(found.any(axis=1)), np.flatnonzero(found.any(axis=0))
        return first_annotation.SliceLocation(
            status="found",
            box=(int(rows[0]), int(columns[0]), int(rows[-1]), int(columns[-1])),
            tight=True,
        )

    def review(self, view, label, prompt, model):
        values = view.image[..., 0]
        marks = values[(values > 0) & (values < 500)]
        place = number_of(values), int(marks.max()) if marks.size else 0
        self.looks.append(place)
        act = self.script.get(place)
        if callable(act):
            act = act()
        if act in {"silent", "down"}:
            raise Unanswered("The vision model's service did not answer.", lasting=act == "down")
        if act == "unsure":
            return SliceAdvice(verdict="cannot_tell")
        label = values > 500
        if act == "pass" or (act != "flag" and np.array_equal(view.mask, label)):
            return SliceAdvice(verdict="looks_right", visible=True)
        if not label.any():
            return SliceAdvice(verdict="needs_correction", issues=["absent_here"], visible=False)
        rows, columns = np.flatnonzero(label.any(axis=1)), np.flatnonzero(label.any(axis=0))
        left, right = columns[0] + 0.25, columns[-1] + 0.75
        top, bottom = rows[0] + 0.25, rows[-1] + 0.75
        corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
        return SliceAdvice(
            verdict="needs_correction",
            issues=["shifted"],
            visible=True,
            # A scripted flag comes without a drawing, so nothing can correct it.
            corrected_outline=[] if act == "flag" else [Outline(points=corners)],
        )


class Drawer:
    """Stands in for the local model that draws from a box: it draws the bright box."""

    def __init__(self, made):
        self.made = made
        self.calls: list[tuple[str, int | None, bool]] = []

    def predict_prompted(self, image, label_id, model, spatial, plane, full_volume, progress):
        self.calls.append((model.provider, plane.index if plane else None, full_volume))
        progress(1.0)
        mask = box(image[..., 0]) * np.uint8(label_id)
        # Only a whole mask can come out wrong: a single slice is drawn again right.
        return Prediction(self.made.spoil(mask, image) if full_volume else mask)


def box(values, moved=0):
    """The bright box of a volume, moved along its thickness: a move of k scores (7 - k) / 7."""
    found = values > (values.min() + values.max()) / 2
    return np.roll(found, moved, axis=0).astype(np.uint8)


class Lab:
    """A project of small volumes, each its own patient, and stand-ins for its models."""

    def __init__(self, client, http, monkeypatch, *, volumes=10, labels=("Spleen", "Lesion X")):
        self.client, self.http = client, http
        self.service = http.app.state.services
        self.store = self.service.store
        project = client.post(
            "/api/projects",
            {
                "name": "New label",
                "labels": [
                    {"id": 0, "name": "Background"},
                    *({"id": i, "name": name} for i, name in enumerate(labels, 1)),
                ],
            },
        )
        self.pid = project["id"]
        self.prefix = "/api/projects/" + self.pid
        # How far each model's box lies from the label, by model or by recipe.
        self.shift: dict[str, int] = {}
        # By volume: how far a trained version's box lies from the label on that case alone.
        self.off: dict[int, int] = {}
        # How many of the next masks have a hole in them, which the shape check flags.
        self.flaws = 0
        # By volume: the slices on which its generated masks lie one row off the label.
        self.wrong: dict[int, list[int]] = {}
        # The volumes whose generated masks have a hole in them.
        self.holed: set[int] = set()
        self.predicted: list[str] = []
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(self.service.models, "predict", self.predict)
        self.specialist = ModelRecord(
            project_id=self.pid, name="VISTA3D", provider="vista3d", read_only=True, label_ids=[0]
        )
        with self.store.transaction() as session:
            session.insert(self.specialist)
        self.assets: list[dict] = []
        self.add(volumes)

    def predict(self, project, model, image, prompt="", affine=None):
        label = next(i for i in model.label_ids if i)
        moved = self.shift.get(model.id, self.shift.get(model.provider, 0))
        if model.learner_id:
            moved = self.off.get(number_of(image[..., 0]), moved)
        self.predicted.append(model.id)
        mask = box(image[..., 0], moved) * label
        if self.flaws or number_of(image[..., 0]) in self.holed:
            self.flaws = max(0, self.flaws - 1)
            mask[tuple(np.argwhere(mask).mean(axis=0).astype(int))] = 0
        return self.spoil(mask, image)

    def spoil(self, mask, image):
        for index in self.wrong.get(number_of(image[..., 0]), []):
            mask[:, :, index] = np.roll(mask[:, :, index], 1, axis=0)
        return mask

    def add(self, count, **params):
        added = []
        for number in range(len(self.assets), len(self.assets) + count):
            content = gzip.compress(nib.Nifti1Image(scan(number), np.eye(4)).to_bytes())
            response = self.http.post(
                self.prefix + "/assets/upload",
                params={"name": f"scan-{number:02}.nii.gz", "group_id": f"patient-{number:02}"}
                | params,
                content=content,
            )
            assert response.status_code == 201, response.text
            added.append(response.json())
        self.assets += added
        return added

    def hosted(self, name="Astra"):
        """A hosted vision model that is set up. No test here lets it be called."""
        model = ModelRecord(
            project_id=self.pid,
            name=name,
            provider="openai-chat-polygons",
            label_ids=[0],
            config={"url": "https://vision.test/v1/chat/completions", "model": "astra-1"},
        )
        with self.store.transaction() as session:
            session.insert(model)
        return model

    def stand_ins(self, local=True):
        """A hosted vision model and the local model that draws from a box, as stand-ins.

        The hosted one sits behind the server's own counters, so what it is shown is
        counted as a real request would be.
        """
        self.astra = self.hosted()
        self.reader, self.drawer = Reader(), Drawer(self)
        models = self.service.models
        self.monkeypatch.setattr(models.locators[self.astra.provider], "inner", self.reader)
        self.monkeypatch.setattr(models.reviewers[self.astra.provider], "inner", self.reader)
        self.monkeypatch.setattr(models, "spatial_provider", lambda model: self.drawer)
        if local:
            self.add_local()
        return self.reader

    def add_local(self):
        """The project's own entry for MedSAM2, as preloading inserts it."""
        self.local = ModelRecord(
            project_id=self.pid,
            name="MedSAM2",
            provider="medsam2",
            label_ids=[0],
            preset="medsam2",
            read_only=True,
        )
        with self.store.transaction() as session:
            session.insert(self.local)
        return self.local

    def number(self, asset_id):
        return next(n for n, asset in enumerate(self.assets) if asset["id"] == asset_id)

    def me(self):
        return self.client.get("/api/auth/me")

    def agent(self, label=SPLEEN):
        return f"{self.prefix}/labels/{label}/agent"

    def status(self, label=SPLEEN):
        return self.client.get(self.agent(label))

    def record(self, label=SPLEEN):
        return self.client.get(self.agent(label) + "/record")

    def settings(self, label=SPLEEN, **changes):
        version = self.status(label)["settings"]["version"]
        return self.client.request(
            "PUT", self.agent(label) + "/settings", {"base_version": version, **changes}
        )

    def refuse_settings(self, label=SPLEEN, **changes):
        changes.setdefault("base_version", self.status(label)["settings"]["version"])
        response = self.http.put(self.agent(label) + "/settings", json=changes)
        return response.status_code, response.json()["detail"]

    def preview(self, action, label=SPLEEN, **request):
        return self.client.post(self.agent(label) + "/preview", {"action": action, **request})

    def body(self, plan, **request):
        return {
            "request": {"action": plan["action"], **request},
            "fingerprint": plan["fingerprint"],
            "project_version": plan["project_version"],
        }

    def confirm(self, plan, label=SPLEEN, **request):
        """Run a previewed step and wait for the job it started.

        Remote processing is confirmed where the preview says that images leave.
        """
        body = self.body(plan, **request) | ({"allow_remote": True} if plan["remote"] else {})
        run = self.client.post(self.agent(label) + "/run", body)
        if run["job_id"]:
            self.client.wait(run["job_id"])
        return run

    def finished(self, plan, label=SPLEEN, **request):
        """Run a previewed step whose job may fail, and return the job as it ended."""
        body = self.body(plan, **request) | {"allow_remote": True}
        run = self.client.post(self.agent(label) + "/run", body)
        deadline = time.monotonic() + 60
        while (job := self.store.get(Job, run["job_id"])).status not in TERMINAL_STATUSES:
            assert time.monotonic() < deadline, job
            time.sleep(0.02)
        return job

    def logs(self, job_id):
        return [e["message"] for e in self.client.get(f"/api/jobs/{job_id}/logs")["entries"]]

    def run(self, action, label=SPLEEN, **request):
        plan = self.preview(action, label, **request)
        return plan, self.confirm(plan, label, **request)

    def refused(self, plan, label=SPLEEN, **changes):
        """The status and sentence with which a run of this preview is refused."""
        response = self.http.post(self.agent(label) + "/run", json=self.body(plan) | changes)
        return response.status_code, response.json()["detail"]

    def start(self, label=SPLEEN, **settings):
        """Start New label with thresholds that a handful of cases reach.

        A manager confirms each step here, as with "Go on by itself" turned off. The
        tests of New label going on by itself are in `test_label_course.py`.
        """
        defaults = {
            "recipe_settings": TINY,
            "train_at": 4,
            "min_held_out": 2,
            "continues": False,
        }
        self.settings(label, **defaults | settings)
        self.run("start", label)
        return self.status(label)

    def truth(self, asset_id, moved=0):
        asset = self.store.get(Asset, asset_id)
        return box(self.service.artifacts.array(asset.image_key)[..., 0], moved)

    def submit(self, asset_id, label=SPLEEN, *, proposal_id=None, moved=0, **effort):
        """A person submits a mask of the label: drawn by hand, or a generated one corrected."""
        asset = self.store.get(Asset, asset_id)
        body = {
            "base_revision": asset.revision,
            "covered_labels": [0, label],
            "mask": (self.truth(asset_id, moved) * label).tolist(),
            **effort,
        }
        if proposal_id:
            body["proposal_id"] = proposal_id
        return self.client.post(f"/api/assets/{asset_id}/review", body)

    def accept(self, asset_id, label=SPLEEN, **how):
        annotation = self.submit(asset_id, label, **how)
        self.client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})
        return annotation

    def split(self, label=SPLEEN):
        learner_id = self.status(label)["learner"]["id"]
        return self.store.get(ModelSplit, learner_id)

    def places(self, label=SPLEEN):
        """The cases that are held out and the cases that train, in import order."""
        held = set(self.status(label)["held_out_assets"])
        return (
            [a["id"] for a in self.assets if a["id"] in held],
            [a["id"] for a in self.assets if a["id"] not in held],
        )

    def versions(self, label=SPLEEN):
        learner_id = self.status(label)["learner"]["id"]
        return [m for m in self.store.list(ModelRecord, self.pid) if m.learner_id == learner_id]

    def sent(self):
        with self.store.reading() as session:
            return HostedLedger.of(session, self.pid)

    def step(self, action, label=SPLEEN):
        return next(s for s in self.status(label)["steps"] if s["action"] == action)

    def rewrite(self, kind, identifier, change):
        """Change a stored row in place, as another release or another write left it."""
        name = kind.__name__
        with self.store.transaction() as session:
            (stored,) = session.connection.execute(
                "SELECT data FROM records WHERE kind=? AND id=?", (name, identifier)
            ).fetchone()
            data = json.loads(stored)
            change(data)
            session.connection.execute(
                "UPDATE records SET data=? WHERE kind=? AND id=?",
                (json.dumps(data), name, identifier),
            )


@pytest.fixture
def lab(client, http, monkeypatch):
    def create(**options):
        return Lab(client, http, monkeypatch, **options)

    return create


def sign_in(http, username):
    response = http.post("/api/auth/login", json={"username": username, "password": PASSWORD})
    assert response.status_code == 200


def test_every_route_is_a_managers_whatever_its_method(http, client, lab):
    made = lab(volumes=2)
    routes = sorted((method, route.path) for route in router.routes for method in route.methods)
    assert routes == [
        ("DELETE", LABEL_AGENT),
        ("GET", LABEL_AGENT),
        ("GET", LABEL_AGENT + "/cases"),
        ("GET", LABEL_AGENT + "/record"),
        ("POST", LABEL_AGENT + "/preview"),
        ("POST", LABEL_AGENT + "/resume"),
        ("POST", LABEL_AGENT + "/run"),
        ("POST", LABEL_AGENT + "/stop"),
        ("PUT", LABEL_AGENT + "/settings"),
    ]
    other = client.post(
        "/api/projects",
        {"name": "Other", "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Liver"}]},
    )
    for name, roles, project in (
        ("annotator", ["annotator"], made.pid),
        ("reviewer", ["reviewer"], made.pid),
        ("both", ["annotator", "reviewer"], made.pid),
        ("manager", ["manager"], made.pid),
        ("elsewhere", ["manager"], other["id"]),
    ):
        user = client.post("/api/auth/users", {"username": name, "password": PASSWORD})
        client.request(
            "PUT", f"/api/projects/{project}/members", {"user_id": user["id"], "roles": roles}
        )

    def answers():
        return [
            http.request(
                method, path.format(project_id=made.pid, label_id=SPLEEN), json={}
            ).status_code
            for method, path in routes
        ]

    before = made.store.change_version(made.pid)
    # Reading a label's status is refused too: it lists held-out cases and model scores.
    for name in ("annotator", "reviewer", "both", "elsewhere"):
        sign_in(http, name)
        assert answers() == [403] * len(routes), name
    http.post("/api/auth/logout")
    assert answers() == [401] * len(routes)
    assert made.store.change_version(made.pid) == before
    sign_in(http, "manager")
    # A manager gets through to the routes: the reads answer, the empty bodies are refused.
    assert answers() == [200 if method == "GET" else 422 for method, _ in routes]
    assert made.status()["step"] == "start"
    assert made.settings(train_at=6)["train_at"] == 6
    assert made.preview("start")["blocker"] is None
    # A comparison is a manager's to stop, like the training it scores.
    release = Event()

    def hold(context):
        assert release.wait(30)
        return Outcome({})

    job = made.service.jobs.submit("label_compare", made.pid, {"label_id": SPLEEN}, hold)
    try:
        sign_in(http, "both")
        assert http.post(f"/api/jobs/{job.id}/cancel").status_code == 403
        sign_in(http, "manager")
        assert http.post(f"/api/jobs/{job.id}/cancel").status_code == 200
    finally:
        release.set()
    # A label the project does not have, and its background, are not found.
    for label in (0, 7):
        assert http.get(made.agent(label)).status_code == 404
        assert http.get(made.agent(label) + "/record").status_code == 404
    assert http.get(made.agent("x")).status_code == 422


def test_chat_says_where_a_label_stands_and_starts_nothing(http, client, lab):
    made = lab(volumes=6)
    store = made.store
    made.start()
    nothing = "Nothing was started or approved."

    def ask(target=None):
        arguments = {"task": "label"} | ({"target": target} if target else {})
        response = request_tool(http, made.pid, "Open New label.", "plan_agent", **arguments)
        return response, arguments

    def kept():
        return (
            store.list(Job, made.pid),
            store.list(LabelWork, made.pid),
            store.list(Learner, made.pid),
            store.list(Proposal, made.pid),
        )

    before = kept()
    response, arguments = ask("spleen")
    reply = response.json()
    status = made.status()
    assert status["step"] == "first"
    # The label's route, its next step and what that step would do, in the agent's words.
    assert reply["message"] == (
        f'New label for "Spleen". {status["route_sentence"]} {status["sentence"]} '
        f"Preview and confirm the step in the workspace. {nothing}"
    )
    assert reply["data"]["agent"] == arguments
    assert reply["data"]["label"] == {
        "label_id": SPLEEN,
        "name": "Spleen",
        "route": "known",
        "step": "first",
        "sentence": status["sentence"],
    }
    assert not reply.get("job_id") and kept() == before
    # A label that goes on by itself: what it does or waits for, and that it needs no
    # confirmation. The reply itself takes no step.
    made.settings(continues=True)
    before = kept()
    reply = ask("spleen")[0].json()
    assert reply["message"] == (
        f'New label for "Spleen". {status["route_sentence"]} {status["sentence"]} It goes on '
        "by itself, under owner’s confirmation. Follow it under Agents in the workspace, where "
        f"its switch turns that off. {nothing}"
    )
    assert reply["data"]["label"]["continues"] is True and kept() == before
    # One that is not started yet goes on once a manager confirms Start.
    reply = ask("lesion x")[0].json()
    assert reply["message"].endswith(
        "Confirm Start in the workspace. After that New label goes on by itself. " + nothing
    )
    assert "continues" not in reply["data"]["label"] and kept() == before
    # A name that is no label of the project is one to add: the dialog opens on its name.
    response, arguments = ask("pancreas")
    reply = response.json()
    assert reply["message"] == (
        '"pancreas" is not a label of this project. Add it under New label in the '
        f"workspace. {nothing}"
    )
    assert reply["data"]["agent"] == arguments and "label" not in reply["data"]
    choose = f"Choose or add the label under New label in the workspace. {nothing}"
    response, arguments = ask()
    assert response.json()["message"] == choose
    assert kept() == before
    # Background is no label to work on or to add, and the tool is a manager's like the routes.
    reply = ask("background")[0].json()
    assert "label" not in reply["data"] and reply["message"] == choose
    assert kept() == before
    user = client.post("/api/auth/users", {"username": "annotator", "password": PASSWORD})
    client.request("PUT", made.prefix + "/members", {"user_id": user["id"], "roles": ["annotator"]})
    sign_in(http, "annotator")
    response, _ = ask("spleen")
    assert response.status_code == 403 and kept() == before


def test_a_label_added_by_name_stands_at_its_start(lab):
    # As after an import of images alone: volumes, and no label but Background.
    made = lab(volumes=2, labels=())
    project = made.client.get(made.prefix)
    assert [label["id"] for label in project["labels"]] == [0]
    saved = made.http.post(
        made.prefix + "/labels",
        json={"name": "pancreas tail", "base_version": project["version"]},
    )
    assert saved.status_code == 201, saved.text
    added = saved.json()["labels"][-1]
    assert (added["id"], added["name"]) == (1, "Pancreas tail")
    # Adding it started nothing: New label reads where it stands and proposes the start.
    status = made.status(added["id"])
    assert (status["route"], status["step"]) == ("unknown", "start")
    assert '"Pancreas tail"' in status["route_sentence"]
    assert [step["action"] for step in status["steps"] if step["proposed"]] == ["start"]
    assert not made.store.list(LabelWork, made.pid) and not made.store.list(Job, made.pid)


def test_the_route_names_the_models_that_make_the_first_annotations(lab):
    made = lab(volumes=2, labels=("Spleen", "Lesion X", "Left kidny"))
    known = made.status(SPLEEN)
    assert (known["route"], known["override"]) == ("known", False)
    assert known["specialist"] == {"id": made.specialist.id, "name": "VISTA3D"}
    assert known["route_sentence"] == (
        'VISTA3D supports "Spleen" and makes its first annotations on this server.'
    )
    unknown = made.status(LESION)
    assert (unknown["route"], unknown["specialist"], unknown["hosted"]) == ("unknown", None, None)
    assert unknown["suggestions"] == [] and unknown["notes"] == []
    assert unknown["route_sentence"] == (
        'No local specialist model in this project supports "Lesion X", and no hosted vision '
        "model is set up to help with its first annotations."
    )
    # A name that is nearly one the specialist knows is not guessed at: it is suggested.
    close = made.status(3)
    assert close["route"] == "unknown"
    assert close["suggestions"] == ["left kidney", "left kidney cyst", "left hip"]
    assert close["notes"] == [
        "The closest names a local specialist model supports: left kidney, left kidney cyst, "
        "left hip. A label with one of these names would use the specialist."
    ]
    # A local model trained for the label is no specialist: only a model that supports the
    # label by its anatomy makes it known.
    with made.store.transaction() as session:
        session.insert(
            ModelRecord(
                project_id=made.pid, name="Lesion net", provider="monai-unet", label_ids=[0, LESION]
            )
        )
    assert made.status(LESION)["route"] == "unknown"
    astra = made.hosted()
    unknown = made.status(LESION)
    assert unknown["hosted"] == {"id": astra.id, "name": "Astra"}
    assert unknown["route_sentence"] == (
        'No local specialist model in this project supports "Lesion X", so Astra helps make '
        "its first annotations, which sends images to vision.test."
    )
    assert made.status(SPLEEN)["route_sentence"] == known["route_sentence"]
    # The override leaves the specialist out, and says so.
    assert made.settings(SPLEEN, treat_as_new=True)["treat_as_new"] is True
    overridden = made.status(SPLEEN)
    assert (overridden["route"], overridden["override"]) == ("override", True)
    assert overridden["specialist"]["name"] == "VISTA3D"
    assert overridden["route_sentence"] == (
        '"Spleen" is treated as a new label, so VISTA3D is left out and Astra helps make its '
        "first annotations, which sends images to vision.test."
    )
    # Where no specialist supports the label there is nothing to override.
    made.settings(LESION, treat_as_new=True)
    assert (made.status(LESION)["route"], made.status(LESION)["override"]) == ("unknown", False)
    # A specialist that was archived supports nothing.
    made.settings(SPLEEN, treat_as_new=False)
    with made.store.transaction() as session:
        session.update(made.specialist.model_copy(update={"archived": True}))
    assert made.status(SPLEEN)["route"] == "unknown"


def test_only_volumes_are_taken(http, client, lab):
    made = lab(volumes=0)

    def refusal(sentence):
        status = made.status()
        assert (status["step"], status["refusal"], status["sentence"]) == (
            "unsupported",
            sentence,
            sentence,
        )
        assert status["steps"] == []
        for action in ("start", "first", "train", "compare"):
            response = http.post(made.agent() + "/preview", json={"action": action})
            assert (response.status_code, response.json()["detail"]) == (422, sentence)

    refusal(NO_VOLUMES)
    stream = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(stream, format="PNG")
    flat = http.post(
        made.prefix + "/assets/upload", params={"name": "flat.png"}, content=stream.getvalue()
    ).json()
    refusal(VOLUMES_ONLY)
    assert VOLUMES_ONLY == "New label works on volumes. Ordinary 2D images are not part of it yet."
    with made.store.transaction() as session:
        video = VideoAsset(
            project_id=made.pid,
            name="clip.mp4",
            group_id="clip",
            split=Split.POOL,
            source_key="0" * 64 + ".bin",
            metadata_key="1" * 64 + ".json",
            width=8,
            height=8,
            frames=2,
            duration=1.0,
        )
        session.insert(video)
    refusal(SLIDES_AND_VIDEO)
    assert SLIDES_AND_VIDEO == "Whole slides and video are not part of New label yet."
    with made.store.transaction() as session:
        session.connection.execute(
            "DELETE FROM records WHERE kind='VideoAsset' AND id=?", (video.id,)
        )
        slide = session.get(Asset, flat["id"])
        session.update(
            slide.model_copy(update={"slide": SlideInfo(levels=[SlideLevel(width=8, height=8)])})
        )
    refusal(SLIDES_AND_VIDEO)
    assert made.store.list(Learner, made.pid) == []
    # Beside volumes, the other kinds are left out and the label goes on.
    made.add(2)
    status = made.status()
    assert (status["step"], status["refusal"]) == ("start", None)
    assert status["notes"] == [
        "Whole slides, video and ordinary 2D images of this project are left out (1). New label "
        "works on volumes."
    ]
    assert status["groups"]["total"] == 2 and status["cases"]["waiting"]["total"] == 2
    # A U-Net reads one image layout. The preview says what creating its setup would say,
    # and a run creates nothing.
    plan = made.preview("start")
    layouts = "Use a separate project for each image dimension/channel layout."
    assert plan["blocker"] == layouts and made.refused(plan) == (422, layouts)
    assert made.store.list(Learner, made.pid) == []


def test_start_creates_the_training_setup_and_places_every_patient_group_first(lab):
    made = lab(volumes=12)
    store = made.store
    # Two evaluation-only cases: one reserved for an evaluation set, one imported as one.
    reserved = made.assets[0]
    with store.transaction() as session:
        session.insert(
            EvaluationReservation(project_id=made.pid, group_id=reserved["group_id"], image_keys=[])
        )
    (independent,) = made.add(1, split="validation")
    before = made.status()
    assert (before["step"], before["learner"], before["held_out_assets"]) == ("start", None, [])
    assert before["sentence"] == (
        'Start New label for "Spleen". It creates the training setup and chooses the held-out '
        "patient groups, which a person always reviews."
    )
    assert [(s["action"], s["available"], s["proposed"]) for s in before["steps"]] == [
        ("start", True, True)
    ]
    assert before["settings"] | {"created_at": None} == {
        "id": record_id(made.pid, SPLEEN),
        "created_at": None,
        "project_id": made.pid,
        "label_id": SPLEEN,
        "treat_as_new": False,
        "batch_size": 5,
        "paused": False,
        "train_at": 10,
        "held_out_percent": 20,
        "retrain_growth_percent": 50,
        "min_held_out": 5,
        "dice_floor": 0.85,
        "case_floor": 0.7,
        "recipe": "monai-unet",
        "modality": None,
        "recipe_settings": {},
        "auto_accept": False,
        "auto_accept_by": None,
        "auto_accept_at": None,
        "check_slices": "few",
        "correct_flagged": True,
        "learner_id": None,
        # It goes on by itself once a manager confirms Start, and sends nothing unasked.
        "continues": True,
        "continues_by": None,
        "continues_at": None,
        "vision_model_id": None,
        "sends_target": None,
        "sends": False,
        "sends_by": None,
        "sends_at": None,
        "sends_to": [],
        "version": 0,
    }
    assert before["agent"] is None
    # Until it is started every other step is refused with one sentence.
    for action in ("first", "check", "train", "compare"):
        plan = made.preview(action)
        assert plan["blocker"] == plan["sentence"] == 'Start New label for "Spleen" first.'
        assert made.refused(plan) == (422, 'Start New label for "Spleen" first.')
    # New label chooses no model, so making a default, annotating with the trained
    # version and restoring a default are no steps of it.
    for action in ("default", "rest", "restore"):
        with pytest.raises(ValidationError):
            LabelStepRequest(action=action)
    changes = store.change_version(made.pid)
    plan = made.preview("start")
    assert plan["sentence"] == (
        'Creates the training setup "Spleen local model" (U-Net) and holds out 3 of 11 patient '
        "groups to score it. A person always reviews held-out cases, and they are never "
        'trained on. Each version keeps at most as many separate pieces of "Spleen" as its '
        "training masks have. A run is 50 epochs of 100 steps. Models → Training → Start "
        "training changes these settings for a run. After that New label goes on by itself, "
        "round by round until every case has a mask: it makes the first annotations, waits for "
        "the review, trains at 10 accepted patient groups and compares the trained version on "
        "held-out cases. It says how that version scored and does not change which model is "
        "used: people choose. A manager must approve the model and endpoint before images are sent."
    )
    assert (plan["leaves"], plan["remote"], plan["destinations"]) == (NOTHING_LEAVES, False, [])
    assert (plan["blocker"], plan["held_out"], plan["route"]) == (None, 3, "known")
    # Three held-out groups can never make the five that the comparison asks for.
    few = (
        "Only 3 patient groups are held out and a comparison needs 5. Import more cases, or "
        "lower the number under Advanced."
    )
    assert plan["notes"] == [few]
    # Reading and previewing store nothing, not even the settings.
    assert store.change_version(made.pid) == changes
    assert store.list(Learner, made.pid) == [] and store.list(LabelWork, made.pid) == []
    run = made.confirm(plan)
    assert (run["action"], run["job_id"]) == ("start", None) and "promotion_id" not in run
    learner = store.get(Learner, run["learner_id"])
    assert (learner.name, learner.recipe, learner.label_ids) == (
        "Spleen local model",
        "monai-unet",
        [0, SPLEEN],
    )
    # A U-Net of a label keeps as many pieces of it as its training masks have. The
    # label's settings say nothing of it: it is this setup's own setting.
    assert learner.config["pieces"] == "as-trained"
    assert made.status()["settings"]["recipe_settings"] == {}
    # So are its run settings: longer than the recipe's trial, on these small volumes' grid.
    assert {k: learner.config[k] for k in ("epochs", "steps_per_epoch", "batch_size")} == LONGER
    assert (learner.config["spacing"], learner.config["patch_size"]) == (None, 64)
    split = store.get(ModelSplit, learner.id)
    everyone = {a["group_id"] for a in made.assets[1:12]}
    assert len(split.validation_groups) == 3
    assert set(split.validation_groups) | set(split.training_groups) == everyone
    assert not set(split.validation_groups) & set(split.training_groups)
    assert (split.validation_mode, split.validation_percentage) == ("percentage", 20)
    # Held-out cases are known before one of them has a mask.
    status = made.status()
    held = [a["id"] for a in made.assets if a["group_id"] in split.validation_groups]
    assert status["held_out_assets"] == held
    assert not {reserved["id"], independent["id"]} & set(held)
    assert status["groups"] == {
        "total": 11,
        "held_out": 3,
        "accepted": 0,
        "accepted_training": 0,
        "accepted_held_out": 0,
        "scorable_held_out": 0,
    }
    assert status["cases"]["waiting"] == {"total": 11, "held_out": 3}
    assert (status["cases"]["evaluation_only"], status["cases"]["unassigned"]) == (2, 0)
    assert status["learner"] == {"id": learner.id, "name": "Spleen local model"}
    assert status["settings"]["learner_id"] == learner.id
    # From here it goes on under the manager who confirmed Start.
    assert status["settings"]["continues_by"] == made.me()["id"]
    assert (status["agent"]["on"], status["agent"]["by"]) == (True, "owner")
    assert status["notes"] == [few]
    made.settings(min_held_out=3)
    assert made.status()["notes"] == []
    assert made.step("start") == {
        "action": "start",
        "available": False,
        "proposed": False,
        "sentence": 'New label is started for "Spleen" with Spleen local model.',
    }
    # It is started once.
    again = made.preview("start")
    assert again["blocker"] == 'New label is already started for "Spleen".'
    assert made.refused(again) == (422, 'New label is already started for "Spleen".')
    assert len(store.list(Learner, made.pid)) == 1
    # Another label of the same project gets its own setup and its own held-out groups.
    made.settings(LESION, held_out_percent=50)
    made.run("start", LESION)
    other = made.split(LESION)
    assert other.learner_id != learner.id and len(other.validation_groups) == 6
    assert made.split(SPLEEN) == split


def test_a_run_needs_the_plan_and_the_project_that_were_previewed(http, lab):
    made = lab(volumes=4)
    store = made.store
    plan = made.preview("start")
    path = made.agent() + "/run"
    # A run that names no preview is not a confirmation.
    assert http.post(path, json={"request": {"action": "start"}}).status_code == 422
    assert made.refused(plan, fingerprint="0" * 64) == (409, PLAN_CHANGED)
    assert made.refused(plan, project_version=plan["project_version"] + 1) == (
        409,
        PROJECT_CHANGED,
    )
    assert made.refused(plan, request={"action": "train"})[0] in {409, 422}
    # A setting changed after the preview.
    made.settings(held_out_percent=50)
    assert made.refused(plan) == (409, PLAN_CHANGED)
    # A case arrived after the preview: its place in the split was never shown.
    plan = made.preview("start")
    made.add(1)
    assert made.refused(plan) == (409, PLAN_CHANGED)
    # The project itself changed.
    plan = made.preview("start")
    with store.transaction() as session:
        project = session.get(Project, made.pid)
        session.update(project.model_copy(update={"version": project.version + 1}))
    assert made.refused(plan) == (409, PROJECT_CHANGED)
    assert store.list(Learner, made.pid) == [] and store.list(ModelSplit, made.pid) == []
    made.confirm(made.preview("start"))
    assert len(store.list(Learner, made.pid)) == 1


def test_the_specialist_makes_the_first_annotations_here_held_out_cases_first(http, lab):
    made = lab(volumes=10)
    store = made.store
    made.start()
    held, training = made.places()
    assert len(held) == 2
    status = made.status()
    assert status["step"] == "first"
    assert status["sentence"] == (
        '10 cases have no mask of "Spleen" yet. VISTA3D can annotate them on this server.'
    )
    plan = made.preview("first", limit=4)
    # The comparison needs accepted held-out cases, so they are annotated first.
    assert plan["asset_ids"] == [*held, *training[:2]]
    assert (plan["model"], plan["cases"], plan["held_out"]) == ("VISTA3D", 4, 2)
    assert plan["sentence"] == (
        'VISTA3D annotates "Spleen" on 4 cases on this server; 2 of them are held out and '
        "always reviewed by a person. The masks wait under Generated masks."
    )
    assert (plan["leaves"], plan["remote"], plan["destinations"], plan["images"]) == (
        NOTHING_LEAVES,
        False,
        [],
        0,
    )
    assert store.list(Proposal, made.pid) == [] and made.predicted == []
    # The first mask that the specialist draws has a hole in it.
    made.flaws = 1
    body = made.body(plan, limit=4)
    first = http.post(made.agent() + "/run", json=body, headers={"Idempotency-Key": "first-1"})
    assert first.status_code == 200, first.text
    made.client.wait(first.json()["job_id"])
    # The same confirmation again is the same job, although the plan has moved on.
    again = http.post(made.agent() + "/run", json=body, headers={"Idempotency-Key": "first-1"})
    assert again.json() == first.json()
    assert http.post(made.agent() + "/run", json=body).status_code == 409
    proposals = store.list(Proposal, made.pid)
    assert sorted(p.asset_id for p in proposals) == sorted(plan["asset_ids"])
    assert all(
        (p.model_ids, p.label_ids, p.status) == ([made.specialist.id], [SPLEEN], "pending")
        for p in proposals
    )
    assert made.predicted == [made.specialist.id] * 4
    job = store.get(Job, first.json()["job_id"])
    assert job.kind == "batch_annotate"
    # A generated mask is not a submission and not a decision.
    assert store.list(Annotation, made.pid) == [] and store.list(ReviewDecision, made.pid) == []
    assert made.sent() == []
    status = made.status()
    assert status["step"] == "review"
    assert status["sentence"] == (
        '4 generated masks and 0 submitted cases of "Spleen" wait for a person; 2 of them are '
        "held out."
    )
    assert status["cases"]["generated"] == {"total": 4, "held_out": 2}
    # The shape check of the batch flagged the mask with the hole: a held-out one.
    assert status["cases"]["flagged"] == {"total": 1, "held_out": 1}
    assert status["cases"]["waiting"] == {"total": 6, "held_out": 0}
    # The check would be proposed now. No hosted vision model is set up, so the label
    # goes on to the people who review, and says that the check was left out and that
    # it is optional. The held-out cases that wait are named, with where they wait.
    names = {a["id"]: a["name"] for a in made.assets}
    assert CHECK_LEFT_OUT == (
        "The check with a vision model is left out, because no hosted vision model is set "
        "up. It is optional. A manager can add one under Models → Add model → Use a hosted "
        "vision model."
    )
    assert status["notes"] == [
        CHECK_LEFT_OUT,
        f"Held-out cases that wait for a person: {names[held[0]]} and {names[held[1]]} under "
        "Generated masks in My Work.",
    ]
    assert made.step("check")["available"] is False
    # The start is behind the label; the first annotations are not, while cases wait.
    assert status["done"] == ["start"]
    # Without a number it takes five cases, and it leaves the generated ones alone.
    following = made.preview("first")
    assert following["asset_ids"] == training[2:7] and following["held_out"] == 0
    # A person submits two and a reviewer accepts one of them.
    by_asset = {p.asset_id: p.id for p in proposals}
    made.submit(held[0], proposal_id=by_asset[held[0]])
    made.accept(training[0], proposal_id=by_asset[training[0]])
    status = made.status()
    # The flagged mask was corrected and submitted: it is no generated mask any more.
    assert status["cases"] == {
        "waiting": {"total": 6, "held_out": 0},
        "open": {"total": 6, "held_out": 0},
        "generated": {"total": 2, "held_out": 1},
        "flagged": {"total": 0, "held_out": 0},
        "submitted": {"total": 1, "held_out": 1},
        "accepted": {"total": 1, "held_out": 0},
        "evaluation_only": 0,
        "other_labels": 0,
        "unassigned": 0,
    }
    assert status["groups"] == {
        "total": 10,
        "held_out": 2,
        "accepted": 1,
        "accepted_training": 1,
        "accepted_held_out": 0,
        "scorable_held_out": 0,
    }
    assert status["step"] == "review"
    assert status["sentence"] == (
        '2 generated masks and 1 submitted case of "Spleen" wait for a person; 2 of them are '
        "held out."
    )
    # A submitted held-out case waits in Reviews, and is named there.
    assert status["notes"] == [
        CHECK_LEFT_OUT,
        f"Held-out cases that wait for a person: {names[held[1]]} under Generated masks in My "
        f"Work; {names[held[0]]} in Reviews.",
    ]
    # With a hosted vision model the check is proposed, and nothing says it was left out.
    # The held-out cases are named where people are the next step, and not before.
    made.hosted()
    status = made.status()
    assert (status["step"], status["notes"]) == ("check", [])
    # A specialist that does not support the label cannot be chosen for it.
    response = http.post(made.agent() + "/preview", json={"action": "first", "model_id": "none"})
    assert (response.status_code, response.json()["detail"]) == (
        422,
        'Choose a local specialist model that supports "Spleen".',
    )
    for action in ("train", "compare", "start"):
        response = http.post(made.agent() + "/preview", json={"action": action, "limit": 2})
        assert (response.status_code, response.json()["detail"]) == (
            422,
            "Only first annotations and the check choose cases.",
        )


def test_cases_imported_after_the_start_are_placed_by_the_next_confirmed_step(lab):
    made = lab(volumes=10)
    made.start()
    before = made.split()
    late = made.add(5)
    status = made.status()
    assert status["cases"]["unassigned"] == 5 and len(status["held_out_assets"]) == 2
    assert status["notes"] == [
        "5 cases were imported after the held-out patient groups were chosen. The next "
        "confirmed step places them."
    ]
    assert made.split() == before
    plan = made.preview("first", limit=3)
    # A fifth of fifteen groups is three: one of the new groups joins the held-out ones.
    assert plan["notes"] == [
        "5 patient groups imported since the split was last saved are placed now: 1 held out."
    ]
    assert made.split() == before
    made.confirm(plan, limit=3)
    after = made.split()
    assert after.version == before.version + 1
    assert set(before.validation_groups) < set(after.validation_groups)
    assert set(before.training_groups) < set(after.training_groups)
    joined = set(after.validation_groups) - set(before.validation_groups)
    assert len(joined) == 1 and joined < {a["group_id"] for a in late}
    status = made.status()
    assert status["cases"]["unassigned"] == 0
    assert not [note for note in status["notes"] if "imported" in note]
    assert len(status["held_out_assets"]) == 3
    # The comparison needs two held-out groups, so two of the three were annotated first.
    assert plan["held_out"] == 2
    assert set(plan["asset_ids"][:2]) < set(status["held_out_assets"])


def test_a_label_with_nothing_left_to_do_says_so(lab):
    made = lab(volumes=3)
    made.start()
    made.run("first")
    status = made.status()
    assert status["step"] == "review" and status["cases"]["waiting"]["total"] == 0
    assert made.step("first") == {
        "action": "first",
        "available": False,
        "proposed": False,
        "sentence": 'No case waits for a first mask of "Spleen".',
    }
    nothing = 'No case waits for VISTA3D to annotate "Spleen".'
    plan = made.preview("first")
    assert (plan["blocker"], plan["sentence"], plan["cases"]) == (nothing, nothing, 0)
    assert made.refused(plan) == (422, nothing)
    for proposal in made.store.list(Proposal, made.pid):
        made.accept(proposal.asset_id, proposal_id=proposal.id)
    # Three accepted groups are fewer than training is proposed at, and nothing waits.
    status = made.status()
    assert (status["step"], status["sentence"]) == (
        "done",
        'Nothing waits for "Spleen". Import more volumes to go on.',
    )
    assert [s["action"] for s in status["steps"] if s["proposed"]] == []
    made.add(1)
    assert made.status()["step"] == "first"


def test_a_label_with_nothing_waiting_says_where_its_trained_version_stands(lab):
    made = lab(volumes=6)
    made.start(min_held_out=1)
    held, training = made.places()
    for asset_id in [*training, *held]:
        made.accept(asset_id)
    # The trained version lies two voxels off the label: below the floor on held-out cases.
    made.shift["monai-unet"] = 2
    made.run("train")
    made.run("compare")
    name = made.versions()[-1].name
    nothing = 'Nothing waits for "Spleen". Import more volumes to go on.'
    # Nothing is left to confirm, and the result is said here, not only in the record.
    status = made.status()
    assert [s["action"] for s in status["steps"] if s["proposed"]] == []
    assert (status["step"], status["sentence"]) == (
        "done",
        f"{name} scored 0.714 on held-out cases, below 0.850. VISTA3D scored 1.000 on the same "
        f"cases. It trains again when more cases are accepted. {nothing}",
    )
    # Said once: not as a note under the sentence that says it.
    assert status["notes"] == []
    # It draws the label exactly now. Compared again it meets what the run asks. That is
    # said, nothing is proposed, and no default of the project changes.
    made.shift["monai-unet"] = 0
    made.run("compare")
    status = made.status()
    assert [s["action"] for s in status["steps"] if s["proposed"]] == []
    assert (status["step"], status["sentence"]) == (
        "done",
        f"{name} scored 1.000 on 2 held-out patient groups, which meets what this run asks of "
        "a local model (0.850, every case 0.700, not below VISTA3D). VISTA3D scored 1.000 on "
        f"the same cases. Choose {name} wherever a model is chosen. {nothing}",
    )
    assert status["notes"] == [] and status["candidate"]["passes"] is True
    assert made.store.get(Project, made.pid).defaults == {}


def test_how_a_compared_version_scored_is_said_wherever_the_label_stands(lab):
    made = lab(volumes=12)
    made.start()
    # The specialist is one voxel off and the trained version two.
    made.shift = {made.specialist.id: 1, "monai-unet": 2}
    model, _, _ = trained(made, held_out=2)
    name = model.name
    # Before a comparison there is no score to say.
    assert not [note for note in made.status()["notes"] if "scored" in note]
    made.run("compare")
    below = (
        f"{name} scored 0.714 on held-out cases, below 0.850. VISTA3D scored 0.857 on the same "
        "cases. It trains again when more cases are accepted."
    )
    status = made.status()
    # Cases still wait for a first mask, so that is where the label stands. The score and
    # the part of the rule that is missing are said beside it, with the specialist's score.
    assert status["step"] == "first" and "scored" not in status["sentence"]
    assert [note for note in status["notes"] if "scored" in note] == [below]
    assert status["candidate"]["passes"] is False
    # Above the floor and behind the specialist, the note says that part.
    made.settings(dice_floor=0.7)
    behind = (
        f"{name} scored 0.714 on held-out cases, below VISTA3D, which scored 0.857 on the same "
        "cases. It trains again when more cases are accepted."
    )
    assert [note for note in made.status()["notes"] if "scored" in note] == [behind]
    # A version that meets what the run asks is said to, beside the same step: the first
    # masks of the remaining cases, which the specialist goes on making.
    made.shift["monai-unet"] = 0
    made.run("compare")
    status = made.status()
    meets = (
        f"{name} scored 1.000 on 2 held-out patient groups, which meets what this run asks of "
        "a local model (0.700, every case 0.700, not below VISTA3D). VISTA3D scored 0.857 on "
        f"the same cases. Choose {name} wherever a model is chosen."
    )
    assert status["step"] == "first" and status["candidate"]["passes"] is True
    assert [note for note in status["notes"] if "scored" in note] == [meets]
    assert made.preview("first")["model"] == "VISTA3D"
    assert made.store.get(Project, made.pid).defaults == {}


def test_a_floor_raised_above_a_versions_score_is_said_where_the_label_stands(lab):
    made = lab(volumes=10)
    made.start(LESION)
    # The version is one voxel off the label: 0.857 on held-out cases.
    made.shift["monai-unet"] = 1
    model, _, _ = trained(made, LESION, held_out=2)
    made.run("compare", LESION)
    status = made.status(LESION)
    meets = (
        f"{model.name} scored 0.857 on 2 held-out patient groups, which meets what this run "
        "asks of a local model (0.850, every case 0.700). Choose it wherever a model is chosen."
    )
    assert (status["candidate"]["passes"], status["candidate"]["sentence"]) == (True, meets)
    assert [note for note in status["notes"] if "scored" in note] == [meets]
    # The floor is raised above its score. The label says so where it stands.
    made.settings(LESION, dice_floor=0.9)
    raised = (
        f"{model.name} scored 0.857 on held-out cases, below 0.900. It trains again when more "
        "cases are accepted."
    )
    status = made.status(LESION)
    assert status["candidate"]["passes"] is False and raised not in status["sentence"]
    assert [note for note in status["notes"] if "scored" in note] == [raised]


def test_cases_used_by_another_label_are_closed_to_this_one_and_counted_so(lab):
    made = lab(volumes=10, labels=("Spleen", "Liver"))
    liver = 2
    proposals = generated(made, cases=4)
    held, training = made.places()
    # Two of Spleen's masks are accepted, a third case is accepted by hand, and two
    # generated masks of Spleen still wait for a person.
    for asset_id in (held[0], training[0]):
        made.accept(asset_id, proposal_id=proposals[asset_id].id)
    made.accept(training[2])
    spleen = made.status()
    assert spleen["cases"]["waiting"] == spleen["cases"]["open"] == {"total": 5, "held_out": 0}
    assert not [note for note in spleen["notes"] if "first annotation" in note]
    status = made.start(liver)
    # No case has a mask of Liver. A case holds one mask, so the three that are submitted
    # without it and the two with a generated mask of Spleen are closed to Generate masks.
    assert status["cases"]["waiting"]["total"] == 7 and status["cases"]["other_labels"] == 3
    assert status["cases"]["open"]["total"] == 5
    assert (status["step"], status["sentence"]) == (
        "first",
        '5 of the 10 cases without a mask of "Liver" can get a first annotation now. VISTA3D '
        "can annotate them on this server.",
    )
    # The preview of the step counts the others by what closes them, and says why.
    plan = made.preview("first", liver, limit=10)
    taken = {a["id"] for a in made.assets} - set(proposals) - {training[2]}
    assert set(plan["asset_ids"]) == taken and plan["cases"] == 5
    assert plan["notes"][0] == (
        "Left out: 3 submitted without this label, 2 with a generated mask of another label. "
        "A case holds one mask, so one is generated only where nothing is submitted or under "
        "way."
    )
    assert not [note for note in status["notes"] if "first annotation" in note]
    assert "pool" not in " ".join([status["sentence"], *status["notes"], *plan["notes"]])
    made.confirm(plan, liver, limit=10)
    # Every case that was open has a mask of Liver now. The two with a mask of Spleen
    # still have none, and the step is not offered for cases that it cannot take.
    status = made.status(liver)
    assert status["cases"]["waiting"]["total"] == 2 and status["cases"]["open"]["total"] == 0
    assert status["cases"]["generated"]["total"] == 5
    none_now = 'No case can get a first mask of "Liver" now.'
    assert made.step("first", liver) == {
        "action": "first",
        "available": False,
        "proposed": False,
        "sentence": none_now,
    }
    # No preview can say why now, so the label says it where it stands.
    assert (
        '5 cases without a mask of "Liver" get no first annotation now, because a case holds '
        "one mask: 3 are submitted without this label, 2 have a generated mask of another "
        "label."
    ) in status["notes"]
    nothing = 'No case waits for VISTA3D to annotate "Liver".'
    assert made.preview("first", liver)["blocker"] == nothing
    # Spleen stands the same way: the cases that wait for it have a mask of Liver.
    spleen = made.status()
    assert spleen["cases"]["waiting"]["total"] == 5 and spleen["cases"]["open"]["total"] == 0
    assert made.step("first")["sentence"] == 'No case can get a first mask of "Spleen" now.'
    assert (
        '5 cases without a mask of "Spleen" get no first annotation now, because a case holds '
        "one mask: 5 have a generated mask of another label."
    ) in spleen["notes"]
    # A label whose every case is submitted without it has no case that waits and none
    # that is open: the step says the second, which is the reason.
    for proposal in made.store.list(Proposal, made.pid):
        if proposal.status == "pending":
            made.accept(proposal.asset_id, proposal.label_ids[0], proposal_id=proposal.id)
    spleen = made.status()
    assert spleen["cases"]["waiting"]["total"] == 0 and spleen["cases"]["other_labels"] == 5
    assert made.step("first")["sentence"] == 'No case can get a first mask of "Spleen" now.'
    assert (
        '5 cases without a mask of "Spleen" get no first annotation now, because a case holds '
        "one mask: 5 are submitted without this label."
    ) in spleen["notes"]
    # The first annotations are not behind a label while cases are without a mask of it.
    assert "first" not in spleen["done"]


def test_finished_steps_are_marked_as_the_label_goes_on(lab):
    made = lab(volumes=6)
    assert made.status()["done"] == []
    made.start(min_held_out=1)
    assert made.status()["done"] == ["start"]
    made.run("first", limit=4)
    # Cases still wait for a first mask: the step is not behind the label yet.
    assert made.status()["done"] == ["start"]
    made.run("first", limit=4)
    status = made.status()
    assert (status["step"], status["done"]) == ("review", ["start", "first"])
    for proposal in made.store.list(Proposal, made.pid):
        made.accept(proposal.asset_id, proposal_id=proposal.id)
    status = made.status()
    assert (status["step"], status["done"]) == ("train", ["start", "first", "review"])
    made.run("train")
    status = made.status()
    assert (status["step"], status["done"]) == ("compare", ["start", "first", "review", "train"])
    made.run("compare")
    # The comparison is the last step, and nothing of the round is open after it.
    status = made.status()
    assert status["step"] == "done"
    assert status["done"] == ["start", "first", "review", "train", "compare"]
    assert [step["step"] for step in status["agent"]["path"]] == [
        "start",
        "annotate",
        "check",
        "review",
        "train",
        "compare",
    ]
    # More held-out groups are asked for than the comparison had: it no longer settles the rule.
    made.settings(min_held_out=3)
    assert "compare" not in made.status()["done"]
    # A new volume waits for a first mask: the first annotations are open again, and the
    # specialist makes them, whatever the trained version scored.
    made.settings(min_held_out=1)
    made.add(1)
    status = made.status()
    assert (status["step"], "first" in status["done"]) == ("first", False)
    assert made.preview("first")["model"] == "VISTA3D"


def test_a_comparison_that_can_never_be_reached_says_so_where_the_label_stands(lab):
    made = lab(volumes=6)
    # Two of six patient groups are held out, and a comparison is asked to have five.
    made.start(min_held_out=5)
    never = (
        "Only 2 patient groups are held out and a comparison needs 5. Import more cases, or "
        "lower the number under Advanced."
    )
    # While another step is where the label stands, a note says it.
    assert made.status()["notes"] == [never]
    held, training = made.places()
    assert len(held) == 2
    for asset_id in [*training, *held]:
        made.accept(asset_id)
    # Before training, where the manager is about to spend the time: once, in the sentence.
    status = made.status()
    assert (status["step"], status["notes"]) == ("train", [])
    assert status["sentence"] == (
        '6 patient groups are accepted for "Spleen": 4 to train Spleen local model and 2 held '
        f"out to score it. {never}"
    )
    made.run("train")
    name = made.versions()[-1].name
    # Every held-out case is accepted, and still no comparison can be made: the Compare
    # step and the sentence say why, not only how many are accepted.
    assert made.step("compare") == {
        "action": "compare",
        "available": False,
        "proposed": False,
        "sentence": never,
    }
    status = made.status()
    assert (status["step"], status["notes"]) == ("done", [])
    assert status["sentence"] == (
        f"{name} has no score against VISTA3D on held-out cases yet. {never} Nothing waits for "
        '"Spleen". Import more volumes to go on.'
    )
    assert made.step("train")["sentence"].endswith(f"Training is proposed again at 6. {never}")
    # With the number lowered under Advanced the comparison is proposed.
    made.settings(min_held_out=2)
    status = made.status()
    assert (status["step"], status["notes"]) == ("compare", [])
    assert never not in status["sentence"] + made.step("train")["sentence"]


UNCONFIRMED = "Confirm remote processing before sending images to these models."


def test_a_new_label_gets_its_first_annotations_with_a_hosted_models_help(lab):
    made = lab(volumes=6)
    store = made.store
    made.start(LESION)
    # Without a hosted vision model, or a local model to draw from its boxes, one
    # sentence says what is missing.
    plan = made.preview("first", LESION)
    assert (plan["route"], plan["blocker"], plan["sentence"]) == ("unknown", NO_HOSTED, NO_HOSTED)
    assert made.refused(plan, LESION) == (422, NO_HOSTED)
    reader = made.stand_ins(local=False)
    plan = made.preview("first", LESION)
    assert (plan["blocker"], plan["remote"], plan["leaves"]) == (
        NO_SEGMENTER,
        False,
        NOTHING_LEAVES,
    )
    assert made.refused(plan, LESION, allow_remote=True) == (422, NO_SEGMENTER)
    # This is where the label is, although the step cannot run from here.
    status = made.status(LESION)
    assert (status["step"], status["sentence"]) == ("first", NO_SEGMENTER)
    assert made.step("first", LESION)["available"] is False
    local = made.add_local()
    held, training = made.places(LESION)
    status = made.status(LESION)
    assert (status["step"], status["sentence"]) == (
        "first",
        '6 cases have no mask of "Lesion X" yet. Astra can find it on a few slices of each and '
        "MedSAM2 draw the mask on this server, which sends images to vision.test.",
    )
    assert made.step("first", LESION) == {
        "action": "first",
        "available": True,
        "proposed": True,
        "sentence": status["sentence"],
    }
    plan = made.preview("first", LESION, limit=3)
    # Held-out cases get a first annotation too, and before the others.
    assert plan["asset_ids"] == [*held, training[0]]
    assert (plan["route"], plan["remote"], plan["images"], plan["destinations"]) == (
        "unknown",
        True,
        57,
        ["vision.test"],
    )
    assert (plan["model"], plan["cases"], plan["held_out"], plan["blocker"]) == (
        "Astra",
        3,
        2,
        None,
    )
    assert plan["sentence"] == (
        'Astra finds "Lesion X" on a few slices of 3 cases and MedSAM2 draws the masks on this '
        "server; 2 of them are held out and always reviewed by a person. The masks wait under "
        "Generated masks. A case whose label is not found gets no mask and stays for a person."
    )
    assert plan["leaves"] == (
        "Up to 57 images of 3 cases are sent to Astra at vision.test, with the name and guide "
        "note of the label. Each image is one slice, windowed for display, without a file name "
        "or identifier; at most 19 of a case."
    )
    # What Generate masks states for the same cases, the local model and its terms included.
    assert plan["first"] == {
        "method": "locate",
        "cases": 3,
        "images": 57,
        "images_per_case": 19,
        "label": "Lesion X",
        "locator_id": made.astra.id,
        "locator": "Astra",
        "destination": "vision.test",
        "segmenter_id": local.id,
        "segmenter": "MedSAM2",
        "segmenter_provider": "medsam2",
        "search_slices": 8,
        "box_slices": 3,
    }
    assert (plan["check"], plan["accepts"]) == (None, None)
    request = {"action": "first", "limit": 3}
    assert made.refused(plan, LESION, request=request) == (422, UNCONFIRMED)
    assert made.refused(plan, LESION, request=request, allow_remote=False) == (422, UNCONFIRMED)
    assert (reader.located, made.drawer.calls, made.sent()) == (0, [], [])
    assert store.list(Job, made.pid) == [] and store.list(Proposal, made.pid) == []
    run = made.confirm(plan, LESION, limit=3)
    job = store.get(Job, run["job_id"])
    assert (job.kind, job.status, job.request["model_id"]) == (
        "batch_annotate",
        "succeeded",
        local.id,
    )
    assert job.request["plan"]["first"] == plan["first"]
    proposals = store.list(Proposal, made.pid)
    assert sorted(p.asset_id for p in proposals) == sorted(plan["asset_ids"])
    for proposal in proposals:
        assert (proposal.status, proposal.model_ids, proposal.label_ids) == (
            "pending",
            [local.id],
            [LESION],
        )
        assert proposal.first.locator == "Astra" and proposal.first.destination == "vision.test"
        # Eight slices to find the label, then three inside what was found for the boxes.
        assert len(proposal.first.sent) == 11 and proposal.first.prompted == [6, 8, 10]
        mask = made.service.artifacts.array(proposal.mask_key)
        assert np.array_equal(mask, made.truth(proposal.asset_id) * LESION)
    assert made.drawer.calls == [("medsam2", k, True) for _ in range(3) for k in (6, 8, 10)]
    # The job keeps its own count; the ledger counted each request once, before it left.
    assert job.result["sent"] == {
        "purpose": "first_annotation",
        "model_id": made.astra.id,
        "model": "Astra",
        "model_ref": "astra-1",
        "destination": "vision.test",
        "cases": 3,
        "images": 33,
    }
    assert reader.located == 33
    (use,) = made.sent()
    assert (use.purpose, use.job_kind, use.label_ids, use.images, use.requests) == (
        "locate",
        "batch_annotate",
        [LESION],
        33,
        33,
    )
    record = made.record(LESION)
    assert record["images_sent"] == 33
    assert [(s["purpose"], s["model"], s["destination"]) for s in record["sent"]] == [
        ("locate", "Astra", "vision.test")
    ]
    assert made.predicted == [] and store.list(Annotation, made.pid) == []
    # On this route a check is offered and not proposed: the masks go to a person.
    status = made.status(LESION)
    assert status["step"] == "review"
    assert made.step("check", LESION) == {
        "action": "check",
        "available": True,
        "proposed": False,
        "sentence": '3 generated masks of "Lesion X" have had no check. Astra can look at '
        "them, which sends images to vision.test.",
    }
    # The record names the hosted model that found the label beside the one that drew.
    made.accept(proposals[0].asset_id, LESION, proposal_id=proposals[0].id)
    (case,) = made.record(LESION)["corrections"]
    assert case["first_model"] == "Astra, MedSAM2"


def test_the_override_takes_a_label_that_a_specialist_knows_by_the_new_route(lab):
    made = lab(volumes=6)
    made.stand_ins()
    made.start(SPLEEN, treat_as_new=True)
    plan = made.preview("first", limit=2)
    assert (plan["route"], plan["model"], plan["remote"]) == ("override", "Astra", True)
    assert plan["first"]["locator"] == "Astra" and plan["images"] == 38
    made.confirm(plan, limit=2)
    # The specialist that supports the label stayed out.
    assert made.predicted == []
    proposals = made.store.list(Proposal, made.pid)
    assert len(proposals) == 2 and all(
        p.first and p.model_ids == [made.local.id] for p in proposals
    )
    # Without the override the specialist annotates, and nothing leaves.
    made.settings(treat_as_new=False)
    plan = made.preview("first", limit=2)
    assert (plan["route"], plan["model"], plan["remote"], plan["first"]) == (
        "known",
        "VISTA3D",
        False,
        None,
    )
    assert plan["leaves"] == NOTHING_LEAVES


def test_a_hosted_first_annotation_never_takes_an_evaluation_only_case(lab):
    made = lab(volumes=6)
    store = made.store
    reader = made.stand_ins()
    made.start(LESION)
    held, training = made.places(LESION)
    with store.transaction() as session:
        session.insert(
            EvaluationReservation(
                project_id=made.pid,
                group_id=store.get(Asset, training[0]).group_id,
                image_keys=[],
            )
        )
    plan = made.preview("first", LESION, limit=100)
    assert training[0] not in plan["asset_ids"]
    assert sorted(plan["asset_ids"]) == sorted([*held, *training[1:]])
    assert plan["notes"] == ["Left out: 1 evaluation-only."]
    # Naming it does not get it in either.
    response = made.http.post(
        made.agent(LESION) + "/preview", json={"action": "first", "asset_ids": [training[0]]}
    )
    assert response.status_code == 409
    made.confirm(plan, LESION, limit=100)
    proposals = store.list(Proposal, made.pid)
    assert training[0] not in {p.asset_id for p in proposals} and len(proposals) == 5
    # Every image that left belongs to a case that was planned.
    assert reader.located == sum(len(p.first.sent) for p in proposals) == made.sent()[0].images


def test_a_hosted_first_annotation_runs_only_as_it_was_previewed(lab, monkeypatch):
    made = lab(volumes=6)
    reader = made.stand_ins()
    made.start(LESION)
    plan = made.preview("first", LESION, limit=2)
    # The hosted model is pointed at another model of its service after the preview.
    with made.store.transaction() as session:
        session.update(
            made.astra.model_copy(
                update={"config": made.astra.config | {"model": "astra-2"}, "version": 1}
            )
        )
    assert made.refused(
        plan, LESION, request={"action": "first", "limit": 2}, allow_remote=True
    ) == (
        409,
        PLAN_CHANGED,
    )
    assert reader.located == 0 and made.store.list(Proposal, made.pid) == []
    # The same when it changes inside the run, between the plan and the start of the work.
    plan = made.preview("first", LESION, limit=2)
    agent = made.service.label_agent
    divide = agent._divide

    def late(session, *args, **kwargs):
        divide(session, *args, **kwargs)
        astra = session.get(ModelRecord, made.astra.id)
        session.update(
            astra.model_copy(
                update={"config": astra.config | {"model": "astra-3"}, "version": astra.version + 1}
            )
        )

    monkeypatch.setattr(agent, "_divide", late)
    assert made.refused(
        plan, LESION, request={"action": "first", "limit": 2}, allow_remote=True
    ) == (
        409,
        PLAN_CHANGED,
    )
    monkeypatch.setattr(agent, "_divide", divide)
    assert reader.located == 0 and made.store.list(Proposal, made.pid) == []
    assert made.store.list(Job, made.pid) == []
    # What Generate masks refuses is said in the preview, and a run is refused with it.
    monkeypatch.setattr(first_annotation, "MAX_IMAGES", 100)
    plan = made.preview("first", LESION, limit=2)
    too_many = (
        "These cases could send 114 images, and one run sends at most 100. Lower the number "
        "of cases."
    )
    assert (plan["blocker"], plan["remote"], plan["leaves"]) == (too_many, False, NOTHING_LEAVES)
    assert made.refused(
        plan, LESION, request={"action": "first", "limit": 2}, allow_remote=True
    ) == (
        422,
        too_many,
    )
    assert reader.located == 0


def generated(made, cases=4, label=SPLEEN, **settings):
    """Start New label and let the specialist make the first masks, held-out cases first."""
    made.start(label, **settings)
    made.run("first", label, limit=cases)
    return {p.asset_id: p for p in made.store.list(Proposal, made.pid)}


CHECK_CORRECTS = (
    "Where it flags a slice, MedSAM2 draws the label again on this server, and the slice "
    "changes only if it passes Astra's second look. A case with a changed slice gets a new "
    "generated mask in place of the checked one. The first and last slices of a label are "
    "never changed."
)
CHECK_SENDS = (
    "sent to Astra at vision.test, with the name and guide note of the label. Each image is "
    "one slice cropped around the label: the plain slice beside the same slice with the "
    "label's outline."
)
SECOND_LOOK = " A slice that MedSAM2 corrects is sent once more for its second look."


def test_a_hosted_model_checks_the_specialists_masks_before_a_person_does(lab):
    made = lab(volumes=10)
    store = made.store
    reader = made.stand_ins()
    made.start()
    held, training = made.places()
    # One training case comes out one row off the label on slice 6.
    made.wrong = {made.number(training[0]): [6]}
    made.run("first", limit=4)
    before = {p.asset_id: p for p in store.list(Proposal, made.pid)}
    assert sorted(before) == sorted([*held, *training[:2]])
    status = made.status()
    waiting = (
        '4 generated masks of "Spleen" have had no check. Astra can look at them, which '
        "sends images to vision.test."
    )
    # Where a specialist made the masks the check is the step that New label proposes.
    assert (status["step"], status["sentence"]) == ("check", waiting)
    assert made.step("check") == {
        "action": "check",
        "available": True,
        "proposed": True,
        "sentence": waiting,
    }
    assert status["checks"] == {
        "unchecked": 4,
        "masks": 0,
        "slices": 0,
        "flagged": 0,
        "corrected": 0,
        "left": 0,
        "not_judged": 0,
    }
    assert [s["action"] for s in status["steps"]] == [
        "start",
        "first",
        "check",
        "train",
        "compare",
    ]
    plan = made.preview("check")
    assert sorted(plan["asset_ids"]) == sorted(before)
    assert (plan["route"], plan["remote"], plan["images"], plan["destinations"]) == (
        "known",
        True,
        20,
        ["vision.test"],
    )
    assert (plan["model"], plan["cases"], plan["held_out"], plan["blocker"]) == (
        "Astra",
        4,
        2,
        None,
    )
    assert plan["sentence"] == (
        f'Astra looks at 12 slices of 4 generated masks of "Spleen". {CHECK_CORRECTS} Nothing '
        "is accepted or submitted."
    )
    assert plan["leaves"] == f"Up to 20 images of 4 cases are {CHECK_SENDS}{SECOND_LOOK}"
    assert (plan["notes"], plan["accepts"], plan["first"]) == ([], None, None)
    # The check's own preview: a few slices per label, and the two of each case that a
    # correction may change counted once more.
    check = plan["check"]
    assert {k: v for k, v in check.items() if k != "fingerprint"} == {
        "cases": 4,
        "slices": 12,
        "images": 20,
        "labels": ["Spleen"],
        "model_id": made.astra.id,
        "model": "Astra",
        "destination": "vision.test",
        "remote": True,
        "empty": 0,
        "correctors": [{"model_id": made.local.id, "name": "MedSAM2"}],
        "no_corrector": "",
        "corrector_id": made.local.id,
        "corrector": "MedSAM2",
        "second": 8,
    }
    assert made.refused(plan) == (422, UNCONFIRMED)
    assert made.refused(plan, allow_remote=False) == (422, UNCONFIRMED)
    assert (reader.looks, made.sent()) == ([], [])
    assert [j.kind for j in store.list(Job, made.pid)] == ["batch_annotate"]
    run = made.confirm(plan)
    job = store.get(Job, run["job_id"])
    assert (job.kind, job.status) == ("mask_check", "succeeded")
    assert job.request["label_agent"] == {"label_id": SPLEEN, "auto_accept": False}
    assert (job.request["slices"], job.request["correct_with"]) == ("few", made.local.id)
    assert job.request["proposal_ids"] == [before[a].id for a in plan["asset_ids"]]
    assert job.request["plan"] == check
    # Twelve first looks and the second look at the one slice that was drawn again.
    assert job.result["sent"]["images"] == 13 and len(reader.looks) == 13
    # The job's log counts that one slice in the singular.
    drawn = next(a["name"] for a in made.assets if a["id"] == training[0])
    corrected = f"{drawn}: 1 slice corrected by MedSAM2 and kept as a new generated mask."
    assert corrected in made.logs(job.id)
    assert sorted(set(reader.looks)) == sorted(
        (made.number(a), k) for a in before for k in (4, 6, 9)
    )
    (use,) = made.sent()
    assert (use.purpose, use.job_kind, use.label_ids, use.images, use.requests) == (
        "check",
        "mask_check",
        [SPLEEN],
        13,
        13,
    )
    assert made.drawer.calls == [("medsam2", 6, False)]
    # The corrected case has a new generated mask where the checked one stood.
    after = {p.asset_id: p for p in store.list(Proposal, made.pid) if p.status == "pending"}
    assert sorted(after) == sorted(before)
    changed = after[training[0]]
    assert changed.corrected_from == before[training[0]].id
    assert store.get(Proposal, before[training[0]].id).status == "rejected"
    assert np.array_equal(
        made.service.artifacts.array(changed.mask_key), made.truth(training[0]) * SPLEEN
    )
    assert {a: p.id for a, p in after.items() if a != training[0]} == {
        a: p.id for a, p in before.items() if a != training[0]
    }
    # Advice and a corrected mask: nothing was submitted, accepted or decided.
    assert store.list(Annotation, made.pid) == [] and store.list(ReviewDecision, made.pid) == []
    assert store.list(AutoAcceptance, made.pid) == []
    assert all("auto_accept" not in entry for entry in job.result["checks"])
    status = made.status()
    assert status["step"] == "review"
    assert status["sentence"] == (
        '4 generated masks and 0 submitted cases of "Spleen" wait for a person; 2 of them '
        "are held out. A check looked at 4 generated masks: 1 slice flagged, 1 corrected, 0 "
        "left for a person, 0 not judged."
    )
    assert status["checks"] == {
        "unchecked": 0,
        "masks": 4,
        "slices": 12,
        "flagged": 1,
        "corrected": 1,
        "left": 0,
        "not_judged": 0,
    }
    nothing = 'No generated mask of "Spleen" waits for a check.'
    assert made.step("check") == {
        "action": "check",
        "available": False,
        "proposed": False,
        "sentence": nothing,
    }
    again = made.preview("check")
    assert (again["blocker"], again["remote"], again["leaves"]) == (nothing, False, NOTHING_LEAVES)
    assert made.refused(again, allow_remote=True) == (422, nothing)
    assert len(reader.looks) == 13
    # The check is behind the label, and stays so once a person has decided on its masks.
    assert status["done"] == ["start", "check"]
    for asset_id, proposal in after.items():
        made.accept(asset_id, proposal_id=proposal.id)
    assert made.status()["done"] == ["start", "check", "review"]


def test_the_check_reads_its_settings(lab):
    made = lab(volumes=10)
    reader = made.stand_ins(local=False)
    generated(made, 2)
    # Correcting is on by default and needs a local model that takes a box on a slice.
    plan = made.preview("check")
    assert plan["check"]["corrector"] is None and plan["check"]["second"] == 0
    assert plan["notes"] == [plan["check"]["no_corrector"]]
    assert plan["notes"][0].startswith(
        "Correcting flagged slices needs a local model that takes a box on a slice: "
    )
    assert plan["sentence"] == (
        'Astra looks at 6 slices of 2 generated masks of "Spleen". It is advice: no mask '
        "changes. Nothing is accepted or submitted."
    )
    assert plan["leaves"] == f"Up to 6 images of 2 cases are {CHECK_SENDS}"
    made.add_local()
    assert made.preview("check")["check"]["corrector"] == "MedSAM2"
    saved = made.settings(check_slices="every", correct_flagged=False)
    assert (saved["check_slices"], saved["correct_flagged"]) == ("every", False)
    plan = made.preview("check")
    # Every slice that holds the label, and nothing drawn again.
    assert (plan["check"]["slices"], plan["images"], plan["check"]["corrector"]) == (16, 16, None)
    assert plan["notes"] == []
    assert plan["sentence"].endswith(
        "It is advice: no mask changes. Nothing is accepted or submitted."
    )
    run = made.confirm(plan)
    job = made.store.get(Job, run["job_id"])
    assert job.request["slices"] == "every" and "correct_with" not in job.request
    assert sorted(set(k for _, k in reader.looks)) == SLICES and len(reader.looks) == 16
    assert made.drawer.calls == []
    assert made.status()["checks"]["slices"] == 16
    # A value outside the choices is refused.
    assert made.refuse_settings(check_slices="some")[0] == 422


def test_the_check_takes_only_masks_that_no_finished_check_has_looked_at(http, lab):
    made = lab(volumes=10)
    store = made.store
    reader = made.stand_ins()
    before = generated(made, 4)
    held, training = made.places()
    order = made.preview("check")["asset_ids"]
    # The manager saves an edit to one of them: the check reads generated masks only.
    edited = before[order[3]]
    copy = made.client.post(f"/api/proposals/{edited.id}/start-draft")
    mask = made.service.artifacts.array(edited.mask_key).copy()
    mask[0, 0, 0] = SPLEEN
    response = http.post(
        f"/api/assets/{order[3]}/mask-draft",
        params={"mode": "annotation", "base_revision": 0},
        content=mask.tobytes(),
        headers={"X-Draft-Version": copy["id"], "X-Draft-Owner": copy["user_id"]},
    )
    assert response.status_code == 200, response.text
    plan = made.preview("check")
    assert plan["asset_ids"] == order[:3]
    assert plan["notes"] == [f"1 mask with saved edits is left out. {mask_checks.EDITED}"]
    assert made.status()["checks"]["unchecked"] == 3
    # Another label's masks are not this label's.
    assert made.status(LESION)["checks"]["unchecked"] == 0
    # A case can be chosen, and a case without such a mask cannot.
    assert made.preview("check", asset_ids=[order[1]])["asset_ids"] == [order[1]]
    assert made.preview("check", limit=2)["asset_ids"] == order[:2]
    for chosen in ([order[3]], [training[5]], [order[0], order[0]]):
        response = http.post(
            made.agent() + "/preview", json={"action": "check", "asset_ids": chosen}
        )
        assert (response.status_code, response.json()["detail"]) == (
            409,
            'Choose cases with a generated mask of "Spleen" that no check has looked at.',
        )
    # The service goes down on the second case: the first was looked at, the rest were not.
    reader.script[(made.number(order[1]), 6)] = "down"
    job = made.finished(plan)
    assert job.status == "failed" and "before the check stopped" in job.error
    assert len(reader.looks) == 5
    status = made.status()
    assert status["checks"] == {
        "unchecked": 2,
        "masks": 1,
        "slices": 3,
        "flagged": 0,
        "corrected": 0,
        "left": 0,
        "not_judged": 0,
    }
    assert made.preview("check")["asset_ids"] == order[1:3]
    assert sorted(looked_at(store.list(Job, made.pid))) == [before[order[0]].id]


def test_one_check_takes_as_many_masks_as_it_has_room_for(lab, monkeypatch):
    made = lab(volumes=10)
    reader = made.stand_ins()
    generated(made, 4)
    order = made.preview("check")["asset_ids"]
    # Each mask costs three first looks and two possible second looks.
    monkeypatch.setattr(mask_checks, "MAX_SLICES", 12)
    plan = made.preview("check")
    assert plan["asset_ids"] == order[:2] and plan["images"] == 10
    assert plan["notes"] == [
        "2 more masks wait for the next check: one check sends at most 12 images."
    ]
    made.confirm(plan)
    assert len(reader.looks) == 6
    plan = made.preview("check")
    assert (plan["asset_ids"], plan["notes"]) == (order[2:], [])
    # A single mask that is too large for any check is refused as the check refuses it.
    monkeypatch.setattr(mask_checks, "MAX_SLICES", 4)
    plan = made.preview("check")
    assert plan["blocker"] == (
        "This check could send 5 images and one check sends at most 4. Select fewer masks, "
        "check a few slices per label, or check without the correction."
    )
    assert made.refused(plan, allow_remote=True) == (422, plan["blocker"])
    assert len(reader.looks) == 6


def test_a_check_that_is_queued_or_running_is_said_and_not_started_twice(http, lab):
    made = lab(volumes=10)
    reader = made.stand_ins()
    before = generated(made, 2)
    plan = made.preview("check")
    release = Event()

    def hold(context):
        assert release.wait(30)
        return Outcome({})

    # A check that a person started from Generated masks counts as well.
    running = made.service.jobs.submit(
        "mask_check", made.pid, {"asset_ids": [next(iter(before))]}, hold
    )
    busy = 'A check of generated masks of "Spleen" is queued or running.'
    try:
        status = made.status()
        assert status["working"] == [busy]
        assert made.step("check") == {
            "action": "check",
            "available": False,
            "proposed": False,
            "sentence": busy,
        }
        assert made.status(LESION)["working"] == []
        again = made.preview("check")
        assert (again["blocker"], again["remote"]) == (busy, False)
        assert made.refused(plan, allow_remote=True)[0] == 409
        assert made.refused(again, allow_remote=True) == (422, busy)
    finally:
        release.set()
    made.client.wait(running.id)
    assert reader.looks == []
    # A repeated request with the same key is the same check.
    plan = made.preview("check")
    body = made.body(plan) | {"allow_remote": True}
    headers = {"Idempotency-Key": "check-once"}
    first = http.post(made.agent() + "/run", json=body, headers=headers)
    assert first.status_code == 200, first.text
    made.client.wait(first.json()["job_id"])
    second = http.post(made.agent() + "/run", json=body, headers=headers)
    assert second.status_code == 200 and second.json() == first.json()
    assert len(reader.looks) == 6
    assert len([j for j in made.store.list(Job, made.pid) if j.kind == "mask_check"]) == 2


def test_work_that_is_queued_or_running_is_said_and_not_started_twice(lab):
    made = lab(volumes=10)
    made.start()
    made.start(LESION)
    model, _, _ = trained(made, held_out=2)
    assert made.status()["working"] == []
    assert made.step("train")["available"] and made.step("compare")["available"]
    learner = made.status()["learner"]
    jobs = made.service.jobs

    def held(*requests):
        """Jobs of this project that do not finish until they are released."""
        release = Event()

        def hold(context):
            assert release.wait(30)
            return Outcome({})

        return release, [jobs.submit(kind, made.pid, request, hold) for kind, request in requests]

    release, running = held(("train", {"learner_id": learner["id"]}))
    try:
        assert made.status()["working"] == ["Training of Spleen local model is queued or running."]
        assert not made.step("train")["available"]
        again = made.preview("train")
        assert again["blocker"] and made.refused(again) == (422, again["blocker"])
        # Another label's work is not this label's.
        assert made.status(LESION)["working"] == []
    finally:
        release.set()
    made.client.wait(running[0].id)
    release, running = held(
        ("evaluate", {"candidate_id": model.id}), ("batch_annotate", {"label_ids": [SPLEEN]})
    )
    try:
        assert made.status()["working"] == [
            "A comparison on held-out cases is queued or running.",
            'Generating masks of "Spleen" is queued or running.',
        ]
        assert made.step("train")["available"] and not made.step("compare")["available"]
        blocker = f"A comparison of {model.name} has not finished yet."
        plan = made.preview("compare")
        assert plan["blocker"] == blocker and made.refused(plan) == (422, blocker)
        assert made.status(LESION)["working"] == []
    finally:
        release.set()
    for job in running:
        made.client.wait(job.id)
    assert made.status()["working"] == []
    assert made.preview("compare")["blocker"] is None


def trained(made, label=SPLEEN, *, training=4, held_out=1):
    """Accept cases by hand and train the first version on them."""
    held, rest = made.places(label)
    for asset_id in [*rest[:training], *held[:held_out]]:
        made.accept(asset_id, label)
    made.run("train", label)
    return made.versions(label)[-1], held, rest


def test_training_is_proposed_at_the_threshold_and_leaves_held_out_cases_alone(lab):
    made = lab(volumes=10)
    made.start()
    held, training = made.places()
    for asset_id in training[:3]:
        made.accept(asset_id)
    assert made.step("train") == {
        "action": "train",
        "available": False,
        "proposed": False,
        "sentence": "3 of 4 patient groups are accepted. Training is proposed at 4, with at "
        "least one of them held out.",
    }
    early = made.preview("train")
    assert early["blocker"] and early["readiness"]["blocker"] == early["blocker"]
    assert made.refused(early) == (422, early["blocker"])
    made.accept(held[0])
    status = made.status()
    assert status["step"] == "train"
    assert status["sentence"] == (
        '4 patient groups are accepted for "Spleen": 3 to train Spleen local model and 1 held '
        "out to score it."
    )
    plan = made.preview("train")
    # The run settings of the setup are said, so that a weak version has a visible cause.
    assert plan["sentence"] == (
        "Trains Spleen local model (U-Net) on 3 accepted patient groups; 1 is held out to "
        "score it. A run is 1 epoch of 1 step on crops of 16 voxels. Models → Training → "
        "Start training changes these settings for a run."
    )
    assert (plan["leaves"], plan["remote"]) == (TRAINING_STAYS, False)
    assert (plan["cases"], plan["held_out"], plan["blocker"]) == (3, 1, None)
    assert plan["readiness"]["training_groups"] == 3
    assert made.versions() == []
    run = made.confirm(plan)
    assert made.store.get(Job, run["job_id"]).kind == "train"
    (model,) = made.versions()
    split = made.split()
    assert sorted(model.training_assets) == sorted(training[:3])
    # The version counted the pieces of the label in its training masks: it keeps of the
    # label no more than that many, as the start said it would.
    state = made.service.artifacts.json(model.state_key)
    assert (state["config"]["pieces"], state["pieces"]) == ("as-trained", {str(SPLEEN): 1})
    assert not set(model.training_groups) & set(split.validation_groups)
    assert not set(model.training_assets) & set(held)
    # Training placed nobody: the split is the one that the start chose.
    assert split.version == 1
    assert made.sent() == []
    assert made.step("train")["sentence"] == (
        "Spleen local model was trained on 3 patient groups; 3 of its training groups are "
        "accepted now. Training is proposed again at 5."
    )
    # Half as many training groups again, and training is proposed again.
    made.accept(training[3])
    assert made.status()["step"] != "train"
    made.accept(training[4])
    status = made.status()
    assert status["step"] == "train"
    assert status["sentence"] == (
        "Spleen local model was trained on 3 patient groups; 5 of its training groups are "
        "accepted now. Train it again."
    )
    # Two versions share the name: the record numbers them as the Models page does.
    made.run("train")
    assert [(v["name"], v["number"], v["training_groups"]) for v in made.record()["versions"]] == [
        ("Spleen local model", 1, 3),
        ("Spleen local model", 2, 5),
    ]
    # Below the threshold a manager may still train; the preview says where it stands.
    other = lab(volumes=10)
    other.start(train_at=8)
    held, training = other.places()
    for asset_id in (training[0], held[0]):
        other.accept(asset_id)
    assert other.status()["step"] == "first"
    assert other.step("train")["available"] is True
    assert other.preview("train")["notes"] == [
        "Training is proposed at 8 accepted patient groups; 2 are accepted."
    ]


def test_a_version_meets_what_the_run_asks_by_the_rule_and_no_model_is_chosen_for_people(lab):
    made = lab(volumes=12)
    store = made.store
    made.start()
    # The specialist is one voxel off and the trained version two.
    made.shift = {made.specialist.id: 1, "monai-unet": 2}
    model, held, training = trained(made)
    assert len(held) == 3
    name = model.name
    assert made.step("compare") == {
        "action": "compare",
        "available": False,
        "proposed": False,
        "sentence": "1 of 2 held-out patient groups are accepted. The comparison needs more.",
    }
    assert made.status()["candidate"]["sentence"] == (
        f"{name} has no score against VISTA3D on held-out cases yet."
    )
    short = made.preview("compare")
    assert short["blocker"] == (
        "1 of 2 held-out patient groups are accepted. The comparison needs more."
    )
    assert made.refused(short) == (422, short["blocker"])
    made.accept(held[1])
    status = made.status()
    assert (status["step"], status["sentence"]) == (
        "compare",
        f"Compare {name} on 2 held-out patient groups.",
    )
    snapshots = len(store.list(Snapshot, made.pid))
    plan = made.preview("compare")
    assert plan["sentence"] == (
        f"Scores {name} and VISTA3D on 2 held-out accepted cases of 2 patient groups. Neither "
        "trained on them."
    )
    assert (plan["leaves"], plan["remote"], plan["asset_ids"]) == (NOTHING_LEAVES, False, held[:2])
    # The preview read the held-out cases and kept nothing.
    assert len(store.list(Snapshot, made.pid)) == snapshots
    assert store.list(Evaluation, made.pid) == []
    run = made.confirm(plan)
    assert len(store.list(Snapshot, made.pid)) == snapshots + 1
    assert store.get(Job, run["job_id"]).kind == "evaluate"
    (evaluation,) = store.list(Evaluation, made.pid)
    assert sorted(evaluation.validation_assets) == sorted(held[:2])
    assert not set(evaluation.validation_assets) & set(model.training_assets)
    assert evaluation.candidate.per_class[SPLEEN] == pytest.approx(5 / 7)
    assert evaluation.baseline.per_class[SPLEEN] == pytest.approx(6 / 7)
    # Below the floor it does not meet what the run asks, and the sentence says why.
    below = (
        f"{name} scored 0.714 on held-out cases, below 0.850. VISTA3D scored 0.857 on the same "
        "cases. It trains again when more cases are accepted."
    )
    status = made.status()
    assert status["candidate"] == {
        "model_id": model.id,
        "name": name,
        "dice": pytest.approx(5 / 7),
        "baseline": "VISTA3D",
        "baseline_dice": pytest.approx(6 / 7),
        # People drew every held-out mask, so the specialist is scored on all of them.
        "baseline_cases": None,
        "compared_dice": None,
        "baseline_own": 0,
        "held_out_groups": 2,
        "own_cases": 0,
        "passes": False,
        "sentence": below,
    }
    # The comparison is the last step of the list: nothing comes after it.
    assert [step["action"] for step in status["steps"]] == [
        "start",
        "first",
        "check",
        "train",
        "compare",
    ]
    # Above the floor and below the specialist it does not meet it either.
    made.settings(dice_floor=0.7)
    behind = (
        f"{name} scored 0.714 on held-out cases, below VISTA3D, which scored 0.857 on the same "
        "cases. It trains again when more cases are accepted."
    )
    assert made.status()["candidate"]["sentence"] == behind
    # With more held-out groups asked for than it was scored on, the score is not enough.
    made.settings(min_held_out=3)
    assert made.status()["candidate"]["sentence"] == (
        f"{name} scored 0.714 on 2 held-out patient groups, and this run asks for a "
        "comparison on 3. VISTA3D scored 0.857 on the same cases."
    )
    made.settings(min_held_out=2, dice_floor=0.85)
    # The version now draws the label exactly, and is compared again.
    made.shift["monai-unet"] = 0
    made.run("compare")
    passed = (
        f"{name} scored 1.000 on 2 held-out patient groups, which meets what this run asks of "
        "a local model (0.850, every case 0.700, not below VISTA3D). VISTA3D scored 0.857 on "
        f"the same cases. Choose {name} wherever a model is chosen."
    )
    status = made.status()
    assert (status["candidate"]["passes"], status["candidate"]["sentence"]) == (True, passed)
    # Meeting it is a statement and no switch: no default is written, no change of a
    # default is recorded, and nothing is offered to restore.
    assert store.get(Project, made.pid).defaults == {}
    assert store.list(Promotion, made.pid) == []
    assert "restore" not in status and "default" not in status["candidate"]
    # The run makes its masks with the model it started with. The specialist goes on
    # with the cases that wait, the held-out one among them.
    assert (status["step"], status["agent"]["per_round"]) == ("first", 5)
    assert status["sentence"] == (
        '6 cases have no mask of "Spleen" yet. VISTA3D can annotate them on this server.'
    )
    plan = made.preview("first", limit=10)
    assert plan["model"] == "VISTA3D" and held[2] in plan["asset_ids"]
    assert sorted(plan["asset_ids"]) == sorted([*training[4:], held[2]])
    made.predicted.clear()
    made.confirm(made.preview("first", limit=2), limit=2)
    assert made.predicted == [made.specialist.id] * 2
    assert made.sent() == []
    # A person who wants the trained version to annotate chooses it in Batch
    # segmentation. New label counts those masks of its label as it counts its own.
    before = made.status()["cases"]
    body = {
        "task": "prepare",
        "options": {"model_ids": [model.id], "label_ids": [SPLEEN], "limit": 2},
    }
    plan = made.client.post(made.prefix + "/agents/preview", body)
    job = made.client.post(
        made.prefix + "/agents/run", {"request": body, "fingerprint": plan["fingerprint"]}
    )
    made.client.wait(job["id"])
    assert made.predicted[2:] == [model.id] * 2
    status = made.status()
    assert status["cases"]["generated"]["total"] == before["generated"]["total"] + 2
    assert status["cases"]["waiting"]["total"] == before["waiting"]["total"] - 2
    assert (status["step"], status["agent"]["round"]) == ("review", 2)
    assert store.get(Project, made.pid).defaults == {}


def send(made, asset_id, proposal_id, label=SPLEEN):
    """A person sends a generated mask to review as it is, and a reviewer accepts it."""
    asset = made.store.get(Asset, asset_id)
    annotation = made.client.post(
        f"/api/assets/{asset_id}/review",
        {
            "base_revision": asset.revision,
            "covered_labels": [0, label],
            "proposal_id": proposal_id,
        },
    )
    made.client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})
    return annotation


def test_a_specialist_has_no_score_on_held_out_masks_that_began_as_its_own(lab):
    made = lab(volumes=12)
    store = made.store
    made.start()
    held, training = made.places()
    assert len(held) == 3
    # People accept the specialist's masks as they are, and the trained version lies one
    # voxel off them. The specialist agrees with its own masks exactly, which says nothing.
    made.shift = {"monai-unet": 1}
    made.run("first", asset_ids=[*held, *training[:4]])
    proposals = {p.asset_id: p.id for p in store.list(Proposal, made.pid)}
    for asset_id in [*held, *training[:4]]:
        send(made, asset_id, proposals[asset_id])
    made.run("train")
    (model,) = made.versions()
    name = model.name
    plan = made.preview("compare")
    assert plan["sentence"] == (
        f"Scores {name} and VISTA3D on 3 held-out accepted cases of 3 patient groups. Neither "
        "trained on them. Their accepted masks began as VISTA3D's own, so VISTA3D's score on "
        "them is not read."
    )
    made.confirm(plan)
    (evaluation,) = store.list(Evaluation, made.pid)
    assert evaluation.candidate.per_class[SPLEEN] == pytest.approx(6 / 7)
    assert evaluation.baseline.per_class[SPLEEN] == 1
    # The version is judged by the floors alone, and the sentence says why.
    why = "Their accepted masks began as VISTA3D's own, so VISTA3D has no score of its own on them."
    passed = (
        f"{name} scored 0.857 on 3 held-out patient groups, which meets what this run asks of "
        f"a local model (0.850, every case 0.700). {why} Choose {name} wherever a model is "
        "chosen."
    )
    status = made.status()
    assert status["candidate"] == {
        "model_id": model.id,
        "name": name,
        "dice": pytest.approx(6 / 7),
        "baseline": "VISTA3D",
        "baseline_dice": None,
        "baseline_cases": None,
        "compared_dice": None,
        "baseline_own": 3,
        "held_out_groups": 3,
        "own_cases": 0,
        "passes": True,
        "sentence": passed,
    }
    # Cases still wait for a first mask, which the specialist goes on making. How the
    # version stands is said beside that step.
    assert status["step"] == "first" and passed in status["notes"]
    # The other parts of the rule hold as they do on the route of a new label.
    made.settings(dice_floor=0.9)
    assert made.status()["candidate"]["sentence"] == (
        f"{name} scored 0.857 on held-out cases, below 0.900. {why} It trains again when more "
        "cases are accepted."
    )
    made.settings(dice_floor=0.85, min_held_out=4)
    assert made.status()["candidate"]["sentence"] == (
        f"{name} scored 0.857 on 3 held-out patient groups, and this run asks for a "
        f"comparison on 4. {why}"
    )
    made.settings(min_held_out=2, case_floor=0.9)
    lowest = min(a["name"] for a in made.assets if a["id"] in held)
    assert made.status()["candidate"]["sentence"] == (
        f"{name} scored 0.857 on held-out cases, but {lowest} scored 0.857 on its own, below "
        f"0.900. {why} It trains again when more cases are accepted."
    )
    made.settings(case_floor=0.7)
    # The record keeps no score of the specialist either.
    (version,) = made.record()["versions"]
    comparison = version["scores"][-1]
    assert (
        comparison["dice"],
        comparison["baseline"],
        comparison["baseline_dice"],
        comparison["baseline_cases"],
        comparison["baseline_own"],
    ) == (pytest.approx(6 / 7), "VISTA3D", None, None, 3)
    # Meeting what the run asks changes no default, and the specialist goes on making
    # the masks of this run.
    assert store.get(Project, made.pid).defaults == {}
    assert store.list(Promotion, made.pid) == []
    assert made.preview("first")["model"] == "VISTA3D"


def test_a_specialist_is_scored_on_the_held_out_masks_that_did_not_begin_as_its_own(lab):
    made = lab(volumes=12)
    store = made.store
    made.start()
    held, training = made.places()
    # The specialist is one voxel off and the trained version two. One held-out mask is
    # the specialist's own, accepted as it is; people drew the other two.
    made.shift = {made.specialist.id: 1, "monai-unet": 2}
    made.run("first", asset_ids=[held[0]])
    (proposal,) = store.list(Proposal, made.pid)
    send(made, held[0], proposal.id)
    for asset_id in [*held[1:], *training[:4]]:
        made.accept(asset_id)
    made.run("train")
    (model,) = made.versions()
    name = model.name
    plan = made.preview("compare")
    assert plan["sentence"] == (
        f"Scores {name} and VISTA3D on 3 held-out accepted cases of 3 patient groups. Neither "
        "trained on them. The accepted mask of 1 of them began as VISTA3D's own, so VISTA3D's "
        "score is read on the others alone."
    )
    made.confirm(plan)
    (evaluation,) = store.list(Evaluation, made.pid)
    by_case = {c.asset_id: (c.candidate_dice, c.baseline_dice) for c in evaluation.cases}
    assert by_case == {
        held[0]: (pytest.approx(6 / 7), 1),
        held[1]: (pytest.approx(5 / 7), pytest.approx(6 / 7)),
        held[2]: (pytest.approx(5 / 7), pytest.approx(6 / 7)),
    }
    made.settings(dice_floor=0.7)
    # The bar is the specialist's score on the two cases that people drew.
    there = "2 held-out cases whose accepted masks did not begin as VISTA3D's own"
    behind = (
        f"{name} scored 0.714 on the {there}, below VISTA3D, which scored 0.857 on them. It "
        "trains again when more cases are accepted."
    )
    status = made.status()
    assert status["candidate"] == {
        "model_id": model.id,
        "name": name,
        "dice": pytest.approx(16 / 21),
        "baseline": "VISTA3D",
        "baseline_dice": pytest.approx(6 / 7),
        "baseline_cases": 2,
        "compared_dice": pytest.approx(5 / 7),
        "baseline_own": 1,
        "held_out_groups": 3,
        "own_cases": 0,
        "passes": False,
        "sentence": behind,
    }
    # Below the floor, the sentence carries both scores on those cases.
    made.settings(dice_floor=0.85)
    assert made.status()["candidate"]["sentence"] == (
        f"{name} scored 0.762 on held-out cases, below 0.850. On the {there}, VISTA3D scored "
        f"0.857 and {name} 0.714. It trains again when more cases are accepted."
    )
    made.settings(dice_floor=0.7)
    # The version now lies as far off as the specialist, and is compared again.
    made.shift["monai-unet"] = 1
    made.run("compare")
    use = f"Choose {name} wherever a model is chosen."
    passed = (
        f"{name} scored 0.905 on 3 held-out patient groups, which meets what this run asks of "
        f"a local model (0.700, every case 0.700, not below VISTA3D). On the {there}, VISTA3D "
        f"scored 0.857 and {name} 0.857. {use}"
    )
    status = made.status()
    assert (status["candidate"]["passes"], status["candidate"]["sentence"]) == (True, passed)
    (version,) = made.record()["versions"]
    comparison = version["scores"][-1]
    assert (
        comparison["baseline_dice"],
        comparison["baseline_cases"],
        comparison["compared_dice"],
        comparison["baseline_own"],
    ) == (pytest.approx(6 / 7), 2, pytest.approx(6 / 7), 1)
    # With fewer such patient groups than a comparison needs, the specialist has no score.
    made.settings(min_held_out=3)
    few = (
        "The accepted mask of 1 of the 3 held-out cases began as VISTA3D's own, and the others "
        "are too few to score VISTA3D on."
    )
    status = made.status()
    assert status["candidate"]["sentence"] == (
        f"{name} scored 0.905 on 3 held-out patient groups, which meets what this run asks of "
        f"a local model (0.700, every case 0.700). {few} {use}"
    )
    assert (status["candidate"]["passes"], status["candidate"]["baseline_dice"]) == (True, None)
    assert made.preview("compare")["sentence"] == (
        f"Scores {name} and VISTA3D on 3 held-out accepted cases of 3 patient groups. Neither "
        "trained on them. The accepted mask of 1 of them began as VISTA3D's own, and the others "
        "are too few to score VISTA3D on."
    )


def own_mask(made, asset_id, model):
    """A person runs a trained version on one case and sends its mask to review as it is."""
    job = made.client.post(
        f"/api/assets/{asset_id}/annotate", {"model_id": model.id, "label_ids": [SPLEEN]}
    )
    made.client.wait(job["id"])
    (proposal,) = [p for p in made.store.list(Proposal, made.pid) if p.asset_id == asset_id]
    assert proposal.model_ids == [model.id]
    send(made, asset_id, proposal.id)


def test_a_version_is_not_scored_on_held_out_masks_that_began_as_its_own(lab):
    made = lab(volumes=12)
    store = made.store
    made.start()
    held, training = made.places()
    # The specialist and the trained version each lie one voxel off what people draw.
    made.shift = {made.specialist.id: 1, "monai-unet": 1}
    for asset_id in [*held[1:], *training[:4]]:
        made.accept(asset_id)
    made.run("train")
    (model,) = made.versions()
    name = model.name
    # Generate masks with a trained version leaves out the cases that are held out for
    # its training setup, and its plan counts them.
    body = {
        "task": "prepare",
        "options": {"model_ids": [model.id], "label_ids": [SPLEEN], "limit": 10},
    }
    plan = made.client.post(made.prefix + "/agents/preview", body)
    assert (plan["excluded"]["Held out"], plan["eligible"]) == (3, 5)
    # One model run on one case is not held back. A person runs the version on a held-out
    # case and its mask is accepted as it is: the version agrees with it exactly.
    own_mask(made, held[0], model)
    groups = made.status()["groups"]
    assert (groups["accepted_held_out"], groups["scorable_held_out"]) == (3, 2)
    left = (
        f" The accepted mask of 1 other held-out case began as {name}'s own, so it is not scored."
    )
    # The comparison leaves that case out when it chooses its cases, and says so first.
    plan = made.preview("compare")
    assert plan["sentence"] == (
        f"Scores {name} and VISTA3D on 2 held-out accepted cases of 2 patient groups. Neither "
        f"trained on them.{left}"
    )
    assert sorted(plan["asset_ids"]) == sorted(held[1:])
    made.confirm(plan)
    (evaluation,) = store.list(Evaluation, made.pid)
    assert sorted(c.asset_id for c in evaluation.cases) == sorted(held[1:])
    candidate = made.status()["candidate"]
    assert candidate["sentence"] == (
        f"{name} scored 0.857 on 2 held-out patient groups, which meets what this run asks of "
        f"a local model (0.850, every case 0.700, not below VISTA3D).{left} VISTA3D scored "
        f"0.857 on the same cases. Choose {name} wherever a model is chosen."
    )
    assert (candidate["held_out_groups"], candidate["own_cases"], candidate["passes"]) == (
        2,
        1,
        True,
    )
    (version,) = made.record()["versions"]
    score = version["scores"][-1]
    assert (score["cases"], score["groups"], score["own_cases"]) == (2, 2, 0)
    # The groups a comparison asks for are the ones it can score.
    made.settings(min_held_out=3)
    status = made.status()
    assert status["candidate"]["sentence"] == (
        f"{name} scored 0.857 on 2 held-out patient groups.{left} A comparison needs 3 "
        "held-out patient groups whose masks were not begun by the model."
    )
    too_few = (
        "A comparison needs 3 accepted held-out patient groups whose masks were not begun by "
        "the model, and there are 2. The accepted masks of 1 other held-out patient group "
        f"began as {name}'s own, so they are not scored."
    )
    compare = next(s for s in status["steps"] if s["action"] == "compare")
    assert (compare["available"], compare["sentence"]) == (False, too_few)
    assert made.preview("compare")["blocker"] == too_few


def test_a_comparison_stored_before_is_read_without_the_masks_that_began_as_the_versions_own(lab):
    made = lab(volumes=12)
    store = made.store
    made.start()
    held, training = made.places()
    made.shift = {made.specialist.id: 1, "monai-unet": 1}
    for asset_id in [*held[1:], *training[:4]]:
        made.accept(asset_id)
    made.run("train")
    (model,) = made.versions()
    name = model.name
    made.settings(treat_as_new=True)
    own_mask(made, held[0], model)

    def stored(cases):
        """A comparison as an earlier release kept it: every accepted held-out case,
        and no revision of the masks it scored."""
        comparison = LabelComparison(
            project_id=made.pid,
            label_id=SPLEEN,
            model_id=model.id,
            route="override",
            held_out_cases=len(cases),
            held_out_groups=len(cases),
            dice=0.95,
            cases=[CaseDice(asset_id=asset_id, dice=dice) for asset_id, dice in cases],
            dice_floor=0.85,
            min_held_out=2,
            case_floor=0.7,
        )
        with store.transaction() as session:
            session.insert(comparison)

    stored([(held[0], 1.0), (held[1], 0.9), (held[2], 0.88)])
    left = (
        f" The accepted mask of 1 other held-out case began as {name}'s own, so it is not scored."
    )
    candidate = made.status()["candidate"]
    # The score is the mean of the two cases that people drew, and not the stored 0.950.
    assert candidate["sentence"] == (
        f"{name} scored 0.890 on 2 held-out patient groups, which meets what this run asks of "
        f"a local model (0.850, every case 0.700).{left} Choose {name} wherever a model is "
        "chosen."
    )
    assert (candidate["dice"], candidate["held_out_groups"], candidate["own_cases"]) == (
        pytest.approx(0.89),
        2,
        1,
    )
    (version,) = made.record()["versions"]
    score = version["scores"][-1]
    assert (score["dice"], score["cases"], score["groups"], score["own_cases"]) == (
        pytest.approx(0.89),
        2,
        2,
        1,
    )
    assert score["lowest_dice"] == 0.88
    listed = len(version["scores"])
    # A stored comparison of that case alone is no score. New label says so, lists none,
    # and proposes the comparison again: two held-out groups can be scored.
    stored([(held[0], 1.0)])
    status = made.status()
    assert status["candidate"]["sentence"] == (
        f"{name} has no score on held-out cases yet: the accepted mask of the 1 held-out case "
        "it was scored on began as its own. A comparison needs 2 held-out patient groups "
        "whose masks were not begun by the model."
    )
    assert (status["candidate"]["dice"], status["candidate"]["passes"]) == (None, False)
    assert status["step"] == "compare"
    (version,) = made.record()["versions"]
    assert len(version["scores"]) == listed
    # The new comparison takes the two cases that people drew.
    plan = made.preview("compare")
    assert sorted(plan["asset_ids"]) == sorted(held[1:])
    assert plan["sentence"].endswith(f"to what was accepted.{left}")
    made.confirm(plan)
    latest = store.list(LabelComparison, made.pid)[-1]
    assert sorted(c.asset_id for c in latest.cases) == sorted(held[1:])
    assert {c.revision for c in latest.cases} == {1}
    assert made.status()["candidate"]["sentence"] == (
        f"{name} scored 0.857 on 2 held-out patient groups, which meets what this run asks of "
        f"a local model (0.850, every case 0.700).{left} Choose {name} wherever a model is "
        "chosen."
    )


def test_models_reads_an_evaluation_as_new_label_does(lab):
    made = lab(volumes=12)
    store = made.store
    made.start()
    held, training = made.places()
    # One held-out mask is the specialist's own, accepted as it is. People drew the others.
    made.shift = {made.specialist.id: 1, "monai-unet": 2}
    made.run("first", asset_ids=[held[0]])
    (proposal,) = store.list(Proposal, made.pid)
    send(made, held[0], proposal.id)
    for asset_id in [*held[1:], *training[:4]]:
        made.accept(asset_id)
    made.run("train")
    made.run("compare")
    (evaluation,) = store.list(Evaluation, made.pid)
    # The stored figure of the specialist rests on its own mask too.
    assert evaluation.baseline.per_class[SPLEEN] > 6 / 7 + 0.01
    (reading,) = made.client.get(made.prefix + "/evaluation-readings")
    assert (reading["evaluation_id"], reading["cases"]) == (evaluation.id, 3)
    # The version is scored on every case: none began as a mask of its training setup.
    assert reading["candidate"][str(SPLEEN)] == {
        "dice": evaluation.candidate.per_class[SPLEEN],
        "cases": 3,
        "own": 0,
    }
    assert reading["candidate_mean"] == evaluation.candidate.mean_dice
    # Its lowest case is the lowest of all three.
    assert reading["candidate_lowest"] == min(c.candidate_dice for c in evaluation.cases)
    # The specialist is scored on the two cases that people drew.
    assert reading["baseline"][str(SPLEEN)] == {"dice": pytest.approx(6 / 7), "cases": 2, "own": 1}
    assert reading["baseline_mean"] == pytest.approx(6 / 7)
    assert reading["candidate_excluded"] == []
    assert reading["baseline_excluded"] == [
        i for i, case in enumerate(evaluation.cases) if case.asset_id == held[0]
    ]
    # New label says the same of the same comparison.
    (version,) = made.record()["versions"]
    score = version["scores"][-1]
    theirs = reading["baseline"][str(SPLEEN)]
    assert (
        score["dice"],
        score["baseline_dice"],
        score["baseline_cases"],
        score["baseline_own"],
    ) == (
        reading["candidate"][str(SPLEEN)]["dice"],
        theirs["dice"],
        theirs["cases"],
        theirs["own"],
    )
    # The evaluation is left as it was stored.
    assert store.get(Evaluation, evaluation.id) == evaluation


def test_models_scores_no_model_on_masks_that_began_as_its_own(lab):
    made = lab(volumes=12)
    store = made.store
    made.start()
    held, training = made.places()
    made.shift = {"monai-unet": 1}
    # Every held-out mask is the specialist's own, accepted as it is.
    made.run("first", asset_ids=[*held, *training[:4]])
    proposals = {p.asset_id: p.id for p in store.list(Proposal, made.pid)}
    for asset_id in [*held, *training[:4]]:
        send(made, asset_id, proposals[asset_id])
    made.run("train")
    (model,) = made.versions()
    made.run("compare")
    (evaluation,) = store.list(Evaluation, made.pid)
    assert evaluation.baseline.per_class[SPLEEN] == 1
    (reading,) = made.client.get(made.prefix + "/evaluation-readings")
    assert reading["baseline"][str(SPLEEN)] == {"dice": None, "cases": 0, "own": 3}
    assert reading["baseline_mean"] is None
    assert reading["candidate"][str(SPLEEN)]["own"] == 0
    (version,) = made.record()["versions"]
    score = version["scores"][-1]
    assert (score["baseline_dice"], score["baseline_own"]) == (None, 3)

    # A comparison started from the Models page scores every held-out case, the ones
    # whose masks began as the trained model's own among them. It is read without them,
    # and the other model on the cases that are left.
    def stored(labels, cases):
        scores = ModelMetrics(per_class=dict.fromkeys(labels, 0.95), mean_dice=0.95)
        kept = Evaluation(
            project_id=made.pid,
            snapshot_id=None,
            candidate_id=model.id,
            baseline_id="another-model",
            candidate=scores,
            baseline=scores,
            eligible_labels=[],
            min_dice=0.85,
            min_improvement=0,
            validation_assets=[asset_id for asset_id, _, _ in cases],
            cases=[
                CaseComparison(
                    asset_id=asset_id,
                    revision=store.get(Asset, asset_id).revision,
                    candidate_dice=ours,
                    baseline_dice=theirs,
                    preview_key="none",
                )
                for asset_id, ours, theirs in cases
            ],
        )
        with store.transaction() as session:
            session.insert(kept)
        return kept

    for asset_id in training[4:6]:
        made.accept(asset_id)
    own_mask(made, training[6], model)
    cases = [(training[6], 1.0, 0.8), (training[4], 0.9, 0.86), (training[5], 0.88, 0.84)]
    one = stored([SPLEEN], cases)
    readings = {
        r["evaluation_id"]: r for r in made.client.get(made.prefix + "/evaluation-readings")
    }
    reading = readings[one.id]
    assert reading["candidate_excluded"] == reading["baseline_excluded"] == [0]
    assert reading["candidate"][str(SPLEEN)] == {"dice": pytest.approx(0.89), "cases": 2, "own": 1}
    assert reading["baseline"][str(SPLEEN)] == {"dice": pytest.approx(0.85), "cases": 2, "own": 0}
    assert (reading["candidate_mean"], reading["baseline_mean"]) == (
        pytest.approx(0.89),
        pytest.approx(0.85),
    )
    # The lowest case is one of the two that count: the case that began as the model's
    # own mask is no case of it.
    assert reading["candidate_lowest"] == 0.88
    # New label reads it the same way.
    (version,) = made.record()["versions"]
    score = next(s for s in version["scores"] if s.get("own_cases"))
    assert (score["dice"], score["cases"], score["own_cases"], score["baseline_dice"]) == (
        pytest.approx(0.89),
        2,
        1,
        pytest.approx(0.85),
    )
    # An evaluation of several labels kept one score for a case. The label whose masks
    # began as the model's own has no Dice that can be read on the other cases, and the
    # label that no model drew keeps its stored figure.
    two = stored([SPLEEN, LESION], cases)
    readings = {
        r["evaluation_id"]: r for r in made.client.get(made.prefix + "/evaluation-readings")
    }
    reading = readings[two.id]
    assert reading["candidate"][str(SPLEEN)] == {"dice": None, "cases": 2, "own": 1}
    assert reading["candidate"][str(LESION)] == {"dice": 0.95, "cases": 3, "own": 0}
    assert reading["candidate_mean"] == 0.95
    # A case's own Dice is of all its labels, so the case that is left out for one label
    # is no lowest case either.
    assert reading["candidate_lowest"] == 0.88


def test_a_mask_keeps_its_beginning_through_the_changes_that_people_make(http, lab):
    made = lab(volumes=12, labels=("Spleen",))
    store = made.store
    made.start(min_held_out=1)
    held, training = made.places()
    made.shift = {made.specialist.id: 1, "monai-unet": 1}
    made.run("first", asset_ids=held)
    proposals = {p.asset_id: p.id for p in store.list(Proposal, made.pid)}
    # A person corrects the first mask in a viewer before sending it.
    first = made.accept(held[0], proposal_id=proposals[held[0]], active_seconds=40, edits=3)
    assert first["proposal_id"] == proposals[held[0]]
    # The second is sent as it is, and the reviewer corrects it when accepting it.
    made.client.post(
        f"/api/assets/{held[1]}/review",
        {"base_revision": 0, "covered_labels": [0, SPLEEN], "proposal_id": proposals[held[1]]},
    )
    corrected = http.post(
        f"/api/assets/{held[1]}/review-complete",
        content=(made.truth(held[1]) * SPLEEN).astype(np.uint8).tobytes(),
        headers={
            "X-MONAILABEL-REVIEW": json.dumps({"base_revision": 1, "covered_labels": [0, SPLEEN]})
        },
    )
    assert corrected.status_code == 201, corrected.text
    assert (corrected.json()["revision"], corrected.json()["proposal_id"]) == (2, None)
    # The third is accepted as it is. Then a person changes it in a viewer, which keeps
    # the time it took, and it is accepted again.
    send(made, held[2], proposals[held[2]])
    changed = made.accept(held[2], active_seconds=25, edits=2)
    assert (changed["revision"], changed["proposal_id"]) == (2, None)
    for asset_id in training[:4]:
        made.accept(asset_id)
    made.run("train")
    (model,) = made.versions()
    scores = (
        f"Scores {model.name} and VISTA3D on 3 held-out accepted cases of 3 patient groups. "
        "Neither trained on them."
    )
    # All three began as the specialist's masks, whatever people changed.
    every = (
        f"{scores} Their accepted masks began as VISTA3D's own, so VISTA3D's score on them is "
        "not read."
    )
    assert made.preview("compare")["sentence"] == every
    made.run("compare")
    status = made.status()
    assert (status["candidate"]["baseline_dice"], status["candidate"]["baseline_own"]) == (None, 3)
    assert status["candidate"]["sentence"] == (
        f"{model.name} scored 0.857 on 3 held-out patient groups, which meets what this run "
        "asks of a local model (0.850, every case 0.700). Their accepted masks began as "
        "VISTA3D's own, so VISTA3D has no score of its own on them. Choose "
        f"{model.name} wherever a model is chosen."
    )
    # A mask that is imported in the place of one begins anew: nothing of it is the
    # specialist's. The comparison that was made keeps the revisions it scored.
    asset = store.get(Asset, held[2])
    imported = http.post(
        f"/api/assets/{held[2]}/mask-import",
        params={"name": "mask.nii", "base_revision": asset.revision},
        content=nifti_bytes((made.truth(held[2]) * SPLEEN).astype(np.uint8), asset.affine),
    )
    assert imported.status_code == 201, imported.text
    made.client.post(f"/api/annotations/{imported.json()['id']}/decision", {"verdict": "accepted"})
    assert made.preview("compare")["sentence"] == (
        f"{scores} The accepted masks of 2 of them began as VISTA3D's own, so VISTA3D's score "
        "is read on the others alone."
    )
    assert made.status()["candidate"]["baseline_own"] == 3
    # Restoring the revision that the specialist's mask became brings its beginning back.
    restored = made.client.post(
        f"/api/assets/{held[2]}/restore",
        {"annotation_id": changed["id"], "base_revision": 3, "reviewer": "me"},
    )
    made.client.post(f"/api/annotations/{restored['id']}/decision", {"verdict": "accepted"})
    assert made.preview("compare")["sentence"] == every


@pytest.mark.parametrize("delete_run", [False, True])
def test_promotion_rechecks_the_labels_current_case_floor(lab, delete_run):
    made = lab(volumes=12)
    made.start(min_held_out=3)
    made.shift = {made.specialist.id: 2}
    model, held, _ = trained(made, held_out=3)
    made.off = {made.number(held[1]): 3}
    made.run("compare")
    (evaluation,) = made.store.list(Evaluation, made.pid)
    assert evaluation.eligible_labels == [SPLEEN]
    made.rewrite(Project, made.pid, lambda p: p.update(defaults={SPLEEN: made.specialist.id}))
    project = made.store.get(Project, made.pid)
    request = {
        "evaluation_id": evaluation.id,
        "label_ids": [SPLEEN],
        "base_version": project.version,
    }
    refused = made.http.post(made.prefix + "/promote", json=request)
    assert refused.status_code == 422
    assert "lowest held-out Dice (0.571)" in refused.json()["detail"]
    assert made.store.get(Project, made.pid) == project
    assert made.store.list(Promotion, made.pid) == []
    if delete_run:
        settings = made.status()["settings"]
        made.client.request(
            "DELETE",
            made.agent(),
            {"base_version": settings["version"], "learner_id": settings["learner_id"]},
        )
        # A new run cannot relax the promotion rule on the previous model.
        made.start(case_floor=0)
        repeated = made.http.post(made.prefix + "/promote", json=request)
        assert repeated.status_code == 422 and repeated.json() == refused.json()
        return
    made.settings(case_floor=4 / 7)
    assert made.client.post(made.prefix + "/promote", request)["model_id"] == model.id
    assert made.store.get(Evaluation, evaluation.id) == evaluation


def test_promotion_requires_independent_evaluation_masks(lab):
    made = lab(volumes=12)
    made.start()
    held, training = made.places()
    made.shift = {made.specialist.id: 2}
    made.run("first", asset_ids=[held[0]])
    (proposal,) = made.store.list(Proposal, made.pid)
    send(made, held[0], proposal.id)
    for asset_id in [*held[1:], *training[:4]]:
        made.accept(asset_id)
    made.run("train")
    made.run("compare")
    (evaluation,) = made.store.list(Evaluation, made.pid)
    assert evaluation.eligible_labels == [SPLEEN]
    made.rewrite(Project, made.pid, lambda p: p.update(defaults={SPLEEN: made.specialist.id}))
    project = made.store.get(Project, made.pid)
    refused = made.http.post(
        made.prefix + "/promote",
        json={
            "evaluation_id": evaluation.id,
            "label_ids": [SPLEEN],
            "base_version": project.version,
        },
    )
    assert refused.status_code == 422
    assert "independent references" in refused.json()["detail"]
    from chat_fixture import request_tool

    reply = request_tool(
        made.http, made.pid, "Show evaluations", "inspect_workspace", collection="evaluations"
    )
    (listed,) = reply.json()["data"]["evaluations"]
    assert listed["eligible_labels"] == []
    assert listed["baseline"]["mean_dice"] == pytest.approx(5 / 7)
    assert listed["baseline"]["per_class"][str(SPLEEN)] == pytest.approx(5 / 7)
    assert made.store.get(Project, made.pid) == project


def test_a_promotion_rests_on_one_evaluation_or_one_comparison():
    change = {
        "project_id": "p",
        "model_id": "m",
        "label_ids": [1],
        "previous_defaults": {},
        "project_version": 2,
    }
    assert Promotion(**change, evaluation_id="e").comparison_id is None
    assert Promotion(**change, comparison_id="c").evaluation_id is None
    for evidence in ({}, {"evaluation_id": "e", "comparison_id": "c"}):
        with pytest.raises(ValidationError, match="one evaluation or one comparison"):
            Promotion(**change, **evidence)
    # A promotion that was stored before comparisons existed still reads.
    stored = Promotion(**change, evaluation_id="e").model_dump(mode="json")
    del stored["comparison_id"]
    assert Promotion.model_validate(stored).evaluation_id == "e"


@pytest.mark.parametrize("label", [SPLEEN, LESION])
def test_every_held_out_case_needs_its_own_dice_to_meet_what_the_run_asks(lab, label):
    made = lab(volumes=12)
    store = made.store
    made.start(label, min_held_out=3)
    # The specialist lies two voxels off. The trained version is exact, except on one
    # held-out case that it misses by three voxels: 4/7 on its own, inside a pooled 6/7.
    made.shift = {made.specialist.id: 2}
    model, held, _ = trained(made, label, held_out=3)
    assert len(held) == 3
    made.off = {made.number(held[1]): 3}
    made.run("compare", label)
    name, case = model.name, store.get(Asset, held[1]).name
    # Where the specialist was scored on the same cases, its score is said beside it.
    beside = " VISTA3D scored 0.714 on the same cases." if label == SPLEEN else ""
    hidden = (
        f"{name} scored 0.857 on held-out cases, but {case} scored 0.571 on its own, below "
        f"0.700.{beside} It trains again when more cases are accepted."
    )
    status = made.status(label)
    assert status["candidate"]["dice"] == pytest.approx(6 / 7)
    assert (status["candidate"]["passes"], status["candidate"]["sentence"]) == (False, hidden)
    # The comparison was read, so it is not proposed again.
    assert status["step"] != "compare"
    assert made.step("compare", label) == {
        "action": "compare",
        "available": True,
        "proposed": False,
        "sentence": hidden,
    }
    assert store.get(Project, made.pid).defaults == {}
    assert store.list(Promotion, made.pid) == []
    # The record names the case and its score. A new label's comparison keeps the Dice
    # that every case needed; an evaluation against a specialist has no place for it.
    line = made.record(label)["versions"][0]["scores"][-1]
    assert (line["lowest_case"], line["lowest_dice"]) == (case, pytest.approx(4 / 7))
    assert (line["dice_floor"], line["case_floor"]) == (0.85, None if label == SPLEEN else 0.7)
    # The floor is a setting, and the rule reads it as it stands. 0 leaves this part out.
    # A case that scores exactly the floor is not below it.
    for floor, passes in ((0.58, False), (4 / 7, True), (0.57, True), (0, True), (0.7, False)):
        made.settings(label, case_floor=floor)
        assert made.status(label)["candidate"]["passes"] is passes, floor
    made.settings(label, case_floor=0.7)
    assert made.status(label)["candidate"]["sentence"] == hidden
    # The version draws that case right now. Compared again it meets what the run asks,
    # and the sentence names both floors. No default is written.
    made.off = {}
    made.run("compare", label)
    asked = "0.850, every case 0.700" + (", not below VISTA3D" if label == SPLEEN else "")
    use = f"Choose {name if label == SPLEEN else 'it'} wherever a model is chosen."
    assert made.status(label)["candidate"]["sentence"] == (
        f"{name} scored 1.000 on 3 held-out patient groups, which meets what this run asks of "
        f"a local model ({asked}).{beside} {use}"
    )
    # With the floor for each case left out, the sentence does not name it.
    made.settings(label, case_floor=0)
    assert (
        f"({asked.replace(', every case 0.700', '')})"
        in (made.status(label)["candidate"]["sentence"])
    )
    assert store.get(Project, made.pid).defaults == {}
    assert store.list(Promotion, made.pid) == []


@pytest.mark.parametrize("label", [SPLEEN, LESION])
def test_a_comparison_that_kept_no_score_for_each_case_does_not_pass(lab, label):
    made = lab(volumes=10)
    store = made.store
    made.start(label)
    made.shift = {made.specialist.id: 1}
    model, _, _ = trained(made, label, held_out=2)
    made.run("compare", label)
    assert made.status(label)["candidate"]["passes"] is True
    kind, own = (Evaluation, "candidate_dice") if label == SPLEEN else (LabelComparison, "dice")
    (evidence,) = store.list(kind, made.pid)
    assert len(evidence.cases) == 2

    def earlier(data):
        """As a release stored it before each case's own Dice was kept."""
        del data["cases"]
        data.pop("case_floor", None)

    made.rewrite(kind, evidence.id, earlier)
    unread = (
        f"{model.name} scored 1.000 on held-out cases, but that comparison kept no score for "
        "each case. Compare it again."
    )
    status = made.status(label)
    assert (status["candidate"]["passes"], status["candidate"]["sentence"]) == (False, unread)
    # What cannot be read does not pass. Compare is where the label stands again.
    assert (status["step"], status["sentence"]) == ("compare", unread)
    assert made.step("compare", label) == {
        "action": "compare",
        "available": True,
        "proposed": True,
        "sentence": unread,
    }
    line = made.record(label)["versions"][0]["scores"][-1]
    assert (line["lowest_case"], line["lowest_dice"], line["case_floor"]) == (None, None, None)
    # With the floor at 0 no case is read, and the pooled figures decide alone.
    made.settings(label, case_floor=0)
    status = made.status(label)
    assert (status["step"], status["candidate"]["passes"]) == ("first", True)
    made.settings(label, case_floor=0.7)
    # Compared again, every case has its score and the version passes.
    made.run("compare", label)
    status = made.status(label)
    assert (status["step"], status["candidate"]["passes"]) == ("first", True)
    # A held-out case without the label has no Dice of its own. It is not counted against
    # the floor, and the cases that have one still are.
    newest = store.list(kind, made.pid)[-1]
    made.rewrite(kind, newest.id, lambda data: data["cases"][0].update({own: None}))
    assert made.status(label)["candidate"]["passes"] is True
    made.rewrite(kind, newest.id, lambda data: data["cases"][1].update({own: 0.2}))
    low = store.get(Asset, store.get(kind, newest.id).cases[1].asset_id).name
    beside = " VISTA3D scored 0.857 on the same cases." if label == SPLEEN else ""
    assert made.status(label)["candidate"]["sentence"] == (
        f"{model.name} scored 1.000 on held-out cases, but {low} scored 0.200 on its own, "
        f"below 0.700.{beside} It trains again when more cases are accepted."
    )


def test_a_default_that_an_earlier_release_made_is_kept_as_what_happened(lab):
    made = lab(volumes=6)
    store = made.store
    made.start(min_held_out=1)
    held, training = made.places()
    for asset_id in [*training, *held]:
        made.accept(asset_id)
    made.shift = {made.specialist.id: 1}
    made.run("train")
    made.run("compare")
    (model,) = made.versions()
    (evaluation,) = store.list(Evaluation, made.pid)
    # An earlier release of New label made a version the default by itself, recorded the
    # change, and then annotated the remaining cases with it.
    with store.transaction() as session:
        promotion = made.service.label_agent.learning.record_promotion(
            session, session.get(Project, made.pid), model.id, [SPLEEN], evaluation_id=evaluation.id
        )
        at = promotion.created_at
        session.insert(
            LabelCourse(
                id=record_id(made.pid, SPLEEN),
                project_id=made.pid,
                label_id=SPLEEN,
                taken={
                    "default": StepTaken(action="default", at=at, by="admin"),
                    "rest": StepTaken(action="rest", at=at, by="admin", held="Held.", ran=False),
                },
                history=[StepTaken(action="default", at=at, by="admin")],
            )
        )
    assert store.get(Project, made.pid).defaults == {SPLEEN: model.id}
    # The record keeps it as what happened, and holds no step that is no longer taken.
    record = made.record()
    assert record["versions"][0]["made_default"] == [
        {"at": at.isoformat().replace("+00:00", "Z"), "replaced": None, "restored": False}
    ]
    assert "default" not in record["versions"][0]
    assert [step["action"] for step in record["taken"]] == ["default"]
    assert record["held"] == []
    # New label takes nothing from that default and offers nothing about it: the run
    # still makes its masks with the specialist it started with.
    status = made.status()
    assert "restore" not in status and status["step"] == "done"
    made.add(1)
    status = made.status()
    assert status["step"] == "first" and made.preview("first")["model"] == "VISTA3D"
    assert "rest" not in [step["action"] for step in status["steps"]]
    # The change is undone where defaults are chosen, and the record says that it was.
    made.client.post(f"/api/promotions/{promotion.id}/rollback")
    assert store.get(Project, made.pid).defaults == {}
    assert made.record()["versions"][0]["made_default"][0]["restored"] is True


def test_a_new_label_is_compared_here_with_how_close_its_first_annotations_were(http, lab):
    made = lab(volumes=10)
    store = made.store
    made.start()
    held, training = made.places()
    made.shift = {made.specialist.id: 1, "monai-unet": 1}
    made.run("first", limit=4)
    proposals = {p.asset_id: p.id for p in store.list(Proposal, made.pid)}
    assert sorted(proposals) == sorted([*held, *training[:2]])
    # A person corrects each first annotation before it is accepted.
    for asset_id, proposal_id in proposals.items():
        made.accept(asset_id, proposal_id=proposal_id)
    for asset_id in training[2:4]:
        made.accept(asset_id)
    made.run("train")
    (model,) = made.versions()
    # From here on the label is treated as new: the specialist is no part of the comparison.
    made.settings(treat_as_new=True)
    status = made.status()
    assert (status["route"], status["step"]) == ("override", "compare")
    assert made.status()["candidate"]["sentence"] == (
        f"{model.name} has no score on held-out cases yet."
    )
    plan = made.preview("compare")
    assert plan["route"] == "override"
    assert plan["sentence"] == (
        f"Scores {model.name} on 2 held-out accepted cases of 2 patient groups, which it did "
        "not train on, and measures how close the first annotations of 2 of those cases were "
        "to what was accepted."
    )
    assert (plan["leaves"], plan["remote"], plan["asset_ids"]) == (NOTHING_LEAVES, False, held)
    assert store.list(LabelComparison, made.pid) == []
    made.predicted.clear()
    run = made.confirm(plan)
    job = store.get(Job, run["job_id"])
    assert job.kind == "label_compare"
    assert job.request == {
        "label_id": SPLEEN,
        "model_id": model.id,
        "user_id": made.client.get("/api/auth/me")["id"],
    }
    # Only the trained version ran, on the held-out cases, and nothing was sent anywhere.
    assert made.predicted == [model.id] * 2
    assert made.sent() == []
    logs = made.client.get(f"/api/jobs/{job.id}/logs")
    assert any("Nothing leaves this server." in e["message"] for e in logs["entries"])
    (comparison,) = store.list(LabelComparison, made.pid)
    scored = comparison.cases
    # The job says what the Models page shows of it: the pooled Dice and the lowest case.
    assert (job.result["dice"], job.result["lowest_dice"]) == (
        pytest.approx(6 / 7),
        pytest.approx(6 / 7),
    )
    assert comparison.model_dump(exclude={"id", "created_at"}) == {
        "project_id": made.pid,
        "label_id": SPLEEN,
        "model_id": model.id,
        "route": "override",
        "held_out_cases": 2,
        "held_out_groups": 2,
        "dice": pytest.approx(6 / 7),
        # The specialist's masks were one voxel from what the person accepted.
        "first_dice": pytest.approx(6 / 7),
        "first_cases": 2,
        "first_models": ["VISTA3D"],
        # Each held-out case's own Dice is kept beside the pooled one.
        # With the revision of the accepted mask that was scored.
        "cases": [
            {"asset_id": s.asset_id, "dice": pytest.approx(6 / 7), "revision": 1} for s in scored
        ],
        "dice_floor": 0.85,
        "min_held_out": 2,
        "case_floor": 0.7,
    }
    assert sorted(s.asset_id for s in scored) == sorted(held)
    # No evaluation against the specialist was made, and none is needed for the rule.
    assert store.list(Evaluation, made.pid) == []
    passed = (
        f"{model.name} scored 0.857 on 2 held-out patient groups, which meets what this run "
        "asks of a local model (0.850, every case 0.700). Choose it wherever a model is chosen."
    )
    status = made.status()
    assert status["candidate"]["baseline"] is None and status["candidate"]["passes"] is True
    assert status["candidate"]["sentence"] == passed
    # The record keeps the held-out case that scored lowest on its own with the comparison.
    lowest = min(a["name"] for a in made.assets if a["id"] in held)
    line = made.record()["versions"][0]["scores"][-1]
    assert (line["kind"], line["lowest_case"], line["lowest_dice"]) == (
        "comparison",
        lowest,
        pytest.approx(6 / 7),
    )
    # The floor is a setting, and the rule reads it as it stands.
    made.settings(dice_floor=0.9)
    below = (
        f"{model.name} scored 0.857 on held-out cases, below 0.900. It trains again when more "
        "cases are accepted."
    )
    assert made.status()["candidate"]["sentence"] == below
    made.settings(dice_floor=0.85)
    assert made.status()["candidate"]["sentence"] == passed
    # Meeting what the run asks changes no default and records no change of one.
    assert store.get(Project, made.pid).defaults == {}
    assert store.list(Promotion, made.pid) == []
    # A second comparison cannot start while one runs, and a repeated key is the same job.
    body = made.body(made.preview("compare"))
    first = http.post(made.agent() + "/run", json=body, headers={"Idempotency-Key": "c-1"})
    again = http.post(made.agent() + "/run", json=body, headers={"Idempotency-Key": "c-1"})
    assert first.status_code == 200 and again.json() == first.json()
    made.client.wait(first.json()["job_id"])
    assert len(store.list(LabelComparison, made.pid)) == 2


def test_a_label_without_first_annotations_is_scored_on_held_out_cases_alone(lab):
    made = lab(volumes=10)
    made.start(LESION)
    made.shift["monai-unet"] = 2
    model, held, _ = trained(made, LESION, held_out=2)
    plan = made.preview("compare", LESION)
    assert plan["route"] == "unknown"
    assert plan["sentence"] == (
        f"Scores {model.name} on 2 held-out accepted cases of 2 patient groups, which it did "
        "not train on, and measures how close the first annotations of 0 of those cases were "
        "to what was accepted."
    )
    run = made.confirm(plan, LESION)
    (comparison,) = made.store.list(LabelComparison, made.pid)
    assert (comparison.route, comparison.first_dice, comparison.first_cases) == ("unknown", None, 0)
    assert comparison.dice == pytest.approx(5 / 7)
    logs = made.client.get(f"/api/jobs/{run['job_id']}/logs")
    assert any(
        "None of these cases has a stored first annotation." in e["message"]
        for e in logs["entries"]
    )
    below = (
        f"{model.name} scored 0.714 on held-out cases, below 0.850. It trains again when more "
        "cases are accepted."
    )
    status = made.status(LESION)
    assert (status["candidate"]["sentence"], status["candidate"]["passes"]) == (below, False)
    assert made.store.get(Project, made.pid).defaults == {}


def test_one_group_one_held_out_case_and_one_first_annotation_are_said_of_one(lab):
    made = lab(volumes=10)
    made.start(min_held_out=1)
    held, training = made.places()
    made.shift = {made.specialist.id: 1, "monai-unet": 1}
    # The specialist makes the first annotation of one held-out case, and a person corrects it.
    made.run("first", limit=1)
    (proposal,) = made.store.list(Proposal, made.pid)
    assert proposal.asset_id == held[0]
    made.accept(held[0], proposal_id=proposal.id)
    made.accept(training[0])
    _, run = made.run("train")
    (model,) = made.versions()
    logs = made.logs(run["job_id"])
    assert f"{model.name} · monai-unet · scratch · 1 training sample from 1 source file." in logs
    assert "1 epoch × 1 step · batch size 2 · learning rate 0.001." in logs
    assert made.step("train")["sentence"] == (
        f"{model.name} was trained on 1 patient group; 1 of its training groups is accepted "
        "now. Training is proposed again at 2."
    )
    plan = made.preview("compare")
    assert plan["sentence"] == (
        f"Scores {model.name} and VISTA3D on 1 held-out accepted case of 1 patient group. "
        "Neither trained on it. Its accepted mask began as VISTA3D's own, so VISTA3D's score on "
        "it is not read."
    )
    assert (
        f"Comparing {model.name} with VISTA3D on 1 held-out case. Labels: Spleen."
    ) in made.logs(made.confirm(plan)["job_id"])
    made.settings(treat_as_new=True)
    plan = made.preview("compare")
    assert plan["sentence"] == (
        f"Scores {model.name} on 1 held-out accepted case of 1 patient group, which it did not "
        "train on, and measures how close the first annotation of that case was to what was "
        "accepted."
    )
    assert (
        f"{model.name}: Dice 0.8571. The first annotation of this case: Dice 0.8571 against "
        "what was accepted."
    ) in made.logs(made.confirm(plan)["job_id"])
    # A second held-out case that a person drew has no first annotation.
    made.accept(held[1])
    assert made.preview("compare")["sentence"] == (
        f"Scores {model.name} on 2 held-out accepted cases of 2 patient groups, which it did "
        "not train on, and measures how close the first annotation of 1 of those cases was to "
        "what was accepted."
    )
    # Both are submitted again, and neither is accepted until a reviewer has decided.
    for asset_id in held:
        made.submit(asset_id)
    assert made.step("compare")["sentence"] == (
        "0 of 1 held-out patient group is accepted. The comparison needs more."
    )


def test_a_label_reads_the_same_until_something_changes(lab):
    """The dialog reads a label every few seconds and draws it again when the read differs.
    A label whose settings nobody saved must not differ by the time of the read."""
    made = lab(volumes=4)
    store = made.store
    first = made.status()
    time.sleep(0.02)
    assert made.status() == first
    assert first["settings"]["created_at"] == made.client.get(made.prefix)["created_at"]
    # Saved settings are as old as their first save, and then read the same as well.
    before = datetime.now(UTC)
    made.settings(train_at=6)
    assert store.get(LabelWork, record_id(made.pid, SPLEEN)).created_at >= before
    saved = made.status()
    time.sleep(0.02)
    assert made.status() == saved


def test_settings_are_saved_against_the_version_that_was_shown(http, client, lab):
    made = lab(volumes=4)
    store = made.store
    me = client.get("/api/auth/me")["id"]
    saved = made.settings(train_at=6, dice_floor=0.9)
    assert (saved["version"], saved["train_at"], saved["dice_floor"]) == (1, 6, 0.9)
    assert store.get(LabelWork, record_id(made.pid, SPLEEN)).train_at == 6
    # A write against an older version is refused, and so is a value out of range.
    assert made.refuse_settings(base_version=0, train_at=7) == (409, SETTINGS_CHANGED)
    for wrong in (
        {"train_at": 1},
        {"held_out_percent": 60},
        {"held_out_percent": 0},
        {"dice_floor": 1.5},
        {"case_floor": 1.5},
        {"case_floor": -0.1},
        {"min_held_out": 0},
        {"retrain_growth_percent": 5},
        {"recipe": "pixel-gaussian"},
        {"no_such_setting": 1},
    ):
        assert made.refuse_settings(**wrong)[0] == 422, wrong
    assert made.refuse_settings(recipe="nnunet-v2") == (422, NEEDS_MODALITY)
    assert made.refuse_settings(recipe_settings={"no_such_setting": 1})[0] == 422
    assert made.status()["settings"] == saved
    # The floor for each held-out case is a setting like the others. 0 leaves that part of
    # the rule out: it is a value that is saved, not a field that was left empty.
    assert made.settings(case_floor=0.6)["case_floor"] == 0.6
    without = made.settings(case_floor=0)
    assert without["case_floor"] == 0
    assert store.get(LabelWork, record_id(made.pid, SPLEEN)).case_floor == 0
    # Settings that were stored before the floor existed load with its default.
    made.rewrite(LabelWork, without["id"], lambda data: data.pop("case_floor"))
    assert made.status()["settings"] == without | {"case_floor": 0.7}
    # nnU-Net is the advanced choice: it is chosen with the modality it plans for.
    advanced = made.settings(recipe="nnunet-v2", modality="CT")
    assert (advanced["recipe"], advanced["modality"]) == ("nnunet-v2", "CT")
    plan = made.preview("start")
    assert plan["blocker"] is None
    assert plan["sentence"].startswith('Creates the training setup "Spleen local model" (nnU-Net)')
    # nnU-Net has no such setting, and the preview does not claim it.
    assert "pieces" not in plan["sentence"]
    made.settings(recipe="monai-unet", modality=None)
    # A label of any number of parts keeps every piece: the recipe's setting says so,
    # the preview stops promising otherwise, and a value the recipe does not know is refused.
    made.settings(recipe_settings={"pieces": "all"})
    assert "pieces" not in made.preview("start")["sentence"]
    assert made.refuse_settings(recipe_settings={"pieces": "largest"})[0] == 422
    made.settings(recipe_settings={})
    assert (
        'Each version keeps at most as many separate pieces of "Spleen" as its training masks have.'
    ) in made.preview("start")["sentence"]
    # Run settings saved for the label win over the ones a new setup would get, and scans
    # of a body region are resampled so that a crop covers a good part of them.
    agent = http.app.state.services.label_agent
    work = LabelWork.model_validate(made.settings(recipe_settings={"epochs": 7}))
    scans = [
        a.model_copy(update={"spatial_shape": [512, 512, 90], "affine": np.diag([0.8, 0.8, 5, 1])})
        for a in store.list(Asset, made.pid)
        if a.kind == "volume3d"
    ]
    assert scans and agent._recipe(work, scans) == {
        "epochs": 7,
        "steps_per_epoch": 100,
        "batch_size": 2,
        "spacing": 2.0,
        "patch_size": 96,
        "pieces": "as-trained",
    }
    assert "A run is 7 epochs of 100 steps." in made.preview("start")["sentence"]
    made.settings(recipe_settings={})
    # What a check sends and whether it corrects are settings like the others.
    checking = made.settings(check_slices="every", correct_flagged=False)
    assert (checking["check_slices"], checking["correct_flagged"]) == ("every", False)
    work = store.get(LabelWork, record_id(made.pid, SPLEEN))
    assert (work.check_slices, work.correct_flagged) == ("every", False)
    assert made.refuse_settings(check_slices="most")[0] == 422
    assert made.refuse_settings(correct_flagged="sometimes")[0] == 422
    restored = made.settings(check_slices="few", correct_flagged=True)
    assert (restored["check_slices"], restored["correct_flagged"]) == ("few", True)
    # Auto-accept is switched on by a manager who confirms it, and the record says who.
    assert made.refuse_settings(auto_accept=True) == (422, CONFIRM_AUTO_ACCEPT)
    assert made.status()["settings"]["auto_accept"] is False
    on = made.settings(auto_accept=True, confirm_auto_accept=True)
    assert (on["auto_accept"], on["auto_accept_by"]) == (True, me)
    switched = datetime.fromisoformat(on["auto_accept_at"])
    assert abs((datetime.now(UTC) - switched).total_seconds()) < 60
    # Saving something else keeps who switched it on.
    kept = made.settings(train_at=5)
    assert (kept["auto_accept_by"], kept["auto_accept_at"]) == (me, on["auto_accept_at"])
    off = made.settings(auto_accept=False)
    assert (off["auto_accept"], off["auto_accept_by"], off["auto_accept_at"]) == (False, None, None)
    # Once the training setup exists, what it was created with is fixed.
    made.settings(recipe_settings=TINY)
    made.run("start")
    fixed = (
        'The training setup of "Spleen" exists, so its recipe and held-out share are fixed. '
        "Delete Spleen local model under Models to choose again."
    )
    for change in (
        {"held_out_percent": 30},
        {"recipe": "nnunet-v2", "modality": "CT"},
        {"recipe_settings": {**TINY, "epochs": 2}},
    ):
        assert made.refuse_settings(**change) == (422, fixed), change
    assert made.settings(train_at=8, held_out_percent=20)["train_at"] == 8
    learner = store.get(Learner, store.get(LabelWork, record_id(made.pid, SPLEEN)).learner_id)
    # With the setup gone from Models, New label starts again and a manager chooses again.
    with store.transaction() as session:
        session.update(learner.model_copy(update={"archived": True}))
    status = made.status()
    assert (status["step"], status["learner"], status["held_out_assets"]) == ("start", None, [])
    assert made.settings(held_out_percent=50)["held_out_percent"] == 50
    made.run("start")
    again = made.status()["learner"]
    assert again["id"] != learner.id and len(made.status()["held_out_assets"]) == 2


PASSED = CheckOutcome(planned=3, passed=[4, 7, 10], ends=[4, 10])


def switched_on(**changes):
    return LabelWork(
        id="p-label-1",
        project_id="p",
        label_id=1,
        auto_accept=True,
        auto_accept_by="manager",
        auto_accept_at=datetime.now(UTC),
    ).model_copy(update=changes)


@pytest.mark.parametrize(
    ("settings", "membership", "outcome", "sentence"),
    [
        (switched_on(), "training", PASSED, None),
        (switched_on(auto_accept=False), "training", PASSED, "Auto-accept is off."),
        # A setting that nobody is recorded to have switched on is not on.
        (switched_on(auto_accept_by=None), "training", PASSED, "Auto-accept is off."),
        (switched_on(auto_accept_at=None), "training", PASSED, "Auto-accept is off."),
        (switched_on(), "held_out", PASSED, "Held-out cases always need a person."),
        (switched_on(), "evaluation_only", PASSED, "Evaluation-only cases always need a person."),
        (switched_on(), "unassigned", PASSED, "This case has no place in the split yet."),
        (switched_on(), "training", None, "No check ran on this case."),
        (switched_on(), "training", CheckOutcome(planned=0), "No check ran on this case."),
        (
            switched_on(),
            "training",
            PASSED.model_copy(update={"passed": [4, 10], "flagged": [7]}),
            "A checked slice was flagged.",
        ),
        (
            switched_on(),
            "training",
            PASSED.model_copy(update={"passed": [4, 10], "unanswered": 1}),
            "A checked slice was not judged.",
        ),
        (
            switched_on(),
            "training",
            PASSED.model_copy(update={"unanswered": 1}),
            "A checked slice was not judged.",
        ),
        # A check that stopped before the last slice looked at too few.
        (
            switched_on(),
            "training",
            PASSED.model_copy(update={"passed": [4, 10]}),
            "The check did not look at every slice.",
        ),
        # A slice that was drawn again and passed its second look counts as looked at.
        (
            switched_on(),
            "training",
            PASSED.model_copy(update={"passed": [4, 10], "corrected": [7]}),
            None,
        ),
        # The ends of a label have to pass as they were generated.
        (
            switched_on(),
            "training",
            PASSED.model_copy(update={"passed": [7, 10], "corrected": [4]}),
            "The first and last slices of the label did not all pass as generated.",
        ),
        # Every answer passed, but the last slice of the label was not among those checked.
        (
            switched_on(),
            "training",
            PASSED.model_copy(update={"ends": [4, 11]}),
            "The first and last slices of the label did not all pass as generated.",
        ),
        (
            switched_on(),
            "training",
            PASSED.model_copy(update={"ends": []}),
            "The first and last slices of the label did not all pass as generated.",
        ),
    ],
)
def test_auto_accept_qualifies_only_a_training_case_whose_every_checked_slice_passed(
    settings, membership, outcome, sentence
):
    assert auto_accept_refusal(settings, membership, outcome) == sentence


def advice(index, verdict="looks_right", label_id=1, **more):
    return {"label_id": label_id, "index": index, "verdict": verdict, **more}


def test_a_check_is_read_against_the_case_wherever_it_is_unclear():
    entry = {
        "planned": 6,
        "advice": [
            advice(4),
            advice(5, "needs_correction", correction={"outcome": "corrected"}),
            advice(6, "needs_correction", correction={"outcome": "removed"}),
            advice(7, "needs_correction", correction={"outcome": "kept", "reason": "x"}),
            advice(8, "needs_correction"),
            advice(9, "cannot_tell"),
            # Another label's slices are not this label's.
            advice(4, label_id=2),
            # Nothing of these is plainly a pass.
            advice(None),
            advice(True),
            advice(10, "something else"),
            "not an answer",
        ],
        "ends": [
            {"label_id": 1, "slices": [4, 10, True, "5"]},
            {"label_id": 2, "slices": [3]},
            "nothing",
        ],
    }
    assert outcome_of(entry, 1) == CheckOutcome(
        planned=6, passed=[4], corrected=[5, 6], flagged=[7, 8], unanswered=5, ends=[4, 10]
    )
    assert outcome_of(entry, 2) == CheckOutcome(planned=6, passed=[4], unanswered=1, ends=[3])
    for broken in ({}, {"planned": "6"}, {"planned": -1, "advice": {}, "ends": 4}):
        assert outcome_of(broken, 1) == CheckOutcome(planned=0)


def check_job(status="succeeded", kind="mask_check", **entry):
    return Job(
        project_id="p",
        kind=kind,
        status=status,
        request={},
        result={"checks": [{"proposal_id": "a", "planned": 2, "advice": [1, 2]} | entry, "odd"]},
    )


def test_a_mask_was_looked_at_only_by_a_check_that_finished_it():
    assert sorted(looked_at([check_job()])) == ["a"]
    # The corrected mask is named by the check that made it.
    assert sorted(looked_at([check_job(correction={"proposal_id": "b"})])) == ["a", "b"]
    assert looked_at([check_job(status="running")]) == {}
    assert looked_at([check_job(kind="batch_annotate")]) == {}
    # A check that stopped inside a case did not look at it.
    assert looked_at([check_job(status="failed", advice=[1])]) == {}
    assert sorted(looked_at([check_job(status="failed")])) == ["a"]
    for broken in ({"planned": None}, {"advice": None}, {"proposal_id": 7}):
        assert looked_at([check_job(**broken)]) == {}
    job = Job(
        project_id="p", kind="mask_check", status="succeeded", request={}, result={"checks": "none"}
    )
    assert looked_at([job]) == {}
    # The newest check of a mask stands.
    old, new = check_job(planned=2), check_job(planned=3, advice=[1, 2, 3])
    assert looked_at([old, new])["a"]["planned"] == 3


def switch_on(made, label=SPLEEN):
    """Turn auto-accept on and return the day on which it was."""
    saved = made.settings(label, auto_accept=True, confirm_auto_accept=True)
    at = datetime.fromisoformat(saved["auto_accept_at"])
    return f"{at.day} {at:%B %Y} (UTC)"


def entries(job):
    return {entry["asset_id"]: entry.get("auto_accept") for entry in job.result["checks"]}


def test_auto_accept_takes_the_training_cases_whose_every_slice_passed(http, lab):
    made = lab(volumes=10)
    store = made.store
    reader = made.stand_ins()
    before = generated(made, 4)
    held, training = made.places()
    me = made.me()
    assert made.status()["auto_accept_by"] is None
    day = switch_on(made)
    status = made.status()
    assert status["auto_accept_by"] == me["username"] == "owner"
    assert status["settings"]["auto_accept_by"] == me["id"]
    plan = made.preview("check")
    # With the setting on the check sends every annotated slice, whatever its own setting
    # says: the rule needs the first and last slices of the label.
    assert status["settings"]["check_slices"] == "few"
    assert (plan["check"]["slices"], plan["check"]["second"], plan["images"]) == (32, 16, 48)
    assert plan["accepts"] == (
        f"Auto-accept has been on since {day}, turned on by owner. Training cases whose every "
        "checked slice passes, the "
        "label's first and last slices among them, are submitted and accepted without a "
        "person. Held-out and evaluation-only cases always wait for a person. 2 of these 4 "
        "masks are of training cases. With auto-accept on the check sends every annotated "
        "slice."
    )
    # The preview no longer says that nothing is accepted.
    assert plan["sentence"] == (
        f'Astra looks at 32 slices of 4 generated masks of "Spleen". {CHECK_CORRECTS}'
    )
    assert made.refused(plan) == (422, UNCONFIRMED)
    assert store.list(Annotation, made.pid) == [] and reader.looks == []
    run = made.confirm(plan)
    job = store.get(Job, run["job_id"])
    assert job.request["label_agent"] == {"label_id": SPLEEN, "auto_accept": True}
    assert job.request["slices"] == "every" and len(reader.looks) == 32
    annotations = {a.asset_id: a for a in store.list(Annotation, made.pid)}
    decisions = {d.asset_id: d for d in store.list(ReviewDecision, made.pid)}
    records = {r.asset_id: r for r in store.list(AutoAcceptance, made.pid)}
    # The two training cases, and neither held-out case.
    assert sorted(annotations) == sorted(decisions) == sorted(records) == sorted(training[:2])
    comment = (
        "Accepted by New label without a person, under the auto-accept setting of owner, "
        f'on since {day}. Astra passed all 8 annotated slices of "Spleen", its first and '
        "last slices among them."
    )
    for asset_id in training[:2]:
        annotation, decision, record = (
            annotations[asset_id],
            decisions[asset_id],
            records[asset_id],
        )
        # No account submitted or reviewed it: the reviewer is no account at all.
        assert (annotation.reviewer, annotation.proposal_id, annotation.covered_labels) == (
            AUTO_REVIEWER,
            before[asset_id].id,
            [0, SPLEEN],
        )
        assert (decision.reviewer_id, decision.verdict, decision.comment) == (
            "new-label",
            "accepted",
            comment,
        )
        assert (decision.annotation_id, decision.revision) == (annotation.id, 1)
        assert record.model_dump(exclude={"id", "created_at", "turned_on_at"}) == {
            "project_id": made.pid,
            "label_id": SPLEEN,
            "asset_id": asset_id,
            "annotation_id": annotation.id,
            "decision_id": decision.id,
            "proposal_id": before[asset_id].id,
            "manager_id": me["id"],
            "manager": "owner",
            "settings_version": status["settings"]["version"],
            "confirmed_by": me["id"],
            "job_id": job.id,
            "model_id": made.astra.id,
            "model": "Astra",
            "corrector": None,
            "slices": SLICES,
            "corrected": [],
            "ends": ENDS,
        }
        assert record.turned_on_at == datetime.fromisoformat(status["settings"]["auto_accept_at"])
        assert store.get(Asset, asset_id).annotation_id == annotation.id
        assert store.get(Proposal, before[asset_id].id).status == "accepted"
    assert entries(job) == {
        **{
            asset_id: {
                "accepted": True,
                "annotation_id": annotations[asset_id].id,
                "decision_id": decisions[asset_id].id,
            }
            for asset_id in training[:2]
        },
        **{
            asset_id: {"accepted": False, "reason": "Held-out cases always need a person."}
            for asset_id in held
        },
    }
    logs = made.logs(job.id)
    for asset_id in training[:2]:
        name = store.get(Asset, asset_id).name
        assert (
            f"{name}: submitted and accepted without a person, under the auto-accept setting "
            "of owner." in logs
        )
    for asset_id in held:
        name = store.get(Asset, asset_id).name
        assert f"{name}: left for a person. Held-out cases always need a person." in logs
        assert store.get(Proposal, before[asset_id].id).status == "pending"
    status = made.status()
    assert (status["cases"]["accepted"], status["cases"]["generated"]) == (
        {"total": 2, "held_out": 0},
        {"total": 2, "held_out": 2},
    )
    assert status["groups"]["accepted_training"] == 2
    # Reviews lists the decision with its comment, and the record says who decided.
    listed = made.client.get(made.prefix + "/decisions")
    assert sorted((d["reviewer_id"], d["comment"]) for d in listed) == [("new-label", comment)] * 2
    record = made.record()
    assert record["auto_accepted"] == 2
    assert [
        (c["asset_id"], c["automatic"], c["seconds"], c["edits"], c["held_out"])
        for c in record["corrections"]
    ] == [
        (asset_id, "New label, under the auto-accept setting of owner", None, None, False)
        for asset_id in sorted(training[:2], key=lambda a: decisions[a].created_at)
    ]
    # An export carries the decision as it stands.
    exported = made.client.post(
        made.prefix + "/exports", {"asset_ids": [training[0]], "annotations": "latest"}
    )
    made.client.wait(exported["id"])
    archive = ZipFile(io.BytesIO(http.get(f"/api/jobs/{exported['id']}/export").content))
    review = json.loads(archive.read("manifest.json"))["assets"][0]["annotations"][-1]["review"]
    assert (review["reviewer_id"], review["verdict"], review["comment"]) == (
        "new-label",
        "accepted",
        comment,
    )
    # A manager undoes it the way any decision is undone.
    undone = made.client.post(
        made.prefix + "/review-decisions",
        {
            "items": [
                {
                    "annotation_id": annotations[training[0]].id,
                    "decision_id": decisions[training[0]].id,
                }
            ],
            "verdict": "pending",
        },
    )
    assert [(d["reviewer_id"], d["verdict"]) for d in undone] == [(me["id"], "pending")]
    status = made.status()
    assert (status["cases"]["accepted"]["total"], status["cases"]["submitted"]["total"]) == (1, 1)
    record = made.record()
    assert record["auto_accepted"] == 1
    assert [c["asset_id"] for c in record["corrections"]] == [training[1]]
    # A person accepts it again: the decision that stands is theirs.
    made.client.post(
        f"/api/annotations/{annotations[training[0]].id}/decision", {"verdict": "accepted"}
    )
    record = made.record()
    assert record["auto_accepted"] == 1
    assert sorted((c["asset_id"], c["automatic"]) for c in record["corrections"]) == sorted(
        [
            (training[0], None),
            (training[1], "New label, under the auto-accept setting of owner"),
        ]
    )


def test_auto_accept_leaves_every_case_that_is_not_plainly_right_to_a_person(http, lab):
    made = lab(volumes=12)
    store = made.store
    reader = made.stand_ins()
    made.start()
    held, training = made.places()
    assert (len(held), len(training)) == (3, 9)
    case = dict(zip("abcdefghi", training, strict=True))
    n = {name: made.number(asset_id) for name, asset_id in case.items()}
    # b is one row off on a slice that can be corrected, c on the first slice of its label.
    made.wrong = {n["b"]: [7], n["c"]: [4]}
    # g has a hole that the shape check flags and that the vision model does not see.
    made.holed = {n["g"]}
    made.run("first", limit=12)
    before = {p.asset_id: p for p in store.list(Proposal, made.pid)}
    assert len(before) == 12
    reader.script = {
        (n["d"], 8): "unsure",
        (n["e"], 8): "silent",
        (n["f"], 8): "flag",
        **{(n["g"], k): "pass" for k in SLICES},
    }
    reviewer = made.client.post("/api/auth/users", {"username": "reader", "password": PASSWORD})
    member = made.client.request(
        "PUT",
        made.prefix + "/members",
        {"user_id": reviewer["id"], "roles": ["reviewer"]},
    )
    made.client.request(
        "PUT",
        made.prefix + "/assignments",
        {
            "task": "review",
            "membership_id": member["id"],
            "targets": [{"asset_id": case["h"], "previous_id": None}],
        },
    )
    day = switch_on(made)
    plan = made.preview("check")
    assert len(plan["asset_ids"]) == 12
    assert "9 of these 12 masks are of training cases." in plan["accepts"]
    run = made.confirm(plan)
    job = store.get(Job, run["job_id"])
    assert job.status == "succeeded"
    decided = entries(job)

    def left(name):
        assert decided[case[name]]["accepted"] is False
        return decided[case[name]]["reason"]

    for name in "abi":
        assert decided[case[name]]["accepted"] is True
    assert left("c") == "A checked slice was flagged."
    assert left("d") == "A checked slice was not judged."
    assert left("e") == "A checked slice was not judged."
    assert left("f") == "A checked slice was flagged."
    assert left("g") == "A shape check flagged this mask."
    assert left("h") == "A reviewer is assigned to this case."
    for asset_id in held:
        assert decided[asset_id] == {
            "accepted": False,
            "reason": "Held-out cases always need a person.",
        }
    annotations = {a.asset_id: a for a in store.list(Annotation, made.pid)}
    assert sorted(annotations) == sorted(case[name] for name in "abi")
    assert sorted(d.asset_id for d in store.list(ReviewDecision, made.pid)) == sorted(annotations)
    # The corrected case was accepted as it was corrected: the slice that MedSAM2 drew again
    # passed its second look, and the ends passed as they were generated.
    corrected = annotations[case["b"]]
    successor = store.get(Proposal, corrected.proposal_id)
    assert successor.corrected_from == before[case["b"]].id and successor.status == "accepted"
    assert np.array_equal(
        made.service.artifacts.array(corrected.mask_key), made.truth(case["b"]) * SPLEEN
    )
    records = {r.asset_id: r for r in store.list(AutoAcceptance, made.pid)}
    assert (records[case["b"]].corrector, records[case["b"]].corrected) == ("MedSAM2", [7])
    assert (records[case["b"]].proposal_id, records[case["b"]].slices) == (successor.id, SLICES)
    assert (records[case["a"]].corrector, records[case["a"]].corrected) == (None, [])
    decision = next(d for d in store.list(ReviewDecision, made.pid) if d.asset_id == case["b"])
    assert decision.comment == (
        "Accepted by New label without a person, under the auto-accept setting of owner, "
        f'on since {day}. Astra passed all 8 annotated slices of "Spleen", its first and '
        "last slices among them, after MedSAM2 drew 1 of them again."
    )
    # An end of the label is never drawn again, so that case stays flagged.
    assert made.drawer.calls.count(("medsam2", 7, False)) == 1
    assert ("medsam2", 4, False) not in made.drawer.calls
    for name in "cdefgh":
        assert store.get(Asset, case[name]).annotation_id is None
    status = made.status()
    assert status["cases"]["accepted"] == {"total": 3, "held_out": 0}
    assert status["cases"]["generated"] == {"total": 9, "held_out": 3}
    # What the check said about the masks that still wait: c, e and f were flagged or
    # not judged on one slice each, and g's flag is the shape check's, not the model's.
    assert status["checks"] == {
        "unchecked": 0,
        "masks": 9,
        "slices": 72,
        "flagged": 2,
        "corrected": 0,
        "left": 2,
        "not_judged": 2,
    }
    assert status["cases"]["flagged"] == {"total": 1, "held_out": 0}


def test_auto_accept_never_takes_a_case_without_a_place_or_a_mask_with_other_labels(lab):
    made = lab(volumes=6)
    store = made.store
    made.stand_ins()
    made.start()
    (late,) = made.add(1)
    both = ModelRecord(project_id=made.pid, name="Both", provider="kept", label_ids=[0, 1, 2])
    made.service.models.providers["kept"] = object()
    with store.transaction() as session:
        session.insert(both)
    held, training = made.places()

    def generate(model, labels, asset_id):
        """Generate masks, as a person asks for them outside New label."""
        body = {
            "task": "prepare",
            "options": {"model_ids": [model.id], "label_ids": labels, "limit": 1},
            "asset_ids": [asset_id],
        }
        plan = made.client.post(made.prefix + "/agents/preview", body)
        job = made.client.post(
            made.prefix + "/agents/run", {"request": body, "fingerprint": plan["fingerprint"]}
        )
        made.client.wait(job["id"])

    generate(made.specialist, [SPLEEN], late["id"])
    generate(both, [SPLEEN, LESION], training[0])
    assert made.status()["cases"]["unassigned"] == 1
    switch_on(made)
    plan = made.preview("check")
    assert sorted(plan["asset_ids"]) == sorted([late["id"], training[0]])
    assert "1 of these 2 masks is of training cases." in plan["accepts"]
    job = store.get(Job, made.confirm(plan)["job_id"])
    assert entries(job) == {
        late["id"]: {"accepted": False, "reason": "This case has no place in the split yet."},
        training[0]: {"accepted": False, "reason": "This mask holds other labels too."},
    }
    assert store.list(Annotation, made.pid) == [] and store.list(AutoAcceptance, made.pid) == []


def test_a_check_of_one_mask_says_whether_that_mask_is_of_a_training_case(lab):
    made = lab(volumes=4)
    made.stand_ins()
    made.start()
    held, training = made.places()
    switch_on(made)
    for asset_id, said in (
        (training[0], "This mask is of a training case."),
        (held[0], "This mask is not of a training case."),
    ):
        body = {
            "task": "prepare",
            "options": {"model_ids": [made.specialist.id], "label_ids": [SPLEEN], "limit": 1},
            "asset_ids": [asset_id],
        }
        plan = made.client.post(made.prefix + "/agents/preview", body)
        job = made.client.post(
            made.prefix + "/agents/run", {"request": body, "fingerprint": plan["fingerprint"]}
        )
        made.client.wait(job["id"])
        plan = made.preview("check")
        assert plan["asset_ids"] == [asset_id]
        assert f"always wait for a person. {said} With auto-accept on" in plan["accepts"]
        # The mask is checked, so the next check has the next mask alone.
        made.confirm(plan)


def test_auto_accept_stops_with_the_check_and_with_what_changes_during_it(http, lab):
    made = lab(volumes=14)
    store = made.store
    reader = made.stand_ins()
    made.start()
    held, training = made.places()
    made.run("first", limit=14)
    before = {p.asset_id: p for p in store.list(Proposal, made.pid)}
    switch_on(made)
    order = [a for a in made.preview("check")["asset_ids"] if a in training]
    one, two, three, four = order[:4]

    def edit():
        """The manager saves an edit to the second case while the model looks at it."""
        proposal = before[two]
        copy = made.client.post(f"/api/proposals/{proposal.id}/start-draft")
        mask = made.service.artifacts.array(proposal.mask_key).copy()
        mask[0, 0, 0] = SPLEEN
        response = http.post(
            f"/api/assets/{two}/mask-draft",
            params={"mode": "annotation", "base_revision": 0},
            content=mask.tobytes(),
            headers={"X-Draft-Version": copy["id"], "X-Draft-Owner": copy["user_id"]},
        )
        assert response.status_code == 200, response.text

    reader.script = {
        (made.number(two), 11): edit,
        # The service goes down in the middle of the fourth case.
        (made.number(four), 7): "down",
    }
    plan = made.preview("check", asset_ids=[one, two, three, four])
    job = made.finished(plan, asset_ids=[one, two, three, four])
    assert job.status == "failed" and "before the check stopped" in job.error
    decided = entries(job)
    assert decided[one]["accepted"] is True and decided[three]["accepted"] is True
    assert decided[two] == {"accepted": False, "reason": "This mask has saved edits."}
    # The case whose check stopped was decided by nobody.
    assert decided[four] is None
    assert sorted(a.asset_id for a in store.list(Annotation, made.pid)) == sorted([one, three])
    assert store.get(Proposal, before[four].id).status == "pending"
    # A setting that changes while a check runs stops it from accepting anything more.
    five, six = order[4:6]
    reader.script = {(made.number(six), 4): lambda: made.settings(dice_floor=0.8) and None}
    plan = made.preview("check", asset_ids=[five, six])
    job = store.get(Job, made.confirm(plan, asset_ids=[five, six])["job_id"])
    decided = entries(job)
    assert decided[five]["accepted"] is True
    assert decided[six] == {
        "accepted": False,
        "reason": "The settings of this label changed during the check.",
    }
    # A mask that a person submits while the model looks at it is that person's work.
    seven, eight, nine, ten = order[6:10]
    reader.script = {
        (made.number(eight), 4): lambda: made.submit(eight, proposal_id=before[eight].id) and None
    }
    plan = made.preview("check", asset_ids=[seven, eight])
    job = store.get(Job, made.confirm(plan, asset_ids=[seven, eight])["job_id"])
    decided = entries(job)
    assert decided[seven]["accepted"] is True
    assert decided[eight] == {"accepted": False, "reason": MASK_CHANGED}
    (theirs,) = [a for a in store.list(Annotation, made.pid) if a.asset_id == eight]
    assert theirs.reviewer == made.me()["id"]
    assert all(d.annotation_id != theirs.id for d in store.list(ReviewDecision, made.pid))
    # A mask that takes the checked one's place meanwhile was looked at by nobody.
    me = made.me()["id"]

    def replace():
        checked = store.get(Proposal, before[nine].id)
        with store.transaction() as session:
            mask_corrections.replace(
                session,
                checked,
                mask_corrections.successor(checked, checked.mask_key, made.astra),
                me,
            )

    reader.script = {(made.number(nine), 4): replace}
    plan = made.preview("check", asset_ids=[nine])
    job = store.get(Job, made.confirm(plan, asset_ids=[nine])["job_id"])
    assert entries(job)[nine] == {"accepted": False, "reason": MASK_CHANGED}
    (waiting,) = [
        p for p in store.list(Proposal, made.pid) if p.asset_id == nine and p.status == "pending"
    ]
    assert waiting.corrected_from == before[nine].id
    assert not [a for a in store.list(Annotation, made.pid) if a.asset_id == nine]

    # So does a review policy that asks for a person.
    def require():
        project = store.get(Project, made.pid)
        made.client.request(
            "PUT",
            made.prefix + "/review-policy",
            {"different_reviewer_required": True, "base_version": project.version},
        )

    reader.script = {(made.number(ten), 4): require}
    plan = made.preview("check", asset_ids=[ten])
    job = store.get(Job, made.confirm(plan, asset_ids=[ten])["job_id"])
    assert entries(job)[ten] == {"accepted": False, "reason": AUTO_NEEDS_PERSON}
    assert sorted(a.asset_id for a in store.list(AutoAcceptance, made.pid)) == sorted(
        [one, three, five, seven]
    )
    # With the policy in force the next check is refused before it sends anything.
    looks = len(reader.looks)
    again = made.preview("check")
    assert again["blocker"] == AUTO_NEEDS_PERSON
    assert made.refused(again, allow_remote=True) == (422, AUTO_NEEDS_PERSON)
    assert len(reader.looks) == looks


def test_auto_accept_acts_only_in_a_check_that_new_label_started_with_it_on(http, lab):
    made = lab(volumes=10)
    store = made.store
    reader = made.stand_ins()
    before = generated(made, 4)
    switch_on(made)
    ids = [p.id for p in before.values()]
    # The same masks, checked from Generated masks: advice, and nothing else.
    body = {"proposal_ids": ids, "slices": "every"}
    plan = made.client.post(made.prefix + "/generated-masks/check/preview", body)
    job = made.client.post(
        made.prefix + "/generated-masks/check",
        {"request": body, "fingerprint": plan["fingerprint"], "allow_remote": True},
    )
    result = made.client.wait(job["id"])
    assert len(reader.looks) == 32 and len(result["checks"]) == 4
    assert all("auto_accept" not in entry for entry in result["checks"])
    assert "label_agent" not in store.get(Job, job["id"]).request
    assert store.list(Annotation, made.pid) == [] and store.list(ReviewDecision, made.pid) == []
    # They were looked at, so New label does not check them again or accept them later.
    status = made.status()
    assert (status["checks"]["unchecked"], status["checks"]["masks"]) == (0, 4)
    assert made.preview("check")["blocker"] == 'No generated mask of "Spleen" waits for a check.'
    # A check that has ended takes no further decision.
    made.settings(auto_accept=False)
    made.run("first", limit=2)
    switch_on(made)
    me = made.me()["id"]
    planned = made.service.label_agent.plan(made.pid, SPLEEN, LabelStepRequest(action="check"), me)
    entry = {"asset_id": planned.preview.asset_ids[0]}
    with pytest.raises(Cancelled), store.transaction() as session:
        made.service.label_agent._accept(session, planned, me, job["id"], entry)
    assert store.list(Annotation, made.pid) == []


def test_auto_accept_is_refused_where_a_review_needs_a_person(http, client, lab):
    made = lab(volumes=10)
    store = made.store
    reader = made.stand_ins()
    generated(made, 4)

    def policy(required):
        project = store.get(Project, made.pid)
        client.request(
            "PUT",
            made.prefix + "/review-policy",
            {"different_reviewer_required": required, "base_version": project.version},
        )

    policy(True)
    # Switching it on is refused in one sentence, confirmed or not.
    assert made.refuse_settings(auto_accept=True, confirm_auto_accept=True) == (
        422,
        AUTO_NEEDS_PERSON,
    )
    assert made.refuse_settings(auto_accept=True) == (422, AUTO_NEEDS_PERSON)
    assert made.status()["settings"]["auto_accept"] is False
    policy(False)
    switch_on(made)
    plan = made.preview("check")
    assert plan["blocker"] is None and plan["accepts"]
    # The project asks for a different reviewer after the setting was switched on.
    policy(True)
    assert made.refused(plan, allow_remote=True) == (409, PROJECT_CHANGED)
    again = made.preview("check")
    assert (again["blocker"], again["remote"], again["accepts"]) == (
        AUTO_NEEDS_PERSON,
        False,
        None,
    )
    assert made.refused(again, allow_remote=True) == (422, AUTO_NEEDS_PERSON)
    assert AUTO_NEEDS_PERSON in made.status()["notes"]
    assert reader.looks == [] and store.list(Annotation, made.pid) == []
    # With the setting off the check runs as advice.
    made.settings(auto_accept=False)
    plan = made.preview("check")
    assert (plan["blocker"], plan["accepts"]) == (None, None)
    assert AUTO_NEEDS_PERSON not in made.status()["notes"]


def test_auto_accept_holds_only_while_the_account_that_turned_it_on_manages_the_project(
    http, client, lab
):
    made = lab(volumes=10)
    store = made.store
    reader = made.stand_ins()
    generated(made, 4)
    lead = client.post("/api/auth/users", {"username": "lead", "password": PASSWORD})

    def roles(*names):
        client.request(
            "PUT", made.prefix + "/members", {"user_id": lead["id"], "roles": list(names)}
        )

    roles("manager")
    sign_in(http, "lead")
    saved = made.settings(auto_accept=True, confirm_auto_accept=True)
    assert saved["auto_accept_by"] == lead["id"]
    sign_in(http, "owner")
    status = made.status()
    assert status["auto_accept_by"] == "lead" and AUTO_MANAGER_GONE not in status["notes"]
    plan = made.preview("check")
    assert (
        plan["blocker"] is None
        and plan["accepts"].startswith("Auto-accept has been on since ")
        and ", turned on by lead. " in plan["accepts"]
    )
    # The account stops managing the project: its setting no longer stands.
    roles("annotator")
    status = made.status()
    assert status["auto_accept_by"] is None and AUTO_MANAGER_GONE in status["notes"]
    assert made.refused(plan, allow_remote=True) == (409, PLAN_CHANGED)
    again = made.preview("check")
    assert (again["blocker"], again["accepts"]) == (AUTO_MANAGER_GONE, None)
    assert made.refused(again, allow_remote=True) == (422, AUTO_MANAGER_GONE)
    roles("manager")
    assert made.preview("check")["blocker"] is None
    client.request("PUT", f"/api/auth/users/{lead['id']}", {"active": False})
    assert made.preview("check")["blocker"] == AUTO_MANAGER_GONE
    assert reader.looks == [] and store.list(Annotation, made.pid) == []
    # Another manager turns it off and on again, and the setting is theirs.
    made.settings(auto_accept=False)
    switch_on(made)
    assert made.status()["auto_accept_by"] == "owner"
    assert made.preview("check")["blocker"] is None


def test_label_record_distinguishes_independent_references_from_run_acceptances(lab):
    made = lab(volumes=5)
    (independent,) = made.add(1, split="validation")
    made.accept(independent["id"])
    made.start()
    _, training = made.places()
    made.accept(training[0])
    assert [(c["asset_id"], c["evaluation_only"]) for c in made.record()["corrections"]] == [
        (independent["id"], True),
        (training[0], False),
    ]
    assert made.status()["cases"]["accepted"]["total"] == 1


def test_the_record_keeps_what_a_label_cost_and_what_it_produced(lab):
    made = lab(volumes=10)
    store = made.store
    made.start()
    held, training = made.places()
    made.shift = {made.specialist.id: 1, "monai-unet": 1}
    empty = made.record()
    assert (empty["images_sent"], empty["sent"], empty["corrections"], empty["versions"]) == (
        0,
        [],
        [],
        [],
    )
    made.run("first", limit=3)
    proposals = {p.asset_id: p.id for p in store.list(Proposal, made.pid)}
    # The viewer measured the first correction and measured nothing on the second.
    made.accept(held[0], proposal_id=proposals[held[0]], active_seconds=95, edits=4)
    made.accept(held[1], proposal_id=proposals[held[1]])
    for asset_id in training[1:5]:
        made.accept(asset_id)
    made.run("train")
    made.run("compare")
    (model,) = made.versions()
    # Images that a hosted model was sent for this label, and for another one.
    astra = made.hosted()
    ledger = made.service.models.hosted
    ledger.sending(astra, "check", 1, [SPLEEN])
    ledger.sending(astra, "check", 1, [SPLEEN])
    ledger.sending(astra, "locate", 3, [SPLEEN])
    ledger.sending(astra, "check", 5, [LESION])
    record = made.record()
    assert (record["label"], record["route"], record["override"]) == ("Spleen", "known", False)
    assert record["route_sentence"] == made.status()["route_sentence"]
    assert record["settings"] == made.status()["settings"]
    assert record["images_sent"] == 5
    assert [
        (s["purpose"], s["images"], s["requests"], s["destination"], s["model"], s["model_ref"])
        for s in record["sent"]
    ] == [
        ("check", 2, 2, "vision.test", "Astra", "astra-1"),
        ("locate", 3, 1, "vision.test", "Astra", "astra-1"),
    ]
    # Accepted cases in the order they were accepted. No time measured is not zero seconds.
    assert [
        (c["asset_id"], c["seconds"], c["edits"], c["held_out"], c["first_model"])
        for c in record["corrections"]
    ] == [
        (held[0], 95, 4, True, "VISTA3D"),
        (held[1], None, None, True, "VISTA3D"),
        *((asset_id, None, None, False, None) for asset_id in training[1:5]),
    ]
    # The specialist was one voxel off: a seventh of its mask on either side was changed.
    assert record["corrections"][0]["changed"] == pytest.approx(2 / 8)
    assert record["corrections"][2]["changed"] is None
    (version,) = record["versions"]
    assert (version["model_id"], version["training_groups"]) == (model.id, 4)
    assert "default" not in version
    assert [(s["kind"], s["cases"], s["groups"], s["route"]) for s in version["scores"]] == [
        ("training", 2, None, None),
        ("comparison", 2, 2, "known"),
    ]
    comparison = version["scores"][1]
    assert comparison["dice"] == pytest.approx(6 / 7)
    # Both held-out masks began as the specialist's own and a person corrected them, so its
    # Dice on them is not a score of its own and the record keeps none.
    assert (
        comparison["baseline"],
        comparison["baseline_dice"],
        comparison["baseline_cases"],
        comparison["compared_dice"],
        comparison["baseline_own"],
    ) == ("VISTA3D", None, None, None, 2)
    assert comparison["dice_floor"] == 0.85
    assert version["scores"][0]["dice"] == pytest.approx(6 / 7)
    # The other label's record has its own count and nothing else of this one.
    other = made.record(LESION)
    assert (other["images_sent"], other["corrections"], other["versions"]) == (5, [], [])


def test_deleting_a_sample_a_label_or_the_project_takes_only_what_belongs_to_it(http, lab):
    made = lab(volumes=10)
    store = made.store
    made.start()
    held, training = made.places()
    astra = made.hosted()
    made.service.models.hosted.sending(astra, "check", 2, [SPLEEN])
    # Settings of a label that only one sample uses.
    made.settings(LESION, train_at=3)
    made.accept(training[0], LESION)
    made.accept(training[1])
    assert store.get(LabelWork, record_id(made.pid, LESION)).train_at == 3
    # What auto-accept decided belongs to its case.
    with store.transaction() as session:
        for asset_id in (training[2], training[3]):
            session.insert(
                AutoAcceptance(
                    project_id=made.pid,
                    label_id=SPLEEN,
                    asset_id=asset_id,
                    annotation_id="an-annotation",
                    decision_id="a-decision",
                    proposal_id="a-mask",
                    manager_id="a-manager",
                    manager="owner",
                    turned_on_at=datetime.now(UTC),
                    settings_version=1,
                    confirmed_by="a-manager",
                    job_id="a-check",
                    model_id=astra.id,
                    model="Astra",
                    slices=SLICES,
                    ends=ENDS,
                )
            )
    # Deleting a held-out case and a waiting one leaves the label working.
    for asset_id in (held[0], training[2]):
        assert http.delete(f"/api/assets/{asset_id}").status_code in {200, 204}
    assert [a.asset_id for a in store.list(AutoAcceptance, made.pid)] == [training[3]]
    status = made.status()
    assert status["held_out_assets"] == held[1:]
    assert status["groups"]["total"] == 8 and status["cases"]["accepted"]["total"] == 1
    assert made.record()["images_sent"] == 2
    assert made.preview("first")["blocker"] is None
    # The only sample that used "Lesion X" goes, and the label's settings go with the label.
    assert http.delete(f"/api/assets/{training[0]}").status_code in {200, 204}
    assert [x.name for x in store.get(Project, made.pid).labels] == ["Background", "Spleen"]
    assert [w.label_id for w in store.list(LabelWork, made.pid)] == [SPLEEN]
    assert http.get(made.agent(LESION)).status_code == 404
    assert made.status()["settings"]["learner_id"]
    # The count of what was sent outlives the samples. It goes with its project, and only
    # with its own.
    assert made.sent()[0].images == 2
    other = lab(volumes=1)
    other.service.models.hosted.sending(other.hosted(), "check", 7, [SPLEEN])
    with store.transaction() as session:
        session.insert(
            LabelComparison(
                project_id=made.pid,
                label_id=SPLEEN,
                model_id="a-version",
                route="unknown",
                held_out_cases=2,
                held_out_groups=2,
                dice=0.9,
                dice_floor=0.85,
                min_held_out=2,
            )
        )
    made.client.request("DELETE", made.prefix, {"confirmation_name": "New label"})
    with store.reading() as session:
        left = session.connection.execute(
            "SELECT kind, json_extract(data, '$.project') FROM records "
            "WHERE kind IN ('LabelWork', 'HostedUse', 'LabelComparison', 'AutoAcceptance')"
        ).fetchall()
    assert left == [("HostedUse", other.pid)]
    assert made.sent() == [] and other.sent()[0].images == 7
    assert http.get(made.agent()).status_code == 404
