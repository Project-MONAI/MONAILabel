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

"""New label goes on by itself once it is started, and waits only for the review.

The server's launcher starts the look that takes these steps. Here each look is asked
for, so that a test sees exactly one step at a time.
"""

import logging
import time
from threading import Event

import numpy as np
import pytest
from test_label_agent import LESION, PASSWORD, SPLEEN, TINY, Lab, sign_in

from monailabel.core.errors import DomainError
from monailabel.core.evaluation import ModelSplit
from monailabel.core.label_agent import LabelCourse, LabelRun, LabelWork, StepState, StepTaken
from monailabel.core.models import (
    TERMINAL_STATUSES,
    Evaluation,
    Job,
    JobStatus,
    Learner,
    ModelRecord,
    Project,
    Promotion,
    Proposal,
)
from monailabel.server.label_agent import NO_HOSTED, record_id
from monailabel.server.label_course import (
    AFTER_START_OFF,
    CHECK_NOT_APPROVED,
    CONFIRM,
    CONFIRM_SENDS,
    FREE_AGAIN,
    GOES_ON,
    MANAGER_GONE,
    NOT_YET,
    NOTHING_TO_SEND_TO,
    SENDER_GONE,
    held,
    turn,
)

pytest.importorskip("monailabel.monai")
pytestmark = pytest.mark.filterwarnings(
    "ignore:The cuda.cudart module is deprecated.*:FutureWarning"
)

# Thresholds that a handful of small cases reach. "Go on by itself" keeps its default: on.
SMALL = {"recipe_settings": TINY, "train_at": 4, "min_held_out": 2}


@pytest.fixture
def lab(client, http, monkeypatch):
    def create(**options):
        return Lab(client, http, monkeypatch, **options)

    return create


def begin(made, label=SPLEEN, **settings):
    """A manager confirms Start, and nothing else."""
    made.settings(label, **SMALL | settings)
    made.run("start", label)
    return made.status(label)["agent"]


def look(made, label=SPLEEN):
    """One look by New label, and the end of the job that its step started."""
    run = made.service.continuation.advance(made.pid, label)
    if run is not None and run.job_id:
        ended(made, run.job_id)
    return run.action if run else None


def ended(made, job_id):
    deadline = time.monotonic() + 120
    while (job := made.store.get(Job, job_id)).status not in TERMINAL_STATUSES:
        assert time.monotonic() < deadline, job
        time.sleep(0.02)
    return job


def going(made, label=SPLEEN):
    return made.status(label)["agent"]


def review(made, label=SPLEEN):
    """People accept every generated mask of the label, as it was generated."""
    waiting = [
        p
        for p in made.store.list(Proposal, made.pid)
        if p.status == "pending" and label in p.label_ids
    ]
    for proposal in waiting:
        made.accept(proposal.asset_id, label, proposal_id=proposal.id)
    return len(waiting)


def course(made, label=SPLEEN):
    return made.store.get(LabelCourse, record_id(made.pid, label))


def path(agent):
    """The steps of the round a label is in, each with how it stands."""
    return {step["step"]: step["state"] for step in agent["path"]}


def target(made):
    settings = made.status()["settings"]
    return {"learner_id": settings["learner_id"], "base_version": settings["version"]}


def test_start_previews_unsaved_settings_and_only_commits_the_confirmed_values(lab):
    made = lab(volumes=12)
    draft = {"base_version": 0, "batch_size": 10, "held_out_percent": 50, "train_at": 7}
    plan = made.preview("start", start_settings=draft)
    assert "up to 10 cases per batch" in plan["sentence"]
    assert "trains at 7" in plan["sentence"]
    assert plan["start"]["batch_size"] == 10
    assert plan["start"]["groups"] == 12
    assert plan["start"]["train_at"] == 7
    assert plan["start"]["training"] == "50 epochs of 100 steps"
    assert plan["held_out"] == 6
    assert made.store.list(LabelWork, made.pid) == []
    assert (
        made.refused(
            plan, request={"action": "start", "start_settings": draft | {"batch_size": 8}}
        )[0]
        == 409
    )
    assert made.store.list(Learner, made.pid) == []
    made.confirm(plan, start_settings=draft)
    status = made.status()
    assert status["settings"]["version"] == 1
    assert status["agent"]["per_round"] == 10
    assert len(made.split().validation_groups) == 6
    assert look(made) == "first"
    assert going(made)["generated"] == 10
    response = made.http.post(
        made.agent() + "/preview", json={"action": "train", "start_settings": draft}
    )
    assert response.status_code == 422


def test_choose_nnunet_and_modality_at_start(lab):
    made = lab(volumes=6)
    draft = {"base_version": 0, "recipe": "nnunet-v2", "modality": "CT", "continues": False}
    plan = made.preview("start", start_settings=draft)
    assert plan["start"]["recipe"] == "nnU-Net"
    assert plan["start"]["modality"] == "CT"
    assert plan["start"]["training"] is None
    assert not plan["start"]["continues"]
    assert made.store.list(LabelWork, made.pid) == []
    made.confirm(plan, start_settings=draft)
    learner = made.store.list(Learner, made.pid)[0]
    assert learner.recipe == "nnunet-v2" and learner.config["modality"] == "CT"
    assert not made.status()["agent"]["on"]


def test_start_settings_check_approvals_and_refuse_stale_forms(lab):
    made = lab(volumes=2)
    made.stand_ins()
    model = made.status()["vision_models"][0]
    draft = {
        "base_version": 0,
        "batch_size": 10,
        "vision_model_id": model["id"],
        "auto_accept": True,
        "sends": True,
        "confirm_target": model["target"],
    }
    for consent in ["confirm_auto_accept", "confirm_sends"]:
        response = made.http.post(
            made.agent() + "/preview", json={"action": "start", "start_settings": draft}
        )
        assert response.status_code == 422
        draft[consent] = True
    plan = made.preview("start", start_settings=draft)
    assert "Starting approves sharing" in plan["sentence"]
    assert plan["start"]["approved_vision"] == model
    assert plan["start"]["auto_accept"] is True
    assert made.store.list(LabelWork, made.pid) == []
    made.settings(train_at=3)
    assert made.refused(plan, request={"action": "start", "start_settings": draft})[0] == 409
    assert made.status()["settings"]["auto_accept"] is False
    draft["base_version"] = 1
    made.run("start", start_settings=draft)
    assert made.status()["sharing_approved"] is True
    assert made.status()["settings"]["auto_accept"] is True
    assert made.sent() == []


def test_saved_batch_size_controls_automatic_rounds_and_manual_defaults(lab):
    made = lab(volumes=40)
    begin(made)
    previous = made.preview("first")
    assert previous["cases"] == 5
    assert made.refuse_settings(batch_size=0)[0] == 422
    assert made.refuse_settings(batch_size=101)[0] == 422
    settings = made.settings(batch_size=10)
    assert settings["min_held_out"] == SMALL["min_held_out"]
    assert made.status(LESION)["settings"]["batch_size"] == 5
    assert (going(made)["per_round"], going(made)["rounds_about"]) == (10, 4)
    assert made.refused(previous)[0] == 409
    assert made.preview("first", limit=3)["cases"] == 3
    assert made.preview("first")["cases"] == 10
    assert look(made) == "first"
    assert going(made)["generated"] == 10
    made.settings(batch_size=15)
    agent = going(made)
    assert (agent["generated"], agent["left"], agent["rounds_about"]) == (10, 30, 3)
    assert look(made) is None


def test_stop_resume_and_delete_preserve_label_work_and_protect_a_new_run(lab):
    made = lab()
    begin(made, batch_size=3)
    begin(made, LESION)
    assert look(made) == "first"
    before = target(made)
    other = made.status(LESION)["settings"]
    saved = [made.store.list(cls, made.pid) for cls in (Proposal, ModelSplit, Learner, Job)]
    made.client.post(made.agent() + "/stop", before)
    assert going(made)["state"] == "paused" and not going(made)["on"]
    assert not any(step["available"] for step in made.status()["steps"])
    assert "Resume" in made.preview("first")["blocker"]
    assert look(made) is None
    assert made.http.request("DELETE", made.agent(), json=before).status_code == 409
    made.client.post(made.agent() + "/resume", target(made))
    assert going(made)["on"] and going(made)["generated"] == 3
    assert made.status()["settings"]["batch_size"] == 3
    current = target(made)
    assert made.client.request("DELETE", made.agent(), current) == {"deleted": True}
    assert going(made) is None and look(made) is None
    assert [row["label_id"] for row in made.client.get(made.prefix + "/label-agents")] == [LESION]
    assert made.status(LESION)["settings"] == other
    assert made.record()["taken"] == []
    assert [made.store.list(cls, made.pid) for cls in (Proposal, ModelSplit, Learner, Job)] == saved
    assert made.status()["settings"]["batch_size"] == 5
    assert made.refuse_settings(base_version=current["base_version"], continues=True)[0] == 409
    begin(made)
    assert target(made)["learner_id"] != current["learner_id"]
    assert made.http.request("DELETE", made.agent(), json=current).status_code == 409
    assert going(made)["generated"] == 3


@pytest.mark.parametrize("automatic", [True, False])
def test_stop_cancels_only_jobs_submitted_by_the_run(lab, monkeypatch, automatic):
    made = lab()
    begin(made, continues=automatic)
    # Leave the jobs queued so their ownership can be checked before they start.
    monkeypatch.setattr(made.service.jobs.executor, "submit", lambda *args: None)
    if automatic:
        job_id = made.service.continuation.advance(made.pid, SPLEEN).job_id
    else:
        job_id = made.client.post(made.agent() + "/run", made.body(made.preview("first")))["job_id"]
    other = made.service.jobs.submit(
        "batch_annotate", made.pid, {"label_ids": [SPLEEN]}, lambda ctx: None
    )
    made.client.post(made.agent() + "/stop", target(made))
    assert made.store.get(Job, job_id).status == JobStatus.CANCELLED
    assert made.store.get(Job, other.id).status == JobStatus.QUEUED
    assert not going(made)["job"]
    made.service.jobs.cancel(other.id)
    made.client.post(made.agent() + "/resume", target(made))
    assert going(made)["on"] == automatic
    assert going(made)["state"] == ("working" if automatic else "off")
    if automatic:
        assert made.service.continuation.advance(made.pid, SPLEEN).action == "first"
        made.client.request("DELETE", made.agent(), target(made))
        assert all(j.status == JobStatus.CANCELLED for j in made.store.list(Job, made.pid))


def test_stopping_between_preview_and_job_insertion_prevents_submission(lab, monkeypatch):
    made = lab()
    begin(made)
    batch = made.service.label_agent.batch
    start = batch.start

    def stop_first(*args, **kwargs):
        made.client.post(made.agent() + "/stop", target(made))
        return start(*args, **kwargs)

    monkeypatch.setattr(batch, "start", stop_first)
    assert look(made) is None
    assert going(made)["state"] == "paused"
    assert made.store.list(Job, made.pid) == []
    assert made.record()["taken"] == []


def test_a_started_label_goes_on_by_itself_and_waits_only_for_the_review(lab):
    made = lab(volumes=10)
    store = made.store
    agent = begin(made)
    assert (agent["on"], agent["by"], agent["state"], agent["takes"]) == (
        True,
        "owner",
        "working",
        "first",
    )
    assert agent["since"] == made.status()["settings"]["continues_at"]
    assert (agent["label"], agent["color"]) == ("Spleen", made.status()["agent"]["color"])
    # Before its first batch it is in round 1 of about two: ten cases, five a round.
    assert (agent["round"], agent["rounds_about"], agent["per_round"], agent["left"]) == (
        1,
        2,
        5,
        10,
    )
    assert (agent["cases"], agent["accepted"]) == (10, 0)
    assert path(agent) == {
        "start": "done",
        "annotate": "now",
        "check": "left_out",
        "review": "ahead",
        "train": "ahead",
        "compare": "ahead",
    }
    # No hosted vision model is set up, so the check is no part of this run.
    assert agent["path"][2]["reason"] == "no vision model"
    # First annotations, by the specialist on this server: five cases, held-out ones first.
    assert look(made) == "first"
    agent = going(made)
    assert (agent["state"], agent["takes"], agent["generated"], agent["mine"]) == (
        "review",
        None,
        5,
        5,
    )
    assert agent["sentence"] == (
        '5 generated masks and 0 submitted cases of "Spleen" wait for a person; 2 of them are '
        "held out."
    )
    # The people who review are told what their review leads to.
    assert agent["next"] == (
        f"{GOES_ON} 0 of 4 patient groups are accepted. Training starts at 4, with at least "
        "one of them held out."
    )
    assert (agent["round"], agent["rounds_about"], agent["left"]) == (1, 2, 5)
    assert path(agent) == {
        "start": "done",
        "annotate": "done",
        "check": "left_out",
        "review": "now",
        "train": "ahead",
        "compare": "ahead",
    }
    # The batch is kept as the label's own work, under the manager it goes on under.
    (batch,) = [job for job in store.list(Job, made.pid) if job.kind == "batch_annotate"]
    assert (batch.started_by, batch.label_run) == ("owner", SPLEEN)
    assert batch.finished_at is not None and batch.finished_at >= batch.created_at
    # While people review nothing is taken, however often it looks, and nothing is written.
    changes = store.change_version(made.pid)
    assert look(made) is None and look(made) is None
    assert store.change_version(made.pid) == changes
    # The review is done: it trains and compares, each step by itself, and each exactly
    # as a manager's confirmation would have run it. It says how the version scored and
    # changes no default: which model is used is for people to choose.
    assert review(made) == 5
    assert look(made) == "train"
    (version,) = made.versions()
    assert look(made) == "compare"
    status = made.status()
    assert "default" not in status["candidate"] and status["candidate"]["passes"] is True
    assert status["agent"]["standing"] == (
        "Spleen local model is trained and listed under Models. Spleen local model scored "
        "1.000 on 2 held-out patient groups, which meets what this run asks of a local model "
        "(0.850, every case 0.700). Their accepted masks began as VISTA3D's own, so VISTA3D "
        "has no score of its own on them. Choose Spleen local model wherever a model is chosen."
    )
    assert status["agent"]["model"] == {"id": version.id, "name": "Spleen local model"}
    assert store.get(Project, made.pid).defaults == {}
    # The next round's masks are made by the model the run started with, and people
    # review again.
    assert look(made) == "first"
    agent = going(made)
    assert (agent["state"], agent["generated"]) == ("review", 5)
    # The second batch is the second round: its masks wait, and nothing is left over.
    assert (agent["round"], agent["rounds_about"], agent["per_round"], agent["left"]) == (
        2,
        2,
        5,
        0,
    )
    assert (agent["cases"], agent["accepted"]) == (10, 5)
    assert path(agent)["annotate"] == "done" and path(agent)["train"] == "ahead"
    assert agent["next"] == (
        f"{GOES_ON} Spleen local model was trained on 3 patient groups; 3 of its training "
        "groups are accepted now. Training starts again at 5."
    )
    assert made.predicted[-5:] == [made.specialist.id] * 5
    assert review(made) == 5
    # Training groups grew by half and more: it trains again, and compares again.
    assert look(made) == "train"
    assert look(made) == "compare"
    assert look(made) is None
    assert store.get(Project, made.pid).defaults == {}
    assert store.list(Promotion, made.pid) == []
    agent = going(made)
    assert (agent["state"], agent["takes"], agent["job"]) == ("done", None, None)
    assert agent["sentence"].endswith('Nothing waits for "Spleen". Import more volumes to go on.')
    # At the end every step that the run takes is done.
    assert path(agent) == {
        "start": "done",
        "annotate": "done",
        "check": "left_out",
        "review": "done",
        "train": "done",
        "compare": "done",
    }
    assert (agent["round"], agent["accepted"]) == (2, 10)
    # The record says when each round began: the first with the start.
    rounds = made.record()["rounds"]
    assert len(rounds) == 2 and rounds[0] == agent["started_at"] and rounds[0] < rounds[1]
    # The work of every step is the label's own, and says when it ended.
    own = [job for job in store.list(Job, made.pid) if job.label_run == SPLEEN]
    assert sorted(job.kind for job in own) == [
        "batch_annotate",
        "batch_annotate",
        "evaluate",
        "evaluate",
        "train",
        "train",
    ]
    assert all(job.started_by == "owner" and job.finished_at for job in own)
    # Every step it took is kept, with the manager it was taken under.
    taken = made.record()["taken"]
    assert [(step["action"], step["by"]) for step in taken] == [
        (action, "owner")
        for action in (
            "first",
            "train",
            "compare",
            "first",
            "train",
            "compare",
        )
    ]
    assert all(step["job_id"] for step in taken)
    # Nothing left this server on the way.
    assert made.sent() == []


def test_a_trained_version_can_be_chosen_to_annotate(http, lab):
    """A trained version is a model of the project like any other: the viewers list it,
    and Generate masks takes it when a person chooses it."""
    made = lab(volumes=10)
    begin(made)
    assert look(made) == "first"
    assert review(made) == 5
    assert look(made) == "train"
    (version,) = made.versions()
    status = made.status()
    assert status["agent"]["standing"].startswith(
        "Spleen local model is trained and listed under Models. "
    )
    prefix = f"/api/projects/{made.pid}"
    # The list that the viewers and the Models page read names it, and nothing hides it.
    listed = {model["id"]: model for model in http.get(prefix + "/models").json()}
    assert listed[version.id]["name"] == "Spleen local model"
    assert listed[version.id]["archived"] is False
    assert version.id not in http.get(prefix).json()["defaults"].values()
    # Generate masks offers it for the label and for volumes, and runs with it.
    offered = {model["model_id"]: model for model in http.get(prefix + "/agents").json()["models"]}
    assert offered[version.id]["label_ids"] == [SPLEEN]
    assert "volume3d" in offered[version.id]["kinds"]
    body = {
        "task": "prepare",
        "options": {"model_ids": [version.id], "label_ids": [SPLEEN], "limit": 2},
    }
    plan = http.post(prefix + "/agents/preview", json=body)
    assert plan.status_code == 200, plan.text
    assert plan.json()["limit"] == 2
    before = len(made.predicted)
    job = http.post(
        prefix + "/agents/run", json={"request": body, "fingerprint": plan.json()["fingerprint"]}
    )
    assert job.status_code == 202, job.text
    assert ended(made, job.json()["id"]).status == JobStatus.SUCCEEDED
    assert made.predicted[before:] == [version.id] * 2


def test_a_label_that_does_not_go_on_by_itself_waits_for_a_manager_at_every_step(lab):
    made = lab(volumes=10)
    plan = (made.settings(**SMALL, continues=False), made.preview("start"))[1]
    assert plan["sentence"].endswith(AFTER_START_OFF)
    made.confirm(plan)
    settings = made.status()["settings"]
    assert (settings["continues"], settings["continues_by"]) == (False, None)
    agent = going(made)
    assert (agent["on"], agent["by"], agent["state"], agent["takes"]) == (False, None, "off", None)
    # Where the label stands is what the steps say, and how it would go on by itself.
    assert agent["sentence"] == made.status()["sentence"] and agent["next"] == NOT_YET
    assert look(made) is None and made.service.continuation.tick() == []
    assert made.store.list(Proposal, made.pid) == []
    # A manager turns it on for the label that was started without it: from then it goes
    # on under that manager.
    saved = made.settings(continues=True)
    assert saved["continues_by"] == made.me()["id"] and saved["continues_at"]
    assert going(made)["on"] is True and look(made) == "first"
    # Turned off again, it keeps what it did and takes nothing more.
    saved = made.settings(continues=False)
    assert (saved["continues_by"], saved["continues_at"]) == (None, None)
    review(made)
    assert going(made)["state"] == "off" and look(made) is None
    assert made.versions() == []


def test_a_label_started_before_it_could_go_on_by_itself_waits_until_a_manager_says_so(lab):
    made = lab(volumes=10)
    begin(made)

    def as_before(data):
        for key in ("continues", "continues_by", "continues_at", "sends", "sends_by"):
            data.pop(key, None)

    made.rewrite(LabelWork, record_id(made.pid, SPLEEN), as_before)
    agent = going(made)
    assert (agent["on"], agent["state"], agent["next"]) == (False, "off", NOT_YET)
    assert look(made) is None and made.service.continuation.tick() == []
    made.settings(continues=True)
    assert going(made)["by"] == "owner" and look(made) == "first"


def test_it_goes_on_only_while_the_account_it_goes_on_under_manages_the_project(http, client, lab):
    made = lab(volumes=10)
    lead = client.post("/api/auth/users", {"username": "lead", "password": PASSWORD})

    def roles(*names):
        client.request(
            "PUT", made.prefix + "/members", {"user_id": lead["id"], "roles": list(names)}
        )

    roles("manager")
    sign_in(http, "lead")
    assert begin(made)["by"] == "lead"
    sign_in(http, "owner")
    roles("annotator")
    agent = going(made)
    assert (agent["on"], agent["state"], agent["next"]) == (False, "off", MANAGER_GONE)
    assert look(made) is None and made.store.list(Proposal, made.pid) == []
    # Another manager turns it on again, and it is theirs.
    made.settings(continues=True)
    assert going(made)["by"] == "owner" and look(made) == "first"


def test_a_step_that_failed_waits_for_a_manager_and_is_not_taken_again(lab, monkeypatch):
    made = lab(volumes=10)
    store = made.store
    begin(made)
    look(made)
    review(made)
    recipes = made.service.learning.recipes
    trainer = recipes.trainer

    def broken(recipe, config):
        raise DomainError("The graphics card ran out of memory.")

    monkeypatch.setattr(recipes, "trainer", broken)
    assert look(made) == "train"
    (job,) = [j for j in store.list(Job, made.pid) if j.kind == "train"]
    assert job.status == JobStatus.FAILED
    agent = going(made)
    assert (agent["state"], agent["takes"]) == ("stopped", None)
    assert agent["sentence"] == (
        f"Training failed. The graphics card ran out of memory. New label stopped here. {CONFIRM}"
    )
    # Why it stopped stands alone too, with the work that failed, for a page that links it.
    assert agent["reason"] == "The graphics card ran out of memory."
    assert agent["stopped_job"] == job.id
    # It does not try again, whatever else changes: not when it looks, not on a tick.
    changes = store.change_version(made.pid)
    assert look(made) is None and made.service.continuation.tick() == []
    assert store.change_version(made.pid) == changes
    assert len([j for j in store.list(Job, made.pid) if j.kind == "train"]) == 1
    # A manager confirms the step: what stopped New label there is gone, and it goes on.
    monkeypatch.setattr(recipes, "trainer", trainer)
    made.run("train")
    assert "train" not in course(made).taken
    assert going(made)["state"] == "working" and look(made) == "compare"


def test_a_step_that_a_restart_interrupted_is_started_once_more(lab, monkeypatch):
    made = lab(volumes=10)
    store = made.store
    begin(made)
    look(made)
    review(made)
    recipes = made.service.learning.recipes
    trainer = recipes.trainer
    release = Event()

    def stalled(recipe, config):
        assert release.wait(60)
        raise DomainError("Never reached: the job was ended before it could say so.")

    monkeypatch.setattr(recipes, "trainer", stalled)
    continuation = made.service.continuation

    def restart():
        """Its job is ended as a restart of the server ends every unfinished one."""
        run = continuation.advance(made.pid, SPLEEN)
        assert run.action == "train"
        assert going(made)["state"] == "working" and going(made)["job"]["id"] == run.job_id
        # While its own work is under way it takes nothing.
        assert continuation.advance(made.pid, SPLEEN) is None
        made.service.jobs.interrupt()
        assert store.get(Job, run.job_id).status == JobStatus.INTERRUPTED

    restart()
    assert going(made)["takes"] == "train"
    restart()
    release.set()
    assert course(made).taken["train"].again is True
    agent = going(made)
    assert (agent["state"], agent["takes"]) == ("stopped", None)
    assert agent["sentence"] == (
        "Training was interrupted twice by a restart of the server. New label stopped here. "
        f"{CONFIRM}"
    )
    assert agent["reason"] == "Training was interrupted twice by a restart of the server."
    assert continuation.advance(made.pid, SPLEEN) is None
    monkeypatch.setattr(recipes, "trainer", trainer)
    made.run("train")
    assert look(made) == "compare"


def test_a_step_that_changed_nothing_is_not_taken_a_second_time(lab, monkeypatch):
    made = lab(volumes=10)
    store = made.store
    begin(made)
    agent = made.service.label_agent
    run = agent.run

    def idle(project_id, label_id, body, user_id, key=None, *, by_itself=False):
        # A step that runs and leaves every case as it was.
        return LabelRun(action=body.request.action)

    monkeypatch.setattr(agent, "run", idle)
    assert look(made) == "first"
    assert store.list(Proposal, made.pid) == [] and going(made)["takes"] == "first"
    # The same cases again would change nothing again: it says so and stops there.
    assert look(made) is None
    state = going(made)
    assert (state["state"], state["takes"]) == ("stopped", "first")
    assert state["sentence"] == f"First annotations ran and left the label where it was. {CONFIRM}"
    assert state["reason"] == "First annotations ran and left the label where it was."
    changes = store.change_version(made.pid)
    assert look(made) is None and made.service.continuation.tick() == []
    assert store.change_version(made.pid) == changes
    assert [step["action"] for step in made.record()["taken"]] == ["first"]
    # The record says which step is held and why, for as long as it is.
    assert [(step["action"], step["held"]) for step in made.record()["held"]] == [
        ("first", "First annotations ran and left the label where it was.")
    ]
    # A manager's own confirmation of the step is the way on.
    monkeypatch.setattr(agent, "run", run)
    made.run("first")
    assert "first" not in course(made).taken and made.record()["held"] == []
    assert going(made)["state"] == "review" and look(made) is None


def test_a_batch_that_gives_no_case_a_mask_stops_it_with_what_the_batch_said(lab, monkeypatch):
    made = lab(volumes=10)
    begin(made)

    def down(project, model, image, prompt="", affine=None):
        raise DomainError("The model could not be loaded.")

    monkeypatch.setattr(made.service.models, "predict", down)
    assert look(made) == "first"
    state = going(made)
    assert (state["state"], state["takes"]) == ("stopped", None)
    assert state["sentence"] == (
        "First annotations failed. Segmentation failed for every selected image. See Activity "
        f"for details. New label stopped here. {CONFIRM}"
    )
    # The reason leaves out where to look: the page that shows it links the batch.
    assert state["reason"] == "Segmentation failed for every selected image."
    assert state["stopped_job"]
    assert look(made) is None


def test_a_step_that_lacks_its_model_has_nothing_to_confirm(lab):
    made = lab(volumes=10)
    # No specialist supports the label and no hosted vision model is set up. It waits for
    # a manager, who has nothing to confirm: the pages say what is missing instead.
    agent = begin(made, LESION)
    assert (agent["state"], agent["step"], agent["blocked"]) == ("manager", "first", True)
    assert agent["sentence"] == NO_HOSTED
    # With a hosted vision model the same step waits for that manager's approval.
    made.stand_ins()
    agent = going(made, LESION)
    assert (agent["state"], agent["step"], agent["blocked"]) == ("manager", "first", False)


def approve(made, label=SPLEEN):
    status = made.status(label)
    chosen = next(m for m in status["vision_models"] if m["id"] == status["hosted"]["id"])
    return made.settings(label, sends=True, confirm_sends=True, confirm_target=chosen["target"])


def test_the_label_uses_its_own_model_even_on_a_shared_gateway(lab):
    made = lab(volumes=3)
    reader = made.stand_ins()
    second = made.hosted("Second vision model")
    made.rewrite(Project, made.pid, lambda d: d.update(annotation_model_id=second.id))
    before = made.status(LESION)
    assert before["hosted"]["id"] == second.id
    other, astra = before["vision_models"]
    assert other["host"] == astra["host"] == "vision.test"
    assert other["target"] != astra["target"]
    assert not before["sharing_approved"]
    begin(made, LESION)
    approve(made, LESION)
    first = made.preview("first", LESION)
    assert first["vision"] == other and first["first"]["locator_id"] == second.id
    assert made.status(LESION)["sharing_approved"]
    assert made.refuse_settings(LESION, vision_model_id=made.specialist.id)[0] == 422
    # A changed selection invalidates the preview and clears its old approval.
    saved = made.settings(LESION, vision_model_id=made.astra.id)
    assert not saved["sends"] and not saved["sends_target"] and not saved["sends_to"]
    assert made.refused(first, LESION)[0] == 409
    assert made.status(SPLEEN)["hosted"]["id"] == second.id
    assert made.preview("first", LESION)["first"]["locator_id"] == made.astra.id
    assert (
        made.refuse_settings(
            LESION, sends=True, confirm_sends=True, confirm_target=other["target"]
        )[0]
        == 409
    )
    assert look(made, LESION) is None and reader.located == 0
    # The project default and local specialist remain independent of the choice.
    begin(made, vision_model_id=made.astra.id)
    assert look(made) == "first"
    check = made.preview("check")
    assert check["vision"] == astra and check["check"]["model_id"] == made.astra.id
    approve(made)
    assert look(made) == "check"
    assert {use.model_id for use in made.sent()} == {made.astra.id}


def test_sharing_needs_the_approved_connection_and_a_live_selection(lab):
    made = lab(volumes=3)
    reader = made.stand_ins()
    second = made.hosted("Other")
    begin(made, LESION)
    approved = approve(made, LESION)
    # A legacy host-only approval must not authorize a model.
    made.rewrite(LabelWork, approved["id"], lambda d: d.pop("sends_target"))
    assert not made.status(LESION)["sharing_approved"]
    assert look(made, LESION) is None
    approve(made, LESION)
    # Replacing the remote model behind the same record must not reuse approval.
    made.rewrite(ModelRecord, made.astra.id, lambda d: d["config"].update(model="other"))
    assert not made.status(LESION)["sharing_approved"]
    assert look(made, LESION) is None
    made.rewrite(ModelRecord, made.astra.id, lambda d: d.update(archived=True))
    status = made.status(LESION)
    assert status["hosted"] is None and status["sends_host"] is None
    assert "unavailable" in made.preview("first", LESION)["blocker"]
    assert look(made, LESION) is None and reader.located == 0
    made.settings(LESION, vision_model_id=second.id)
    assert not made.status(LESION)["sharing_approved"]
    approve(made, LESION)
    assert look(made, LESION) == "first"
    assert {use.model_id for use in made.sent()} == {second.id}


def test_images_leave_only_under_a_managers_standing_approval(lab):
    made = lab(volumes=10)
    store = made.store
    # No hosted vision model: there is no host that an approval could name.
    assert made.refuse_settings(LESION, sends=True, confirm_sends=True) == (
        422,
        NOTHING_TO_SEND_TO,
    )
    reader = made.stand_ins()
    agent = begin(made, LESION)
    # No specialist supports the label, so its first annotations send images.
    assert (agent["state"], agent["takes"], agent["blocked"]) == ("manager", None, False)
    assert agent["sentence"] == (
        "First annotations send images to Astra at vision.test, which needs a manager’s approval. "
        "A manager confirms them in New label, and can approve every later step there too."
    )
    assert look(made, LESION) is None and reader.located == 0
    assert store.list(Proposal, made.pid) == []
    # The approval needs its own confirmation, and names the host and the manager.
    assert made.refuse_settings(LESION, sends=True) == (422, CONFIRM_SENDS)
    saved = approve(made, LESION)
    assert (saved["sends_by"], saved["sends_to"]) == (made.me()["id"], ["vision.test"])
    assert saved["sends_at"]
    status = made.status(LESION)
    assert (status["sends_by"], status["sends_host"]) == ("owner", "vision.test")
    assert (status["agent"]["state"], status["agent"]["takes"]) == ("working", "first")

    # The hosted model moves to another host: the approval does not name that one.
    def host(name):
        def change(data):
            data["config"]["url"] = f"https://{name}/v1/chat/completions"

        made.rewrite(ModelRecord, made.astra.id, change)

    host("elsewhere.test")
    agent = going(made, LESION)
    assert agent["state"] == "manager" and "elsewhere.test" in agent["sentence"]
    assert look(made, LESION) is None and reader.located == 0
    host("vision.test")
    assert look(made, LESION) == "first"
    assert reader.located > 0 and len(store.list(Proposal, made.pid)) == 5
    (use,) = made.sent()
    assert (use.destination, use.purpose, use.label_ids) == ("vision.test", "locate", [LESION])
    # Taken back, the next step that sends images waits for a manager again.
    saved = made.settings(LESION, sends=False)
    assert (saved["sends"], saved["sends_by"], saved["sends_to"]) == (False, None, [])
    review(made, LESION)
    for step in ("train", "compare"):
        assert look(made, LESION) == step
    located = reader.located
    # The trained version takes nothing over: the next first annotations are the hosted
    # model's again, and they wait for a manager while sending is not approved.
    agent = going(made, LESION)
    assert (agent["state"], agent["takes"], agent["step"]) == ("manager", None, "first")
    assert agent["sentence"] == (
        "First annotations send images to Astra at vision.test, which needs a manager’s approval. "
        "A manager confirms them in New label, and can approve every later step there too."
    )
    assert look(made, LESION) is None and reader.located == located
    assert store.get(Project, made.pid).defaults == {}
    # Approved again, the hosted model finds the label on the next cases.
    approve(made, LESION)
    assert look(made, LESION) == "first" and reader.located > located
    assert {use.purpose for use in made.sent()} == {"locate"}


def test_the_check_is_left_out_without_the_approval_and_taken_with_it(http, client, lab):
    made = lab(volumes=10)
    reader = made.stand_ins()
    begin(made)
    assert look(made) == "first"
    # A hosted model could look at the specialist's masks first. That sends images, so
    # without the approval the masks go to the people who review, and it says so.
    status = made.status()
    assert (status["step"], status["agent"]["state"], status["agent"]["takes"]) == (
        "check",
        "review",
        None,
    )
    assert CHECK_NOT_APPROVED in status["notes"]
    assert look(made) is None and reader.looks == []
    approve(made)
    status = made.status()
    assert CHECK_NOT_APPROVED not in status["notes"]
    assert (status["agent"]["state"], status["agent"]["takes"]) == ("working", "check")
    assert look(made) == "check"
    assert reader.looks and going(made)["state"] == "review"
    # Nothing was accepted: auto-accept is off, so every mask waits for a person.
    assert made.status()["cases"]["accepted"]["total"] == 0
    # The account that approved stops managing the project: its approval no longer stands.
    lead = client.post("/api/auth/users", {"username": "lead", "password": PASSWORD})
    client.request("PUT", made.prefix + "/members", {"user_id": lead["id"], "roles": ["manager"]})
    sign_in(http, "lead")
    made.settings(sends=False)
    approve(made)
    sign_in(http, "owner")
    assert made.status()["sends_by"] == "lead"
    client.request("PUT", made.prefix + "/members", {"user_id": lead["id"], "roles": ["annotator"]})
    status = made.status()
    assert status["sends_by"] is None and SENDER_GONE in status["notes"]


def test_with_auto_accept_the_check_reviews_training_cases_and_people_the_held_out_ones(lab):
    made = lab(volumes=10)
    made.stand_ins()
    begin(made)
    approve(made)
    made.settings(auto_accept=True, confirm_auto_accept=True)
    assert look(made) == "first"
    assert look(made) == "check"
    status = made.status()
    # Three training cases passed every check and were accepted without a person. The
    # two held-out cases always wait for one.
    assert status["cases"]["accepted"] == {"total": 3, "held_out": 0}
    assert status["cases"]["generated"] == {"total": 2, "held_out": 2}
    assert status["agent"]["state"] == "review"
    assert look(made) is None
    assert review(made) == 2
    assert look(made) == "train"


def test_a_tick_looks_once_at_what_changed_and_never_takes_the_server_down(
    lab, monkeypatch, caplog
):
    made = lab(volumes=10)
    continuation = made.service.continuation
    looks = []
    advance = continuation.advance

    def counted(project_id, label_id):
        looks.append(label_id)
        return advance(project_id, label_id)

    monkeypatch.setattr(continuation, "advance", counted)
    # A label that is not started is not looked at.
    assert continuation.tick() == [] and looks == []
    begin(made)
    (run,) = continuation.tick()
    assert run.action == "first" and looks == [SPLEEN]
    # Its own work is under way or just ended: one more look, and then none until the
    # project changes.
    ended(made, run.job_id)
    assert continuation.tick() == []
    seen = len(looks)
    assert continuation.tick() == [] and continuation.tick() == []
    assert len(looks) == seen
    review(made)
    (run,) = continuation.tick()
    assert run.action == "train"
    ended(made, run.job_id)

    # A look that fails is said in the log, and the next tick still runs.
    def fails(project_id, label_id):
        raise RuntimeError("no such luck")

    monkeypatch.setattr(continuation, "advance", fails)
    with caplog.at_level(logging.ERROR, logger="monailabel.server.label_course"):
        assert continuation.tick() == []
    assert "New label could not go on with label" in caplog.text
    monkeypatch.setattr(continuation, "advance", counted)
    made.add(1)
    assert [run.action for run in continuation.tick()] == ["compare"]


def test_the_servers_own_look_takes_the_steps_and_stops_with_the_server(lab):
    made = lab(volumes=10)
    continuation = made.service.continuation
    continuation.interval = 0.05
    begin(made)
    continuation.start()
    try:
        deadline = time.monotonic() + 60
        while going(made)["state"] != "review":
            assert time.monotonic() < deadline, going(made)
            time.sleep(0.05)
    finally:
        continuation.close()
    assert len(made.store.list(Proposal, made.pid)) == 5
    review(made)
    time.sleep(0.3)
    # Stopped: nothing is taken any more.
    assert made.versions() == [] and going(made)["takes"] == "train"


def test_everyone_in_the_project_can_follow_it_and_only_managers_change_it(http, client, lab):
    made = lab(volumes=10)
    url = made.prefix + "/label-agents"
    assert client.get(url) == []
    begin(made)
    look(made)
    (agent,) = client.get(url)
    assert agent == made.status()["agent"]
    assert (agent["state"], agent["generated"], agent["mine"]) == ("review", 5, 5)
    reader = client.post("/api/auth/users", {"username": "reader", "password": PASSWORD})
    outsider = client.post("/api/auth/users", {"username": "outsider", "password": PASSWORD})
    assert outsider["id"]
    client.request(
        "PUT", made.prefix + "/members", {"user_id": reader["id"], "roles": ["reviewer"]}
    )
    sign_in(http, "reader")
    (seen,) = client.get(url)
    # The same state. A reviewer submits no generated mask, so none is counted as theirs.
    assert seen == agent | {"mine": 0}
    assert http.get(made.agent()).status_code == 403
    assert http.put(made.agent() + "/settings", json={"base_version": 1}).status_code == 403
    sign_in(http, "outsider")
    assert http.get(url).status_code == 403
    sign_in(http, "owner")
    # A second label is listed once it is started, in the order of the labels.
    begin(made, LESION)
    assert [item["label"] for item in client.get(url)] == ["Spleen", "Lesion X"]


def test_what_holds_a_step_is_worked_out_from_its_last_run():
    taken = StepTaken(action="train", at="2026-12-27T00:00:00Z", job_id="j", key="k")
    made = LabelCourse(project_id="p", label_id=1, taken={"train": taken})

    def job(status, error=None):
        return {
            "j": Job(id="j", project_id="p", kind="train", request={}, status=status, error=error)
        }

    assert held("train", None, {}) is None and held("compare", made, {}) is None
    # Its job succeeded, or has not ended: nothing holds the step.
    assert held("train", made, job(JobStatus.SUCCEEDED)) is None and held("train", made, {}) is None
    assert held("train", made, job(JobStatus.INTERRUPTED)) is None
    cancelled = held("train", made, job(JobStatus.CANCELLED))
    assert (cancelled.state, cancelled.takes) == ("stopped", None)
    assert cancelled.sentence == f"Training was cancelled. New label stopped here. {CONFIRM}"
    assert (cancelled.reason, cancelled.job_id) == ("Training was cancelled.", "j")
    failed = held("train", made, job(JobStatus.FAILED))
    assert failed.sentence == (
        f"Training failed. See Activity for its log. New label stopped here. {CONFIRM}"
    )
    assert failed.reason == "Training failed."
    # A step that could not be taken is planned again when the project changes.
    waits = LabelCourse(
        project_id="p",
        label_id=1,
        taken={"train": taken.model_copy(update={"held": "Too few cases.", "ran": False})},
    )
    blocked = held("train", waits, {})
    assert (blocked.state, blocked.sentence, blocked.takes) == (
        "manager",
        "Too few cases.",
        "train",
    )


def test_cases_that_people_hold_are_waited_for_and_no_manager_is_asked(http, lab):
    made = lab(volumes=10)
    begin(made)
    assert look(made) == "first"
    # The cases of the label, each with its place, how it stands and what made its mask.
    specialist = made.status()["specialist"]["name"]
    listed = made.client.get(made.agent() + "/cases")
    assert [case["name"] for case in listed] == [asset["name"] for asset in made.assets]
    assert sorted(c["asset_id"] for c in listed if c["membership"] == "held_out") == sorted(
        made.status()["held_out_assets"]
    )
    assert {c["membership"] for c in listed} == {"training", "held_out"}
    generated = [case for case in listed if case["state"] == "generated"]
    assert len(generated) == 5 and {case["source"] for case in generated} == {specialist}
    assert all(
        c["state"] == "waiting" and c["source"] is None for c in listed if c not in generated
    )
    assert not any(case["holder"] or case["flagged"] for case in listed)
    # Someone saves edits to one of the generated masks. It still waits for a person, and
    # it is counted apart, because My Work lists it as that person's saved edit.
    agent = going(made)
    assert (agent["generated"], agent["mine"], agent["editing"]) == (5, 5, 0)
    edited = generated[0]["asset_id"]
    saved = http.post(
        f"/api/assets/{edited}/mask-draft",
        params={"mode": "annotation", "base_revision": 0},
        content=np.asarray(made.truth(edited), dtype=np.uint8).tobytes(),
        headers={"X-Draft-Version": "new", "X-Draft-Owner": made.me()["id"]},
    )
    assert saved.status_code == 200, saved.text
    agent = going(made)
    assert (agent["generated"], agent["mine"], agent["editing"]) == (5, 4, 1)
    gone = http.post(
        f"/api/assets/{edited}/drafts/{saved.json()['id']}/discard-draft",
        params={"mode": "annotation"},
        json={},
    )
    assert gone.status_code == 200, gone.text
    assert going(made)["editing"] == 0
    assert review(made) == 5
    accepted = [c for c in made.client.get(made.agent() + "/cases") if c["state"] == "accepted"]
    assert {case["asset_id"] for case in accepted} == {case["asset_id"] for case in generated}
    assert {case["source"] for case in accepted} == {specialist}
    # A person has every case without a mask open in a viewer, with a draft of their own.
    me = made.me()
    drafts = {}
    for asset in made.client.get(made.prefix + "/assets"):
        if asset["annotation_id"]:
            continue
        saved = http.post(
            f"/api/assets/{asset['id']}/mask-draft",
            params={"mode": "annotation", "base_revision": 0},
            content=np.asarray(made.truth(asset["id"]), dtype=np.uint8).tobytes(),
            headers={"X-Draft-Version": "new", "X-Draft-Owner": me["id"]},
        )
        assert saved.status_code == 200, saved.text
        drafts[asset["id"]] = saved.json()["id"]
    assert len(drafts) == 5
    # The cases say who they are with.
    held = {c["asset_id"]: c["holder"] for c in made.client.get(made.agent() + "/cases")}
    assert {asset: held[asset] for asset in drafts} == dict.fromkeys(drafts, me["username"])
    assert all(holder is None for asset, holder in held.items() if asset not in drafts)
    assert look(made) == "train"
    assert look(made) == "compare"
    # Nothing here is a manager's to do: it waits for the people who hold the cases, says
    # how many cases and why, and how its version stands.
    agent = going(made)
    assert (agent["state"], agent["takes"], agent["step"]) == ("people", None, "first")
    assert agent["sentence"] == (
        '5 cases of "Spleen" are accepted. 5 cases without a mask of "Spleen" get no first '
        "annotation now, because a case holds one mask: 5 have other work under way, such as a "
        "draft or an assignment."
    )
    assert agent["next"] == FREE_AGAIN
    assert "manager" not in agent["sentence"] + agent["next"]
    assert agent["standing"].startswith(
        "Spleen local model is trained and listed under Models. Spleen local model scored "
        "1.000 on 2 held-out patient groups, which meets what this run asks of a local model"
    )
    assert look(made) is None and look(made) is None
    # One of the cases is free again, and New label takes it with the model it started with.
    asset, draft = next(iter(drafts.items()))
    gone = http.post(
        f"/api/assets/{asset}/drafts/{draft}/discard-draft", params={"mode": "annotation"}, json={}
    )
    assert gone.status_code == 200, gone.text
    agent = going(made)
    assert (agent["state"], agent["takes"]) == ("working", "first")
    assert agent["sentence"] == (
        '1 of the 5 cases without a mask of "Spleen" can get a first annotation now. VISTA3D '
        "can annotate it on this server."
    )
    assert look(made) == "first"
    assert made.predicted[-1] == made.specialist.id
    # A label whose first annotations wait for a model is still a manager's to settle.
    waits = turn(
        steps=[StepState(action="first", available=False, proposed=False, sentence="No model.")],
        wanted=set(),
        done="Done.",
        review=None,
        busy=[],
        waiting=3,
        sends_first=True,
        destination=None,
        approved=False,
        auto_accept=False,
        course=None,
        ended={},
    )
    assert (waits.state, waits.sentence, waits.at) == ("manager", "No model.", "first")
    # Nothing is there to confirm: the pages say what is missing instead.
    assert waits.blocked


def test_a_version_that_meets_what_the_run_asks_takes_nothing_over(lab):
    made = lab(volumes=5)
    # People accept the specialist's masks as they are, and the trained version lies one
    # voxel off them. The specialist's exact agreement with its own masks is no score to
    # beat, so the version meets what the run asks on the floors alone. New label says
    # so and ends there: it writes no default.
    made.shift = {"monai-unet": 1}
    begin(made, min_held_out=1)
    assert look(made) == "first"
    assert review(made) == 5
    assert look(made) == "train"
    assert look(made) == "compare"
    (evaluation,) = made.store.list(Evaluation, made.pid)
    assert evaluation.candidate.per_class[SPLEEN] == pytest.approx(6 / 7)
    assert evaluation.baseline.per_class[SPLEEN] == 1
    assert look(made) is None
    assert made.store.get(Project, made.pid).defaults == {}
    assert made.store.list(Promotion, made.pid) == []
    status = made.status()
    agent = status["agent"]
    assert agent["state"] == "done" and status["candidate"]["passes"] is True
    assert agent["sentence"] == (
        "Spleen local model scored 0.857 on 1 held-out patient group, which meets what this "
        "run asks of a local model (0.850, every case 0.700). The accepted mask of that case "
        "began as VISTA3D's own, so VISTA3D has no score of its own on it. Choose Spleen "
        'local model wherever a model is chosen. Nothing waits for "Spleen". Import more '
        "volumes to go on."
    )
    assert [step["step"] for step in agent["path"]][-1] == "compare"
    # The steps it took by itself end with the comparison.
    assert [step["action"] for step in made.record()["taken"]] == ["first", "train", "compare"]


def test_the_end_reads_as_done_with_how_the_version_stands(lab):
    made = lab(volumes=5)
    begin(made, min_held_out=1)
    assert look(made) == "first"
    assert review(made) == 5
    assert look(made) == "train"
    assert look(made) == "compare"
    # Every case is accepted and no further step is due: it is done, and says how the
    # version stands, with its score.
    assert look(made) is None
    agent = going(made)
    assert (agent["state"], agent["takes"], agent["job"], agent["next"]) == (
        "done",
        None,
        None,
        None,
    )
    standing = (
        "Spleen local model scored 1.000 on 1 held-out patient group, which meets what this "
        "run asks of a local model (0.850, every case 0.700). The accepted mask of that case "
        "began as VISTA3D's own, so VISTA3D has no score of its own on it. Choose Spleen "
        "local model wherever a model is chosen."
    )
    assert agent["sentence"] == (
        f'{standing} Nothing waits for "Spleen". Import more volumes to go on.'
    )
    assert agent["standing"] == (
        f"Spleen local model is trained and listed under Models. {standing}"
    )
    assert agent["generated"] == agent["submitted"] == 0
