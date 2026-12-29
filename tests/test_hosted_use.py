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

"""Every image sent to a hosted model is counted before it leaves, and no case is named."""

import json
import time

import httpx
import numpy as np
import pytest

from monailabel.core.errors import DomainError, NotFound
from monailabel.core.label_agent import HostedUse
from monailabel.core.models import (
    TERMINAL_STATUSES,
    Asset,
    ClassificationObject,
    ImageRegion,
    Job,
    Label,
    ModelRecord,
    Proposal,
    RegionProposal,
    RoiRequest,
    SliceScope,
)
from monailabel.core.ports import MaskSlice
from monailabel.server.hosted_use import HostedLedger

# The real client, kept so that a test can stand in for a hosted service.
CLIENT = httpx.Client
LIVER = Label(id=1, name="Liver")
PICTURE = np.full((8, 10, 3), 0.5, np.float32)
URL = "https://vision.test/v1/chat/completions"


def view():
    mask = np.zeros((8, 10), bool)
    mask[2:5, 3:7] = True
    return MaskSlice(PICTURE, mask, (2, 3, 4, 6))


def segment(service, model):
    return service.models.providers[model.provider].predict(PICTURE, [LIVER], "", model)


def classify(service, model):
    marked = [
        ClassificationObject(id="a", label_id=1, region=ImageRegion(x=1, y=1, width=3, height=3))
    ]
    return service.models.classifiers[model.provider].classify(
        PICTURE, marked, ["Type A", "Type B"], "", model
    )


def check(service, model):
    return service.models.reviewers[model.provider].review(view(), LIVER, "", model)


def locate(service, model):
    return service.models.locators[model.provider].locate(PICTURE, LIVER, "", model)


# What each kind of request is counted as, and the images that one request carries.
ASKS = {
    "annotate": (segment, 1),
    "classify": (classify, 2),
    "check": (check, 1),
    "locate": (locate, 1),
}


@pytest.fixture
def workspace(http, client):
    project = client.post(
        "/api/projects",
        {"name": "Counted", "labels": [{"id": 0, "name": "Background"}, LIVER.model_dump()]},
    )
    return http.app.state.services, project["id"]


def hosted(service, project_id, provider="openai-chat-polygons", **config):
    model = ModelRecord(
        project_id=project_id,
        name="Astra",
        provider=provider,
        label_ids=[0],
        config={"url": URL, "model": "astra-1"} | config,
    )
    with service.store.transaction() as session:
        session.insert(model)
    return model


def counted(service, project_id):
    with service.store.reading() as session:
        return HostedLedger.of(session, project_id)


def images_in(request):
    """The images that one request to a hosted service carries."""
    if request.headers.get("content-type") == "image/png":
        return 1
    body = json.loads(request.content)
    if "image" in body:
        return 1

    def walk(value):
        if isinstance(value, dict):
            own = value.get("type") in {"image_url", "image", "input_image"}
            return own + sum(walk(item) for item in value.values())
        return sum(walk(item) for item in value) if isinstance(value, list) else 0

    return walk(body)


def listen(monkeypatch, service, project_id, answer=None):
    """Stand in for the hosted service. Each request notes the images it carries and the
    count that the ledger already held when it arrived."""
    arrived = []

    def respond(request):
        arrived.append(
            (
                request.url.host,
                images_in(request),
                sum(use.images for use in counted(service, project_id)),
            )
        )
        if answer is None:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=answer)

    monkeypatch.setattr(
        httpx, "Client", lambda **kw: CLIENT(transport=httpx.MockTransport(respond), **kw)
    )
    return arrived


@pytest.mark.parametrize("purpose", sorted(ASKS))
def test_an_image_is_counted_before_it_leaves_also_when_the_request_fails(
    workspace, monkeypatch, purpose
):
    service, project_id = workspace
    ask, images = ASKS[purpose]
    model = hosted(service, project_id)
    arrived = listen(monkeypatch, service, project_id)
    for number in (1, 2):
        # The service is down: nothing comes back, and the images still left.
        with pytest.raises(DomainError):
            ask(service, model)
        # The request carried what was counted, and it was counted when it arrived.
        assert arrived[-1] == ("vision.test", images, images * number)
    (use,) = counted(service, project_id)
    assert use.model_dump(exclude={"id", "created_at", "last_at"}) == {
        "project": project_id,
        # A classifier is asked about objects, not about one label.
        "label_ids": [] if purpose == "classify" else [1],
        "purpose": purpose,
        "job_kind": "",
        "model_id": model.id,
        "model": "Astra",
        "model_ref": "astra-1",
        "destination": "vision.test",
        "images": images * 2,
        "requests": 2,
    }
    assert use.last_at >= use.created_at
    # The row is no working record of the project: nothing that lists a project's records,
    # exports them or compares them before and after a check sees it.
    assert service.store.list(HostedUse, project_id) == []
    with service.store.reading() as session:
        (column,) = session.connection.execute(
            "SELECT project_id FROM records WHERE kind='HostedUse'"
        ).fetchone()
    assert column is None


@pytest.mark.parametrize(
    ("provider", "config"),
    [
        ("http-mask", {"url": "https://masks.test/predict", "model": None}),
        ("huggingface", {"url": "https://hf.test/models/x", "model": None}),
        ("anthropic-polygons", {"url": "https://claude.test/v1/messages"}),
        ("openai-polygons", {"url": "https://responses.test/v1/responses"}),
    ],
)
def test_every_kind_of_hosted_segmenter_is_counted_by_its_own_host(
    workspace, monkeypatch, provider, config
):
    service, project_id = workspace
    model = hosted(service, project_id, provider, **config)
    arrived = listen(monkeypatch, service, project_id)
    with pytest.raises(DomainError):
        segment(service, model)
    host = httpx.URL(config["url"]).host
    assert arrived == [(host, 1, 1)]
    (use,) = counted(service, project_id)
    assert (use.destination, use.images, use.purpose) == (host, 1, "annotate")


def test_what_is_refused_before_it_is_sent_is_not_counted(workspace, monkeypatch):
    service, project_id = workspace
    arrived = listen(monkeypatch, service, project_id)
    unnamed = hosted(service, project_id, model=None)
    locked = hosted(service, project_id, token_env="MONAILABEL_TEST_NO_SUCH_TOKEN")
    unsaved = hosted(service, project_id, credential_id="never-saved")
    nowhere = hosted(service, project_id, url="not a url")
    for model in (unnamed, locked, unsaved, nowhere):
        for ask, _ in ASKS.values():
            with pytest.raises(DomainError):
                ask(service, model)
    # A service that takes pictures is not sent a volume.
    volume = np.zeros((4, 4, 4, 1), np.float32)
    for provider in ("openai-chat-polygons", "huggingface"):
        model = hosted(service, project_id, provider)
        with pytest.raises(DomainError):
            service.models.providers[provider].predict(volume, [LIVER], "", model)
    assert arrived == [] and counted(service, project_id) == []
    # A service that takes arrays is, and it is counted.
    arrays = hosted(service, project_id, "http-mask", url="https://masks.test/predict")
    with pytest.raises(DomainError):
        service.models.providers["http-mask"].predict(volume, [LIVER], "", arrays)
    assert arrived == [("masks.test", 1, 1)]


def test_an_image_that_cannot_be_counted_does_not_leave(workspace, client, monkeypatch):
    service, project_id = workspace
    model = hosted(service, project_id)
    arrived = listen(monkeypatch, service, project_id)
    stray = model.model_copy(update={"project_id": "no-such-project"})
    nobody = model.model_copy(update={"project_id": None})
    for wrong in (stray, nobody):
        for ask, _ in ASKS.values():
            with pytest.raises(NotFound):
                ask(service, wrong)
    # A request that is still running when its project is deleted sends nothing more.
    client.request("DELETE", "/api/projects/" + project_id, {"confirmation_name": "Counted"})
    for ask, _ in ASKS.values():
        with pytest.raises(NotFound):
            ask(service, model)
    with pytest.raises(NotFound):
        service.models.hosted.sending(model, "locate", 3, [1])
    assert arrived == []
    with service.store.reading() as session:
        assert session.connection.execute(
            "SELECT count(*) FROM records WHERE kind='HostedUse'"
        ).fetchone() == (0,)


def test_the_count_is_kept_by_label_purpose_model_and_host(workspace):
    service, project_id = workspace
    ledger = service.models.hosted
    astra = hosted(service, project_id)
    other = hosted(service, project_id, url="https://other.test/v1/chat/completions")
    ledger.sending(astra, "check", 1, [1])
    ledger.sending(astra, "check", 4, [1])
    ledger.sending(astra, "locate", 2, [1])
    ledger.sending(astra, "check", 1, [2])
    ledger.sending(astra, "check", 1, [2, 1, 2, 0])
    ledger.sending(astra, "check")
    ledger.sending(other, "check", 3, [1])
    # The same model under a new name or address is the same model at another host.
    moved = astra.model_copy(
        update={"name": "Astra 2", "config": astra.config | {"url": "https://moved.test/v1"}}
    )
    ledger.sending(moved, "check", 1, [1])
    rows = sorted(
        (u.model_id == astra.id, u.destination, u.purpose, u.label_ids, u.images, u.requests)
        for u in counted(service, project_id)
    )
    assert rows == [
        (False, "other.test", "check", [1], 3, 1),
        (True, "moved.test", "check", [1], 1, 1),
        (True, "vision.test", "check", [], 1, 1),
        (True, "vision.test", "check", [1], 5, 2),
        (True, "vision.test", "check", [1, 2], 1, 1),
        (True, "vision.test", "check", [2], 1, 1),
        (True, "vision.test", "locate", [1], 2, 1),
    ]


GOOD = {
    "verdict": "correct",
    "problems": [],
    "label_visible": True,
    "explanation": "The outline follows the label.",
    "corrected_outline": [],
}


def test_a_check_of_generated_masks_is_counted_and_outlives_its_cases_and_its_job(
    http, client, seeded, monkeypatch
):
    setup, _ = seeded
    service = http.app.state.services
    project_id = setup["project_id"]
    prefix = "/api/projects/" + project_id
    body = {"task": "prepare", "options": {"model_ids": [setup["baseline_id"]], "limit": 2}}
    plan = client.post(prefix + "/agents/preview", body)
    job = client.post(prefix + "/agents/run", {"request": body, "fingerprint": plan["fingerprint"]})
    proposal_ids = client.wait(job["id"])["proposal_ids"]
    model = hosted(service, project_id)
    answer = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(GOOD)}}]}
    arrived = listen(monkeypatch, service, project_id, answer)
    request = {"proposal_ids": proposal_ids}
    plan = client.post(prefix + "/generated-masks/check/preview", request)
    assert counted(service, project_id) == [] and arrived == []
    job = client.post(
        prefix + "/generated-masks/check",
        {"request": request, "fingerprint": plan["fingerprint"], "allow_remote": True},
    )
    result = client.wait(job["id"])
    assert len(arrived) == result["answered"] > 0
    # One image a request, each counted before it left.
    assert [(host, images) for host, images, _ in arrived] == [("vision.test", 1)] * len(arrived)
    assert [before for _, _, before in arrived] == sorted(before for _, _, before in arrived)
    uses = counted(service, project_id)
    assert sum(use.images for use in uses) == sum(use.requests for use in uses) == len(arrived)
    assert {(u.purpose, u.job_kind, u.model_id, u.destination) for u in uses} == {
        ("check", "mask_check", model.id, "vision.test")
    }
    labels = {label for p in proposal_ids for label in service.store.get(Proposal, p).label_ids}
    assert {label for use in uses for label in use.label_ids} == labels
    # Nothing in the count names a case, a mask, a job or a person.
    assets = [service.store.get(Proposal, p).asset_id for p in proposal_ids]
    names = [service.store.get(Asset, a).name for a in assets]
    me = client.get("/api/auth/me")
    kept = json.dumps([use.model_dump(mode="json") for use in uses])
    for word in (*assets, *names, *proposal_ids, job["id"], me["id"], me["username"]):
        assert word not in kept
    assert set(HostedUse.model_fields) == {
        "id",
        "created_at",
        "project",
        "label_ids",
        "purpose",
        "job_kind",
        "model_id",
        "model",
        "model_ref",
        "destination",
        "images",
        "requests",
        "last_at",
    }
    # The cases go, and their jobs with them. The count stays as it was.
    every = [a["id"] for a in client.get(prefix + "/assets")]
    client.request("DELETE", prefix + "/assets", {"asset_ids": every})
    assert service.store.list(Asset, project_id) == []
    assert all(j.kind != "mask_check" for j in service.store.list(Job, project_id))
    assert counted(service, project_id) == uses


def test_a_box_or_region_asked_of_a_hosted_model_is_counted_slice_by_slice(
    http, client, seeded, monkeypatch
):
    setup, assets = seeded
    service = http.app.state.services
    project_id = setup["project_id"]
    model = hosted(service, project_id)
    nothing = {"choices": [{"finish_reason": "stop", "message": {"content": '{"polygons": []}'}}]}
    arrived = listen(monkeypatch, service, project_id, nothing)
    scope = SliceScope(axis=2, index=1, window=[0, 1])

    def region(chosen, end):
        request = RoiRequest(model_id=chosen.id, target="left kidney", slice=scope, end_index=end)
        job = service.regions.locate(assets[0]["id"], request)
        deadline = time.monotonic() + 30
        while (done := service.store.get(Job, job.id)).status not in TERMINAL_STATUSES:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        return done

    assert region(model, 3).status == "succeeded"
    # Three slices, three requests of one image, each counted before it left and once.
    assert arrived == [("vision.test", 1, 1), ("vision.test", 1, 2), ("vision.test", 1, 3)]
    (use,) = counted(service, project_id)
    # The target is free text: the count names no label of the project.
    assert (use.purpose, use.job_kind, use.label_ids, use.images, use.requests) == (
        "locate",
        "roi",
        [],
        3,
        3,
    )
    assert (use.model_id, use.destination) == (model.id, "vision.test")
    assert len(service.store.list(RegionProposal, project_id)) == 1
    # A model that is refused before anything is sent counts nothing.
    unnamed = hosted(service, project_id, model=None)
    assert region(unnamed, 2).status == "failed"
    assert len(arrived) == 3 and counted(service, project_id) == [use]
