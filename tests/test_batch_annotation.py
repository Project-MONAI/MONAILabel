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

"""Batch inference preserves held-out references and requires real human decisions."""

from threading import Event

import numpy as np
import pytest
from chat_fixture import call as tool
from volume_fixture import reference_mask

from monailabel.core.errors import DomainError
from monailabel.core.evaluation import EvaluationReservation
from monailabel.core.models import (
    Annotation,
    Asset,
    BatchAnnotateRequest,
    Job,
    JobStatus,
    Proposal,
    ReviewDecision,
    ReviewRequest,
)


def test_chat_batch_runs_first_five_and_submits_only_requested_label(http, client, seeded):
    setup, assets = seeded
    service = http.app.state.services
    service.assistants.provider.queue = [
        tool(
            "annotate_batch",
            targets=["Region A"],
            model_name="Test segmenter",
            limit=5,
            submit_for_review=True,
        )
    ]
    body = {
        "message": "Segment Region A in the first 5 images with Test segmenter and submit "
        "them for review",
        "request_id": "a" * 32,
    }
    path = f"/api/projects/{setup['project_id']}/assistant"
    reply = client.post(path, body)
    result = client.wait(reply["job_id"])
    assert result["asset_ids"] == [a["id"] for a in assets[:5]]
    assert len(result["annotation_ids"]) == 5
    assert result["failed"] == []
    logs = client.get(f"/api/jobs/{reply['job_id']}/logs")
    assert any("Image 1 of 5" in e["message"] for e in logs["entries"])
    assert sum("submitted for pending review" in e["message"] for e in logs["entries"]) == 5
    download = http.get(f"/api/jobs/{reply['job_id']}/logs/download")
    assert "batch-segmentation-" in download.headers["content-disposition"]
    assert "Batch segmentation completed." in download.text
    for identifier in result["annotation_ids"]:
        annotation = service.store.get(Annotation, identifier)
        proposal = service.store.get(Proposal, annotation.proposal_id)
        assert annotation.covered_labels == [0, 1]
        assert proposal.label_ids == [1]
        assert proposal.model_ids == [setup["baseline_id"]]
        assert set(np.unique(service.artifacts.array(annotation.mask_key))) == {0, 1}
        assert annotation.reviewer == client.get("/api/auth/me")["id"]
    assert service.store.list(ReviewDecision, setup["project_id"]) == []
    assert http.post(f"/api/projects/{setup['project_id']}/snapshots").status_code == 422
    assert client.post(path, body) == reply
    assert len(service.store.list(Annotation, setup["project_id"])) == 5


def test_batch_skips_evaluation_aliases_saved_annotations_and_pending_proposals(
    http, client, seeded
):
    setup, assets = seeded
    service = http.app.state.services
    store = service.store
    with store.transaction() as session:
        session.insert(
            EvaluationReservation(
                project_id=setup["project_id"],
                group_id=assets[0]["group_id"],
                image_keys=[assets[1]["image_key"]],
            )
        )
    proposal = client.wait(client.post(f"/api/assets/{assets[2]['id']}/annotate", {})["id"])
    client.post(
        f"/api/assets/{assets[2]['id']}/review",
        {
            "base_revision": 0,
            "proposal_id": proposal["proposal_id"],
            "covered_labels": [0, 1, 2],
        },
    )
    client.wait(client.post(f"/api/assets/{assets[3]['id']}/annotate", {})["id"])
    job = service.batch_annotations.start(
        setup["project_id"], BatchAnnotateRequest(limit=100), "test"
    )
    result = client.wait(job.id)
    assert result["asset_ids"] == [a["id"] for a in assets[4:6] + assets[9:]]
    assert result["annotation_ids"] == []
    assert len(store.list(Annotation, setup["project_id"])) == 1


def test_batch_preserves_concurrent_edit_and_reports_partial_failure(
    http, client, seeded, monkeypatch
):
    setup, assets = seeded
    service = http.app.state.services
    original = service.models.predict
    calls = 0

    def predict(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            service.annotations.review(
                assets[0]["id"],
                ReviewRequest(
                    base_revision=0,
                    covered_labels=[0, 1, 2],
                    reviewer="human",
                ),
                imported_mask=np.zeros(assets[0]["spatial_shape"], dtype=np.uint8),
            )
        if calls == 2:
            raise DomainError("Provider unavailable for this case")
        return original(*args, **kwargs)

    monkeypatch.setattr(service.models, "predict", predict)
    job = service.batch_annotations.start(
        setup["project_id"],
        BatchAnnotateRequest(
            limit=3,
            submit_for_review=True,
        ),
        "test",
    )
    result = client.wait(job.id)
    assert result["asset_ids"] == [assets[2]["id"]]
    assert len(result["failed"]) == 2
    first = service.store.get(Asset, assets[0]["id"])
    assert first.revision == 1
    assert service.store.get(Annotation, first.annotation_id).reviewer == "human"
    assert service.store.get(Asset, assets[1]["id"]).annotation_id is None


def test_cancel_batch_retains_completed_cases_without_publishing_inflight_case(
    http, client, seeded, monkeypatch
):
    setup, assets = seeded
    service = http.app.state.services
    original = service.models.predict
    entered, release = Event(), Event()
    calls = 0

    def predict(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            entered.set()
            assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(service.models, "predict", predict)
    job = service.batch_annotations.start(
        setup["project_id"],
        BatchAnnotateRequest(
            limit=3,
            submit_for_review=True,
        ),
        "test",
    )
    try:
        assert entered.wait(10)
        running = service.store.get(Job, job.id)
        assert 0 < running.progress < 1
        assert "Image 2 of 3" in running.progress_message
        assert any("segmentation started" in e.message for e in service.jobs.logs(job.id).entries)
        # Concurrent batches cannot select cases already claimed by this job.
        other = service.batch_annotations.start(
            setup["project_id"], BatchAnnotateRequest(limit=1), "test"
        )
        assert other.request["asset_ids"] == [assets[3]["id"]]
        service.jobs.cancel(other.id)
        service.jobs.cancel(job.id)
    finally:
        release.set()
    service.jobs.executor.shutdown(wait=True)
    saved = service.store.get(Job, job.id)
    assert saved.status == JobStatus.CANCELLED
    assert saved.result["asset_ids"] == [assets[0]["id"]]
    assert len(service.store.list(Annotation, setup["project_id"])) == 1
    assert not any(
        p.asset_id in {assets[1]["id"], assets[2]["id"]}
        for p in service.store.list(Proposal, setup["project_id"])
    )


def test_batch_validates_before_starting_and_requires_annotation_permission(http, client, seeded):
    setup, _ = seeded
    service = http.app.state.services
    with pytest.raises(DomainError):
        service.batch_annotations.start(
            setup["project_id"],
            BatchAnnotateRequest(
                model_id=setup["baseline_id"],
                label_ids=[99],
            ),
            "test",
        )
    assert service.store.list(Job, setup["project_id"]) == []
    user = client.post(
        "/api/auth/users", {"username": "reviewer", "password": "test-password-1234"}
    )
    client.request(
        "PUT",
        f"/api/projects/{setup['project_id']}/members",
        {
            "user_id": user["id"],
            "roles": ["reviewer"],
        },
    )
    client.post("/api/auth/login", {"username": "reviewer", "password": "test-password-1234"})
    service.assistants.provider.queue = [tool("annotate_batch", limit=5, submit_for_review=True)]
    response = http.post(
        f"/api/projects/{setup['project_id']}/assistant", json={"message": "Segment five"}
    )
    assert response.status_code == 403
    assert service.store.list(Job, setup["project_id"]) == []


def test_batch_all_failures_are_visible_in_result_and_logs(http, client, seeded, monkeypatch):
    from test_jobs import wait

    setup, _ = seeded
    service = http.app.state.services

    def fail(*args, **kwargs):
        raise DomainError("Model unavailable")

    monkeypatch.setattr(service.models, "predict", fail)
    job = service.batch_annotations.start(
        setup["project_id"],
        BatchAnnotateRequest(
            limit=2,
            submit_for_review=True,
        ),
        "test",
    )
    saved = wait(service.store, job.id)
    assert saved.status == JobStatus.FAILED
    assert saved.result["annotation_ids"] == []
    assert len(saved.result["failed"]) == 2
    assert sum(e.level == "error" for e in service.jobs.logs(job.id).entries) == 3
    assert service.store.list(Annotation, setup["project_id"]) == []


def test_explicit_vista_spleen_batch_overrides_selected_model(http, client, seeded, monkeypatch):
    from monailabel.core.models import Label, ModelRecord, Project

    setup, _ = seeded
    service = http.app.state.services
    project = service.store.get(Project, setup["project_id"])
    vista = ModelRecord(
        project_id=project.id,
        name="VISTA3D",
        provider="vista3d",
        read_only=True,
        label_ids=[0],
    )
    with service.store.transaction() as session:
        session.insert(vista)
        session.update(
            project.model_copy(
                update={
                    "labels": [
                        Label(id=0, name="Background"),
                        Label(id=1, name="Spleen"),
                        Label(id=2, name="Liver"),
                    ]
                }
            )
        )
    calls = []

    def predict(project, model, image, prompt, affine):
        assert model.id == vista.id
        assert model.label_ids == [0, 1]
        calls.append(model.id)
        mask = np.zeros(image.shape[:3], dtype=np.uint8)
        mask[2:5, 2:5, 2:5] = 1
        return mask

    monkeypatch.setattr(service.models, "predict", predict)
    service.assistants.provider.queue = [
        tool(
            "annotate_batch",
            targets=["spleen"],
            model_name="VISTA3D",
            limit=5,
            submit_for_review=True,
        )
    ]
    reply = client.post(
        f"/api/projects/{project.id}/assistant",
        {
            "message": (
                "Run VISTA3D segmentation to annotate spleen for first 5 images "
                "and submit them for review."
            ),
            "context": {"model_id": setup["baseline_id"]},
        },
    )
    result = client.wait(reply["job_id"])
    assert len(calls) == len(result["annotation_ids"]) == 5
    assert not result["failed"]
    assert all(p.label_ids == [1] for p in service.store.list(Proposal, project.id))
    assert service.store.list(ReviewDecision, project.id) == []


def test_chat_batch_adds_a_new_label_when_the_user_names_its_model(
    http, client, seeded, monkeypatch
):
    """Labels are named where masks are made, so a batch may name one the project lacks."""
    from monailabel.core.models import ModelRecord, Project

    setup, _ = seeded
    service = http.app.state.services
    pid = setup["project_id"]
    vista = ModelRecord(
        project_id=pid, name="VISTA3D", provider="vista3d", read_only=True, label_ids=[0]
    )
    with service.store.transaction() as session:
        session.insert(vista)
    labels = [label.name for label in service.store.get(Project, pid).labels]
    assert "Liver" not in labels

    def predict(project, model, image, prompt, affine):
        assert model.id == vista.id
        mask = np.zeros(image.shape[:3], dtype=np.uint8)
        mask[2:5, 2:5, 2:5] = model.label_ids[-1]
        return mask

    monkeypatch.setattr(service.models, "predict", predict)
    service.assistants.provider.queue = [
        tool("annotate_batch", targets=["liver"], model_name="VISTA3D", limit=2)
    ]
    reply = client.post(
        f"/api/projects/{pid}/assistant",
        {"message": "Annotate liver in 2 images with VISTA3D."},
    )
    # The user named the model, so nothing is left to choose and the batch starts.
    assert "agent" not in reply["data"]
    result = client.wait(reply["job_id"])
    assert len(result["asset_ids"]) == 2 and not result["failed"]
    project = service.store.get(Project, pid)
    assert [label.name for label in project.labels] == [*labels, "Liver"]
    proposals = service.store.list(Proposal, pid)
    assert len(proposals) == 2
    assert all(p.label_ids == [project.labels[-1].id] for p in proposals)


# A first annotation: a hosted vision model is shown slices of a volume and a local model
# draws the mask. The stand-ins below answer from the reference of the slice they are shown.
FIRST = (1, 4, 7, 10, 13, 16, 19, 22)
BETWEEN = (0, 3, 6, 9, 12, 15, 18, 21)
GUIDE = "The brighter of the two regions. Include its rim."


class Prisms:
    """Stands in for the local model: the box through every slice. It records its prompts."""

    def __init__(self):
        self.prompts = []
        self.empty = False

    def predict_prompted(self, image, label, model, spatial, plane, full, progress):
        from types import SimpleNamespace

        low, high = ([int(value) for value in corner] for corner in spatial.box)
        assert [low, high] == spatial.box, "whole voxels"
        self.prompts.append((model.provider, tuple(low), tuple(high), plane, full))
        mask = np.zeros(image.shape[:-1], dtype=np.uint8)
        if not self.empty:
            mask[low[0] : high[0] + 1, low[1] : high[1] + 1, :] = label
        progress(1.0)
        return SimpleNamespace(mask=mask)


class Hosted:
    """Stands in for the hosted model, and records every image that reaches it."""

    def __init__(self, service, assets, label_id):
        import json
        from threading import Event

        from monailabel.core.geometry import orient_plane
        from monailabel.providers import localization
        from monailabel.providers.remote import png_bytes
        from monailabel.server.first_annotation import Shown

        self.json, self.orient = json, orient_plane
        self.label_id, self.calls, self.bodies, self.script = label_id, [], [], {}
        self.hold, self.waiting, self.release = None, Event(), Event()
        self.slices, self.views, self.references = {}, {}, {}
        for number, asset in enumerate(assets):
            shown = Shown(service.artifacts.array(asset["image_key"]), asset["affine"])
            self.views[number] = shown
            self.references[number] = np.asarray(reference_mask(asset["id"]), dtype=np.uint8)
            for index in range(shown.count):
                picture = shown.picture(index)
                # A slice is sent enlarged to be located and as it is to be outlined.
                self.slices[localization.image(picture)] = (number, index)
                self.slices[png_bytes(picture)] = (number, index)

    def box(self, number, index):
        """The label on one slice as the hosted model sees it, or None."""
        plane = self.references[number][:, :, index] == self.label_id
        seen = self.orient(plane, self.views[number].orientation)
        if not seen.any():
            return None
        rows, columns = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
        return int(rows[0]), int(columns[0]), int(rows[-1]), int(columns[-1])

    def source(self, number, index):
        """The same box as rows and columns of the stored volume."""
        plane = self.references[number][:, :, index] == self.label_id
        rows, columns = np.flatnonzero(plane.any(axis=1)), np.flatnonzero(plane.any(axis=0))
        return int(rows[0]), int(columns[0]), int(rows[-1]), int(columns[-1])

    def answer(self, number, index, kind):
        import math

        box = self.box(number, index)
        height, width = self.views[number].picture(index).shape[:2]
        if kind == "box":
            found = []
            if box:
                found = [
                    {
                        "box_2d": [
                            math.ceil(1000 * box[0] / height),
                            math.ceil(1000 * box[1] / width),
                            math.floor(1000 * (box[2] + 1) / height),
                            math.floor(1000 * (box[3] + 1) / width),
                        ],
                        "label": "label",
                    }
                ]
            return {"boxes": found}
        # A picture is sent four times its size to be located and as it is to be outlined.
        scale = 4 if kind == "trace" else 1
        inset = 0.25 if kind == "trace" else 0
        corners = []
        if box:
            top, left = (box[0] + inset) * scale, (box[1] + inset) * scale
            bottom, right = (box[2] + 1 - inset) * scale, (box[3] + 1 - inset) * scale
            corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
        points = [{"x": x, "y": y} for x, y in corners]
        if kind == "trace":
            return {"outline": [{"points": points}] if box else []}
        return {"polygons": [{"label_id": self.label_id, "points": points}] if box else []}

    def respond(self, request):
        import base64

        import httpx

        body = self.json.loads(request.content)
        content = body["messages"][-1]["content"]
        assert len(content) == 2, "one text and one image"
        name = body["response_format"]["json_schema"]["name"]
        kind = {"label_boxes": "box", "label_outline": "trace", "segmentation": "outline"}[name]
        number, index = self.slices[base64.b64decode(content[1]["image_url"]["url"].split(",")[1])]
        self.calls.append((number, index, kind))
        self.bodies.append(request.content.decode())
        if self.hold == len(self.calls):
            self.waiting.set()
            assert self.release.wait(30)
        scripted = self.script.get((number, index, kind), self.script.get((number, kind)))
        if isinstance(scripted, int):
            return httpx.Response(scripted, text="secret-body")
        answer = self.answer(number, index, kind) if scripted is None else scripted
        text = answer if isinstance(answer, str) else self.json.dumps(answer)
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
        )


@pytest.fixture
def first(http, client, seeded, monkeypatch):
    """A project with a hosted locator, both local models and stand-ins for all three."""
    from types import SimpleNamespace

    import httpx

    from monailabel.core.models import ModelRecord

    setup, assets = seeded
    service = http.app.state.services
    project_id = setup["project_id"]
    models = {
        "hosted": ModelRecord(
            project_id=project_id,
            name="Locator",
            provider="openai-chat-polygons",
            label_ids=[0],
            config={"url": "https://vision.test/v1/chat/completions", "model": "locator-1"},
        ),
        "nninteractive": ModelRecord(
            project_id=project_id, name="nnInteractive", provider="nninteractive", label_ids=[0]
        ),
        "medsam2": ModelRecord(
            project_id=project_id, name="MedSAM2", provider="medsam2", label_ids=[0]
        ),
    }
    with service.store.transaction() as session:
        for model in models.values():
            session.insert(model)
    described = client.get("/api/projects/" + project_id)
    client.request(
        "PATCH",
        "/api/projects/" + project_id,
        {
            "name": described["name"],
            "instructions": described["instructions"],
            "structure_guide": {"2": GUIDE},
            "base_version": described["version"],
        },
    )
    hosted, local = Hosted(service, assets, 2), Prisms()
    real = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(hosted.respond), **kw)
    )
    monkeypatch.setattr(service.models, "spatial_provider", lambda model: local)
    prefix = "/api/projects/" + project_id

    def request(limit=1, **settings):
        return {
            "task": "prepare",
            "options": {"model_ids": [models["hosted"].id], "label_ids": [2], "limit": limit},
            "first": settings,
        }

    def run(limit=1, wait=True, **settings):
        body = request(limit, **settings)
        plan = client.post(prefix + "/agents/preview", body)
        job = client.post(
            prefix + "/agents/run",
            {"request": body, "fingerprint": plan["fingerprint"], "allow_remote": True},
        )
        if not wait:
            return plan, job
        finished = http.get(f"/api/jobs/{job['id']}")
        import time

        deadline = time.monotonic() + 30
        while finished.json()["status"] not in {"succeeded", "failed", "cancelled"}:
            assert time.monotonic() < deadline, finished.json()
            time.sleep(0.02)
            finished = http.get(f"/api/jobs/{job['id']}")
        return plan, finished.json()

    return SimpleNamespace(
        service=service,
        project_id=project_id,
        prefix=prefix,
        assets=assets,
        models=models,
        hosted=hosted,
        local=local,
        request=request,
        run=run,
    )


def expected_requests(first, number):
    """The slices a located case is shown: the search, then the boxes inside what it found."""
    from monailabel.server.first_annotation import spread

    found = [index for index in FIRST if first.hosted.box(number, index)]
    chosen = spread(found)
    return [(number, k, "box") for k in FIRST] + [(number, k, "trace") for k in chosen], chosen


def test_a_first_annotation_states_what_it_sends_and_sends_nothing_unapproved(http, client, first):
    hosted, medsam, nni = (first.models[key] for key in ("hosted", "medsam2", "nninteractive"))
    overview = client.get(first.prefix + "/agents")
    # A hosted vision model can be shown slices; the local models are listed first choice first.
    assert overview["locators"] == [hosted.id]
    assert overview["segmenters"] == [medsam.id, nni.id]
    body = first.request(limit=2)
    plan = client.post(first.prefix + "/agents/preview", body)
    assert plan["first"] == {
        "method": "locate",
        "cases": 2,
        # Two rounds of eight slices to find the label and three slices for its boxes.
        "images": 38,
        "images_per_case": 19,
        "label": "Region B",
        "locator_id": hosted.id,
        "locator": "Locator",
        "destination": "vision.test",
        "segmenter_id": medsam.id,
        "segmenter": "MedSAM2",
        "segmenter_provider": "medsam2",
        "search_slices": 8,
        "box_slices": 3,
    }
    assert plan["remote_models"] == ["Locator"] and plan["limit"] == 2
    assert plan["targets"] == ["Region B"] and plan["excluded"] == {"Held out": 3}
    # The local model can be chosen, and outlining every slice uses none.
    chosen = client.post(
        first.prefix + "/agents/preview", first.request(limit=2, segmenter_id=nni.id)
    )
    assert chosen["first"]["segmenter"] == "nnInteractive"
    assert chosen["fingerprint"] != plan["fingerprint"]
    outlined = client.post(first.prefix + "/agents/preview", first.request(method="outline"))
    assert outlined["first"] == plan["first"] | {
        "method": "outline",
        "cases": 1,
        "images": 40,
        "images_per_case": 40,
        "segmenter_id": hosted.id,
        "segmenter": "Locator",
        "segmenter_provider": "openai-chat-polygons",
        "box_slices": 0,
    }
    run = {"request": body, "fingerprint": plan["fingerprint"]}
    refused = http.post(first.prefix + "/agents/run", json=run)
    assert refused.status_code == 422 and "Confirm remote processing" in refused.text
    stale = http.post(
        first.prefix + "/agents/run",
        json={"request": body, "fingerprint": "0" * 64, "allow_remote": True},
    )
    assert stale.status_code == 409
    # A preview stands for the service it named: another address needs a new one.
    with first.service.store.transaction() as session:
        session.update(
            hosted.model_copy(
                update={"config": hosted.config | {"url": "https://elsewhere.test/v1/chat"}}
            )
        )
    moved = http.post(first.prefix + "/agents/run", json=run | {"allow_remote": True})
    assert moved.status_code == 409
    fresh = client.post(first.prefix + "/agents/preview", body)
    assert fresh["first"]["destination"] == "elsewhere.test"
    # It also stands for the local model it named: when that model is gone, another one
    # does not take its place unseen.
    assert fresh["first"]["segmenter"] == "MedSAM2"
    with first.service.store.transaction() as session:
        session.update(medsam.model_copy(update={"archived": True}))
    replaced = http.post(
        first.prefix + "/agents/run",
        json={"request": body, "fingerprint": fresh["fingerprint"], "allow_remote": True},
    )
    assert replaced.status_code == 409
    assert client.post(first.prefix + "/agents/preview", body)["first"]["segmenter"] == (
        "nnInteractive"
    )
    # Nothing was sent, queued or stored by any of this.
    assert first.hosted.calls == [] and first.local.prompts == []
    assert [
        job for job in client.get(first.prefix + "/jobs") if job["kind"] == "batch_annotate"
    ] == []
    assert first.service.store.list(Proposal, first.project_id) == []


def test_a_first_annotation_is_refused_where_it_does_not_apply(http, client, first, monkeypatch):
    from monailabel.core.models import ModelRecord
    from monailabel.server import first_annotation

    hosted, medsam, nni = (first.models[key] for key in ("hosted", "medsam2", "nninteractive"))
    baseline = next(
        m["id"] for m in client.get(first.prefix + "/models") if m["provider"] == "pixel-gaussian"
    )

    def refused(body, status=422):
        response = http.post(first.prefix + "/agents/preview", json=body)
        assert response.status_code == status, response.text
        return response.json()["detail"]

    body = first.request()
    assert refused(body | {"task": "rank"}) == first_annotation.PREPARE_ONLY
    local = body | {"options": body["options"] | {"model_ids": [baseline]}}
    assert refused(local) == first_annotation.NOT_HOSTED
    for labels in ([], [1, 2]):
        several = body | {"options": body["options"] | {"label_ids": labels}}
        assert refused(several) == first_annotation.ONE_LABEL
    assert refused(first.request(segmenter_id=baseline)) == first_annotation.WRONG_SEGMENTER
    assert refused(first.request(segmenter_id=hosted.id)) == first_annotation.WRONG_SEGMENTER
    assert refused(first.request(method="outline", segmenter_id=medsam.id)) == (
        first_annotation.NO_SEGMENTER_USED
    )
    assert "method" in str(refused(first.request(method="guess")))
    # A fine-tuned version segments one slice: it does not draw a volume from a box.
    tuned = ModelRecord(
        project_id=first.project_id,
        name="MedSAM2 tuned",
        provider="medsam2",
        label_ids=[0, 2],
        state_key="state",
    )
    with first.service.store.transaction() as session:
        session.insert(tuned)
    assert refused(first.request(segmenter_id=tuned.id)) == first_annotation.WRONG_SEGMENTER
    assert tuned.id not in client.get(first.prefix + "/agents")["segmenters"]
    # One run sends a bounded number of images, whatever is selected.
    monkeypatch.setattr(first_annotation, "MAX_IMAGES", 37)
    assert "one run sends at most 37" in refused(first.request(limit=2))
    one = client.post(first.prefix + "/agents/preview", first.request(limit=1))
    assert one["first"]["images"] == 19
    monkeypatch.setattr(first_annotation, "MAX_IMAGES", 5000)
    # Without a local model a label cannot be located. It can still be outlined.
    with first.service.store.transaction() as session:
        for model in (medsam, nni):
            session.update(model.model_copy(update={"archived": True}))
    assert client.get(first.prefix + "/agents")["segmenters"] == []
    assert refused(first.request()) == first_annotation.NO_SEGMENTER
    assert refused(first.request(segmenter_id=medsam.id)) == first_annotation.WRONG_SEGMENTER
    outlined = client.post(first.prefix + "/agents/preview", first.request(method="outline"))
    assert outlined["first"]["segmenter"] == "Locator"
    # A hosted model whose credential is missing is not offered and cannot be previewed.
    with first.service.store.transaction() as session:
        session.update(
            hosted.model_copy(update={"config": hosted.config | {"credential_id": "gone"}})
        )
    assert client.get(first.prefix + "/agents")["locators"] == []
    assert "needs configuration" in refused(first.request(method="outline"))
    assert first.hosted.calls == []


def test_a_first_annotation_is_a_pending_generated_mask_that_names_what_made_it(
    http, client, first
):
    import base64
    import io
    import json

    from PIL import Image

    from monailabel.providers.localization import BOX_INSTRUCTIONS, TRACE_INSTRUCTIONS

    hosted, medsam = first.models["hosted"], first.models["medsam2"]
    assets = first.assets
    plan, job = first.run(limit=2)
    assert job["status"] == "succeeded", job
    result = job["result"]
    calls = first.hosted.calls
    requests, chosen = zip(*(expected_requests(first, number) for number in (0, 1)), strict=True)
    # Each case is shown eight slices and then the three whose boxes prompt the local model.
    assert calls == [*requests[0], *requests[1]]
    assert len(calls) == 22 <= plan["first"]["images"]
    assert result["sent"] == {
        "purpose": "first_annotation",
        "model_id": hosted.id,
        "model": "Locator",
        "model_ref": "locator-1",
        "destination": "vision.test",
        "cases": 2,
        "images": 22,
    }
    # The run is recorded under the model that drew the pixels.
    assert job["request"]["model_id"] == medsam.id and job["request"]["label_ids"] == [2]
    assert job["request"]["plan"]["first"] == plan["first"]
    assert job["request"]["model_versions"] == {hosted.id: 0, medsam.id: 0}
    proposals = [first.service.store.get(Proposal, key) for key in result["proposal_ids"]]
    for number, proposal in enumerate(proposals):
        asset = assets[number]
        record = {
            "method": "locate",
            "locator_id": hosted.id,
            "locator": "Locator",
            "destination": "vision.test",
            "sent": [index for _, index, _ in requests[number]],
            "prompted": chosen[number],
        }
        assert proposal.first is not None and proposal.first.model_dump() == record
        assert result["checks"][number]["first"] == record
        # A pending mask of the whole case, drawn by the local model for the one label.
        assert (proposal.status, proposal.asset_id) == ("pending", asset["id"])
        assert proposal.model_ids == [medsam.id] and proposal.label_ids == [2]
        assert proposal.slice is proposal.volume_plane is proposal.image_region is None
        assert not proposal.all_slices and proposal.spatial_prompt is None
        assert proposal.editor_owner_id is None and proposal.base_revision == 0
        # The local model was given the boxes where the label lies in the stored volume.
        prompts = first.local.prompts[3 * number : 3 * number + 3]
        runs = []
        for (provider, low, high, plane, full), index in zip(prompts, chosen[number], strict=True):
            box = first.hosted.source(number, index)
            assert (low, high) == ((box[0], box[1], index), (box[2], box[3], index))
            assert provider == "medsam2" and full is True
            assert (plane.axis, plane.index) == (2, index)
            # The window that the slices were shown at goes with the prompt.
            assert tuple(plane.window) == first.hosted.views[number].window
            run = np.zeros(asset["spatial_shape"], dtype=bool)
            run[box[0] : box[2] + 1, box[1] : box[3] + 1, :] = True
            runs.append(run)
        # A voxel is kept when at least two of the three runs drew it.
        mask = first.service.artifacts.array(proposal.mask_key)
        assert mask.dtype == np.uint8 and set(np.unique(mask)) == {0, 2}
        assert np.array_equal(mask == 2, np.sum(runs, axis=0) >= 2)
    # Each request holds one slice, windowed for display, and nothing that names the case.
    for (number, _, kind), text in zip(calls, first.hosted.bodies, strict=True):
        body = json.loads(text)
        system, content = body["messages"][0]["content"], body["messages"][1]["content"]
        assert system == (TRACE_INSTRUCTIONS if kind == "trace" else BOX_INSTRUCTIONS)
        question = json.loads(content[0]["text"])
        assert question["label"] == "Region B" and "axial" in question["picture"]
        # The label's guide note goes with its name. The project's instructions do not.
        assert question["guide"] == GUIDE and "Practice with" not in text
        assert set(question) == {"label", "guide", "picture"} | (
            {"width", "height"} if kind == "trace" else set()
        )
        image = Image.open(
            io.BytesIO(base64.b64decode(content[1]["image_url"]["url"].split(",")[1]))
        )
        assert image.size == (192, 160) and image.mode == "L" and not image.info
        asset = assets[number]
        for private in (
            asset["id"],
            asset["name"],
            asset["group_id"],
            "synthetic",
            first.project_id,
        ):
            assert private not in text
    # Nothing was accepted: the cases are as they were, and the masks wait in My Work.
    assert first.service.store.list(Annotation, first.project_id) == []
    for asset in client.get(first.prefix + "/assets")[:2]:
        assert asset["revision"] == 0 and asset["annotation_id"] is None
    assert client.get(first.prefix + "/agents")["generated"] == result["proposal_ids"]
    # A person submits it exactly as any generated mask.
    project = client.get(first.prefix)
    submitted = client.post(
        first.prefix + "/generated-masks/review",
        {
            "project_version": project["version"],
            "targets": [{"proposal_id": proposals[0].id, "draft_id": None}],
        },
    )
    annotation = first.service.store.get(Annotation, submitted[0])
    assert annotation.proposal_id == proposals[0].id and annotation.covered_labels == [0, 2]
    assert first.service.store.list(ReviewDecision, first.project_id) == []


def test_nninteractive_draws_without_a_window_when_it_is_chosen(first):
    nni = first.models["nninteractive"]
    _, job = first.run(segmenter_id=nni.id)
    assert job["status"] == "succeeded", job
    proposal = first.service.store.get(Proposal, job["result"]["proposal_ids"][0])
    assert proposal.model_ids == [nni.id]
    assert [prompt[0] for prompt in first.local.prompts] == ["nninteractive"] * 3
    assert all(prompt[3].window is None and prompt[4] for prompt in first.local.prompts)


def test_a_box_one_pixel_wide_still_prompts_the_local_model_with_a_rectangle(first):
    # The outline that is traced for each box lies inside one column of the slice.
    thin = {"outline": [{"points": [{"x": 81, "y": 40}, {"x": 83, "y": 40}, {"x": 82, "y": 88}]}]}
    first.hosted.script = {(0, "trace"): thin}
    _, job = first.run()
    assert job["status"] == "succeeded", job
    assert len(first.local.prompts) == 3
    for _, low, high, _, _ in first.local.prompts:
        assert sorted((high[0] - low[0], high[1] - low[1])) == [1, 11]


def test_a_box_of_the_first_pass_is_used_when_asking_again_would_not_tighten_it(first):
    hosted = first.models["hosted"]
    # A model that detects natively gives a tight box at once.
    with first.service.store.transaction() as session:
        session.update(
            hosted.model_copy(update={"config": hosted.config | {"model": "gemini-4-neon"}})
        )
    _, job = first.run()
    assert job["status"] == "succeeded", job
    _, chosen = expected_requests(first, 0)
    # Only the slices between the ones of the first pass are asked for; all are boxes.
    again = [index for index in chosen if index not in FIRST]
    assert first.hosted.calls == [(0, k, "box") for k in (*FIRST, *again)]
    record = job["result"]["checks"][0]["first"]
    assert record["sent"] == [*FIRST, *again] and record["prompted"] == chosen


def test_first_annotation_never_sends_held_out_or_evaluation_only_cases(http, client, first):
    assets = first.assets
    with first.service.store.transaction() as session:
        session.insert(
            EvaluationReservation(
                project_id=first.project_id,
                group_id=assets[0]["group_id"],
                image_keys=[assets[1]["image_key"]],
            )
        )
    body = first.request(limit=100)
    plan = client.post(first.prefix + "/agents/preview", body)
    # Evaluation-only cases are held out with the validation cases.
    assert plan["excluded"] == {"Held out": 5}
    assert plan["limit"] == plan["first"]["cases"] == 7 and plan["first"]["images"] == 7 * 19
    _, job = first.run(limit=100)
    assert job["status"] == "succeeded", job
    eligible = [a["id"] for a in assets[2:6] + assets[9:]]
    assert job["result"]["asset_ids"] == eligible
    # No slice of a held-out or evaluation-only case reached the hosted model.
    assert {assets[number]["id"] for number, _, _ in first.hosted.calls} == set(eligible)
    assert job["result"]["sent"]["cases"] == 7
    # Naming such a case is refused before anything is sent.
    before = len(first.hosted.calls)
    for held in (assets[0], assets[1], assets[6]):
        named = first.request() | {"asset_ids": [held["id"]]}
        response = http.post(first.prefix + "/agents/preview", json=named)
        assert response.status_code == 409, response.text
    assert len(first.hosted.calls) == before


def test_a_2d_image_is_never_shown_for_a_first_annotation(http, client, first):
    import io

    from PIL import Image

    stream = io.BytesIO()
    Image.fromarray(np.full((40, 56, 3), 128, np.uint8)).save(stream, format="PNG")
    uploaded = http.post(
        first.prefix + "/assets/upload", params={"name": "flat.png"}, content=stream.getvalue()
    )
    assert uploaded.status_code == 201, uploaded.text
    plan = client.post(first.prefix + "/agents/preview", first.request(limit=100))
    assert plan["excluded"] == {"Held out": 3, "Incompatible dimensions": 1}
    assert plan["first"]["cases"] == 9
    named = first.request() | {"asset_ids": [uploaded.json()["id"]]}
    assert http.post(first.prefix + "/agents/preview", json=named).status_code == 409


def test_a_case_whose_label_is_not_located_gets_no_mask_and_says_why(http, client, first):
    hosted = first.hosted
    nothing, invalid = {"boxes": []}, {"boxes": [{"box_2d": [0, 0, 2000, 10], "label": "x"}]}
    far = {"outline": [{"points": [{"x": 2, "y": 2}, {"x": 9, "y": 2}, {"x": 9, "y": 9}]}]}
    _, chosen = expected_requests(first, 2)
    hosted.script = {
        # Case 0: the label is on no slice of either round.
        (0, "box"): nothing,
        # Case 1: one slice has no valid answer and the others do not show the label.
        (1, "box"): nothing,
        (1, 10, "box"): invalid,
        (1, 13, "box"): "I cannot help with that.",
        # Case 2: found in the first pass, but no box when it is asked for one.
        (2, "trace"): {"outline": []},
        # Case 3: its boxes on neighbouring slices share nothing.
        (3, expected_requests(first, 3)[1][0], "trace"): far,
        # Case 5 is located like case 4, and the local model draws nothing for it.
    }
    prisms = first.local
    original = prisms.predict_prompted

    def predict(image, label, model, spatial, plane, full, progress):
        prisms.empty = len(prisms.prompts) >= 3
        return original(image, label, model, spatial, plane, full, progress)

    prisms.predict_prompted = predict
    plan, job = first.run(limit=6)
    assert job["status"] == "succeeded", job
    result = job["result"]
    assert result["asset_ids"] == [first.assets[4]["id"]]
    spread = expected_requests(first, 3)[1]
    assert [(f["name"], f["error"]) for f in result["failed"]] == [
        (
            "synthetic-00.nii",
            "Locator did not find Region B on any of the 16 slices it was shown. "
            "No mask was generated.",
        ),
        (
            "synthetic-01.nii",
            "Locator gave no answer for 2 of the 16 slices it was shown and found Region B "
            "on none of the others. No mask was generated.",
        ),
        (
            "synthetic-02.nii",
            "Locator gave no box for Region B on the 3 slices where it was asked for one. "
            "No mask was generated.",
        ),
        (
            "synthetic-03.nii",
            f"The boxes that Locator gave for Region B on slices K {spread[0]} and "
            f"K {spread[1]} do not overlap. No mask was generated.",
        ),
        (
            "synthetic-05.nii",
            "MedSAM2 drew nothing for Region B from the boxes that Locator gave. "
            "No mask was generated.",
        ),
    ]
    # Both rounds were shown before a label was called missing, and never a slice twice.
    for number in (0, 1):
        shown = [index for case, index, _ in hosted.calls if case == number]
        assert shown == [*FIRST, *BETWEEN]
    assert len(chosen) == 3 and result["sent"]["images"] == len(hosted.calls) == 16 + 16 + 4 * 11
    assert result["sent"]["images"] <= plan["first"]["images"]
    # A failed case has no proposal: nothing was guessed for it.
    proposals = first.service.store.list(Proposal, first.project_id)
    assert [p.asset_id for p in proposals] == [first.assets[4]["id"]]
    assert client.get(first.prefix + "/agents")["generated"] == [proposals[0].id]
    logs = [e["message"] for e in client.get(f"/api/jobs/{job['id']}/logs")["entries"]]
    assert any("slice K 10 has no answer. The model's answer was not valid." in m for m in logs)
    assert not any("cannot help" in m for m in logs)
    assert "cannot help" not in str(job)


def test_when_no_case_is_located_the_run_fails_and_lists_every_reason(http, client, first):
    first.hosted.script = {(0, "box"): {"boxes": []}, (1, "box"): {"boxes": []}}
    _, job = first.run(limit=2)
    assert job["status"] == "failed"
    assert job["error"] == "Segmentation failed for every selected image. See Activity for details."
    assert [f["name"] for f in job["result"]["failed"]] == ["synthetic-00.nii", "synthetic-01.nii"]
    assert all("did not find Region B" in f["error"] for f in job["result"]["failed"])
    assert job["result"]["sent"]["images"] == 32
    assert first.service.store.list(Proposal, first.project_id) == []
    assert client.get(first.prefix + "/agents")["generated"] == []


def test_a_volume_of_one_slice_gets_no_mask_and_says_why_of_one_slice(http, client, first):
    import gzip
    import time

    import nibabel as nib

    from monailabel.providers import localization
    from monailabel.providers.remote import png_bytes
    from monailabel.server.first_annotation import Shown

    image = np.zeros((24, 24, 1), np.float32)
    image[6:18, 6:18, 0] = 100
    uploaded = http.post(
        first.prefix + "/assets/upload",
        params={"name": "thin.nii.gz", "group_id": "thin"},
        content=gzip.compress(nib.Nifti1Image(image, np.eye(4)).to_bytes()),
    )
    assert uploaded.status_code == 201, uploaded.text
    thin = first.service.store.get(Asset, uploaded.json()["id"])
    assert thin.spatial_shape == [24, 24, 1]
    # The stand-in knows the slice, and sees the label on it.
    hosted, number = first.hosted, len(first.assets)
    hosted.views[number] = Shown(first.service.artifacts.array(thin.image_key), thin.affine)
    hosted.references[number] = (image > 0).astype(np.uint8) * 2
    picture = hosted.views[number].picture(0)
    hosted.slices[localization.image(picture)] = hosted.slices[png_bytes(picture)] = (number, 0)

    def refused(script, **settings):
        hosted.script = script
        body = first.request(**settings) | {"asset_ids": [thin.id]}
        plan = client.post(first.prefix + "/agents/preview", body)
        job = client.post(
            first.prefix + "/agents/run",
            {"request": body, "fingerprint": plan["fingerprint"], "allow_remote": True},
        )
        deadline = time.monotonic() + 30
        while (finished := http.get(f"/api/jobs/{job['id']}").json())["status"] != "failed":
            assert time.monotonic() < deadline, finished
            time.sleep(0.02)
        (failed,) = finished["result"]["failed"]
        return failed["error"]

    assert refused({(number, "box"): {"boxes": []}}) == (
        "Locator did not find Region B on the 1 slice it was shown. No mask was generated."
    )
    assert refused({(number, "box"): "I cannot help with that."}) == (
        "Locator gave no answer for the 1 slice it was shown. No mask was generated."
    )
    assert refused({(number, "trace"): {"outline": []}}) == (
        "Locator gave no box for Region B on the 1 slice where it was asked for one. "
        "No mask was generated."
    )
    assert refused({(number, "outline"): {"polygons": []}}, method="outline") == (
        "Locator did not outline Region B on the 1 slice it was shown. No mask was generated."
    )
    assert first.service.store.list(Proposal, first.project_id) == []


@pytest.mark.parametrize(("status", "requests"), [(500, 3), (429, 3), (401, 1), (403, 1), (302, 1)])
def test_a_service_that_is_down_stops_the_run_and_keeps_what_was_finished(
    http, client, first, status, requests
):
    # The first case is located; the service fails from the second case on.
    first.hosted.script = {(1, "box"): status, (2, "box"): status}
    plan, job = first.run(limit=3)
    assert job["status"] == "failed"
    assert job["error"] == (
        f"The vision model's service returned HTTP {status}."
        + {429: " Check the rate limit and quota before retrying.", 500: ""}.get(status, "")
        + " The run stopped and sent no more images. 1 of 3 cases have a generated mask."
    )
    # A service that is down is not asked again; one that refuses is not asked a second time.
    assert [call for call in first.hosted.calls if call[0] == 1] == [
        (1, k, "box") for k in FIRST[:requests]
    ]
    assert not any(call[0] == 2 for call in first.hosted.calls)
    result = job["result"]
    assert result["sent"]["images"] == 11 + requests == len(first.hosted.calls)
    assert result["sent"]["cases"] == 2
    assert [f["name"] for f in result["failed"]] == ["synthetic-01.nii"]
    assert "secret" not in str(job)
    # The mask of the case that was finished stays in My Work.
    assert client.get(first.prefix + "/agents")["generated"] == result["proposal_ids"]
    assert len(result["proposal_ids"]) == 1


def test_two_unanswered_slices_do_not_stop_a_run_that_is_answered_again(first):
    first.hosted.script = {(0, 1, "box"): 503, (0, 4, "box"): 503, (0, 13, "box"): 500}
    _, job = first.run()
    assert job["status"] == "succeeded", job
    record = job["result"]["checks"][0]["first"]
    # The slices without an answer were sent and are counted; the label was found on others.
    assert record["sent"][:8] == list(FIRST) and job["result"]["sent"]["images"] == 11


def test_a_slice_that_the_service_does_not_answer_is_not_a_slice_without_the_label(first):
    from monailabel.server.first_annotation import reach

    hosted = first.hosted
    # Two slices go unanswered and no other shows the label: the reason says both.
    hosted.script = {(0, "box"): {"boxes": []}, (0, 1, "box"): 503, (0, 13, "box"): 503}
    _, job = first.run()
    assert job["status"] == "failed"
    assert job["result"]["failed"][0]["error"] == (
        "Locator gave no answer for 2 of the 16 slices it was shown and found Region B "
        "on none of the others. No mask was generated."
    )
    # When every slice is outlined, an unanswered slice does not mark where the label ends.
    seen = {index: hosted.box(0, index) is not None for index in FIRST}
    lowest = min(index for index, there in seen.items() if there)
    below = max(index for index, there in seen.items() if not there and index < lowest)
    hosted.script = {(0, below, "box"): 503}
    hosted.calls.clear()
    _, job = first.run(method="outline")
    assert job["status"] == "succeeded", job
    slices = list(reach({k: there for k, there in seen.items() if k != below}, 24))
    assert below in slices and slices != list(reach(seen, 24))
    assert [index for _, index, kind in hosted.calls if kind == "outline"] == slices


def test_a_run_never_sends_more_images_than_its_preview_stated(http, client, first, monkeypatch):
    from monailabel.server import first_annotation

    # The preview states too few, as a miscounted plan would: the run stops at that number.
    monkeypatch.setattr(first_annotation, "most_images", lambda request, count: 9)
    plan, job = first.run(limit=2)
    assert plan["first"]["images"] == 18
    assert job["status"] == "failed"
    assert job["error"] == (
        "The run reached the number of images that its preview stated. "
        "The run stopped and sent no more images. 1 of 2 cases have a generated mask."
    )
    assert len(first.hosted.calls) == 18 == job["result"]["sent"]["images"]
    assert len(first.service.store.list(Proposal, first.project_id)) == 1


def test_cancelling_a_first_annotation_publishes_nothing_that_is_half_made(http, client, first):
    hosted = first.hosted
    # The second case is being located when the run is cancelled.
    hosted.hold = 15
    plan, job = first.run(limit=3, wait=False)
    try:
        assert hosted.waiting.wait(30)
        running = first.service.store.get(Job, job["id"])
        assert "Image 2 of 3" in running.progress_message and "Finding Region B" in (
            running.progress_message
        )
        # What has been sent is known while the run is still working.
        assert running.result["sent"]["images"] == 15
        first.service.jobs.cancel(job["id"])
    finally:
        hosted.release.set()
    first.service.jobs.executor.shutdown(wait=True)
    saved = first.service.store.get(Job, job["id"])
    assert saved.status == JobStatus.CANCELLED
    # The image that was on its way is counted; nothing was sent after the cancellation.
    assert saved.result["sent"]["images"] == 15 == len(hosted.calls)
    assert saved.result["asset_ids"] == [first.assets[0]["id"]]
    proposals = first.service.store.list(Proposal, first.project_id)
    assert [p.asset_id for p in proposals] == [first.assets[0]["id"]]
    assert len(first.local.prompts) == 3
    # The count that every image passes on its way out is closed to a run that has
    # ended, whatever its caller checked before.
    from monailabel.core.errors import Cancelled
    from monailabel.core.first_annotation import FirstAnnotationPlan
    from monailabel.server.first_annotation import Run

    late = Run(
        first.service.store, job["id"], FirstAnnotationPlan(**plan["first"]), "locator-1", {}
    )
    with pytest.raises(Cancelled):
        late.leaving(first.assets[1]["id"])
    assert first.service.store.get(Job, job["id"]).result == saved.result


def test_a_case_that_changes_while_it_is_located_gets_no_mask(http, client, first):
    hosted = first.hosted
    hosted.hold = 3
    _, job = first.run(limit=2, wait=False)
    assert hosted.waiting.wait(30)
    # The case is put aside for evaluation while its slices are being shown.
    with first.service.store.transaction() as session:
        session.insert(
            EvaluationReservation(
                project_id=first.project_id, group_id=first.assets[0]["group_id"], image_keys=[]
            )
        )
    hosted.release.set()
    first.service.jobs.executor.shutdown(wait=True)
    saved = first.service.store.get(Job, job["id"])
    assert saved.status == JobStatus.SUCCEEDED
    assert saved.result["asset_ids"] == [first.assets[1]["id"]]
    assert [f["name"] for f in saved.result["failed"]] == ["synthetic-00.nii"]
    proposals = first.service.store.list(Proposal, first.project_id)
    assert [p.asset_id for p in proposals] == [first.assets[1]["id"]]


def test_every_slice_can_be_outlined_by_the_hosted_model_instead(http, client, first):
    from monailabel.core.geometry import orient_plane, restore_plane
    from monailabel.server.first_annotation import reach

    hosted_model = first.models["hosted"]
    plan, job = first.run(method="outline")
    assert job["status"] == "succeeded", job
    hosted = first.hosted
    seen = {index: hosted.box(0, index) is not None for index in FIRST}
    slices = list(reach(seen, 24))
    # The search, then every slice between the nearest ones that do not show the label.
    assert hosted.calls == [(0, k, "box") for k in FIRST] + [(0, k, "outline") for k in slices]
    assert len(hosted.calls) <= plan["first"]["images"] == 40
    proposal = first.service.store.get(Proposal, job["result"]["proposal_ids"][0])
    # The hosted model drew the pixels here, and the record says so.
    assert proposal.model_ids == [hosted_model.id] and proposal.label_ids == [2]
    assert proposal.first.model_dump() == {
        "method": "outline",
        "locator_id": hosted_model.id,
        "locator": "Locator",
        "destination": "vision.test",
        "sent": [*FIRST, *slices],
        "prompted": [],
    }
    assert proposal.slice is proposal.volume_plane is None and proposal.status == "pending"
    assert job["request"]["model_id"] == hosted_model.id
    assert first.local.prompts == []
    # An outline is asked for with the label's name and guide note, as a box is, and
    # with nothing else that the project holds.
    import json

    for (_, index, kind), text in zip(hosted.calls, hosted.bodies, strict=True):
        if kind == "outline":
            asked = json.loads(json.loads(text)["messages"][1]["content"][0]["text"])
            assert asked["request"] == (
                f"{GUIDE}\nThis is source slice {index}. Segment only the supplied image; "
                "return no polygons if the requested label is absent."
            )
            assert [label["name"] for label in asked["labels"]] == ["Background", "Region B"]
        assert "Practice with" not in text and "synthetic" not in text
    assert proposal.prompt == GUIDE
    # Each outline lands on its own slice of the stored volume.
    mask = first.service.artifacts.array(proposal.mask_key)
    orientation = hosted.views[0].orientation
    for index in range(24):
        expected = np.zeros(mask.shape[:2], dtype=bool)
        box = hosted.box(0, index) if index in slices else None
        if box:
            drawn = np.zeros(orient_plane(expected, orientation).shape, dtype=bool)
            drawn[box[0] : box[2] + 1, box[1] : box[3] + 1] = True
            expected = restore_plane(drawn, orientation)
        assert np.array_equal(mask[:, :, index] == 2, expected), index
    assert job["result"]["sent"]["images"] == len(hosted.calls)
    assert client.get(first.prefix + "/agents")["generated"] == [proposal.id]


def test_an_outline_that_fails_on_one_slice_leaves_the_case_without_a_mask(http, client, first):
    # One slice of the first case is answered with something that is no outline.
    first.hosted.script = {(0, 12, "outline"): "Here is the outline you asked for."}
    _, job = first.run(limit=2, method="outline")
    assert job["status"] == "succeeded", job
    failed = job["result"]["failed"]
    assert [f["name"] for f in failed] == ["synthetic-00.nii"]
    assert failed[0]["error"].startswith("Slice K 12: Provider output does not satisfy")
    assert "No partial mask was applied." in failed[0]["error"]
    proposals = first.service.store.list(Proposal, first.project_id)
    assert [p.asset_id for p in proposals] == [first.assets[1]["id"]]
    # A slice that the service does not answer is not skipped either. No more of the
    # case is sent, and the next case is still tried.
    first.hosted.script = {(0, "outline"): 500}
    before = len(first.hosted.calls)
    _, unanswered = first.run(limit=2, method="outline")
    assert unanswered["status"] == "succeeded", unanswered
    assert [f["name"] for f in unanswered["result"]["failed"]] == ["synthetic-00.nii"]
    assert "Provider returned HTTP 500." in unanswered["result"]["failed"][0]["error"]
    assert "secret" not in str(unanswered)
    assert [call for call in first.hosted.calls[before:] if call[0] == 0] == [
        *[(0, k, "box") for k in FIRST],
        (0, min(k for _, k, kind in first.hosted.calls if kind == "outline"), "outline"),
    ]
    assert unanswered["result"]["asset_ids"] == [first.assets[2]["id"]]
    # And a label that is outlined on no slice is not an empty mask.
    first.hosted.script = {(0, "outline"): {"polygons": []}}
    _, empty = first.run(method="outline")
    assert empty["status"] == "failed"
    assert "Locator outlined Region B on none of the" in empty["result"]["failed"][0]["error"]
    assert len(first.service.store.list(Proposal, first.project_id)) == 2


def test_an_outline_that_is_not_answered_counts_towards_stopping_the_run(http, client, first):
    hosted = first.hosted
    # The service stops answering while the first case is outlined.
    hosted.script = {(0, "outline"): 500, (1, 1, "box"): 500, (1, 4, "box"): 500}
    _, job = first.run(limit=3, method="outline")
    assert job["status"] == "failed"
    # The outline and the next two slices went unanswered, which is three in a row.
    assert [kind for case, _, kind in hosted.calls if case == 0][-1] == "outline"
    assert [call for call in hosted.calls if call[0] == 1] == [(1, 1, "box"), (1, 4, "box")]
    assert not [call for call in hosted.calls if call[0] == 2]
    assert job["error"] == (
        "The vision model's service returned HTTP 500. The run stopped and sent no more "
        "images. 0 of 3 cases have a generated mask."
    )
    outlined = next(index for case, index, kind in hosted.calls if kind == "outline")
    logs = [e["message"] for e in client.get(f"/api/jobs/{job['id']}/logs")["entries"]]
    assert any(f"synthetic-00.nii: slice K {outlined} was not answered." in m for m in logs)
    assert first.service.store.list(Proposal, first.project_id) == []
    # A run of one case that stops says so of one case.
    hosted.script = {(0, "box"): 500}
    _, one = first.run()
    assert one["error"] == (
        "The vision model's service returned HTTP 500. The run stopped and sent no more "
        "images. 0 of 1 case has a generated mask."
    )
