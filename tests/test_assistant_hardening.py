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

"""Assistant confirmations, bounded context and provider adapters; scripted, no model calls."""

import json
import re
import runpy
from pathlib import Path
from typing import get_args

import httpx
import numpy as np
import pytest
from chat_fixture import call, request_tool
from pydantic import ValidationError
from test_evaluation_sets import project, submit, upload

from monailabel.core.chat import ChatMessage, ToolDefinition
from monailabel.core.errors import DomainError
from monailabel.core.evaluation import EvaluationSet
from monailabel.core.models import (
    AssistantContext,
    AssistantReply,
    Evaluation,
    Job,
    Learner,
    ModelRecord,
    Project,
    User,
)
from monailabel.core.video import VideoAsset
from monailabel.providers.chat.config import CoordinatorConfig
from monailabel.providers.chat.http import TOOL_REQUIRED, HttpChat
from monailabel.providers.chat.responses import parse_response, response_payload
from monailabel.providers.polygons import mask_from_polygons
from monailabel.server.assistant_tools import catalog
from monailabel.server.assistant_tools.base import ToolContext
from monailabel.server.assistant_tools.videos import DecideVideo, decide
from monailabel.server.assistant_tools.workspace import (
    GUIDES,
    RESULT_LIMIT,
    FormArgs,
    direct_command,
    tool_output,
)
from monailabel.server.assistants import TURN_LIMIT
from monailabel.server.coordinator_runtime import CoordinatorRuntime

ROOT = Path(__file__).parents[1]
TOOLS = [
    ToolDefinition(name="inspect_workspace", description="Read", parameters={"type": "object"})
]


def ask(http, project_id, message, *calls, **body):
    http.app.state.services.assistants.provider.queue = list(calls)
    path = f"/api/projects/{project_id}/assistant" if project_id else "/api/assistant"
    return http.post(path, json={"message": message} | body)


def remote(service, project_id, name="External"):
    model = ModelRecord(name=name, provider="http-mask", project_id=project_id, label_ids=[0, 1])
    with service.store.transaction() as session:
        session.insert(model)
    return model


def local(service, project_id, name):
    source = next(m for m in service.store.list(ModelRecord, project_id) if m.state_key)
    model = ModelRecord(**(source.model_dump(exclude={"id", "created_at"}) | {"name": name}))
    with service.store.transaction() as session:
        session.insert(model)
    return model


# Images reach a hosted model only after the confirmation the plan preview requires.


@pytest.mark.parametrize("named", [True, False])
def test_chat_batch_previews_a_remote_model_instead_of_sending_images(
    http, client, seeded, monkeypatch, named
):
    setup, _ = seeded
    service = http.app.state.services
    model = remote(service, setup["project_id"])
    monkeypatch.setattr(service.models, "configured", lambda _: True)
    monkeypatch.setattr(
        service.models, "predict", lambda *a, **k: pytest.fail("Images were sent to a model.")
    )
    if not named:
        with service.store.transaction() as session:
            current = session.get(Project, setup["project_id"])
            session.update(current.model_copy(update={"defaults": {1: model.id}}))
    reply = ask(
        http,
        setup["project_id"],
        "Segment Region A in the first 3 images" + (" with External" if named else ""),
        call(
            "annotate_batch",
            targets=["Region A"],
            limit=3,
            **({"model_name": "External"} if named else {}),
        ),
    )
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["job_id"] is None
    if named:
        assert "No images have been sent" in body["message"]
        assert body["data"]["agent"] == {
            "task": "prepare",
            "limit": 3,
            "model_ids": [model.id],
            "targets": ["Region A"],
        }
    else:
        # A hosted model that is only the default is not used, and the reply does not
        # name it: the person chooses the model in the dialog.
        assert body["message"] == (
            "Generate masks opens in the workspace for Region A, on 3 cases. Choose the "
            "model there. Nothing has started."
        )
        assert body["data"]["agent"] == {"task": "prepare", "limit": 3, "targets": ["Region A"]}
    assert service.store.list(Job, setup["project_id"]) == []


def test_a_tool_argument_alone_cannot_pick_a_hosted_model_or_replace_the_selection(
    http, client, seeded
):
    setup, assets = seeded
    service = http.app.state.services
    pid, default = setup["project_id"], setup["baseline_id"]
    hosted = remote(service, pid, "Hosted reader")
    other = local(service, pid, "Other segmenter")
    path = f"/api/projects/{pid}/assistant"
    planned = call("annotate_batch", targets=["Region A"], limit=1, model_id=hosted.id)
    service.assistants.provider.queue = [planned]
    # A batch starts only with a model the user named, so nothing starts here.
    reply = client.post(path, {"message": "Segment Region A in one image"})
    assert reply["job_id"] is None and "Hosted reader" not in reply["message"]
    assert reply["data"]["agent"] == {"task": "prepare", "limit": 1, "targets": ["Region A"]}
    assert service.store.list(Job, pid) == []
    service.assistants.provider.queue = [planned]
    reply = client.post(path, {"message": "Segment Region A in one image, Hosted reader"})
    assert reply["job_id"] is None and reply["data"]["agent"]["model_ids"] == [hosted.id]

    # Viewer tools follow the same rule. Without a selection, a local model may be proposed.
    here = AssistantContext(asset_id=assets[5]["id"])
    selected = AssistantContext(asset_id=assets[5]["id"], model_id=default)
    for context, message, proposed, expected in [
        (here, "Annotate this", hosted, default),
        (here, "Annotate this", other, other.id),
        (selected, "Annotate this", other, default),
        (selected, "Annotate with Other segmenter", other, other.id),
        (selected, "Annotate this", hosted, default),
    ]:
        ctx = ToolContext(service, pid, User(username="x"), context, message)
        assert ctx.model_id(proposed.id, targets=["Region A"]) == expected
        assert ctx.model(proposed.id).id == expected
        assert ctx.named_model(proposed.id) == (proposed.id if expected == proposed.id else None)
    named = ToolContext(service, pid, User(username="x"), here, "Annotate with Hosted reader")
    assert named.named_model(hosted.id) == hosted.id


def test_a_viewer_request_does_not_fall_back_to_a_hosted_default(http, client, seeded, monkeypatch):
    """A hosted model is used in a viewer only when it is selected there or named."""
    from monailabel.server.assistant_tools.annotation import AnnotationArgs, annotate

    setup, assets = seeded
    service = http.app.state.services
    pid = setup["project_id"]
    hosted = remote(service, pid, "Hosted reader")
    monkeypatch.setattr(service.models, "configured", lambda _: True)
    with service.store.transaction() as session:
        current = session.get(Project, pid)
        session.update(
            current.model_copy(
                update={"annotation_model_id": hosted.id, "defaults": {1: hosted.id, 2: hosted.id}}
            )
        )
    before = service.store.get(Project, pid)
    asset, user = assets[5]["id"], User(username="x")
    # Nobody selected or named a model, and the default for the label is hosted: nothing
    # is sent, and the reply does not name the model.
    nobody = ToolContext(service, pid, user, AssistantContext(asset_id=asset), "Annotate it")
    assert nobody.model_id(None, targets=["Region A"]) == hosted.id
    with pytest.raises(DomainError) as refused:
        annotate(nobody, AnnotationArgs(targets=["Region A"]))
    assert refused.value.code == "model_choice_required"
    assert "Hosted reader" not in str(refused.value)
    assert service.store.get(Project, pid) == before
    assert service.store.list(Job, pid) == []
    selected = AssistantContext(asset_id=asset, model_id=hosted.id)
    ToolContext(service, pid, user, selected, "Annotate this").require_chosen(hosted)
    here = AssistantContext(asset_id=asset)
    ToolContext(service, pid, user, here, "Annotate with Hosted reader").require_chosen(hosted)


def test_chat_batch_submits_for_review_only_on_the_users_words(http, client, seeded):
    setup, _ = seeded
    service = http.app.state.services
    path = f"/api/projects/{setup['project_id']}/assistant"
    planned = call(
        "annotate_batch",
        targets=["Region A"],
        limit=2,
        model_name="Test segmenter",
        submit_for_review=True,
    )
    service.assistants.provider.queue = [planned]
    reply = client.post(
        path, {"message": "Segment Region A in the first 2 images with Test segmenter"}
    )
    assert "say “submit for review”" in reply["message"]
    result = client.wait(reply["job_id"])
    assert len(result["proposal_ids"]) == 2 and result["annotation_ids"] == []
    assert client.get(f"/api/jobs/{reply['job_id']}")["request"]["submit_for_review"] is False
    service.assistants.provider.queue = [planned]
    reply = client.post(
        path,
        {
            "message": "Segment Region A in two more images with Test segmenter and send "
            "them for review"
        },
    )
    assert len(client.wait(reply["job_id"])["annotation_ids"]) == 2


def test_chat_batch_counts_one_image_as_one(http, client, seeded):
    setup, _ = seeded
    service = http.app.state.services
    path = f"/api/projects/{setup['project_id']}/assistant"

    def run(limit: int, message: str) -> tuple[str, list[str]]:
        service.assistants.provider.queue = [
            call("annotate_batch", targets=["Region A"], limit=limit, model_name="Test segmenter")
        ]
        reply = client.post(path, {"message": message})
        client.wait(reply["job_id"])
        logs = client.get(f"/api/jobs/{reply['job_id']}/logs")["entries"]
        return reply["message"], [entry["message"] for entry in logs]

    said, logs = run(1, "Segment Region A in one image with Test segmenter")
    assert said.startswith("Segmenting the first eligible image in dataset order. I will ")
    assert "Finished: 1 image segmented; 0 failed." in logs
    said, logs = run(2, "Segment Region A in two more images with Test segmenter")
    assert said.startswith("Segmenting the first 2 eligible images in dataset order. I will ")
    assert "Finished: 2 images segmented; 0 failed." in logs


# Evaluation cases stay out of training for good, so a set changes only on the user's words.


def test_evaluation_sets_change_only_on_the_users_words(http, client):
    pid = project(client)
    sets = f"/api/projects/{pid}/evaluation-sets"
    cases = [upload(http, pid, i).json() for i in range(4)]
    for asset in cases:
        annotation = submit(client, asset)
        client.post(f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"})
    create = {"name": "Holdout", "percentage": 50, "asset_ids": [cases[0]["id"], cases[1]["id"]]}
    for message in [
        "Evaluate the model on a held-out set",
        "Compare the model with the baseline on the fixed evaluation set",
        "Create an evaluation set",
    ]:
        refused = request_tool(http, pid, message, "create_evaluation_set", **create)
        assert refused.status_code == 422 and "Nothing was created" in refused.text
    assert client.get(sets) == []
    assert {a["split"] for a in client.get(f"/api/projects/{pid}/assets")} == {"pool"}
    created = request_tool(
        http, pid, "Create an evaluation set named Holdout", "create_evaluation_set", **create
    )
    assert created.status_code == 200, created.text
    (record,) = client.get(sets)
    reserved = request_tool(
        http, pid, "Reserve 20% for evaluation", "create_evaluation_set", name="Eval"
    )
    assert reserved.status_code in {200, 409, 422} and "Nothing was created" not in reserved.text

    record = next(r for r in client.get(sets) if r["name"] == "Holdout")
    target = {"set_id": record["id"], "base_version": record["version"]}
    for tool, message, arguments in [
        ("update_evaluation_set", "Tidy up the project", {"auto_update": False}),
        ("extend_evaluation_set", "Add another case", {"asset_ids": [cases[2]["id"]]}),
    ]:
        refused = request_tool(http, pid, message, tool, **target, **arguments)
        assert refused.status_code == 422 and "Nothing was changed" in refused.text
    assert next(r for r in client.get(sets) if r["id"] == record["id"]) == record
    renamed = request_tool(
        http, pid, "Rename Holdout to Final", "update_evaluation_set", **target, name="Final"
    )
    assert renamed.status_code == 200, renamed.text
    record = next(r for r in client.get(sets) if r["id"] == record["id"])
    extended = request_tool(
        http,
        pid,
        "Add this case to evaluation set Final",
        "extend_evaluation_set",
        set_id=record["id"],
        base_version=record["version"],
        asset_ids=[cases[2]["id"]],
        include_all=True,
    )
    assert extended.status_code == 200, extended.text


def test_video_review_is_for_the_clip_the_user_means(http, client):
    pid = project(client)
    service = http.app.state.services
    clips = [
        VideoAsset(
            project_id=pid,
            name=f"clip-0{number}.mp4",
            group_id=f"procedure-{number}",
            split="pool",
            source_key="source",
            metadata_key="metadata",
            width=8,
            height=8,
            frames=4,
            duration=1,
            revision=1,
            annotation_id=f"annotation-{number}",
        )
        for number in (1, 2)
    ]
    with service.store.transaction() as session:
        for clip in clips:
            session.insert(clip)
    owner = service.store.list(User)[0]
    args = DecideVideo(video_id=clips[1].id, base_revision=1, verdict="accepted")

    def attempt(message, context=None):
        ctx = ToolContext(service, pid, owner, context or AssistantContext(), message)
        try:
            decide(ctx, args)
        except DomainError as error:
            return str(error)
        return ""

    # Two clips await review: the coordinator's choice of one is not the user's.
    assert "No decision was saved" in attempt("Accept")
    assert "No decision was saved" not in attempt("Accept clip-02.mp4")


# Workspace forms and conversations.


@pytest.mark.parametrize("form", get_args(FormArgs.model_fields["form"].annotation))
def test_every_form_opens_and_leaves_a_clean_receipt(http, client, seeded, form):
    setup, _ = seeded
    request = {"request_id": "a" * 32}
    reply = ask(http, setup["project_id"], "Open the form", call("open_form", form=form), **request)
    assert reply.status_code == 200, reply.text
    assert reply.json()["data"] == {"form": form} and reply.json()["message"]
    again = ask(http, setup["project_id"], "Open the form", **request)
    assert again.json() == reply.json()


def test_unrelated_conversations_do_not_block_each_other(http, client, seeded):
    setup, _ = seeded
    service = http.app.state.services
    # These identifiers shared one of the 64 lock stripes.
    busy, other = "0" * 32, "00000040" + "0" * 24
    service.assistants.busy.add(busy)
    planned = call("inspect_workspace", collection="models")
    assert ask(http, setup["project_id"], "List models", planned, request_id=other).is_success
    assert (
        ask(http, setup["project_id"], "List models", planned, request_id=busy).status_code == 409
    )
    assert service.assistants.busy == {busy}


# What a lookup feeds back to the coordinator is bounded, and says what it left out.


def test_lookups_return_bounded_summaries_with_an_explicit_remainder(http, client, seeded):
    setup, assets = seeded
    service = http.app.state.services
    pid = setup["project_id"]
    groups = [f"patient-{number:05d}" for number in range(4000)]
    metrics = {"per_class": {1: 0.9}, "mean_dice": 0.9}
    case = {"asset_id": assets[0]["id"], "revision": 1, "candidate_dice": 0.9, "baseline_dice": 0.8}
    with service.store.transaction() as session:
        session.insert(EvaluationSet(project_id=pid, name="Holdout", member_groups=groups))
        session.insert(
            Evaluation(
                project_id=pid,
                snapshot_id=None,
                candidate_id=setup["baseline_id"],
                baseline_id=setup["baseline_id"],
                candidate=metrics,
                baseline=metrics,
                eligible_labels=[1],
                min_dice=0.5,
                min_improvement=0,
                validation_assets=[a["id"] for a in assets] * 100,
                cases=[case | {"preview_key": f"preview-{n}"} for n in range(800)],
            )
        )
        for number in range(120):
            session.insert(
                Learner(
                    project_id=pid,
                    name=f"Setup {number:03d}",
                    recipe="monai-unet",
                    label_ids=[0, 1],
                    protocol_version=1,
                    config={"note": "x" * 400},
                )
            )
    planner = service.assistants.provider

    def lookup(collection, **arguments):
        reply = ask(
            http,
            pid,
            "List them",
            call("load_skill", name="monailabel-workspace"),
            call("inspect_workspace", collection=collection, **arguments),
        )
        assert reply.status_code == 200, reply.text
        return reply.json(), planner.calls[-1][0][-1].content

    reply, fed = lookup("evaluation_sets")
    assert reply["data"]["evaluation_sets"][0]["member_groups"] == 4000
    assert "patient-00001" not in fed and len(fed) < 1000
    reply, fed = lookup("evaluations")
    assert reply["data"]["evaluations"][0]["cases"] == 800 and "preview-1" not in fed
    assert "Test segmenter 0.900 vs Test segmenter 0.900 mean Dice" in reply["message"]
    assert len(fed) < 1500

    reply, fed = lookup("learners")
    shown = reply["data"]["learners"]
    assert reply["data"]["total"] == 120 and 0 < len(shown) < 50
    assert reply["data"]["truncated"].startswith(f"{120 - len(shown)} more not shown.")
    assert f"offset={len(shown)}" in reply["data"]["truncated"]
    assert len(fed) <= RESULT_LIMIT + 2000
    assert "- Setup 000\n- Setup 001" in reply["message"]
    assert f"- and {120 - min(len(shown), 20)} more" in reply["message"]
    rest, _ = lookup("learners", offset=len(shown))
    assert rest["data"]["learners"][0]["name"] == f"Setup {len(shown):03d}"

    # Any other tool result is capped the same way.
    large = AssistantReply(
        assistant="x", message="ok", data={"items": [{"n": "y" * 90}] * 500, "id": "a"}
    )
    capped = json.loads(tool_output(large))
    assert len(json.dumps(capped)) <= RESULT_LIMIT + 2000 and capped["data"]["id"] == "a"
    assert "more items" in capped["data"]["truncated"] and len(capped["data"]["items"]) < 500
    small = AssistantReply(assistant="x", message="ok", data={"id": "a"})
    assert tool_output(small) == small.model_dump_json()

    # One turn's lookups share a budget, so repeats cannot overflow a small model.
    reply = ask(
        http,
        pid,
        "List them",
        call("load_skill", name="monailabel-workspace"),
        *[call("inspect_workspace", collection="learners") for _ in range(4)],
    )
    outputs = [m.content for m in planner.calls[-1][0] if m.role == "tool"][1:]
    assert len(outputs) == 4 and sum(map(len, outputs)) <= TURN_LIMIT + 2 * 1500
    assert "Never guess what was left out" in outputs[-1] and len(outputs[-1]) <= 1500
    # The user's reply still comes from the whole lookup.
    assert reply.json()["data"]["total"] == 120 and len(reply.json()["data"]["learners"]) > 5

    # A catalog its skill attached is not fed to the coordinator a second time.
    reply = ask(
        http,
        pid,
        "List sample datasets",
        call("load_skill", name="monailabel-dataset-import"),
        call("inspect_workspace", collection="dataset_templates"),
        call("inspect_workspace", collection="dataset_templates", template_id="Task09_Spleen"),
    )
    skill, again, detail = [m.content for m in planner.calls[-1][0] if m.role == "tool"]
    assert "Task09_Spleen" in skill and "workspace_data" in again and len(again) < 100
    assert "Task09_Spleen" in detail and "license_url" in detail
    assert reply.json()["data"]["total"] == 1


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "This model's maximum context length is 16384 tokens. However, ..."}},
        {"object": "error", "message": "maximum context length is 16384 tokens", "code": 400},
        {"error": {"message": "Too long", "code": "context_length_exceeded"}},
        {"error": {"type": "invalid_request_error", "message": "prompt is too long: 9 > 8"}},
    ],
)
def test_a_context_overflow_asks_for_a_new_conversation(http, client, seeded, body):
    setup, _ = seeded
    config = CoordinatorConfig(provider="compatible", model="m", base_url="http://127.0.0.1:9/v1")
    chat = HttpChat(config, transport=httpx.MockTransport(lambda _: httpx.Response(400, json=body)))
    with pytest.raises(DomainError) as error:
        chat.complete([ChatMessage(role="user", content="List models")], TOOLS)
    assert error.value.code == "coordinator_context_limit" and error.value.status == 422
    http.app.state.services.assistants.provider = chat
    response = http.post(
        f"/api/projects/{setup['project_id']}/assistant", json={"message": "List the models"}
    )
    assert response.status_code == 422
    assert "Start a new conversation, or ask a narrower question" in response.text
    other = HttpChat(
        config,
        transport=httpx.MockTransport(
            lambda _: httpx.Response(400, json={"error": {"message": "Unknown model"}})
        ),
    )
    with pytest.raises(DomainError) as error:
        other.complete([ChatMessage(role="user", content="List models")], TOOLS)
    assert error.value.status == 503


def test_a_finished_lookup_still_answers_when_the_context_fills(http, client, seeded, monkeypatch):
    setup, _ = seeded
    planner = http.app.state.services.assistants.provider
    scripted = planner.complete

    def complete(messages, tools, **options):
        if not planner.queue:
            raise DomainError("Too long", code="coordinator_context_limit", status=422)
        return scripted(messages, tools, **options)

    monkeypatch.setattr(planner, "complete", complete)
    reply = ask(
        http,
        setup["project_id"],
        "Which models can I use?",
        call("load_skill", name="monailabel-workspace", purpose="answer"),
        call("inspect_workspace", collection="models"),
    )
    assert reply.status_code == 200, reply.text
    assert reply.json()["message"].splitlines()[-1] == "- Test segmenter"
    assert reply.json()["tools"] == ["inspect_workspace"]
    # With nothing looked up, the user is asked to start again.
    assert ask(http, setup["project_id"], "Which models can I use?").status_code == 422


# Starter prompts and answers.


def test_progress_counts_samples_by_review_status_for_any_member(http, client):
    pid = project(client)
    cases = [upload(http, pid, i).json() for i in range(5)]
    saved = [submit(client, asset) for asset in cases[:3]]
    client.post(f"/api/annotations/{saved[0]['id']}/decision", {"verdict": "accepted"})
    client.post(f"/api/annotations/{saved[1]['id']}/decision", {"verdict": "changes_requested"})
    member = client.post("/api/auth/users", {"username": "ann", "password": "test-password-1234"})
    client.request(
        "PUT", f"/api/projects/{pid}/members", {"user_id": member["id"], "roles": ["annotator"]}
    )
    client.post("/api/auth/login", {"username": "ann", "password": "test-password-1234"})
    reply = ask(
        http,
        pid,
        "Show annotation progress",
        call("load_skill", name="monailabel-workspace"),
        call("inspect_workspace", collection="progress"),
        ChatMessage(role="assistant", content="Everything is accepted."),
    ).json()
    assert reply["data"]["progress"] == {
        "samples": 5,
        "not_submitted": 2,
        "pending_review": 1,
        "needs_changes": 1,
        "accepted": 1,
    }
    assert reply["message"].splitlines() == [
        "Annotation progress for Evaluation experiment: 1 of 5 samples accepted.",
        "",
        "- Not submitted: 2",
        "- Pending review: 1",
        "- Needs changes: 1",
        "- Accepted: 1",
    ]
    client.post("/api/auth/login", {"username": "owner", "password": "test-password-1234"})
    outsider = client.post("/api/auth/users", {"username": "out", "password": "test-password-1234"})
    assert outsider["id"]
    client.post("/api/auth/login", {"username": "out", "password": "test-password-1234"})
    denied = ask(http, pid, "Show progress", call("inspect_workspace", collection="progress"))
    assert denied.status_code == 403


def test_an_explanation_is_the_coordinators_text_and_a_listing_is_the_lookup(http, client, seeded):
    setup, _ = seeded
    explanation = "Open Reviews, inspect the mask, then choose Good or Needs changes."

    def answer(message, purpose, collection):
        return ask(
            http,
            setup["project_id"],
            message,
            call("load_skill", name="monailabel-review", purpose=purpose),
            call("inspect_workspace", collection=collection),
            ChatMessage(role="assistant", content=explanation),
        ).json()

    explained = answer("What happens to a submitted mask?", "answer", "review_queue")
    assert explained["message"] == explanation and explained["tools"] == ["inspect_workspace"]
    assert explained["data"]["review_queue"] == []
    # “How do I…” is an explanation even when a small model loads the skill to act.
    how = "How do I review a submitted mask?"
    assert answer(how, "action", "review_queue")["message"] == explanation
    # A listing, and a lookup that is itself the answer, keep the factual reply.
    listing = answer("List pending reviews", "action", "review_queue")
    assert listing["message"] == "0 review queue available."
    assert answer(how, "answer", "progress")["message"].startswith("Annotation progress for")
    for purpose in ("action", "answer"):
        listed = answer("List models", purpose, "models")["message"].splitlines()
        assert listed == ["1 model available:", "", "- Test segmenter"]
    # An explanation with no lookup is not asked to act.
    planner = http.app.state.services.assistants.provider
    planner.calls.clear()
    reply = ask(
        http,
        setup["project_id"],
        how,
        call("load_skill", name="monailabel-review"),
        ChatMessage(role="assistant", content=explanation),
    ).json()
    assert reply["message"] == explanation and not reply["tools"] and len(planner.calls) == 2


def test_every_starter_prompt_has_a_form_a_collection_or_a_skill(http, client, seeded):
    setup, _ = seeded
    source = (ROOT / "packages/server/src/monailabel/server/static/app.js").read_text()
    block = source[source.index("function renderSuggestions()") :]
    block = block[block.index("const prompts") : block.index("list.replaceChildren")]
    prompts = re.findall(r'"([A-Z][^"]+)"', block)
    # prompt: project scope, then a form, a fixed guide, or a skill with its purpose and
    # optional collection.
    plans = {
        "Create a project": (False, "project"),
        "List projects": (False, ("monailabel-workspace", "action", "projects")),
        "How do I get started?": (False, GUIDES["start"]),
        "List models": (True, ("monailabel-workspace", "action", "models")),
        "Show annotation progress": (True, ("monailabel-workspace", "action", "progress")),
        "Import a dataset": (True, "dataset"),
        "How do I review an annotation?": (True, GUIDES["review"]),
        "How do I annotate a sample?": (True, GUIDES["annotate"]),
    }
    assert sorted(prompts) == sorted(plans), "Add a plan for each starter prompt in app.js."
    planner = http.app.state.services.assistants.provider
    expected = {
        "List projects": "- Generated volumes",
        "List models": "- Test segmenter",
        "Show annotation progress": "- Not submitted: 12",
    }
    for prompt, (scoped, plan) in plans.items():
        planner.calls.clear()
        pid = setup["project_id"] if scoped else None
        if plan in GUIDES.values():
            # The product's own answer, with no model call: it names pages that exist.
            reply = ask(http, pid, prompt).json()
            assert reply["message"] == plan and reply["tools"] == ["show_guide"]
            assert not planner.calls and not reply["data"]
            continue
        if isinstance(plan, str):
            reply = ask(http, pid, prompt).json()
            assert reply["tools"] == ["open_form"] and reply["data"]["form"] == plan
            assert not planner.calls
            continue
        skill, purpose, collection = plan
        text = "Here is how it works."
        reply = ask(
            http,
            pid,
            prompt,
            call("load_skill", name=skill, purpose=purpose),
            *([call("inspect_workspace", collection=collection)] if collection else []),
            ChatMessage(role="assistant", content=text),
        )
        assert reply.status_code == 200, (prompt, reply.text)
        loaded = planner.calls[1][0][-2 if purpose == "action" else -1]
        assert loaded.role == "tool" and loaded.content.startswith("<skill_instructions"), prompt
        assert reply.json()["tools"] == (["inspect_workspace"] if collection else [])
        if purpose == "answer":
            assert reply.json()["message"] == text
        else:
            assert expected[prompt] in reply.json()["message"], prompt
            if collection == "progress":
                assert "inspect_workspace(collection=progress)" in loaded.content


def test_starter_questions_are_answered_in_the_products_own_words(http, client, seeded):
    setup, _ = seeded
    planner = http.app.state.services.assistants.provider
    registry = catalog(
        ToolContext(
            http.app.state.services,
            setup["project_id"],
            http.app.state.services.store.get(User, client.get("/api/auth/me")["id"]),
            AssistantContext(),
            "x",
        )
    )
    # The guide is reached by the exact question only: no model is offered it.
    assert "show_guide" in registry.tools
    assert "show_guide" not in {tool.name for tool in registry.definitions()}
    for words in ("how do i get started", "  How do I get started?? ", "HOW DO I GET STARTED."):
        planner.calls.clear()
        reply = ask(http, None, words).json()
        assert reply["message"] == GUIDES["start"] and not planner.calls
    # Every page and button a guide names is one the workspace has.
    pages = (ROOT / "packages/server/src/monailabel/server/static").glob("*.js")
    source = "".join(path.read_text() for path in pages)
    named = {name for text in GUIDES.values() for name in re.findall(r"\*\*([^*]+)\*\*", text)}
    for name in named - {
        "Create a project.",
        "Import data.",
        "Annotate.",
        "Review.",
        "Train a model.",
        "Get a project.",
        "Overview → New label",
        "Review decision → Good",
    }:
        assert name in source, name
    assert {"Open next", "Submit for review", "Check mask", "Sample datasets"} <= named
    # Any other wording is still the model's to answer, as is the question in a viewer.
    text = "Here is how it works."
    reply = ask(
        http,
        setup["project_id"],
        "How do I start annotating?",
        call("load_skill", name="monailabel-workspace", purpose="answer"),
        ChatMessage(role="assistant", content=text),
    ).json()
    assert reply["message"] == text and reply["tools"] == []
    assert (
        direct_command(
            "How do I review an annotation?",
            AssistantContext(asset_id="a", viewer_actions=["annotate"]),
            project=True,
        )
        is None
    )


# Coordinator endpoints.


def test_a_hosted_coordinator_recovers_from_a_failed_startup_check(tmp_path, monkeypatch):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path / "unused"))
    runtime = CoordinatorRuntime(
        CoordinatorConfig(provider="compatible", model="m", base_url="http://127.0.0.1:9/v1")
    )
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        ready = {"name": "readiness_probe", "arguments": '{"status": "ready"}'}
        message = {"content": None, "tool_calls": [{"id": "c", "type": "function"}]}
        message["tool_calls"][0]["function"] = ready
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "tool_calls", "message": message}]}
        )

    runtime.http.transport = httpx.MockTransport(respond)
    runtime.prepare()
    assert runtime.state == "error" and "will check again shortly" in runtime.detail
    calls.clear()
    runtime.state, runtime.retry_delay = "starting", 0.01
    runtime.start()
    runtime.thread.join(timeout=5)
    assert runtime.state == "ready" and len(calls) == 2
    assert not runtime.thread.is_alive()
    runtime.close()


def test_a_built_in_key_is_never_sent_to_another_endpoint():
    with pytest.raises(ValidationError, match="--assistant-key-env"):
        CoordinatorConfig(provider="openai", model="m", base_url="https://gateway.test/v1")
    explicit = CoordinatorConfig(
        provider="openai", model="m", base_url="https://gateway.test/v1", key_env="GATEWAY_KEY"
    )
    assert explicit.credential_env == "GATEWAY_KEY"
    own = CoordinatorConfig(provider="openai", model="m", base_url="https://api.openai.com/v1/")
    assert own.credential_env == "OPENAI_API_KEY"
    assert CoordinatorConfig(provider="anthropic", model="m").credential_env == "ANTHROPIC_API_KEY"


def test_server_command_explains_the_missing_key_option(monkeypatch, capsys, tmp_path):
    from monailabel.server import main as command

    for name in ("PROVIDER", "MODEL", "BASE_URL", "KEY_ENV"):
        monkeypatch.delenv("MONAILABEL_ASSISTANT_" + name, raising=False)
    arguments = ["--assistant", "openai", "--assistant-model", "m", "--data-dir", str(tmp_path)]
    for extra, expected in (
        (["--assistant-base-url", "https://gateway.test/v1"], "Pass --assistant-key-env"),
        (["--assistant-base-url", "http://gateway.test/v1"], "Invalid coordinator configuration"),
    ):
        monkeypatch.setattr("sys.argv", ["monailabel-server", *arguments, *extra])
        with pytest.raises(SystemExit):
            command.main()
        assert expected in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_golden_story_verifier_never_selects_a_hosted_coordinator(monkeypatch):
    monkeypatch.setenv("MONAILABEL_ASSISTANT_PROVIDER", "openai")
    monkeypatch.setenv("MONAILABEL_ASSISTANT_MODEL", "gpt-6-astra")
    monkeypatch.setenv("MONAILABEL_ASSISTANT_GPU", "1")
    module = runpy.run_path(str(ROOT / "examples/verify_golden_stories.py"))
    seen = []

    def runtime(config):
        seen.append(config)
        raise InterruptedError

    module["run_story"].__globals__["CoordinatorRuntime"] = runtime
    with pytest.raises(InterruptedError):
        module["run_story"]("radiology", coordinator="4b")
    assert (seen[0].provider, seen[0].variant, seen[0].gpu) == ("local", "4b", "1")
    assert seen[0].endpoint.startswith("http://127.0.0.1:") and seen[0].credential_env is None


def claude(*blocks, stop="tool_use"):
    return httpx.Response(200, json={"stop_reason": stop, "content": list(blocks)})


USE = {"type": "tool_use", "id": "call1", "name": "inspect_workspace", "input": {}}
THOUGHT = {"type": "thinking", "thinking": "", "signature": "signed"}


def test_claude_is_asked_again_when_it_answers_without_the_required_tool(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    seen = []
    replies = [claude({"type": "text", "text": "Hello"}, stop="end_turn"), claude(USE)]

    def respond(request):
        seen.append(json.loads(request.content))
        return replies[len(seen) - 1] if len(seen) <= len(replies) else replies[0]

    chat = HttpChat(
        CoordinatorConfig(provider="anthropic", model="claude-fable-5-2"),
        transport=httpx.MockTransport(respond),
    )
    messages = [
        ChatMessage(role="system", content="Coordinate"),
        ChatMessage(role="user", content="Hello"),
    ]
    reply = chat.complete(messages, TOOLS, require_tool=True)
    assert reply.tool_calls[0].name == "inspect_workspace"
    # Forced tool choice is rejected by current Claude models; thinking is left to the model.
    assert [r["tool_choice"] for r in seen] == [
        {"type": "auto", "disable_parallel_tool_use": True}
    ] * 2
    assert all("thinking" not in r for r in seen)
    assert seen[0]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
    assert seen[1]["messages"][0]["content"][-1] == {"type": "text", "text": TOOL_REQUIRED}
    # One reminder only: a second text answer is an invalid response, not a loop.
    seen.clear()
    replies[1] = replies[0]
    with pytest.raises(DomainError) as error:
        chat.complete(messages, TOOLS, require_tool=True)
    assert error.value.status == 502 and len(seen) == 2
    seen.clear()
    assert chat.complete(messages, TOOLS).content == "Hello" and len(seen) == 1


STALE = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": "messages.1.content.0: Invalid `signature` in `thinking` block. "
        "The block is bound to a different conversation. Remove the block, or set ...",
    },
}


class ClaudeApi:
    """Scripted Messages API that binds each reasoning block as the published check does.

    A block is valid only under the system text, the tool set and the other content that
    preceded it, and only directly after the reasoning block that preceded it when it was
    produced. Earlier reasoning may be absent; it may not be put back or changed.
    """

    def __init__(self):
        self.requests, self.bound, self.revoked, self.rejected = [], {}, set(), 0
        self.answers = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        tools = sorted(json.dumps(tool, sort_keys=True) for tool in body["tools"])
        before, previous = [], None
        for message in body["messages"]:
            kept = []
            for block in message["content"]:
                if block["type"] != "thinking":
                    kept.append(block)
                    continue
                prefix, predecessor = self.bound[block["signature"]]
                if (
                    prefix != json.dumps([body["system"], tools, before, kept], sort_keys=True)
                    or previous not in {None, predecessor}
                    or block["signature"] in self.revoked
                ):
                    self.rejected += 1
                    return httpx.Response(400, json=STALE)
                previous = block["signature"]
            before.append([message["role"], kept])
        signature = f"signed-{len(self.bound) + 1}"
        prefix = json.dumps([body["system"], tools, before, []], sort_keys=True)
        self.bound[signature] = (prefix, previous)
        thought = THOUGHT | {"signature": signature}
        if self.answers:
            return claude(thought, *self.answers.pop(0), stop="end_turn")
        return claude(thought, USE | {"id": signature, "input": {"b": 1.5, "a": ["x"]}})

    def sent(self, index=-1):
        """Block types of each message in a request, as it went over the wire."""
        return [[b["type"] for b in m["content"]] for m in self.requests[index]["messages"]]


def claude_chat(monkeypatch, api):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    return HttpChat(
        CoordinatorConfig(provider="anthropic", model="claude-fable-5-2"),
        transport=httpx.MockTransport(api),
    )


def result(reply):
    return ChatMessage(role="tool", tool_call_id=reply.tool_calls[0].id, content="{}")


MORE = [*TOOLS, ToolDefinition(name="open_form", description="Open", parameters={})]
START = [
    ChatMessage(role="system", content="Coordinate"),
    ChatMessage(role="user", content="List models"),
]


def test_claude_reasoning_is_left_out_before_sending_when_the_tool_list_changes(
    monkeypatch, caplog
):
    api = ClaudeApi()
    chat = claude_chat(monkeypatch, api)
    caplog.set_level("INFO", logger="monailabel.providers.chat.http")
    first = chat.complete(START, TOOLS)
    assert set(first.metadata) == {"claude_content", "claude_context"}
    # Loading a skill adds tools. The earlier reasoning would be rejected under them.
    messages = [*START, first, result(first)]
    second = chat.complete(messages, MORE)
    assert len(api.requests) == 2 and api.rejected == 0
    assert api.sent() == [["text"], ["tool_use"], ["tool_result"]]
    # The call beside the omitted reasoning goes back exactly as it was received.
    assert api.requests[-1]["messages"][1]["content"] == first.metadata["claude_content"][1:]
    assert second.metadata["claude_thinking_omitted"] == 1
    assert "claude_thinking_reset" not in second.metadata
    assert "left out 1 earlier reasoning block" in caplog.text
    assert "signed" not in caplog.text and "List models" not in caplog.text
    # With the tools unchanged the newer reasoning is replayed; the older stays out.
    messages += [second, result(second)]
    third = chat.complete(messages, MORE)
    assert len(api.requests) == 3 and api.rejected == 0
    assert api.sent() == [
        ["text"],
        ["tool_use"],
        ["tool_result"],
        ["thinking", "tool_use"],
        ["tool_result"],
    ]
    assert api.requests[-1]["messages"][3]["content"] == second.metadata["claude_content"]
    assert third.metadata["claude_thinking_omitted"] == 1
    # A changed system prompt is a different context as well.
    messages += [third, result(third)]
    messages[0] = ChatMessage(role="system", content="Coordinate carefully")
    chat.complete(messages, MORE)
    assert api.rejected == 0 and "thinking" not in sum(api.sent(), [])
    # Reasoning stored without its context cannot be shown to match, so it is not sent.
    unknown = first.model_copy(update={"metadata": {"claude_content": [THOUGHT, USE]}})
    chat.complete([*START, unknown, result(unknown)], TOOLS)
    assert api.sent() == [["text"], ["tool_use"], ["tool_result"]]


def test_claude_reasoning_is_replayed_unchanged_while_its_context_is_unchanged(monkeypatch):
    api = ClaudeApi()
    chat = claude_chat(monkeypatch, api)
    messages = list(START)
    replies = []
    for tools in (MORE, MORE, MORE[::-1]):
        replies.append(chat.complete(messages, tools))
        messages += [replies[-1], result(replies[-1])]
    # Tools are a set: reordering them is not a change. Nothing was rejected or omitted.
    assert len(api.requests) == 3 and api.rejected == 0
    for index, reply in enumerate(replies[:2]):
        content = api.requests[-1]["messages"][1 + 2 * index]["content"]
        assert content == reply.metadata["claude_content"]
        assert json.dumps(content) == json.dumps(reply.metadata["claude_content"])
    assert all(
        "claude_thinking_omitted" not in r.metadata and "claude_thinking_reset" not in r.metadata
        for r in replies
    )
    assert len({r.metadata["claude_context"] for r in replies}) == 3
    # A tool's description is part of its definition.
    reworded = [MORE[0], MORE[1].model_copy(update={"description": "Open a form"})]
    assert chat.complete(messages, reworded).metadata["claude_thinking_omitted"] == 3
    assert api.rejected == 0


def test_claude_reasoning_from_a_repeated_request_is_not_replayed_without_its_reminder(
    monkeypatch,
):
    api = ClaudeApi()
    api.answers = [[{"type": "text", "text": "Hello"}]]
    chat = claude_chat(monkeypatch, api)
    first = chat.complete(START, TOOLS, require_tool=True)
    assert len(api.requests) == 2 and first.tool_calls
    # The reminder that produced this call is not in the coordinator's history, so the
    # reasoning that followed it no longer matches what precedes it.
    second = chat.complete([*START, first, result(first)], TOOLS)
    assert len(api.requests) == 3 and api.rejected == 0
    assert api.sent() == [["text"], ["tool_use"], ["tool_result"]]
    assert second.metadata["claude_thinking_omitted"] == 1


def test_claude_reasoning_the_api_still_rejects_is_dropped_once_and_stays_out(monkeypatch, caplog):
    api = ClaudeApi()
    chat = claude_chat(monkeypatch, api)
    first = chat.complete(START, TOOLS)
    messages = [*START, first, result(first)]
    # The adapter's record matches, yet the API refuses the block, as it can behind a gateway.
    api.revoked.add("signed-1")
    second = chat.complete(messages, TOOLS)
    assert len(api.requests) == 3 and api.rejected == 1
    assert api.sent(1) == [["text"], ["thinking", "tool_use"], ["tool_result"]]
    assert api.sent(2) == [["text"], ["tool_use"], ["tool_result"]]
    assert second.metadata["claude_thinking_reset"] is True
    assert "claude_thinking_omitted" not in second.metadata
    assert "rejected as bound to another conversation" in caplog.text
    assert "signed" not in caplog.text
    # Later requests keep the rejected reasoning out and replay what came after it.
    messages += [second, result(second)]
    third = chat.complete(messages, TOOLS)
    assert len(api.requests) == 4 and api.rejected == 1
    assert api.sent()[1] == ["tool_use"] and api.sent()[3] == ["thinking", "tool_use"]
    assert "claude_thinking_reset" not in third.metadata
    # A rejection with nothing to remove is reported, not retried.
    api.requests.clear()
    transport = httpx.MockTransport(lambda _: httpx.Response(400, json=STALE))
    with pytest.raises(DomainError) as error:
        HttpChat(chat.config, transport=transport).complete(START, TOOLS)
    assert error.value.status == 503


def test_claude_readiness_check_leaves_room_for_reasoning(tmp_path, monkeypatch):
    monkeypatch.setenv("MONAILABEL_CACHE_DIR", str(tmp_path / "unused"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    runtime = CoordinatorRuntime(CoordinatorConfig(provider="anthropic", model="claude-fable-5-2"))
    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return claude(USE | {"name": "readiness_probe", "input": {"status": "ready"}})

    runtime.http.transport = httpx.MockTransport(respond)
    runtime.prepare()
    assert runtime.state == "ready", runtime.detail
    assert seen[0]["max_tokens"] == 4096 and seen[0]["tool_choice"]["type"] == "auto"


def test_openai_replay_requests_encrypted_reasoning_and_accepts_empty_arguments():
    messages = [ChatMessage(role="user", content="List models")]
    reasoning = CoordinatorConfig(provider="openai", model="gpt-6-astra")
    payload = response_payload(reasoning, messages, TOOLS)
    assert payload["store"] is False and payload["include"] == ["reasoning.encrypted_content"]
    plain = CoordinatorConfig(provider="openai", model="gpt-4.1")
    assert "include" not in response_payload(plain, messages, TOOLS)
    item = {"type": "function_call", "call_id": "c", "name": "inspect_workspace", "arguments": ""}
    assert parse_response({"status": "completed", "output": [item]}).tool_calls[0].arguments == {}
    function = {"name": "inspect_workspace", "arguments": ""}
    message = {"content": None, "tool_calls": [{"id": "c", "type": "function"}]}
    message["tool_calls"][0]["function"] = function
    chat = HttpChat(
        CoordinatorConfig(provider="compatible", model="m", base_url="http://127.0.0.1:9/v1"),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"finish_reason": "tool_calls", "message": message}]}
            )
        ),
    )
    assert chat.complete(messages, TOOLS, require_tool=True).tool_calls[0].arguments == {}


# Polygon vertices are continuous pixel-edge coordinates.


def test_polygons_fill_the_pixels_whose_centres_they_contain():
    def square(label, left, top, right, bottom):
        corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
        return {"label_id": label, "points": [{"x": float(x), "y": float(y)} for x, y in corners]}

    def mask(*polygons):
        return mask_from_polygons({"polygons": list(polygons)}, (32, 32), [0, 1, 2])

    assert mask(square(1, 10, 10, 20, 20)).sum() == 100
    assert np.argwhere(mask(square(1, 5, 7, 6, 8))).tolist() == [[7, 5]]
    assert mask(square(1, 0, 0, 32, 32)).all()
    # Classes that share an edge do not overlap.
    both = mask(square(1, 0, 0, 16, 32), square(2, 16, 0, 32, 32))
    assert (both[:, :16] == 1).all() and (both[:, 16:] == 2).all()
    triangle = {"label_id": 1, "points": [{"x": 0.0, "y": 0.0}, {"x": 8.0, "y": 0.0}]}
    triangle["points"].append({"x": 0.0, "y": 8.0})
    assert mask(triangle).sum() == 28


def test_model_location_questions_use_the_project_inventory(http, seeded):
    setup, _ = seeded
    pid = setup["project_id"]
    service = http.app.state.services
    external = remote(service, pid, "External segmenter")
    service.assistants.provider.calls.clear()
    local_models = ask(
        http, pid, "Which local models can I use for Region A segmentation in this project?"
    ).json()
    assert local_models["tools"] == ["inspect_workspace"]
    assert [m["execution"] for m in local_models["data"]["models"]] == ["local"]
    assert "Test segmenter" in local_models["message"] and "External" not in local_models["message"]
    hosted = ask(
        http, pid, "List hosted models", conversation_id=local_models["conversation_id"]
    ).json()
    assert [m["id"] for m in hosted["data"]["models"]] == [external.id]
    assert "sends images to a remote endpoint" in hosted["message"]
    absent = ask(http, pid, "Show local models for unknown segmentation").json()
    assert absent["data"]["models"] == [] and "0 local models" in absent["message"]
    assert not service.assistants.provider.calls
