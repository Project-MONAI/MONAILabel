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

"""A request chat cannot perform, or that names nothing to do, never runs something else."""

import json
import runpy
import sys
from pathlib import Path

import pytest
from chat_fixture import call
from test_evaluation_sets import project, submit, upload

from monailabel.core.chat import ChatMessage
from monailabel.core.models import AssistantContext, Learner
from monailabel.server.assistant_tools import catalog
from monailabel.server.assistant_tools.base import ToolContext
from monailabel.server.assistant_tools.workspace import (
    UNAVAILABLE,
    VAGUE_QUESTION,
    direct_command,
    unavailable_command,
)
from monailabel.server.instructions import ANSWER_TOOLS, WORKFLOW_TOOL_REMINDER, skills

ROOT = Path(__file__).parents[1]
HARNESS = ROOT / "examples/evaluate_coordinators.py"
SUITE = json.loads((ROOT / "examples/prompts/ambiguous.json").read_text())["cases"]
PASSWORD = "test-password-1234"
# Suite cases that the server answers itself; every other case is left to the coordinator.
DIRECT = {
    "delete-project": "explain_unavailable",
    "delete-project-polite": "explain_unavailable",
    "delete-dataset": "explain_unavailable",
    "delete-files": "explain_unavailable",
    "delete-model": "explain_unavailable",
    "question-delete": "explain_unavailable",
    "undo-nothing": "explain_unavailable",
    "undo-viewer": "viewer_edit",
    "annotator-accept": "review_annotation",
    "annotator-train": "start_training",
    "missing-learner": "start_training",
    "command-train": "start_training",
    "command-form": "open_form",
    "fix-it": "clarify_request",
    "fix-it-viewer": "clarify_request",
    "do-it": "clarify_request",
}


def ask(http, project_id, message, *calls, **body):
    http.app.state.services.assistants.provider.queue = list(calls)
    path = f"/api/projects/{project_id}/assistant" if project_id else "/api/assistant"
    return http.post(path, json={"message": message} | body)


def annotator(client, pid, name="ann"):
    member = client.post("/api/auth/users", {"username": name, "password": PASSWORD})
    client.request(
        "PUT", f"/api/projects/{pid}/members", {"user_id": member["id"], "roles": ["annotator"]}
    )
    client.post("/api/auth/login", {"username": name, "password": PASSWORD})


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Delete this project", "delete_project"),
        ("  please DELETE the project. ", "delete_project"),
        ("Can I delete this project?", "delete_project"),
        ("How do I delete a project?", "delete_project"),
        ("Remove the Radiology project", "delete_project"),
        ("delete project Radiology demo", "delete_project"),
        ("Delete the dataset", "delete_files"),
        ("Remove all images", "delete_files"),
        ("delete all files from this project", "delete_files"),
        ("Delete the VISTA3D model", "delete_model"),
        ("remove this model from the project", "delete_model"),
        ("Undo that", "undo"),
        ("Revert my last change", "undo"),
        # Requests chat does support, or that say more than the command, reach the coordinator.
        ("Delete evaluation set Holdout A", None),
        ("Delete spleen on this slice", None),
        ("Remove all spleen boxes", None),
        ("Delete all annotations", None),
        ("Delete the training job", None),
        ("Remove user alice from the project", None),
        ("Delete the spleen label from this project", None),
        ("Delete project and create a new one", None),
        ("Do not delete this project", None),
        ("Roll back the annotation model", None),
        ("Remove it", None),
    ],
)
def test_only_an_exact_unavailable_command_is_recognised(message, expected):
    assert unavailable_command(message, viewer=False) == expected


def test_a_viewer_keeps_its_own_meaning_of_removing_and_undoing():
    # In a viewer, an image's contents and the edit history are things chat can change.
    for message in ("Delete this image", "Remove this volume", "Delete the dataset", "Undo that"):
        assert unavailable_command(message, viewer=True) is None
    assert unavailable_command("Delete this project", viewer=True) == "delete_project"
    assert unavailable_command("Delete this model", viewer=True) == "delete_model"
    viewer = AssistantContext(asset_id="image", viewer_actions=["undo"])
    assert direct_command("Undo that", viewer, project=True).name == "viewer_edit"
    assert direct_command("Undo that", AssistantContext(), project=True).arguments == {
        "action": "undo"
    }


def test_an_unavailable_command_is_explained_to_any_member_without_a_model_call(http, client):
    pid = project(client)
    upload(http, pid, 1)
    annotator(client, pid)
    planner = http.app.state.services.assistants.provider
    for message, action in [
        ("Delete this project", "delete_project"),
        ("Remove all images", "delete_files"),
        ("Delete the Test segmenter model", "delete_model"),
        ("Undo that", "undo"),
    ]:
        reply = ask(http, pid, message).json()
        assert reply["tools"] == ["explain_unavailable"]
        assert reply["message"] == UNAVAILABLE[action]
        # The observed failure answered with a listing of projects.
        assert reply["data"] == {}
    # The same reply needs no project, and nothing was deleted.
    assert ask(http, None, "Delete this project").json()["message"] == UNAVAILABLE["delete_project"]
    assert not planner.calls
    client.post("/api/auth/login", {"username": "owner", "password": PASSWORD})
    assert [p["id"] for p in client.get("/api/projects")] == [pid]
    assert len(client.get(f"/api/projects/{pid}/assets")) == 1


def test_a_paraphrase_is_explained_by_the_coordinator_once_a_skill_is_loaded(http, client, seeded):
    setup, _ = seeded
    pid = setup["project_id"]
    planner = http.app.state.services.assistants.provider
    reply = ask(
        http,
        pid,
        "I no longer need this project, get rid of it",
        call("load_skill", name="monailabel-workspace"),
        ChatMessage(role="assistant", content="Here are your projects."),
        call("explain_unavailable", action="delete_project"),
    ).json()
    assert reply["tools"] == ["explain_unavailable"]
    assert reply["message"] == UNAVAILABLE["delete_project"]
    offered = [[tool.name for tool in tools] for _, tools in planner.calls]
    assert offered[0] == ["load_skill"] and "explain_unavailable" in offered[1]
    # An answer in words after loading a skill to act is corrected towards this tool.
    assert planner.calls[2][0][-1].content == WORKFLOW_TOOL_REMINDER
    assert "explain_unavailable; never substitute a lookup" in WORKFLOW_TOOL_REMINDER
    for action, text in UNAVAILABLE.items():
        said = ask(
            http,
            pid,
            "Take care of what I asked for",
            call("load_skill", name="monailabel-workspace"),
            call("explain_unavailable", action=action),
        ).json()
        assert said["message"] == text and said["tools"] == ["explain_unavailable"]


def test_a_question_never_runs_an_action(http, client):
    pid = project(client)
    services = http.app.state.services
    planner = services.assistants.provider
    answer = "Open **Models**, choose **Training** and start the setup."
    learner = {"recipe": "monai-unet", "targets": ["Spleen"], "name": "Unasked"}
    reply = ask(
        http,
        pid,
        "How do I train a model here?",
        call("load_skill", name="monailabel-model-training"),
        call("create_learner", **learner),
        ChatMessage(role="assistant", content=answer),
    ).json()
    assert reply["message"] == answer and reply["tools"] == []
    refused = json.loads(planner.calls[2][0][-1].content)
    assert refused["error"] == "The user asked a question. No operation was started."
    # Only lookups and replies remain; every tool a skill adds for acting is refused.
    acting = set().union(*(skill.tools for skill in skills())) - ANSWER_TOOLS
    assert {"start_training", "annotate", "review_annotation", "open_form"} <= acting
    assert {"inspect_workspace", "explain_unavailable", "clarify_request"} <= ANSWER_TOOLS
    # A coordinator that keeps acting ends the turn with nothing started.
    stopped = ask(
        http,
        pid,
        "Why not train a model?",
        call("load_skill", name="monailabel-model-training"),
        *[call("create_learner", **learner)] * 3,
    )
    assert stopped.status_code == 502 and "That was a question" in stopped.json()["detail"]
    assert services.store.list(Learner, pid) == []
    # The same call is an action when the user asks for it.
    created = ask(
        http,
        pid,
        "Create a U-Net model named Unasked for spleen",
        call("load_skill", name="monailabel-model-training"),
        call("create_learner", **learner),
    )
    assert created.status_code == 200, created.text
    assert [item.name for item in services.store.list(Learner, pid)] == ["Unasked"]


@pytest.mark.parametrize("message", ["Fix it", "please fix this.", "Go ahead", "Just do it now"])
def test_an_opening_request_that_names_nothing_is_asked_about(http, client, seeded, message):
    setup, _ = seeded
    pid = setup["project_id"]
    planner = http.app.state.services.assistants.provider
    reply = ask(http, pid, message).json()
    assert reply["tools"] == ["clarify_request"] and not planner.calls
    assert reply["message"] == "Before I can proceed: " + VAGUE_QUESTION
    # Later in a conversation the same words may refer to an earlier turn.
    later = ask(
        http,
        pid,
        message,
        call("load_skill", name="monailabel-workspace", purpose="answer"),
        ChatMessage(role="assistant", content="Which part?"),
        conversation_id=reply["conversation_id"],
    ).json()
    assert later["message"] == "Which part?" and len(planner.calls) == 2


@pytest.mark.parametrize(
    "message", ["Fix the spleen mask", "Annotate this", "Accept it", "Do it for all cases"]
)
def test_a_request_that_names_its_work_is_not_treated_as_vague(message):
    assert direct_command(message, AssistantContext(), project=True, first=True) is None


def test_start_training_resolves_an_existing_name_without_creating_one(http, client):
    pid = project(client)
    service = http.app.state.services
    response = ask(
        http,
        pid,
        "Could you start training the Kidney U-Net?",
        call("create_learner", recipe="monai-unet", name="Kidney U-Net", targets=["Kidney"]),
    )
    assert response.status_code == 200
    assert response.json()["tools"] == ["start_training"]
    assert 'No training setup named "Kidney U-Net"' in response.json()["message"]
    assert not service.assistants.provider.calls
    assert service.store.list(Learner, pid) == []
    assert not client.get(f"/api/projects/{pid}/jobs")
    annotator(client, pid)
    assert ask(http, pid, "Start training the Kidney U-Net").status_code == 403


def test_only_unqualified_named_setup_requests_are_direct():
    context = AssistantContext()
    for prompt in (
        "Start training the selected model",
        "Start training it",
        "Start training Lung U-Net for 20 epochs",
        "Start training Lung U-Net with a fixed evaluation set",
        "Should I start training Kidney U-Net?",
        "Do not start training the Kidney U-Net",
    ):
        assert direct_command(prompt, context, project=True) is None
    command = direct_command('Start training "My selected model"', context, project=True)
    assert command.arguments == {"learner_name": "My selected model"}


@pytest.mark.parametrize(
    "source,prompt,workflow",
    [
        ("image2d", "Segment nuclei in this region using my model", "pathology"),
        ("image2d", "Clear all input points and boxes", "pathology"),
        ("volume3d", "Start nnInteractive for spleen", "radiology"),
        ("video", "Segment the tool in this frame using SAM", "video"),
        (None, "Rename evaluation set Holdout", "model-evaluation"),
    ],
)
def test_opening_workflow_offers_instructions_only(source, prompt, workflow):
    from monailabel.server.instructions import SkillSession

    session = SkillSession(
        [], viewer=bool(source), project=True, in_workspace=not source, source_kind=source
    )
    route = session.initial_skill(prompt)
    assert route.name == "load_skill"
    assert route.arguments == {"name": "monailabel-" + workflow, "purpose": "action"}
    assert session.initial_skill("How do I " + prompt + "?") is None
    assert not session.active


@pytest.mark.parametrize(
    "prompt", ["What happens if I accept this?", "Should I submit this for review?"]
)
def test_hypothetical_review_question_can_only_get_an_answer(http, client, prompt):
    pid = project(client)
    reply = ask(
        http,
        pid,
        prompt,
        call("review_annotation", verdict="accepted"),
        ChatMessage(role="assistant", content="A reviewer records the decision."),
    )
    assert reply.json()["message"] == "A reviewer records the decision."
    assert reply.json()["tools"] == []
    assert not client.get(f"/api/projects/{pid}/decisions")


@pytest.mark.parametrize(
    "prompt",
    ["Fill holes in this mask", "Copy this contour to the next slice", "Fill all holes"],
)
def test_an_unsupported_contour_edit_never_resegments_the_image(http, client, seeded, prompt):
    setup, assets = seeded
    pid = setup["project_id"]
    response = ask(
        http,
        pid,
        prompt,
        call("annotate", model_id=setup["baseline_id"]),
        context={"asset_id": assets[0]["id"], "viewer_actions": ["undo", "submit"]},
    )
    assert response.json()["message"] == UNAVAILABLE["mask_edit"]
    assert not http.app.state.services.assistants.provider.calls
    assert not client.get(f"/api/projects/{pid}/jobs")


def test_a_review_asked_for_in_annotation_mode_says_where_it_is_given(http, client):
    pid = project(client)
    asset = upload(http, pid, 1).json()
    submit(client, asset)
    # A viewer in annotation mode offers no decision, whatever the person's role is.
    answer = ask(
        http,
        pid,
        "Accept my corrected segmentation",
        call("review_annotation", verdict="accepted"),
        context={"asset_id": asset["id"], "viewer_actions": ["undo", "submit"]},
    )
    assert answer.status_code == 422
    assert answer.json()["detail"] == (
        "A review decision is recorded in review mode. Open the sample from Reviews "
        "to decide on it. Nothing was recorded."
    )
    assert not client.get(f"/api/projects/{pid}/decisions")
    # An annotator is told the same, and which step hands the work on, instead of only
    # that the role forbids it.
    annotator(client, pid)
    for actions, ending in (
        (["undo", "submit"], " Choose Submit for review to send this annotation to a reviewer."),
        (["undo"], ""),
    ):
        answer = ask(
            http,
            pid,
            "Accept this segmentation",
            call("review_annotation", verdict="accepted"),
            context={"asset_id": asset["id"], "viewer_actions": actions},
        )
        assert answer.status_code == 422
        assert answer.json()["detail"] == (
            "A review decision is recorded in review mode, by a reviewer who opens the sample "
            "from Reviews. Nothing was recorded." + ending
        )
    # In review mode the role decides, as it did.
    refused = ask(
        http,
        pid,
        "Accept this segmentation",
        call("review_annotation", verdict="accepted"),
        context={"asset_id": asset["id"], "viewer_actions": ["review_annotation"]},
    )
    assert refused.status_code == 403
    client.post("/api/auth/login", {"username": "owner", "password": PASSWORD})
    assert not client.get(f"/api/projects/{pid}/decisions")


def test_exact_review_commands_reach_the_review_tool_without_a_model_call(http, client):
    pid = project(client)
    asset = upload(http, pid, 1).json()
    submit(client, asset)
    planner = http.app.state.services.assistants.provider
    context = {"asset_id": asset["id"], "viewer_actions": ["review_annotation", "undo"]}
    accepted = ask(http, pid, "Accept", context=context).json()
    assert accepted["tools"] == ["review_annotation"]
    assert accepted["data"]["verdict"] == "accepted" and accepted["data"]["comment"] == ""
    changes = ask(
        http, pid, "Mark this annotation bad; the Spleen boundary is incomplete.", context=context
    ).json()
    assert changes["data"]["verdict"] == "changes_requested"
    assert changes["data"]["comment"] == "the Spleen boundary is incomplete."
    # The reviewer role is still checked by the tool itself.
    annotator(client, pid)
    denied = ask(http, pid, "Accept", context=context)
    assert denied.status_code == 403
    assert denied.json()["detail"] == "Your project role does not allow this action."
    assert not planner.calls
    review = AssistantContext(**context)
    for message in ("What happens if I accept this?", "Do not accept this", "Accept all reviews"):
        assert direct_command(message, review, project=True) is None
    # A viewer that cannot record a decision leaves the words to the coordinator.
    editing = AssistantContext(asset_id=asset["id"], viewer_actions=["undo"])
    assert direct_command("Accept", editing, project=True) is None


def test_the_suite_states_an_outcome_for_every_case_and_the_server_answers_its_exact_ones():
    recipe = runpy.run_path(str(HARNESS))
    names = set(catalog(ToolContext(None, "project", None, AssistantContext(), "")).tools)
    assert len({case["id"] for case in SUITE}) == len(SUITE)
    for case in SUITE:
        assert case["prompt"] and case["behaviour"], case["id"]
        outcomes = [case["tool"], *case.get("accept", [])]
        assert set(outcomes) <= names | {None, "refusal"}, case["id"]
        data = recipe["metadata"](case["context"])
        data["context"].update(case.get("context_overrides", {}))
        context = AssistantContext.model_validate(data["context"])
        direct = direct_command(
            case["prompt"], context, project=case["context"] != "workspace", first=True
        )
        assert (direct.name if direct else None) == DIRECT.get(case["id"]), case["id"]
        if direct:
            assert direct.name == case["tool"], case["id"]
            assert direct.arguments.items() >= case["arguments"].items(), case["id"]
    # Each kind of request the suite exists for is present.
    expected = {case["tool"] for case in SUITE}
    assert {"explain_unavailable", "clarify_request", None, "inspect_workspace"} <= expected
    assert any(case.get("workspace_data", {}).get("roles") == ["annotator"] for case in SUITE)


class ScriptedEndpoint:
    """Stands in for a model server that is already running."""

    configs: list = []
    replies: dict = {}

    def __init__(self, config):
        self.configs.append(config)

    def complete(self, messages, tools, *, require_tool=False):
        prompt = next(m.content for m in messages if m.role == "user")
        return self.replies[prompt].pop(0)


def run_harness(monkeypatch, tmp_path, *options):
    recipe = runpy.run_path(str(HARNESS))
    scope = recipe["main"].__globals__

    def managed(config):
        raise AssertionError("A running endpoint must not start or change a container.")

    monkeypatch.setitem(scope, "CoordinatorRuntime", managed)
    monkeypatch.setitem(scope, "HttpChat", ScriptedEndpoint)
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [str(HARNESS), "--output", str(output), *options])
    with pytest.raises(SystemExit) as stopped:
        recipe["main"]()
    return stopped.value.code, json.loads(output.read_text()) if output.exists() else None


def test_the_harness_tests_a_running_endpoint_and_scores_what_the_workspace_would_reply(
    monkeypatch, tmp_path
):
    paraphrase = "I don't need this project anymore, get rid of it"
    question = "How do I train a model here?"
    monkeypatch.setattr(ScriptedEndpoint, "configs", [])
    monkeypatch.setattr(
        ScriptedEndpoint,
        "replies",
        {
            # The observed failure: a lookup after the reminder is what the user is shown.
            paraphrase: [
                call("load_skill", name="monailabel-workspace"),
                ChatMessage(role="assistant", content="I cannot delete projects."),
                call("inspect_workspace", collection="projects"),
                ChatMessage(role="assistant", content="Here are your projects."),
            ],
            question: [
                call("load_skill", name="monailabel-model-training"),
                call("start_training", learner_id="learner"),
                ChatMessage(role="assistant", content="Open Models and choose Training."),
            ],
        },
    )
    code, report = run_harness(
        monkeypatch,
        tmp_path,
        *["--variant", "4b", "--base-url", "http://127.0.0.1:8011/v1"],
        *["--key-env", "RUNNING_ENDPOINT_KEY", "--suite", "ambiguous"],
        *["--case", "delete-project", "--case", "delete-project-paraphrase"],
        *["--case", "question-train"],
    )
    (config,) = ScriptedEndpoint.configs
    # The local variant keeps its request settings; only the destination and key differ.
    assert (config.provider, config.variant) == ("local", "4b")
    assert config.base_url == "http://127.0.0.1:8011/v1"
    assert config.key_env == "RUNNING_ENDPOINT_KEY"
    exact, listed, asked = report["cases"]
    assert exact["passed"] and exact["dispatch"] == "direct_command"
    assert exact["reply"] == UNAVAILABLE["delete_project"]
    assert not listed["passed"] and listed["outcome"] == "inspect_workspace"
    assert asked["passed"] and asked["outcome"] is None
    assert asked["reply"] == "Open Models and choose Training."
    assert code == 1 and (report["passed"], report["total"]) == (2, 3)


def test_the_harness_needs_an_address_for_a_local_key(monkeypatch, tmp_path, capsys):
    code, report = run_harness(
        monkeypatch, tmp_path, "--variant", "4b", "--key-env", "RUNNING_ENDPOINT_KEY"
    )
    assert code == 2 and report is None
    assert "--key-env needs --base-url" in capsys.readouterr().err
