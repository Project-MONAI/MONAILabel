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

"""The window that a model's card opens on Models: its versions, and how it stays current."""

import gzip
import re
from datetime import UTC, datetime

import httpx
import nibabel as nib
import numpy as np
import pytest
from conftest import VideoStack

from monailabel.client.client import Client
from monailabel.core.models import (
    Annotation,
    Asset,
    CaseComparison,
    Evaluation,
    ModelMetrics,
    ModelRecord,
    Proposal,
)

pytestmark = pytest.mark.browser_e2e

# Each version of the trained model: its patient groups and each held-out case's Dice.
RUNS = [
    (7, [0.905, 0.93, 0.95]),
    (11, [0.871, 0.90, 0.91, 0.92]),
    (19, [0.921, 0.93, 0.92, 0.94, 0.93]),
    (32, [0.946, 0.95, 0.96, 0.95, 0.955]),
]


def trained(project, learner, number):
    return ModelRecord(
        project_id=project,
        name="Spleen local model",
        provider="monai-unet",
        label_ids=[0, 1],
        config={"spatial_dims": 3},
        learner_id=learner,
        mode="scratch",
        state_key=f"spleen-{number}",
        snapshot_id=None,
        training_groups=[f"g-{index:02}" for index in range(RUNS[number][0])],
        created_at=datetime(2026, 12, 20 + number, 9, 30, tzinfo=UTC),
    )


def evaluated(project, candidate, baseline, assets, each, hour):
    mean = round(sum(each) / len(each), 3)
    return Evaluation(
        project_id=project,
        snapshot_id=None,
        candidate_id=candidate,
        baseline_id=baseline,
        candidate=ModelMetrics(per_class={1: mean}, mean_dice=mean),
        baseline=ModelMetrics(per_class={1: 1.0}, mean_dice=1.0),
        eligible_labels=[],
        min_dice=0.85,
        min_improvement=0,
        validation_assets=assets[: len(each)],
        cases=[
            CaseComparison(
                asset_id=asset,
                revision=1,
                candidate_dice=dice,
                baseline_dice=1.0,
                preview_key="none",
            )
            for asset, dice in zip(assets, each, strict=False)
        ],
        created_at=datetime(2026, 12, 27, hour, 0, tzinfo=UTC),
    )


def test_a_models_window_opens_from_its_card_and_follows_the_project(tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("MONAILABEL_TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("MONAILABEL_MODELS_DIR", str(tmp_path / "models"))
    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=60) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            reader = {"username": "window-reviewer", "password": stack.password}
            user = client.post("/api/auth/users", reader)
            service = stack.app.state.services
            service.presets.enabled = True
            project = client.post("/api/projects", {"name": "Window check"})
            prefix = "/api/projects/" + project["id"]
            client.request(
                "PUT", prefix + "/members", {"user_id": user["id"], "roles": ["reviewer"]}
            )
            for number in range(5):
                image = np.full((8, 8, 8), number, np.float32)
                response = http.post(
                    prefix + "/assets/upload",
                    params={"name": f"spleen-{number:02}.nii.gz", "group_id": f"p-{number:02}"},
                    content=gzip.compress(nib.Nifti1Image(image, np.eye(4)).to_bytes()),
                )
                assert response.status_code == 201, response.text
            client.post(
                prefix + "/labels",
                {"name": "Spleen", "base_version": client.get(prefix)["version"]},
            )
            learner = client.post(
                prefix + "/learners",
                {"name": "Spleen local model", "recipe": "monai-unet", "label_ids": [0, 1]},
            )
            client.post(
                prefix + "/models",
                {
                    "name": "Mask service",
                    "provider": "http-mask",
                    "label_ids": [0, 1],
                    "config": {"url": "http://unused.test/predict"},
                },
            )
            vista = next(m for m in client.get(prefix + "/models") if m["provider"] == "vista3d")
            versions = [trained(project["id"], learner["id"], number) for number in range(4)]
            hosted = ModelRecord(
                project_id=project["id"],
                name="GPT-6.2 Astra",
                provider="openai-chat-polygons",
                label_ids=[0],
                preset="gpt",
                config={
                    "url": "https://inference-api.nvidia.com/v1/chat/completions",
                    "model": "openai/openai/gpt-6.2-astra",
                },
                connection_mode="automatic",
            )
            with service.store.transaction() as session:
                assets = [
                    a.id for a in sorted(session.list(Asset, project["id"]), key=lambda a: a.name)
                ]
                for record in [*versions[:3], hosted]:
                    session.insert(record)
                # People accepted VISTA3D's masks of every case: its Dice on them is no score.
                for asset in assets:
                    proposal = Proposal(
                        project_id=project["id"],
                        asset_id=asset,
                        base_revision=0,
                        model_ids=[vista["id"]],
                        label_ids=[1],
                        mask_key="none",
                        prompt="",
                        status="accepted",
                    )
                    session.insert(proposal)
                    session.insert(
                        Annotation(
                            project_id=project["id"],
                            asset_id=asset,
                            revision=1,
                            mask_key="none",
                            covered_labels=[0, 1],
                            reviewer=stack.username,
                            proposal_id=proposal.id,
                        )
                    )
                for number in range(3):
                    session.insert(
                        evaluated(
                            project["id"],
                            versions[number].id,
                            vista["id"],
                            assets,
                            RUNS[number][1],
                            6 + number,
                        )
                    )
            browser = playwright.chromium.launch()
            try:
                errors = []

                def opened(account, width=1536, height=900):
                    context = browser.new_context(viewport={"width": width, "height": height})
                    page = context.new_page()
                    page.set_default_timeout(15000)
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    assert page.request.post(stack.url + "/api/auth/login", data=account).ok
                    page.goto(stack.url + "/models?project=" + project["id"])
                    expect(page.locator("#workspace")).to_be_visible()
                    return page

                def card(page, name):
                    return page.locator(
                        "#content article.card",
                        has=page.get_by_role("heading", name=name, exact=True),
                    )

                def details(page, name):
                    return card(page, name).get_by_role(
                        "button", name=f"Details of {name}", exact=True
                    )

                page = opened(credentials)
                window = page.locator("#dialog.model-window")
                spleen = card(page, "Spleen local model")
                location = page.get_by_label("Inference location", exact=True)
                location.select_option("remote")
                expect(spleen).to_have_count(0)
                expect(card(page, "GPT-6.2 Astra")).to_contain_text("Remote inference")
                search = page.get_by_role(
                    "searchbox", name="Search models in this project", exact=True
                )
                search.fill("astra")
                expect(page.locator("#content article.card")).to_have_count(1)
                location.select_option("local")
                expect(page.locator("#content article.card")).to_have_count(0)
                page.get_by_role("button", name="Reset filters").click()
                expect(location).to_have_value("all")
                expect(search).to_have_value("")
                # One card for the model: its versions in one line, nothing to unfold.
                expect(spleen).to_have_count(1)
                expect(spleen.locator("[data-model-versions]")).to_have_text(
                    "3 versions · latest v3 · Dice 0.928"
                )
                expect(spleen.locator("select, details, summary, table")).to_have_count(0)
                expect(page.locator("#content .badge.Default")).to_have_count(0)

                # A click on the card outside a control opens its window, on its name.
                spleen.locator(".model-provenance").click()
                expect(window).to_be_visible()
                expect(window.get_by_role("heading", level=2)).to_have_text("Spleen local model")
                expect(window.locator("#dialog-kind")).to_have_text(
                    "Trained in this project · 3D U-Net"
                )
                expect(window.locator("#dialog-title")).to_be_focused()
                rows = window.locator(".version-row")
                expect(rows.locator(".version-name")).to_have_text(["v3", "v2", "v1"])
                chosen = window.get_by_role("radio", checked=True)
                expect(chosen).to_have_value(versions[2].id)
                expect(rows.first).to_contain_text("19 patient groups")
                expect(rows.first.locator(".dice strong")).to_have_text("0.928")
                expect(rows.first.locator(".lowest")).to_have_text("0.920")
                detail = window.locator("[data-version-detail]")
                expect(detail.locator("h4")).to_have_text("Version 3")
                expect(detail.locator(".score-table thead")).to_contain_text(
                    "This version" + "Baseline · VISTA3D"
                )
                # The baseline's own masks are no score for it, here as under Evaluation.
                expect(detail.locator(".score-table tbody")).to_contain_text(
                    "Not scored" + "the accepted masks of these cases began as its own"
                )
                expect(detail.locator(".score-caption")).to_contain_text(
                    "5 held-out cases · lowest case 0.920"
                )

                # Another version is chosen in the list. The card stays on the newest.
                rows.filter(has_text="v2").click()
                expect(detail.locator("h4")).to_have_text("Version 2")
                expect(chosen).to_have_value(versions[1].id)
                expect(detail.locator(".version-facts")).to_contain_text("11 patient groups")
                expect(detail.locator(".score-caption")).to_contain_text("lowest case 0.871")
                expect(spleen.locator("[data-model-versions]")).to_contain_text("latest v3")
                # The arrow keys move through the list, and the focus stays in it.
                page.keyboard.press("ArrowDown")
                expect(detail.locator("h4")).to_have_text("Version 1")
                expect(chosen).to_have_value(versions[0].id)
                expect(chosen).to_be_focused()
                page.keyboard.press("ArrowUp")
                expect(detail.locator("h4")).to_have_text("Version 2")
                expect(chosen).to_be_focused()

                # A version is trained and compared while the window is open. The window is
                # drawn again in place: still open, with the version that was chosen.
                with service.store.transaction() as session:
                    session.insert(versions[3])
                    session.insert(
                        evaluated(
                            project["id"], versions[3].id, vista["id"], assets, RUNS[3][1], 12
                        )
                    )
                expect(rows.locator(".version-name")).to_have_text(["v4", "v3", "v2", "v1"])
                expect(window).to_be_visible()
                expect(chosen).to_have_value(versions[1].id)
                expect(chosen).to_be_focused()
                expect(detail.locator("h4")).to_have_text("Version 2")
                expect(spleen.locator("[data-model-versions]")).to_have_text(
                    "4 versions · latest v4 · Dice 0.952"
                )

                # Escape closes it, and the focus is back on the card's button.
                page.keyboard.press("Escape")
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(details(page, "Spleen local model")).to_be_focused()
                expect(page.locator("#dialog-symbol")).to_be_hidden()

                # The button opens it for the keyboard, on the version that was chosen.
                page.keyboard.press("Enter")
                expect(window).to_be_visible()
                expect(detail.locator("h4")).to_have_text("Version 2")
                # The chosen version becomes the baseline of the next comparison.
                detail.get_by_role("button", name="Use as evaluation baseline", exact=True).click()
                expect(detail.locator("[data-baseline-chosen]")).to_have_text("Evaluation baseline")
                expect(
                    detail.get_by_role("button", name="Use as evaluation baseline")
                ).to_have_count(0)
                expect(window).to_be_visible()
                page.locator("#close-dialog").click()
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(details(page, "Spleen local model")).to_be_focused()

                # Its action leads to the training setup, on the page behind the window.
                details(page, "Spleen local model").click()
                expect(window.locator(".footer-note")).to_have_text(
                    "Training, evaluation set, rename and delete"
                )
                window.get_by_role("button", name="Manage model", exact=True).click()
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(
                    page.locator('[data-action="model-tab"][data-id="training"]')
                ).to_have_attribute("aria-pressed", "true")
                expect(page.locator(f'[data-learner-id="{learner["id"]}"]')).to_be_visible()
                page.locator('[data-action="model-tab"][data-id="annotation"]').click()

                # A pretrained model: its labels as a list to look through. What the list
                # shows, and where it stands, outlives a redrawing of the window.
                details(page, "VISTA3D").click()
                expect(window.locator("#dialog-kind")).to_have_text(
                    "Pretrained model · 3D CT · local"
                )
                expect(window.locator(".comparison-empty")).to_contain_text(
                    "No held-out evaluation yet."
                )
                count = window.locator(".catalog [data-label-count]")
                expect(count).to_have_text(re.compile(r"^\d{2,3}$"))
                total = int(count.inner_text())
                listed = window.locator(".label-catalog li")
                expect(listed).to_have_count(total)
                catalog = window.locator(".label-catalog")
                catalog.evaluate("list => { list.scrollTop = 90; list.dataset.before = '1'; }")
                with service.store.transaction() as session:
                    session.insert(
                        evaluated(
                            project["id"], vista["id"], versions[0].id, assets, [0.8, 0.9], 13
                        )
                    )
                expect(window.locator(".label-catalog[data-before]")).to_have_count(0)
                expect(window).to_be_visible()
                expect(window.locator(".model-comparison .score-table")).to_be_visible()
                assert catalog.evaluate("list => list.scrollTop") == 90
                find = window.get_by_role("searchbox", name="Find a label")
                find.fill("kidney")
                expect(count).to_have_text(re.compile(rf"^[1-9]\d* of {total}$"))
                shown = window.locator(".label-catalog li:not([hidden])")
                assert shown.count() < total
                assert all("kidney" in name.lower() for name in shown.all_inner_texts())
                catalog.evaluate("list => { list.dataset.before = '1'; }")
                with service.store.transaction() as session:
                    session.insert(
                        evaluated(
                            project["id"], vista["id"], versions[1].id, assets, [0.7, 0.9], 14
                        )
                    )
                expect(window.locator(".label-catalog[data-before]")).to_have_count(0)
                expect(find).to_have_value("kidney")
                expect(find).to_be_focused()
                expect(count).to_have_text(re.compile(rf"^[1-9]\d* of {total}$"))
                assert all("kidney" in name.lower() for name in shown.all_inner_texts())
                find.fill("no such label")
                expect(window.locator("[data-no-label]")).to_be_visible()
                expect(count).to_have_text(f"0 of {total}")
                find.fill("")
                expect(count).to_have_text(str(total))

                # Its action hands the dialog over to a plain form, and closing that one
                # gives the focus back to the card.
                window.get_by_role("button", name="Create project model").click()
                expect(page.locator("#dialog")).to_be_visible()
                expect(window).to_have_count(0)
                expect(page.locator("#dialog-symbol")).to_be_hidden()
                expect(page.locator("#dialog-kind")).to_be_hidden()
                expect(
                    page.locator("#action-form").get_by_label("Model name", exact=True)
                ).to_be_visible()
                page.keyboard.press("Escape")
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(details(page, "VISTA3D")).to_be_focused()

                # A hosted model: where it runs, and that its prompt names the labels. A
                # click beside the window closes it.
                details(page, "GPT-6.2 Astra").click()
                expect(window.locator(".remote-notice")).to_contain_text("sends image data")
                expect(window.locator("#dialog-kind")).to_have_text(
                    "Vision-language model · 2D / selected slice"
                )
                expect(window).to_contain_text("Prompt-defined labels")
                expect(window.locator(".model-endpoint")).to_have_text(
                    "https://inference-api.nvidia.com/v1/chat/completions"
                )
                expect(window.locator(".footer-note")).to_have_text(
                    "Automatic selection uses a connected provider that offers this model"
                )
                expect(
                    window.get_by_role("button", name="Change provider", exact=True)
                ).to_be_visible()
                page.mouse.click(8, 8)
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(details(page, "GPT-6.2 Astra")).to_be_focused()

                # A model that was added has two actions. Each is a form, and closing the
                # form gives the focus back to the card.
                details(page, "Mask service").click()
                expect(window.locator("#dialog-kind")).to_have_text(
                    "Added to this project · 2D / 3D mask service"
                )
                expect(window.locator(".model-window-footer button")).to_have_text(
                    ["Rename", "Delete", "Done"]
                )
                expect(window.locator(".footer-note")).to_have_count(0)
                window.get_by_role("button", name="Rename", exact=True).click()
                expect(window).to_have_count(0)
                expect(page.locator("#dialog-title")).to_have_text("Rename model")
                page.keyboard.press("Escape")
                expect(page.locator("#dialog")).not_to_be_visible()
                expect(details(page, "Mask service")).to_be_focused()

                # On a narrow screen the window fills the width and its groups stack.
                page.set_viewport_size({"width": 390, "height": 844})
                details(page, "Spleen local model").click()
                expect(window).to_be_visible()
                box = window.evaluate(
                    """dialog => {
                      const edge = dialog.getBoundingClientRect();
                      const top = (selector) =>
                        dialog.querySelector(selector).getBoundingClientRect().top;
                      return {
                        left: edge.left, right: edge.right, width: innerWidth,
                        page: document.documentElement.scrollWidth,
                        stacked: top(".version-facts") > top(".version-comparison"),
                        beyond: [...dialog.querySelectorAll("*")].filter((node) => {
                          const part = node.getBoundingClientRect();
                          return part.width > 0 && part.right > edge.right + 1;
                        }).length,
                      };
                    }"""
                )
                assert box["left"] >= 0 and box["right"] <= box["width"], box
                assert box["page"] <= box["width"] and box["stacked"] and not box["beyond"], box
                page.keyboard.press("Escape")
                expect(page.locator("#dialog")).not_to_be_visible()

                # A reviewer may read the window. Managing the model is not offered.
                guest = opened(reader)
                expect(card(guest, "Spleen local model").get_by_role("button")).to_have_text(
                    ["Details"]
                )
                details(guest, "Spleen local model").click()
                theirs = guest.locator("#dialog.model-window")
                expect(theirs.locator(".version-row")).to_have_count(4)
                expect(theirs.locator(".model-window-footer button")).to_have_text(["Done"])
                theirs.get_by_role("button", name="Done", exact=True).click()
                expect(guest.locator("#dialog")).not_to_be_visible()
                expect(details(guest, "Spleen local model")).to_be_focused()
                details(guest, "VISTA3D").click()
                expect(theirs.locator(".model-window-footer button")).to_have_text(["Done"])
                assert not errors, errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
