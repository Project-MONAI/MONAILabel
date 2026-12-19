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

"""Assignment and review workflows against disposable synthetic data."""

import httpx
import numpy as np
import pydicom
import pytest
from conftest import VideoStack

from monailabel.client.client import Client
from monailabel.client.demo import run_demo
from monailabel.dicom.series import derived_ct_series
from monailabel.server.dicom.imports import prepare_series

pytestmark = pytest.mark.browser_e2e


def _check_rank_layout(page, ranking, rows):
    from playwright.sync_api import expect

    for width in (1440, 1280, 768, 600, 390, 320):
        page.set_viewport_size({"width": width, "height": 820})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if width >= 390:
            summary = ranking.locator("summary")
            expect(summary.locator("strong")).to_be_visible()
            # Background job refreshes can replace the row between layout reads.
            method, why, bounds = summary.evaluate(
                """s => [s.querySelector("span"), s.querySelector("strong"), s]
                    .map(el => el.getBoundingClientRect().toJSON())"""
            )
            assert abs(why["y"] - method["y"]) <= 1
            assert abs(why["right"] - bounds["right"]) <= 1, (width, why)
        buttons = rows.first.get_by_role("button")
        expect(buttons).to_have_text(["Slicer", "OHIF", "Assign"])
        boxes = buttons.evaluate_all("els => els.map(el => el.getBoundingClientRect().toJSON())")
        assert len(boxes) == 3
        for box in boxes:
            assert abs(box["y"] - boxes[0]["y"]) <= 1, (width, boxes)
            assert 0 < box["height"] < 45, (width, boxes)
        overflow = rows.first.locator("button, td").evaluate_all(
            "cells => cells.filter(c => c.scrollWidth > c.clientWidth + 1).map(c => c.innerText)"
        )
        assert not overflow, (width, overflow)
    page.set_viewport_size({"width": 1440, "height": 980})


def test_my_work_quality_ranking_and_readiness(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            user = client.get("/api/auth/me")
            project = client.post("/api/demo")["project_id"]
            prefix = f"/api/projects/{project}"
            member = client.request(
                "PUT", prefix + "/members", {"user_id": user["id"], "roles": ["manager"]}
            )
            assets = client.get(prefix + "/assets")
            learner = client.post(
                prefix + "/learners",
                {"name": "Test model", "recipe": "pixel-gaussian", "label_ids": [0, 1, 2]},
            )
            for case in assets[:2]:
                path = f"/api/assets/{case['id']}"
                client.post(
                    path + "/review",
                    {
                        "base_revision": 0,
                        "covered_labels": [0, 1, 2],
                        "mask": client.get(path + "/fixture")["mask"],
                    },
                )
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 980})
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + f"/?project={project}")
                expect(page.locator(".work-legend")).to_contain_text("2")
                page.screenshot(path=tmp_path / "dashboard.png")
                page.locator('[data-action="quality-all"]').click()
                expect(page.locator("[data-quality-status]")).to_contain_text("Finished checking 2")
                expect(page.locator("[data-quality-results] details")).to_have_count(2)
                page.locator("#close-dialog").click()
                page.locator('nav [data-page="datasets"]').click()
                for case in assets[:2]:
                    page.locator(f'[data-file-selection="{case["id"]}"]').check()
                page.locator('[data-action="work-assign"]').click()
                form = page.locator("#action-form")
                form.locator('[name="task"]').select_option("review")
                form.locator('[name="member"]').select_option(member["id"])
                form.locator('[type="submit"]').click()
                expect(page.get_by_text("Ready for me · 2")).to_be_visible()
                page.screenshot(path=tmp_path / "work.png")
                page.locator('[data-action="work-next"]').click()
                title = page.locator("#dialog-title")
                previous = title.text_content()
                form.locator('[name="decision"]').select_option("accepted")
                form.locator('[name="advance"]').check()
                form.locator('[type="submit"]').click()
                expect(title).not_to_have_text(previous)
                expect(form.locator('[name="decision"]')).to_have_value("")
                form.locator('[name="decision"]').select_option("accepted")
                form.locator('[type="submit"]').click()
                expect(page.get_by_text("Ready for me · 0")).to_be_visible()
                page.locator('[data-action="work-rank"]').click()
                form.locator('[type="submit"]').click()
                ranking = page.locator(".case-ranking")
                expect(ranking).to_be_visible(timeout=15000)
                expect(ranking).to_contain_text("Representative + diverse")
                expect(page.get_by_text("Ready for me · 0")).to_have_count(0)
                assignments = page.locator(".case-assignments")
                expect(assignments.locator("summary")).to_have_text("Manage assignments")
                rows = ranking.locator("tbody tr")
                expect(rows.first).to_contain_text("Start here")
                expect(rows.first.locator(".rank-number")).to_have_text("1")
                expect(rows.first.locator(".rank-diversity")).to_have_count(0)
                diversity = rows.nth(1).locator(".rank-diversity")
                expect(diversity).to_be_hidden()
                ranking.locator("summary").click()
                expect(diversity).to_be_visible()
                expect(ranking).to_contain_text("closest earlier pick")
                ranking.locator("summary").click()
                _check_rank_layout(page, ranking, rows)
                first = rows.first.locator("strong").inner_text()
                second = rows.nth(1).locator("strong").inner_text()
                total = rows.count()
                ranking.get_by_role("button", name="Assign all").click()
                expect(form).to_contain_text(f"{total} selected")
                page.locator("#close-dialog").click()
                rows.first.get_by_role("button", name="Assign", exact=True).click()
                expect(form).to_contain_text("1 selected")
                form.locator('[name="member"]').select_option(member["id"])
                form.locator('[type="submit"]').click()
                expect(rows).to_have_count(total - 1)
                expect(rows.first).to_contain_text(second)
                expect(rows.first).to_contain_text("Up next")
                expect(rows.first.locator(".rank-number")).to_have_text("2")
                expect(page.get_by_text("Ready for me · 1")).to_be_visible()
                assigned = page.locator(".case-assignments tr").filter(has_text=first)
                assignments.locator("summary").click()
                expect(assigned).to_contain_text("Not submitted")
                case = next(s for s in assets if s["name"] == first)
                path = f"/api/assets/{case['id']}"
                client.post(
                    path + "/review",
                    {
                        "base_revision": 0,
                        "covered_labels": [0, 1, 2],
                        "mask": client.get(path + "/fixture")["mask"],
                    },
                )
                page.locator("#refresh").click()
                expect(assigned).to_contain_text("Pending review")
                expect(assigned).to_contain_text("Revision 1")
                expect(assigned).to_contain_text("Annotator")
                expect(page.get_by_text("Ready for me · 1")).to_have_count(0)
                expect(rows.first).to_contain_text(second)
                expect(rows).to_have_count(total - 1)
                # The second case is submitted without an assignment.
                other = next(s for s in assets if s["name"] == second)
                other_path = f"/api/assets/{other['id']}"
                client.post(
                    other_path + "/review",
                    {
                        "base_revision": 0,
                        "covered_labels": [0, 1, 2],
                        "mask": client.get(other_path + "/fixture")["mask"],
                    },
                )
                page.locator("#refresh").click()
                pending = page.locator(".pending-reviews")
                expect(pending.locator("h2 span")).to_have_text("2")
                expect(page.locator("#review-count")).to_have_text("2")
                expect(pending).to_contain_text(first)
                expect(pending).to_contain_text(second)
                expect(assignments).not_to_contain_text(second)
                assigned.get_by_role("button", name="Case reviews").click()
                expect(page.locator('[data-search="review"]')).to_have_value(first)
                expect(page.locator("#content tbody tr")).to_have_count(1)
                expect(page.locator("#content tbody tr")).to_contain_text(first)
                expect(page.locator("#content tbody tr")).to_contain_text("Pending review")
                page.locator('nav [data-page="work"]').click()
                pending.get_by_role("button", name="Open review queue").click()
                search = page.locator('[data-search="review"]')
                expect(search).to_have_value("")
                expect(page.locator("#review-filter")).to_have_value("pending")
                expect(page.locator("#content tbody tr")).to_have_count(2)
                search.fill(first)
                expect(page.locator("#content tbody tr")).to_have_count(1)
                page.locator('nav [data-page="work"]').click()
                page.locator('nav [data-page="review"]').click()
                expect(search).to_have_value("")
                expect(page.locator("#content tbody tr")).to_have_count(2)
                page.locator('nav [data-page="models"]').click()
                page.locator('[data-action="model-tab"][data-id="training"]').click()
                page.locator(f'[data-action="start-training"][data-id="{learner["id"]}"]').click()
                page.locator("#check-training").click()
                expect(page.locator("#training-preview")).to_contain_text("2 training cases")
                assert not errors
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_dicom_export_requires_review_and_provenance(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            project = client.post(
                "/api/projects",
                {
                    "name": "Synthetic study",
                    "labels": [{"id": 0, "name": "Background"}, {"id": 1, "name": "Target"}],
                },
            )
            services = stack.app.state.services
            ct = np.arange(60, dtype=np.float32).reshape(5, 4, 3)
            files = derived_ct_series(ct, np.eye(4), "Export fixture")
            asset, series = prepare_series(
                services.artifacts, project["id"], "https://archive.example", files
            )
            with services.store.transaction() as session:
                session.insert(asset)
                session.insert(series)
            annotation = client.post(
                f"/api/assets/{asset.id}/review",
                {
                    "base_revision": 0,
                    "covered_labels": [0, 1],
                    "mask": (ct > 10).astype(int).tolist(),
                },
            )
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/datasets?project=" + project["id"])
                page.locator('[data-action="sample-details"]').click()
                expect(page.locator('[data-action="export-seg"]')).to_have_count(0)
                client.post(
                    f"/api/annotations/{annotation['id']}/decision", {"verdict": "accepted"}
                )
                page.reload()
                page.locator('[data-action="sample-details"]').click()
                page.locator('[data-action="export-seg"]').click()
                form = page.locator("#action-form")
                expect(form).to_contain_text("patient and study identifiers")
                form.locator('[type="submit"]').click()
                expect(form).to_contain_text("Choose the annotation method.")
                form.locator('[name="method"]').select_option("MANUAL")
                with page.expect_download() as saved:
                    form.locator('[type="submit"]').click()
                assert saved.value.suggested_filename == "segmentation.dcm"
                seg = pydicom.dcmread(saved.value.path())
                assert seg.Modality == "SEG" and seg.StudyInstanceUID == series.study_uid
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_comparison_from_dashboard_shows_matching_error_maps(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            demo = run_demo(client, report=lambda _: None)
            report = client.get("/api/evaluations/" + demo["evaluation_id"])
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + "/?project=" + demo["project_id"])
                page.get_by_text("Recent model comparisons").click()
                page.locator('.work-summary [data-action="job-details"]').click()
                comparisons = page.locator(".case-comparison")
                expect(comparisons).to_have_count(len(report["cases"]))
                expect(comparisons.first).to_have_attribute("open", "")
                image = comparisons.first.locator("img")
                image.scroll_into_view_if_needed()
                expect(image).not_to_have_js_property("naturalWidth", 0)
                expect(comparisons.first).to_contain_text(
                    f"{report['cases'][0]['candidate_dice']:.3f}"
                )
                page.screenshot(path=tmp_path / "results.png")
            finally:
                browser.close()
    finally:
        stack.stop_workspace()


def test_comparison_checks_held_out_data_before_starting(tmp_path, install_test_model):
    from PIL import Image
    from playwright.sync_api import expect, sync_playwright
    from test_model_splits import add_cases, setup, train

    stack = VideoStack(tmp_path, tmp_path)
    stack.start_workspace()
    try:
        with httpx.Client(base_url=stack.url, timeout=30) as http, sync_playwright() as playwright:
            client = Client(http=http)
            credentials = {"username": stack.username, "password": stack.password}
            client.post("/api/auth/setup", credentials)
            prefix = setup(client)
            project = prefix.rsplit("/", 1)[1]
            add_cases(client, http, prefix, 0, 5)
            baseline = install_test_model(stack.app.state.services, project, channels=3)

            def trained(name, percentage):
                learner = client.post(
                    prefix + "/learners",
                    {"name": name, "recipe": "pixel-gaussian", "label_ids": [0, 1]},
                )
                return train(client, prefix, learner, percentage)[0]["id"]

            full = trained("Spleen Specialist", 0)
            held = trained("Spleen with validation", 20)
            snapshots = client.get(prefix + "/snapshots")
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 940})
                assert page.request.post(stack.url + "/api/auth/login", data=credentials).ok
                page.goto(stack.url + f"/models?project={project}")
                page.locator('[data-action="model-tab"][data-id="evaluation"]').click()
                candidate = page.get_by_label("Model to evaluate", exact=True)
                other = page.get_by_label("Compare against", exact=True)
                compare = page.locator('[data-action="evaluate"]')
                status = page.locator("[data-comparison-check]")
                candidate.select_option(full)
                other.select_option(baseline)
                expect(status).to_contain_text("all 5 cases")
                expect(compare).to_be_disabled()
                page.screenshot(path=tmp_path / "no-holdout.png")
                for width in (768, 390, 320):
                    page.set_viewport_size({"width": width, "height": 840})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.set_viewport_size({"width": 1440, "height": 940})
                status.get_by_role("button", name="Import evaluation data").click()
                form = page.locator("#action-form")
                expect(form.locator('[name="split"]')).to_have_value("validation")
                expect(form.locator('[name="content"]')).to_have_value("labels")
                page.keyboard.press("Escape")
                candidate.select_option(held)
                expect(status).to_contain_text("1 held-out sample")
                expect(compare).to_be_enabled()
                other.select_option(full)
                expect(status).to_contain_text("overlap")
                expect(compare).to_be_disabled()
                other.select_option(baseline)
                expect(compare).to_be_enabled()
                assert client.get(prefix + "/snapshots") == snapshots

                # Import an independent source for the original pair and compare it in place.
                candidate.select_option(full)
                status.get_by_role("button", name="Import evaluation data").click()
                image, mask = tmp_path / "new.png", tmp_path / "new_mask.png"
                Image.fromarray(np.full((8, 8, 3), 90, dtype=np.uint8)).save(image)
                values = np.zeros((8, 8), dtype=np.uint8)
                values[2:6, 2:6] = 1
                Image.fromarray(values).save(mask)
                form.locator('[name="images"]').set_input_files(image)
                form.locator('[name="labels"]').set_input_files(mask)
                form.locator("[data-label-name]").fill("Spleen")
                form.locator('[name="set_name"]').fill("Independent cases")
                form.locator('[type="submit"]').click()
                expect(form).not_to_be_visible()
                expect(candidate).to_have_value(full)
                expect(other).to_have_value(baseline)
                expect(status).to_contain_text("1 held-out sample")
                expect(compare).to_be_enabled()
                with page.expect_response(lambda response: response.url.endswith("/evaluate")) as r:
                    compare.click()
                result = client.wait(r.value.json()["id"])
                evaluated = client.get("/api/evaluations/" + result["evaluation_id"])
                assert len(evaluated["validation_assets"]) == 1
                version = client.get(prefix + "/evaluation-set-versions")[0]
                assert evaluated["evaluation_version_id"] == version["id"]
            finally:
                browser.close()
    finally:
        stack.stop_workspace()
