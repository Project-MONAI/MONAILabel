/*
Copyright (c) MONAI Consortium
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

import { counted, groupName, escapeHTML as esc, badge } from "./ui.js";

function readinessHTML(report) {
  const rows = report.cases;
  const counts = ["train", "validation", "excluded"].map(
    (key) => rows.filter((row) => row.use === key).length,
  );
  const sampleCount = rows
    .filter((a) => a.use !== "excluded")
    .reduce((sum, a) => sum + a.samples, 0);
  return `<div class="card readiness-report">
    <strong>${report.ready ? "Ready for training" : "Action needed"}</strong>
    ${report.blocker ? `<p>${esc(report.blocker)}</p>` : ""}
    <p>${counted(counts[0], "training case")} in ${counted(report.training_groups, "group")} · ${counts[1]} held out in ${counted(report.validation_groups, "group")} · ${counts[2]} excluded</p>
    <details><summary>Review ${counted(rows.length, "case")} · ${counted(sampleCount, "sample")}</summary>
    <div class="table-wrap"><table class="compact-table"><thead><tr><th>Case / group</th><th>Use</th><th>Reason</th></tr></thead>
    <tbody>${rows.map((a) => `<tr><td>${esc(a.name)}<small>${esc(groupName(a.group_id))}</small></td><td>${badge(a.use)}</td><td>${esc(a.reason)}</td></tr>`).join("")}</tbody></table></div></details>
    <p class="muted">Preview only. Starting training checks the latest data again.</p></div>`;
}

export function bindReadiness(form, preview) {
  const target = form.querySelector("#training-preview");
  const check = form.querySelector("#check-training");
  let generation = 0;
  const clear = () => {
    generation++;
    target.replaceChildren();
    check.disabled = false;
  };
  const controller = new AbortController();
  for (const event of ["input", "change"])
    form.addEventListener(event, clear, { signal: controller.signal });
  form.addEventListener(
    "click",
    (event) => {
      if (event.target.closest("[data-training-clear]")) clear();
    },
    { signal: controller.signal },
  );
  form
    .closest("dialog")
    .addEventListener("close", () => controller.abort(), { once: true });
  check.onclick = async () => {
    const current = ++generation;
    check.disabled = true;
    target.textContent = "Checking annotations and evaluation groups…";
    try {
      const report = await preview(new FormData(form));
      if (generation === current) target.innerHTML = readinessHTML(report);
    } catch (error) {
      if (generation === current) target.textContent = error.message;
    } finally {
      if (generation === current) check.disabled = false;
    }
  };
}
