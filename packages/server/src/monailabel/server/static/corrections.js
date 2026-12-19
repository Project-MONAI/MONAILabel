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

import { escapeHTML as esc } from "./ui.js";

export async function corrections({ api, state, modal, field }, table) {
  const pid = state.project.id;
  const data = await api("/projects/" + pid + "/corrections");
  if (state.project.id !== pid) return;
  const label = (id) =>
    esc(
      state.project.labels.find((l) => l.id === id)?.name ||
        "Archived structure",
    );
  const models = new Map(state.models.map((m) => [m.id, esc(m.name)]));
  const assets = new Map(state.assets.map((a) => [a.id, a]));
  const percent = (v) => (100 * v).toFixed(1) + "%";
  const score = (r) => r.changed / r.union;
  const rows = data.models.sort(
    (a, b) => a.label_id - b.label_id || score(a) - score(b),
  );
  const suggestions = [];
  for (const id of new Set(rows.map((r) => r.label_id))) {
    const list = rows.filter(
      (r) => r.label_id === id && r.cases >= 3 && models.has(r.model_id),
    );
    if (list.length > 1 && score(list[0]) < score(list[1]))
      suggestions.push(
        `<li>${label(id)} · Try ${models.get(list[0].model_id)} first. It had the lowest correction fraction among models with at least three cases each.</li>`,
      );
  }
  const priority = [];
  const groups = new Set();
  for (const entry of data.priorities) {
    const asset = assets.get(entry.asset_id);
    if (!asset || groups.has(asset.group_id)) continue;
    groups.add(asset.group_id);
    priority.push({ ...entry, asset });
  }
  const options = priority.length
    ? `<h3>Correction priorities</h3><p>One case per group, sorted by changed foreground fraction. Selection replaces the dataset selection. In Models, use Filter samples → Selected samples before training.</p>${table(
        ["Sample", "Structure", "Changed"],
        priority
          .slice(0, 10)
          .map(
            (r) =>
              `<tr><td>${esc(r.asset.name)}</td><td>${label(r.label_id)}</td><td>${percent(r.fraction)}</td></tr>`,
          ),
      )}${field("Cases to select", "limit", "number", `min="1" max="${priority.length}" value="${Math.min(priority.length, 10)}" required`)}`
    : "";
  modal(
    "Correction analytics",
    `<p>${data.cases} current accepted masks with correction records${data.edits || data.active_seconds ? ` · ${data.edits} reported edits · ${Math.round(data.active_seconds / 60)} reported active minutes` : ""}</p>
 <p>Excludes evaluation and validation groups. Edit counts and time are optional viewer reports. Changes compare the last applied single-model proposal against the inspected mask, divided by their foreground union. Case mix and prompts vary. Use held-out evaluation for accuracy.</p>` +
      (rows.length
        ? table(
            ["Structure", "Model", "Cases", "Changed"],
            rows.map(
              (r) =>
                `<tr><td>${label(r.label_id)}</td><td>${models.get(r.model_id) || "Archived model"}</td><td>${r.cases}</td><td>${percent(score(r))}</td></tr>`,
            ),
          )
        : "<p>Apply a model preview and review the submitted mask to see per-structure changes.</p>") +
      (suggestions.length
        ? `<h3>Model suggestions</h3><ul>${suggestions.join("")}</ul>`
        : "<p>Suggestions need at least two models with three cases each for the same structure.</p>") +
      options,
    async (form) => {
      if (!priority.length) return;
      state.selectedFiles = new Set(
        priority.slice(0, Number(form.get("limit"))).map((r) => r.asset.id),
      );
      state.page = "models";
    },
    priority.length ? "Select cases for training" : "Close",
  );
}
