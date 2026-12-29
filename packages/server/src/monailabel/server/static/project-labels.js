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

// The labels of a project, as the overview lists them. Nobody sets labels up: a project
// has a label once a run named it or data with masks of it was imported. What people do
// with a label is look it up and adjust how it is drawn and how it is annotated, so each
// has one dialog for its color and its guidance. A label keeps its name and ID once it
// exists, because saved masks refer to them.
import { counted, escapeHTML as esc, labelDot } from "./ui.js";

const foreground = (project) => project.labels.filter((label) => label.id);
// As many as the card shows before it is asked for all of them.
export const SHOWN = 8;

export function labelsCard(state) {
  const project = state.project;
  const labels = foreground(project);
  if (!labels.length) return "";
  const manager = state.roles.includes("manager");
  const use = new Map((state.labelUse || []).map((u) => [u.label_id, u]));
  const all = state.allLabels === project.id;
  const row = (label) => {
    const found = use.get(label.id);
    const cases = !found
      ? ""
      : found.cases
        ? `<strong>${found.accepted}</strong> of ${counted(found.cases, "case")} accepted`
        : '<span class="muted">No masks yet</span>';
    const note = project.structure_guide?.[label.id];
    return `<tr><th scope="row"><span class="label-tag">${labelDot(label.color)}${esc(label.name)}</span></th>
      <td>${cases}</td>
      <td data-th="Guidance" class="label-note">${note ? esc(note) : '<span class="muted">None</span>'}</td>
      ${manager ? `<td class="label-edit"><button type="button" class="secondary" data-action="edit-label" data-id="${label.id}" aria-label="Edit ${esc(label.name)}">Edit</button></td>` : ""}</tr>`;
  };
  const more = labels.length > SHOWN;
  return `<section class="card labels-card"><div class="section-heading"><h2>Labels</h2></div>
    <table class="label-table"><thead><tr><th scope="col">Label</th><th scope="col">Cases</th><th scope="col">Guidance</th>${manager ? '<th scope="col"><span class="sr-only">Edit</span></th>' : ""}</tr></thead>
    <tbody>${(all ? labels : labels.slice(0, SHOWN)).map(row).join("")}</tbody></table>
    ${more ? `<button type="button" class="link-button" data-action="all-labels">${all ? "Show fewer" : `Show all ${labels.length}`}</button>` : ""}
    <p class="muted">A project gets a label when masks of it are generated, when New label is started for it and when data with masks of it is imported.</p></section>`;
}

// One label's dialog: how it is drawn and how it is annotated.
export function labelDialog(state, label) {
  return `<label class="label-color"><span>Color</span><input type="color" name="color" value="${esc(label.color.toLowerCase())}"></label>
    <p class="muted">Every viewer draws the label in this color.</p>
    <label class="checkbox-row"><input type="checkbox" name="standard-color">Use the standard color again</label>
    <label>Guidance for annotators (optional)<textarea name="guide" rows="4" maxlength="1000">${esc(state.project.structure_guide?.[label.id])}</textarea></label>
    <p class="muted">Describe what to include, what to exclude and when to ask for review. Viewers show this note in the annotation guide.</p>`;
}

// What the dialog asks for beyond what the label already has.
export function labelChanges(project, label, form) {
  const standard = form.get("standard-color") !== null;
  const chosen = String(form.get("color") || "").toLowerCase();
  const note = String(form.get("guide") || "").trim();
  const guide = { ...(project.structure_guide || {}) };
  if (note) guide[label.id] = note;
  else delete guide[label.id];
  return {
    // No color means the standard one.
    color: standard
      ? null
      : chosen && chosen !== label.color.toLowerCase()
        ? chosen
        : undefined,
    guide: note === (project.structure_guide?.[label.id] || "") ? null : guide,
  };
}

// Each write is checked against the version the one before it returned, so that a
// dialog refused halfway can be corrected and saved again.
export async function saveLabel(api, project, label, at, changes) {
  const path = `/projects/${project.id}`;
  const write = async (suffix, body) => {
    const saved = await api(path + suffix, "PATCH", {
      ...body,
      base_version: at.version,
    });
    at.version = saved.version;
  };
  if (changes.guide)
    await write("", {
      name: project.name,
      instructions: project.instructions,
      structure_guide: changes.guide,
    });
  if (changes.color !== undefined)
    await write("/label-colors", {
      targets: [label.name],
      color: changes.color,
    });
}
