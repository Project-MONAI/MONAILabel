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

import { actionIcons, actionLabel } from "./icons.js";
export const escapeHTML = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );

// The catalog returns a learner's checkpoints in creation order. The record
// version tracks edits to its settings and is unrelated to training order.
export function modelTitle(models, id) {
  const model = models.find((m) => m.id === id);
  if (!model)
    return id ? `Archived model · ${String(id).slice(0, 8)}` : "Unavailable";
  const versions = model.learner_id
    ? models.filter((m) => m.learner_id === model.learner_id)
    : [];
  const title =
    versions.length > 1
      ? `${model.name} · v${versions.indexOf(model) + 1}`
      : model.name;
  return models.some(
    (m) =>
      m.id !== id &&
      m.name === model.name &&
      (!model.learner_id || m.learner_id !== model.learner_id),
  )
    ? `${title} · ${id.slice(0, 8)}`
    : title;
}

export function annotationGuide(project) {
  const instructions = project?.instructions?.trim();
  const notes = (project?.labels || []).flatMap(({ id, name }) => {
    const note = project.structure_guide?.[id];
    return note
      ? [`<dt>${escapeHTML(name)}</dt><dd>${escapeHTML(note)}</dd>`]
      : [];
  });
  if (!instructions && !notes.length) return "";
  return `<details class="annotation-guide"><summary>Annotation guide</summary><div>${instructions ? `<p>${escapeHTML(instructions)}</p>` : ""}${notes.length ? `<dl>${notes.join("")}</dl>` : ""}</div></details>`;
}

const statusLabels = {
  unannotated: "Not submitted",
  pending: "Pending review",
  accepted: "Accepted",
  changes_requested: "Needs changes",
  pool: "Unassigned",
  train: "Training",
  validation: "Evaluation",
  succeeded: "Completed",
  failed: "Failed",
  cancelled: "Cancelled",
  interrupted: "Interrupted",
  queued: "Queued",
  running: "Running",
};
export const targetNames = (project, ids) =>
  project.labels
    .filter((label) => label.id && ids.includes(label.id))
    .map((label) => label.name)
    .join(", ");

// A trained model is one model with versions: the checkpoints of one training setup, in
// the order they were trained. Any other model is one entry with itself as its version.
// `models` may be some of the models of `all`, such as the ones a dialog can use: a
// version keeps the number it has among all the versions of its setup.
export function modelFamilies(models, all = models) {
  const families = new Map();
  for (const model of models) {
    const key = model.learner_id || model.id;
    if (!families.has(key))
      families.set(key, {
        key,
        versions: [],
        all: all.filter((item) => (item.learner_id || item.id) === key),
      });
    families.get(key).versions.push(model);
  }
  return [...families.values()];
}
// The name of a model without its version. One version is named as everywhere else.
export const familyName = (models, family) =>
  family.versions.length > 1
    ? family.versions.at(-1).name
    : modelTitle(models, family.versions[0].id);
// The version of a model among the versions of its training setup, as "v3".
export const versionName = (family, model) =>
  `v${family.all.indexOf(model) + 1}`;
// A day in a list of versions, where there is little room.
export const shortDay = (value) =>
  new Date(value).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
// A version in a viewer's Version menu: its number and the day it was trained.
export const versionDay = (family, model) =>
  [versionName(family, model), model.created_at && shortDay(model.created_at)]
    .filter(Boolean)
    .join(" · ");

// The colour of a label, as a small square. A name that is not a label yet and has no
// standard colour gets an empty one: its colour is given when a run adds the label.
export const labelDot = (color) =>
  /^#[0-9a-f]{6}$/i.test(color || "")
    ? `<svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="${color}"/></svg>`
    : '<svg class="label-dot unset" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="none"/></svg>';
// A label's name behind its colour, wherever labels are listed or chosen.
export const labelTag = (label) =>
  `<span class="label-tag">${labelDot(label.color)}${escapeHTML(label.name)}</span>`;
// The same for a name that may not be a label of the project yet.
export const nameTag = (name, color) => labelTag({ name, color });
export const labelTags = (project, ids) =>
  project.labels
    .filter((label) => label.id && ids.includes(label.id))
    .map(labelTag)
    .join("");
// Labels behind their colors as a list in a sentence: with commas, as names are listed.
export const labelList = (tags) =>
  `<span class="label-list">${tags.join(", ")}</span>`;
// A label known by its ID, under the name given where the project no longer has it.
export const labelTagOf = (project, id, name) => {
  const label = project.labels.find((item) => item.id === Number(id));
  return label ? labelTag(label) : escapeHTML(name ?? `Label ${id}`);
};
// The labels of a model card: one badge each.
export const labelBadges = (project, ids) =>
  project.labels
    .filter((label) => label.id && ids.includes(label.id))
    .map(
      (label) =>
        `<span class="badge">${labelDot(label.color)}${escapeHTML(label.name)}</span>`,
    )
    .join("");
// One label of a native menu. A menu cannot draw a colour beside each option, so the
// option carries it and `selectColors` shows the chosen one beside the menu.
export const labelOption = (label, selected = false) =>
  `<option value="${label.id}" data-color="${escapeHTML(label.color)}"${selected ? " selected" : ""}>${escapeHTML(label.name)}</option>`;
export function selectColors(root) {
  for (const select of root.querySelectorAll("select")) {
    if (
      !select.querySelector("option[data-color]") ||
      select.parentElement.classList.contains("label-select")
    )
      continue;
    const row = document.createElement("span");
    row.className = "label-select";
    const dot = document.createElement("span");
    dot.className = "select-dot";
    select.replaceWith(row);
    row.append(dot, select);
    // Nothing is shown for a choice that is no label, such as all of them.
    const show = () => {
      const color = select.selectedOptions[0]?.dataset.color;
      dot.innerHTML = color ? labelDot(color) : "";
      dot.hidden = !color;
    };
    select.addEventListener("change", show);
    show();
  }
}
export const jobName = (kind) =>
  ({
    annotation: "Annotation",
    annotate: "Annotation",
    annotate_area: "Area annotation",
    batch_annotate: "Batch segmentation",
    training: "Training",
    train: "Training",
    training_report: "Training evaluation",
    evaluation: "Evaluation",
    evaluate: "Evaluation",
    viewer: "Open viewer",
    dicom_import: "DICOM import",
    dataset_import: "Dataset import",
    dataset_export: "Dataset export",
    video_interactive: "Interactive video segmentation",
    bounding_box: "Bounding box",
    roi: "Region of interest",
    classification: "Cell classification",
    classify: "Cell classification",
    model_comparison: "Model comparison",
    label_compare: "Comparison on held-out cases",
    select: "Case selection",
    second_read: "Second read",
    mask_check: "Mask check",
    selection: "Case selection",
  })[kind] || kind.replaceAll("_", " ");
export const jobFinished = (job) =>
  ["succeeded", "failed", "cancelled", "interrupted"].includes(job.status);

// Whether a correction changed this slice. It did only once its case has a corrected
// mask: a check that stopped in the middle of a case changed none of it.
export const sliceCorrected = (check, item) =>
  Boolean(check?.correction?.proposal_id) &&
  ["corrected", "removed"].includes(item?.correction?.outcome);

// A count with its noun, so one of them never reads as "1 images".
export const counted = (count, noun) =>
  `${count} ${noun}${count === 1 ? "" : "s"}`;

// What a finished batch segmentation did, as the workspace and its job say it.
export function batchSegmented(result = {}) {
  const done = result.asset_ids?.length || 0;
  const pending = result.annotation_ids?.length || 0;
  const failed = result.failed?.length || 0;
  const total = result.selected_count;
  return {
    sentence: `Segmentation finished: ${done} of ${counted(total, "image")} segmented, ${pending} submitted to Reviews as pending, ${failed} failed.`,
    line: `${counted(done, "image")} segmented · ${counted(pending, "pending review")} · ${failed} failed`,
  };
}

// What a batch that stopped early had already sent to Reviews.
export const batchStopped = (result) =>
  `${counted(result?.annotation_ids?.length || 0, "annotation")} submitted before the batch stopped.`;

// What a finished import of a sample dataset brought in. A mask imported with a
// held-out evaluation case is an accepted reference, not work for a reviewer.
export function datasetImported(result) {
  const references = result.evaluation_annotation_ids?.length || 0;
  const pending = result.annotation_ids.length - references;
  if (result.evaluation_percentage != null) {
    const annotation = counted(result.annotation_asset_ids.length, "case");
    const evaluation = counted(result.evaluation_asset_ids.length, "case");
    return `Dataset import finished: ${annotation} for annotation, ${evaluation} for evaluation only${pending ? `, ${counted(pending, "reference mask")} pending review` : ""}, ${result.failed.length} failed.`;
  }
  return `Dataset import finished: ${counted(result.asset_ids.length, "case")} available, ${references ? `${counted(references, "evaluation reference")} ready, ` : ""}${counted(pending, "reference mask")} pending review, ${result.failed.length} failed.`;
}

// The name of the project a job ran in when another project, or none, is open.
export const ranElsewhere = (projects, open, origin) =>
  origin && origin !== open
    ? projects.find((project) => project.id === origin)?.name ||
      "Another project"
    : "";

// After a deletion the workspace opens another project; the notice says which.
export const deletedProject = (deleted, open) =>
  `Deleted project ${deleted}.` +
  (open ? ` ${open} is now open.` : " No project is open.");

export function agentOutcome(job) {
  if (!jobFinished(job)) return job.progress_message || "In progress";
  const result = job.result || {};
  if (job.kind === "batch_annotate") {
    const count = result.proposal_ids?.length || 0;
    const sent = result.annotation_ids?.length || 0;
    const failed = result.failed?.length || 0;
    // A first annotation shows slices to a hosted vision model: say how many left.
    const images =
      result.sent?.purpose === "first_annotation" ? result.sent.images : null;
    return `${count} ${count === 1 ? "mask" : "masks"} generated · ${sent} sent to Reviews by this run${failed ? ` · ${failed} failed` : ""}${images == null ? "" : ` · ${images} ${images === 1 ? "image" : "images"} sent to ${result.sent.model}`}`;
  }
  if (job.kind === "mask_check") {
    // A stopped check says how far it got, so partial advice is never read as complete.
    const planned = result.planned ?? job.request?.plan?.slices ?? 0;
    const checks = result.checks || [];
    const advice = checks.flatMap((check) => check.advice || []);
    const corrected = checks.flatMap((check) =>
      (check.advice || []).filter((item) => sliceCorrected(check, item)),
    ).length;
    // A slice that was corrected and passed its second check no longer needs correction.
    const flagged =
      advice.filter((item) => item.verdict === "needs_correction").length -
      corrected;
    // A slice without a judgement is one to look at, never one that passed.
    const open = advice.filter(
      (item) => !["needs_correction", "looks_right"].includes(item.verdict),
    ).length;
    const images = result.sent?.images || 0;
    return `${result.answered || 0} of ${planned} ${planned === 1 ? "slice" : "slices"} answered${corrected ? ` · ${corrected} corrected by ${result.correction?.model || "a local model"}` : ""} · ${flagged} ${flagged === 1 ? "needs" : "need"} correction${open ? ` · ${open} not judged` : ""} · ${images} ${images === 1 ? "image" : "images"} sent to ${result.sent?.model || job.request?.plan?.model || "the model"}`;
  }
  const n = result.items?.length || 0;
  return `${n} ${n === 1 ? "case" : "cases"} ${job.kind === "select" ? "ranked" : "compared"}`;
}

// What a finished mask check says about itself in one line.
export function checkNotice(job) {
  const kept = (job.result?.checks || []).filter(
    (check) => check.correction?.proposal_id,
  ).length;
  return `${agentOutcome(job)}. The advice is shown with each mask in My Work. ${kept ? `${kept === 1 ? "1 case has" : `${kept} cases have`} a corrected mask there, which nobody has approved.` : "It did not change or approve any mask."}`;
}

// Only known statuses and roles are styled; free text such as label names
// must not become CSS classes.
const badgeStyles = new Set([
  "pending",
  "changes_requested",
  "unannotated",
  "failed",
  "interrupted",
  "Inactive",
  "accepted",
  "succeeded",
  "Annotator",
  "running",
  "queued",
  "Manager",
  "Reviewer",
  "training",
]);
// The model answering in chat as the panel names it: the model, then where it runs.
const PROVIDERS = {
  local: "local",
  openai: "OpenAI",
  anthropic: "Anthropic",
  gemini: "Gemini",
  compatible: "custom endpoint",
};
export function assistantModel(coordinator) {
  const model = coordinator?.model;
  if (!model) return "";
  // A local model is a Hugging Face repository; its last part is the model's name.
  const name =
    coordinator.provider === "local" ? model.split("/").pop() : model;
  const place = PROVIDERS[coordinator.provider];
  return place ? `${name} · ${place}` : name;
}
export const badge = (value) =>
  `<span class="badge${badgeStyles.has(value) ? ` ${value}` : ""}">${escapeHTML(statusLabels[value] || value.replaceAll("_", " "))}</span>`;
export const button = (text, action, id = "", cls = "secondary") =>
  `<button type="button" class="${cls}" data-action="${action}" data-id="${escapeHTML(id)}">${actionLabel(text, actionIcons[action])}</button>`;
// A name that opens the Agents page on one agent of the project. `key` is the agent as
// the page's address names it, for example "label-1" or "prepare".
export const agentLink = (key, text) =>
  `<button type="button" class="link-button agent-open" data-action="agents-open" data-id="${escapeHTML(key)}">${escapeHTML(text)}</button>`;

// Proxies and crashed requests answer with HTML or plain text. Keep the status
// readable instead of surfacing a JSON syntax error.
export async function responseJSON(response) {
  try {
    return await response.json();
  } catch {
    return response.ok
      ? null
      : { detail: `Server returned HTTP ${response.status}.` };
  }
}
// The patient, slide or procedure group of a sample, as a person named it. A file
// imported without one is a group of its own, which the server names after the
// stored image: that key is no name to show.
export const groupName = (id) =>
  String(id ?? "").startsWith("image:") ? "" : String(id ?? "");

// A refused form value arrives as {loc, msg}: name the field and give the reason.
function fieldProblem(item) {
  if (typeof item?.msg !== "string" || !item.msg) return null;
  const place = (Array.isArray(item.loc) ? item.loc : [])
    .filter((part, i) => !(i === 0 && ["body", "query", "path"].includes(part)))
    .map((part) =>
      typeof part === "number" ? part + 1 : String(part).replaceAll("_", " "),
    )
    .join(" ");
  const reason = item.msg.replace(/^Value error, /, "");
  const sentence = /[.!?]$/.test(reason) ? reason : `${reason}.`;
  return place
    ? `${place[0].toUpperCase()}${place.slice(1)}: ${sentence}`
    : sentence;
}
export function errorDetail(result, status) {
  const detail = result?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length) {
    const problems = detail.map(fieldProblem);
    if (problems.every(Boolean)) return problems.join(" ");
  }
  return detail ? JSON.stringify(detail) : `Server returned HTTP ${status}.`;
}
// Another tab signed in as someone else: this page shows the wrong account.
export const accountChanged = (status, detail) =>
  status === 409 &&
  typeof detail === "string" &&
  detail.startsWith("Account changed");

// A job outlives a dropped connection. Retry failed status reads with backoff
// before giving up; an answer from the server (signed out, job removed) is final.
export async function pollJob(
  read,
  update,
  wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
) {
  for (let failures = 0; ;) {
    await wait(Math.min(700 * 2 ** failures, 10000));
    let job;
    try {
      job = await read();
    } catch (error) {
      if (error.status < 500 || ++failures > 5) throw error;
      continue;
    }
    failures = 0;
    update(job);
    if (jobFinished(job)) return job;
  }
}

// Name each <details> by its card, class and summary so that its open state
// can be carried across a re-render of the page.
export function detailsState(root) {
  const seen = new Map();
  return [...root.querySelectorAll("details")].map((node) => {
    const card = node.closest("[data-model-id], [data-learner-id]");
    const name = [
      // A card that shows one version of a model at a time keeps its parts open
      // while another version is chosen.
      card?.dataset.modelFamily ||
        card?.dataset.modelId ||
        card?.dataset.learnerId ||
        "",
      node.className,
      node.querySelector("summary")?.textContent.trim() || "",
    ].join("|");
    const count = seen.get(name) || 0;
    seen.set(name, count + 1);
    return [`${name}|${count}`, node];
  });
}

// Claim a key while its action runs; false means it is already running.
export function begin(running, key) {
  if (running.has(key)) return false;
  running.add(key);
  return true;
}

// Typing in the page defers automatic updates. A focused checkbox or list
// defers them only briefly after its last use, so the page does not freeze.
export function editing(element, idle, grace = 8000) {
  const control = element?.closest?.(
    "#content input, #content select, #content textarea",
  );
  if (!control) return false;
  return control.matches("select, input[type=checkbox], input[type=radio]")
    ? idle < grace
    : true;
}

// Requests name the account a page was opened by, so the server can refuse a
// write after another account signs in on this browser.
export const accountHeaders = (account, body) => ({
  ...(account ? { "X-Workspace-User": account } : {}),
  ...(body ? { "Content-Type": "application/json" } : {}),
});
