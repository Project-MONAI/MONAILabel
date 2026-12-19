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
export const jobName = (kind) =>
  ({
    annotation: "Annotation",
    annotate: "Annotation",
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
    select: "Case selection",
    second_read: "Second read",
    selection: "Case selection",
  })[kind] || kind.replaceAll("_", " ");
export const jobFinished = (job) =>
  ["succeeded", "failed", "cancelled", "interrupted"].includes(job.status);

export function agentOutcome(job) {
  if (!jobFinished(job)) return job.progress_message || "In progress";
  const result = job.result || {};
  if (job.kind === "batch_annotate") {
    const count = result.proposal_ids?.length || 0;
    const sent = result.annotation_ids?.length || 0;
    const failed = result.failed?.length || 0;
    return `${count} ${count === 1 ? "mask" : "masks"} generated · ${sent} sent to Reviews by this run${failed ? ` · ${failed} failed` : ""}`;
  }
  const n = result.items?.length || 0;
  return `${n} ${n === 1 ? "case" : "cases"} ${job.kind === "select" ? "ranked" : "compared"}`;
}

export const badge = (value) =>
  `<span class="badge ${escapeHTML(value)}">${escapeHTML(statusLabels[value] || value.replaceAll("_", " "))}</span>`;
export const button = (text, action, id = "", cls = "secondary") =>
  `<button type="button" class="${cls}" data-action="${action}" data-id="${escapeHTML(id)}">${actionLabel(text, actionIcons[action])}</button>`;
