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

import { videoButtons } from "./videos.js";
import { viewerMode } from "./viewer-launch.js";
import { accountRows } from "./accounts.js";
import { workerRows, WORKERS_NOTE } from "./workers.js";
import { icon, paginationButton } from "./icons.js";
import {
  DIFFERENT_REVIEWER,
  mayReview,
  ownSubmission,
  reviewDecisionControl,
} from "./review-controls.js";
import { reviewItems, reviewSummary } from "./review-items.js";
// Compact project lists. Page/search/filter state stays with the application controller.
import {
  escapeHTML as esc,
  agentOutcome,
  badge,
  button,
  counted,
  jobName,
  jobFinished,
} from "./ui.js";

const PAGE_SIZES = { datasets: 10, review: 10, activity: 10 };
const matches = (value, query) =>
  value.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase());
export function pageSlice(items, state, key) {
  const pageSize = PAGE_SIZES[key];
  const count = Math.max(1, Math.ceil(items.length / pageSize));
  state.pages[key] =
    state.pages[key] === "last"
      ? count
      : Math.max(1, Math.min(state.pages[key], count));
  return items.slice(
    (state.pages[key] - 1) * pageSize,
    state.pages[key] * pageSize,
  );
}
function pagination(items, state, key) {
  const pageSize = PAGE_SIZES[key];
  const page = state.pages[key];
  const pages = Math.max(1, Math.ceil(items.length / pageSize));
  if (pages === 1)
    return `<div class="pagination" role="status">${items.length ? `1–${items.length} of ${items.length}` : "0 results"}</div>`;
  return `<div class="pagination"><span>${items.length ? `${(page - 1) * pageSize + 1}–${Math.min(page * pageSize, items.length)} of ${items.length}` : "0 results"}</span><div>${paginationButton("left", `data-action="page" data-id="${page - 1}" ${page === 1 ? "disabled" : ""}`)}<span>Page ${page} of ${pages}</span>${paginationButton("right", `data-action="page" data-id="${page + 1}" ${page === pages ? "disabled" : ""}`)}</div></div>`;
}
function filters(state, key, options, value, hint) {
  return `<div class="list-filters"><label class="search-field">${icon("search")}<span class="sr-only">Search ${key}</span><input type="search" data-search="${key}" placeholder="${hint}" value="${esc(state.searches[key])}"></label><label><span class="sr-only">Filter ${key}</span><select id="${key === "datasets" ? "dataset" : key}-filter" aria-label="Filter ${key}">${options.map(([id, label]) => `<option value="${esc(id)}" ${value === id ? "selected" : ""}>${esc(label)}</option>`).join("")}</select></label></div>`;
}
const table = (headings, rows) =>
  `<div class="table-wrap"><table class="compact-table"><thead><tr>${headings.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
const empty = (text, reset = false) =>
  `<div class="empty">${icon(reset ? "search" : "layers")}<p>${text}</p>${reset ? button("Reset filters", "reset-filters") : ""}</div>`;
export const samples = (state) =>
  [...state.assets, ...(state.videos || [])].sort((a, b) =>
    (a.created_at || "").localeCompare(b.created_at || ""),
  );
export const sampleType = (a) =>
  a.slide
    ? "Whole slide"
    : { image2d: "Image", volume3d: "Volume", video: "Video" }[a.kind] ||
      "Image";
// Readings, label map import and pinned locations work on a complete image.
// The server refuses them for a whole slide, which has work for its regions only.
export const wholeImageWork = (a) => a.kind !== "video" && !a.slide;
export const SLIDE_WORK =
  "A whole slide is annotated, submitted and reviewed one region at a time in QuPath. Independent readings, label map import and pinned locations need a complete image and are not available for it.";
// A whole slide has no annotation of its own: its submitted regions are reviewed.
export const submitted = (state, a) =>
  Boolean(a?.annotation_id || (a?.slide && state.unitsByAsset?.has(a.id)));
export const sampleDimensions = (a) =>
  a.kind === "video"
    ? `${a.width} × ${a.height} · ${counted(a.frames, "frame")} · ${a.duration.toFixed(2)} s`
    : a.spatial_shape.join(" × ");
export const sampleUse = (a) =>
  a.split === "validation" ? "Evaluation only" : "Annotation & training";
// A reviewer without annotation access can open a sample only once it has a
// submitted annotation to review.
export const viewerButtons = (state, a) =>
  a.kind === "video"
    ? videoButtons(state, a)
    : viewerMode(state.roles, "annotation", submitted(state, a))
      ? `<div class="row-actions viewer-actions">${button(a.kind === "volume3d" ? "Slicer" : "QuPath", "viewer", a.id)}${a.kind === "volume3d" ? button("OHIF", "ohif", a.id) : ""}</div>`
      : "";
export function reviewButtons(state, a) {
  if (a.unit_id) return button("Inspect", "review-unit", a.unit_id);
  if (a.kind !== "video") return viewerButtons(state, a);
  if (!mayReview(state)) return "";
  return state.videoCapabilities?.cvat
    ? button("Inspect in CVAT", "video-inspect", a.id)
    : '<span class="muted">CVAT unavailable</span>';
}
const sampleActions = (asset) =>
  `<button class="sample-actions" data-action="sample-details" data-id="${esc(asset.id)}" type="button" title="Sample actions" aria-haspopup="dialog" aria-label="Actions for ${esc(asset.name)}"><span aria-hidden="true">⋯</span></button>`;
// Bulk actions include selections from other pages and filters. Show the scope
// beside the action, even when nothing on this page is checked.
function selectionSummary(state, list, rows, matching, total) {
  const files = list === "datasets";
  const selected = files ? state.selectedFiles : state.selectedReviews;
  if (!selected?.size) {
    const count = counted(total, files ? "sample" : "review");
    return `<span role="status">${matching === total ? count : `${matching} of ${count}`}</span>`;
  }
  const key = files ? "id" : "annotation_id";
  const outside =
    selected.size - rows.filter((row) => selected.has(row[key])).length;
  const filter = files ? state.datasetFilter : state.reviewFilter;
  const show =
    outside && (filter !== "selected" || state.searches[list].trim());
  return (
    `<span role="status">${selected.size} selected${outside ? `<strong class="outside-selection">${outside} outside this page</strong>` : ""}</span>` +
    (show ? button("Show selected", "show-selected") : "")
  );
}
export function visibleAssets(state, statusOf) {
  return samples(state).filter(
    (a) =>
      matches(`${a.name} ${a.group_id}`, state.searches.datasets) &&
      (state.datasetFilter === "all" ||
        (state.datasetFilter === "selected" && state.selectedFiles.has(a.id)) ||
        a.split === state.datasetFilter ||
        (state.datasetFilter === "shared" && a.split !== "validation") ||
        statusOf(a) === state.datasetFilter ||
        state.datasetFilter === `kind:${a.kind}` ||
        (state.datasetFilter.startsWith("set:") &&
          state.evaluationSets
            .find((s) => s.id === state.datasetFilter.slice(4))
            ?.member_groups.includes(a.group_id))),
  );
}
export function datasets(state, manage, statusOf) {
  const all = samples(state);
  const items = visibleAssets(state, statusOf);
  const rows = pageSlice(items, state, "datasets");
  const options = [
    ["all", "All samples"],
    ["shared", "Annotation & training"],
    ["validation", "Evaluation only"],
    ["unannotated", "Not submitted"],
    ["pending", "Pending review"],
    ["accepted", "Accepted"],
    ["changes_requested", "Needs changes"],
    ["kind:image2d", "Images"],
    ["kind:volume3d", "Volumes"],
    ["kind:video", "Videos"],
  ];
  options.push(
    ...state.evaluationSets
      .filter((s) => !s.archived || state.datasetFilter === `set:${s.id}`)
      .map((s) => [`set:${s.id}`, s.name]),
  );
  const selected = state.selectedFiles.size;
  if (selected) options.splice(1, 0, ["selected", `Selected (${selected})`]);
  return (
    `${manage ? `<div class="toolbar import-tools">${button("Import files", "dataset", "", "primary")}${button("Import video", "video-import")}${button("Import from DICOM server", "dicom")}${button("Sample datasets", "dataset-template")}</div>` : ""}` +
    filters(
      state,
      "datasets",
      options,
      state.datasetFilter,
      "Search samples, patients, slides or procedures",
    ) +
    (all.length
      ? `<div class="selection-bar">${selectionSummary(state, "datasets", rows, items.length, all.length)}${selected ? button("Clear selection", "clear-selection") : ""}${items.length > PAGE_SIZES.datasets && state.datasetFilter !== "selected" ? button(`Select all ${items.length} matching`, "select-filtered") : ""}${selected ? button("Export selected", "export-dataset") : ""}${selected && manage ? button("Assign work", "work-assign") : ""}${selected && manage ? button("Delete selected files", "delete-files", "", "danger") : ""}</div>`
      : "") +
    (rows.length
      ? table(
          [
            '<input type="checkbox" id="select-all-files" aria-label="Select files on this page">',
            "Sample",
            "Status",
            "Actions",
          ],
          rows.map(
            (a) =>
              `<tr class="${a.id === state.context.asset_id ? "row-selected" : ""}"><td class="check-cell"><input type="checkbox" data-file-selection="${a.id}" aria-label="Select ${esc(a.name)}" ${state.selectedFiles.has(a.id) ? "checked" : ""}></td><td class="sample-cell">${button(esc(a.name), a.kind === "video" ? "sample-details" : "select", a.id, "link-button")}<small>${esc(sampleType(a))} · ${esc(sampleDimensions(a))} · Revision ${a.revision}</small></td><td>${badge(statusOf(a))}<small class="sample-use">${esc(sampleUse(a))}</small></td><td><div class="row-actions">${viewerButtons(state, a)}${sampleActions(a)}</div></td></tr>`,
          ),
        )
      : empty(
          all.length
            ? "No samples match these filters."
            : "Import files to add your first sample.",
          !!all.length,
        )) +
    pagination(items, state, "datasets")
  );
}
export function visibleReviews(
  state,
  statusOf,
  submitted = reviewItems(state),
) {
  return submitted.filter(
    (a) =>
      (state.reviewFilter === "all" ||
        (state.reviewFilter === "selected" &&
          state.selectedReviews.has(a.annotation_id)) ||
        statusOf(a) === state.reviewFilter) &&
      matches(`${a.name} ${a.group_id}`, state.searches.review),
  );
}
export function reviewQueue(state, statusOf, latestDecision) {
  const canReview = mayReview(state);
  const selected = state.selectedReviews || new Set();
  const submitted = reviewItems(state);
  const items = visibleReviews(state, statusOf, submitted);
  const counts = {
    pending: 0,
    accepted: 0,
    changes_requested: 0,
    all: submitted.length,
  };
  for (const a of submitted) counts[statusOf(a)]++;
  const rows = pageSlice(items, state, "review");
  const options = [
    ["pending", "Pending review"],
    ["accepted", "Accepted"],
    ["changes_requested", "Needs changes"],
    ["all", "All reviews"],
  ].map(([id, label]) => [id, `${label} (${counts[id]})`]);
  if (selected.size) options.push(["selected", `Selected (${selected.size})`]);
  return (
    `<p class="muted">${canReview ? "Inspect annotations in a viewer, then select rows to record a decision." : "Open submitted annotations to inspect them in a viewer."}${canReview && state.project?.different_reviewer_required ? " This project requires a different reviewer: revisions you submitted are left for someone else." : ""}</p>` +
    filters(
      state,
      "review",
      options,
      state.reviewFilter,
      "Search review samples",
    ) +
    (canReview && (items.length || selected.size)
      ? `<div class="selection-bar">${selectionSummary(state, "review", rows, items.length, submitted.length)}${selected.size ? reviewDecisionControl() + button("Clear selection", "clear-review-selection") : ""}${items.length > PAGE_SIZES.review && state.reviewFilter !== "selected" ? button(`Select all ${items.length} matching`, "select-filtered-reviews") : ""}</div>`
      : "") +
    (rows.length
      ? table(
          [
            ...(canReview
              ? [
                  '<input type="checkbox" id="select-page-reviews" aria-label="Select reviews on this page">',
                ]
              : []),
            "Sample",
            "Review",
            "Actions",
          ],
          rows.map(
            (a) =>
              `<tr>${canReview ? `<td class="check-cell">${`<input type="checkbox" data-review-selection="${a.annotation_id}" aria-label="Select ${esc(a.name)}" ${ownSubmission(state, a) ? `disabled title="${DIFFERENT_REVIEWER}"` : selected.has(a.annotation_id) ? "checked" : ""}>`}</td>` : ""}<td class="sample-cell">${esc(a.source_name || a.name)}<small>${a.unit_id ? esc(a.scope.kind === "region" ? `Region ${a.scope.region.x}, ${a.scope.region.y} · ${a.scope.region.width} × ${a.scope.region.height}` : `Frames ${a.scope.start}–${a.scope.stop - 1}`) + " · " : ""}Revision ${a.revision}</small>${a.unit_id ? `<small>${esc(reviewSummary(state, { id: a.source_id }, latestDecision))}</small>` : ""}</td><td>${badge(statusOf(a))}${canReview && ownSubmission(state, a) ? `<small>${DIFFERENT_REVIEWER}</small>` : ""}${latestDecision(a)?.comment ? `<p class="cell-note" title="${esc(latestDecision(a).comment)}">${esc(latestDecision(a).comment)}</p>` : ""}</td><td><div class="row-actions">${!a.unit_id && a.kind !== "video" ? button("Check mask", "quality-mask", a.annotation_id) : ""}${reviewButtons(state, a)}</div></td></tr>`,
          ),
        )
      : empty(
          submitted.length
            ? "No annotations match this review filter."
            : "Submitted annotations will appear here for review.",
          !!submitted.length,
        )) +
    pagination(items, state, "review")
  );
}
export function activity(state) {
  const canCancel = (job) =>
    state.roles.includes("manager") ||
    state.cancellableAnnotationJobs.includes(job.kind) ||
    // Whoever started a model comparison may stop it, whatever their role.
    (job.kind === "model_comparison" &&
      !!state.user?.id &&
      job.request?.user_id === state.user.id);
  const items = [...state.jobs]
    .reverse()
    .filter(
      (j) =>
        (state.activityFilter === "all" ||
          (state.activityFilter === "active"
            ? !jobFinished(j)
            : state.activityFilter === "errors"
              ? ["failed", "interrupted"].includes(j.status)
              : j.status === state.activityFilter)) &&
        matches(
          `${jobName(j.kind)} ${j.error || ""} ${j.progress_message || ""}`,
          state.searches.activity,
        ),
    );
  const rows = pageSlice(items, state, "activity");
  const active = state.jobs.filter((j) => !jobFinished(j)).length;
  const summary = (j) =>
    esc(
      j.error || (j.request?.plan ? agentOutcome(j) : j.progress_message || ""),
    );
  return (
    `<div class="section-heading"><p class="muted">${active} active · ${state.jobs.length} total · Updates automatically</p></div>` +
    filters(
      state,
      "activity",
      [
        ["all", "All activity"],
        ["active", "In progress"],
        ["succeeded", "Completed"],
        ["errors", "Failed or interrupted"],
        ["cancelled", "Cancelled"],
      ],
      state.activityFilter,
      "Search activity",
    ) +
    (rows.length
      ? table(
          ["Task", "Status", "Started", "Actions"],
          rows.map(
            (j) =>
              `<tr><td class="task-cell"><strong>${esc(jobName(j.kind))}</strong><p class="cell-note" title="${summary(j)}">${summary(j)}</p></td><td>${badge(j.status)}${!jobFinished(j) ? `<progress value="${j.progress}" max="1" aria-label="${esc(jobName(j.kind))} progress"></progress><small>${Math.round(j.progress * 100)}%</small>` : ""}</td><td class="date-cell">${esc(new Date(j.created_at).toLocaleDateString())}<small>${esc(new Date(j.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }))}</small></td><td><div class="row-actions">${button(["train", "evaluate", "training_report", "batch_annotate"].includes(j.kind) ? (jobFinished(j) ? "Results" : "View logs") : "Details", "job-details", j.id)}${canCancel(j) && !jobFinished(j) ? button("Cancel", "cancel", j.id) : ""}</div></td></tr>`,
          ),
        )
      : empty(
          state.jobs.length
            ? "No activity matches these filters."
            : "Annotation, training and viewer tasks will appear here.",
          !!state.jobs.length,
        )) +
    pagination(items, state, "activity")
  );
}
// Administrators manage every account on the server here, with or without a
// project. Project roles above grant access to one project.
function accounts(state) {
  if (!state.user.is_admin) return "";
  const rows = accountRows(state);
  const workers = workerRows(state);
  return (
    `<div class="section-heading accounts-heading"><h2>Accounts</h2><div class="toolbar">${button("Create user", "user")}</div></div><p class="muted">Every account on this server. Change your own password under Account in the sidebar.</p>` +
    (rows.length
      ? table(["Account", "Status", "Actions"], rows)
      : empty("Loading accounts…")) +
    `<div class="section-heading accounts-heading"><h2>Training workers</h2><div class="toolbar">${workers.length ? button("Refresh", "worker-refresh") : ""}${button("Add worker", "worker")}</div></div><p class="muted">${WORKERS_NOTE}</p>` +
    (workers.length
      ? table(["Worker", "Status", "Can train", "Now", "Actions"], workers)
      : "")
  );
}
export function team(state, manage) {
  if (!state.project) return accounts(state);
  return (
    `<div class="section-heading"><p class="muted">Your access: ${esc(state.roles.map((r) => r[0].toUpperCase() + r.slice(1)).join(", "))}</p><div class="toolbar">${manage ? button("Assign roles", "member", "", "primary") : ""}</div></div>` +
    (manage
      ? state.members.length
        ? table(
            ["Member", "Roles", "Actions"],
            state.members.map(
              (m) =>
                `<tr><td><span class="member-initial" aria-hidden="true">${esc(Array.from(m.username)[0]?.toUpperCase())}</span><strong>${esc(m.username)}</strong>${m.active === false ? ` ${badge("Inactive")}` : ""}</td><td>${m.roles.map((r) => badge(r[0].toUpperCase() + r.slice(1))).join(" ")}</td><td><div class="row-actions">${button("Edit roles", "member", m.user_id)}${m.is_admin || m.user_id === state.user.id ? "" : button("Remove access", "remove-member", m.id, "danger")}</div></td></tr>`,
            ),
          )
        : empty(
            "No project members assigned. Administrators already have access.",
          )
      : "") +
    `<details class="card" ${manage && state.members.length ? "" : "open"}><summary>About project roles</summary><dl class="details-list"><dt>Manager</dt><dd>Manage data, models, team and training. Annotate and review.</dd><dt>Annotator</dt><dd>Generate, edit and submit annotations.</dd><dt>Reviewer</dt><dd>Review in the viewer, accept corrections or request changes.</dd></dl><p class="muted">Administrators have access to every project and can add DICOM servers and custom model endpoints. ${state.project.different_reviewer_required ? "This project requires a different reviewer: nobody, including managers and administrators, can review a revision they submitted." : "Managers may review their own work."}${manage ? " Change this under Edit project." : ""}</p></details>` +
    accounts(state)
  );
}
