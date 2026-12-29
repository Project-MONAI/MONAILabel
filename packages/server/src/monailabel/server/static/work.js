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

import {
  rankedCases,
  generatedMasks,
  maskQueue,
  shapeFlags,
} from "./agents.js";
import { evaluationJob, evaluationMean, readingOf } from "./model-library.js";
import { home } from "./overview.js";
import { fromNewLabel } from "./label-agent.js";
import {
  annotationGuide,
  badge,
  button,
  counted,
  escapeHTML as esc,
  groupName,
  labelTagOf,
  modelTitle,
} from "./ui.js";
import {
  reviewButtons,
  samples,
  viewerButtons,
} from "./workspace-lists.js";
import { collaboration, caseAction } from "./annotation-work.js";
import { corrections } from "./corrections.js";
import { pendingReviews, reviewItems } from "./review-items.js";
import { DIFFERENT_REVIEWER, ownSubmission } from "./review-controls.js";

const assigned = (state, task, id) =>
  state.assignments.find((a) => a.task === task && a.asset_id === id);
const mine = (state, item) =>
  !state.roles.includes("manager") ||
  state.members.some(
    (m) => m.id === item.membership_id && m.user_id === state.user.id,
  );

function pendingWork(
  state,
  statusOf,
  reviews = pendingReviews(state, statusOf),
) {
  if (!state.assignments.length) return [];
  const byId = new Map(samples(state).map((a) => [a.id, a]));
  const pending = new Map();
  for (const unit of reviews) {
    const key = unit.source_id || unit.id;
    if (!pending.has(key)) pending.set(key, []);
    pending.get(key).push(unit);
  }
  return state.assignments.flatMap((item) => {
    const a = byId.get(item.asset_id);
    if (!a || state.pairs?.some((p) => p.asset_id === a.id)) return [];
    // A review the account may not decide is not ready for it; the Reviews
    // page still lists it with the reason.
    if (item.task === "review")
      return (pending.get(a.id) || [])
        .filter((asset) => !ownSubmission(state, asset))
        .map((asset) => ({ item, asset }));
    return ["unannotated", "changes_requested"].includes(statusOf(a))
      ? [{ item, asset: a }]
      : [];
  });
}

// An assignment with a generated mask opens from its mask row, which loads the prediction.
function readyForMe(state, pending, masks = generatedMasks(state)) {
  const queued = new Set(masks.map((m) => m.asset.id));
  return pending.filter(
    ({ item, asset }) => mine(state, item) && !queued.has(asset.id),
  );
}

// "Ready for me" in the order it is worked through. A viewer's next sample follows
// the same rule on the server (work_queue.py); a test compares the two.
export const workQueue = (state, statusOf) =>
  readyForMe(state, pendingWork(state, statusOf));

// What the reviewer wrote when a case came back. The annotator reads it here: a
// viewer opened to annotate shows nothing of review.
export function reviewerNote(state, asset, status) {
  const comment =
    status === "changes_requested" &&
    state.decisionsByAnnotation?.get(asset.annotation_id)?.comment?.trim();
  return comment
    ? `<p class="reviewer-note"><strong>Reviewer:</strong> ${esc(comment)}</p>`
    : "";
}

const rowTable = (labels, rows) =>
  `<div class="table-wrap"><table class="compact-table"><thead><tr>${labels.map((s) => `<th scope="col">${s}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;

// What Check mask shows for one saved mask. The two checks are named apart: a label in
// one piece in the whole image can be several regions on one slice. The slice-by-slice
// part is what My Work showed for the mask when it was generated.
export function maskReport(state, name, q, open = false) {
  const whole = q.structures.flatMap((s) => s.flags);
  const { flags, found, more } = shapeFlags(state, q.slices || []);
  return `<details ${whole.length || found || open ? "open" : ""}><summary>${esc(name)} · revision ${q.revision} · Whole image: ${counted(whole.length, "flag")} · Slice by slice: ${counted(found, "shape flag")}</summary><h3>Whole image</h3>${rowTable(
    ["Label", "Pixels / voxels", "Checks"],
    q.structures.map(
      (s) =>
        `<tr><td>${labelTagOf(state.project, s.label_id, s.name)}</td><td>${s.count.toLocaleString()} · ${(100 * s.fraction).toFixed(2)}%<small>${counted(s.components, "component")}</small></td><td>${esc(s.flags.join(" · ") || "No flags")}</td></tr>`,
    ),
  )}<h3>Slice by slice</h3><div class="mask-flags">${found ? `<p>${counted(found, "shape flag")}</p>${flags.map((f) => `<p>${f}</p>`).join("")}${more}` : "<p>No shape flags</p>"}</div></details>`;
}

export function dashboard(state, statusOf) {
  const all = samples(state);
  if (!state.project || !all.length) return home(state, [], 0, []);
  const byStatus = new Map(all.map((a) => [a.id, statusOf(a)]));
  const pending = pendingWork(state, (a) => byStatus.get(a.id) || statusOf(a));
  const count = readyForMe(state, pending).length;
  const statuses = ["accepted", "pending", "changes_requested", "unannotated"];
  const groups = statuses.map(
    (key) => all.filter((a) => byStatus.get(a.id) === key).length,
  );
  const members = state.members.filter((m) =>
    state.assignments.some((a) => a.membership_id === m.id),
  );
  const teamRow = (m) => {
    const assigned = state.assignments.filter((a) => a.membership_id === m.id);
    const progress = (task, complete) => {
      const cases = assigned.filter((a) => a.task === task);
      const done = cases.filter((a) =>
        complete.includes(byStatus.get(a.asset_id)),
      );
      return cases.length ? `${done.length} of ${cases.length}` : "—";
    };
    const ready = pending.filter(
      ({ item }) => item.membership_id === m.id,
    ).length;
    return `<tr><td>${esc(m.username)}</td><td>${progress("annotate", ["pending", "accepted"])}</td><td>${progress("review", ["accepted"])}</td><td>${ready}</td></tr>`;
  };
  const evaluations = state.evaluations.slice(-4).reverse();
  const comparison = (e) => {
    const title = (id) => esc(modelTitle(state.models, id));
    const job = evaluationJob(state, e);
    const reading = readingOf(state, e);
    return `<tr><td>${title(e.candidate_id)}<small>vs ${title(e.baseline_id)}${e.prompt_protocol ? ` · ${esc(e.prompt_protocol)} prompts` : ""}</small></td>
      <td>${evaluationMean(e, reading, "candidate")}</td><td>${evaluationMean(e, reading, "baseline")}</td>
      <td>${new Set(e.validation_assets).size}</td><td>${job ? button("Results", "job-details", job.id) : ""}</td></tr>`;
  };
  const hasMasks = state.assets.some(
    (a) => a.annotation_id && !state.unitsByAsset.has(a.id),
  );
  return home(
    state,
    all,
    count,
    groups,
    hasMasks,
    `
    ${
      members.length
        ? `<details><summary>Team progress</summary>${rowTable(
            [
              "Member",
              "Annotation cases submitted",
              "Review cases accepted",
              "Tasks ready",
            ],
            members.map(teamRow),
          )}</details>`
        : ""
    }
    ${
      evaluations.length
        ? `<details><summary>Recent model comparisons</summary>${rowTable(
            ["Models", "Mean Dice", "Baseline Dice", "Cases", "Actions"],
            evaluations.map(comparison),
          )}</details>`
        : ""
    }
  `,
  );
}

// `note` says which agent the submissions come from, where one is known.
function pendingReviewCard(pending, note = "") {
  if (!pending.length) return "";
  const names = pending.slice(0, 3).map((item) => esc(item.name));
  if (pending.length > names.length)
    names.push(`${pending.length - names.length} more`);
  return `<section class="card pending-reviews" aria-labelledby="pending-title">
    <div>
      <h2 id="pending-title">Pending review <span>${pending.length}</span></h2>
      <p>${names.join(" · ")}</p>${note}
    </div>
    <button data-page="review" data-review-filter="pending">Open review queue</button>
  </section>`;
}

function caseAssignments(state, byId, statusOf) {
  const members = new Map(state.members.map((m) => [m.id, m.username]));
  const rows = state.assignments.map((item) => {
    const asset = byId.get(item.asset_id);
    const role = item.task === "review" ? "Reviewer" : "Annotator";
    const reviews = asset?.annotation_id
      ? `<button data-page="review" data-review-filter="all" data-review-sample="${esc(asset.name)}">Case reviews</button>`
      : "";
    return `<tr>
      <td><strong>${esc(asset?.name || "Unavailable")}</strong>${asset?.annotation_id ? `<small>Revision ${asset.revision}</small>` : ""}</td>
      <td>${esc(members.get(item.membership_id) || "Unavailable")}<small>${role}</small></td>
      <td>${asset ? badge(statusOf(asset)) : "Unavailable"}</td>
      <td><div class="row-actions">${reviews}${button("Reassign", "work-change", item.id)}</div></td>
    </tr>`;
  });
  return `<details class="card case-assignments">
    <summary>Manage assignments</summary>
    <div class="section-heading"><p class="muted">Only assigned tasks appear here.</p><button data-page="datasets">Select samples</button></div>
    ${rowTable(["Case", "Assigned to", "Case status", "Actions"], rows)}
  </details>`;
}

// My Work is the queue of the person who is signed in: generated masks to inspect and
// send, assignments, reviews to decide and saved edits. What the project's agents are
// doing, their rankings and their runs are on the Agents page; where masks or reviews
// here come from New label, one line says so and leads there.
export function myWork(state, statusOf, pending) {
  const ready = pendingWork(state, statusOf, pending);
  const manager = state.roles.includes("manager");
  const byId = new Map(samples(state).map((a) => [a.id, a]));
  const masks = generatedMasks(state);
  const inQueue = new Set(masks.map((m) => m.asset.id));
  const rows = readyForMe(state, ready, masks);
  const saved = state.drafts.filter(
    (draft) =>
      byId.has(draft.asset_id) &&
      !(draft.mode === "annotation" && inQueue.has(draft.asset_id)),
  );
  const recovery = saved.length
    ? `<section class="card"><h2>Continue editing</h2><p class="muted">Your changes are saved. Restore them in the viewer to continue.</p>${rowTable(
        ["Sample", "Saved", "Actions"],
        saved.map((d) => {
          const a = byId.get(d.asset_id);
          const stale = a.revision !== d.base_revision;
          return `<tr data-work-mode="${d.mode}"><td>${esc(a.name)}<small>${d.mode === "review" ? "Review" : "Annotation"} · Revision ${d.base_revision}${stale ? " · Older revision" : ""}</small></td><td>${esc(new Date(d.created_at).toLocaleString())}</td><td><div class="row-actions">${stale ? "" : viewerButtons(state, a)}${button("More options", "work-options", d.id)}</div></td></tr>`;
        }),
      )}</section>`
    : "";
  const inbox =
    rows.length || (!masks.length && !pending.length && !saved.length)
      ? `<section class="card">
    <div class="section-heading"><h2>Ready for me · ${rows.length}</h2>${rows.length ? button("Open next", "work-next", "", "primary") : '<button data-page="datasets">Browse datasets</button>'}</div>
    ${rows.length ? '<p class="muted">Submitted work moves to review. A request for changes returns the case to its annotator.</p>' : ""}
    ${
      rows.length
        ? rowTable(
            ["Sample", "Task", "Status", "Open"],
            rows.map(
              ({ item, asset: a }) =>
                `<tr data-work-mode="${item.task}"><td>${esc(a.name)}<small>${esc(groupName(a.group_id))}</small></td><td>${item.task === "review" ? "Review" : "Annotate"}</td><td>${badge(statusOf(a))}${item.task === "review" ? "" : reviewerNote(state, a, statusOf(a))}</td><td><div class="row-actions">${item.task === "review" ? reviewButtons(state, a) : viewerButtons(state, a)}${item.task === "review" ? button("Decide", "work-decide", a.annotation_id) : ""}</div></td></tr>`,
            ),
          )
        : '<p class="muted">No assignments are ready right now.</p>'
    }
  </section>`
      : "";
  return [
    pendingReviewCard(
      pending,
      fromNewLabel(state, pending.length, (item) => item.submitted),
    ),
    maskQueue(
      state,
      masks,
      fromNewLabel(state, masks.length, (item) => item.mine),
    ),
    inbox,
    recovery,
    annotationGuide(state.project),
    collaboration(state, byId, rowTable),
    manager && state.assignments.length
      ? caseAssignments(state, byId, statusOf)
      : "",
    '<p class="muted work-agents">What the agents of this project are doing, their rankings and their runs are under <button type="button" class="link-button" data-page="agents">Agents</button>.</p>',
  ].join("");
}

export async function workAction(name, id, ui) {
  const { state, api, modal, selectField, field, statusOf } = ui;
  const project = state.project.id;
  const prefix = `/projects/${project}`;
  if (name === "work-options") {
    const draft = state.drafts.find((d) => d.id === id);
    const asset = state.assets.find((a) => a.id === draft?.asset_id);
    if (!draft || !asset)
      throw new Error("Refresh My Work to check the latest edits.");
    const volume = asset.kind === "volume3d";
    const inspect =
      !draft.prepared &&
      asset.revision === draft.base_revision &&
      !state.pairs.some((p) => p.asset_id === asset.id) &&
      !state.unitsByAsset.has(asset.id) &&
      (draft.mode !== "review" || asset.annotation_id);
    return modal(
      "More options",
      `<p><strong>${esc(asset.name)}</strong> · Revision ${draft.base_revision}</p>
      ${
        inspect && volume && (draft.proposal_id || asset.annotation_id)
          ? `<div>${button("Suggest edits on nearby slices", "agent-correct", id)}
          <p class="muted">Choose a slice you edited. Preview similar changes on adjacent slices and apply only the ones you select.</p></div>`
          : ""
      }
      ${
        inspect
          ? `<div>${button("Record checked labels", "case-coverage", id)}
          <p class="muted">Submit from here if you need to record which labels you inspected, including those you confirmed were absent.</p></div>`
          : ""
      }
      <div class="toolbar"><a href="/api/assets/${asset.id}/drafts/${id}?mode=${draft.mode}&amp;${volume ? "nifti" : "png"}=true" download="mask.${volume ? "nii" : "png"}">Download</a>${button("Discard saved edits", "work-discard", id, "danger")}</div>`,
      async () => true,
      "Close",
    );
  }
  if (name === "work-discard") {
    const d = state.drafts.find((d) => d.id === id);
    if (!d) throw new Error("Refresh My Work to check the current draft.");
    return modal(
      "Discard your saved edits?",
      "<p>Download a copy first if you need it. Submitted annotations and review decisions stay unchanged.</p>",
      () =>
        api(
          `/assets/${d.asset_id}/drafts/${d.id}/discard-draft?mode=${d.mode}`,
          "POST",
          {},
        ),
      "Discard saved edits",
    );
  }
  const queue = () => workQueue(state, statusOf);
  if (name.startsWith("case-")) return caseAction(name, id, ui);
  if (name === "work-corrections") return corrections(ui, rowTable);
  if (name === "work-next") {
    const next = queue()[0];
    if (!next) return;
    const { item, asset } = next;
    if (item.task === "review")
      return workAction("work-decide", asset.annotation_id, ui);
    return modal(
      `Annotate ${asset.name}`,
      `<p>${groupName(asset.group_id) ? `${esc(groupName(asset.group_id))} · ` : ""}${badge(statusOf(asset))}</p><div data-work-mode="annotate">${viewerButtons(state, asset)}</div>`,
      async () => true,
      "Close",
    );
  }
  if (name === "work-decide") {
    const a = reviewItems(state).find((a) => a.annotation_id === id);
    if (!a || statusOf(a) !== "pending")
      throw new Error("This review has changed.");
    if (ownSubmission(state, a)) throw new Error(DIFFERENT_REVIEWER);
    const more = queue().some(
      ({ item, asset }) => item.task === "review" && asset.annotation_id !== id,
    );
    const decision_id = ui.latestDecision(a)?.id || null;
    return modal(
      `Review ${a.name}`,
      `<div data-work-mode="review">${reviewButtons(state, a)}</div>` +
        selectField(
          "Decision",
          "decision",
          '<option value="" selected disabled>Choose a decision</option><option value="accepted">Good</option><option value="changes_requested">Needs changes</option>',
        ) +
        field("Review comment", "comment", "text", 'maxlength="4000"') +
        (more
          ? '<label class="checkbox-row"><input type="checkbox" name="advance">Open my next review after saving</label>'
          : ""),
      async (form) => {
        if (!form.get("decision")) throw new Error("Choose a decision.");
        await api(prefix + "/review-decisions", "POST", {
          items: [{ annotation_id: id, decision_id }],
          verdict: form.get("decision"),
          comment: form.get("comment"),
        });
        if (form.has("advance"))
          return () => {
            if (state.project?.id !== project) return;
            const next = queue().find(
              ({ item, asset }) =>
                item.task === "review" && asset.annotation_id !== id,
            );
            if (next)
              return workAction("work-decide", next.asset.annotation_id, ui);
          };
      },
      "Save decision",
    );
  }
  if (name.startsWith("quality-")) {
    const cases = state.assets.filter(
      (a) =>
        a.annotation_id &&
        (!id || a.annotation_id === id) &&
        !state.unitsByAsset.has(a.id),
    );
    if (!cases.length)
      throw new Error("Submit a whole-image annotation to check its mask.");
    modal(
      "Mask quality",
      '<p class="muted">Checks saved whole-image masks in two ways. <strong>Whole image</strong> counts each label and its separate pieces in the whole image. <strong>Slice by slice</strong> lists the shape flags of the same revision, as My Work shows them for a generated mask. A label in one piece can be several regions on one slice. An empty label or one in separate pieces can be valid. Flags never change a decision.</p><p data-quality-status role="status"></p><div data-quality-results></div>',
      async () => true,
      "Close",
    );
    const output = document.querySelector("[data-quality-results]");
    const progress = document.querySelector("[data-quality-status]");
    for (const [i, a] of cases.entries()) {
      if (!output.isConnected || !output.closest("dialog").open) return;
      progress.textContent = `Checking ${i + 1} of ${cases.length}…`;
      try {
        const q = await api(`/annotations/${a.annotation_id}/quality`);
        output.insertAdjacentHTML(
          "beforeend",
          maskReport(state, a.name, q, Boolean(id)),
        );
      } catch (e) {
        output.insertAdjacentHTML(
          "beforeend",
          `<p>${esc(a.name)} · ${esc(e.message)}</p>`,
        );
      }
    }
    progress.textContent = `Finished checking ${counted(cases.length, "saved mask")}.`;
    return;
  }
  const edit = state.assignments.find((a) => a.id === id);
  const selection =
    name.startsWith("work-ranked") &&
    [...state.jobs].reverse().find((j) => j.kind === "select");
  const ids = selection
    ? rankedCases(state, selection)
        .map((item) => item.asset_id)
        .filter((key) => !id || key === id)
    : edit
      ? [edit.asset_id]
      : id
        ? [id]
        : [...state.selectedFiles];
  if (!ids.length) throw new Error("Select samples in Datasets.");
  const initial = edit?.task || "annotate";
  const targets = (task) =>
    ids.map((asset_id) => ({
      asset_id,
      previous_id: assigned(state, task, asset_id)?.id || null,
    }));
  const choices = { annotate: targets("annotate"), review: targets("review") };
  modal(
    "Assign work",
    `<p>${ids.length} selected · assignments coordinate work without changing access or saved reviews.</p>` +
      selectField(
        "Task",
        "task",
        '<option value="annotate">Annotate</option><option value="review">Review</option>',
      ) +
      '<div id="assign-member"></div>',
    async (form) => {
      const task = form.get("task") || initial;
      if (!form.get("member")) throw new Error("Choose a project member.");
      const member =
        form.get("member") === "remove" ? null : form.get("member");
      const made = await api(prefix + "/assignments", "PUT", {
        task,
        membership_id: member,
        targets: choices[task],
        ...(selection ? { selection_job_id: selection.id } : {}),
      });
      // Where the project requires a different reviewer, the server leaves out
      // the cases this member submitted and assigns the rest.
      const left =
        member && Array.isArray(made) ? choices[task].length - made.length : 0;
      if (left > 0) {
        const name =
          state.members.find((m) => m.id === member)?.username || "This member";
        ui.notice?.(
          `Assigned ${made.length} of ${counted(choices[task].length, "case")}. ${left} left out: ${name} submitted ${left === 1 ? "it" : "them"}, and this project requires a different reviewer.`,
        );
      }
      state.selectedFiles.clear();
      // Cases assigned from a ranking leave it, and the ranking stays on the page.
      if (!selection) state.page = "work";
    },
    "Save assignment",
  );
  const form = document.querySelector("#action-form");
  form.elements.task.value = initial;
  form.elements.task.disabled = !!edit || !!selection;
  const update = () => {
    const role =
      form.elements.task.value === "review" ? "reviewer" : "annotator";
    const count = choices[form.elements.task.value].filter(
      (item) => item.previous_id,
    ).length;
    const members = state.members.filter(
      (m) => m.active && m.roles.some((r) => r === "manager" || r === role),
    );
    form.querySelector("#assign-member").innerHTML =
      selectField(
        "Assign to",
        "member",
        '<option value="">Choose a team member</option>' +
          members
            .map(
              (m) => `<option value="${esc(m.id)}">${esc(m.username)}</option>`,
            )
            .join("") +
          (count ? '<option value="remove">Remove assignment</option>' : ""),
      ) +
      (count
        ? `<p>${counted(count, "existing assignment")} will be replaced.</p>`
        : "") +
      (!members.length
        ? "<p>Add a member with this role under Team first.</p>"
        : "");
  };
  form.elements.task.onchange = update;
  update();
}
