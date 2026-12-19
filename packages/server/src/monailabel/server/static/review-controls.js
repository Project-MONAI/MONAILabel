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
import { reviewItems } from "./review-items.js";

export const mayReview = (state) =>
  state.roles.includes("manager") || state.roles.includes("reviewer");

const decisions = {
  accepted: "Good",
  changes_requested: "Needs changes",
  pending: "Pending",
};

export function reviewDecisionControl() {
  return `<select class="review-decision" data-review-decision aria-label="Review decision for selected reviews"><option value="" selected disabled>Review decision…</option>${Object.entries(
    decisions,
  )
    .map(([value, text]) => `<option value="${value}">${text}</option>`)
    .join("")}</select>`;
}

// Decisions apply to saved immutable annotations and observed decision revisions.
export async function reviewAction(verdict, ui, preview = null) {
  const { state, latestDecision, api, refresh, notice, modal } = ui;
  if (!Object.hasOwn(decisions, verdict))
    throw new Error("Choose a review decision.");
  if (!mayReview(state)) throw new Error("Reviewer access is required.");
  const projectId = state.project.id;
  const targets = preview
    ? new Map(preview.items.map((i) => [i.annotation_id, i.decision_id]))
    : state.selectedReviews;
  const assets = reviewItems(state).filter((a) => targets.has(a.annotation_id));
  if (!assets.length) throw new Error("Select saved annotations to review.");
  const items = assets.map((a) => ({
    annotation_id: a.annotation_id,
    decision_id: latestDecision(a)?.id || null,
  }));
  if (
    preview &&
    (items.length !== preview.items.length ||
      items.some((i) => targets.get(i.annotation_id) !== i.decision_id))
  )
    throw new Error("The reviews changed. Ask for a new preview.");
  const label = decisions[verdict];
  const apply = async (comment) => {
    if (state.project?.id !== projectId || !mayReview(state))
      throw new Error("Reopen the project and review the selection again.");
    const result = await api(
      `/projects/${projectId}/review-decisions`,
      "POST",
      { items, verdict, comment },
    );
    state.selectedReviews.clear();
    await refresh();
    notice(
      `${result.length} review${result.length === 1 ? "" : "s"} marked ${label}.`,
    );
  };
  if (preview || verdict === "changes_requested") {
    const summary = preview
      ? `<p>Check each saved revision before applying this decision. Close to leave all reviews unchanged.</p>
        <ul class="review-targets">${assets.map((a) => `<li>${esc(a.name)} · Revision ${a.revision} · ${decisions[latestDecision(a)?.verdict || "pending"]}</li>`).join("")}</ul>`
      : "";
    return modal(
      `Mark ${assets.length} review${assets.length === 1 ? "" : "s"} as ${label}`,
      summary +
        `<label>Review comment (optional)<textarea name="comment" maxlength="4000" rows="3">${esc(preview?.comment || "")}</textarea></label>`,
      (form) => apply(form.get("comment") || ""),
      preview ? `Confirm ${label}` : "Mark needs changes",
    );
  }
  await apply("");
}
