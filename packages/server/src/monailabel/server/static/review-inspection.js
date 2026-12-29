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

import { annotationGuide, escapeHTML as esc } from "./ui.js";
import {
  DIFFERENT_REVIEWER,
  mayReview,
  ownSubmission,
} from "./review-controls.js";
import { reviewItems } from "./review-items.js";

function frameControls(range) {
  return `<div class="frame-controls">
    <div class="frame-position">
      <label for="review-frame">Source frame <output data-frame-number>${range.start}</output></label>
      <button class="secondary" data-step="-1" type="button" aria-label="Previous frame">Previous</button>
      <button class="secondary" data-step="1" type="button" aria-label="Next frame">Next</button>
    </div>
    <input id="review-frame" type="range" data-review-frame min="${range.start}" max="${range.stop - 1}" value="${range.start}" step="1">
  </div>`;
}

const frameTracks = `<div class="frame-tracks">
    <p data-track-summary class="muted" role="status">Reading tracks…</p>
    <select data-track-events hidden aria-label="Jump to a track event"></select>
  </div>`;

async function showTimeline(host, item, project, api, move) {
  const summary = host.querySelector("[data-track-summary]");
  const select = host.querySelector("[data-track-events]");
  const names = new Map(project.labels.map((l) => [l.id, l.name]));
  const events = {
    appears: "appears",
    occluded: "occluded",
    clear: "visible again",
    last_visible: "last visible frame",
    lost: "tracking lost after this frame; the frames it missed are not used for training",
  };
  try {
    const data = await api(
      `/review-units/${item.id}/timeline?base_revision=${item.revision}`,
    );
    if (!host.isConnected) return;
    const counts = Object.entries(data.tracks).map(
      ([id, count]) => `${names.get(Number(id))} × ${count}`,
    );
    summary.textContent = counts.length
      ? "Tracks in range · " + counts.join(" · ")
      : "No visible tracks in this range.";
    if (!data.events.length) return;
    if (data.omitted)
      summary.textContent += ` · Showing the first ${data.events.length} of ${data.events.length + data.omitted} events`;
    select.add(new Option("Jump to a track event…", ""));
    for (const event of data.events) {
      const text = `Frame ${event.frame} · ${names.get(event.label_id)} #${event.track} · ${events[event.kind]}`;
      select.add(new Option(text, String(event.frame)));
    }
    select.hidden = false;
    select.onchange = () => {
      if (select.value !== "") move(Number(select.value));
      select.value = "";
    };
  } catch {
    summary.textContent =
      "Track events unavailable. Reopen the review to check for changes.";
  }
}

export function inspectReview(
  id,
  { state, modal, api, refresh, latestDecision, openViewer },
) {
  const item = reviewItems(state).find((u) => u.unit_id === id);
  if (!item) throw new Error("This review item is no longer available.");
  const own = mayReview(state) && ownSubmission(state, item);
  const canReview = mayReview(state) && !own;
  const canAnnotate =
    state.roles.includes("manager") || state.roles.includes("annotator");
  const prior = latestDecision(item);
  const frames = item.scope.kind === "frames";
  const range = item.scope;
  const description = frames
    ? `Frames ${range.start}–${range.stop - 1}`
    : `Region at ${range.region.x}, ${range.region.y} · ${range.region.width} × ${range.region.height} pixels`;
  modal(
    item.name,
    `<section data-review-inspection>
       <p>${esc(description)} · Revision ${item.revision}</p>
       ${annotationGuide(state.project)}
       <div class="review-columns">
         <div class="review-picture">
           <img class="review-preview" alt="Submitted annotation over its source image">
           <p data-preview-status role="status"></p>
         </div>
         ${frames ? frameControls(range) : ""}
         <div class="review-side">
           ${frames ? frameTracks : ""}
           <div class="toolbar">
             <label class="checkbox-row"><input type="checkbox" data-review-overlay checked>Show segmentation</label>
             <button type="button" class="secondary" data-review-edit>Open ${frames ? "CVAT" : "QuPath"} to ${canAnnotate || !frames ? "correct" : "inspect"}</button>
           </div>
           ${own ? `<p class="muted" data-different-reviewer>${DIFFERENT_REVIEWER}</p>` : ""}
           ${canReview ? `<label for="review-verdict">Decision</label><select id="review-verdict" name="verdict"><option value="pending">Pending review</option><option value="accepted">Good</option><option value="changes_requested">Needs changes</option></select><label>Comment (optional)<textarea name="comment" maxlength="4000">${esc(prior?.comment || "")}</textarea></label>` : ""}
         </div>
       </div></section>`,
    async (form) => {
      if (canReview) {
        await api(`/review-units/${id}/decision`, "POST", {
          base_revision: item.revision,
          decision_id: prior?.id || null,
          verdict: form.get("verdict"),
          comment: form.get("comment") || "",
        });
        await refresh();
      }
    },
    canReview ? "Save review" : "Close",
  );
  const host = document.querySelector("[data-review-inspection]");
  const picture = host.querySelector("img");
  const status = host.querySelector("[data-preview-status]");
  const slider = host.querySelector("[data-review-frame]");
  const overlay = host.querySelector("[data-review-overlay]");
  const verdict = host.querySelector('[name="verdict"]');
  if (verdict) verdict.value = prior?.verdict || "pending";
  const load = () => {
    const params = new URLSearchParams({
      base_revision: item.revision,
      overlay: overlay.checked,
    });
    if (slider) {
      params.set("frame", slider.value);
      host.querySelector("[data-frame-number]").textContent = slider.value;
      for (const button of host.querySelectorAll("[data-step]")) {
        const next = Number(slider.value) + Number(button.dataset.step);
        button.disabled = next < range.start || next >= range.stop;
      }
    }
    status.textContent = "Loading source pixels…";
    picture.onload = () => {
      status.textContent = "";
    };
    picture.onerror = () => {
      status.textContent =
        "Preview unavailable. Reopen this review item or inspect it in the viewer.";
    };
    picture.src = `/api/review-units/${id}/preview?${params}`;
  };
  overlay.onchange = load;
  if (slider) {
    slider.onchange = load;
    const move = (frame) => {
      slider.value = frame;
      load();
    };
    for (const button of host.querySelectorAll("[data-step]")) {
      button.onclick = () =>
        move(Number(slider.value) + Number(button.dataset.step));
    }
    showTimeline(host, item, state.project, api, move);
  }
  const edit = host.querySelector("[data-review-edit]");
  // A reviewer inspects a frame range in CVAT and corrects a region in QuPath;
  // an annotator without review access opens the editor to correct instead.
  edit.hidden = !(canAnnotate || mayReview(state));
  edit.onclick = () => {
    host.closest("dialog").close();
    openViewer(item, mayReview(state) ? "review" : "annotation");
  };
  load();
}
