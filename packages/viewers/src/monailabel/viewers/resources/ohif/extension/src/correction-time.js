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

// How long a person worked on the open sample in this viewer, and how many
// edits they made. The server keeps both numbers with a saved mask. Neither
// says what was done, or when.

import { editHeader } from "./review-aids.js";

// How long after the latest input the person still counts as at work.
export const IDLE = 30000;
// The most the server accepts.
const MOST_SECONDS = 604800;
const MOST_EDITS = 1000000;

/** Seconds with input, and edits, since a sample was opened or last saved. */
export function correctionClock({
  now = () => performance.now(),
  idle = IDLE,
} = {}) {
  let ended = 0; // milliseconds of the stretches of input that are over
  let since = null; // where the stretch of the latest input began
  let until = 0; // and where it ends unless more input follows
  let edits = 0;
  let told = { active_seconds: 0, edits: 0 }; // what the request on its way says
  // A tool announces one stroke many times, and a mask that is loaded is
  // announced before the person did anything.
  let counted = true;
  const worked = () =>
    since === null ? ended : ended + Math.min(now(), until) - since;
  return {
    /** The person pressed, dragged, scrolled or typed. */
    input() {
      const at = now();
      if (since !== null && at > until) {
        ended += until - since;
        since = null;
      }
      if (since === null) since = at;
      until = at + idle;
    },
    /** A press begins one action of the person: one edit, if a tool changes voxels. */
    action() {
      counted = false;
    },
    /** A tool changed voxels. */
    changed() {
      if (counted) return;
      counted = true;
      edits += 1;
    },
    /**
     * A change the panel made for the person. A model's answer can arrive long
     * after the request: it is an edit, not input.
     */
    edit() {
      edits += 1;
    },
    /** The two numbers for a request, remembered until its outcome is known. */
    report() {
      told = {
        active_seconds: Math.min(Math.floor(worked() / 1000), MOST_SECONDS),
        edits: Math.min(edits, MOST_EDITS),
      };
      return { ...told };
    },
    /** The server saved the mask of the last report. What came after it is left. */
    submitted() {
      ended -= told.active_seconds * 1000;
      edits -= told.edits;
      told = { active_seconds: 0, edits: 0 };
    },
    /** The two numbers as a draft keeps them. Unlike a report, it starts no submission. */
    kept() {
      return {
        active_seconds: Math.min(Math.floor(worked() / 1000), MOST_SECONDS),
        edits: Math.min(edits, MOST_EDITS),
      };
    },
    /** Go on from the time and the edits that a restored draft was saved with. */
    resume(draft) {
      const effort = draftEffort(draft);
      ended += effort.active_seconds * 1000;
      edits += effort.edits;
    },
  };
}

/**
 * The seconds and the edits a draft was saved with. A draft from before they
 * were kept has none. Neither has one whose numbers no viewer can have
 * measured: both are then taken as zero, never as a guess.
 */
export function draftEffort(draft) {
  const seconds = draft?.active_seconds ?? 0;
  const edits = draft?.edits ?? 0;
  const whole = (value, most) =>
    Number.isInteger(value) && value >= 0 && value <= most;
  return whole(seconds, MOST_SECONDS) && whole(edits, MOST_EDITS)
    ? { active_seconds: seconds, edits }
    : { active_seconds: 0, edits: 0 };
}

/**
 * What a draft keeps beside its mask: the time and the edits measured so
 * far, and the proposal the mask began as. A review names no proposal when
 * it is saved, so its draft keeps none. No proposal is stated as none, so
 * that one the person undid is not left with the draft.
 */
export function draftKept(clock, proposalId, review) {
  return { ...clock.kept(), proposal_id: review ? "" : (proposalId ?? "") };
}

/**
 * Feed the clock from the person's input anywhere in the page: the image,
 * OHIF's tools and this panel. A pointer that only moves is not input, and
 * neither is an event that the page made itself. Returns what stops it.
 */
export function watchPerson(target, clock) {
  // While a pointer is pressed, a key belongs to the action of that press.
  let held = false;
  const person = (listener) => (event) => {
    if (event.isTrusted) listener(event);
  };
  const listeners = {
    pointerdown: person(() => {
      held = true;
      clock.input();
      clock.action();
    }),
    pointermove: person((event) => {
      if (event.buttons) clock.input();
    }),
    pointerup: person((event) => {
      held = event.buttons > 0;
      clock.input();
    }),
    pointercancel: person(() => {
      held = false;
    }),
    wheel: person(() => clock.input()),
    keydown: person(() => {
      clock.input();
      if (!held) clock.action();
    }),
  };
  // Capturing: a tool that keeps an event to itself must not hide the person.
  for (const [name, listener] of Object.entries(listeners))
    target.addEventListener(name, listener, { capture: true, passive: true });
  return () => {
    for (const [name, listener] of Object.entries(listeners))
      target.removeEventListener(name, listener, { capture: true });
  };
}

/**
 * Whether an announcement about a mask names voxels that a tool changed.
 * Cornerstone also announces a mask that it only draws again, and a contour
 * that is still being drawn, and names no slices then.
 */
export function voxelsChanged(detail) {
  return detail?.modifiedSlicesToUse?.length > 0 && !detail.voxelsUnchanged;
}

/**
 * Send a mask with the two numbers. They start again only when the server
 * saved it: a request that failed keeps the time and the count.
 */
export async function measured(clock, send) {
  const saved = await send(clock.report());
  clock.submitted();
  return saved;
}

/** Where a submission for review goes. That route reads the numbers from the address. */
export function submissionPath(asset, labels, proposalId, effort) {
  const query = new URLSearchParams({ base_revision: asset.revision });
  labels.forEach((label) => query.append("covered_labels", label.id));
  if (proposalId) query.set("proposal_id", proposalId);
  query.set("active_seconds", effort.active_seconds);
  query.set("edits", effort.edits);
  return "/assets/" + asset.id + "/review-mask?" + query;
}

/** What a Good says about the mask sent with it. That route reads this header. */
export function acceptanceHeader(asset, labels, comment, decisionId, effort) {
  return editHeader({
    base_revision: asset.revision,
    covered_labels: labels.map((label) => label.id),
    comment,
    decision_id: decisionId,
    ...effort,
  });
}
