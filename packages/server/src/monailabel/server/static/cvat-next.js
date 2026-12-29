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

// Going on to the next sample without the workspace page. The server decides
// which one that is. Another video has its own CVAT task, so this page starts
// the editor job the workspace starts and loads the editor's address in this
// tab. Another frame range of the open video stays in this editor.

export const NOTHING_WAITING =
  "No more samples are waiting for you in this project.";
const UNUSABLE =
  "This editor cannot open the next sample. Return to the workspace to choose it.";
const ID = /^[A-Za-z0-9_-]{1,64}$/;

/** The frame range named in the address this editor was opened with. */
export function unitFromHash(hash) {
  const id = new URLSearchParams(String(hash ?? "").replace(/^#/, "")).get(
    "unit",
  );
  return id && ID.test(id) ? id : null;
}

/** What to ask the server: what follows the open video, or its open range. */
export function nextQuery({ mode, current, unit }) {
  const query = new URLSearchParams({ viewer: "cvat", mode });
  if (current) query.set("current", current);
  if (current && unit) query.set("current_unit", unit);
  return query.toString();
}

/**
 * The editor call for `next`, as a path of this page's API helper. Only the
 * editor of that same video, in this mode, is ever started.
 */
export function editorCall(next, mode) {
  const open = next?.open;
  const body = open?.body;
  if (
    next?.kind !== "video" ||
    !ID.test(next.asset_id ?? "") ||
    open?.method !== "POST" ||
    open.path !== `/api/videos/${next.asset_id}/editor` ||
    !body ||
    body.mode !== mode ||
    !Number.isInteger(body.base_revision) ||
    body.base_revision < 0 ||
    Object.keys(body).some((key) => !["base_revision", "mode"].includes(key))
  )
    throw new Error(UNUSABLE);
  return {
    path: open.path.slice("/api".length),
    body: { base_revision: body.base_revision, mode },
  };
}

/**
 * Where this tab goes: the editor page the job prepared, with the frame range
 * to review named after the `#`. Only the path the editor job answers with is
 * followed; an empty address, for one, would resolve to the page that is open.
 */
export function editorAddress(url, here, unit) {
  if (
    typeof url !== "string" ||
    !/^\/cvat\/editor\/[A-Za-z0-9_-]{1,64}$/.test(url)
  )
    throw new Error(UNUSABLE);
  const to = new URL(url, here);
  if (unit && ID.test(unit)) to.hash = "unit=" + unit;
  return to.href;
}

const WORDS = {
  accepted: "accepted",
  changes_requested: "changes requested",
  pending: "pending",
};

/**
 * The submitted frame ranges of one video with the latest decision on each, in
 * the order the Reviews page lists them.
 */
export function frameRanges(units, decisions, videoId) {
  // An answer that is not a list holds no range to review.
  return (Array.isArray(units) ? units : [])
    .filter(
      (unit) =>
        unit.asset_id === videoId &&
        unit.annotation_id &&
        unit.scope?.kind === "frames",
    )
    .map((unit) => {
      const decision =
        (Array.isArray(decisions) ? decisions : []).findLast(
          (d) => d.annotation_id === unit.annotation_id,
        ) || null;
      return { ...unit, decision, status: decision?.verdict || "pending" };
    });
}

export const rangeLabel = (range) =>
  `${range.name} · ${WORDS[range.status] || range.status}`;

/**
 * Open what follows `current` (and its range `unit`). Answers
 * `{ opened: false, message }` when nothing waits, `{ opened: true, same: true,
 * unit }` when another frame range of the open video is next, and otherwise
 * leaves for the editor of the next video. `save` saves the draft, when there
 * is one, before the next editor is prepared: the caller holds this editor
 * still meanwhile.
 */
export async function openNext({
  api,
  projectId,
  mode,
  current,
  unit,
  here,
  save,
  leave,
  started,
  finished,
  progress,
  pause = (wait) => new Promise((resolve) => setTimeout(resolve, wait)),
}) {
  const answer = await api(
    `/projects/${encodeURIComponent(projectId)}/next-sample?` +
      nextQuery({ mode, current, unit }),
  );
  const next = answer?.next;
  if (!next)
    return { opened: false, message: answer?.message || NOTHING_WAITING };
  if (next.same_sample || next.asset_id === current) {
    // The open video is only ever followed by another of its own ranges.
    if (
      next.asset_id !== current ||
      next.unit?.scope?.kind !== "frames" ||
      !ID.test(next.unit.id ?? "") ||
      !Number.isInteger(next.unit.scope.start)
    )
      throw new Error(UNUSABLE);
    return { opened: true, same: true, unit: next.unit };
  }
  const call = editorCall(next, mode);
  if (save) {
    progress?.("Saving your draft in CVAT…");
    await save();
  }
  let job = await api(call.path, "POST", call.body);
  started?.(job.id);
  try {
    while (["queued", "running"].includes(job.status)) {
      progress?.(job.progress_message || `Opening ${next.name}…`);
      await pause(700);
      job = await api(`/jobs/${job.id}`);
    }
  } finally {
    finished?.();
  }
  if (job.status !== "succeeded")
    throw new Error(
      job.error || `The next sample could not be opened: ${job.status}.`,
    );
  const address = editorAddress(job.result?.url, here, next.unit?.id);
  progress?.(`Opening ${next.name}…`);
  leave(address);
  // Give the browser a moment to leave before the controls come back.
  await pause(2000);
  return { opened: true, same: false, name: next.name, address };
}
