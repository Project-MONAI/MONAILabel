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

// Going on to another sample without the web page. The server decides which
// sample is next. This viewer starts the viewer job the web page starts for
// it, saves its draft and loads the address the job returns in this tab, so
// the sign-in, the draft and the leave prompt work as for any other launch.

export const NOTHING_WAITING =
  "No more samples are waiting for you in this project.";
const UNUSABLE =
  "This viewer cannot open the next sample. Return to the workspace to choose it.";

/** The server's answer for this account, mode and open sample. */
export function nextSample(request, { projectId, mode, current }) {
  const query = new URLSearchParams({ viewer: "ohif", mode });
  if (current) query.set("current", current);
  return request(
    "/projects/" + encodeURIComponent(projectId) + "/next-sample?" + query,
  );
}

/**
 * The launch call for `next`, as a path of this viewer's API helper. Only the
 * viewer job of that same sample, for OHIF and in this mode, is ever started.
 */
export function launchPath(next, mode) {
  const open = next?.open;
  const prefix =
    "/api/assets/" + encodeURIComponent(next?.asset_id || "") + "/viewer?";
  if (
    !next?.asset_id ||
    open?.method !== "POST" ||
    open.body != null ||
    typeof open.path !== "string" ||
    !open.path.startsWith(prefix)
  )
    throw new Error(UNUSABLE);
  const query = new URLSearchParams(open.path.slice(prefix.length));
  if (query.get("name") !== "ohif" || query.get("mode") !== mode)
    throw new Error(UNUSABLE);
  return open.path.slice("/api".length);
}

/**
 * Where this tab goes for `next`: the address the viewer job returned, checked
 * to be this viewer on this origin showing that sample in this mode. The link
 * to the launching workspace page is carried over from the open address.
 */
export function viewerAddress(url, here, next, mode) {
  const from = new URL(here);
  let to;
  try {
    to = new URL(url, from);
  } catch {
    throw new Error(UNUSABLE);
  }
  if (
    typeof url !== "string" ||
    to.origin !== from.origin ||
    to.pathname !== from.pathname ||
    to.searchParams.get("assetId") !== next.asset_id ||
    to.searchParams.get("mode") !== mode ||
    !to.searchParams.get("StudyInstanceUIDs")
  )
    throw new Error(UNUSABLE);
  for (const name of ["workspace", "returnTo"]) {
    const value = from.searchParams.get(name);
    if (value) to.searchParams.set(name, value);
  }
  return to.href;
}

/** Run the viewer job of `next` and return the address to load. */
export async function prepareSample(
  request,
  next,
  { mode, here, started, progress, pause },
) {
  let job = await request(launchPath(next, mode), {});
  started?.(job.id);
  while (["queued", "running"].includes(job.status)) {
    progress?.(job.progress_message || "Opening " + next.name + "…");
    await pause(700);
    job = await request("/jobs/" + job.id);
  }
  if (job.status !== "succeeded")
    throw new Error(
      job.error || "The next sample could not be opened: " + job.status + ".",
    );
  return viewerAddress(job.result?.url, here, next, mode);
}

/**
 * Open the sample after `current`. Answers `{ opened: false, message }` when
 * nothing waits. The draft is saved last, right before leaving, so that edits
 * made while the next sample is prepared are saved too; what could not be
 * saved is covered by the page's leave prompt.
 */
export async function openNextSample({
  request,
  projectId,
  mode,
  current,
  here,
  save,
  leave,
  started,
  progress,
  pause = (wait) => new Promise((resolve) => setTimeout(resolve, wait)),
}) {
  const answer = await nextSample(request, { projectId, mode, current });
  if (!answer?.next)
    return { opened: false, message: answer?.message || NOTHING_WAITING };
  // The open sample is never its own successor.
  if (answer.next.asset_id === current) throw new Error(UNUSABLE);
  const address = await prepareSample(request, answer.next, {
    mode,
    here,
    started,
    progress,
    pause,
  });
  progress?.("Saving your draft…");
  await save?.();
  progress?.("Opening " + answer.next.name + "…");
  leave(address);
  // A declined leave prompt keeps this page open; give the browser a moment
  // to leave before the controls come back.
  await pause(2000);
  return { opened: true, name: answer.next.name, address };
}
