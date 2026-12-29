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

// The steps of CVAT's start-up, listed in the tab that waits for the editor.
// The job that prepares the editor says which step it is at; the first launch
// spends minutes in them.
import { jobFinished } from "./ui.js";

const LOADING = "/static/viewer-launch.html";

// A step without its counters: "3 of 23 layers" and "4 of 23 layers" are one step.
const step = (text) => text.replace(/\d+(?:\.\d+)?/g, "#").replace(/\.$/, "");

/** Whether two messages report the same step, one perhaps with more detail. */
export function sameStep(one, other) {
  const [a, b] = [step(one), step(other)];
  return a.startsWith(b) || b.startsWith(a);
}

/** The steps seen so far with the job's latest message folded in. */
export function nextSteps(steps, message) {
  const text = String(message || "").trim();
  if (!text) return steps;
  const last = steps.at(-1);
  return last !== undefined && sameStep(last, text)
    ? [...steps.slice(0, -1), text]
    : [...steps, text];
}

// "waiting" while the reserved tab still shows the loading page, "starting"
// until it has loaded it, "gone" once it is closed or shows something else.
function tabState(tab) {
  if (!tab || tab.closed) return "gone";
  try {
    if (tab.location.href === "about:blank") return "starting";
    if (tab.location.pathname !== LOADING) return "gone";
    return tab.document.readyState === "loading" ? "starting" : "waiting";
  } catch {
    // A tab the person has taken elsewhere is not ours to write into.
    return "gone";
  }
}

/** Write the steps into the loading page: the finished ones and the one running. */
export function showSteps(page, steps) {
  const host = page.querySelector("main");
  if (!host) return;
  let list = page.querySelector("[data-viewer-steps]");
  if (!list) {
    list = page.createElement("ol");
    list.className = "viewer-steps";
    list.setAttribute("data-viewer-steps", "");
    list.setAttribute("aria-label", "Start-up steps");
    const announced = page.createElement("p");
    announced.className = "viewer-steps-status";
    announced.setAttribute("role", "status");
    announced.setAttribute("data-viewer-step", "");
    const bar = host.querySelector("progress");
    if (bar) bar.after(list, announced);
    else host.append(list, announced);
  }
  list.replaceChildren(
    ...steps.map((text, index) => {
      const item = page.createElement("li");
      item.textContent = text;
      if (index === steps.length - 1) item.setAttribute("aria-current", "step");
      return item;
    }),
  );
  // Read out when the step changes, not every time one of its counters does.
  const announced = page.querySelector("[data-viewer-step]");
  const current = steps.at(-1) || "";
  if (
    announced &&
    (!announced.textContent || !sameStep(announced.textContent, current))
  )
    announced.textContent = current;
}

/**
 * Follow the job that prepares an editor and show its steps in the reserved
 * tab, until the job ends or the tab is closed or shows the editor.
 */
export async function followStartup(
  read,
  tab,
  wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
) {
  let steps = [];
  for (let failures = 0; failures < 5;) {
    const state = tabState(tab);
    if (state === "gone") return steps;
    let job;
    try {
      job = await read();
      failures = 0;
    } catch {
      failures += 1;
      await wait(1000);
      continue;
    }
    if (job.status === "queued")
      steps = nextSteps(steps, "Waiting for the server to start this job.");
    else if (!job.error) steps = nextSteps(steps, job.progress_message);
    // The tab may have moved on while the job was read.
    if (tabState(tab) === "waiting") showSteps(tab.document, steps);
    if (jobFinished(job)) return steps;
    await wait(700);
  }
  return steps;
}
