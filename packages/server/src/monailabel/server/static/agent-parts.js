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

// What the pages that show agents share. An agent is a capability in one stage of the
// work. A run is an agent at work on something: New label on one label, or one job of
// another agent. A handoff is where a run needs a person. This module holds the one
// vocabulary of states, the steps of a round, and the row that shows a run.

import { icon } from "./icons.js";
import {
  agentLink,
  counted,
  escapeHTML as esc,
  jobFinished,
  jobName,
  labelDot,
  modelTitle,
} from "./ui.js";

// The steps of one round of New label, in order: its key, its name, and its stage.
export const STAGES = [
  ["start", "Start", "Data"],
  ["annotate", "Annotate", "Annotation"],
  ["check", "Check", "Quality"],
  ["review", "Review by people", "Quality"],
  ["train", "Train", "Learning"],
  ["compare", "Compare", "Learning"],
];
// The mark of a step, a need or a run that is done.
export const TICK =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';
// The step a label stands at, as the server names it, in words.
export const STEP_NAMES = {
  start: "Start",
  first: "First annotations",
  check: "Check with a vision model",
  review: "Review by people",
  train: "Train a local model",
  compare: "Compare on held-out cases",
  done: "Done",
};
// The kinds of job that are a run of one of the project's agents. The first four are
// one only when they were started through the agent's preview, which the job keeps.
const PLANNED = ["select", "second_read", "batch_annotate", "mask_check"];
export const RUN_KINDS = [...PLANNED, "train", "evaluate", "label_compare"];

// One state, one word, one colour: idle is grey, work teal, wait amber, stop red and
// done green.
export const pill = (tone, text) =>
  `<span class="pill ${tone}">${esc(text)}</span>`;

// A time of today as a time, and an earlier one as its day, on the reader's clock.
export function clock(value) {
  if (!value) return "";
  const at = new Date(value);
  return at.toDateString() === new Date().toDateString()
    ? at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : at.toLocaleDateString([], { dateStyle: "medium" });
}

// A moment as its time: the time alone today, and the day before the time otherwise,
// with the year once it is not this one.
export function stamp(value) {
  if (!value) return "";
  const at = new Date(value);
  const now = new Date();
  const time = at.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (at.toDateString() === now.toDateString()) return time;
  const day = at.toLocaleDateString([], {
    month: "short",
    day: "numeric",
    ...(at.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
  return `${day}, ${time}`;
}

export const percent = (job) =>
  `${Math.round((Number(job?.progress) || 0) * 100)}%`;

// The colour of a label, as a small square: the one every list of labels uses.
export { labelDot };

// A bar of parts that add up to at most the whole. `parts` are pairs of a tone and a
// share between 0 and 1, and `says` is what the bar shows, for a screen reader. The
// widths are attributes: the workspace allows no inline style.
export function meter(parts, says, cls = "") {
  let x = 0;
  const rects = parts
    .filter(([, share]) => share > 0)
    .map(([tone, share]) => {
      const width = Math.max(0, Math.min(100 - x, share * 100));
      const rect = `<rect class="${tone}" x="${x.toFixed(2)}%" width="${width.toFixed(2)}%" height="100%"/>`;
      x += width;
      return rect;
    });
  return `<svg class="meter${cls ? ` ${cls}` : ""}" role="img" aria-label="${esc(says)}">${rects.join("")}</svg>`;
}

// How a run of New label stands, as one tone and one word. A job of the label is work
// under way whoever confirmed it. A label that a manager confirms step by step waits
// for that manager, unless people review or nothing waits.
export function runState(item) {
  if (item.job) return { tone: "work", word: "Working" };
  const states = {
    working: ["work", "Working"],
    review: ["wait", "Waiting for review"],
    people: ["wait", "Waiting for people"],
    manager: ["wait", "Waiting for a manager"],
    stopped: ["stop", "Stopped"],
    paused: ["idle", "Stopped"],
    done: ["done", "Done"],
  };
  const [tone, word] =
    states[item.state] ||
    (item.step === "done"
      ? states.done
      : item.step === "review"
        ? states.review
        : states.manager);
  return { tone, word };
}

// A manager can resume a stopped run from Finished runs. A failed step
// still needs attention in Running now.
export const labelFinished = (item) =>
  item.state === "paused" || runState(item).tone === "done";

// How a job stands, in the same vocabulary.
export function jobState(job) {
  const states = {
    queued: ["work", "Queued"],
    running: ["work", `Working ${percent(job)}`],
    succeeded: ["done", "Done"],
    failed: ["stop", "Failed"],
    cancelled: ["stop", "Cancelled"],
    interrupted: ["stop", "Interrupted"],
  };
  const [tone, word] = states[job.status] || ["idle", job.status];
  return { tone, word };
}

// Whether a run of New label needs a manager now: to approve, to confirm its next step,
// or to look at what stopped it.
export const needsManager = (item) =>
  !item.job &&
  (["manager", "stopped"].includes(item.state) ||
    (item.state === "off" && !["review", "done"].includes(item.step)));

// What the reader does about a run of New label: the one button that fits their role,
// and whether the run waits for them.
export function readerAction(state, item) {
  const manager = state.roles.includes("manager");
  const reviews = manager || state.roles.includes("reviewer");
  if (item.mine)
    return {
      text: `Inspect ${counted(item.mine, "mask")}`,
      page: "work",
      waits: true,
    };
  if (item.submitted && reviews)
    return {
      text: `Review ${counted(item.submitted, "case")}`,
      page: "review",
      waits: true,
    };
  if (manager && needsManager(item)) return { text: "Open", waits: true };
  return { text: item.job ? "View progress" : "Open", waits: false };
}

// The button of a handoff. One that leads to another page is a page button; the others
// open the run.
export function actionButton(key, action, cls) {
  const tone = cls || (action.waits ? "primary" : "secondary");
  return action.page
    ? `<button type="button" class="${tone}" data-page="${action.page}"${action.page === "review" ? ' data-review-filter="pending"' : ""}>${esc(action.text)}</button>`
    : `<button type="button" class="${tone}" data-action="agents-open" data-id="${esc(key)}">${esc(action.text)}</button>`;
}

// How many of the generated masks someone has saved edits to. My Work lists those as
// saved edits, so the masks left to inspect are fewer than the masks that wait.
export const edited = (item) =>
  item.editing ? ` · ${item.editing} with saved edits` : "";

// What a run of New label is doing or waiting for, in a few words. The run's own page
// says it in full.
export function runLine(item) {
  if (item.job) return item.job.message || jobName(item.job.kind);
  const name = STEP_NAMES[item.takes || item.step] || "";
  const waits = [
    item.generated
      ? `${counted(item.generated, "generated mask")} in My Work${edited(item)}`
      : "",
    item.submitted
      ? `${counted(item.submitted, "submitted case")} in Reviews`
      : "",
  ].filter(Boolean);
  switch (runState(item).word) {
    case "Working":
      return name ? `Starts: ${name}` : "";
    case "Waiting for review":
      return waits.join(" · ");
    case "Waiting for people":
      return "Its cases are held by people’s work";
    case "Waiting for a manager":
      // A step that cannot be taken has nothing to confirm: say what is missing.
      if (item.blocked) return String(item.sentence || "").split(/(?<=\.)\s/)[0];
      return name ? `To confirm: ${name}` : "";
    case "Stopped":
      return name ? `At: ${name}` : "";
    default:
      return item.model ? item.model.name : "Nothing waits";
  }
}

// The steps of the round under way as a row of dots, with the current one named.
export function miniPipe(item) {
  const { tone } = runState(item);
  const at = item.path.findIndex((step) => step.state === "now");
  const now = { work: "w", stop: "x", done: "d" }[tone] || "n";
  const dots = item.path
    .map((step, index) => {
      const cls =
        step.state === "done"
          ? "d"
          : step.state === "now"
            ? now
            : step.state === "left_out"
              ? "s"
              : "";
      const passed = at < 0 ? step.state !== "ahead" : index <= at;
      return `${index ? `<u${passed ? ' class="d"' : ""}></u>` : ""}<i${cls ? ` class="${cls}"` : ""}></i>`;
    })
    .join("");
  const name = STEP_NAMES[item.job?.step || item.takes || item.step] || "";
  const says =
    at < 0
      ? name
      : `Step ${at + 1} of ${item.path.length}: ${STAGES[at]?.[1] || name}`;
  return `<div class="mini" role="img" aria-label="${esc(says)}">${dots}</div><small class="mini-name">${esc(name)}</small>`;
}

// The cases of a label as one bar: accepted, waiting for a person, and the rest. While
// work of the label runs, the bar is that work's progress.
export function runBar(item) {
  if (item.job) {
    const done = Number(item.job.progress) || 0;
    return `${meter([["t", done]], `${jobName(item.job.kind)} ${percent(item.job)}`)}<span>${esc(jobName(item.job.kind))} · ${percent(item.job)}</span>`;
  }
  const all = item.cases || 0;
  const waiting = (item.generated || 0) + (item.submitted || 0);
  const says = `${item.accepted} of ${counted(all, "case")} accepted${waiting ? `, ${waiting} wait for a person` : ""}`;
  return `${meter(
    all
      ? [
          ["t", item.accepted / all],
          ["a", waiting / all],
        ]
      : [],
    says,
  )}<span>${item.accepted} of ${all} accepted</span>`;
}

// One run of New label as a row: what it is, where its round stands, how it stands in
// a word, and the one button that fits the reader.
export function labelRow(state, item, compact = false) {
  const key = `label-${item.label_id}`;
  const { tone, word } = runState(item);
  const how = item.on
    ? `goes on by itself${item.by ? ` · ${esc(item.by)}${item.since ? `, ${esc(clock(item.since))}` : ""}` : ""}`
    : "confirmed by hand";
  return `<li class="run-row${compact ? " compact" : ""}" data-run="${key}" data-tone="${tone}">
    <div class="run-name"><div class="run-title">${labelDot(item.color)}${agentLink(key, `New label · ${item.label}`)}</div><div class="run-meta">Round ${item.round} · ${how}</div></div>
    <div class="run-progress"><div class="run-pipe">${miniPipe(item)}</div><div class="run-bar">${runBar(item)}</div></div>
    <div class="run-stat">${pill(tone, word)}<p>${esc(runLine(item))}</p></div>
    <div class="run-act">${actionButton(key, readerAction(state, item))}</div>
  </li>`;
}

// What a job works on, in a few words.
export function runOn(state, job) {
  const request = job.request || {};
  const cases = request.asset_ids?.length;
  const model = request.model_id
    ? modelTitle(state.models, request.model_id)
    : "";
  const noun = {
    second_read: "submitted case",
    mask_check: "generated mask",
  }[job.kind];
  if (job.kind === "train") return request.name || "A training setup";
  if (["evaluate", "label_compare"].includes(job.kind))
    return modelTitle(state.models, request.candidate_id || request.model_id);
  return [cases == null ? "" : counted(cases, noun || "case"), model]
    .filter(Boolean)
    .join(" · ");
}

// Link a job only to the run it came from, even after a fresh start for that label.
export function startedBy(state, job) {
  if (job.label_run) {
    const label = (state.labelAgents || []).find(
      (item) =>
        item.label_id === job.label_run &&
        (!item.started_at ||
          !job.created_at ||
          new Date(job.created_at) >= new Date(item.started_at)),
    );
    return label
      ? agentLink(`label-${label.label_id}`, `New label · ${label.label}`)
      : "New label";
  }
  return esc(job.started_by || "–");
}

// The jobs that are runs of an agent, latest first. An account that cannot rank cases
// is not shown rankings.
export function runJobs(state, kinds = RUN_KINDS) {
  return [...state.jobs]
    .reverse()
    .filter(
      (job) =>
        kinds.includes(job.kind) &&
        RUN_KINDS.includes(job.kind) &&
        (!PLANNED.includes(job.kind) || job.request?.plan) &&
        (state.agents || job.kind !== "select"),
    );
}

// The runs that are not finished: the labels of New label that something still waits
// for, and the jobs of the other agents that are queued or running. Work that a label
// started is part of that label's run, and is not a row of its own.
export function activeRuns(state) {
  const labels = (state.labelAgents || []).filter(
    (item) => !labelFinished(item),
  );
  const own = new Set(
    (state.labelAgents || []).map((item) => item.job?.id).filter(Boolean),
  );
  const jobs = runJobs(state).filter(
    (job) => !jobFinished(job) && !own.has(job.id),
  );
  return { labels, jobs };
}

// Why a job ended badly, without where to look: a page that says it links the job.
export const jobError = (job) =>
  (job?.error || "").replace(/\s*See Activity for (details|its log)\.$/, "");

// What a job produced, in a few words. One that did not end well says why.
export function runResult(job) {
  if (!jobFinished(job)) return job.progress_message || "";
  if (job.status !== "succeeded") return jobError(job);
  const result = job.result || {};
  if (job.kind === "batch_annotate") {
    const made = result.proposal_ids?.length || 0;
    const failed = result.failed?.length || 0;
    return `${counted(made, "mask")}${failed ? `, ${failed} failed` : ""}`;
  }
  if (job.kind === "mask_check") {
    const flagged = (result.checks || [])
      .flatMap((check) => check.advice || [])
      .filter((item) => item.verdict === "needs_correction").length;
    return `${result.answered || 0} slices answered, ${flagged} flagged`;
  }
  if (job.kind === "train") return "A version, listed under Models";
  if (["evaluate", "label_compare"].includes(job.kind))
    return "A comparison, listed under Models";
  const n = result.items?.length || 0;
  return `${counted(n, "case")} ${job.kind === "select" ? "ranked" : "compared"}`;
}

// One job as a row of a table of runs: what ran, with what it ran on under it, how it
// ended, what it made, and when it ended, with who started it under that. `named` says
// whether the first cell names the agent, as a list of several agents' runs does, or
// says when the job started.
export function jobCells(state, job, named) {
  const { tone, word } = jobState(job);
  const first = named
    ? `<strong>${esc(jobName(job.kind))}</strong>`
    : `<strong>${esc(stamp(job.created_at))}</strong>`;
  const on = runOn(state, job);
  // A job that ended before its end was kept says when it started instead.
  const under = [
    job.label_run || job.started_by ? startedBy(state, job) : "",
    named && !job.finished_at ? `started ${esc(stamp(job.created_at))}` : "",
  ].filter(Boolean);
  return `<tr data-run="run-${esc(job.id)}"><td>${first}${on ? `<small>${esc(on)}</small>` : ""}</td><td>${pill(tone, word)}</td><td>${esc(runResult(job))}</td><td>${esc(stamp(job.finished_at) || "–")}${under.length ? `<small>${under.join(" · ")}</small>` : ""}</td><td>${agentLink(`run-${job.id}`, "Open")}</td></tr>`;
}

// A completed or stopped label in the table of finished runs.
export function labelCells(item) {
  const { tone, word } = runState(item);
  const key = `label-${item.label_id}`;
  return `<tr data-run="${key}"><td><span class="run-title">${labelDot(item.color)}<strong>New label · ${esc(item.label)}</strong></span><small>${counted(item.cases, "case")}</small></td><td>${pill(tone, word)}</td><td>${item.accepted} accepted${item.model ? ` · ${esc(item.model.name)}` : ""}</td><td>–${item.by ? `<small>${esc(item.by)}</small>` : ""}</td><td><button type="button" class="link-button" data-action="agents-open" data-id="${key}">Open</button></td></tr>`;
}

// A table of runs under the heading with the id `title`: four columns at every width.
// `first` names its first column.
export const runsTable = (title, first, rows) =>
  `<div class="table-wrap finished-runs"><table aria-labelledby="${title}"><thead><tr><th scope="col">${first}</th><th scope="col">Outcome</th><th scope="col">Result</th><th scope="col">Ended</th><th scope="col"><span class="sr-only">Open</span></th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`;

// One job of an agent as a row, while it is queued or running.
export function jobRow(state, job, symbol, compact = false) {
  const key = `run-${job.id}`;
  const { tone, word } = jobState(job);
  const done = Number(job.progress) || 0;
  const by = job.label_run ? startedBy(state, job) : esc(job.started_by || "");
  return `<li class="run-row${compact ? " compact" : ""}" data-run="${esc(key)}" data-tone="${tone}">
    <div class="run-name"><div class="run-title"><span class="run-icon">${icon(symbol || "play")}</span>${agentLink(key, jobName(job.kind))}</div><div class="run-meta">${esc(runOn(state, job))}${by ? ` · ${by}` : ""}, ${esc(clock(job.created_at))}</div></div>
    <div class="run-progress"><div class="run-pipe"></div><div class="run-bar">${meter([["t", done]], `${jobName(job.kind)} ${percent(job)}`)}<span>${percent(job)}</span></div></div>
    <div class="run-stat">${pill(tone, word)}<p>${esc(job.progress_message || "")}</p></div>
    <div class="run-act"><button type="button" class="secondary" data-action="agents-open" data-id="${esc(key)}">View progress</button></div>
  </li>`;
}
