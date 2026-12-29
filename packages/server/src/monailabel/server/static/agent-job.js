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

// One run of an agent that is one job: a ranking, a batch of masks, a check, a second
// read, a training or a comparison. The page says which agent ran and when it started,
// how the run stands, how far it is, the latest lines of its log, and what it made.

import {
  agentLink,
  button,
  escapeHTML as esc,
  jobFinished,
  jobName,
} from "./ui.js";
import {
  TICK,
  clock,
  jobError,
  jobState,
  percent,
  runOn,
  runResult,
  startedBy,
} from "./agent-parts.js";

// How long a run took, or has taken so far when the page was drawn.
function lasted(job) {
  const end = job.finished_at ? new Date(job.finished_at) : null;
  if (!end) return "";
  const seconds = Math.round((end - new Date(job.created_at)) / 1000);
  if (!(seconds >= 1)) return "";
  if (seconds < 60) return `${seconds} s`;
  const minutes = Math.round(seconds / 60);
  return minutes < 60
    ? `${minutes} min`
    : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

// Whether the reader may cancel the job, by the rule of the Activity page.
const mayCancel = (state, job) =>
  state.roles.includes("manager") ||
  (state.cancellableAnnotationJobs || []).includes(job.kind);

// How the run stands, in one box: its progress while it works, what it made when it
// ended well, and why it did not where it ended badly.
function standing(state, job) {
  const { tone, word } = jobState(job);
  const name = jobName(job.kind);
  const details = (text, cls) => button(text, "agent-results", job.id, cls);
  if (!jobFinished(job))
    return `<div class="handoff work" role="status"><span class="handoff-mark" aria-hidden="true">${percent(job)}</span><div class="handoff-text"><strong>${esc(word)}</strong>${job.progress_message ? `<p>${esc(job.progress_message)}</p>` : ""}<progress value="${Number(job.progress) || 0}" max="1" aria-label="${esc(name)} progress"></progress></div>${mayCancel(state, job) ? `<div class="toolbar">${button("Cancel", "cancel", job.id)}</div>` : ""}</div>`;
  if (tone === "done")
    return `<div class="handoff done" role="status"><span class="handoff-mark" aria-hidden="true">${TICK}</span><div class="handoff-text"><strong>Done · ${esc(runResult(job))}</strong></div><div class="toolbar">${details("View results", "primary")}</div></div>`;
  return `<div class="handoff stop" role="status"><span class="handoff-mark" aria-hidden="true">!</span><div class="handoff-text"><strong>${esc(word)}</strong>${jobError(job) ? `<p>${esc(jobError(job))}</p>` : ""}</div><div class="toolbar">${details("View details", "secondary")}</div></div>`;
}

// The latest lines of the run's log, where the reader may read it.
function logCard(job, log) {
  const lines = (log?.entries || []).map(
    (entry) =>
      `${new Date(entry.created_at).toLocaleTimeString()} ${entry.level === "error" ? "ERROR " : ""}${entry.message}`,
  );
  const total = log?.total_lines || 0;
  return `<section class="card run-card job-log" aria-labelledby="job-log-title"><h3 id="job-log-title">Log</h3>
    ${
      lines.length
        ? `<pre class="code" tabindex="0" aria-label="Latest log lines of ${esc(jobName(job.kind))}">${esc(lines.join("\n"))}</pre>
    <p class="muted card-note">${total > lines.length ? `The last ${lines.length} of ${total.toLocaleString()} lines.` : `${lines.length === 1 ? "1 line" : `${lines.length} lines`}.`}${jobFinished(job) ? "" : " They are read again while the work goes on."}</p>`
        : `<p class="muted">${log ? "The run wrote no log line." : "No log to show."}</p>`
    }
  </section>`;
}

// One job of an agent. `agent` is the agent it is a run of, and `detail` what the page
// read for it beside the project's data: the latest lines of its log.
export function jobView(state, job, agent, detail) {
  const key = `run-${job.id}`;
  const { tone } = jobState(job);
  const log = detail?.key === key ? detail.log : null;
  const on = runOn(state, job);
  const facts = [
    `Started ${esc(clock(job.created_at))}`,
    job.label_run
      ? `a step of ${startedBy(state, job)}`
      : job.started_by
        ? `by ${esc(job.started_by)}`
        : "",
    esc(on),
  ].filter(Boolean);
  const took = lasted(job);
  const rows = [
    ["Agent", agent ? agentLink(agent.key, agent.title) : esc(jobName(job.kind))],
    ["Works on", esc(on) || "–"],
    ["Started", esc(new Date(job.created_at).toLocaleString())],
    [
      "Ended",
      job.finished_at
        ? `${esc(new Date(job.finished_at).toLocaleString())}${took ? ` · ${took}` : ""}`
        : jobFinished(job)
          ? "–"
          : "Not yet",
    ],
    [
      "Result",
      jobFinished(job) ? esc(runResult(job)) || "–" : "Not yet",
    ],
  ];
  return `<section class="run job-run" data-agent="${esc(key)}" data-tone="${tone}" aria-label="${esc(jobName(job.kind))}">
    <div class="run-head"><p class="run-facts">${facts.join(" · ")}</p></div>
    ${standing(state, job)}
    <div class="job-cards">
      <section class="card run-card" aria-labelledby="job-facts-title"><h3 id="job-facts-title">This run</h3>
        <dl class="kv">${rows.map(([name, value]) => `<div><dt>${name}</dt><dd>${value}</dd></div>`).join("")}</dl>
      </section>
      ${logCard(job, log)}
    </div>
  </section>`;
}
