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

// One agent: a capability in one stage of the work. Every agent answers the same five
// questions in the same order: what it does, what it works on, what it produces and
// where that appears, what it needs, and what it sends out of the server. Beside them
// stand its start button and where New label uses it. Under them stand its latest
// result, where it has one, and its runs.

import { icon } from "./icons.js";
import {
  agentLink,
  button,
  counted,
  escapeHTML as esc,
  jobFinished,
  labelDot,
} from "./ui.js";
import {
  canPredict,
  diversityHint,
  generatedMasks,
  rankedCases,
  rankedReason,
  rankingGuide,
} from "./agents.js";
import { samples, sampleDimensions, viewerButtons } from "./workspace-lists.js";
import {
  STAGES,
  TICK,
  jobCells,
  jobState,
  labelCells,
  labelRow,
  pill,
  runJobs,
  runState,
  runsTable,
} from "./agent-parts.js";

// How many runs of an agent its page lists. Activity lists all jobs.
const RUNS = 8;
const names = (list) =>
  list.length < 2
    ? list.join("")
    : `${list.slice(0, -1).join(", ")} and ${list.at(-1)}`;

// The latest ranking of Case selection with its assign buttons, for the managers who
// rank cases. `note` says that nothing of the ranking is left, and `list` is the
// ranking.
export function rankingView(state) {
  if (!state.roles.includes("manager")) return { note: "", list: "" };
  const latest = [...state.jobs].reverse().find((j) => j.kind === "select");
  const ranked = rankedCases(state, latest);
  if (!ranked.length)
    return {
      note:
        latest?.status === "succeeded"
          ? '<p class="muted">No cases remain available in the previous ranking.</p>'
          : "",
      list: "",
    };
  const byId = new Map(samples(state).map((a) => [a.id, a]));
  const strategy = latest.request?.strategy;
  const showReason = !["representative", "cold_start", "random"].includes(
    strategy,
  );
  const filtered = ranked.length < latest.result.items.length;
  const rows = ranked.map((item, index) => {
    const asset = byId.get(item.asset_id);
    const dimensions = esc(sampleDimensions(asset));
    return `<tr data-work-mode="annotate">
      <td class="rank-number">${item.rank}</td>
      <td class="rank-sample"><strong>${esc(asset.name)}</strong>${!index ? `<span class="rank-start">${item.rank === 1 ? "Start here" : "Up next"}</span>` : ""}${showReason ? `<small>${dimensions}</small>` : ""}</td>
      <td class="rank-detail">${showReason ? rankedReason(item) : dimensions}${diversityHint(item)}</td>
      <td><div class="row-actions">${viewerButtons(state, asset)}${button("Assign", "work-ranked-one", asset.id)}</div></td>
    </tr>`;
  });
  return {
    note: "",
    list: `<section class="card case-ranking" aria-labelledby="ranking-title">
    <div class="section-heading">
      <h2 id="ranking-title">Ranked cases <span>${ranked.length}${filtered ? " left" : ""}</span></h2>
      ${button("Rank again", "work-rank")}
      <div class="toolbar">
        ${button("Assign all", "work-ranked")}
        ${
          canPredict(
            state,
            ranked.map((item) => item.asset_id),
            true,
          )
            ? button("Generate masks", "agent-ranked", latest.id, "primary")
            : ""
        }
      </div>
    </div>
    ${rankingGuide(
      strategy,
      ranked.some((item) => item.diversity != null),
      filtered,
    )}
    <table aria-labelledby="ranking-title">
      <thead><tr><th scope="col">Rank</th><th scope="col">Case</th><th scope="col">${showReason ? "Why selected" : "Image details"}</th><th scope="col">Actions</th></tr></thead>
      <tbody>${rows.join("")}</tbody>
    </table>
  </section>`,
  };
}

// What the agent needs, each with whether the project has it now, and where to get it.
const needs = (agent) =>
  `<ul class="need">${agent.needs
    .map(
      (need) =>
        `<li class="${need.ok ? "clear" : "waits"}"><i aria-hidden="true">${need.ok ? TICK : "!"}</i><div><span class="sr-only">${need.ok ? "Met:" : "Missing:"}</span> ${esc(need.text)}${!need.ok && need.page ? ` <button type="button" class="link-button" data-page="${need.page}">${esc(need.link)}</button>` : ""}</div></li>`,
    )
    .join("")}</ul>`;

// The five answers, in their order.
function answers(state, agent) {
  const [produces, page, link] = agent.produces;
  const masks = ["prepare", "check"].includes(agent.key)
    ? generatedMasks(state).length
    : 0;
  const waiting = masks
    ? ` ${counted(masks, "generated mask")} ${masks === 1 ? "waits" : "wait"} there now.`
    : "";
  return `<section class="card run-card kind-answers" aria-label="What ${esc(agent.title)} is"><dl class="answers">
    <div><dt>Does</dt><dd>${esc(agent.does)}</dd></div>
    <div><dt>Works on</dt><dd>${esc(agent.worksOn)}</dd></div>
    <div><dt>Produces</dt><dd>${esc(produces)}${esc(waiting)}${page ? ` <button type="button" class="link-button" data-page="${page}">${esc(link)}</button>` : ""}</dd></div>
    <div><dt>Needs</dt><dd>${needs(agent)}</dd></div>
    <div><dt>Sends out</dt><dd>${esc(agent.sends)}</dd></div>
  </dl></section>`;
}

// The start button, which opens the agent's preview, or why it cannot start here.
function start(state, agent) {
  const live = runJobs(state, agent.kinds).find((job) => !jobFinished(job));
  const act = agent.action
    ? `${button(agent.action[0], agent.action[1], agent.action[2] || "", "primary")}<p class="muted card-note">${agent.key === "correct" ? "It opens on your latest saved edit." : "You see what it would do, and confirm, before it starts."}</p>`
    : `<p class="agent-unavailable"><strong>Cannot start here.</strong> ${esc(agent.reason)}</p>`;
  return `<section class="card run-card kind-start" aria-labelledby="kind-start-title"><h3 id="kind-start-title">Start${agent.action ? `<span class="agent-ready">${esc(agent.ready)}</span>` : ""}</h3>
    ${live ? `<p class="kind-live">${pill("work", jobState(live).word)}${agentLink(`run-${live.id}`, "View progress")}</p>` : ""}
    ${act}
  </section>`;
}

// Where a round of New label uses the agent: its steps marked on the round, and the
// labels whose run leaves the step out, with why.
function uses(state, agent) {
  const used = new Set(agent.uses);
  const dots = STAGES.map(
    ([step], index) =>
      `${index ? "<u></u>" : ""}<i${used.has(step) ? ' class="h"' : ""}></i>`,
  ).join("");
  const places = STAGES.map(([step], index) => (used.has(step) ? index + 1 : 0))
    .filter(Boolean);
  const where = !places.length
    ? ""
    : places.length === STAGES.length
      ? `all ${STAGES.length} steps`
      : places.length === 1
        ? `step ${places[0]} of ${STAGES.length}`
        : `steps ${places[0]} to ${places.at(-1)} of ${STAGES.length}`;
  const stepNames = STAGES.filter(([step]) => used.has(step)).map(
    ([, name]) => name,
  );
  // The labels whose round leaves a step of this agent out, by the reason.
  const left = new Map();
  for (const item of state.labelAgents || [])
    for (const step of item.path || [])
      if (used.has(step.step) && step.state === "left_out")
        left.set(step.reason, [...(left.get(step.reason) || []), item]);
  const leftOut = [...left]
    .map(
      ([reason, items]) =>
        `<p class="muted card-note">Left out for ${names(items.map((item) => `${labelDot(item.color)}${agentLink(`label-${item.label_id}`, item.label)}`))}: ${esc(reason || "not said")}.</p>`,
    )
    .join("");
  const title =
    agent.key === "label" ? "A round of New label" : "Where New label uses it";
  return `<section class="card run-card kind-uses" aria-labelledby="kind-uses-title"><h3 id="kind-uses-title">${title}</h3>
    ${
      places.length
        ? `<div class="kind-round"><div class="mini" role="img" aria-label="${esc(`${where}: ${stepNames.join(", ")}`)}">${dots}</div><small>${where}${agent.optional ? " · optional" : ""}</small></div><p class="card-note">${esc(stepNames.join(" → "))}</p>${leftOut}`
        : `<p class="muted">${esc(agent.unused)}</p>`
    }
  </section>`;
}

// The runs of the agent, latest first. New label's are its labels: the ones under way
// as rows, and the ones that nothing waits for in the table.
function runs(state, agent) {
  if (agent.key === "label") {
    const labels = state.labelAgents || [];
    const live = labels.filter((item) => runState(item).tone !== "done");
    const done = labels.filter((item) => runState(item).tone === "done");
    return `<section class="agents-section" aria-labelledby="kind-runs-title">
      <div class="agents-heading"><h2 id="kind-runs-title">Runs of this agent</h2><p>${labels.length ? `${counted(labels.length, "label")}.` : "Not started for a label yet."}</p></div>
      ${live.length ? `<ul class="card run-rows">${live.map((item) => labelRow(state, item)).join("")}</ul>` : ""}
      ${done.length ? runsTable("kind-runs-title", "Run", done.map(labelCells)) : ""}
    </section>`;
  }
  if (!agent.kinds.length) return "";
  const all = runJobs(state, agent.kinds);
  return `<section class="agents-section" aria-labelledby="kind-runs-title">
    <div class="agents-heading"><h2 id="kind-runs-title">Runs of this agent</h2><p>${all.length ? `${all.length > RUNS ? `The latest ${RUNS} of ${all.length}` : counted(all.length, "run")}. <button type="button" class="link-button" data-page="activity">Activity</button> lists every job.` : "Not run yet in this project."}</p></div>
    ${
      all.length
        ? runsTable(
            "kind-runs-title",
            "Started",
            all.slice(0, RUNS).map((job) => jobCells(state, job, false)),
          )
        : ""
    }
  </section>`;
}

// One agent on a page of its own.
export function kindView(state, agent) {
  const ranking =
    agent.key === "select" ? rankingView(state) : { note: "", list: "" };
  return `<section class="kind" data-agent="${esc(agent.key)}" aria-label="${esc(agent.title)}">
    <p class="agents-sub kind-sub"><span class="agent-symbol">${icon(agent.icon)}</span>${esc(agent.description)}</p>
    <div class="kind-grid">${answers(state, agent)}<div class="kind-side">${start(state, agent)}${uses(state, agent)}</div></div>
    ${ranking.note ? `<div class="agents-section">${ranking.note}</div>` : ""}
    ${ranking.list ? `<div class="agents-section">${ranking.list}</div>` : ""}
    ${runs(state, agent)}
  </section>`;
}
