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

// One run of New label: one label on its way through the four stages. The page says
// where the run is, what is happening, what needs a person, and what it produced, in
// that order. Every fact is the server's; the page decides nothing. A manager reads the
// counts, the record and the rules here. Every other member reads where the label
// stands and what waits for them.

import {
  agentLink,
  button,
  counted,
  escapeHTML as esc,
  jobFinished,
  jobName,
} from "./ui.js";
import {
  STAGES,
  STEP_NAMES,
  TICK,
  actionButton,
  clock,
  edited,
  stamp,
  jobError,
  meter,
  needsManager,
  percent,
  pill,
  readerAction,
  runJobs,
  runLine,
  runResult,
  runState,
} from "./agent-parts.js";
import { compared, goingView } from "./label-agent.js";
import { viewerButtons } from "./workspace-lists.js";

// How many of the latest events the overview lists. The Activity tab lists all.
const LATEST = 7;
// How many names an event lists before it counts the rest.
const NAMED = 3;
// What a step led to is kept by the work itself, whose clock may be a moment ahead of
// the note that the step was taken.
const SLACK = 10000;
// The series of the chart of scores: the label's versions, and the model they are
// compared with. Checked as a pair for colour-blind and for full colour vision.
const SERIES = ["#0a8f7f", "#6d5bd0"];
// The steps of the dialog that are the work of each step of a round.
const CONFIRMS = {
  annotate: ["first"],
  check: ["check"],
  train: ["train"],
  compare: ["compare"],
};

// What images were sent out for, as the dialog names it.
const SENT_FOR = {
  annotate: "Annotation",
  classify: "Classification",
  check: "Check",
  locate: "Finding the label",
};
// The parts of a run's page, in order, by the names the address keeps.
export const RUN_TABS = [
  ["overview", "Overview"],
  ["cases", "Cases"],
  ["model", "Model"],
  ["activity", "Activity"],
  ["settings", "Settings"],
];

// How a case stands, as a state of the page: its tone and its word.
const CASE_STATES = {
  waiting: ["idle", "No mask yet"],
  generated: ["wait", "Waits for a person"],
  submitted: ["wait", "In review"],
  accepted: ["done", "Accepted"],
  other: ["idle", "Other labels"],
};
// The order a list of cases takes: what waits for a person first, what is done last.
const CASE_ORDER = ["generated", "submitted", "waiting", "accepted", "other"];
// The place of a case in the label's training.
const CASE_ROLES = {
  training: "Training",
  held_out: "Held out",
  evaluation_only: "Evaluation only",
  unassigned: "No place yet",
};
// A case that the run counts: one that is neither kept for evaluation alone nor
// annotated for other labels.
const counted_in = (c) =>
  c.membership !== "evaluation_only" && c.state !== "other";
// The filters of the cases, each with what it keeps.
export const CASE_FILTERS = [
  ["all", "All", counted_in],
  ["waiting", "No mask yet", (c) => counted_in(c) && c.state === "waiting"],
  [
    "generated",
    "Wait for a person",
    (c) => counted_in(c) && c.state === "generated",
  ],
  ["submitted", "In review", (c) => counted_in(c) && c.state === "submitted"],
  ["accepted", "Accepted", (c) => counted_in(c) && c.state === "accepted"],
  ["held_out", "Held out", (c) => counted_in(c) && c.membership === "held_out"],
  ["outside", "Not in this run", (c) => !counted_in(c)],
];
// How many cases the table lists at once.
const LISTED = 100;

const dice = (value, digits = 3) => Number(value).toFixed(digits);
const plural = (n, one, many) => (n === 1 ? one : many);
// A name that may be long, cut where its box ends, with the whole of it as its title.
const cut = (text) =>
  `<span class="cut" title="${esc(text)}">${esc(text)}</span>`;

// How long work took, from when it was started to when it ended.
function took(job) {
  if (!job?.finished_at) return "";
  const seconds = Math.round(
    (new Date(job.finished_at) - new Date(job.created_at)) / 1000,
  );
  // Work that took no time to speak of says nothing of it.
  if (!(seconds >= 1)) return "";
  if (seconds < 60) return `${seconds} s`;
  const minutes = Math.round(seconds / 60);
  return minutes < 60
    ? `${minutes} min`
    : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

// The line under the page's title: when the run began, its round, under whom it goes
// on and what makes its masks. A manager turns going on by itself off and on here, and
// opens the part of the page that lists the settings.
function head(state, item, status) {
  const manager = state.roles.includes("manager");
  const paused = item.state === "paused";
  const facts = [
    item.started_at ? `Started ${clock(item.started_at)}` : "",
    `round ${item.round}`,
    item.on && item.by ? `under ${item.by}` : "",
    status?.route === "known" && status.specialist
      ? `masks by ${status.specialist.name} on this server`
      : status?.hosted
        ? `first masks with ${status.hosted.name}`
        : "",
  ].filter(Boolean);
  return `<div class="run-head">
    <p class="run-facts">${esc(facts.join(" · "))}</p>
    ${
      manager && status?.agent
        ? `<div class="toolbar">
            ${paused || status.refusal ? "" : goingView(status, "agent-going-state")}
            ${status.refusal ? "" : button("Settings", "agents-tab", "settings")}
            ${paused ? button("Resume run", "agent-resume", item.label_id, "primary") : button("Stop run", "agent-stop", item.label_id)}
            ${button("Delete run", "agent-delete", item.label_id, "danger")}
          </div>`
        : ""
    }
  </div>`;
}

// How the label and its model stand, in one line.
function standingLine(item, status, record) {
  const cases =
    item.cases && item.accepted === item.cases
      ? "every case is accepted"
      : `${item.accepted} of ${counted(item.cases, "case")} accepted`;
  const candidate = status?.candidate;
  // The score beside what the run asks of a local model. Which model is used is not
  // the run's to say: people choose it.
  // A label with more than one version says which one the score is of.
  const versions = record?.versions || [];
  const numbered =
    versions.length > 1 &&
    versions.find((one) => one.model_id === candidate?.model_id);
  const name = numbered
    ? `${candidate.name} v${numbered.number}`
    : candidate?.name;
  const model = candidate
    ? candidate.dice == null
      ? `${name} is not compared yet`
      : `${name} scored ${dice(candidate.dice)} (needs ${dice(status.settings.dice_floor, 2)})`
    : item.model?.name || "";
  return [cases, model].filter(Boolean).join(" · ");
}

// The handoff: the one place that says what the run needs from a person, with the
// button that fits the reader. Work under way is no handoff, and says how far it is.
function banner(state, item, status, hasLog, record) {
  const manager = state.roles.includes("manager");
  const reviews = manager || state.roles.includes("reviewer");
  const key = `label-${item.label_id}`;
  const { tone, word } = runState(item);
  // A job has a page of its own where it is a run that the reader is shown.
  const listed = (id) => runJobs(state).some((job) => job.id === id);
  // `text`, `buttons` and `extra` are markup.
  const box = (cls, mark, title, text = "", buttons = "", extra = "") =>
    `<div class="handoff ${cls}" role="status"><span class="handoff-mark" aria-hidden="true">${mark}</span><div class="handoff-text"><strong>${esc(title)}</strong>${text ? `<p>${text}</p>` : ""}${extra}</div>${buttons ? `<div class="toolbar">${buttons}</div>` : ""}</div>`;
  if (item.state === "paused")
    return box(
      "paused",
      "Ⅱ",
      "Run stopped",
      "A manager can resume this run. Existing masks are still available in My Work and Reviews.",
    );
  if (item.job) {
    const job = item.job;
    return box(
      "work",
      percent(job),
      `${STEP_NAMES[job.step] || jobName(job.kind)} · ${jobName(job.kind)}`,
      esc(job.message || ""),
      `${listed(job.id) ? button("View progress", "agents-open", `run-${job.id}`) : ""}${manager ? button("Cancel", "cancel", job.id) : ""}`,
      // The log under the banner carries the bar, where the reader may read the log.
      hasLog
        ? ""
        : `<progress value="${Number(job.progress) || 0}" max="1" aria-label="${esc(jobName(job.kind))} progress"></progress>`,
    );
  }
  const step = STEP_NAMES[item.takes || item.step] || "";
  const confirm = manager
    ? button(
        `Confirm: ${step}`,
        "agent-label",
        `${item.label_id}:${item.takes || item.step}`,
        "primary",
      )
    : "";
  if (tone === "work")
    return box("work", "…", `Starts: ${step}`, esc(item.sentence));
  if (word === "Waiting for review" || word === "Waiting for people") {
    const waiting = item.generated + item.submitted;
    const action = readerAction(state, item);
    const skipped =
      manager &&
      item.on &&
      item.generated &&
      status?.settings.auto_accept &&
      status.checks.unchecked &&
      !status.sharing_approved &&
      item.path.some(
        (part) => part.step === "check" && part.state === "left_out",
      );
    const canCheck =
      skipped && status.steps.some((s) => s.action === "check" && s.available);
    const title =
      word === "Waiting for people"
        ? "Cases of this label are held by people’s work"
        : [
            item.generated
              ? `${counted(item.generated, "generated mask")} ${plural(item.generated, "waits", "wait")} for a person${edited(item)}`
              : "",
            item.submitted
              ? `${counted(item.submitted, "submitted case")} ${plural(item.submitted, "waits", "wait")} for review`
              : "",
          ]
            .filter(Boolean)
            .join(" · ");
    const buttons = [
      action.page ? actionButton(key, action) : "",
      canCheck
        ? button("Preview check", "agent-label", `${item.label_id}:check`)
        : "",
      item.submitted && reviews && action.page !== "review"
        ? '<button type="button" class="secondary" data-page="review" data-review-filter="pending">Open review queue</button>'
        : "",
      item.generated && action.page !== "work"
        ? '<button type="button" class="secondary" data-page="work">Open My Work</button>'
        : "",
    ];
    return box(
      "wait",
      waiting || "!",
      title,
      skipped
        ? status.hosted
          ? "Auto-accept needs a vision check. Automatic image sharing is off."
          : "Auto-accept needs a vision check. No vision model is connected."
        : esc(word === "Waiting for people" ? item.sentence : item.next || ""),
      buttons.join(""),
    );
  }
  if (tone === "stop")
    // Why it stopped, and the work that ended badly. The button says what to do.
    return box(
      "stop",
      "!",
      `Stopped at: ${step}`,
      `${esc(item.reason || item.sentence)}${item.stopped_job && listed(item.stopped_job) ? ` ${agentLink(`run-${item.stopped_job}`, "View the job")}` : ""}`,
      confirm,
    );
  if (tone === "done")
    return box("done", TICK, `Done · ${standingLine(item, status, record)}`);
  // A manager is needed: to approve, or to confirm the next step by hand.
  return box(
    "wait",
    "!",
    item.state === "off"
      ? `A manager confirms the next step: ${step}`
      : "Waits for a manager",
    esc(
      item.state === "off" ? status?.sentence || item.sentence : item.sentence,
    ),
    confirm,
  );
}

// What each step of the round counts, in at most two short lines of markup. A member
// who does not manage the project reads the counts that the run's row shows everyone.
function captions(item, status, record) {
  const made = item.generated + item.submitted + item.accepted;
  const waiting = item.generated + item.submitted;
  const s = status?.settings;
  const candidate = status?.candidate;
  const groups = status?.groups;
  const version = record?.versions.at(-1);
  const by =
    status?.route === "known" && status.specialist
      ? status.specialist.name
      : status?.hosted?.name || "";
  const lines = {
    start: [
      counted(item.cases, "case"),
      status ? `${status.held_out_assets.length} held out` : "",
    ],
    annotate: [`${made} of ${item.cases} masks`, by ? cut(by) : ""],
    check: status
      ? status.checks.masks
        ? [
            `${status.checks.masks} checked`,
            status.checks.unchecked
              ? `${status.checks.unchecked} not checked`
              : "",
          ]
        : ["optional"]
      : [],
    review: [
      `${item.accepted} accepted`,
      `${waiting} ${plural(waiting, "waits", "wait")}`,
    ],
    train: status
      ? candidate
        ? [
            version
              ? `v${version.number} · ${counted(version.training_groups, "group")}`
              : cut(candidate.name),
          ]
        : [`at ${s.train_at} groups`, `${groups.accepted} accepted`]
      : item.model
        ? [cut(item.model.name)]
        : [],
    compare: status
      ? candidate?.dice == null
        ? [
            // The groups a comparison can score: not the ones the model's own masks began.
            `${groups.scorable_held_out ?? groups.accepted_held_out} of ${s.min_held_out} held out`,
            `needs ${dice(s.dice_floor, 2)}`,
          ]
        : [dice(candidate.dice), `needs ${dice(s.dice_floor, 2)}`]
      : [],
  };
  for (const step of item.path)
    if (step.state === "left_out")
      lines[step.step] = ["Left out", cut(step.reason || "")];
  return lines;
}

// The round under way, step by step and grouped by stage, with the line that says how
// the rounds go on. A step that a manager can confirm now opens the dialog on it.
function pipeline(item, status, record) {
  const { tone } = runState(item);
  const lines = captions(item, status, record);
  const waiting = item.generated + item.submitted;
  const steps = item.path
    .map((step, index) => {
      const now = step.state === "now";
      const mark =
        step.state === "done"
          ? TICK
          : step.state === "left_out"
            ? "–"
            : now && step.step === "review" && waiting
              ? waiting
              : "";
      const state = {
        done: "done",
        now: tone === "done" ? "done" : "now",
        ahead: "ahead",
        left_out: "skip",
      }[step.state];
      const confirms = (status?.steps || []).find(
        (one) =>
          one.available && (CONFIRMS[step.step] || []).includes(one.action),
      );
      const name = confirms
        ? `<button type="button" class="link-button" data-action="agent-label" data-id="${item.label_id}:${confirms.action}" title="Confirm: ${esc(STEP_NAMES[confirms.action])}">${STAGES[index][1]}</button>`
        : STAGES[index][1];
      return `<li class="pipe-step ${state}${now ? ` ${tone}` : ""}${index && item.path[index - 1].state !== "ahead" && step.state !== "ahead" ? " reached" : ""}"${now ? ' aria-current="step"' : ""} data-step="${step.step}"><span class="pipe-node" aria-hidden="true">${mark}</span><b>${name}</b>${(
        lines[step.step] || []
      )
        .filter(Boolean)
        .map((line) => `<small>${line}</small>`)
        .join("")}</li>`;
    })
    .join("");
  const next = !item.left
    ? "no case is left without a mask"
    : item.left <= item.per_round
      ? `the next round takes the last ${counted(item.left, "case")}`
      : `every round takes the next ${counted(item.per_round, "case")} · ${item.left} are left`;
  return `<section class="card pipe-card" aria-label="The round under way">
    <div class="pipe">
      <div class="pipe-stage data" aria-hidden="true">Data</div><div class="pipe-stage annotation" aria-hidden="true">Annotation</div><div class="pipe-stage quality" aria-hidden="true">Quality</div><div class="pipe-stage learning" aria-hidden="true">Learning</div>
      <ol class="pipe-steps" role="list">${steps}</ol>
      <div class="pipe-loop"><em><span aria-hidden="true">↺</span> round ${item.round} of about ${item.rounds_about} · ${next}</em></div>
    </div>
  </section>`;
}

// The cases of the label as one bar, with what each part counts.
function casesCard(item, status, record = null) {
  const all = item.cases || 0;
  const none = Math.max(
    0,
    all - item.accepted - item.generated - item.submitted,
  );
  const share = (n) => (all ? n / all : 0);
  const parts = [
    ["t", item.accepted, "Accepted"],
    ["a", item.generated, "Wait for a person"],
    ["b", item.submitted, "In review"],
    ["g", none, "No mask yet"],
  ];
  // A held-out mask that began as a mask of the label's own model cannot score it.
  const begun = status
    ? status.groups.accepted_held_out -
      (status.groups.scorable_held_out ?? status.groups.accepted_held_out)
    : 0;
  const held = status
    ? `<p class="muted card-note">Held out for the comparison: ${status.groups.accepted_held_out} of ${status.groups.held_out} groups are accepted; a comparison needs ${status.settings.min_held_out}. They are never trained on.${begun ? ` The accepted masks of ${counted(begun, "group")} began as the model’s own, so ${begun === 1 ? "it is" : "they are"} not scored.` : ""}</p>`
    : "";
  const prior = record?.corrections.filter(
    (c) =>
      !c.evaluation_only &&
      Date.parse(c.accepted_at) < Date.parse(record.rounds[0]),
  ).length;
  const context = [
    prior ? `${prior} accepted before start` : "",
    status?.cases.evaluation_only
      ? `${counted(status.cases.evaluation_only, "evaluation-only case")} excluded`
      : "",
  ]
    .filter(Boolean)
    .join(" · ");
  return `<section class="card run-card run-cases" aria-labelledby="run-cases-title"><h3 id="run-cases-title">Cases${status ? ` ${partLink("cases", "All cases")}` : ""}</h3>
    ${meter(
      parts.map(([tone, n]) => [tone, share(n)]),
      parts.map(([, n, name]) => `${name} ${n}`).join(", "),
      "tall",
    )}
    <ul class="legend">${parts.map(([tone, n, name]) => `<li><i class="${tone}"></i>${name}<b>${n}</b></li>`).join("")}</ul>
    ${context ? `<p class="muted card-note">${esc(context)}</p>` : ""}
    ${held}
  </section>`;
}

// The score that a version stands on: its latest comparison, else the score from when
// it was trained.
const standingScore = (version) =>
  [...version.scores].reverse().find((s) => s.kind === "comparison") ||
  version.scores.at(-1) ||
  null;

// The held-out score of each version in the order they were trained, the score the
// run asks of a local model, and how the model it is compared with scored on the same cases. The
// plot is as wide as its card and always as high: its places across are shares of the
// width, so its words keep the size of the page's small text. Each version's score
// stands at its point, the compared model is named at the left end of its line and
// the needed score at the right end of its own, so that neither covers the other.
export function scoreChart(versions, floor, large = false) {
  const points = versions
    .map((version) => ({ version, score: standingScore(version) }))
    .filter((point) => point.score);
  if (!points.length) return "";
  const against = points.filter((p) => p.score.baseline_dice != null);
  const values = [
    ...points.map((p) => p.score.dice),
    ...against.map((p) => p.score.baseline_dice),
    floor,
  ];
  const low = Math.max(0, Math.floor((Math.min(...values) - 0.05) * 10) / 10);
  const H = large ? 220 : 160;
  const [T, B] = [24, 24];
  const at = (p) => points.indexOf(p);
  const x = (index) =>
    `${(points.length === 1 ? 50 : 16 + (index * 74) / (points.length - 1)).toFixed(2)}%`;
  const y = (value) => T + (1 - (value - low) / (1 - low)) * (H - T - B);
  const px = (value) => value.toFixed(1);
  const step = 1 - low > 0.5 ? 0.2 : 0.1;
  const ticks = [];
  for (let tick = 1; tick > low - 1e-9; tick -= step) ticks.push(tick);
  const grid = ticks
    .map(
      (tick) =>
        `<line class="chart-grid" x1="0" x2="100%" y1="${px(y(tick))}" y2="${px(y(tick))}"/><text class="chart-tick" x="0" y="${px(y(tick) + 4)}">${tick.toFixed(1)}</text>`,
    )
    .join("");
  // A series as the lines between its points. One point alone is a point.
  const line = (items, value, colour) =>
    items
      .slice(1)
      .map(
        (p, index) =>
          `<line class="chart-line" stroke="${colour}" x1="${x(at(items[index]))}" y1="${px(y(value(items[index])))}" x2="${x(at(p))}" y2="${px(y(value(p)))}"/>`,
      )
      .join("");
  const dots = (items, value, colour, says) =>
    items
      .map((p) => {
        const cx = x(at(p));
        const cy = px(y(value(p)));
        return `<g class="chart-dot"><circle cx="${cx}" cy="${cy}" r="4.5" fill="${colour}"/><circle class="chart-hit" cx="${cx}" cy="${cy}" r="12"><title>${esc(says(p))}</title></circle></g>`;
      })
      .join("");
  // A version's score stands on the side of its point that the compared model is not.
  const under = (p) =>
    p.score.baseline_dice != null && p.score.baseline_dice >= p.score.dice;
  const every = Math.ceil(points.length / 6);
  const scores = points
    .map((p, index) =>
      index % every && index !== points.length - 1
        ? ""
        : `<text class="chart-value" x="${x(index)}" y="${px(y(p.score.dice) + (under(p) ? 18 : -10))}" text-anchor="middle">v${p.version.number} ${dice(p.score.dice)}</text>`,
    )
    .join("");
  const first = against[0];
  const name = first
    ? `<text class="chart-name" x="${x(at(first))}" dx="9" y="${px(y(first.score.baseline_dice) + (under(first) ? -8 : 16))}">${esc(first.score.baseline)} ${dice(first.score.baseline_dice)}</text>`
    : "";
  // The needed score is named on the side of its line where fewer scores are close.
  const last = points.at(-1).score;
  const near = [last.dice, last.baseline_dice].filter(
    (value) => value != null && Math.abs(value - floor) < 0.08,
  );
  const above = near.filter((value) => value >= floor).length;
  const below = near.length - above;
  const needUnder = above === below ? last.dice >= floor : above > below;
  const need = `<line class="chart-need" x1="0" x2="100%" y1="${px(y(floor))}" y2="${px(y(floor))}"/><text class="chart-need-label" x="100%" y="${px(y(floor) + (needUnder ? 14 : -6))}" text-anchor="end">needed ${dice(floor, 2)}</text>`;
  const said = (p) =>
    `v${p.version.number} · Dice ${dice(p.score.dice)} on ${counted(p.score.cases, "held-out case")}${p.score.kind === "training" ? ", when it was trained" : ""}`;
  const baseline = against.at(-1)?.score.baseline;
  // Whether the compared model's Dice is of some of a version's cases only, and the
  // latest version beside which it has none: its Dice of masks that began as its own
  // would be agreement with itself.
  const some = against.some((p) => p.score.baseline_cases != null);
  const beside = compared(last);
  const unscored = beside && beside.value == null ? beside : null;
  const key = (colour) =>
    `<svg viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="4.5" fill="${colour}"/></svg>`;
  return `<figure class="score-chart${large ? " large" : ""}">
    <figcaption>Dice on held-out cases, by version</figcaption>
    <svg width="100%" height="${H}" role="img" aria-label="${esc(points.map(said).join("; "))}. This run asks for ${dice(floor, 2)}.">
      ${grid}
      ${line(against, (p) => p.score.baseline_dice, SERIES[1])}
      ${need}
      ${line(points, (p) => p.score.dice, SERIES[0])}
      ${dots(against, (p) => p.score.baseline_dice, SERIES[1], (p) => `${p.score.baseline} · Dice ${dice(p.score.baseline_dice)} ${p.score.baseline_cases == null ? `on the same cases as v${p.version.number}` : `${compared(p.score).where}, of the cases of v${p.version.number}`}`)}
      ${dots(points, (p) => p.score.dice, SERIES[0], said)}
      ${name}${scores}
    </svg>
    ${baseline ? `<ul class="chart-legend"><li>${key(SERIES[0])}Local model</li><li>${key(SERIES[1])}${esc(baseline)}, ${some ? "on the cases whose accepted masks did not begin as its own" : "on the same cases"}</li></ul>` : ""}
    ${unscored ? `<p class="chart-note">${esc(unscored.name)} is not scored: ${unscored.where}.</p>` : ""}
  </figure>`;
}

// What a comparison says of the model that a version was compared with, as a line.
function besideLine(score) {
  const beside = compared(score);
  if (!beside) return "";
  if (beside.value == null)
    return `${beside.name} has no score of its own: ${beside.where}`;
  return beside.against == null
    ? `${beside.name} scored ${beside.value} ${beside.where}`
    : `${beside.name} scored ${beside.value} and this version ${beside.against} ${beside.where}`;
}

// A part of the page as a link, where a card shows the short of it.
const partLink = (tab, text) => button(text, "agents-tab", tab, "link-button");

// How the latest version stands, in the server's sentence.
function standingNote(item, status) {
  const standing = status?.candidate
    ? status.candidate.sentence
    : item.standing ||
      (status
        ? `No version is trained yet. Training starts at ${status.settings.train_at} accepted patient groups.`
        : "No version is trained yet.");
  return `<p class="card-note">${esc(standing)}</p>`;
}

// The local model: how each version scored, and how the latest stands.
function modelCard(item, status, record) {
  const chart = record
    ? scoreChart(record.versions, status.settings.dice_floor)
    : "";
  return `<section class="card run-card run-model" aria-labelledby="run-model-title"><h3 id="run-model-title">Local model${record?.versions.length ? ` ${partLink("model", "Versions")}` : ""}</h3>
    ${chart}
    ${standingNote(item, status)}
  </section>`;
}

// The Model part: the chart of every version, how the latest stands, and the versions
// as a table, latest first. Which of them is used is chosen where people annotate.
function modelTab(item, status, record) {
  const candidate = status.candidate;
  const rows = [...record.versions].reverse().map((version) => {
    const score = standingScore(version);
    const change = version.made_default.at(-1);
    // How the latest version stands against what the run asks. An earlier release of
    // New label also made a version the default: that is kept as what happened.
    const word =
      candidate?.model_id !== version.model_id
        ? "Earlier version"
        : candidate.dice == null
          ? "Not compared yet"
          : candidate.passes
            ? "Meets what this run asks"
            : "Below what this run asks";
    const changed = change
      ? `Was made the default ${clock(change.at)}${change.replaced ? `, in place of ${change.replaced}` : ""}${change.restored ? " · the previous default was restored" : ""}`
      : "";
    // What the score stands beside: the model the label had, or on the route of a new
    // label how close its first annotations were to the accepted masks.
    const beside = compared(score);
    const against = beside
      ? beside.value == null
        ? `${esc(beside.name)} not scored<small>${beside.where}</small>`
        : `${esc(beside.name)} ${beside.value}<small>${beside.against == null ? "" : `against ${beside.against} `}${beside.where}</small>`
      : score?.first_dice != null
        ? `First annotations ${dice(score.first_dice)}<small>on ${counted(score.first_cases, "case")}</small>`
        : "–";
    const scored = score
      ? `<strong>${dice(score.dice)}</strong><small>${counted(score.cases, "case")}${score.kind === "training" ? " · when it was trained" : ""}${score.dice_floor == null ? "" : ` · needed ${dice(score.dice_floor, 2)}`}</small>${score.own_cases ? `<small>${counted(score.own_cases, "other case")} not scored: ${score.own_cases === 1 ? "its mask" : "their masks"} began as the model’s own</small>` : ""}${score.lowest_dice == null ? "" : `<small>Lowest case ${dice(score.lowest_dice)}${score.case_floor == null ? "" : ` · needed ${dice(score.case_floor, 2)}`}</small>`}`
      : "Not compared";
    return `<tr data-version="${version.number}"><td data-th="Version"><strong>v${version.number}</strong><small>${esc(clock(version.created_at))}</small></td><td data-th="Trained on">${counted(version.training_groups, "patient group")}</td><td data-th="Dice on held-out cases">${scored}</td><td data-th="Compared with">${against}</td><td data-th="Standing">${word}${changed ? `<small>${esc(changed)}</small>` : ""}</td></tr>`;
  });
  const heads = [
    "Version",
    "Trained on",
    "Dice on held-out cases",
    "Compared with",
    "Standing",
  ];
  return `<div class="run-tab" data-tab="model">
    <section class="card run-card" aria-labelledby="run-model-title"><h3 id="run-model-title">Local model <button type="button" class="link-button" data-page="models">Open Models</button></h3>
      ${scoreChart(record.versions, status.settings.dice_floor, true)}
      ${standingNote(item, status)}
    </section>
    ${
      rows.length
        ? `<section class="agents-section" aria-labelledby="run-versions-title"><div class="agents-heading"><h2 id="run-versions-title">Versions</h2><p>${counted(rows.length, "version")}, the latest first.</p></div>
      <div class="table-wrap run-table"><table aria-labelledby="run-versions-title"><thead><tr>${heads.map((head) => `<th scope="col">${head}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div></section>`
        : ""
    }
  </div>`;
}

// Whether images of the label leave the server, and under whose approval.
function leavesServer(status) {
  if (!status.sends_host) return "Never";
  if (!status.sharing_approved) return "Only when a manager confirms";
  return `To ${status.hosted.name} at ${status.sends_host}, approved by ${status.sends_by}`;
}

function acceptanceRule(item, status) {
  if (!status.settings.auto_accept) return "Never";
  if (!status.hosted) return "Needs a vision model";
  if (!item.on || !status.sharing_approved)
    return "Manager must start a vision check";
  return "Training cases that pass every check";
}

// The rules that this run goes by, each as a value. The Settings part lists them all.
function rulesCard(item, status) {
  const s = status.settings;
  const rows = [
    ["Images leave the server", leavesServer(status)],
    ["Goes on by itself", item.on ? "On" : "Off"],
    ["Accepts without a person", acceptanceRule(item, status)],
    ["Cases per batch", `Up to ${item.per_round}`],
    ["Training starts at", `${s.train_at} accepted groups`],
    [
      "Score asked of a local model",
      `${dice(s.dice_floor, 2)}${s.case_floor ? ` · every case ${dice(s.case_floor, 2)}` : ""}`,
    ],
  ];
  return `<section class="card run-card run-rules" aria-labelledby="run-rules-title"><h3 id="run-rules-title">Rules of this run ${partLink("settings", "All settings")}</h3>
    <dl class="kv">${rows.map(([name, value]) => `<div><dt>${name}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl>
    ${button("Change batch size", "agent-batch-size", item.label_id, "link-button")}
  </section>`;
}

// A step that New label took, said by what came of it: what it is called while its
// work goes on, when that ended well, and as the subject of how it ended badly.
// "rest" and "default" are steps that an earlier release took: New label no longer
// chooses which model is used, and the record keeps what it did then.
const STEP_SAID = {
  first: ["Making masks", "Made masks", "Making masks"],
  rest: [
    "Making masks with the local model",
    "Made masks with the local model",
    "Making masks with the local model",
  ],
  check: [
    "Checking generated masks",
    "Checked generated masks",
    "The check of generated masks",
  ],
  train: ["Training", "Trained a version", "Training"],
  compare: [
    "Comparing on held-out cases",
    "Compared on held-out cases",
    "The comparison",
  ],
  default: [
    "Making the version the default",
    "Made the version the default",
    "Making the version the default",
  ],
};
// How the job of a step ended, where it did not end well.
const ENDED_BADLY = {
  failed: "failed",
  cancelled: "was cancelled",
  interrupted: "was interrupted by a restart of the server",
};

// Everything the record says happened, latest first, each with the round it was in.
// A step that New label took by itself and what came of it are one event: a training
// and its version, a comparison and its score. An acceptance is a person's unless the
// record says otherwise. The handoff of now stands first, unless the step that ended
// badly already says it.
export function events(state, item, record, whole = false) {
  const rounds = record.rounds.map((began) => new Date(began).getTime());
  const time = (value) => new Date(value).getTime();
  const round = (value) =>
    rounds.length ? rounds.filter((began) => began <= time(value)).length : 1;
  const jobs = new Map(state.jobs.map((job) => [job.id, job]));
  const joined = (...parts) => parts.filter(Boolean).join(" · ");
  // Under whom a step was taken is said where that is not the account the run goes on
  // under, which the head of the page names.
  const self = (step) =>
    joined(
      step.by && step.by !== item.by ? `Under ${step.by}’s confirmation` : "",
      step.again ? "Started once more after a restart of the server" : "",
    );
  const byTime = (a, b) => time(a.at) - time(b.at);
  // What the steps lead to, each kind in the order it happened.
  const outcomes = {
    train: record.versions
      .map((version) => ({ at: version.created_at, version }))
      .sort(byTime),
    compare: record.versions
      .flatMap((version) =>
        version.scores
          .filter((score) => score.kind === "comparison")
          .map((score) => ({ at: score.at, version, score })),
      )
      .sort(byTime),
    default: record.versions
      .flatMap((version) =>
        (version.made_default || []).map((change) => ({
          at: change.at,
          version,
          change,
        })),
      )
      .sort(byTime),
  };
  const stepOf = new Map();
  const list = [];
  // The full timeline also says which steps are held and why.
  if (whole) {
    for (const step of record.held || [])
      list.push({
        at: step.at,
        who: "hold",
        text: `Held: ${STEP_NAMES[step.action] || step.action}`,
        small: joined(step.held, self(step)),
        reason: step.held,
      });
  }
  for (const step of record.taken) {
    const job = jobs.get(step.job_id);
    const bad = ENDED_BADLY[job?.status];
    const outcome = bad
      ? null
      : (outcomes[step.action] || []).find(
          (one) => !stepOf.has(one) && time(one.at) >= time(step.at) - SLACK,
        );
    if (outcome) {
      stepOf.set(outcome, step);
      continue;
    }
    const [going, done, subject] = STEP_SAID[step.action] || [
      step.action,
      step.action,
      step.action,
    ];
    const ended = job && jobFinished(job);
    // What the work made, where its result says it in a few words.
    const made = !ended
      ? ""
      : ["first", "rest"].includes(step.action)
        ? `Made ${runResult(job)}${step.action === "rest" ? " with the local model" : ""}`
        : step.action === "check"
          ? joined(done, runResult(job))
          : done;
    list.push({
      at: step.at,
      who: bad ? "stop" : "agent",
      text: bad
        ? `${subject} ${bad}`
        : ended
          ? joined(made, took(job))
          : job
            ? `${going} is under way`
            : done,
      small: joined(bad ? jobError(job) : "", self(step)),
      job: step.job_id,
    });
  }
  const by = (outcome) =>
    stepOf.has(outcome) ? self(stepOf.get(outcome)) : "";
  for (const one of outcomes.train)
    list.push({
      at: one.at,
      who: "agent",
      text: joined(
        `Trained v${one.version.number} on ${counted(one.version.training_groups, "patient group")}`,
        took(jobs.get(stepOf.get(one)?.job_id)),
      ),
      small: by(one),
    });
  for (const one of outcomes.compare)
    list.push({
      at: one.at,
      who: "agent",
      text: `Compared v${one.version.number}: ${dice(one.score.dice)} on ${counted(one.score.cases, "held-out case")}`,
      small: joined(
        besideLine(one.score),
        one.score.dice_floor == null
          ? ""
          : `needed ${dice(one.score.dice_floor, 2)}`,
        by(one),
      ),
    });
  for (const one of outcomes.default)
    list.push({
      at: one.at,
      who: "agent",
      text: `v${one.version.number} became the default${one.change.replaced ? `, in place of ${one.change.replaced}` : ""}`,
      small: joined(
        one.change.restored ? "The previous default was restored later" : "",
        by(one),
      ),
    });
  // The cases accepted in one round are one line for people and one for the rule.
  const accepted = new Map();
  for (const done of record.corrections) {
    if (done.evaluation_only) continue;
    const key = `${round(done.accepted_at)}:${done.automatic ? "agent" : "person"}`;
    const group = accepted.get(key) || { names: [], at: done.accepted_at };
    group.names.push(done.name);
    if (done.accepted_at > group.at) group.at = done.accepted_at;
    accepted.set(key, group);
  }
  for (const [key, group] of accepted) {
    const person = key.endsWith("person");
    const more = group.names.length - NAMED;
    list.push({
      at: group.at,
      who: person ? "person" : "agent",
      text: `${counted(group.names.length, "case")} accepted ${person ? "by people" : "without a person"}`,
      small: `${group.names.slice(0, NAMED).join(", ")}${more > 0 ? ` and ${more} more` : ""}`,
    });
  }
  const happened = list
    .map((event) => ({ ...event, round: round(event.at) }))
    .filter((event) => whole || event.round > 0)
    .sort((a, b) => time(b.at) - time(a.at));
  const { tone, word } = runState(item);
  // The step that ended badly, or that is held, is why the run stopped: it is not said
  // twice.
  const said =
    tone === "stop" &&
    happened.some(
      (event) =>
        (event.who === "stop" && event.job === item.stopped_job) ||
        (event.who === "hold" && event.reason === item.reason),
    );
  const now =
    (tone === "wait" || tone === "stop") && !said
      ? [
          {
            at: null,
            who: tone,
            round: item.round,
            text: word,
            small:
              tone === "stop" ? item.reason || item.sentence : runLine(item),
          },
        ]
      : [];
  return [...now, ...happened];
}

// Events as a list, under the round each was in.
export function timeline(list) {
  let round = null;
  const marks = { agent: "A", person: "P", wait: "!", stop: "!", hold: "–" };
  const says = {
    agent: "New label",
    person: "People",
    wait: "Waiting",
    stop: "Ended badly",
    hold: "Held",
  };
  return list
    .map((event) => {
      const heading =
        event.round === round
          ? ""
          : `<li class="round-name">${event.round ? `Round ${event.round}` : "Before this run"}</li>`;
      round = event.round;
      return `${heading}<li class="event"><time>${event.at ? esc(stamp(event.at)) : "now"}</time><i class="who ${event.who}" title="${says[event.who]}" aria-label="${says[event.who]}">${marks[event.who]}</i><div>${esc(event.text)}${event.small ? `<small>${esc(event.small)}</small>` : ""}</div></li>`;
    })
    .join("");
}

function happenedCard(state, item, record) {
  const all = events(state, item, record);
  const shown = all.slice(0, LATEST);
  return `<section class="card run-card run-happened" aria-labelledby="run-happened-title"><h3 id="run-happened-title">What happened ${partLink("activity", "Full activity")}</h3>
    ${
      shown.length
        ? `<ol class="timeline">${timeline(shown)}</ol>${all.length > shown.length ? `<p class="muted card-note">The latest ${shown.length} of ${all.length}.</p>` : ""}`
        : '<p class="muted">Nothing yet.</p>'
    }
  </section>`;
}

// Counts in the hosted ledger cover the whole label, including manual requests.
// A cumulative entry that spans Start cannot be split reliably.
function imagePeriod(use, start) {
  const began = Date.parse(start);
  if (Date.parse(use.last_at) < began) return "before";
  if (Date.parse(use.first_at) >= began) return "after";
  return "mixed";
}

function imagesSinceStart(record) {
  let total = 0;
  for (const use of record.sent) {
    const period = imagePeriod(use, record.rounds[0]);
    if (period === "mixed") return null;
    if (period === "after") total += use.images;
  }
  return total;
}

function madeCard(state, item, record) {
  const manager = needsManager(item);
  const waits = [
    item.generated
      ? [
          "Annotators",
          `inspect ${counted(item.generated, "generated mask")} in My Work`,
        ]
      : null,
    item.submitted
      ? ["Reviewers", `review ${counted(item.submitted, "submitted case")}`]
      : null,
    manager
      ? [
          "Managers",
          `${item.state === "stopped" ? "look at what stopped it" : "confirm"}: ${STEP_NAMES[item.takes || item.step] || "the next step"}`,
        ]
      : null,
  ].filter(Boolean);
  const link = (page, text, extra = "") =>
    `<button type="button" class="link-button" data-page="${page}"${extra}>${esc(text)}</button>`;
  const masks = [
    item.generated ? link("work", `${item.generated} in My Work`) : "",
    item.submitted
      ? link(
          "review",
          `${item.submitted} pending review`,
          ' data-review-filter="pending"',
        )
      : "",
    item.accepted
      ? record
        ? button(
            `${item.accepted} accepted`,
            "agents-case-filter",
            "accepted",
            "link-button",
          )
        : link(
            "review",
            `${item.accepted} accepted`,
            ' data-review-filter="accepted"',
          )
      : "",
  ].filter(Boolean);
  const sent = record && imagesSinceStart(record);
  const comparisons = record
    ? record.versions.reduce(
        (sum, v) =>
          sum + v.scores.filter((s) => s.kind === "comparison").length,
        0,
      )
    : 0;
  const produced = [
    ["Masks", masks.join(" · ") || "None yet"],
    ...(record
      ? [
          [
            "Versions",
            record.versions.length
              ? link("models", `${record.versions.length} under Models`)
              : "None yet",
          ],
          [
            "Comparisons",
            comparisons
              ? link("models", `${comparisons} under Models`)
              : "None yet",
          ],
          sent == null
            ? [
                "Images sent since start",
                partLink("activity", "All-time totals only"),
              ]
            : ["Images sent since start", String(sent)],
        ]
      : item.model
        ? [["Version", link("models", item.model.name)]]
        : []),
  ];
  return `<section class="card run-card run-made" aria-labelledby="run-made-title">
    ${
      waits.length
        ? `<h3 id="run-waits-title">Who it waits for</h3><ul class="need" aria-labelledby="run-waits-title">${waits.map(([who, text]) => `<li class="waits"><i aria-hidden="true">!</i><div><strong>${who}</strong> ${esc(text)}</div></li>`).join("")}</ul>`
        : ""
    }
    <h3 id="run-made-title"${waits.length ? ' class="made-title"' : ""}>Run summary</h3>
    <dl class="kv">${produced.map(([name, value]) => `<div><dt>${name}</dt><dd>${value}</dd></div>`).join("")}</dl>
  </section>`;
}

// The latest log lines of the work under way.
function logCard(state, detail, job) {
  if (!job || detail?.job !== job.id || !detail.log) return "";
  const lines = detail.log.entries.map(
    (entry) =>
      `${new Date(entry.created_at).toLocaleTimeString()} ${entry.level === "error" ? "ERROR " : ""}${entry.message}`,
  );
  if (!lines.length) return "";
  const total = detail.log.total_lines;
  const name = jobName(job.kind);
  return `<section class="card run-card run-log" aria-labelledby="run-log-title"><h3 id="run-log-title">${esc(name)} under way</h3>
    <progress value="${Number(job.progress) || 0}" max="1" aria-label="${esc(name)} progress"></progress>
    <pre class="code" tabindex="0" aria-label="Latest log lines of ${esc(name)}">${esc(lines.join("\n"))}</pre>
    <p class="muted card-note">${total > lines.length ? `The last ${lines.length} of ${total.toLocaleString()} log lines.` : `${counted(lines.length, "log line")}.`} They are read again while the work goes on.</p>
  </section>`;
}

// The cards of the run. Wide they stand three and two in a row, at the width the
// assistant leaves two in a row, and narrow one under another.
function overview(state, item, status, record, detail) {
  const log = logCard(state, detail, item.job);
  if (!status)
    return `${log}<div class="run-cards few">${casesCard(item, null)}${item.standing ? modelCard(item, null, null) : ""}${madeCard(state, item, null)}</div>`;
  return `${log}<div class="run-cards">${casesCard(item, status, record)}${modelCard(item, status, record)}${rulesCard(item, status)}${record ? happenedCard(state, item, record) : ""}${madeCard(state, item, record)}</div>`;
}

// The Cases part: the cases of the label as a table, with filters that say how many
// each keeps. A case opens in a viewer where the reader may open it.
function casesTab(state, detail) {
  const cases = detail?.cases;
  if (!cases)
    return '<div class="run-tab" data-tab="cases"><p class="muted">Reading the cases…</p></div>';
  const filters = CASE_FILTERS.map(([id, name, keeps]) => ({
    id,
    name,
    kept: cases.filter(keeps),
  })).filter((filter) => filter.kept.length || filter.id !== "outside");
  const chosen =
    filters.find((filter) => filter.id === state.agentCaseFilter) || filters[0];
  const assets = new Map(state.assets.map((asset) => [asset.id, asset]));
  // The cases that need a person come first, then those without a mask.
  const listed = [...chosen.kept].sort(
    (a, b) => CASE_ORDER.indexOf(a.state) - CASE_ORDER.indexOf(b.state),
  );
  const rows = listed.slice(0, LISTED).map((c) => {
    const [tone, word] = CASE_STATES[c.state];
    const asset = assets.get(c.asset_id);
    const open = asset
      ? `<div data-work-mode="${["submitted", "accepted"].includes(c.state) ? "review" : "annotate"}">${viewerButtons(state, asset)}</div>`
      : "";
    return `<tr data-case="${esc(c.asset_id)}"><td data-th="Case"><strong>${esc(c.name)}</strong></td><td data-th="Role">${CASE_ROLES[c.membership]}</td><td data-th="State">${pill(tone, word)}${c.flagged ? "<small>Its shape was flagged</small>" : ""}</td><td data-th="Mask from">${c.source ? esc(c.source) : "–"}</td><td data-th="With">${c.holder ? esc(c.holder) : "–"}</td><td data-th="Open">${open}</td></tr>`;
  });
  const heads = ["Case", "Role", "State", "Mask from", "With"];
  return `<div class="run-tab" data-tab="cases">
    <div class="case-chips" role="group" aria-label="Cases to list">${filters
      .map(
        (filter) =>
          `<button type="button" data-action="agents-case-filter" data-id="${filter.id}" aria-pressed="${filter === chosen}"${filter.kept.length ? "" : " disabled"}>${filter.name}<b>${filter.kept.length}</b></button>`,
      )
      .join("")}</div>
    ${
      rows.length
        ? `<div class="table-wrap run-table case-table"><table aria-label="Cases of this label: ${esc(chosen.name)}"><thead><tr>${heads.map((head) => `<th scope="col">${head}</th>`).join("")}<th scope="col"><span class="sr-only">Open</span></th></tr></thead><tbody>${rows.join("")}</tbody></table></div>${chosen.kept.length > rows.length ? `<p class="muted card-note">The first ${rows.length} of ${chosen.kept.length}.</p>` : ""}`
        : '<p class="muted">No case.</p>'
    }
  </div>`;
}

// Label-wide transfers stay visible without assigning them to a particular round.
function sharingHistory(record) {
  if (!record.sent.length) return "";
  const periods = {
    before: "Before this run",
    after: "Since start",
    mixed: "Before and after start",
  };
  const rows = [...record.sent]
    .sort((a, b) => Date.parse(b.last_at) - Date.parse(a.last_at))
    .map((use) => {
      const period = periods[imagePeriod(use, record.rounds[0])];
      const first = stamp(use.first_at);
      const last = stamp(use.last_at);
      const when = first === last ? first : `${first} – ${last}`;
      const purpose =
        use.job_kind === "annotate"
          ? "Manual annotation"
          : SENT_FOR[use.purpose];
      return `<tr><td data-th="Period">${period}<small>${esc(when)}</small></td><td data-th="Purpose">${esc(purpose)}</td><td data-th="Model">${esc(use.model)}<small>${esc(use.destination)}</small></td><td data-th="Images">${use.images}</td></tr>`;
    });
  return `<section class="card run-card" aria-labelledby="run-sharing-title">
    <h3 id="run-sharing-title">Image sharing for this label · all time</h3>
    <div class="table-wrap run-table"><table aria-labelledby="run-sharing-title"><thead><tr><th>Period</th><th>Purpose</th><th>Model</th><th>Images</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>
  </section>`;
}

function activityTab(state, item, record) {
  const all = events(state, item, record, true);
  return `<div class="run-tab" data-tab="activity">
    <section class="card run-card" aria-labelledby="run-activity-title"><h3 id="run-activity-title">Activity of this run <button type="button" class="link-button" data-page="activity">Every job of the project</button></h3>
      ${all.length ? `<ol class="timeline">${timeline(all)}</ol>` : '<p class="muted">Nothing yet.</p>'}
    </section>
    ${sharingHistory(record)}
  </div>`;
}

// The Settings part: every rule of the run as a value. The dialog changes them.
function settingsTab(item, status) {
  const s = status.settings;
  const first =
    status.route === "known" && status.specialist
      ? `${status.specialist.name}, on this server`
      : status.hosted
        ? `${status.hosted.name}, a hosted vision model`
        : "No model makes them";
  const vision = status.vision_models?.find((m) => m.id === status.hosted?.id);
  const groups = [
    [
      "going",
      "How it goes on",
      [
        [
          "Goes on by itself",
          item.on
            ? `On${item.by ? `, under ${item.by}` : ""}${item.since ? ` since ${clock(item.since)}` : ""}`
            : item.state === "paused"
              ? "Stopped"
              : "Off: a manager confirms every step",
        ],
        ["Cases per batch", `Up to ${item.per_round}`],
        ...(vision ? [
          ["Vision model", vision.name],
          ["Provider", vision.provider],
          ["Endpoint", vision.host],
        ] : []),
        ["Images leave the server", leavesServer(status)],
        [
          "Accepts without a person",
          s.auto_accept
            ? `${acceptanceRule(item, status)}, turned on by ${status.auto_accept_by || "a manager"}`
            : "Never",
        ],
        [
          "First masks",
          `${first}${s.treat_as_new ? " · treated as a new label" : ""}`,
        ],
      ],
    ],
    [
      "check",
      "The check of generated masks",
      [
        [
          "Slices a check sends",
          s.auto_accept || s.check_slices === "every"
            ? "Every annotated slice"
            : "A few per label",
        ],
        [
          "Automatically fix flagged mask errors",
          s.correct_flagged ? "On with a compatible local model" : "Off",
        ],
      ],
    ],
    [
      "training",
      "Training",
      [
        [
          "Recipe",
          `${s.recipe === "nnunet-v2" ? "nnU-Net" : "U-Net"}${s.modality ? ` · ${s.modality}` : ""}`,
        ],
        ["Held-out share", `${s.held_out_percent}% of patient groups`],
        ["Training starts at", `${s.train_at} accepted patient groups`],
        ["Trains again after", `${s.retrain_growth_percent}% more accepted groups`],
      ],
    ],
    [
      "score",
      "What the run asks of a local model",
      [
        [
          "Minimum accepted held-out groups for evaluation",
          String(s.min_held_out),
        ],
        ["Dice on held-out cases", dice(s.dice_floor, 2)],
        ["Dice every held-out case needs", dice(s.case_floor, 2)],
      ],
    ],
  ];
  return `<div class="run-tab" data-tab="settings">
    <div class="run-settings-head"><p class="muted">Settings apply to this label only.</p><div class="toolbar">${button("Change batch size", "agent-batch-size", item.label_id)}${button("Change settings", "agent-label", `${item.label_id}:advanced`)}</div></div>
    <div class="run-settings">${groups
      .map(
        ([key, title, rows]) =>
          `<section class="card run-card" aria-labelledby="run-set-${key}"><h3 id="run-set-${key}">${title}</h3><dl class="kv">${rows.map(([name, value]) => `<div><dt>${name}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl></section>`,
      )
      .join("")}</div>
  </div>`;
}

// The parts that the reader may open. Beside the overview they are a manager's: the
// page reads where the label stands, and its record, for a manager alone.
export const runTabs = (status, record) =>
  RUN_TABS.map(([id]) => id).filter(
    (id) =>
      id === "overview" ||
      (status && (id === "settings" || Boolean(record))),
  );

// The parts as a row of tabs, with what a part counts. One part alone needs no row.
function tabBar(shown, open, counts) {
  if (open.length < 2) return "";
  return `<div class="tabs run-tabs" role="group" aria-label="Parts of this run">${RUN_TABS.filter(
    ([id]) => open.includes(id),
  )
    .map(
      ([id, name]) =>
        `<button type="button" data-action="agents-tab" data-id="${id}" aria-pressed="${id === shown}"${id === shown ? ' class="active"' : ""}>${name}${counts[id] ? `<b>${counts[id]}</b>` : ""}</button>`,
    )
    .join("")}</div>`;
}

// One run of New label. `detail` is what the page read for it beside the project's
// data: for a manager where the label stands and its record, and the log of its work.
export function runView(state, item, detail) {
  const key = `label-${item.label_id}`;
  const mine = detail?.key === key ? detail : null;
  const manager = state.roles.includes("manager");
  const status = mine?.status && !mine.status.refusal ? mine.status : null;
  const record = status ? mine.record : null;
  // What the manager is shown is what the label's own reading says of it.
  const now = status?.agent || item;
  const hasLog = Boolean(
    now.job && mine?.job === now.job.id && mine.log?.entries.length,
  );
  // The part that the address names, where the reader may open it.
  const open = runTabs(status, record);
  const tab = open.includes(state.agentTab) ? state.agentTab : "overview";
  const part =
    manager && !mine
      ? '<p class="muted">Reading where the label stands…</p>'
      : tab === "cases"
        ? casesTab(state, mine)
        : tab === "model"
          ? modelTab(now, status, record)
        : tab === "activity"
          ? activityTab(state, now, record)
          : tab === "settings"
            ? settingsTab(now, status)
            : overview(state, now, status, record, mine);
  return `<section class="run label-detail" data-agent="${key}" data-tone="${runState(now).tone}" data-tab="${tab}" aria-label="New label · ${esc(item.label)}">
    ${head(state, now, mine?.status)}
    ${banner(state, now, status, tab === "overview" && hasLog, record)}
    ${pipeline(now, status, record)}
    ${tabBar(tab, open, { cases: now.cases, model: record?.versions.length })}
    ${part}
  </section>`;
}
