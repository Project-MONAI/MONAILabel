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

// New label: one label, from its first annotations to a local model. The server says
// where the label stands and what each step would do, and once a manager has confirmed
// Start it takes each next step itself. This page shows that, lets a manager turn it
// off and on, and lets them confirm a step by hand. The page itself decides nothing.
import { icon } from "./icons.js";
import {
  agentLink,
  button,
  escapeHTML as esc,
  jobName,
  labelDot,
  labelOption,
} from "./ui.js";
import { randomId } from "./random-id.js";
// Used when a preview is drawn, never while the modules load: agents.js opens this dialog.
import { weightTerms } from "./agents.js";

const quantity = (n, noun) => `${n} ${noun}${n === 1 ? "" : "s"}`;
// A name as the server compares it: "kidney_left" is "Kidney left".
const plain = (name) =>
  String(name ?? "")
    .toLowerCase()
    .replace(/[_-]/g, " ")
    .split(/\s+/)
    .filter(Boolean)
    .join(" ");
const same = (a, b) => plain(a) === plain(b);
// A day as the server's sentences state it, so that one dialog names one day.
const day = (value) =>
  `${new Date(value).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  })} (UTC)`;

// A moment on the reader's own clock, as the pages around the dialog state their times:
// the day, and the time to the minute. Nothing the server says is compared with it.
const moment = (value) =>
  new Date(value).toLocaleString([], {
    dateStyle: "medium",
    timeStyle: "short",
  });

// The way of a label, in order. A person reviews; New label takes every other step
// itself, or a manager confirms it here.
const path = [
  ["start", "Start"],
  ["first", "First annotations"],
  ["check", "Check with a vision model"],
  ["review", "Review by people"],
  ["train", "Train a local model"],
  ["compare", "Compare on held-out cases"],
];
// Steps that an earlier release of New label took by itself, as a record names them.
// New label no longer chooses which model is used, so neither is a step of the way.
const pastSteps = {
  default: "Made the version the default",
  rest: "Annotated the remaining cases with the version",
};
const confirm = {
  start: "Start New label",
  first: "Make first annotations",
  check: "Check masks",
  train: "Start training",
  compare: "Compare on held-out cases",
};
// The choice in the list of labels that adds one; a label's own value is its number.
const ADD = "new";
export const addNote =
  "Name the label this project should have. Adding it starts nothing: New label then says where the label stands and proposes its first step.";
// The steps that take a number of cases.
const counted = ["first", "check"];
// How New label stands with a label it was started for, in a word.
const GOING = {
  off: "A manager confirms each step",
  working: "Working",
  review: "Waiting for review",
  people: "Waiting for people",
  manager: "Waiting for a manager",
  stopped: "Stopped",
  paused: "Stopped",
  done: "Done",
};
// What going on by itself means, said where it is turned on and off.
export const goesOn =
  "New label takes each next step itself and waits only for the people who review.";
const SWITCH = "Go on by itself";
const purposes = {
  annotate: "Annotation",
  classify: "Classification",
  check: "Check",
  locate: "Finding the label",
};
// Said beside the settings after a save, and after a save that came too late.
const SAVED = "Settings saved.";
const RELOADED =
  "These settings changed after they were shown here. They were read again, and your changes were not saved.";
// How often an open dialog reads where its label stands, in milliseconds.
const FOLLOW = 3000;
// The label that the dialog last showed for a project, kept for this browser session.
const kept = (project) => `new-label:${project}`;
function remembered(project) {
  try {
    return Number(globalThis.sessionStorage?.getItem(kept(project))) || null;
  } catch {
    return null;
  }
}
function remember(project, label) {
  try {
    globalThis.sessionStorage?.setItem(kept(project), String(label));
  } catch {
    // Storage that is switched off costs the dialog only where it opens next.
  }
}
export const autoAcceptNote =
  "In a check, a training case whose every checked slice passes is submitted and accepted without a person. Held-out and evaluation-only cases always wait for a person. The check then sends every annotated slice. This trades review time for risk: a check can pass a wrong slice, most often at the first and last slices of a label.";
export const sendsNote =
  "For this label, the agent may send image slices, mask outlines, the label name and its guide note for initial annotation and mask checks. Charges may apply.";

export const stateBadge = (state) =>
  `<span class="badge label-going${GOING[state] ? ` ${state}` : ""}">${esc(GOING[state] || state)}</span>`;

// Work of a label that is queued or running, with how far it is.
export function jobView(job, name) {
  if (!job) return "";
  const title = jobName(job.kind);
  return `<div class="label-job"><progress value="${Number(job.progress) || 0}" max="1" aria-label="${esc(name)}: ${esc(title)}"></progress><small>${esc(title)} · ${Math.round((Number(job.progress) || 0) * 100)}%${job.message ? ` · ${esc(job.message)}` : ""}</small></div>`;
}

// Under whose confirmation a label goes on by itself, and since when.
export const since = (item) =>
  `Goes on by itself since ${esc(moment(item.since))}, under ${esc(item.by || "a manager")}’s confirmation.`;

// What New label is, said among the project's agents.
export const newLabelPurpose =
  "Takes one label from its first annotations to a local model: first annotations, review by people, training and a comparison on held-out cases, round by round until every case has a mask. Once a manager starts it, it goes on by itself and waits only for the people who review. It says how the trained version scored and leaves the choice of a model to people.";

// New label among the project's agents in Overview. A manager opens it from here, and
// everyone who works in the project reads how it stands with each label it was started
// for. Each label opens on the Agents page, which shows it in full. A project without a
// label yet lists New label too: it is where one is added. `listed` are the labels the
// entry has a line for: all it was started for, unless the page shows some as rows.
export function agentEntry(state, listed = state.labelAgents || []) {
  if (!state.project) return "";
  const manager = state.roles.includes("manager");
  const started = state.labelAgents || [];
  const opens = manager && state.assets.some((a) => a.kind === "volume3d");
  if (!opens && !started.length) return "";
  const lines = listed
    .map(
      (item) =>
        `<li data-label-going="${item.label_id}">${labelDot(item.color)}${agentLink(`label-${item.label_id}`, item.label)} ${stateBadge(item.state)}<span>${esc(item.sentence)}</span>${jobView(item.job, item.label)}</li>`,
    )
    .join("");
  return `<div class="agent-option new-label-entry"><span class="agent-icon">${icon("network")}</span><div><h3>${agentLink("label", "New label")}</h3><p>${newLabelPurpose}</p>${lines ? `<ul class="label-going-list">${lines}</ul>` : ""}</div>${opens ? button("Open New label", "agent-label") : button("Open in Agents", "agents-open", `label-${started[0].label_id}`)}</div>`;
}

// What of a label waits for this person, as the buttons that lead there. Generated masks
// wait in My Work and submitted cases in Reviews.
export function waitingView(state, item) {
  const reviews = state.roles.some((r) => r === "manager" || r === "reviewer");
  return [
    item.mine
      ? `<button type="button" class="primary" data-page="work">Inspect ${quantity(item.mine, "generated mask")}</button>`
      : "",
    item.submitted && reviews
      ? `<button type="button" class="${item.mine ? "secondary" : "primary"}" data-page="review" data-review-filter="pending">Review ${quantity(item.submitted, "submitted case")}</button>`
      : "",
  ].join("");
}

// Over the masks and reviews in My Work that come from New label: which label they are
// of, and what New label does once they are reviewed. `total` is how many the list
// under it holds, and `count` says how many of them are of one label.
export function fromNewLabel(state, total, count) {
  return (state.labelAgents || [])
    .filter((item) => count(item) > 0)
    .map((item) => {
      const n = count(item);
      const then =
        item.state === "paused"
          ? "This run is stopped."
          : item.on
            ? `It goes on by itself when ${n === 1 && total === 1 ? "it is" : "these are"} reviewed.`
            : "A manager confirms its next step after the review.";
      return `<p class="muted agent-source" data-agent-source="label-${item.label_id}">${n < total ? `${n} of these ${n === 1 ? "is" : "are"} from` : "From"} ${labelDot(item.color)}${agentLink(`label-${item.label_id}`, `New label · ${item.label}`)}. ${then}</p>`;
    })
    .join("");
}

// The name of a label to add, under the list it is chosen from.
export function addView(name = "") {
  return `<label class="label-add"><span>Name</span><input name="new_label" maxlength="80" required autocomplete="off" placeholder="For example Spleen" value="${esc(name)}"></label>`;
}

function firstSource(status, override, visionId) {
  if (status.specialist && !override)
    return `First annotations · ${status.specialist.name} (local)`;
  const vision = status.vision_models?.find((m) => m.id === visionId);
  if (vision) return `First annotations · ${vision.name} at ${vision.host}`;
  return status.settings.vision_model_id
    ? "Vision model unavailable. Choose another in Advanced."
    : "Annotate by hand or add a vision model in Models.";
}

export function routeView(status) {
  const on = status.settings.treat_as_new;
  const specialist = status.specialist?.name;
  if (status.step === "start") {
    const source = firstSource(status, on, status.hosted?.id);
    const toggle =
      specialist || on
        ? `<label class="label-override"><input type="checkbox" role="switch" name="treat_as_new" ${on ? "checked" : ""}> Treat as a new label</label>
         <p class="muted label-override-state">${specialist ? `Skips ${esc(specialist)} for annotation and comparison.` : "No local specialist supports this label."}</p>`
        : "";
    return `<p class="label-route">${esc(source)}</p>${toggle}`;
  }
  const force = on
    ? status.override
      ? `In force: ${specialist} is left out for this label.`
      : "On, and not in force: no local specialist model supports this label, so it is a new label already."
    : specialist
      ? `Off. Turn it on to leave ${specialist} out and make the first annotations with a hosted vision model’s help.`
      : "Off. It changes nothing here: no local specialist model supports this label.";
  return `<p class="label-route">${esc(status.route_sentence)}</p>
    <label class="label-override"><input type="checkbox" role="switch" name="treat_as_new" ${on ? "checked" : ""}> Treat as a new label</label>
    <p class="muted label-override-state">${esc(force)}</p>`;
}

const startMode = (on) =>
  on
    ? "On. After Start, New label goes on by itself."
    : "Off. After Start, a manager confirms each step.";

// The switch that turns going on by itself off and on. Turned on for a started label, it
// goes on under the manager who turns it on; before Start, under the manager who
// confirms Start. It stands beside the list of labels, because the dialog has to show
// whole without scrolling: under whom and since when is the switch's description, and
// the right says it in full.
export function goingView(status, id = "label-going-state") {
  const going = status.agent;
  if (going?.state === "paused")
    return '<button type="button" class="link-button" name="open_run">Open stopped run</button>';
  const s = status.settings;
  const on = going ? going.on : s.continues;
  const said = !going
    ? startMode(on)
    : on
      ? `On since ${moment(going.since)}, under ${going.by || "a manager"}’s confirmation.`
      : s.continues && s.continues_by
        ? going.next
        : "Off. A manager confirms each step.";
  return `<label class="label-going-switch" title="${esc(said)}"><input type="checkbox" role="switch" name="continues" aria-describedby="${id}" ${on ? "checked" : ""}> ${SWITCH}</label><span class="sr-only" id="${id}">${esc(said)}</span>`;
}

// The label as New label follows it, when it goes on by itself.
const following = (status) => (status.agent?.on ? status.agent : null);

// The steps as a short list. A step that can be confirmed now can be chosen, and a step
// that is finished or under way says so in a word. The word is part of the step's name,
// so a screen reader says it with the step, also for one that can be chosen. On the Agents
// page `opens` is the label's number: a step that can be confirmed opens the dialog on it.
export function stepsView(status, chosen, opens = null) {
  const states = new Map(status.steps.map((step) => [step.action, step]));
  const finished = new Set(status.done || []);
  const going = following(status);
  // A label that goes on by itself stands where New label is with it.
  const at = going ? going.step : status.step;
  const working = status.agent?.job?.step;
  const rows = path
    .map(([key, name]) => {
      const current = at === key;
      const step = states.get(key);
      const mark =
        working === key
          ? '<small class="label-step-working">under way</small>'
          : finished.has(key)
            ? '<small class="label-step-done"><span aria-hidden="true">✓</span> done</small>'
            : "";
      const done = finished.has(key) && working !== key;
      const label = !step?.available
        ? `<span>${name}${mark}</span>`
        : opens
          ? `<button type="button" class="link-button" data-action="agent-label" data-id="${opens}:${key}">${name}${mark}</button>`
          : `<label><input type="radio" name="step" value="${key}" ${chosen === key ? "checked" : ""}> ${name}${mark}</label>`;
      return `<li class="${current ? "current" : step?.available ? "available" : "later"}${done ? " done" : ""}${working === key ? " working" : ""}"${current ? ' aria-current="step"' : ""}>${label}</li>`;
    })
    .join("");
  const sentence = going ? going.sentence : status.sentence;
  const notes = [...(status.working || []), ...(status.notes || [])].filter(
    (note) => note !== sentence,
  );
  return `<ol class="label-steps">${rows}</ol>
    <p class="label-step-sentence">${esc(sentence)}</p>
    ${notes.map((note) => `<p class="muted label-note">${esc(note)}</p>`).join("")}`;
}

// What is said at the right while no step is chosen to confirm. For a label that goes on
// by itself that is what New label is doing: the step under way with how far it is, what
// it waits for, and how its latest version stands.
export function idleView(status) {
  const going = status.agent;
  if (status.refusal || !going)
    return `<p>${esc(status.refusal || status.sentence)}</p>`;
  // A label that waits for nothing says how its version scored in its own sentence.
  // Then only where the version is found is added, so that it is said once.
  const scored = status.candidate?.sentence;
  const said = going.on ? going.sentence : status.sentence;
  const found =
    scored && going.standing && said?.includes(scored)
      ? going.standing.replace(scored, "").trim()
      : going.standing;
  const standing = found ? `<p class="label-standing">${esc(found)}</p>` : "";
  if (!going.on)
    return `<p>${esc(status.sentence)}</p>${jobView(going.job, status.label)}${standing}`;
  const name = Object.fromEntries(path)[going.takes];
  const byHand = status.steps.some((step) => step.available)
    ? " You can still choose a step at the left and confirm it yourself."
    : "";
  return `<strong>${esc(GOING[going.state] || going.state)}</strong>
    <p>${esc(going.sentence)}</p>
    ${jobView(going.job, status.label)}
    ${going.takes && !going.job && name ? `<p class="label-takes">New label takes this step itself in a moment: ${esc(name)}.</p>` : ""}
    ${going.next ? `<p>${esc(going.next)}</p>` : ""}
    ${standing}
    <small>${since(going)}${byHand}</small>`;
}

// The way to the masks that wait for a person, where people are the next step: the
// dialog itself reviews nothing. Generated masks wait in My Work and submitted cases
// in Reviews.
export function reviewView(status) {
  // My Work also follows a label that goes on by itself, whatever step it is at.
  const going = following(status);
  if (!going && status.step !== "review") return "";
  const cases = status.cases || {};
  const generated = cases.generated?.total || 0;
  const submitted = cases.submitted?.total || 0;
  if (!going && !generated && !submitted) return "";
  return `<p class="label-review">${
    going || generated
      ? '<button type="button" class="link-button" name="open_work" data-page="work">Open My Work</button>'
      : ""
  }${
    submitted
      ? '<button type="button" class="link-button" name="open_reviews" data-page="review" data-review-filter="pending">Open Reviews</button>'
      : ""
  }</p>`;
}

// The Start preview keeps the decisions visible and the training configuration
// available on demand. An older server returns its full plan as a single sentence.
function startView(plan, status) {
  const s = plan.start || {
    ...status.settings,
    recipe: status.settings.recipe === "nnunet-v2" ? "nnU-Net" : "U-Net",
    groups: status.groups.total,
    approved_vision: status.sharing_approved
      ? { ...status.hosted, host: status.sends_host }
      : null,
  };
  const vision = s.approved_vision;
  const recipe =
    s.recipe === "nnU-Net"
      ? ["nnU-Net v2", s.modality].filter(Boolean).join(" · ")
      : s.recipe;
  const rows = [
    ["Mode", s.continues ? "Automatic" : "Confirm each step"],
    ["Batch size", `Up to ${quantity(s.batch_size, "case")}`],
    [
      "Held out for scoring",
      `${plan.held_out} of ${quantity(s.groups, "patient group")}`,
    ],
    [
      s.continues ? "Train after" : "Suggest training at",
      `${s.train_at} accepted groups`,
    ],
    [
      "Review",
      s.auto_accept
        ? vision && s.continues
          ? "Auto-accept eligible training cases"
          : "Auto-accept requires a vision check"
        : "Human review",
    ],
    [
      "Image sharing",
      vision ? `${vision.name} · ${vision.host}` : "Approval required",
    ],
  ];
  const details = plan.start
    ? [
        s.training,
        s.recipe === "nnU-Net"
          ? "nnU-Net plans spacing, patch size and network from the training cases."
          : "",
        s.limit_pieces
          ? "The training masks set the maximum number of separate regions."
          : "",
        "Held-out cases always require human review and stay out of training.",
        "You choose which trained model to use in Models.",
      ]
    : [plan.sentence];
  return `<div class="label-start">
    <div class="label-start-title"><strong>${esc(plan.model)}</strong><span class="chip">${esc(recipe)}</span></div>
    <dl>${rows.map(([name, value]) => `<div><dt>${name}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl>
    ${plan.held_out < s.min_held_out ? `<small class="warning">Scoring needs ${quantity(s.min_held_out, "held-out group")}. Adjust the minimum in Advanced or add cases.</small>` : ""}
    <small>No images sent at Start.</small>
    <details><summary>Training details</summary><ul>${details
      .filter(Boolean)
      .map((line) => `<li>${esc(line)}</li>`)
      .join("")}</ul></details>
  </div>`;
}

// What the chosen step would do and what would leave the server, as the server states
// it. `models` are the project's models, for the terms of a local model. `standing` is
// the endpoint a manager can approve for this model and label, where offered.
export function planView(plan, models = [], standing = "", status = null) {
  if (plan.blocker)
    return `<strong>${esc(confirm[plan.action])}</strong><p class="label-blocker">${esc(plan.blocker)}</p>`;
  if (
    plan.action === "start" &&
    (plan.start || status?.settings.batch_size != null)
  )
    return startView(plan, status);
  const first = plan.first;
  const check = plan.check;
  const hosted = first?.locator || check?.model || plan.model;
  // Training counts the cases it trains on, and the held-out cases are others; in every
  // other step the held-out cases are among the cases counted.
  const counted = plan.action === "train" ? "training case" : "case";
  const heading = first
    ? `${quantity(plan.cases, "case")} · up to ${quantity(plan.images, "image")}`
    : check
      ? `${quantity(plan.cases, "case")} · ${quantity(check.slices, "slice")} · up to ${quantity(plan.images, "image")}`
      : plan.cases
        ? `${quantity(plan.cases, counted)}${plan.held_out ? ` · ${plan.held_out} held out` : ""}`
        : confirm[plan.action];
  // The local model that draws, with its terms as its model page states them.
  const local = first
    ? [first.segmenter, first.segmenter_provider]
    : check?.corrector
      ? [
          check.corrector,
          models.find((model) => model.id === check.corrector_id)?.provider,
        ]
      : null;
  const terms = local && weightTerms[local[1]];
  return `<strong>${esc(heading)}</strong>
    <p>${esc(plan.sentence)}</p>
    <p>${esc(plan.leaves)}</p>
    ${plan.remote && plan.vision ? visionInfo(plan.vision) : ""}
    ${local ? `<p>${esc(local[0])} runs on this server.${terms ? ` ${terms}` : ""}</p>` : ""}
    ${plan.accepts ? `<p class="warning label-accepts">${esc(plan.accepts)}</p>` : ""}
    ${(plan.notes || []).map((note) => `<small>${esc(note)}</small>`).join("")}
    ${plan.remote ? `<label class="warning"><input type="checkbox" name="remote" required> I approve sending images to ${esc(hosted)}. Charges may apply.</label>` : ""}
    ${plan.remote && standing ? `<label class="label-standing-approval"><input type="checkbox" name="standing"> Allow automatic image sharing with ${esc(hosted)} at ${esc(standing)} for later steps of this label. Revoke in Advanced.</label>` : ""}`;
}

const table = (headings, rows) =>
  `<div class="table-wrap"><table class="compact-table"><thead><tr>${headings.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;

function duration(seconds) {
  if (seconds == null) return "not measured";
  const minutes = Math.floor(seconds / 60);
  return minutes ? `${minutes} min ${seconds % 60} s` : `${seconds} s`;
}

// How the model that a version was compared with stands beside it. Its Dice on a
// held-out case whose accepted mask began as its own mask is agreement with itself, so
// the server sends its Dice of the other cases, or none where they are too few. The
// words say which: `value` is its Dice, `against` the version's on those cases where
// they are not all of the comparison's, and `where` what the Dice is of or why there
// is none. Null without a compared model.
export function compared(score) {
  if (!score?.baseline) return null;
  const three = (value) => Number(value).toFixed(3);
  const name = score.baseline;
  const own = score.baseline_own || 0;
  if (score.baseline_dice == null) {
    if (!own) return null;
    return {
      name,
      value: null,
      against: null,
      where:
        own >= score.cases
          ? "the accepted masks of these cases began as its own"
          : `the accepted masks of ${own} of these cases began as its own, and the others are too few to score it on`,
    };
  }
  if (score.baseline_cases != null)
    return {
      name,
      value: three(score.baseline_dice),
      against: score.compared_dice == null ? null : three(score.compared_dice),
      where: `on the ${quantity(score.baseline_cases, "case")} whose accepted ${score.baseline_cases === 1 ? "mask" : "masks"} did not begin as its own`,
    };
  return {
    name,
    value: three(score.baseline_dice),
    against: null,
    where: "on the same cases",
  };
}

function score(item) {
  const on = `Dice ${item.dice.toFixed(3)} on ${quantity(item.cases, "held-out case")}${item.groups == null ? "" : ` in ${quantity(item.groups, "patient group")}`}`;
  if (item.kind === "training") return `${on}, when it was trained`;
  const beside = compared(item);
  const against = [
    !beside
      ? ""
      : beside.value == null
        ? `${esc(beside.name)} not scored: ${beside.where}`
        : beside.against == null
          ? `${esc(beside.name)} ${beside.value}`
          : `${esc(beside.name)} ${beside.value} against ${beside.against} ${beside.where}`,
    item.first_dice == null
      ? ""
      : `first annotations ${item.first_dice.toFixed(3)} on ${quantity(item.first_cases, "case")}`,
    item.dice_floor == null ? "" : `needed ${item.dice_floor.toFixed(2)}`,
    // A held-out mask that began as a mask of the label's own model cannot score it.
    item.own_cases
      ? `${quantity(item.own_cases, "other case")} not scored, begun by the model`
      : "",
    // A pooled Dice can hide one case that came out wrong, so every case needs its own.
    item.lowest_dice == null
      ? ""
      : `lowest case ${esc(item.lowest_case)} ${item.lowest_dice.toFixed(3)}${item.case_floor ? `, needed ${item.case_floor.toFixed(2)}` : ""}`,
  ].filter(Boolean);
  return `${on}, compared on ${day(item.at)}${against.length ? ` · ${against.join(" · ")}` : ""}`;
}

// Each time an earlier release of New label made a version the default, and whether the
// previous one was restored. Kept as what happened: New label changes no default now.
const madeDefault = (version) =>
  (version.made_default || [])
    .map(
      (change) =>
        `<small>Made the default on ${day(change.at)}${change.replaced ? `, in place of ${esc(change.replaced)}` : ""}.${change.restored ? " The previous default was restored." : ""}</small>`,
    )
    .join("");

export const recordSummary = (record) =>
  `${quantity(record.images_sent, "image")} sent · ${quantity(record.corrections.length, "accepted case")}${record.auto_accepted ? `, ${record.auto_accepted} without a person` : ""} · ${quantity(record.versions.length, "version")}${record.taken?.length ? ` · ${quantity(record.taken.length, "step")} taken by itself` : ""}`;

// What the label cost and what it produced.
export function recordView(record) {
  const sent = record.sent.length
    ? table(
        ["Purpose", "Model", "Host", "Images"],
        record.sent.map(
          (use) =>
            `<tr><td>${purposes[use.purpose] || "Other"}</td><td>${esc(use.model)}</td><td>${esc(use.destination)}</td><td>${use.images}</td></tr>`,
        ),
      )
    : '<p class="muted">No image of this label was sent to a hosted model.</p>';
  const cases = record.corrections.length
    ? table(
        ["Case", "Accepted", "Correction time", "Edits"],
        record.corrections.map(
          (item) =>
            `<tr><td>${esc(item.name)}${item.evaluation_only ? " · evaluation only" : item.held_out ? " · held out" : ""}${item.automatic ? `<small>Accepted by ${esc(item.automatic)}</small>` : ""}</td><td>${day(item.accepted_at)}</td><td>${duration(item.seconds)}</td><td>${item.edits == null ? "not measured" : item.edits}</td></tr>`,
        ),
      )
    : '<p class="muted">No case of this label is accepted yet.</p>';
  const versions = record.versions.length
    ? table(
        ["Version", "Trained on", "Held-out score"],
        record.versions.map(
          (version) =>
            `<tr><td>${esc(version.name)}${record.versions.length > 1 ? ` · v${version.number}` : ""}${madeDefault(version)}</td><td>${quantity(version.training_groups, "patient group")}</td><td>${version.scores.length ? version.scores.map(score).join("<br>") : "not scored"}</td></tr>`,
        ),
      )
    : '<p class="muted">No version is trained yet.</p>';
  // The steps that New label took without a manager's confirmation of each.
  const names = { ...Object.fromEntries(path), ...pastSteps };
  const taken = record.taken?.length
    ? `<h3>Steps taken by itself</h3>${table(
        ["Step", "Taken", "Under the confirmation of"],
        record.taken.map(
          (step) =>
            `<tr><td>${esc(names[step.action] || step.action)}${step.again ? "<small>Started once more after a restart of the server</small>" : ""}</td><td>${esc(moment(step.at))}</td><td>${esc(step.by || "a manager")}</td></tr>`,
        ),
      )}`
    : "";
  return `<h3>Images sent to hosted models</h3>${sent}<h3>Accepted cases</h3>${cases}<h3>Versions</h3>${versions}${taken}`;
}

const number = (label, name, value, attrs, fixed = false) =>
  `<label><span>${label}</span><input type="number" name="${name}" value="${value}" ${attrs} ${fixed ? "disabled" : ""}></label>`;
const choice = (label, name, values, chosen, fixed = false) =>
  `<label><span>${label}</span><select name="${name}" ${fixed ? "disabled" : ""}>${values.map(([id, text]) => `<option value="${id}" ${id === (chosen ?? "") ? "selected" : ""}>${text}</option>`).join("")}</select></label>`;

function visionInfo(model) {
  return `<dl class="label-connection">
    <div><dt>Provider</dt><dd>${esc(model.provider)}</dd></div>
    <div><dt>Endpoint</dt><dd>${esc(model.host)}</dd></div>
  </dl>`;
}

// A manager can still withdraw a saved approval after a model is disconnected.
function unavailableSharing(status, message) {
  return `<p class="muted">${message}</p>${
    status.settings.sends
      ? '<label><input type="checkbox" name="revoke_sharing"> Revoke the previous image sharing approval</label>'
      : ""
  }`;
}

function sharingView(status, id) {
  const model = status.vision_models.find((m) => m.id === id);
  if (!model)
    return unavailableSharing(
      status,
      "Automatic sharing is off. Choose an available model or connect one under Models.",
    );
  const changed = id !== status.hosted?.id;
  const approved = !changed && status.sharing_approved;
  const action = status.step === "start" ? "start" : "save";
  const since = status.settings.sends_at
    ? ` on ${day(status.settings.sends_at)}`
    : "";
  const note = approved
    ? `Approved by ${esc(status.sends_by)}${since}. Clear the checkbox to revoke approval when you ${action}.`
    : changed && status.sharing_approved
      ? `This choice revokes the previous approval when you ${action}.`
      : status.settings.sends
        ? "The previous approval no longer applies. Review this connection before approving again."
        : `Automatic sharing is off until you approve it and ${action}.`;
  return `${visionInfo(model)}
    <label><input type="checkbox" name="sends" ${approved ? "checked" : ""}> Allow automatic image sharing with ${esc(model.name)}</label>
    <p class="muted">${note}</p>
    <p class="muted">${esc(sendsNote)}</p>
    ${approved ? "" : `<div data-confirm-sharing hidden><label class="warning"><input type="checkbox" name="confirm_sends"> I approve sending images for ${esc(status.label)} to ${esc(model.name)} at ${esc(model.host)} without asking again.</label></div>`}`;
}

function visionSettings(status) {
  const models = status.vision_models;
  if (!models)
    return unavailableSharing(
      status,
      "Restart the MONAI Label server to select a hosted vision model.",
    );
  const selected = status.hosted?.id || "";
  const choices = models.map((m) => [esc(m.id), esc(m.name)]);
  if (!selected && choices.length)
    choices.unshift(["", "Choose a replacement…"]);
  return `<fieldset class="label-sends"><legend>Hosted vision</legend>
    ${choices.length ? choice("Vision model", "vision_model_id", choices, selected) : ""}
    <div data-sharing aria-live="polite">${sharingView(status, selected)}</div>
  </fieldset>`;
}

function trainingFields(s, fixed) {
  const recipe = choice(
    "Training model",
    "recipe",
    [
      ["monai-unet", "U-Net"],
      ["nnunet-v2", "nnU-Net v2"],
    ],
    s.recipe,
    fixed,
  );
  const modality = choice(
    "Modality",
    "modality",
    [
      ["", "Choose…"],
      ["CT", "CT"],
      ["MRI", "MRI"],
    ],
    s.modality,
    fixed,
  );
  return `${recipe}<div data-modality ${s.recipe === "nnunet-v2" ? "" : "hidden"}>${modality}</div>`;
}

// The settings, closed until a manager opens them. The Agents page shows them as they
// are saved, without the control that saves: they are changed in the dialog.
export function settingsView(status, shown = false) {
  const s = status.settings;
  // What a training setup was created with stays as it is.
  const fixed = Boolean(status.learner);
  const on = s.auto_accept
    ? `On${s.auto_accept_at ? ` since ${day(s.auto_accept_at)}` : ""}, turned on by ${esc(status.auto_accept_by || "a manager")}.`
    : "Off.";
  return `<div class="label-settings-grid">
      ${status.step !== "start" && s.batch_size != null ? number("Cases per batch (first annotations)", "batch_size", s.batch_size, 'min="1" max="100"') : ""}
      ${number("Train at accepted patient groups", "train_at", s.train_at, 'min="2" max="10000"')}
      ${number("Train again after growth of (%)", "retrain_growth_percent", s.retrain_growth_percent, 'min="10" max="1000"')}
      ${number("Held-out share (%)", "held_out_percent", s.held_out_percent, 'min="5" max="50"', fixed)}
      ${number("Minimum accepted held-out groups for evaluation", "min_held_out", s.min_held_out, 'min="1" max="10000"')}
      ${number("Dice asked of a local model", "dice_floor", s.dice_floor, 'min="0" max="1" step="0.01"')}
      ${number("Dice every held-out case needs", "case_floor", s.case_floor, 'min="0" max="1" step="0.01"')}
      ${status.step === "start" && !shown ? "" : trainingFields(s, fixed)}
      ${choice(
        "Slices a check sends",
        "check_slices",
        [
          ["few", "A few per label"],
          ["every", "Every annotated slice"],
        ],
        s.auto_accept ? "every" : s.check_slices,
        s.auto_accept,
      )}
    </div>
    ${fixed ? '<p class="muted">The recipe and the held-out share are fixed while the training setup exists.</p>' : ""}
    <label><input type="checkbox" name="correct_flagged" ${s.correct_flagged ? "checked" : ""}> Automatically fix flagged mask errors</label>
    <fieldset class="label-auto-accept"><legend>Auto-accept</legend>
      <label><input type="checkbox" name="auto_accept" ${s.auto_accept ? "checked" : ""}> Accept training cases that pass every check, without a person</label>
      <p class="muted">${on} ${esc(autoAcceptNote)}</p>
      ${s.auto_accept ? "" : '<label class="warning"><input type="checkbox" name="confirm_auto_accept"> I confirm that cases may be accepted without a person</label>'}
    </fieldset>
    ${visionSettings(status)}
    ${shown || status.step === "start" ? "" : '<div class="toolbar"><button type="button" name="save_settings">Save settings</button></div>'}
    ${shown ? "" : '<p class="muted" role="status" data-settings-status></p>'}`;
}

// What the settings form holds, as the server takes it.
function readSettings(controls, status) {
  const s = status.settings;
  const body = { base_version: s.version };
  const put = (name, value) => {
    if (value !== s[name]) body[name] = value;
  };
  if (status.step === "start") {
    for (const name of ["continues", "treat_as_new"])
      if (controls[name]) put(name, controls[name].checked);
  }
  for (const name of [
    "batch_size",
    "train_at",
    "retrain_growth_percent",
    "held_out_percent",
    "min_held_out",
    "dice_floor",
    "case_floor",
  ])
    // An emptied field keeps what is saved: read as 0 it would switch a floor off.
    if (
      controls[name] &&
      !controls[name].disabled &&
      String(controls[name].value).trim() !== ""
    )
      put(name, Number(controls[name].value));
  if (controls.recipe && !controls.recipe.disabled) {
    put("recipe", controls.recipe.value);
    if (controls.recipe.value === "nnunet-v2")
      put("modality", controls.modality.value || null);
  }
  if (!controls.check_slices.disabled)
    put("check_slices", controls.check_slices.value);
  put("correct_flagged", controls.correct_flagged.checked);
  put("auto_accept", controls.auto_accept.checked);
  if (body.auto_accept)
    body.confirm_auto_accept = Boolean(controls.confirm_auto_accept?.checked);
  const model = status.vision_models?.find(
    (m) => m.id === controls.vision_model_id?.value,
  );
  if (controls.revoke_sharing?.checked) body.sends = false;
  if (model) {
    const changed = model.id !== status.hosted?.id;
    if (changed) body.vision_model_id = model.id;
    if (controls.sends?.checked && (changed || !status.sharing_approved)) {
      body.vision_model_id = model.id;
      body.sends = true;
      body.confirm_sends = Boolean(controls.confirm_sends?.checked);
      body.confirm_target = model.target;
    } else if (!controls.sends?.checked && s.sends) {
      body.sends = false;
    }
  }
  return body;
}

export async function labelAgent(ui, params = {}) {
  const { state, api, modal, safely, watch } = ui;
  if (!state.roles.includes("manager"))
    throw new Error("This action is unavailable for your project role.");
  const labels = state.project.labels.filter((label) => label.id);
  const project = state.project.id;
  // A name that is no label of the project is one to add, and so is the first label.
  // Background is a label already, and none to work on.
  const asked = String(params.target ?? "").trim();
  const named = state.project.labels.some(
    (label) => !label.id && same(label.name, asked),
  )
    ? ""
    : asked;
  // Without a label that was asked for, the one this dialog last showed for the
  // project in this browser session, and the first label before any was shown.
  const last = remembered(project);
  // Asked to start it for another label, the first label that New label was not started
  // for, and the name of a new one when it was started for all of them.
  const begun = new Set((state.labelAgents || []).map((item) => item.label_id));
  const first = params.fresh
    ? labels.find((label) => !begun.has(label.id)) || null
    : labels.find((label) => label.id === Number(params.label_id)) ||
      labels.find((label) => same(label.name, named)) ||
      (named ? null : labels.find((label) => label.id === last) || labels[0]);
  const base = (id) => `/projects/${project}/labels/${id}/agent`;
  let status = null,
    // The status whose settings the form under Advanced shows.
    shown = null,
    pending = null,
    sequence = 0;
  modal(
    "New label",
    `<div class="label-agent">
      <div class="label-agent-state">
        <div class="label-agent-top">
          <label><span id="field-label-label">Label</span><select name="label" aria-labelledby="field-label-label">${labels.map((label) => labelOption(label, label === first)).join("")}<option value="${ADD}" ${first ? "" : "selected"}>Add a label…</option></select></label>
          <div data-going></div>
        </div>
        <div data-add></div>
        <div data-route></div>
        <div data-steps></div>
        <div data-review></div>
        <div data-limit></div>
      </div>
      <section class="agent-plan" role="status"></section>
    </div>
    <details class="label-record"><summary data-record-summary>Record</summary><div data-record></div></details>
    <details class="label-settings"><summary>Advanced</summary><div data-settings></div></details>`,
    async (f) => {
      const snapshot = await pending;
      if (snapshot?.adding) {
        const name = String(controls.new_label?.value ?? "").trim();
        if (!name) throw new Error("Name the label.");
        const saved = await api(`/projects/${project}/labels`, "POST", {
          name,
          base_version: state.project.version,
        });
        const known = new Set(labels.map((label) => label.id));
        const added = saved.labels.find(
          (label) => label.id && !known.has(label.id),
        );
        // The label exists now: show where it stands and what its first step would do.
        return () => labelAgent(ui, { label_id: added?.id });
      }
      // With no step to confirm the button closes the dialog.
      if (snapshot?.idle) return;
      // A preview that a newer one overtook returns nothing.
      if (
        !snapshot ||
        JSON.stringify(read()) !== JSON.stringify(snapshot.request)
      )
        throw new Error("Wait for the updated preview before confirming.");
      if (
        snapshot.request.action !== "start" &&
        controls.vision_model_id?.value &&
        controls.vision_model_id.value !== shown?.hosted?.id
      )
        throw new Error(
          "Save the vision model in Advanced before confirming this step.",
        );
      const label = snapshot.label;
      let result;
      try {
        result = await api(
          base(label) + "/run",
          "POST",
          {
            request: snapshot.request,
            fingerprint: snapshot.plan.fingerprint,
            project_version: snapshot.plan.project_version,
            allow_remote: f.has("remote"),
          },
          { "Idempotency-Key": snapshot.key },
        );
      } catch (error) {
        // The plan or the project moved on, so this preview can never be confirmed.
        if (error.status === 409) catchUp(snapshot.request);
        throw error;
      }
      if (f.has("standing") && snapshot.offer) await approveLater(snapshot);
      if (result.job_id) {
        // Masks appear in My Work; training and comparisons under Activity.
        state.page = counted.includes(result.action) ? "work" : "activity";
        safely(() => watch(result.job_id, project));
        return () => window.scrollTo(0, 0);
      }
      // A step without a job is done: show where the label stands now.
      return () => labelAgent(ui, { label_id: label });
    },
    "Close",
  );
  const form = document.querySelector("#action-form"),
    controls = form.elements,
    summary = form.querySelector(".agent-plan"),
    submit = form.querySelector('button[type="submit"]');
  const part = (name) => form.querySelector(`[data-${name}]`);
  // What a refusal said stays until the manager does something about it.
  const quiet = () => {
    const refusal = form.querySelector(".form-error");
    if (refusal) refusal.textContent = "";
  };
  // After a refusal the dialog reads where the label stands and previews the same step
  // again, so that the next confirmation is of what is then shown. It starts once the
  // dialog has given its buttons back, and until then nothing can be confirmed.
  function catchUp(request) {
    pending = Promise.resolve();
    setTimeout(() => {
      if (!summary.isConnected) return;
      pending = load(request.action);
    });
  }
  // The approval of every later step is a setting of the label. It is saved after the
  // step is confirmed: saved before, it would change the plan that was confirmed.
  async function approveLater({ label, plan, version }) {
    try {
      await api(base(label) + "/settings", "PUT", {
        base_version: version,
        vision_model_id: plan.vision.id,
        confirm_target: plan.vision.target,
        sends: true,
        confirm_sends: true,
      });
    } catch (error) {
      safely(() => {
        throw new Error(
          `The step was confirmed. The approval of later steps was not saved: ${error.message}`,
        );
      });
    }
  }
  const adding = () => controls.label.value === ADD;
  const chosenLabel = () => Number(controls.label.value);
  const chosenStep = () =>
    [...(form.querySelectorAll?.('input[name="step"]') || [])].find(
      (input) => input.checked,
    )?.value || null;
  const read = () => {
    const action = chosenStep();
    if (action === "start") {
      const changes = readSettings(controls, shown || status);
      return Object.keys(changes).length > 1
        ? { action, start_settings: changes }
        : { action };
    }
    const limit = Number(controls.limit?.value);
    return {
      action,
      ...(limit ? { limit } : {}),
    };
  };
  function offerLimit(action) {
    if (action === "start") {
      const s = status.settings;
      if (!controls.recipe)
        part("limit").innerHTML = `<div class="label-start-fields">
          ${s.batch_size != null ? `<label><span>Cases per batch</span><input type="number" name="batch_size" min="1" max="100" required value="${s.batch_size}"></label>` : ""}
          ${trainingFields(s, false)}
        </div>`;
      return;
    }
    const size = action === "first" ? status.settings.batch_size : null;
    if (counted.includes(action) && controls.limit) {
      controls.limit.placeholder = size ?? "usual";
      return;
    }
    part("limit").innerHTML = counted.includes(action)
      ? `<label class="label-limit"><span>Cases</span><input type="number" name="limit" min="1" max="100" placeholder="${size ?? "usual"}" value="${esc(controls.limit?.value || "")}"><small>${size ? "This batch only. Change the default in Advanced." : "Leave empty for the usual number."}</small></label>`
      : "";
  }
  async function preview() {
    const ticket = ++sequence;
    const label = chosenLabel();
    offerLimit(chosenStep());
    const request = read();
    // Where the label stands is said once: at the right while no step is chosen, and
    // under the steps while the right shows what the chosen step would do.
    const said = form.querySelector(".label-step-sentence");
    if (said) said.hidden = !request.action || request.action === "start";
    if (!request.action) {
      // Nothing is chosen to confirm: people review, work is under way, or New label
      // goes on by itself and says what it is doing.
      summary.innerHTML = idleView(status);
      submit.textContent = "Close";
      submit.disabled = false;
      return { idle: true };
    }
    submit.disabled = true;
    summary.textContent = "Checking the step…";
    try {
      if (
        request.action === "start" &&
        controls.recipe.value === "nnunet-v2" &&
        !controls.modality.value
      )
        throw new Error("Choose CT or MRI for nnU-Net v2.");
      if (!form.checkValidity())
        throw new Error(
          request.action === "start" && controls.batch_size?.validity?.valid
            ? "Check the values in Advanced."
            : "Choose between 1 and 100 cases.",
        );
      const plan = await api(base(label) + "/preview", "POST", request);
      if (ticket !== sequence || !summary.isConnected) return;
      // Only offer to approve the exact connection in this preview.
      const host = plan.vision?.host;
      const offer =
        following(status) &&
        !status.sharing_approved &&
        host &&
        status.vision_models?.some(
          (m) => m.id === status.hosted?.id && m.target === plan.vision.target,
        ) &&
        plan.destinations?.length &&
        plan.destinations.every((to) => to === host);
      // Under whom the label goes on is said with the step too, which a manager
      // confirms in place of New label.
      const going = following(status);
      summary.innerHTML =
        planView(plan, state.models, offer ? host : "", status) +
        (going ? `<small class="label-since">${since(going)}</small>` : "");
      submit.textContent = plan.check?.corrector
        ? "Check and correct masks"
        : confirm[plan.action];
      submit.disabled = Boolean(plan.blocker);
      // One key a preview: the same confirmation twice is one run.
      return {
        request,
        plan,
        label,
        key: randomId(),
        offer,
        version: status.settings.version,
      };
    } catch (error) {
      if (ticket === sequence)
        summary.textContent =
          request.start_settings &&
          /start[_ ]settings.*extra inputs/i.test(error.message)
            ? "Restart the MONAI Label server and refresh to save settings with Start."
            : error.message;
    }
  }
  async function showRecord(label) {
    const record = await api(base(label) + "/record");
    if (label !== chosenLabel() || !summary.isConnected) return;
    part("record-summary").textContent = `Record · ${recordSummary(record)}`;
    part("record").innerHTML = recordView(record);
  }
  // A label that does not exist yet stands nowhere: the dialog asks for its name only.
  function offerAdd() {
    status = null;
    for (const name of ["route", "going", "steps", "review", "limit"])
      part(name).innerHTML = "";
    for (const name of ["record", "settings"])
      form.querySelector(`.label-${name}`).hidden = true;
    if (!controls.new_label) part("add").innerHTML = addView(named);
    summary.innerHTML = `<p>${esc(addNote)}</p>`;
    submit.textContent = "Add label";
    submit.disabled = false;
    return { adding: true };
  }
  // The step that is chosen for the manager: the one asked for, else the one New label
  // proposes. For a label that goes on by itself none is chosen while it works or waits
  // for the review, and what it is doing is shown instead. Where it waits for a manager,
  // the step it waits at is chosen.
  function pick(wanted) {
    const offered = status.steps.filter((item) => item.available);
    const asked = offered.find((item) => item.action === wanted);
    if (asked) return asked.action;
    const going = following(status);
    if (going && !["manager", "stopped"].includes(going.state)) return null;
    return (
      offered.find((item) => item.action === going?.step) ||
      offered.find((item) => item.proposed)
    )?.action;
  }
  // Where the label stands, at the left.
  function show(chosen) {
    const views = {
      route: routeView,
      going: goingView,
      steps: (status) => stepsView(status, chosen),
      review: reviewView,
    };
    for (const [name, view] of Object.entries(views))
      part(name).innerHTML = status.refusal ? "" : view(status);
  }
  let preferredSlices;
  function showSettings() {
    part("settings").innerHTML = settingsView(status);
    preferredSlices = status.settings.check_slices;
    shown = status;
  }
  // What a status says apart from how far the work under way is.
  const steady = (value) =>
    JSON.stringify(value, (key, item) =>
      key === "job" && item ? { id: item.id, step: item.step } : item,
    );
  // While this dialog is open the page behind it does not refresh, and New label may
  // take a step meanwhile. So the dialog reads where the label stands every few seconds.
  // Settings that are open, and a number of cases that is typed, stay as they are.
  async function follow() {
    const dialog = document.querySelector("#dialog");
    if (!summary.isConnected || !status || adding() || dialog.dataset?.busy)
      return;
    const label = chosenLabel(),
      ticket = sequence;
    let loaded;
    try {
      loaded = await api(base(label));
    } catch {
      // The next look reads it again.
      return;
    }
    if (ticket !== sequence || !summary.isConnected || !status) return;
    if (
      dialog.dataset?.busy ||
      JSON.stringify(loaded) === JSON.stringify(status)
    )
      return;
    const moved = steady(loaded) !== steady(status);
    const before = chosenStep();
    status = loaded;
    if (!moved) {
      // Only the work under way is further on.
      if (!before) summary.innerHTML = idleView(status);
      return;
    }
    // While drafting a new run, keep all its controls together, even when
    // Advanced was collapsed after editing. A stale revision requires a reload.
    if (before === "start" && status.step === "start" && !status.refusal) {
      if (shown.settings.version !== status.settings.version) {
        pending = load(before, { said: RELOADED, open: true });
        return;
      }
      pending = preview();
      return;
    }
    const chosen = pick(before);
    if (before !== chosen) part("limit").innerHTML = "";
    show(chosen);
    if (!form.querySelector(".label-settings").open || before !== chosenStep())
      showSettings();
    safely(() => showRecord(label));
    // What was previewed may no longer hold, so it is previewed again.
    pending = preview();
  }
  // Read where the label stands, then preview the step it proposes. `said` is what the
  // settings say of a save.
  async function load(step, { said = "", open = false } = {}) {
    const ticket = ++sequence;
    if (adding()) return offerAdd();
    const label = chosenLabel();
    part("add").innerHTML = "";
    for (const name of ["record", "settings"])
      form.querySelector(`.label-${name}`).hidden = false;
    submit.disabled = true;
    summary.textContent = "Reading where the label stands…";
    try {
      const loaded = await api(base(label));
      if (ticket !== sequence || !summary.isConnected) return;
      status = loaded;
      remember(project, label);
      if (status.step === "start" || shown?.step === "start")
        part("limit").innerHTML = "";
      show(pick(step));
      showSettings();
      if (said) {
        part("settings-status").textContent = said;
        // Said where it is seen: the settings may be closed.
        if (open) form.querySelector(".label-settings").open = true;
      }
      safely(() => showRecord(label));
      return preview();
    } catch (error) {
      if (ticket === sequence) summary.textContent = error.message;
    }
  }
  // `step` is the step that stays chosen after the settings are read again.
  async function save(body, step = chosenStep()) {
    const note = part("settings-status");
    try {
      await api(base(chosenLabel()) + "/settings", "PUT", body);
    } catch (error) {
      if (error.status === 409) {
        // Another manager saved these settings meanwhile. Show them as they are now,
        // and say that nothing of this save was kept.
        pending = load(step, { said: RELOADED, open: true });
        return;
      }
      if (note) note.textContent = error.message;
      // A switch shows what is saved, not what was tried.
      if (controls.treat_as_new && status)
        controls.treat_as_new.checked = status.settings.treat_as_new;
      if (controls.continues && status)
        controls.continues.checked = status.agent
          ? status.agent.on
          : status.settings.continues;
      return;
    }
    pending = load(step, { said: SAVED });
  }
  const listener = new AbortController();
  const looks = window.setInterval(() => safely(follow), FOLLOW);
  document.querySelector("#dialog").addEventListener(
    "close",
    () => {
      listener.abort();
      window.clearInterval(looks);
    },
    { once: true },
  );
  form.addEventListener(
    "input",
    (event) => {
      if (!summary.isConnected) return;
      const name = event.target.name;
      quiet();
      // A setting that is edited is not saved yet, whatever the last save said.
      if (!["label", "step", "limit"].includes(name) && part("settings-status"))
        part("settings-status").textContent = "";
      // A one-time case count applies only to this step of this label.
      if (name === "label" || name === "step") part("limit").innerHTML = "";
      if (name === "label") pending = load();
      else if (name === "step" || name === "limit") pending = preview();
      else if (name === "vision_model_id" && shown) {
        part("sharing").innerHTML = sharingView(shown, event.target.value);
      } else if (name === "sends" && controls.confirm_sends) {
        part("confirm-sharing").hidden = !event.target.checked;
        controls.confirm_sends.checked = false;
      }
      if (["label", "step", "limit"].includes(name)) return;
      // Auto-accept needs full coverage. Restore the preferred sample when it is off.
      if (name === "auto_accept") {
        const slices = controls.check_slices;
        if (event.target.checked) preferredSlices = slices.value;
        slices.disabled = event.target.checked;
        slices.value = slices.disabled ? "every" : preferredSlices;
      }
      if (chosenStep() === "start") {
        if (name === "recipe")
          part("modality").hidden = event.target.value !== "nnunet-v2";
        if (name === "vision_model_id" || name === "treat_as_new")
          form.querySelector(".label-route").textContent = firstSource(
            status,
            controls.treat_as_new?.checked,
            controls.vision_model_id?.value,
          );
        if (name === "continues") {
          const hint = form.querySelector("#label-going-state");
          hint.textContent = startMode(event.target.checked);
          form.querySelector(".label-going-switch").title = hint.textContent;
        }
        pending = preview();
      } else if (name === "treat_as_new" && status)
        // The route is a setting of the label: the switch saves it at once.
        safely(() =>
          save({
            base_version: status.settings.version,
            treat_as_new: event.target.checked,
          }),
        );
      else if (name === "continues" && status)
        // So does this switch. The step that was chosen for the manager is let go:
        // turned on, New label takes it; turned off, the proposed one is chosen again.
        safely(() =>
          save(
            {
              base_version: status.settings.version,
              continues: event.target.checked,
            },
            null,
          ),
        );
    },
    { signal: listener.signal },
  );
  form.addEventListener(
    "click",
    (event) => {
      if (!summary.isConnected || !status) return;
      const name = event.target.name;
      if (name === "save_settings") quiet();
      if (name === "open_run") {
        document.querySelector("#dialog").close();
        safely(() => ui.action("agents-open", `label-${chosenLabel()}`));
        return;
      }
      if (name === "open_work" || name === "open_reviews")
        // The page behind the dialog opens where these masks wait.
        document.querySelector("#dialog").close();
      else if (name === "save_settings")
        // Against the settings that the form shows, which may be older than the status.
        safely(() => save(readSettings(controls, shown || status)));
    },
    { signal: listener.signal },
  );
  // The Agents page opens the dialog on a step or on the settings.
  pending = load(params.step);
  if (params.advanced) form.querySelector(".label-settings").open = true;
}
