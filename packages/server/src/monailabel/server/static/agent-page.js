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

// The Agents page. An agent is a capability in one stage of the work: data comes in, is
// annotated, is checked, and a model learns from it. A run is an agent at work on
// something. New label is the autopilot: it takes one label through all four stages in
// rounds and uses the other agents as its steps. The page lists the runs first, then
// the agents in the order of the work, then the runs that have ended. A run of New
// label has a page of its own. Activity stays the log of all jobs.

import { icon } from "./icons.js";
import {
  agentLink,
  button,
  counted,
  escapeHTML as esc,
  jobFinished,
  jobName,
} from "./ui.js";
import { canPredict, correctable, generatedMasks } from "./agents.js";
import { noCheckerMessage } from "./mask-check.js";
import { samples } from "./workspace-lists.js";
import {
  activeRuns,
  jobCells,
  jobRow,
  jobState,
  labelCells,
  labelFinished,
  labelDot,
  labelRow,
  pill,
  readerAction,
  runJobs,
  runState,
  runsTable,
} from "./agent-parts.js";
import { jobView } from "./agent-job.js";
import { kindView } from "./agent-kind.js";
import { runView } from "./agent-run.js";

// The stages of the work, in order. Every agent belongs to one.
export const agentGroups = ["Data", "Annotation", "Quality", "Learning"];

const MANAGER = "A manager of this project starts it.";
const EDITOR = "A manager or an annotator of this project starts it.";
// How many of the latest log lines of work under way the page shows.
const LOG_LINES = 12;
// How many finished runs the page lists. Activity lists all jobs.
const FINISHED = 8;

// What New label is, said where it stands among the agents.
export const autopilot =
  "Takes one label through all four stages by itself, in rounds, and waits only for the people who review. It uses the agents below as its steps.";

// Every agent of the project, in the order of the work. `action` is the button that
// opens its preview where the agent can start, `ready` says what it would work on, and
// `reason` says in a sentence why it cannot start here, `short` in a few words. `kinds`
// are the kinds of job that are its runs. `needs` is what it needs, each with whether
// the project has it now. `uses` are the steps of New label that are this agent's work.
// `accepted` says whether the project has an accepted annotation.
export function projectAgents(state, accepted = false) {
  if (!state.project) return [];
  const info = state.agents;
  const manager = state.roles.includes("manager");
  const started = state.labelAgents || [];
  const volumes = state.assets.some((a) => a.kind === "volume3d");
  // The models that can make masks here. Generate masks names its labels, so a
  // pretrained model counts also while the project has no label that it segments.
  const segmenting = info?.models.length || 0;
  const unchanged = generatedMasks(state).filter((m) => !m.edited).length;
  const learner = state.learners.some((l) => !l.archived);
  const available = info?.available.length || 0;
  const preparable = info?.preparable?.length || 0;
  const submitted = info?.submitted?.length || 0;
  const edits = correctable(state).length;
  const checkers = info?.checkers?.length || 0;
  const can = {
    prepare: Boolean(info) && canPredict(state, info.preparable, true),
    compare: canPredict(state, info?.submitted),
  };
  const need = (ok, text, page = null, link = "") => ({
    ok: Boolean(ok),
    text,
    page,
    link,
  });
  const agent = (key, group, symbol, title, about, offer, why, kinds = []) => ({
    key,
    group,
    icon: symbol,
    title,
    ...about,
    action: why[0] ? null : offer,
    reason: why[0],
    short: why[0] ? why[1] : "",
    kinds,
  });
  return [
    agent(
      "discover",
      "Data",
      "server",
      "Dataset discovery",
      {
        description: "Shortlists distinct patients from a saved DICOM archive.",
        does: "Searches a DICOM archive that is saved for this project and shortlists series of distinct patients. You choose which of them to import.",
        worksOn: "The studies of the saved archive, by their DICOM attributes.",
        produces: ["A shortlist to import from. What you import appears under Datasets.", "datasets", "Open Datasets"],
        needs: [
          need(info?.archives, "A DICOM archive that is saved for this project"),
          need(manager, "A manager of this project to start it"),
        ],
        sends: "Search queries to the saved archive. No image of this project leaves the server.",
        ready: "Ready",
        uses: [],
        unused: "New label does not use it: it works on the volumes the project has.",
      },
      ["Find series", "agent-acquire"],
      !manager
        ? [MANAGER, "A manager starts it"]
        : info?.archives
          ? [""]
          : ["No DICOM archive is saved for this project.", "Needs a saved DICOM archive"],
    ),
    agent(
      "select",
      "Data",
      "layers",
      "Case selection",
      {
        description: "Ranks unannotated cases so that people annotate the most useful ones first.",
        does: "Ranks the unannotated cases, one per patient or slide, by diversity, model uncertainty or estimated effort.",
        worksOn: `Unannotated cases that can be assigned: ${available}.`,
        produces: ["A ranked list on this page, with the buttons that assign its cases or generate their masks.", null, ""],
        needs: [
          need(available > 1, `Two or more unannotated cases: ${available}`),
          need(manager, "A manager of this project to start it"),
        ],
        sends: "Nothing with a local model. Ranking with a hosted model sends images to its host, which the preview states and you confirm.",
        ready: `Ready · ${counted(available, "case")}`,
        uses: [],
        unused: "New label does not use it: it takes the cases in the order of its split, the held-out ones first.",
      },
      ["Rank cases", "agent-rank"],
      !manager
        ? [MANAGER, "A manager starts it"]
        : available > 1
          ? [""]
          : ["Fewer than two unannotated cases are left to rank.", "Needs two unannotated cases"],
      ["select"],
    ),
    agent(
      "label",
      "Autopilot",
      "network",
      "New label",
      {
        description: autopilot,
        does: "Takes one label from its first masks to a local model: it makes masks, has them checked where that is set up, waits for people to review them, trains a version and compares it on held-out cases, round by round until every case has a mask. It says how the version scored and leaves the choice of a model to people.",
        worksOn: "One label of a project with 3D volumes. Each label is a run of its own.",
        produces: ["Masks in My Work and Reviews, and versions of a local model with their comparisons under Models.", "models", "Open Models"],
        needs: [
          need(volumes, "3D volumes in this project"),
          need(manager, "A manager of this project to start it"),
        ],
        sends: "Local annotation stays on this server. Hosted annotation and mask checks send slices to the vision model in Advanced. A manager approves each step or allows automatic sharing with that model and endpoint.",
        ready: started.length
          ? `${counted(started.length, "label")} started`
          : "Ready",
        uses: ["start", "annotate", "check", "review", "train", "compare"],
        unused: "",
      },
      started.length
        ? ["Start for another label", "agent-label", "new"]
        : ["Start for a label", "agent-label"],
      !manager
        ? [MANAGER, "A manager starts it"]
        : volumes
          ? [""]
          : ["New label works on 3D volumes, and this project has none.", "Needs 3D volumes"],
    ),
    agent(
      "prepare",
      "Annotation",
      "scan",
      "Batch segmentation",
      {
        description: "Generates masks for many cases and flags shapes that look wrong.",
        does: "Generates a mask of the labels you name for each chosen case, with a model of this project, and flags shapes that look wrong. You choose which masks go to Reviews.",
        worksOn: segmenting
          ? `Cases without a mask that a model of this project can segment: ${preparable}.`
          : `Cases without a mask: ${preparable}. No model of this project segments them yet.`,
        produces: ["Generated masks, which wait in My Work to be inspected and sent to review.", "work", "Open My Work"],
        needs: [
          need(segmenting, "A model of this project that segments its cases", "models", "Open Models"),
          need(segmenting ? can.prepare : preparable, `Cases without a mask: ${preparable}`),
          need(info, "A manager or an annotator of this project to start it"),
        ],
        sends: "Nothing with a local model. The first masks of a label that no local model segments show slices to a hosted vision model, which the preview states and you confirm.",
        ready: `Ready · ${counted(preparable, "case")}`,
        uses: ["annotate"],
        unused: "",
      },
      ["Generate masks", "agent-prepare"],
      !info
        ? [EDITOR, "A manager or an annotator starts it"]
        : can.prepare
          ? [""]
          : !segmenting
            ? ["No model of this project can segment its cases. Set one up under Models.", "Needs a model"]
            : ["No case is left that a model of this project can segment.", "No case is left to segment"],
      ["batch_annotate"],
    ),
    agent(
      "correct",
      "Annotation",
      "segment",
      "Correction assistant",
      {
        description: "Carries an edit you made on one slice to the slices near it.",
        does: "Takes a slice you edited and suggests the same kind of change on the slices near it. You keep or discard each suggestion in the viewer.",
        worksOn: `Your saved edits on 3D volumes that are not submitted yet: ${edits}.`,
        produces: ["Suggested slice edits in your own draft, which you review in the viewer.", "work", "Open My Work"],
        needs: [need(edits, `A saved edit of yours on a 3D volume: ${edits}`)],
        sends: "Nothing. It runs on this server.",
        ready: `Ready · ${counted(edits, "saved edit")}`,
        uses: [],
        unused: "New label does not use it. People use it while they correct a mask in the review step.",
      },
      ["Suggest slice edits", "agent-correct"],
      edits
        ? [""]
        : ["You have no saved edit on a 3D volume. Edit a slice in a viewer first.", "Opens from a saved edit"],
    ),
    agent(
      "check",
      "Quality",
      "vision",
      "Mask check",
      {
        description: "A vision model looks at slices of generated masks and says which need a correction.",
        does: "Looks at slices of each generated mask and says, for each label, that the outline looks right or needs a correction, with the reason. Started here it accepts, rejects and submits nothing.",
        worksOn: `Generated masks that wait in My Work and that nobody has changed: ${unchanged}.`,
        produces: ["Advice under each mask in My Work. With the option on, a local model draws the flagged slices again.", "work", "Open My Work"],
        needs: [
          need(checkers, "A hosted vision model", "models", "Add one under Models"),
          need(unchanged, `Generated masks that wait unchanged: ${unchanged}`),
          need(info, "A manager or an annotator of this project to start it"),
        ],
        sends: "One picture of each checked slice, to the host of the model you choose. The preview states how many pictures and which host before anything is sent.",
        ready: `Ready · ${counted(unchanged, "mask")}`,
        uses: ["check"],
        optional: true,
        unused: "",
      },
      ["Check generated masks", "agent-checkall"],
      !info
        ? [EDITOR, "A manager or an annotator starts it"]
        : !checkers
          ? [noCheckerMessage, "Needs a hosted vision model"]
          : unchanged
            ? [""]
            : ["No generated mask waits to be checked.", "No generated mask waits"],
      ["mask_check"],
    ),
    agent(
      "compare",
      "Quality",
      "compare",
      "Second read",
      {
        description: "Compares submitted masks with a model’s prediction, the largest differences first.",
        does: "Predicts each submitted case again with a model of this project and compares the result with the submitted mask. Reviewers see the largest differences first.",
        worksOn: `Submitted cases that a model of this project can segment: ${submitted}.`,
        produces: ["The differences beside each case in Reviews.", "review", "Open Reviews"],
        needs: [
          need(can.compare, `Submitted cases a model of this project can segment: ${submitted}`),
          need(manager, "A manager of this project to start it"),
        ],
        sends: "Nothing with a local model. A hosted model is sent the submitted images, which the preview states and you confirm.",
        ready: `Ready · ${counted(submitted, "case")}`,
        uses: [],
        unused: "New label does not use it. Its own Compare step scores a trained version on held-out cases.",
      },
      ["Compare", "agent-compare"],
      !manager
        ? [MANAGER, "A manager starts it"]
        : can.compare
          ? [""]
          : ["No submitted case is left that a model of this project can segment.", "Needs submitted cases"],
      ["second_read"],
    ),
    agent(
      "learn",
      "Learning",
      "network",
      "Learning advisor",
      {
        description: learner
          ? "Says whether training again is worthwhile, from the training groups and the results on held-out cases."
          : "Sets up training: a base model and the labels to learn from accepted annotations.",
        does: "Says whether training again is worthwhile: how many accepted patient groups are new, and how the latest version scored on held-out cases. Training and comparisons are started under Models.",
        worksOn: "The accepted annotations and the training setups of this project.",
        produces: ["Advice in a dialog. Trained versions and their comparisons appear under Models.", "models", "Open Models"],
        needs: [
          need(learner || accepted, "An accepted annotation, or a training setup"),
          need(manager, "A manager of this project to start it"),
        ],
        sends: "Nothing. Training runs on this server, or on a training worker registered with it.",
        ready: "Ready",
        uses: ["train", "compare"],
        unused: "",
      },
      [learner ? "Check readiness" : "Set up training", "agent-learn"],
      !manager
        ? [MANAGER, "A manager starts it"]
        : learner || accepted
          ? [""]
          : ["No annotation is accepted yet. Training learns from accepted annotations.", "Needs an accepted annotation"],
      ["train", "evaluate", "label_compare"],
    ),
  ];
}

// What the address of the page names: a run of New label by its label, an agent by
// its key, and else nothing, which shows the runs and the agents. An address that names
// a label New label was not started for shows them too.
export function chosenAgent(state, agents = projectAgents(state)) {
  const key = state.agent || "";
  const item = (state.labelAgents || []).find(
    (label) => key === `label-${label.label_id}`,
  );
  if (item) return { kind: "label", key, item };
  // A job that is a run of an agent, by its id.
  const job = key.startsWith("run-")
    ? runJobs(state).find((one) => `run-${one.id}` === key)
    : null;
  if (job)
    return {
      kind: "job",
      key,
      job,
      agent: agents.find((one) => one.kinds.includes(job.kind)) || null,
    };
  const agent = agents.find((one) => one.key === key);
  return agent ? { kind: "agent", key, agent } : { kind: "list", key: "" };
}

// The title of the page and the way back, for the workspace's header. `html` is the
// title as the header shows it: a run with its label's colour before it and how it
// stands after it, an agent with its stage.
export function agentsHeading(state) {
  const chosen = state.project ? chosenAgent(state) : { kind: "list" };
  const crumb = (where) =>
    `${agentLink("", "Agents")} <span aria-hidden="true">›</span> ${where}`;
  if (chosen.kind === "label") {
    // A manager's page shows what the label's own reading says of it.
    const read =
      state.agentDetail?.key === chosen.key && state.agentDetail.status;
    const { tone, word } = runState(
      (read && !read.refusal && read.agent) || chosen.item,
    );
    const title = `New label · ${chosen.item.label}`;
    return {
      title,
      crumb: crumb("Runs"),
      html: `${labelDot(chosen.item.color)}<span>${esc(title)}</span>${pill(tone, word)}`,
    };
  }
  if (chosen.kind === "job") {
    const { tone, word } = jobState(chosen.job);
    const title = jobName(chosen.job.kind);
    return {
      title,
      crumb: crumb("Runs"),
      html: `<span class="run-icon">${icon(chosen.agent?.icon || "play")}</span><span>${esc(title)}</span>${pill(tone, word)}`,
    };
  }
  if (chosen.kind === "agent") {
    const { agent } = chosen;
    return {
      title: agent.title,
      crumb: crumb(agent.group),
      html: `<span>${esc(agent.title)}</span><span class="chip">${agent.group}</span>`,
    };
  }
  return { title: "Agents", crumb: "" };
}

// What the page reads for a run of New label beside the project's data: where the label
// stands and its record, as a manager reads them, and the latest log lines of its work
// under way. The page reads it again with every refresh, which work under way causes
// every few seconds.
export async function agentDetail(state, api) {
  const chosen = chosenAgent(state);
  if (chosen.kind === "job") {
    // A job's page shows the latest lines of its log, where the account may read it.
    const log = await api(
      `/jobs/${chosen.job.id}/logs?limit=${LOG_LINES}`,
    ).catch(() => null);
    return { key: chosen.key, job: chosen.job.id, log };
  }
  if (chosen.kind !== "label") return null;
  const base = `/projects/${state.project.id}/labels/${chosen.item.label_id}/agent`;
  const manager = state.roles.includes("manager");
  const [status, record] = manager
    ? await Promise.all([api(base), api(`${base}/record`)])
    : [null, null];
  // Older servers don't mark independent references in the label-wide record.
  // For mixed datasets, use the server's own patient-group assignments.
  const needsMembership =
    status?.cases.evaluation_only &&
    record.corrections.some((c) => c.evaluation_only == null) &&
    (!state.agentTab || ["overview", "activity"].includes(state.agentTab));
  const cases =
    manager && (state.agentTab === "cases" || needsMembership)
      ? await api(`${base}/cases`).catch(() => null)
      : null;
  let runRecord = record;
  if (needsMembership) {
    const included = new Set(
      (cases || [])
        .filter((c) => c.membership !== "evaluation_only")
        .map((c) => c.asset_id),
    );
    runRecord = {
      ...record,
      corrections: record.corrections.filter((c) => included.has(c.asset_id)),
    };
  }
  const job = (status?.agent || chosen.item).job;
  // An account that may not read the log is shown the progress without it.
  const log = job
    ? await api(`/jobs/${job.id}/logs?limit=${LOG_LINES}`).catch(() => null)
    : null;
  return {
    key: chosen.key,
    status,
    record: runRecord,
    cases,
    job: job?.id || null,
    log,
  };
}

// The runs that are not finished, as rows. `compact` is how Overview shows them.
export function runningRows(state, agents, compact = false) {
  const { labels, jobs } = activeRuns(state);
  const symbol = (job) =>
    agents.find((agent) => agent.kinds.includes(job.kind))?.icon;
  return [
    ...labels.map((item) => labelRow(state, item, compact)),
    ...jobs.map((job) => jobRow(state, job, symbol(job), compact)),
  ];
}

// How many runs are not finished, and how many of them wait for the reader.
export function runCount(state) {
  const { labels, jobs } = activeRuns(state);
  return {
    runs: labels.length + jobs.length,
    waiting: labels.filter((item) => readerAction(state, item).waits).length,
  };
}

function running(state, agents) {
  const rows = runningRows(state, agents);
  const { runs, waiting } = runCount(state);
  return `<section class="agents-section" aria-labelledby="agents-running-title">
    <div class="agents-heading"><h2 id="agents-running-title">Running now</h2><p>${runs ? `${counted(runs, "run")}${waiting ? ` · ${waiting} ${waiting === 1 ? "waits" : "wait"} for you` : ""}` : "Nothing is at work."}</p></div>
    ${rows.length ? `<ul class="card run-rows">${rows.join("")}</ul>` : ""}
  </section>`;
}

// One agent as a card: what it is for, what it would work on or what it needs, and its
// start button. While a run of it is under way the card shows that run.
function agentCard(state, agent) {
  const live = runJobs(state, agent.kinds).find((job) => !jobFinished(job));
  const foot = live
    ? `${pill("work", jobState(live).word)}${agentLink(`run-${live.id}`, "View progress")}`
    : agent.action
      ? `<span class="agent-ready">${esc(agent.ready)}</span>${button(agent.action[0], agent.action[1], agent.action[2] || "")}`
      : `<span class="agent-needs">${esc(agent.short)}</span>`;
  return `<li class="agent-card" data-agent="${agent.key}"><div class="agent-top"><span class="agent-symbol">${icon(agent.icon)}</span><h4>${agentLink(agent.key, agent.title)}</h4></div><p>${esc(agent.description)}</p><div class="agent-foot">${foot}</div></li>`;
}

function catalogue(state, agents) {
  const auto = agents.find((agent) => agent.key === "label");
  const labels = (state.labelAgents || []).filter(
    (item) => !labelFinished(item),
  ).length;
  const columns = agentGroups
    .map(
      (group, index) =>
        `<section class="stage-col" aria-labelledby="stage-${index}"><h3 id="stage-${index}"><b>${index + 1}</b>${group}${index < agentGroups.length - 1 ? '<span aria-hidden="true">→</span>' : ""}</h3><ul>${agents
          .filter((agent) => agent.group === group)
          .map((agent) => agentCard(state, agent))
          .join("")}</ul></section>`,
    )
    .join("");
  return `<section class="agents-section" aria-labelledby="agents-catalogue-title">
    <div class="agents-heading"><h2 id="agents-catalogue-title">Agents</h2><p>What this project can start, in the order of the work.</p></div>
    <div class="autopilot" data-agent="label">
      <span class="agent-symbol">${icon(auto.icon)}</span>
      <div class="autopilot-text"><h3>${agentLink(auto.key, auto.title)} <span class="chip">Autopilot</span></h3><p>${esc(auto.description)}</p></div>
      <div class="autopilot-act">${labels ? `<span class="muted">${counted(labels, "label")} running</span>` : ""}${auto.action ? button(auto.action[0], auto.action[1], auto.action[2] || "", "primary") : `<span class="agent-needs">${esc(auto.short)}</span>`}</div>
    </div>
    <div class="stage-cols">${columns}</div>
  </section>`;
}

// The runs that have ended, latest first: the labels of New label that nothing waits
// for, and after them the jobs of the agents.
function finished(state) {
  const jobs = runJobs(state)
    .filter(jobFinished)
    .slice(0, FINISHED)
    .map((job) => jobCells(state, job, true));
  const labels = (state.labelAgents || [])
    .filter(labelFinished)
    .map((item) => labelCells(item));
  const rows = [...labels, ...jobs].slice(0, FINISHED);
  if (!rows.length) return "";
  return `<section class="agents-section" aria-labelledby="agents-finished-title">
    <div class="agents-heading"><h2 id="agents-finished-title">Finished runs</h2><p>The latest. <button type="button" class="link-button" data-page="activity">Activity</button> lists every job.</p></div>
    ${runsTable("agents-finished-title", "Run", rows)}
  </section>`;
}

// The Agents page: the runs that are under way, the agents in the order of the work,
// and the runs that have ended. A run of New label and an agent are each shown on a
// page of their own.
export function agentsPage(state, statusOf) {
  const accepted = samples(state).some((a) => statusOf(a) === "accepted");
  const agents = projectAgents(state, accepted);
  const chosen = chosenAgent(state, agents);
  if (chosen.kind === "label")
    return `<div class="agents-page">${runView(state, chosen.item, state.agentDetail)}</div>`;
  if (chosen.kind === "job")
    return `<div class="agents-page">${jobView(state, chosen.job, chosen.agent, state.agentDetail)}</div>`;
  if (chosen.kind === "agent")
    return `<div class="agents-page">${kindView(state, chosen.agent)}</div>`;
  return `<div class="agents-page">
    <p class="agents-sub">Agents do the work between people: they make masks, check them, train a model and compare it. A run is an agent at work.</p>
    ${running(state, agents)}
    ${catalogue(state, agents)}
    ${finished(state)}
  </div>`;
}
