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

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  agentDetail,
  agentGroups,
  agentsHeading,
  agentsPage,
  chosenAgent,
  projectAgents,
  runCount,
} from "../../packages/server/src/monailabel/server/static/agent-page.js";
import { kindView } from "../../packages/server/src/monailabel/server/static/agent-kind.js";
import {
  clock,
  jobState,
  runLine,
  runState,
  stamp,
} from "../../packages/server/src/monailabel/server/static/agent-parts.js";
import {
  events,
  scoreChart,
} from "../../packages/server/src/monailabel/server/static/agent-run.js";
import { agentAction } from "../../packages/server/src/monailabel/server/static/agents.js";
import { home } from "../../packages/server/src/monailabel/server/static/overview.js";
import { myWork } from "../../packages/server/src/monailabel/server/static/work.js";
import {
  agentFromURL,
  pageFromURL,
  pageURL,
  tabFromURL,
} from "../../packages/server/src/monailabel/server/static/navigation.js";

const source = (name) =>
  readFileSync(
    new URL(
      `../../packages/server/src/monailabel/server/static/${name}`,
      import.meta.url,
    ),
    "utf8",
  );
const hostile = '<img src=x onerror="alert(1)">';
const statusOf = (asset) => asset.status || "unannotated";
const count = (text, part) => text.split(part).length - 1;

const volume = (id, extra = {}) => ({
  id,
  name: `case-${id}`,
  kind: "volume3d",
  revision: 1,
  annotation_id: null,
  spatial_shape: [64, 64, 32],
  group_id: `g-${id}`,
  ...extra,
});
const STEPS = ["start", "annotate", "check", "review", "train", "compare"];
// The steps of a round with the label at `now`. The check is left out, as it is on a
// server without a hosted vision model.
const path = (now, left = { check: "no hosted vision model" }) =>
  STEPS.map((step, index) => ({
    step,
    state:
      step in left
        ? "left_out"
        : step === now
          ? "now"
          : index < STEPS.indexOf(now)
            ? "done"
            : "ahead",
    reason: left[step] || null,
  }));
const going = (extra = {}) => ({
  project_id: "p",
  label_id: 1,
  label: "Spleen",
  color: "#a05da0",
  on: true,
  by: "owner",
  since: "2030-01-01T09:05:00Z",
  state: "working",
  step: "train",
  sentence: "A local model is being trained.",
  next: null,
  takes: null,
  job: null,
  generated: 0,
  submitted: 0,
  mine: 0,
  model: null,
  standing: null,
  started_at: "2030-01-01T09:00:00Z",
  round: 2,
  rounds_about: 4,
  path: path("train"),
  per_round: 5,
  left: 10,
  cases: 20,
  accepted: 8,
  ...extra,
});
const run = (id, kind, extra = {}) => ({
  id,
  kind,
  status: "succeeded",
  progress: 1,
  progress_message: "",
  created_at: "2030-01-01T09:00:00Z",
  finished_at: "2030-01-01T09:10:00Z",
  started_by: "owner",
  label_run: null,
  request: { plan: {}, model_id: "m", label_ids: [1] },
  result: { items: [], checks: [], proposal_ids: [], annotation_ids: [] },
  ...extra,
});
function project(extra = {}) {
  return {
    project: {
      id: "p",
      version: 3,
      labels: [
        { id: 0, name: "Background" },
        { id: 1, name: "Spleen" },
        { id: 2, name: "Liver" },
      ],
    },
    user: { id: "u" },
    roles: ["manager"],
    members: [],
    assets: [volume("a"), volume("b"), volume("c")],
    videos: [],
    models: [{ id: "m", name: "VISTA3D", kinds: ["volume3d"] }],
    learners: [],
    jobs: [],
    drafts: [],
    pairs: [],
    assignments: [],
    evaluations: [],
    unitsByAsset: new Map(),
    selectedMasks: new Set(),
    labelAgents: [],
    agents: {
      available: ["a", "b", "c"],
      preparable: ["a", "b", "c"],
      generated: [],
      submitted: [],
      models: [{ id: "m", kinds: ["volume3d"], label_ids: [1], names: [] }],
      archives: 0,
      checkers: [],
      locators: [],
    },
    agent: null,
    agentTab: null,
    agentDetail: null,
    page: "agents",
    ...extra,
  };
}
const keys = (agents) => agents.map((agent) => agent.key);
const byKey = (state, key, accepted = false) =>
  projectAgents(state, accepted).find((agent) => agent.key === key);
const section = (page, id) => {
  const from = page.indexOf(`aria-labelledby="${id}"`);
  const to = page.indexOf('<section class="agents-section"', from);
  return from < 0 ? "" : page.slice(from, to < 0 ? undefined : to);
};

const status = (extra = {}) => ({
  label: "Spleen",
  route: "new",
  route_sentence: "Spleen is a new label.",
  settings: {
    version: 4,
    treat_as_new: false,
    continues: true,
    auto_accept: false,
    sends: false,
    train_at: 10,
    min_held_out: 2,
    dice_floor: 0.85,
    case_floor: 0.7,
  },
  steps: [
    { action: "train", available: true, proposed: true, sentence: "Train it." },
    { action: "first", available: false, proposed: false, sentence: "" },
  ],
  done: ["start", "first"],
  step: "train",
  sentence: "Train a local model.",
  notes: [],
  working: [],
  cases: {},
  checks: { masks: 0, unchecked: 0 },
  groups: { accepted: 8, accepted_training: 6, accepted_held_out: 2, held_out: 2 },
  held_out_assets: ["a", "b"],
  candidate: null,
  learner: null,
  specialist: null,
  hosted: { id: "h", name: "GPT Astra" },
  override: false,
  sends_host: null,
  sends_by: null,
  ...extra,
});
const score = (extra = {}) => ({
  kind: "comparison",
  at: "2030-01-01T10:30:00Z",
  dice: 0.8,
  cases: 2,
  baseline: "Specialist",
  baseline_dice: 0.9,
  dice_floor: 0.85,
  ...extra,
});
const record = (extra = {}) => ({
  images_sent: 0,
  sent: [],
  corrections: [],
  versions: [],
  auto_accepted: 0,
  taken: [{ action: "first", at: "2030-01-01T09:05:00Z", by: "owner", again: false, job_id: "j-first" }],
  rounds: ["2030-01-01T09:00:00Z", "2030-01-01T11:00:00Z"],
  ...extra,
});

test("an agent is a capability in one stage, and New label is the autopilot over all four", () => {
  assert.deepEqual(agentGroups, ["Data", "Annotation", "Quality", "Learning"]);
  const agents = projectAgents(project({ labelAgents: [going(), going({ label_id: 2 })] }));
  assert.deepEqual(keys(agents), ["discover", "select", "label", "prepare", "correct", "check", "compare", "learn"]);
  assert.deepEqual(
    agents.map((agent) => agent.group),
    ["Data", "Data", "Autopilot", "Annotation", "Annotation", "Quality", "Quality", "Learning"],
  );
  // Every agent answers the same five questions, and says where its result appears.
  for (const agent of agents) {
    for (const answer of ["description", "does", "worksOn", "sends", "ready"])
      assert.ok(typeof agent[answer] === "string" && agent[answer], `${agent.key}: ${answer}`);
    assert.equal(agent.produces.length, 3, agent.key);
    assert.ok(agent.needs.length, agent.key);
    for (const need of agent.needs)
      assert.ok(typeof need.ok === "boolean" && need.text, agent.key);
    assert.ok(!/structure/i.test(JSON.stringify(agent)), agent.key);
  }
  // New label is one agent however many labels it was started for, and its steps are
  // the other agents' work.
  const label = agents[2];
  assert.equal(label.ready, "2 labels started");
  assert.deepEqual(label.action, ["Start for another label", "agent-label", "new"]);
  assert.deepEqual(label.uses, STEPS);
  assert.deepEqual(byKey(project(), "prepare").uses, ["annotate"]);
  assert.deepEqual(byKey(project(), "check").uses, ["check"]);
  assert.equal(byKey(project(), "check").optional, true);
  assert.deepEqual(byKey(project(), "learn").uses, ["train", "compare"]);
  // An agent New label does not use says why.
  for (const key of ["discover", "select", "correct", "compare"]) {
    assert.deepEqual(byKey(project(), key).uses, []);
    assert.ok(byKey(project(), key).unused.startsWith("New label does not use it"));
  }
  assert.deepEqual(projectAgents({ project: null }), []);
});

test("an agent that cannot start says why in a few words, and offers no button", () => {
  const manager = project();
  const cannot = (state, key, short, accepted = false) => {
    const agent = byKey(state, key, accepted);
    assert.equal(agent.action, null, key);
    assert.equal(agent.short, short, key);
    assert.ok(agent.reason.endsWith("."), key);
    return agent;
  };
  cannot(manager, "discover", "Needs a saved DICOM archive");
  assert.deepEqual(byKey(manager, "discover").needs.map((need) => need.ok), [false, true]);
  cannot(manager, "correct", "Opens from a saved edit");
  cannot(manager, "check", "Needs a hosted vision model");
  assert.deepEqual(byKey(manager, "check").needs[0], {
    ok: false,
    text: "A hosted vision model",
    page: "models",
    link: "Add one under Models",
  });
  cannot(manager, "compare", "Needs submitted cases");
  cannot(manager, "learn", "Needs an accepted annotation");
  assert.deepEqual(byKey(manager, "learn", true).action, ["Set up training", "agent-learn"]);
  cannot(project({ agents: { ...manager.agents, available: ["a"] } }), "select", "Needs two unannotated cases");
  cannot(project({ agents: { ...manager.agents, preparable: [] } }), "prepare", "No case is left to segment");
  // Labels are named when masks are generated, so a project without a label can start
  // with a pretrained model that it has.
  const unlabeled = project({
    project: { id: "p", version: 3, labels: [{ id: 0, name: "Background" }] },
    agents: {
      ...manager.agents,
      models: [{ id: "m", kinds: ["volume3d"], label_ids: [], names: ["Spleen", "Liver"] }],
    },
  });
  const named = byKey(unlabeled, "prepare");
  assert.deepEqual(named.action, ["Generate masks", "agent-prepare"]);
  assert.equal(named.reason, "");
  assert.ok(named.does.startsWith("Generates a mask of the labels you name for each chosen case,"));
  assert.deepEqual(named.needs.map((need) => [need.ok, need.text]), [
    [true, "A model of this project that segments its cases"],
    [true, "Cases without a mask: 3"],
    [true, "A manager or an annotator of this project to start it"],
  ]);
  // Without a model it is not out of cases: it says what is missing, counts the cases as
  // they are, and sends the reader to Models.
  const bare = cannot(project({ agents: { ...manager.agents, models: [] } }), "prepare", "Needs a model");
  assert.equal(bare.reason, "No model of this project can segment its cases. Set one up under Models.");
  assert.equal(bare.worksOn, "Cases without a mask: 3. No model of this project segments them yet.");
  assert.deepEqual(bare.needs.map((need) => [need.ok, need.text, need.page]), [
    [false, "A model of this project that segments its cases", "models"],
    [true, "Cases without a mask: 3", null],
    [true, "A manager or an annotator of this project to start it", null],
  ]);
  // A model for another kind of case than the project has is no model for these.
  cannot(
    project({ agents: { ...manager.agents, models: [{ id: "m", kinds: ["image2d"], label_ids: [], names: ["Spleen"] }] } }),
    "prepare",
    "No case is left to segment",
  );
  cannot(project({ assets: [volume("a", { kind: "image2d" })] }), "label", "Needs 3D volumes");
  // An annotator starts what annotators may start, and a reviewer nothing here.
  const annotator = project({ roles: ["annotator"] });
  for (const key of ["discover", "select", "label", "compare", "learn"])
    cannot(annotator, key, "A manager starts it");
  assert.deepEqual(byKey(annotator, "prepare").action, ["Generate masks", "agent-prepare"]);
  const reviewer = project({ roles: ["reviewer"], agents: null });
  for (const key of ["prepare", "check"])
    cannot(reviewer, key, "A manager or an annotator starts it");
});

test("the address names a run of New label or an agent, and anything else shows the runs and the agents", () => {
  const state = project({ labelAgents: [going()] });
  assert.equal(chosenAgent({ ...state, agent: "label-1" }).kind, "label");
  assert.equal(chosenAgent({ ...state, agent: "label-1" }).item.label, "Spleen");
  // The keys of the agents are the addresses they always had.
  for (const key of ["discover", "select", "label", "prepare", "correct", "check", "compare", "learn"]) {
    const chosen = chosenAgent({ ...state, agent: key });
    assert.deepEqual([chosen.kind, chosen.key, chosen.agent.key], ["agent", key, key]);
  }
  for (const agent of [null, "label-9", "nothing", ""])
    assert.deepEqual(chosenAgent({ ...state, agent }), { kind: "list", key: "" }, String(agent));
  // The page's title is the run, under the way back to the list, with the label's colour
  // before it and how the run stands after it.
  const heading = agentsHeading({ ...state, agent: "label-1", labelAgents: [going({ label: hostile, state: "review" })] });
  assert.equal(heading.title, `New label · ${hostile}`);
  assert.equal(
    heading.crumb,
    '<button type="button" class="link-button agent-open" data-action="agents-open" data-id="">Agents</button> <span aria-hidden="true">›</span> Runs',
  );
  assert.equal(
    heading.html,
    '<svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#a05da0"/></svg><span>New label · &lt;img src=x onerror=&quot;alert(1)&quot;&gt;</span><span class="pill wait">Waiting for review</span>',
  );
  // A manager's page shows what the label's own reading says of it.
  const read = agentsHeading({
    ...state,
    agent: "label-1",
    agentDetail: { key: "label-1", status: { agent: going({ state: "stopped" }) } },
  });
  assert.ok(read.html.endsWith('<span class="pill stop">Stopped</span>'));
  // An agent is the title, under its stage.
  const agent = agentsHeading({ ...state, agent: "check" });
  assert.equal(agent.title, "Mask check");
  assert.ok(agent.crumb.endsWith('<span aria-hidden="true">›</span> Quality'));
  assert.equal(agent.html, '<span>Mask check</span><span class="chip">Quality</span>');
  assert.deepEqual(agentsHeading(state), { title: "Agents", crumb: "" });
  assert.deepEqual(agentsHeading({ project: null }), { title: "Agents", crumb: "" });
  // The address keeps the run and the tab of the run, and a tab only with a run.
  const at = (search) => new URL(`http://x/agents${search}`);
  assert.equal(pageFromURL(at("")), "agents");
  assert.equal(agentFromURL(at("?agent=label-1")), "label-1");
  assert.equal(tabFromURL(at("?agent=label-1&tab=model")), "model");
  assert.equal(tabFromURL(at("?agent=label-1")), null);
  assert.equal(pageURL("agents", at("?project=p"), "p", "label-1", "model").search, "?project=p&agent=label-1&tab=model");
  assert.equal(pageURL("agents", at("?project=p&tab=model"), "p", null, "model").search, "?project=p");
  assert.equal(pageURL("work", at("?project=p&agent=label-1&tab=model"), "p", "label-1", "model").search, "?project=p");
});

test("one vocabulary of states: work, wait, stop and done, each with its word", () => {
  const says = (extra) => runState(going(extra));
  assert.deepEqual(says({}), { tone: "work", word: "Working" });
  // Work under way is work, whoever confirmed it.
  assert.deepEqual(says({ state: "off", on: false, job: { id: "j" } }), { tone: "work", word: "Working" });
  assert.deepEqual(says({ state: "review" }), { tone: "wait", word: "Waiting for review" });
  assert.deepEqual(says({ state: "people" }), { tone: "wait", word: "Waiting for people" });
  assert.deepEqual(says({ state: "manager" }), { tone: "wait", word: "Waiting for a manager" });
  assert.deepEqual(says({ state: "stopped" }), { tone: "stop", word: "Stopped" });
  assert.deepEqual(says({ state: "done" }), { tone: "done", word: "Done" });
  // A label that a manager confirms step by step waits for that manager, unless
  // people review or nothing waits.
  assert.deepEqual(says({ state: "off", step: "train" }), { tone: "wait", word: "Waiting for a manager" });
  assert.deepEqual(says({ state: "off", step: "review" }), { tone: "wait", word: "Waiting for review" });
  assert.deepEqual(says({ state: "off", step: "done" }), { tone: "done", word: "Done" });
  const job = (status, progress = 0.3) => jobState({ status, progress });
  assert.deepEqual(job("queued"), { tone: "work", word: "Queued" });
  assert.deepEqual(job("running"), { tone: "work", word: "Working 30%" });
  assert.deepEqual(job("succeeded"), { tone: "done", word: "Done" });
  for (const [status, word] of [["failed", "Failed"], ["cancelled", "Cancelled"], ["interrupted", "Interrupted"]])
    assert.deepEqual(job(status), { tone: "stop", word });
  // Each tone has one colour, and the page holds no style of its own: the workspace
  // allows none.
  const css = source("agents.css");
  // Not started is the grey of the pill itself.
  for (const tone of ["work", "wait", "stop", "done"])
    assert.match(css, new RegExp(`\\.pill\\.${tone} \\{`), tone);
});

test("Running now has one row for each run, with the one button that fits the reader", () => {
  const training = { id: "job-train", kind: "train", progress: 0.42, message: "Epoch 21 of 50", step: "train" };
  const state = project({
    labelAgents: [
      going({ job: training }),
      going({
        label_id: 2,
        label: hostile,
        state: "review",
        step: "review",
        round: 1,
        path: path("review"),
        generated: 5,
        submitted: 3,
        mine: 2,
        accepted: 2,
        cases: 10,
      }),
      going({ label_id: 3, label: "Kidney", state: "done", step: "done" }),
    ],
    jobs: [
      // The work of a label is part of its run, and no row of its own.
      run("job-train", "train", { status: "running", label_run: 1, request: {} }),
      run("read", "second_read", {
        status: "running",
        progress: 0.3,
        progress_message: "Case 1 of 3",
        started_by: "ana <b>",
        request: { plan: {}, model_id: "m", asset_ids: ["a", "b", "c"] },
      }),
      // A batch that was not started through the agent's preview is no run of it.
      run("plain", "batch_annotate", { status: "running", request: { model_id: "m" } }),
    ],
  });
  const page = agentsPage(state, statusOf);
  const rows = section(page, "agents-running-title");
  assert.ok(rows.includes('<h2 id="agents-running-title">Running now</h2><p>3 runs · 1 waits for you</p>'));
  assert.deepEqual(
    [...rows.matchAll(/<li class="run-row" data-run="([^"]+)" data-tone="([a-z]+)">/g)].map((m) => m.slice(1)),
    [["label-1", "work"], ["label-2", "wait"], ["run-read", "work"]],
  );
  const row = (key) => rows.slice(rows.indexOf(`data-run="${key}"`)).split("</li>")[0];
  // A label at work: its round, the step of the round, the work's progress.
  const working = row("label-1");
  assert.ok(working.includes('<rect width="12" height="12" rx="3" fill="#a05da0"/>'));
  assert.ok(working.includes('data-action="agents-open" data-id="label-1">New label · Spleen</button>'));
  assert.ok(working.includes(`<div class="run-meta">Round 2 · goes on by itself · owner, ${clock("2030-01-01T09:05:00Z")}</div>`));
  assert.ok(working.includes('<div class="mini" role="img" aria-label="Step 5 of 6: Train">'));
  assert.ok(working.includes('<small class="mini-name">Train a local model</small>'));
  assert.equal(count(working, "<i"), 6);
  assert.ok(working.includes('role="img" aria-label="Training 42%"><rect class="t" x="0.00%" width="42.00%" height="100%"/></svg><span>Training · 42%</span>'));
  assert.ok(working.includes('<span class="pill work">Working</span><p>Epoch 21 of 50</p>'));
  assert.ok(working.includes('<button type="button" class="secondary" data-action="agents-open" data-id="label-1">View progress</button>'));
  // A label that waits for people: what waits, and the reader's own part of it first.
  const waiting = row("label-2");
  assert.ok(!waiting.includes("<img"));
  assert.ok(waiting.includes("New label · &lt;img src=x onerror=&quot;alert(1)&quot;&gt;"));
  assert.ok(waiting.includes('<span class="pill wait">Waiting for review</span><p>5 generated masks in My Work · 3 submitted cases in Reviews</p>'));
  assert.ok(waiting.includes('aria-label="2 of 10 cases accepted, 8 wait for a person"><rect class="t" x="0.00%" width="20.00%" height="100%"/><rect class="a" x="20.00%" width="80.00%" height="100%"/></svg><span>2 of 10 accepted</span>'));
  assert.ok(waiting.includes('<button type="button" class="primary" data-page="work">Inspect 2 masks</button>'));
  // Masks that someone has saved edits to are said apart: My Work lists them as saved
  // edits, so the masks left to inspect are fewer than the masks that wait.
  assert.equal(
    runLine({ state: "review", step: "review", generated: 5, editing: 2, submitted: 0 }),
    "5 generated masks in My Work · 2 with saved edits",
  );
  // A manager confirms a step that waits for an approval. A step that cannot be taken,
  // for want of a hosted model for one, says what is missing: nothing is there to confirm.
  const waits = { state: "manager", step: "first", sentence: "No hosted vision model is set up. Add one under Models or annotate the first cases by hand." };
  assert.equal(runLine(waits), "To confirm: First annotations");
  assert.equal(runLine({ ...waits, blocked: true }), "No hosted vision model is set up.");
  // A job of another agent: on what, who started it, how far it is.
  const job = row("run-read");
  assert.ok(job.includes('<button type="button" class="link-button agent-open" data-action="agents-open" data-id="run-read">Second read</button>'));
  assert.ok(job.includes(`<div class="run-meta">3 submitted cases · VISTA3D · ana &lt;b&gt;, ${clock("2030-01-01T09:00:00Z")}</div>`));
  assert.ok(job.includes('<span class="pill work">Working 30%</span><p>Case 1 of 3</p>'));
  // Its bar stands where a label's bar stands: the place of the steps is kept, empty.
  assert.ok(job.includes('<div class="run-progress"><div class="run-pipe"></div><div class="run-bar">'));
  assert.ok(working.includes('<div class="run-progress"><div class="run-pipe"><div class="mini"'));
  assert.ok(job.includes('<button type="button" class="secondary" data-action="agents-open" data-id="run-read">View progress</button>'));
  assert.deepEqual(runCount(state), { runs: 3, waiting: 1 });
  // A reviewer is asked for the review, and a manager who holds no mask as well.
  const button = (roles, extra = {}) =>
    agentsPage(project({ roles, labelAgents: [going({ state: "review", step: "review", submitted: 3, generated: 5, ...extra })] }), statusOf)
      .match(/<div class="run-act">(.*?)<\/div>/)[1];
  assert.equal(button(["reviewer"]), '<button type="button" class="primary" data-page="review" data-review-filter="pending">Review 3 cases</button>');
  assert.equal(button(["manager"]), '<button type="button" class="primary" data-page="review" data-review-filter="pending">Review 3 cases</button>');
  // An annotator with nothing of their own to do opens the run, and it does not wait for them.
  assert.equal(button(["annotator"]), '<button type="button" class="secondary" data-action="agents-open" data-id="label-1">Open</button>');
  // A run that stopped or that a manager confirms by hand waits for the manager.
  assert.equal(button(["manager"], { state: "stopped", step: "first", submitted: 0 }), '<button type="button" class="primary" data-action="agents-open" data-id="label-1">Open</button>');
  assert.equal(button(["reviewer"], { state: "stopped", step: "first", submitted: 0 }), '<button type="button" class="secondary" data-action="agents-open" data-id="label-1">Open</button>');
  // Nothing at work says so, and draws no empty list.
  const idle = agentsPage(project({ labelAgents: [going({ state: "done", step: "done" })] }), statusOf);
  assert.ok(idle.includes("<p>Nothing is at work.</p>"));
  assert.ok(!idle.includes("run-rows"));
  assert.deepEqual(runCount(project()), { runs: 0, waiting: 0 });
  // The workspace allows no inline style: bars and colours are drawn as attributes.
  assert.ok(!page.includes("style="));
});

test("the agents stand in the order of the work, under the autopilot", () => {
  const state = project({
    labelAgents: [going(), going({ label_id: 2, state: "done", step: "done" })],
    jobs: [run("read", "second_read", { status: "running", progress: 0.3 })],
    agents: { ...project().agents, submitted: ["a"] },
  });
  const page = agentsPage(state, statusOf);
  const list = section(page, "agents-catalogue-title");
  // New label stands across the top, marked as the autopilot, with the labels under way.
  assert.match(list, /<div class="autopilot" data-agent="label">[\s\S]*?<h3><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label">New label<\/button> <span class="chip">Autopilot<\/span><\/h3><p>Takes one label through all four stages by itself, in rounds, and waits only for the people who review\. It uses the agents below as its steps\.<\/p>/);
  assert.match(list, /<span class="muted">1 label running<\/span><button type="button" class="primary" data-action="agent-label" data-id="new">/);
  // Four stages, numbered in their order, each with its agents. An arrow leads from a
  // stage to the next, and none from the last.
  assert.deepEqual(
    [...list.matchAll(/<h3 id="stage-\d"><b>(\d)<\/b>([A-Za-z]+)(<span aria-hidden="true">→<\/span>)?<\/h3>/g)].map((m) => [m[1], m[2], Boolean(m[3])]),
    [["1", "Data", true], ["2", "Annotation", true], ["3", "Quality", true], ["4", "Learning", false]],
  );
  assert.deepEqual(
    [...list.matchAll(/<li class="agent-card" data-agent="([a-z]+)">/g)].map((m) => m[1]),
    ["discover", "select", "prepare", "correct", "check", "compare", "learn"],
  );
  const card = (key) => list.slice(list.indexOf(`<li class="agent-card" data-agent="${key}">`)).split("</li>")[0];
  // One that can start: what it would work on, and its button, which opens the preview.
  // Its name opens the agent's own page.
  assert.ok(card("prepare").includes('<h4><button type="button" class="link-button agent-open" data-action="agents-open" data-id="prepare">Batch segmentation</button></h4>'));
  assert.ok(card("prepare").includes("<p>Generates masks for many cases and flags shapes that look wrong.</p>"));
  assert.match(card("prepare"), /<span class="agent-ready">Ready · 3 cases<\/span><button type="button" class="secondary" data-action="agent-prepare" data-id="">/);
  // One that cannot: what it needs, and no button.
  assert.ok(card("check").includes('<span class="agent-needs">Needs a hosted vision model</span>'));
  assert.ok(!card("check").includes("agent-checkall"));
  // One with a run under way shows the run in place of its button.
  assert.match(card("compare"), /<span class="pill work">Working 30%<\/span><button type="button" class="link-button agent-open" data-action="agents-open" data-id="run-read">View progress<\/button>/);
  assert.ok(!card("compare").includes("agent-compare"));
  // A member who starts nothing reads the same agents.
  const member = agentsPage(project({ roles: ["reviewer"], agents: null }), statusOf);
  assert.ok(member.includes('<div class="autopilot-act"><span class="agent-needs">A manager starts it</span></div>'));
  assert.equal(count(member, '<li class="agent-card"'), 7);
});

test("Finished runs lists the latest eight in four columns: what ran, how it ended, what it made, and when", () => {
  const jobs = [];
  for (let n = 0; n < 10; n++)
    jobs.push(run(`b${n}`, "batch_annotate", { result: { proposal_ids: ["x", "y"], failed: n ? [] : ["z"] } }));
  jobs.push(
    run("failed", "train", { status: "failed", error: `out of memory ${hostile} See Activity for details.`, label_run: 1, started_by: "owner", request: { name: "Spleen local model" } }),
    run("ranked", "select", { result: { items: [{}, {}, {}] }, started_by: "ana", finished_at: null }),
  );
  const state = project({ jobs, labelAgents: [going({ state: "done", step: "done", model: { id: "v", name: "Spleen local model" } })] });
  const page = agentsPage(state, statusOf);
  const table = section(page, "agents-finished-title");
  // Four columns at every width. What a run ran on and who started it are second lines.
  assert.deepEqual(
    [...table.matchAll(/<th scope="col">([^<]+)<\/th>/g)].map((m) => m[1]),
    ["Run", "Outcome", "Result", "Ended"],
  );
  // A label that nothing waits for is a finished run, and stands first.
  assert.deepEqual(
    [...table.matchAll(/<tr data-run="([^"]+)">/g)].map((m) => m[1]),
    ["label-1", "run-ranked", "run-failed", "run-b9", "run-b8", "run-b7", "run-b6", "run-b5"],
  );
  const row = (key) => table.slice(table.indexOf(`<tr data-run="${key}">`)).split("</tr>")[0];
  assert.ok(row("label-1").includes("<strong>New label · Spleen</strong></span><small>20 cases</small></td>"));
  assert.ok(row("label-1").includes('<td><span class="pill done">Done</span></td><td>8 accepted · Spleen local model</td><td>–<small>owner</small></td>'));
  assert.ok(row("label-1").includes('data-action="agents-open" data-id="label-1"'));
  // A job: its result in a few words, when it ended, and who started it.
  assert.ok(row("run-ranked").includes("<td><strong>Case selection</strong><small>VISTA3D</small></td>"));
  // One that ended before its end was kept says when it started instead.
  assert.ok(row("run-ranked").includes(`<td>3 cases ranked</td><td>–<small>ana · started ${stamp("2030-01-01T09:00:00Z")}</small></td>`));
  assert.ok(row("run-b9").includes("<td>2 masks</td>"));
  assert.ok(row("run-b9").includes(`<td>${stamp("2030-01-01T09:10:00Z")}<small>owner</small></td>`));
  // One that New label started by itself names the run. One that failed says why, without
  // where to look: the row links the job.
  const failed = row("run-failed");
  assert.ok(failed.includes('<span class="pill stop">Failed</span>'));
  assert.ok(failed.includes("<td>out of memory &lt;img src=x onerror=&quot;alert(1)&quot;&gt;</td>"));
  assert.ok(failed.includes('<small><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label-1">New label · Spleen</button></small>'));
  assert.ok(failed.includes('<td><button type="button" class="link-button agent-open" data-action="agents-open" data-id="run-failed">Open</button></td>'));
  assert.match(table, /<button type="button" class="link-button" data-page="activity">Activity<\/button> lists every job\./);
  // Nothing finished draws no table, and an account that ranks nothing reads no ranking.
  assert.ok(!agentsPage(project(), statusOf).includes("agents-finished-title"));
  const member = agentsPage(project({ roles: ["annotator"], agents: null, jobs }), statusOf);
  assert.ok(!member.includes('data-run="run-ranked"'));
  assert.ok(member.includes('data-run="run-b9"'));
});

test("a manager reads a run in order: where it is, what is happening, what needs a person, what it made", () => {
  const job = { id: "job-train", kind: "train", progress: 0.42, message: "Epoch 21 of 50", step: "train" };
  const item = going({ job, mine: 2, submitted: 3, generated: 2 });
  const versions = [
    { model_id: "v1", name: "Spleen local model", number: 1, created_at: "2030-01-01T10:00:00Z", training_groups: 6, scores: [score()], made_default: [] },
    { model_id: "v2", name: "Spleen local model", number: 2, created_at: "2030-01-01T12:00:00Z", training_groups: 9, scores: [score({ at: "2030-01-01T12:30:00Z", dice: 0.91 })], made_default: [{ at: "2030-01-01T12:31:00Z", replaced: "Specialist", restored: false }] },
  ];
  const about = status({
    agent: item,
    candidate: { name: "Spleen local model", dice: 0.8, passes: false, sentence: "It scored 0.800, below 0.850." },
    steps: [
      { action: "train", available: true, proposed: true, sentence: "Train it." },
      { action: "first", available: false, proposed: false, sentence: "" },
      { action: "check", available: true, proposed: false, sentence: "" },
    ],
  });
  const state = project({
    agent: "label-1",
    labelAgents: [item],
    jobs: [run("job-train", "train", { status: "running", request: {} })],
    agentDetail: {
      key: "label-1",
      status: about,
      record: record({ versions }),
      job: "job-train",
      log: {
        entries: [
          { created_at: "2030-01-01T09:06:00Z", level: "info", message: "epoch 21 <b> loss 0.31" },
          { created_at: "2030-01-01T09:06:05Z", level: "error", message: "nan" },
        ],
        total_lines: 40,
      },
    },
  });
  const page = agentsPage(state, statusOf);
  assert.match(page, /^<div class="agents-page"><section class="run label-detail" data-agent="label-1" data-tone="work" data-tab="overview" aria-label="New label · Spleen">/);
  // The order of the page.
  const order = ['class="run-head"', 'class="handoff work"', 'class="card pipe-card"', 'class="tabs run-tabs"', 'id="run-log-title"', 'id="run-cases-title"', 'id="run-model-title"', 'id="run-rules-title"', 'id="run-happened-title"', 'id="run-waits-title"', 'id="run-made-title"'];
  const places = order.map((part) => page.indexOf(part));
  assert.ok(places.every((at) => at > 0), places.join());
  assert.deepEqual(places, [...places].sort((a, b) => a - b));
  // Where it is: when it began, its round, under whom it goes on, and what makes its
  // masks. The switch says that it goes on by itself, so the line does not.
  assert.ok(page.includes(`<p class="run-facts">Started ${clock("2030-01-01T09:00:00Z")} · round 2 · under owner · first masks with GPT Astra</p>`));
  assert.match(page, /<input type="checkbox" role="switch" name="continues" aria-describedby="agent-going-state" checked> Go on by itself/);
  const head = page.slice(places[0], places[1]);
  assert.match(head, /data-action="agents-tab" data-id="settings">[\s\S]*?Settings/);
  assert.match(head, /data-action="agent-stop" data-id="1">[\s\S]*?Stop run/);
  assert.match(head, /data-action="agent-delete" data-id="1">[\s\S]*?Delete run/);
  assert.ok(!head.includes("agent-resume"));
  assert.ok(!page.includes("Open New label"));
  // What is happening: the work under way, with the ways to follow and to cancel it.
  assert.match(page, /<div class="handoff work" role="status"><span class="handoff-mark" aria-hidden="true">42%<\/span><div class="handoff-text"><strong>Train a local model · Training<\/strong><p>Epoch 21 of 50<\/p><\/div>/);
  assert.match(page, /data-action="agents-open" data-id="run-job-train">.*?View progress.*?data-action="cancel" data-id="job-train">.*?Cancel/s);
  // The round under way, step by step: one current, the one left out with its reason.
  const steps = [...page.matchAll(/<li class="pipe-step ([a-z ]+)"( aria-current="step")? data-step="([a-z]+)">/g)].map((m) => [m[3], m[1], Boolean(m[2])]);
  assert.deepEqual(steps, [
    ["start", "done", false],
    ["annotate", "done reached", false],
    ["check", "skip reached", false],
    ["review", "done reached", false],
    ["train", "now work reached", true],
    ["compare", "ahead", false],
  ]);
  // The round ends with the comparison: no step chooses a model.
  assert.ok(!page.includes("Make it the default") && !page.includes('data-step="default"'));
  // What each step counts: two short lines at most, and a name that is cut keeps the
  // whole of it as its title.
  const said = (step) => page.slice(page.indexOf(`data-step="${step}"`)).split("</li>")[0].split("</b>")[1];
  assert.equal(said("start"), "<small>20 cases</small><small>2 held out</small>");
  assert.equal(said("annotate"), '<small>13 of 20 masks</small><small><span class="cut" title="GPT Astra">GPT Astra</span></small>');
  assert.equal(said("check"), '<small>Left out</small><small><span class="cut" title="no hosted vision model">no hosted vision model</span></small>');
  assert.equal(said("review"), "<small>8 accepted</small><small>5 wait</small>");
  assert.equal(said("train"), "<small>v2 · 9 groups</small>");
  assert.equal(said("compare"), "<small>0.800</small><small>needs 0.85</small>");
  for (const step of STEPS) assert.ok(count(said(step), "<small>") <= 2, step);
  // A step that a manager can confirm now opens the dialog on it, and no other does.
  assert.ok(page.includes('<b><button type="button" class="link-button" data-action="agent-label" data-id="1:train" title="Confirm: Train a local model">Train</button></b>'));
  assert.ok(page.includes('<b><button type="button" class="link-button" data-action="agent-label" data-id="1:check" title="Confirm: Check with a vision model">Check</button></b>'));
  assert.ok(page.includes("<b>Annotate</b>") && page.includes("<b>Compare</b>") && page.includes("<b>Review by people</b>"));
  assert.ok(page.includes("round 2 of about 4 · every round takes the next 5 cases · 10 are left</em>"));
  // The cases as one bar, and the model with the chart of its versions.
  assert.match(page, /aria-label="Accepted 8, Wait for a person 2, In review 3, No mask yet 7">/);
  assert.ok(page.includes("Held out for the comparison: 2 of 2 groups are accepted; a comparison needs 2. They are never trained on."));
  assert.ok(page.includes('<figure class="score-chart">'));
  assert.ok(page.includes('<p class="card-note">It scored 0.800, below 0.850.</p>'));
  // The rules, each as a value, with the way to change them.
  for (const [name, value] of [
    ["Images leave the server", "Never"],
    ["Goes on by itself", "On"],
    ["Accepts without a person", "Never"],
    ["Cases per batch", "Up to 5"],
    ["Training starts at", "10 accepted groups"],
    ["Score asked of a local model", "0.85 · every case 0.70"],
  ])
    assert.ok(page.includes(`<div><dt>${name}</dt><dd>${value}</dd></div>`), name);
  assert.match(page, /<h3 id="run-rules-title">Rules of this run <button type="button" class="link-button" data-action="agents-tab" data-id="settings">[\s\S]*?All settings/);
  assert.match(page, /<h3 id="run-model-title">Local model <button type="button" class="link-button" data-action="agents-tab" data-id="model">[\s\S]*?Versions/);
  assert.match(page, /<h3 id="run-happened-title">What happened <button type="button" class="link-button" data-action="agents-tab" data-id="activity">[\s\S]*?Full activity/);
  // What happened, under the round it was in, the latest first.
  const happened = page.slice(page.indexOf('id="run-happened-title"'), page.indexOf('id="run-made-title"'));
  assert.deepEqual(
    [...happened.matchAll(/<li class="round-name">(Round \d)<\/li>/g)].map((m) => m[1]),
    ["Round 2", "Round 1"],
  );
  assert.ok(happened.indexOf("v2 became the default, in place of Specialist") < happened.indexOf("Made masks"));
  // Who it waits for, and only who: a manager has nothing to confirm while it works.
  assert.match(page, /<h3 id="run-waits-title">Who it waits for<\/h3><ul class="need" aria-labelledby="run-waits-title"><li class="waits"><i aria-hidden="true">!<\/i><div><strong>Annotators<\/strong> inspect 2 generated masks in My Work<\/div><\/li><li class="waits"><i aria-hidden="true">!<\/i><div><strong>Reviewers<\/strong> review 3 submitted cases<\/div><\/li><\/ul>/);
  assert.ok(!page.includes("<strong>Managers</strong>") && !page.includes("have nothing"));
  // What it made, as links to where that is.
  assert.ok(page.includes('<h3 id="run-made-title" class="made-title">Run summary</h3>'));
  assert.ok(page.includes('<button type="button" class="link-button" data-page="work">2 in My Work</button> · <button type="button" class="link-button" data-page="review" data-review-filter="pending">3 pending review</button> · <button type="button" class="link-button" data-action="agents-case-filter" data-id="accepted">8 accepted</button>'));
  assert.ok(page.includes('<div><dt>Versions</dt><dd><button type="button" class="link-button" data-page="models">2 under Models</button></dd></div>'));
  assert.ok(page.includes("<div><dt>Images sent since start</dt><dd>0</dd></div>"));
  // The latest log lines of the work under way, as text.
  assert.match(page, /<h3 id="run-log-title">Training under way<\/h3>\s*<progress value="0\.42" max="1" aria-label="Training progress"><\/progress>/);
  assert.match(page, /<pre class="code" tabindex="0" aria-label="Latest log lines of Training">.* epoch 21 &lt;b&gt; loss 0\.31\n.* ERROR nan<\/pre>/);
  assert.ok(page.includes("The last 2 of 40 log lines. They are read again while the work goes on."));
  assert.ok(!page.includes("style=") && !/structure/i.test(page));
  // A run that waits for nobody says nothing of who it waits for.
  const quiet = structuredClone({ ...state, unitsByAsset: null, selectedMasks: null });
  quiet.labelAgents[0] = quiet.agentDetail.status.agent = going({ job });
  const calm = agentsPage(quiet, statusOf);
  assert.ok(!calm.includes("run-waits-title"));
  assert.ok(calm.includes('<h3 id="run-made-title">Run summary</h3>'));
  // What was read for another label is not shown for this one.
  const stale = agentsPage({ ...state, agentDetail: { ...state.agentDetail, key: "label-2" } }, statusOf);
  assert.ok(stale.includes("Reading where the label stands…"));
  assert.ok(!stale.includes('name="continues"') && !stale.includes("run-rules-title"));
});

test("the handoff says in one banner what the run needs, from whom, with the reader's button", () => {
  const banner = (extra, roles = ["manager"], about = {}, jobs = [], kept = record()) => {
    const item = going(extra);
    const state = project({
      roles,
      jobs,
      agent: "label-1",
      agents: roles.includes("manager") ? project().agents : null,
      labelAgents: [item],
      agentDetail: roles.includes("manager")
        ? { key: "label-1", status: status({ agent: item, ...about }), record: kept, job: null, log: null }
        : { key: "label-1", status: null, record: null, job: null, log: null },
    });
    const page = agentsPage(state, statusOf);
    return page.slice(page.indexOf('<div class="handoff'), page.indexOf('<section class="card pipe-card"'));
  };
  // Waiting for people: what waits, what the review leads to, and the reader's own part first.
  const review = banner({ state: "review", step: "review", generated: 5, submitted: 3, mine: 2, next: "Then it trains." });
  assert.match(review, /^<div class="handoff wait" role="status"><span class="handoff-mark" aria-hidden="true">8<\/span><div class="handoff-text"><strong>5 generated masks wait for a person · 3 submitted cases wait for review<\/strong><p>Then it trains\.<\/p>/);
  assert.match(review, /<div class="toolbar"><button type="button" class="primary" data-page="work">Inspect 2 masks<\/button><button type="button" class="secondary" data-page="review" data-review-filter="pending">Open review queue<\/button><\/div>/);
  const edits = banner({ state: "review", step: "review", generated: 5, editing: 2, mine: 3 });
  assert.ok(edits.includes("<strong>5 generated masks wait for a person · 2 with saved edits</strong>"));
  assert.ok(edits.includes('data-page="work">Inspect 3 masks</button>'));
  const reviewer = banner({ state: "review", step: "review", generated: 1, submitted: 1 }, ["reviewer"]);
  assert.ok(reviewer.includes("<strong>1 generated mask waits for a person · 1 submitted case waits for review</strong>"));
  assert.ok(reviewer.includes('data-page="review" data-review-filter="pending">Review 1 case</button><button type="button" class="secondary" data-page="work">Open My Work</button>'));
  const people = banner({ state: "people", step: "first", sentence: "Every case is held by a person." });
  assert.ok(people.includes("<strong>Cases of this label are held by people’s work</strong><p>Every case is held by a person.</p>"));
  // Stopped: at which step, why, and the work that ended badly. What a manager does
  // about it is the button, and no sentence.
  const sentence = "First annotations failed. It broke. See Activity for details. New label stopped here. A manager confirms the step in New label to go on.";
  const stop = { state: "stopped", step: "first", sentence, reason: `It broke. ${hostile}`, stopped_job: "bad" };
  const stopped = banner(stop, ["manager"], {}, [run("bad", "batch_annotate", { status: "failed" })]);
  assert.match(stopped, /^<div class="handoff stop" role="status"><span class="handoff-mark" aria-hidden="true">!<\/span><div class="handoff-text"><strong>Stopped at: First annotations<\/strong><p>It broke\. &lt;img src=x onerror=&quot;alert\(1\)&quot;&gt; <button type="button" class="link-button agent-open" data-action="agents-open" data-id="run-bad">View the job<\/button><\/p><\/div>/);
  assert.match(stopped, /<button type="button" class="primary" data-action="agent-label" data-id="1:first">.*?Confirm: First annotations/s);
  assert.ok(!stopped.includes("New label stopped here") && !stopped.includes("See Activity"));
  // An account that the job is not listed for reads the reason without the link.
  const member = banner(stop, ["annotator"]);
  assert.ok(member.includes("<p>It broke. &lt;img") && !member.includes("data-action"));
  // A manager's approval, and a step that a manager confirms by hand.
  const approval = banner({ state: "manager", step: "first", takes: "first", sentence: "Sending images needs an approval." });
  assert.ok(approval.includes('<div class="handoff wait"') && approval.includes("<strong>Waits for a manager</strong><p>Sending images needs an approval.</p>"));
  const hand = banner({ state: "off", on: false, step: "train" }, ["manager"], { sentence: "Enough is accepted to train." });
  assert.ok(hand.includes("<strong>A manager confirms the next step: Train a local model</strong><p>Enough is accepted to train.</p>"));
  assert.match(hand, /data-action="agent-label" data-id="1:train">.*?Confirm: Train a local model/s);
  // Done: one line of how the label and its model stand. The sentence stays under the chart.
  const candidate = { name: "Spleen local model", dice: 0.714, passes: false, sentence: "A long sentence." };
  const done = banner({ state: "done", step: "done", accepted: 20, standing: "A long sentence." }, ["manager"], { candidate });
  assert.match(done, /^<div class="handoff done" role="status">.*?<strong>Done · every case is accepted · Spleen local model scored 0\.714 \(needs 0\.85\)<\/strong><\/div><\/div>/s);
  assert.ok(!done.includes("<button") && !done.includes("<p>"));
  const made = banner({ state: "done", step: "done" }, ["manager"], { candidate: { ...candidate, passes: true, dice: 0.9 } });
  assert.ok(made.includes("<strong>Done · 8 of 20 cases accepted · Spleen local model scored 0.900 (needs 0.85)</strong>"));
  // A version that was trained and not compared says so, and nothing says which model is used.
  const fresh = banner({ state: "done", step: "done" }, ["manager"], { candidate: { ...candidate, dice: null } });
  assert.ok(fresh.includes("<strong>Done · 8 of 20 cases accepted · Spleen local model is not compared yet</strong>"));
  for (const one of [done, made, fresh]) assert.ok(!/default|candidate/i.test(one));
  // A label with more than one version says which one the score is of.
  const trained = (model_id, number) => ({ model_id, name: "Spleen local model", number, created_at: "2030-01-01T10:06:10Z", training_groups: number, scores: [], made_default: [] });
  const second = banner({ state: "done", step: "done", accepted: 20 }, ["manager"], { candidate: { ...candidate, model_id: "v2", passes: true, dice: 0.949 } }, [], record({ versions: [trained("v1", 1), trained("v2", 2)] }));
  assert.ok(second.includes("<strong>Done · every case is accepted · Spleen local model v2 scored 0.949 (needs 0.85)</strong>"));
  const read = banner({ state: "done", step: "done", accepted: 20, model: { id: "v", name: "Spleen local model" } }, ["reviewer"]);
  assert.ok(read.includes("<strong>Done · every case is accepted · Spleen local model</strong>"));
  // About to start a step by itself.
  const starts = banner({ state: "working", step: "train", takes: "train" });
  assert.ok(starts.includes('<div class="handoff work"') && starts.includes("<strong>Starts: Train a local model</strong>"));
});

test("a member reads where a run stands and gets none of a manager's controls", () => {
  const job = { id: "job-train", kind: "train", progress: 0.42, message: "", step: "train" };
  const state = project({
    roles: ["reviewer"],
    agents: null,
    agent: "label-1",
    labelAgents: [going({ job, submitted: 3, standing: "It scored 0.800, below 0.850.", model: { id: "v", name: "Spleen local model" } })],
    agentDetail: { key: "label-1", status: null, record: null, job: "job-train", log: null },
  });
  const page = agentsPage(state, statusOf);
  assert.ok(page.includes('<section class="run label-detail" data-agent="label-1" data-tone="work"'));
  assert.ok(page.includes('<progress value="0.42" max="1" aria-label="Training progress"></progress>'));
  assert.ok(page.includes('<li class="pipe-step now work reached" aria-current="step" data-step="train">'));
  // The counts everyone reads, the standing of the model, and who it waits for.
  assert.ok(page.includes('<div class="run-cards few">'));
  assert.ok(page.includes('id="run-cases-title"') && page.includes('id="run-waits-title"'));
  assert.ok(page.includes(`<p class="run-facts">Started ${clock("2030-01-01T09:00:00Z")} · round 2 · under owner</p>`));
  assert.ok(page.includes('<p class="card-note">It scored 0.800, below 0.850.</p>'));
  assert.ok(page.includes("<strong>Reviewers</strong> review 3 submitted cases"));
  assert.ok(page.includes('<div><dt>Version</dt><dd><button type="button" class="link-button" data-page="models">Spleen local model</button></dd></div>'));
  for (const control of ['name="continues"', "agent-label", "agents-tab", "run-tabs", 'data-action="cancel"', "run-rules-title", "run-happened-title", "run-log-title", "Held out for the comparison", "Reading where"])
    assert.ok(!page.includes(control), control);
});

test("what happened is told as the record holds it: by round, a step with what came of it as one event", () => {
  const item = going({ state: "stopped", step: "first", sentence: "It stopped.", reason: "out of memory", stopped_job: "j-rest" });
  const state = project({
    jobs: [
      run("j-first", "batch_annotate", { result: { proposal_ids: ["a", "b", "c"], failed: [] }, created_at: "2030-01-01T09:05:00Z", finished_at: "2030-01-01T09:05:21Z" }),
      run("j-train", "train", { created_at: "2030-01-01T10:00:00Z", finished_at: "2030-01-01T10:06:10Z" }),
      run("j-next", "batch_annotate", { status: "running", finished_at: null }),
      run("j-rest", "batch_annotate", { status: "failed", error: "out of memory See Activity for details." }),
    ],
  });
  const names = ["a", "b", "c", "d", "e"].map((n) => `case-${n}`);
  const kept = record({
    taken: [
      { action: "first", at: "2030-01-01T09:05:00Z", by: "owner", again: false, job_id: "j-first" },
      { action: "train", at: "2030-01-01T10:00:00Z", by: "other", again: true, job_id: "j-train" },
      // The note of a step may be a moment later than what the work itself kept.
      { action: "compare", at: "2030-01-01T10:30:02Z", by: "owner", again: false, job_id: "j-compare" },
      { action: "first", at: "2030-01-01T11:00:00Z", by: "owner", again: false, job_id: "j-next" },
      { action: "rest", at: "2030-01-01T11:30:00Z", by: null, again: false, job_id: "j-rest" },
    ],
    corrections: [
      ...names.map((name) => ({ name, accepted_at: "2030-01-01T09:30:00Z", automatic: null })),
      { name: "case-f", accepted_at: "2030-01-01T09:45:00Z", automatic: "owner" },
      { name: "case-g", accepted_at: "2030-01-01T11:10:00Z", automatic: null },
    ],
    versions: [
      {
        model_id: "v1",
        name: "Spleen local model",
        number: 1,
        created_at: "2030-01-01T10:06:10Z",
        training_groups: 1,
        scores: [score({ kind: "training", at: "2030-01-01T10:06:10Z" }), score({ at: "2030-01-01T10:30:00Z", baseline: null, baseline_dice: null })],
        made_default: [],
      },
      {
        // A version that an earlier release of New label made the default, which a
        // manager undid. Its record keeps that as what happened.
        model_id: "v2",
        name: "Spleen local model",
        number: 2,
        created_at: "2030-01-01T10:40:00Z",
        training_groups: 2,
        scores: [],
        made_default: [{ at: "2030-01-01T10:45:00Z", replaced: null, restored: true }],
      },
    ],
  });
  const list = events(state, item, kept);
  assert.deepEqual(
    list.map((event) => [event.round, event.who, event.text]),
    [
      [2, "stop", "Making masks with the local model failed"],
      [2, "person", "1 case accepted by people"],
      [2, "agent", "Making masks is under way"],
      [1, "agent", "v2 became the default"],
      [1, "agent", "Trained v2 on 2 patient groups"],
      [1, "agent", "Compared v1: 0.800 on 2 held-out cases"],
      [1, "agent", "Trained v1 on 1 patient group · 6 min"],
      [1, "agent", "1 case accepted without a person"],
      [1, "person", "5 cases accepted by people"],
      [1, "agent", "Made 3 masks · 21 s"],
    ],
  );
  const small = (text) => list.find((event) => event.text.startsWith(text)).small;
  // The step that ended badly is why the run stopped: it is said once, with the reason.
  assert.ok(!list.some((event) => event.text === "Stopped"));
  assert.equal(small("Making masks with the local model failed"), "out of memory");
  // A step and what came of it are one event. Under whom it was taken is said only
  // where that is not the account the run goes on under, which the head names.
  assert.equal(small("Trained v1"), "Under other’s confirmation · Started once more after a restart of the server");
  assert.equal(small("Compared v1"), "needed 0.85");
  // A comparison says how the compared model stands: on the same cases, on the cases
  // whose masks did not begin as its own, or with no score because all of them did.
  const beside = (changes) => {
    const [one, two] = kept.versions;
    const versions = [{ ...one, scores: [one.scores[0], { ...one.scores[1], baseline: "VISTA3D", ...changes }] }, two];
    return events(state, item, { ...kept, versions }).find((event) => event.text.startsWith("Compared v1")).small;
  };
  assert.equal(beside({ baseline_dice: 0.9 }), "VISTA3D scored 0.900 on the same cases · needed 0.85");
  assert.equal(beside({ baseline_dice: null, baseline_own: 2 }), "VISTA3D has no score of its own: the accepted masks of these cases began as its own · needed 0.85");
  assert.equal(
    beside({ baseline_dice: 0.94, baseline_cases: 6, compared_dice: 0.951, baseline_own: 3 }),
    "VISTA3D scored 0.940 and this version 0.951 on the 6 cases whose accepted masks did not begin as its own · needed 0.85",
  );
  assert.equal(small("Made 3 masks"), "");
  assert.equal(small("Trained v2"), "");
  assert.equal(small("v2 became the default"), "The previous default was restored later");
  // The steps that an earlier release took by itself still read: annotating with the
  // trained version, and making it the default.
  const past = events(
    state,
    going(),
    record({
      taken: [
        { action: "rest", at: "2030-01-01T09:05:00Z", by: "owner", again: false, job_id: "j-first" },
        { action: "default", at: "2030-01-01T09:20:00Z", by: "owner", again: false, job_id: null },
      ],
    }),
  );
  assert.deepEqual(past.map((event) => event.text), ["Made the version the default", "Made 3 masks with the local model · 21 s"]);
  // At most three names, then how many more.
  assert.equal(small("5 cases accepted"), "case-a, case-b, case-c and 2 more");
  assert.equal(small("1 case accepted by people"), "case-g");
  // A run that stopped without work that ended badly says so now, with why.
  const held = events(state, going({ state: "stopped", step: "first", reason: "It ran and changed nothing." }), record({ taken: [] }));
  assert.deepEqual([held[0].at, held[0].who, held[0].text, held[0].small], [null, "stop", "Stopped", "It ran and changed nothing."]);
  // One that waits says what waits, and one at work or done has no handoff of now.
  const waits = events(state, going({ state: "review", step: "review", generated: 5 }), record({ taken: [] }));
  assert.deepEqual([waits[0].who, waits[0].text, waits[0].small], ["wait", "Waiting for review", "5 generated masks in My Work"]);
  assert.equal(events(state, going(), record({ taken: [] })).length, 0);
});

test("review shows the missing approval and separates run activity from prior label history", () => {
  const item = going({
    state: "review", step: "review", path: path("review", { check: "sending not approved" }),
    generated: 10, mine: 10, accepted: 6, cases: 32,
  });
  const about = status({
    agent: item,
    settings: { ...status().settings, auto_accept: true, check_slices: "few" },
    sends_host: "vision.test", sharing_approved: false,
    checks: { masks: 0, unchecked: 10 },
    cases: { evaluation_only: 9 },
    steps: [{ action: "check", available: true }],
  });
  const before = "2030-01-01T08:50:00Z";
  const during = "2030-01-01T09:30:00Z";
  const use = {
    purpose: "annotate", job_kind: "annotate", model: "Astra", destination: "vision.test",
    images: 2, first_at: before, last_at: before,
  };
  const kept = record({
    corrections: [
      { name: "independent", accepted_at: during, evaluation_only: true },
      { name: "prior", accepted_at: before },
      ...Array.from({length: 5}, (_, i) => ({name: `scan-${i}`, accepted_at: during})),
    ],
    sent: [use], images_sent: 2,
  });
  const view = (tab, history = kept, current = about) => agentsPage(project({
    agent: "label-1", agentTab: tab, labelAgents: [item],
    agentDetail: { key: "label-1", status: current, record: history },
  }), statusOf);
  const overview = view("overview");
  assert.ok(overview.includes("Auto-accept needs a vision check. Automatic image sharing is off."));
  assert.match(overview, /data-action="agent-label" data-id="1:check"[^>]*>Preview check/);
  assert.ok(overview.includes("5 cases accepted by people"));
  assert.ok(overview.includes("1 accepted before start · 9 evaluation-only cases excluded"));
  assert.ok(!overview.includes("independent") && !overview.includes("prior"));
  assert.ok(overview.includes("Images sent since start</dt><dd>0"));
  assert.ok(overview.includes("6 accepted</button>") && !overview.includes("pending review</button>"));
  const activity = view("activity");
  assert.ok(activity.includes('class="round-name">Before this run</li>'));
  assert.ok(activity.includes("prior") && !activity.includes("independent"));
  assert.ok(activity.includes('data-th="Period">Before this run'));
  assert.ok(activity.includes("Manual annotation"));
  const mixed = { ...kept, sent: [{ ...use, last_at: during }] };
  assert.ok(view("overview", mixed).includes("All-time totals only"));
  assert.ok(view("activity", mixed).includes("Before and after start"));
  assert.ok(!view("overview", kept, { ...about, sharing_approved: true }).includes("Preview check"));
});

test("a run's page has parts that the address keeps: the model, the activity and the settings", () => {
  const item = going({ state: "stopped", step: "train", takes: "train", reason: "Too few cases.", sentence: "Too few cases. A manager confirms." });
  const versions = [
    { model_id: "v1", name: "Spleen local model", number: 1, created_at: "2030-01-01T10:00:00Z", training_groups: 6, scores: [score({ kind: "training", dice_floor: null, baseline: null, baseline_dice: null })], made_default: [] },
    { model_id: "v2", name: "Spleen local model", number: 2, created_at: "2030-01-01T12:00:00Z", training_groups: 9, scores: [score({ dice: 0.8, lowest_dice: 0.61, case_floor: 0.7, baseline: null, baseline_dice: null, first_dice: 0.95, first_cases: 2 })], made_default: [] },
    { model_id: "v3", name: "Spleen local model", number: 3, created_at: "2030-01-01T13:00:00Z", training_groups: 12, scores: [score({ at: "2030-01-01T13:30:00Z", dice: 0.91 })], made_default: [{ at: "2030-01-01T13:31:00Z", replaced: hostile, restored: false }] },
  ];
  const base = status().settings;
  const about = status({
    agent: item,
    route: "known",
    specialist: { id: "s", name: "VISTA3D" },
    settings: { ...base, check_slices: "few", correct_flagged: true, recipe: "nnunet-v2", modality: "CT", held_out_percent: 20, retrain_growth_percent: 50, auto_accept: true },
    auto_accept_by: "owner",
    sends_host: "vision.test",
    sends_by: "owner",
    sharing_approved: true,
    vision_models: [{ id: "h", name: "GPT Astra", provider: "NVIDIA gateway", host: "vision.test" }],
    candidate: { model_id: "v3", name: "Spleen local model", dice: 0.91, passes: true, sentence: "It meets what this run asks." },
    // A status of an earlier server offered a default to restore. The page has no place for it.
    restore: { promotion_id: "pr", model: { id: "v3", name: "Spleen local model" }, previous: null, sentence: `It replaced ${hostile}.` },
  });
  const kept = record({
    versions,
    taken: [],
    held: [{ action: "train", at: "2030-01-01T14:00:00Z", by: "owner", held: "Too few cases.", ran: false }],
    images_sent: 12,
    sent: [{ purpose: "check", job_kind: "mask_check", model: "GPT Astra", model_ref: "astra", destination: "api.example", images: 12, requests: 3, first_at: "2030-01-01T09:20:00Z", last_at: "2030-01-01T09:21:00Z" }],
  });
  const listed = [
    { asset_id: "a", name: "scan-a", membership: "held_out", state: "accepted", flagged: false, source: "VISTA3D", holder: null },
    { asset_id: "b", name: hostile, membership: "training", state: "generated", flagged: true, source: "VISTA3D, GPT Astra", holder: hostile },
    { asset_id: "c", name: "scan-c", membership: "training", state: "submitted", flagged: false, source: null, holder: "rita" },
    { asset_id: "d", name: "scan-d", membership: "unassigned", state: "waiting", flagged: false, source: null, holder: null },
    { asset_id: "e", name: "scan-e", membership: "evaluation_only", state: "waiting", flagged: false, source: null, holder: null },
    { asset_id: "f", name: "scan-f", membership: "training", state: "other", flagged: false, source: null, holder: null },
  ];
  const state = project({ agent: "label-1", labelAgents: [item], agentDetail: { key: "label-1", status: about, record: kept, cases: listed, job: null, log: null } });
  const at = (tab, extra = {}) => agentsPage({ ...state, agentTab: tab, ...extra }, statusOf);
  // The row of tabs stands under the round, with how many versions there are.
  const first = at(null);
  assert.match(first, /<section class="run label-detail" data-agent="label-1" data-tone="stop" data-tab="overview"/);
  assert.deepEqual(
    [...first.matchAll(/data-action="agents-tab" data-id="(\w+)" aria-pressed="(true|false)"( class="active")?>([^<]+)(?:<b>(\d+)<\/b>)?<\/button>/g)].map((m) => [m[1], m[2], m[4], m[5]]),
    [["overview", "true", "Overview", undefined], ["cases", "false", "Cases", "20"], ["model", "false", "Model", "3"], ["activity", "false", "Activity", undefined], ["settings", "false", "Settings", undefined]],
  );
  assert.ok(first.indexOf('class="card pipe-card"') < first.indexOf('class="tabs run-tabs"') && first.indexOf('class="tabs run-tabs"') < first.indexOf('id="run-cases-title"'));
  // A name that is no part of the page shows the first.
  assert.match(at("nonsense"), /data-tab="overview"/);
  // Every part keeps the head, the banner and the round, and shows itself alone.
  for (const tab of ["cases", "model", "activity", "settings"]) {
    const page = at(tab);
    assert.match(page, new RegExp(`data-tab="${tab}"[\\s\\S]*class="run-head"[\\s\\S]*class="handoff stop"[\\s\\S]*class="card pipe-card"[\\s\\S]*data-id="${tab}" aria-pressed="true" class="active"[\\s\\S]*<div class="run-tab" data-tab="${tab}">`), tab);
    assert.ok(!page.includes('id="run-cases-title"') && !page.includes('id="run-made-title"'), tab);
    assert.ok(!page.includes("<img") && !page.includes("style="), tab);
  }
  // Cases: filters that say how many each keeps, and the cases they keep as a table.
  const cases = at("cases");
  assert.deepEqual(
    [...cases.matchAll(/data-action="agents-case-filter" data-id="(\w+)" aria-pressed="(true|false)"( disabled)?>([^<]+)<b>(\d+)<\/b>/g)].map((m) => [m[1], m[2], Boolean(m[3]), m[4], m[5]]),
    [
      ["all", "true", false, "All", "4"],
      ["waiting", "false", false, "No mask yet", "1"],
      ["generated", "false", false, "Wait for a person", "1"],
      ["submitted", "false", false, "In review", "1"],
      ["accepted", "false", false, "Accepted", "1"],
      ["held_out", "false", false, "Held out", "1"],
      ["outside", "false", false, "Not in this run", "2"],
    ],
  );
  // What waits for a person comes first, then what has no mask, and what is accepted last.
  assert.deepEqual([...cases.matchAll(/<tr data-case="(\w)">/g)].map((m) => m[1]), ["b", "c", "d", "a"]);
  assert.deepEqual([...cases.matchAll(/<th scope="col">([^<]+)<\/th>/g)].map((m) => m[1]), ["Case", "Role", "State", "Mask from", "With"]);
  const line = (page, id) => page.slice(page.indexOf(`<tr data-case="${id}">`)).split("</tr>")[0];
  // A case with its place, its state in the page's colours, what made its mask and
  // who it is with. One that was submitted opens for review, the others to annotate.
  assert.ok(line(cases, "a").startsWith('<tr data-case="a"><td data-th="Case"><strong>scan-a</strong></td><td data-th="Role">Held out</td><td data-th="State"><span class="pill done">Accepted</span></td><td data-th="Mask from">VISTA3D</td><td data-th="With">–</td><td data-th="Open"><div data-work-mode="review">'));
  assert.match(line(cases, "a"), /data-action="viewer" data-id="a"/);
  assert.match(line(cases, "b"), /<td data-th="Role">Training<\/td><td data-th="State"><span class="pill wait">Waits for a person<\/span><small>Its shape was flagged<\/small><\/td><td data-th="Mask from">VISTA3D, GPT Astra<\/td><td data-th="With">&lt;img[^<]*<\/td><td data-th="Open"><div data-work-mode="annotate">/);
  assert.match(line(cases, "c"), /<span class="pill wait">In review<\/span><\/td><td data-th="Mask from">–<\/td><td data-th="With">rita<\/td>/);
  assert.match(line(cases, "d"), /<td data-th="Role">No place yet<\/td><td data-th="State"><span class="pill idle">No mask yet<\/span>/);
  // A case that the project no longer lists has no viewer to open in.
  assert.ok(line(cases, "d").endsWith('<td data-th="Open"></td>'));
  // A filter keeps its cases, and the ones outside the run say why they are.
  const outside = at("cases", { agentCaseFilter: "outside" });
  assert.deepEqual([...outside.matchAll(/<tr data-case="(\w)">/g)].map((m) => m[1]), ["e", "f"]);
  assert.match(line(outside, "e"), /<td data-th="Role">Evaluation only<\/td>/);
  assert.match(line(outside, "f"), /<span class="pill idle">Other labels<\/span>/);
  assert.match(outside, /data-id="outside" aria-pressed="true">/);
  assert.deepEqual([...at("cases", { agentCaseFilter: "held_out" }).matchAll(/<tr data-case="(\w)">/g)].map((m) => m[1]), ["a"]);
  // A filter that keeps nothing cannot be chosen, and one that is unknown keeps all.
  const few = at("cases", { agentDetail: { ...state.agentDetail, cases: listed.slice(0, 1) }, agentCaseFilter: "nonsense" });
  assert.match(few, /data-id="waiting" aria-pressed="false" disabled>No mask yet<b>0<\/b>/);
  assert.ok(!few.includes('data-id="outside"') && few.includes('data-id="all" aria-pressed="true"'));
  // Until the cases are read the part says so, and more than a hundred are cut.
  assert.ok(at("cases", { agentDetail: { ...state.agentDetail, cases: null } }).includes("Reading the cases…"));
  const many = Array.from({ length: 130 }, (_, n) => ({ ...listed[3], asset_id: `n${n}`, name: `scan-${n}` }));
  const long = at("cases", { agentDetail: { ...state.agentDetail, cases: many } });
  assert.equal(count(long, "<tr data-case="), 100);
  assert.ok(long.includes('<p class="muted card-note">The first 100 of 130.</p>'));
  // The overview's card of the cases leads there.
  assert.match(first, /<h3 id="run-cases-title">Cases <button type="button" class="link-button" data-action="agents-tab" data-id="cases">[\s\S]*?All cases/);
  // Model: the chart at its larger height, how the latest stands against what the run
  // asks, and the versions as a table with the latest first. Nothing chooses a model
  // or restores one here: that is under Models.
  const model = at("model");
  assert.match(model, /<figure class="score-chart large">[\s\S]*?<svg width="100%" height="220"/);
  assert.ok(model.includes('<p class="card-note">It meets what this run asks.</p>'));
  assert.ok(!model.includes("run-restore") && !model.includes("Restore the previous default") && !model.includes(":restore"));
  assert.ok(model.includes('<h3 id="run-model-title">Local model <button type="button" class="link-button" data-page="models">Open Models</button></h3>'));
  assert.ok(model.includes('<h2 id="run-versions-title">Versions</h2><p>3 versions, the latest first.</p>'));
  assert.deepEqual([...model.matchAll(/<tr data-version="(\d)">/g)].map((m) => m[1]), ["3", "2", "1"]);
  assert.deepEqual([...model.matchAll(/<th scope="col">([^<]+)<\/th>/g)].map((m) => m[1]), ["Version", "Trained on", "Dice on held-out cases", "Compared with", "Standing"]);
  const row = (n) => model.slice(model.indexOf(`<tr data-version="${n}">`)).split("</tr>")[0];
  assert.ok(row(3).includes(`<td data-th="Version"><strong>v3</strong><small>${clock("2030-01-01T13:00:00Z")}</small></td><td data-th="Trained on">12 patient groups</td><td data-th="Dice on held-out cases"><strong>0.910</strong><small>2 cases · needed 0.85</small></td><td data-th="Compared with">Specialist 0.900<small>on the same cases</small></td>`));
  assert.match(row(3), /<td data-th="Standing">Meets what this run asks<small>Was made the default [^<]*, in place of &lt;img/);
  assert.ok(row(2).includes("<small>Lowest case 0.610 · needed 0.70</small>") && row(2).includes('<td data-th="Standing">Earlier version</td>'));
  assert.ok(row(1).includes("<small>2 cases · when it was trained</small>") && row(1).includes('<td data-th="Compared with">–</td>'));
  // On the route of a new label a comparison stands beside its first annotations.
  assert.ok(row(2).includes('<td data-th="Compared with">First annotations 0.950<small>on 2 cases</small></td>'));
  // A compared model whose own masks were accepted for the held-out cases has no score
  // of its own, and where only some were, its score and the version's are of the others.
  const besideIn = (changes) => {
    const versions = kept.versions.map((v) => (v.number === 3 ? { ...v, scores: [score({ dice: 0.91, cases: 9, baseline: "VISTA3D", ...changes })] } : v));
    const page = at("model", { agentDetail: { ...state.agentDetail, record: { ...kept, versions } } });
    return page.slice(page.indexOf('<tr data-version="3">')).split("</tr>")[0];
  };
  assert.ok(besideIn({ baseline_dice: null, baseline_own: 9 }).includes('<td data-th="Compared with">VISTA3D not scored<small>the accepted masks of these cases began as its own</small></td>'));
  assert.ok(besideIn({ baseline_dice: 0.94, baseline_cases: 6, compared_dice: 0.951, baseline_own: 3 }).includes('<td data-th="Compared with">VISTA3D 0.940<small>against 0.951 on the 6 cases whose accepted masks did not begin as its own</small></td>'));
  // A held-out mask that began as a mask of the label's own model cannot score it. A
  // stored comparison that scored such cases says how many it leaves out, and the card
  // of the cases says how many accepted held-out groups a comparison cannot score.
  assert.ok(besideIn({ own_cases: 3 }).includes("<small>9 cases · needed 0.85</small><small>3 other cases not scored: their masks began as the model’s own</small>"));
  assert.ok(besideIn({ own_cases: 1 }).includes("<small>1 other case not scored: its mask began as the model’s own</small>"));
  assert.ok(!besideIn({}).includes("not scored: "));
  const begun = (groups) => at("overview", { agentDetail: { ...state.agentDetail, status: { ...state.agentDetail.status, groups } } });
  assert.ok(begun({ accepted: 8, accepted_training: 6, accepted_held_out: 2, scorable_held_out: 1, held_out: 2 }).includes("They are never trained on. The accepted masks of 1 group began as the model’s own, so it is not scored.</p>"));
  assert.ok(begun({ accepted: 8, accepted_training: 6, accepted_held_out: 2, scorable_held_out: 2, held_out: 2 }).includes("They are never trained on.</p>"));
  // The held step is shown once. Cumulative transfers have their own section.
  const whole = events(state, item, kept, true);
  assert.equal(whole[0].text, "Held: Train a local model");
  assert.equal(whole[0].small, "Too few cases.");
  assert.ok(!whole.some((event) => event.text === "Stopped" || event.text.startsWith("Sent ")));
  assert.ok(first.includes("Images sent since start</dt><dd>12"));
  assert.ok(at("activity").includes("Image sharing for this label · all time"));
  assert.ok(at("activity").includes('data-th="Model">GPT Astra<small>api.example</small>'));
  const short = events(state, item, kept);
  assert.equal(short[0].text, "Stopped");
  assert.ok(!short.some((event) => event.who === "hold" || event.text.startsWith("Sent")));
  const activity = at("activity");
  assert.match(activity, /<h3 id="run-activity-title">Activity of this run <button type="button" class="link-button" data-page="activity">Every job of the project<\/button><\/h3>/);
  assert.match(activity, /<i class="who hold" title="Held" aria-label="Held">–<\/i><div>Held: Train a local model<small>Too few cases\.<\/small>/);
  // Settings: every rule as a value, and one button that opens the dialog on them.
  const settings = at("settings");
  assert.equal(count(settings, 'data-action="agent-label" data-id="1:advanced"'), 1);
  assert.ok(settings.includes('data-action="agent-batch-size" data-id="1"'));
  assert.match(settings, /<div class="run-settings-head">[\s\S]*?data-id="1:advanced">[\s\S]*?Change settings/);
  assert.deepEqual([...settings.matchAll(/<h3 id="run-set-(\w+)">([^<]+)<\/h3>/g)].map((m) => m[2]), ["How it goes on", "The check of generated masks", "Training", "What the run asks of a local model"]);
  for (const [name, value] of [
    ["Goes on by itself", `On, under owner since ${clock("2030-01-01T09:05:00Z")}`],
    ["Vision model", "GPT Astra"],
    ["Provider", "NVIDIA gateway"],
    ["Endpoint", "vision.test"],
    ["Images leave the server", "To GPT Astra at vision.test, approved by owner"],
    ["Accepts without a person", "Training cases that pass every check, turned on by owner"],
    ["First masks", "VISTA3D, on this server"],
    ["Slices a check sends", "Every annotated slice"],
    ["Automatically fix flagged mask errors", "On with a compatible local model"],
    ["Recipe", "nnU-Net · CT"],
    ["Held-out share", "20% of patient groups"],
    ["Training starts at", "10 accepted patient groups"],
    ["Trains again after", "50% more accepted groups"],
    ["Minimum accepted held-out groups for evaluation", "2"],
    ["Dice on held-out cases", "0.85"],
    ["Dice every held-out case needs", "0.70"],
  ])
    assert.ok(settings.includes(`<div><dt>${name}</dt><dd>${value}</dd></div>`), name);
  const part = settings.slice(settings.indexOf('<div class="run-tab"'));
  assert.ok(!part.includes("<input") && !part.includes("<select"));
  // The action keeps the part in the address, and the first part needs no name.
  const app = source("app.js");
  assert.match(app, /if \(name === "agents-tab"\) \{[\s\S]*?state\.agentTab = id && id !== "overview" \? id : null;\s*render\(\);/);
  assert.match(app, /if \(name === "agents-open"\) \{[\s\S]*?state\.agentTab = null;/);
  // The Agents item of the navigation opens the runs and the agents, whatever was open.
  assert.match(app, /if \(b\.dataset\.page === "agents"\) state\.agent = state\.agentTab = null;/);
  // Opening Cases from the overview loads the case list before applying a filter.
  assert.match(app, /if \(name === "agents-tab"\) \{[\s\S]*?return loadAgent\(\);\s*\}/);
  assert.match(app, /if \(name === "agents-case-filter"\) \{\s*state\.agentCaseFilter = id;[\s\S]*?state\.agentTab = "cases";\s*await loadAgent\(\);/);
});

test("the chart of scores draws each version, the score the run asks for, and the compared model", () => {
  const version = (number, scores) => ({ number, name: "Spleen local model", scores });
  assert.equal(scoreChart([version(1, [])], 0.85), "");
  const chart = scoreChart(
    [
      version(1, [score({ kind: "training", dice: 0.6, baseline: null, baseline_dice: null })]),
      version(2, [score({ kind: "training", dice: 0.5 }), score({ dice: 0.8 })]),
      version(3, [score({ dice: 0.91, baseline: `Specialist ${hostile}` })]),
    ],
    0.85,
  );
  assert.ok(chart.includes("<figcaption>Dice on held-out cases, by version</figcaption>"));
  // As wide as its card and always as high: places across are shares of the width, so
  // the words keep the size of the page's small text.
  assert.match(chart, /<svg width="100%" height="160" role="img"/);
  assert.ok(!chart.includes("viewBox=\"0 0 3") && !chart.includes("<polyline"));
  // A version stands on its latest comparison, else on the score from its training.
  assert.match(chart, /aria-label="v1 · Dice 0\.600 on 2 held-out cases, when it was trained; v2 · Dice 0\.800 on 2 held-out cases; v3 · Dice 0\.910 on 2 held-out cases\. This run asks for 0\.85\."/);
  assert.equal(count(chart, '<g class="chart-dot">'), 5);
  // Each version's score stands at its point: under it where the compared model is above.
  assert.deepEqual(
    [...chart.matchAll(/<text class="chart-value" x="([\d.]+)%" y="([\d.]+)" text-anchor="middle">([^<]+)<\/text>/g)].map((m) => [m[1], m[3]]),
    [["16.00", "v1 0.600"], ["53.00", "v2 0.800"], ["90.00", "v3 0.910"]],
  );
  const y = (text) => Number(chart.match(new RegExp(`y="([\\d.]+)"[^>]*>${text}<`))[1]);
  const dot = (n) => Number([...chart.matchAll(/<circle cx="[\d.]+%" cy="([\d.]+)" r="4\.5" fill="#0a8f7f"\/>/g)][n][1]);
  assert.ok(y("v2 0.800") > dot(1) && y("v3 0.910") < dot(2) && y("v1 0.600") < dot(0));
  // The compared model is named at the left end of its line, and the needed score at the
  // right end of its own, so that neither covers the other where they are close.
  assert.match(chart, /<text class="chart-name" x="53\.00%" dx="9" y="[\d.]+">Specialist 0\.900<\/text>/);
  assert.match(chart, /<line class="chart-need" x1="0" x2="100%" y1="([\d.]+)" y2="\1"\/><text class="chart-need-label" x="100%" y="[\d.]+" text-anchor="end">needed 0\.85<\/text>/);
  // The lines of a series run between its points, and the two series have a legend.
  assert.equal(count(chart, '<line class="chart-line" stroke="#0a8f7f"'), 2);
  assert.equal(count(chart, '<line class="chart-line" stroke="#6d5bd0"'), 1);
  assert.match(chart, /<ul class="chart-legend"><li>.*?Local model<\/li><li>.*?Specialist &lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;, on the same cases<\/li><\/ul>/);
  assert.ok(!chart.includes("<img") && !chart.includes("style="));
  assert.match(scoreChart([version(1, [score()])], 0.85, true), /<figure class="score-chart large">[\s\S]*?<svg width="100%" height="220"/);
  // A single version is a point, in the middle, with no line. Alone it needs no legend.
  const alone = scoreChart([version(1, [score({ baseline: null, baseline_dice: null })])], 0.85);
  assert.equal(count(alone, '<g class="chart-dot">'), 1);
  assert.ok(alone.includes('<circle cx="50.00%"') && !alone.includes("chart-line") && !alone.includes("chart-legend"));
  // With many versions only some are named, the last always.
  const many = scoreChart(Array.from({ length: 14 }, (_, n) => version(n + 1, [score({ baseline: null, baseline_dice: null })])), 0.85);
  assert.equal(count(many, '<g class="chart-dot">'), 14);
  assert.deepEqual([...many.matchAll(/>v(\d+) 0\.800</g)].map((m) => m[1]), ["1", "4", "7", "10", "13", "14"]);
});

test("a compared model has no score where the held-out masks began as its own, or one of the other cases", () => {
  const version = (number, scores) => ({ number, name: "Spleen local model", scores });
  const beside = (changes) =>
    scoreChart([version(1, [score({ dice: 0.949, cases: 9, baseline: `VISTA3D ${hostile}`, ...changes })])], 0.85);
  // Every held-out mask began as the compared model's own: it has no point, no line and
  // no legend, and a note says why. Its agreement with itself is never drawn.
  const own = beside({ baseline_dice: null, baseline_own: 9 });
  assert.equal(count(own, '<g class="chart-dot">'), 1);
  assert.ok(!own.includes("chart-legend") && !own.includes("chart-name"));
  assert.ok(own.includes('<p class="chart-note">VISTA3D &lt;img src=x onerror=&quot;alert(1)&quot;&gt; is not scored: the accepted masks of these cases began as its own.</p>'));
  const few = beside({ baseline_dice: null, baseline_own: 7 });
  assert.ok(few.includes("is not scored: the accepted masks of 7 of these cases began as its own, and the others are too few to score it on.</p>"));
  // Some did: its score is of the others, and the legend and the point say so.
  const some = beside({ baseline_dice: 0.94, baseline_cases: 6, compared_dice: 0.951, baseline_own: 3 });
  assert.equal(count(some, '<g class="chart-dot">'), 2);
  assert.ok(some.includes(", on the cases whose accepted masks did not begin as its own</li></ul>"));
  assert.ok(some.includes("· Dice 0.940 on the 6 cases whose accepted masks did not begin as its own, of the cases of v1</title>"));
  assert.ok(!some.includes("chart-note") && !own.includes("<img") && !some.includes("<img"));
  // A model that was scored on the same cases has no note.
  assert.ok(!beside({ baseline_dice: 0.9 }).includes("chart-note"));
});

test("the page reads a label's status, record and log lines, and only what the account may read", async () => {
  const calls = [];
  const answers = {
    "/projects/p/labels/1/agent": status({ agent: going({ job: { id: "j1", kind: "train", progress: 0.1 } }) }),
    "/projects/p/labels/1/agent/record": record(),
    "/jobs/j1/logs?limit=12": { entries: [], total_lines: 0 },
  };
  const api = async (path) => {
    calls.push(path);
    if (!(path in answers)) throw new Error("refused");
    return answers[path];
  };
  const state = project({ agent: "label-1", labelAgents: [going()] });
  const detail = await agentDetail(state, api);
  assert.deepEqual(calls, ["/projects/p/labels/1/agent", "/projects/p/labels/1/agent/record", "/jobs/j1/logs?limit=12"]);
  assert.equal(detail.key, "label-1");
  assert.equal(detail.job, "j1");
  assert.deepEqual(detail.log, { entries: [], total_lines: 0 });
  assert.equal(detail.cases, null);
  // The cases are read while their part is open, and by a manager alone.
  calls.length = 0;
  answers["/projects/p/labels/1/agent/cases"] = [{ asset_id: "a" }];
  const open = await agentDetail({ ...state, agentTab: "cases" }, api);
  assert.deepEqual(calls, ["/projects/p/labels/1/agent", "/projects/p/labels/1/agent/record", "/projects/p/labels/1/agent/cases", "/jobs/j1/logs?limit=12"]);
  assert.deepEqual(open.cases, [{ asset_id: "a" }]);
  // An older server can identify evaluation-only references through the case list.
  answers["/projects/p/labels/1/agent"].cases.evaluation_only = 1;
  answers["/projects/p/labels/1/agent/record"].corrections = [{asset_id: "a"}, {asset_id: "b"}];
  answers["/projects/p/labels/1/agent/cases"].push({asset_id: "b", membership: "evaluation_only"});
  const mixed = await agentDetail(state, api);
  assert.deepEqual(mixed.record.corrections, [{asset_id: "a"}]);
  assert.equal(answers["/projects/p/labels/1/agent/record"].corrections.length, 2);
  // A member reads no status of a manager's, and a log that is refused costs only the log.
  calls.length = 0;
  const member = project({ roles: ["annotator"], agent: "label-1", labelAgents: [going({ job: { id: "j2", kind: "train", progress: 0.1 } })] });
  const read = await agentDetail({ ...member, agentTab: "cases" }, api);
  assert.deepEqual(calls, ["/jobs/j2/logs?limit=12"]);
  assert.deepEqual(read, { key: "label-1", status: null, record: null, cases: null, job: "j2", log: null });
  // The list needs nothing beyond the project's data.
  calls.length = 0;
  assert.equal(await agentDetail({ ...state, agent: null }, api), null);
  assert.deepEqual(calls, []);
});

test("an agent answers the same five questions, beside its start and its place in a round", () => {
  const state = project({
    labelAgents: [going(), going({ label_id: 2, label: hostile })],
    jobs: [
      run("first", "mask_check", { result: { answered: 12, checks: [{ advice: [{ verdict: "needs_correction" }] }] } }),
      run("live", "mask_check", { status: "running", progress: 0.5, progress_message: "Slice 3 of 6", finished_at: null }),
    ],
    agents: { ...project().agents, checkers: [{ id: "h" }] },
    agent: "check",
  });
  const page = agentsPage(state, statusOf);
  assert.match(page, /^<div class="agents-page"><section class="kind" data-agent="check" aria-label="Mask check">/);
  assert.ok(page.includes("A vision model looks at slices of generated masks and says which need a correction.</p>"));
  // The five answers, in their order.
  assert.deepEqual(
    [...page.matchAll(/<dt>([^<]+)<\/dt>/g)].map((m) => m[1]),
    ["Does", "Works on", "Produces", "Needs", "Sends out"],
  );
  // What it produces says where that appears, and what it needs is a list of what is met.
  assert.match(page, /<dt>Produces<\/dt><dd>Advice under each mask in My Work\.[^<]*<button type="button" class="link-button" data-page="work">Open My Work<\/button><\/dd>/);
  assert.match(page, /<dt>Needs<\/dt><dd><ul class="need"><li class="clear"><i aria-hidden="true"><svg[\s\S]*?<span class="sr-only">Met:<\/span> A hosted vision model<\/div><\/li>/);
  assert.match(page, /<dt>Sends out<\/dt><dd>One picture of each checked slice, to the host of the model you choose\./);
  // A run under way stands over its start, which says why it cannot start again now.
  assert.match(page, /<h3 id="kind-start-title">Start<\/h3>\s*<p class="kind-live"><span class="pill work">Working 50%<\/span><button type="button" class="link-button agent-open" data-action="agents-open" data-id="run-live">View progress<\/button><\/p>\s*<p class="agent-unavailable"><strong>Cannot start here\.<\/strong> No generated mask waits to be checked\.<\/p>/);
  // One that can start says what it would work on, and its button opens the preview.
  const prepare = kindView(state, byKey(state, "prepare"));
  assert.match(prepare, /<h3 id="kind-start-title">Start<span class="agent-ready">Ready · 3 cases<\/span><\/h3>\s*<button type="button" class="primary" data-action="agent-prepare" data-id="">[\s\S]*?Generate masks[\s\S]*?<\/button><p class="muted card-note">You see what it would do, and confirm, before it starts\.<\/p>/);
  assert.ok(prepare.includes("<small>step 2 of 6</small>"));
  // Where New label uses it: its step marked on the round, and the labels that leave it out.
  assert.match(page, /<h3 id="kind-uses-title">Where New label uses it<\/h3>\s*<div class="kind-round"><div class="mini" role="img" aria-label="step 3 of 6: Check"><i><\/i><u><\/u><i><\/i><u><\/u><i class="h"><\/i><u><\/u><i><\/i><u><\/u><i><\/i><u><\/u><i><\/i><\/div><small>step 3 of 6 · optional<\/small><\/div>/);
  assert.match(page, /<p class="muted card-note">Left out for <svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#a05da0"\/><\/svg><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label-1">Spleen<\/button> and <svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#a05da0"\/><\/svg><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label-2">&lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;<\/button>: no hosted vision model\.<\/p>/);
  // Its runs, latest first, by when each started.
  const runs = section(page, "kind-runs-title");
  assert.ok(runs.includes('<h2 id="kind-runs-title">Runs of this agent</h2><p>2 runs. <button type="button" class="link-button" data-page="activity">Activity</button> lists every job.</p>'));
  assert.deepEqual([...runs.matchAll(/<th scope="col">([^<]+)<\/th>/g)].map((m) => m[1]), ["Started", "Outcome", "Result", "Ended"]);
  assert.deepEqual([...runs.matchAll(/<tr data-run="([^"]+)">/g)].map((m) => m[1]), ["run-live", "run-first"]);
  assert.ok(runs.includes(`<td><strong>${stamp("2030-01-01T09:00:00Z")}</strong><small>VISTA3D</small></td><td><span class="pill work">Working 50%</span></td><td>Slice 3 of 6</td><td>–<small>owner</small></td>`));
  assert.ok(runs.includes("<td>12 slices answered, 1 flagged</td>"));
  assert.ok(runs.includes('data-action="agents-open" data-id="run-live">Open</button>') && runs.includes('data-action="agents-open" data-id="run-first">Open</button>'));
  assert.ok(!page.includes("style=") && !page.includes("<img"));
});

test("an agent that cannot start, one New label does not use, and New label itself", () => {
  const state = project({ labelAgents: [going(), going({ label_id: 2, label: "Liver", state: "done", step: "done" })] });
  const view = (key, extra = {}) => kindView({ ...state, ...extra }, byKey({ ...state, ...extra }, key));
  // It says why it cannot start here, where to get what is missing, and offers no button.
  const check = view("check");
  assert.match(check, /<h3 id="kind-start-title">Start<\/h3>\s*<p class="agent-unavailable"><strong>Cannot start here\.<\/strong> No hosted vision model is set up\./);
  assert.ok(!check.includes("agent-checkall"));
  assert.match(check, /<li class="waits"><i aria-hidden="true">!<\/i><div><span class="sr-only">Missing:<\/span> A hosted vision model <button type="button" class="link-button" data-page="models">Add one under Models<\/button><\/div><\/li>/);
  assert.ok(check.includes("Not run yet in this project."));
  // What is missing links to the page that has it.
  const bare = view("prepare", { agents: { ...state.agents, models: [] } });
  assert.ok(bare.includes('<p class="agent-unavailable"><strong>Cannot start here.</strong> No model of this project can segment its cases. Set one up under Models.</p>'));
  assert.ok(bare.includes('<span class="sr-only">Missing:</span> A model of this project that segments its cases <button type="button" class="link-button" data-page="models">Open Models</button>'));
  // One that New label does not use says so, and draws no round.
  const select = view("select");
  assert.ok(select.includes('<p class="muted">New label does not use it: it takes the cases in the order of its split, the held-out ones first.</p>'));
  assert.ok(!select.includes('class="mini"'));
  // Several steps are named from the first to the last.
  assert.ok(view("learn", { learners: [{ archived: false }] }).includes("<small>steps 5 to 6 of 6</small></div><p class=\"card-note\">Train → Compare</p>"));
  // One without jobs of its own has no runs to list.
  assert.ok(!view("correct").includes("kind-runs-title") && !view("discover").includes("kind-runs-title"));
  // New label is the whole round. Its runs are its labels: the ones under way as rows,
  // and the ones that nothing waits for in the table.
  const label = view("label");
  assert.ok(label.includes('<h3 id="kind-uses-title">A round of New label</h3>'));
  assert.ok(label.includes("<small>all 6 steps</small>"));
  assert.equal(count(label, '<i class="h"></i>'), 6);
  assert.ok(label.includes('<h2 id="kind-runs-title">Runs of this agent</h2><p>2 labels.</p>'));
  assert.match(label, /<ul class="card run-rows"><li class="run-row" data-run="label-1" data-tone="work">/);
  assert.match(label, /<tbody><tr data-run="label-2">/);
  assert.match(label, /data-action="agent-label" data-id="new">[\s\S]*?Start for another label/);
  assert.ok(view("label", { labelAgents: [] }).includes("<p>Not started for a label yet.</p>"));
});

test("Case selection shows its latest ranking with the assign buttons to a manager", () => {
  const items = ["a", "b"].map((id) => ({ asset_id: id, revision: 1, reason: "typical" }));
  const state = project({
    agent: "select",
    jobs: [run("rank", "select", { request: { plan: {}, strategy: "hybrid" }, result: { items } })],
  });
  const page = agentsPage(state, statusOf);
  // Under the five answers, and over the runs.
  const places = ["<dt>Sends out</dt>", '<section class="card case-ranking" aria-labelledby="ranking-title">', 'id="kind-runs-title"'].map((part) => page.indexOf(part));
  assert.ok(places.every((at) => at > 0) && places[0] < places[1] && places[1] < places[2], places.join());
  assert.match(page, /<h2 id="ranking-title">Ranked cases <span>2<\/span><\/h2>/);
  assert.equal(page.match(/data-action="work-ranked-one"/g).length, 2);
  assert.match(page, /data-action="work-ranked" data-id="">.*Assign all/s);
  assert.match(page, /data-action="agent-ranked" data-id="rank">.*Generate masks/s);
  assert.match(page, /data-action="agents-open" data-id="run-rank">Open<\/button>/);
  // A ranking whose cases are all taken says so, and lists nothing.
  state.agents.available = [];
  const used = agentsPage(state, statusOf);
  assert.ok(!used.includes("case-ranking"));
  assert.ok(used.includes("No cases remain available in the previous ranking."));
  // The list of all agents does not hold the ranking, nor does My Work.
  state.agents.available = ["a", "b", "c"];
  assert.ok(!agentsPage({ ...state, agent: null }, statusOf).includes("case-ranking"));
  const work = myWork(state, statusOf, []);
  assert.ok(!work.includes("case-ranking") && !work.includes("work-rank"));
  assert.ok(work.includes('data-page="agents">Agents</button>'));
  // A ranking is announced where it is shown.
  assert.match(source("app.js"), /See the ranking with Case selection under Agents\./);
  assert.match(source("agents.js"), /if \(task === "rank"\) state\.agent = "select";/);
});

test("Overview keeps the short list, in the page's order, and each name opens the page", () => {
  const state = project({ labelAgents: [going()] });
  const overview = home(state, state.assets, 0, [0, 0, 0, 3]);
  const list = overview.slice(overview.indexOf('<section class="card agent-list">'));
  assert.match(list, /^<section class="card agent-list"><div class="section-heading"><h2>Project agents<\/h2><button type="button" class="link-button" data-page="agents">All agents<\/button><\/div>/);
  // Only what can be used here, in the order of the work.
  const order = [...list.matchAll(/data-action="agents-open" data-id="([a-z]+)">/g)].map((m) => m[1]);
  assert.deepEqual(order, ["select", "label", "prepare"]);
  assert.match(list, /data-action="agent-prepare" data-id="">.*Generate masks/s);
  // A run that is under way stands above them as the Agents page shows it, in short,
  // and New label does not say that label again.
  assert.match(list, /<\/div><ul class="run-rows compact" aria-label="Running now"><li class="run-row compact" data-run="label-1" data-tone="work">[\s\S]*?<\/ul><div class="agent-option/);
  assert.ok(!list.includes("data-label-going"));
  // A label that nothing waits for has no row, and keeps its line.
  const calm = project({ labelAgents: [going({ state: "done", step: "done" })] });
  const quiet = home(calm, calm.assets, 0, [0, 0, 0, 3]);
  assert.ok(!quiet.includes("run-rows"));
  assert.match(quiet, /<li data-label-going="1"><svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#a05da0"\/><\/svg><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label-1">Spleen<\/button>/);
  // A job of another agent is a row too.
  const busy = project({ jobs: [run("read", "second_read", { status: "running", progress: 0.3, finished_at: null })] });
  assert.match(home(busy, busy.assets, 0, [0, 0, 0, 3]), /<ul class="run-rows compact" aria-label="Running now"><li class="run-row compact" data-run="run-read" data-tone="work">/);
});

test("a job of an agent has a page of its own: its agent and start, how it stands, its log and what it made", async () => {
  const jobs = [
    run("read", "second_read", { status: "running", progress: 0.3, progress_message: "Case 1 of 3", finished_at: null, started_by: hostile, request: { plan: {}, model_id: "m", asset_ids: ["a", "b", "c"] } }),
    run("made", "batch_annotate", { result: { proposal_ids: ["x", "y"], failed: [] }, label_run: 1, finished_at: "2030-01-01T09:00:21Z" }),
    run("failed", "mask_check", { status: "failed", error: "out of memory See Activity for details." }),
    run("other", "export", {}),
  ];
  const log = { entries: [{ created_at: "2030-01-01T09:01:00Z", level: "info", message: "case 1 <b>" }], total_lines: 30 };
  const state = project({ agent: "run-read", jobs, labelAgents: [going()], agentDetail: { key: "run-read", job: "read", log } });
  const chosen = chosenAgent(state);
  assert.deepEqual([chosen.kind, chosen.key, chosen.job.id, chosen.agent.key], ["job", "run-read", "read", "compare"]);
  // The title names what ran, with how it stands; the way back is the list of runs.
  const heading = agentsHeading(state);
  assert.equal(heading.title, "Second read");
  assert.match(heading.crumb, /data-action="agents-open" data-id="">Agents<\/button> <span aria-hidden="true">›<\/span> Runs$/);
  assert.match(heading.html, /^<span class="run-icon">.*<\/span><span>Second read<\/span><span class="pill work">Working 30%<\/span>$/s);
  const page = agentsPage(state, statusOf);
  assert.match(page, /^<div class="agents-page"><section class="run job-run" data-agent="run-read" data-tone="work" aria-label="Second read">/);
  // When it started, who started it and what it works on.
  assert.ok(page.includes(`<p class="run-facts">Started ${clock("2030-01-01T09:00:00Z")} · by &lt;img src=x onerror=&quot;alert(1)&quot;&gt; · 3 submitted cases · VISTA3D</p>`));
  // How it stands: how far it is, with the way to stop it for whoever may.
  assert.match(page, /<div class="handoff work" role="status"><span class="handoff-mark" aria-hidden="true">30%<\/span><div class="handoff-text"><strong>Working 30%<\/strong><p>Case 1 of 3<\/p><progress value="0\.3" max="1" aria-label="Second read progress"><\/progress><\/div><div class="toolbar"><button type="button" class="secondary" data-action="cancel" data-id="read">/);
  const member = { ...state, roles: ["annotator"] };
  assert.ok(!agentsPage(member, statusOf).includes('data-action="cancel"'));
  assert.ok(agentsPage({ ...member, cancellableAnnotationJobs: ["second_read"] }, statusOf).includes('data-action="cancel" data-id="read"'));
  // What it is: the agent as a link, and what is not there yet says so.
  assert.ok(page.includes('<div><dt>Agent</dt><dd><button type="button" class="link-button agent-open" data-action="agents-open" data-id="compare">Second read</button></dd></div>'));
  assert.ok(page.includes("<div><dt>Works on</dt><dd>3 submitted cases · VISTA3D</dd></div>"));
  assert.ok(page.includes("<div><dt>Ended</dt><dd>Not yet</dd></div>") && page.includes("<div><dt>Result</dt><dd>Not yet</dd></div>"));
  // The latest lines of its log, as text.
  assert.match(page, /<h3 id="job-log-title">Log<\/h3>\s*<pre class="code" tabindex="0" aria-label="Latest log lines of Second read">.* case 1 &lt;b&gt;<\/pre>\s*<p class="muted card-note">The last 1 of 30 lines\. They are read again while the work goes on\.<\/p>/);
  assert.ok(agentsPage({ ...state, agentDetail: null }, statusOf).includes('<p class="muted">No log to show.</p>'));
  assert.ok(!page.includes("<img") && !page.includes("style=") && !/structure/i.test(page));
  // One that ended well says what it made, with the way to its results. A step of New
  // label names the run it was a step of.
  const made = agentsPage({ ...state, agent: "run-made", agentDetail: { key: "run-made", job: "made", log: { entries: [], total_lines: 0 } } }, statusOf);
  assert.match(made, /data-agent="run-made" data-tone="done"/);
  assert.match(made, /<div class="handoff done" role="status">.*?<strong>Done · 2 masks<\/strong><\/div><div class="toolbar"><button type="button" class="primary" data-action="agent-results" data-id="made">.*?View results/s);
  assert.ok(made.includes('· a step of <button type="button" class="link-button agent-open" data-action="agents-open" data-id="label-1">New label · Spleen</button> ·'));
  assert.match(made, /<div><dt>Ended<\/dt><dd>[^<]* · 21 s<\/dd><\/div>/);
  assert.ok(made.includes("<div><dt>Result</dt><dd>2 masks</dd></div>"));
  assert.ok(made.includes('<p class="muted">The run wrote no log line.</p>') && !made.includes('data-action="cancel"'));
  // One that ended badly says why, without where to look.
  const failed = agentsPage({ ...state, agent: "run-failed", agentDetail: null }, statusOf);
  assert.match(failed, /<div class="handoff stop" role="status"><span class="handoff-mark" aria-hidden="true">!<\/span><div class="handoff-text"><strong>Failed<\/strong><p>out of memory<\/p><\/div><div class="toolbar"><button type="button" class="secondary" data-action="agent-results" data-id="failed">.*?View details/s);
  // One that ended before its end was kept has no end to give, and does not say "not yet".
  const old = agentsPage({ ...state, jobs: state.jobs.map((job) => (job.id === "failed" ? { ...job, finished_at: null } : job)), agent: "run-failed", agentDetail: null }, statusOf);
  assert.ok(old.includes("<div><dt>Ended</dt><dd>–</dd></div>"));
  // A job that is no run of an agent, or that is gone, shows the runs and the agents.
  for (const agent of ["run-other", "run-nonsense", "run-"])
    assert.equal(chosenAgent({ ...state, agent }).kind, "list", agent);
  // The page reads the latest lines of the job's log, and a refusal costs only them.
  const calls = [];
  const api = async (path) => {
    calls.push(path);
    if (path !== "/jobs/read/logs?limit=12") throw new Error("refused");
    return log;
  };
  assert.deepEqual(await agentDetail(state, api), { key: "run-read", job: "read", log });
  assert.deepEqual(calls, ["/jobs/read/logs?limit=12"]);
  assert.deepEqual(await agentDetail({ ...state, agent: "run-made" }, api), { key: "run-made", job: "made", log: null });
});

test("the page is wired into the workspace: its address, its title, its count, its refresh and its buttons", () => {
  const app = source("app.js");
  assert.match(app, /agents: \(\) => agentsPage\(state, statusOf\)/);
  assert.match(app, /agents: "Agents",/);
  // Read with every refresh of the page, and at once when a run is chosen.
  assert.match(app, /if \(state\.page === "agents" && state\.project\)\s+state\.agentDetail = await agentDetail\(state, api\)\.catch\(\(\) => null\);/);
  assert.match(app, /if \(name === "agents-open"\) \{[\s\S]*?state\.agent = id \|\| null;\s+state\.agentTab = null;\s+state\.page = "agents";[\s\S]*?return loadAgent\(\);/);
  // The run is the page's title, under the way back, and the address keeps its tab.
  assert.match(app, /state\.page === "agents" && state\.project \? agentsHeading\(state\) : null;/);
  assert.match(app, /if \(heading\?\.crumb\) \$\("#breadcrumb"\)\.innerHTML = heading\.crumb;/);
  // On the other pages the line names the project only where the sidebar, which has the
  // project's menu, is folded away.
  assert.match(app, /if \(heading\?\.crumb\) \$\("#breadcrumb"\)\.innerHTML = heading\.crumb;\s+else projectCrumb\(\);/);
  assert.match(app, /\$\("#breadcrumb"\)\.textContent = state\.project\?\.name \?\? "Workspace";\s+\$\("#breadcrumb"\)\.classList\.add\("project-only"\);/);
  assert.match(source("style.css"), /@media \(min-width: 701px\) \{\s+#breadcrumb\.project-only \{\s+display: none;/);
  assert.match(source("style.css"), /@media \(max-width: 700px\) \{[\s\S]*?#sidebar-content:not\(\.mobile-open\) \{\s+display: none;/);
  assert.match(app, /if \(heading\?\.html\) \$\("#page-title"\)\.innerHTML = heading\.html;\s+else \$\("#page-title"\)\.textContent = heading\?\.title \|\| titles\[state\.page\];/);
  assert.match(app, /state\.agent,\s+state\.agentTab,/);
  // The runs that are not finished are counted on the page's item, in a neutral tone.
  assert.match(app, /\$\("#agents-count"\)\.textContent =\s+\(state\.project && runCount\(state\)\.runs\) \|\| "";/);
  const html = source("index.html");
  assert.match(html, /<button data-page="agents">[\s\S]*?<span>Agents<\/span><b id="agents-count"><\/b><\/button/);
  assert.match(html, /<link rel="stylesheet" href="\/static\/agents\.css" \/>/);
  // The switches of a label save at once, against the settings that the page shows.
  assert.match(app, /\["continues", "treat_as_new"\]\.includes\(event\.target\.name\) &&\s+event\.target\.closest\("\.label-detail"\)/);
  assert.match(app, /base_version: detail\.status\.settings\.version,\s+\[input\.name\]: input\.checked,/);
  // The assistant opens the page on a label that goes on by itself.
  assert.match(app, /data\.agent\?\.task === "label" && data\.label\?\.continues[\s\S]*?state\.agent = `label-\$\{data\.label\.label_id\}`;\s+state\.page = "agents";/);
  const served = readFileSync(
    new URL("../../packages/server/src/monailabel/server/app.py", import.meta.url),
    "utf8",
  );
  assert.match(served, /for page in \("work", "agents", "datasets"/);
});

test("the page is laid out for the width it has, and never scrolls sideways", () => {
  const css = source("agents.css");
  // The layouts answer to the width of the workspace, which the assistant narrows.
  for (const width of [1000, 760, 620])
    assert.match(css, new RegExp(`@container workspace \\(max-width: ${width}px\\) \\{`), String(width));
  assert.ok(!/@media \(max-width/.test(css));
  const at = (width) => css.slice(css.indexOf(`@container workspace (max-width: ${width}px)`));
  // The catalogue goes from four columns to two to one, and an arrow leads to the next
  // stage only where that stands beside it.
  assert.match(css, /\.stage-cols \{[^}]*grid-template-columns: repeat\(4, minmax\(0, 1fr\)\);/);
  assert.match(at(1000), /\.stage-cols \{\s*grid-template-columns: repeat\(2, minmax\(0, 1fr\)\);/);
  assert.match(at(1000), /\.stage-col:nth-child\(2n\) h3 span \{\s*display: none;/);
  // The cards of a run: three and two in a row, then two in a row with the model
  // across, then one under another.
  assert.match(css, /\.run-cards \{[^}]*grid-template-areas:\s*"cases model rules"\s*"happened happened made";/);
  assert.match(at(1000), /\.run-cards \{[^}]*grid-template-areas:\s*"cases rules"\s*"model model"\s*"happened made";/);
  assert.match(at(760), /\.run-cards,\s*\.run-cards\.few \{[^}]*grid-template-areas: "cases" "model" "rules" "happened" "made";/);
  // Below that the steps of the round stand one under another, so that no name of a
  // stage or a step is broken between letters.
  assert.match(at(760), /\.pipe-stage \{\s*display: none;/);
  assert.match(at(760), /\.pipe-step \{\s*display: grid;/);
  // The bars of all rows stand in one line: the steps have a width of their own.
  assert.match(at(1000), /\.run-pipe \{\s*flex: 0 0 340px;/);
  // What a step of the round counts is one line long, and is cut where the step ends.
  assert.match(css, /\.pipe-step small \{[^}]*overflow: hidden;\s*text-overflow: ellipsis;\s*white-space: nowrap;/);
  // A table cell here breaks between words, not between letters.
  assert.match(css, /\.finished-runs :is\(td, th\) \{\s*overflow-wrap: break-word;/);
  // The words of the chart keep their size, and stand clear of the lines they cross.
  assert.match(css, /\.score-chart text \{\s*paint-order: stroke;/);
  // The old two-column page is gone.
  const old = source("overview.css");
  for (const gone of [".agents-list", ".agents-detail", ".agent-item"]) assert.ok(!old.includes(gone), gone);
});

test("a button of the page opens the dialog on a label, a step or the settings", async () => {
  // The dialog is not opened here: what the button asks for is read from the refusal.
  const asked = async (id, roles = ["annotator"]) => {
    try {
      await agentAction("label", id, { state: project({ roles }) });
    } catch (error) {
      return error.message;
    }
    return "opened";
  };
  // Only a manager opens New label, whatever the button names.
  for (const id of ["1", "1:train", "1:advanced", "new"])
    assert.equal(await asked(id), "This action is unavailable for your project role.", id);
  const agents = source("agents.js");
  assert.match(agents, /if \(id === "new"\) return labelAgent\(ui, \{ fresh: true \}\);/);
  assert.match(agents, /what === "advanced" \? \{ advanced: true \} : what \? \{ step: what \} : \{\}/);
  // No button asks for a default to be restored: New label changes none.
  assert.ok(!agents.includes("restore: true"));
  // Checking from the page takes every generated mask that waits unchanged.
  assert.match(agents, /if \(task === "checkall"\) \{[\s\S]*?if \(!edited\) state\.selectedMasks\.add\(check\.proposal_id\);/);
});
