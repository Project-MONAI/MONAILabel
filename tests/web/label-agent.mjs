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
import { agentAction } from "../../packages/server/src/monailabel/server/static/agents.js";
import {
  addNote,
  addView,
  agentEntry,
  autoAcceptNote,
  compared,
  sendsNote,
  goesOn,
  goingView,
  idleView,
  labelAgent,
  fromNewLabel,
  waitingView,
  planView,
  recordSummary,
  recordView,
  reviewView,
  routeView,
  settingsView,
  stepsView,
} from "../../packages/server/src/monailabel/server/static/label-agent.js";
import {
  modelFamily,
  modelWindow,
} from "../../packages/server/src/monailabel/server/static/model-window.js";
import { jobName } from "../../packages/server/src/monailabel/server/static/ui.js";

const hostile = '<img src=x onerror="alert(1)">';
// A moment as the pages state it: on the reader's own clock, to the minute.
const local = (value) =>
  new Date(value).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
const STARTED = local("2030-01-01T09:05:00Z");
const source = (name) =>
  readFileSync(
    new URL(
      `../../packages/server/src/monailabel/server/static/${name}`,
      import.meta.url,
    ),
    "utf8",
  );

const settings = (extra = {}) => ({
  id: "p-label-1",
  project_id: "p",
  label_id: 1,
  treat_as_new: false,
  batch_size: 5,
  train_at: 10,
  held_out_percent: 20,
  retrain_growth_percent: 50,
  min_held_out: 5,
  dice_floor: 0.85,
  case_floor: 0.7,
  recipe: "monai-unet",
  modality: null,
  recipe_settings: {},
  check_slices: "few",
  correct_flagged: true,
  auto_accept: false,
  auto_accept_by: null,
  auto_accept_at: null,
  continues: true,
  continues_by: null,
  continues_at: null,
  sends: false,
  sends_by: null,
  sends_at: null,
  sends_to: [],
  learner_id: null,
  version: 3,
  ...extra,
});

// How New label stands with a started label. Off, as for a label whose every step a
// manager confirms; `onward` is one that goes on by itself.
const NOT_YET =
  "New label does not go on by itself for this label. A manager confirms each step, or turns “Go on by itself” on in New label.";
const going = (extra = {}) => ({
  project_id: "p",
  label_id: 1,
  label: "Spleen",
  color: "#9d6ca2",
  on: false,
  by: null,
  since: null,
  state: "off",
  step: "first",
  sentence: "VISTA3D makes the first annotations of 5 cases on this server.",
  next: NOT_YET,
  takes: null,
  job: null,
  generated: 0,
  submitted: 0,
  mine: 0,
  model: null,
  standing: null,
  ...extra,
});
const onward = (extra = {}) =>
  going({
    on: true,
    by: "owner <b>",
    since: "2030-01-01T09:05:00Z",
    state: "working",
    next: null,
    ...extra,
  });
const training = {
  id: "job-train",
  kind: "train",
  progress: 0.42,
  message: "Epoch 21 of 50 <b>",
  step: "train",
};

const step = (action, available, proposed = false) => ({
  action,
  available,
  proposed,
  sentence: `${action} sentence`,
});

const status = (extra = {}) => {
  const made = { ...standing(), ...extra };
  // Only a started label is followed.
  if (!("agent" in extra))
    made.agent = made.learner
      ? going({ step: made.step, sentence: made.sentence })
      : null;
  return made;
};
const vision = {
  id: "astra",
  name: "Astra",
  provider: "NVIDIA gateway",
  host: "vision.test",
  target: "astra-connection",
};
const standing = () => ({
  project_id: "p",
  label_id: 1,
  label: "Spleen",
  project_version: 7,
  settings: settings(),
  route: "known",
  route_sentence:
    'VISTA3D supports "Spleen" and makes its first annotations on this server.',
  override: false,
  specialist: { id: "vista", name: "VISTA3D" },
  hosted: { id: "astra", name: "Astra" },
  refusal: null,
  learner: { id: "learner", name: "Spleen local model" },
  step: "first",
  sentence: "VISTA3D makes the first annotations of 5 cases on this server.",
  working: [],
  cases: {},
  checks: {},
  auto_accept_by: null,
  groups: {},
  held_out_assets: [],
  steps: [
    step("first", true, true),
    step("check", true),
    step("train", false),
    step("compare", false),
  ],
  candidate: null,
  notes: [],
  sends_by: null,
  sends_host: "vision.test",
  vision_models: [vision],
  sharing_approved: false,
});

const preview = (extra = {}) => ({
  action: "first",
  fingerprint: "f".repeat(64),
  project_version: 7,
  route: "known",
  sentence: "VISTA3D annotates 5 cases on this server.",
  leaves: "Nothing leaves this server.",
  remote: false,
  images: 0,
  destinations: [],
  model: "VISTA3D",
  cases: 5,
  held_out: 2,
  asset_ids: ["a", "b", "c", "d", "e"],
  blocker: null,
  notes: [],
  first: null,
  check: null,
  accepts: null,
  ...extra,
});

const located = {
  method: "locate",
  cases: 2,
  images: 38,
  images_per_case: 19,
  label: "Spleen",
  locator_id: "astra",
  locator: "Astra <b>",
  destination: "vision.test",
  segmenter_id: "medsam",
  segmenter: "MedSAM2",
  segmenter_provider: "medsam2",
  search_slices: 8,
  box_slices: 3,
};

const checking = {
  fingerprint: "c".repeat(64),
  cases: 4,
  slices: 32,
  images: 48,
  labels: ["Spleen"],
  model_id: "astra",
  model: "Astra <b>",
  destination: "vision.test",
  remote: true,
  empty: 0,
  correctors: [{ model_id: "medsam", name: "MedSAM2" }],
  no_corrector: "",
  corrector_id: "medsam",
  corrector: "MedSAM2",
  second: 16,
};

const record = (extra = {}) => ({
  project_id: "p",
  label_id: 1,
  label: "Spleen",
  route: "known",
  route_sentence: "",
  override: false,
  settings: settings(),
  images_sent: 70,
  sent: [
    {
      purpose: "check",
      job_kind: "mask_check",
      model: "Astra <b>",
      model_ref: "astra-1",
      destination: "vision.test",
      images: 48,
      requests: 48,
      first_at: "2030-01-01T00:00:00Z",
      last_at: "2030-01-01T00:00:00Z",
    },
    {
      purpose: "locate",
      job_kind: "batch_annotate",
      model: "Astra <b>",
      model_ref: "astra-1",
      destination: "vision.test",
      images: 22,
      requests: 22,
      first_at: "2030-01-01T00:00:00Z",
      last_at: "2030-01-01T00:00:00Z",
    },
  ],
  auto_accepted: 1,
  corrections: [
    {
      asset_id: "a",
      name: "scan <i>",
      accepted_at: "2030-01-02T23:30:00Z",
      seconds: null,
      edits: null,
      changed: null,
      held_out: false,
      first_model: "VISTA3D",
      automatic: "New label, under the auto-accept setting of owner <b>",
    },
    {
      asset_id: "b",
      name: "scan-b",
      accepted_at: "2030-01-03T10:00:00Z",
      seconds: 95,
      edits: 4,
      changed: 0.1,
      held_out: true,
      first_model: "VISTA3D",
      automatic: null,
    },
    {
      asset_id: "c",
      name: "scan-c",
      accepted_at: "2030-01-03T11:00:00Z",
      seconds: 40,
      edits: 0,
      changed: 0,
      held_out: false,
      first_model: null,
      automatic: null,
    },
  ],
  versions: [
    {
      model_id: "v1",
      name: "Spleen local model <b>",
      created_at: "2030-01-04T00:00:00Z",
      training_groups: 4,
      scores: [
        {
          kind: "training",
          at: "2030-01-04T00:00:00Z",
          dice: 0.9,
          cases: 2,
        },
        {
          kind: "comparison",
          at: "2030-01-05T00:00:00Z",
          dice: 0.912,
          cases: 2,
          groups: 2,
          baseline: "VISTA3D <b>",
          baseline_dice: 0.857,
          first_dice: null,
          first_cases: null,
          route: "known",
          dice_floor: 0.85,
        },
      ],
    },
  ],
  ...extra,
});

function pageState(extra = {}) {
  return {
    project: {
      id: "p",
      version: 7,
      labels: [
        { id: 0, name: "Background" },
        { id: 1, name: "Spleen", color: "#9d6ca2" },
        { id: 2, name: "Lesion <i>" },
      ],
    },
    roles: ["manager"],
    assets: [{ id: "a", kind: "volume3d" }],
    models: [{ id: "medsam", name: "MedSAM2", provider: "medsam2" }],
    agents: { models: [] },
    jobs: [],
    page: "overview",
    ...extra,
  };
}

// A form whose controls follow what the dialog writes into it. `storage` is what the
// browser session keeps, which a second dialog of the same session is given again.
function dialogFor(state, answers, storage = new Map()) {
  const controls = {};
  const holders = {};
  let radios = [];
  const register = (html, owned) => {
    for (const [, name, rest, body] of html.matchAll(
      /<select name="([^"]+)"([^>]*)>(.*?)<\/select>/gs,
    )) {
      const options = [
        ...body.matchAll(
          /<option value="([^"]*)"(?: data-color="[^"]*")? ?(selected)?/g,
        ),
      ];
      const chosen = options.find((option) => option[2]) || options[0];
      controls[name] = {
        name,
        value: chosen ? chosen[1] : "",
        disabled: /\bdisabled\b/.test(rest),
      };
      owned.push(name);
    }
    for (const [tag] of html.matchAll(/<input [^>]*>/g)) {
      const attribute = (key) => tag.match(new RegExp(`${key}="([^"]*)"`))?.[1];
      const name = attribute("name");
      const control = {
        name,
        value: attribute("value") ?? "",
        checked: /\schecked/.test(tag),
        disabled: /\sdisabled/.test(tag),
      };
      if (attribute("type") === "radio") radios.push(control);
      else {
        controls[name] = control;
        owned.push(name);
      }
    }
  };
  const holder = (selector) => {
    let html = "";
    let owned = [];
    return {
      textContent: "",
      get innerHTML() {
        return html;
      },
      set innerHTML(value) {
        html = value;
        for (const name of owned) delete controls[name];
        owned = [];
        if (selector === "[data-steps]") radios = [];
        register(value, owned);
      },
    };
  };
  const summary = { textContent: "", innerHTML: "", isConnected: true };
  const submit = { disabled: false, textContent: "" };
  const form = {
    elements: controls,
    listeners: {},
    valid: true,
    checkValidity() {
      return this.valid;
    },
    querySelector(selector) {
      if (selector === ".agent-plan") return summary;
      if (selector === 'button[type="submit"]') return submit;
      return (holders[selector] ||= holder(selector));
    },
    querySelectorAll: () => radios,
    addEventListener(type, listener) {
      this.listeners[type] = listener;
    },
  };
  const dialog = {
    closed: 0,
    dataset: {},
    listeners: {},
    addEventListener(type, listener) {
      this.listeners[type] = listener;
    },
    close() {
      this.closed += 1;
      this.listeners.close?.();
    },
  };
  globalThis.document = {
    querySelector: (selector) => (selector === "#action-form" ? form : dialog),
  };
  // The dialog asks its window for the timer that reads where the label stands, so a
  // test runs one such look when it wants to and none runs by itself.
  const looks = [];
  globalThis.window = {
    scrollTo() {},
    setInterval: (run) => looks.push(run),
    clearInterval: () => looks.splice(0),
  };
  globalThis.sessionStorage = {
    getItem: (key) => (storage.has(key) ? storage.get(key) : null),
    setItem: (key, value) => storage.set(key, String(value)),
  };
  const calls = [];
  const opened = [];
  const ui = {
    state,
    api: async (path, method = "GET", body, headers) => {
      calls.push({ path, method, body, headers });
      const answer = answers(path, method, body);
      if (answer instanceof Error) throw answer;
      return answer;
    },
    modal: (title, html, run, label) => {
      opened.push({ title, html, run, label });
      for (const name of Object.keys(controls)) delete controls[name];
      for (const key of Object.keys(holders)) delete holders[key];
      radios = [];
      register(html, []);
    },
    // What the page would tell the person is kept where a test asks for it.
    safely: (run) =>
      Promise.resolve()
        .then(run)
        .catch((error) => {
          if (!told) throw error;
          told.push(error.message);
        }),
    watch: (id, project) => calls.push({ watched: id, project }),
  };
  let told = null;
  const telling = () => (told = []);
  const settle = async () => {
    for (let turn = 0; turn < 8; turn++)
      await new Promise((resolve) => setTimeout(resolve));
  };
  const input = async (name, change) => {
    const target =
      name === "step"
        ? radios.find((radio) => radio.value === change)
        : controls[name];
    if (name === "step")
      for (const radio of radios) radio.checked = radio === target;
    else Object.assign(target, change);
    form.listeners.input({ target });
    await settle();
  };
  const click = async (name) => {
    form.listeners.click({ target: { name } });
    await settle();
  };
  // One look of an open dialog at where its label stands.
  const look = async () => {
    await looks.at(-1)?.();
    await settle();
  };
  const run = (fields = []) => opened.at(-1).run(new Set(fields));
  // A confirmation as the dialog host runs it: a refusal is shown under the form, and
  // the button is given back whatever happened.
  const confirm = async (fields = []) => {
    const refusal = form.querySelector(".form-error");
    refusal.textContent = "";
    submit.disabled = true;
    try {
      return await run(fields);
    } catch (error) {
      refusal.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  };
  const sent = (suffix, method) =>
    calls.filter(
      (call) => call.path?.endsWith(suffix) && (!method || call.method === method),
    );
  return {
    ui,
    form,
    controls,
    holders,
    summary,
    submit,
    opened,
    calls,
    settle,
    input,
    click,
    look,
    looks,
    telling,
    run,
    confirm,
    dialog,
    sent,
    radios: () => radios,
  };
}

const base = "/projects/p/labels/1/agent";

function answering(overrides = {}) {
  const served = {
    status: status(),
    preview: preview(),
    record: record(),
    run: { action: "first", job_id: "job-1" },
    saved: settings(),
    ...overrides,
  };
  const answers = (path, method, body) => {
    const pick = (value) =>
      typeof value === "function" ? value(body, path) : value;
    if (path.endsWith("/preview")) return pick(served.preview);
    if (path.endsWith("/run")) return pick(served.run);
    if (path.endsWith("/record")) return pick(served.record);
    if (path.endsWith("/settings")) return pick(served.saved);
    return pick(served.status);
  };
  return { served, answers };
}

test("New label is one of the project's agents, opened by a manager of a project with volumes", () => {
  const entry = agentEntry(pageState());
  assert.ok(entry.startsWith('<div class="agent-option new-label-entry">'));
  // Its name opens the Agents page, where New label is shown in full.
  assert.ok(
    entry.includes(
      '<h3><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label">New label</button></h3>',
    ),
  );
  assert.ok(entry.includes("it goes on by itself and waits only for the people who review"));
  assert.ok(entry.includes('data-action="agent-label"'));
  // No label is started, so there is nothing to follow and no one else is shown it.
  assert.ok(!entry.includes("label-going-list"));
  assert.equal(agentEntry(pageState({ roles: ["annotator", "reviewer"] })), "");
  assert.equal(
    agentEntry(pageState({ assets: [{ id: "s", kind: "image2d" }] })),
    "",
  );
  // A project without a label shows it too: New label is where a label is added.
  const unlabelled = pageState();
  unlabelled.project.labels = [{ id: 0, name: "Background" }];
  assert.equal(agentEntry(unlabelled), entry);
  assert.equal(agentEntry(pageState({ project: null })), "");
});

test("what New label shows speaks of labels", () => {
  // Product words: a label, never a structure or an organ.
  const text = source("label-agent.js");
  assert.doesNotMatch(text, /structure|organ/i);
  assert.equal(jobName("label_compare"), "Comparison on held-out cases");
});

test("the route is one sentence and the override says when it is in force", () => {
  const off = routeView(status());
  assert.ok(
    off.includes(
      '<p class="label-route">VISTA3D supports &quot;Spleen&quot; and makes its first annotations on this server.</p>',
    ),
  );
  assert.ok(
    off.includes(
      '<input type="checkbox" role="switch" name="treat_as_new" > Treat as a new label',
    ),
  );
  assert.ok(
    off.includes(
      "Off. Turn it on to leave VISTA3D out and make the first annotations with a hosted vision model’s help.",
    ),
  );
  const forced = routeView(
    status({
      route: "override",
      override: true,
      settings: settings({ treat_as_new: true }),
    }),
  );
  assert.ok(forced.includes('name="treat_as_new" checked>'));
  assert.ok(forced.includes("In force: VISTA3D is left out for this label."));
  // Set for a label that no specialist supports: it is on and changes nothing.
  const idle = routeView(
    status({
      route: "unknown",
      specialist: null,
      settings: settings({ treat_as_new: true }),
    }),
  );
  assert.ok(idle.includes('name="treat_as_new" checked>'));
  assert.ok(
    idle.includes(
      "On, and not in force: no local specialist model supports this label, so it is a new label already.",
    ),
  );
  const none = routeView(status({ route: "unknown", specialist: null }));
  assert.ok(
    none.includes(
      "Off. It changes nothing here: no local specialist model supports this label.",
    ),
  );
  // Names are text.
  const named = routeView(
    status({
      route_sentence: hostile,
      specialist: { id: "x", name: hostile },
    }),
  );
  assert.ok(!named.includes("<img"));
});

test("the steps are a short list with the current one marked", () => {
  const html = stepsView(
    status({
      working: ["Training is running."],
      notes: [hostile],
      sentence: "5 cases wait <b>",
    }),
    "first",
  );
  const items = [...html.matchAll(/<li class="([a-z]+)"([^>]*)>(.*?)<\/li>/g)];
  assert.deepEqual(
    items.map((item) => item[1]),
    [
      "later",
      "current",
      "available",
      "later",
      "later",
      "later",
    ],
  );
  assert.equal(items[1][2], ' aria-current="step"');
  // A step that can be confirmed now can be chosen; the others are plain text.
  assert.equal(
    items[1][3],
    '<label><input type="radio" name="step" value="first" checked> First annotations</label>',
  );
  assert.equal(
    items[2][3],
    '<label><input type="radio" name="step" value="check" > Check with a vision model</label>',
  );
  assert.equal(items[3][3], "<span>Review by people</span>");
  assert.equal(items[0][3], "<span>Start</span>");
  assert.ok(
    html.includes('<p class="label-step-sentence">5 cases wait &lt;b&gt;</p>'),
  );
  assert.ok(html.includes("Training is running."));
  assert.ok(!html.includes("<img") && html.includes("&lt;img"));
  // People review: that step is marked and nothing is chosen.
  const waiting = stepsView(status({ step: "review" }), undefined);
  assert.ok(
    waiting.includes(
      '<li class="current" aria-current="step"><span>Review by people</span></li>',
    ),
  );
  assert.ok(!waiting.includes(" checked>"));
});

test("Start shows the confirmed choices at a glance and keeps training details collapsed", () => {
  const summary = planView(
    preview({
      action: "start",
      sentence: "Long description of the run.",
      model: "Spleen local model 2",
      held_out: 7,
      start: {
        recipe: "U-Net",
        groups: 32,
        min_held_out: 5,
        batch_size: 10,
        train_at: 10,
        auto_accept: true,
        continues: true,
        training:
          "50 epochs of 100 steps on crops of 96 voxels, resampled to 2 mm",
        approved_vision: { name: "Vision <b>", host: "vision.test" },
      },
    }),
  );
  assert.ok(summary.includes("Spleen local model 2"));
  assert.ok(summary.includes("Up to 10 cases"));
  assert.ok(summary.includes("7 of 32 patient groups"));
  assert.ok(summary.includes("10 accepted groups"));
  assert.ok(summary.includes("Auto-accept eligible training cases"));
  assert.ok(summary.includes("Vision &lt;b&gt; · vision.test"));
  assert.ok(!summary.includes("Long description"));
  assert.match(
    summary,
    /<details><summary>Training details<\/summary>.*50 epochs/,
  );
});

test("a step that sends nothing asks for no approval", () => {
  const html = planView(preview());
  assert.ok(html.includes("<strong>5 cases · 2 held out</strong>"));
  assert.ok(html.includes("<p>VISTA3D annotates 5 cases on this server.</p>"));
  assert.ok(html.includes("<p>Nothing leaves this server.</p>"));
  assert.ok(!html.includes('name="remote"'));
  // Training counts the cases it trains on; its held-out cases are not among them.
  const training = planView(preview({ action: "train", cases: 14, held_out: 4 }));
  assert.ok(training.includes("<strong>14 training cases · 4 held out</strong>"));
  // A step without cases is named by what it does.
  const start = planView(
    preview({ action: "start", cases: 0, held_out: 2, sentence: "Creates it." }),
  );
  assert.ok(start.includes("<strong>Start New label</strong>"));
  // A step that cannot run says why, and nothing else.
  const blocked = planView(
    preview({ action: "train", blocker: `Too few ${hostile}` }),
  );
  assert.equal(
    blocked,
    '<strong>Start training</strong><p class="label-blocker">Too few &lt;img src=x onerror=&quot;alert(1)&quot;&gt;</p>',
  );
  // What the server says is text: its sentences carry names that people chose.
  const named = planView(
    preview({
      sentence: `Annotates ${hostile}`,
      leaves: `Sent to ${hostile}`,
      notes: [`Left out: ${hostile}`],
      accepts: `Turned on by ${hostile}`,
    }),
  );
  assert.ok(!named.includes("<img"));
  assert.equal(named.split("&lt;img src=x").length, 5);
});

test("a hosted first annotation states what leaves and the local model's terms", () => {
  const html = planView(
    preview({
      route: "override",
      remote: true,
      images: 38,
      cases: 2,
      held_out: 0,
      destinations: ["vision.test"],
      model: "MedSAM2",
      sentence:
        'Astra finds "Spleen" on a few slices of 2 cases and MedSAM2 draws the masks on this server.',
      leaves:
        "Up to 38 images of 2 cases are sent to Astra at vision.test, with the name and guide note of the label.",
      notes: ["Left out: 6 submitted."],
      first: located,
    }),
  );
  assert.ok(html.includes("<strong>2 cases · up to 38 images</strong>"));
  assert.ok(
    html.includes(
      "Up to 38 images of 2 cases are sent to Astra at vision.test, with the name and guide note of the label.",
    ),
  );
  const terms = html.match(/<p>MedSAM2 runs on this server\. (.*?)<\/p>/)[1];
  // The same link and the same sentence as in the model's window on the Models page.
  const models = {
    models: [
      {
        id: "medsam2",
        name: "MedSAM2",
        provider: "medsam2",
        preset: "medsam2",
        read_only: true,
        label_ids: [],
        config: {},
        interaction: { volume_only: true, output_scopes: ["full"] },
      },
    ],
    project: { labels: [] },
    recipes: [],
    learners: [],
    context: {},
    evaluations: [],
    jobs: [],
  };
  assert.ok(
    modelWindow(models, modelFamily(models, "medsam2"), false).body.includes(terms),
    terms,
  );
  assert.match(terms, /research and education only/);
  assert.ok(html.includes("<small>Left out: 6 submitted.</small>"));
  assert.ok(
    html.includes(
      '<label class="warning"><input type="checkbox" name="remote" required> I approve sending images to Astra &lt;b&gt;. Charges may apply.</label>',
    ),
  );
  // A local model without stated terms gets no sentence of another model's.
  const other = planView(
    preview({
      remote: true,
      first: { ...located, segmenter: "Other", segmenter_provider: "other" },
    }),
  );
  assert.ok(other.includes("<p>Other runs on this server.</p>"));
});

test("a check states its images, both models and what auto-accept would do", () => {
  const accepts =
    "Auto-accept has been on since 23 December 2030 (UTC), turned on by owner. Training cases whose every checked slice passes are accepted <b>.";
  const html = planView(
    preview({
      action: "check",
      remote: true,
      images: 48,
      cases: 4,
      held_out: 2,
      destinations: ["vision.test"],
      model: "Astra <b>",
      sentence: "Astra looks at 32 slices of 4 generated masks.",
      leaves: "Up to 48 images of 4 cases are sent to Astra at vision.test.",
      check: checking,
      accepts,
    }),
    pageState().models,
  );
  assert.ok(
    html.includes("<strong>4 cases · 32 slices · up to 48 images</strong>"),
  );
  assert.ok(html.includes("Astra looks at 32 slices of 4 generated masks."));
  assert.match(
    html,
    /<p>MedSAM2 runs on this server\. <a href="https:\/\/huggingface\.co\/wanglab\/MedSAM2\//,
  );
  assert.ok(
    html.includes(
      '<p class="warning label-accepts">Auto-accept has been on since 23 December 2030 (UTC), turned on by owner. Training cases whose every checked slice passes are accepted &lt;b&gt;.</p>',
    ),
  );
  assert.ok(
    html.includes("I approve sending images to Astra &lt;b&gt;. Charges may apply."),
  );
  // Advice only: no local model is named, and nothing is said about accepting.
  const advice = planView(
    preview({
      action: "check",
      remote: true,
      images: 12,
      cases: 4,
      check: { ...checking, corrector: null, corrector_id: null, slices: 12 },
    }),
  );
  assert.ok(!advice.includes("runs on this server"));
  assert.ok(!advice.includes("label-accepts"));
});

test("the record states what left, what each case cost and how each version scored", () => {
  const data = record();
  assert.equal(
    recordSummary(data),
    "70 images sent · 3 accepted cases, 1 without a person · 1 version",
  );
  assert.equal(
    recordSummary(record({ images_sent: 1, auto_accepted: 0, versions: [] })),
    "1 image sent · 3 accepted cases · 0 versions",
  );
  const html = recordView(data);
  assert.ok(
    html.includes(
      "<tr><td>Check</td><td>Astra &lt;b&gt;</td><td>vision.test</td><td>48</td></tr>",
    ),
  );
  assert.ok(
    html.includes(
      "<tr><td>Finding the label</td><td>Astra &lt;b&gt;</td><td>vision.test</td><td>22</td></tr>",
    ),
  );
  // An automatic decision says so, with its day as the server states days, and its
  // correction time is not measured.
  assert.ok(
    html.includes(
      "<tr><td>scan &lt;i&gt;<small>Accepted by New label, under the auto-accept setting of owner &lt;b&gt;</small></td><td>2 January 2030 (UTC)</td><td>not measured</td><td>not measured</td></tr>",
    ),
  );
  assert.ok(
    html.includes(
      "<tr><td>scan-b · held out</td><td>3 January 2030 (UTC)</td><td>1 min 35 s</td><td>4</td></tr>",
    ),
  );
  // No edits is a measurement; no report is not.
  assert.ok(html.includes("<td>40 s</td><td>0</td></tr>"));
  assert.ok(
    html.includes(
      "<td>Spleen local model &lt;b&gt;</td><td>4 patient groups</td><td>Dice 0.900 on 2 held-out cases, when it was trained<br>Dice 0.912 on 2 held-out cases in 2 patient groups, compared on 5 January 2030 (UTC) · VISTA3D &lt;b&gt; 0.857 · needed 0.85</td>",
    ),
  );
  assert.ok(!html.includes("<b>") && !html.includes("<i>"));
  // A new label is compared with how close its first annotations were.
  const fresh = record();
  Object.assign(fresh.versions[0].scores[1], {
    baseline: null,
    baseline_dice: null,
    first_dice: 0.71,
    first_cases: 4,
  });
  assert.ok(
    recordView(fresh).includes("first annotations 0.710 on 4 cases · needed 0.85"),
  );
  // A pooled Dice can hide a case: the line names the held-out case that scored lowest.
  Object.assign(fresh.versions[0].scores[1], {
    lowest_case: "scan <b>",
    lowest_dice: 0.0042,
  });
  assert.ok(
    recordView(fresh).includes(
      "needed 0.85 · lowest case scan &lt;b&gt; 0.004</td>",
    ),
  );
  // Beside it, the Dice that every case needed, where the comparison kept it. A floor
  // of 0 was no part of the rule and is not shown as one.
  fresh.versions[0].scores[1].case_floor = 0.7;
  assert.ok(
    recordView(fresh).includes(
      "needed 0.85 · lowest case scan &lt;b&gt; 0.004, needed 0.70</td>",
    ),
  );
  fresh.versions[0].scores[1].case_floor = 0;
  assert.ok(
    recordView(fresh).includes("lowest case scan &lt;b&gt; 0.004</td>"),
  );
  // A stored comparison that scored masks which began as the label's own model's says
  // how many of its cases the score leaves out.
  fresh.versions[0].scores[1].own_cases = 3;
  assert.ok(
    recordView(fresh).includes(
      "needed 0.85 · 3 other cases not scored, begun by the model · lowest case",
    ),
  );
  fresh.versions[0].scores[1].own_cases = 0;
  assert.ok(!recordView(fresh).includes("begun by the model"));
  // A version that an earlier release of New label made the default says when, in
  // place of what, and that the previous default was restored, when either happened.
  // It is kept as what happened: the record does not say which model is used now.
  const undone = record();
  undone.versions[0].made_default = [
    { at: "2030-01-05T23:30:00Z", replaced: "VISTA3D <b>", restored: true },
    { at: "2030-01-07T00:00:00Z", replaced: null, restored: false },
  ];
  assert.ok(
    recordView(undone).includes(
      "<td>Spleen local model &lt;b&gt;<small>Made the default on 5 January 2030 (UTC), in place of VISTA3D &lt;b&gt;. The previous default was restored.</small><small>Made the default on 7 January 2030 (UTC).</small></td>",
    ),
  );
  assert.ok(!recordView(record()).includes("Made the default"));
  // Versions that share a name are told apart by their number, as on the Models page.
  const [once] = record().versions;
  const numbered = recordView(
    record({
      versions: [
        { ...once, number: 1 },
        { ...once, number: 2 },
      ],
    }),
  );
  assert.ok(numbered.includes("<td>Spleen local model &lt;b&gt; · v1</td>"));
  assert.ok(!numbered.includes("· default"));
  assert.ok(numbered.includes("<td>Spleen local model &lt;b&gt; · v2</td>"));
  // A compared model whose own masks were accepted for the held-out cases has no score
  // of its own, and where only some were its own its score is of the others.
  const beside = (changes) =>
    recordView(
      record({
        versions: [
          {
            ...once,
            scores: [{ ...once.scores[1], cases: 9, groups: 9, ...changes }],
          },
        ],
      }),
    );
  assert.ok(
    beside({ baseline_dice: null, baseline_own: 9 }).includes(
      "compared on 5 January 2030 (UTC) · VISTA3D &lt;b&gt; not scored: the accepted masks of these cases began as its own · needed 0.85",
    ),
  );
  assert.ok(
    beside({ baseline_dice: null, baseline_own: 7 }).includes(
      "VISTA3D &lt;b&gt; not scored: the accepted masks of 7 of these cases began as its own, and the others are too few to score it on · needed 0.85",
    ),
  );
  assert.ok(
    beside({ baseline_dice: 0.94, baseline_cases: 6, compared_dice: 0.951, baseline_own: 3 }).includes(
      "VISTA3D &lt;b&gt; 0.940 against 0.951 on the 6 cases whose accepted masks did not begin as its own · needed 0.85",
    ),
  );
  assert.deepEqual(compared(once.scores[1]), {
    name: "VISTA3D <b>",
    value: "0.857",
    against: null,
    where: "on the same cases",
  });
  assert.equal(compared({ baseline: null }), null);
  assert.equal(
    compared({ baseline: "A", baseline_dice: 0.9, baseline_cases: 1, compared_dice: 0.8 }).where,
    "on the 1 case whose accepted mask did not begin as its own",
  );
  const empty = recordView(
    record({ sent: [], corrections: [], versions: [], images_sent: 0 }),
  );
  assert.ok(
    empty.includes("No image of this label was sent to a hosted model."),
  );
  assert.ok(empty.includes("No case of this label is accepted yet."));
  assert.ok(empty.includes("No version is trained yet."));
});

test("the settings show auto-accept with its confirmation and what is fixed", () => {
  const html = settingsView(status({ learner: null }));
  for (const name of [
    "batch_size",
    "train_at",
    "retrain_growth_percent",
    "held_out_percent",
    "min_held_out",
    "dice_floor",
    "case_floor",
    "recipe",
    "modality",
    "check_slices",
    "correct_flagged",
    "auto_accept",
    "confirm_auto_accept",
    "save_settings",
  ])
    assert.ok(html.includes(`name="${name}"`), name);
  assert.ok(!html.includes("disabled"));
  assert.ok(html.includes(`Off. ${autoAcceptNote}`));
  assert.match(autoAcceptNote, /submitted and accepted without a person/);
  assert.match(
    autoAcceptNote,
    /Held-out and evaluation-only cases always wait for a person/,
  );
  assert.match(autoAcceptNote, /most often at the first and last slices/);
  assert.ok(html.includes('name="correct_flagged" checked>'));
  // The floor for each held-out case stands next to the floor for the pooled Dice.
  assert.match(
    html,
    /<span>Dice asked of a local model<\/span><input type="number" name="dice_floor" value="0\.85" min="0" max="1" step="0\.01" ><\/label>\s*<label><span>Dice every held-out case needs<\/span><input type="number" name="case_floor" value="0\.7" min="0" max="1" step="0\.01" ><\/label>/,
  );
  // With a training setup the recipe and the held-out share are fixed.
  const fixed = settingsView(status());
  assert.match(fixed, /name="held_out_percent"[^>]* disabled>/);
  assert.match(fixed, /<select name="recipe" disabled>/);
  assert.match(fixed, /<select name="modality" disabled>/);
  assert.ok(
    fixed.includes(
      "The recipe and the held-out share are fixed while the training setup exists.",
    ),
  );
  assert.doesNotMatch(fixed, /name="train_at"[^>]* disabled>/);
  // On: who turned it on and when, and nothing more to confirm.
  const on = settingsView(
    status({
      auto_accept_by: hostile,
      settings: settings({
        auto_accept: true,
        auto_accept_by: "u",
        auto_accept_at: "2030-01-02T23:30:00Z",
      }),
    }),
  );
  assert.ok(
    on.includes("On since 2 January 2030 (UTC), turned on by &lt;img src=x"),
  );
  assert.ok(on.includes('name="auto_accept" checked>'));
  assert.ok(!on.includes("confirm_auto_accept") && !on.includes("<img"));
});

test("the dialog previews the proposed step and runs only what was previewed", async () => {
  const state = pageState();
  const { answers } = answering();
  const page = dialogFor(state, answers);
  await labelAgent(page.ui, { target: "spleen" });
  await page.settle();
  assert.equal(page.opened[0].title, "New label");
  // Labels are text, and Background is no label to work on.
  assert.ok(page.opened[0].html.includes("Lesion &lt;i&gt;"));
  assert.ok(!page.opened[0].html.includes("Background"));
  assert.equal(page.controls.label.value, "1");
  assert.deepEqual(
    page.calls.map((call) => [call.method, call.path]),
    [
      ["GET", base],
      ["POST", base + "/preview"],
      ["GET", base + "/record"],
    ],
  );
  assert.deepEqual(page.sent("/preview")[0].body, { action: "first" });
  assert.ok(page.holders["[data-route]"].innerHTML.includes("VISTA3D supports"));
  assert.ok(page.summary.innerHTML.includes("5 cases · 2 held out"));
  // A manager confirms each step of this label: nothing goes on under anyone.
  assert.ok(!page.summary.innerHTML.includes("label-since"));
  assert.equal(page.submit.textContent, "Make first annotations");
  assert.equal(page.submit.disabled, false);
  assert.equal(
    page.holders["[data-record-summary]"].textContent,
    "Record · 70 images sent · 3 accepted cases, 1 without a person · 1 version",
  );
  // A number of cases is part of the request and of the preview.
  await page.input("limit", { value: "2" });
  assert.deepEqual(page.sent("/preview").at(-1).body, {
    action: "first",
    limit: 2,
  });
  const close = await page.run();
  const [run] = page.sent("/run");
  assert.equal(run.method, "POST");
  assert.deepEqual(run.body, {
    request: { action: "first", limit: 2 },
    fingerprint: "f".repeat(64),
    project_version: 7,
    allow_remote: false,
  });
  assert.match(run.headers["Idempotency-Key"], /^[0-9a-f]{32}$/);
  // Masks appear in My Work, and the job is followed.
  await page.settle();
  assert.equal(state.page, "work");
  assert.deepEqual(page.calls.at(-1), { watched: "job-1", project: "p" });
  assert.equal(typeof close, "function");
  // The same confirmation again is the same request, key included.
  await page.run();
  assert.deepEqual(page.sent("/run")[1].headers, run.headers);
  assert.deepEqual(page.sent("/run")[1].body, run.body);
});

test("a changed choice is never run with an earlier preview", async () => {
  const { answers, served } = answering();
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  // The number changes and the run is asked for before the new preview arrived.
  page.controls.limit.value = "3";
  await assert.rejects(page.run(), {
    message: "Wait for the updated preview before confirming.",
  });
  assert.equal(page.sent("/run").length, 0);
  // An answer that a newer preview overtook is neither shown nor confirmed.
  let late;
  const first = served.preview;
  served.preview = () => new Promise((resolve) => (late = resolve));
  page.form.listeners.input({ target: page.controls.limit });
  await page.settle();
  served.preview = preview({ sentence: "The newer plan.", cases: 3 });
  page.controls.limit.value = "4";
  page.form.listeners.input({ target: page.controls.limit });
  await page.settle();
  late({ ...first, sentence: "The older plan." });
  await page.settle();
  assert.ok(page.summary.innerHTML.includes("The newer plan."));
  assert.ok(!page.summary.innerHTML.includes("The older plan."));
  await page.run();
  assert.deepEqual(page.sent("/run").at(-1).body.request, {
    action: "first",
    limit: 4,
  });
  // A one-time batch override stays with First annotations. The check gets its
  // own preview, its own key and its own default number of cases.
  await page.input("step", "check");
  // With a step chosen the right shows its plan, and the sentence stays under the steps.
  assert.equal(page.form.querySelector(".label-step-sentence").hidden, false);
  assert.deepEqual(page.sent("/preview").at(-1).body, {
    action: "check",
  });
  // A number out of range is not sent.
  page.form.valid = false;
  await page.input("limit", { value: "500" });
  assert.equal(page.summary.textContent, "Choose between 1 and 100 cases.");
  assert.equal(page.submit.disabled, true);
});

test("sending images needs the approval that the preview asks for", async () => {
  const hosted = preview({
    action: "check",
    remote: true,
    images: 48,
    cases: 4,
    check: checking,
  });
  const { answers } = answering({
    status: status({
      step: "check",
      steps: [step("first", true), step("check", true, true)],
    }),
    preview: hosted,
    run: { action: "check", job_id: "job-2" },
  });
  const state = pageState();
  const page = dialogFor(state, answers);
  await labelAgent(page.ui, { label_id: 1 });
  await page.settle();
  assert.deepEqual(page.sent("/preview")[0].body, { action: "check" });
  assert.equal(page.submit.textContent, "Check and correct masks");
  assert.ok(page.summary.innerHTML.includes('name="remote" required'));
  await page.run(["remote"]);
  assert.equal(page.sent("/run")[0].body.allow_remote, true);
  assert.equal(state.page, "work");
  // Without the tick the request says so, and the server refuses it.
  await page.run();
  assert.equal(page.sent("/run")[1].body.allow_remote, false);
});

test("a step without a job shows where the label stands next", async () => {
  const { answers, served } = answering({
    status: status({
      learner: null,
      step: "start",
      steps: [step("start", true, true)],
    }),
    preview: preview({ action: "start", cases: 0 }),
    run: { action: "start", job_id: null, learner_id: "learner" },
  });
  const state = pageState();
  const page = dialogFor(state, answers);
  await labelAgent(page.ui, { label_id: 1 });
  await page.settle();
  assert.equal(page.submit.textContent, "Start New label");
  // Before Start the count is the saved default for the whole run.
  assert.equal(page.controls.save_settings, undefined);
  assert.doesNotMatch(page.holders["[data-settings]"].innerHTML, /Save settings/);
  assert.equal(page.controls.batch_size.value, "5");
  await page.input("batch_size", { value: "10" });
  await page.input("train_at", { value: "12" });
  await page.input("continues", { checked: false });
  await page.input("treat_as_new", { checked: true });
  const request = {
    action: "start",
    start_settings: {
      base_version: 3,
      batch_size: 10,
      train_at: 12,
      continues: false,
      treat_as_new: true,
    },
  };
  assert.deepEqual(page.sent("/preview").at(-1).body, request);
  const next = await page.run();
  assert.deepEqual(page.sent("/run")[0].body.request, request);
  assert.equal(page.sent("/settings").length, 0);
  assert.equal(state.page, "overview");
  assert.ok(!page.calls.some((call) => call.watched));
  served.status = status();
  served.preview = preview();
  await next();
  await page.settle();
  assert.equal(page.opened.length, 2);
  assert.equal(page.submit.textContent, "Make first annotations");
  // Training and comparisons are followed under Activity.
  served.run = { action: "train", job_id: "job-3" };
  await page.run();
  assert.equal(state.page, "activity");
});

test("with nothing to confirm the button closes the dialog", async () => {
  const { answers } = answering({
    status: status({
      step: "review",
      sentence: "4 generated masks wait for a person.",
      steps: [step("first", false), step("check", false)],
    }),
  });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  assert.equal(page.sent("/preview").length, 0);
  assert.equal(
    page.summary.innerHTML,
    "<p>4 generated masks wait for a person.</p>",
  );
  // The sentence is said once: its copy under the steps is hidden while it is shown here.
  assert.equal(page.form.querySelector(".label-step-sentence").hidden, true);
  assert.equal(page.submit.textContent, "Close");
  assert.equal(page.submit.disabled, false);
  assert.equal(await page.run(), undefined);
  assert.equal(page.sent("/run").length, 0);
  // A project that New label cannot work on says why and offers no step.
  const { answers: refusing } = answering({
    status: status({
      step: "unsupported",
      refusal: "Import volumes before starting New label.",
      steps: [],
    }),
  });
  const refused = dialogFor(pageState(), refusing);
  await labelAgent(refused.ui);
  await refused.settle();
  assert.equal(
    refused.summary.innerHTML,
    "<p>Import volumes before starting New label.</p>",
  );
  assert.equal(refused.holders["[data-steps]"].innerHTML, "");
});

test("a step that cannot run is not offered for confirmation", async () => {
  const { answers } = answering({
    preview: preview({ blocker: "No hosted vision model is set up." }),
  });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  assert.ok(page.summary.innerHTML.includes("No hosted vision model is set up."));
  assert.equal(page.submit.disabled, true);
});

test("the switch saves the route against the settings that were shown", async () => {
  const { answers, served } = answering();
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  served.status = status({
    route: "override",
    override: true,
    settings: settings({ treat_as_new: true, version: 4 }),
  });
  await page.input("treat_as_new", { checked: true });
  const [save] = page.sent("/settings");
  assert.equal(save.method, "PUT");
  assert.deepEqual(save.body, { base_version: 3, treat_as_new: true });
  // The dialog then shows the label by its new route.
  assert.ok(
    page.holders["[data-route]"].innerHTML.includes(
      "In force: VISTA3D is left out for this label.",
    ),
  );
  assert.equal(page.sent("", "GET").filter((c) => c.path === base).length, 2);
  // A refused save is said, and the switch shows what is saved.
  served.saved = new Error("These settings changed. Reload them before saving.");
  await page.input("treat_as_new", { checked: false });
  assert.equal(page.controls.treat_as_new.checked, true);
  assert.equal(
    page.holders["[data-settings-status]"].textContent,
    "These settings changed. Reload them before saving.",
  );
});

test("settings are saved as changes, and auto-accept only with its confirmation", async () => {
  const { answers, served } = answering({ status: status({ learner: null }) });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  // Nothing changed: only the version that was shown is sent.
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings")[0].body, { base_version: 3 });
  page.controls.train_at.value = "4";
  page.controls.batch_size.value = "10";
  page.controls.dice_floor.value = "0.9";
  page.controls.case_floor.value = "0.6";
  page.controls.recipe.value = "nnunet-v2";
  page.controls.modality.value = "CT";
  page.controls.check_slices.value = "every";
  page.controls.correct_flagged.checked = false;
  page.controls.auto_accept.checked = true;
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings")[1].body, {
    base_version: 3,
    train_at: 4,
    batch_size: 10,
    dice_floor: 0.9,
    case_floor: 0.6,
    recipe: "nnunet-v2",
    modality: "CT",
    check_slices: "every",
    correct_flagged: false,
    auto_accept: true,
    // Not ticked: the server refuses, and the page never ticks it for the person.
    confirm_auto_accept: false,
  });
  page.controls.auto_accept.checked = true;
  page.controls.confirm_auto_accept.checked = true;
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings")[2].body, {
    base_version: 3,
    auto_accept: true,
    confirm_auto_accept: true,
  });
  // 0 leaves the floor for each case out of the rule, and is sent as a value. A field
  // that was emptied is not: it keeps what is saved and switches no floor off.
  page.controls.auto_accept.checked = false;
  page.controls.case_floor.value = "0";
  page.controls.dice_floor.value = "";
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings").at(-1).body, {
    base_version: 3,
    case_floor: 0,
  });
  page.controls.case_floor.value = " ";
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings").at(-1).body, { base_version: 3 });
  // What a training setup was created with is not sent again.
  served.status = status();
  await page.input("label", { value: "1" });
  page.controls.held_out_percent.value = "30";
  page.controls.recipe.value = "nnunet-v2";
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings").at(-1).body, { base_version: 3 });
});

test("the dialog offers no step that chooses a model, and nothing to restore", async () => {
  // The way of a label ends with the comparison.
  const html = stepsView(status(), "first");
  assert.ok(html.includes("Compare on held-out cases"));
  for (const gone of ["Make it the default", "Annotate the rest", "Restore"])
    assert.ok(!html.includes(gone), gone);
  // A status that still carries a default to restore, as an earlier server sent it,
  // offers nothing: the dialog has no place for it.
  const { answers } = answering({
    status: status({
      restore: { promotion_id: "promotion-1", sentence: "It has been the default." },
    }),
    preview: preview(),
  });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui, { label_id: 1, restore: true });
  await page.settle();
  assert.ok(!page.opened[0].html.includes("data-default"));
  assert.ok(!page.holders["[data-steps]"].innerHTML.includes("Restore"));
  assert.deepEqual(page.sent("/preview")[0].body, { action: "first" });
});

// What the server answers when what was shown is behind it.
const conflict = (message) => Object.assign(new Error(message), { status: 409 });

test("a finished step says so, in words a screen reader reads too", () => {
  const html = stepsView(
    status({ step: "review", done: ["start", "first"] }),
    undefined,
  );
  const items = [...html.matchAll(/<li class="([a-z ]+)"([^>]*)>(.*?)<\/li>/g)];
  assert.deepEqual(
    items.map((item) => item[1]),
    [
      "later done",
      "available done",
      "available",
      "current",
      "later",
      "later",
    ],
  );
  const mark =
    '<small class="label-step-done"><span aria-hidden="true">✓</span> done</small>';
  assert.equal(items[0][3], `<span>Start${mark}</span>`);
  // For a step that can still be chosen the word is part of the name of its control.
  assert.equal(
    items[1][3],
    `<label><input type="radio" name="step" value="first" > First annotations${mark}</label>`,
  );
  assert.ok(!items[2][3].includes("done") && !items[3][3].includes("done"));
  // The mark is drawn, and only the word is read.
  assert.match(
    source("overview.css"),
    /\.label-steps li\.done \{[^}]*border-left-color: var\(--green\)/,
  );
});

test("masks that wait for a person have a way to them", async () => {
  const waiting = {
    generated: { total: 4, held_out: 2 },
    submitted: { total: 1, held_out: 1 },
  };
  assert.equal(
    reviewView(status({ step: "review", cases: waiting })),
    '<p class="label-review"><button type="button" class="link-button" name="open_work" data-page="work">Open My Work</button><button type="button" class="link-button" name="open_reviews" data-page="review" data-review-filter="pending">Open Reviews</button></p>',
  );
  // Only where something waits: generated masks in My Work, submitted cases in Reviews.
  const only = reviewView(
    status({
      step: "review",
      cases: { ...waiting, submitted: { total: 0, held_out: 0 } },
    }),
  );
  assert.ok(only.includes("Open My Work") && !only.includes("Open Reviews"));
  assert.equal(
    reviewView(
      status({
        step: "review",
        cases: {
          generated: { total: 0, held_out: 0 },
          submitted: { total: 0, held_out: 0 },
        },
      }),
    ),
    "",
  );
  assert.equal(reviewView(status({ step: "review" })), "");
  // While New label proposes a step of its own, that step is what the dialog offers.
  assert.equal(reviewView(status({ step: "check", cases: waiting })), "");
  const { answers } = answering({
    status: status({
      step: "review",
      sentence: "4 generated masks and 1 submitted case wait for a person.",
      steps: [step("first", false)],
      cases: waiting,
      notes: [
        "Held-out cases that wait for a person: scan-01 under Generated masks in My Work.",
      ],
    }),
  });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  assert.ok(page.holders["[data-review]"].innerHTML.includes("Open My Work"));
  // The held-out cases that wait are named under the steps.
  assert.ok(
    page.holders["[data-steps]"].innerHTML.includes(
      "Held-out cases that wait for a person: scan-01 under Generated masks in My Work.",
    ),
  );
  // The button's page opens behind the dialog, so the dialog closes for it.
  assert.equal(page.dialog.closed, 0);
  await page.click("open_work");
  assert.equal(page.dialog.closed, 1);
  await page.click("open_reviews");
  assert.equal(page.dialog.closed, 2);
  assert.equal(page.sent("/run").length, 0);
});

test("a refused confirmation shows the plan as it is now, and the next one is of that", async () => {
  const refusal = "The plan changed. Review it and confirm again.";
  const { answers, served } = answering({ run: conflict(refusal) });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  await page.input("limit", { value: "2" });
  // Another manager changed something: what the server would do now is another plan.
  served.status = status({
    project_version: 8,
    sentence: "VISTA3D makes the first annotations of 3 cases on this server.",
  });
  served.preview = preview({
    fingerprint: "b".repeat(64),
    project_version: 8,
    sentence: "VISTA3D annotates 3 cases on this server.",
    cases: 3,
  });
  const reads = () => page.sent("", "GET").filter((c) => c.path === base).length;
  assert.equal(reads(), 1);
  await page.confirm();
  assert.equal(page.form.querySelector(".form-error").textContent, refusal);
  // The host has given the button back, and the plan that is shown is still the old
  // one: a confirmation before the new one arrived sends nothing.
  assert.equal(page.submit.disabled, false);
  await assert.rejects(page.run(), {
    message: "Wait for the updated preview before confirming.",
  });
  assert.equal(page.sent("/run").length, 1);
  await page.settle();
  // The dialog read where the label stands and previewed the same step again.
  assert.equal(reads(), 2);
  assert.deepEqual(page.sent("/preview").at(-1).body, {
    action: "first",
    limit: 2,
  });
  assert.ok(
    page.summary.innerHTML.includes("VISTA3D annotates 3 cases on this server."),
  );
  assert.equal(page.submit.disabled, false);
  // The refusal stays until the manager acts.
  assert.equal(page.form.querySelector(".form-error").textContent, refusal);
  served.run = { action: "first", job_id: "job-9" };
  await page.confirm();
  const [stale, current] = page.sent("/run");
  assert.deepEqual(
    [stale.body.fingerprint, stale.body.project_version],
    ["f".repeat(64), 7],
  );
  assert.deepEqual(current.body, {
    request: { action: "first", limit: 2 },
    fingerprint: "b".repeat(64),
    project_version: 8,
    allow_remote: false,
  });
  // A new preview is a new confirmation: its key is its own.
  assert.notEqual(
    current.headers["Idempotency-Key"],
    stale.headers["Idempotency-Key"],
  );
  assert.equal(page.form.querySelector(".form-error").textContent, "");
  // Choosing a step is an act too: what was refused before is no longer said.
  page.form.querySelector(".form-error").textContent = refusal;
  await page.input("step", "check");
  assert.equal(page.form.querySelector(".form-error").textContent, "");
  // A refusal for another reason leaves the dialog as it is.
  served.run = new Error("Confirm remote processing before sending images.");
  const before = reads();
  await page.confirm();
  await page.settle();
  assert.equal(reads(), before);
});

test("a save says that it saved, and a save that came too late reads the settings again", async () => {
  const { answers, served } = answering({ status: status({ learner: null }) });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  const said = () =>
    page.form.querySelector("[data-settings-status]").textContent;
  assert.equal(said(), "");
  page.controls.train_at.value = "4";
  served.status = status({
    learner: null,
    settings: settings({ train_at: 4, version: 4 }),
  });
  await page.click("save_settings");
  assert.equal(said(), "Settings saved.");
  assert.equal(page.controls.train_at.value, "4");
  // A setting that is edited afterwards is not saved yet.
  await page.input("train_at", { value: "6" });
  assert.equal(said(), "");
  // Another manager saved meanwhile: the save is refused, and the settings are shown
  // as they are saved now.
  served.saved = conflict("These settings changed. Reload them before saving.");
  served.status = status({
    learner: null,
    settings: settings({ train_at: 8, dice_floor: 0.9, version: 5 }),
  });
  const reads = () => page.sent("", "GET").filter((c) => c.path === base).length;
  const before = reads();
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings").at(-1).body, {
    base_version: 4,
    train_at: 6,
  });
  assert.equal(reads(), before + 1);
  assert.equal(
    said(),
    "These settings changed after they were shown here. They were read again, and your changes were not saved.",
  );
  assert.equal(page.controls.train_at.value, "8");
  assert.equal(page.controls.dice_floor.value, "0.9");
  // Said where it is seen, also when the switch above the closed settings was refused.
  assert.equal(page.form.querySelector(".label-settings").open, true);
  // The next save is against the version that is shown now.
  served.saved = settings({ train_at: 9, dice_floor: 0.9, version: 6 });
  page.controls.train_at.value = "9";
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings").at(-1).body, {
    base_version: 5,
    train_at: 9,
  });
  assert.equal(said(), "Settings saved.");
});

test("the dialog opens on the label it last showed in this browser session", async () => {
  const { answers } = answering();
  const kept = new Map();
  const state = pageState();
  const first = dialogFor(state, answers, kept);
  await labelAgent(first.ui);
  await first.settle();
  assert.equal(first.controls.label.value, "1");
  // Each label of the menu carries its color, which the dialog draws beside the menu;
  // one without a color carries none, and neither does the choice that adds a label.
  for (const option of [
    '<option value="1" data-color="#9d6ca2" selected>Spleen</option>',
    '<option value="2" data-color="">Lesion &lt;i&gt;</option>',
    '<option value="new" >Add a label…</option>',
  ])
    assert.ok(first.opened[0].html.includes(option), option);
  await first.input("label", { value: "2" });
  // Closed and opened again: the label that was shown last, not the first one.
  const again = dialogFor(state, answers, kept);
  await labelAgent(again.ui);
  await again.settle();
  assert.equal(again.controls.label.value, "2");
  assert.equal(again.calls[0].path, "/projects/p/labels/2/agent");
  // A label that is asked for is the one shown, and the one remembered next.
  const asked = dialogFor(state, answers, kept);
  await labelAgent(asked.ui, { target: "spleen" });
  await asked.settle();
  assert.equal(asked.controls.label.value, "1");
  const next = dialogFor(state, answers, kept);
  await labelAgent(next.ui);
  await next.settle();
  assert.equal(next.controls.label.value, "1");
  // Each project has its own, and a label that is gone is not opened.
  kept.set("new-label:p", "2");
  const other = pageState();
  other.project.id = "q";
  const elsewhere = dialogFor(other, answers, kept);
  await labelAgent(elsewhere.ui);
  await elsewhere.settle();
  assert.equal(elsewhere.controls.label.value, "1");
  kept.set("new-label:p", "9");
  const gone = dialogFor(state, answers, kept);
  await labelAgent(gone.ui);
  await gone.settle();
  assert.equal(gone.controls.label.value, "1");
  // A browser that keeps nothing opens the first label, as before.
  const closed = dialogFor(state, answers, kept);
  globalThis.sessionStorage = {
    getItem() {
      throw new Error("denied");
    },
    setItem() {
      throw new Error("denied");
    },
  };
  await labelAgent(closed.ui);
  await closed.settle();
  assert.equal(closed.controls.label.value, "1");
  assert.ok(closed.summary.innerHTML.includes("5 cases · 2 held out"));
});

test("another label is read afresh", async () => {
  const { answers } = answering();
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  const before = page.calls.length;
  await page.input("label", { value: "2" });
  const other = "/projects/p/labels/2/agent";
  assert.deepEqual(
    page.calls.slice(before).map((call) => [call.method, call.path]),
    [
      ["GET", other],
      ["POST", other + "/preview"],
      ["GET", other + "/record"],
    ],
  );
  await page.run();
  assert.equal(page.sent("/run")[0].path, other + "/run");
});

test("New label opens for managers only, from the page and from chat", async () => {
  const { answers } = answering();
  const page = dialogFor(pageState(), answers);
  // Chat names the label; the page opens the dialog on it.
  await agentAction("label", { task: "label", target: "lesion <I>" }, page.ui);
  await page.settle();
  assert.equal(page.controls.label.value, "2");
  assert.equal(page.calls[0].path, "/projects/p/labels/2/agent");
  // A name is compared as the server compares it.
  const spelled = dialogFor(pageState(), answers);
  await agentAction("label", { task: "label", target: " lesion  <I> " }, spelled.ui);
  assert.equal(spelled.controls.label.value, "2");
  // A name that is no label of the project is one to add, with its name filled in.
  const other = dialogFor(pageState(), answers);
  await agentAction("label", { task: "label", target: "pancreas" }, other.ui);
  await other.settle();
  assert.equal(other.controls.label.value, "new");
  assert.equal(other.controls.new_label.value, "pancreas");
  assert.equal(other.calls.length, 0);
  // Background is a label already and none to work on: the first label opens.
  const first = dialogFor(pageState(), answers);
  await agentAction("label", { task: "label", target: "background" }, first.ui);
  assert.equal(first.controls.label.value, "1");
  const member = dialogFor(pageState({ roles: ["annotator"] }), answers);
  await assert.rejects(agentAction("label", {}, member.ui), {
    message: "This action is unavailable for your project role.",
  });
  await assert.rejects(labelAgent(member.ui), {
    message: "This action is unavailable for your project role.",
  });
  assert.equal(member.opened.length, 0);
});

test("a project without a label is asked for the name of its first one", async () => {
  const state = pageState();
  state.project.labels = [{ id: 0, name: "Background" }];
  const saved = {
    id: "p",
    version: 8,
    labels: [
      { id: 0, name: "Background" },
      { id: 4, name: "Pancreas tail" },
    ],
  };
  const { answers, served } = answering({
    status: status({ step: "start", steps: [step("start", true, true)] }),
    preview: preview({ action: "start", cases: 0 }),
  });
  const page = dialogFor(state, (path, method, body) =>
    path === "/projects/p/labels" ? saved : answers(path, method, body),
  );
  await labelAgent(page.ui);
  await page.settle();
  // Nothing is read for a label that does not exist: the dialog asks for its name.
  assert.equal(page.calls.length, 0);
  assert.equal(page.controls.label.value, "new");
  assert.ok(page.opened[0].html.includes('<option value="new" selected>Add a label…</option>'));
  assert.equal(page.controls.new_label.value, "");
  assert.equal(page.summary.innerHTML, `<p>${addNote}</p>`);
  assert.equal(page.submit.textContent, "Add label");
  assert.equal(page.submit.disabled, false);
  for (const part of ["route", "steps", "limit"])
    assert.equal(page.holders[`[data-${part}]`].innerHTML, "");
  assert.equal(page.holders[".label-record"].hidden, true);
  assert.equal(page.holders[".label-settings"].hidden, true);
  // Without a name nothing is sent.
  await assert.rejects(page.run(), { message: "Name the label." });
  page.controls.new_label.value = "   ";
  await assert.rejects(page.run(), { message: "Name the label." });
  assert.equal(page.calls.length, 0);
  // The name goes to the project that this page shows, and to nothing else.
  page.controls.new_label.value = "  pancreas tail ";
  const next = await page.run();
  assert.deepEqual(page.calls, [
    {
      path: "/projects/p/labels",
      method: "POST",
      body: { name: "pancreas tail", base_version: 7 },
      headers: undefined,
    },
  ]);
  // The dialog opens again on the label that was added, as the page reloads the project.
  state.project = saved;
  await next();
  await page.settle();
  assert.equal(page.opened.length, 2);
  assert.equal(page.controls.label.value, "4");
  assert.equal(page.calls[1].path, "/projects/p/labels/4/agent");
  assert.equal(page.submit.textContent, "Start New label");
  assert.equal(served.status.step, "start");
});

test("a refused name stays in the dialog and adds nothing", async () => {
  const state = pageState();
  const refusal = new Error('"Spleen" is already a label of this project.');
  const page = dialogFor(state, () => refusal);
  await labelAgent(page.ui, { target: "SPLEEN_" });
  // The name matches a label as the server would match it, so that label opens.
  assert.equal(page.controls.label.value, "1");
  await page.input("label", { value: "new" });
  page.controls.new_label.value = "spleen";
  await assert.rejects(page.run(), { message: refusal.message });
  assert.equal(page.opened.length, 1);
  assert.equal(page.controls.new_label.value, "spleen");
  assert.equal(state.project.labels.length, 3);
});

test("adding a label is a choice in the list of labels", async () => {
  const { answers } = answering();
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  assert.equal(page.controls.label.value, "1");
  assert.ok(page.opened[0].html.includes('<option value="new" >Add a label…</option>'));
  assert.equal(page.holders["[data-add]"]?.innerHTML ?? "", "");
  const before = page.calls.length;
  await page.input("label", { value: "new" });
  // What was shown of the other label goes, and nothing is read or previewed.
  assert.equal(page.calls.length, before);
  assert.equal(page.holders["[data-add]"].innerHTML, addView());
  assert.equal(page.holders["[data-steps]"].innerHTML, "");
  assert.equal(page.holders["[data-route]"].innerHTML, "");
  assert.equal(page.submit.textContent, "Add label");
  assert.equal(page.summary.innerHTML, `<p>${addNote}</p>`);
  // A name that is being typed stays while the dialog is in this state.
  page.controls.new_label.value = "liv";
  await page.input("new_label", { value: "liver" });
  assert.equal(page.controls.new_label.value, "liver");
  assert.equal(page.calls.length, before);
  // Back on a label: the field goes and the label is read afresh.
  await page.input("label", { value: "2" });
  assert.equal(page.holders["[data-add]"].innerHTML, "");
  assert.equal(page.controls.new_label, undefined);
  assert.equal(page.holders[".label-record"].hidden, false);
  assert.deepEqual(
    page.calls.slice(before).map((call) => [call.method, call.path]),
    [
      ["GET", "/projects/p/labels/2/agent"],
      ["POST", "/projects/p/labels/2/agent/preview"],
      ["GET", "/projects/p/labels/2/agent/record"],
    ],
  );
  assert.equal(page.submit.textContent, "Make first annotations");
});

test("the dialog opens again on the label that was added, not on the first one", async () => {
  const state = pageState();
  const saved = {
    ...state.project,
    version: 8,
    labels: [...state.project.labels, { id: 5, name: "Liver" }],
  };
  const { answers } = answering();
  const page = dialogFor(state, (path, method, body) =>
    path === "/projects/p/labels" ? saved : answers(path, method, body),
  );
  await labelAgent(page.ui);
  await page.settle();
  await page.input("label", { value: "new" });
  page.controls.new_label.value = "liver";
  const next = await page.run();
  state.project = saved;
  await next();
  await page.settle();
  assert.equal(page.controls.label.value, "5");
  assert.equal(page.calls.at(-1).path, "/projects/p/labels/5/agent/record");
});

test("the name of a label to add is text", () => {
  const view = addView(hostile);
  assert.ok(!view.includes("<img"));
  assert.ok(view.includes("&lt;img"));
  assert.ok(view.includes('name="new_label"') && view.includes('maxlength="80"'));
});

test("the dialog says whether the label goes on by itself, under whom and since when", () => {
  // Before Start it is the setting, and it will go on under whoever confirms Start.
  const fresh = goingView(status({ learner: null }));
  assert.match(fresh, /role="switch" name="continues"[^>]* checked> Go on by itself/);
  // What the switch means now is its description, for a pointer and a screen reader.
  assert.ok(
    fresh.includes(
      '<span class="sr-only" id="label-going-state">On. After Start, New label goes on by itself.</span>',
    ),
  );
  assert.ok(fresh.includes('aria-describedby="label-going-state"'));
  assert.ok(fresh.includes('title="On. After Start, New label goes on by itself."'));
  assert.ok(fresh.includes("On. After Start, New label goes on by itself."));
  const declined = goingView(
    status({ learner: null, settings: settings({ continues: false }) }),
  );
  assert.ok(!declined.includes("checked"));
  assert.ok(declined.includes("Off. After Start, a manager confirms each step."));
  // Started and going on: the manager's name is text, and the moment is the server's.
  const on = goingView(status({ agent: onward() }));
  assert.ok(on.includes("checked"));
  assert.ok(
    on.includes(
      `<span class="sr-only" id="label-going-state">On since ${STARTED}, under owner &lt;b&gt;’s confirmation.</span>`,
    ),
  );
  // Started before New label went on by itself: the setting is on, and nobody turned
  // it on for this label, so it is off until a manager does.
  const before = goingView(status());
  assert.ok(!before.includes("checked"));
  assert.ok(
    before.includes(
      '<span class="sr-only" id="label-going-state">Off. A manager confirms each step.</span>',
    ),
  );
  // The account it went on under no longer manages the project: the server says so.
  const gone = goingView(
    status({
      settings: settings({ continues_by: "u1" }),
      agent: going({ next: "The account that New label went on under <b> left." }),
    }),
  );
  assert.ok(!gone.includes("checked"));
  assert.ok(gone.includes("The account that New label went on under &lt;b&gt; left."));
});

test("a label that goes on by itself stands where New label is with it", () => {
  const left = "The check with a vision model is left out.";
  const reviewing = stepsView(
    status({
      step: "check",
      sentence: "5 generated masks have had no check.",
      notes: [left],
      agent: onward({
        state: "review",
        step: "review",
        sentence: "5 generated masks wait for a person.",
      }),
    }),
  );
  // The step New label is at is the current one, and not the one that it leaves out.
  assert.ok(
    reviewing.includes(
      '<li class="current" aria-current="step"><span>Review by people</span></li>',
    ),
  );
  assert.ok(
    reviewing.includes(
      '<p class="label-step-sentence">5 generated masks wait for a person.</p>',
    ),
  );
  assert.ok(!reviewing.includes("have had no check"));
  assert.ok(reviewing.includes(`<p class="muted label-note">${left}</p>`));
  // Work under way is marked at its step, and its sentence is said once.
  const said = "Training of Spleen local model is queued or running.";
  const working = stepsView(
    status({
      working: [said],
      agent: onward({ step: "train", sentence: said, job: training }),
    }),
  );
  assert.ok(
    working.includes(
      '<li class="current working" aria-current="step"><span>Train a local model<small class="label-step-working">under way</small></span></li>',
    ),
  );
  assert.equal(working.split(said).length, 2);
  // Also for a label whose every step a manager confirms, which stands where it stood.
  const confirmed = stepsView(
    status({ working: [said], agent: going({ job: training }) }),
    "first",
  );
  assert.ok(confirmed.includes('<li class="later working"><span>Train a local model'));
  assert.match(confirmed, /<li class="current" aria-current="step"><label><input type="radio" name="step" value="first" checked>/);
  assert.ok(confirmed.includes(`<p class="muted label-note">${said}</p>`));
});

test("with no step chosen the dialog says what New label is doing", () => {
  const since = `Goes on by itself since ${STARTED}, under owner &lt;b&gt;’s confirmation.`;
  const working = idleView(
    status({
      agent: onward({
        step: "train",
        sentence: "Training of <i>Spleen</i> local model is queued or running.",
        job: training,
      }),
    }),
  );
  assert.ok(working.startsWith("<strong>Working</strong>"));
  assert.ok(working.includes("Training of &lt;i&gt;Spleen&lt;/i&gt; local model"));
  assert.ok(
    working.includes(
      `<progress value="0.42" max="1" aria-label="Spleen: ${jobName("train")}"></progress><small>${jobName("train")} · 42% · Epoch 21 of 50 &lt;b&gt;</small>`,
    ),
  );
  // A step can still be confirmed by hand where one is available.
  assert.ok(
    working.includes(
      `<small>${since} You can still choose a step at the left and confirm it yourself.</small>`,
    ),
  );
  const none = idleView(
    status({ steps: [step("first", false)], agent: onward({ job: training }) }),
  );
  assert.ok(none.includes(`<small>${since}</small>`));
  // The step it is about to take is named until its work is under way.
  const about = idleView(
    status({ agent: onward({ step: "train", takes: "train", sentence: "10 patient groups are accepted." }) }),
  );
  assert.ok(
    about.includes(
      '<p class="label-takes">New label takes this step itself in a moment: Train a local model.</p>',
    ),
  );
  assert.ok(!working.includes("label-takes"));
  // While people review it says what the review leads to.
  const reviewing = idleView(
    status({
      agent: onward({
        state: "review",
        step: "review",
        sentence: "5 generated masks wait for a person.",
        next: "New label goes on by itself when they are reviewed. 4 of 10 patient groups are accepted.",
      }),
    }),
  );
  assert.ok(reviewing.startsWith("<strong>Waiting for review</strong>"));
  assert.ok(
    reviewing.includes(
      "<p>New label goes on by itself when they are reviewed. 4 of 10 patient groups are accepted.</p>",
    ),
  );
  // At the end: the model, where it is found and how it stands.
  const listed = "Spleen local model is trained and listed under Models.";
  const scored =
    "Spleen local model scored 0.910 on 5 held-out patient groups, which meets what this run asks of a local model (0.850, every case 0.700). Choose it wherever a model is chosen.";
  const compared = { model_id: "v1", name: "Spleen local model", dice: 0.91, passes: true, sentence: scored };
  const waiting = idleView(
    status({
      candidate: compared,
      agent: onward({
        state: "review",
        step: "review",
        sentence: "4 cases wait for review.",
        standing: `${listed} ${scored}`,
      }),
    }),
  );
  assert.ok(waiting.includes(`<p class="label-standing">${listed} ${scored}</p>`));
  // A label that waits for nothing says how its version scored in its sentence, so
  // the line under it adds only where the version is found.
  const done = idleView(
    status({
      candidate: compared,
      agent: onward({
        state: "done",
        step: "done",
        sentence: `${scored} Nothing waits for "Spleen". Import more volumes to go on.`,
        standing: `${listed} ${scored}`,
      }),
    }),
  );
  assert.ok(done.startsWith("<strong>Done</strong>"));
  assert.ok(done.includes(`<p>${scored} Nothing waits for &quot;Spleen&quot;. Import more volumes to go on.</p>`));
  assert.ok(done.includes(`<p class="label-standing">${listed}</p>`));
  assert.equal(done.split("scored 0.910").length, 2);
  for (const [state, word] of [
    ["people", "Waiting for people"],
    ["manager", "Waiting for a manager"],
    ["stopped", "Stopped"],
  ])
    assert.ok(
      idleView(status({ agent: onward({ state }) })).startsWith(
        `<strong>${word}</strong>`,
      ),
    );
  // A label whose every step a manager confirms says where it stands, with its work.
  assert.equal(
    idleView(status({ step: "review", sentence: "4 masks <b> wait." })),
    "<p>4 masks &lt;b&gt; wait.</p>",
  );
  assert.ok(
    idleView(status({ agent: going({ job: training }) })).includes("<progress"),
  );
});

test("the overview says how New label stands with each label it was started for", () => {
  const started = [
    onward({
      state: "review",
      step: "review",
      sentence: "5 generated masks <b> wait for a person.",
    }),
    going({ label_id: 2, label: "Lesion <i>", sentence: "Train it.", job: training }),
    onward({ label_id: 3, label: "Liver", state: 'odd"><b>', sentence: "?" }),
  ];
  const entry = agentEntry(pageState({ labelAgents: started }));
  assert.ok(
    entry.includes(
      '<li data-label-going="1"><svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#9d6ca2"/></svg><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label-1">Spleen</button> <span class="badge label-going review">Waiting for review</span><span>5 generated masks &lt;b&gt; wait for a person.</span></li>',
    ),
  );
  assert.ok(
    entry.includes(
      '<li data-label-going="2"><svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#9d6ca2"/></svg><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label-2">Lesion &lt;i&gt;</button> <span class="badge label-going off">A manager confirms each step</span><span>Train it.</span><div class="label-job"><progress value="0.42" max="1" aria-label="Lesion &lt;i&gt;: Training">',
    ),
  );
  // A state that the page does not know is text, and never a class.
  assert.ok(
    entry.includes('<span class="badge label-going">odd&quot;&gt;&lt;b&gt;</span>'),
  );
  assert.ok(entry.includes('data-action="agent-label"'));
  // Everyone who works in the project reads it. Only a manager opens New label.
  for (const roles of [["reviewer"], ["annotator"]]) {
    const member = agentEntry(pageState({ roles, labelAgents: started }));
    assert.ok(member.includes('<ul class="label-going-list">'));
    assert.ok(!member.includes("agent-label"));
    // They open the Agents page on the first label, which shows it in full.
    assert.match(member, /data-action="agents-open" data-id="label-1">.*Open in Agents/s);
  }
  // So does a project that has no volume left to start another label with.
  const emptied = agentEntry(pageState({ assets: [], labelAgents: started }));
  assert.ok(emptied.includes("label-going-list") && !emptied.includes("agent-label"));
});

test("what of a label waits for this person is offered as the way to it", () => {
  const waiting = onward({
    state: "review",
    step: "review",
    generated: 5,
    submitted: 3,
    mine: 5,
  });
  // A manager inspects the generated masks in My Work and reviews in Reviews.
  assert.equal(
    waitingView(pageState(), waiting),
    '<button type="button" class="primary" data-page="work">Inspect 5 generated masks</button><button type="button" class="secondary" data-page="review" data-review-filter="pending">Review 3 submitted cases</button>',
  );
  // A reviewer is led to Reviews, and to nothing that is a manager's or an annotator's.
  assert.equal(
    waitingView(pageState({ roles: ["reviewer"] }), { ...waiting, mine: 0 }),
    '<button type="button" class="primary" data-page="review" data-review-filter="pending">Review 3 submitted cases</button>',
  );
  // An annotator is led to the masks that are theirs to submit, and offered nothing
  // when none is.
  const annotator = pageState({ roles: ["annotator"] });
  assert.equal(
    waitingView(annotator, { ...waiting, mine: 1 }),
    '<button type="button" class="primary" data-page="work">Inspect 1 generated mask</button>',
  );
  assert.equal(waitingView(annotator, { ...waiting, mine: 0 }), "");
});

test("My Work says in one line which label its masks and reviews come from", () => {
  const mine = (item) => item.mine;
  assert.equal(fromNewLabel(pageState(), 5, mine), "");
  const waiting = onward({ state: "review", step: "review", mine: 5, submitted: 3 });
  const state = pageState({
    labelAgents: [waiting, going({ label_id: 2, label: hostile, mine: 0 })],
  });
  // Every mask of the list is of the label, and New label goes on after the review.
  assert.equal(
    fromNewLabel(state, 5, mine),
    '<p class="muted agent-source" data-agent-source="label-1">From <svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#9d6ca2"/></svg><button type="button" class="link-button agent-open" data-action="agents-open" data-id="label-1">New label · Spleen</button>. It goes on by itself when these are reviewed.</p>',
  );
  // Among masks of other runs it says how many are the label's.
  assert.ok(
    fromNewLabel(state, 8, mine).includes(
      'data-agent-source="label-1">5 of these are from <svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#9d6ca2"/></svg><button',
    ),
  );
  assert.ok(
    fromNewLabel(state, 7, (item) => item.submitted).includes(">3 of these are from <"),
  );
  // One mask is said as one.
  const single = pageState({ labelAgents: [{ ...waiting, mine: 1 }] });
  assert.ok(fromNewLabel(single, 1, mine).includes("when it is reviewed."));
  assert.ok(fromNewLabel(single, 4, mine).includes(">1 of these is from <"));
  // A label that a manager confirms step by step says so, and its name stays text.
  const byHand = fromNewLabel(
    pageState({ labelAgents: [going({ label_id: 2, label: hostile, mine: 2 })] }),
    2,
    mine,
  );
  assert.ok(byHand.includes("A manager confirms its next step after the review."));
  assert.ok(!byHand.includes("<img") && byHand.includes("&lt;img"));
  assert.ok(!byHand.includes("goes on by itself"));
});

test("My Work and the overview read where New label stands, for every member", () => {
  const app = source("app.js");
  // Read with the project, for every role, and kept when the read fails.
  assert.match(app, /api\(`\$\{prefix\}\/label-agents`\)\.catch\(\(\) => \[\]\)/);
  assert.match(app, /labelAgents,\n    \}\);/);
  assert.match(app, /state\.labelAgents = \[\];/);
  const work = source("work.js");
  // My Work is the person's own queue: it names the label over the reviews and the
  // masks, and no longer holds what is an agent's.
  assert.match(work, /fromNewLabel\(state, pending\.length, \(item\) => item\.submitted\)/);
  assert.match(work, /fromNewLabel\(state, masks\.length, \(item\) => item\.mine\)/);
  for (const moved of ["agentHistory", "caseRanking", "labelProgress", "work-masks"])
    assert.ok(!work.includes(moved), moved);
  assert.match(work, /data-page="agents">Agents<\/button>/);
  assert.match(source("agents.js"), /<h2 id="mask-title">/);
});

test("a step can approve the displayed model and host for this label", () => {
  const sending = preview({
    remote: true,
    images: 38,
    destinations: ["vision.test"],
    first: located,
  });
  assert.ok(!planView(sending).includes('name="standing"'));
  const offered = planView(sending, [], 'vision.test"><b>');
  assert.ok(
    offered.includes(
      '<label class="label-standing-approval"><input type="checkbox" name="standing"> Allow automatic image sharing with Astra &lt;b&gt; at vision.test&quot;&gt;&lt;b&gt; for later steps of this label.',
    ),
  );
  // The approval of this step is still required, and the standing one is a choice.
  assert.ok(offered.includes('name="remote" required'));
  assert.ok(!offered.includes('name="standing" required'));
  // A step that sends nothing has nothing to approve.
  assert.ok(!planView(preview(), [], "vision.test").includes('name="standing"'));
});

test("the settings identify the model, provider and endpoint before approval", () => {
  const off = settingsView(status());
  assert.ok(off.includes('<legend>Hosted vision</legend>'));
  assert.ok(off.includes('<option value="astra" selected>Astra</option>'));
  assert.ok(off.includes("<dt>Provider</dt><dd>NVIDIA gateway</dd>"));
  assert.ok(off.includes("<dt>Endpoint</dt><dd>vision.test</dd>"));
  assert.ok(off.includes("Allow automatic image sharing with Astra"));
  assert.ok(off.includes(sendsNote));
  assert.ok(off.includes('name="confirm_sends"'));
  const approved = settings({
    sends: true,
    sends_at: "2030-01-02T23:30:00Z",
    sends_to: ["vision.test"],
  });
  const on = settingsView(status({
    settings: approved,
    sharing_approved: true,
    sends_by: "owner <b>",
  }));
  assert.match(on, /name="sends" checked\s*>/);
  assert.ok(on.includes("Approved by owner &lt;b&gt; on 2 January 2030 (UTC)"));
  assert.ok(!on.includes('name="confirm_sends"'));
  const stale = settingsView(status({ settings: approved }));
  assert.ok(stale.includes("The previous approval no longer applies"));
  assert.ok(stale.includes('name="confirm_sends"'));
  assert.ok(!stale.includes('name="sends" checked'));
  const none = settingsView(status({ hosted: null, sends_host: null, vision_models: [] }));
  assert.ok(none.includes("connect one under Models"));
  assert.ok(!none.includes('name="sends"'));
});

test("a manager can revoke an approval even when its model is unavailable", async () => {
  const { answers } = answering({
    status: status({
      settings: settings({ sends: true, sends_to: ["vision.test"] }),
      vision_models: [],
      hosted: null,
      sends_host: null,
    }),
  });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  page.controls.revoke_sharing.checked = true;
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings")[0].body, { base_version: 3, sends: false });
});

test("the standing approval is saved as a change, with its confirmation", async () => {
  const { answers } = answering();
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  page.controls.sends.checked = true;
  await page.click("save_settings");
  // The server refuses it without the confirmation: the page sends what was ticked.
  assert.deepEqual(page.sent("/settings").at(-1).body, {
    base_version: 3,
    vision_model_id: "astra",
    confirm_target: vision.target,
    sends: true,
    confirm_sends: false,
  });
  page.controls.sends.checked = true;
  page.controls.confirm_sends.checked = true;
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings").at(-1).body, {
    base_version: 3,
    vision_model_id: "astra",
    confirm_target: vision.target,
    sends: true,
    confirm_sends: true,
  });
});

test("a label that goes on by itself is shown what New label is doing, and no step is chosen", async () => {
  const said = "Training of Spleen local model is queued or running.";
  const { answers } = answering({
    status: status({
      working: [said],
      steps: [step("first", false), step("check", true, true), step("train", false)],
      agent: onward({ step: "train", sentence: said, job: training }),
    }),
    preview: preview({ action: "check" }),
  });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  // Nothing is previewed: the right says what New label is doing.
  assert.equal(page.sent("/preview").length, 0);
  assert.ok(page.summary.innerHTML.startsWith("<strong>Working</strong>"));
  assert.ok(page.summary.innerHTML.includes("42%"));
  assert.equal(page.submit.textContent, "Close");
  assert.equal(page.submit.disabled, false);
  assert.ok(page.radios().every((radio) => !radio.checked));
  assert.equal(page.controls.continues.checked, true);
  // My Work follows the label, so the dialog leads there.
  assert.ok(page.holders["[data-review]"].innerHTML.includes('name="open_work"'));
  assert.equal(await page.run(), undefined);
  assert.equal(page.sent("/run").length, 0);
  // A manager can still choose a step and confirm it.
  await page.input("step", "check");
  assert.deepEqual(page.sent("/preview").at(-1).body, { action: "check" });
  assert.equal(page.submit.textContent, "Check masks");
  await page.run();
  assert.equal(page.sent("/run")[0].body.request.action, "check");
});

test("where New label waits for a manager the step it waits at is chosen", async () => {
  const why =
    "Training failed. Out of memory. New label stopped here. A manager confirms the step in New label to go on.";
  const { answers } = answering({
    status: status({
      // The check would be proposed, and New label stopped at the training.
      step: "check",
      sentence: "5 generated masks have had no check.",
      steps: [step("first", true), step("check", true, true), step("train", true)],
      agent: onward({ state: "stopped", step: "train", sentence: why }),
    }),
    preview: preview({ action: "train" }),
  });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  assert.deepEqual(page.sent("/preview")[0].body, { action: "train" });
  assert.equal(page.submit.textContent, "Start training");
  // Why it stopped is said under the steps while the right shows the step.
  assert.ok(
    page.holders["[data-steps]"].innerHTML.includes(
      `<p class="label-step-sentence">${why}</p>`,
    ),
  );
  assert.equal(page.form.querySelector(".label-step-sentence").hidden, false);
  // Under whom the label goes on is said with the step that a manager confirms.
  assert.ok(
    page.summary.innerHTML.endsWith(
      `<small class="label-since">Goes on by itself since ${STARTED}, under owner &lt;b&gt;’s confirmation.</small>`,
    ),
  );
  // With no step to confirm there, it says that it waits.
  const { answers: waiting } = answering({
    status: status({
      steps: [step("first", false), step("check", false)],
      agent: onward({ state: "manager", step: "first", sentence: "No hosted vision model is set up." }),
    }),
  });
  const idle = dialogFor(pageState(), waiting);
  await labelAgent(idle.ui);
  await idle.settle();
  assert.equal(idle.sent("/preview").length, 0);
  assert.ok(idle.summary.innerHTML.startsWith("<strong>Waiting for a manager</strong>"));
});

test("the switch turns going on by itself on and off, and saves at once", async () => {
  const { answers, served } = answering();
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  // Started with a manager confirming each step: off, and the proposed step is chosen.
  assert.equal(page.controls.continues.checked, false);
  assert.equal(page.submit.textContent, "Make first annotations");
  served.status = status({
    settings: settings({ continues_by: "u1", continues_at: "2030-01-01T09:05:00Z", version: 4 }),
    agent: onward({ step: "first", takes: "first" }),
  });
  await page.input("continues", { checked: true });
  const [save] = page.sent("/settings");
  assert.equal(save.method, "PUT");
  assert.deepEqual(save.body, { base_version: 3, continues: true });
  // The step that was chosen for the manager is let go: New label takes it.
  assert.ok(page.radios().every((radio) => !radio.checked));
  assert.ok(
    page.summary.innerHTML.includes(
      "New label takes this step itself in a moment: First annotations.",
    ),
  );
  assert.equal(page.submit.textContent, "Close");
  assert.ok(
    page.holders["[data-going]"].innerHTML.includes(
      `On since ${STARTED}, under owner &lt;b&gt;’s confirmation.`,
    ),
  );
  // Turned off, the step it proposes is chosen for the manager again.
  served.status = status({ settings: settings({ continues: false, version: 5 }) });
  await page.input("continues", { checked: false });
  assert.deepEqual(page.sent("/settings").at(-1).body, {
    base_version: 4,
    continues: false,
  });
  assert.equal(page.submit.textContent, "Make first annotations");
  // A refused save is said, and the switch shows what is saved.
  served.saved = new Error("Only a manager of this project can change this.");
  await page.input("continues", { checked: true });
  assert.equal(page.controls.continues.checked, false);
  assert.equal(
    page.holders["[data-settings-status]"].textContent,
    "Only a manager of this project can change this.",
  );
});

test("an open dialog follows the label while New label works", async () => {
  const said = "Training of Spleen local model is queued or running.";
  const working = (progress) =>
    status({
      working: [said],
      steps: [step("first", false), step("check", false), step("train", false)],
      agent: onward({ step: "train", sentence: said, job: { ...training, progress } }),
    });
  const { answers, served } = answering({ status: working(0.42) });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  // One timer, asked of the window that owns the dialog.
  assert.equal(page.looks.length, 1);
  const reads = () =>
    page.calls.filter((call) => call.method === "GET" && call.path === base).length;
  const records = () => page.sent("/record").length;
  const [first, drawn] = [records(), page.holders["[data-steps]"].innerHTML];
  // Nothing changed: it is read, and nothing is drawn or read besides.
  await page.look();
  assert.equal(reads(), 2);
  assert.equal(records(), first);
  // Only the work is further on: its bar moves, and that is all.
  served.status = working(0.5);
  await page.look();
  assert.ok(page.summary.innerHTML.includes("50%"));
  assert.equal(page.holders["[data-steps]"].innerHTML, drawn);
  assert.equal(records(), first);
  assert.equal(page.sent("/preview").length, 0);
  // The training ended and New label goes on: the label is shown where it stands now.
  page.form.querySelector(".label-settings").open = true;
  page.controls.train_at.value = "12";
  served.status = status({
    settings: settings({ version: 9 }),
    steps: [step("first", false), step("compare", true, true)],
    agent: onward({
      step: "compare",
      takes: "compare",
      sentence: "Compare Spleen local model on 2 held-out patient groups.",
    }),
  });
  await page.look();
  assert.ok(
    page.holders["[data-steps]"].innerHTML.includes(
      '<li class="current" aria-current="step"><label><input type="radio" name="step" value="compare" > Compare on held-out cases</label></li>',
    ),
  );
  assert.ok(page.summary.innerHTML.includes("Compare on held-out cases."));
  assert.equal(records(), first + 1);
  // Settings that are open are not drawn over, and are saved against the version that
  // they were shown with, so that a save that came too late is refused as one.
  assert.equal(page.controls.train_at.value, "12");
  await page.click("save_settings");
  assert.deepEqual(page.sent("/settings").at(-1).body, { base_version: 3, train_at: 12 });
  // While a confirmation runs nothing is read.
  page.dialog.dataset.busy = "true";
  const before = reads();
  await page.look();
  assert.equal(reads(), before);
  delete page.dialog.dataset.busy;
  // A read that fails is left to the next look.
  served.status = new Error("The server is restarting.");
  await page.look();
  assert.ok(!page.summary.innerHTML.includes("restarting"));
  // Closing the dialog ends the looks.
  page.dialog.close();
  assert.equal(page.looks.length, 0);
});

test("a step that New label took meanwhile is no longer offered for confirmation", async () => {
  const why = "Training was cancelled. New label stopped here.";
  const { answers, served } = answering({
    status: status({
      steps: [step("first", false), step("train", true, true)],
      agent: onward({ state: "stopped", step: "train", sentence: why }),
    }),
    preview: preview({ action: "train" }),
  });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  assert.equal(page.submit.textContent, "Start training");
  // Another manager confirmed the training meanwhile.
  const said = "Training of Spleen local model is queued or running.";
  served.status = status({
    working: [said],
    steps: [step("first", false), step("train", false)],
    agent: onward({ step: "train", sentence: said, job: training }),
  });
  await page.look();
  assert.ok(page.radios().every((radio) => !radio.checked));
  assert.ok(page.summary.innerHTML.startsWith("<strong>Working</strong>"));
  assert.equal(page.submit.textContent, "Close");
  assert.equal(await page.run(), undefined);
  assert.equal(page.sent("/run").length, 0);
  // A step that a manager chose stays chosen while the label moves on around it, and
  // is previewed again as the label stands then.
  served.status = status({
    steps: [step("first", false), step("check", true), step("train", false)],
    agent: onward({ step: "train", sentence: said, job: training }),
  });
  await page.look();
  served.preview = preview({ action: "check" });
  await page.input("step", "check");
  const previews = page.sent("/preview").length;
  served.status = status({
    steps: [step("first", false), step("check", true), step("train", false)],
    agent: onward({ state: "review", step: "review", sentence: "5 generated masks wait for a person." }),
  });
  await page.look();
  assert.equal(page.radios().find((radio) => radio.checked)?.value, "check");
  assert.equal(page.sent("/preview").length, previews + 1);
  assert.equal(page.submit.textContent, "Check masks");
});

test("the approval of every later step is saved after the step it is given with", async () => {
  const sending = preview({
    vision,
    remote: true,
    images: 38,
    destinations: ["vision.test"],
    first: located,
  });
  const needs =
    "First annotations send images to Astra at vision.test, which needs a manager’s approval.";
  const waiting = (extra = {}) =>
    status({
      route: "new",
      agent: onward({ state: "manager", step: "first", sentence: needs }),
      ...extra,
    });
  const { answers, served } = answering({ status: waiting(), preview: sending });
  const page = dialogFor(pageState(), answers);
  await labelAgent(page.ui);
  await page.settle();
  // The step it waits at is chosen, and its preview offers the standing approval.
  assert.deepEqual(page.sent("/preview")[0].body, { action: "first" });
  assert.ok(page.summary.innerHTML.includes('name="standing"> Allow automatic image sharing with Astra &lt;b&gt; at vision.test '));
  // Without the tick only the step is confirmed.
  await page.run(["remote"]);
  assert.equal(page.sent("/run")[0].body.allow_remote, true);
  assert.equal(page.sent("/settings").length, 0);
  // With it the step is confirmed first: saved before, the approval would change the
  // plan that is confirmed. It is saved against the settings in the preview.
  served.status = waiting({ settings: settings({ version: 6 }) });
  await page.run(["remote", "standing"]);
  const order = page.calls.filter((call) => call.path).map((call) => `${call.method} ${call.path}`);
  assert.deepEqual(order.slice(-2), [
    `POST ${base}/run`,
    `PUT ${base}/settings`,
  ]);
  assert.deepEqual(page.sent("/settings")[0].body, {
    base_version: 3,
    vision_model_id: "astra",
    confirm_target: vision.target,
    sends: true,
    confirm_sends: true,
  });
  // An approval that could not be saved is said, and the step stays confirmed.
  const told = page.telling();
  served.saved = new Error("These settings changed.");
  const close = await page.run(["remote", "standing"]);
  await page.settle();
  assert.equal(typeof close, "function");
  assert.deepEqual(told, [
    "The step was confirmed. The approval of later steps was not saved: These settings changed.",
  ]);
  // It is not offered where it would change nothing: a manager confirms each step, an
  // approval stands already, or the step sends to a host the approval would not name.
  for (const [state, plan] of [
    [status({ route: "new" }), sending],
    [
      waiting({
        settings: settings({ sends: true, sends_to: ["vision.test"] }),
        sends_by: "owner",
        sharing_approved: true,
      }),
      sending,
    ],
    [waiting(), { ...sending, destinations: ["other.test"] }],
    [waiting({ hosted: null, vision_models: [] }), sending],
    [waiting(), { ...sending, vision: { ...vision, target: "new-model" } }],
  ]) {
    const { answers: other } = answering({ status: state, preview: plan });
    const shown = dialogFor(pageState(), other);
    await labelAgent(shown.ui);
    await shown.settle();
    assert.ok(shown.summary.innerHTML.includes('name="remote" required'));
    assert.ok(!shown.summary.innerHTML.includes('name="standing"'));
  }
});

test("the record lists the steps New label took by itself", () => {
  assert.ok(!recordView(record()).includes("Steps taken by itself"));
  assert.ok(!recordView(record({ taken: [] })).includes("Steps taken by itself"));
  const taken = [
    {
      action: "first",
      at: "2030-01-01T09:05:10Z",
      by: "owner <b>",
      job_id: "j1",
      key: "k",
      held: null,
      ran: true,
      again: false,
    },
    {
      action: "train",
      at: "2030-01-03T12:00:00Z",
      by: "",
      job_id: "j2",
      key: "k2",
      held: null,
      ran: true,
      again: true,
    },
  ];
  const view = recordView(record({ taken }));
  assert.ok(view.includes("<h3>Steps taken by itself</h3>"));
  assert.ok(
    view.includes(
      `<tr><td>First annotations</td><td>${local("2030-01-01T09:05:10Z")}</td><td>owner &lt;b&gt;</td></tr>`,
    ),
  );
  assert.ok(
    view.includes(
      `<tr><td>Train a local model<small>Started once more after a restart of the server</small></td><td>${local("2030-01-03T12:00:00Z")}</td><td>a manager</td></tr>`,
    ),
  );
  assert.equal(
    recordSummary(record({ taken })),
    "70 images sent · 3 accepted cases, 1 without a person · 1 version · 2 steps taken by itself",
  );
  assert.equal(
    recordSummary(record()),
    "70 images sent · 3 accepted cases, 1 without a person · 1 version",
  );
});

test("a button of a label opens New label on that label", async () => {
  const { answers } = answering();
  const page = dialogFor(pageState(), answers);
  // My Work names the label by its number, as a button carries it.
  await agentAction("label", "2", page.ui);
  await page.settle();
  assert.equal(page.controls.label.value, "2");
  assert.equal(page.calls[0].path, "/projects/p/labels/2/agent");
  // The overview's button names none: the label this session last showed opens.
  const any = dialogFor(pageState(), answers);
  await agentAction("label", "", any.ui);
  assert.equal(any.controls.label.value, "1");
});

test("the overview lists New label among the project's agents and the installed files include the module", () => {
  const overview = source("overview.js");
  // Inside Project agents, where the list of the project's agents puts it, and with
  // no card of its own.
  assert.match(overview, /agent\.key === "label"\s+\? agentEntry\(state, ended\)/);
  assert.doesNotMatch(overview, /labelCard|new-label-card/);
  assert.doesNotMatch(source("overview.css"), /new-label-card/);
  const installed = readFileSync(
    new URL("../../scripts/check_installed.py", import.meta.url),
    "utf8",
  );
  assert.ok(installed.includes('"static/label-agent.js"'));
  assert.ok(installed.includes('"static/agent-page.js"'));
});
