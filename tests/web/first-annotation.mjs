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
import test from "node:test";
import {
  agentAction,
  agentResults,
  canPredict,
  firstPlan,
  firstPurpose,
  firstRecord,
  generatedMasks,
  maskQueue,
  typedLabels,
} from "../../packages/server/src/monailabel/server/static/agents.js";
import {
  modelFamily,
  modelWindow,
} from "../../packages/server/src/monailabel/server/static/model-window.js";
import {
  agentOutcome,
  labelDot,
  labelList,
  nameTag,
} from "../../packages/server/src/monailabel/server/static/ui.js";

const located = {
  method: "locate",
  cases: 3,
  images: 57,
  images_per_case: 19,
  label: "Adrenal <i>",
  locator_id: "hosted",
  locator: "Vision <b>",
  destination: "vision.test",
  segmenter_id: "medsam",
  segmenter: "MedSAM2",
  segmenter_provider: "medsam2",
  search_slices: 8,
  box_slices: 3,
};
const outlined = {
  ...located,
  method: "outline",
  images: 168,
  images_per_case: 56,
  segmenter_id: "hosted",
  segmenter: "Vision <b>",
  segmenter_provider: "openai-chat-polygons",
  box_slices: 0,
};
const plan = (first) => ({
  fingerprint: "f".repeat(64),
  eligible: 9,
  groups: 9,
  limit: first.cases,
  predictions: first.cases,
  remote_models: [first.locator],
  targets: [first.label],
  excluded: { "Held out": 3 },
  timed_cases: 0,
  first,
});

function workState(extra = {}) {
  const assets = ["a", "b", "c"].map((key) => ({
    id: `asset-${key}`,
    name: `Case ${key}`,
    kind: "volume3d",
    revision: 0,
    annotation_id: null,
  }));
  return {
    project: {
      id: "p",
      version: 3,
      labels: [
        { id: 0, name: "Background" },
        { id: 1, name: "Liver" },
        { id: 2, name: "Adrenal <i>" },
      ],
    },
    roles: ["manager"],
    assets,
    drafts: [],
    pairs: [],
    learners: [],
    jobs: [],
    selectedMasks: new Set(),
    models: [
      { id: "local", name: "Liver model" },
      { id: "hosted", name: "Vision <b>" },
      { id: "medsam", name: "MedSAM2", provider: "medsam2" },
      { id: "nni", name: "nnInteractive", provider: "nninteractive" },
    ],
    agents: {
      available: assets.map((asset) => asset.id),
      preparable: assets.map((asset) => asset.id),
      submitted: [],
      generated: [],
      excluded: {},
      checkers: [],
      models: [
        {
          model_id: "local",
          label_ids: [1],
          kinds: ["volume3d"],
          remote: false,
        },
        {
          model_id: "hosted",
          label_ids: [1, 2],
          kinds: ["image2d"],
          remote: true,
        },
      ],
      locators: ["hosted"],
      segmenters: ["medsam", "nni"],
    },
    ...extra,
  };
}

// A form whose controls follow the fields that the dialog writes into it.
function dialogFor(state, respond, calls = []) {
  const elements = { limit: { value: "3" } };
  const holders = {};
  const holder = () => {
    let html = "";
    let names = [];
    return {
      textContent: "",
      querySelectorAll: () => [],
      get innerHTML() {
        return html;
      },
      set innerHTML(value) {
        html = value;
        for (const name of names) delete elements[name];
        names = [];
        const selects = value.matchAll(
          /<select [^>]*?name="([^"]+)"[^>]*>(.*?)<\/select>/gs,
        );
        for (const [, name, body] of selects) {
          const choices = [
            ...body.matchAll(
              /<option value="([^"]*)"[^>]*?( selected)?>([^<]*)<\/option>/g,
            ),
          ];
          const chosen = choices.find((choice) => choice[2]) || choices[0];
          elements[name] = {
            value: chosen ? chosen[1] : "",
            choices: choices.map((choice) => [choice[1], choice[3]]),
          };
          names.push(name);
        }
        const plain = (text) =>
          text
            .replaceAll("&lt;", "<")
            .replaceAll("&gt;", ">")
            .replaceAll("&quot;", '"')
            .replaceAll("&amp;", "&");
        for (const [, name, attrs] of value.matchAll(
          /<input name="([^"]+)"([^>]*)>/g,
        )) {
          elements[name] = { value: plain(/ value="([^"]*)"/.exec(attrs)?.[1] || "") };
          names.push(name);
        }
        this.chips = [...value.matchAll(/data-label-choice="([^"]*)"/g)].map(
          ([, name]) => ({
            dataset: { labelChoice: plain(name) },
            pressed: "false",
            setAttribute(_, state) {
              this.pressed = state;
            },
            closest() {
              return this;
            },
          }),
        );
      },
    };
  };
  const summary = { textContent: "", innerHTML: "", isConnected: true };
  const submit = { disabled: false };
  const form = {
    elements,
    listeners: {},
    checkValidity: () => true,
    querySelector(selector) {
      if (selector === ".agent-plan") return summary;
      if (selector === 'button[type="submit"]') return submit;
      return (holders[selector] ||= holder());
    },
    querySelectorAll: () => holders["[data-structures]"]?.chips || [],
    addEventListener(type, listener) {
      this.listeners[type] = listener;
    },
  };
  globalThis.document = {
    querySelector: (selector) =>
      selector === "#action-form" ? form : { addEventListener() {} },
  };
  const opened = {};
  const ui = {
    state,
    api: async (path, method, body, headers) => {
      calls.push({ path, method, body, headers });
      if (path.endsWith("/preview")) return respond(body);
      return { id: "job" };
    },
    modal: (title, html, run, label) =>
      Object.assign(opened, { title, html, run, label }),
    field: (label, name, type, attrs = "", hint = "") =>
      `<label>${label}<input name="${name}" ${attrs}><small>${hint}</small></label>`,
    selectField: (label, name, options) =>
      `<label>${label}<select name="${name}">${options}</select></label>`,
    safely: (run) => run(),
    watch: (id) => calls.push({ watched: id }),
  };
  // Names are previewed when the typing pauses, so a change of them is waited for.
  const change = async (name, value) => {
    elements[name].value = value;
    form.listeners.input({ target: { name } });
    await new Promise((resolve) =>
      setTimeout(resolve, name === "labels" ? 400 : 0),
    );
  };
  // Chooses a name of the list under the field, or takes it out again.
  const choose = async (name) => {
    const chip = holders["[data-structures]"].chips.find(
      (item) => item.dataset.labelChoice === name,
    );
    form.listeners.click({ target: chip });
    await new Promise((resolve) => setTimeout(resolve));
  };
  return { ui, form, elements, holders, summary, submit, opened, change, choose };
}

const settle = () => new Promise((resolve) => setTimeout(resolve));

test("the preview states what leaves, where it goes and what draws the mask", () => {
  const html = firstPlan(plan(located));
  assert.ok(html.includes("<strong>3 cases · up to 57 images</strong>"));
  assert.ok(html.includes("9 eligible volumes in 9 patient or slide groups"));
  assert.ok(
    html.includes(
      "Sent to Vision &lt;b&gt; at vision.test, with the name and guide note of the label: Adrenal &lt;i&gt;.",
    ),
  );
  assert.ok(
    html.includes(
      "Each image is one slice, windowed for display, without a file name or identifier. At most 19 images of a case are sent: 8 evenly spaced slices to find the label, and 8 more between them when none shows it, then 3 slices inside what was found, for the boxes.",
    ),
  );
  assert.ok(
    html.includes(
      "MedSAM2 draws the mask on this server from those boxes. <a ",
    ),
  );
  assert.ok(
    html.includes(
      "A case gets no mask when the label is not found, the boxes disagree or MedSAM2 draws nothing. It is listed with the reason and stays for a person to annotate. Nothing is accepted or submitted.",
    ),
  );
  assert.ok(html.includes("<small>Excluded · Held out (3)</small>"));
  assert.ok(
    html.includes(
      '<input type="checkbox" name="remote" required> I approve sending images to Vision &lt;b&gt;. Charges may apply.',
    ),
  );
  // Names are text: a model or label name never becomes markup.
  assert.ok(!html.includes("<b>") && !html.includes("<i>"));
  const outline = firstPlan(plan(outlined));
  assert.ok(outline.includes("<strong>3 cases · up to 168 images</strong>"));
  assert.ok(
    outline.includes(
      "At most 56 images of a case are sent: 8 evenly spaced slices to find the label, and 8 more between them when none shows it, then every slice that can hold the label.",
    ),
  );
  assert.ok(
    outline.includes(
      "Vision &lt;b&gt; outlines the label on each of those slices, and its outlines are the mask. No local model is used.",
    ),
  );
  assert.ok(
    outline.includes(
      "A case gets no mask when the label is not found or a slice has no valid outline.",
    ),
  );
  assert.ok(!outline.includes("Weight"));
});

test("the terms of the local model are stated as its model page states them", () => {
  // The window of a model on the Models page, where its terms are stated.
  const page = (provider, name) => {
    const state = {
      models: [
        {
          id: provider,
          name,
          provider,
          preset: provider,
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
    return modelWindow(state, modelFamily(state, provider), false).body;
  };
  for (const [provider, name] of [
    ["medsam2", "MedSAM2"],
    ["nninteractive", "nnInteractive"],
  ]) {
    const html = firstPlan(
      plan({ ...located, segmenter: name, segmenter_provider: provider }),
    );
    const terms = html.match(
      new RegExp(`${name} draws the mask on this server from those boxes\\. (.*?)</p>`),
    )[1];
    assert.ok(terms.includes('rel="noopener noreferrer"'));
    // The same link and the same sentence as on the Models page.
    assert.ok(page(provider, name).includes(terms), terms);
    assert.match(terms, /Noncommercial use|research and education only/);
  }
  // A model without stated terms gets no sentence, never another model's.
  const other = firstPlan(plan({ ...located, segmenter_provider: "other" }));
  assert.ok(
    other.includes("MedSAM2 draws the mask on this server from those boxes.</p>"),
  );
});

test("a generated mask says which model drew it and what the hosted model was shown", () => {
  const record = {
    method: "locate",
    locator_id: "hosted",
    locator: "Vision <b>",
    destination: "vision.test",
    sent: [3, 10, 17, 24, 30, 37, 44, 51, 27, 30, 34],
    prompted: [27, 30, 34],
  };
  assert.equal(
    firstRecord(record),
    "Drawn from the boxes that Vision <b> gave on slices K 27, 30 and 34. 11 images sent to vision.test.",
  );
  assert.equal(
    firstRecord({ ...record, prompted: [30], sent: [30] }),
    "Drawn from the boxes that Vision <b> gave on slice K 30. 1 image sent to vision.test.",
  );
  assert.equal(
    firstRecord({ ...record, method: "outline", prompted: [] }),
    "Outlined slice by slice by Vision <b>. 11 images sent to vision.test.",
  );
  const job = {
    id: "job",
    kind: "batch_annotate",
    status: "succeeded",
    created_at: "2030-01-01T00:00:00Z",
    progress_message: "",
    request: {
      model_id: "medsam",
      label_ids: [2],
      plan: plan({ ...located, cases: 2 }),
    },
    result: {
      proposal_ids: ["proposal-a"],
      annotation_ids: [],
      checks: [
        {
          asset_id: "asset-a",
          revision: 0,
          proposal_id: "proposal-a",
          issues: [],
          first: record,
        },
      ],
      failed: [
        {
          asset_id: "asset-b",
          name: "Case b",
          error:
            "Vision <b> did not find Adrenal <i> on any of the 16 slices it was shown. No mask was generated.",
        },
      ],
      sent: {
        purpose: "first_annotation",
        model: "Vision <b>",
        destination: "vision.test",
        cases: 2,
        images: 27,
      },
    },
  };
  const state = workState({ jobs: [job] });
  state.agents.generated = ["proposal-a"];
  const rows = maskQueue(state, generatedMasks(state));
  // The row names the model that drew the pixels, then how the hosted model helped.
  // The label stands behind its color.
  assert.ok(
    rows.includes(`<p>MedSAM2 · ${labelList([nameTag("Adrenal <i>")])}</p>`),
  );
  assert.ok(
    rows.includes(
      '<p class="muted">Drawn from the boxes that Vision &lt;b&gt; gave on slices K 27, 30 and 34. 11 images sent to vision.test.</p>',
    ),
  );
  assert.ok(!rows.includes("<b>"));
  assert.equal(
    agentOutcome(job),
    "1 mask generated · 0 sent to Reviews by this run · 1 failed · 27 images sent to Vision <b>",
  );
  const shown = {};
  agentResults(job, {
    state,
    modal: (title, html) => Object.assign(shown, { title, html }),
  });
  assert.ok(
    shown.html.includes(
      "<p>27 images of 2 cases sent to Vision &lt;b&gt; at vision.test.</p>",
    ),
  );
  assert.ok(
    shown.html.includes(
      "<p>Case b · Vision &lt;b&gt; did not find Adrenal &lt;i&gt; on any of the 16 slices it was shown. No mask was generated.</p>",
    ),
  );
  assert.ok(
    shown.html.includes(
      "<p>A case listed with a reason has no mask. Annotate it in a viewer.</p>",
    ),
  );
  assert.ok(shown.html.includes("Drawn from the boxes that Vision &lt;b&gt;"));
  // A run of a local model alone says none of this.
  const usual = {
    ...job,
    request: { model_id: "local", label_ids: [1], plan: { limit: 1 } },
    result: { ...job.result, sent: undefined, checks: [], failed: [] },
  };
  agentResults(usual, {
    state,
    modal: (title, html) => Object.assign(shown, { title, html }),
  });
  assert.ok(!shown.html.includes("sent to") && !shown.html.includes("has no mask"));
  assert.equal(
    agentOutcome(usual),
    "1 mask generated · 0 sent to Reviews by this run",
  );
});

test("a label that no local model segments starts with a hosted model", async () => {
  const calls = [];
  const state = workState();
  const dialog = dialogFor(state, (body) => plan(located), calls);
  await agentAction("prepare", { target: "adrenal <i>" }, dialog.ui);
  await settle();
  const { elements, holders, summary, opened } = dialog;
  assert.equal(opened.title, "Generate masks");
  // The hosted model is offered for these volumes, after the local one, and is chosen
  // because no local model here segments the label that was asked for.
  assert.deepEqual(elements.first.choices, [
    ["local", "Liver model"],
    ["hosted", "Vision &lt;b&gt; · Remote · first annotation"],
  ]);
  assert.equal(elements.first.value, "hosted");
  assert.equal(holders["[data-purpose]"].textContent, firstPurpose);
  // One label, and never all of them: the one asked for, by the name the project has
  // for it. The labels of the project stand under the field to choose from.
  assert.ok(holders["[data-structures]"].innerHTML.startsWith("<label>Label<"));
  assert.equal(elements.labels.value, "Adrenal <i>");
  assert.ok(
    holders["[data-structures]"].innerHTML.includes(
      `<summary>Labels of this project · 2</summary><div class="label-chips"><button type="button" class="label-chip" data-label-choice="Liver" aria-pressed="false">${labelDot()}Liver</button><button type="button" class="label-chip" data-label-choice="Adrenal &lt;i&gt;"`,
    ),
  );
  assert.deepEqual(
    holders["[data-structures]"].chips.map((chip) => chip.pressed),
    ["false", "true"],
  );
  // The rest is under one disclosure: the method and the local model.
  const advanced = holders["[data-first]"].innerHTML;
  assert.ok(advanced.startsWith("<details><summary>Advanced options</summary>"));
  assert.deepEqual(elements.method.choices, [
    ["locate", "Locate, then segment locally"],
    ["outline", "Outline every slice"],
  ]);
  assert.deepEqual(elements.segmenter.choices, [
    ["medsam", "MedSAM2"],
    ["nni", "nnInteractive"],
  ]);
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].body, {
    first: { method: "locate", segmenter_id: "medsam" },
    task: "prepare",
    asset_ids: [],
    targets: ["Adrenal <i>"],
    options: {
      strategy: "random",
      kind: null,
      limit: 3,
      learner_id: null,
      model_ids: ["hosted"],
      label_ids: [],
    },
  });
  assert.ok(summary.innerHTML.includes("3 cases · up to 57 images"));
  assert.ok(summary.innerHTML.includes('name="remote" required'));
  // The approval that is sent is the box the person ticked.
  await opened.run({ has: () => false });
  assert.equal(calls.at(-2).body.allow_remote, false);
  await opened.run({ has: (name) => name === "remote" });
  const run = calls.at(-2);
  assert.ok(run.path.endsWith("/agents/run"));
  assert.deepEqual(run.body, {
    request: calls[0].body,
    fingerprint: "f".repeat(64),
    allow_remote: true,
  });
  // Outlining uses no local model: none is sent, and none can be chosen.
  await dialog.change("method", "outline");
  assert.deepEqual(calls.at(-1).body.first, { method: "outline" });
  assert.equal(elements.segmenter.disabled, true);
  await dialog.change("method", "locate");
  await dialog.change("segmenter", "nni");
  assert.deepEqual(calls.at(-1).body.first, {
    method: "locate",
    segmenter_id: "nni",
  });
  assert.equal(elements.segmenter.disabled, false);
  // Changing the label keeps the hosted model and the advanced choices. One label at a
  // time: a name chosen from the list takes the place of the one in the field.
  await dialog.choose("Liver");
  assert.equal(elements.labels.value, "Liver");
  assert.deepEqual(calls.at(-1).body.targets, ["Liver"]);
  assert.equal(calls.at(-1).body.first.segmenter_id, "nni");
  // A name that is new to the project is sent as it was typed.
  await dialog.change("labels", "  left   kidney ");
  assert.deepEqual(calls.at(-1).body.targets, ["left kidney"]);
  assert.deepEqual(calls.at(-1).body.options.label_ids, []);
});

test("a local model stays the default, and its dialog is as it was", async () => {
  const calls = [];
  const state = workState();
  const usual = {
    ...plan(located),
    first: null,
    remote_models: [],
    targets: ["Liver"],
  };
  const dialog = dialogFor(
    state,
    (body) => (body.first ? plan(located) : usual),
    calls,
  );
  await agentAction("prepare", null, dialog.ui);
  await settle();
  const { elements, holders, summary } = dialog;
  assert.equal(elements.first.value, "local");
  assert.equal(holders["[data-first]"].innerHTML, "");
  assert.ok(!("first" in calls[0].body));
  // The field is empty, which means every label of the project that the model segments.
  assert.equal(elements.labels.value, "");
  assert.deepEqual(calls[0].body.targets, []);
  assert.ok(
    holders["[data-structures]"].innerHTML.includes(
      "Separate names with commas. Leave it empty for every label of this project that Liver model segments.</small>",
    ),
  );
  assert.ok(
    holders["[data-structures]"].innerHTML.includes(
      '<details class="label-choices"><summary>What Liver model segments · 1</summary>',
    ),
  );
  assert.ok(summary.innerHTML.includes("3 cases · 3 predictions"));
  assert.ok(!holders["[data-purpose]"].textContent.includes("hosted"));
  // Choosing the hosted model is the one extra choice that starts a first annotation.
  await dialog.change("first", "hosted");
  assert.deepEqual(calls.at(-1).body.first, {
    method: "locate",
    segmenter_id: "medsam",
  });
  // The label that no local model segments is offered first.
  assert.deepEqual(calls.at(-1).body.targets, ["Adrenal <i>"]);
  assert.equal(holders["[data-purpose]"].textContent, firstPurpose);
  assert.ok(summary.innerHTML.includes("up to 57 images"));
  // Going back to the local model takes every part of it away again.
  await dialog.change("first", "local");
  assert.ok(!("first" in calls.at(-1).body));
  assert.equal(holders["[data-first]"].innerHTML, "");
  assert.equal(elements.method, undefined);
  assert.deepEqual(calls.at(-1).body.targets, []);
  assert.deepEqual(calls.at(-1).body.options.label_ids, []);
});

test("a pretrained model takes the labels that are named, also in a project that has none", async () => {
  const calls = [];
  const state = workState();
  // Images were imported, and nothing was said about labels.
  state.project.labels = [{ id: 0, name: "Background" }];
  state.models = [{ id: "vista", name: "VISTA <3D>" }];
  state.agents = {
    ...state.agents,
    locators: [],
    segmenters: [],
    models: [
      {
        model_id: "vista",
        label_ids: [],
        kinds: ["volume3d"],
        remote: false,
        names: ["Liver", "Spleen", "Right kidney"],
        // The standard colors of the names that have one.
        colors: { Liver: "#dd8265", Spleen: "#9d6ca2" },
      },
    ],
  };
  const refusal = new Error("Name the labels for VISTA <3D> to segment.");
  const dialog = dialogFor(
    state,
    (body) => {
      if (!body.targets.length) throw refusal;
      return {
        ...plan(located),
        first: null,
        remote_models: [],
        targets: body.targets,
        added: body.targets,
      };
    },
    calls,
  );
  await agentAction("prepare", null, dialog.ui);
  await settle();
  const { elements, holders, summary, submit } = dialog;
  // The model is offered although the project has no label for it, and the list of what
  // it segments is open, because there is nothing else to choose from.
  assert.deepEqual(elements.first.choices, [["vista", "VISTA &lt;3D&gt;"]]);
  const picker = holders["[data-structures]"].innerHTML;
  assert.ok(picker.startsWith("<label>Labels<input"));
  assert.ok(
    picker.includes(
      "<small>Separate names with commas. A name that is new to this project becomes a label when you confirm.</small>",
    ),
  );
  assert.ok(
    picker.includes(
      '<details class="label-choices" open><summary>What VISTA &lt;3D&gt; segments · 3</summary>',
    ),
  );
  // Each name of the list stands behind the color it would be drawn in, and behind an
  // empty square where it has no standard color.
  assert.ok(
    picker.includes(
      `<button type="button" class="label-chip" data-label-choice="Spleen" aria-pressed="false">${labelDot("#9d6ca2")}Spleen</button><button type="button" class="label-chip" data-label-choice="Right kidney" aria-pressed="false">${labelDot()}Right kidney</button>`,
    ),
  );
  // Until a label is named there is nothing to run.
  assert.equal(summary.textContent, refusal.message);
  assert.equal(submit.disabled, true);
  // A name of the list goes into the field, and a second one after it.
  await dialog.choose("Spleen");
  await dialog.choose("Right kidney");
  assert.equal(elements.labels.value, "Spleen, Right kidney");
  assert.deepEqual(
    holders["[data-structures]"].chips.map((chip) => chip.pressed),
    ["false", "true", "true"],
  );
  assert.deepEqual(calls.at(-1).body.targets, ["Spleen", "Right kidney"]);
  assert.deepEqual(calls.at(-1).body.options, {
    strategy: "random",
    kind: null,
    limit: 3,
    learner_id: null,
    model_ids: ["vista"],
    label_ids: [],
  });
  // The plan says which of them are new to the project.
  const tags = labelList([
    nameTag("Spleen", "#9d6ca2"),
    nameTag("Right kidney"),
  ]);
  assert.ok(tags.includes("</span>, <span"));
  assert.ok(summary.innerHTML.includes(`<p>${tags}</p>`));
  assert.ok(summary.innerHTML.includes(`<p>New in this project: ${tags}.</p>`));
  assert.equal(submit.disabled, false);
  // Choosing a name again takes it out. Names are typed as well, each counted once.
  await dialog.choose("Spleen");
  assert.equal(elements.labels.value, "Right kidney");
  // What is being typed narrows the list at once to the names that contain it, beside
  // the ones already chosen, and a name chosen there takes the place of what was typed.
  const shown = () =>
    holders["[data-structures]"].chips
      .filter((chip) => !chip.hidden)
      .map((chip) => chip.dataset.labelChoice);
  elements.labels.value = "Right kidney, li";
  dialog.form.listeners.input({ target: { name: "labels" } });
  assert.deepEqual(shown(), ["Liver", "Right kidney"]);
  assert.equal(submit.disabled, true);
  // Half a name is not asked for.
  const asked = calls.length;
  await dialog.change("labels", "Right kidney, li");
  assert.equal(
    summary.textContent,
    "Finish the name you are typing, or choose it from the list.",
  );
  assert.equal(submit.disabled, true);
  assert.equal(calls.length, asked);
  await dialog.choose("Liver");
  assert.equal(elements.labels.value, "Right kidney, Liver");
  assert.deepEqual(shown(), ["Liver", "Spleen", "Right kidney"]);
  // A name that is in no name of the list narrows nothing, and stays when one is chosen.
  await dialog.change("labels", "unicorn");
  assert.deepEqual(shown(), ["Liver", "Spleen", "Right kidney"]);
  await dialog.choose("Spleen");
  assert.equal(elements.labels.value, "unicorn, Spleen");
  await dialog.choose("Spleen");
  await dialog.change("labels", "liver, right_kidney ,  Liver");
  assert.deepEqual(calls.at(-1).body.targets, ["liver", "right_kidney"]);
  assert.deepEqual(
    holders["[data-structures]"].chips.map((chip) => chip.pressed),
    ["true", "false", "true"],
  );
  // What is confirmed is the request that was previewed, names and all.
  await dialog.opened.run({ has: () => false });
  const run = calls.at(-2);
  assert.ok(run.path.endsWith("/agents/run"));
  assert.deepEqual(run.body.request.targets, ["liver", "right_kidney"]);
});

test("the names of the Labels field are read once each, as they were typed", () => {
  assert.deepEqual(typedLabels(""), []);
  assert.deepEqual(typedLabels(" , ,"), []);
  assert.deepEqual(typedLabels("Spleen"), ["Spleen"]);
  assert.deepEqual(typedLabels(" spleen ,Left  kidney,, SPLEEN, left_kidney"), [
    "spleen",
    "Left kidney",
  ]);
});

test("Generate masks opens on the project's default model", async () => {
  const usual = {
    ...plan(located),
    first: null,
    remote_models: [],
    targets: ["Liver"],
  };
  const withDefault = (annotation_model_id) => {
    const state = workState();
    state.models.splice(1, 0, { id: "tuned", name: "Liver model · v1" });
    state.agents.models.splice(1, 0, {
      model_id: "tuned",
      label_ids: [1],
      kinds: ["volume3d"],
      remote: false,
    });
    state.project.annotation_model_id = annotation_model_id;
    return state;
  };
  for (const [chosen, expected] of [
    ["tuned", "tuned"],
    // No default, or one that cannot run on these cases: the first model, as before.
    [null, "local"],
    ["gone", "local"],
  ]) {
    const calls = [];
    const dialog = dialogFor(withDefault(chosen), () => usual, calls);
    await agentAction("prepare", null, dialog.ui);
    await settle();
    assert.equal(dialog.elements.first.value, expected);
    assert.deepEqual(calls.at(-1).body.options.model_ids, [expected]);
  }
  // A model that was asked for still wins over the default.
  const calls = [];
  const dialog = dialogFor(withDefault("tuned"), () => usual, calls);
  await agentAction("prepare", { model_ids: ["local"] }, dialog.ui);
  await settle();
  assert.equal(dialog.elements.first.value, "local");
});

test("a model that was trained more than once is listed once, with its versions beside it", async () => {
  const state = workState();
  const version = (id, day) => ({
    id,
    name: "Liver model",
    learner_id: "setup",
    created_at: `2026-12-${day}T09:00:00Z`,
    training_groups: ["g1", "g2"],
  });
  state.models = [
    version("v1", 20),
    { id: "other", name: "Other model" },
    version("v2", 24),
  ];
  state.agents = {
    ...state.agents,
    locators: [],
    segmenters: [],
    models: ["v1", "other", "v2"].map((model_id) => ({
      model_id,
      label_ids: [1],
      kinds: ["volume3d"],
      remote: false,
    })),
  };
  const calls = [];
  const dialog = dialogFor(
    state,
    () => ({ ...plan(located), first: null, remote_models: [], targets: ["Liver"] }),
    calls,
  );
  await agentAction("prepare", null, dialog.ui);
  await settle();
  const menus = () => dialog.holders["[data-models]"].innerHTML;
  // The dialog opens on the newest version, and the model stands once in its menu.
  assert.equal(
    menus(),
    '<label>Model<select data-model-picker="first" aria-label="Model"><option value="v2" selected>Liver model</option><option value="other" >Other model</option></select></label><label>Version<select name="first" aria-label="Version of Liver model"><option value="v2" selected>v2 · 24 Dec 2026 · 2 groups</option><option value="v1" >v1 · 20 Dec 2026 · 2 groups</option></select></label>',
  );
  assert.deepEqual(calls.at(-1).body.options.model_ids, ["v2"]);
  // An older version is chosen in the menu of versions.
  await dialog.change("first", "v1");
  assert.deepEqual(calls.at(-1).body.options.model_ids, ["v1"]);
  assert.ok(menus().includes('<option value="v1" selected>v1 · 20 Dec 2026'));
  // A model without versions holds the field itself and has no second menu.
  dialog.form.listeners.input({
    target: { dataset: { modelPicker: "first" }, value: "other" },
  });
  await settle();
  assert.equal(
    menus(),
    '<label>Model<select data-model-picker="first" name="first" aria-label="Model"><option value="v2" >Liver model</option><option value="other" selected>Other model</option></select></label>',
  );
  assert.deepEqual(calls.at(-1).body.options.model_ids, ["other"]);
  // Back on the trained model, its newest version is the one again.
  await dialog.change("first", "v2");
  assert.ok(menus().includes('<select name="first" aria-label="Version of Liver model">'));
  assert.deepEqual(calls.at(-1).body.options.model_ids, ["v2"]);
});

test("the labels of a comparison are chosen behind their colors", async () => {
  const state = workState();
  state.project.labels[1].color = "#dd8265";
  state.agents = {
    ...state.agents,
    submitted: state.assets.map((asset) => asset.id),
    models: [
      { model_id: "local", label_ids: [1, 2], kinds: ["volume3d"], remote: false },
    ],
  };
  const dialog = dialogFor(state, () => ({
    ...plan(located),
    first: null,
    remote_models: [],
    targets: [],
  }));
  await agentAction("compare", null, dialog.ui);
  await settle();
  assert.equal(
    dialog.holders["[data-structures]"].innerHTML,
    '<label>Labels<select name="target"><option value="" selected>All shared labels</option><option value="1" data-color="#dd8265">Liver</option><option value="2" data-color="">Adrenal &lt;i&gt;</option></select></label>',
  );
});

test("Generate masks opens on the labels, the cases and the model that a prompt named", async () => {
  // One label so far, a model trained for it that is the default, and a pretrained one.
  const work = () => {
    const state = workState();
    state.project.labels = [
      { id: 0, name: "Background" },
      { id: 1, name: "Spleen" },
    ];
    state.project.annotation_model_id = "local";
    state.models = [
      { id: "local", name: "Spleen model" },
      { id: "vista", name: "VISTA3D" },
    ];
    state.agents = {
      ...state.agents,
      locators: [],
      segmenters: [],
      models: [
        { model_id: "local", label_ids: [1], kinds: ["volume3d"], remote: false },
        {
          model_id: "vista",
          label_ids: [1],
          kinds: ["volume3d"],
          remote: false,
          names: ["Liver", "Right kidney"],
        },
      ],
    };
    return state;
  };
  const answer = (body) => ({
    ...plan(located),
    first: null,
    remote_models: [],
    targets: body.targets,
    added: body.targets.filter((name) => name !== "Spleen"),
  });
  const open = async (params) => {
    const calls = [];
    const dialog = dialogFor(work(), answer, calls);
    await agentAction("prepare", params, dialog.ui);
    await settle();
    return { dialog, calls };
  };
  // "Generate masks of liver for two cases with VISTA3D."
  let { dialog, calls } = await open({
    task: "prepare",
    limit: 2,
    targets: ["Liver"],
    model_ids: ["vista"],
  });
  assert.equal(dialog.opened.title, "Generate masks");
  assert.ok(dialog.opened.html.includes('required value="2" min="1" max="100"'));
  assert.equal(dialog.elements.first.value, "vista");
  assert.equal(dialog.elements.labels.value, "Liver");
  assert.deepEqual(calls.at(-1).body.targets, ["Liver"]);
  assert.deepEqual(calls.at(-1).body.options.model_ids, ["vista"]);
  // The plan says that the name becomes a label, before anything is confirmed.
  assert.ok(
    dialog.summary.innerHTML.includes(
      `<p>New in this project: ${labelList([nameTag("Liver")])}.</p>`,
    ),
  );
  assert.equal(dialog.submit.disabled, false);
  assert.equal(calls.filter((call) => call.path.endsWith("/run")).length, 0);

  // Several names and no model: the default does not take them all, so the dialog
  // opens on the first model that does. Names are spelled as the project and the model
  // spell them, each once.
  ({ dialog, calls } = await open({
    task: "prepare",
    limit: 3,
    targets: ["spleen", "right_kidney", "Spleen"],
  }));
  assert.equal(dialog.elements.first.value, "vista");
  assert.equal(dialog.elements.labels.value, "Spleen, Right kidney");
  assert.deepEqual(calls.at(-1).body.targets, ["Spleen", "Right kidney"]);
  assert.ok(
    dialog.summary.innerHTML.includes(
      `<p>New in this project: ${labelList([nameTag("Right kidney")])}.</p>`,
    ),
  );

  // A label that the default model segments stays with the default.
  ({ dialog } = await open({ task: "prepare", targets: ["spleen"] }));
  assert.equal(dialog.elements.first.value, "local");
  assert.equal(dialog.elements.labels.value, "Spleen");

  // A name that no model here lists is still shown, on the default, for the person
  // to choose the model.
  ({ dialog, calls } = await open({ task: "prepare", targets: ["pancreas"] }));
  assert.equal(dialog.elements.first.value, "local");
  assert.equal(dialog.elements.labels.value, "Pancreas");
  assert.deepEqual(calls.at(-1).body.targets, ["Pancreas"]);

  // One name still arrives as it did before there could be several.
  ({ dialog } = await open({ task: "prepare", target: "liver" }));
  assert.equal(dialog.elements.first.value, "vista");
  assert.equal(dialog.elements.labels.value, "Liver");
});

test("a hosted model is shown slices of volumes only, and only to generate masks", async () => {
  const calls = [];
  const state = workState();
  state.assets.push({
    id: "flat",
    name: "Flat",
    kind: "image2d",
    revision: 0,
    annotation_id: null,
  });
  state.agents.preparable.push("flat");
  const dialog = dialogFor(state, () => plan(located), calls);
  await agentAction("prepare", null, dialog.ui);
  dialog.elements.kind = { value: "" };
  await dialog.change("kind", "");
  // With every kind of sample selected the hosted model reads 2D images, as before.
  assert.deepEqual(dialog.elements.first.choices, [
    ["local", "Liver model"],
    ["hosted", "Vision &lt;b&gt; · Remote"],
  ]);
  await dialog.change("first", "hosted");
  assert.ok(!("first" in calls.at(-1).body));
  await dialog.change("kind", "volume3d");
  assert.deepEqual(dialog.elements.first.choices.at(-1), [
    "hosted",
    "Vision &lt;b&gt; · Remote · first annotation",
  ]);
  assert.deepEqual(calls.at(-1).body.first, {
    method: "locate",
    segmenter_id: "medsam",
  });
  await dialog.change("kind", "image2d");
  assert.deepEqual(dialog.elements.first.choices, [
    ["hosted", "Vision &lt;b&gt; · Remote"],
  ]);
  assert.ok(!("first" in calls.at(-1).body));
  // Ranking and second reads never show a volume to a hosted model.
  for (const task of ["rank", "compare"]) {
    const volumes = workState();
    volumes.agents.submitted = volumes.agents.preparable;
    const other = dialogFor(volumes, () => ({ ...plan(located), first: null }));
    other.elements.strategy = { value: "entropy" };
    await agentAction(task, null, other.ui);
    await settle();
    const offered = other.elements.first?.choices || [];
    assert.ok(!offered.some(([id]) => id === "hosted"), task);
  }
});

test("without a local model the dialog says what locating needs", async () => {
  const calls = [];
  const state = workState();
  state.agents.segmenters = [];
  state.agents.models = state.agents.models.slice(1);
  const refusal = new Error(
    "Locating a label needs MedSAM2 or nnInteractive in this project to draw the mask. Add one under Models, or choose Outline every slice under Advanced options.",
  );
  const dialog = dialogFor(
    state,
    (body) => {
      if (body.first.method === "locate") throw refusal;
      return plan(outlined);
    },
    calls,
  );
  await agentAction("prepare", null, dialog.ui);
  await settle();
  // The hosted model is the only choice, and no local model is named in the request.
  assert.equal(dialog.elements.first.value, "hosted");
  assert.deepEqual(calls[0].body.first, { method: "locate" });
  assert.equal(dialog.elements.segmenter, undefined);
  assert.equal(dialog.summary.textContent, refusal.message);
  assert.equal(dialog.submit.disabled, true);
  await assert.rejects(
    dialog.opened.run({ has: () => true }),
    /Wait for the updated preview/,
  );
  await dialog.change("method", "outline");
  assert.ok(dialog.summary.innerHTML.includes("up to 168 images"));
  assert.equal(dialog.submit.disabled, false);
});

test("Generate masks is offered for volumes that only a hosted model can start", () => {
  const state = workState();
  state.agents.models = state.agents.models.slice(1);
  const ids = state.agents.preparable;
  assert.equal(canPredict(state, ids), true);
  // Without a hosted model that can be shown slices there is nothing to offer.
  state.agents.locators = [];
  assert.equal(canPredict(state, ids), false);
  state.agents.locators = ["hosted"];
  // A first annotation is for a volume without an annotation, never for a 2D image.
  for (const asset of state.assets) asset.annotation_id = "annotation";
  assert.equal(canPredict(state, ids), false);
  state.assets[0].annotation_id = null;
  state.assets[0].kind = "image2d";
  assert.equal(canPredict(state, ids), true);
  state.agents.models = [];
  assert.equal(canPredict(state, ids), false);
});
