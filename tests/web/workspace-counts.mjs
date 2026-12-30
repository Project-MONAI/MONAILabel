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
import { agentAction } from "../../packages/server/src/monailabel/server/static/agents.js";
import { corrections } from "../../packages/server/src/monailabel/server/static/corrections.js";
import {
  exportDataset,
  exportProgress,
  reviewedExport,
} from "../../packages/server/src/monailabel/server/static/dataset-export.js";
import {
  importedImages,
  importFiles,
} from "../../packages/server/src/monailabel/server/static/dataset-import.js";
import { importDatasetTemplate } from "../../packages/server/src/monailabel/server/static/dataset-templates.js";
import { openDicomImport } from "../../packages/server/src/monailabel/server/static/dicom-import.js";
import {
  evaluationSetAction,
  evaluationVersionOptions,
} from "../../packages/server/src/monailabel/server/static/evaluation-sets.js";
import { importHostedModel } from "../../packages/server/src/monailabel/server/static/model-import.js";
import { bindReadiness } from "../../packages/server/src/monailabel/server/static/readiness.js";
import { showModelSplit } from "../../packages/server/src/monailabel/server/static/training-evaluation.js";
import { trainingResults } from "../../packages/server/src/monailabel/server/static/training-results.js";
import { bindTrainingSamples } from "../../packages/server/src/monailabel/server/static/training-samples.js";
import { bindTrainingSettings } from "../../packages/server/src/monailabel/server/static/training-settings.js";
import { workAction } from "../../packages/server/src/monailabel/server/static/work.js";
import { sampleDimensions } from "../../packages/server/src/monailabel/server/static/workspace-lists.js";

// Every sentence here is read with a count of one, where "1 images" once stood.

// A page element that takes whatever a dialog does to it and keeps what was
// written, so a sentence can be read back without a browser. Looking a
// selector up twice gives the same element, as a page would.
function element() {
  const found = new Map();
  const child = (selector) => {
    if (!found.has(selector)) found.set(selector, element());
    return found.get(selector);
  };
  const nothing = () => {};
  const self = {
    innerHTML: "",
    textContent: "",
    value: "",
    files: [],
    dataset: {},
    children: [],
    all: {},
    isConnected: true,
    open: true,
    classList: { add: nothing, remove: nothing, toggle: nothing },
    elements: new Proxy(
      {},
      { get: (_, name) => child(`[name="${String(name)}"]`) },
    ),
    querySelector: child,
    closest: child,
    querySelectorAll: (selector) => self.all[selector] || [],
    append: (...nodes) => self.children.push(...nodes),
    replaceChildren: (...nodes) => {
      self.children = nodes;
    },
    insertAdjacentHTML: (position, html) => {
      self.innerHTML += html;
    },
    reportValidity: () => true,
    checkValidity: () => true,
  };
  for (const name of [
    "addEventListener",
    "removeEventListener",
    "dispatchEvent",
    "showModal",
    "close",
    "setAttribute",
  ])
    self[name] = nothing;
  return self;
}

// A workspace page and its dialog: what was opened, asked of the server and said.
function workspace(t, state = {}, answer = () => ({})) {
  const seen = { dialogs: [], messages: [], notices: [] };
  const page = element();
  page.createElement = element;
  globalThis.document = page;
  t.after(() => delete globalThis.document);
  const ui = {
    state: {
      project: {
        id: "p",
        labels: [
          { id: 0, name: "Background" },
          { id: 1, name: "Liver" },
        ],
      },
      roles: ["manager"],
      ...state,
    },
    api: async (...request) => answer(...request),
    modal: (title, html, submit) => seen.dialogs.push({ title, html, submit }),
    field: (label, name) => `<label>${label}<input name="${name}"></label>`,
    selectField: (label, name, choices) =>
      `<label>${label}<select name="${name}">${choices}</select></label>`,
    escapeHTML: String,
    message: (text) => seen.messages.push(text),
    notice: (text) => seen.notices.push(text),
    latestDecision: () => ({ verdict: "accepted" }),
    safely: (work) => work(),
    watch() {},
  };
  const form = page.querySelector("#action-form");
  return { ui, state: ui.state, seen, page, form };
}

// Lets the requests that a dialog started on its own finish.
const settle = () => new Promise((resolve) => setImmediate(resolve));

// FormData reads a real form. These dialogs only pass theirs on, so it is empty here.
function emptyForms(t) {
  const real = globalThis.FormData;
  globalThis.FormData = class {
    *[Symbol.iterator]() {}
  };
  t.after(() => {
    globalThis.FormData = real;
  });
}

// What a submitted form holds. FormData would turn the files into text.
const answers = (values) => ({
  get: (name) => [values[name]].flat()[0] ?? null,
  getAll: (name) => (name in values ? [values[name]].flat() : []),
  has: (name) => name in values,
});
const file = (name) => ({ name, size: 1, lastModified: 0 });

test("importing one file counts one image, and one image with its labels", async (t) => {
  // Every upload is answered at once, as by a server that took the file.
  globalThis.XMLHttpRequest = class {
    upload = {};
    open() {}
    setRequestHeader() {}
    send() {
      this.status = 200;
      this.responseText = JSON.stringify({
        evaluation_set: null,
        covered_labels: [0, 1],
      });
      queueMicrotask(() => this.onload());
    }
  };
  t.after(() => delete globalThis.XMLHttpRequest);
  const w = workspace(t, { evaluationSets: [], searches: {}, pages: {} });
  importFiles(w.ui);
  const { submit } = w.seen.dialogs.pop();
  const image = file("scan.nii.gz"),
    labels = file("scan_mask.nii.gz");

  await submit(answers({ split: "pool", content: "images", images: image }));
  assert.deepEqual(w.seen.messages, ["Imported 1 image."]);
  // A file the project already has adds nothing, and the reply says so.
  assert.equal(importedImages(2, 0), "Imported 2 images.");
  assert.equal(
    importedImages(0, 1),
    "Nothing new was imported: 1 image was already in this project.",
  );
  assert.equal(
    importedImages(1, 2),
    "Imported 1 image; 2 images were already in this project.",
  );
  assert.equal(importedImages(0, 0), "Imported 0 images.");

  w.form.elements.images.files = [image];
  w.form.elements.labels.files = [labels];
  w.form.elements.images.onchange();
  assert.equal(
    w.form.querySelector("[data-pair-status]").textContent,
    "1 image/label pair matched.",
  );

  const row = element();
  row.querySelector("[data-label-value]").value = "1";
  row.querySelector("[data-label-name]").value = "Liver";
  w.page.all["[data-label-rows] .reference-label-row"] = [row];
  await submit(
    answers({ split: "pool", content: "labels", images: image, labels }),
  );
  assert.equal(w.seen.messages.pop(), "Imported 1 image/label pair.");
});

test("planning and the learning advisor count one case, group and regression", async (t) => {
  const plan = {
    fingerprint: "f".repeat(64),
    limit: 1,
    predictions: 2,
    eligible: 1,
    groups: 1,
    targets: [],
    excluded: {},
    remote_models: [],
    timed_cases: 1,
  };
  const advice = {
    learner_id: "setup",
    reason: "Ready to train",
    ready: true,
    training_groups: 1,
    validation_groups: 1,
    new_cases: 1,
    evaluation_id: "evaluation",
    regressions: 1,
    differences: {},
  };
  const w = workspace(
    t,
    {
      assets: [{ id: "a", name: "Case a", kind: "volume3d", revision: 0 }],
      models: [{ id: "local", name: "Liver model" }],
      learners: [{ id: "setup", name: "Liver setup" }],
      jobs: [
        {
          id: "ranking",
          kind: "select",
          result: { items: [{ asset_id: "a", revision: 0 }] },
        },
      ],
      agents: {
        available: ["a"],
        preparable: ["a"],
        submitted: [],
        locators: [],
        segmenters: [],
        models: [
          {
            model_id: "local",
            label_ids: [1],
            kinds: ["volume3d"],
            remote: false,
          },
        ],
      },
    },
    (path) => (path.endsWith("/preview") ? plan : advice),
  );
  const summary = w.form.querySelector(".agent-plan");

  // The cases of a ranking, sent on to be segmented.
  await agentAction("ranked", "ranking", w.ui);
  assert.match(w.seen.dialogs.pop().html, /<p>1 ranked case selected<\/p>/);

  // Ranking by expected correction time says how many timings it has.
  w.form.elements = { strategy: { value: "cost" }, limit: { value: "1" } };
  await agentAction("rank", { strategy: "cost" }, w.ui);
  await settle();
  assert.match(summary.innerHTML, /<p>1 timed correction\. Using diversity/);

  w.form.elements = { learner: { value: "setup" } };
  await agentAction("learn", null, w.ui);
  await settle();
  assert.match(
    summary.innerHTML,
    /<p>1 training group · 1 validation group<\/p><p>1 new or revised training case<\/p>/,
  );
  assert.match(summary.innerHTML, /<p>1 regression<\/p>/);
});

test("correction analytics count one mask, one edit and one minute", async (t) => {
  const w = workspace(t, { models: [], assets: [] }, () => ({
    cases: 1,
    edits: 1,
    active_seconds: 60,
    models: [],
    priorities: [],
  }));
  await corrections(w.ui, () => "");
  assert.match(
    w.seen.dialogs.pop().html,
    /<p>1 current accepted mask with correction records · 1 reported edit · 1 reported active minute<\/p>/,
  );
});

test("an export of one sample counts one sample, group, reference and version", async (t) => {
  const report = {
    asset_ids: ["a"],
    groups: 1,
    references: 1,
    protocol_version: 1,
    fingerprint: "f".repeat(64),
    scoped_samples: 1,
    excluded: {},
    structures: {},
    provenance: {},
  };
  const w = workspace(t, { selectedFiles: new Set(["a"]) }, () => report);
  exportDataset(w.ui);
  assert.match(
    w.seen.dialogs.pop().html,
    /<p>1 selected sample with original images and saved labels\.<\/p>/,
  );

  await reviewedExport(w.ui);
  const release = w.seen.dialogs.pop().html;
  assert.match(
    release,
    /<strong>1 eligible sample · 1 group · 1 accepted reference<\/strong>/,
  );
  assert.match(
    release,
    /<p>1 sample contains reviewed regions or frame ranges only\.<\/p>/,
  );
  report.scoped_samples = 2;
  await reviewedExport(w.ui);
  assert.match(
    w.seen.dialogs.pop().html,
    /<p>2 samples contain reviewed regions or frame ranges only\.<\/p>/,
  );

  exportProgress(
    {
      id: "job",
      status: "succeeded",
      result: { asset_count: 1, annotation_count: 1, filename: "export.zip" },
    },
    w.ui,
  );
  assert.ok(
    w.page
      .querySelector("#export-progress")
      .children.some(
        (line) => line.textContent === "1 sample · 1 saved annotation version",
      ),
  );
});

test("a sample dataset import of one image says one image", async (t) => {
  const template = {
    id: "Task09_Spleen",
    name: "Spleen",
    category: "Radiology",
    kind: "volume3d",
    importable: true,
    has_masks: true,
    sections: ["training", "test"],
    download_bytes: 1e6,
    cached: true,
    channels: [],
    targets: [],
    description: "",
    source_url: "",
    license: "",
  };
  const w = workspace(t, { evaluationSets: [] }, () => [template]);
  const controls = w.form.elements;
  controls.split.value = "pool";
  controls.split.options = [element()];
  controls.amount.options = [element()];
  controls.include_masks.value = "no";
  controls.limit.value = "1";
  await importDatasetTemplate(w.ui);
  const summary = w.page.querySelector("#dataset-import-summary");
  assert.equal(controls.split.value, "combined");
  assert.match(summary.textContent, /at least 2 samples/);
  controls.split.value = "pool";
  controls.split.onchange();
  assert.equal(
    controls.amount.options[0].textContent,
    "Custom subset · 1 sample",
  );
  assert.equal(summary.textContent, "Imports up to 1 image.");
  controls.include_masks.value = "test";
  controls.include_masks.onchange();
  assert.equal(summary.textContent, "Imports up to 1 test image.");
  controls.limit.value = "2";
  controls.include_masks.onchange();
  assert.equal(summary.textContent, "Imports up to 2 test images.");
});

test("a DICOM shortlist of one patient counts one patient ID", async (t) => {
  const w = workspace(t);
  emptyForms(t);
  globalThis.window = { matchMedia: () => ({ matches: false }) };
  t.after(() => delete globalThis.window);
  const connection = {
    id: "archive",
    name: "Archive",
    url: "https://archive.example/dicom-web",
    authentication: "none",
  };
  const series = {
    study_uid: "1.2",
    series_uid: "1.2.3",
    patient_id: "patient-1",
    patient_name: "",
    study_date: "20260101",
    study_description: "",
    series_description: "Abdomen",
    modality: "CT",
    instance_count: 40,
  };
  const api = async (path) =>
    path.endsWith("/search")
      ? { items: [series], truncated: false, excluded: {} }
      : path.endsWith("/connect")
        ? connection
        : { can_add: false, connections: [connection] };
  await openDicomImport({ api, projectId: "p", onImport() {} });
  w.form.onsubmit({ preventDefault() {} });
  await settle();
  w.form.elements.dicomLimit.value = "20";
  w.form.querySelector("#dicom-shortlist").onclick();
  await settle();
  assert.match(
    w.form.querySelector("#dicom-results").innerHTML,
    /<strong>Suggested series<\/strong> · 1 distinct patient ID<p>/,
  );
});

test("evaluation sets count one case and one set", async (t) => {
  const w = workspace(t, {
    evaluationSets: [
      { id: "set", name: "Fixed", member_groups: ["g"], version: 1 },
    ],
    evaluationVersions: [
      {
        id: "v1",
        evaluation_set_id: "set",
        number: 1,
        samples: ["a"],
        created_at: "2026-01-01T00:00:00Z",
      },
    ],
    assets: [{ id: "a", name: "Case a", group_id: "g" }],
    selectedFiles: new Set(["a"]),
  });
  assert.match(
    evaluationVersionOptions(w.state),
    />Fixed · v1 · 1 case<\/option>/,
  );

  await evaluationSetAction("evaluation-sets", "", w.ui);
  const list = w.seen.dialogs.pop().html;
  assert.match(list, /<p>1 evaluation-only case<\/p>/);
  assert.match(
    list,
    /<p class="muted">The case has accepted references\. 1 saved version\./,
  );
  assert.match(list, /<p>v1 · 1 case · /);
  assert.match(list, /<span>1 set · Page 1 of 1<\/span>/);

  await evaluationSetAction("evaluation-set-extend", "set", w.ui);
  assert.match(
    w.seen.dialogs.pop().html,
    /<p>This case and all samples of the same patient or slide become evaluation-only/,
  );

  await evaluationSetAction("evaluation-set-create", "", w.ui);
  assert.match(
    w.seen.dialogs.pop().html,
    /<p class="muted">Reserves the selected sample\. Evaluation-only cases/,
  );
  w.state.selectedFiles.add("b");
  await evaluationSetAction("evaluation-set-create", "", w.ui);
  assert.match(
    w.seen.dialogs.pop().html,
    /<p class="muted">Reserves all 2 selected samples\. Evaluation-only cases/,
  );

  // Two cases are "these cases", and two reserved ones are "all cases".
  w.state.assets.push({ id: "b", name: "Case b", group_id: "g" });
  await evaluationSetAction("evaluation-set-extend", "set", w.ui);
  assert.match(
    w.seen.dialogs.pop().html,
    /<p>These cases and all samples of the same patient or slide become evaluation-only/,
  );
  await evaluationSetAction("evaluation-sets", "", w.ui);
  assert.match(
    w.seen.dialogs.pop().html,
    /<p>2 evaluation-only cases<\/p><p class="muted">All cases have accepted references\./,
  );
});

test("a hosted catalog of one model counts one model, and one hidden", async (t) => {
  const service = {
    id: "hosted",
    name: "Hosted",
    configured: true,
    token_env: "SERVICE_KEY",
  };
  const w = workspace(t, { user: { is_admin: true }, credentials: [] }, (path) =>
    path.endsWith("/model-services")
      ? [service]
      : { models: [{ id: "vision", name: "Vision" }], excluded: 1 },
  );
  await importHostedModel(w.ui, "");
  await settle();
  assert.equal(
    w.form.querySelector("#hosted-import").querySelector("#catalog-status")
      .textContent,
    "1 compatible model. 1 other model hidden.",
  );
});

test("a readiness report of one case counts one case, group and sample", async (t) => {
  const w = workspace(t);
  emptyForms(t);
  bindReadiness(w.form, async () => ({
    ready: true,
    training_groups: 1,
    validation_groups: 1,
    cases: [
      {
        name: "Case a",
        group_id: "g",
        use: "train",
        samples: 1,
        reason: "Accepted",
      },
    ],
  }));
  await w.form.querySelector("#check-training").onclick();
  const report = w.form.querySelector("#training-preview").innerHTML;
  assert.match(
    report,
    /<p>1 training case in 1 group · 0 held out in 1 group · 0 excluded<\/p>/,
  );
  assert.match(report, /<summary>Review 1 case · 1 sample<\/summary>/);
});

test("a model's split of one case each counts one source case", (t) => {
  const w = workspace(t, {
    learners: [{ id: "setup", name: "Liver setup" }],
    modelSplits: [
      {
        learner_id: "setup",
        training_groups: ["g1"],
        training_image_keys: [],
        validation_groups: ["g2"],
        validation_image_keys: [],
        validation_percentage: 20,
      },
    ],
    assets: [
      { id: "a", name: "Case a", group_id: "g1" },
      { id: "b", name: "Case b", group_id: "g2" },
    ],
    evaluationSets: [],
  });
  showModelSplit(w.ui, "setup");
  const split = w.seen.dialogs.pop().html;
  assert.match(split, /<summary>Evaluation · 1 source case<\/summary>/);
  assert.match(split, /<summary>Training · 1 source case<\/summary>/);
});

test("a log of one line is one line", async (t) => {
  const w = workspace(t, { models: [] }, (path) =>
    path.includes("/logs")
      ? {
          entries: [
            {
              created_at: "2026-01-01T00:00:00Z",
              level: "info",
              message: "Started",
            },
          ],
          next_cursor: 1,
          total_lines: 1,
        }
      : { id: "job", status: "succeeded", result: {} },
  );
  const host = w.page.querySelector("[data-training-results]");
  host.querySelector("[data-log-limit]").value = "200";
  trainingResults(
    {
      id: "job",
      kind: "evaluate",
      status: "succeeded",
      request: { candidate_id: "a", baseline_id: "b" },
    },
    { ...w.ui, canManage: () => true },
  );
  await settle();
  assert.equal(
    host.querySelector("[data-log-note]").textContent,
    "Showing 1 of 1 line. Download includes the full log.",
  );
});

test("the sample filters count one selected sample and a limit of one", (t) => {
  const w = workspace(t, {
    assets: [
      {
        id: "a",
        name: "Case a",
        group_id: "g",
        annotation_id: "annotation",
        split: "train",
      },
    ],
    modelSplits: [],
    selectedFiles: new Set(["a"]),
    unitsByAsset: new Map(),
  });
  w.form.elements.training_labels.value = "reviewed";
  w.form.elements.training_scope.value = "selected";
  w.form.elements.training_limit.value = "1";
  bindTrainingSamples(w.form, {
    state: w.state,
    learner: { id: "setup" },
    latestDecision: w.ui.latestDecision,
  });
  assert.equal(
    w.form
      .querySelector("[data-sample-filters]")
      .querySelector("[data-sample-filter-summary]").textContent,
    "Reviewed and accepted · 1 selected sample · up to 1 sample",
  );
});

test("a run of one weight update names one patch, image or slice", () => {
  const size = (controls, units = {}) => {
    const form = element();
    form.elements = controls;
    const output = form.querySelector("[data-training-budget]");
    Object.assign(output.dataset, units);
    bindTrainingSettings(form);
    return output.textContent;
  };
  const one = { value: "1" };
  const run = { run_epochs: one, run_steps_per_epoch: one, run_batch_size: one };
  // The units as the settings of a prompted recipe name them.
  const prompted = {
    unit: "prompted images or slices",
    unitOne: "prompted image or slice",
  };
  assert.equal(size(run), "1 weight update · 1 sampled patch");
  assert.equal(
    size(run, prompted),
    "1 weight update · 1 prompted image or slice",
  );
  assert.equal(
    size({ ...run, run_batch_size: { value: "2" } }, prompted),
    "1 weight update · 2 prompted images or slices",
  );
  // nnU-Net has no batch size to set.
  assert.equal(
    size({ run_epochs: one, run_steps_per_epoch: one }),
    "1 weight update · nnU-Net plans batch and patch sizes",
  );
  assert.equal(
    size({ ...run, run_epochs: { value: "2" } }),
    "2 weight updates · 2 sampled patches",
  );
});

test("checking one saved mask counts one flag, component and mask", async (t) => {
  const w = workspace(
    t,
    {
      assets: [{ id: "a", name: "Case a", annotation_id: "annotation" }],
      unitsByAsset: new Map(),
      assignments: [],
      jobs: [],
      members: [],
      selectedFiles: new Set(),
    },
    () => ({
      revision: 1,
      structures: [
        { name: "Liver", count: 10, fraction: 0.1, components: 1, flags: ["Small"] },
      ],
      // The slice-by-slice findings of the same revision: the first of six found.
      slices: [
        {
          label_id: 1,
          findings: [{ index: 133, text: "3 disconnected regions" }],
          count: 6,
        },
      ],
    }),
  );
  await workAction("quality-check", "", w.ui);
  const checked = w.page.querySelector("[data-quality-results]").innerHTML;
  // The two checks are counted apart: one component here, several regions on a slice there.
  assert.match(
    checked,
    /Case a · revision 1 · Whole image: 1 flag · Slice by slice: 6 shape flags<\/summary>/,
  );
  assert.match(checked, /<small>1 component<\/small>/);
  assert.match(
    checked,
    /<h3>Slice by slice<\/h3><div class="mask-flags"><p>6 shape flags<\/p><p>Liver · 3 disconnected regions \(K 133\)<\/p><p>and 5 more<\/p><\/div>/,
  );
  assert.match(w.seen.dialogs.at(-1).html, /<strong>Slice by slice<\/strong>/);
  assert.equal(
    w.page.querySelector("[data-quality-status]").textContent,
    "Finished checking 1 saved mask.",
  );

  // Assigning a case that someone already has replaces that one assignment.
  w.state.assignments = [
    { id: "earlier", task: "annotate", asset_id: "a", membership_id: "m" },
  ];
  w.state.selectedFiles.add("a");
  await workAction("work-assign", "", w.ui);
  assert.match(
    w.form.querySelector("#assign-member").innerHTML,
    /<p>1 existing assignment will be replaced\.<\/p>/,
  );
});

test("a clip of one frame has one frame", () => {
  assert.equal(
    sampleDimensions({
      kind: "video",
      width: 640,
      height: 480,
      frames: 1,
      duration: 0.04,
    }),
    "640 × 480 · 1 frame · 0.04 s",
  );
});
