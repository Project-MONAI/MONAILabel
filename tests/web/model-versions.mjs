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

// Models shows a trained model once, with its versions in the window that its card opens,
// marks no model as a default, and lists the comparisons that New label made.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  modelLibrary,
  modelPicker,
} from "../../packages/server/src/monailabel/server/static/model-library.js";
import {
  modelFamily,
  modelWindow,
} from "../../packages/server/src/monailabel/server/static/model-window.js";
import {
  familyName,
  labelList,
  labelTag,
  modelFamilies,
  versionName,
} from "../../packages/server/src/monailabel/server/static/ui.js";

const model = (id, name, extra = {}) => ({
  id,
  name,
  provider: "monai-unet",
  label_ids: [0, 1],
  config: { spatial_dims: 3 },
  version: 1,
  created_at: "2026-01-01T00:00:00Z",
  ...extra,
});
// The versions of one training setup, a few days apart, each trained on more groups.
const version = (number, extra = {}) =>
  model(`v${number}`, "Spleen local model", {
    learner_id: "setup",
    mode: number === 1 ? "scratch" : "continue",
    parent_id: number === 1 ? null : `v${number - 1}`,
    state_key: `v${number}`,
    snapshot_id: "snapshot",
    created_at: `2026-12-${17 + number * 3}T09:00:00Z`,
    training_groups: Array.from(
      { length: 4 + number * 2 },
      (_, index) => `group-${index}`,
    ),
    ...extra,
  });
const evaluation = (candidate, dice, extra = {}) => ({
  id: `evaluation-${candidate}`,
  candidate_id: candidate,
  baseline_id: "vista",
  candidate: { per_class: { 1: dice } },
  baseline: { per_class: { 1: 1 } },
  eligible_labels: [],
  validation_assets: ["a", "b", "c", "d", "e"],
  evaluation_version_id: null,
  created_at: "2026-12-27T12:00:00Z",
  metrics: {},
  ...extra,
});
// A row of the Held-out Dice table: the label behind its dot, then each model's Dice.
const scoredRow = (name, ours, theirs) =>
  new RegExp(
    `<td><span class="label-tag"><svg class="label-dot[^>]*>.*?</svg>${name}</span></td><td>${ours.replace(".", "\\.")}</td><td>${theirs.replace(".", "\\.")}</td>`,
  );
// The comparison that New label made of a version, as its job keeps it.
const compared = (id, modelId, at, extra = {}) => ({
  id,
  kind: "label_compare",
  status: "succeeded",
  created_at: at,
  request: { label_id: 1, model_id: modelId, user_id: "u" },
  result: {
    comparison_id: `comparison-${id}`,
    model_id: modelId,
    dice: 0.875,
    first_dice: 0.9,
    first_cases: 5,
    held_out_cases: 5,
    held_out_groups: 5,
    ...extra,
  },
});

// A project with a specialist, a local model that was trained three times and one that
// was trained once. The project still records defaults: the page shows none of them.
function workspace(tab, extra = {}) {
  return {
    modelsTab: tab,
    modelVersions: {},
    context: {},
    project: {
      id: "p",
      annotation_model_id: "vista",
      defaults: { 1: "v2" },
      labels: [
        { id: 0, name: "Background" },
        { id: 1, name: "Spleen" },
        { id: 2, name: "Liver <b>" },
      ],
    },
    models: [
      model("vista", "VISTA3D", {
        provider: "vista3d",
        preset: "vista3d",
        read_only: true,
        label_ids: [0],
        config: {},
      }),
      version(1),
      version(2),
      model("liver", "Liver local model", {
        learner_id: "liver-setup",
        mode: "scratch",
        label_ids: [0, 2],
        state_key: "liver",
        snapshot_id: "snapshot",
        training_groups: ["a"],
      }),
      version(3),
    ],
    learners: [
      {
        id: "setup",
        name: "Spleen local model",
        recipe: "monai-unet",
        label_ids: [0, 1],
        config: {},
      },
      {
        id: "liver-setup",
        name: "Liver local model",
        recipe: "monai-unet",
        label_ids: [0, 2],
        config: {},
      },
    ],
    recipes: [{ id: "monai-unet", name: "U-Net", default_config: {} }],
    jobs: [],
    modelSplits: [],
    evaluations: [evaluation("v2", 0.842), evaluation("v3", 0.913)],
    evaluationSets: [],
    evaluationVersions: [],
    assets: [],
    videos: [],
    unitsByAsset: new Map(),
    ...extra,
  };
}
const render = (state, manage = true) =>
  modelLibrary(
    state,
    () => manage,
    () => null,
  );
const cards = (html) => html.split('<article class="card"').slice(1);
const card = (html, id) =>
  cards(html).find((part) => part.includes(`data-model-id="${id}"`));
const evaluated = (html, id) =>
  cards(html).find((part) => part.includes(`data-evaluated-model="${id}"`));
// The window of a model, which its card opens, by one of its versions.
const opened = (state, id, manage = true) =>
  modelWindow(state, modelFamily(state, id), manage);
// The versions that a window lists: each one's value, what it is said as, and whether
// it is the chosen one.
const rows = (body) =>
  [
    ...body.matchAll(
      /<label class="version-row"><input type="radio" name="model-window-version" value="([^"]*)" data-window-version="([^"]*)" aria-label="([^"]*)" (checked)?>/g,
    ),
  ].map(([, value, , said, checked]) => [value, said, Boolean(checked)]);
// One version's row in a window: what stands after its name.
const row = (body, name) =>
  body.match(
    new RegExp(`<span class="version-name">${name}</span>(.*?)</label>`, "s"),
  )[1];
const options = (html) =>
  [
    ...html.matchAll(/<option value="([^"]*)" (selected)?>([^<]*)<\/option>/g),
  ].map(([, value, selected, text]) => [value, text, Boolean(selected)]);
const menu = (html, attribute) =>
  html.match(new RegExp(`<select ${attribute}[^>]*>(.*?)</select>`, "s"))?.[1];

test("the versions of one training setup are one model", () => {
  const state = workspace("annotation");
  const families = modelFamilies(state.models);
  assert.deepEqual(
    families.map((family) => [family.key, family.versions.map((m) => m.id)]),
    [
      ["vista", ["vista"]],
      ["setup", ["v1", "v2", "v3"]],
      ["liver-setup", ["liver"]],
    ],
  );
  // A model with versions is named without one, any other as everywhere else.
  assert.equal(familyName(state.models, families[1]), "Spleen local model");
  assert.equal(familyName(state.models, families[2]), "Liver local model");
  assert.equal(versionName(families[1], state.models[2]), "v2");
  assert.equal(versionName(families[1], state.models[4]), "v3");
});

test("a trained model is one card that says its newest version", () => {
  const html = render(workspace("annotation"));
  assert.equal(cards(html).length, 3);
  assert.equal(card(html, "v1"), undefined);
  assert.equal(card(html, "v2"), undefined);
  const spleen = card(html, "v3");
  assert.match(spleen, /^ data-model-id="v3" data-model-family="setup">/);
  assert.match(spleen, /<h3>Spleen local model<\/h3>/);
  // Two models were trained in the project, however often.
  assert.match(
    html,
    /Project models<span class="model-group-count" aria-label="2 models">2<\/span>/,
  );
  // What it is and where it runs, then its versions in one line: how many, the newest
  // and that one's held-out Dice.
  assert.ok(
    spleen.includes(
      '<p class="model-provenance">Trained in this project · Provider: Local</p>',
    ),
  );
  assert.ok(
    spleen.includes(
      '<p class="model-latest" data-model-versions>3 versions · latest <strong>v3</strong> · Dice <strong>0.913</strong></p>',
    ),
  );
  // A newest version without a score is named without one.
  assert.ok(
    card(render(workspace("annotation", { evaluations: [] })), "v3").includes(
      "data-model-versions>3 versions · latest <strong>v3</strong></p>",
    ),
  );
  // The card has no menu of versions and nothing to unfold. Its window has the rest,
  // and a button opens it for a reader who does not click the card.
  assert.doesNotMatch(
    spleen,
    /<select|<details|<summary|<table|data-action="baseline"|model-version"/,
  );
  assert.ok(
    spleen.includes(
      '<button type="button" class="model-text-action model-open" data-action="model-window" data-id="v3" aria-label="Details of Spleen local model">Details</button>',
    ),
  );
  // The model's one action stays beside it for whoever may manage the project.
  assert.match(
    spleen,
    /class="model-text-action" data-action="manage-training-model" data-id="setup"/,
  );
  const reader = card(render(workspace("annotation"), false), "v3");
  assert.match(reader, /data-action="model-window"/);
  assert.doesNotMatch(reader, /manage-training-model/);
});

test("a trained model's window lists its versions, newest first", () => {
  const state = workspace("annotation");
  const view = opened(state, "v3");
  assert.equal(view.key, "setup");
  assert.equal(view.title, "Spleen local model");
  assert.equal(view.kind, "Trained in this project · 3D U-Net");
  // Any version of the model opens the same window.
  assert.deepEqual(opened(state, "v1"), view);
  assert.deepEqual(opened(state, "setup"), view);
  // Each version with the day it was trained, its groups and its Dice, said in full
  // for a reader who hears the list. The newest is chosen until another one is.
  assert.deepEqual(rows(view.body), [
    [
      "v3",
      "Version 3, trained 26 Dec 2026, on 10 patient groups, held-out Dice 0.913",
      true,
    ],
    [
      "v2",
      "Version 2, trained 23 Dec 2026, on 8 patient groups, held-out Dice 0.842",
      false,
    ],
    ["v1", "Version 1, trained 20 Dec 2026, on 6 patient groups", false],
  ]);
  assert.match(
    view.body,
    /<h3>Versions<span class="model-group-count" data-label-count>3<\/span><\/h3><p class="muted small">Held-out Dice · 0–1, higher is better\. Choose a version to see its comparison\.<\/p>/,
  );
  assert.match(
    view.body,
    /<div class="version-list" role="radiogroup" aria-label="Version of Spleen local model">/,
  );
  // A Dice is a bar on the scale from 0 to 1 beside its figure.
  assert.ok(
    row(view.body, "v3").includes(
      '<span class="version-when">26 Dec 2026</span><span class="version-on">10 patient groups</span><span class="dice"><svg class="dice-bar" viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true"><rect width="91.3" height="8"/></svg><strong>0.913</strong></span>',
    ),
  );
  assert.ok(
    row(view.body, "v1").includes(
      '<span class="dice none">Not compared yet</span><span class="lowest none">—</span>',
    ),
  );
  assert.doesNotMatch(view.body, /style=/);
  // Under the list, what is known of the chosen version: its comparison beside the
  // baseline that is named, how it began, when and on what.
  const detail = view.body.slice(view.body.indexOf('data-version-detail="v3"'));
  assert.match(detail, /<h4>Version 3<\/h4>/);
  assert.ok(
    detail.includes("Its comparison on cases held out from its training"),
  );
  assert.ok(
    detail.includes(
      '<table class="score-table"><thead><tr><th>Label</th><th>This version</th><th>Baseline · VISTA3D</th></tr></thead>',
    ),
  );
  assert.match(detail, scoredRow("Spleen", "0.913", "1.000"));
  assert.match(
    detail,
    /<p class="score-caption">Dataset snapshot · 5 held-out cases<\/p>/,
  );
  assert.ok(
    detail.includes(
      '<dl class="version-facts"><div><dt>How it began</dt><dd>Continued from v2</dd></div><div><dt>Trained</dt><dd>26 December 2026 (UTC)</dd></div><div><dt>Trained on</dt><dd>10 patient groups</dd></div></dl>',
    ),
  );
  assert.match(
    detail,
    /data-action="baseline" data-id="v3"[^>]*>.*Use as evaluation baseline/,
  );
  // The labels it was trained on, in their colors, beside what it is.
  assert.match(
    view.body,
    /<div class="model-window-columns"><section class="model-window-group"><header><h3>About<\/h3>/,
  );
  assert.match(
    view.body,
    /<h3>Labels<span class="model-group-count" data-label-count>1<\/span><\/h3>.*Spleen<\/span><\/p><p class="muted small">The labels this model was trained on\. Every version annotates the same ones\.<\/p>/s,
  );
  assert.ok(
    view.body.includes("<dt>Weights</dt><dd>Local project checkpoint</dd>"),
  );
  // The model's action with where it leads, and the way out.
  assert.match(
    view.footer,
    /^<button type="button" class="secondary" data-action="manage-training-model" data-id="setup">.*Manage model.*<\/button><span class="footer-note">Training, evaluation set, rename and delete<\/span><button type="button" class="primary" data-action="close-dialog">Done<\/button>$/,
  );
  // A reader who may not manage the project has the way out only.
  assert.equal(
    opened(state, "v3", false).footer,
    '<button type="button" class="primary" data-action="close-dialog">Done</button>',
  );
  assert.equal(opened(state, "v3", false).body, view.body);
});

test("the window shows the version that was chosen, and the card the newest", () => {
  const state = workspace("annotation", { modelVersions: { setup: "v1" } });
  const html = render(state);
  assert.equal(cards(html).length, 3);
  // The card is the same whatever is chosen in the window.
  assert.equal(card(html, "v1"), undefined);
  assert.equal(card(html, "v3"), card(render(workspace("annotation")), "v3"));
  const { body } = opened(state, "v3");
  assert.deepEqual(
    rows(body).map(([value, , chosen]) => [value, chosen]),
    [
      ["v3", false],
      ["v2", false],
      ["v1", true],
    ],
  );
  const detail = body.slice(body.indexOf('data-version-detail="v1"'));
  assert.match(detail, /<h4>Version 1<\/h4>/);
  assert.ok(
    detail.includes(
      "<dt>How it began</dt><dd>Trained from scratch</dd></div><div><dt>Trained</dt><dd>20 December 2026 (UTC)</dd></div><div><dt>Trained on</dt><dd>6 patient groups</dd>",
    ),
  );
  // It was never compared: nothing is said to be its comparison.
  assert.ok(detail.includes("No held-out evaluation yet."));
  assert.ok(!detail.includes("Its comparison on cases held out"));
  assert.doesNotMatch(detail, /<table/);
  assert.match(detail, /data-action="baseline" data-id="v1"/);
  // The version that is the baseline of the next comparison says so, and offers nothing.
  state.context = { baseline_id: "v1" };
  const chosen = opened(state, "v3").body;
  assert.match(
    chosen,
    /<span class="baseline-chosen" data-baseline-chosen>.*Evaluation baseline<\/span>/,
  );
  assert.doesNotMatch(chosen, /data-action="baseline"/);
  // A page that is drawn again with what the server has now keeps the choice: a new
  // version joins the list and the chosen one stays.
  const later = {
    ...state,
    context: {},
    models: [...state.models, version(4)],
    evaluations: [...state.evaluations, evaluation("v4", 0.95)],
  };
  assert.deepEqual(
    rows(opened(later, "v3").body).map(([value, , picked]) => [value, picked]),
    [
      ["v4", false],
      ["v3", false],
      ["v2", false],
      ["v1", true],
    ],
  );
  assert.ok(
    card(render(later), "v4").includes(
      "4 versions · latest <strong>v4</strong> · Dice <strong>0.950</strong>",
    ),
  );
  // A version that is gone is not chosen: the window shows the newest again.
  state.modelVersions = { setup: "deleted" };
  assert.match(opened(state, "v3").body, /data-version-detail="v3"/);
  assert.ok(card(render(state), "v3"));
});

test("a model with one version says what fits one, and a model that was added has none", () => {
  const state = workspace("annotation");
  const html = render(state);
  for (const id of ["liver", "vista"])
    assert.doesNotMatch(card(html, id), /<select|data-model-family|versions ·/);
  assert.match(card(html, "liver"), /<h3>Liver local model<\/h3>/);
  // One version is no count and no "latest": the day it was trained.
  assert.ok(
    card(html, "liver").includes(
      '<p class="model-latest" data-model-versions>Trained 1 Jan 2026</p>',
    ),
  );
  assert.doesNotMatch(card(html, "vista"), /data-model-versions/);
  assert.ok(
    card(html, "vista").includes(
      '<p class="model-provenance">Pretrained model · Provider: Local</p>',
    ),
  );
  // Its window has the one version and its detail, and nothing to choose between.
  const liver = opened(state, "liver");
  assert.equal(liver.title, "Liver local model");
  assert.deepEqual(rows(liver.body), [
    ["liver", "Version 1, trained 1 Jan 2026, on 1 patient group", true],
  ]);
  assert.match(
    liver.body,
    /<h3>Versions<span class="model-group-count" data-label-count>1<\/span><\/h3><p class="muted small">Held-out Dice · 0–1, higher is better\.<\/p>/,
  );
  assert.ok(!liver.body.includes("Its comparison on cases held out"));
  assert.ok(liver.body.includes("The labels this model was trained on.</p>"));
  assert.ok(liver.body.includes("<dt>Trained on</dt><dd>1 patient group</dd>"));
  // A name of the project is text in the window, never markup.
  assert.ok(liver.body.includes("Liver &lt;b&gt;"));
  assert.ok(!liver.body.includes("Liver <b>"));
  // A model that was not trained here has no versions. Its window says that it was not
  // compared yet, and it may still be chosen as a baseline.
  const vista = opened(state, "vista");
  assert.equal(vista.kind, "Pretrained model · 3D CT · local");
  assert.doesNotMatch(vista.body, /Versions|version-row|data-version-detail/);
  assert.match(
    vista.body,
    /<h3>Held-out comparison<\/h3><\/header><div class="comparison-empty"><p class="muted">No held-out evaluation yet\. Compare it with another model under Evaluation\.<\/p><button type="button" class="model-text-action" data-action="baseline" data-id="vista">/,
  );
});

test("a version's row and its detail say the Dice that counts", () => {
  // The server reads each evaluation: a Dice counts on the cases whose scored mask did
  // not begin as the model's own. The list, the detail and the card say the same.
  const read = (reading, cases) =>
    workspace("annotation", {
      evaluations: [
        evaluation("v2", 0.842),
        evaluation("v3", 0.913, cases ? { cases } : {}),
      ],
      evaluationReadings: reading
        ? [
            {
              evaluation_id: "evaluation-v3",
              cases: 5,
              candidate: { 1: { dice: 0.913, cases: 5, own: 0 } },
              baseline: { 1: { dice: 1, cases: 5, own: 0 } },
              candidate_mean: 0.913,
              candidate_lowest: 0.871,
              baseline_mean: 1,
              ...reading,
            },
          ]
        : [],
    });
  // The lowest Dice of one case stands beside the mean, and under the table.
  const whole = opened(read({}), "v3").body;
  assert.ok(
    row(whole, "v3").includes(
      '<strong>0.913</strong></span><span class="lowest">0.871</span>',
    ),
  );
  assert.match(rows(whole)[0][1], /held-out Dice 0\.913, lowest case 0\.871$/);
  assert.match(
    whole,
    /<p class="score-caption">Dataset snapshot · 5 held-out cases · lowest case 0\.871<\/p>/,
  );
  // Some of the masks began as the model's own: its Dice on the others.
  const some = read({
    candidate: { 1: { dice: 0.7, cases: 2, own: 3 } },
    candidate_mean: 0.7,
    candidate_lowest: 0.61,
  });
  assert.ok(
    row(opened(some, "v3").body, "v3").includes(
      '<rect width="70.0" height="8"/></svg><strong>0.700</strong></span><span class="lowest">0.610</span>',
    ),
  );
  assert.ok(
    opened(some, "v3").body.includes(
      "<td>0.700<small>on the 2 cases whose accepted masks did not begin as its own</small></td>",
    ),
  );
  assert.ok(
    card(render(some), "v3").includes(
      "latest <strong>v3</strong> · Dice <strong>0.700</strong>",
    ),
  );
  // All of them did: the version was compared, and it has no score.
  const none = read({
    candidate: { 1: { dice: null, cases: 0, own: 5 } },
    candidate_mean: null,
    candidate_lowest: null,
  });
  const unscored = opened(none, "v3").body;
  assert.ok(
    row(unscored, "v3").includes(
      '<span class="dice none">Not scored</span><span class="lowest none">—</span>',
    ),
  );
  assert.equal(
    rows(unscored)[0][1],
    "Version 3, trained 26 Dec 2026, on 10 patient groups",
  );
  assert.ok(
    unscored.includes(
      "<td>Not scored<small>the accepted masks of these cases began as its own</small></td>",
    ),
  );
  assert.ok(!unscored.includes("0.913"));
  assert.doesNotMatch(unscored, /lowest case/);
  assert.ok(
    card(render(none), "v3").includes(
      "data-model-versions>3 versions · latest <strong>v3</strong></p>",
    ),
  );
  // The baseline's own masks are told in its column, as under Evaluation.
  const theirs = read({
    baseline: { 1: { dice: null, cases: 0, own: 5 } },
    baseline_mean: null,
  });
  assert.ok(
    opened(theirs, "v3").body.includes(
      "<td>0.913</td><td>Not scored<small>the accepted masks of these cases began as its own</small></td>",
    ),
  );
  // Without a reading the stored figures stand, each case's own among them.
  const stored = opened(
    read(null, [
      { asset_id: "a", candidate_dice: 0.95 },
      { asset_id: "b", candidate_dice: 0.82 },
      { asset_id: "c", candidate_dice: null },
    ]),
    "v3",
  ).body;
  assert.ok(row(stored, "v3").includes('<span class="lowest">0.820</span>'));
});

test("no model is marked as a default and none is offered as one", () => {
  const marks =
    /Default|default-model|data-action="promote"|eligible for promotion|is the default for|promotion criteria/;
  for (const tab of ["annotation", "training", "evaluation"]) {
    for (const defaults of [{}, { 1: "v2" }, { 1: "v3", 2: "liver" }]) {
      const state = workspace(tab, {
        evaluations: [
          evaluation("v2", 0.842),
          evaluation("v3", 0.913, { eligible_labels: [1] }),
        ],
      });
      state.project.defaults = defaults;
      assert.doesNotMatch(render(state), marks);
      assert.doesNotMatch(render(state, false), marks);
      // Nor in the window of any of them.
      for (const id of ["vista", "v3", "liver"])
        for (const manage of [true, false]) {
          const view = opened(state, id, manage);
          assert.doesNotMatch(view.kind + view.body + view.footer, marks);
        }
    }
  }
  // Nothing in the page's code asks for a default any more.
  const source = (name) =>
    readFileSync(
      new URL(
        `../../packages/server/src/monailabel/server/static/${name}`,
        import.meta.url,
      ),
      "utf8",
    );
  assert.doesNotMatch(source("app.js"), /default-model|"promote"/);
  assert.doesNotMatch(source("learning-controls.js"), /promote/);
  assert.doesNotMatch(source("model-library.js"), /promot|Make default/);
  assert.doesNotMatch(source("model-window.js"), /promot|Make default/);
});

test("Evaluation lists a model once, with the versions that have a score", () => {
  const state = workspace("evaluation");
  const html = render(state);
  assert.equal(cards(html).length, 1);
  // The newest version that was scored, and a menu of the scored ones only.
  const spleen = evaluated(html, "v3");
  assert.match(spleen, /<h3>Spleen local model<\/h3>/);
  assert.deepEqual(
    options(menu(spleen, 'data-model-version="evaluation:setup"')),
    [
      ["v3", "v3 · Dice 0.913 · 26 Dec 2026 · 10 groups", true],
      ["v2", "v2 · Dice 0.842 · 23 Dec 2026 · 8 groups", false],
    ],
  );
  assert.match(spleen, /aria-label="Evaluated version of Spleen local model"/);
  assert.match(spleen, scoredRow("Spleen", "0.913", "1.000"));
  // The version chosen here is kept apart from the one the model's window shows.
  state.modelVersions = { setup: "v1", "evaluation:setup": "v2" };
  const older = evaluated(render(state), "v2");
  assert.match(older, scoredRow("Spleen", "0.842", "1.000"));
  assert.equal(evaluated(render(state), "v3"), undefined);
  assert.match(
    opened({ ...state, modelsTab: "annotation" }, "v3").body,
    /data-version-detail="v1"/,
  );
  // One scored version among several is named in the heading, and has no menu.
  const one = render(
    workspace("evaluation", { evaluations: [evaluation("v2", 0.842)] }),
  );
  assert.match(evaluated(one, "v2"), /<h3>Spleen local model · v2<\/h3>/);
  assert.doesNotMatch(evaluated(one, "v2"), /model-version/);
  // A model that was never scored has no card here.
  assert.equal(
    cards(render(workspace("evaluation", { evaluations: [] }))).length,
    0,
  );
});

test("a model is shown no Dice on masks that began as its own", () => {
  // The server reads each evaluation: a side's Dice counts on the cases whose scored
  // mask did not begin as that model's. The table says what stands, and on how many.
  const table = (reading, dice = 0.842) => {
    const state = workspace("evaluation", {
      evaluations: [evaluation("v2", dice)],
      evaluationReadings: [
        {
          evaluation_id: "evaluation-v2",
          cases: 5,
          candidate: { 1: { dice, cases: 5, own: 0 } },
          baseline: { 1: { dice: 1, cases: 5, own: 0 } },
          candidate_mean: dice,
          baseline_mean: 1,
          ...reading,
        },
      ],
    });
    const page = evaluated(render(state), "v2");
    return page.slice(page.indexOf("<tbody>"), page.indexOf("</tbody>"));
  };
  // The column of the labels is headed so, and each name stands behind its dot.
  const whole = evaluated(
    render(workspace("evaluation", { evaluations: [evaluation("v2", 0.842)] })),
    "v2",
  );
  // The table is marked, so that a name and a figure stay whole beside a note in a card.
  assert.ok(
    whole.includes(
      '<table class="score-table"><thead><tr><th>Label</th><th>This model</th><th>Baseline</th></tr></thead>',
    ),
  );
  assert.ok(!whole.includes("Target"));
  assert.match(whole, scoredRow("Spleen", "0.842", "1.000"));
  // Nothing began as either model's: the stored figures.
  assert.ok(table({}).includes("<td>0.842</td><td>1.000</td>"));
  // Every held-out mask began as the baseline's own. Its 1.000 is no result.
  const none = table({
    baseline: { 1: { dice: null, cases: 0, own: 5 } },
    baseline_mean: null,
  });
  assert.ok(
    none.includes(
      "<td>0.842</td><td>Not scored<small>the accepted masks of these cases began as its own</small></td>",
    ),
  );
  assert.ok(!none.includes("1.000"));
  // Some did: its Dice on the others, and how many they are.
  const some = table({
    baseline: { 1: { dice: 0.94, cases: 2, own: 3 } },
    baseline_mean: 0.94,
  });
  assert.ok(
    some.includes(
      "<td>0.940<small>on the 2 cases whose accepted masks did not begin as its own</small></td>",
    ),
  );
  // The same for the model itself, and the baseline is then read on the cases that
  // the model is scored on.
  const mine = table({
    candidate: { 1: { dice: 0.8, cases: 4, own: 1 } },
    baseline: { 1: { dice: 0.9, cases: 4, own: 0 } },
    candidate_mean: 0.8,
    baseline_mean: 0.9,
  });
  assert.ok(
    mine.includes(
      "<td>0.800<small>on the 4 cases whose accepted masks did not begin as its own</small></td><td>0.900<small>on the 4 cases that this model is scored on</small></td>",
    ),
  );
  // An evaluation of several labels kept one score for a case, so no label's Dice can
  // be read on a part of the cases.
  const pooled = table({
    baseline: { 1: { dice: null, cases: 2, own: 3 } },
    baseline_mean: null,
  });
  assert.ok(
    pooled.includes(
      "Not scored<small>the accepted masks of 3 of these 5 cases began as its own, and this comparison kept one score for all labels of a case</small>",
    ),
  );
  // The version's menu names the Dice that counts, and none where none does.
  const menu = (reading) =>
    render(
      workspace("evaluation", {
        evaluations: [evaluation("v2", 0.842), evaluation("v3", 0.913)],
        evaluationReadings: [
          {
            evaluation_id: "evaluation-v3",
            cases: 5,
            candidate: { 1: { dice: 0.913, cases: 5, own: 0 } },
            baseline: { 1: { dice: 1, cases: 5, own: 0 } },
            candidate_mean: 0.913,
            baseline_mean: 1,
            ...reading,
          },
        ],
      }),
    );
  assert.match(menu({}), /v3 · Dice 0\.913/);
  assert.match(menu({ candidate_mean: 0.7 }), /v3 · Dice 0\.700/);
  assert.doesNotMatch(menu({ candidate_mean: null }), /v3 · Dice/);
});

test("a comparison takes a model once and its version beside it", () => {
  const state = workspace("evaluation");
  const html = render(state);
  const choice = (page, key) => menu(page, `data-context="${key}"`);
  // One entry for each model, which stands for its newest version until one is chosen.
  assert.deepEqual(options(choice(html, "model_id")), [
    ["vista", "VISTA3D", false],
    ["v3", "Spleen local model", false],
    ["liver", "Liver local model", false],
  ]);
  assert.deepEqual(
    options(choice(html, "baseline_id")),
    options(choice(html, "model_id")),
  );
  assert.doesNotMatch(html, /data-context-version/);
  // A model with versions gets a menu of them beside it, the chosen one selected.
  state.context = { model_id: "v2", baseline_id: "vista" };
  const chosen = render(state);
  assert.deepEqual(options(choice(chosen, "model_id")), [
    ["vista", "VISTA3D", false],
    ["v2", "Spleen local model", true],
    ["liver", "Liver local model", false],
  ]);
  assert.match(
    chosen,
    /<select data-context-version="model_id" aria-label="Version of the model to evaluate">/,
  );
  assert.deepEqual(options(menu(chosen, 'data-context-version="model_id"')), [
    ["v3", "v3 · Dice 0.913 · 26 Dec 2026 · 10 groups", false],
    ["v2", "v2 · Dice 0.842 · 23 Dec 2026 · 8 groups", true],
    ["v1", "v1 · 20 Dec 2026 · 6 groups", false],
  ]);
  // A model without versions has none to choose.
  assert.doesNotMatch(chosen, /data-context-version="baseline_id"/);
  state.context = { model_id: "liver", baseline_id: "v3" };
  const other = render(state);
  assert.doesNotMatch(other, /data-context-version="model_id"/);
  assert.match(
    other,
    /<select data-context-version="baseline_id" aria-label="Version of the model to compare against">/,
  );
});

test("a dialog takes a model once and its version beside it", () => {
  const state = workspace("training");
  const only = (...ids) => state.models.filter((m) => ids.includes(m.id));
  // Nothing chosen yet: the first model, which has no version to choose.
  const first = modelPicker(
    state,
    only("vista", "v2", "v3"),
    undefined,
    "parent",
    "Model to start from",
  );
  assert.equal(
    first.model,
    '<select data-model-picker="parent" name="parent" aria-label="Model to start from"><option value="vista" selected>VISTA3D</option><option value="v3" >Spleen local model</option></select>',
  );
  assert.equal(first.version, "");
  // A model with versions: the field is the version, and a version that the dialog
  // cannot use is left out while the others keep their numbers.
  const chosen = modelPicker(
    state,
    only("vista", "v2", "v3"),
    "v3",
    "parent",
    "Model to start from",
  );
  assert.match(
    chosen.model,
    /^<select data-model-picker="parent" aria-label="Model to start from">/,
  );
  assert.equal(
    chosen.version,
    '<select name="parent" aria-label="Version of Spleen local model"><option value="v3" selected>v3 · Dice 0.913 · 26 Dec 2026 · 10 groups</option><option value="v2" >v2 · Dice 0.842 · 23 Dec 2026 · 8 groups</option></select>',
  );
  // One usable version of a model that has more is named with its version.
  const one = modelPicker(state, only("vista", "v2"), "v2", "parent", "Model");
  assert.match(
    one.model,
    /name="parent" aria-label="Model">.*<option value="v2" selected>Spleen local model · v2<\/option>/,
  );
  assert.equal(one.version, "");
  // The training dialog draws both again when another model is chosen.
  const app = readFileSync(
    new URL(
      "../../packages/server/src/monailabel/server/static/app.js",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(
    app,
    /if \(!event\.target\.dataset\.modelPicker\) return;\n\s+startFrom\(event\.target\.value\);/,
  );
  assert.doesNotMatch(app, /toLocaleString\(\)\}<\/option>/);
});

test("the page keeps the version that was chosen for each model", () => {
  const app = readFileSync(
    new URL(
      "../../packages/server/src/monailabel/server/static/app.js",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(app, /modelVersions: \{\},/);
  // A project's choices do not carry over to another project.
  assert.match(app, /state\.modelVersions = \{\};/);
  // The menu of a model under Evaluation and the list in a model's window both choose
  // a version, each under its own key, and the page is drawn again.
  assert.match(
    app,
    /const versionOf =\s+event\.target\.dataset\.modelVersion \|\| event\.target\.dataset\.windowVersion;\n\s+if \(versionOf\) \{\n\s+state\.modelVersions\[versionOf\] = event\.target\.value;\n\s+render\(\);/,
  );
  assert.match(
    app,
    /event\.target\.dataset\.context \|\| event\.target\.dataset\.contextVersion;/,
  );
});

test("a comparison that New label made is listed with its version", () => {
  const state = workspace("evaluation", {
    evaluations: [
      evaluation("v2", 0.875, { created_at: "2026-12-26T12:00:00Z" }),
    ],
    jobs: [
      compared("job-1", "v2", "2026-12-26T09:00:00Z", { dice: 0.61 }),
      compared("job-2", "v2", "2026-12-27T10:00:00Z"),
      // A version that only New label compared is listed too.
      compared("job-3", "v1", "2026-12-25T08:00:00Z", {
        dice: 0.5,
        first_dice: null,
        first_cases: 0,
        held_out_cases: 1,
        held_out_groups: 1,
      }),
      // What did not finish, and what belongs to another model, is no comparison of it.
      { ...compared("job-4", "v2", "2026-12-28T10:00:00Z"), status: "failed" },
      { ...compared("job-5", "v2", "2026-12-28T11:00:00Z"), kind: "evaluate" },
    ],
  });
  const html = render(state);
  const latest = evaluated(html, "v2");
  assert.ok(
    latest.includes(
      "<p><strong>New label comparison</strong> · held-out cases, no baseline</p>",
    ),
  );
  // The newest one, with how many came before it and where the rest is kept.
  assert.ok(
    latest.includes(
      `${labelList([labelTag({ id: 1, name: "Spleen" })])} · Dice 0.875 on 5 held-out cases in 5 patient groups · 27 December 2026 (UTC) · first annotations 0.900 on 5 cases<br>1 earlier comparison of this version. Overview → New label → Record has every comparison of the label and the score each needed.`,
    ),
  );
  assert.ok(!latest.includes("0.610"));
  // Its evaluation against the specialist is listed beside it.
  assert.match(latest, scoredRow("Spleen", "0.875", "1.000"));
  // The menu names each version by its newest score, whoever measured it.
  assert.deepEqual(
    options(menu(latest, 'data-model-version="evaluation:setup"')),
    [
      ["v2", "v2 · Dice 0.875 · 23 Dec 2026 · 8 groups", true],
      ["v1", "v1 · Dice 0.500 · 20 Dec 2026 · 6 groups", false],
    ],
  );
  const only = evaluated(
    render({ ...state, modelVersions: { "evaluation:setup": "v1" } }),
    "v1",
  );
  assert.ok(
    only.includes(
      `${labelList([labelTag({ id: 1, name: "Spleen" })])} · Dice 0.500 on 1 held-out case in 1 patient group · 25 December 2026 (UTC)<br>Overview`,
    ),
  );
  assert.ok(!only.includes("No held-out evaluation yet."));
  // The version's detail in the model's window says the same, and the list names each
  // version by its newest score.
  const annotation = {
    ...state,
    modelsTab: "annotation",
    modelVersions: { setup: "v2" },
  };
  const details = opened(annotation, "v2").body;
  assert.ok(
    details.includes(
      "<p><strong>New label comparison</strong> · held-out cases, no baseline</p>",
    ),
  );
  assert.ok(row(details, "v2").includes("<strong>0.875</strong>"));
  assert.ok(row(details, "v1").includes("<strong>0.500</strong>"));
  assert.ok(row(details, "v3").includes("Not compared yet"));
  // A comparison keeps the lowest Dice of one case since it is recorded. One that was
  // made before has none to show.
  assert.ok(row(details, "v2").includes('<span class="lowest none">—</span>'));
  annotation.jobs = [
    ...state.jobs,
    compared("job-6", "v2", "2026-12-27T11:00:00Z", { lowest_dice: 0.8 }),
  ];
  assert.ok(
    row(opened(annotation, "v2").body, "v2").includes(
      '<span class="lowest">0.800</span>',
    ),
  );
  // A version that only New label compared has its comparison and no table.
  const first = opened({ ...annotation, modelVersions: { setup: "v1" } }, "v1");
  const begun = first.body.slice(
    first.body.indexOf('data-version-detail="v1"'),
  );
  assert.ok(
    begun.includes("Its comparison on cases held out from its training"),
  );
  assert.ok(begun.includes("Dice 0.500 on 1 held-out case in 1 patient group"));
  assert.doesNotMatch(begun, /<table|No held-out evaluation yet/);
  // A model that was never compared says so, as before.
  const none = workspace("annotation", { jobs: [], evaluations: [] });
  assert.ok(opened(none, "v3").body.includes("No held-out evaluation yet."));
  assert.doesNotMatch(card(render(none), "v3"), /Dice/);
  assert.equal(cards(render({ ...none, modelsTab: "evaluation" })).length, 0);
});

test("catalog filters keep families intact and mark services without an endpoint as remote", () => {
  const state = workspace("annotation", { searches: { models: "sPlEen" } });
  state.models[0].supported_targets = ["kidney_left", "spleen"];
  state.models.push(model("remote", "Hosted", { provider: "http-mask", config: {} }));
  state.modelLocation = "local";
  assert.equal(cards(render(state)).length, 2);
  assert.match(card(render(state), "v3"), /3 versions/);
  state.searches.models = "left kidney";
  assert.equal(cards(render(state)).length, 1);
  assert.match(card(render(state), "vista"), /VISTA3D/);
  state.modelLocation = "remote";
  assert.match(render(state), /Reset filters/);
  state.searches.models = "";
  const hosted = card(render(state), "remote");
  assert.match(hosted, /Remote inference/);
  assert.doesNotMatch(hosted, /Provider: Local/);
  assert.equal(cards(render(state)).length, 1);
});
