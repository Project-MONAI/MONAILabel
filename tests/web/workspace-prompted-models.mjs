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
  comparisonRequest,
  promptProtocolNote,
  promptScored,
  scorable,
} from "../../packages/server/src/monailabel/server/static/learning-controls.js";
import { modelLibrary } from "../../packages/server/src/monailabel/server/static/model-library.js";
import {
  modelFamily,
  modelWindow,
} from "../../packages/server/src/monailabel/server/static/model-window.js";
import {
  comparisonHTML,
  resultHTML,
} from "../../packages/server/src/monailabel/server/static/training-results.js";
import {
  trainingSettingLabel,
  trainingSettings,
} from "../../packages/server/src/monailabel/server/static/training-settings.js";
import { dashboard } from "../../packages/server/src/monailabel/server/static/work.js";

const prompts = (scopes, video, volumeOnly = false) => ({
  inputs: { positive_point: "slice", negative_point: "slice", box: "slice" },
  output_scopes: scopes,
  video_scopes: video,
  volume_only: volumeOnly,
});
const model = (id, name, provider, extra = {}) => ({
  id,
  name,
  provider,
  label_ids: [0],
  config: {},
  version: 1,
  created_at: "2026-01-01T00:00:00Z",
  ...extra,
});
// A version of a training setup. Each fine-tuned model here has a setup of its own.
const tuned = (id, name, provider, parent, interaction, learner = "setup") =>
  model(id, name, provider, {
    label_ids: [0, 1],
    state_key: "weights",
    learner_id: learner,
    parent_id: parent,
    mode: "fine_tune",
    snapshot_id: "snapshot",
    interaction,
  });

function workspace(tab, context = {}) {
  return {
    modelsTab: tab,
    context,
    project: {
      id: "p",
      annotation_model_id: null,
      defaults: {},
      labels: [
        { id: 0, name: "Background" },
        { id: 1, name: "Lesion" },
      ],
    },
    models: [
      model("sam", "SAM 2.1", "sam2", {
        preset: "sam2",
        read_only: true,
        interaction: prompts(["current_slice"], ["frame", "range"]),
      }),
      model("medsam", "MedSAM2", "medsam2", {
        preset: "medsam2",
        read_only: true,
        interaction: prompts(["current_slice", "full"], [], true),
      }),
      model("nn", "nnInteractive", "nninteractive", {
        preset: "nninteractive",
        read_only: true,
        interaction: prompts(["current_slice", "full"], [], true),
      }),
      tuned(
        "sam-v1",
        "Lesion prompts",
        "sam2",
        "sam",
        prompts(["current_slice"], ["frame"]),
      ),
      tuned(
        "medsam-v1",
        "Lesion slices",
        "medsam2",
        "medsam",
        prompts(["current_slice"], [], true),
        "slices",
      ),
      model("unet", "Lesion U-Net", "monai-unet", {
        label_ids: [0, 1],
        state_key: "unet",
        mode: "scratch",
        config: { spatial_dims: 2 },
      }),
    ],
    learners: [
      {
        id: "setup",
        name: "Lesion prompts",
        recipe: "sam2",
        label_ids: [0, 1],
        config: { epochs: 6 },
        initial_model_id: "sam",
      },
      {
        id: "slices",
        name: "Lesion slices",
        recipe: "medsam2",
        label_ids: [0, 1],
        config: { epochs: 6 },
        initial_model_id: "medsam",
      },
    ],
    recipes: [
      {
        id: "sam2",
        name: "SAM 2.1 · prompted fine-tuning",
        default_config: { epochs: 6, steps_per_epoch: 25 },
      },
      {
        id: "medsam2",
        name: "MedSAM2 · prompted fine-tuning",
        default_config: { epochs: 6, steps_per_epoch: 25 },
      },
    ],
    jobs: [],
    modelSplits: [],
    evaluations: [],
    evaluationSets: [],
    evaluationVersions: [],
    assets: [],
    videos: [],
    unitsByAsset: new Map(),
  };
}
const card = (html, id) =>
  html.split('<article class="card"').find((part) => part.includes(`data-model-id="${id}"`));
// What the window of a model says: its heading and its groups.
const opened = (state, id) => {
  const view = modelWindow(state, modelFamily(state, id), true);
  return `${view.title} · ${view.kind}${view.body}${view.footer}`;
};

test("only models with a prompt protocol join the automatic ones in a comparison", () => {
  const state = workspace("evaluation");
  const byId = Object.fromEntries(state.models.map((m) => [m.id, m]));
  assert.deepEqual(
    state.models.filter(scorable).map((m) => m.id),
    ["sam", "medsam", "sam-v1", "medsam-v1", "unet"],
  );
  assert.ok(promptScored(byId["sam-v1"]) && promptScored(byId.sam));
  assert.ok(!promptScored(byId.unet) && !promptScored(byId.nn));

  state.context = { model_id: "sam-v1", baseline_id: "sam" };
  assert.deepEqual(comparisonRequest(state), {
    evaluation_set_id: null,
    evaluation_version_id: null,
    candidate_id: "sam-v1",
    baseline_id: "sam",
  });
  for (const [candidate, baseline] of [
    ["sam-v1", "unet"],
    ["unet", "sam"],
  ]) {
    state.context = { model_id: candidate, baseline_id: baseline };
    assert.throws(
      () => comparisonRequest(state),
      /scored differently and cannot be compared\. Compare a fine-tuned version with its base model/,
    );
  }
  state.context = { model_id: "sam-v1", baseline_id: "nn" };
  assert.throws(() => comparisonRequest(state), /Choose two models/);
  state.context = { model_id: "sam", baseline_id: "sam" };
  assert.throws(() => comparisonRequest(state), /Choose different models/);

  const html = modelLibrary(state, () => true, () => null);
  const options = [...html.matchAll(/<option value="([^"]+)"/g)].map((m) => m[1]);
  assert.ok(options.includes("sam-v1") && options.includes("sam"));
  assert.ok(options.includes("unet") && !options.includes("nn"));
});

test("a score from prompts is always shown with its protocol and window", () => {
  assert.equal(promptProtocolNote({ metrics: {} }), "");
  assert.equal(promptProtocolNote(null), "");
  const percentiles = promptProtocolNote({ prompt_protocol: "box-v1" });
  assert.match(percentiles, /Prompt protocol box-v1: .*one tight box/);
  assert.match(percentiles, /each volume’s 0\.5 to 99\.5 percentile intensity range/);
  const fixed = promptProtocolNote({
    prompt_protocol: "<b>box-v1</b>",
    prompt_window: [-100, 300],
  });
  assert.match(fixed, /fixed intensity window -100 to 300/);
  assert.ok(fixed.includes("&lt;b&gt;box-v1") && !fixed.includes("<b>"));

  const state = workspace("evaluation");
  const scores = { mean_dice: 0.91, per_class: { 1: 0.91 } };
  const report = {
    metrics: scores,
    per_class_iou: { 1: 0.84 },
    labels: [{ id: 1, name: "Lesion" }],
    validation_assets: ["a"],
    model_split_id: "setup",
    model_split_version: 1,
    final_loss: null,
  };
  assert.ok(!resultHTML(report, state).includes("data-prompt-protocol"));
  assert.match(
    resultHTML({ ...report, prompt_protocol: "box-v1" }, state),
    /Mean Dice: 0\.910.*data-prompt-protocol>Prompt protocol box-v1/s,
  );
  const comparison = {
    id: "e",
    candidate_id: "sam-v1",
    baseline_id: "sam",
    candidate: scores,
    baseline: { mean_dice: 0.8, per_class: { 1: 0.8 } },
    validation_assets: ["a"],
    eligible_labels: [1],
    cases: [],
  };
  assert.ok(!comparisonHTML(comparison, state).includes("data-prompt-protocol"));
  // A model's Dice on masks that began as its own is no result: the comparison's
  // table gives what the server reads, and says where a model is not scored.
  const scoredLabels = Object.keys(comparison.candidate.per_class);
  const side = (dice, cases, own) => Object.fromEntries(scoredLabels.map((id) => [id, { dice, cases, own }]));
  const read = comparisonHTML(comparison, {
    ...state,
    evaluationReadings: [
      {
        evaluation_id: comparison.id,
        cases: 3,
        candidate: side(0.8, 3, 0),
        baseline: side(null, 0, 3),
        candidate_mean: 0.8,
        baseline_mean: null,
      },
    ],
  });
  assert.ok(read.includes("<tr><th>Mean Dice</th><td>0.800</td><td>Not scored</td></tr>"));
  assert.ok(read.includes("<td>0.800</td><td>Not scored<small>the accepted masks of these cases began as its own</small></td>"));
  assert.match(
    comparisonHTML({ ...comparison, prompt_protocol: "box-v1", prompt_window: [0, 80] }, state),
    /Model comparison.*Prompt protocol box-v1.*fixed intensity window 0 to 80/s,
  );
  state.evaluations = [{ ...comparison, prompt_protocol: "box-v1" }];
  // The model's window shows the comparison with its protocol too.
  assert.match(opened(state, "sam-v1"), /Held-out Dice.*<table class="score-table">.*Prompt protocol box-v1/s);

  // The overview's recent comparisons name the protocol next to the two scores.
  const overview = {
    ...state,
    user: { id: "u", username: "owner" },
    roles: ["manager"],
    assets: [{ id: "a", name: "a.png", revision: 1, annotation_id: null }],
    assignments: [],
    members: [],
    drafts: [],
    agents: null,
  };
  assert.match(dashboard(overview, () => "unannotated"), /<small>vs SAM 2\.1 · box-v1 prompts<\/small>/);
  overview.evaluationReadings = [
    {
      evaluation_id: comparison.id,
      candidate_mean: 0.82,
      candidate_lowest: 0.71,
      baseline_mean: null,
      candidate: side(0.82, 1, 0),
      baseline: side(null, 0, 1),
      cases: 1,
      baseline_excluded: [0],
    },
  ];
  assert.match(dashboard(overview, () => "unannotated"), /<td>0\.820<\/td><td>Not scored<\/td>/);
  overview.jobs = [{ id: "compare1", kind: "evaluate", result: { evaluation_id: comparison.id } }];
  const detail = modelLibrary({ ...overview, modelsTab: "evaluation" }, () => true, () => null);
  assert.match(detail, /Lowest case<\/dt><dd>0\.7100<\/dd>/);
  assert.doesNotMatch(detail, /<dt>Difference/);
  const paired = modelLibrary({
    ...overview,
    modelsTab: "evaluation",
    evaluationReadings: [{
      ...overview.evaluationReadings[0],
      baseline: side(0.8196, 1, 0),
      baseline_mean: 0.8196,
      baseline_excluded: [],
    }],
  }, () => true, () => null);
  assert.ok(paired.includes("<dt>Difference</dt><dd>+0.0004</dd>"));
  assert.match(detail, /data-action="job-details" data-id="compare1".*Inspect cases/);
  const one = { ...comparison, cases: [{ asset_id: "a", revision: 1, candidate_dice: 0.82, baseline_dice: 1 }] };
  const summary = comparisonHTML(one, overview);
  assert.match(summary, /a.png · 0\.820 vs Not scored/);
  assert.match(summary, /reference began as a mask of the baseline/);
  assert.doesNotMatch(summary, /1\.000/);
  overview.evaluationReadings[0].candidate_excluded = [0];
  assert.match(comparisonHTML(one, overview), /a.png · Not scored vs Not scored/);
  overview.evaluations = [comparison];
  assert.match(dashboard(overview, () => "unannotated"), /<small>vs SAM 2\.1<\/small>/);
});

test("fine-tuned versions keep their base's terms and say what they do", () => {
  const state = workspace("annotation");
  const html = modelLibrary(state, () => true, () => null);
  const terms = /research and education only, including fine-tuned versions/;
  assert.match(opened(state, "medsam"), terms);
  assert.match(opened(state, "medsam-v1"), terms);
  assert.doesNotMatch(opened(state, "sam-v1"), /research and education/);
  // A card says that the model was trained here, and the version's detail from what.
  assert.match(card(html, "sam-v1"), /Trained in this project · Provider: Local/);
  assert.match(opened(state, "sam-v1"), /<dt>How it began<\/dt><dd>Fine-tuned from SAM 2\.1<\/dd>/);
  assert.match(opened(state, "medsam-v1"), /<dt>How it began<\/dt><dd>Fine-tuned from MedSAM2<\/dd>/);
  // A version answers one slice; only the base model propagates.
  assert.match(card(html, "medsam-v1"), /Volume slice · local/);
  assert.match(card(html, "medsam"), /3D volume · local/);
  assert.match(opened(state, "medsam-v1"), /Lesion slices · Trained in this project · Volume slice · local/);
  assert.match(opened(state, "medsam-v1"), /Fine-tuned on Lesion\..*use MedSAM2 to propagate/s);
  assert.match(opened(state, "sam-v1"), /use SAM 2\.1 to propagate/);
  assert.match(opened(state, "sam"), /can be fine-tuned into a project model/);
  // Prompted SAM models can be an evaluation baseline; nnInteractive cannot.
  assert.match(opened(state, "sam"), /Use as evaluation baseline/);
  assert.match(opened(state, "sam-v1"), /Use as evaluation baseline/);
  assert.doesNotMatch(opened(state, "nn"), /Use as evaluation baseline|Held-out comparison/);
  // The cards carry none of it.
  assert.doesNotMatch(html, /Use as evaluation baseline|research and education|<details/);

  const training = modelLibrary(workspace("training"), () => true, () => null);
  // A label is listed behind its color.
  assert.match(
    training,
    /SAM 2\.1 · prompted fine-tuning · <span class="label-tag"><svg class="label-dot[^>]*>.*?<\/svg>Lesion<\/span>/,
  );
  assert.match(training, /Fine-tuned interactive model · box and point prompts/);
});

test("one model in a group and one trained version are counted as one", () => {
  const state = workspace("annotation");
  state.models = state.models.filter((m) => !["medsam-v1", "unet"].includes(m.id));
  assert.match(
    modelLibrary(state, () => true, () => null),
    /Project models<span class="model-group-count" aria-label="1 model">1<\/span>/,
  );
  assert.match(
    modelLibrary({ ...state, modelsTab: "training" }, () => true, () => null),
    /<span class="badge[^"]*">1 trained version<\/span>/,
  );
  // A setup that was trained twice is one model with two versions.
  const twice = workspace("annotation");
  twice.models.push(
    tuned("sam-v2", "Lesion prompts", "sam2", "sam-v1", prompts(["current_slice"], ["frame"])),
  );
  assert.match(
    modelLibrary(twice, () => true, () => null),
    /Project models<span class="model-group-count" aria-label="3 models">3<\/span>/,
  );
  assert.match(
    modelLibrary({ ...twice, modelsTab: "training" }, () => true, () => null),
    /<span class="badge[^"]*">2 trained versions<\/span>/,
  );
});

test("run settings for a prompted recipe describe images and slices within its limits", () => {
  const config = {
    epochs: 6,
    steps_per_epoch: 25,
    batch_size: 8,
    learning_rate: 0.0001,
    weight_decay: 0.01,
    seed: 0,
    intensity_window: null,
  };
  const prompted = trainingSettings({ recipe: "medsam2", config });
  assert.match(prompted, /name="run_learning_rate"[^>]* max="0\.001"/);
  assert.match(prompted, /each with a simulated box or click/);
  assert.match(prompted, /data-unit="prompted images or slices"/);
  assert.match(prompted, /data-unit-one="prompted image or slice"/);
  assert.match(prompted, /name="run_intensity_window"/);
  assert.doesNotMatch(prompted, /[Pp]atch/);

  const automatic = trainingSettings({ recipe: "monai-unet", config });
  assert.match(automatic, /name="run_learning_rate"[^>]* max="0\.1"/);
  assert.match(automatic, /data-unit="sampled patches"/);
  assert.match(automatic, /data-unit-one="sampled patch"/);
  assert.match(automatic, /Patches used for each weight update/);
});

test("no training setting names a device", () => {
  // The recommended settings of the recipes that once had one, as the server sends them.
  const settings = {
    "monai-unet": {
      spatial_dims: 3,
      in_channels: 1,
      patch_size: 64,
      channels: [16, 32, 64, 128],
      epochs: 20,
      steps_per_epoch: 32,
      batch_size: 1,
      learning_rate: 0.001,
      weight_decay: 0,
      seed: 42,
      spacing: null,
      intensity_window: null,
    },
    vista3d: {
      patch_size: 128,
      spacing: 1.5,
      epochs: 5,
      steps_per_epoch: 10,
      batch_size: 1,
      learning_rate: 0.00005,
      weight_decay: 0.00001,
      seed: 0,
      label_mapping: {},
    },
    "totalsegmentator-ct": {
      epochs: 5,
      steps_per_epoch: 10,
      batch_size: 1,
      learning_rate: 0.00001,
      weight_decay: 0.00001,
      seed: 0,
      label_mapping: {},
    },
  };
  const state = workspace("training");
  state.recipes = Object.entries(settings).map(([id, default_config]) => ({
    id,
    name: id,
    default_config,
  }));
  state.learners = Object.keys(settings).map((recipe) => ({
    id: recipe,
    name: recipe,
    recipe,
    label_ids: [0, 1],
    config: { epochs: 2 },
  }));
  const setups = modelLibrary(state, () => true, () => null);
  assert.doesNotMatch(setups, /device/i);
  for (const [recipe, config] of Object.entries(settings)) {
    const form = trainingSettings({ recipe, config });
    assert.match(form, /name="run_epochs"/);
    assert.doesNotMatch(form, /device/i);
    // A setup lists every recommended setting it was sent; none is held back.
    const listed = setups
      .split('<article class="card"')
      .find((part) => part.includes(`data-learner-id="${recipe}"`))
      .match(/<dt>/g);
    assert.equal(listed.length, Object.keys(config).length);
  }
  // The page has no name for one either: an unknown key is shown as it is.
  assert.equal(trainingSettingLabel("device"), "device");
  // The U-Net setting that limits a label's pieces has a name of its own.
  assert.equal(trainingSettingLabel("pieces"), "Separate pieces kept");
});
