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
import { generatedMasks } from "../../packages/server/src/monailabel/server/static/agents.js";
import {
  assistantModel,
  jobName,
  modelTitle,
} from "../../packages/server/src/monailabel/server/static/ui.js";
import {
  activity,
  datasets,
  pageSlice,
  reviewQueue,
  visibleAssets,
} from "../../packages/server/src/monailabel/server/static/workspace-lists.js";
import {
  pendingReviews,
  reviewIndex,
  reviewItems,
  reviewStatus,
  reviewSummary,
} from "../../packages/server/src/monailabel/server/static/review-items.js";
import { showDatasets } from "../../packages/server/src/monailabel/server/static/dataset-import.js";
import { evaluationSetAction } from "../../packages/server/src/monailabel/server/static/evaluation-sets.js";

test("dataset filters render evaluation names as text", () => {
  const html = datasets(
    {
      assets: [],
      evaluationSets: [
        { id: "fixed", name: '</option><img src=x onerror="alert(1)">' },
      ],
      searches: { datasets: "" },
      datasetFilter: "all",
      pages: { datasets: 1 },
      selectedFiles: new Set(),
    },
    false,
    () => "pending",
  );
  assert.ok(!html.includes("<img"));
  assert.ok(html.includes("&lt;/option&gt;&lt;img"));
});

function mixedState() {
  const images = Array.from({ length: 11 }, (_, i) => ({
    id: `image-${i}`,
    name: `Image ${i}`,
    group_id: `patient-${i}`,
    kind: i ? "image2d" : "volume3d",
    spatial_shape: [32, 24],
    revision: 0,
    split: "pool",
    created_at: String(i * 2).padStart(2, "0"),
  }));
  const video = {
    id: "clip",
    name: '<img src=x onerror="alert(1)">',
    group_id: "procedure-a",
    kind: "video",
    width: 64,
    height: 48,
    frames: 6,
    duration: 0.8,
    revision: 0,
    split: "pool",
    created_at: "05",
  };
  return {
    ...reviewIndex(),
    assets: images,
    videos: [video],
    evaluationSets: [],
    searches: { datasets: "", review: "" },
    reviewFilter: "pending",
    datasetFilter: "all",
    pages: { datasets: 1, review: 1 },
    selectedFiles: new Set([video.id]),
    context: {},
    roles: ["manager"],
    videoCapabilities: { cvat: true },
  };
}

test("review and cancellation controls match the current project permissions", () => {
  const state = mixedState();
  state.assets[0].annotation_id = "revision";
  state.selectedReviews = new Set(["revision"]);
  state.searches.activity = "";
  state.pages.activity = 1;
  state.activityFilter = "all";
  state.jobs = ["annotate", "train"].map((kind) => ({
    id: kind,
    kind,
    status: "running",
    progress: 0,
    created_at: "2025-01-01",
  }));
  for (const [role, canReview, cancelCount] of [
    ["manager", true, 2],
    ["reviewer", true, 0],
    ["annotator", false, 1],
  ]) {
    state.roles = [role];
    state.cancellableAnnotationJobs = role === "annotator" ? ["annotate"] : [];
    const queue = reviewQueue(
      state,
      () => "pending",
      () => null,
    );
    assert.equal(queue.includes("data-review-selection"), canReview);
    assert.equal(queue.includes("data-review-decision"), canReview);
    assert.equal(
      (activity(state).match(/data-action="cancel"/g) || []).length,
      cancelCount,
    );
  }
});

test("a reviewer can cancel only the model comparison they started", () => {
  const state = mixedState();
  state.searches.activity = "";
  state.pages.activity = 1;
  state.activityFilter = "all";
  state.roles = ["reviewer"];
  state.cancellableAnnotationJobs = [];
  state.user = { id: "reviewer-1" };
  const job = (id, kind, user) => ({
    id,
    kind,
    status: "running",
    progress: 0,
    created_at: "2025-01-01",
    request: { user_id: user },
  });
  state.jobs = [
    job("mine", "model_comparison", "reviewer-1"),
    job("theirs", "model_comparison", "reviewer-2"),
    job("other", "annotate", "reviewer-1"),
  ];
  const html = activity(state);
  assert.deepEqual(
    [...html.matchAll(/data-action="cancel" data-id="([^"]+)"/g)].map(
      (match) => match[1],
    ),
    ["mine"],
  );
  // Without a known account nothing is offered.
  state.user = null;
  assert.ok(!activity(state).includes('data-action="cancel"'));
});

test("mixed samples share one paginated dataset table and selection", () => {
  const state = mixedState();
  const html = datasets(state, true, () => "unannotated");
  assert.equal((html.match(/<table /g) || []).length, 1);
  assert.equal((html.match(/data-file-selection=/g) || []).length, 10);
  assert.ok(html.includes('data-file-selection="clip"'));
  assert.ok(
    html.includes(
      'Select &lt;img src=x onerror=&quot;alert(1)&quot;&gt;" checked',
    ),
  );
  assert.ok(html.includes('data-action="video-open"'));
  assert.ok(html.includes('data-action="ohif"'));
  assert.ok(html.includes('data-action="viewer"'));
  assert.ok(html.includes("1–10 of 12"));
  assert.ok(!html.includes("<img") && !html.includes("Video clips"));
  assert.equal(visibleAssets(state, () => "unannotated")[3].id, "clip");
  state.pages.datasets = 2;
  assert.equal(
    pageSlice(
      visibleAssets(state, () => "unannotated"),
      state,
      "datasets",
    ).length,
    2,
  );
  assert.ok(datasets(state, true, () => "unannotated").includes("11–12 of 12"));
});

test("Datasets and Reviews offer the same two viewers for a volume", () => {
  const state = mixedState();
  state.assets[0].annotation_id = "annotation";
  for (const html of [
    datasets(state, true, () => "pending"),
    reviewQueue(
      state,
      () => "pending",
      () => null,
    ),
  ]) {
    const actions = html.match(
      /<div class="row-actions viewer-actions">(.*?)<\/div>/s,
    )?.[1];
    assert.ok(actions);
    assert.deepEqual(
      [...actions.matchAll(/data-action="([^"]+)"/g)].map((m) => m[1]),
      ["viewer", "ohif"],
    );
  }
});

test("imports reveal the latest samples even after a filtered search on a large dataset", () => {
  const state = mixedState();
  state.searches.datasets = "stale search";
  showDatasets(state, "shared", "last");
  const html = datasets(state, true, () => "unannotated");
  assert.ok(html.includes("11–12 of 12") && html.includes("Image 10"));
  assert.equal(state.pages.datasets, 2);
  assert.equal(state.searches.datasets, "");
});

test("the review queue shows only submitted clips and respects permissions, search and CVAT availability", () => {
  const state = mixedState();
  const queue = (status = "pending") =>
    reviewQueue(
      state,
      () => status,
      () => null,
    );
  state.roles = ["reviewer"];
  assert.ok(!queue().includes("video-inspect"));
  state.videos[0].annotation_id = "revision";
  state.searches.review = "  PROCEDURE-A  ";
  const html = queue();
  assert.ok(html.includes('data-action="video-inspect"'));
  assert.ok(html.includes('data-review-selection="revision"'));
  assert.ok(html.includes("&lt;img") && !html.includes("<img"));
  assert.ok(!html.includes('data-action="video-open"'));
  assert.ok(!queue("accepted").includes("video-inspect"));
  state.roles = ["annotator"];
  assert.ok(!queue().includes("video-inspect"));
  state.roles = ["manager"];
  state.videoCapabilities = {};
  assert.ok(queue().includes("CVAT unavailable"));
  assert.ok(
    !datasets(state, true, () => "pending").includes(
      'data-action="video-open"',
    ),
  );
});

test("a stale running job cannot expose a partial batch as ready for submission", () => {
  const state = mixedState();
  const checks = state.assets.slice(0, 2).map((asset) => ({
    asset_id: asset.id,
    revision: asset.revision,
    proposal_id: "mask-" + asset.id,
  }));
  state.agents = { generated: checks.map((check) => check.proposal_id) };
  state.drafts = [];
  const job = {
    kind: "batch_annotate",
    request: { plan: {} },
    status: "running",
    result: { checks: checks.slice(0, 1) },
  };
  state.jobs = [job];
  assert.deepEqual(generatedMasks(state), []);
  job.status = "succeeded";
  job.result.checks = checks;
  assert.deepEqual(
    generatedMasks(state).map((row) => row.check),
    checks,
  );
});

test("submitted units replace the full source and use the latest decision for each revision", () => {
  const state = mixedState();
  const asset = state.assets[0];
  asset.annotation_id = "whole";
  const units = [
    { id: "a", asset_id: asset.id, annotation_id: "first", name: "A" },
    { id: "b", asset_id: asset.id, annotation_id: "second", name: "B" },
    { id: "c", asset_id: asset.id, name: "C" },
  ];
  Object.assign(
    state,
    reviewIndex(units, [
      { annotation_id: "first", verdict: "changes_requested" },
      { annotation_id: "first", verdict: "accepted" },
    ]),
  );
  const latest = (a) => state.decisionsByAnnotation.get(a.annotation_id);
  const rows = reviewItems(state);
  assert.deepEqual(
    rows.map((a) => a.annotation_id),
    ["first", "second"],
  );
  assert.equal(reviewStatus(state, rows[0], latest), "accepted");
  assert.equal(reviewStatus(state, asset, latest), "pending");
  assert.equal(
    reviewSummary(state, asset, latest),
    "1 accepted · 1 pending · 1 not submitted",
  );
  assert.deepEqual(
    pendingReviews(state, (a) => reviewStatus(state, a, latest)),
    [rows[1]],
  );

  // One unit sent back needs changes; two need them.
  const sentBack = (...annotations) => {
    const index = reviewIndex(
      units,
      annotations.map((annotation_id) => ({
        annotation_id,
        verdict: "changes_requested",
      })),
    );
    return reviewSummary(index, asset, (a) =>
      index.decisionsByAnnotation.get(a.annotation_id),
    );
  };
  assert.equal(
    sentBack("first"),
    "1 pending · 1 needs changes · 1 not submitted",
  );
  assert.equal(sentBack("first", "second"), "2 need changes · 1 not submitted");
});

test("pending reviews count submitted ranges separately, regardless of assignments or filters", () => {
  const state = mixedState();
  const video = state.videos[0];
  video.annotation_id = "whole";
  state.assets[0].annotation_id = "volume";
  state.reviewFilter = "accepted";
  state.searches.review = "other case";
  Object.assign(
    state,
    reviewIndex(
      ["one", "two", "three"].map((id) => ({
        id,
        asset_id: video.id,
        annotation_id: id,
        name: id,
      })),
      [{ annotation_id: "three", verdict: "changes_requested" }],
    ),
  );
  const latest = (a) => state.decisionsByAnnotation.get(a.annotation_id);
  const statusOf = (a) => reviewStatus(state, a, latest);
  assert.equal(statusOf(video), "changes_requested");
  assert.deepEqual(
    pendingReviews(state, statusOf).map((a) => a.annotation_id),
    ["volume", "one", "two"],
  );
});

test("video-only filters, grouping, empty results and viewer permissions use the shared list", () => {
  const state = mixedState();
  state.searches.datasets = "  PROCEDURE-A  ";
  assert.deepEqual(
    visibleAssets(state, () => "unannotated").map((a) => a.id),
    ["clip"],
  );
  state.searches.datasets = "";
  state.datasetFilter = "kind:video";
  assert.deepEqual(
    visibleAssets(state, () => "unannotated").map((a) => a.id),
    ["clip"],
  );
  state.datasetFilter = "set:held-out";
  state.evaluationSets = [
    { id: "held-out", name: "Held out", member_groups: ["procedure-a"] },
  ];
  assert.deepEqual(
    visibleAssets(state, () => "unannotated").map((a) => a.id),
    ["clip"],
  );
  state.datasetFilter = "all";
  state.assets = [];
  const video = datasets(state, true, () => "unannotated");
  assert.ok(video.includes("1–1 of 1"));
  assert.ok(!video.includes('data-action="video-submit"'));
  state.searches.datasets = "missing";
  const empty = datasets(state, true, () => "unannotated");
  assert.ok(empty.includes("No samples match") && empty.includes("0 results"));
  state.searches.datasets = "";
  state.roles = [];
  state.selectedFiles.add("clip");
  const reader = datasets(state, false, () => "unannotated");
  assert.ok(
    reader.includes("data-file-selection") &&
      reader.includes('data-action="export-dataset"') &&
      !reader.includes('data-action="delete-files"') &&
      !reader.includes('data-action="video-open"'),
  );
});

test("video selections cannot be sent to fixed image evaluation endpoints", async () => {
  const state = mixedState();
  state.project = { id: "project" };
  let called = false;
  await assert.rejects(
    evaluationSetAction("evaluation-set-create", null, {
      state,
      api: () => {
        called = true;
      },
    }),
    /video tracking evaluation is not available/,
  );
  assert.equal(called, false);
});

test("adding samples to an evaluation set names the cases and waits for confirmation", async () => {
  const state = mixedState();
  state.project = { id: "project" };
  state.assets[3].name = "<b>Case 3</b>";
  state.selectedFiles = new Set(state.assets.slice(0, 7).map((a) => a.id));
  state.evaluationSets = [
    { id: "set", name: "Held out", version: 4, member_groups: [] },
  ];
  state.evaluationVersions = [];
  const calls = [];
  const notices = [];
  const dialogs = [];
  const ui = {
    state,
    api: async (...call) => calls.push(call),
    modal: (title, html, submit, label) =>
      dialogs.push({ title, html, submit, label }),
    notice: (text) => notices.push(text),
    latestDecision: () => null,
  };
  const { document } = globalThis;
  globalThis.document = { querySelector: () => ({}) };
  try {
    // The list of sets says how many samples the button would reserve.
    await evaluationSetAction("evaluation-sets", null, ui);
    assert.match(dialogs.pop().html, />Add 7 selected samples</);

    await evaluationSetAction("evaluation-set-extend", "set", ui);
    const { title, html, submit, label } = dialogs.pop();
    assert.deepEqual(calls, []);
    assert.equal(title, "Add 7 cases to Held out?");
    assert.equal(label, "Reserve 7 cases");
    assert.equal(html.match(/<li>/g).length, 6);
    assert.match(html, /<li>Image 0<\/li>/);
    assert.match(html, /<li>&lt;b&gt;Case 3&lt;\/b&gt;<\/li>/);
    assert.match(html, /<li>and 2 more<\/li>/);
    assert.match(
      html,
      /all samples of the same patient or slide become evaluation-only and cannot return to training/,
    );

    // Confirming reserves exactly the listed cases and returns to the sets.
    const after = await submit();
    assert.deepEqual(calls, [
      [
        "/projects/project/evaluation-sets/set/extend",
        "POST",
        {
          base_version: 4,
          asset_ids: [...state.selectedFiles],
          include_all: true,
        },
      ],
    ]);
    assert.deepEqual(notices, ["7 cases reserved for evaluation in Held out."]);
    after();
    assert.equal(dialogs.pop().title, "Evaluation sets");

    state.selectedFiles = new Set(["image-1"]);
    await evaluationSetAction("evaluation-set-extend", "set", ui);
    assert.equal(dialogs.pop().label, "Reserve 1 case");
    state.selectedFiles = new Set();
    await assert.rejects(
      evaluationSetAction("evaluation-set-extend", "set", ui),
      /Select image samples in Datasets first\./,
    );
    assert.equal(calls.length, 1);
  } finally {
    globalThis.document = document;
  }
});

test("training versions keep distinct labels across comparisons and agent choices", () => {
  const models = [
    { id: "alpha", name: "Spleen", learner_id: "ct", version: 17 },
    { id: "base", name: "VISTA3D" },
    { id: "beta", name: "Spleen", learner_id: "ct", version: 0 },
  ];
  assert.equal(modelTitle(models, "alpha"), "Spleen · v1");
  assert.equal(modelTitle(models, "beta"), "Spleen · v2");
  assert.equal(modelTitle(models, "base"), "VISTA3D");
  assert.notEqual(modelTitle(models, "archived1"), modelTitle(models, "older"));
});

test("the assistant panel names the model answering in chat and where it runs", () => {
  assert.equal(
    assistantModel({
      provider: "local",
      model: "nvidia/NVIDIA-Nemotron-3-Nano-4B",
    }),
    "NVIDIA-Nemotron-3-Nano-4B · local",
  );
  assert.equal(
    assistantModel({ provider: "openai", model: "gpt-6-astra" }),
    "gpt-6-astra · OpenAI",
  );
  // A gateway's model path is kept whole: its prefix says who serves the model.
  assert.equal(
    assistantModel({ provider: "compatible", model: "aws/anthropic/claude" }),
    "aws/anthropic/claude · custom endpoint",
  );
  assert.equal(assistantModel({ provider: "injected", model: "test" }), "test");
  assert.equal(assistantModel(undefined), "");
});

test("Activity names the job that annotates an area of a slide", () => {
  assert.equal(jobName("annotate_area"), "Area annotation");
  // A kind without a name of its own is shown as its words.
  assert.equal(jobName("some_new_kind"), "some new kind");
});

test("dataset selections stay inspectable across pages, searches and splits", () => {
  const state = mixedState();
  state.assets[10].split = "validation";
  state.selectedFiles.add("image-10");
  const render = () => datasets(state, true, () => "pending");
  assert.match(render(), /2 selected.*1 outside this page/);
  state.searches.datasets = "patient-5";
  assert.match(render(), /2 outside this page.*Show selected/);
  state.searches.datasets = "";
  state.datasetFilter = "selected";
  const selected = render();
  assert.deepEqual(
    visibleAssets(state, () => "pending").map((a) => a.id),
    ["clip", "image-10"],
  );
  assert.doesNotMatch(selected, /outside this page|Show selected/);
  state.selectedFiles.clear();
  state.datasetFilter = "shared";
  assert.match(render(), /11 of 12 samples/);
});

test("selected reviews match saved revisions, including filtered-out decisions", () => {
  const state = mixedState();
  state.assets[0].annotation_id = "one";
  state.assets[1].annotation_id = "two";
  state.selectedReviews = new Set(["two"]);
  const render = () =>
    reviewQueue(
      state,
      (a) => (a.annotation_id === "one" ? "pending" : "accepted"),
      () => null,
    );
  assert.match(render(), /1 selected.*1 outside this page.*Show selected/);
  state.reviewFilter = "selected";
  const selected = render();
  assert.match(selected, /data-review-selection="two"/);
  assert.doesNotMatch(
    selected,
    /data-review-selection="one"|outside this page/,
  );
});
