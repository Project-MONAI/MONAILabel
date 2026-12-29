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
  changeLines,
  coverageEdit,
  editHeader,
  heldLabels,
  loadChanges,
  loadCoverage,
  loadModelMasks,
  loadPins,
  omittedText,
  overlayPath,
  overlayVoxels,
  pinBody,
  placeName,
  placeText,
  predictionName,
  readChanges,
  readModelMasks,
  runComparison,
  structurePlace,
  whenFree,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/review-aids.js";

// The answers as the server gives them.
const CHANGES = {
  annotation_id: "9a1b",
  revision: 3,
  against: {
    kind: "annotation",
    annotation_id: "77c2",
    revision: 2,
    mask: "/api/annotations/77c2/mask.bin",
  },
  unit: "voxels",
  labels: [
    { label_id: 1, name: "Spleen", added: 1412, removed: 96 },
    { label_id: 2, name: "Liver", added: 0, removed: 0 },
  ],
  places: [
    {
      label_id: 1,
      axis: 2,
      index: 41,
      added: 1300,
      removed: 0,
      position: [118, 92, 41],
    },
    {
      label_id: 1,
      axis: 2,
      index: 42,
      added: 112,
      removed: 96,
      position: [120, 90, 42],
    },
  ],
  omitted: 4,
};
const MASKS = {
  asset_id: "5f0c",
  revision: 3,
  annotation_id: "9a1b",
  origin: {
    proposal_id: "c3d4",
    models: [{ id: "m1", name: "VISTA3D" }],
    label_ids: [1, 2],
    scope: "full",
    base_revision: 0,
    mask: "/api/proposals/c3d4/model-mask.bin",
  },
  predictions: [
    {
      proposal_id: "e5f6",
      models: [{ id: "m2", name: "U-Net v3" }],
      label_ids: [1],
      scope: "full",
      base_revision: 3,
      created_at: "2026-01-01T00:00:00Z",
      mask: "/api/proposals/e5f6/model-mask.bin",
    },
  ],
  models: [{ id: "m2", name: "U-Net v3", label_ids: [1] }],
};
const STRUCTURES = [
  { labelId: 1, name: "Spleen" },
  { labelId: 2, name: "Liver" },
  { labelId: 3, name: "Kidney" },
];

function recorder(answers) {
  const calls = [];
  const request = async (path, body) => {
    calls.push(body === undefined ? path : [path, body]);
    const answer = answers.shift();
    if (answer instanceof Error) throw answer;
    return answer;
  };
  return { calls, request };
}

test("what changed is summarized per label with places to jump to", async () => {
  const { calls, request } = recorder([CHANGES, CHANGES]);
  const changes = await loadChanges(request, "9a1b");
  assert.deepEqual(calls, ["/annotations/9a1b/changes"]);
  assert.deepEqual(changes.against, {
    kind: "annotation",
    id: "77c2",
    revision: 2,
    path: "/annotations/77c2/mask.bin",
  });
  // Only labels that differ are listed.
  assert.deepEqual(changeLines(changes), ["Spleen: 1,412 added, 96 removed"]);
  assert.equal(
    placeName(changes.places[1], changes),
    "Slice 43 · Spleen +112 −96",
  );
  assert.equal(placeText([118, 92, 41]), "Slice 42 · I 118, J 92");
  assert.equal(changes.omitted, 4);
  assert.equal(omittedText(changes), "4 more changed slices are not listed.");
  assert.equal(
    omittedText(readChanges({ ...CHANGES, omitted: 1 })),
    "1 more changed slice is not listed.",
  );
  await loadChanges(request, "9a1b", "c3d4");
  assert.equal(calls[1], "/annotations/9a1b/changes?against_proposal=c3d4");
  // An answer about another revision is refused.
  await assert.rejects(
    loadChanges(recorder([CHANGES]).request, "77c2"),
    /could not be read/,
  );
});

test("a model's mask is named with the changes against it", () => {
  const against = readChanges({
    ...CHANGES,
    against: { kind: "proposal", ...MASKS.predictions[0] },
  }).against;
  assert.deepEqual(against, {
    kind: "proposal",
    id: "e5f6",
    revision: null,
    path: "/proposals/e5f6/model-mask.bin",
  });
});

test("a busy server is asked again before the person is told", async () => {
  const busy = () =>
    Object.assign(new Error("Another mask check is running."), { status: 429 });
  const pauses = [];
  const pause = async (ms) => pauses.push(ms);
  const second = recorder([busy(), CHANGES]);
  assert.equal(
    await whenFree(() => second.request("/changes"), { pause }),
    CHANGES,
  );
  assert.deepEqual(pauses, [1200]);
  // It gives up after three answers, and never repeats another refusal.
  const always = recorder([busy(), busy(), busy(), CHANGES]);
  await assert.rejects(
    whenFree(() => always.request("/changes"), { pause }),
    /Another mask check is running/,
  );
  assert.equal(always.calls.length, 3);
  const stale = recorder([
    Object.assign(new Error("Reload before comparing."), { status: 409 }),
    CHANGES,
  ]);
  await assert.rejects(
    whenFree(() => stale.request("/changes"), { pause }),
    /Reload before comparing/,
  );
  assert.equal(stale.calls.length, 1);
});

test("a first revision has nothing to compare with", () => {
  const first = readChanges({ ...CHANGES, against: null, labels: [] });
  assert.equal(first.against, null);
  assert.deepEqual(changeLines(first), []);
  assert.deepEqual(first.places, []);
});

test("a comparison mask is read only from the address the answer names", () => {
  assert.equal(
    overlayPath("proposal", "c3d4", "/api/proposals/c3d4/model-mask.bin"),
    "/proposals/c3d4/model-mask.bin",
  );
  for (const [kind, id, mask] of [
    ["annotation", "77c2", "/api/annotations/other/mask.bin"],
    [
      "annotation",
      "77c2",
      "https://elsewhere.example/api/annotations/77c2/mask.bin",
    ],
    ["annotation", "77c2", "/api/proposals/77c2/mask.bin"],
    ["annotation", "../77c2", "/api/annotations/../77c2/mask.bin"],
    ["draft", "77c2", "/api/drafts/77c2/mask.bin"],
    ["proposal", undefined, "/api/proposals/undefined/model-mask.bin"],
    // The whole proposal also holds the annotation it was made on.
    ["proposal", "c3d4", "/api/proposals/c3d4/mask.bin"],
  ])
    assert.throws(
      () => overlayPath(kind, id, mask),
      /cannot be shown in the viewer/,
    );
  assert.throws(
    () =>
      readChanges({
        ...CHANGES,
        against: { ...CHANGES.against, mask: "/api/annotations/9a1b/mask.bin" },
      }),
    /cannot be shown in the viewer/,
  );
  // A mask of another size is refused before it reaches the image.
  assert.throws(
    () => overlayVoxels(new Uint8Array(23), [2, 3, 4]),
    /does not fit this image/,
  );
  assert.equal(overlayVoxels(new Uint8Array(24), [2, 3, 4]).length, 24);
});

test("an answer of another shape is refused, not shown in part", () => {
  for (const broken of [
    { ...CHANGES, labels: [{ label_id: 1, name: "Spleen", added: -1 }] },
    { ...CHANGES, places: [{ ...CHANGES.places[0], position: [1, 2] }] },
    { ...CHANGES, places: "all" },
  ])
    assert.throws(() => readChanges(broken), /could not be read/);
  assert.throws(
    () => readModelMasks({ ...MASKS, models: [{ id: "a b", name: "x" }] }),
    /could not be read/,
  );
});

test("model masks list the origin, stored predictions and promptless models", async () => {
  const { calls, request } = recorder([MASKS]);
  const masks = await loadModelMasks(request, "5f0c", 3);
  assert.deepEqual(calls, ["/assets/5f0c/model-masks"]);
  assert.equal(masks.origin.name, "VISTA3D");
  assert.equal(masks.origin.path, "/proposals/c3d4/model-mask.bin");
  assert.deepEqual(
    masks.predictions.map((item) => [item.proposalId, item.name]),
    [["e5f6", "U-Net v3"]],
  );
  assert.deepEqual(masks.models, [{ id: "m2", name: "U-Net v3" }]);
  assert.match(
    predictionName(masks.predictions[0]),
    /^U-Net v3 · 20\d\d-\d\d-\d\d \d\d:\d\d$/,
  );
  assert.equal(predictionName({ name: "U-Net v3", createdAt: "" }), "U-Net v3");
  assert.equal(readModelMasks({ ...MASKS, origin: null }).origin, null);
  // What the server holds for a newer revision is not shown on this one.
  await assert.rejects(
    loadModelMasks(recorder([MASKS]).request, "5f0c", 2),
    /A newer revision was submitted\. Reload the viewer to review it\./,
  );
  await assert.rejects(
    loadModelMasks(recorder([MASKS]).request, "0000", 3),
    /could not be read/,
  );
});

test("a comparison is one explicit job, and a failed one says why", async () => {
  const steps = [];
  const { calls, request } = recorder([
    { id: "j1", status: "queued" },
    { id: "j1", status: "running", progress_message: "Predicting" },
    { id: "j1", status: "succeeded", result: { proposal_id: "e5f6" } },
  ]);
  const proposal = await runComparison(request, "5f0c", "m2", 3, {
    started: (job) => steps.push("job " + job.id),
    progress: (text) => steps.push(text),
    pause: async () => {},
  });
  assert.equal(proposal, "e5f6");
  assert.deepEqual(calls, [
    ["/assets/5f0c/model-masks", { model_id: "m2", base_revision: 3 }],
    "/jobs/j1",
    "/jobs/j1",
  ]);
  assert.deepEqual(steps, [
    "job j1",
    "Running the model for comparison…",
    "Predicting",
  ]);
  const refused = Object.assign(new Error("U-Net needs points or a box."), {
    status: 422,
  });
  await assert.rejects(
    runComparison(recorder([refused]).request, "5f0c", "m2", 3),
    /needs points or a box/,
  );
  await assert.rejects(
    runComparison(
      recorder([{ id: "j2", status: "failed", error: "Out of memory." }])
        .request,
      "5f0c",
      "m2",
      3,
    ),
    /Out of memory/,
  );
  await assert.rejects(
    runComparison(
      recorder([{ id: "j3", status: "cancelled" }]).request,
      "5f0c",
      "m2",
      3,
    ),
    /could not be made: cancelled/,
  );
});

test("coverage shows each structure's state for the saved revision", async () => {
  const answer = {
    asset_id: "5f0c",
    revision: 3,
    annotation_id: "9a1b",
    recordable: true,
    structures: [
      {
        label_id: 1,
        name: "Spleen",
        state: "present",
        count: 15234,
        position: [118, 92, 41],
      },
      { label_id: 2, name: "Liver", state: "absent", count: 0, position: null },
      { label_id: 4, name: "Pancreas", state: "new", count: 0, position: null },
    ],
  };
  const { calls, request } = recorder([answer]);
  const coverage = await loadCoverage(request, "5f0c", 3);
  assert.deepEqual(calls, ["/assets/5f0c/coverage"]);
  assert.equal(coverage.recordable, true);
  assert.deepEqual(
    coverage.structures.map((item) => [item.name, item.state, item.position]),
    [
      ["Spleen", "present", [118, 92, 41]],
      ["Liver", "absent", null],
      // A state this build does not know is shown as not inspected.
      ["Pancreas", "uninspected", null],
    ],
  );
  await assert.rejects(
    loadCoverage(recorder([answer]).request, "5f0c", 4),
    /A newer revision was submitted/,
  );
});

test("a structure is found on the slice where the viewer's mask has most of it", () => {
  // Two by three voxels on each of four slices, I then J then K.
  const shape = [2, 3, 4];
  const mask = new Uint8Array(24);
  const set = (i, j, k, label) => (mask[(i * 3 + j) * 4 + k] = label);
  set(0, 0, 1, 2);
  for (const [i, j] of [
    [0, 1],
    [1, 0],
    [1, 2],
  ])
    set(i, j, 3, 2);
  set(1, 1, 0, 5);
  // The middle one of the three voxels on the largest slice.
  assert.deepEqual(structurePlace(mask, shape, 2), [1, 0, 3]);
  assert.deepEqual(structurePlace(mask, shape, 5), [1, 1, 0]);
  assert.equal(structurePlace(mask, shape, 7), null);
});

test("coverage answers follow the form's rules before anything is sent", () => {
  const mask = Uint8Array.from([0, 1, 1, 0, 3]);
  const held = heldLabels(mask);
  assert.deepEqual([...held], [1, 3]);
  const edit = coverageEdit(
    STRUCTURES,
    { 1: "present", 2: "absent", 3: "uncertain" },
    held,
    { baseRevision: 3, proposalId: "c3d4" },
  );
  assert.deepEqual(edit, {
    base_revision: 3,
    present: [1],
    absent: [2],
    uncertain: [3],
    proposal_id: "c3d4",
  });
  // A reviewer's Good names the decision last seen and carries the comment.
  const accepted = coverageEdit(STRUCTURES, { 1: "present" }, held, {
    baseRevision: 3,
    accept: true,
    decisionId: null,
    comment: "Größe geprüft",
  });
  assert.deepEqual(accepted, {
    base_revision: 3,
    present: [1],
    absent: [],
    uncertain: [],
    accept: true,
    decision_id: null,
    comment: "Größe geprüft",
  });
  assert.equal(/^[\x20-\x7e]*$/.test(editHeader(accepted)), true);
  assert.deepEqual(JSON.parse(editHeader(accepted)), accepted);
  assert.throws(
    () => coverageEdit(STRUCTURES, { 2: "present" }, held, { baseRevision: 3 }),
    /Liver is marked present, but the mask has none of it/,
  );
  assert.throws(
    () => coverageEdit(STRUCTURES, { 1: "absent" }, held, { baseRevision: 3 }),
    /Spleen is marked absent, but the mask still has it/,
  );
  for (const answers of [{}, { 3: "uncertain" }, { 1: "maybe" }])
    assert.throws(
      () => coverageEdit(STRUCTURES, answers, held, { baseRevision: 3 }),
      /Mark at least one label present or absent/,
    );
});

test("pins are listed with their place and what the account may do", async () => {
  const { calls, request } = recorder([
    [
      {
        id: "p1",
        asset_id: "5f0c",
        base_revision: 3,
        position: [118, 92, 41],
        label_id: 1,
        message: "Check the lower pole.",
        help_requested: true,
        author_id: "u1",
        author: "alice",
        project_id: "p0",
        resolved_by: null,
        can_resolve: true,
        current: false,
      },
    ],
  ]);
  const pins = await loadPins(request, "5f0c");
  assert.deepEqual(calls, ["/assets/5f0c/pins"]);
  assert.deepEqual(pins, [
    {
      id: "p1",
      position: [118, 92, 41],
      labelId: 1,
      message: "Check the lower pole.",
      author: "alice",
      help: true,
      current: false,
      canResolve: true,
    },
  ]);
});

test("a new pin needs a comment and a place inside the image", () => {
  const shape = [32, 36, 20];
  assert.deepEqual(
    pinBody(
      { baseRevision: 2, place: [3, 4, 5], message: "  Look here.  " },
      shape,
    ),
    {
      base_revision: 2,
      position: [3, 4, 5],
      label_id: null,
      message: "Look here.",
      help_requested: false,
    },
  );
  assert.equal(
    pinBody(
      { baseRevision: 2, place: [3, 4, 5], message: "How far?", help: true },
      shape,
    ).help_requested,
    true,
  );
  assert.throws(
    () => pinBody({ baseRevision: 2, place: [3, 4, 5], message: " " }, shape),
    /Write a comment or a question/,
  );
  assert.throws(
    () =>
      pinBody(
        { baseRevision: 2, place: [3, 4, 5], message: "x".repeat(1001) },
        shape,
      ),
    /1000 characters/,
  );
  for (const place of [null, [3, 4], [3, 4, 20], [-1, 4, 5], [3.5, 4, 5]])
    assert.throws(
      () => pinBody({ baseRevision: 2, place, message: "Here" }, shape),
      /Choose a location in the image first/,
    );
});
