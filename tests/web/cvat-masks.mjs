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
import { webcrypto } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

import { clearAnnotations } from "../../packages/server/src/monailabel/server/static/cvat-edits.js";
import * as masks from "../../packages/server/src/monailabel/server/static/cvat-masks.js";
import {
  MAX_RUNS,
  fromCvat,
  maskChange,
  maskUndo,
  outline,
  plain,
  toCvat,
} from "../../packages/server/src/monailabel/server/static/cvat-masks.js";

// Three columns and two rows at (10, 20): the middle pixel of the first row is empty.
//   # . #
//   # # #
const MASK = { left: 10, top: 20, width: 3, height: 2, rle: [0, 1, 1, 4] };

test("a mask is CVAT's runs followed by its first and last column and row", () => {
  // CVAT's last column and row are the last ones inside the mask.
  assert.deepEqual(toCvat(MASK), [0, 1, 1, 4, 10, 20, 12, 21]);
  assert.deepEqual(fromCvat(toCvat(MASK)), MASK);
  // Whatever else a keyframe holds stays out of CVAT's points.
  assert.deepEqual(
    toCvat({ ...MASK, frame: 4, outside: false, occluded: true }),
    [0, 1, 1, 4, 10, 20, 12, 21],
  );
  assert.deepEqual(fromCvat([0, 1, 5, 5, 5, 5]), {
    left: 5,
    top: 5,
    width: 1,
    height: 1,
    rle: [0, 1],
  });
});

test("points that are not a mask with pixels give no mask", () => {
  for (const [why, points] of [
    ["no points", null],
    ["a polygon's points", [1, 2, 3, 4, 5]],
    ["no pixel in it", [6, 10, 20, 12, 21]],
    ["an empty run after the first", [0, 1, 0, 5, 10, 20, 12, 21]],
    ["too few pixels", [0, 1, 1, 3, 10, 20, 12, 21]],
    ["too many pixels", [0, 1, 1, 5, 10, 20, 12, 21]],
    ["a part of a pixel", [0, 1, 1.5, 3.5, 10, 20, 12, 21]],
    ["a negative run", [-1, 2, 1, 4, 10, 20, 12, 21]],
    ["a rectangle before the frame", [0, 6, -1, 20, 1, 21]],
    ["a last column before the first", [0, 1, 12, 20, 10, 21]],
    ["a last row before the first", [0, 1, 10, 21, 12, 20]],
    // Two negative sides multiply to the two pixels of its runs.
    ["a rectangle turned inside out", [0, 2, 5, 5, 3, 2]],
  ])
    assert.equal(fromCvat(points), null, why);
  // The page refuses a selected mask no keyframe may hold.
  assert.equal(MAX_RUNS, 100000);
});

test("the edge of a mask is drawn pixel by pixel in frame coordinates", () => {
  // A one-pixel mask is its own edge.
  assert.equal(
    outline({ left: 4, top: 7, width: 1, height: 1, rle: [0, 1] }),
    "M4 7h1v1h-1z",
  );
  // Every pixel of MASK has a neighbour outside it; the empty one splits the first row.
  assert.equal(
    outline(MASK),
    "M10 20h1v1h-1z" + "M12 20h1v1h-1z" + "M10 21h3v1h-3z",
  );
  // The margin CVAT keeps around the frame moves it.
  assert.equal(
    outline({ left: 4, top: 7, width: 1, height: 1, rle: [0, 1] }, 100),
    "M104 107h1v1h-1z",
  );
  // A filled square shows its border only: the pixel in the middle is not drawn.
  assert.equal(
    outline({ left: 0, top: 0, width: 3, height: 3, rle: [0, 9] }),
    "M0 0h3v1h-3z" + "M0 1h1v1h-1z" + "M2 1h1v1h-1z" + "M0 2h3v1h-3z",
  );
  // A hole has an edge of its own: the pixels around it are drawn.
  const ring = {
    left: 0,
    top: 0,
    width: 5,
    height: 5,
    rle: [0, 12, 1, 12],
  };
  assert.equal(
    outline(ring),
    "M0 0h5v1h-5z" +
      "M0 1h1v1h-1z" +
      "M2 1h1v1h-1z" +
      "M4 1h1v1h-1z" +
      "M0 2h2v1h-2z" +
      "M3 2h2v1h-2z" +
      "M0 3h1v1h-1z" +
      "M2 3h1v1h-1z" +
      "M4 3h1v1h-1z" +
      "M0 4h5v1h-5z",
  );
});

const key = (frame, more = {}) => ({
  ...MASK,
  frame,
  outside: false,
  occluded: false,
  ...more,
});
const shape = (clientID, frame, more = {}) => ({
  clientID,
  id: 100 + clientID,
  type: "mask",
  frame,
  label_id: 101,
  group: 0,
  points: [0, 1, 0, 0, 0, 0],
  ...more,
});
const proposal = (more = {}, request = {}) => ({
  keyframes: [key(2), key(3, { occluded: true }), key(4, { outside: true })],
  loss: null,
  ...more,
  request: { client_id: null, seed: { frame: 2 }, ...request },
});

test("a new tracked object becomes one mask on every frame, in a group of its own", () => {
  const draft = {
    shapes: [shape(1, 2, { group: 3 }), shape(2, 3)],
    tracks: [{ clientID: 3, group: 5 }, { clientID: 4 }],
    tags: [],
  };
  const { added, removed } = maskChange(draft, proposal(), 101);
  // Nothing of the draft is replaced by an object that is new.
  assert.deepEqual(removed, []);
  assert.deepEqual(added, [
    {
      type: "mask",
      frame: 2,
      label_id: 101,
      // One more than any group of the draft, a track's included.
      group: 6,
      source: "auto",
      occluded: false,
      outside: false,
      z_order: 0,
      rotation: 0,
      attributes: [],
      elements: [],
      points: [0, 1, 1, 4, 10, 20, 12, 21],
    },
    {
      type: "mask",
      frame: 3,
      label_id: 101,
      group: 6,
      source: "auto",
      occluded: true,
      outside: false,
      z_order: 0,
      rotation: 0,
      attributes: [],
      elements: [],
      points: [0, 1, 1, 4, 10, 20, 12, 21],
    },
    // The keyframe that ends the result is no mask in CVAT: its frame stays empty.
  ]);
  // The first object of an empty draft is not left in the group of brushed masks.
  const empty = { shapes: [], tracks: [], tags: [] };
  assert.equal(maskChange(empty, proposal(), 101).added[0].group, 1);
});

test("a result tracked from a selected mask replaces that object's masks on its frames", () => {
  const draft = {
    shapes: [
      shape(1, 1, { group: 4 }),
      shape(2, 2, { group: 4 }),
      shape(3, 3, { group: 4 }),
      shape(4, 4, { group: 4 }),
      // Another object, another label and another kind of shape stay.
      shape(5, 3, { group: 7 }),
      shape(6, 3, { group: 4, label_id: 102 }),
      shape(7, 3, { group: 4, type: "polygon" }),
    ],
    tracks: [],
    tags: [],
  };
  const from = (more, request = {}) =>
    maskChange(draft, proposal(more, { client_id: 2, ...request }), 101);
  const ids = (change) => change.removed.map((s) => s.clientID);
  // Up to the last frame that shows a mask; frame 1 is before the seed.
  let change = from();
  assert.deepEqual(ids(change), [2, 3]);
  assert.deepEqual(
    change.added.map((s) => [s.frame, s.group]),
    [
      [2, 4],
      [3, 4],
    ],
  );
  // Where the tracker lost the target, no mask stays that nobody tracked.
  change = from({ loss: { frame: 4, stop: 6 } });
  assert.deepEqual(ids(change), [2, 3, 4]);
  // A brushed mask has no group: only the masks without one are its object.
  const brushed = {
    ...draft,
    shapes: [shape(1, 2), shape(2, 3), shape(3, 3, { group: 4 })],
  };
  change = maskChange(brushed, proposal({}, { client_id: 1 }), 101);
  assert.deepEqual(ids(change), [1, 2]);
  assert.deepEqual(
    change.added.map((s) => s.group),
    [0, 0],
  );
});

test("a selected mask that is gone, no mask or of another label applies nothing", () => {
  const draft = {
    shapes: [shape(1, 2), shape(2, 2, { type: "polygon" })],
    tracks: [],
    tags: [],
  };
  for (const [client_id, label] of [
    [9, 101],
    [2, 101],
    [1, 102],
  ])
    assert.throws(
      () => maskChange(draft, proposal({}, { client_id }), label),
      { message: "The selected mask is unavailable. No proposal was applied." },
      `${client_id} ${label}`,
    );
});

test("undoing a mask proposal names what comes back and what goes", () => {
  const previous = {
    shapes: [shape(1, 2), shape(2, 3), shape(3, 3, { type: "polygon" })],
    tracks: [],
    tags: [],
  };
  const draft = {
    shapes: [shape(3, 3, { type: "polygon" }), shape(8, 2), shape(9, 3)],
    tracks: [],
    tags: [],
  };
  const { back, added } = maskUndo(previous, draft);
  assert.deepEqual(
    added.map((s) => s.clientID),
    [8, 9],
  );
  // What comes back is a new shape for CVAT: it carries no number of the old one.
  assert.deepEqual(back, [
    {
      type: "mask",
      frame: 2,
      label_id: 101,
      group: 0,
      points: [0, 1, 0, 0, 0, 0],
    },
    {
      type: "mask",
      frame: 3,
      label_id: 101,
      group: 0,
      points: [0, 1, 0, 0, 0, 0],
    },
  ]);
  // A draft that was not changed has nothing to undo.
  assert.deepEqual(maskUndo(previous, previous), { back: [], added: [] });
});

test("two drafts are the same whatever numbers and order CVAT gave their objects", () => {
  const first = {
    shapes: [shape(1, 2), shape(2, 3)],
    tracks: [{ clientID: 3, id: 7, label_id: 101, shapes: [{ id: 1 }] }],
    tags: [],
  };
  const again = {
    shapes: [shape(12, 3), shape(11, 2)],
    tracks: [{ clientID: 13, label_id: 101, shapes: [{}] }],
    tags: [],
  };
  assert.equal(plain(first), plain(again));
  // Anything else that differs is a different draft.
  for (const other of [
    { ...again, shapes: [shape(12, 3), shape(11, 4)] },
    { ...again, shapes: [shape(12, 3)] },
    { ...again, shapes: [shape(12, 3), shape(11, 2, { points: [0, 2] })] },
    { ...again, tracks: [] },
    { ...again, tags: [{ frame: 0 }] },
  ])
    assert.notEqual(plain(first), plain(other));
});

const LABELS = [
  { id: 101, name: "Grasper", attributes: [] },
  { id: 102, name: "Scissors", attributes: [] },
];

// CVAT's collection as the page uses it for mask shapes. Every shape has a session
// number, a commit adds and removes shapes as one step of its history, and saving
// gives every new shape a number of the server.
function scripted(shapes = []) {
  let count = 0;
  const put = (shape) => ({ ...structuredClone(shape), clientID: ++count });
  let draft = shapes.map(({ clientID: _number, id: _saved, ...s }) => put(s));
  const history = [];
  const commits = [];
  const locked = new Set();
  const job = {
    startFrame: 0,
    stopFrame: 9,
    labels: LABELS,
    annotations: {
      export: async () =>
        structuredClone({ version: 0, tags: [], shapes: draft, tracks: [] }),
      get: async (frame) =>
        draft
          .filter((s) => s.frame === frame)
          .map((s) => ({
            clientID: s.clientID,
            label: LABELS.find((label) => label.id === s.label_id),
            objectType: "shape",
            shapeType: s.type,
            lock: locked.has(s.clientID),
            rotation: 0,
            points: [...s.points],
            occluded: false,
            outside: false,
          })),
      commit: async (appended, removed, frame) => {
        const gone = new Set((removed.shapes ?? []).map((s) => s.clientID));
        for (const number of gone)
          if (!draft.some((s) => s.clientID === number))
            throw new Error("Objects required to be deleted were not found");
        commits.push([(appended.shapes ?? []).length, gone.size, frame]);
        history.push(draft);
        draft = [
          ...draft.filter((s) => !gone.has(s.clientID)),
          ...(appended.shapes ?? []).map(put),
        ];
      },
      save: async () => {
        let next = 9000;
        draft = draft.map((s) => ({ ...s, id: s.id ?? ++next }));
      },
    },
    actions: {
      get: async () => ({ undo: history.map(() => ["commit", 0]), redo: [] }),
      undo: async () => {
        if (history.length) draft = history.pop();
      },
      clear: async () => {
        history.length = 0;
      },
    },
  };
  return {
    job,
    commits,
    locked,
    steps: () => history.length,
    // Frame, label and group of every mask in the draft, in frame order.
    held: () =>
      draft
        .map((s) => [s.frame, s.label_id, s.group])
        .sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]),
    number: (frame, label = 101, group = 0) =>
      draft.find(
        (s) => s.frame === frame && s.label_id === label && s.group === group,
      ).clientID,
  };
}

// A model's result on frames 2–5, a brushed mask on frame 3 and another label's mask.
const DRAFT = [
  ...[2, 3, 4, 5].map((frame) => shape(0, frame, { group: 1 })),
  shape(0, 3),
  shape(0, 3, { label_id: 102, group: 1 }),
];

test("clearing a label on some frames takes its masks off those frames", async () => {
  const cvat = scripted(DRAFT);
  const count = await clearAnnotations(
    cvat.job,
    { start: 3, stop: 5, client_id: null },
    [101],
  );
  assert.equal(count, 3);
  // The label's masks of frames 3 and 4, whoever made them, in one undoable step.
  assert.deepEqual(cvat.commits, [[0, 3, 3]]);
  assert.deepEqual(cvat.held(), [
    [2, 101, 1],
    [3, 102, 1],
    [5, 101, 1],
  ]);
});

test("clearing a selected mask clears its object on the frames, not one frame of it", async () => {
  const cvat = scripted(DRAFT);
  // The mask of frame 2 is selected; the range starts after it.
  const request = { start: 3, stop: 9, client_id: cvat.number(2, 101, 1) };
  assert.equal(await clearAnnotations(cvat.job, request, [101]), 3);
  assert.deepEqual(cvat.commits, [[0, 3, 3]]);
  // The brushed mask of the same label and the other label's mask stay.
  assert.deepEqual(cvat.held(), [
    [2, 101, 1],
    [3, 101, 0],
    [3, 102, 1],
  ]);
  // A locked mask in the range stops all of it.
  const other = scripted(DRAFT);
  other.locked.add(other.number(4, 101, 1));
  await assert.rejects(
    clearAnnotations(
      other.job,
      { start: 2, stop: 9, client_id: other.number(2, 101, 1) },
      [101],
    ),
    {
      message:
        "A requested annotation is unavailable or locked. Unlock it and retry.",
    },
  );
  assert.deepEqual(other.commits, []);
  assert.equal(other.held().length, 6);
});

const bridgeSource = readFileSync(
  new URL(
    "../../packages/server/src/monailabel/server/static/cvat-bridge.js",
    import.meta.url,
  ),
  "utf8",
);
// The page loads the mask helpers from the server; here they are the module itself.
const LOADS = 'import("/static/cvat-masks.js")';

// The page's bridge inside a scripted CVAT that shows one frame.
function editor(shapes = []) {
  const cvat = scripted(shapes);
  const view = { frame: 0, states: [], active: null };
  const show = async () => {
    view.states = await cvat.job.annotations.get(view.frame);
  };
  let ready;
  const window = {
    cvatUI: {
      registerComponent: (register) =>
        register({
          store: {
            subscribe: () => () => {},
            getState: () => ({
              annotation: {
                job: { instance: cvat.job, fetching: false },
                player: {
                  frame: { number: view.frame, data: {}, fetching: false },
                },
                annotations: {
                  activatedStateID: view.active,
                  states: view.states,
                },
              },
            }),
          },
          dispatch: show,
          actionCreators: { changeFrameAsync: () => ({}) },
        }),
    },
  };
  assert.ok(bridgeSource.includes(LOADS));
  runInNewContext(bridgeSource.replaceAll(LOADS, "masks"), {
    window,
    masks,
    document: {
      addEventListener: (_, callback) => {
        ready = callback;
      },
    },
    crypto: { getRandomValues: (bytes) => webcrypto.getRandomValues(bytes) },
  });
  ready();
  return {
    ...cvat,
    bridge: window.monaiVideo,
    async show(frame, active = null) {
      view.frame = frame;
      view.active = active;
      await show();
    },
  };
}
const points = toCvat(MASK);
const tracked = async (bridge, request = {}, more = {}) => ({
  id: "p1",
  ...proposal(more, {
    output: "mask",
    draft_signature: await bridge.snapshot(),
    ...request,
  }),
});

test("a mask is what is selected, and it is sent with its pixels", async () => {
  const view = editor([
    shape(0, 2, { points }),
    shape(0, 3, { points: [...points.slice(0, -4), 0, 0, 0, 0] }),
    shape(0, 4, { points: [6, 0, 0, 2, 1] }),
  ]);
  const { bridge } = view;
  await view.show(2, view.number(2));
  assert.equal(bridge.selection(), `Grasper · mask ${view.number(2)}`);
  const context = await bridge.context();
  assert.equal(context.client_id, view.number(2));
  assert.equal(context.label, 101);
  // Neither a rectangle nor an outline: the pixels themselves.
  assert.deepEqual([context.box, context.points], [null, null]);
  // (Compared as text: the bridge's arrays belong to the page it runs in.)
  assert.equal(JSON.stringify(context.mask), JSON.stringify(MASK));
  // A mask CVAT keeps without pixels, or with a rectangle its runs do not fill.
  for (const frame of [3, 4]) {
    await view.show(frame, view.number(frame));
    await assert.rejects(bridge.context(), {
      message:
        "The selected mask holds no pixels. Draw it again with the brush.",
    });
  }
  // Nothing selected asks for a shape, and names masks among them.
  await view.show(5);
  assert.match(bridge.selection(), /rectangle or polygon track or a mask$/);
  assert.equal((await bridge.context()).mask, null);
});

test("a mask on the frame is an object the panel's inputs can update", async () => {
  const view = editor([
    shape(0, 2, { points }),
    shape(0, 2, { points, label_id: 102 }),
    shape(0, 2, { type: "polygon", points: [1, 1, 5, 1, 5, 5] }),
    shape(0, 6, { points }),
  ]);
  const { bridge } = view;
  await view.show(2);
  const first = view.number(2);
  view.locked.add(view.number(2, 102));
  await view.show(2);
  // Not the locked mask, and not a shape of another kind.
  assert.equal(
    JSON.stringify(bridge.objects()),
    JSON.stringify([{ id: first, label: 101, name: "Grasper", mask: true }]),
  );
  // An object is known as a mask from any frame, and only when it is one.
  await view.show(5);
  assert.equal(JSON.stringify(bridge.objects()), "[]");
  assert.equal(await bridge.mask(first), true);
  assert.equal(await bridge.mask(view.number(6)), true);
  assert.equal(await bridge.mask(first + 2), false);
  assert.equal(await bridge.mask(99), false);
});

test("a mask with more runs than a keyframe holds is refused where it is selected", async () => {
  const runs = Array(masks.MAX_RUNS + 2).fill(1);
  const view = editor([
    shape(0, 0, { points: [...runs, 0, 0, runs.length - 1, 0] }),
  ]);
  await view.show(0, view.number(0));
  await assert.rejects(view.bridge.context(), {
    message:
      "The selected mask is too detailed to track from. Erase its stray pixels or draw a polygon.",
  });
});

test("a mask result goes into the draft as one step and is taken back as one", async () => {
  const view = editor([shape(0, 2, { points }), shape(0, 5, { points })]);
  const { bridge } = view;
  await view.show(2, view.number(2));
  const before = await view.job.annotations.export();
  // A new object: a mask on frames 2 and 3 beside the brushed ones.
  const fresh = await tracked(bridge);
  const number = await bridge.apply(fresh, 101);
  assert.deepEqual(view.commits, [[2, 0, 2]]);
  assert.deepEqual(view.held(), [
    [2, 101, 0],
    [2, 101, 1],
    [3, 101, 1],
    [5, 101, 0],
  ]);
  // What is selected afterwards is the new mask of the frame that is shown.
  assert.equal(number, view.number(2, 101, 1));
  assert.equal(bridge.proposalApplied(), true);
  // Saving is not an edit: the result can still be taken back.
  await view.job.annotations.save();
  assert.equal(await bridge.proposalIsLast(), true);
  await bridge.undoProposal();
  assert.deepEqual(view.commits.at(-1), [0, 2, 2]);
  assert.equal(plain(await view.job.annotations.export()), plain(before));
  // CVAT's own Undo cannot bring the result back.
  assert.equal(view.steps(), 0);
  assert.equal(bridge.proposalApplied(), false);
  assert.deepEqual([...bridge.undoneProposals()], ["p1"]);
});

test("a result tracked from a selected mask replaces it, and undo puts it back", async () => {
  const view = editor([
    shape(0, 2, { points }),
    shape(0, 3, { points }),
    shape(0, 5, { points }),
  ]);
  const { bridge } = view;
  await view.show(2, view.number(2));
  const before = await view.job.annotations.export();
  const from = await tracked(bridge, { client_id: view.number(2) });
  await bridge.apply(from, 101);
  // The masks of frames 2 and 3 are replaced; frame 5 is outside the result.
  assert.deepEqual(view.commits, [[2, 2, 2]]);
  assert.deepEqual(view.held(), [
    [2, 101, 0],
    [3, 101, 0],
    [5, 101, 0],
  ]);
  assert.notEqual(plain(await view.job.annotations.export()), plain(before));
  await bridge.undoProposal();
  assert.equal(plain(await view.job.annotations.export()), plain(before));

  // An edit after the result keeps the result: undo is refused.
  await view.show(2, view.number(2));
  await bridge.apply(await tracked(bridge, { client_id: view.number(2) }), 101);
  await view.job.annotations.commit(
    { shapes: [shape(0, 7, { points })] },
    {},
    7,
  );
  await assert.rejects(bridge.undoProposal(), {
    message:
      "The draft changed after the proposal was applied, so the proposal was not undone and your edits are kept. Use CVAT Undo to step back through them.",
  });
  // A draft edited while the tracker ran takes no result.
  const stale = await tracked(bridge, { client_id: view.number(2) });
  await view.job.annotations.commit(
    { shapes: [shape(0, 8, { points })] },
    {},
    8,
  );
  const commits = view.commits.length;
  await assert.rejects(bridge.apply(stale, 101), {
    message:
      "The CVAT draft changed while tracking. Run tracking again to keep your edits.",
  });
  // A label CVAT does not have, and a selected mask that is gone, apply nothing.
  await assert.rejects(bridge.apply(await tracked(bridge), 999), {
    message: "The proposed tool label is unavailable in this CVAT task.",
  });
  await assert.rejects(
    bridge.apply(await tracked(bridge, { client_id: 4242 }), 101),
    { message: "The selected mask is unavailable. No proposal was applied." },
  );
  assert.equal(view.commits.length, commits);
});

// The editor page around a scripted bridge; the test plays the server.
const settle = () => new Promise(setImmediate);
let pages = 0;
async function page(native, result, models = []) {
  const elements = new Map();
  const $ = (selector) => {
    if (!elements.has(selector))
      elements.set(selector, {
        value: "",
        textContent: "",
        hidden: false,
        disabled: false,
        children: [],
        error: false,
        classList: {
          toggle: (_, on) => (elements.get(selector).error = on),
        },
        append(...nodes) {
          this.children.push(...nodes);
        },
        replaceChildren() {},
        setAttribute() {},
        insertAdjacentHTML() {},
        remove() {},
      });
    return elements.get(selector);
  };
  const posts = [];
  const ticks = [];
  Object.assign(globalThis, {
    document: {
      querySelector: $,
      querySelectorAll: () => [],
      addEventListener() {},
      createElement: () => ({ append() {} }),
    },
    window: { addEventListener() {} },
    location: { pathname: "/cvat/editor-1" },
    Option: class {
      constructor(text, value) {
        Object.assign(this, { text, value });
      }
    },
    setInterval(run) {
      ticks.push(run);
    },
    async fetch(url, { method, body }) {
      if (method === "POST") posts.push({ url, body: JSON.parse(body) });
      const reply = (json) => ({
        ok: true,
        status: 200,
        json: async () => json,
      });
      if (url === "/api/auth/me") return reply({ id: "user-1" });
      if (url === "/api/cvat/editors/editor-1")
        return reply({
          video: { id: "clip", revision: 0, frames: 60, annotation_id: null },
          project: { id: "project", labels: [{ id: 1, name: "Grasper" }] },
          editor: {
            mode: "annotation",
            base_revision: 0,
            label_map: { 1: 101 },
          },
          roles: ["annotator"],
          detection_models: models,
        });
      if (url === "/api/projects/project/decisions") return reply([]);
      if (url === "/api/projects/project/assistant")
        return reply({
          message: "Tracking.",
          job_id: "job-1",
          conversation_id: "c",
        });
      if (url === "/api/jobs/job-1")
        return reply({
          status: "succeeded",
          result: { video_proposal_id: "p1" },
        });
      if (url === "/api/videos/clip/tracking-proposals/p1")
        return reply(result);
      if (url === "/api/videos/clip/editors/editor-1/target")
        return reply({ label_id: 1, refresh: false });
      if (url === "/api/videos/clip/interactive") return reply({ id: "job-1" });
      throw new Error(url);
    },
  });
  await import(
    `../../packages/server/src/monailabel/server/static/cvat.js?masks=${++pages}`
  );
  await settle();
  $("#editor").contentWindow = { monaiVideo: native };
  return {
    $,
    posts,
    messages: () => $("#messages").children.map((node) => node.textContent),
    // What the page does four times a second.
    async tick() {
      for (const run of ticks) run();
      await settle();
    },
    async ask(text) {
      $("#prompt").value = text;
      await $("#chat").onsubmit();
      await settle();
    },
  };
}
// CVAT with one mask selected on frame 2.
const selectedMask = () => {
  const calls = [];
  return {
    calls,
    ready: () => true,
    frame: () => 2,
    hasSelection: () => true,
    selection: () => "Grasper · mask 3",
    objects: () => [],
    configureHints: async () => {},
    snapshot: async () => "s".repeat(64),
    context: async () => ({
      frame: 2,
      client_id: 3,
      label: 101,
      labels: [101],
      box: null,
      points: null,
      mask: MASK,
      occluded: false,
      draft_signature: "s".repeat(64),
    }),
    async apply(...args) {
      calls.push(args);
    },
    ended: async () => [],
    proposalApplied: () => false,
  };
};
const result = (more = {}) => ({
  id: "p1",
  request: { label_id: 1, client_id: 3, output: "mask" },
  keyframes: [key(2), key(3), key(4)],
  loss: null,
  warnings: [],
  ...more,
});

test("the assistant is told the pixels of the selected mask, and the page names the result", async () => {
  const native = selectedMask();
  const tracked = result();
  const view = await page(native, tracked);
  await view.ask("Track this for 3 frames");
  const sent = view.posts.find((post) => post.url.endsWith("/assistant"));
  assert.deepEqual(sent.body.context.video.mask, MASK);
  assert.deepEqual(
    [sent.body.context.video.box, sent.body.context.video.points],
    [null, null],
  );
  assert.equal(sent.body.context.video.client_id, 3);
  assert.deepEqual(native.calls, [[tracked, 101]]);
  assert.equal(
    view.messages().at(-1),
    "Pixel mask updated in your draft on frames 2–4. Review and correct it before submitting.",
  );
  assert.equal(
    view.$("#status").textContent,
    "Annotation added to draft. Use Undo proposal to take it back.",
  );
});

test("a lost mask says to draw the next one: there is no track to continue", async () => {
  const note =
    "2 frames have holes or several parts that an outline cannot show, so the result is a pixel mask on every frame. Correct it with CVAT's brush and eraser.";
  const lost = result({
    request: { label_id: 1, client_id: null, output: "mask" },
    keyframes: [key(2), key(3), key(4, { outside: true })],
    loss: { frame: 4, reason: "absent", stop: 12, time: 0.13 },
    warnings: [note],
  });
  const view = await page(selectedMask(), lost);
  await view.ask("Segment this for 10 frames");
  // The keyframe that ends the result is no frame of it.
  assert.deepEqual(view.messages().slice(-2), [
    "Pixel mask added in your draft on frames 2–3. Review and correct it before submitting.",
    note,
  ]);
  assert.equal(
    view.$("#status").textContent,
    "Tracking lost the target at frame 4. The mask ends at frame 3; go to a later frame, draw the mask there with the brush, select it and track again.",
  );
  assert.equal(view.$("#status").error, true);
});

test("inputs for an object that is a mask ask for a mask, so the result replaces it", async () => {
  const inputs = {
    positive_point: "slice",
    negative_point: "slice",
    box: "slice",
  };
  const sam = {
    id: "sam",
    name: "SAM 2.1",
    interaction: { inputs, video_scopes: ["frame", "range"] },
  };
  for (const [mask, output, option] of [
    [true, "mask", "Grasper · mask 3"],
    [false, undefined, "Grasper · object 3"],
  ]) {
    const native = selectedMask();
    let options, changed;
    native.configureHints = async (...given) => ([options, changed] = given);
    native.objects = () => [{ id: 3, label: 101, name: "Grasper", mask }];
    native.mask = async (id) => mask && id === 3;
    const view = await page(native, result(), [sam]);
    const listed = [];
    view.$("#target-object").replaceChildren = (...nodes) =>
      listed.splice(0, listed.length, ...nodes.map((node) => node.text));
    view.$("#detection-model").value = "sam";
    view.$("#target-label").value = "Grasper";
    view.$("#target-label").oninput();
    await view.tick();
    assert.deepEqual(listed, ["New object", option]);
    // The person chooses the object and clicks a point on it.
    view.$("#target-object").value = "3";
    view.$("#target-object").onchange();
    await view.tick();
    assert.equal(JSON.parse(options.key)[0], "3");
    changed([{ kind: "point", coordinates: [[12, 18]], positive: true }]);
    await view.$("#update-frame").onclick();
    await settle();
    assert.equal(view.$("#status").error, false, view.$("#status").textContent);
    const sent = view.posts.find((post) => post.url.endsWith("/interactive"));
    assert.equal(sent.body.client_id, 3);
    assert.equal(sent.body.output, output);
    assert.deepEqual(sent.body.spatial_prompt.points, [
      { coordinates: [18, 12], positive: true },
    ]);
  }
});
