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
  STYLES,
  createOverlay,
} from "../../packages/server/src/monailabel/server/static/cvat-overlay.js";
import {
  changesHeadline,
  frames,
  overlayShapes,
  pinSite,
  pinText,
  placeText,
  proposalText,
  reviewAids,
  shapeAt,
  structureText,
} from "../../packages/server/src/monailabel/server/static/cvat-review-aids.js";

globalThis.Option = class {
  constructor(text, value) {
    Object.assign(this, { text, value, disabled: false });
  }
};

test("a frame range is named the way the review list names it", () => {
  assert.equal(frames(4, 5), "Frame 4");
  assert.equal(frames(4, 10), "Frames 4–9");
});

test("one sentence says what the revision under review changed", () => {
  assert.equal(changesHeadline(null), "");
  assert.equal(
    changesHeadline({ against: null, unit_id: null }),
    "This is the first submitted revision: there is nothing earlier to compare it with.",
  );
  assert.equal(
    changesHeadline({ against: null, unit_id: "u1" }),
    "This frame range is submitted for the first time: there is nothing earlier to compare it with.",
  );
  const against = { kind: "video", revision: 1 };
  const still = { name: "Hook", added: 0, removed: 0, changed: 0 };
  assert.equal(
    changesHeadline({
      against,
      labels: [
        { name: "Grasper", added: 0, removed: 1, changed: 2 },
        { name: "Scissors", added: 2, removed: 0, changed: 0 },
        still,
      ],
    }),
    "Since revision 1: Grasper changed on 2 frames, removed from 1 frame; Scissors added on 2 frames.",
  );
  for (const labels of [[still], []])
    assert.equal(
      changesHeadline({ against, labels }),
      "Nothing changed since revision 1.",
    );
});

test("the lists say where to look and what is there", () => {
  const names = new Map([[1, "Grasper"]]);
  assert.equal(
    placeText({ start: 0, stop: 2, label_ids: [1, 9] }, names),
    "Frames 0–1 · Grasper, Label",
  );
  const proposal = { model: "SAM 2.1", name: "Grasper", start: 0, stop: 3 };
  assert.equal(
    proposalText({ ...proposal, kept: 2, changed: 1 }),
    "SAM 2.1 · Grasper · Frames 0–2: 2 of 3 frames kept as the model proposed.",
  );
  assert.equal(
    proposalText({ ...proposal, stop: 1, kept: 1, changed: 0 }),
    "SAM 2.1 · Grasper · Frame 0: kept as the model proposed.",
  );
  assert.equal(
    structureText({
      name: "Grasper",
      state: "present",
      tracks: 1,
      count: 6,
      position: [16, 11, 2],
    }),
    "Grasper · 1 track · 6 frames · from frame 2",
  );
  assert.equal(
    structureText({ name: "Scissors", state: "uninspected", position: null }),
    "Scissors · not annotated",
  );
  const pin = { position: [10, 20, 4], message: "Check the tip." };
  assert.equal(
    pinText({ ...pin, author: "alice", current: true }),
    "Frame 4 · alice: Check the tip.",
  );
  assert.equal(
    pinText({ ...pin, help_requested: true, current: false, base_revision: 1 }),
    "Help requested · Frame 4 · A member: Check the tip. (revision 1)",
  );
});

test("an earlier track is drawn where it was on each frame", () => {
  const key = (frame, box, more = {}) => ({
    frame,
    box,
    outside: false,
    ...more,
  });
  const track = {
    keyframes: [
      key(2, [2, 4, 12, 14]),
      key(6, [6, 8, 16, 18]),
      key(8, [6, 8, 16, 18], { outside: true }),
      key(10, [0, 0, 4, 4]),
    ],
  };
  const points = (frame) => shapeAt(track, frame)?.points ?? null;
  // Before the track starts and while it is outside, nothing is drawn.
  assert.equal(points(1), null);
  assert.equal(points(8), null);
  assert.equal(points(9), null);
  assert.deepEqual(points(2), [2, 4, 12, 4, 12, 14, 2, 14]);
  // Between two keyframes the box moves evenly.
  assert.deepEqual(points(4), [4, 6, 14, 6, 14, 16, 4, 16]);
  assert.deepEqual(points(5), [5, 7, 15, 7, 15, 17, 5, 17]);
  // It is held up to the keyframe that ends it, and after its last keyframe.
  assert.deepEqual(points(7), [6, 8, 16, 8, 16, 18, 6, 18]);
  assert.deepEqual(points(40), [0, 0, 4, 0, 4, 4, 0, 4]);
  assert.equal(shapeAt({ keyframes: [] }, 0), null);

  const outline = (frame, values) => ({
    frame,
    points: values,
    outside: false,
  });
  const polygon = {
    keyframes: [
      outline(0, [0, 0, 10, 0, 10, 10]),
      outline(2, [4, 0, 14, 0, 14, 10]),
      outline(4, [4, 0, 14, 0, 14, 10, 4, 10]),
    ],
  };
  assert.deepEqual(shapeAt(polygon, 1), {
    points: [2, 0, 12, 0, 12, 10],
    exact: true,
  });
  // Outlines with different vertices are not matched here: the keyframe's is shown.
  assert.deepEqual(shapeAt(polygon, 3), {
    points: [4, 0, 14, 0, 14, 10],
    exact: false,
  });
  assert.equal(shapeAt(polygon, 4).exact, true);
  // The drawing is a copy: the track that was read is not changed through it.
  shapeAt(polygon, 0).points.push(99);
  assert.equal(polygon.keyframes[0].points.length, 6);
});

test("a frame shows the earlier revision in its range, the model result and its pins", () => {
  const earlier = {
    tracks: [
      { keyframes: [{ frame: 0, box: [0, 0, 2, 2], outside: false }] },
      { keyframes: [{ frame: 3, box: [5, 5, 7, 7], outside: false }] },
    ],
  };
  const proposal = [
    { frame: 1, box: [1, 1, 3, 3], outside: false },
    { frame: 2, points: [1, 1, 3, 1, 3, 3], outside: false },
    { frame: 3, box: [1, 1, 3, 3], outside: true },
  ];
  const pins = [
    { id: "a", position: [10, 20, 2] },
    { id: "b", position: [30, 40, 3] },
  ];
  const kinds = (options) =>
    overlayShapes({ earlier, proposal, pins, ...options }).map(
      (shape) => shape.kind,
    );
  assert.deepEqual(kinds({ frame: 0 }), ["earlier"]);
  assert.deepEqual(kinds({ frame: 1 }), ["earlier", "model"]);
  assert.deepEqual(kinds({ frame: 3 }), ["earlier", "earlier", "pin"]);
  // A frame range is compared inside its own frames only.
  const scope = { kind: "frames", start: 2, stop: 3 };
  assert.deepEqual(kinds({ frame: 1, scope }), ["model"]);
  assert.deepEqual(kinds({ frame: 2, scope }), ["earlier", "model", "pin"]);
  assert.deepEqual(kinds({ frame: 3, scope }), ["pin"]);
  assert.deepEqual(overlayShapes({ frame: 2, earlier: null, proposal, pins }), [
    { kind: "model", points: [1, 1, 3, 1, 3, 3], exact: true },
    // A pin is stored as row, column and frame; it is drawn at x and y.
    { kind: "pin", points: [20, 10] },
  ]);
  assert.deepEqual(overlayShapes({ frame: 2 }), []);
});

test("a new pin marks the selected object, or the middle of the frame", () => {
  const video = { width: 64, height: 48 };
  assert.deepEqual(
    pinSite({ frame: 3, box: null, points: null }, video),
    [24, 32, 3],
  );
  assert.deepEqual(
    pinSite({ frame: 3, box: [10, 20, 30, 41] }, video),
    [31, 20, 3],
  );
  assert.deepEqual(
    pinSite({ frame: 0, points: [10, 4, 20, 4, 20, 12, 10, 12] }, video),
    [8, 15, 0],
  );
  // A shape that reaches past the frame is pinned inside it.
  assert.deepEqual(
    pinSite({ frame: 5, box: [60, 44, 90, 70] }, video),
    [47, 63, 5],
  );
  assert.deepEqual(
    pinSite({ frame: 5, box: [-30, -30, -10, -8] }, video),
    [0, 0, 5],
  );
});

test("a pixel mask of an earlier revision or a model is shown as it was stored", () => {
  const mask = (frame, more = {}) => ({
    frame,
    left: 10,
    top: 20,
    width: 3,
    height: 2,
    rle: [0, 1, 1, 4],
    outside: false,
    ...more,
  });
  const keyframes = [
    mask(2),
    mask(5, { left: 30 }),
    mask(7, { left: 30, outside: true }),
  ];
  const at = (frame) => shapeAt({ keyframes }, frame);
  assert.equal(at(1), null);
  // A mask is held until the next keyframe: nothing moves it between two of them.
  assert.deepEqual(at(2), { mask: keyframes[0], exact: true });
  assert.deepEqual(at(4), { mask: keyframes[0], exact: true });
  assert.deepEqual(at(5), { mask: keyframes[1], exact: true });
  assert.deepEqual(at(6), { mask: keyframes[1], exact: true });
  assert.equal(at(7), null);
  assert.equal(at(40), null);

  const earlier = {
    tracks: [
      { keyframes: [{ frame: 0, box: [0, 0, 2, 2], outside: false }] },
      { keyframes },
    ],
  };
  const proposal = [mask(3, { left: 50 }), mask(4, { outside: true })];
  assert.deepEqual(overlayShapes({ frame: 3, earlier, proposal }), [
    { kind: "earlier", points: [0, 0, 2, 0, 2, 2, 0, 2], exact: true },
    { kind: "earlier", mask: keyframes[0], exact: true },
    { kind: "model", mask: proposal[0], exact: true },
  ]);
  // The model's result is shown on its own frames only, and not where it ends.
  assert.deepEqual(
    overlayShapes({ frame: 4, proposal }).map((shape) => shape.kind),
    [],
  );
  assert.deepEqual(
    overlayShapes({ frame: 2, proposal }).map((shape) => shape.kind),
    [],
  );

  // A pin on a selected mask goes to the middle of the mask's rectangle when
  // the mask covers it, and to the nearest pixel of the mask when it does not.
  const video = { width: 64, height: 48 };
  const filled = { left: 60, top: 40, width: 4, height: 8, rle: [0, 32] };
  assert.deepEqual(pinSite({ frame: 3, mask: filled }, video), [44, 62, 3]);
  assert.deepEqual(pinSite({ frame: 3, mask: mask(3) }, video), [21, 11, 3]);
  // A ring: its middle is not part of it. The first run wraps over a row end.
  const ring = {
    left: 10,
    top: 20,
    width: 5,
    height: 5,
    rle: [0, 6, 3, 2, 3, 2, 3, 6],
  };
  assert.deepEqual(pinSite({ frame: 3, mask: ring }, video), [20, 12, 3]);
  // An arc along the right and bottom edges of its rectangle.
  const arc = { left: 0, top: 0, width: 4, height: 4, rle: [3, 1, 3, 1, 3, 5] };
  assert.deepEqual(pinSite({ frame: 3, mask: arc }, video), [2, 3, 3]);
  // A mask without a pixel is pinned at the middle of its rectangle.
  const empty = { left: 10, top: 20, width: 5, height: 5, rle: [25] };
  assert.deepEqual(pinSite({ frame: 3, mask: empty }, video), [22, 12, 3]);
});

// The part of the page the aids write to. An element is made when it is asked for.
function page() {
  const nodes = new Map();
  const element = () => {
    const node = {
      value: "",
      textContent: "",
      className: "",
      hidden: false,
      disabled: false,
      checked: false,
      open: false,
      children: [],
      append(...more) {
        node.children.push(...more);
      },
      replaceChildren(...more) {
        node.children = more;
      },
    };
    return node;
  };
  const $ = (selector) => {
    if (!nodes.has(selector)) nodes.set(selector, element());
    return nodes.get(selector);
  };
  return { $, root: { querySelector: $, createElement: element } };
}

const AGAINST = {
  kind: "video",
  revision: 1,
  tracks: "/api/videos/clip/revisions/1/tracks",
};
const CHANGES = {
  video_id: "clip",
  revision: 2,
  unit_id: null,
  scope: { kind: "frames", start: 0, stop: 6 },
  against: AGAINST,
  labels: [
    { label_id: 1, name: "Grasper", added: 0, removed: 1, changed: 2 },
    { label_id: 2, name: "Scissors", added: 2, removed: 0, changed: 0 },
  ],
  places: [
    { start: 0, stop: 2, label_ids: [1], position: [16, 11, 0] },
    { start: 4, stop: 6, label_ids: [1, 2], position: [20, 20, 4] },
  ],
  omitted: 0,
};
const PROPOSAL = {
  proposal_id: "p1",
  label_id: 1,
  name: "Grasper",
  model: "SAM 2.1",
  start: 0,
  stop: 3,
  kept: 2,
  changed: 1,
  places: [{ kind: "frames", start: 2, stop: 3 }],
  omitted: 0,
};
const PINS = [
  {
    id: "pin1",
    position: [10, 20, 4],
    message: "Check the tip.",
    author: "alice",
    help_requested: false,
    base_revision: 2,
    current: true,
    can_resolve: true,
  },
  {
    id: "pin2",
    position: [5, 6, 1],
    message: "Is this the shaft?",
    author: "bob",
    help_requested: true,
    base_revision: 1,
    current: false,
    can_resolve: false,
  },
];
const EARLIER = {
  revision: 1,
  document: {
    tracks: [
      {
        id: "t",
        label_id: 1,
        keyframes: [
          { frame: 0, box: [2, 4, 12, 14], outside: false },
          { frame: 4, box: [6, 8, 16, 18], outside: false },
        ],
      },
    ],
  },
};
const answers = () => ({
  "GET /videos/clip/changes": CHANGES,
  "GET /videos/clip/model-proposals": {
    video_id: "clip",
    revision: 2,
    proposals: [PROPOSAL],
    unmatched: 1,
  },
  "GET /videos/clip/coverage": {
    structures: [
      {
        label_id: 1,
        name: "Grasper",
        state: "present",
        count: 6,
        tracks: 1,
        position: [16, 11, 0],
      },
      {
        label_id: 2,
        name: "Scissors",
        state: "uninspected",
        count: 0,
        tracks: 0,
        position: null,
      },
    ],
  },
  "GET /videos/clip/pins": PINS,
  "GET /videos/clip/revisions/1/tracks": EARLIER,
});

const settle = async () => {
  for (let i = 0; i < 6; i++) await new Promise(setImmediate);
};

// The aids beside a scripted server and a scripted CVAT. The bridge offers
// reading, moving to a frame and drawing: nothing here can change the draft.
function panel({ video = {}, server = {} } = {}) {
  const view = page();
  const calls = [];
  const said = [];
  const listed = [];
  const state = {
    ready: true,
    frame: 0,
    item: null,
    revision: 2,
    native: { label: null, box: null, points: null },
    key: null,
    shapes: null,
    draws: 0,
  };
  const table = { ...answers(), ...server };
  const info = {
    video: {
      id: "clip",
      revision: 2,
      annotation_id: "a2",
      width: 64,
      height: 48,
      frames: 6,
      ...video,
    },
    project: {
      id: "project",
      labels: [
        { id: 1, name: "Grasper" },
        { id: 2, name: "Scissors" },
      ],
    },
    editor: { base_revision: 2, label_map: { 1: 101, 2: 102 } },
  };
  const bridge = {
    ready: () => state.ready,
    frame: () => state.frame,
    async setFrame(frame) {
      state.frame = frame;
      calls.push(["frame", frame]);
    },
    context: async () => ({ ...state.native, frame: state.frame }),
    // As the overlay does: the shapes are worked out only for a new key.
    showOverlay(key, make) {
      if (key === state.key) return;
      state.key = key;
      state.shapes = make();
      state.draws += 1;
    },
  };
  const aids = reviewAids({
    root: view.root,
    bridge: () => bridge,
    info: () => info,
    range: () => state.item,
    revision: () => state.revision,
    // What is said, and how many pins are listed when it is said.
    status: (text) => {
      said.push(text);
      listed.push(view.$("#pins").children.length);
    },
    guard: (run) => async () => {
      try {
        await run();
      } catch (error) {
        said.push("Refused: " + error.message);
      }
    },
    async api(path, method = "GET", body) {
      calls.push([method, path, ...(body ? [body] : [])]);
      const answer = table[`${method} ${path.split("?")[0]}`];
      if (answer === undefined) throw new Error("Not Found");
      return typeof answer === "function" ? answer(body, path) : answer;
    },
  });
  return {
    ...view,
    aids,
    calls,
    said,
    listed,
    state,
    info,
    table,
    options: (id) =>
      view.$(id).children.map((option) => [option.text, option.value]),
    // What is drawn over the frame that is shown.
    drawn(frame = state.frame) {
      state.frame = frame;
      aids.tick(true);
      return state.shapes;
    },
    async choose(id, value) {
      view.$(id).value = value;
      await view.$(id).onchange();
      await settle();
    },
    async tick(id, checked = true) {
      view.$(id).checked = checked;
      await view.$(id).onchange();
      await settle();
    },
  };
}

test("the panel says what the submitted revision is compared with", async () => {
  const view = panel();
  const { $ } = view;
  await view.aids.refresh();
  // Four reads, and nothing else: opening the panel runs no model.
  assert.deepEqual(view.calls, [
    ["GET", "/videos/clip/changes?base_revision=2"],
    ["GET", "/videos/clip/model-proposals?base_revision=2"],
    ["GET", "/videos/clip/coverage"],
    ["GET", "/videos/clip/pins"],
  ]);
  assert.equal(
    $("#changes-summary").textContent,
    "Since revision 1: Grasper changed on 2 frames, removed from 1 frame; Scissors added on 2 frames.",
  );
  assert.deepEqual(view.options("#changes-places"), [
    ["Jump to changed frames…", ""],
    ["Frames 0–1 · Grasper", "0"],
    ["Frames 4–5 · Grasper, Scissors", "4"],
  ]);
  assert.equal($("#changes-places").hidden, false);
  assert.equal($("#changes-overlay").disabled, false);
  assert.equal(
    $("#model-summary").textContent,
    "SAM 2.1 · Grasper · Frames 0–2: 2 of 3 frames kept as the model proposed. 1 model result of the same session left no shape in it.",
  );
  // One result needs no list to choose from.
  assert.equal($("#model-proposals").hidden, true);
  assert.deepEqual(view.options("#model-places"), [
    ["Jump to frames that differ from the model…", ""],
    ["Frame 2", "2"],
  ]);
  assert.equal($("#model-overlay").disabled, false);
  assert.deepEqual(view.options("#structures"), [
    ["Jump to a label…", ""],
    ["Grasper · 1 track · 6 frames · from frame 0", "0"],
    ["Scissors · not annotated", ""],
  ]);
  // A label that is not annotated has no frame to jump to.
  assert.deepEqual(
    $("#structures").children.map((option) => option.disabled),
    [false, false, true],
  );
  assert.deepEqual(
    $("#pins").children.map((item) =>
      item.children.map((part) => part.textContent),
    ),
    [
      ["Frame 4 · alice: Check the tip.", "Go to", "Resolve"],
      // Only who may resolve a pin is offered the button.
      [
        "Help requested · Frame 1 · bob: Is this the shaft? (revision 1)",
        "Go to",
      ],
    ],
  );
  assert.equal($("#pins-summary").textContent, "2 open pins on this video.");
  assert.equal(
    $("#aids-summary").textContent,
    "Review aids · 2 changed ranges · 2 open pins",
  );
  // The revision compared is the one the page names, not the one the editor opened.
  view.state.revision = 3;
  await view.aids.refresh();
  assert.deepEqual(view.calls.slice(4, 6), [
    ["GET", "/videos/clip/changes?base_revision=3"],
    ["GET", "/videos/clip/model-proposals?base_revision=3"],
  ]);
});

test("a frame range is compared with its own earlier revision", async () => {
  const view = panel({
    server: {
      "GET /videos/clip/changes": {
        ...CHANGES,
        unit_id: "u1",
        scope: { kind: "frames", start: 4, stop: 6 },
        against: null,
        labels: [],
        places: [],
      },
      "GET /videos/clip/pins": [PINS[0]],
    },
  });
  view.state.item = { id: "u1", revision: 3 };
  await view.aids.refresh();
  assert.deepEqual(view.calls[0], [
    "GET",
    "/videos/clip/changes?base_revision=2&unit_id=u1&unit_revision=3",
  ]);
  assert.equal(
    view.$("#changes-summary").textContent,
    "This frame range is submitted for the first time: there is nothing earlier to compare it with.",
  );
  // Nothing earlier: no list, and nothing to draw.
  assert.equal(view.$("#changes-places").hidden, true);
  assert.equal(view.$("#changes-overlay").disabled, true);
  assert.equal(view.$("#aids-summary").textContent, "Review aids · 1 open pin");
  assert.equal(
    view.$("#pins-summary").textContent,
    "1 open pin on this video.",
  );
});

test("a video with nothing submitted asks for no comparison", async () => {
  const view = panel({
    video: { annotation_id: null, revision: 0 },
    server: {
      "GET /videos/clip/pins": [],
      "GET /videos/clip/coverage": { structures: [] },
    },
  });
  const { $ } = view;
  await view.aids.refresh();
  assert.deepEqual(
    view.calls.map(([, path]) => path),
    ["/videos/clip/coverage", "/videos/clip/pins"],
  );
  assert.equal(
    $("#changes-summary").textContent,
    "Nothing is submitted for this video yet.",
  );
  assert.equal($("#model-summary").textContent, "");
  for (const id of ["#changes-overlay", "#model-overlay"])
    assert.equal($(id).disabled, true, id);
  for (const id of ["#changes-places", "#model-places", "#structures"])
    assert.equal($(id).hidden, true, id);
  assert.equal($("#pins-summary").textContent, "No open pins on this video.");
  assert.equal($("#aids-summary").textContent, "Review aids");
});

test("a list jumps to its frame and shows its heading again", async () => {
  const view = panel();
  await view.aids.refresh();
  await view.choose("#changes-places", "4");
  await view.choose("#model-places", "2");
  await view.choose("#structures", "0");
  assert.deepEqual(
    view.calls.filter(([what]) => what === "frame"),
    [
      ["frame", 4],
      ["frame", 2],
      ["frame", 0],
    ],
  );
  for (const id of ["#changes-places", "#model-places", "#structures"])
    assert.equal(view.$(id).value, "", id);
  // The heading itself goes nowhere.
  await view.choose("#changes-places", "");
  assert.equal(view.calls.filter(([what]) => what === "frame").length, 3);
  view.state.ready = false;
  await view.choose("#changes-places", "4");
  assert.deepEqual(view.said, [
    "Refused: Wait for the video to load before jumping to a frame.",
  ]);
  assert.equal(view.calls.filter(([what]) => what === "frame").length, 3);
});

test("the earlier revision is drawn only while its box is ticked", async () => {
  const view = panel();
  const { $ } = view;
  await view.aids.refresh();
  assert.deepEqual(view.drawn(0), []);
  const reads = view.calls.length;
  await view.tick("#changes-overlay");
  // The tracks are read from the address the comparison names.
  assert.deepEqual(view.calls.slice(reads), [
    ["GET", "/videos/clip/revisions/1/tracks"],
  ]);
  assert.deepEqual(view.drawn(0), [
    { kind: "earlier", points: [2, 4, 12, 4, 12, 14, 2, 14], exact: true },
  ]);
  assert.deepEqual(view.drawn(2), [
    { kind: "earlier", points: [4, 6, 14, 6, 14, 16, 4, 16], exact: true },
  ]);
  assert.equal($("#changes-inexact").hidden, true);
  // The same frame is not worked out again.
  const draws = view.state.draws;
  view.drawn(2);
  assert.equal(view.state.draws, draws);
  await view.tick("#changes-overlay", false);
  assert.deepEqual(view.drawn(2), []);
  // Ticked again, what was read is drawn without asking again.
  await view.tick("#changes-overlay");
  assert.equal(view.drawn(2).length, 1);
  assert.equal(view.calls.length, reads + 1);
  // Reading again keeps what is drawn, and writes nothing anywhere.
  await view.aids.refresh();
  assert.equal(view.drawn(2).length, 1);
  assert.ok(view.calls.every(([what]) => ["GET", "frame"].includes(what)));
  // Until CVAT is ready nothing is drawn.
  view.state.frame = 5;
  view.aids.tick(false);
  assert.equal(view.state.draws, draws + 2);
});

test("another review item has another earlier revision", async () => {
  const other = {
    revision: 1,
    document: {
      tracks: [
        {
          keyframes: [
            { frame: 0, points: [0, 0, 10, 0, 10, 10], outside: false },
            { frame: 5, points: [0, 0, 10, 0, 10, 10, 0, 10], outside: false },
          ],
        },
      ],
    },
  };
  const view = panel({
    server: {
      "GET /videos/clip/changes": (body, path) =>
        path.includes("unit_id=u1")
          ? {
              ...CHANGES,
              unit_id: "u1",
              scope: { kind: "frames", start: 4, stop: 6 },
              against: {
                kind: "unit",
                revision: 1,
                tracks: "/api/videos/clip/revisions/1/tracks?x",
              },
            }
          : path.includes("unit_id=u2")
            ? { ...CHANGES, unit_id: "u2", against: null }
            : CHANGES,
      "GET /videos/clip/revisions/1/tracks": (body, path) =>
        path.endsWith("?x") ? other : EARLIER,
    },
  });
  const { $ } = view;
  await view.aids.refresh();
  await view.tick("#changes-overlay");
  assert.equal(view.drawn(1).length, 1);
  view.state.item = { id: "u1", revision: 2 };
  await view.aids.refresh();
  await settle();
  // The box stays ticked: the range's own earlier tracks are read and drawn,
  // inside the frames of the range only.
  assert.equal($("#changes-overlay").checked, true);
  assert.deepEqual(view.calls.at(-1), [
    "GET",
    "/videos/clip/revisions/1/tracks?x",
  ]);
  assert.deepEqual(view.drawn(1), []);
  assert.deepEqual(view.drawn(4), [
    { kind: "earlier", points: [0, 0, 10, 0, 10, 10], exact: false },
  ]);
  // The panel says that this outline is the keyframe's, and only then.
  assert.equal($("#changes-inexact").hidden, false);
  assert.equal(view.drawn(5)[0].exact, true);
  assert.equal($("#changes-inexact").hidden, true);
  // A range with nothing earlier unticks the box and draws nothing.
  view.state.item = { id: "u2", revision: 1 };
  await view.aids.refresh();
  assert.equal($("#changes-overlay").checked, false);
  assert.equal($("#changes-overlay").disabled, true);
  assert.deepEqual(view.drawn(4), []);
});

test("the model result is the stored one, and another can be chosen", async () => {
  const second = {
    ...PROPOSAL,
    proposal_id: "p2",
    label_id: 2,
    name: "Scissors",
    start: 4,
    stop: 6,
    kept: 2,
    changed: 0,
    places: [],
  };
  const shapes = (id, frame) => ({
    proposal_id: id,
    label_id: 1,
    keyframes: [{ frame, box: [1, 1, 3, 3], outside: false }],
  });
  const view = panel({
    server: {
      "GET /videos/clip/model-proposals": {
        proposals: [PROPOSAL, second],
        unmatched: 0,
      },
      "GET /videos/clip/model-proposals/p1": shapes("p1", 2),
      "GET /videos/clip/model-proposals/p2": shapes("p2", 4),
    },
  });
  const { $ } = view;
  await view.aids.refresh();
  assert.deepEqual(view.options("#model-proposals"), [
    ["SAM 2.1 · Grasper · Frames 0–2", "p1"],
    ["SAM 2.1 · Scissors · Frames 4–5", "p2"],
  ]);
  assert.equal($("#model-proposals").hidden, false);
  assert.equal(
    $("#model-summary").textContent,
    "SAM 2.1 · Grasper · Frames 0–2: 2 of 3 frames kept as the model proposed.",
  );
  const reads = view.calls.length;
  await view.tick("#model-overlay");
  // The stored result is read; the tracking route that would run is not called.
  assert.deepEqual(view.calls.slice(reads), [
    ["GET", "/videos/clip/model-proposals/p1"],
  ]);
  assert.deepEqual(view.drawn(2), [
    { kind: "model", points: [1, 1, 3, 1, 3, 3, 1, 3], exact: true },
  ]);
  assert.deepEqual(view.drawn(4), []);
  await view.choose("#model-proposals", "p2");
  assert.equal(
    $("#model-summary").textContent,
    "SAM 2.1 · Scissors · Frames 4–5: kept as the model proposed.",
  );
  assert.equal($("#model-places").hidden, true);
  assert.deepEqual(view.calls.at(-1), [
    "GET",
    "/videos/clip/model-proposals/p2",
  ]);
  assert.equal(view.drawn(4).length, 1);
  assert.deepEqual(view.drawn(2), []);
  // The chosen result stays chosen when the panel reads again.
  await view.aids.refresh();
  assert.match($("#model-summary").textContent, /Scissors/);
  await view.tick("#model-overlay", false);
  assert.deepEqual(view.drawn(4), []);

  const none = panel({
    server: {
      "GET /videos/clip/model-proposals": { proposals: [], unmatched: 2 },
    },
  });
  await none.aids.refresh();
  assert.equal(
    none.$("#model-summary").textContent,
    "No model result is held for this revision. 2 model results of the same session left no shape in it.",
  );
  assert.equal(none.$("#model-overlay").disabled, true);
});

test("a pin is listed, shown on its frame, and resolved by who may", async () => {
  const pins = [...PINS];
  const view = panel({
    server: {
      "GET /videos/clip/pins": () => [...pins],
      "POST /projects/project/pins/pin1/resolve-pin": () => {
        pins.shift();
        return { id: "pin1", resolved_by: "user-1" };
      },
    },
  });
  const { $ } = view;
  await view.aids.refresh();
  // Pins are drawn while the aids are open, on the frame they are on.
  assert.deepEqual(view.drawn(4), []);
  $("#aids").open = true;
  assert.deepEqual(view.drawn(4), [{ kind: "pin", points: [20, 10] }]);
  assert.deepEqual(view.drawn(1), [{ kind: "pin", points: [6, 5] }]);
  assert.deepEqual(view.drawn(2), []);
  const [, go, resolve] = $("#pins").children[0].children;
  await go.onclick();
  assert.deepEqual(view.calls.at(-1), ["frame", 4]);
  const before = view.calls.length;
  await resolve.onclick();
  assert.deepEqual(view.calls.slice(before, before + 1), [
    ["POST", "/projects/project/pins/pin1/resolve-pin", {}],
  ]);
  assert.deepEqual(view.said, ["Pin resolved."]);
  // The words come with the list already read again.
  assert.deepEqual(view.listed, [1]);
  // The list is read again: the resolved pin is gone from it and from the frame.
  assert.equal($("#pins").children.length, 1);
  assert.equal($("#pins-summary").textContent, "1 open pin on this video.");
  assert.deepEqual(view.drawn(4), []);

  const refused = panel({
    server: {
      "POST /projects/project/pins/pin1/resolve-pin": () => {
        throw new Error(
          "Only the author or a project reviewer can resolve this pin.",
        );
      },
    },
  });
  await refused.aids.refresh();
  await refused.$("#pins").children[0].children[2].onclick();
  assert.deepEqual(refused.said, [
    "Refused: Only the author or a project reviewer can resolve this pin.",
  ]);
  assert.equal(refused.$("#pins").children.length, 2);
});

test("a pin is added where the reviewer is looking", async () => {
  const sent = [];
  const view = panel({
    server: {
      "POST /videos/clip/pins": (body) => {
        sent.push(body);
        return { id: "new", ...body };
      },
    },
  });
  const { $ } = view;
  await view.aids.refresh();
  await $("#pin-add").onclick();
  $("#pin-comment").value = "  Tip is cut off  ";
  view.state.ready = false;
  await $("#pin-add").onclick();
  assert.deepEqual(view.said, [
    "Refused: Write a comment or a question.",
    "Refused: Wait for the video to load before adding a pin.",
  ]);
  assert.deepEqual(sent, []);
  view.state.ready = true;
  view.state.frame = 3;
  // The selected object: its middle, and the project structure it is labelled with.
  view.state.native = { label: 102, box: [10, 20, 30, 41], points: null };
  $("#pin-help").checked = true;
  await $("#pin-add").onclick();
  assert.deepEqual(sent, [
    {
      base_revision: 2,
      position: [31, 20, 3],
      label_id: 2,
      message: "Tip is cut off",
      help_requested: true,
    },
  ]);
  assert.equal(view.said.at(-1), "Pin added on frame 3.");
  assert.equal($("#pin-comment").value, "");
  assert.equal($("#pin-help").checked, false);
  // The list is read again after the pin is stored.
  assert.deepEqual(view.calls.at(-1), ["GET", "/videos/clip/pins"]);
  // Nothing selected: the middle of the frame, and no structure.
  view.state.native = { label: null, box: null, points: null };
  $("#pin-comment").value = "Is anything missing here?";
  await $("#pin-add").onclick();
  assert.deepEqual(sent[1], {
    base_revision: 2,
    position: [24, 32, 3],
    label_id: null,
    message: "Is anything missing here?",
    help_requested: false,
  });

  // A refused pin keeps the words that were written.
  view.table["POST /videos/clip/pins"] = () => {
    throw new Error("The source revision changed. Reload before commenting.");
  };
  $("#pin-comment").value = "Still here";
  await $("#pin-add").onclick();
  assert.equal(
    view.said.at(-1),
    "Refused: The source revision changed. Reload before commenting.",
  );
  assert.equal($("#pin-comment").value, "Still here");
});

test("a part that cannot be read says so and leaves the others", async () => {
  const refuse = (message) => () => {
    throw new Error(message);
  };
  const view = panel({
    server: {
      "GET /videos/clip/changes": refuse(
        "This video has a newer submitted revision. Reopen it.",
      ),
      "GET /videos/clip/pins": refuse("The request could not be completed."),
    },
  });
  const { $ } = view;
  $("#changes-overlay").checked = true;
  await view.aids.refresh();
  assert.equal(
    $("#changes-summary").textContent,
    "This video has a newer submitted revision. Reopen it.",
  );
  assert.equal($("#changes-places").hidden, true);
  assert.equal($("#changes-overlay").disabled, true);
  assert.equal($("#changes-overlay").checked, false);
  assert.equal(
    $("#pins-summary").textContent,
    "The request could not be completed.",
  );
  assert.deepEqual($("#pins").children, []);
  assert.match($("#model-summary").textContent, /^SAM 2\.1 · Grasper/);
  assert.equal(view.options("#structures").length, 3);
  assert.equal($("#aids-summary").textContent, "Review aids");

  // An answer that is not what the panel reads holds nothing.
  const odd = panel({
    server: {
      "GET /videos/clip/model-proposals": { detail: "Not Found" },
      "GET /videos/clip/pins": { detail: "Not Found" },
      "GET /videos/clip/coverage": null,
    },
  });
  await odd.aids.refresh();
  assert.equal(
    odd.$("#model-summary").textContent,
    "No model result is held for this revision.",
  );
  assert.equal(
    odd.$("#pins-summary").textContent,
    "No open pins on this video.",
  );
  assert.equal(odd.$("#structures").hidden, true);
});

test("an answer that arrives after a later question is not shown", async () => {
  let release;
  const first = { ...CHANGES, against: { ...AGAINST, revision: 7 } };
  const view = panel({
    server: {
      "GET /videos/clip/changes": (body, path) =>
        path.includes("unit_id")
          ? { ...CHANGES, unit_id: "u1", against: null }
          : new Promise((resolve) => (release = () => resolve(first))),
    },
  });
  const slow = view.aids.refresh();
  await settle();
  view.state.item = { id: "u1", revision: 3 };
  await view.aids.refresh();
  release();
  await slow;
  assert.match(
    view.$("#changes-summary").textContent,
    /^This frame range is submitted for the first time/,
  );
});

// CVAT's canvas as the overlay reads it, with enough of SVG to draw into.
function canvas({ scale = 2, offset = 100 } = {}) {
  const node = (tag) => {
    const made = {
      tag,
      attributes: {},
      children: [],
      parentNode: null,
      setAttribute(name, value) {
        made.attributes[name] = String(value);
      },
      append(child) {
        made.children.push(child);
        child.parentNode = made;
      },
      remove() {
        const parent = made.parentNode;
        if (parent)
          parent.children = parent.children.filter((child) => child !== made);
        made.parentNode = null;
      },
    };
    return made;
  };
  const spaces = [];
  globalThis.document = {
    createElementNS(space, tag) {
      spaces.push(space);
      return node(tag);
    },
  };
  const content = node("svg");
  const instance = {
    geometry: { scale, offset },
    html: () => ({
      querySelector: (selector) =>
        selector === "#cvat_canvas_content" ? content : null,
    }),
  };
  return { content, instance, spaces };
}

test("the comparison is drawn over the video and takes no pointer", () => {
  const { content, instance, spaces } = canvas();
  const overlay = createOverlay(() => instance);
  let asked = 0;
  const shapes = () => {
    asked += 1;
    return [
      { kind: "earlier", points: [2, 4, 12, 4, 12, 14] },
      { kind: "model", points: [1, 1, 3, 1, 3, 3, 1, 3] },
      { kind: "pin", points: [20, 10] },
      { kind: "unknown", points: [0, 0, 1, 1, 2, 2] },
    ];
  };
  overlay.show("a", shapes);
  assert.equal(content.children.length, 1);
  const [group] = content.children;
  assert.deepEqual(group.attributes, {
    class: "monailabel-compare",
    // CVAT's own shapes under the drawing are still the ones clicked.
    "pointer-events": "none",
  });
  assert.ok(spaces.every((space) => space === "http://www.w3.org/2000/svg"));
  // Each outline is a dark line with the dashed colour of its kind over it,
  // moved by the margin CVAT keeps around the frame.
  const drawn = group.children.map((child) => [
    child.tag,
    child.attributes.points ?? `${child.attributes.cx},${child.attributes.cy}`,
    child.attributes.stroke,
    child.attributes["stroke-dasharray"] ?? null,
  ]);
  const earlier = "102,104 112,104 112,114";
  const model = "101,101 103,101 103,103 101,103";
  assert.deepEqual(drawn, [
    ["polygon", earlier, "rgba(0, 0, 0, 0.55)", ""],
    ["polygon", earlier, STYLES.earlier.stroke, STYLES.earlier.dash],
    ["polygon", model, "rgba(0, 0, 0, 0.55)", ""],
    ["polygon", model, STYLES.model.stroke, STYLES.model.dash],
    ["circle", "120,110", "white", null],
    ["circle", "120,110", "#e11d48", null],
  ]);
  assert.notEqual(STYLES.earlier.stroke, STYLES.model.stroke);
  for (const child of group.children) {
    // Nothing is filled: the video and the draft stay visible under it.
    assert.equal(child.attributes.fill, "none");
    assert.equal(child.attributes["vector-effect"], "non-scaling-stroke");
  }
  // A pin keeps its size on the screen at any zoom.
  assert.equal(group.children[4].attributes.r, "4.5");

  // The same drawing is not made again on every tick.
  overlay.show("a", shapes);
  assert.equal(asked, 1);
  assert.equal(content.children[0], group);
  // It is, when CVAT changes its zoom or drops what was drawn.
  instance.geometry.scale = 4;
  overlay.show("a", shapes);
  assert.equal(asked, 2);
  assert.equal(content.children.length, 1);
  assert.equal(content.children[0].children[4].attributes.r, "2.25");
  content.children[0].remove();
  overlay.show("a", shapes);
  assert.equal(asked, 3);
  assert.equal(content.children.length, 1);
  // Another frame replaces the drawing; a frame with nothing leaves none.
  overlay.show("b", () => [{ kind: "pin", points: [1, 2] }]);
  assert.equal(content.children.length, 1);
  assert.equal(content.children[0].children.length, 2);
  overlay.show("c", () => []);
  assert.deepEqual(content.children, []);
  overlay.show("c", () => assert.fail("drawn again"));
  overlay.show("d", shapes);
  assert.equal(content.children.length, 1);
  overlay.destroy();
  assert.deepEqual(content.children, []);
  // After it is taken away, the same frame is drawn anew.
  overlay.show("d", shapes);
  assert.equal(content.children.length, 1);
});

test("a pixel mask is drawn as the edge of its pixels", () => {
  const { content, instance } = canvas();
  const overlay = createOverlay(() => instance);
  // Three columns and two rows at (10, 20); the middle pixel of the first row is empty.
  const mask = { left: 10, top: 20, width: 3, height: 2, rle: [0, 1, 1, 4] };
  overlay.show("a", () => [
    { kind: "earlier", mask },
    { kind: "model", mask: { ...mask, left: 40 } },
    { kind: "unknown", mask },
  ]);
  const [group] = content.children;
  const drawn = group.children.map((child) => [
    child.tag,
    child.attributes.d,
    child.attributes.fill,
    child.attributes.stroke,
  ]);
  // Each edge pixel is moved by the margin CVAT keeps around the frame.
  const earlier = "M110 120h1v1h-1z" + "M112 120h1v1h-1z" + "M110 121h3v1h-3z";
  const model = "M140 120h1v1h-1z" + "M142 120h1v1h-1z" + "M140 121h3v1h-3z";
  assert.deepEqual(drawn, [
    // A dark line around the edge pixels, then the pixels in the colour of their kind.
    ["path", earlier, "none", "rgba(0, 0, 0, 0.55)"],
    ["path", earlier, STYLES.earlier.stroke, "none"],
    ["path", model, "none", "rgba(0, 0, 0, 0.55)"],
    ["path", model, STYLES.model.stroke, "none"],
  ]);
  for (const child of group.children)
    assert.equal(child.attributes["vector-effect"], "non-scaling-stroke");
});

test("nothing is drawn before CVAT has a canvas", () => {
  const { content, instance } = canvas();
  const never = () => assert.fail("worked out the shapes");
  createOverlay(() => null).show("a", never);
  createOverlay(() => ({ ...instance, geometry: null })).show("a", never);
  createOverlay(() => ({
    ...instance,
    html: () => ({ querySelector: () => null }),
  })).show("a", never);
  assert.deepEqual(content.children, []);
});
