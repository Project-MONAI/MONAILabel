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
  MAX_REQUEST_VERTICES,
  MAX_STROKE_VERTICES,
  STROKES,
  drawingOrder,
  inputKey,
  strokeConfiguration,
  strokeLimit,
  strokeObject,
  thinStroke,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/stroke-hints.js";

// A freehand line on slice k=41 as the tool records it: `step` voxels apart.
function line(count, step = 0.25, k = 41) {
  return Array.from({ length: count }, (_, i) => [
    100 + i * step,
    80 + Math.sin(i / 40) * 6,
    k,
  ]);
}
// A circle of `count` recorded points around (120, 100) on slice k=41.
function ring(count, radius = 30) {
  return Array.from({ length: count }, (_, i) => [
    120 + radius * Math.cos((2 * Math.PI * i) / count),
    100 + radius * Math.sin((2 * Math.PI * i) / count),
    41,
  ]);
}
const apart = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

test("each stroke tool is offered under the input key its model declares", () => {
  assert.deepEqual(Object.keys(STROKES), [
    "positive_scribble",
    "negative_scribble",
    "lasso",
  ]);
  for (const mode of Object.keys(STROKES)) assert.equal(inputKey(mode), mode);
  // Points and the box keep the keys they always had.
  assert.equal(inputKey("positive"), "positive_point");
  assert.equal(inputKey("negative"), "negative_point");
  assert.equal(inputKey("box"), "box");
  // nnInteractive declares the three stroke inputs; SAM 2.1 none of them.
  const shown = (inputs) =>
    ["positive", "negative", "box", ...Object.keys(STROKES)].filter(
      (mode) => inputs[inputKey(mode)],
    );
  assert.deepEqual(
    shown({
      positive_point: "slice",
      negative_point: "slice",
      box: "slice",
      positive_scribble: "slice",
      negative_scribble: "slice",
      lasso: "slice",
    }),
    ["positive", "negative", "box", ...Object.keys(STROKES)],
  );
  assert.deepEqual(
    shown({ positive_point: "slice", negative_point: "slice", box: "slice" }),
    ["positive", "negative", "box"],
  );
  assert.deepEqual(shown({}), []);
  assert.deepEqual(
    Object.values(STROKES).map(({ kind, positive }) => [kind, positive]),
    [
      ["scribble", true],
      ["scribble", false],
      ["lasso", true],
    ],
  );
});

test("a scribble stays an open line and a lasso always closes", () => {
  // Cornerstone closes a freehand line whose end is within this many pixels
  // of its start, and any line when open contours are not allowed.
  for (const mode of ["positive_scribble", "negative_scribble"])
    assert.deepEqual(strokeConfiguration(mode), {
      allowOpenContours: true,
      closeContourProximity: 0,
    });
  assert.deepEqual(strokeConfiguration("lasso"), {
    allowOpenContours: false,
    closeContourProximity: 10,
  });
});

test("a stroke is thinned to vertices one voxel apart with both ends kept", () => {
  const drawn = line(400);
  const sent = thinStroke(drawn);
  assert.ok(sent.length < drawn.length / 3, String(sent.length));
  assert.deepEqual(sent[0], drawn[0]);
  const rounded = drawn.map((p) => p.map((v) => Math.round(v * 1e5) / 1e5));
  assert.deepEqual(sent[sent.length - 1], rounded[rounded.length - 1]);
  assert.equal(sent[sent.length - 1][0], 199.75);
  for (let i = 1; i < sent.length - 1; i++)
    assert.ok(apart(sent[i], sent[i - 1]) >= 1, String(i));
  // Every vertex is one that was drawn, in drawing order, on the same slice.
  let from = 0;
  for (const vertex of sent) {
    const at = rounded.findIndex(
      (p, i) => i >= from && p.every((v, axis) => v === vertex[axis]),
    );
    assert.ok(at >= from, JSON.stringify(vertex));
    from = at + 1;
    assert.equal(vertex[2], 41);
  }
  // The same stroke is always sent the same way: the server compares it.
  assert.deepEqual(thinStroke(drawn), sent);
  // A click or a very short stroke is one vertex.
  assert.deepEqual(thinStroke([[5.123456789, 6, 7]]), [[5.12346, 6, 7]]);
  assert.deepEqual(
    thinStroke([
      [5, 6, 7],
      [5.2, 6.1, 7],
    ]),
    [
      [5, 6, 7],
      [5.2, 6.1, 7],
    ],
  );
  assert.deepEqual(thinStroke([]), []);
});

test("no stroke is sent with more vertices than the server accepts", () => {
  const long = thinStroke(line(5000, 1));
  assert.equal(long.length, MAX_STROKE_VERTICES);
  assert.deepEqual(long[0], [100, 80, 41]);
  assert.deepEqual(long[long.length - 1].slice(0, 1), [5099]);
  assert.equal(new Set(long.map(String)).size, long.length);
  const outline = thinStroke(ring(4000, 300), MAX_STROKE_VERTICES, true);
  assert.equal(outline.length, MAX_STROKE_VERTICES);
  assert.equal(new Set(outline.map(String)).size, outline.length);
  // With many strokes each gets a smaller share, so a request stays bounded.
  assert.equal(strokeLimit(0), 256);
  assert.equal(strokeLimit(1), 256);
  assert.equal(strokeLimit(16), 256);
  assert.equal(strokeLimit(17), 240);
  assert.equal(strokeLimit(128), 32);
  for (let count = 1; count <= 128; count++) {
    const limit = strokeLimit(count);
    assert.ok(limit >= 3 && limit <= MAX_STROKE_VERTICES);
    assert.ok(count * limit <= MAX_REQUEST_VERTICES, String(count));
    assert.ok(thinStroke(line(5000, 1), limit).length <= limit);
  }
});

test("a lasso is an outline of at least three vertices that the server closes", () => {
  const drawn = ring(600);
  // The freehand tool ends a closed line on its first point again.
  const sent = thinStroke([...drawn, drawn[0]], MAX_STROKE_VERTICES, true);
  assert.ok(sent.length >= 3 && sent.length <= MAX_STROKE_VERTICES);
  assert.ok(apart(sent[sent.length - 1], sent[0]) >= 1);
  for (let i = 1; i < sent.length; i++)
    assert.ok(apart(sent[i], sent[i - 1]) >= 1, String(i));
  // An outline smaller than a voxel grid step still has three corners.
  const tiny = thinStroke(ring(40, 0.4), MAX_STROKE_VERTICES, true);
  assert.equal(tiny.length, 3);
  assert.equal(new Set(tiny.map(String)).size, 3);
});

test("the hint sent for a stroke has the documented shape", () => {
  const scribble = strokeObject(
    {
      id: "s-17",
      target: "Spleen",
      kind: "scribble",
      positive: false,
      closed: false,
      selected: true,
    },
    [
      [120, 88.5, 41],
      [121.2, 90, 41],
      [123, 93.4, 41],
    ],
    256,
  );
  assert.deepEqual(scribble, {
    id: "s-17",
    target: "Spleen",
    kind: "scribble",
    coordinates: [
      [120, 88.5, 41],
      [121.2, 90, 41],
      [123, 93.4, 41],
    ],
    positive: false,
    selected: true,
  });
  const square = [
    [100, 80, 41],
    [140, 80, 41],
    [140, 120, 41],
    [100, 120, 41],
  ];
  // A lasso marks a region to include whatever the tool recorded.
  const lasso = strokeObject(
    {
      id: "l-3",
      target: "Spleen",
      kind: "lasso",
      positive: false,
      closed: true,
      selected: false,
    },
    [...square, square[0]],
    256,
  );
  assert.deepEqual(lasso, {
    id: "l-3",
    target: "Spleen",
    kind: "lasso",
    coordinates: square,
    positive: true,
    selected: false,
  });
  // A scribble that was closed while editing is sent as the loop it shows.
  const loop = strokeObject(
    { id: "s-1", target: "", kind: "scribble", positive: true, closed: true },
    square,
    256,
  );
  assert.deepEqual(loop.coordinates, [...square, square[0]]);
  assert.equal(loop.positive, true);
});

test("hints are sent in the order they were drawn, whatever their ids", () => {
  const hint = (id, kind) => ({ id, kind });
  const sent = drawingOrder([
    { order: 3, hint: hint("a", "lasso") },
    { order: 1, hint: hint("z", "scribble") },
    { order: 2, hint: hint("m", "point") },
    // Two hints that share a place keep one stable order between requests.
    { order: 4, hint: hint("q", "box") },
    { order: 4, hint: hint("b", "point") },
  ]);
  assert.deepEqual(
    sent.map((item) => item.id),
    ["z", "m", "a", "b", "q"],
  );
  // Only the hint is sent: the place is the viewer's own bookkeeping.
  assert.deepEqual(sent[0], { id: "z", kind: "scribble" });
});
