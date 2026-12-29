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
  clearMask,
  mergeMask,
  remember,
  resultPlace,
  resultVoxels,
  revert,
  segmentChanges,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/segmentation-edits.js";

for (const axis of [0, 1, 2]) {
  test(`OHIF clearing preserves other labels and source slices on axis ${axis}`, () => {
    const shape = [4, 5, 6];
    const original = Uint8Array.from({ length: 120 }, (_, i) =>
      i % 3 ? 1 : 2,
    );
    const current = original.slice();
    const result = clearMask(
      current,
      { label_ids: [1], slice: { axis, index: 2 } },
      shape,
    );
    assert.deepEqual(current, original);
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < 5; j++)
        for (let k = 0; k < 6; k++) {
          const n = (i * 5 + j) * 6 + k;
          assert.equal(
            result[n],
            [i, j, k][axis] === 2 && original[n] === 1 ? 0 : original[n],
          );
        }
  });
}
test("invalid clear requests cannot change the source mask", () => {
  const current = Uint8Array.of(1, 2, 1, 2);
  for (const action of [
    { label_ids: [] },
    { label_ids: [0] },
    { label_ids: [1], slice: { axis: 3, index: 0 } },
    { label_ids: [1], slice: { axis: 0, index: 2 } },
    { label_ids: [1], image_region: {} },
  ])
    assert.throws(() => clearMask(current, action, [2, 1, 2]));
  assert.deepEqual(current, Uint8Array.of(1, 2, 1, 2));
  assert.deepEqual(
    clearMask(current, { label_ids: [1, 2] }, [2, 1, 2]),
    new Uint8Array(4),
  );
});

test("undo keeps the latest snapshot even when one mask exceeds the memory budget", () => {
  const s = { undo: [], redo: [], proposal: null };
  const before = Uint8Array.of(1, 1, 1, 1, 1, 1, 1, 1);
  remember(s, before, 4);
  assert.equal(s.undo.length, 1);
  assert.equal(revert(s, "undo", new Uint8Array(8)), before);
  for (let i = 0; i < 9; i++) remember(s, Uint8Array.of(i), 4);
  assert.deepEqual(
    s.undo.map((item) => item.mask[0]),
    [5, 6, 7, 8],
  );
  for (let i = 0; i < 9; i++) remember(s, Uint8Array.of(i));
  assert.equal(s.undo.length, 5);
});

test("undo and redo restore the proposal that produced each mask", () => {
  const s = { undo: [], redo: [], proposal: null };
  const manual = Uint8Array.of(0, 0);
  const proposed = Uint8Array.of(1, 1);
  remember(s, manual);
  s.proposal = "proposal";
  assert.equal(revert(s, "undo", proposed), manual);
  assert.equal(s.proposal, null);
  assert.equal(revert(s, "redo", manual), proposed);
  assert.equal(s.proposal, "proposal");
  // A later clear is a correction of the same proposal.
  remember(s, proposed);
  assert.equal(revert(s, "undo", Uint8Array.of(0, 1)), proposed);
  assert.equal(s.proposal, "proposal");
});

test("undo without assistant history changes nothing", () => {
  const s = { undo: [], redo: [], proposal: "proposal" };
  assert.throws(
    () => revert(s, "undo", Uint8Array.of(1)),
    /No assistant change to undo/,
  );
  assert.throws(
    () => revert(s, "redo", Uint8Array.of(1)),
    /No assistant change to redo/,
  );
  assert.deepEqual(s, { undo: [], redo: [], proposal: "proposal" });
});

// A volume of 6 x 5 x 8 voxels; the image shown is a slice along the third axis.
const SHAPE = [6, 5, 8];
const at = (i, j, k) => (i * SHAPE[1] + j) * SHAPE[2] + k;
/** A mask with `label` in the block [i0, i1) x [j0, j1) of the slices [k0, k1). */
function block(label, [i0, i1], [j0, j1], [k0, k1], mask = null) {
  const result = mask ? mask.slice() : new Uint8Array(6 * 5 * 8);
  for (let i = i0; i < i1; i++)
    for (let j = j0; j < j1; j++)
      for (let k = k0; k < k1; k++) result[at(i, j, k)] = label;
  return result;
}
const EMPTY = new Uint8Array(6 * 5 * 8);
const shown = (index, axis = 2) => ({ axis, index });

test("a result with nothing where it was asked for counts no voxel", () => {
  const spleen = { label_ids: [1] };
  const result = block(1, [1, 4], [1, 3], [2, 6]);
  assert.equal(resultVoxels(result, spleen, SHAPE), 3 * 2 * 4);
  assert.equal(resultVoxels(EMPTY, spleen, SHAPE), 0);
  // A result for one image counts that image alone, along whichever axis it lies.
  const on = (axis, index) => ({ ...spleen, slice: { axis, index } });
  assert.equal(resultVoxels(result, on(2, 3), SHAPE), 3 * 2);
  assert.equal(resultVoxels(result, on(2, 0), SHAPE), 0);
  assert.equal(resultVoxels(result, on(2, 7), SHAPE), 0);
  assert.equal(resultVoxels(result, on(0, 1), SHAPE), 2 * 4);
  assert.equal(resultVoxels(result, on(0, 4), SHAPE), 0);
  assert.equal(resultVoxels(result, on(1, 2), SHAPE), 3 * 4);
  assert.equal(resultVoxels(result, on(1, 3), SHAPE), 0);
  // Voxels of a label the model was not asked for are not its result.
  assert.equal(
    resultVoxels(block(2, [0, 6], [0, 5], [0, 8]), spleen, SHAPE),
    0,
  );
});

test("a result on the image shown moves nothing", () => {
  const result = block(1, [1, 4], [1, 3], [2, 6]);
  for (const index of [2, 3, 4, 5])
    assert.equal(resultPlace(EMPTY, result, SHAPE, shown(index)), null);
  // One changed voxel on the image shown is enough, also beside a larger part.
  const edge = block(1, [0, 1], [0, 1], [7, 8], result);
  assert.equal(resultPlace(EMPTY, edge, SHAPE, shown(7)), null);
  // Refining: only the border of an existing mask changes, on the image shown.
  const refined = block(1, [4, 5], [1, 3], [3, 4], result);
  assert.equal(resultPlace(result, refined, SHAPE, shown(3)), null);
});

test("a result on other images shows the image with most of it", () => {
  // Wider on slice 5 than on the slices 3, 4 and 6.
  const result = block(
    1,
    [0, 5],
    [0, 4],
    [5, 6],
    block(1, [1, 3], [1, 3], [3, 7]),
  );
  for (const index of [0, 1, 2, 7]) {
    const place = resultPlace(EMPTY, result, SHAPE, shown(index));
    assert.equal(place[2], 5);
    // The place is a voxel of the result, in the middle of those on that image.
    assert.equal(result[at(...place)], 1);
    assert.deepEqual(place, [2, 1, 5]);
  }
  // A frame has nothing in its middle: the place is the voxel of it nearest to that.
  const inside = block(
    0,
    [1, 4],
    [1, 4],
    [5, 6],
    block(1, [0, 5], [0, 5], [5, 6]),
  );
  assert.equal(inside[at(2, 2, 5)], 0);
  assert.deepEqual(resultPlace(EMPTY, inside, SHAPE, shown(0)), [0, 2, 5]);
  // A single voxel far from the image shown.
  const voxel = block(2, [5, 6], [4, 5], [0, 1]);
  assert.deepEqual(resultPlace(EMPTY, voxel, SHAPE, shown(7)), [5, 4, 0]);
});

test("images that hold as much are told apart by their distance from the one shown", () => {
  // A block of equal slices, as a fixture model returns it.
  const result = block(1, [1, 4], [1, 3], [2, 5]);
  assert.equal(resultPlace(EMPTY, result, SHAPE, shown(0))[2], 2);
  assert.equal(resultPlace(EMPTY, result, SHAPE, shown(7))[2], 4);
  assert.equal(resultPlace(EMPTY, result, SHAPE, shown(6))[2], 4);
});

test("a result that changes nothing moves nothing", () => {
  assert.equal(resultPlace(EMPTY, EMPTY, SHAPE, shown(3)), null);
  const kept = block(1, [1, 4], [1, 3], [2, 6]);
  // The model returned the mask as it was: the person is not sent to it again.
  assert.equal(resultPlace(kept, kept.slice(), SHAPE, shown(0)), null);
});

test("of two separate parts the larger one is shown", () => {
  const small = block(1, [0, 2], [0, 2], [0, 2]);
  const both = block(1, [1, 5], [1, 5], [5, 7], small);
  // The image shown lies between them and nearer to the small part.
  const place = resultPlace(EMPTY, both, SHAPE, shown(3));
  assert.equal(place[2], 5);
  assert.ok(place[0] >= 1 && place[0] < 5 && place[1] >= 1 && place[1] < 5);
  // An image of either part already shows the result.
  assert.equal(resultPlace(EMPTY, both, SHAPE, shown(1)), null);
  assert.equal(resultPlace(EMPTY, both, SHAPE, shown(6)), null);
  // Only the part that is new counts: the small one was there before.
  assert.equal(resultPlace(small, both, SHAPE, shown(1))[2], 5);
});

test("a result that only removes voxels is shown where it removed most", () => {
  const before = block(
    1,
    [0, 5],
    [0, 4],
    [5, 6],
    block(1, [1, 3], [1, 3], [3, 7]),
  );
  // The model's answer is smaller: nothing is left on slice 5, less on slice 6.
  const after = block(
    0,
    [0, 6],
    [0, 5],
    [5, 6],
    block(0, [1, 2], [1, 3], [6, 7], before),
  );
  const place = resultPlace(before, after, SHAPE, shown(1));
  assert.equal(place[2], 5);
  assert.equal(before[at(...place)], 1);
  assert.equal(after[at(...place)], 0);
  // On an image that lost voxels the person already sees the change.
  assert.equal(resultPlace(before, after, SHAPE, shown(6)), null);
  // An image the result left as it was, although the label is on it, does not show it.
  assert.equal(resultPlace(before, after, SHAPE, shown(4))[2], 5);
  // Everything removed.
  assert.equal(resultPlace(before, EMPTY, SHAPE, shown(0))[2], 5);
});

test("the image shown may lie along any source axis", () => {
  const result = block(1, [4, 6], [0, 2], [1, 3]);
  // Along the first axis the result is on the slices 4 and 5, along the second on 0 and 1.
  assert.equal(resultPlace(EMPTY, result, SHAPE, shown(4, 0)), null);
  assert.deepEqual(resultPlace(EMPTY, result, SHAPE, shown(0, 0)), [4, 0, 1]);
  assert.equal(resultPlace(EMPTY, result, SHAPE, shown(1, 1)), null);
  assert.deepEqual(resultPlace(EMPTY, result, SHAPE, shown(4, 1)), [4, 1, 1]);
});

test("a slice result that was applied while another image is shown is found", () => {
  // The merge of a proposal for slice 2 changes that slice only.
  const prediction = block(1, [1, 4], [1, 3], [0, 8]);
  const proposal = { label_ids: [1], slice: { axis: 2, index: 2 } };
  const merged = mergeMask(EMPTY, prediction, proposal, SHAPE);
  assert.equal(resultPlace(EMPTY, merged, SHAPE, shown(2)), null);
  assert.deepEqual(resultPlace(EMPTY, merged, SHAPE, shown(6)), [2, 1, 2]);
});

const SPLEEN = { id: 1, name: "Spleen", color: "#9d6cb0" };
const LIVER = { id: 2, name: "Liver", color: "#dd8265" };
const BACKGROUND = { id: 0, name: "Background", color: "#000000" };
/** What is done to the segment of each label: added, renamed, or only colored. */
const changes = (labels, followed, segments, color) =>
  Object.fromEntries(
    segmentChanges(labels, followed, segments, color).map((change) => [
      change.name,
      change.add ? "add" : change.rename ? "rename" : "keep",
    ]),
  );

test("a label without a segment gets one with its name and color", () => {
  const labels = [BACKGROUND, SPLEEN, LIVER];
  assert.deepEqual(segmentChanges(labels, labels, {}), [
    {
      id: 1,
      name: "Spleen",
      color: [157, 108, 176, 255],
      add: true,
      rename: false,
    },
    {
      id: 2,
      name: "Liver",
      color: [221, 130, 101, 255],
      add: true,
      rename: false,
    },
  ]);
  // A mask that is not there yet has no segments either. Background is never one.
  assert.deepEqual(changes(labels, labels, undefined), {
    Spleen: "add",
    Liver: "add",
  });
  assert.deepEqual(segmentChanges([BACKGROUND], [BACKGROUND], {}), []);
});

test("a segment that was there before its label takes the label's name", () => {
  // The project had no label when the mask was made; "Segment 1" is OHIF's name
  // for a segment a person added in its list.
  const invented = { 1: { label: "Segment 1" } };
  const [change] = segmentChanges([BACKGROUND, SPLEEN], [BACKGROUND], invented);
  assert.deepEqual(change, {
    id: 1,
    name: "Spleen",
    color: [157, 108, 176, 255],
    add: false,
    rename: true,
  });
  // A second label arrives beside one that is followed already.
  assert.deepEqual(
    changes([BACKGROUND, SPLEEN, LIVER], [BACKGROUND, SPLEEN], {
      1: { label: "Spleen" },
      2: { label: "Segment 2" },
    }),
    { Spleen: "keep", Liver: "rename" },
  );
});

test("a label renamed in the project renames its segment", () => {
  const renamed = { ...SPLEEN, name: "Spleen (whole)" };
  assert.deepEqual(
    changes([BACKGROUND, renamed, LIVER], [BACKGROUND, SPLEEN, LIVER], {
      1: { label: "Spleen" },
      2: { label: "Liver" },
    }),
    { "Spleen (whole)": "rename", Liver: "keep" },
  );
});

test("a name given in the viewer's list stays while the project keeps the label's", () => {
  const labels = [BACKGROUND, SPLEEN, LIVER];
  const segments = { 1: { label: "Spleen checked" }, 2: { label: "Liver" } };
  assert.deepEqual(changes(labels, labels, segments), {
    Spleen: "keep",
    Liver: "keep",
  });
  // Until the project renames that label.
  const renamed = { ...SPLEEN, name: "Spleen (whole)" };
  assert.deepEqual(changes([BACKGROUND, renamed, LIVER], labels, segments), {
    "Spleen (whole)": "rename",
    Liver: "keep",
  });
});

test("every segment takes its label's color, or the one color of a comparison", () => {
  const labels = [BACKGROUND, SPLEEN, LIVER];
  const segments = { 1: { label: "Spleen" }, 2: { label: "Liver" } };
  assert.deepEqual(
    segmentChanges(labels, labels, segments).map((change) => change.color),
    [
      [157, 108, 176, 255],
      [221, 130, 101, 255],
    ],
  );
  assert.deepEqual(
    segmentChanges(labels, labels, segments, "#ffff00").map(
      (change) => change.color,
    ),
    [
      [255, 255, 0, 255],
      [255, 255, 0, 255],
    ],
  );
});

test("a mask put back into OHIF is shown on an image that holds it", async () => {
  const { readFileSync } = await import("node:fs");
  const source = (name) =>
    readFileSync(
      new URL(
        `../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/${name}`,
        import.meta.url,
      ),
      "utf8",
    );
  // A generated mask of a label that starts far from the first image: the viewer
  // opens on image 0 of the last axis, and the mask lies on images 20 to 24.
  const shape = [8, 8, 40];
  const empty = new Uint8Array(8 * 8 * 40);
  const mask = new Uint8Array(empty.length);
  for (let i = 2; i < 6; i++)
    for (let j = 2; j < 6; j++)
      for (let k = 20; k < 25; k++)
        if (k === 22 || (i > 2 && i < 5)) mask[(i * 8 + j) * 40 + k] = 1;
  const place = resultPlace(empty, mask, shape, { axis: 2, index: 0 });
  assert.equal(place[2], 22);
  assert.equal(mask[(place[0] * 8 + place[1]) * 40 + place[2]], 1);
  // An image that already shows some of it stays as it is.
  assert.equal(resultPlace(empty, mask, shape, { axis: 2, index: 21 }), null);
  // Both a model's result and a mask that is put back use the one function, and
  // the view is read again while the viewer is still opening.
  const overlays = source("review-overlays.js");
  assert.match(
    overlays,
    /export function showChange\(services, s, before, after\) \{\s+try \{\s+const place = resultPlace\(\s+before,\s+after,\s+s\.asset\.spatial_shape,\s+s\.transfer\.scope\(\),\s+\);\s+if \(place\) jumpTo\(services, s\.asset, place\);\s+return Boolean\(place\);\s+\} catch \{\s+return null;/,
  );
  const session = source("annotation-session.js");
  assert.match(
    session,
    /const before = s\.transfer\.read\(\);\s+remember\(s, before\);[\s\S]*?s\.transfer\.write\(mask\);[\s\S]*?const shown = showChange\(\s+servicesManager\.services,\s+s,\s+before,\s+mask,\s+\);\s+if \(shown === null && tries\)\s+setTimeout\(\(\) => show\(tries - 1\), 500\);/,
  );
  assert.match(
    source("Panel.tsx"),
    /showChange\(servicesManager\.services, s, current, merged\);/,
  );
});
