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
import { viewerButtons } from "../../packages/server/src/monailabel/server/static/workspace-lists.js";
import { collaboration } from "../../packages/server/src/monailabel/server/static/annotation-work.js";

test("volumes and images use the installed viewer integrations", () => {
  const state = { roles: ["manager"] };
  const asset = { id: "sample", kind: "volume3d" };
  const volume = viewerButtons(state, asset);
  assert.deepEqual(
    [...volume.matchAll(/data-action="([^"]+)"/g)].map((m) => m[1]),
    ["viewer", "ohif"],
  );
  assert.match(volume, /Slicer/);
  const slide = viewerButtons(state, { ...asset, kind: "image2d" });
  assert.match(slide, /QuPath/);
  assert.doesNotMatch(slide, /slicer|ohif|editor/i);
});

test("a sealed reading has no reconciliation action until authorized", () => {
  const state = {
    roles: ["annotator"],
    pairs: [{ id: "pair", asset_id: "sample", submitted: 1, mine: false }],
  };
  const html = collaboration(
    state,
    new Map([["sample", { name: "demo" }]]),
    (_, rows) => rows.join(""),
  );
  assert.match(html, /1 \/ 2/);
  assert.doesNotMatch(html, /case-read|case-reconcile|case-cancel|case-editor/);
});

test("viewer buttons appear only where the role can open the sample", () => {
  const sample = { id: "sample", kind: "volume3d" };
  const submitted = { ...sample, annotation_id: "revision" };
  const shown = (roles, asset) =>
    viewerButtons({ roles }, asset).includes('data-action="viewer"');
  assert.equal(shown(["annotator"], sample), true);
  assert.equal(shown(["annotator"], submitted), true);
  assert.equal(shown(["manager"], sample), true);
  // A reviewer cannot save an annotation draft, so there is nothing to open
  // until an annotation is submitted for review.
  assert.equal(shown(["reviewer"], sample), false);
  assert.equal(viewerButtons({ roles: ["reviewer"] }, sample), "");
  assert.equal(shown(["reviewer"], submitted), true);
});
