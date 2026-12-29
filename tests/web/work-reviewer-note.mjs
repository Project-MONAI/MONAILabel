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

// My Work shows an annotator what the reviewer wrote when a case came back.
import assert from "node:assert/strict";
import test from "node:test";
import { reviewerNote } from "../../packages/server/src/monailabel/server/static/work.js";

const asset = { id: "a1", annotation_id: "n1" };
const state = (comment) => ({
  decisionsByAnnotation: new Map([
    ["n1", { annotation_id: "n1", verdict: "changes_requested", comment }],
  ]),
});

test("a returned case shows the reviewer's comment, escaped and whole", () => {
  const long = "The upper pole is cut off on slices 20 to 24. "
    .repeat(4)
    .trim();
  assert.equal(
    reviewerNote(state(long), asset, "changes_requested"),
    `<p class="reviewer-note"><strong>Reviewer:</strong> ${long}</p>`,
  );
  assert.equal(
    reviewerNote(state('<b onclick="x">fix</b>'), asset, "changes_requested"),
    '<p class="reviewer-note"><strong>Reviewer:</strong> &lt;b onclick=&quot;x&quot;&gt;fix&lt;/b&gt;</p>',
  );
});

test("there is no note without a comment, or on a case that did not come back", () => {
  assert.equal(reviewerNote(state(""), asset, "changes_requested"), "");
  assert.equal(reviewerNote(state("  "), asset, "changes_requested"), "");
  assert.equal(reviewerNote(state("Looks right"), asset, "accepted"), "");
  assert.equal(reviewerNote(state("Old remark"), asset, "pending"), "");
  assert.equal(
    reviewerNote(
      { decisionsByAnnotation: new Map() },
      asset,
      "changes_requested",
    ),
    "",
  );
  assert.equal(reviewerNote({}, asset, "changes_requested"), "");
});
