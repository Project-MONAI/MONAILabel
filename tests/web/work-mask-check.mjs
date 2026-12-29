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

// Check mask in Reviews shows a reviewer the shape flags the annotator saw in My Work,
// named apart from the whole-image figures.
import assert from "node:assert/strict";
import test from "node:test";
import {
  generatedMasks,
  maskQueue,
} from "../../packages/server/src/monailabel/server/static/agents.js";
import { maskReport } from "../../packages/server/src/monailabel/server/static/work.js";

const finding = (index, text) => ({ index, text, position: [1, 2, index] });
// What a generated mask keeps for a label: its first five findings and how many there are.
const issues = [
  {
    label_id: 1,
    findings: [
      finding(116, "2 disconnected regions"),
      finding(131, "Enclosed gap"),
      finding(132, "2 disconnected regions"),
      finding(133, "3 disconnected regions"),
      finding(134, "2 disconnected regions"),
    ],
    count: 6,
  },
];
const whole = (flags = []) => ({
  label_id: 1,
  name: "Spleen <b>",
  count: 96414,
  fraction: 0.0023571,
  components: 1,
  previous_count: null,
  flags,
});

function workState() {
  return {
    project: {
      id: "p",
      version: 3,
      labels: [
        { id: 0, name: "Background" },
        { id: 1, name: "Spleen <b>" },
      ],
    },
    roles: ["annotator"],
    assets: [
      {
        id: "asset-a",
        name: "spleen_53.nii.gz",
        kind: "volume3d",
        revision: 0,
        annotation_id: null,
      },
    ],
    drafts: [],
    models: [{ id: "segmenter", name: "Segmenter" }],
    agents: { generated: ["proposal-a"], models: [], checkers: [] },
    viewerCapabilities: {},
    selectedMasks: new Set(),
    jobs: [
      {
        id: "batch",
        kind: "batch_annotate",
        status: "succeeded",
        request: { plan: {}, model_id: "segmenter", label_ids: [1] },
        result: {
          checks: [
            {
              asset_id: "asset-a",
              revision: 0,
              proposal_id: "proposal-a",
              issues,
            },
          ],
        },
      },
    ],
  };
}

test("the two checks of a saved mask are named apart, each with its own count", () => {
  const html = maskReport(workState(), "spleen_53.nii.gz", {
    annotation_id: "n1",
    revision: 1,
    structures: [whole()],
    slices: issues,
  });
  // One piece in the whole image and several regions on a slice are both true.
  assert.ok(
    html.includes(
      "<summary>spleen_53.nii.gz · revision 1 · Whole image: 0 flags · Slice by slice: 6 shape flags</summary>",
    ),
  );
  assert.ok(html.startsWith("<details open>"));
  const [first, second] = html.split("<h3>Slice by slice</h3>");
  assert.ok(first.includes("<h3>Whole image</h3>"));
  assert.ok(first.includes("<small>1 component</small>"));
  assert.ok(first.includes("<td>No flags</td>"));
  assert.ok(!first.includes("disconnected regions"));
  assert.ok(second.includes("<p>6 shape flags</p>"));
  assert.ok(
    second.includes("<p>Spleen &lt;b&gt; · 3 disconnected regions (K 133)</p>"),
  );
  assert.ok(second.includes("<p>Spleen &lt;b&gt; · Enclosed gap (K 131)</p>"));
  assert.equal(second.split("disconnected regions").length - 1, 4);
  assert.ok(second.includes("<p>and 1 more</p>"));
});

test("a reviewer sees the count and the lines that My Work showed for the mask", () => {
  const state = workState();
  const queue = maskQueue(state, generatedMasks(state));
  const report = maskReport(state, "spleen_53.nii.gz", {
    annotation_id: "n1",
    revision: 1,
    structures: [whole()],
    slices: issues,
  });
  assert.ok(queue.includes("<summary>6 shape flags</summary>"));
  assert.ok(report.includes("Slice by slice: 6 shape flags"));
  const lines = [
    ...queue.matchAll(/<p>(Spleen [^<]*\(K \d+\)|and \d+ more)<\/p>/g),
  ].map((match) => match[1]);
  assert.equal(lines.length, 6);
  for (const line of lines) assert.ok(report.includes(`<p>${line}</p>`), line);
});

test("a mask without a finding says so in both parts, and whole-image flags keep their place", () => {
  const state = workState();
  const quiet = { annotation_id: "n1", revision: 2, structures: [whole()] };
  const none = maskReport(state, "Case <i>", { ...quiet, slices: [] });
  assert.ok(
    none.includes(
      "<summary>Case &lt;i&gt; · revision 2 · Whole image: 0 flags · Slice by slice: 0 shape flags</summary>",
    ),
  );
  assert.ok(none.startsWith("<details >"));
  assert.ok(
    none.includes(
      '<h3>Slice by slice</h3><div class="mask-flags"><p>No shape flags</p></div>',
    ),
  );
  // One mask opened from Reviews is shown open; a server that sends no slices is not an error.
  assert.ok(
    maskReport(state, "Case", quiet, true).startsWith("<details open>"),
  );
  assert.ok(maskReport(state, "Case", quiet).includes("No shape flags"));
  const flagged = maskReport(state, "Case", {
    ...quiet,
    structures: [
      whole(["Disconnected regions", "Covers at least 90% of the image"]),
    ],
    slices: [{ label_id: 1, findings: [finding(0, "Enclosed gap")], count: 1 }],
  });
  assert.ok(
    flagged.includes("Whole image: 2 flags · Slice by slice: 1 shape flag<"),
  );
  assert.ok(
    flagged.includes(
      "<td>Disconnected regions · Covers at least 90% of the image</td>",
    ),
  );
  assert.ok(flagged.startsWith("<details open>"));
});
