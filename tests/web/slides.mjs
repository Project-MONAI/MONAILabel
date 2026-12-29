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
import { importRefusal } from "../../packages/server/src/monailabel/server/static/dataset-import.js";
import { evaluationSetAction } from "../../packages/server/src/monailabel/server/static/evaluation-sets.js";
import { reviewIndex } from "../../packages/server/src/monailabel/server/static/review-items.js";
import { bindTrainingSamples } from "../../packages/server/src/monailabel/server/static/training-samples.js";
import {
  SLIDE_WORK,
  sampleType,
  submitted,
  viewerButtons,
  wholeImageWork,
} from "../../packages/server/src/monailabel/server/static/workspace-lists.js";

const MiB = 1024 ** 2;
const GiB = 1024 ** 3;
const file = (name, size) => ({ name, size });
const ordinary = "Each file must be at most 128 MiB.";

test("a whole slide is named as one in the dataset list", () => {
  const slide = { levels: [{ width: 100000, height: 80000 }] };
  assert.equal(sampleType({ kind: "image2d", slide }), "Whole slide");
  assert.equal(sampleType({ kind: "image2d", slide: null }), "Image");
  assert.equal(sampleType({ kind: "image2d" }), "Image");
  assert.equal(sampleType({ kind: "volume3d" }), "Volume");
  assert.equal(sampleType({ kind: "video" }), "Video");
});

test("only a slide may be larger than an ordinary image file", () => {
  for (const name of ["slide.svs", "slide.tif", "slide.TIFF"]) {
    assert.equal(importRefusal(file(name, 3 * GiB), null, false, 16 * GiB), "");
    assert.equal(importRefusal(file(name, 16 * GiB), null, false, 16 * GiB), "");
  }
  for (const name of ["scan.nii.gz", "photo.png", "photo.jpg", "slide.svs.zip"])
    assert.equal(
      importRefusal(file(name, 128 * MiB + 1), null, false, 16 * GiB),
      ordinary,
    );
  assert.equal(importRefusal(file("photo.png", 128 * MiB), null, false, 0), "");
});

test("a slide over the server's limit is refused before it is sent", () => {
  assert.equal(
    importRefusal(file("slide.svs", 16 * GiB + 1), null, false, 16 * GiB),
    "Whole slides must be at most 16 GiB.",
  );
  assert.equal(
    importRefusal(file("slide.svs", 3 * GiB), null, false, 2.5 * GiB),
    "Whole slides must be at most 2.5 GiB.",
  );
  assert.equal(
    importRefusal(file("slide.svs", 600 * MiB), null, false, 512 * MiB),
    "Whole slides must be at most 512 MiB.",
  );
});

test("a server that streams no slides keeps the ordinary limit", () => {
  assert.equal(
    importRefusal(file("slide.svs", 128 * MiB + 1), null, false, 0),
    ordinary,
  );
  assert.equal(importRefusal(file("slide.svs", 128 * MiB), null, false, 0), "");
});

test("labels are not imported with a whole slide", () => {
  assert.equal(
    importRefusal(file("slide.tif", GiB), file("slide_mask.tif", MiB), true, 16 * GiB),
    "Whole slides are imported without labels. Choose Images only.",
  );
  assert.equal(
    importRefusal(file("slide.tif", MiB), file("slide_mask.tif", 128 * MiB + 1), true, 16 * GiB),
    ordinary,
  );
  assert.equal(
    importRefusal(file("slide.tif", MiB), file("slide_mask.tif", MiB), true, 16 * GiB),
    "",
  );
});

const levels = [{ width: 100000, height: 80000 }];
const biopsy = { id: "s", kind: "image2d", slide: { levels }, annotation_id: null };
const photo = { id: "i", kind: "image2d", slide: null, annotation_id: null };
const region = { id: "u", asset_id: "s", annotation_id: "r1", revision: 1 };

test("actions for a complete image are not offered for a whole slide", () => {
  assert.equal(wholeImageWork(biopsy), false);
  assert.equal(wholeImageWork(photo), true);
  assert.equal(wholeImageWork({ kind: "volume3d" }), true);
  assert.equal(wholeImageWork({ kind: "video" }), false);
  // The reason names what is missing and where the work happens instead.
  for (const text of [
    "one region at a time in QuPath",
    "Independent readings",
    "label map import",
    "pinned locations",
  ])
    assert.ok(SLIDE_WORK.includes(text), text);
});

test("a reviewer opens a slide once one of its regions is submitted", () => {
  const reviewer = { roles: ["reviewer"], ...reviewIndex([], []) };
  assert.equal(submitted(reviewer, biopsy), false);
  assert.equal(viewerButtons(reviewer, biopsy), "");
  const waiting = { roles: ["reviewer"], ...reviewIndex([region], []) };
  assert.equal(submitted(waiting, biopsy), true);
  assert.match(viewerButtons(waiting, biopsy), /data-action="viewer"[^>]*>.*QuPath/);
  assert.doesNotMatch(viewerButtons(waiting, biopsy), /ohif/);
  // An ordinary image still needs its own annotation, whatever its regions.
  const other = { roles: ["reviewer"], ...reviewIndex([{ ...region, asset_id: "i" }], []) };
  assert.equal(submitted(other, photo), false);
  assert.equal(viewerButtons(other, photo), "");
  assert.equal(submitted(other, { ...photo, annotation_id: "a" }), true);
  assert.equal(submitted(other, undefined), false);
  // An annotator opens the slide to draw its first region.
  assert.match(
    viewerButtons({ roles: ["annotator"], ...reviewIndex([], []) }, biopsy),
    /QuPath/,
  );
});

test("a slide is not sent to an evaluation set", async () => {
  for (const name of ["evaluation-set-create", "evaluation-set-extend"]) {
    let called = false;
    const state = {
      project: { id: "p" },
      roles: ["manager"],
      assets: [biopsy, photo],
      videos: [],
      evaluationSets: [{ id: "e", name: "Held out", member_groups: [] }],
      selectedFiles: new Set(["s", "i"]),
    };
    await assert.rejects(
      evaluationSetAction(name, "e", {
        state,
        api: () => {
          called = true;
        },
      }),
      /a whole slide has them for regions only/,
    );
    assert.equal(called, false);
  }
});

// The few nodes of the training form that the sample picker reads and writes.
function trainingForm() {
  const nodes = new Map();
  const node = (selector) => {
    if (!nodes.has(selector))
      nodes.set(selector, {
        hidden: false,
        value: "",
        innerHTML: "",
        textContent: "",
        addEventListener() {},
        querySelector: () => ({ indeterminate: false }),
      });
    return nodes.get(selector);
  };
  const host = { querySelector: node, addEventListener() {} };
  return {
    list: node("[data-training-images]"),
    querySelector: () => host,
    elements: {
      training_labels: { value: "reviewed" },
      training_scope: { value: "selected" },
      training_limit: { value: "" },
    },
  };
}

test("a slide with an accepted region can be picked as a training sample", () => {
  const picker = (units, decisions) => {
    const index = reviewIndex(units, decisions);
    const state = {
      assets: [
        { ...biopsy, name: "biopsy.svs", group_id: "g1", split: "train" },
        { ...photo, name: "photo.png", group_id: "g2", split: "train" },
      ],
      videos: [],
      modelSplits: [],
      selectedFiles: new Set(),
      ...index,
    };
    const form = trainingForm();
    bindTrainingSamples(form, {
      state,
      learner: { id: "l" },
      latestDecision: (a) => index.decisionsByAnnotation.get(a.annotation_id),
    });
    return form.list.innerHTML;
  };
  const accepted = [{ id: "d", annotation_id: "r1", verdict: "accepted" }];
  assert.match(picker([region], accepted), /biopsy\.svs/);
  assert.doesNotMatch(picker([region], accepted), /photo\.png/);
  // A region still waiting for review, or no region at all, offers nothing.
  assert.doesNotMatch(picker([region], []), /biopsy\.svs/);
  assert.doesNotMatch(picker([], []), /biopsy\.svs/);
});
