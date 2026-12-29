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
  modelEntries,
  targetColor,
  versionDay,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/model-menu.js";

const vista = {
  id: "vista",
  name: "VISTA3D",
  catalog_group: "Radiology segmentation",
  target_colors: { "Left kidney": "#b95d39", Liver: "#dd8265" },
};
const trained = [1, 2, 3].map((day) => ({
  id: "unet-" + day,
  name: "Spleen U-Net",
  learner_id: "setup",
  created_at: `2026-12-0${day}T09:00:00Z`,
}));
const other = { id: "other", name: "Liver U-Net", learner_id: "other-setup" };
const models = [vista, ...trained, other];
const listed = (...args) =>
  modelEntries(models, ...args).map((entry) => [
    entry.group,
    entry.name,
    entry.chosen.id,
  ]);

test("a trained model is listed once, standing for one of its versions", () => {
  // The newest, until another is chosen.
  assert.deepEqual(listed(""), [
    ["Radiology segmentation", "VISTA3D", "vista"],
    ["Trained models", "Spleen U-Net", "unet-3"],
    ["Trained models", "Liver U-Net", "other"],
  ]);
  // The selected version, as the project's default or a reply may name any of them.
  assert.equal(listed("unet-1")[1][2], "unet-1");
  // The version chosen last stays when another model is selected.
  assert.equal(listed("vista", { setup: "unet-2" })[1][2], "unet-2");
  assert.equal(listed("vista", { setup: "deleted" })[1][2], "unet-3");
  const [, entry] = modelEntries(models, "unet-2");
  assert.equal(entry.key, "setup");
  assert.deepEqual(
    [...entry.versions].reverse().map((model) => versionDay(entry.versions, model)),
    ["v3 · 3 Dec 2026", "v2 · 2 Dec 2026", "v1 · 1 Dec 2026"],
  );
  assert.equal(versionDay([other], other), "v1");
});

test("the color of the named label is the project's, else the model's standard color", () => {
  const labels = [
    { id: 0, name: "Background", color: "#000000" },
    { id: 1, name: "Liver", color: "#1f6fd0" },
  ];
  assert.equal(targetColor(" liver ", labels, vista), "#1f6fd0");
  assert.equal(targetColor("left kidney", labels, vista), "#b95d39");
  // A name that is neither has none, and nor does the background or an empty field.
  assert.equal(targetColor("Lesion", labels, vista), "");
  assert.equal(targetColor("Background", labels, vista), "");
  assert.equal(targetColor("", labels, vista), "");
  assert.equal(targetColor("Left kidney", labels, other), "");
  assert.equal(targetColor("Liver", undefined, undefined), "");
});
