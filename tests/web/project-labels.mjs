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

// The labels a project has, on its overview: each with its color, how far it is and its
// guidance, and one dialog to adjust a label. Nobody adds one here.
import assert from "node:assert/strict";
import test from "node:test";
import {
  SHOWN,
  labelChanges,
  labelDialog,
  labelsCard,
  saveLabel,
} from "../../packages/server/src/monailabel/server/static/project-labels.js";
import { home } from "../../packages/server/src/monailabel/server/static/overview.js";
import {
  labelDot,
  labelOption,
  labelTag,
  labelTagOf,
  nameTag,
} from "../../packages/server/src/monailabel/server/static/ui.js";

const project = {
  id: "p1",
  name: "Abdomen",
  instructions: "Portal venous phase.",
  version: 4,
  annotation_model_id: "vista",
  defaults: { 1: "unet" },
  structure_guide: { 1: "Include the hilum. <b>" },
  labels: [
    { id: 0, name: "Background", color: "#000000" },
    { id: 1, name: "Spleen", color: "#9D6CA2" },
    { id: 2, name: 'Liver "left"', color: "#dd8265" },
    { id: 3, name: "Lesion", color: "#3f9c80" },
  ],
};
const models = [
  { id: "vista", name: "VISTA3D" },
  { id: "unet", name: "Spleen model" },
];
const state = (changes = {}) => ({
  project,
  models,
  roles: ["manager"],
  labelUse: [
    { label_id: 1, cases: 6, accepted: 4 },
    { label_id: 2, cases: 1, accepted: 0 },
    { label_id: 3, cases: 0, accepted: 0 },
  ],
  ...changes,
});
const form = (values) => ({ get: (name) => values[name] ?? null });
const rows = (html) => html.match(/<tr><th scope="row">.*?<\/tr>/gs) || [];

test("a label's color is one square, and a name without a color gets an empty one", () => {
  assert.equal(
    labelDot("#a05da0"),
    '<svg class="label-dot" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="#a05da0"/></svg>',
  );
  // The color is an attribute of the drawing: the content policy blocks inline styles.
  for (const unknown of [undefined, null, "", "red", '#fff" onload="x'])
    assert.equal(
      labelDot(unknown),
      '<svg class="label-dot unset" viewBox="0 0 12 12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="none"/></svg>',
    );
  assert.equal(
    labelTag(project.labels[2]),
    `<span class="label-tag">${labelDot("#dd8265")}Liver &quot;left&quot;</span>`,
  );
  assert.equal(
    nameTag("Aorta", undefined),
    `<span class="label-tag">${labelDot()}Aorta</span>`,
  );
  // A label that the project no longer has keeps the name it was given, without a color.
  assert.equal(labelTagOf(project, "1"), labelTag(project.labels[1]));
  assert.equal(
    labelTagOf(project, 9, "Archived <label>"),
    "Archived &lt;label&gt;",
  );
  assert.equal(labelTagOf(project, 9), "Label 9");
  // A menu cannot draw a color, so each option carries it for the square beside the menu.
  assert.equal(
    labelOption(project.labels[1], true),
    '<option value="1" data-color="#9D6CA2" selected>Spleen</option>',
  );
});

test("the card lists each label with its color, cases and guidance", () => {
  const html = labelsCard(state());
  assert.match(html, /<section class="card labels-card">.*<h2>Labels<\/h2>/s);
  const [spleen, liver, lesion] = rows(html);
  assert.equal(rows(html).length, 3);
  assert.doesNotMatch(html, /Background/);
  assert.ok(spleen.includes(`${labelDot("#9D6CA2")}Spleen</span>`));
  assert.match(spleen, /<strong>4<\/strong> of 6 cases accepted/);
  // Which model annotates a label is chosen where masks are made: the card marks none.
  assert.doesNotMatch(html, /Default|data-page="models"|Spleen model|VISTA3D/);
  assert.match(
    spleen,
    /class="label-note">Include the hilum\. &lt;b&gt;<\/td>/,
  );
  assert.match(liver, /class="label-note"><span class="muted">None<\/span>/);
  assert.match(liver, /<strong>0<\/strong> of 1 case accepted/);
  assert.match(lesion, /No masks yet/);
  assert.match(liver, /aria-label="Edit Liver &quot;left&quot;"/);
  assert.match(spleen, /data-action="edit-label" data-id="1"/);
  // Labels are named where masks are made: the card adds none, and says where they come from.
  assert.doesNotMatch(html, /<input|new-label|Add label/);
  assert.match(html, /A project gets a label when masks of it are generated/);
  assert.ok(!html.includes("style=") && !/structure/i.test(html));
});

test("a member is offered no Edit", () => {
  const html = labelsCard(state({ roles: ["annotator"], labelUse: [] }));
  assert.equal(rows(html).length, 3);
  assert.doesNotMatch(html, /edit-label/);
  assert.equal(html.match(/<span class="muted">None<\/span>/g).length, 2);
  assert.doesNotMatch(html, /<th scope="col"><span class="sr-only">Edit/);
});

test("a project without a label has no card", () => {
  assert.equal(
    labelsCard(state({ project: { ...project, labels: [project.labels[0]] } })),
    "",
  );
  assert.equal(labelsCard(state({ project: { ...project, labels: [] } })), "");
});

test("a project with labels and no samples yet lists them under its first step", () => {
  const empty = home(state({ user: { is_admin: true } }), [], 0, []);
  assert.match(empty, /Add your first samples/);
  assert.ok(
    empty.indexOf("Add your first samples") < empty.indexOf("labels-card"),
  );
  assert.equal(rows(empty).length, 3);
  // Nothing is listed without a label, or without a project.
  const bare = { ...project, labels: [project.labels[0]], structure_guide: {} };
  assert.doesNotMatch(
    home(state({ project: bare, user: { is_admin: true } }), [], 0, []),
    /labels-card/,
  );
  assert.doesNotMatch(
    home(
      state({ project: null, roles: [], user: { is_admin: true } }),
      [],
      0,
      [],
    ),
    /labels-card/,
  );
});

test("more labels than the card shows are behind one button", () => {
  const many = {
    ...project,
    labels: [
      project.labels[0],
      ...Array.from({ length: SHOWN + 3 }, (_, index) => ({
        id: index + 1,
        name: `Label ${index + 1}`,
        color: "#112233",
      })),
    ],
  };
  const short = labelsCard(state({ project: many }));
  assert.equal(rows(short).length, SHOWN);
  assert.match(
    short,
    new RegExp(`data-action="all-labels">Show all ${SHOWN + 3}<`),
  );
  const all = labelsCard(state({ project: many, allLabels: many.id }));
  assert.equal(rows(all).length, SHOWN + 3);
  assert.match(all, /data-action="all-labels">Show fewer</);
  // The choice is kept for one project.
  assert.equal(
    rows(labelsCard(state({ project: many, allLabels: "other" }))).length,
    SHOWN,
  );
  assert.doesNotMatch(labelsCard(state()), /all-labels/);
});

test("the dialog of a label holds its color and its guidance", () => {
  const html = labelDialog(state(), project.labels[1]);
  assert.match(html, /<input type="color" name="color" value="#9d6ca2">/);
  assert.match(html, /name="standard-color">Use the standard color again/);
  assert.match(
    html,
    /<textarea name="guide" rows="4" maxlength="1000">Include the hilum\. &lt;b&gt;<\/textarea>/,
  );
  assert.doesNotMatch(html, /default|Models|Spleen model/);
  // A label keeps its name and ID: saved masks refer to them.
  assert.doesNotMatch(html, /type="text"|name="name"/);
});

test("only what differs from the label is a change", () => {
  const [, spleen, liver] = project.labels;
  const same = { color: "#9d6ca2", guide: "Include the hilum. <b>" };
  assert.deepEqual(labelChanges(project, spleen, form(same)), {
    color: undefined,
    guide: null,
  });
  assert.deepEqual(
    labelChanges(project, spleen, form({ ...same, color: "#0000FF" })),
    { color: "#0000ff", guide: null },
  );
  // The standard color replaces any color chosen in the same form.
  assert.deepEqual(
    labelChanges(
      project,
      spleen,
      form({ ...same, color: "#ff0000", "standard-color": "on" }),
    ),
    { color: null, guide: null },
  );
  // A note is kept with the notes of the other labels, and an empty one is taken out.
  assert.deepEqual(
    labelChanges(
      project,
      liver,
      form({ color: "#dd8265", guide: "  Whole organ.  " }),
    ),
    {
      color: undefined,
      guide: { 1: "Include the hilum. <b>", 2: "Whole organ." },
    },
  );
  assert.deepEqual(
    labelChanges(project, spleen, form({ color: "#9d6ca2", guide: " " })),
    { color: undefined, guide: {} },
  );
});

test("each write is checked against the version the one before returned", async () => {
  const calls = [];
  let version = 7;
  const api = async (path, method, body) => {
    calls.push([path, method, body]);
    return { version: ++version };
  };
  const at = { version: 7 };
  await saveLabel(api, project, project.labels[1], at, {
    color: "#112233",
    guide: { 1: "Whole organ." },
  });
  assert.equal(at.version, 9);
  assert.deepEqual(calls, [
    [
      "/projects/p1",
      "PATCH",
      {
        name: "Abdomen",
        instructions: "Portal venous phase.",
        structure_guide: { 1: "Whole organ." },
        base_version: 7,
      },
    ],
    [
      "/projects/p1/label-colors",
      "PATCH",
      { targets: ["Spleen"], color: "#112233", base_version: 8 },
    ],
  ]);
});

test("the standard color is asked for by no color, and nothing changed means no write", async () => {
  const calls = [];
  const api = async (path, method, body) => {
    calls.push([path, method, body]);
    return { version: 5 };
  };
  const at = { version: 4 };
  await saveLabel(api, project, project.labels[2], at, {
    color: null,
    guide: null,
  });
  assert.deepEqual(calls, [
    [
      "/projects/p1/label-colors",
      "PATCH",
      { targets: ['Liver "left"'], color: null, base_version: 4 },
    ],
  ]);
  assert.equal(at.version, 5);
  calls.length = 0;
  await saveLabel(api, project, project.labels[2], at, {
    color: undefined,
    guide: null,
  });
  assert.deepEqual(calls, []);
  assert.equal(at.version, 5);
});

test("a write refused halfway leaves the version of the write before it", async () => {
  const at = { version: 4 };
  let writes = 0;
  const api = async () => {
    if (++writes === 2) throw new Error("changed by someone else");
    return { version: 5 };
  };
  await assert.rejects(
    saveLabel(api, project, project.labels[1], at, {
      color: "#112233",
      guide: { 1: "Whole organ." },
    }),
    /changed by someone else/,
  );
  assert.equal(at.version, 5);
});
