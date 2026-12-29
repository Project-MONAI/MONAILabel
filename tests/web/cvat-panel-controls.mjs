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

// The CVAT editor page around a scripted viewer. The test plays the server.
const settle = () => new Promise(setImmediate);
const sentence =
  "Tuned tools is a fine-tuned version and segments one image, region, frame or slice " +
  "at a time. Use SAM 2.1 to propagate through a volume or video.";
const inputs = { positive_point: "slice", negative_point: "slice", box: "slice" };
const models = [
  {
    id: "base",
    name: "SAM 2.1",
    interaction: { inputs, video_scopes: ["frame", "range"] },
    supported_targets: ["Forceps"],
    target_colors: { Forceps: "#b17a65" },
  },
  { id: "tuned", name: "Tuned tools", interaction: { inputs, video_scopes: ["frame"] } },
  // One trained model, trained twice.
  ...[1, 2].map((day) => ({
    id: "tools-" + day,
    name: "Tool tracker",
    learner_id: "tools",
    created_at: `2026-12-0${day}T09:00:00Z`,
  })),
];
let page = 0;
async function editor(native, { roles = ["annotator"], submitted = null } = {}) {
  const elements = new Map();
  const element = () => ({
    value: "",
    textContent: "",
    hidden: false,
    disabled: false,
    children: [],
    options: [],
    dataset: {},
    error: false,
    classList: {
      toggle(_, on) {
        this.owner.error = on;
      },
    },
    append(...nodes) {
      this.children.push(...nodes);
    },
    replaceChildren(...nodes) {
      this.children = [];
      this.options = nodes;
    },
    setAttribute() {},
    insertAdjacentHTML() {},
    remove() {},
  });
  const $ = (selector) => {
    if (!elements.has(selector)) {
      const node = element();
      node.classList.owner = node;
      elements.set(selector, node);
    }
    return elements.get(selector);
  };
  const posts = [];
  let tick;
  Object.assign(globalThis, {
    document: {
      querySelector: $,
      querySelectorAll: () => [],
      addEventListener() {},
      createElement: element,
      createElementNS: element,
    },
    window: { addEventListener() {} },
    location: { pathname: "/cvat/editor-1" },
    Option: class {
      constructor(text, value) {
        Object.assign(this, { text, value });
      }
    },
    setInterval(callback) {
      tick = callback;
    },
    async fetch(url, { method, body }) {
      const sent = body && JSON.parse(body);
      if (method === "POST") posts.push({ url, body: sent });
      const reply = (json) => ({ ok: true, status: 200, json: async () => json });
      if (url === "/api/auth/me") return reply({ id: "user-1" });
      if (url === "/api/cvat/editors/editor-1")
        return reply({
          video: { id: "clip", revision: 0, frames: 60, annotation_id: null },
          project: {
            id: "project",
            labels: [{ id: 1, name: "Grasper", color: "#32d6bb" }],
            annotation_model_id: "base",
          },
          editor: {
            mode: "annotation",
            base_revision: 0,
            label_map: { 1: 101 },
            submitted_annotation_id: submitted,
          },
          roles,
          detection_models: models,
          range_refusals: { tuned: sentence },
        });
      if (url === "/api/projects/project/decisions") return reply([]);
      if (url === "/api/cvat/editors/editor-1/health") return reply({ problem: null });
      if (url === "/api/projects/project/assistant")
        return reply({
          message: "Requested undo in CVAT.",
          conversation_id: "c",
          data: {
            client_action: "video_edit",
            operation: sent.message.startsWith("Redo") ? "redo" : "undo",
            project_id: "project",
            video_id: "clip",
            editor_id: "editor-1",
            base_revision: 0,
            draft_signature: "s".repeat(64),
          },
        });
      if (url === "/api/videos/clip/cvat-submit") return reply({ revision: 1 });
      throw new Error(url);
    },
  });
  await import(
    `../../packages/server/src/monailabel/server/static/cvat.js?controls=${++page}`
  );
  await settle();
  $("#editor").contentWindow = { monaiVideo: native };
  const view = {
    $,
    posts,
    messages: () => $("#messages").children.map((node) => node.textContent),
    async tick() {
      tick();
      await settle();
    },
    async click(selector) {
      await $(selector).onclick();
      await settle();
    },
    async choose(model) {
      $("#detection-model").value = model;
      $("#detection-model").onchange();
      await view.tick();
    },
    async version(model) {
      $("#model-version").value = model;
      $("#model-version").onchange();
      await view.tick();
    },
    async name(label) {
      $("#target-label").value = label;
      $("#target-label").oninput();
      await view.tick();
    },
    // The models as Model lists them, group by group.
    listed: () =>
      $("#detection-model").children.flatMap((group) =>
        (group.children || []).map((option) => [option.text, option.value]),
      ),
    async ask(text) {
      $("#prompt").value = text;
      await $("#chat").onsubmit();
      await settle();
    },
  };
  await view.tick();
  return view;
}
function scripted(overrides = {}) {
  const calls = [];
  return {
    calls,
    applied: false,
    last: true,
    undone: [],
    ready: () => true,
    frame: () => 0,
    hasSelection: () => false,
    selection: () => "",
    objects: () => [],
    ended: async () => [],
    configureHints: async () => {},
    snapshot: async () => "s".repeat(64),
    context: async () => ({
      frame: 0,
      client_id: null,
      label: null,
      labels: [101],
      box: null,
      points: null,
      occluded: false,
      draft_signature: "s".repeat(64),
    }),
    proposalApplied() {
      return this.applied;
    },
    async proposalIsLast() {
      return this.applied && this.last;
    },
    undoneProposals() {
      return [...this.undone];
    },
    async undoProposal() {
      calls.push(["undoProposal"]);
      if (!this.applied)
        throw new Error(
          "There is no applied proposal to undo. The draft was not changed.",
        );
      if (!this.last)
        throw new Error(
          "The draft changed after the proposal was applied, so the proposal was not undone and your edits are kept. Use CVAT Undo to step back through them.",
        );
      this.applied = false;
      this.undone.push("p1");
      return { removed: 4, restored: null };
    },
    async history(operation) {
      calls.push(["history", operation]);
    },
    async save() {
      calls.push(["save"]);
    },
    ...overrides,
  };
}

test("Track range is not offered for a fine-tuned SAM version, in the server's words", async () => {
  const view = await editor(scripted());
  // The base model tracks a range.
  assert.equal(view.$("#detection-model").value, "base");
  assert.equal(view.$("#track-range").disabled, false);
  assert.equal(view.$("#track-count").disabled, false);
  assert.equal(view.$("#range-refusal").hidden, true);
  assert.equal(view.$("#range-refusal").textContent, "");

  await view.choose("tuned");
  assert.equal(view.$("#track-range").disabled, true);
  assert.equal(view.$("#track-count").disabled, true);
  assert.equal(view.$("#range-refusal").hidden, false);
  assert.equal(view.$("#range-refusal").textContent, sentence);
  // One frame at a time is what the version does.
  assert.equal(view.$("#update-frame").disabled, false);
  // A click that reaches the handler anyway asks the server for nothing.
  await view.click("#track-range");
  assert.equal(view.$("#status").textContent, sentence);
  assert.equal(view.$("#status").error, true);
  assert.deepEqual(view.posts, []);

  await view.choose("base");
  assert.equal(view.$("#track-range").disabled, false);
  assert.equal(view.$("#track-count").disabled, false);
  assert.equal(view.$("#range-refusal").hidden, true);
});

test("a trained model is listed once, with its versions in a menu beside it", async () => {
  const view = await editor(scripted());
  assert.deepEqual(view.listed(), [
    ["SAM 2.1", "base"],
    ["Tuned tools", "tuned"],
    // The entry stands for the newest version until another is chosen.
    ["Tool tracker", "tools-2"],
  ]);
  // A model with one version has no Version menu.
  assert.equal(view.$("#model-version").hidden, true);
  assert.equal(view.$('label[for="model-version"]').hidden, true);
  await view.choose("tools-2");
  assert.equal(view.$("#model-version").hidden, false);
  assert.deepEqual(
    view.$("#model-version").options.map((option) => [option.text, option.value]),
    [
      ["v2 · 2 Dec 2026", "tools-2"],
      ["v1 · 1 Dec 2026", "tools-1"],
    ],
  );
  assert.equal(view.$("#model-version").value, "tools-2");
  // The chosen version is the model that annotates and that a prompt is sent with.
  await view.version("tools-1");
  assert.equal(view.$("#detection-model").value, "tools-1");
  assert.equal(view.listed().at(-1)[1], "tools-1");
  await view.ask("Undo the last edit");
  assert.equal(view.posts.at(-1).body.context.model_id, "tools-1");
  await view.choose("base");
  assert.equal(view.$("#model-version").hidden, true);
  assert.deepEqual(view.$("#model-version").options, []);
});

test("the color of the named label is shown beside Target label", async () => {
  const view = await editor(scripted());
  const dot = () => view.$("#target-color");
  // The project's only label is named from the start, in its own color.
  assert.equal(view.$("#target-label").value, "Grasper");
  assert.match(dot().innerHTML, /fill="#32d6bb"/);
  assert.equal(dot().hidden, false);
  // A name the model segments that is no label yet: the color it gets as a label.
  await view.name("forceps");
  assert.match(dot().innerHTML, /fill="#b17a65"/);
  // A name that is neither has no color to show, and another model may not know it.
  await view.name("Thread");
  assert.equal(dot().hidden, true);
  await view.name("Forceps");
  assert.equal(dot().hidden, false);
  await view.choose("tuned");
  assert.equal(dot().hidden, true);
});

test("Undo proposal is offered only while a proposal can be taken back", async () => {
  const native = scripted();
  const view = await editor(native);
  assert.equal(view.$("#undo-proposal").disabled, true);
  native.applied = true;
  await view.tick();
  assert.equal(view.$("#undo-proposal").disabled, false);

  await view.click("#undo-proposal");
  assert.deepEqual(native.calls, [["undoProposal"]]);
  assert.equal(view.$("#status").textContent, "Proposal undone.");
  assert.equal(view.$("#status").error, false);
  assert.match(view.messages().at(-1), /^Undid the last applied proposal\./);
  await view.tick();
  assert.equal(view.$("#undo-proposal").disabled, true);

  // A second request is refused in words, and the viewer is released again.
  await view.click("#undo-proposal");
  assert.equal(
    view.$("#status").textContent,
    "There is no applied proposal to undo. The draft was not changed.",
  );
  assert.equal(view.$("#status").error, true);
  assert.equal(view.$("#editor").inert, false);
});

test("an undo after a newer edit says why the proposal was kept", async () => {
  const native = scripted({ applied: true, last: false });
  const view = await editor(native);
  await view.click("#undo-proposal");
  assert.match(view.$("#status").textContent, /^The draft changed after the proposal/);
  assert.match(view.$("#status").textContent, /your edits are kept/);
  assert.equal(view.$("#status").error, true);
  assert.equal(native.applied, true);
  assert.equal(view.$("#editor").inert, false);
});

test("the assistant's Undo takes back a whole proposal, else one CVAT step", async () => {
  const native = scripted({ applied: true });
  const view = await editor(native);
  await view.ask("Undo that.");
  assert.deepEqual(native.calls, [["undoProposal"]]);
  assert.equal(view.$("#status").textContent, "Proposal undone.");

  // With nothing of a proposal left to undo, Undo and Redo are CVAT's own steps.
  await view.ask("Undo that.");
  await view.ask("Redo that.");
  assert.deepEqual(native.calls.slice(1), [
    ["history", "undo"],
    ["history", "redo"],
  ]);
  assert.equal(view.$("#status").textContent, "Redid the last edit.");

  // After a newer edit the proposal is not what Undo refers to.
  const edited = scripted({ applied: true, last: false });
  const other = await editor(edited);
  await other.ask("Undo that.");
  assert.deepEqual(edited.calls, [["history", "undo"]]);
  assert.equal(edited.applied, true);
});

test("submitting names the proposals that were taken back", async () => {
  const native = scripted({ applied: true });
  const view = await editor(native);
  await view.click("#undo-proposal");
  await view.click("#submit");
  assert.deepEqual(view.posts.at(-1), {
    url: "/api/videos/clip/cvat-submit",
    body: { editor_id: "editor-1", undone_proposal_ids: ["p1"] },
  });
});

test("Undo proposal is not offered to an account that cannot edit the draft", async () => {
  for (const options of [{ roles: ["reviewer"] }, { submitted: "a".repeat(32) }]) {
    const native = scripted({ applied: true });
    const view = await editor(native, options);
    assert.equal(view.$("#undo-proposal").disabled, true);
  }
});
