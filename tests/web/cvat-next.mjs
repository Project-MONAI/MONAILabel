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
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  NOTHING_WAITING,
  editorAddress,
  editorCall,
  frameRanges,
  nextQuery,
  openNext,
  rangeLabel,
  unitFromHash,
} from "../../packages/server/src/monailabel/server/static/cvat-next.js";

const statics = "../../packages/server/src/monailabel/server/static/";
const html = readFileSync(
  new URL(statics + "cvat.html", import.meta.url),
  "utf8",
);
const HERE = "http://workspace.test/cvat/editor/ed1";
const UNUSABLE =
  "This editor cannot open the next sample. Return to the workspace to choose it.";
const video = (more = {}) => ({
  asset_id: "clip2",
  kind: "video",
  name: "second.mp4",
  revision: 0,
  unit: null,
  same_sample: false,
  open: {
    method: "POST",
    path: "/api/videos/clip2/editor",
    body: { base_revision: 0, mode: "annotation" },
  },
  ...more,
});

test("the question names this viewer, the mode and what is open", () => {
  assert.equal(
    nextQuery({ mode: "annotation", current: "clip" }),
    "viewer=cvat&mode=annotation&current=clip",
  );
  assert.equal(
    nextQuery({ mode: "review", current: "clip", unit: "u1" }),
    "viewer=cvat&mode=review&current=clip&current_unit=u1",
  );
  // A range is only ever named together with its video.
  assert.equal(
    nextQuery({ mode: "review", unit: "u1" }),
    "viewer=cvat&mode=review",
  );
});

test("only the editor of the next video, in this mode, is started", () => {
  assert.deepEqual(editorCall(video(), "annotation"), {
    path: "/videos/clip2/editor",
    body: { base_revision: 0, mode: "annotation" },
  });
  const open = video().open;
  for (const [why, next, mode] of [
    ["another mode", video(), "review"],
    ["no call", video({ open: null }), "annotation"],
    ["not a video", video({ kind: "volume3d" }), "annotation"],
    [
      "another sample's editor",
      video({ open: { ...open, path: "/api/videos/other/editor" } }),
      "annotation",
    ],
    [
      "another route",
      video({ open: { ...open, path: "/api/videos/clip2/cvat-submit" } }),
      "annotation",
    ],
    [
      "another site",
      video({
        open: {
          ...open,
          path: "https://elsewhere.test/api/videos/clip2/editor",
        },
      }),
      "annotation",
    ],
    [
      "another method",
      video({ open: { ...open, method: "DELETE" } }),
      "annotation",
    ],
    ["no body", video({ open: { ...open, body: null } }), "annotation"],
    [
      "no revision",
      video({ open: { ...open, body: { mode: "annotation" } } }),
      "annotation",
    ],
    [
      "more than the editor takes",
      video({ open: { ...open, body: { ...open.body, editor_id: "x" } } }),
      "annotation",
    ],
    ["an id that is a path", video({ asset_id: "../projects" }), "annotation"],
    ["nothing", null, "annotation"],
  ])
    assert.throws(() => editorCall(next, mode), { message: UNUSABLE }, why);
});

test("this tab only goes to an editor page of this workspace", () => {
  assert.equal(
    editorAddress("/cvat/editor/ed2", HERE),
    "http://workspace.test/cvat/editor/ed2",
  );
  assert.equal(
    editorAddress("/cvat/editor/ed2", HERE, "u2"),
    "http://workspace.test/cvat/editor/ed2#unit=u2",
  );
  // A range that is not an identifier is not put into the address.
  assert.equal(
    editorAddress("/cvat/editor/ed2", HERE, "u2&x=1"),
    "http://workspace.test/cvat/editor/ed2",
  );
  for (const url of [
    "https://cvat.elsewhere.test/tasks/1/jobs/2",
    "//elsewhere.test/cvat/editor/ed2",
    "/cvat/editor/ed2/../../datasets",
    "/datasets",
    "/cvat/editor/ed2?next=/x",
    "/cvat/editor/ed2#unit=other",
    "javascript:alert(1)",
    "http://workspace.test/cvat/editor/ed2",
    "cvat/editor/ed2",
    "/cvat/editor/",
    "?",
    "",
    undefined,
    null,
    7,
  ])
    assert.throws(() => editorAddress(url, HERE), { message: UNUSABLE }, url);
});

test("the address names the frame range to review", () => {
  assert.equal(unitFromHash("#unit=abc123"), "abc123");
  assert.equal(unitFromHash("unit=abc123&x=1"), "abc123");
  for (const hash of ["", "#", "#other=1", "#unit=", "#unit=a/b", undefined])
    assert.equal(unitFromHash(hash), null, String(hash));
});

test("the frame ranges of a video carry their latest decision", () => {
  const units = [
    {
      id: "u1",
      asset_id: "clip",
      name: "Frames 0–3",
      annotation_id: "a1",
      revision: 2,
      scope: { kind: "frames", start: 0, stop: 4 },
    },
    {
      id: "u2",
      asset_id: "clip",
      name: "Frames 4–4",
      annotation_id: "a2",
      revision: 1,
      scope: { kind: "frames", start: 4, stop: 5 },
    },
    // Another video's range, one that was never submitted, and an image region.
    {
      id: "u3",
      asset_id: "other",
      name: "Frames 0–1",
      annotation_id: "a3",
      scope: { kind: "frames", start: 0, stop: 2 },
    },
    {
      id: "u4",
      asset_id: "clip",
      name: "Frames 9–9",
      annotation_id: null,
      scope: { kind: "frames", start: 9, stop: 10 },
    },
    {
      id: "u5",
      asset_id: "clip",
      name: "Region 1",
      annotation_id: "a5",
      scope: { kind: "region" },
    },
  ];
  const decisions = [
    { id: "d1", annotation_id: "a1", verdict: "changes_requested" },
    { id: "d2", annotation_id: "a1", verdict: "accepted" },
    { id: "d3", annotation_id: "video", verdict: "accepted" },
  ];
  const ranges = frameRanges(units, decisions, "clip");
  assert.deepEqual(
    ranges.map((range) => [range.id, range.status, range.decision?.id ?? null]),
    [
      ["u1", "accepted", "d2"],
      ["u2", "pending", null],
    ],
  );
  assert.deepEqual(ranges.map(rangeLabel), [
    "Frames 0–3 · accepted",
    "Frames 4–4 · pending",
  ]);
  assert.equal(
    rangeLabel({ name: "Frames 1–2", status: "changes_requested" }),
    "Frames 1–2 · changes requested",
  );
  // An answer that is not a list holds no range.
  assert.deepEqual(frameRanges({ detail: "Not Found" }, null, "clip"), []);
});

// A scripted server for `openNext`, and what was done in which order.
function journey(answer, jobs = []) {
  const done = [];
  return {
    done,
    options: {
      projectId: "project",
      mode: "annotation",
      current: "clip",
      here: HERE,
      async api(path, method = "GET", body) {
        done.push([method, path, ...(body ? [body] : [])]);
        if (path.includes("/next-sample?")) return answer;
        if (method === "POST") return { id: "job", status: "queued" };
        return jobs.shift();
      },
      save: async () => done.push(["save"]),
      leave: (address) => done.push(["leave", address]),
      started: (id) => done.push(["started", id]),
      finished: () => done.push(["finished"]),
      progress: (text) => done.push(["progress", text]),
      pause: async (wait) => done.push(["pause", wait]),
    },
  };
}

test("the draft is saved before the next editor is prepared, and the tab leaves last", async () => {
  const { done, options } = journey({ next: video(), remaining: 0 }, [
    {
      id: "job",
      status: "running",
      progress_message: "Copying the clip to CVAT.",
    },
    { id: "job", status: "succeeded", result: { url: "/cvat/editor/ed2" } },
  ]);
  const result = await openNext(options);
  assert.deepEqual(result, {
    opened: true,
    same: false,
    name: "second.mp4",
    address: "http://workspace.test/cvat/editor/ed2",
  });
  assert.deepEqual(done, [
    [
      "GET",
      "/projects/project/next-sample?viewer=cvat&mode=annotation&current=clip",
    ],
    ["progress", "Saving your draft in CVAT…"],
    ["save"],
    ["POST", "/videos/clip2/editor", { base_revision: 0, mode: "annotation" }],
    ["started", "job"],
    ["progress", "Opening second.mp4…"],
    ["pause", 700],
    ["GET", "/jobs/job"],
    ["progress", "Copying the clip to CVAT."],
    ["pause", 700],
    ["GET", "/jobs/job"],
    ["finished"],
    ["progress", "Opening second.mp4…"],
    ["leave", "http://workspace.test/cvat/editor/ed2"],
    ["pause", 2000],
  ]);
});

test("nothing waiting, a failed save and a failed job all stay on the open video", async () => {
  const nothing = journey({ next: null, message: NOTHING_WAITING });
  assert.deepEqual(await openNext(nothing.options), {
    opened: false,
    message: "No more samples are waiting for you in this project.",
  });
  // The words are the server's; without them the viewer has its own.
  const silent = journey({ next: null });
  assert.equal((await openNext(silent.options)).message, NOTHING_WAITING);
  for (const { done } of [nothing, silent])
    assert.deepEqual(
      done.map(([what]) => what),
      ["GET"],
    );

  // With no draft to save, the editor is started at once and nothing says "saving".
  const kept = journey({ next: video() }, [
    { id: "job", status: "succeeded", result: { url: "/cvat/editor/ed2" } },
  ]);
  delete kept.options.save;
  assert.equal((await openNext(kept.options)).opened, true);
  assert.deepEqual(
    kept.done.slice(0, 3).map(([what, text]) => `${what} ${text}`),
    [
      "GET /projects/project/next-sample?viewer=cvat&mode=annotation&current=clip",
      "POST /videos/clip2/editor",
      "started job",
    ],
  );

  const unsaved = journey({ next: video() });
  unsaved.options.save = async () => {
    throw new Error("CVAT could not complete this operation.");
  };
  await assert.rejects(openNext(unsaved.options), /could not complete/);
  assert.ok(!unsaved.done.some(([what]) => ["POST", "leave"].includes(what)));

  for (const [job, message] of [
    [
      { id: "job", status: "failed", error: "CVAT is not healthy." },
      /not healthy/,
    ],
    [{ id: "job", status: "cancelled" }, /could not be opened: cancelled/],
    // An editor that is not a page of this workspace is not followed.
    [
      {
        id: "job",
        status: "succeeded",
        result: { url: "https://cvat.test/tasks/1/jobs/2" },
      },
      /cannot open the next sample/,
    ],
    [
      { id: "job", status: "succeeded", result: {} },
      /cannot open the next sample/,
    ],
  ]) {
    const failed = journey({ next: video() }, [job]);
    await assert.rejects(openNext(failed.options), message);
    assert.ok(!failed.done.some(([what]) => what === "leave"));
    // The cancel button is taken away again.
    assert.deepEqual(failed.done.at(-1), ["finished"]);
  }

  // An answer this editor cannot follow starts nothing and saves nothing.
  const foreign = journey({ next: video({ open: null }) });
  await assert.rejects(openNext(foreign.options), { message: UNUSABLE });
  assert.deepEqual(
    foreign.done.map(([what]) => what),
    ["GET"],
  );
});

test("another frame range of the open video stays in this editor", async () => {
  const unit = {
    id: "u2",
    name: "Frames 4–4",
    revision: 1,
    scope: { kind: "frames", start: 4, stop: 5 },
  };
  const range = journey({
    next: video({ asset_id: "clip", same_sample: true, unit }),
  });
  range.options.unit = "u1";
  assert.deepEqual(await openNext(range.options), {
    opened: true,
    same: true,
    unit,
  });
  assert.deepEqual(range.done, [
    [
      "GET",
      "/projects/project/next-sample?viewer=cvat&mode=annotation&current=clip&current_unit=u1",
    ],
  ]);
  // The open video is never opened a second time, and never without a range.
  for (const next of [
    video({ asset_id: "clip" }),
    video({ asset_id: "clip", same_sample: true }),
    video({ same_sample: true, unit }),
    video({
      asset_id: "clip",
      same_sample: true,
      unit: { ...unit, scope: { kind: "region" } },
    }),
  ]) {
    const refused = journey({ next });
    await assert.rejects(openNext(refused.options), { message: UNUSABLE });
    assert.deepEqual(
      refused.done.map(([what]) => what),
      ["GET"],
    );
  }
});

// A piece of the page: enough of an element for the panel.
function element(more = {}) {
  const node = {
    tagName: "BUTTON",
    value: "",
    textContent: "",
    title: "",
    hidden: false,
    disabled: false,
    open: true,
    parent: null,
    dataset: {},
    options: [],
    children: [],
    clicks: 0,
    classList: { toggle() {} },
    append() {},
    replaceChildren(...nodes) {
      node.options = nodes;
    },
    setAttribute(name, value) {
      if (name === "data-shortcut") node.dataset.shortcut = value;
    },
    insertAdjacentHTML() {},
    remove() {},
    focus() {},
    click() {
      node.clicks += 1;
    },
    closest(selector) {
      for (let at = node; at; at = at.parent)
        if (
          selector === "[hidden]"
            ? at.hidden
            : at.tagName === "DETAILS" && !at.open
        )
          return at;
      return null;
    },
    ...more,
  };
  return node;
}

// The editor page around a scripted bridge. `server` answers every request;
// the test presses buttons and keys.
const settle = async () => {
  for (let i = 0; i < 6; i++) await new Promise(setImmediate);
};
let page = 0;
async function editor({
  mode = "annotation",
  roles = ["annotator"],
  hash = "",
  server = {},
  units = [],
  decisions = [],
} = {}) {
  const panel = element({ tagName: "ASIDE" });
  // The two parts for review start as the page has them, before it knows its mode.
  const part = (id) =>
    element({
      tagName: "DETAILS",
      parent: panel,
      hidden: html.includes(`<details id="${id}" hidden>`),
      open: false,
    });
  const review = part("review");
  const aids = part("aids");
  // Every line the panel says, in order.
  const said = [];
  const line = element();
  Object.defineProperty(line, "textContent", {
    get: () => said.at(-1) ?? "",
    set: (text) => text !== said.at(-1) && said.push(text),
  });
  const nodes = new Map([
    ["#panel", panel],
    ["#review", review],
    ["#aids", aids],
    ["#status", line],
  ]);
  // The buttons are the ones of the page, with its words and shortcuts.
  for (const [id, parent] of [
    ["submit", panel],
    ["next-sample", panel],
    ["submit-next", panel],
    ["accept", review],
    ["changes", review],
    ["accept-next", review],
    ["changes-next", review],
  ]) {
    const tag = html.match(
      new RegExp(`<button\\s[^>]*\\bid="${id}"[^>]*>`),
    )?.[0];
    assert.ok(tag, id);
    const read = (name) => tag.match(new RegExp(`\\s${name}="([^"]*)"`))?.[1];
    const shortcut = read("data-shortcut");
    nodes.set(
      "#" + id,
      element({
        parent,
        title: read("title") ?? "",
        disabled: /\sdisabled\b/.test(tag),
        dataset: shortcut ? { shortcut } : {},
      }),
    );
  }
  const $ = (selector) => {
    const action = selector.match(/^\[data-shortcut~="([\w-]+)"\]$/)?.[1];
    if (action)
      return (
        [...nodes.values()].find((node) =>
          node.dataset.shortcut?.split(" ").includes(action),
        ) ?? null
      );
    if (!nodes.has(selector)) nodes.set(selector, element());
    return nodes.get(selector);
  };
  const done = [];
  // Every request of the page, and every time it draws over the video.
  const asked = [];
  const overlays = [];
  const state = {
    submitted: null,
    video: {
      id: "clip",
      name: "first.mp4",
      revision: 1,
      frames: 6,
      annotation_id: "video-r1",
    },
  };
  const native = {
    ready: () => true,
    frame: () => 0,
    hasSelection: () => false,
    selection: () => "",
    objects: () => [],
    configureHints: async () => {},
    ended: async () => [],
    proposalApplied: () => false,
    undoneProposals: () => [],
    showAnnotations() {},
    showOverlay: (key) => overlays.push(key),
    edits: () => "0:0",
    async save() {
      done.push(["save"]);
    },
    async setFrame(frame) {
      done.push(["frame", frame]);
    },
  };
  const handlers = { keydown: [], message: [], click: [] };
  let tick;
  Object.assign(globalThis, {
    document: {
      querySelector: $,
      querySelectorAll: () =>
        [...nodes.values()].filter((node) => node.dataset.shortcut),
      addEventListener: (name, handler) => handlers[name].push(handler),
      createElement: () => element(),
    },
    window: { addEventListener() {} },
    location: {
      pathname: "/cvat/editor/ed1",
      origin: "http://workspace.test",
      href: HERE + hash,
      hash,
      assign: (address) => done.push(["leave", address]),
    },
    Option: class {
      constructor(text, value) {
        Object.assign(this, { text, value });
      }
    },
    setInterval(callback) {
      tick = callback;
    },
    // The pauses of the page pass at once.
    setTimeout: (callback) => (queueMicrotask(callback), 0),
    sessionStorage: { getItem: () => null, setItem() {} },
    async fetch(url, { method, body }) {
      const sent = body && JSON.parse(body);
      const path = url.slice("/api".length);
      asked.push(`${method} ${path}`);
      const reply = (status, json) => ({
        ok: status < 400,
        status,
        json: async () => json,
      });
      if (path === "/auth/me") return reply(200, { id: "user-1" });
      if (path === "/cvat/editors/ed1")
        return reply(200, {
          video: { ...state.video },
          project: { id: "project", labels: [{ id: 1, name: "Grasper" }] },
          editor: {
            mode,
            base_revision: 1,
            label_map: { 1: 101 },
            task_id: 11,
            job_id: 21,
            submitted_annotation_id: state.submitted,
          },
          roles,
          detection_models: [],
        });
      if (path === "/cvat/editors/ed1/health")
        return reply(200, { problem: null });
      if (path === "/projects/project/decisions")
        return reply(200, [...decisions]);
      if (path === "/projects/project/review-units")
        return reply(200, [...units]);
      // What the test is about; the rest of the page's reading is not recorded.
      const key = `${method} ${path.split("?")[0]}`;
      if (server[key]) {
        done.push([method, path, ...(sent ? [sent] : [])]);
        const answer = await server[key](sent, path, state);
        return Array.isArray(answer) ? reply(...answer) : reply(200, answer);
      }
      return reply(404, { detail: "Not Found" });
    },
  });
  $("#editor").contentWindow = { monaiVideo: native };
  await import(`${statics}cvat.js?next=${++page}`);
  await settle();
  return {
    $,
    done,
    asked,
    overlays,
    native,
    review,
    aids,
    state,
    async tick() {
      tick();
      await settle();
    },
    async click(id) {
      await $(id).onclick();
      await settle();
    },
    press(code) {
      const event = {
        altKey: true,
        shiftKey: true,
        ctrlKey: false,
        metaKey: false,
        repeat: false,
        isComposing: false,
        code,
        getModifierState: () => false,
        preventDefault() {},
      };
      for (const handler of handlers.keydown) handler(event);
    },
    only: (...kinds) => done.filter(([what]) => kinds.includes(what)),
    said,
  };
}

const NEXT = "GET /projects/project/next-sample";
const EDITOR = "POST /videos/clip2/editor";
const job = {
  id: "job",
  status: "succeeded",
  result: { url: "/cvat/editor/ed2" },
};

test("Next sample saves the draft in CVAT and opens the next video in this tab", async () => {
  const view = await editor({
    server: {
      [NEXT]: () => ({ next: video(), remaining: 0, message: null }),
      [EDITOR]: () => [202, { ...job, status: "queued" }],
      "GET /jobs/job": () => job,
    },
  });
  const { $ } = view;
  // Nothing leaves before the editor is ready.
  assert.equal($("#next-sample").disabled, true);
  await view.tick();
  assert.equal($("#next-sample").disabled, false);
  await view.click("#next-sample");
  assert.deepEqual(view.done, [
    [
      "GET",
      "/projects/project/next-sample?viewer=cvat&mode=annotation&current=clip",
    ],
    ["save"],
    ["POST", "/videos/clip2/editor", { base_revision: 0, mode: "annotation" }],
    ["GET", "/jobs/job"],
    ["leave", "http://workspace.test/cvat/editor/ed2"],
  ]);
  assert.deepEqual(view.said, [
    "Saving your draft in CVAT…",
    "Opening second.mp4…",
  ]);
  // The editor is given back once the browser has had time to leave.
  assert.equal($("#editor").inert, false);
});

test("the editor is held still while the next sample is prepared", async () => {
  let release;
  const view = await editor({
    server: {
      [NEXT]: () => ({ next: video(), remaining: 0, message: null }),
      [EDITOR]: () => [
        202,
        {
          id: "job",
          status: "running",
          progress_message: "Copying the clip to CVAT.",
        },
      ],
      "GET /jobs/job": () => new Promise((resolve) => (release = resolve)),
    },
  });
  const { $ } = view;
  await view.tick();
  const leaving = view.click("#next-sample");
  await settle();
  assert.equal($("#editor").inert, true);
  assert.equal($("#status").textContent, "Copying the clip to CVAT.");
  // The job can be cancelled, and nothing else is started meanwhile.
  assert.equal($("#cancel").hidden, false);
  await view.tick();
  for (const id of ["next-sample", "submit-next", "submit", "save"])
    assert.equal($("#" + id).disabled, true, id);
  await view.click("#next-sample");
  assert.equal(view.only("POST").length, 1);
  release({ id: "job", status: "failed", error: "CVAT's disk is full." });
  await leaving;
  assert.equal($("#status").textContent, "CVAT's disk is full.");
  assert.equal($("#editor").inert, false);
  assert.equal($("#cancel").hidden, true);
  assert.deepEqual(view.only("leave"), []);
  await view.tick();
  assert.equal($("#next-sample").disabled, false);
});

test("when nothing waits the viewer says so and stays", async () => {
  const view = await editor({
    server: {
      [NEXT]: () => ({ next: null, remaining: 0, message: NOTHING_WAITING }),
    },
  });
  await view.tick();
  await view.click("#next-sample");
  assert.equal(
    view.$("#status").textContent,
    "No more samples are waiting for you in this project.",
  );
  assert.deepEqual(view.only("save", "POST", "leave"), []);
});

const submit = (sent, path, state) => {
  state.submitted = "video-r2";
  return [201, { id: "video-r2", revision: 2 }];
};
const SUBMITTED =
  "Tracks submitted for review. Choose Next sample to go on, or return to the workspace to open the new revision.";

test("Submit and next submits first, and a refused submission asks for nothing", async () => {
  const view = await editor({
    server: {
      "POST /videos/clip/cvat-submit": submit,
      [NEXT]: () => ({ next: video(), remaining: 3, message: null }),
      [EDITOR]: () => [202, job],
    },
  });
  await view.tick();
  assert.equal(view.$("#submit-next").disabled, false);
  assert.equal(view.$("#submit-next").hidden, false);
  await view.click("#submit-next");
  assert.deepEqual(view.done, [
    ["save"],
    [
      "POST",
      "/videos/clip/cvat-submit",
      { editor_id: "ed1", undone_proposal_ids: [] },
    ],
    [
      "GET",
      "/projects/project/next-sample?viewer=cvat&mode=annotation&current=clip",
    ],
    ["POST", "/videos/clip2/editor", { base_revision: 0, mode: "annotation" }],
    ["leave", "http://workspace.test/cvat/editor/ed2"],
  ]);
  // The editor is consumed by its submission: there is no draft left to save,
  // and the panel does not stop to say how to go on.
  assert.equal(view.only("save").length, 1);
  assert.deepEqual(view.said, [
    "Tracks submitted for review.",
    "Tracks submitted for review. Opening second.mp4…",
  ]);

  const refused = await editor({
    server: {
      "POST /videos/clip/cvat-submit": () => [
        409,
        {
          detail:
            "A newer video revision exists. Your CVAT draft is preserved.",
        },
      ],
      [NEXT]: () => assert.fail("asked for the next sample"),
    },
  });
  await refused.tick();
  await refused.click("#submit-next");
  assert.match(refused.$("#status").textContent, /newer video revision exists/);
  assert.deepEqual(refused.only("GET", "leave"), []);

  const last = await editor({
    server: {
      "POST /videos/clip/cvat-submit": submit,
      [NEXT]: () => ({ next: null, remaining: 0, message: NOTHING_WAITING }),
    },
  });
  await last.tick();
  await last.click("#submit-next");
  assert.equal(
    last.$("#status").textContent,
    "Tracks submitted for review. No more samples are waiting for you in this project.",
  );
  // A plain submission says how to go on, and asks for no next sample.
  const plain = await editor({
    server: {
      "POST /videos/clip/cvat-submit": submit,
      [NEXT]: () => ({ next: video(), remaining: 3, message: null }),
    },
  });
  await plain.tick();
  await plain.click("#submit");
  assert.deepEqual(plain.said, [SUBMITTED]);
  assert.deepEqual(plain.only("GET", "leave"), []);
});

const DECIDE = "POST /videos/clip/decision";
// What the review section and the review aids read from the server.
const ofReview = (asked) =>
  asked.filter((request) =>
    /\/(decisions|review-units|changes|model-proposals|coverage|pins)\b/.test(
      request,
    ),
  );

test("an editor opened for annotation shows, reads and decides nothing of review", async () => {
  // Before the page knows its mode, neither part for review is shown.
  for (const id of ["review", "aids"])
    assert.match(html, new RegExp(`<details id="${id}" hidden>`));
  const server = {
    "POST /videos/clip/cvat-submit": submit,
    [DECIDE]: (sent) => ({ id: "d1", annotation_id: "video-r1", ...sent }),
  };
  // A manager may decide, but not from an editor opened to annotate.
  const view = await editor({ roles: ["manager"], server });
  const { $ } = view;
  const DECISIONS = ["accept", "changes", "accept-next", "changes-next"];
  const nothingOfReview = async () => {
    await view.tick();
    assert.equal(view.review.hidden, true);
    assert.equal(view.aids.hidden, true);
    // The section is hidden, not only folded: unfolded, its chords press nothing.
    view.review.open = true;
    for (const code of ["KeyG", "KeyR"]) view.press(code);
    assert.deepEqual(
      DECISIONS.map((id) => $("#" + id).clicks),
      [0, 0, 0, 0],
    );
    // Its buttons record nothing either.
    for (const id of DECISIONS) await view.click("#" + id);
    assert.deepEqual(
      view.only("POST").filter(([, path]) => /decision/.test(path)),
      [],
    );
    assert.deepEqual(ofReview(view.asked), []);
    assert.deepEqual(view.overlays, []);
  };
  await nothingOfReview();
  assert.deepEqual(view.asked, [
    "GET /auth/me",
    "GET /cvat/editors/ed1",
    "GET /cvat/editors/ed1/health",
  ]);
  // Submitting and going on are offered as before.
  view.press("Enter");
  view.press("KeyN");
  assert.deepEqual(
    [$("#submit-next").clicks, $("#next-sample").clicks],
    [1, 1],
  );
  await view.click("#submit");
  assert.equal($("#status").textContent, SUBMITTED);
  await nothingOfReview();
  // The submission reads the editor session again, and nothing else.
  assert.deepEqual(view.asked.slice(3), [
    "POST /videos/clip/cvat-submit",
    "GET /cvat/editors/ed1",
  ]);
  assert.equal($("#next-sample").disabled, false);
  view.press("KeyN");
  assert.equal($("#next-sample").clicks, 2);

  // Opened for review, the same video shows both parts and reads for them.
  const review = await editor({ mode: "review", roles: ["manager"], server });
  await review.tick();
  assert.equal(review.review.hidden, false);
  assert.deepEqual([review.aids.hidden, review.aids.open], [false, true]);
  assert.deepEqual(ofReview(review.asked), [
    "GET /projects/project/decisions",
    "GET /projects/project/review-units",
    "GET /videos/clip/changes?base_revision=1",
    "GET /videos/clip/model-proposals?base_revision=1",
    "GET /videos/clip/coverage",
    "GET /videos/clip/pins",
  ]);
  assert.equal(review.overlays.length, 1);
  review.press("KeyG");
  review.press("KeyR");
  assert.deepEqual(
    [review.$("#accept").clicks, review.$("#changes").clicks],
    [1, 1],
  );
  await review.click("#accept");
  assert.deepEqual(review.only("POST"), [
    [
      "POST",
      "/videos/clip/decision",
      { base_revision: 1, verdict: "accepted", comment: "", decision_id: null },
    ],
  ]);
});

test("a reviewer's own correction is compared and decided in the editor that submitted it", async () => {
  const view = await editor({
    mode: "review",
    roles: ["reviewer"],
    server: {
      "POST /videos/clip/cvat-submit": (sent, path, state) => {
        state.video = {
          ...state.video,
          revision: 2,
          annotation_id: "video-r2",
        };
        return submit(sent, path, state);
      },
      "GET /videos/clip/changes": () => ({ against: null, unit_id: null }),
      [DECIDE]: (sent) => ({ id: "d1", annotation_id: "video-r2", ...sent }),
    },
  });
  await view.tick();
  await view.click("#submit");
  assert.deepEqual(view.said, [SUBMITTED]);
  // The review aids compare the revision the editor opened, then the one it submitted.
  assert.deepEqual(view.only("GET"), [
    ["GET", "/videos/clip/changes?base_revision=1"],
    ["GET", "/videos/clip/changes?base_revision=2"],
  ]);
  // The decision is on the revision just submitted.
  assert.equal(view.review.hidden, false);
  assert.equal(view.aids.hidden, false);
  await view.click("#accept");
  assert.deepEqual(view.only("POST").at(-1), [
    "POST",
    "/videos/clip/decision",
    { base_revision: 2, verdict: "accepted", comment: "", decision_id: null },
  ]);
  assert.equal(view.$("#status").textContent, "Submitted revision accepted.");
});

const UNITS = [
  {
    id: "u1",
    asset_id: "clip",
    name: "Frames 0–3",
    annotation_id: "range-a",
    revision: 2,
    scope: { kind: "frames", start: 0, stop: 4 },
  },
  {
    id: "u2",
    asset_id: "clip",
    name: "Frames 4–4",
    annotation_id: "range-b",
    revision: 1,
    scope: { kind: "frames", start: 4, stop: 5 },
  },
];
const reviewer = (more = {}) =>
  editor({ mode: "review", roles: ["reviewer"], units: [...UNITS], ...more });

test("a review is of the whole video unless a frame range is chosen", async () => {
  const decisions = [
    {
      id: "d0",
      annotation_id: "range-a",
      verdict: "changes_requested",
      comment: "Tip is cut off",
    },
  ];
  const view = await reviewer({
    decisions,
    server: {
      "POST /videos/clip/decision": (sent) => {
        decisions.push({ id: "d1", annotation_id: "video-r1", ...sent });
        return { id: "d1", annotation_id: "video-r1", ...sent };
      },
      "POST /review-units/u1/decision": (sent) => {
        decisions.push({ id: "d2", annotation_id: "range-a", ...sent });
        return [201, { id: "d2", annotation_id: "range-a", ...sent }];
      },
    },
  });
  const { $ } = view;
  await view.tick();
  assert.deepEqual(
    $("#review-item").options.map((option) => [option.text, option.value]),
    [
      ["Whole video", ""],
      ["Frames 0–3 · changes requested", "u1"],
      ["Frames 4–4 · pending", "u2"],
    ],
  );
  assert.equal($("#review-item").hidden, false);
  assert.equal($("#review-item").value, "");
  assert.equal($("#decision").textContent, "");
  // Annotators submit; a reviewer's main action is the decision.
  assert.equal($("#submit-next").hidden, true);
  await view.click("#accept");
  assert.deepEqual(view.only("POST"), [
    [
      "POST",
      "/videos/clip/decision",
      { base_revision: 1, verdict: "accepted", comment: "", decision_id: null },
    ],
  ]);
  assert.equal($("#status").textContent, "Submitted revision accepted.");

  // Choosing a range shows its own decision and its first frame.
  $("#review-item").value = "u1";
  await $("#review-item").onchange();
  await settle();
  assert.equal(
    $("#decision").textContent,
    "Latest decision: Changes requested · Tip is cut off",
  );
  assert.deepEqual(view.only("frame"), [["frame", 0]]);
  assert.equal($("#status").textContent, "Reviewing Frames 0–3.");
  $("#review-comment").value = " Fixed ";
  await view.click("#accept");
  assert.deepEqual(view.only("POST").at(-1), [
    "POST",
    "/review-units/u1/decision",
    // The range's own revision and the decision this reviewer saw for it.
    {
      base_revision: 2,
      verdict: "accepted",
      comment: "Fixed",
      decision_id: "d0",
    },
  ]);
  assert.equal($("#status").textContent, "Frames 0–3 accepted.");
  // The list shows what was decided, and the range stays chosen.
  assert.equal($("#review-item").options[1].text, "Frames 0–3 · accepted");
  assert.equal($("#review-item").value, "u1");
  assert.match($("#decision").textContent, /Accepted · Fixed/);
  await view.click("#changes");
  assert.equal(view.only("POST").at(-1)[2].decision_id, "d2");
  assert.equal($("#status").textContent, "Changes requested for Frames 0–3.");
});

test("Accept and next decides the chosen range, then goes to the next one of this video", async () => {
  const decisions = [];
  const view = await reviewer({
    decisions,
    hash: "#unit=u1",
    server: {
      "POST /review-units/u1/decision": (sent) => {
        decisions.push({ id: "d1", annotation_id: "range-a", ...sent });
        return [201, { id: "d1", annotation_id: "range-a", ...sent }];
      },
      [NEXT]: () => ({
        next: video({ asset_id: "clip", same_sample: true, unit: UNITS[1] }),
        remaining: 0,
        message: null,
      }),
    },
  });
  const { $ } = view;
  // The range the address names is the one under review, shown first.
  assert.equal($("#review-item").value, "u1");
  await view.tick();
  assert.deepEqual(view.only("frame"), [["frame", 0]]);
  assert.equal($("#accept-next").disabled, false);
  await view.click("#accept-next");
  assert.deepEqual(view.done.slice(1), [
    [
      "POST",
      "/review-units/u1/decision",
      { base_revision: 2, verdict: "accepted", comment: "", decision_id: null },
    ],
    [
      "GET",
      "/projects/project/next-sample?viewer=cvat&mode=review&current=clip&current_unit=u1",
    ],
    ["frame", 4],
  ]);
  assert.equal($("#review-item").value, "u2");
  assert.equal(
    $("#status").textContent,
    "Frames 0–3 accepted. Next: Frames 4–4 of this video.",
  );
  // The editor that is open shows the range: nothing is saved, started or left.
  assert.deepEqual(view.only("save", "leave"), []);
});

test("a decision that is refused goes nowhere", async () => {
  const view = await reviewer({
    server: {
      "POST /videos/clip/decision": () => [
        409,
        { detail: "A review decision changed. Refresh reviews and try again." },
      ],
      [NEXT]: () => assert.fail("asked for the next sample"),
    },
  });
  await view.tick();
  await view.click("#changes-next");
  assert.match(view.$("#status").textContent, /A review decision changed/);
  assert.deepEqual(view.only("GET", "leave"), []);
  assert.equal(view.$("#accept").disabled, false);
});

test("Request changes and next records the decision and opens the next video's range", async () => {
  const view = await reviewer({
    server: {
      "POST /videos/clip/decision": (sent) => ({ id: "d1", ...sent }),
      [NEXT]: () => ({
        next: video({
          unit: {
            id: "u9",
            name: "Frames 2–5",
            revision: 1,
            scope: { kind: "frames", start: 2, stop: 6 },
          },
          open: {
            method: "POST",
            path: "/api/videos/clip2/editor",
            body: { base_revision: 3, mode: "review" },
          },
        }),
        remaining: 1,
        message: null,
      }),
      [EDITOR]: () => [202, job],
    },
  });
  await view.tick();
  view.$("#review-comment").value = "Shaft missing";
  await view.click("#changes-next");
  assert.deepEqual(view.done, [
    [
      "POST",
      "/videos/clip/decision",
      {
        base_revision: 1,
        verdict: "changes_requested",
        comment: "Shaft missing",
        decision_id: null,
      },
    ],
    // The whole video was decided, so all of its ranges are passed over.
    [
      "GET",
      "/projects/project/next-sample?viewer=cvat&mode=review&current=clip",
    ],
    ["save"],
    ["POST", "/videos/clip2/editor", { base_revision: 3, mode: "review" }],
    ["leave", "http://workspace.test/cvat/editor/ed2#unit=u9"],
  ]);
  assert.match(
    view.$("#status").textContent,
    /^Changes requested for the submitted revision\. Opening second\.mp4…$/,
  );
});

test("Alt+Shift+N and Alt+Shift+Enter press the buttons of the mode", async () => {
  const view = await editor();
  const { $ } = view;
  await view.tick();
  // The chord for "and next" belongs to the main action of the mode.
  assert.equal($("#submit-next").dataset.shortcut, "and-next");
  assert.equal($("#accept-next").dataset.shortcut, undefined);
  assert.equal(
    $("#submit-next").title,
    "Submit for review, then open the next sample that waits for you (Alt+Shift+Enter)",
  );
  assert.equal(
    $("#next-sample").title,
    "Save the draft in CVAT and open the next sample that waits for you (Alt+Shift+N)",
  );
  view.press("KeyN");
  view.press("Enter");
  assert.deepEqual(
    [$("#next-sample").clicks, $("#submit-next").clicks],
    [1, 1],
  );
  // A disabled button is not pressed.
  $("#next-sample").disabled = $("#submit-next").disabled = true;
  view.press("KeyN");
  view.press("Enter");
  assert.deepEqual(
    [$("#next-sample").clicks, $("#submit-next").clicks],
    [1, 1],
  );
  assert.equal($("#accept-next").clicks + $("#changes-next").clicks, 0);

  const review = await reviewer();
  await review.tick();
  assert.equal(review.$("#accept-next").dataset.shortcut, "and-next");
  assert.equal(review.$("#submit-next").dataset.shortcut, undefined);
  assert.equal(
    review.$("#accept-next").title,
    "Accept, then open the next review that waits for you (Alt+Shift+Enter)",
  );
  assert.equal(
    review.$("#changes-next").title,
    "Request changes, then open the next review that waits for you",
  );
  review.press("Enter");
  review.press("KeyN");
  assert.deepEqual(
    ["accept-next", "changes-next", "submit-next", "next-sample"].map(
      (id) => review.$("#" + id).clicks,
    ),
    [1, 0, 0, 1],
  );
  // Folded away, the decision cannot be pressed with the mouse either.
  review.review.open = false;
  review.press("Enter");
  assert.equal(review.$("#accept-next").clicks, 1);
});

test("an account that may only look is offered no next sample", async () => {
  const view = await editor({ mode: "review", roles: ["annotator"] });
  await view.tick();
  for (const id of ["next-sample", "submit-next"])
    assert.equal(view.$("#" + id).disabled, true, id);
  view.press("KeyN");
  assert.equal(view.$("#next-sample").clicks, 0);
});
