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
import { register } from "node:module";
import test from "node:test";

// The workspace page itself, loaded against a stub document and server. The
// other tests import its helpers; only this one runs the wiring in app.js.
const speech = new URL(
  "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/speech.js",
  import.meta.url,
).href;
register(
  `data:text/javascript,${encodeURIComponent(
    `export const resolve = (specifier, context, next) =>
       specifier === "/static/speech.js"
         ? { url: ${JSON.stringify(speech)}, shortCircuit: true }
         : next(specifier, context);`,
  )}`,
);

// Any element the page touches but this test does not inspect.
const stub = new Proxy(function () {}, {
  get: (target, name) =>
    name === Symbol.toPrimitive
      ? () => ""
      : name === "then"
        ? undefined
        : name === Symbol.iterator
          ? function* () {}
          : stub,
  apply: () => stub,
  construct: () => stub,
  set: () => true,
  has: () => true,
});
const notices = [];
const notice = new Proxy(
  {},
  {
    get: (target, name) => (name === "textContent" ? target.text : stub),
    set(target, name, value) {
      if (name === "textContent" && (target.text = value)) notices.push(value);
      return true;
    },
  },
);
const dialog = new Proxy(
  {},
  { get: (target, name) => (name === "open" ? false : stub), set: () => true },
);
const page = { innerHTML: "", writes: 0 };
const content = new Proxy(page, {
  get: (target, name) =>
    name === "innerHTML"
      ? target.innerHTML
      : name === "querySelectorAll"
        ? () => []
        : name === "contains"
          ? () => false
          : stub,
  set(target, name, value) {
    if (name === "innerHTML") {
      target.innerHTML = value;
      target.writes++;
    }
    return true;
  },
});
const absent = [
  "#select-masks",
  "#select-page-reviews",
  "#select-all-files",
  ".welcome-message .suggestions",
];
const listeners = {};
const intervals = [];
const requests = [];
const server = { version: 1, assets: [] };
const project = {
  id: "p",
  name: "Project",
  labels: [{ id: 0, name: "Background" }],
  version: 1,
};
const answers = {
  "/api/auth/status": () => ({ setup_required: false }),
  "/api/auth/me": () => ({
    id: "u",
    username: "ana",
    is_admin: true,
    active: true,
  }),
  "/api/auth/users": () => [
    { id: "u", username: "ana", is_admin: true, active: true },
    { id: "v", username: "ben", is_admin: false, active: true },
  ],
  "/api/projects": () => [project],
  "/api/assistant/status": () => ({ state: "ready", model: "m", message: "" }),
  "/api/projects/p/changes": () => ({ version: server.version }),
  "/api/projects/p": () => project,
  "/api/projects/p/permissions": () => ({
    roles: ["manager"],
    cancellable_annotation_jobs: [],
  }),
  "/api/projects/p/video-capabilities": () => ({}),
  "/api/projects/p/assets": () => server.assets,
};
Object.assign(globalThis, {
  document: {
    hidden: false,
    activeElement: null,
    title: "",
    querySelector: (selector) =>
      selector === "#dialog"
        ? dialog
        : selector === "#notice"
          ? notice
          : selector === "#content"
            ? content
            : selector.startsWith("#content ") ||
                selector.startsWith("[data-") ||
                absent.includes(selector)
              ? null
              : stub,
    querySelectorAll: () => [],
    getElementById: () => stub,
    addEventListener: (type, listener) =>
      (listeners[type] ||= []).push(listener),
    createElement: () => stub,
  },
  location: {
    href: "http://workspace/datasets",
    pathname: "/datasets",
    search: "",
    origin: "http://workspace",
    replace() {},
    reload() {},
  },
  sessionStorage: { getItem: () => null, setItem() {}, removeItem() {} },
  history: { replaceState() {}, pushState() {} },
  matchMedia: () => stub,
  // The real channel would keep this process alive after the tests.
  BroadcastChannel: class {
    postMessage() {}
    addEventListener() {}
    close() {}
  },
  addEventListener() {},
  innerWidth: 1400,
  scrollTo() {},
  setInterval: (callback) => intervals.push(callback),
  async fetch(url) {
    requests.push(url);
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => (answers[url] || (() => []))(),
    };
  },
});
globalThis.window = globalThis;

const settle = () => new Promise((resolve) => setTimeout(resolve, 50));
const click = (button) => {
  for (const listener of listeners.click)
    listener({
      target: {
        closest: (selector) =>
          selector === "button" ? button : selector === ".sidebar" ? {} : null,
      },
    });
};
// One automatic update, as the three-second timer runs it.
async function tick() {
  const before = requests.length;
  await intervals.at(-1)();
  return requests.length - before;
}

test("the workspace page loads, updates itself and leaves an unchanged page alone", async () => {
  await import(
    "../../packages/server/src/monailabel/server/static/app.js"
  );
  await settle();
  assert.deepEqual(notices, []);
  assert.equal(page.writes, 1);

  // Nothing changed: the counter is read and the page is left alone.
  assert.equal(await tick(), 2);
  assert.equal(page.writes, 1);

  // Work elsewhere moved the counter but not this page: read again, do not redraw.
  server.version = 2;
  assert.ok((await tick()) > 2);
  assert.equal(page.writes, 1);

  // A new sample appears without a click.
  server.version = 3;
  server.assets = [
    {
      id: "a",
      project_id: "p",
      name: "case-01.nii.gz",
      group_id: "case-01",
      kind: "volume3d",
      split: "pool",
      spatial_shape: [8, 8, 8],
      source_labels: [],
      revision: 0,
    },
  ];
  assert.ok((await tick()) > 2);
  assert.equal(page.writes, 2);
  assert.match(page.innerHTML, /case-01\.nii\.gz/);

  // Typing in the page defers the update; it runs once the field is left.
  server.version = 4;
  server.assets = [];
  document.activeElement = {
    closest: () => ({ matches: () => false }),
  };
  assert.equal(await tick(), 2);
  assert.equal(page.writes, 2);
  document.activeElement = null;
  assert.ok((await tick()) > 2);
  assert.equal(page.writes, 3);
  assert.deepEqual(notices, []);
});

test("accounts load when the assistant opens Team & roles", async () => {
  const before = requests.length;
  // The assistant's "team" form reaches the page without the navigation button.
  click({
    dataset: { action: "team", id: "" },
    closest: () => null,
    classList: { contains: () => false },
  });
  await settle();
  assert.ok(requests.slice(before).includes("/api/auth/users"));
  assert.match(page.innerHTML, /<strong>ben<\/strong>/);
  assert.doesNotMatch(page.innerHTML, /Loading accounts/);
  assert.deepEqual(notices, []);
});
