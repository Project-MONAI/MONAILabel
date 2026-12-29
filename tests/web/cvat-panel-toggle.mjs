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

const file = (name) =>
  readFileSync(
    new URL(
      `../../packages/server/src/monailabel/server/static/${name}`,
      import.meta.url,
    ),
    "utf8",
  );
// What CVAT's annotation page measured in a browser: its header and its
// objects sidebar do not shrink below this.
const CVAT_NEEDS = 1205;

// The CVAT editor page before its viewer loads. `storage` is the browser
// session's storage, or null for a browser that refuses it; `problem` is
// what the server answers when asked why the editor cannot be used.
const settle = () => new Promise(setImmediate);
let page = 0;
async function editor(storage, problem = null) {
  const elements = new Map();
  const $ = (selector) => {
    if (!elements.has(selector)) {
      const node = {
        value: "",
        textContent: "",
        hidden: selector === "#unavailable",
        children: [],
        attributes: {},
        classes: new Set(),
        classList: {
          toggle: (name, on) =>
            on ? node.classes.add(name) : node.classes.delete(name),
        },
        append() {},
        replaceChildren() {},
        setAttribute(name, value) {
          node.attributes[name] = value;
        },
        insertAdjacentHTML() {},
      };
      elements.set(selector, node);
    }
    return elements.get(selector);
  };
  Object.assign(globalThis, {
    document: {
      querySelector: $,
      querySelectorAll: () => [],
      addEventListener() {},
    },
    window: { addEventListener() {} },
    location: { pathname: "/cvat/editor-1" },
    Option: class {},
    setInterval() {},
    sessionStorage: storage
      ? {
          getItem: (key) => storage.get(key) ?? null,
          setItem: (key, value) => storage.set(key, value),
        }
      : {
          getItem() {
            throw new Error("Storage is refused.");
          },
          setItem() {
            throw new Error("Storage is refused.");
          },
        },
    async fetch(url) {
      const reply = (json) => ({ ok: true, status: 200, json: async () => json });
      if (url === "/api/auth/me") return reply({ id: "user-1" });
      if (url === "/api/cvat/editors/editor-1")
        return reply({
          video: { id: "clip", name: "clip.mp4", revision: 0 },
          project: { id: "project", labels: [] },
          editor: {
            mode: "annotation",
            base_revision: 0,
            label_map: {},
            task_id: 11,
            job_id: 21,
          },
          roles: ["annotator"],
          detection_models: [],
        });
      if (url === "/api/projects/project/decisions") return reply([]);
      if (url === "/api/cvat/editors/editor-1/health") return reply({ problem });
      throw new Error(url);
    },
  });
  await import(
    `../../packages/server/src/monailabel/server/static/cvat.js?panel=${++page}`
  );
  await settle();
  const state = () => ({
    hidden: $("#panel").hidden,
    single: $("main").classes.has("panel-hidden"),
    expanded: $("#panel-toggle").attributes["aria-expanded"],
    text: $("#panel-toggle").textContent,
  });
  return { $, state };
}
const shown = {
  hidden: false,
  single: false,
  expanded: "true",
  text: "Hide panel",
};
const hidden = {
  hidden: true,
  single: true,
  expanded: "false",
  text: "Show panel",
};

test("the panel is hidden and shown again, and the choice lasts for the session", async () => {
  const storage = new Map();
  let view = await editor(storage);
  assert.deepEqual(view.state(), shown);
  // Looking at the page stores nothing.
  assert.equal(storage.size, 0);
  view.$("#panel-toggle").onclick();
  assert.deepEqual(view.state(), hidden);
  // The next editor page of this browser session starts the same way.
  view = await editor(storage);
  assert.deepEqual(view.state(), hidden);
  view.$("#panel-toggle").onclick();
  assert.deepEqual(view.state(), shown);
  assert.deepEqual((await editor(storage)).state(), shown);
  // Another browser session starts with the panel.
  assert.deepEqual((await editor(new Map())).state(), shown);
});

test("a failure is not reported into a hidden panel", async () => {
  const storage = new Map();
  (await editor(storage)).$("#panel-toggle").onclick();
  const view = await editor(storage, "CVAT stopped accepting work.");
  assert.equal(view.$("#status").textContent, "CVAT stopped accepting work.");
  assert.deepEqual(view.state(), shown);
  // The person's own choice is kept for the next page.
  assert.deepEqual((await editor(storage)).state(), hidden);
});

test("a browser that refuses storage still hides and shows the panel", async () => {
  const view = await editor(null);
  assert.deepEqual(view.state(), shown);
  view.$("#panel-toggle").onclick();
  assert.deepEqual(view.state(), hidden);
  view.$("#panel-toggle").onclick();
  assert.deepEqual(view.state(), shown);
});

test("the button names what it controls and the panel keeps its names", () => {
  const html = file("cvat.html");
  const header = html.slice(html.indexOf("<header>"), html.indexOf("</header>"));
  // A real button outside the panel: it stays in the tab order while the panel is hidden.
  assert.match(
    header,
    /<button\s+id="panel-toggle"[^>]*aria-expanded="true"[^>]*aria-controls="panel"[^>]*>\s*Hide panel\s*<\/button>/,
  );
  assert.match(html, /<aside id="panel" aria-label="MONAI Label Assistant">/);
  for (const name of [
    'aria-label="Annotation model"',
    'aria-label="Target label"',
    'aria-label="Interaction toolbar"',
    'aria-label="Update options"',
    '<button id="track-range">Track range</button>',
    '<p id="range-refusal" class="muted" role="note" hidden></p>',
    '<p id="unavailable" role="alert" hidden></p>',
    '<p id="status" role="status" aria-live="polite"></p>',
  ])
    assert.ok(html.includes(name), name);
  assert.match(html, /id="undo-proposal"[^>]*>\s*Undo proposal\s*<\/button>/);
  assert.match(html, /id="save"[^>]*>Save draft<\/button>/);
  assert.match(html, /id="submit"[^>]*>\s*Submit for review\s*<\/button>/);
});

test("the panel gives way so that CVAT keeps the width its layout needs", () => {
  const css = file("cvat.css");
  const [, least, reserved, most] = css.match(
    /main \{[^}]*grid-template-columns: minmax\(0, 1fr\) clamp\((\d+)px, 100vw - (\d+)px, (\d+)px\);/,
  );
  const panel = (width) =>
    Math.min(Math.max(Number(least), width - Number(reserved)), Number(most));
  // 1536 is a 1920 px screen at 125 % scaling.
  for (const width of [1525, 1536, 1600, 1920, 2560]) {
    assert.ok(width - panel(width) >= CVAT_NEEDS, `${width}px`);
    assert.ok(panel(width) >= 320 && panel(width) <= 390, `${width}px`);
  }
  // Wide screens keep the panel they had.
  assert.equal(panel(1600), 390);
  // Narrower screens cannot hold both: hiding the panel gives CVAT every column.
  assert.ok(1440 - panel(1440) < CVAT_NEEDS);
  assert.match(
    css,
    /main\.panel-hidden \{\s*grid-template-columns: minmax\(0, 1fr\);\s*\}/,
  );
  // The panel is taken out of the layout, never laid over the CVAT frame.
  assert.match(css, /\[hidden\] \{\s*display: none !important;\s*\}/);
  assert.doesNotMatch(css, /(aside|#panel)[^{]*\{[^}]*position: (absolute|fixed)/);
});
