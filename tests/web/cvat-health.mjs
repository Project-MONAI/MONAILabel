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

// The CVAT editor page before its viewer loads. The test plays the server:
// `health` answers the request for why the editor cannot be used.
const settle = () => new Promise(setImmediate);
let page = 0;
async function editor(health) {
  const elements = new Map();
  const $ = (selector) => {
    if (!elements.has(selector))
      elements.set(selector, {
        value: "",
        textContent: "",
        hidden: selector === "#unavailable",
        src: "",
        children: [],
        error: false,
        classList: {
          toggle: (_, on) => (elements.get(selector).error = on),
        },
        append() {},
        replaceChildren() {},
        setAttribute() {},
        insertAdjacentHTML() {},
      });
    return elements.get(selector);
  };
  let ticking = false;
  Object.assign(globalThis, {
    document: {
      querySelector: $,
      querySelectorAll: () => [],
      addEventListener() {},
    },
    window: { addEventListener() {} },
    location: { pathname: "/cvat/editor-1" },
    Option: class {},
    setInterval() {
      ticking = true;
    },
    async fetch(url) {
      const reply = (status, json) => ({
        ok: status < 400,
        status,
        json: async () => json,
      });
      if (url === "/api/auth/me") return reply(200, { id: "user-1" });
      if (url === "/api/cvat/editors/editor-1")
        return reply(200, {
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
      if (url === "/api/projects/project/decisions") return reply(200, []);
      if (url === "/api/cvat/editors/editor-1/health") return reply(...health);
      throw new Error(url);
    },
  });
  await import(
    `../../packages/server/src/monailabel/server/static/cvat.js?health=${++page}`
  );
  await settle();
  return { $, ticking: () => ticking };
}
const reason =
  "CVAT stopped accepting work because the disk holding its data is 90.9% full " +
  "(CVAT's limit is 90%). Free space on the disk that holds CVAT's data (Docker's data " +
  "directory), then open the editor again.";

test("an editor that cannot be used shows the reason in place of the CVAT page", async () => {
  const view = await editor([200, { problem: reason }]);
  assert.equal(view.$("#editor").src, "");
  assert.equal(view.$("#editor").hidden, true);
  assert.equal(view.$("#unavailable").hidden, false);
  assert.equal(view.$("#unavailable").textContent, reason);
  assert.equal(view.$("#status").textContent, reason);
  assert.equal(view.$("#status").error, true);
  // Nothing polls a viewer that was not loaded.
  assert.equal(view.ticking(), false);
});

test("a usable editor loads its CVAT task", async () => {
  const view = await editor([200, { problem: null }]);
  assert.equal(view.$("#editor").src, "/tasks/11/jobs/21");
  assert.equal(view.$("#unavailable").hidden, true);
  assert.equal(view.$("#status").textContent, "");
  assert.equal(view.ticking(), true);
});

test("an unanswered health request does not keep the editor closed", async () => {
  for (const answer of [
    [503, { detail: "The workspace database is busy." }],
    [200, {}],
    [200, { problem: 5 }],
  ]) {
    const view = await editor(answer);
    assert.equal(view.$("#editor").src, "/tasks/11/jobs/21");
    assert.equal(view.$("#unavailable").hidden, true);
  }
});
