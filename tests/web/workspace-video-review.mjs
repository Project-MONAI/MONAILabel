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

// The CVAT editor page with just enough of a browser for its review panel.
// The test plays the server: `video` and `decisions` are its current state.
const settle = () => new Promise(setImmediate);
let page = 0;
async function editor(video, decisions, decide) {
  const elements = new Map();
  const $ = (selector) => {
    if (!elements.has(selector))
      elements.set(selector, {
        value: "",
        textContent: "",
        hidden: false,
        disabled: false,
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
  const requests = [];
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
    async fetch(url, { method, headers, body }) {
      const sent = body && JSON.parse(body);
      requests.push({ method, url, headers, body: sent });
      const reply = (status, json) => ({
        ok: status < 400,
        status,
        json: async () => json,
      });
      if (url === "/api/auth/me") return reply(200, { id: "user-1" });
      if (url === "/api/cvat/editors/editor-1")
        return reply(200, {
          video: { ...video },
          project: { id: "project", labels: [] },
          editor: { mode: "review", base_revision: 1, label_map: {} },
          roles: ["reviewer"],
          detection_models: [],
        });
      if (url === "/api/projects/project/decisions")
        return reply(200, [...decisions]);
      // This video was submitted whole: it has no frame ranges and no aids.
      if (url === "/api/projects/project/review-units") return reply(200, []);
      if (method === "GET") return reply(404, { detail: "Not Found" });
      return reply(...decide(sent));
    },
  });
  await import(
    `../../packages/server/src/monailabel/server/static/cvat.js?page=${++page}`
  );
  await settle();
  return {
    $,
    posts: () => requests.filter((r) => r.method === "POST"),
    async click(id) {
      await $(id).onclick();
      await settle();
    },
  };
}
const first = {
  id: "d1",
  annotation_id: "video-r1",
  verdict: "changes_requested",
  comment: "Tip is cut off",
};

test("the review panel shows the latest decision and sends the one the reviewer saw", async () => {
  const video = { id: "clip", revision: 1, annotation_id: "video-r1" };
  const view = await editor(
    video,
    [first, { id: "d2", annotation_id: "range-a", verdict: "accepted" }],
    (sent) => [200, { ...sent, id: "d3", annotation_id: "video-r1" }],
  );
  assert.equal(view.$("#review").hidden, false);
  assert.equal(
    view.$("#decision").textContent,
    "Latest decision: Changes requested · Tip is cut off",
  );

  view.$("#review-comment").value = "  Shaft still missing on frame 4 ";
  await view.click("#changes");
  const [post] = view.posts();
  assert.equal(post.url, "/api/videos/clip/decision");
  assert.equal(post.headers["X-Workspace-User"], "user-1");
  assert.deepEqual(post.body, {
    base_revision: 1,
    verdict: "changes_requested",
    comment: "Shaft still missing on frame 4",
    decision_id: "d1",
  });
  assert.equal(view.$("#review-comment").value, "");
  assert.match(view.$("#status").textContent, /Changes requested/);
  assert.match(view.$("#decision").textContent, /Shaft still missing/);

  // The answer is the decision this reviewer has now seen.
  await view.click("#accept");
  assert.deepEqual(view.posts()[1].body, {
    base_revision: 1,
    verdict: "accepted",
    comment: "",
    decision_id: "d3",
  });
  assert.equal(view.$("#accept").disabled, false);
});

test("a first decision on a revision says that none was seen", async () => {
  const video = { id: "clip", revision: 1, annotation_id: "video-r1" };
  const view = await editor(video, [], (sent) => [200, { ...sent, id: "d1" }]);
  assert.equal(view.$("#decision").textContent, "");
  await view.click("#accept");
  assert.equal(view.posts()[0].body.decision_id, null);
  assert.match(view.$("#status").textContent, /revision accepted/);
});

test("a decision made meanwhile is shown, never overwritten or retried", async () => {
  const video = { id: "clip", revision: 1, annotation_id: "video-r1" };
  const decisions = [];
  const view = await editor(video, decisions, (sent) =>
    sent.decision_id === decisions.at(-1)?.id
      ? [200, { ...sent, id: "d2", annotation_id: "video-r1" }]
      : [
          409,
          {
            detail: "A review decision changed. Refresh reviews and try again.",
          },
        ],
  );
  // Another reviewer asks for changes while this page is open.
  decisions.push(first);
  await view.click("#accept");
  assert.equal(view.posts().length, 1);
  assert.equal(view.posts()[0].body.decision_id, null);
  assert.match(view.$("#status").textContent, /A review decision changed/);
  assert.equal(view.$("#status").error, true);
  assert.equal(
    view.$("#decision").textContent,
    "Latest decision: Changes requested · Tip is cut off",
  );
  assert.equal(view.$("#review").hidden, false);
  assert.equal(view.$("#accept").disabled, false);

  // Having seen it, the reviewer may decide again.
  await view.click("#accept");
  assert.equal(view.posts()[1].body.decision_id, "d1");
  assert.match(view.$("#status").textContent, /revision accepted/);
});

test("a newer submitted revision cannot be decided from the old editor", async () => {
  const video = { id: "clip", revision: 1, annotation_id: "video-r1" };
  const view = await editor(video, [], (sent) =>
    sent.base_revision === video.revision
      ? [200, { ...sent, id: "d1" }]
      : [409, { detail: "Review the current submitted video revision." }],
  );
  Object.assign(video, { revision: 2, annotation_id: "video-r2" });
  await view.click("#accept");
  assert.equal(view.posts()[0].body.base_revision, 1);
  assert.match(view.$("#status").textContent, /current submitted video/);
  assert.equal(view.$("#review").hidden, true);
  assert.equal(view.posts().length, 1);
});
