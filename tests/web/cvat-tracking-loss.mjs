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
import { webcrypto } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const statics = "../../packages/server/src/monailabel/server/static/";
const source = readFileSync(
  new URL(statics + "cvat-bridge.js", import.meta.url),
  "utf8",
);
const box = (frame) => [frame, 2, frame + 10, 20];
const key = (frame, outside = false) => ({
  frame,
  box: box(frame),
  outside,
  occluded: false,
});
const shape = (frame, outside = false) => ({
  points: box(frame),
  outside,
  occluded: false,
});

// CVAT's track model as the bridge uses it: a shape is held from its keyframe
// until the next one, and a track is outside before its first keyframe.
function viewer(tracks, stopFrame = 59) {
  const labels = [
    { id: 1, name: "Grasper" },
    { id: 2, name: "Scissors" },
  ];
  const view = { frame: 0, states: [], active: null };
  const frames = (track) =>
    Object.keys(track.shapes)
      .map(Number)
      .sort((a, b) => a - b);
  const stateAt = (track, frame) => {
    const all = frames(track);
    const left = all.filter((f) => f <= frame).at(-1);
    const held = track.shapes[left ?? all[0]];
    return {
      clientID: track.clientID,
      label: labels.find((label) => label.id === track.label),
      objectType: "track",
      shapeType: track.type ?? "rectangle",
      lock: Boolean(track.lock),
      rotation: 0,
      points: [...held.points],
      occluded: held.occluded,
      outside: left === undefined || held.outside,
      keyframe: frame in track.shapes,
      keyframes: { first: all[0], last: all.at(-1) },
      async save() {
        if (this.keyframe)
          track.shapes[frame] = {
            points: [...this.points],
            outside: this.outside,
            occluded: this.occluded,
          };
        else delete track.shapes[frame];
      },
    };
  };
  const instance = {
    stopFrame,
    labels,
    annotations: {
      export: async () => structuredClone(tracks),
      get: async (frame, all) =>
        tracks
          .map((track) => stateAt(track, frame))
          .filter((s) => all || s.keyframe || !s.outside),
      commit: async (change) => {
        for (const track of change.tracks)
          tracks.push({
            clientID: 100 + tracks.length,
            label: track.label_id,
            shapes: Object.fromEntries(
              track.shapes.map((s) => [
                s.frame,
                {
                  points: [...s.points],
                  outside: s.outside,
                  occluded: s.occluded,
                },
              ]),
            ),
          });
      },
    },
  };
  const show = async () => {
    view.states = await instance.annotations.get(view.frame, false);
  };
  let ready;
  const window = {
    cvatUI: {
      registerComponent: (register) =>
        register({
          store: {
            subscribe: () => () => {},
            getState: () => ({
              annotation: {
                job: { instance, fetching: false },
                player: {
                  frame: { number: view.frame, data: {}, fetching: false },
                },
                annotations: {
                  activatedStateID: view.active,
                  states: view.states,
                },
              },
            }),
          },
          dispatch: show,
          actionCreators: { changeFrameAsync: () => ({}) },
        }),
    },
  };
  runInNewContext(source, {
    window,
    document: {
      addEventListener: (_, callback) => {
        ready = callback;
      },
    },
    crypto: { getRandomValues: (bytes) => webcrypto.getRandomValues(bytes) },
  });
  ready();
  return {
    bridge: window.monaiVideo,
    async go(frame) {
      view.frame = frame;
      await show();
    },
  };
}
// The bridge runs in its own realm, so compare what it returns by value.
const plain = (value) => JSON.parse(JSON.stringify(value));
const ended = () => ({
  clientID: 7,
  label: 1,
  shapes: {
    ...Object.fromEntries([...Array(10).keys()].map((f) => [f, shape(f)])),
    10: shape(9, true),
  },
});
async function proposal(bridge, request, keyframes, loss = null) {
  return {
    request: { draft_signature: await bridge.snapshot(), ...request },
    keyframes,
    loss,
  };
}

test("a new track that lost its target ends on the last frame it was seen", async () => {
  const tracks = [];
  const { bridge } = viewer(tracks);
  const keys = [0, 1, 2, 3, 4].map((frame) => key(frame));
  await bridge.apply(
    await proposal(
      bridge,
      { client_id: null, seed: key(0), frame_count: 30 },
      [...keys, { ...key(4), frame: 5, outside: true }],
      { frame: 5, reason: "absent", stop: 30 },
    ),
    1,
  );
  // The proposal's last keyframe ends the track; no shape follows it.
  assert.deepEqual(Object.keys(tracks[0].shapes).map(Number), [0, 1, 2, 3, 4, 5]);
  assert.deepEqual(tracks[0].shapes[5], { ...shape(4), outside: true });
  assert.equal(tracks[0].shapes[4].outside, false);

  // A track that covered its whole range is ended by the bridge, as before.
  await bridge.apply(
    await proposal(bridge, { client_id: null, seed: key(0), frame_count: 5 }, keys),
    2,
  );
  assert.deepEqual(Object.keys(tracks[1].shapes).map(Number), [0, 1, 2, 3, 4, 5]);
  assert.equal(tracks[1].shapes[5].outside, true);
});

test("an ended track is offered only on the frames after it ended", async () => {
  const tracks = [
    ended(),
    { ...ended(), clientID: 8, lock: true },
    { clientID: 9, label: 2, shapes: { 30: shape(30) } },
  ];
  const { bridge, go } = viewer(tracks);
  await go(5);
  assert.deepEqual(plain(await bridge.ended()), []);
  await go(20);
  // Not the locked track, and not the one that has yet to appear.
  assert.deepEqual(plain(await bridge.ended()), [
    { id: 7, label: 1, name: "Grasper", shape: "rectangle" },
  ]);
  await go(40);
  assert.deepEqual(
    plain(await bridge.ended()).map((t) => t.id),
    [7],
  );
});

test("continuing an ended track changes no frame before the correction", async () => {
  const tracks = [ended()];
  const { bridge, go } = viewer(tracks);
  const before = JSON.stringify(tracks[0].shapes);
  await go(20);
  assert.equal((await bridge.context()).client_id, null);
  assert.deepEqual(plain(await bridge.reveal(7)), {
    id: 7,
    label: 1,
    shape: "rectangle",
  });
  // Shown again on this frame only, with its last shape, and selected for tracking.
  assert.deepEqual(tracks[0].shapes[20], shape(9));
  assert.deepEqual(tracks[0].shapes[21], shape(9, true));
  const context = await bridge.context();
  assert.equal(context.client_id, 7);
  assert.deepEqual(plain(context.box), box(9));
  assert.deepEqual(plain(await bridge.ended()), []);

  // The person corrects the box, then tracking continues the same track from here.
  const keys = [20, 21, 22, 23].map((frame) => key(frame));
  await bridge.apply(
    await proposal(bridge, { client_id: 7, seed: key(20), frame_count: 4 }, keys),
    1,
  );
  assert.equal(tracks.length, 1);
  for (const frame of [20, 21, 22, 23])
    assert.deepEqual(tracks[0].shapes[frame], shape(frame));
  // It still ends after the frames that were tracked.
  assert.equal(tracks[0].shapes[24].outside, true);
  const earlier = Object.fromEntries(
    Object.entries(tracks[0].shapes).filter(([frame]) => Number(frame) <= 10),
  );
  assert.equal(JSON.stringify(earlier), before);
});

test("a track that has not ended on this frame is not changed", async () => {
  const tracks = [ended(), { ...ended(), clientID: 8, lock: true }];
  const { bridge, go } = viewer(tracks);
  const before = JSON.stringify(tracks);
  await go(5);
  await assert.rejects(bridge.reveal(7), /Nothing was changed/);
  await go(20);
  await assert.rejects(bridge.reveal(8), /Nothing was changed/);
  await assert.rejects(bridge.reveal(99), /Nothing was changed/);
  assert.equal(JSON.stringify(tracks), before);
});

test("a selected track that loses its target stays ended over the frames it missed", async () => {
  // Drawn on frame 0, with keyframes of its own on frames 12 and 20.
  const tracks = [
    {
      clientID: 7,
      label: 1,
      shapes: { 0: shape(0), 12: shape(12), 20: shape(20) },
    },
  ];
  const { bridge } = viewer(tracks);
  const keys = [0, 1, 2, 3, 4, 5].map((frame) => key(frame));
  await bridge.apply(
    await proposal(
      bridge,
      { client_id: 7, seed: key(0), frame_count: 16 },
      [...keys, { ...key(5), frame: 6, outside: true }],
      { frame: 6, reason: "absent", stop: 16 },
    ),
    1,
  );
  const shapes = tracks[0].shapes;
  assert.deepEqual(
    Object.keys(shapes).map(Number),
    [0, 1, 2, 3, 4, 5, 6, 12, 16, 20],
  );
  assert.deepEqual(shapes[6], { ...shape(5), outside: true });
  // Its own keyframe inside the missed frames may not show the object again.
  assert.deepEqual(shapes[12], shape(12, true));
  // Beyond the requested frames the track is exactly what it was.
  assert.deepEqual(shapes[16], shape(12));
  assert.deepEqual(shapes[20], shape(20));
});

// The editor page around a scripted bridge. The test plays the server.
const settle = () => new Promise(setImmediate);
let page = 0;
async function editor(native, proposals) {
  const elements = new Map();
  const $ = (selector) => {
    if (!elements.has(selector))
      elements.set(selector, {
        value: "",
        textContent: "",
        hidden: false,
        disabled: false,
        children: [],
        options: [],
        error: false,
        classList: {
          toggle: (_, on) => (elements.get(selector).error = on),
        },
        append(...nodes) {
          this.children.push(...nodes);
        },
        replaceChildren(...nodes) {
          this.options = nodes;
        },
        setAttribute() {},
        insertAdjacentHTML() {},
        remove() {},
      });
    return elements.get(selector);
  };
  const posts = [];
  let tick;
  Object.assign(globalThis, {
    document: {
      querySelector: $,
      querySelectorAll: () => [],
      addEventListener() {},
      createElement: () => ({}),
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
          project: { id: "project", labels: [{ id: 1, name: "Grasper" }] },
          editor: { mode: "annotation", base_revision: 0, label_map: { 1: 101 } },
          roles: ["annotator"],
          detection_models: [],
        });
      if (url === "/api/projects/project/decisions") return reply([]);
      if (url === "/api/projects/project/assistant")
        return reply({ message: "Tracking.", job_id: "job-1", conversation_id: "c" });
      if (url === "/api/jobs/job-1")
        return reply({ status: "succeeded", result: { video_proposal_id: "p1" } });
      if (url === "/api/videos/clip/tracking-proposals/p1")
        return reply(proposals[0]);
      throw new Error(url);
    },
  });
  await import(`${statics}cvat.js?loss=${++page}`);
  await settle();
  $("#editor").contentWindow = { monaiVideo: native };
  return {
    $,
    posts,
    messages: () => $("#messages").children.map((node) => node.textContent),
    async tick() {
      tick();
      await settle();
    },
    async ask(text) {
      $("#prompt").value = text;
      await $("#chat").onsubmit();
      await settle();
    },
  };
}
function scripted(overrides = {}) {
  const calls = [];
  return {
    calls,
    current: 30,
    selectedId: null,
    ready: () => true,
    frame() {
      return this.current;
    },
    hasSelection: () => false,
    selection: () => "",
    objects: () => [],
    configureHints: async () => {},
    snapshot: async () => "s".repeat(64),
    async context() {
      return {
        frame: this.current,
        client_id: this.selectedId,
        label: this.selectedId === null ? null : 101,
        labels: [101],
        box: this.selectedId === null ? null : [1, 2, 10, 20],
        points: null,
        occluded: false,
        draft_signature: "s".repeat(64),
      };
    },
    async apply(...args) {
      calls.push(["apply", ...args]);
    },
    ended: async () => [],
    proposalApplied: () => false,
    ...overrides,
  };
}

test("the editor says where tracking was lost and what to do next", async () => {
  const warning =
    "Tracking lost the target at frame 10 (0.33 s): it is hidden or has left the view.";
  const lost = {
    id: "p1",
    request: { label_id: 1, client_id: 3, output: "box" },
    keyframes: [...Array(10).keys(), 10].map((f) => key(f, f === 10)),
    loss: { frame: 10, reason: "absent", stop: 30, time: 0.33 },
    warnings: [warning],
  };
  const native = scripted();
  const view = await editor(native, [lost]);
  await view.ask("Track this tool for 30 frames");
  assert.deepEqual(native.calls, [["apply", lost, 101]]);
  // The range names the frames with the target, not the keyframe that ends the track.
  assert.deepEqual(view.messages().slice(-2), [
    "Bounding box updated in your draft on frames 0–9. Review and correct it before submitting.",
    warning,
  ]);
  assert.match(view.$("#status").textContent, /lost the target at frame 10/);
  assert.match(view.$("#status").textContent, /ends at frame 9.*Continue here/);
  assert.equal(view.$("#status").error, true);
});

test("Continue here shows the chosen track again and tells the assistant", async () => {
  const native = scripted({
    ended: async () => [{ id: 7, label: 101, name: "Grasper", shape: "rectangle" }],
    async reveal(id) {
      this.calls.push(["reveal", id]);
      this.selectedId = id;
      return { id, label: 101, shape: "rectangle" };
    },
  });
  const view = await editor(native, [
    {
      id: "p1",
      request: { label_id: 1, client_id: 7, output: "box" },
      keyframes: [key(30)],
      loss: null,
      warnings: [],
    },
  ]);
  await view.tick();
  assert.equal(view.$("#resume").hidden, false);
  assert.deepEqual(
    view.$("#resume-track").options.map((o) => [o.text, o.value]),
    [["Grasper · track 7 (ended)", "7"]],
  );
  // Until the person chooses, the assistant is told of no track to continue.
  await view.ask("Find the grasper");
  assert.equal(view.posts.at(-1).body.context.video.continue_client_id, null);

  view.$("#resume-track").value = "7";
  await view.$("#resume-here").onclick();
  await settle();
  assert.deepEqual(native.calls.at(-1), ["reveal", 7]);
  assert.match(view.messages().at(-1), /Track 7 is shown again on frame 30/);
  assert.match(view.messages().at(-1), /Frames before this one are not changed/);
  await view.ask("Find the grasper again and continue for 20 frames");
  assert.equal(view.posts.at(-1).body.context.video.continue_client_id, 7);
  assert.equal(view.posts.at(-1).body.context.video.client_id, 7);

  // On another frame, or with another object selected, nothing is continued.
  native.current = 31;
  await view.ask("Find the grasper");
  assert.equal(view.posts.at(-1).body.context.video.continue_client_id, null);
  native.current = 30;
  native.selectedId = 9;
  await view.ask("Find the grasper");
  assert.equal(view.posts.at(-1).body.context.video.continue_client_id, null);
});

test("no ended track, no control", async () => {
  const view = await editor(scripted(), []);
  await view.tick();
  assert.equal(view.$("#resume").hidden, true);
  assert.deepEqual(view.$("#resume-track").options, []);
});

test("the workspace lists where submitted tracks were lost", async () => {
  const { trackingLosses } = await import(`${statics}videos.js`);
  const state = { project: { labels: [{ id: 1, name: "<Grasper>" }] } };
  const track = { label_id: 1, keyframes: [], losses: [] };
  assert.equal(trackingLosses(state, { tracks: [track, { label_id: 1 }] }), "");
  const html = trackingLosses(state, {
    tracks: [
      track,
      {
        ...track,
        losses: [
          { frame: 212, reason: "absent", stop: 400, time: 7.0667 },
          { frame: 300, reason: "expanded", stop: 400, time: null },
        ],
      },
    ],
  });
  assert.match(html, /&lt;Grasper&gt; #2 at frame 212 \(7\.07 s\); /);
  assert.match(html, /#2 at frame 300\. Each track ends on the frame before/);
  assert.match(html, /choose Continue here/);
});
