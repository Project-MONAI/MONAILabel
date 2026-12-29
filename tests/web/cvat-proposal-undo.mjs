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
import { runInNewContext } from "node:vm";
import { webcrypto } from "node:crypto";

const source = readFileSync(
  new URL(
    "../../packages/server/src/monailabel/server/static/cvat-bridge.js",
    import.meta.url,
  ),
  "utf8",
);
const box = (frame) => [frame, 2, frame + 10, 20];
const key = (frame, outside = false) => ({
  frame,
  box: box(frame),
  outside,
  occluded: false,
});

// CVAT's collection as the bridge uses it. A commit removes tracks by their
// session number, gives every added track a new one, and is one step of a history
// that keeps 32 steps; saving a keyframe is one step too.
function viewer(saved = [], { stopFrame = 99, lossy = false } = {}) {
  const labels = [
    { id: 1, name: "Grasper" },
    { id: 2, name: "Scissors" },
  ];
  const view = { frame: 0, states: [], active: null };
  const tracks = [];
  const history = { undo: [], redo: [] };
  let count = 0;
  const record = (name, frame, undo, redo) => {
    history.undo = [...history.undo.slice(-31), { name, frame, undo, redo }];
    history.redo = [];
  };
  const add = ({ clientID: _ignored, shapes, ...fields }) => {
    const track = {
      clientID: ++count,
      removed: false,
      fields: structuredClone(fields),
      shapes: Object.fromEntries(
        shapes.map((s) => [s.frame, structuredClone(s)]),
      ),
    };
    tracks.push(track);
    return track;
  };
  saved.forEach(add);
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
      label: labels.find((label) => label.id === track.fields.label_id),
      objectType: "track",
      shapeType: held.type,
      lock: false,
      rotation: 0,
      points: [...held.points],
      occluded: held.occluded,
      outside: left === undefined || held.outside,
      keyframe: frame in track.shapes,
      keyframes: { first: all[0], last: all.at(-1) },
      async save() {
        const old = track.shapes[frame];
        const next = this.keyframe
          ? {
              ...(old ?? { ...held, id: undefined, frame }),
              points: [...this.points],
              outside: this.outside,
              occluded: this.occluded,
            }
          : undefined;
        const put = (value) => {
          if (value) track.shapes[frame] = structuredClone(value);
          else delete track.shapes[frame];
        };
        put(next);
        record(
          "changed",
          frame,
          () => put(old),
          () => put(next),
        );
      },
    };
  };
  const instance = {
    stopFrame,
    labels,
    annotations: {
      export: async () => ({
        version: 0,
        tags: [],
        shapes: [],
        tracks: tracks
          .filter((track) => !track.removed)
          .map((track) => ({
            clientID: track.clientID,
            ...structuredClone(track.fields),
            shapes: frames(track).map((f) => structuredClone(track.shapes[f])),
          })),
      }),
      get: async (frame, all) =>
        tracks
          .filter((track) => !track.removed)
          .map((track) => stateAt(track, frame))
          .filter((s) => all || s.keyframe || !s.outside),
      commit: async (appended, removed, frame) => {
        const gone = (removed.tracks ?? []).map((json) => {
          const track = tracks.find((t) => t.clientID === json.clientID);
          if (!track || track.removed)
            throw new Error("Objects required to be deleted were not found");
          return track;
        });
        const fresh = (appended.tracks ?? []).map((json) =>
          add(lossy ? { ...json, group: 9 } : json),
        );
        const set = (list, removed) =>
          list.forEach((track) => (track.removed = removed));
        set(gone, true);
        record(
          "commit",
          frame,
          () => (set(gone, false), set(fresh, true)),
          () => (set(gone, true), set(fresh, false)),
        );
      },
    },
    actions: {
      get: async () => ({
        undo: history.undo.map((step) => [step.name, step.frame]),
        redo: history.redo.map((step) => [step.name, step.frame]),
      }),
      undo: async () => {
        const step = history.undo.pop();
        if (step) (step.undo(), history.redo.push(step));
      },
      redo: async () => {
        const step = history.redo.pop();
        if (step) (step.redo(), history.undo.push(step));
      },
      clear: async () => {
        history.undo = [];
        history.redo = [];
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
    job: instance,
    // What saving does to the draft: the server numbers every new track and keyframe.
    save() {
      let next = 9000;
      for (const track of tracks.filter((t) => !t.removed)) {
        track.fields.id ??= ++next;
        for (const shape of Object.values(track.shapes)) shape.id ??= ++next;
      }
    },
    draft: async () => JSON.stringify(await instance.annotations.export()),
    steps: async () => {
      const { undo, redo } = await instance.actions.get();
      return [undo.length, redo.length];
    },
    async select(clientID) {
      view.active = clientID;
      await show();
    },
  };
}
// A track as CVAT's server returned it: it and its keyframes have server IDs.
const savedTrack = (id, label, keys) => ({
  id,
  label_id: label,
  frame: keys[0].frame,
  group: 0,
  source: "manual",
  attributes: [],
  elements: [],
  shapes: keys.map((k, index) => ({
    id: id * 100 + index,
    type: "rectangle",
    frame: k.frame,
    points: box(k.frame),
    outside: k.outside,
    occluded: false,
    rotation: 0,
    z_order: 0,
    attributes: [],
  })),
});
let proposals = 0;
async function proposal(bridge, request, keyframes, loss = null) {
  return {
    id: `proposal-${++proposals}`,
    request: { draft_signature: await bridge.snapshot(), ...request },
    keyframes,
    loss,
  };
}
const added = async (bridge, frames = [0, 1, 2, 3, 4], loss = null) =>
  proposal(
    bridge,
    { client_id: null, seed: key(frames[0]), frame_count: frames.length },
    loss
      ? [...frames.map((f) => key(f)), { ...key(frames.at(-1)), frame: loss.frame, outside: true }]
      : frames.map((f) => key(f)),
    loss,
  );
const without = (track) => {
  const { clientID: _number, ...rest } = track;
  return JSON.stringify(rest);
};

test("undoing a proposal that added a track leaves the draft byte for byte as it was", async () => {
  const view = viewer([savedTrack(7, 2, [key(3), key(8, true)])]);
  const { bridge } = view;
  const before = await view.draft();
  assert.equal(bridge.proposalApplied(), false);
  const lost = await added(bridge, [0, 1, 2, 3, 4], {
    frame: 5,
    reason: "absent",
    stop: 30,
  });
  const number = await bridge.apply(lost, 1);
  assert.notEqual(await view.draft(), before);
  assert.equal(bridge.proposalApplied(), true);
  assert.equal(await bridge.proposalIsLast(), true);

  const result = await bridge.undoProposal();
  assert.deepEqual({ ...result }, { removed: number, restored: null });
  assert.equal(await view.draft(), before);
  // CVAT's own Undo and Redo cannot bring the proposal back.
  assert.deepEqual(await view.steps(), [0, 0]);
  assert.equal(bridge.proposalApplied(), false);
  assert.equal(await bridge.proposalIsLast(), false);
  // The page reports it, so the lost target is not recorded against any track.
  assert.deepEqual([...bridge.undoneProposals()], [lost.id]);
});

test("a track updated on more keyframes than CVAT's history holds is restored in one step", async () => {
  const view = viewer([
    savedTrack(7, 1, [key(0), key(60, true)]),
    savedTrack(8, 2, [key(3), key(8, true)]),
  ]);
  const { bridge } = view;
  const before = JSON.parse(await view.draft());
  await view.select(1);
  // Forty tracked frames, then the tracker lost the target: the track ends there.
  const keys = [...Array(40).keys()].map((f) => ({ ...key(f), box: box(f + 5) }));
  const lost = await proposal(
    bridge,
    { client_id: 1, seed: key(0), frame_count: 50, output: "box" },
    [...keys, { ...keys.at(-1), frame: 40, outside: true }],
    { frame: 40, reason: "collapsed", stop: 50 },
  );
  await bridge.apply(lost, 1);
  const applied = JSON.parse(await view.draft());
  // Frames 0 to 39, the end at 40, the old shape kept from 50 on, and the old end.
  assert.equal(applied.tracks[0].shapes.length, 43);
  assert.equal(applied.tracks[0].shapes[40].outside, true);
  // CVAT kept only the last 32 of those keyframe edits: its Undo cannot go back.
  assert.deepEqual(await view.steps(), [32, 0]);

  const result = await bridge.undoProposal();
  const after = JSON.parse(await view.draft());
  assert.deepEqual({ ...result }, { removed: 1, restored: 3 });
  const restored = after.tracks.find((t) => t.clientID === 3);
  // Every byte of the track is back, with its server IDs: saving updates the same
  // track. Only the number CVAT gives it in this session is new.
  assert.equal(without(restored), without(before.tracks[0]));
  assert.equal(restored.id, 7);
  assert.deepEqual(
    restored.shapes.map((s) => s.id),
    [700, 701],
  );
  // The other track was not touched, not even renumbered.
  assert.equal(
    JSON.stringify(after.tracks.find((t) => t.clientID === 2)),
    JSON.stringify(before.tracks[1]),
  );
  assert.equal(after.tracks.length, 2);
  assert.deepEqual(await view.steps(), [0, 0]);
  // The restored track stays the selected one.
  assert.equal((await bridge.context()).client_id, 3);
  assert.deepEqual([...bridge.undoneProposals()], [lost.id]);
});

test("a second undo is refused and changes nothing", async () => {
  const view = viewer();
  const { bridge } = view;
  await assert.rejects(bridge.undoProposal(), {
    message: "There is no applied proposal to undo. The draft was not changed.",
  });
  await bridge.apply(await added(bridge), 1);
  await bridge.undoProposal();
  const draft = await view.draft();
  await assert.rejects(bridge.undoProposal(), {
    message: "There is no applied proposal to undo. The draft was not changed.",
  });
  assert.equal(await view.draft(), draft);
  // Nor does the assistant's Undo find anything in CVAT's history to step back to.
  await assert.rejects(bridge.history("undo", await bridge.snapshot()), {
    message: "There is nothing to undo. The draft was not changed.",
  });
  await assert.rejects(bridge.history("redo", await bridge.snapshot()), {
    message: "There is nothing to redo. The draft was not changed.",
  });
  assert.equal(await view.draft(), draft);
});

test("an undo after a newer edit is refused and keeps that edit", async () => {
  const view = viewer([savedTrack(7, 2, [key(3), key(8, true)])]);
  const { bridge, job } = view;
  await bridge.apply(await added(bridge), 1);
  const applied = await view.draft();
  // The person then moves another track by hand.
  const state = (await job.annotations.get(5, true)).find((s) => s.clientID === 1);
  state.points = [50, 50, 70, 70];
  state.keyframe = true;
  await state.save();
  const edited = await view.draft();
  const steps = await view.steps();

  assert.equal(bridge.proposalApplied(), true);
  assert.equal(await bridge.proposalIsLast(), false);
  await assert.rejects(bridge.undoProposal(), {
    message:
      "The draft changed after the proposal was applied, so the proposal was not undone and your edits are kept. Use CVAT Undo to step back through them.",
  });
  assert.equal(await view.draft(), edited);
  assert.deepEqual(await view.steps(), steps);
  assert.deepEqual([...bridge.undoneProposals()], []);

  // Once the person takes their own edit back, the proposal can be undone again.
  await bridge.history("undo", await bridge.snapshot());
  assert.equal(await view.draft(), applied);
  assert.equal(await bridge.proposalIsLast(), true);
  await bridge.undoProposal();
  assert.equal(JSON.parse(await view.draft()).tracks.length, 1);
});

test("saving the draft is not an edit: the proposal can still be undone", async () => {
  const view = viewer([savedTrack(7, 1, [key(0), key(9, true)])]);
  const { bridge } = view;
  const before = JSON.parse(await view.draft());
  await view.select(1);
  await bridge.apply(
    await proposal(
      bridge,
      { client_id: 1, seed: key(0), frame_count: 3, output: "box" },
      [key(0), { ...key(1), box: box(4) }, { ...key(2), box: box(5) }],
    ),
    1,
  );
  await bridge.apply(await added(bridge, [0, 1, 2]), 2);
  view.save();
  assert.equal(await bridge.proposalIsLast(), true);
  // The added track, which the server now knows, is removed again.
  await bridge.undoProposal();
  const after = JSON.parse(await view.draft());
  assert.equal(after.tracks.length, 1);
  assert.equal(after.tracks[0].id, 7);
  // The earlier proposal stays: frames 0 to 2, the shape kept from 3 on, the old end.
  assert.equal(after.tracks[0].shapes.length, 5);

  // An updated track is saved, then restored under the server ID it always had.
  const again = viewer([savedTrack(7, 1, [key(0), key(9, true)])]);
  await again.select(1);
  await again.bridge.apply(
    await proposal(
      again.bridge,
      { client_id: 1, seed: key(0), frame_count: 3, output: "box" },
      [key(0), { ...key(1), box: box(4) }, { ...key(2), box: box(5) }],
    ),
    1,
  );
  again.save();
  const result = await again.bridge.undoProposal();
  const restored = JSON.parse(await again.draft()).tracks;
  assert.equal(restored.length, 1);
  assert.equal(restored[0].clientID, result.restored);
  assert.equal(without(restored[0]), without(before.tracks[0]));
});

test("only the newest proposal is taken back", async () => {
  const view = viewer();
  const { bridge } = view;
  const first = await added(bridge, [0, 1, 2]);
  await bridge.apply(first, 1);
  const afterFirst = await view.draft();
  const second = await added(bridge, [10, 11, 12]);
  await bridge.apply(second, 2);
  await bridge.undoProposal();
  assert.equal(await view.draft(), afterFirst);
  assert.deepEqual([...bridge.undoneProposals()], [second.id]);
  await assert.rejects(bridge.undoProposal(), /no applied proposal to undo/);
  assert.equal(await view.draft(), afterFirst);
});

test("a proposal that failed to apply is not offered for undo", async () => {
  const view = viewer([savedTrack(7, 2, [key(3), key(8, true)])]);
  const { bridge } = view;
  await bridge.apply(await added(bridge), 1);
  // The next proposal names a track with another label: nothing is applied.
  const wrong = await proposal(
    bridge,
    { client_id: 1, seed: key(3), frame_count: 2, output: "box" },
    [key(3), key(4)],
  );
  await assert.rejects(bridge.apply(wrong, 1), /No proposal was applied/);
  assert.equal(bridge.proposalApplied(), false);
});

test("a restore that would not be exact is refused and the draft is left as it was", async () => {
  // A CVAT that changes a field of a track it is given back.
  const view = viewer([savedTrack(7, 1, [key(0), key(9, true)])], {
    lossy: true,
  });
  const { bridge } = view;
  await view.select(1);
  await bridge.apply(
    await proposal(
      bridge,
      { client_id: 1, seed: key(0), frame_count: 3, output: "box" },
      [key(0), key(1), key(2)],
    ),
    1,
  );
  const applied = await view.draft();
  const steps = await view.steps();
  await assert.rejects(bridge.undoProposal(), {
    message:
      "The proposal could not be undone exactly, so the draft was left as it was.",
  });
  assert.equal(await view.draft(), applied);
  // CVAT's own history is still there to step back through.
  assert.equal((await view.steps())[0], steps[0]);
  assert.deepEqual([...bridge.undoneProposals()], []);
  assert.equal(bridge.proposalApplied(), true);
});
