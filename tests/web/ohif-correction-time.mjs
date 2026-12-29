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
  IDLE,
  acceptanceHeader,
  correctionClock,
  draftEffort,
  draftKept,
  measured,
  submissionPath,
  voxelsChanged,
  watchPerson,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/correction-time.js";
import {
  maskRecovery,
  standingProposal,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/drafts.js";
import {
  coverageEdit,
  editHeader,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/review-aids.js";

// A clock whose time the test moves, in seconds.
function timed(options = {}) {
  let at = 5000;
  const clock = correctionClock({ now: () => at, ...options });
  return {
    clock,
    pass(seconds) {
      at += Math.round(seconds * 1000);
    },
    told: () => clock.report(),
  };
}

// The page, as far as the watcher uses it: what listens, and events sent to it.
function page() {
  const listeners = new Map();
  return {
    listeners,
    addEventListener(name, listener, options) {
      assert.deepEqual(options, { capture: true, passive: true });
      if (!listeners.has(name)) listeners.set(name, new Set());
      listeners.get(name).add(listener);
    },
    removeEventListener(name, listener, options) {
      assert.equal(options.capture, true);
      listeners.get(name).delete(listener);
    },
    send(name, event = {}) {
      for (const listener of listeners.get(name) || [])
        listener({ isTrusted: true, buttons: 0, ...event });
    },
  };
}

test("a second counts when there was input in the half minute before it", () => {
  assert.equal(IDLE, 30000);
  const { clock, pass, told } = timed();
  // An open sample that nobody touches takes no time.
  pass(600);
  assert.deepEqual(told(), { active_seconds: 0, edits: 0 });
  clock.input();
  pass(10);
  clock.input();
  pass(10.9);
  // Whole seconds, and the time still runs after the latest input.
  assert.equal(told().active_seconds, 20);
  // Input exactly at the cut-off goes on with the same stretch.
  pass(19.1);
  clock.input();
  pass(5);
  assert.equal(told().active_seconds, 45);
  // Away for ten minutes: the half minute after the latest input, and no more.
  pass(600);
  assert.equal(told().active_seconds, 70);
  // Back at work: a new stretch is added to the earlier one.
  clock.input();
  pass(4);
  assert.equal(told().active_seconds, 74);
  // Half a second too late: the stretch ended at its cut-off.
  pass(26.5);
  clock.input();
  pass(1);
  assert.equal(told().active_seconds, 101);
});

test("the cut-off is the clock's own", () => {
  const { clock, pass, told } = timed({ idle: 2000 });
  clock.input();
  pass(60);
  assert.equal(told().active_seconds, 2);
});

test("one action of the person is one edit, however often a tool announces it", () => {
  const { clock, told } = timed();
  // A mask that is loaded is announced before the person did anything.
  clock.changed();
  assert.equal(told().edits, 0);
  clock.action();
  // A press that changes nothing is no edit.
  clock.action();
  for (let n = 0; n < 8; n++) clock.changed();
  assert.equal(told().edits, 1);
  clock.action();
  clock.changed();
  clock.changed();
  assert.equal(told().edits, 2);
  // What the panel changes itself is counted where it does so.
  clock.edit();
  clock.edit();
  assert.equal(told().edits, 4);
  // That is no action of a tool: a later announcement still needs a press.
  clock.changed();
  assert.equal(told().edits, 4);
});

test("a saved mask starts both numbers again, a failed request keeps them", async () => {
  const { clock, pass, told } = timed();
  clock.input();
  clock.action();
  clock.changed();
  pass(12);
  const refused = new Error("A newer revision was submitted.");
  const sent = [];
  await assert.rejects(
    measured(clock, async (effort) => {
      sent.push(effort);
      throw refused;
    }),
    refused,
  );
  pass(3);
  clock.edit();
  const answer = await measured(clock, async (effort) => {
    sent.push(effort);
    // The person goes on while the request is on its way.
    pass(2);
    clock.input();
    clock.edit();
    return { revision: 4 };
  });
  assert.deepEqual(answer, { revision: 4 });
  assert.deepEqual(sent, [
    { active_seconds: 12, edits: 1 },
    { active_seconds: 15, edits: 2 },
  ]);
  // Only what came after the saved report is left.
  assert.deepEqual(told(), { active_seconds: 2, edits: 1 });
  pass(6);
  assert.deepEqual(await measured(clock, async (effort) => effort), {
    active_seconds: 8,
    edits: 1,
  });
  assert.deepEqual(told(), { active_seconds: 0, edits: 0 });
  // A report changes nothing by itself, and one saved mask is taken off once.
  pass(4);
  told();
  assert.deepEqual(told(), { active_seconds: 4, edits: 0 });
  clock.submitted();
  clock.submitted();
  pass(3);
  assert.deepEqual(told(), { active_seconds: 3, edits: 0 });
});

test("the numbers stay within what the server accepts", () => {
  const { clock, pass, told } = timed({ idle: 10 * 24 * 3600 * 1000 });
  clock.input();
  pass(8 * 24 * 3600);
  for (let n = 0; n < 1000002; n++) clock.edit();
  assert.deepEqual(told(), { active_seconds: 604800, edits: 1000000 });
  // What did not fit is left for the next request.
  clock.submitted();
  assert.deepEqual(told(), { active_seconds: 86400, edits: 2 });
});

test("pressing, dragging, scrolling and typing are input; moving the pointer is not", () => {
  const { clock, pass, told } = timed();
  const window = page();
  const stop = watchPerson(window, clock);
  assert.deepEqual([...window.listeners.keys()].sort(), [
    "keydown",
    "pointercancel",
    "pointerdown",
    "pointermove",
    "pointerup",
    "wheel",
  ]);
  // Five minutes of a pointer that only moves.
  for (let n = 0; n < 30; n++) {
    window.send("pointermove");
    pass(10);
  }
  assert.equal(told().active_seconds, 0);
  // A drag of two minutes with the button held.
  window.send("pointerdown", { buttons: 1 });
  for (let n = 0; n < 12; n++) {
    pass(10);
    window.send("pointermove", { buttons: 1 });
  }
  window.send("pointerup");
  assert.equal(told().active_seconds, 120);
  pass(100);
  assert.equal(told().active_seconds, 150);
  // Each of these, after a pause, begins a stretch of its own.
  for (const [name, seconds] of [
    ["wheel", 151],
    ["keydown", 181],
    ["pointerdown", 211],
    ["pointerup", 241],
  ]) {
    pass(100);
    window.send(name);
    pass(1);
    assert.equal(told().active_seconds, seconds, name);
  }
  // An event that the page made itself is not the person.
  pass(100);
  for (const name of window.listeners.keys())
    window.send(name, { isTrusted: false, buttons: 1 });
  pass(1);
  assert.equal(told().active_seconds, 270);
  // Nothing listens after the session ends.
  stop();
  assert.deepEqual(
    [...window.listeners.values()].map((held) => held.size),
    [0, 0, 0, 0, 0, 0],
  );
});

test("a stroke is one edit and a shortcut after it is another", () => {
  const { clock, told } = timed();
  const window = page();
  watchPerson(window, clock);
  const announce = (times) => {
    for (let n = 0; n < times; n++) clock.changed();
  };
  // Scrolling and moving begin no action: an announcement after them counts nothing.
  window.send("wheel");
  window.send("pointermove", { buttons: 1 });
  announce(1);
  assert.equal(told().edits, 0);
  window.send("pointerdown", { buttons: 1 });
  announce(3);
  // A key during the stroke, as for the brush size, does not split it.
  window.send("keydown");
  announce(3);
  window.send("pointerup");
  announce(2);
  assert.equal(told().edits, 1);
  // Undo by keyboard: two keys, one change.
  window.send("keydown");
  window.send("keydown");
  announce(1);
  assert.equal(told().edits, 2);
  window.send("keydown");
  announce(1);
  assert.equal(told().edits, 3);
  // A press that was cancelled no longer holds the keys back.
  window.send("pointerdown", { buttons: 1 });
  announce(1);
  window.send("pointercancel");
  window.send("keydown");
  announce(1);
  assert.equal(told().edits, 5);
  // A second button released while the first is held is still the same press.
  window.send("pointerdown", { buttons: 1 });
  announce(1);
  window.send("pointerup", { buttons: 1 });
  window.send("keydown");
  announce(4);
  assert.equal(told().edits, 6);
});

test("only an announcement that names changed slices is a tool's edit", () => {
  assert.equal(
    voxelsChanged({ modifiedSlicesToUse: [4], segmentIndex: 1 }),
    true,
  );
  assert.equal(voxelsChanged({ modifiedSlicesToUse: [0, 1] }), true);
  // A mask that was drawn again, or written by the panel.
  assert.equal(voxelsChanged({ segmentationId: "mask" }), false);
  assert.equal(voxelsChanged({ modifiedSlicesToUse: [] }), false);
  assert.equal(
    voxelsChanged({ modifiedSlicesToUse: [4], voxelsUnchanged: true }),
    false,
  );
  assert.equal(voxelsChanged(undefined), false);
});

const ASSET = { id: "a1", revision: 3 };
const LABELS = [{ id: 0 }, { id: 1 }, { id: 2 }];
const EFFORT = { active_seconds: 45, edits: 3 };
const STRUCTURES = [
  { labelId: 1, name: "Spleen" },
  { labelId: 2, name: "Liver" },
];

test("a submission for review carries the numbers in its address", () => {
  const read = (path) => {
    const address = new URL("http://viewer/api" + path);
    return [
      address.pathname,
      [...address.searchParams].map(([name, value]) => name + "=" + value),
    ];
  };
  assert.deepEqual(read(submissionPath(ASSET, LABELS, "p7", EFFORT)), [
    "/api/assets/a1/review-mask",
    [
      "base_revision=3",
      "covered_labels=0",
      "covered_labels=1",
      "covered_labels=2",
      "proposal_id=p7",
      "active_seconds=45",
      "edits=3",
    ],
  ]);
  // A mask that no model proposed names none.
  assert.deepEqual(
    read(submissionPath(ASSET, LABELS, null, { active_seconds: 0, edits: 0 })),
    [
      "/api/assets/a1/review-mask",
      [
        "base_revision=3",
        "covered_labels=0",
        "covered_labels=1",
        "covered_labels=2",
        "active_seconds=0",
        "edits=0",
      ],
    ],
  );
});

test("a Good with the reviewer's mask carries the numbers in its header", () => {
  const header = acceptanceHeader(ASSET, LABELS, "Größer – ok", "d2", EFFORT);
  assert.equal(/^[\x20-\x7e]*$/.test(header), true);
  assert.deepEqual(JSON.parse(header), {
    base_revision: 3,
    covered_labels: [0, 1, 2],
    comment: "Größer – ok",
    decision_id: "d2",
    active_seconds: 45,
    edits: 3,
  });
  // The first decision on a revision names no earlier one.
  assert.equal(
    JSON.parse(acceptanceHeader(ASSET, LABELS, "", null, EFFORT)).decision_id,
    null,
  );
});

test("the coverage form carries the numbers for a submission and for a Good", () => {
  const held = new Set([1]);
  const answers = { 1: "present", 2: "absent" };
  const submitted = coverageEdit(STRUCTURES, answers, held, {
    baseRevision: 3,
    proposalId: "p7",
    effort: EFFORT,
  });
  assert.deepEqual(JSON.parse(editHeader(submitted)), {
    base_revision: 3,
    present: [1],
    absent: [2],
    uncertain: [],
    proposal_id: "p7",
    active_seconds: 45,
    edits: 3,
  });
  const accepted = coverageEdit(STRUCTURES, answers, held, {
    baseRevision: 3,
    accept: true,
    decisionId: "d2",
    comment: "ok",
    effort: EFFORT,
  });
  assert.deepEqual(JSON.parse(editHeader(accepted)), {
    base_revision: 3,
    present: [1],
    absent: [2],
    uncertain: [],
    accept: true,
    decision_id: "d2",
    comment: "ok",
    active_seconds: 45,
    edits: 3,
  });
});

test("every request that saves a mask is told what the clock holds", async () => {
  const { clock, pass } = timed();
  const sent = [];
  const api = async (path, headers = {}) => {
    sent.push([path.split("?")[0], path, headers]);
    return { revision: 4 };
  };
  const work = () => {
    clock.input();
    clock.edit();
    pass(7);
  };
  // Submit for review, and Submit and next, which sends the same request.
  work();
  await measured(clock, (effort) =>
    api(submissionPath(ASSET, LABELS, null, effort)),
  );
  // Good with coverage.
  work();
  work();
  await measured(clock, (effort) =>
    api("/assets/a1/inspections", {
      "X-Edit": editHeader(
        coverageEdit(STRUCTURES, { 1: "present" }, new Set([1]), {
          baseRevision: 4,
          accept: true,
          effort,
        }),
      ),
    }),
  );
  // Good with corrections, and Good and next.
  work();
  work();
  work();
  await measured(clock, (effort) =>
    api("/assets/a1/review-complete", {
      "X-MONAILABEL-REVIEW": acceptanceHeader(ASSET, LABELS, "", null, effort),
    }),
  );
  const [submission, coverage, acceptance] = sent;
  assert.deepEqual(
    sent.map(([route]) => route),
    [
      "/assets/a1/review-mask",
      "/assets/a1/inspections",
      "/assets/a1/review-complete",
    ],
  );
  const query = new URLSearchParams(submission[1].split("?")[1]);
  assert.deepEqual(
    [query.get("active_seconds"), query.get("edits")],
    ["7", "1"],
  );
  const edit = JSON.parse(coverage[2]["X-Edit"]);
  assert.deepEqual([edit.active_seconds, edit.edits], [14, 2]);
  const review = JSON.parse(acceptance[2]["X-MONAILABEL-REVIEW"]);
  assert.deepEqual([review.active_seconds, review.edits], [21, 3]);
});

// A person at work for this long, with this many edits.
function work(clock, pass, seconds, edits) {
  for (let left = seconds; left > 0; left -= 20) {
    clock.input();
    pass(Math.min(left, 20));
  }
  for (let n = 0; n < edits; n++) clock.edit();
}

// A viewer session over a server that keeps a draft with what its save states.
function desk(server, review = false) {
  const { clock, pass } = timed();
  const s = { clock, pass, mask: new Uint8Array(2), proposal: null, paths: [] };
  s.recovery = maskRecovery({
    asset: { id: "a1", revision: 3 },
    review,
    retryDelay: 5,
    read: () => s.mask.slice(),
    write: (mask, draft) => {
      s.mask = mask;
      s.proposal = draft.proposal_id ?? null;
      clock.resume(draft);
    },
    kept: () => draftKept(clock, s.proposal, review),
    notify: (status) => {
      s.status = status;
    },
    request: async (path, body, raw, headers) => {
      if (raw) return server.content;
      if (!body) return { user_id: "editor", draft: server.draft };
      if (path.includes("discard-draft")) {
        server.draft = null;
        return;
      }
      s.paths.push(path);
      assert.equal(headers["X-Draft-Version"], server.draft?.id || "new");
      const stated = new URL("http://viewer/api" + path).searchParams;
      server.draft = {
        id: "v" + (server.saves = (server.saves || 0) + 1),
        base_revision: Number(stated.get("base_revision")),
        active_seconds: Number(stated.get("active_seconds")),
        edits: Number(stated.get("edits")),
        proposal_id: stated.get("proposal_id") || null,
      };
      server.content = body;
      return server.draft;
    },
  });
  s.edit = async (index, value = 1) => {
    s.mask[index] = value;
    s.recovery.changed();
    await s.recovery.save();
  };
  return s;
}

test("a draft is no submission: the clock states its numbers and goes on", () => {
  const { clock, pass, told } = timed();
  work(clock, pass, 25, 2);
  assert.deepEqual(clock.kept(), { active_seconds: 25, edits: 2 });
  // An answer of the server to a submission takes nothing off for it.
  clock.submitted();
  assert.deepEqual(clock.kept(), { active_seconds: 25, edits: 2 });
  // A draft that is saved while a submission is on its way leaves what that one said.
  assert.deepEqual(told(), { active_seconds: 25, edits: 2 });
  work(clock, pass, 4, 1);
  assert.deepEqual(clock.kept(), { active_seconds: 29, edits: 3 });
  clock.submitted();
  assert.deepEqual(clock.kept(), { active_seconds: 4, edits: 1 });
  // A draft states no more than the server takes either.
  const long = timed({ idle: 10 * 24 * 3600 * 1000 });
  long.clock.input();
  long.pass(8 * 24 * 3600);
  for (let n = 0; n < 1000002; n++) long.clock.edit();
  assert.deepEqual(long.clock.kept(), {
    active_seconds: 604800,
    edits: 1000000,
  });
});

test("a draft keeps the proposal of an annotation and none of a review", () => {
  const { clock, pass } = timed();
  work(clock, pass, 12, 1);
  assert.deepEqual(draftKept(clock, "p7", false), {
    active_seconds: 12,
    edits: 1,
    proposal_id: "p7",
  });
  // No proposal is stated as none, so that the draft does not keep an earlier one.
  for (const none of [null, undefined, ""])
    assert.equal(draftKept(clock, none, false).proposal_id, "");
  assert.deepEqual(draftKept(clock, "p7", true), {
    active_seconds: 12,
    edits: 1,
    proposal_id: "",
  });
});

test("the clock goes on from the numbers of a restored draft", () => {
  const { clock, pass, told } = timed();
  work(clock, pass, 4, 0);
  clock.resume({ id: "v1", active_seconds: 75, edits: 6 });
  // The seconds of this session count beside them. Putting a draft back is no edit.
  assert.deepEqual(clock.kept(), { active_seconds: 79, edits: 6 });
  work(clock, pass, 6, 1);
  assert.deepEqual(told(), { active_seconds: 85, edits: 7 });
  // The server saved the mask with all of it. The next revision starts from nothing.
  clock.submitted();
  assert.deepEqual(told(), { active_seconds: 0, edits: 0 });
  // A draft that kept only one of the two brings that one.
  clock.resume({ active_seconds: 30 });
  clock.resume({ edits: 2 });
  assert.deepEqual(told(), { active_seconds: 30, edits: 2 });
});

test("nothing is taken from a draft whose numbers no viewer measured", () => {
  const unusable = [
    null,
    undefined,
    "earlier",
    {},
    { id: "v1", base_revision: 3 },
    { active_seconds: -1, edits: 6 },
    { active_seconds: 604801, edits: 6 },
    { active_seconds: 75, edits: -1 },
    { active_seconds: 75, edits: 1000001 },
    { active_seconds: 75.5, edits: 6 },
    { active_seconds: "75", edits: 6 },
    { active_seconds: true, edits: 6 },
    { active_seconds: NaN, edits: 6 },
    { active_seconds: Infinity, edits: 6 },
    { active_seconds: 75, edits: [6] },
    { active_seconds: 75, edits: "6" },
  ];
  for (const draft of unusable) {
    const { clock, pass, told } = timed();
    work(clock, pass, 4, 1);
    // Neither number is taken when one of them cannot be right.
    assert.deepEqual(draftEffort(draft), { active_seconds: 0, edits: 0 });
    clock.resume(draft);
    assert.deepEqual(
      told(),
      { active_seconds: 4, edits: 1 },
      JSON.stringify(draft),
    );
  }
  // The most a viewer can have measured is taken.
  assert.deepEqual(draftEffort({ active_seconds: 604800, edits: 1000000 }), {
    active_seconds: 604800,
    edits: 1000000,
  });
});

test("a draft carries the time, the edits and the proposal into another session", async () => {
  const server = { draft: null };
  const first = desk(server);
  await first.recovery.save();
  // The person applies a model's answer and corrects it. The draft is saved.
  first.proposal = "p7";
  work(first.clock, first.pass, 75, 6);
  await first.edit(0);
  assert.deepEqual(first.paths, [
    "/assets/a1/mask-draft?mode=annotation&base_revision=3&active_seconds=75&edits=6&proposal_id=p7",
  ]);
  // The clock goes on: the next save says where it is, over the same draft.
  work(first.clock, first.pass, 5, 1);
  await first.edit(1);
  assert.deepEqual(
    [server.draft.active_seconds, server.draft.edits, server.draft.proposal_id],
    [80, 7, "p7"],
  );
  assert.deepEqual(first.clock.report(), { active_seconds: 80, edits: 7 });
  first.recovery.close();

  // Another browser opens the sample. Nothing is counted, and nothing is known of a proposal.
  const second = desk(server);
  await second.recovery.save();
  assert.equal(second.status.recoverable, true);
  work(second.clock, second.pass, 3, 0);
  assert.deepEqual(second.clock.kept(), { active_seconds: 3, edits: 0 });
  await second.recovery.restore();
  assert.deepEqual([...second.mask], [1, 1]);
  // The count goes on from the draft's, and the submission will name the proposal.
  assert.equal(second.proposal, "p7");
  assert.deepEqual(second.clock.kept(), { active_seconds: 83, edits: 7 });
  work(second.clock, second.pass, 12, 2);
  // The person takes the model's answer away again, and the draft is told.
  second.proposal = null;
  await second.edit(0, 2);
  assert.equal(
    second.paths.at(-1),
    "/assets/a1/mask-draft?mode=annotation&base_revision=3&active_seconds=95&edits=9&proposal_id=",
  );
  assert.equal(server.draft.proposal_id, null);
  second.recovery.close();
});

test("a draft from before the numbers were kept is restored from nothing", async () => {
  const server = {
    draft: { id: "earlier", base_revision: 3 },
    content: new Uint8Array([1, 0]),
  };
  const s = desk(server);
  await s.recovery.save();
  work(s.clock, s.pass, 4, 1);
  await s.recovery.restore();
  assert.deepEqual([...s.mask], [1, 0]);
  assert.equal(s.proposal, null);
  assert.deepEqual(s.clock.kept(), { active_seconds: 4, edits: 1 });
  // A draft that could not be put back brings nothing either.
  const kept = { id: "v9", base_revision: 3, active_seconds: 75, edits: 6 };
  const other = desk({ draft: kept, content: new Uint8Array([1, 0]) });
  await other.recovery.save();
  other.mask[1] = 1;
  await other.recovery.restore();
  assert.match(other.status.message, /Undo local edits before restoring/);
  assert.deepEqual(other.clock.kept(), { active_seconds: 0, edits: 0 });
});

test("a viewer that states nothing saves its draft as before", async () => {
  const paths = [];
  const mask = new Uint8Array(2);
  const recovery = maskRecovery({
    asset: { id: "a1", revision: 3 },
    review: true,
    read: () => mask.slice(),
    write: () => {},
    notify: () => {},
    request: async (path, body) => {
      if (!body) return { user_id: "editor", draft: null };
      paths.push(path);
      return { id: "v1", base_revision: 3 };
    },
  });
  await recovery.save();
  mask[0] = 1;
  recovery.changed();
  await recovery.save();
  assert.deepEqual(paths, [
    "/assets/a1/mask-draft?mode=review&base_revision=3",
  ]);
  recovery.close();
});

const PENDING = {
  id: "p7",
  asset_id: "a1",
  status: "pending",
  base_revision: 3,
};
const refusal = (status, message) =>
  Object.assign(new Error(message), { status });

test("a submission names a proposal only while the server still takes it", async () => {
  const asked = [];
  const server = (found) => async (path) => {
    asked.push(path);
    if (found instanceof Error) throw found;
    return found;
  };
  assert.equal(await standingProposal(server(PENDING), "p7", ASSET), "p7");
  assert.deepEqual(asked, ["/proposals/p7"]);
  // A mask that began as no proposal asks nothing.
  for (const none of [null, undefined, ""])
    assert.equal(await standingProposal(server(PENDING), none, ASSET), null);
  assert.equal(asked.length, 1);
  // It was decided, compared only, made for another sample or for a revision that is gone.
  for (const change of [
    { status: "accepted" },
    { status: "rejected" },
    { status: "comparison" },
    { asset_id: "a2" },
    { base_revision: 2 },
    { base_revision: 4 },
  ])
    assert.equal(
      await standingProposal(server({ ...PENDING, ...change }), "p7", ASSET),
      null,
      JSON.stringify(change),
    );
  // It is gone, or it is another person's preview of a refinement.
  for (const gone of [
    refusal(404, "Proposal not found."),
    refusal(403, "This refinement preview is private."),
  ])
    assert.equal(await standingProposal(server(gone), "p7", ASSET), null);
  assert.equal(await standingProposal(server(null), "p7", ASSET), null);
  // What could not be asked is not sent either way: the person tries again.
  for (const trouble of [
    refusal(503, "The server is starting."),
    refusal(401, "Sign in again."),
    new TypeError("Failed to fetch"),
  ])
    await assert.rejects(
      standingProposal(server(trouble), "p7", ASSET),
      trouble,
    );
  // The name of a proposal is part of an address and is written as one.
  asked.length = 0;
  await standingProposal(server(PENDING), "p/7?x", ASSET);
  assert.deepEqual(asked, ["/proposals/p%2F7%3Fx"]);
});

test("a restored proposal that no longer stands is left out of the submission", async () => {
  const { clock, pass } = timed();
  work(clock, pass, 30, 2);
  const sent = [];
  const submit = async (remembered, found) => {
    const proposal = await standingProposal(
      async () => found,
      remembered,
      ASSET,
    );
    return measured(clock, async (effort) => {
      sent.push(submissionPath(ASSET, LABELS, proposal, effort));
      return { revision: 4 };
    });
  };
  await submit("p7", { ...PENDING, status: "rejected" });
  assert.equal(
    new URLSearchParams(sent[0].split("?")[1]).has("proposal_id"),
    false,
  );
  // The time and the edits go with the mask all the same.
  assert.match(sent[0], /active_seconds=30&edits=2$/);
  work(clock, pass, 5, 1);
  await submit("p7", PENDING);
  assert.match(sent[1], /proposal_id=p7&active_seconds=5&edits=1$/);
});
