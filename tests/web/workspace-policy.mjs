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
import { home } from "../../packages/server/src/monailabel/server/static/overview.js";
import {
  DIFFERENT_REVIEWER,
  ownSubmission,
  reviewAction,
} from "../../packages/server/src/monailabel/server/static/review-controls.js";
import { inspectReview } from "../../packages/server/src/monailabel/server/static/review-inspection.js";
import { reviewIndex } from "../../packages/server/src/monailabel/server/static/review-items.js";
import { workAction } from "../../packages/server/src/monailabel/server/static/work.js";
import {
  reviewQueue,
  team,
} from "../../packages/server/src/monailabel/server/static/workspace-lists.js";

// Two submitted images and one submitted region. The signed-in reviewer
// submitted "mine" and the region; "theirs" came from someone else.
function workspace({ required = true, roles = ["reviewer"] } = {}) {
  const region = {
    id: "unit",
    asset_id: "asset-slide",
    name: "Region 1",
    annotation_id: "mine-region",
    revision: 1,
    scope: { kind: "region", region: { x: 0, y: 0, width: 8, height: 8 } },
  };
  const state = {
    ...reviewIndex([region], []),
    project: {
      id: "project",
      labels: [],
      different_reviewer_required: required,
    },
    user: { id: "me", username: "me", is_admin: false },
    roles,
    members: [],
    accounts: [],
    assets: [
      ...["mine", "theirs"].map((id) => ({
        id: `asset-${id}`,
        name: `case-${id}`,
        group_id: id,
        kind: "image2d",
        annotation_id: id,
        revision: 1,
        created_at: id,
      })),
      { id: "asset-slide", name: "slide", group_id: "slide", kind: "image2d" },
    ],
    videos: [],
    jobs: [],
    drafts: [],
    pairs: [],
    assignments: [],
    ownSubmissions: new Set(["mine", "mine-region"]),
    selectedReviews: new Set(),
    searches: { review: "" },
    reviewFilter: "all",
    pages: { review: 1 },
    context: {},
  };
  const seen = { calls: [], dialogs: [], notices: [] };
  return {
    state,
    seen,
    ui: {
      state,
      visible: new Set(["mine", "theirs", "mine-region"]),
      statusOf: () => "pending",
      latestDecision: () => null,
      api: async (path, method, body) => {
        seen.calls.push({ path, method, body });
        return body.items.map(() => ({}));
      },
      refresh: async () => {},
      notice: (text) => seen.notices.push(text),
      modal: (title, html, submit, label) =>
        seen.dialogs.push({ title, html, submit, label }),
      selectField: (label, name, options) =>
        `<select name="${name}">${options}</select>`,
      field: (label, name) => `<input name="${name}">`,
    },
  };
}
const row = (html, id) =>
  html.match(new RegExp(`<tr>(?:(?!</tr>).)*="${id}"(?:(?!</tr>).)*</tr>`))[0];

test("a revision counts as your own only while the project requires a different reviewer", () => {
  const { state } = workspace();
  assert.equal(ownSubmission(state, { annotation_id: "mine" }), true);
  assert.equal(ownSubmission(state, { annotation_id: "theirs" }), false);
  state.project.different_reviewer_required = false;
  assert.equal(ownSubmission(state, { annotation_id: "mine" }), false);
  // Before the first refresh answers, nothing is known to be your own.
  assert.equal(ownSubmission({ project: { id: "p" } }, {}), false);
  assert.equal(ownSubmission({ project: null }, { annotation_id: "x" }), false);
});

test("the review queue explains a revision you submitted instead of offering it", () => {
  const { state } = workspace();
  state.selectedReviews = new Set(["theirs"]);
  const html = reviewQueue(
    state,
    () => "pending",
    () => null,
  );
  assert.match(html, /This project requires a different reviewer/);
  for (const id of ["mine", "mine-region"]) {
    const own = row(html, id);
    assert.match(
      own,
      new RegExp(
        `data-review-selection="${id}"[^>]*disabled title="${DIFFERENT_REVIEWER}"`,
      ),
    );
    assert.match(own, new RegExp(`<small>${DIFFERENT_REVIEWER}</small>`));
    assert.doesNotMatch(own, /checked/);
  }
  const other = row(html, "theirs");
  assert.match(other, /data-review-selection="theirs"[^>]*checked/);
  assert.doesNotMatch(other, /disabled|different reviewer/);
  // The viewer stays available: inspecting your own work is not a decision.
  assert.match(row(html, "mine"), /data-action=/);

  // With the setting off, the default, every row is offered as before.
  state.project.different_reviewer_required = false;
  const open = reviewQueue(
    state,
    () => "pending",
    () => null,
  );
  assert.doesNotMatch(open, /data-review-selection[^>]*disabled/);
  assert.doesNotMatch(open, /different reviewer/);

  // An annotator has no decision controls to explain.
  state.project.different_reviewer_required = true;
  state.roles = ["annotator"];
  assert.doesNotMatch(
    reviewQueue(
      state,
      () => "pending",
      () => null,
    ),
    /different reviewer|data-review-selection/,
  );
});

test("a decision that includes your own submission is refused before any request", async () => {
  const w = workspace();
  w.state.selectedReviews = new Set(["mine", "theirs", "mine-region"]);
  await assert.rejects(
    reviewAction("accepted", w.ui),
    /requires a different reviewer\. You submitted 2 of the 3 selected: case-mine, slide · Region 1\. Leave them for another reviewer\./,
  );
  w.state.selectedReviews = new Set(["mine"]);
  await assert.rejects(
    reviewAction("changes_requested", w.ui),
    /You submitted 1 of the 1 selected: case-mine\. Leave it for another reviewer\./,
  );
  // The assistant's preview is held to the same rule.
  await assert.rejects(
    reviewAction("accepted", w.ui, {
      items: [{ annotation_id: "mine", decision_id: null }],
    }),
    /requires a different reviewer/,
  );
  assert.deepEqual(w.seen.calls, []);
  assert.deepEqual(w.seen.dialogs, []);
  assert.equal(w.state.selectedReviews.size, 1);

  w.state.selectedReviews = new Set(["theirs"]);
  await reviewAction("accepted", w.ui);
  assert.equal(w.seen.calls.length, 1);
  assert.deepEqual(w.seen.calls[0].body.items, [
    { annotation_id: "theirs", decision_id: null },
  ]);

  // Off by default: one person annotates, submits and accepts.
  const solo = workspace({ required: false });
  solo.state.selectedReviews = new Set(["mine"]);
  await reviewAction("accepted", solo.ui);
  assert.equal(solo.seen.calls.length, 1);
});

test("the assistant's preview says what was left for a different reviewer", async () => {
  const w = workspace();
  const note =
    "This project requires a different reviewer: 2 revisions you submitted are left for someone else. <b>";
  await reviewAction("accepted", w.ui, {
    verdict: "accepted",
    items: [{ annotation_id: "theirs", decision_id: null }],
    note,
  });
  const dialog = w.seen.dialogs.pop();
  assert.equal(dialog.title, "Mark 1 review as Good");
  assert.match(
    dialog.html,
    /<p class="muted" data-review-note>This project requires a different reviewer: 2 revisions you submitted are left for someone else\. &lt;b&gt;<\/p>/,
  );
  // Only what was proposed is listed and applied.
  assert.match(dialog.html, /case-theirs/);
  assert.doesNotMatch(dialog.html, /case-mine|Region 1/);
  await dialog.submit(new FormData());
  assert.deepEqual(w.seen.calls.pop().body.items, [
    { annotation_id: "theirs", decision_id: null },
  ]);

  // A preview that left nothing out says nothing more.
  await reviewAction("accepted", w.ui, {
    verdict: "accepted",
    items: [{ annotation_id: "theirs", decision_id: null }],
  });
  assert.doesNotMatch(w.seen.dialogs.pop().html, /data-review-note/);
});

test("assigning reviews says which cases were left for a different reviewer", async (t) => {
  const form = { elements: { task: {} }, querySelector: () => ({}) };
  globalThis.document = { querySelector: () => form };
  t.after(() => delete globalThis.document);
  const w = workspace({ roles: ["manager"] });
  w.state.members = [
    { id: "m-ana", username: "ana", active: true, roles: ["reviewer"] },
  ];
  const assign = async (
    made,
    member = "m-ana",
    selected = ["asset-mine", "asset-theirs"],
  ) => {
    w.state.selectedFiles = new Set(selected);
    w.ui.api = async (path, method, body) => {
      w.seen.calls.push({ path, method, body });
      return made;
    };
    await workAction("work-assign", "", w.ui);
    const answers = new FormData();
    answers.set("task", "review");
    answers.set("member", member);
    await w.seen.dialogs.pop().submit(answers);
    return w.seen.calls.pop();
  };

  const sent = await assign([{ id: "a2", asset_id: "asset-theirs" }]);
  assert.equal(sent.path, "/projects/project/assignments");
  assert.equal(sent.body.membership_id, "m-ana");
  assert.deepEqual(
    sent.body.targets.map((target) => target.asset_id),
    ["asset-mine", "asset-theirs"],
  );
  assert.deepEqual(w.seen.notices, [
    "Assigned 1 of 2 cases. 1 left out: ana submitted it, and this project requires a different reviewer.",
  ]);

  // Everything assigned, or assignments removed, needs no explanation.
  w.seen.notices.length = 0;
  await assign([{ id: "a1" }, { id: "a2" }]);
  assert.equal((await assign([], "remove")).body.membership_id, null);
  assert.deepEqual(w.seen.notices, []);

  // A single case that was left out is one case.
  await assign([], "m-ana", ["asset-mine"]);
  assert.deepEqual(w.seen.notices, [
    "Assigned 0 of 1 case. 1 left out: ana submitted it, and this project requires a different reviewer.",
  ]);
});

test("inspecting your own region explains why it has no decision", (t) => {
  // The dialog as the page builds it for a region: no frame slider.
  const parts = Object.fromEntries(
    [
      "img",
      "[data-preview-status]",
      "[data-review-overlay]",
      "[data-review-edit]",
    ].map((selector) => [selector, { checked: true }]),
  );
  const host = { querySelector: (selector) => parts[selector] || null };
  globalThis.document = { querySelector: () => host };
  t.after(() => delete globalThis.document);
  const open = (w) => {
    inspectReview("unit", {
      ...w.ui,
      latestDecision: () => null,
      openViewer() {},
    });
    return w.seen.dialogs.pop();
  };

  const own = workspace();
  const refused = open(own);
  assert.match(
    refused.html,
    new RegExp(`data-different-reviewer>${DIFFERENT_REVIEWER}<`),
  );
  assert.doesNotMatch(refused.html, /name="verdict"/);
  assert.equal(refused.label, "Close");
  refused.submit(new FormData());
  assert.deepEqual(own.seen.calls, []);

  const solo = workspace({ required: false });
  const offered = open(solo);
  assert.doesNotMatch(offered.html, /different reviewer/);
  assert.match(offered.html, /name="verdict"/);
  assert.equal(offered.label, "Save review");

  // An annotator never had a decision here, so there is nothing to explain.
  const annotator = open(workspace({ roles: ["annotator"] }));
  assert.doesNotMatch(annotator.html, /different reviewer|name="verdict"/);
});

test("the review dialog opens the viewer each role can use", (t) => {
  t.after(() => delete globalThis.document);
  const open = (roles, frames = false) => {
    const w = workspace({ roles });
    if (frames)
      w.state.unitsByAsset.get("asset-slide")[0].scope = {
        kind: "frames",
        start: 0,
        stop: 8,
      };
    const parts = {};
    const host = {
      isConnected: false,
      querySelector: (selector) =>
        (parts[selector] ??= { checked: true, value: "0" }),
      querySelectorAll: () => [],
      closest: () => ({ close() {} }),
    };
    globalThis.document = { querySelector: () => host };
    const opened = [];
    inspectReview("unit", {
      ...w.ui,
      latestDecision: () => null,
      openViewer: (item, mode) => opened.push([item.source_id, mode]),
    });
    const button = parts["[data-review-edit]"];
    button.onclick();
    const label = w.seen.dialogs.pop().html.match(/data-review-edit>([^<]+)</);
    return { label: label[1], hidden: button.hidden, opened };
  };

  // A reviewer corrects a region in QuPath and inspects a frame range in CVAT.
  assert.deepEqual(open(["reviewer"]), {
    label: "Open QuPath to correct",
    hidden: false,
    opened: [["asset-slide", "review"]],
  });
  assert.deepEqual(open(["reviewer"], true), {
    label: "Open CVAT to inspect",
    hidden: false,
    opened: [["asset-slide", "review"]],
  });
  // An annotator may not open a review editor, so corrects in an annotation one.
  assert.deepEqual(open(["annotator"], true), {
    label: "Open CVAT to correct",
    hidden: false,
    opened: [["asset-slide", "annotation"]],
  });
  assert.deepEqual(open(["manager"], true), {
    label: "Open CVAT to correct",
    hidden: false,
    opened: [["asset-slide", "review"]],
  });
  assert.equal(open([]).hidden, true);
});

test("My Work does not hand you a review of your own submission", async () => {
  const w = workspace();
  w.state.assignments = [
    { id: "a1", task: "review", asset_id: "asset-mine" },
    { id: "a2", task: "review", asset_id: "asset-theirs" },
  ];
  await workAction("work-next", "", w.ui);
  assert.equal(w.seen.dialogs.pop().title, "Review case-theirs");
  await assert.rejects(
    workAction("work-decide", "mine", w.ui),
    new RegExp(DIFFERENT_REVIEWER),
  );
  assert.deepEqual(w.seen.dialogs, []);

  w.state.assignments.pop();
  await workAction("work-next", "", w.ui);
  assert.deepEqual(w.seen.dialogs, []);

  w.state.project.different_reviewer_required = false;
  await workAction("work-next", "", w.ui);
  assert.equal(w.seen.dialogs.pop().title, "Review case-mine");
  assert.deepEqual(w.seen.calls, []);
});

test("Team says whether reviewing your own work is allowed and where to change it", () => {
  const { state } = workspace({ roles: ["manager"] });
  const on = team(state, true);
  assert.match(
    on,
    /requires a different reviewer: nobody, including managers and administrators, can review a revision they submitted\. Change this under Edit project\./,
  );
  assert.doesNotMatch(on, /Managers may review their own work/);
  state.project.different_reviewer_required = false;
  assert.match(
    team(state, true),
    /Managers may review their own work\. Change this under Edit project\./,
  );
  // Only a manager can change the setting, so only a manager is pointed to it.
  const member = team({ ...state, roles: ["reviewer"] }, false);
  assert.match(member, /Managers may review their own work\./);
  assert.doesNotMatch(member, /Edit project/);
});

test("the first page offers a new project only to an account that may create one", () => {
  const { state } = workspace();
  state.project = null;
  for (const user of [state.user, { ...state.user, can_create_projects: true }]) {
    const first = home({ ...state, user }, [], 0, []);
    // Creating a project is the page's one action; it says where sample data is found.
    assert.deepEqual(first.match(/data-action="[^"]+"/g), ['data-action="project"']);
    assert.match(first, /<h3>Sample datasets<\/h3><p>[^<]*under Datasets\.<\/p>/);
  }
  const refused = home(
    { ...state, user: { ...state.user, can_create_projects: false } },
    [],
    0,
    [],
  );
  assert.doesNotMatch(refused, /data-action|<button/);
  assert.match(refused, /an administrator creates projects/);
  // An account with no role anywhere is told how it joins a project; an
  // administrator sees every project and is not.
  const joining = /Ask its manager or an administrator to give you a role/;
  assert.match(home(state, [], 0, []), joining);
  const administrator = { ...state.user, is_admin: true };
  assert.doesNotMatch(
    home({ ...state, user: administrator }, [], 0, []),
    joining,
  );
});
