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
import { reviewAction } from "../../packages/server/src/monailabel/server/static/review-controls.js";
import {
  reviewIndex,
  seenDecision,
} from "../../packages/server/src/monailabel/server/static/review-items.js";

// Three submitted cases. The second already has a decision.
function workspace(selected, visible = ["one", "two", "three"]) {
  const state = {
    ...reviewIndex(
      [],
      [{ id: "decision", annotation_id: "two", verdict: "accepted" }],
    ),
    project: { id: "project" },
    roles: ["reviewer"],
    assets: ["one", "two", "three"].map((id) => ({
      id: `asset-${id}`,
      name: `<b>${id}</b>`,
      annotation_id: id,
      revision: 2,
    })),
    videos: [],
    selectedReviews: new Set(selected),
  };
  const calls = [];
  const dialogs = [];
  const notices = [];
  let refreshed = 0;
  return {
    state,
    calls,
    dialogs,
    notices,
    refreshed: () => refreshed,
    ui: {
      state,
      visible: new Set(visible),
      latestDecision: (a) => state.decisionsByAnnotation.get(a.annotation_id),
      api: async (path, method, body) => {
        calls.push({ path, method, body });
        return body.items.map(() => ({}));
      },
      refresh: async () => refreshed++,
      notice: (text) => notices.push(text),
      modal: (title, html, submit, label) =>
        dialogs.push({ title, html, submit, label }),
    },
  };
}
const comment = (text = "") => {
  const form = new FormData();
  form.set("comment", text);
  return form;
};

test("one visible row chosen with the pointer is decided in one step", async () => {
  const w = workspace(["one"]);
  await reviewAction("accepted", w.ui);
  assert.equal(w.dialogs.length, 0);
  assert.deepEqual(w.calls, [
    {
      path: "/projects/project/review-decisions",
      method: "POST",
      body: {
        items: [{ annotation_id: "one", decision_id: null }],
        verdict: "accepted",
        comment: "",
      },
    },
  ]);
  assert.equal(w.state.selectedReviews.size, 0);
  assert.equal(w.refreshed(), 1);
  assert.deepEqual(w.notices, ["1 review marked Good."]);
});

test("a decision on several reviews lists them and waits for confirmation", async () => {
  const w = workspace(["one", "two"]);
  await reviewAction("accepted", w.ui);
  assert.equal(w.calls.length, 0);
  const [dialog] = w.dialogs;
  assert.equal(dialog.title, "Mark 2 reviews as Good");
  assert.equal(dialog.label, "Mark as Good");
  assert.match(dialog.html, /applies to every selected review\./);
  assert.match(dialog.html, /&lt;b&gt;one&lt;\/b&gt; · Revision 2 · Pending/);
  assert.match(dialog.html, /&lt;b&gt;two&lt;\/b&gt; · Revision 2 · Good/);
  assert.doesNotMatch(dialog.html, /<b>/);
  assert.equal(w.state.selectedReviews.size, 2);
  await dialog.submit(comment("checked"));
  assert.deepEqual(w.calls[0].body, {
    items: [
      { annotation_id: "one", decision_id: null },
      { annotation_id: "two", decision_id: "decision" },
    ],
    verdict: "accepted",
    comment: "checked",
  });
  assert.equal(w.state.selectedReviews.size, 0);
  assert.deepEqual(w.notices, ["2 reviews marked Good."]);
});

test("a selection that is not on the visible page is never decided unseen", async () => {
  // Selected earlier, then hidden by a filter, a search or another page.
  const hidden = workspace(["three"], ["one"]);
  await reviewAction("pending", hidden.ui);
  assert.equal(hidden.calls.length, 0);
  assert.match(hidden.dialogs[0].html, /including 1 not shown on this page/);
  assert.match(hidden.dialogs[0].html, /&lt;b&gt;three&lt;\/b&gt;/);

  const mixed = workspace(["one", "two", "three"], ["one"]);
  await reviewAction("accepted", mixed.ui);
  assert.equal(mixed.calls.length, 0);
  assert.match(mixed.dialogs[0].html, /including 2 not shown on this page/);

  // Without knowledge of the page, nothing counts as visible.
  const unknown = workspace(["one"]);
  delete unknown.ui.visible;
  await reviewAction("accepted", unknown.ui);
  assert.equal(unknown.calls.length, 0);
  assert.equal(unknown.dialogs.length, 1);
});

test("a decision chosen from the keyboard is confirmed even for one visible row", async () => {
  const w = workspace(["one"]);
  await reviewAction("accepted", { ...w.ui, confirm: true });
  assert.equal(w.calls.length, 0);
  assert.equal(w.dialogs[0].title, "Mark 1 review as Good");
  assert.doesNotMatch(w.dialogs[0].html, /review-targets/);
  await w.dialogs[0].submit(comment());
  assert.equal(w.calls.length, 1);
});

test("needs changes always offers a comment", async () => {
  const w = workspace(["one"]);
  await reviewAction("changes_requested", w.ui);
  assert.equal(w.calls.length, 0);
  assert.equal(w.dialogs[0].label, "Mark needs changes");
  assert.match(w.dialogs[0].html, /name="comment"/);
  await w.dialogs[0].submit(comment("Trim the inferior border"));
  assert.equal(w.calls[0].body.comment, "Trim the inferior border");
  assert.equal(w.calls[0].body.verdict, "changes_requested");
});

test("an assistant proposal applies only to the revisions and decisions it showed", async () => {
  const w = workspace([]);
  const preview = {
    verdict: "accepted",
    comment: "<i>fine</i>",
    items: [
      { annotation_id: "one", decision_id: null },
      { annotation_id: "two", decision_id: "decision" },
    ],
  };
  await reviewAction("accepted", w.ui, preview);
  assert.equal(w.calls.length, 0);
  assert.equal(w.dialogs[0].label, "Confirm Good");
  assert.match(w.dialogs[0].html, /Check each saved revision/);
  assert.match(w.dialogs[0].html, /&lt;i&gt;fine&lt;\/i&gt;/);

  // The decision on "two" changed after the proposal was written.
  const stale = {
    ...preview,
    items: [{ ...preview.items[1], decision_id: null }],
  };
  await assert.rejects(
    reviewAction("accepted", w.ui, stale),
    /The reviews changed/,
  );
  // A proposed revision is no longer in the review list.
  const gone = {
    ...preview,
    items: [{ annotation_id: "old", decision_id: null }],
  };
  await assert.rejects(
    reviewAction("accepted", w.ui, gone),
    /Select saved annotations/,
  );
  assert.equal(w.calls.length, 0);
});

test("review decisions need review access, a selection and an unchanged project", async () => {
  const w = workspace(["one"]);
  await assert.rejects(reviewAction("approved", w.ui), /Choose a review/);
  w.state.roles = ["annotator"];
  await assert.rejects(reviewAction("accepted", w.ui), /Reviewer access/);
  w.state.roles = ["manager"];
  w.state.selectedReviews.clear();
  await assert.rejects(reviewAction("accepted", w.ui), /Select saved/);

  // The project changed while the confirmation was open.
  const moved = workspace(["one", "two"]);
  await reviewAction("accepted", moved.ui);
  moved.state.project = { id: "other" };
  await assert.rejects(
    moved.dialogs[0].submit(comment()),
    /Reopen the project/,
  );
  assert.equal(moved.calls.length, 0);
});

test("a video verdict names the latest decision on the revision the reviewer saw", () => {
  const decisions = [
    { id: "d1", annotation_id: "video-r1", verdict: "changes_requested" },
    { id: "d2", annotation_id: "range-a", verdict: "changes_requested" },
    { id: "d3", annotation_id: "video-r1", verdict: "accepted" },
    // A whole-video decision copied to a frame range is not this revision's.
    { id: "d4", annotation_id: "range-a", verdict: "accepted" },
  ];
  assert.equal(seenDecision(decisions, "video-r1").id, "d3");
  assert.equal(seenDecision(decisions, "range-a").id, "d4");
  // A new submission has no decision yet, and neither has an unsubmitted video.
  assert.equal(seenDecision(decisions, "video-r2"), null);
  assert.equal(seenDecision(decisions, null), null);
  assert.equal(seenDecision([], "video-r1"), null);
});
