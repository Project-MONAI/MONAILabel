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
  describeDecision,
  latestDecision,
  loadDecision,
  mayDecide,
  sendDecision,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/review-decisions.js";

const asset = { id: "source", project_id: "project", annotation_id: "a2" };
const decision = (id, annotation_id, verdict, comment = "") => ({
  id,
  annotation_id,
  verdict,
  comment,
});

// The server's rule: the decision named by the viewer must still be the latest.
function server(decisions) {
  const s = { decisions, requests: [], failure: null };
  s.request = async (path) => {
    s.requests.push(path);
    if (s.failure) throw s.failure;
    return s.decisions;
  };
  s.decide = (verdict) => async (decision_id) => {
    s.requests.push({ verdict, decision_id });
    const latest = latestDecision(s.decisions, asset.annotation_id);
    if ((latest ? latest.id : null) !== decision_id)
      throw Object.assign(
        new Error("A review decision changed. Refresh reviews and try again."),
        { status: 409 },
      );
    const saved = decision("d" + (s.decisions.length + 1), "a2", verdict);
    s.decisions = [...s.decisions, saved];
    return saved;
  };
  return s;
}

test("a decision belongs to a review session of a person who may review", () => {
  assert.equal(mayDecide(true, true), true);
  // An annotation session records no decision, also for a manager or a
  // reviewer: they open the sample for review to decide.
  assert.equal(mayDecide(false, true), false);
  assert.equal(mayDecide(true, false), false);
  assert.equal(mayDecide(false, false), false);
  // Before the mode and the roles are known, nothing is offered.
  assert.equal(mayDecide(undefined, undefined), false);
  assert.equal(mayDecide(undefined, true), false);
});

test("the latest decision of the opened annotation is the one sent", async () => {
  const s = server([
    decision("d1", "a1", "accepted"),
    decision("d2", "a2", "changes_requested", "Trim the upper pole"),
    decision("d3", "a2", "pending"),
    decision("d4", "a3", "accepted"),
  ]);
  assert.equal(latestDecision(s.decisions, "a2").id, "d3");
  assert.equal(latestDecision(s.decisions, "missing"), null);
  assert.equal((await loadDecision(s.request, asset)).id, "d3");
  assert.deepEqual(s.requests, ["/projects/project/decisions"]);
  assert.equal(await loadDecision(s.request, { project_id: "project" }), null);
  assert.equal(s.requests.length, 1);
});

test("a decision is described with its verdict and comment", () => {
  assert.equal(
    describeDecision(decision("d", "a2", "changes_requested", "Trim it")),
    "Needs changes · Trim it",
  );
  assert.equal(describeDecision(decision("d", "a2", "accepted")), "Good");
  assert.equal(
    describeDecision(decision("d", "a2", "pending")),
    "Pending review",
  );
  assert.equal(describeDecision(null), "Pending review");
});

test("the first decision sends null and the next one its id", async () => {
  const s = server([]);
  const first = await sendDecision(
    s.request,
    asset,
    null,
    s.decide("changes_requested"),
  );
  await sendDecision(s.request, asset, first, s.decide("accepted"));
  assert.deepEqual(s.requests, [
    { verdict: "changes_requested", decision_id: null },
    { verdict: "accepted", decision_id: first.id },
  ]);
});

test("a colleague's decision is loaded and shown and never overwritten unseen", async () => {
  const s = server([decision("d1", "a2", "accepted")]);
  const seen = await loadDecision(s.request, asset);
  s.decisions = [
    ...s.decisions,
    decision("d2", "a2", "changes_requested", "Missed lesion"),
  ];
  s.requests = [];
  const error = await sendDecision(
    s.request,
    asset,
    seen,
    s.decide("accepted"),
  ).catch((failure) => failure);
  assert.equal(
    error.message,
    "Another reviewer's decision arrived: Needs changes · Missed lesion. Your review was not saved. Check it, then decide again.",
  );
  assert.equal(error.decision.id, "d2");
  // One refused request and one reload. Nothing is resent with the new id.
  assert.deepEqual(s.requests, [
    { verdict: "accepted", decision_id: "d1" },
    "/projects/project/decisions",
  ]);
  assert.equal(s.decisions.length, 2);
  // The reviewer decides again after reading it.
  const saved = await sendDecision(
    s.request,
    asset,
    error.decision,
    s.decide("accepted"),
  );
  assert.equal(saved.verdict, "accepted");
});

test("the first decision of a colleague is reported the same way", async () => {
  const s = server([decision("d1", "a2", "changes_requested")]);
  const error = await sendDecision(
    s.request,
    asset,
    null,
    s.decide("changes_requested"),
  ).catch((failure) => failure);
  assert.match(error.message, /^Another reviewer's decision arrived: Needs/);
  assert.equal(error.decision.id, "d1");
});

test("other conflicts and failures keep their own message", async () => {
  const s = server([decision("d1", "a2", "accepted")]);
  const superseded = Object.assign(
    new Error("This annotation was superseded. Review the current revision."),
    { status: 409 },
  );
  const refuse = (failure) => async () => {
    throw failure;
  };
  const seen = s.decisions[0];
  assert.equal(
    await sendDecision(s.request, asset, seen, refuse(superseded)).catch(
      (failure) => failure,
    ),
    superseded,
  );
  assert.equal("decision" in superseded, false);
  const offline = new TypeError("Failed to fetch");
  s.requests = [];
  assert.equal(
    await sendDecision(s.request, asset, seen, refuse(offline)).catch(
      (failure) => failure,
    ),
    offline,
  );
  assert.deepEqual(s.requests, []);
  // The decision stays unknown to the caller when it cannot be reloaded.
  s.failure = offline;
  assert.equal(
    await sendDecision(s.request, asset, null, s.decide("accepted")).catch(
      (failure) => failure,
    ),
    offline,
  );
});
