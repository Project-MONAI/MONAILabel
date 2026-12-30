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
  accountChanged,
  accountHeaders,
  badge,
  batchSegmented,
  batchStopped,
  begin,
  counted,
  datasetImported,
  detailsState,
  editing,
  errorDetail,
  groupName,
  pollJob,
  deletedProject,
  ranElsewhere,
  responseJSON,
} from "../../packages/server/src/monailabel/server/static/ui.js";
import {
  bindEvaluation,
  learningAction,
} from "../../packages/server/src/monailabel/server/static/learning-controls.js";

// A <details> as the page sees it: its card, class and summary text.
const section = (
  summary,
  { card = {}, className = "", open = false } = {},
) => ({
  open,
  className,
  closest: () => (Object.keys(card).length ? { dataset: card } : null),
  querySelector: () => ({ textContent: ` ${summary}\n` }),
});
const page = (...sections) => ({ querySelectorAll: () => sections });

test("every section keeps its open state when the page is rebuilt", () => {
  const before = page(
    section("Annotation guide", { className: "annotation-guide", open: true }),
    section("Details", { card: { modelId: "a" }, open: true }),
    section("Details", { card: { modelId: "b" } }),
    section("Team progress"),
    section("Team progress", { open: true }),
  );
  const open = new Map(
    detailsState(before).map(([key, node]) => [key, node.open]),
  );
  assert.equal(open.size, 5);
  // The rebuilt page lists model b first and has a new card; all start closed.
  const after = page(
    section("Details", { card: { modelId: "b" } }),
    section("Details", { card: { modelId: "c" } }),
    section("Details", { card: { modelId: "a" } }),
    section("Annotation guide", { className: "annotation-guide" }),
    section("Team progress"),
    section("Team progress"),
    section("Run settings", { card: { learnerId: "a" } }),
  );
  for (const [key, node] of detailsState(after))
    if (open.has(key)) node.open = open.get(key);
  assert.deepEqual(
    detailsState(after).map(([, node]) => node.open),
    [false, false, true, true, false, true, false],
  );
});

test("typing defers automatic updates; a focused checkbox or list only briefly", () => {
  const control = (kind) => ({
    closest: (selector) =>
      selector.includes("#content")
        ? { matches: (query) => query.split(", ").includes(kind) }
        : null,
  });
  assert.equal(editing(control("input[type=search]"), 600000), true);
  assert.equal(editing(control("textarea"), 600000), true);
  for (const kind of ["select", "input[type=checkbox]", "input[type=radio]"]) {
    assert.equal(editing(control(kind), 1000), true);
    assert.equal(editing(control(kind), 60000), false);
  }
  // Focus outside the page content, or nowhere, never defers updates.
  assert.equal(editing({ closest: () => null }, 0), false);
  assert.equal(editing(null, 0), false);
  assert.equal(editing({}, 0), false);
});

test("a repeated click is ignored while its action is still running", () => {
  const running = new Set();
  assert.equal(begin(running, "evaluate:"), true);
  assert.equal(begin(running, "evaluate:"), false);
  assert.equal(begin(running, "cancel:job"), true);
  running.delete("evaluate:");
  assert.equal(begin(running, "evaluate:"), true);
});

test("job progress survives dropped connections and stops on a final answer", async () => {
  const offline = () => new Error("Cannot reach the server.");
  const status = (code) => Object.assign(new Error("status"), { status: code });
  const run = async (replies) => {
    const waits = [];
    const seen = [];
    const job = await pollJob(
      async () => {
        const reply = replies.shift();
        if (reply instanceof Error) throw reply;
        return reply;
      },
      (job) => seen.push(job.progress),
      async (ms) => waits.push(ms),
    );
    return { job, waits, seen };
  };
  const running = { status: "running", progress: 0.5 };
  const done = { status: "succeeded", progress: 1 };

  const recovered = await run([
    running,
    offline(),
    status(502),
    running,
    offline(),
    done,
  ]);
  assert.equal(recovered.job, done);
  assert.deepEqual(recovered.seen, [0.5, 0.5, 1]);
  // Failures back off; a success returns to the normal pace.
  assert.deepEqual(recovered.waits, [700, 700, 1400, 2800, 700, 1400]);

  // Signed out or job removed: the server answered, so stop at once.
  for (const code of [401, 403, 404])
    await assert.rejects(run([running, status(code), done]), { status: code });
  // The connection never returns.
  const failures = Array.from({ length: 6 }, offline);
  await assert.rejects(run([...failures, done]), /Cannot reach/);
  assert.equal((await run([...failures.slice(1), done])).job, done);
});

test("error replies that are not JSON stay readable", async () => {
  const html = (status) => ({
    ok: status < 400,
    status,
    json: async () => JSON.parse("<html>Bad Gateway</html>"),
  });
  assert.deepEqual(await responseJSON(html(502)), {
    detail: "Server returned HTTP 502.",
  });
  assert.equal(await responseJSON(html(204)), null);
  assert.deepEqual(
    await responseJSON({
      ok: false,
      status: 409,
      json: async () => ({ detail: "x" }),
    }),
    { detail: "x" },
  );
  assert.equal(errorDetail({ detail: "No access." }, 403), "No access.");
  // A refused form value names its field in words, not as the server's JSON.
  assert.equal(
    errorDetail(
      {
        detail: [
          {
            loc: ["body", "dice_floor"],
            msg: "Input should be less than or equal to 1",
            type: "less_than_equal",
          },
        ],
      },
      422,
    ),
    "Dice floor: Input should be less than or equal to 1.",
  );
  assert.equal(
    errorDetail(
      {
        detail: [
          { loc: ["body", "name"], msg: "String should have at least 1 character" },
          { loc: ["body", "items", 0, "roles"], msg: "Value error, Choose a role." },
        ],
      },
      422,
    ),
    "Name: String should have at least 1 character. Items 1 roles: Choose a role.",
  );
  assert.equal(errorDetail({ detail: [{ msg: "bad" }] }, 422), "bad.");
  // Anything else is still shown as it came.
  assert.equal(errorDetail({ detail: [{ code: 7 }] }, 422), '[{"code":7}]');
  assert.equal(errorDetail({ detail: { reason: "x" } }, 400), '{"reason":"x"}');
  assert.equal(errorDetail(null, 500), "Server returned HTTP 500.");
  assert.equal(errorDetail({}, 500), "Server returned HTTP 500.");
});

test("an account change is recognised and every request names its account", () => {
  const detail = "Account changed. Reload before submitting.";
  assert.equal(accountChanged(409, detail), true);
  assert.equal(
    accountChanged(409, "An annotation changed. Refresh reviews."),
    false,
  );
  assert.equal(accountChanged(403, detail), false);
  assert.equal(accountChanged(409, [{ msg: detail }]), false);
  assert.deepEqual(accountHeaders("user-1", { a: 1 }), {
    "X-Workspace-User": "user-1",
    "Content-Type": "application/json",
  });
  assert.deepEqual(accountHeaders("user-1"), { "X-Workspace-User": "user-1" });
  assert.deepEqual(accountHeaders(""), {});
});

test("a finished batch counts one image as one", () => {
  assert.equal(counted(1, "image"), "1 image");
  assert.equal(counted(0, "image"), "0 images");
  const one = batchSegmented({
    asset_ids: ["a"],
    annotation_ids: ["x"],
    failed: [],
    selected_count: 1,
  });
  assert.equal(
    one.sentence,
    "Segmentation finished: 1 of 1 image segmented, 1 submitted to Reviews as pending, 0 failed.",
  );
  assert.equal(one.line, "1 image segmented · 1 pending review · 0 failed");
  const several = batchSegmented({
    asset_ids: ["a", "b"],
    annotation_ids: [],
    failed: [{}],
    selected_count: 3,
  });
  assert.equal(
    several.sentence,
    "Segmentation finished: 2 of 3 images segmented, 0 submitted to Reviews as pending, 1 failed.",
  );
  assert.equal(
    several.line,
    "2 images segmented · 0 pending reviews · 1 failed",
  );
  // A job whose result is not there yet still says something readable.
  assert.equal(
    batchSegmented().line,
    "0 images segmented · 0 pending reviews · 0 failed",
  );
});

test("a stopped batch and a dataset import count one annotation, case and mask as one", () => {
  assert.equal(
    batchStopped({ annotation_ids: ["x"] }),
    "1 annotation submitted before the batch stopped.",
  );
  // A batch can stop before it has a result.
  assert.equal(
    batchStopped(null),
    "0 annotations submitted before the batch stopped.",
  );
  assert.equal(
    datasetImported({ asset_ids: ["a"], annotation_ids: ["x"], failed: [] }),
    "Dataset import finished: 1 case available, 1 reference mask pending review, 0 failed.",
  );
  assert.equal(
    datasetImported({ asset_ids: ["a", "b"], annotation_ids: [], failed: [{}] }),
    "Dataset import finished: 2 cases available, 0 reference masks pending review, 1 failed.",
  );
  // A held-out case arrives with its reference accepted: that is not review work.
  assert.equal(
    datasetImported({
      asset_ids: ["a", "b", "c"],
      annotation_ids: ["x", "y", "z"],
      evaluation_annotation_ids: ["z"],
      failed: [],
    }),
    "Dataset import finished: 3 cases available, 1 evaluation reference ready, 2 reference masks pending review, 0 failed.",
  );
  assert.equal(
    datasetImported({
      asset_ids: ["a", "b"],
      annotation_ids: ["x", "y"],
      evaluation_annotation_ids: ["x", "y"],
      failed: [],
    }),
    "Dataset import finished: 2 cases available, 2 evaluation references ready, 0 reference masks pending review, 0 failed.",
  );
});

test("a combined import reports actual case counts and failed cases", () => {
  assert.equal(
    datasetImported({
      evaluation_percentage: 20,
      annotation_asset_ids: ["a", "b", "c"],
      evaluation_asset_ids: ["d"],
      annotation_ids: ["x"],
      evaluation_annotation_ids: ["x"],
      failed: [{}],
    }),
    "Dataset import finished: 3 cases for annotation, 1 case for evaluation only, 1 failed.",
  );
});

test("a sample's group is shown as a person named it, never as a storage key", () => {
  assert.equal(groupName("patient-07"), "patient-07");
  assert.equal(groupName("spleen_10"), "spleen_10");
  assert.equal(groupName(`image:${"ab".repeat(32)}.npy`), "");
  assert.equal(groupName(null), "");
  assert.equal(groupName(undefined), "");
});

test("a job outcome names its project when another one is open", () => {
  const projects = [
    { id: "p1", name: "Spleen CT" },
    { id: "p2", name: "Prostate MRI" },
  ];
  assert.equal(ranElsewhere(projects, "p1", "p1"), "");
  assert.equal(ranElsewhere(projects, "p2", "p1"), "Spleen CT");
  // No project open, and a project that has since been deleted.
  assert.equal(ranElsewhere(projects, undefined, "p2"), "Prostate MRI");
  assert.equal(ranElsewhere(projects, "p1", "gone"), "Another project");
  // A job with no project of its own is never attributed.
  assert.equal(ranElsewhere(projects, "p1", null), "");
});

test("the notice after deleting a project says which project is open now", () => {
  assert.equal(
    deletedProject("W1 Gamma", "Test"),
    "Deleted project W1 Gamma. Test is now open.",
  );
  assert.equal(
    deletedProject("W1 Gamma", undefined),
    "Deleted project W1 Gamma. No project is open.",
  );
});

test("badges style known statuses only, never free text such as label names", () => {
  assert.equal(badge("failed"), '<span class="badge failed">Failed</span>');
  for (const name of [
    "hidden",
    "danger",
    "Default",
    "Liver, Spleen",
    'x" onclick="y',
  ])
    assert.ok(badge(name).startsWith('<span class="badge">'), name);
  assert.match(badge("hidden"), />hidden<\/span>$/);
  assert.match(badge("<b>"), /&lt;b&gt;/);
});

// The Compare card: a status line and its button.
function comparison() {
  const compare = { disabled: true };
  const classes = new Set();
  const host = {
    isConnected: true,
    dataset: {},
    textContent: "",
    innerHTML: "",
    classList: {
      add: (...names) => names.forEach((name) => classes.add(name)),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
    },
    closest: () => ({ querySelector: () => compare }),
  };
  return { host, compare, classes };
}
function learningState(dataVersion = 1) {
  return {
    project: { id: "project", labels: [{ id: 1, name: "Spleen" }] },
    dataVersion,
    context: { model_id: "candidate", baseline_id: "baseline" },
    models: [{ id: "candidate" }, { id: "baseline" }],
    evaluationSets: [],
    evaluationVersions: [],
    assets: [],
    videos: [],
  };
}

test("the comparison check is asked once per request and project data", async () => {
  const calls = [];
  let reply = { sample_count: 3, label_ids: [1], source: "project" };
  const api = async (path, method, body) => {
    calls.push({ path, method, body });
    return reply;
  };
  const state = learningState();
  const first = comparison();
  await bindEvaluation(first.host, state, api);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].path, "/projects/project/evaluate/preview");
  assert.equal(first.compare.disabled, false);
  assert.match(first.host.textContent, /^3 held-out samples · Spleen/);

  // Job progress re-renders the page: same element, then a rebuilt one.
  await bindEvaluation(first.host, state, api);
  const rebuilt = comparison();
  await bindEvaluation(rebuilt.host, state, api);
  assert.equal(calls.length, 1);
  assert.equal(rebuilt.compare.disabled, false);
  assert.match(rebuilt.host.textContent, /^3 held-out samples/);

  // Project data changed (for example a reference was accepted): ask again,
  // and a blocker disables Compare on the element that was already enabled.
  reply = { blocker: "No accepted <references>.", missing_references: false };
  state.dataVersion = 2;
  await bindEvaluation(rebuilt.host, state, api);
  assert.equal(calls.length, 2);
  assert.equal(rebuilt.compare.disabled, true);
  assert.ok(rebuilt.classes.has("blocked") && !rebuilt.classes.has("ready"));
  assert.match(rebuilt.host.innerHTML, /No accepted &lt;references&gt;\./);

  // A different request is a different check.
  state.context.baseline_id = "candidate";
  const invalid = comparison();
  await bindEvaluation(invalid.host, state, api);
  assert.equal(calls.length, 2);
  assert.equal(invalid.host.textContent, "Choose different models to compare.");
  assert.equal(invalid.compare.disabled, true);
});

test("the comparison check names a model that runs outside this server", async () => {
  const card = comparison();
  await bindEvaluation(card.host, learningState(11), async () => ({
    sample_count: 3,
    label_ids: [1],
    source: "set",
    remote_models: ["Hosted <1>"],
  }));
  assert.equal(
    card.host.textContent,
    "3 held-out samples · Spleen · Evaluation set · Images are sent to Hosted <1>, outside this server",
  );
  assert.equal(card.compare.disabled, false);

  // Models of this server: nothing is said about sending.
  const local = comparison();
  await bindEvaluation(local.host, learningState(12), async () => ({
    sample_count: 1,
    label_ids: [1],
    source: "set",
    remote_models: [],
  }));
  assert.equal(
    local.host.textContent,
    "1 held-out sample · Spleen · Evaluation set",
  );
});

test("a comparison sends held-out images outside the server only after approval", async () => {
  const sent = [];
  const dialogs = [];
  const state = learningState();
  const refusal =
    "This comparison would send 3 held-out cases to Hosted <1>, outside this server. Confirm remote processing to go on.";
  let status = 428;
  const ui = {
    state,
    api: async (path, method, body, headers) => {
      sent.push({ path, body, key: headers["Idempotency-Key"] });
      if (!body.allow_remote)
        throw Object.assign(new Error(refusal), { status });
      return { id: "job" };
    },
    modal: (title, html, submit, label) =>
      dialogs.push({ title, html, submit, label }),
    escapeHTML: (text) => text.replaceAll("<", "&lt;").replaceAll(">", "&gt;"),
    safely: (run) => run(),
    watch: (id) => sent.push({ watched: id }),
    refresh: async () => {},
  };
  await learningAction("evaluate", null, ui);
  // Refused: nothing started, and the page asks in the server's words.
  assert.equal(sent.length, 1);
  assert.equal(sent[0].body.allow_remote, false);
  assert.equal(state.page, undefined);
  const [dialog] = dialogs;
  assert.equal(dialog.title, "Send held-out images outside this server?");
  assert.equal(dialog.label, "Compare");
  assert.ok(dialog.html.includes("to Hosted &lt;1&gt;, outside this server."));
  assert.match(
    dialog.html,
    /<input type="checkbox" name="remote" required> I approve sending these images\./,
  );

  // Approved: the same comparison is sent again as a new attempt.
  await dialog.submit(new FormData());
  assert.equal(sent.length, 3);
  assert.deepEqual(sent[1].body, {
    ...sent[0].body,
    allow_remote: true,
  });
  assert.equal(sent[1].path, "/projects/project/evaluate");
  assert.notEqual(sent[1].key, sent[0].key);
  assert.deepEqual(sent[2], { watched: "job" });
  assert.equal(state.page, "activity");

  // Any other refusal is reported as it is, without a dialog.
  status = 422;
  await assert.rejects(learningAction("evaluate", null, ui), {
    message: refusal,
  });
  assert.equal(dialogs.length, 1);
});

test("a failed comparison check is shown and retried on the next render", async () => {
  let fail = true;
  let calls = 0;
  const api = async () => {
    calls++;
    if (fail) throw new Error("Cannot reach the server.");
    return { sample_count: 1, label_ids: [1], source: "set" };
  };
  const state = learningState(7);
  const card = comparison();
  await bindEvaluation(card.host, state, api);
  assert.equal(card.host.textContent, "Cannot reach the server.");
  assert.equal(card.compare.disabled, true);
  fail = false;
  await bindEvaluation(card.host, state, api);
  assert.equal(calls, 2);
  assert.equal(card.compare.disabled, false);
});

test("a comparison is submitted with one idempotency key per attempt", async () => {
  const keys = [];
  const pending = [];
  const state = learningState();
  const ui = {
    state,
    api: (path, method, body, headers) => {
      assert.equal(path, "/projects/project/evaluate");
      keys.push(headers["Idempotency-Key"]);
      return new Promise((resolve) => pending.push(resolve));
    },
    safely: () => {},
    watch: () => {},
    refresh: async () => {},
  };
  // Two activations before the first request returns share its key.
  const both = [
    learningAction("evaluate", null, ui),
    learningAction("evaluate", null, ui),
  ];
  pending.splice(0).forEach((resolve) => resolve({ id: "job" }));
  await Promise.all(both);
  assert.match(keys[0], /^[0-9a-f]{32}$/);
  assert.equal(keys[0], keys[1]);
  assert.equal(state.page, "activity");
  // A later comparison is a new attempt.
  const later = learningAction("evaluate", null, ui);
  pending.splice(0).forEach((resolve) => resolve({ id: "job" }));
  await later;
  assert.notEqual(keys[2], keys[0]);
});
