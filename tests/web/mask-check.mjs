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
import {
  agentAction,
  agentResults,
  maskQueue,
  generatedMasks,
} from "../../packages/server/src/monailabel/server/static/agents.js";
import {
  adviceSource,
  correctionNote,
  correctionSource,
  currentMask,
  endsReason,
  maskAdvice,
  maskCheck,
  noCheckerMessage,
} from "../../packages/server/src/monailabel/server/static/mask-check.js";
import {
  agentOutcome,
  checkNotice,
  jobName,
  sliceCorrected,
} from "../../packages/server/src/monailabel/server/static/ui.js";

const hostile = '<img src=x onerror="alert(1)">';
const sentence = "It did not change or approve this mask.";

function advice(verdict, extra = {}) {
  return {
    label_id: 1,
    index: 12,
    verdict,
    issues: [],
    note: "",
    reason: "",
    ...extra,
  };
}

function checkJob(id, status, checks, extra = {}) {
  return {
    id,
    kind: "mask_check",
    status,
    created_at: "2030-01-01T00:00:00Z",
    progress_message: "",
    request: {
      proposal_ids: ["proposal-a", "proposal-b"],
      plan: { model: "Checker <b>", slices: 6 },
    },
    result: {
      sent: {
        model: "Checker <b>",
        destination: "vision.test",
        cases: 2,
        slices: 6,
        images: 6,
      },
      planned: 6,
      answered: checks.reduce((n, c) => n + c.advice.length, 0),
      checks,
      skipped: [],
      ...extra,
    },
  };
}

function workState(jobs = [], drafts = []) {
  const assets = ["a", "b"].map((key) => ({
    id: `asset-${key}`,
    name: `Case ${key}`,
    kind: "volume3d",
    revision: 0,
    annotation_id: null,
  }));
  return {
    project: {
      id: "p",
      version: 3,
      labels: [
        { id: 0, name: "Background" },
        { id: 1, name: "Liver <i>" },
      ],
    },
    roles: ["annotator"],
    assets,
    drafts,
    models: [
      { id: "segmenter", name: "Segmenter" },
      { id: "vision", name: "Checker <b>" },
    ],
    agents: {
      generated: ["proposal-a", "proposal-b"],
      models: [],
      checkers: ["vision"],
    },
    viewerCapabilities: {},
    selectedMasks: new Set(["proposal-a"]),
    jobs: [
      {
        id: "batch",
        kind: "batch_annotate",
        status: "succeeded",
        request: { plan: {}, model_id: "segmenter", label_ids: [1] },
        result: {
          checks: ["a", "b"].map((key) => ({
            asset_id: `asset-${key}`,
            revision: 0,
            proposal_id: `proposal-${key}`,
            issues: [],
          })),
        },
      },
      ...jobs,
    ],
  };
}

const row = (key, items, planned = items.length, ends = []) => ({
  asset_id: `asset-${key}`,
  revision: 0,
  proposal_id: `proposal-${key}`,
  planned,
  advice: items,
  ends,
});
const unanswered = "The model did not answer.";

test("advice is shown with its mask, as text, with the sentence that it changed nothing", () => {
  const state = workState([
    checkJob("check", "succeeded", [
      row(
        "a",
        [
          advice("looks_right", { index: 4 }),
          advice("needs_correction", {
            issues: ["leak", "shifted", hostile],
            note: hostile,
          }),
          advice("cannot_tell", { index: 20, reason: unanswered }),
        ],
        3,
        [
          { label_id: 1, slices: [3, 4, 20, 21] },
          { label_id: 7, slices: [hostile, 2.5] },
        ],
      ),
    ]),
  ]);
  const html = maskQueue(state, generatedMasks(state));
  assert.ok(!html.includes("<img"), "a model's note never becomes markup");
  assert.ok(html.includes("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;"));
  assert.ok(html.includes("Advice from Checker &lt;b&gt;. " + sentence));
  assert.ok(!html.includes("Checker <b>"));
  assert.ok(
    html.includes("Liver &lt;i&gt; · K 12 · <strong>Needs correction</strong>"),
  );
  assert.ok(
    html.includes(
      "extends into what is next to the label, shifted from the label’s edge",
    ),
  );
  // A slice that the model did not answer is one to look at, never one that passed.
  assert.ok(
    html.includes(
      `Liver &lt;i&gt; · K 20 · <strong>Not judged, look at it</strong><small>${unanswered}</small>`,
    ),
  );
  assert.ok(
    html.includes(
      "Vision check · 1 needs correction · 1 not judged · 1 looks right",
    ),
  );
  // What needs correction comes first, then what was not judged, and the list is open.
  assert.ok(html.indexOf("Needs correction") < html.indexOf("Not judged"));
  assert.ok(html.indexOf("Not judged") < html.indexOf("Looks right"));
  assert.ok(html.includes("<details open>"));
  // The ends of each label are listed for the person, with the reason.
  assert.ok(
    html.includes(
      `<strong>Look at these yourself:</strong> Liver &lt;i&gt; · K 3, 4, 20, 21. ${endsReason}</p>`,
    ),
  );
  assert.ok(endsReason.includes("where this check is weakest"));
  // No number says how sure the model was.
  assert.ok(!/confiden|%/i.test(html.slice(html.indexOf("Vision check"))));
  assert.ok(html.includes('data-action="agent-check"'));
  assert.ok(html.includes("Check with a vision model"));
  // The mask that was not checked says nothing about a check.
  const other = html.slice(html.indexOf("Case b"));
  assert.ok(!other.includes("Advice from") && !other.includes("Vision check"));
  // Advice never selects a mask: only the person's own choice is checked.
  assert.equal(
    (html.match(/data-mask-selection="[^"]+"[^>]* checked/g) || []).length,
    1,
  );
});

test("an answer outside the contract is no judgement and no markup", () => {
  const state = workState();
  const html = maskAdvice(state, {
    job: checkJob("check", "succeeded", []),
    check: row("a", [advice('looks_right" onclick="x', { note: "fine" })]),
  });
  assert.ok(html.includes('class="advice-cannot_tell"'));
  assert.ok(html.includes("<strong>Not judged, look at it</strong>"));
  assert.ok(!html.includes("onclick") && !html.includes("looks right"));
  assert.ok(html.includes("Vision check · 1 not judged</summary>"));
  assert.ok(html.includes("<details open>"));
  // Advice that all looks right stays folded, and names no slices to look at.
  const fine = maskAdvice(state, {
    job: checkJob("check", "succeeded", []),
    check: row("a", [advice("looks_right")]),
  });
  assert.ok(fine.includes("<details>") && !fine.includes("Look at these"));
});

test("a stopped check says how many slices were sent and answered", () => {
  for (const [status, words] of [
    [
      "cancelled",
      "1 of 3 slices sent. The check was cancelled before the rest.",
    ],
    ["failed", "1 of 3 slices sent. The check stopped before the rest."],
    ["running", "1 of 3 slices sent so far."],
  ]) {
    const job = checkJob("check", status, [
      row("a", [advice("looks_right")], 3),
    ]);
    const html = maskAdvice(
      workState([job]),
      maskCheck(workState([job]), "proposal-a"),
    );
    assert.ok(html.includes(words), status);
    assert.ok(html.includes(sentence));
  }
  const cancelled = checkJob("check", "cancelled", [
    row("a", [advice("looks_right")], 3),
  ]);
  assert.equal(
    agentOutcome(cancelled),
    "1 of 6 slices answered · 0 need correction · 6 images sent to Checker <b>",
  );
  // Slices that were sent and not answered are counted as not judged.
  const silent = checkJob(
    "check",
    "succeeded",
    [
      row("a", [
        advice("looks_right"),
        advice("needs_correction"),
        advice("cannot_tell", { reason: unanswered }),
        advice("made up"),
      ]),
    ],
    { answered: 2 },
  );
  assert.equal(
    agentOutcome(silent),
    "2 of 6 slices answered · 1 needs correction · 2 not judged · 6 images sent to Checker <b>",
  );
  assert.equal(jobName("mask_check"), "Mask check");
});

test("the newest check that names a mask is the one shown", () => {
  const older = checkJob("old", "succeeded", [
    row("a", [advice("needs_correction")]),
  ]);
  const newer = checkJob("new", "succeeded", [
    row("a", [advice("looks_right")]),
  ]);
  let state = workState([older, newer]);
  assert.equal(maskCheck(state, "proposal-a").job.id, "new");
  assert.equal(maskCheck(state, "proposal-c"), null);
  // A check in progress replaces older advice, and claims nothing yet.
  const running = checkJob("run", "running", []);
  state = workState([older, running]);
  const waiting = maskAdvice(state, maskCheck(state, "proposal-a"));
  assert.ok(waiting.includes("Checker &lt;b&gt; is checking this mask."));
  assert.ok(
    !waiting.includes("Needs correction") && !waiting.includes(sentence),
  );
  const skipped = checkJob("skip", "succeeded", [], {
    skipped: [{ asset_id: "asset-a", proposal_id: "proposal-a" }],
  });
  state = workState([older, skipped]);
  assert.ok(
    maskAdvice(state, maskCheck(state, "proposal-a")).includes(
      "Not checked. The mask or its case changed before it was sent.",
    ),
  );
  const failed = checkJob("fail", "failed", [
    row("b", [advice("looks_right")]),
  ]);
  state = workState([failed]);
  assert.ok(
    maskAdvice(state, maskCheck(state, "proposal-a")).includes(
      "Not checked. The check stopped before this mask was answered.",
    ),
  );
  // A mask whose check stopped before any answer still names the ends of its labels.
  const early = checkJob("early", "cancelled", [
    row("a", [], 3, [{ label_id: 1, slices: [0, 1, 8, 9] }]),
  ]);
  state = workState([early]);
  const unheard = maskAdvice(state, maskCheck(state, "proposal-a"));
  assert.ok(unheard.includes("Not checked. The check was cancelled"));
  assert.ok(unheard.includes("Liver &lt;i&gt; · K 0, 1, 8, 9. " + endsReason));
});

test("a mask with saved edits shows no advice and cannot be chosen", async () => {
  const job = checkJob("check", "succeeded", [
    row("a", [advice("looks_right")]),
  ]);
  const state = workState(
    [job],
    [
      {
        id: "draft",
        mode: "annotation",
        proposal_id: "proposal-a",
        prepared: false,
      },
    ],
  );
  const html = maskQueue(state, generatedMasks(state));
  const first = html.slice(html.indexOf("Case a"), html.indexOf("Case b"));
  assert.ok(first.includes("Saved edits"));
  assert.ok(!first.includes("Advice from"));
  // Even if it were selected, a check asks only about the masks without edits.
  state.selectedMasks = new Set(["proposal-a", "proposal-b"]);
  const calls = [];
  const { ui, opened } = dialogFor(state, plan, calls);
  await agentAction("check", null, ui);
  await new Promise((resolve) => setTimeout(resolve));
  assert.equal(opened.title, "Check 1 mask with a vision model");
  assert.deepEqual(calls[0].body.proposal_ids, ["proposal-b"]);
});

test("the results of a check open as advice, with what was sent", () => {
  const state = workState();
  const job = checkJob("check", "failed", [
    row("a", [advice("needs_correction", { note: hostile })], 3),
  ]);
  job.error =
    "The vision model's service returned HTTP 500. 1 of 6 slices were answered before the check stopped.";
  let shown;
  assert.equal(
    agentResults(job, {
      state,
      modal: (title, html) => (shown = { title, html }),
    }),
    true,
  );
  assert.equal(shown.title, "Mask check");
  assert.ok(
    shown.html.includes(
      "6 images of 2 cases sent to Checker &lt;b&gt; at vision.test.",
    ),
  );
  assert.ok(shown.html.includes("1 of 6 slices answered."));
  assert.ok(
    shown.html.includes(
      "It did not change, accept, reject or submit any mask.",
    ),
  );
  assert.ok(
    shown.html.includes(
      "1 of 3 slices sent. The check stopped before the rest.",
    ),
  );
  assert.ok(!shown.html.includes("<img"));
});

function dialogFor(state, plan, calls) {
  const summary = { textContent: "", innerHTML: "", isConnected: true };
  const correction = {
    innerHTML: "",
    dataset: {},
    listeners: {},
    addEventListener(type, listener) {
      this.listeners[type] = listener;
    },
    querySelector: () => null,
  };
  const submit = { disabled: false, textContent: "" };
  const form = {
    elements: { model: { value: "vision" }, slices: { value: "few" } },
    listeners: {},
    querySelector: (selector) =>
      ({ ".agent-plan": summary, ".check-correction": correction })[selector] ||
      submit,
    addEventListener(type, listener) {
      this.listeners[type] = listener;
    },
  };
  globalThis.document = {
    querySelector: (selector) =>
      selector === "#action-form" ? form : { addEventListener() {} },
  };
  const opened = {};
  const ui = {
    state,
    api: async (path, method, body, headers) => {
      calls.push({ path, method, body, headers });
      if (path.endsWith("/preview")) {
        if (plan instanceof Error) throw plan;
        return {
          fingerprint: body.slices === "few" ? "f".repeat(64) : "e".repeat(64),
          ...(typeof plan === "function" ? plan(body) : plan),
        };
      }
      return { id: "job" };
    },
    modal: (title, html, run, label) =>
      Object.assign(opened, { title, html, run, label }),
    selectField: (label, name, options) =>
      `<label>${label}<select name="${name}">${options}</select></label>`,
    safely: (run) => run(),
    watch: (id) => calls.push({ watched: id }),
  };
  return { ui, form, summary, correction, submit, opened };
}

const plan = {
  cases: 1,
  slices: 3,
  images: 3,
  labels: ["Liver <i>"],
  model_id: "vision",
  model: "Checker <b>",
  destination: "vision.test",
  remote: true,
  empty: 0,
  correctors: [],
  no_corrector: "No local model here.",
  corrector_id: "",
  corrector: "",
  second: 0,
};

test("the dialog states what would be sent and sends only the confirmed plan", async () => {
  const calls = [];
  const state = workState();
  const { ui, form, summary, correction, submit, opened } = dialogFor(
    state,
    plan,
    calls,
  );
  await agentAction("check", null, ui);
  assert.equal(opened.title, "Check 1 mask with a vision model");
  assert.equal(opened.label, "Check masks");
  assert.ok(
    opened.html.includes(
      "It does not accept, reject or submit anything, and it changes a mask only if you ask for corrections below.",
    ),
  );
  assert.ok(
    opened.html.includes("A few per label") &&
      opened.html.includes("Every annotated slice"),
  );
  assert.ok(opened.html.includes("Checker &lt;b&gt;"));
  await new Promise((resolve) => setTimeout(resolve));
  assert.deepEqual(calls[0].body, {
    proposal_ids: ["proposal-a"],
    model_id: "vision",
    slices: "few",
  });
  assert.ok(summary.innerHTML.includes("1 case · 3 slices · 3 images"));
  assert.ok(
    summary.innerHTML.includes(
      "Each slice is sent as one image cropped around the label: the plain slice beside the same slice with the label’s outline.",
    ),
  );
  assert.ok(
    summary.innerHTML.includes("Sent to Checker &lt;b&gt; at vision.test"),
  );
  assert.ok(summary.innerHTML.includes("Liver &lt;i&gt;"));
  assert.ok(
    summary.innerHTML.includes(
      '<input type="checkbox" name="remote" required> I approve sending images to Checker &lt;b&gt;. Charges may apply.',
    ),
  );
  assert.equal(submit.disabled, false);
  // Without a local model the dialog says which one would be needed, and offers nothing.
  assert.equal(
    correction.innerHTML,
    '<p class="muted">No local model here.</p>',
  );
  assert.equal(submit.textContent, "Check masks");
  assert.ok(
    !summary.innerHTML.includes("up to") &&
      !summary.innerHTML.includes("correction-note"),
  );
  // Changing a setting takes a new preview; the old one can no longer be run.
  form.elements.slices.value = "every";
  form.listeners.input({ target: { name: "slices" } });
  assert.equal(submit.disabled, true);
  await new Promise((resolve) => setTimeout(resolve));
  await opened.run({ has: (name) => name === "remote" });
  const run = calls.find((call) =>
    call.path?.endsWith("/generated-masks/check"),
  );
  assert.deepEqual(run.body, {
    request: {
      proposal_ids: ["proposal-a"],
      model_id: "vision",
      slices: "every",
    },
    fingerprint: "e".repeat(64),
    allow_remote: true,
  });
  assert.ok(run.headers["Idempotency-Key"]);
  // The approval sent is the box the person ticked, and nothing else.
  await opened.run({ has: () => false });
  assert.equal(calls.at(-2).body.allow_remote, false);
  assert.deepEqual(calls.at(-1), { watched: "job" });
  // The person's selection is theirs: a check neither clears nor adds to it.
  assert.deepEqual([...state.selectedMasks], ["proposal-a"]);
});

test("nothing can be run without a model, a selection or a plan", async () => {
  const calls = [];
  const state = workState();
  state.agents.checkers = [];
  let { ui } = dialogFor(state, plan, calls);
  await assert.rejects(agentAction("check", null, ui), {
    message: noCheckerMessage,
  });
  state.agents.checkers = ["vision"];
  state.selectedMasks.clear();
  await assert.rejects(agentAction("check", null, ui), /Select the masks/);
  assert.equal(calls.length, 0);
  // A refused preview leaves its sentence and a disabled button.
  state.selectedMasks.add("proposal-a");
  const refused = new Error(
    "Saved edits are not checked. The check reads the generated mask.",
  );
  const dialog = dialogFor(state, refused, calls);
  await agentAction("check", null, dialog.ui);
  await new Promise((resolve) => setTimeout(resolve));
  assert.equal(dialog.summary.textContent, refused.message);
  assert.equal(dialog.submit.disabled, true);
  await assert.rejects(
    dialog.opened.run({ has: () => true }),
    /Wait for the updated preview/,
  );
  assert.ok(
    !calls.some((call) => call.path?.endsWith("/generated-masks/check")),
  );
  // An empty selection of masks has nothing to send and no approval to ask for.
  const empty = dialogFor(
    state,
    { ...plan, cases: 0, slices: 0, images: 0, labels: [], empty: 1 },
    calls,
  );
  await agentAction("check", null, empty.ui);
  await new Promise((resolve) => setTimeout(resolve));
  assert.ok(
    empty.summary.innerHTML.includes(
      "1 selected mask is empty. Nothing of it is sent.",
    ),
  );
  assert.ok(!empty.summary.innerHTML.includes('name="remote"'));
  assert.equal(empty.submit.disabled, true);
});

test("the sentence names the model that gave the advice", () => {
  assert.equal(adviceSource("Sol"), "Advice from Sol. " + sentence);
});

// A check that a person asked to correct what it flags. `kept` is whether the case got
// its corrected mask: a check that stopped in the middle of a case gave it none.
const drawn = (index, extra = {}) =>
  advice("needs_correction", {
    index,
    issues: ["leak"],
    correction: {
      outcome: "corrected",
      reason: "",
      box: [
        [1, 2],
        [3, 4],
      ],
    },
    ...extra,
  });
const taken = (index) =>
  advice("needs_correction", {
    index,
    issues: ["absent_here"],
    correction: { outcome: "removed", reason: "", box: null },
  });
const left = (index, reason) =>
  advice("needs_correction", {
    index,
    issues: ["shifted"],
    correction: { outcome: "kept", reason, box: null },
  });

function correctedJob(id, items, { from = "a", to = "corrected" } = {}) {
  const job = checkJob(
    id,
    "succeeded",
    [
      {
        ...row("a", items),
        proposal_id: `proposal-${from}`,
        ...(to
          ? {
              correction: {
                proposal_id: `proposal-${to}`,
                issues: [
                  {
                    label_id: 1,
                    findings: [{ text: "A gap between slices", index: 7 }],
                  },
                ],
              },
            }
          : {}),
      },
    ],
    { correction: { model_id: "local", model: "Drawer <u>" } },
  );
  job.request.plan.corrector = "Drawer <u>";
  job.result.sent.second = 2;
  job.result.sent.images = 8;
  return job;
}

test("a corrected mask says who drew its pixels and that nobody approved it", () => {
  assert.equal(
    correctionSource("Sol", "Drawer", { drawn: 2, removed: 1, kept: 1 }),
    "Advice from Sol. Where Sol flagged them, Drawer drew 2 slices of this mask again and the label was taken off 1 slice, and Sol passed each change in a second check. 1 flagged slice stays as generated. The other pixels are as the mask was generated. Nobody has approved this mask.",
  );
  assert.equal(
    correctionSource("Sol", "Drawer", { drawn: 1, removed: 0, kept: 0 }),
    "Advice from Sol. Where Sol flagged them, Drawer drew 1 slice of this mask again, and Sol passed each change in a second check. The other pixels are as the mask was generated. Nobody has approved this mask.",
  );
  assert.equal(
    correctionSource("Sol", "Drawer", { drawn: 0, removed: 2, kept: 3 }),
    "Advice from Sol. Where Sol flagged them, the label was taken off 2 slices, and Sol passed each change in a second check. 3 flagged slices stay as generated. The other pixels are as the mask was generated. Nobody has approved this mask.",
  );
  assert.equal(
    correctionNote("Sol", "Drawer"),
    "Drawer runs on this server. Where Sol flags a slice, Drawer draws the label again from the box around Sol’s corrected outline, and Sol looks at the result once more. A slice changes only if it passes that second look. A case with a changed slice gets a new generated mask in place of this one, for you to inspect and submit. The first and last slices of a label are never changed.",
  );
  const job = correctedJob("check", [
    drawn(5),
    drawn(6, { note: hostile }),
    taken(9),
    left(11, "The second check flagged the correction."),
    left(12, hostile),
    advice("looks_right", { index: 4 }),
  ]);
  const state = workState([job]);
  state.agents.generated = ["proposal-corrected", "proposal-b"];
  const found = maskCheck(state, "proposal-corrected");
  assert.equal(found.job.id, "check");
  const html = maskAdvice(state, found);
  assert.ok(
    html.includes(
      `<p class="advice-source">${[
        "Advice from Checker &lt;b&gt;. Where Checker &lt;b&gt; flagged them, Drawer &lt;u&gt; drew 2 slices of this mask again and the label was taken off 1 slice, and Checker &lt;b&gt; passed each change in a second check.",
        "2 flagged slices stay as generated.",
        "The other pixels are as the mask was generated. Nobody has approved this mask.",
      ].join(" ")}</p>`,
    ),
  );
  assert.ok(!html.includes(sentence));
  assert.ok(
    html.includes(
      "Vision check · 3 corrected · 2 need correction · 1 looks right</summary>",
    ),
  );
  assert.ok(
    html.includes(
      '<p class="advice-corrected">Liver &lt;i&gt; · K 5 · <strong>Corrected</strong> · was: extends into what is next to the label</p>',
    ),
  );
  assert.ok(
    html.includes(
      '<p class="advice-corrected">Liver &lt;i&gt; · K 9 · <strong>Label removed</strong> · was: label not present here</p>',
    ),
  );
  // A flagged slice that was tried and stays as generated says why, in known words only.
  assert.ok(
    html.includes(
      '<p class="advice-needs_correction">Liver &lt;i&gt; · K 11 · <strong>Needs correction</strong> · shifted from the label’s edge<small>Not corrected. The second check flagged the correction.</small></p>',
    ),
  );
  assert.ok(
    html.includes(
      "K 12 · <strong>Needs correction</strong> · shifted from the label’s edge<small>Not corrected. The correction was not kept.</small></p>",
    ),
  );
  assert.ok(!html.includes("<img"));
  // What still needs correction is listed before what was corrected.
  assert.ok(html.indexOf("K 11") < html.indexOf("K 5"));
  assert.ok(html.indexOf("K 5") < html.indexOf("Looks right"));
  assert.ok(html.includes("<details open>"));
  assert.equal(
    agentOutcome(job),
    "6 of 6 slices answered · 3 corrected by Drawer <u> · 2 need correction · 8 images sent to Checker <b>",
  );
  // The line shown when the check finishes never says that nothing changed.
  assert.equal(
    checkNotice(job),
    agentOutcome(job) +
      ". The advice is shown with each mask in My Work. 1 case has a corrected mask there, which nobody has approved.",
  );
  const two = correctedJob("two", [drawn(5)]);
  two.result.checks.push({
    ...two.result.checks[0],
    asset_id: "asset-b",
    proposal_id: "proposal-b",
    correction: { proposal_id: "proposal-other", issues: [] },
  });
  assert.ok(
    checkNotice(two).endsWith(
      "2 cases have a corrected mask there, which nobody has approved.",
    ),
  );
});

test("a slice counts as corrected only once its case has a corrected mask", () => {
  // The check stopped in the middle of the case: nothing of it was changed.
  const job = correctedJob("check", [drawn(5), taken(9)], { to: null });
  const state = workState([job]);
  const check = job.result.checks[0];
  assert.equal(sliceCorrected(check, check.advice[0]), false);
  assert.equal(sliceCorrected({ correction: {} }, check.advice[0]), false);
  assert.equal(
    sliceCorrected({ correction: { proposal_id: "x" } }, check.advice[0]),
    true,
  );
  assert.equal(
    sliceCorrected({ correction: { proposal_id: "x" } }, left(1, "")),
    false,
  );
  assert.equal(
    sliceCorrected({ correction: { proposal_id: "x" } }, advice("looks_right")),
    false,
  );
  const html = maskAdvice(state, maskCheck(state, "proposal-a"));
  assert.ok(html.includes("Advice from Checker &lt;b&gt;. " + sentence));
  assert.ok(html.includes("Vision check · 2 need correction</summary>"));
  assert.ok(!html.includes("Corrected") && !html.includes("Label removed"));
  assert.ok(
    html.includes("<small>Not corrected. The correction was not kept.</small>"),
  );
  assert.equal(
    agentOutcome(job),
    "2 of 6 slices answered · 2 need correction · 8 images sent to Checker <b>",
  );
  assert.equal(
    checkNotice(job),
    agentOutcome(job) +
      ". The advice is shown with each mask in My Work. It did not change or approve any mask.",
  );
  let shown;
  agentResults(job, { state, modal: (title, html) => (shown = html) });
  assert.ok(
    shown.includes(
      "<p>No correction by Drawer &lt;u&gt; was kept. Nothing was changed, accepted, rejected or submitted.</p>",
    ),
  );
  assert.ok(
    shown.includes(
      "8 images of 2 cases sent to Checker &lt;b&gt; at vision.test, 2 of them for the second check of a corrected slice.",
    ),
  );
});

test("a slice left for a person says why, in each of the server’s sentences", () => {
  const held =
    "It is one of the label's first or last slices once the absent ones are left out.";
  // The sentences are the server's, read from where it keeps them.
  const source = readFileSync(
    new URL(
      "../../packages/server/src/monailabel/server/mask_corrections.py",
      import.meta.url,
    ),
    "utf8",
  );
  const kept = source.slice(
    source.indexOf("# Why a flagged slice stays as it was."),
    source.indexOf("\n\n\ndef able("),
  );
  const reasons = [...kept.matchAll(/^[A-Z_]+ = "(.+)"$/gm)].map(
    ([, text]) => text,
  );
  assert.ok(reasons.length >= 13 && reasons.includes(held));
  const job = correctedJob("check", [
    drawn(5),
    ...reasons.map((reason, n) => left(20 + n, reason)),
  ]);
  // The first and last slices that are left once the absent ones are out are listed
  // with the ends as generated.
  job.result.checks[0].ends = [{ label_id: 1, slices: [2, 3, 5, 6, 16, 17] }];
  const state = workState([job]);
  const html = maskAdvice(state, maskCheck(state, "proposal-corrected"));
  for (const [n, reason] of reasons.entries())
    assert.ok(
      html.includes(
        `K ${20 + n} · <strong>Needs correction</strong> · shifted from the label’s edge<small>Not corrected. ${reason.replace("'", "&#39;")}</small></p>`,
      ),
      reason,
    );
  assert.ok(
    html.includes(
      "<small>Not corrected. It is one of the label&#39;s first or last slices once the absent ones are left out.</small>",
    ),
  );
  assert.ok(!html.includes("The correction was not kept."));
  assert.ok(
    html.includes(
      `<strong>Look at these yourself:</strong> Liver &lt;i&gt; · K 2, 3, 5, 6, 16, 17. ${endsReason}</p>`,
    ),
  );
  assert.ok(
    html.includes(
      `${reasons.length} flagged slices stay as generated. The other pixels are as the mask was generated.`,
    ),
  );
});

test("a corrected mask stands in My Work where the checked mask stood", () => {
  const first = correctedJob("first", [drawn(5)]);
  const second = correctedJob("second", [taken(9)], {
    from: "corrected",
    to: "again",
  });
  second.result.checks[0].correction.issues = [];
  const state = workState([first, second]);
  const generated = state.jobs[0].result.checks[0];
  assert.deepEqual(currentMask(state, generated), {
    ...generated,
    proposal_id: "proposal-again",
    issues: [],
  });
  // A mask that no check corrected is the mask that was generated.
  assert.equal(
    currentMask(state, state.jobs[0].result.checks[1]),
    state.jobs[0].result.checks[1],
  );
  // Corrections that name each other never keep the page busy.
  const loop = correctedJob("loop", [drawn(5)], {
    from: "again",
    to: "corrected",
  });
  const circular = workState([first, second, loop]);
  assert.ok(currentMask(circular, generated).proposal_id);
  // The server offers the corrected mask and no longer the one it was made from.
  state.agents.generated = ["proposal-again", "proposal-b"];
  state.selectedMasks = new Set(["proposal-again"]);
  const masks = generatedMasks(state);
  assert.deepEqual(
    masks.map((mask) => mask.check.proposal_id),
    ["proposal-again", "proposal-b"],
  );
  const html = maskQueue(state, masks);
  const row = html.slice(html.indexOf("Case a"), html.indexOf("Case b"));
  assert.ok(row.includes('data-open-mask="proposal-again"'));
  assert.ok(row.includes("No shape flags"));
  // The newest check that made the mask is the one whose advice is shown.
  assert.ok(row.includes("K 9 · <strong>Label removed</strong>"));
  assert.ok(!row.includes("K 5"));
  // After the first correction only, the mask carries that correction's shape flags.
  const once = workState([first]);
  once.agents.generated = ["proposal-corrected", "proposal-b"];
  const earlier = maskQueue(once, generatedMasks(once));
  assert.ok(earlier.includes("1 shape flag"));
  assert.ok(earlier.includes("Liver &lt;i&gt; · A gap between slices (K 7)"));
  assert.ok(earlier.includes('data-open-mask="proposal-corrected"'));
  // A mask the server no longer offers is not listed, corrected or not.
  once.agents.generated = ["proposal-a", "proposal-b"];
  assert.deepEqual(
    generatedMasks(once).map((mask) => mask.check.proposal_id),
    ["proposal-b"],
  );
});

test("a mask says how many shape flags were found, beyond the few that are listed", () => {
  const state = workState();
  const [many, one] = state.jobs[0].result.checks;
  const finding = (index) => ({ index, text: "Gap between annotated slices" });
  many.issues = [
    { label_id: 1, findings: [3, 4, 5, 6, 7].map(finding), count: 141 },
  ];
  // A result saved before the number found was kept has only its listed flags.
  one.issues = [{ label_id: 1, findings: [finding(2)] }];
  const html = maskQueue(state, generatedMasks(state));
  const first = html.slice(html.indexOf("Case a"), html.indexOf("Case b"));
  const second = html.slice(html.indexOf("Case b"));
  assert.ok(first.includes("<summary>141 shape flags</summary>"));
  assert.equal(first.split("Gap between annotated slices").length - 1, 5);
  assert.ok(first.includes("<p>and 136 more</p>"));
  assert.ok(second.includes("<summary>1 shape flag</summary>"));
  assert.ok(!second.includes("more</p>"));
});

test("the results of a correcting check say what was changed and what was not", () => {
  const job = correctedJob("check", [drawn(5)]);
  const state = workState([job]);
  let shown;
  agentResults(job, { state, modal: (title, html) => (shown = html) });
  assert.ok(
    shown.includes(
      "<p>Drawer &lt;u&gt; corrected flagged slices of 1 case. That case has a new generated mask under My Work, in place of the one that was checked. Nobody has approved it, and nothing was accepted, rejected or submitted.</p>",
    ),
  );
  assert.ok(!shown.includes("This is advice."));
  assert.ok(shown.includes("<strong>Corrected</strong>"));
  // Two corrected cases are each said to have one.
  const two = correctedJob("two", [drawn(5)]);
  const [first] = two.result.checks;
  two.result.checks.push({
    ...first,
    correction: { ...first.correction, proposal_id: "proposal-other" },
  });
  agentResults(two, { state, modal: (title, html) => (shown = html) });
  assert.ok(
    shown.includes(
      "corrected flagged slices of 2 cases. Each of those cases has a new generated mask under My Work,",
    ),
  );
  // A check without the correction says what it always said.
  const plain = checkJob("plain", "succeeded", [
    row("a", [advice("needs_correction")]),
  ]);
  agentResults(plain, { state, modal: (title, html) => (shown = html) });
  assert.ok(
    shown.includes(
      "<p>This is advice. It did not change, accept, reject or submit any mask.</p>",
    ),
  );
  assert.ok(!shown.includes("second check"));
});

const correcting = {
  ...plan,
  images: 5,
  second: 2,
  correctors: [{ model_id: "local", name: "Drawer <u>" }],
  no_corrector: "",
};

test("correcting is off until the person ticks it, and the preview says what it adds", async () => {
  const calls = [];
  const state = workState();
  // The server names the local model only in a plan that was asked to correct.
  const { ui, form, summary, correction, submit, opened } = dialogFor(
    state,
    (body) =>
      body.correct_with
        ? {
            ...correcting,
            corrector_id: body.correct_with,
            corrector: "Drawer <u>",
            fingerprint: "c".repeat(64),
          }
        : { ...correcting, images: 3, second: 0 },
    calls,
  );
  await agentAction("check", null, ui);
  await new Promise((resolve) => setTimeout(resolve));
  assert.equal(
    correction.innerHTML,
    '<label><input type="checkbox" name="correct"> Correct what it flags, with Drawer &lt;u&gt;<input type="hidden" name="corrector" value="local"></label>',
  );
  assert.ok(!correction.innerHTML.includes(" checked"));
  // Nothing about a correction is asked for or promised until the box is ticked.
  assert.deepEqual(calls[0].body, {
    proposal_ids: ["proposal-a"],
    model_id: "vision",
    slices: "few",
  });
  assert.equal(submit.textContent, "Check masks");
  assert.ok(summary.innerHTML.includes("1 case · 3 slices · 3 images"));
  assert.ok(
    !summary.innerHTML.includes("correction-note") &&
      !summary.innerHTML.includes("up to"),
  );
  form.elements.correct = { checked: true };
  form.elements.corrector = { value: "local" };
  correction.innerHTML = "kept";
  form.listeners.input({ target: { name: "correct" } });
  await new Promise((resolve) => setTimeout(resolve));
  assert.deepEqual(calls.at(-1).body, {
    proposal_ids: ["proposal-a"],
    model_id: "vision",
    slices: "few",
    correct_with: "local",
  });
  // The option is drawn once, so a new preview never unticks the person's choice.
  assert.equal(correction.innerHTML, "kept");
  assert.equal(submit.textContent, "Check and correct masks");
  assert.ok(
    summary.innerHTML.includes(
      "<strong>1 case · 3 slices · up to 5 images</strong>",
    ),
  );
  assert.ok(
    summary.innerHTML.includes(
      "A slice that Drawer &lt;u&gt; corrects is sent once more for its second check, so at most 5 images leave.",
    ),
  );
  assert.ok(
    summary.innerHTML.includes(
      `<p class="correction-note">${[
        "Drawer &lt;u&gt; runs on this server. Where Checker &lt;b&gt; flags a slice, Drawer &lt;u&gt; draws the label again from the box around Checker &lt;b&gt;’s corrected outline, and Checker &lt;b&gt; looks at the result once more.",
        "A slice changes only if it passes that second look.",
        "A case with a changed slice gets a new generated mask in place of this one, for you to inspect and submit.",
        "The first and last slices of a label are never changed.",
      ].join(" ")}</p>`,
    ),
  );
  await opened.run({ has: (name) => name === "remote" });
  assert.deepEqual(calls.at(-2).body, {
    request: {
      proposal_ids: ["proposal-a"],
      model_id: "vision",
      slices: "few",
      correct_with: "local",
    },
    fingerprint: "c".repeat(64),
    allow_remote: true,
  });
  // Unticking it asks again, and what was confirmed for a correction cannot be run.
  form.elements.correct.checked = false;
  await assert.rejects(
    opened.run({ has: () => true }),
    /Wait for the updated preview/,
  );
  assert.equal(
    calls.filter((call) => call.path?.endsWith("/generated-masks/check"))
      .length,
    1,
  );
});

test("several local models are offered as a choice", async () => {
  const calls = [];
  const { ui, correction } = dialogFor(
    workState(),
    {
      ...correcting,
      correctors: [
        { model_id: "one", name: "First" },
        { model_id: 'two"', name: hostile },
      ],
    },
    calls,
  );
  await agentAction("check", null, ui);
  await new Promise((resolve) => setTimeout(resolve));
  assert.equal(
    correction.innerHTML,
    '<label><input type="checkbox" name="correct"> Correct what it flags, with <select name="corrector" aria-label="Local model"><option value="one">First</option><option value="two&quot;">&lt;img src=x onerror=&quot;alert(1)&quot;&gt;</option></select></label>',
  );
  // A model that was trained several times is listed once, with its versions beside it.
  const state = workState();
  const tuned = (id, day) => ({
    id,
    name: "Lesion <b>",
    learner_id: "setup",
    created_at: `2026-12-${day}T09:00:00Z`,
    training_groups: ["g1", "g2"],
  });
  state.models.push(
    tuned("t1", 20),
    { id: "medsam", name: "MedSAM2" },
    tuned("t2", 24),
  );
  const versions = dialogFor(
    state,
    {
      ...correcting,
      correctors: [
        { model_id: "t1", name: "Lesion <b>" },
        { model_id: "medsam", name: "MedSAM2" },
        { model_id: "t2", name: "Lesion <b>" },
      ],
    },
    calls,
  );
  await agentAction("check", null, versions.ui);
  await new Promise((resolve) => setTimeout(resolve));
  // The newest version stands for the model until another is chosen.
  assert.equal(
    versions.correction.innerHTML,
    '<label><input type="checkbox" name="correct"> Correct what it flags, with <select data-model-picker="corrector" aria-label="Local model"><option value="t2" selected>Lesion &lt;b&gt;</option><option value="medsam" >MedSAM2</option></select><select name="corrector" aria-label="Version of Lesion &lt;b&gt;"><option value="t2" selected>v2 · 24 Dec 2026 · 2 groups</option><option value="t1" >v1 · 20 Dec 2026 · 2 groups</option></select></label>',
  );
  // A model without versions holds the field itself, and a tick is kept.
  versions.form.elements.correct = { checked: true };
  versions.correction.listeners.input({
    target: { dataset: { modelPicker: "corrector" }, value: "medsam" },
  });
  assert.equal(
    versions.correction.innerHTML,
    '<label><input type="checkbox" name="correct" checked> Correct what it flags, with <select data-model-picker="corrector" name="corrector" aria-label="Local model"><option value="t2" >Lesion &lt;b&gt;</option><option value="medsam" selected>MedSAM2</option></select></label>',
  );
  // Anything else that is typed in the dialog leaves the choice as it is.
  versions.correction.listeners.input({ target: { dataset: {}, value: "x" } });
  assert.match(versions.correction.innerHTML, /value="medsam" selected/);
  // A single local model is named, and its id is an attribute and nothing else.
  const single = dialogFor(
    workState(),
    { ...correcting, correctors: [{ model_id: 'one"', name: hostile }] },
    calls,
  );
  await agentAction("check", null, single.ui);
  await new Promise((resolve) => setTimeout(resolve));
  assert.equal(
    single.correction.innerHTML,
    '<label><input type="checkbox" name="correct"> Correct what it flags, with &lt;img src=x onerror=&quot;alert(1)&quot;&gt;<input type="hidden" name="corrector" value="one&quot;"></label>',
  );
});
