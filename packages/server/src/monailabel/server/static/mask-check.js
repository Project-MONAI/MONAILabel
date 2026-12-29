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

// A vision model's advice on generated masks. The advice is shown beside a mask and
// never selects, submits or decides anything. When a person asked for corrections, a
// local model's corrected mask is shown as what it is: pixels nobody has approved.
import {
  badge,
  escapeHTML as esc,
  jobFinished,
  jobName,
  modelTitle,
  sliceCorrected,
} from "./ui.js";
import { modelPicker } from "./model-library.js";
import { randomId } from "./random-id.js";

// A slice without a judgement is not a pass: it is listed as one to look at.
const verdicts = {
  needs_correction: "Needs correction",
  cannot_tell: "Not judged, look at it",
  looks_right: "Looks right",
};
const issues = {
  leak: "extends into what is next to the label",
  missing_part: "misses part of the label",
  shifted: "shifted from the label’s edge",
  not_annotated: "label visible but not annotated",
  absent_here: "label not present here",
  other: "other",
};
const order = Object.keys(verdicts);
export const endsReason =
  "The first and last slices of a label are where a generated mask is most often wrong and where this check is weakest.";
const count = (n, noun) => `${n} ${noun}${n === 1 ? "" : "s"}`;
const labelName = (state, id) =>
  state.project.labels.find((label) => label.id === Number(id))?.name ||
  "Former label";

export const noCheckerMessage =
  "No hosted vision model is set up. A manager can add one under Models → Add model → Use a hosted vision model.";
export const adviceSource = (model) =>
  `Advice from ${model}. It did not change or approve this mask.`;
// Who produced the pixels of a corrected mask. `drawn` slices were drawn again and the
// label was taken off `removed` slices; `kept` flagged slices stay as generated.
export function correctionSource(model, local, { drawn, removed, kept }) {
  const changes = [
    drawn ? `${local} drew ${count(drawn, "slice")} of this mask again` : "",
    removed ? `the label was taken off ${count(removed, "slice")}` : "",
  ]
    .filter(Boolean)
    .join(" and ");
  return `Advice from ${model}. Where ${model} flagged them, ${changes}, and ${model} passed each change in a second check.${kept ? ` ${count(kept, "flagged slice")} ${kept === 1 ? "stays" : "stay"} as generated.` : ""} The other pixels are as the mask was generated. Nobody has approved this mask.`;
}
export const correctionNote = (model, local) =>
  `${local} runs on this server. Where ${model} flags a slice, ${local} draws the label again from the box around ${model}’s corrected outline, and ${model} looks at the result once more. A slice changes only if it passes that second look. A case with a changed slice gets a new generated mask in place of this one, for you to inspect and submit. The first and last slices of a label are never changed.`;

// The mask that stands where a generated mask stood: a corrected mask takes its place,
// with its own shape flags. `check` is the entry of the run that generated the mask.
export function currentMask(state, check) {
  const corrected = state.jobs
    .filter((job) => job.kind === "mask_check")
    .flatMap((job) => job.result?.checks || [])
    .filter((item) => item.correction?.proposal_id);
  let current = check;
  // A corrected mask can be corrected again, never back into an earlier one.
  for (let step = 0; step <= corrected.length; step++) {
    const next = corrected.find(
      (item) => item.proposal_id === current.proposal_id,
    );
    if (!next) break;
    current = {
      ...current,
      proposal_id: next.correction.proposal_id,
      issues: next.correction.issues || [],
    };
  }
  return current;
}

// The newest check that names a mask, so older advice never hides behind a newer run.
// A corrected mask is named by the check that made it.
export function maskCheck(state, proposalId) {
  for (const job of [...state.jobs].reverse()) {
    if (job.kind !== "mask_check") continue;
    const check = (job.result?.checks || []).find(
      (item) =>
        item.proposal_id === proposalId ||
        item.correction?.proposal_id === proposalId,
    );
    const skipped = (job.result?.skipped || []).some(
      (item) => item.proposal_id === proposalId,
    );
    if (check || skipped || job.request?.proposal_ids?.includes(proposalId))
      return { job, check, skipped };
  }
  return null;
}

// Why a flagged slice was not corrected, in this application's words only.
const keptReasons = new Set([
  "The vision model drew no corrected outline.",
  "The vision model called the label absent and drew it.",
  "The corrected outline was too small to prompt from.",
  "The local model drew nothing in the box.",
  "The correction overlapped another label.",
  "The local model failed. See the server log.",
  "The second check flagged the correction.",
  "The second check saw the label on the slice it was taken off.",
  "The second check gave no judgement.",
  "The second check was not answered.",
  "It is one of the label's first or last slices once the absent ones are left out.",
  "The check stopped before this case was finished.",
  "The mask or its case changed while it was corrected.",
]);

function slices(state, check) {
  return [...(check?.advice || [])]
    .sort(
      (a, b) =>
        order.indexOf(a.verdict) - order.indexOf(b.verdict) ||
        Number(sliceCorrected(check, a)) - Number(sliceCorrected(check, b)) ||
        a.label_id - b.label_id ||
        (a.index ?? 0) - (b.index ?? 0),
    )
    .map((item) => {
      const named = (item.issues || [])
        .map((issue) => issues[issue])
        .filter(Boolean)
        .join(", ");
      // The note is the model's own text and the reason is this application's.
      const detail = item.note || item.reason;
      // Only a known verdict becomes a class or a judgement; anything else is no judgement.
      const verdict = order.includes(item.verdict)
        ? item.verdict
        : "cannot_tell";
      const corrected = sliceCorrected(check, item);
      const heading = corrected
        ? item.correction.outcome === "removed"
          ? "Label removed"
          : "Corrected"
        : verdicts[verdict];
      // A slice that a correction was tried on and that stays as it was says why.
      const tried = item.correction && !corrected;
      const why = keptReasons.has(item.correction?.reason)
        ? item.correction.reason
        : "The correction was not kept.";
      return `<p class="advice-${corrected ? "corrected" : verdict}">${esc(labelName(state, item.label_id))}${item.index == null ? "" : ` · K ${Number(item.index)}`} · <strong>${heading}</strong>${named ? ` · ${corrected ? "was: " : ""}${esc(named)}` : ""}${detail ? `<small>${esc(detail)}</small>` : ""}${tried ? `<small>Not corrected. ${esc(why)}</small>` : ""}</p>`;
    })
    .join("");
}

// The slices at the ends of each label, listed whether or not the model saw them.
function ends(state, check) {
  const listed = (check?.ends || [])
    .map((item) => [
      labelName(state, item.label_id),
      (item.slices || []).map(Number).filter(Number.isInteger),
    ])
    .filter(([, indexes]) => indexes.length)
    .map(([name, indexes]) => `${esc(name)} · K ${indexes.join(", ")}`);
  return listed.length
    ? `<p class="advice-ends"><strong>Look at these yourself:</strong> ${listed.join("; ")}. ${endsReason}</p>`
    : "";
}

// What one check says about one mask. `found` is the result of maskCheck.
export function maskAdvice(state, found) {
  if (!found) return "";
  const { job, check, skipped } = found;
  const model = job.request?.plan?.model || "a vision model";
  const local = job.request?.plan?.corrector || "a local model";
  const advice = check?.advice || [];
  const changed = advice.filter((item) => sliceCorrected(check, item));
  const removed = changed.filter(
    (item) => item.correction.outcome === "removed",
  ).length;
  const source = `<p class="advice-source">${esc(
    changed.length
      ? correctionSource(model, local, {
          drawn: changed.length - removed,
          removed,
          kept: advice.filter(
            (item) => item.correction && !sliceCorrected(check, item),
          ).length,
        })
      : adviceSource(model),
  )}</p>`;
  const planned = check?.planned ?? 0;
  if (!advice.length) {
    const status = !jobFinished(job)
      ? `${esc(model)} is checking this mask.`
      : skipped
        ? "Not checked. The mask or its case changed before it was sent."
        : `Not checked. The check ${job.status === "cancelled" ? "was cancelled" : "stopped"} before this mask was answered.`;
    return `<div class="mask-advice"><p>${status}</p>${ends(state, check)}</div>`;
  }
  const open = advice.filter((item) => !sliceCorrected(check, item));
  const totals = [
    changed.length ? `${changed.length} corrected` : "",
    ...order
      .map((verdict) => [
        verdict,
        open.filter(
          (item) =>
            (order.includes(item.verdict) ? item.verdict : "cannot_tell") ===
            verdict,
        ).length,
      ])
      .filter(([, n]) => n)
      .map(
        ([verdict, n]) =>
          `${n} ${
            {
              needs_correction:
                n === 1 ? "needs correction" : "need correction",
              cannot_tell: "not judged",
              looks_right: n === 1 ? "looks right" : "look right",
            }[verdict]
          }`,
      ),
  ].filter(Boolean);
  const partial =
    advice.length < planned
      ? `<p class="advice-partial">${advice.length} of ${count(planned, "slice")} sent${jobFinished(job) ? `. The check ${job.status === "cancelled" ? "was cancelled" : "stopped"} before the rest.` : " so far."}</p>`
      : "";
  return `<div class="mask-advice"><details${advice.some((item) => item.verdict !== "looks_right") ? " open" : ""}><summary>Vision check · ${totals.join(" · ")}</summary>${slices(state, check)}</details>${partial}${ends(state, check)}${source}</div>`;
}

export function checkResults(job, { state, modal }) {
  const result = job.result || {};
  const name = (id) =>
    state.assets.find((asset) => asset.id === id)?.name || "Removed sample";
  const rows = (result.checks || [])
    .map(
      (check) =>
        `<div class="agent-result"><div><h3>${esc(name(check.asset_id))}</h3>${maskAdvice(state, { job, check })}</div></div>`,
    )
    .join("");
  const skipped = (result.skipped || [])
    .map(
      (item) =>
        `<p>${esc(name(item.asset_id))} · Not checked. The mask or its case changed before it was sent.</p>`,
    )
    .join("");
  const sent = result.sent;
  const local = result.correction?.model;
  const kept = (result.checks || []).filter(
    (check) => check.correction?.proposal_id,
  ).length;
  // A check that corrected a mask says so; any other check is advice and nothing else.
  const outcome = !local
    ? "This is advice. It did not change, accept, reject or submit any mask."
    : kept
      ? `${local} corrected flagged slices of ${count(kept, "case")}. ${kept === 1 ? "That case" : "Each of those cases"} has a new generated mask under My Work, in place of the one that was checked. Nobody has approved it, and nothing was accepted, rejected or submitted.`
      : `No correction by ${local} was kept. Nothing was changed, accepted, rejected or submitted.`;
  modal(
    jobName(job.kind),
    `<p>${badge(job.status)} ${esc(job.error || job.progress_message || "")}</p>
    ${sent ? `<p>${count(sent.images, "image")} of ${count(sent.cases, "case")} sent to ${esc(sent.model)} at ${esc(sent.destination)}${sent.second ? `, ${sent.second} of them for the second check of a corrected slice` : ""}. ${result.answered || 0} of ${count(result.planned || 0, "slice")} answered.</p>` : ""}
    <p>${esc(outcome)}</p>
    ${rows}${skipped}`,
    async () => true,
    "Close",
  );
  return true;
}

// `rows` are the selected generated masks as the page lists them.
export function checkMasks(ui, rows) {
  const { state, api, modal, selectField, safely, watch } = ui;
  const project = state.project.id;
  const base = `/projects/${project}/generated-masks/check`;
  const checkers = (state.agents?.checkers || []).map((id) => [
    id,
    modelTitle(state.models, id),
  ]);
  if (!checkers.length) throw new Error(noCheckerMessage);
  if (!rows.length)
    throw new Error("Select the masks you want a vision model to check.");
  if (rows.length > 100) throw new Error("Select up to 100 masks at a time.");
  const option = ([id, name]) =>
    `<option value="${esc(id)}">${esc(name)}</option>`;
  const key = randomId();
  let pending,
    sequence = 0;
  modal(
    `Check ${count(rows.length, "mask")} with a vision model`,
    `<p class="muted">A vision model looks at slices of the selected masks and gives advice for each one. It does not accept, reject or submit anything, and it changes a mask only if you ask for corrections below.</p>` +
      selectField("Vision model", "model", checkers.map(option).join("")) +
      selectField(
        "Slices to check",
        "slices",
        [
          ["few", "A few per label"],
          ["every", "Every annotated slice"],
        ]
          .map(option)
          .join(""),
      ) +
      '<div class="check-correction"></div>' +
      '<section class="agent-plan" role="status"></section>',
    async (f) => {
      const snapshot = await pending;
      if (
        !snapshot ||
        snapshot.sequence !== sequence ||
        JSON.stringify(read()) !== JSON.stringify(snapshot.request)
      )
        throw new Error("Wait for the updated preview before running.");
      const job = await api(
        base,
        "POST",
        {
          request: snapshot.request,
          fingerprint: snapshot.plan.fingerprint,
          allow_remote: f.has("remote"),
        },
        { "Idempotency-Key": key },
      );
      state.page = "work";
      safely(() => watch(job.id, project));
    },
    "Check masks",
  );
  const form = document.querySelector("#action-form"),
    summary = form.querySelector(".agent-plan"),
    correction = form.querySelector(".check-correction"),
    submit = form.querySelector('button[type="submit"]');
  const read = () => ({
    proposal_ids: rows.map((row) => row.check.proposal_id),
    model_id: form.elements.model.value,
    slices: form.elements.slices.value,
    // Off unless the person ticks it: a check then changes nothing.
    ...(form.elements.correct?.checked
      ? { correct_with: form.elements.corrector.value }
      : {}),
  });
  // The local models that could correct these masks do not change while the dialog is
  // open, so the option is drawn once, from the first preview.
  function offer(plan) {
    if (correction.dataset.offered) return;
    correction.dataset.offered = "yes";
    const locals = plan.correctors || [];
    if (!locals.length) {
      correction.innerHTML = `<p class="muted">${esc(plan.no_corrector || "")}</p>`;
      return;
    }
    // A local model is listed once and its version beside it, the newest until another
    // is chosen: the versions of one model have one name.
    const known = locals
      .map((local) => state.models.find((m) => m.id === local.model_id))
      .filter(Boolean);
    const menus = (chosen) => {
      if (known.length !== locals.length)
        return `<select name="corrector" aria-label="Local model">${locals.map((local) => option([local.model_id, local.name])).join("")}</select>`;
      const picker = modelPicker(
        state,
        known,
        chosen,
        "corrector",
        "Local model",
      );
      return picker.model + picker.version;
    };
    const draw = (chosen, ticked) => {
      const choice =
        locals.length === 1
          ? `${esc(locals[0].name)}<input type="hidden" name="corrector" value="${esc(locals[0].model_id)}">`
          : menus(chosen);
      correction.innerHTML = `<label><input type="checkbox" name="correct"${ticked ? " checked" : ""}> Correct what it flags, with ${choice}</label>`;
    };
    draw();
    // Another model has other versions. They are drawn before the preview reads them.
    correction.addEventListener("input", (event) => {
      if (!event.target.dataset?.modelPicker) return;
      draw(event.target.value, form.elements.correct?.checked);
      correction.querySelector("[data-model-picker]")?.focus();
    });
  }
  async function preview() {
    const ticket = ++sequence;
    submit.disabled = true;
    summary.textContent = "Counting the slices…";
    try {
      const request = read();
      const plan = await api(base + "/preview", "POST", request);
      if (ticket !== sequence || !summary.isConnected) return;
      offer(plan);
      const local = plan.corrector;
      summary.innerHTML = `<strong>${count(plan.cases, "case")} · ${count(plan.slices, "slice")} · ${local ? "up to " : ""}${count(plan.images, "image")}</strong>
        <p>Each slice is sent as one image cropped around the label: the plain slice beside the same slice with the label’s outline.${local ? ` A slice that ${esc(local)} corrects is sent once more for its second check, so at most ${count(plan.images, "image")} leave.` : ""}</p>
        <p>Sent to ${esc(plan.model)} at ${esc(plan.destination)}${plan.labels.length ? `, with the name and guide note of each label: ${esc(plan.labels.join(", "))}` : ""}.</p>
        ${local ? `<p class="correction-note">${esc(correctionNote(plan.model, local))}</p>` : ""}
        ${plan.empty ? `<p>${count(plan.empty, "selected mask")} ${plan.empty === 1 ? "is" : "are"} empty. Nothing of ${plan.empty === 1 ? "it" : "them"} is sent.</p>` : ""}
        ${plan.remote && plan.slices ? `<label class="warning"><input type="checkbox" name="remote" required> I approve sending images to ${esc(plan.model)}. Charges may apply.</label>` : ""}`;
      submit.textContent = local ? "Check and correct masks" : "Check masks";
      submit.disabled = !plan.slices;
      return { request, plan, sequence: ticket };
    } catch (error) {
      if (ticket === sequence) summary.textContent = error.message;
    }
  }
  const listener = new AbortController();
  document
    .querySelector("#dialog")
    .addEventListener("close", () => listener.abort(), { once: true });
  form.addEventListener(
    "input",
    (event) => {
      if (summary.isConnected && event.target.name !== "remote")
        pending = preview();
    },
    { signal: listener.signal },
  );
  pending = preview();
}
