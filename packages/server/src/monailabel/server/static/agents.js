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

import {
  button,
  badge,
  agentOutcome,
  jobName,
  jobFinished,
  modelTitle,
  targetNames,
  escapeHTML as esc,
} from "./ui.js";
import { viewerButtons } from "./workspace-lists.js";
import { randomId } from "./random-id.js";

const names = {
  rank: "Rank cases",
  prepare: "Generate masks",
  compare: "Second read",
};
const methods = {
  representative: [
    "Representative + diverse",
    "Use local image features to find typical cases and reduce redundancy. No model calls.",
  ],
  cold_start: [
    "Cold start",
    "Balance typical appearance with image detail. Uses a local reconstruction proxy.",
  ],
  hybrid: [
    "Disagreement + diversity",
    "Combine disagreement on structures with differences in image appearance.",
  ],
  target: [
    "Structure disagreement",
    "Find the largest Dice disagreement on any selected structure.",
  ],
  cost: [
    "Effort-aware selection",
    "Weight disagreement and diversity by the correction times of similar sized cases.",
  ],
  entropy: [
    "Regional entropy",
    "Balance peak uncertainty by structure with a trained MONAI U-Net.",
  ],
  disagreement: [
    "Whole-image disagreement",
    "Measure how often the predicted labels differ across the full image.",
  ],
  random: [
    "Random",
    "Reproducible sampling with a fixed seed, one case per patient or slide.",
  ],
};
const pairs = ["hybrid", "target", "cost", "disagreement"];
const options = (values, chosen) =>
  values
    .map(
      ([id, name]) =>
        `<option value="${esc(id)}" ${String(id) === String(chosen) ? "selected" : ""}>${esc(name)}</option>`,
    )
    .join("");
const byId = (state, id) => state.assets.find((a) => a.id === id);
const structure = (state, id) =>
  state.project.labels.find((l) => l.id === Number(id))?.name ||
  "Former structure";
const learners = (state) =>
  state.learners.filter((l) => !l.archived).map((l) => [l.id, l.name]);
const quantity = (n, s) => `${n} ${s}${n === 1 ? "" : "s"}`;
const formEl = () => document.querySelector("#action-form");
const submitButton = () => formEl().querySelector('button[type="submit"]');
const displayExclusions = (plan) =>
  Object.entries(plan.excluded)
    .map(([label, n]) => `${esc(label)} (${n})`)
    .join(" · ");

export function canPredict(state, ids) {
  if (!ids?.length || !state.agents?.models.length) return false;
  const eligible = new Set(ids);
  const kinds = new Set(state.agents.models.flatMap((model) => model.kinds));
  return state.assets.some(
    (asset) => eligible.has(asset.id) && kinds.has(asset.kind),
  );
}

export function rankedCases(state, job) {
  const allowed = new Set(state.agents?.available || []);
  // Keep the original ranks when earlier picks are no longer available.
  return (job?.result?.items || [])
    .map((item, index) => ({ ...item, rank: index + 1 }))
    .filter(
      (item) =>
        allowed.has(item.asset_id) &&
        byId(state, item.asset_id)?.revision === item.revision,
    );
}

export function rankingGuide(strategy, hasDiversity, filtered) {
  const [name, purpose] = methods[strategy] || ["Case selection", ""];
  const explanation =
    strategy === "representative"
      ? "The first case is the most typical. Each later pick balances typical appearance with variety."
      : purpose;
  return `<details class="ranking-guide">
    <summary><span>${esc(name)}</span> <strong>Why this order?</strong></summary>
    <p>Follow the list from the top. ${esc(explanation)}${filtered ? " Unavailable cases are hidden. The remaining cases keep their original ranks." : ""}</p>
    ${hasDiversity ? "<p>Higher diversity means less visual similarity to the closest earlier pick. Rank 1 has no earlier case to compare with.</p>" : ""}
  </details>`;
}

export function rankedReason(item) {
  const hints = [];
  if (item.slice_index != null)
    hints.push(`Source K ${item.slice_index} (zero-based)`);
  if (item.estimated_seconds)
    hints.push(`Estimated ${Math.ceil(item.estimated_seconds / 60)} min`);
  return `${esc(item.reason === "random" ? "Random sample" : item.reason)}${hints.length ? `<small>${hints.join(" · ")}</small>` : ""}`;
}

export const diversityHint = (item) =>
  item.diversity == null
    ? ""
    : `<small class="rank-diversity">Diversity ${Number(item.diversity).toFixed(3)}</small>`;

export function agentHistory(state, work = false, showingMasks = false) {
  const seen = new Set();
  const jobs = [...state.jobs].reverse().filter((job) => {
    if (
      !["select", "second_read", "batch_annotate"].includes(job.kind) ||
      !job.request?.plan ||
      seen.has(job.kind) ||
      (work && job.kind === "select") ||
      (showingMasks &&
        job.kind === "batch_annotate" &&
        job.status === "succeeded")
    )
      return false;
    if (!state.agents && job.kind === "select") return false;
    seen.add(job.kind);
    return true;
  });
  if (!jobs.length) return "";
  return `<section class="card agent-history"><h2>Recent agent runs</h2>${jobs.map((j) => `<div class="agent-result"><div><h3>${esc(jobName(j.kind))} ${badge(j.status)}</h3><p>${esc(agentOutcome(j))} · ${esc(new Date(j.created_at).toLocaleString())}</p></div>${button(jobFinished(j) ? "View results" : "View progress", "agent-results", j.id)}</div>`).join("")}</section>`;
}

function inspectProposal(state, check) {
  const flags = check.issues.flatMap((item) =>
    item.findings.map(
      (f) =>
        `${esc(structure(state, item.label_id))} · ${esc(f.text)}${f.index == null ? "" : ` (K ${f.index})`}`,
    ),
  );
  return flags.length
    ? `<details class="mask-flags"><summary>${quantity(flags.length, "shape flag")}</summary>${flags.map((f) => `<p>${f}</p>`).join("")}</details>`
    : "<p>No shape flags</p>";
}
export function generatedMasks(state) {
  const available = new Set(state.agents?.generated || []);
  if (!available.size) return [];
  const assets = new Map(state.assets.map((asset) => [asset.id, asset]));
  const copies = new Map(
    state.drafts
      .filter((d) => d.mode === "annotation" && d.proposal_id)
      .map((d) => [d.proposal_id, d]),
  );
  const masks = [];
  for (const job of [...state.jobs].reverse()) {
    // The jobs response can predate the eligibility response by a few cases.
    if (
      job.kind !== "batch_annotate" ||
      !job.request?.plan ||
      !jobFinished(job)
    )
      continue;
    for (const check of job.result?.checks || []) {
      const asset = assets.get(check.asset_id);
      if (
        !available.delete(check.proposal_id) ||
        !asset ||
        asset.annotation_id ||
        asset.revision !== check.revision
      )
        continue;
      const copy = copies.get(check.proposal_id);
      const edited = Boolean(copy && !copy.prepared);
      masks.push({ asset, check, job, copy, edited });
    }
  }
  return masks;
}

const nextSteps =
  "These masks haven’t been submitted. Open one to inspect or edit it, or select unchanged masks below.";

function openMask(state, { asset, check, copy }) {
  return `<div class="mask-viewers" data-work-mode="annotate" ${copy ? "" : `data-open-mask="${esc(check.proposal_id)}"`}>${viewerButtons(state, asset)}${copy && !copy.prepared ? button("More options", "work-options", copy.id) : ""}</div>`;
}

export function maskQueue(state, masks) {
  if (!masks.length) return "";
  const choices = masks.filter((m) => !m.edited);
  const count = choices.filter((m) =>
    state.selectedMasks.has(m.check.proposal_id),
  ).length;
  return `<section class="card generated-masks" aria-labelledby="mask-title">
    <h2 id="mask-title">Generated masks <span>${masks.length}</span></h2>
    <p class="muted">${nextSteps}</p>
    ${
      choices.length
        ? `<div class="mask-toolbar">
      <label><input id="select-masks" type="checkbox" ${count === choices.length ? "checked" : ""}> ${count ? `${count} selected` : "Select all"}</label>
      <button type="button" data-action="agent-send" class="primary" ${!count ? "disabled" : ""}>Send to pending review</button>
    </div>`
        : ""
    }
    ${masks
      .map((row) => {
        const { asset, job, check, edited } = row;
        return `<div class="mask-row">
        <input type="checkbox" data-mask-selection="${esc(check.proposal_id)}" aria-label="Select ${esc(asset.name)}" ${edited ? 'disabled title="Submit edited masks from the viewer"' : state.selectedMasks.has(check.proposal_id) ? "checked" : ""}>
        <div>
          <h3>${esc(asset.name)}</h3>
          <p>${esc(modelTitle(state.models, job.request.model_id))} · ${esc(targetNames(state.project, job.request.label_ids))}</p>
          ${edited ? '<p class="saved-edits">Saved edits · Restore in the viewer to submit</p>' : inspectProposal(state, check)}
        </div>
        ${openMask(state, row)}
      </div>`;
      })
      .join("")}
  </section>`;
}

function sendMasks({ state, api, modal }) {
  const rows = generatedMasks(state).filter(
    ({ check, edited }) =>
      !edited && state.selectedMasks.has(check.proposal_id),
  );
  if (!rows.length || rows.length !== state.selectedMasks.size)
    throw new Error("The available masks have changed. Check your selection.");
  if (rows.length > 100) throw new Error("Select up to 100 masks at a time.");
  const project = state.project;
  const targets = rows.map(({ check, copy }) => ({
    proposal_id: check.proposal_id,
    draft_id: copy?.id || null,
  }));
  return modal(
    `Send ${quantity(rows.length, "mask")} to pending review?`,
    `<p>Each selected model mask will become a pending annotation. Reviewers still need to check it and record a decision.</p>
    <div class="mask-confirmation">${rows
      .map(
        ({ asset, job, check }) =>
          `<div><strong>${esc(asset.name)}</strong><p>${esc(modelTitle(state.models, job.request.model_id))} · ${esc(targetNames(project, job.request.label_ids))}</p>${inspectProposal(state, check)}</div>`,
      )
      .join("")}</div>`,
    async () => {
      await api(`/projects/${project.id}/generated-masks/review`, "POST", {
        project_version: project.version,
        targets,
      });
      state.selectedMasks.clear();
      state.page = "review";
      state.reviewFilter = "pending";
      state.searches.review = "";
      state.pages.review = 1;
      return () => window.scrollTo(0, 0);
    },
    "Send to pending review",
  );
}

export function agentResults(job, { state, modal }) {
  if (!job.request?.plan) return false;
  const prepare = job.kind === "batch_annotate",
    compare = job.kind === "second_read";
  const result = job.result || {};
  const current = new Map(
    prepare
      ? generatedMasks(state).map((mask) => [mask.check.proposal_id, mask])
      : [],
  );
  const items = (prepare ? result.checks : result.items) || [];
  const canEdit = state.roles.some((r) => r === "manager" || r === "annotator");
  const rows = items
    .map((r) => {
      const a = byId(state, r.asset_id);
      let actions = "Case unavailable";
      if (a && a.revision === r.revision) {
        if (prepare && canEdit)
          actions = current.has(r.proposal_id)
            ? openMask(state, current.get(r.proposal_id))
            : "Mask unavailable";
        else if (compare || canEdit) actions = viewerButtons(state, a);
        else actions = "Awaiting annotation";
      } else if (a) actions = "Revision changed";
      return `<div class="agent-result" data-work-mode="${compare ? "review" : "annotate"}"><div><h3>${esc(a?.name || "Removed sample")}</h3>${prepare ? inspectProposal(state, r) : rankedReason(r) + diversityHint(r)}</div>${actions}</div>`;
    })
    .join("");
  modal(
    jobName(job.kind),
    `<p>${badge(job.status)} ${esc(job.error || job.progress_message || "")}</p>
 ${compare ? "<p>These differences are review prompts. Both masks can be wrong.</p>" : prepare ? "<p>Open a mask here or select masks in My Work to send them to pending review.</p>" : "<p>Open My Work for current availability and assignment.</p>"}
 ${rows}${(result.failed || []).map((f) => `<p>${esc(f.name)} · ${esc(f.error)}</p>`).join("")}`,
    async () => true,
    "Close",
  );
  return true;
}

function planning(ui, task, params = {}, ids = []) {
  const { state, modal, api, field, selectField, safely, watch } = ui,
    info = state.agents,
    project = state.project.id;
  const base = `/projects/${project}/agents`;
  const rank = task === "rank";
  const models = info.models
    .map((m) => ({
      ...m,
      name: modelTitle(state.models, m.model_id),
    }))
    .sort((a, b) => Number(a.remote) - Number(b.remote));
  const pool = new Set(
    ids.length
      ? ids
      : task === "compare"
        ? info.submitted
        : task === "prepare"
          ? info.preparable
          : info.available,
  );
  const dimensions = new Set(
    state.assets.filter((a) => pool.has(a.id)).map((a) => a.kind),
  );
  if (!pool.size) throw new Error("There are no eligible cases for this task.");
  const planKey = randomId();
  let pending,
    sequence = 0;
  const methodChoices = Object.keys(methods).map((k) => [k, methods[k][0]]);
  const setups = learners(state);
  modal(
    names[task],
    (rank
      ? selectField(
          "Selection method",
          "strategy",
          options(methodChoices, params.strategy),
        )
      : "") +
      `<p class="muted" data-purpose></p>` +
      (dimensions.size > 1 && !ids.length
        ? selectField(
            "Samples",
            "kind",
            options([
              ["", "All supported samples"],
              ["volume3d", "Volumes"],
              ["image2d", "2D images"],
            ]),
          )
        : "") +
      "<div data-models></div><div data-structures></div>" +
      (setups.length
        ? selectField(
            "Exclude validation groups",
            "learner",
            options(
              [["", "Independent evaluation sets only"], ...setups],
              setups.length === 1 ? setups[0][0] : "",
            ),
          )
        : "") +
      (ids.length
        ? `<p>${ids.length} ranked cases selected</p>`
        : field(
            rank ? "Cases to return" : "Cases to process",
            "limit",
            "number",
            `required value="${Math.min(100, params.limit || 5, pool.size)}" min="1" max="100"`,
          )) +
      '<section class="agent-plan" role="status"></section>',
    async (f) => {
      const snapshot = await pending;
      if (
        !snapshot ||
        snapshot.sequence !== sequence ||
        JSON.stringify(read()) !== JSON.stringify(snapshot.request)
      )
        throw new Error("Wait for the updated preview before running.");
      if (!snapshot.plan.limit)
        throw new Error("No eligible cases match these settings.");
      const job = await api(
        base + "/run",
        "POST",
        {
          request: snapshot.request,
          fingerprint: snapshot.plan.fingerprint,
          allow_remote: f.has("remote"),
        },
        { "Idempotency-Key": planKey },
      );
      state.page = task === "compare" ? "activity" : "work";
      safely(() => watch(job.id, project));
      if (task !== "compare") return () => window.scrollTo(0, 0);
    },
    names[task],
  );
  const form = formEl(),
    controls = form.elements,
    summary = form.querySelector(".agent-plan"),
    submit = submitButton();
  const strategy = () => controls.strategy?.value || "random";
  const compatible = () =>
    models.filter(
      (m) =>
        m.kinds.some((k) =>
          controls.kind?.value ? k === controls.kind.value : dimensions.has(k),
        ) &&
        (strategy() !== "entropy" || m.entropy),
    );
  function refreshModels() {
    form.querySelector("[data-purpose]").textContent = rank
      ? methods[strategy()][1]
      : task === "compare"
        ? "Compare a prediction with a submitted annotation. No decision is changed."
        : "Generate one mask per case and check its shape. The masks appear in My Work. You choose which ones to send to Reviews.";
    const count =
      !rank || strategy() === "entropy"
        ? 1
        : pairs.includes(strategy())
          ? 2
          : 0;
    const first = controls.first?.value || params.model_ids?.[0],
      second = controls.second?.value || params.model_ids?.[1];
    const choices = compatible();
    const list = (rows) =>
      rows.map((m) => [m.model_id, m.name + (m.remote ? " · Remote" : "")]);
    const selected = choices.find((m) => m.model_id === first) || choices[0];
    const other = choices.filter(
      (m) =>
        m !== selected &&
        m.label_ids.some((id) => selected.label_ids.includes(id)) &&
        m.kinds.some((k) => selected.kinds.includes(k)),
    );
    form.querySelector("[data-models]").innerHTML = count
      ? selectField(
          count === 2 ? "First model" : "Model",
          "first",
          options(list(choices), first),
        ) +
        (count === 2
          ? selectField("Second model", "second", options(list(other), second))
          : "")
      : "";
  }
  function refreshLabels() {
    const selected = [controls.first, controls.second]
      .filter(Boolean)
      .map((c) => models.find((m) => m.model_id === c.value));
    const labels = state.project.labels.filter(
      (l) => l.id && selected.every((m) => m?.label_ids.includes(l.id)),
    );
    const chosen =
      controls.target?.value ||
      labels.find((l) => l.name.toLowerCase() === params.target?.toLowerCase())
        ?.id;
    form.querySelector("[data-structures]").innerHTML = selected.length
      ? selectField(
          "Structures",
          "target",
          options(
            [
              ["", "All shared structures"],
              ...labels.map((l) => [l.id, l.name]),
            ],
            chosen,
          ),
        )
      : "";
  }
  function read() {
    return {
      task,
      asset_ids: ids,
      options: {
        strategy: strategy(),
        kind: controls.kind?.value || null,
        limit: ids.length || Number(controls.limit.value),
        learner_id: controls.learner?.value || null,
        model_ids: [controls.first, controls.second]
          .filter(Boolean)
          .map((c) => c.value),
        label_ids: controls.target?.value
          ? [Number(controls.target.value)]
          : [],
      },
    };
  }
  async function preview() {
    const ticket = ++sequence;
    submit.disabled = true;
    summary.textContent = "Checking eligibility…";
    try {
      const request = read();
      if (!form.checkValidity())
        throw new Error("Choose between 1 and 100 cases.");
      if (request.options.model_ids.includes(""))
        throw new Error(
          strategy() === "entropy"
            ? "Train a MONAI U-Net to use regional entropy."
            : "No compatible automatic model for this selection. Check the project structures and model settings.",
        );
      const p = await api(base + "/preview", "POST", request);
      if (ticket !== sequence || !summary.isConnected) return;
      const excluded = displayExclusions(p);
      summary.innerHTML = `<strong>${quantity(p.limit, "case")} · ${quantity(p.predictions, "prediction")}</strong><p>${quantity(p.eligible, "eligible sample")} in ${quantity(p.groups, "patient or slide group")}</p>
        ${p.targets.length ? `<p>${esc(p.targets.join(", "))}</p>` : ""}
        ${strategy() === "cost" ? `<p>${p.timed_cases} timed corrections. ${p.timed_cases < 3 ? "Using diversity and disagreement until three are available." : "Time estimates are approximate."}</p>` : ""}
        ${excluded ? `<small>Excluded · ${excluded}</small>` : ""}
        ${p.remote_models.length ? `<label class="warning"><input type="checkbox" name="remote" required> I approve sending images to ${esc(p.remote_models.join(", "))}. Charges may apply.</label>` : ""}`;
      submit.disabled = !p.limit;
      return { request, plan: p, sequence: ticket };
    } catch (e) {
      if (ticket === sequence) summary.textContent = e.message;
    }
  }
  const update = (name) => {
    if (["strategy", "kind", "first"].includes(name)) refreshModels();
    if (["strategy", "kind", "first", "second"].includes(name)) refreshLabels();
    pending = preview();
  };
  form.addEventListener(
    "input",
    (e) => {
      if (summary.isConnected && e.target.name !== "remote")
        update(e.target.name);
    },
    { signal: dialogSignal() },
  );
  update("strategy");
}

function dialogSignal() {
  const listener = new AbortController();
  document
    .querySelector("#dialog")
    .addEventListener("close", () => listener.abort(), { once: true });
  return listener.signal;
}

function learning(ui) {
  const { state, api, modal, selectField } = ui;
  const setups = learners(state);
  const models = (tab) => {
    state.page = "models";
    state.modelsTab = tab;
    return ui.refresh();
  };
  if (!setups.length) return models("training");
  const project = state.project.id;
  let ready = null;
  modal(
    "Learning advisor",
    selectField("Training setup", "learner", options(setups)) +
      '<section class="agent-plan" role="status"></section>',
    async (f) => {
      if (!ready || ready.learner_id !== f.get("learner"))
        throw new Error("Wait for readiness checks.");
      if (ready.ready && ready.new_cases)
        return () => ui.openForm("start-training", ready.learner_id);
      if (ready.model_id) {
        state.context.model_id = ready.model_id;
        return () => models("evaluation");
      }
      state.page = "datasets";
    },
    "Continue",
  );
  const form = formEl(),
    panel = form.querySelector(".agent-plan"),
    submit = submitButton();
  let sequence = 0;
  const update = async () => {
    const ticket = ++sequence;
    ready = null;
    submit.disabled = true;
    panel.textContent = "Checking accepted references…";
    try {
      const result = await api(
        `/projects/${project}/agents/learning?learner_id=${encodeURIComponent(form.elements.learner.value)}`,
        "POST",
      );
      if (ticket !== sequence || !panel.isConnected) return;
      ready = result;
      const comparison = state.jobs.find(
        (j) =>
          j.kind === "evaluate" &&
          j.result?.evaluation_id === result.evaluation_id,
      );
      panel.innerHTML = `<strong>${esc(result.reason)}</strong><p>${result.training_groups} training groups · ${result.validation_groups} validation groups</p><p>${result.new_cases} new or revised training cases</p>
    ${
      result.evaluation_id
        ? `<h3>Latest evaluation</h3><p>${result.regressions} regressions</p>${Object.entries(
            result.differences,
          )
            .map(
              ([id, delta]) =>
                `<p>${esc(structure(state, id))} · Dice change ${delta > 0 ? "+" : ""}${delta.toFixed(3)}</p>`,
            )
            .join(
              "",
            )}${comparison ? button("Inspect evaluation", "job-details", comparison.id) : ""}`
        : ""
    }`;
      submit.textContent =
        ready.ready && ready.new_cases
          ? "Review training settings"
          : ready.model_id
            ? "Compare models"
            : "Open datasets";
      submit.disabled = false;
    } catch (error) {
      panel.textContent = error.message;
    }
  };
  form.elements.learner.onchange = update;
  update();
}

export function correctable(state) {
  return state.drafts.filter((d) => {
    const a = byId(state, d.asset_id);
    return (
      !d.prepared &&
      a?.kind === "volume3d" &&
      a.revision === d.base_revision &&
      (a.annotation_id || d.proposal_id) &&
      !state.pairs.some((p) => p.asset_id === a.id)
    );
  });
}
function correction(ui, id) {
  const { state, api, modal, field, selectField } = ui,
    drafts = correctable(state);
  if (!drafts.length)
    throw new Error(
      "Save an edit to a proposal or an existing volume annotation first.",
    );
  modal(
    "Suggest edits on nearby slices",
    selectField(
      "Saved mask",
      "draft",
      options(
        drafts.map((d) => [
          d.id,
          byId(state, d.asset_id).name + " · " + d.mode,
        ]),
        id,
      ),
    ) +
      selectField(
        "Edited structure",
        "label_id",
        options(
          state.project.labels.filter((l) => l.id).map((l) => [l.id, l.name]),
        ),
      ) +
      field(
        "Edited source K slice (zero-based)",
        "index",
        "number",
        'min="0" required',
      ) +
      field(
        "Slices on each side",
        "radius",
        "number",
        'min="1" max="4" value="1" required',
      ) +
      '<p class="muted">Finish saving and close the viewer. This compares your edit with the original mask and suggests small boundary changes on unedited neighboring slices.</p>',
    async (f) => {
      const d = drafts.find((d) => d.id === f.get("draft"));
      const base = `/assets/${d.asset_id}`,
        path = `${base}/drafts/${d.id}`;
      const request = {
        mode: d.mode,
        index: Number(f.get("index")),
        radius: Number(f.get("radius")),
        label_id: Number(f.get("label_id")),
      };
      const preview = (selected) =>
        api(path + "/correction-preview", "POST", { ...request, selected });
      const planes = await preview();
      if (!planes.length)
        throw new Error("No suitable changes on the neighboring slices.");
      const save = (version, body) =>
        api(
          `${base}/mask-draft?mode=${d.mode}&base_revision=${d.base_revision}`,
          "POST",
          body,
          { "X-Draft-Owner": d.user_id, "X-Draft-Version": version },
        );
      return () =>
        modal(
          "Choose slices to update",
          `<p>${esc(structure(state, request.label_id))} · Current mask in blue, additions in green and removals in red. Cropped source views.</p><div class="agent-preview">${planes.map((p) => `<label><span><input type="checkbox" name="selected" value="${p.index}"> K ${p.index} · +${p.added} / −${p.removed}</span><img alt="Suggested correction on slice ${p.index}" src="data:image/png;base64,${p.preview}"></label>`).join("")}</div>`,
          async (choices) => {
            const selected = choices.getAll("selected").map(Number);
            if (!selected.length) throw new Error("Select a slice to update.");
            const previous = await api(path + "?mode=" + d.mode);
            const updated = await save(d.id, await preview(selected));
            state.page = "work";
            return () =>
              modal(
                "Saved edits updated",
                "<p>Restore the updated mask in your viewer to inspect it. You can undo this update until you close this dialog.</p>",
                async () => {
                  await save(updated.id, previous);
                },
                "Undo changes",
              );
          },
          "Apply selected edits",
        );
    },
    "Preview changes",
  );
  const form = formEl();
  const limits = () => {
    const d = drafts.find((d) => d.id === form.elements.draft.value);
    form.elements.index.max = byId(state, d.asset_id).spatial_shape[2] - 1;
  };
  form.elements.draft.onchange = limits;
  limits();
}

export async function agentAction(task, id, ui) {
  const { state } = ui;
  const params = typeof id === "object" && id ? id : {};
  if (task === "results") return ui.action("job-details", id);
  if (task === "release") return ui.action("reviewed-export");
  if (task === "correct")
    return correction(ui, typeof id === "string" ? id : null);
  if (task === "send") return sendMasks(ui);
  if (!state.agents || (task !== "prepare" && !state.roles.includes("manager")))
    throw new Error("This action is unavailable for your project role.");
  if (task === "acquire") return ui.openForm("dicom", params);
  if (task === "learn") return learning(ui);
  if (task === "ranked") {
    const items = rankedCases(
      state,
      state.jobs.find((j) => j.id === id),
    );
    if (!items.length) throw new Error("These cases are no longer available.");
    return planning(
      ui,
      "prepare",
      params,
      items.map((r) => r.asset_id),
    );
  }
  if (names[task]) return planning(ui, task, params);
}
