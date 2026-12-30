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
  counted,
  jobName,
  jobFinished,
  labelDot,
  labelOption,
  labelList,
  labelTag,
  labelTagOf,
  modelTitle,
  nameTag,
  selectColors,
  escapeHTML as esc,
} from "./ui.js";
import { modelPicker } from "./model-library.js";
import { viewerButtons } from "./workspace-lists.js";
import { randomId } from "./random-id.js";
import {
  checkMasks,
  checkResults,
  currentMask,
  maskAdvice,
  maskCheck,
} from "./mask-check.js";
import { labelAgent } from "./label-agent.js";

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
    "Combine disagreement on labels with differences in image appearance.",
  ],
  target: [
    "Label disagreement",
    "Find the largest Dice disagreement on any selected label.",
  ],
  cost: [
    "Effort-aware selection",
    "Weight disagreement and diversity by the correction times of similar sized cases.",
  ],
  entropy: [
    "Regional entropy",
    "Balance peak uncertainty by label with a trained MONAI U-Net.",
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
// The labels of a run that the project still has, each behind its color.
const labelsOf = (state, ids) =>
  labelList(
    state.project.labels
      .filter((l) => l.id && ids.includes(l.id))
      .map(labelTag),
  );
// A label behind its color, under a plain name where the project no longer has it.
const labelOf = (state, id) => labelTagOf(state.project, id, "Former label");
const learners = (state) =>
  state.learners.filter((l) => !l.archived).map((l) => [l.id, l.name]);
const formEl = () => document.querySelector("#action-form");
const submitButton = () => formEl().querySelector('button[type="submit"]');
const displayExclusions = (plan) =>
  Object.entries(plan.excluded)
    .map(([label, n]) => `${esc(label)} (${n})`)
    .join(" · ");

// The terms of the local models that draw a first annotation, as the model pages state
// them. They are shown wherever one of these models is chosen, by a person or by default.
export const weightTerms = {
  nninteractive:
    '<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noopener noreferrer">Weights: CC BY-NC-SA 4.0</a> · Noncommercial use, attribution and share-alike.',
  medsam2:
    '<a href="https://huggingface.co/wanglab/MedSAM2/blob/e4a6f35edd7e091619cbc0750f462f1574e23955/README.md#license" target="_blank" rel="noopener noreferrer">Weight terms</a>: research and education only, including fine-tuned versions.',
};
const firstMethods = [
  ["locate", "Locate, then segment locally"],
  ["outline", "Outline every slice"],
];
export const firstPurpose =
  "For a label that no local model segments yet. A hosted vision model is shown single slices of each volume to find the label, and a mask is made from what it answers. The masks appear in My Work. You choose which ones to send to Reviews.";

// What a first annotation would send and what draws the mask, stated before it runs.
export function firstPlan(plan) {
  const first = plan.first;
  const hosted = esc(first.locator);
  const local = esc(first.segmenter);
  const excluded = displayExclusions(plan);
  const search = `${first.search_slices} evenly spaced slices to find the label, and ${first.search_slices} more between them when none shows it`;
  const outline = first.method === "outline";
  return `<strong>${counted(first.cases, "case")} · up to ${counted(first.images, "image")}</strong><p>${counted(plan.eligible, "eligible volume")} in ${counted(plan.groups, "patient or slide group")}</p>
    <p>Sent to ${hosted} at ${esc(first.destination)}, with the name and guide note of the label: ${esc(first.label)}.</p>
    <p>Each image is one slice, windowed for display, without a file name or identifier. At most ${counted(first.images_per_case, "image")} of a case ${first.images_per_case === 1 ? "is" : "are"} sent: ${search}, then ${outline ? "every slice that can hold the label" : `${counted(first.box_slices, "slice")} inside what was found, for the boxes`}.</p>
    <p>${outline ? `${hosted} outlines the label on each of those slices, and its outlines are the mask. No local model is used.` : `${local} draws the mask on this server from those boxes.${weightTerms[first.segmenter_provider] ? ` ${weightTerms[first.segmenter_provider]}` : ""}`}</p>
    <p>A case gets no mask when the label is not found${outline ? " or a slice has no valid outline" : `, the boxes disagree or ${local} draws nothing`}. It is listed with the reason and stays for a person to annotate. Nothing is accepted or submitted.</p>
    ${excluded ? `<small>Excluded · ${excluded}</small>` : ""}
    <label class="warning"><input type="checkbox" name="remote" required> I approve sending images to ${hosted}. Charges may apply.</label>`;
}

const sliceList = (slices) =>
  slices.length > 1
    ? `slices K ${slices.slice(0, -1).join(", ")} and ${slices.at(-1)}`
    : `slice K ${slices[0]}`;

// How a hosted vision model helped make a generated mask, in one sentence.
export function firstRecord(first) {
  const sent = `${counted(first.sent.length, "image")} sent to ${first.destination}.`;
  return first.method === "outline"
    ? `Outlined slice by slice by ${first.locator}. ${sent}`
    : `Drawn from the boxes that ${first.locator} gave on ${sliceList(first.prompted)}. ${sent}`;
}
const firstLine = (check) =>
  check.first ? `<p class="muted">${esc(firstRecord(check.first))}</p>` : "";

// `named` is for Generate masks, which names its labels: there a pretrained model counts
// also while the project has no label that it segments.
export function canPredict(state, ids, named = false) {
  const models = (state.agents?.models || []).filter(
    (model) => named || model.label_ids.length,
  );
  if (!ids?.length || !models.length) return false;
  const eligible = new Set(ids);
  const kinds = new Set(models.flatMap((model) => model.kinds));
  // A hosted vision model can be shown the slices of a volume that has no annotation yet.
  const locating = Boolean(state.agents.locators?.length);
  return state.assets.some(
    (asset) =>
      eligible.has(asset.id) &&
      (kinds.has(asset.kind) ||
        (locating && asset.kind === "volume3d" && !asset.annotation_id)),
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

// The kinds of job that are a run of one of the project's agents.
const runKinds = ["select", "second_read", "batch_annotate", "mask_check"];

// The runs of one agent, latest first. `kinds` are the kinds of job it starts. An account
// that cannot rank cases is not shown rankings.
export function agentRuns(state, kinds) {
  return [...state.jobs]
    .reverse()
    .filter(
      (job) =>
        kinds.includes(job.kind) &&
        runKinds.includes(job.kind) &&
        job.request?.plan &&
        (state.agents || job.kind !== "select"),
    );
}

// One run of an agent: how it ended or how far it is, and the way to its results.
export function agentRun(job) {
  const running = !jobFinished(job);
  const progress = Number(job.progress) || 0;
  return `<div class="agent-result" data-run="${esc(job.id)}"><div><h4>${badge(job.status)} ${esc(new Date(job.created_at).toLocaleString())}</h4>${running ? `<progress value="${progress}" max="1" aria-label="${esc(jobName(job.kind))} progress"></progress>` : ""}<p>${running ? `${Math.round(progress * 100)}% · ` : ""}${esc(agentOutcome(job))}${!running && job.error ? ` · ${esc(job.error)}` : ""}</p></div>${button(running ? "View progress" : "View results", "agent-results", job.id)}</div>`;
}

// The slice-by-slice findings kept with a mask: the listed ones as lines, and how many
// were found. Check mask in Reviews shows a saved mask's findings with the same lines.
export function shapeFlags(state, issues) {
  const flags = issues.flatMap((item) =>
    item.findings.map(
      (f) =>
        `${esc(state.project.labels.find((l) => l.id === Number(item.label_id))?.name || "Former label")} · ${esc(f.text)}${f.index == null ? "" : ` (K ${f.index})`}`,
    ),
  );
  // The server keeps the first few flags of a label and the number it found.
  const found = issues.reduce(
    (sum, item) => sum + Math.max(item.count ?? 0, item.findings.length),
    0,
  );
  const more =
    found > flags.length ? `<p>and ${found - flags.length} more</p>` : "";
  return { flags, found, more };
}

function inspectProposal(state, check) {
  const { flags, found, more } = shapeFlags(state, check.issues);
  return flags.length
    ? `<details class="mask-flags"><summary>${counted(found, "shape flag")}</summary>${flags.map((f) => `<p>${f}</p>`).join("")}${more}</details>`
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
    for (const generated of job.result?.checks || []) {
      // A corrected mask stands where the generated mask it was made from stood.
      const check = currentMask(state, generated);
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

// `note` says which agent the masks come from, where one is known.
export function maskQueue(state, masks, note = "") {
  if (!masks.length) return "";
  const choices = masks.filter((m) => !m.edited);
  const count = choices.filter((m) =>
    state.selectedMasks.has(m.check.proposal_id),
  ).length;
  return `<section class="card generated-masks" aria-labelledby="mask-title">
    <h2 id="mask-title">Generated masks <span>${masks.length}</span></h2>
    <p class="muted">${nextSteps}</p>${note}
    ${
      choices.length
        ? `<div class="mask-toolbar">
      <label><input id="select-masks" type="checkbox" ${count === choices.length ? "checked" : ""}> ${count ? `${count} selected` : "Select all"}</label>
      <div class="mask-actions">
        <button type="button" data-action="agent-check" ${!count ? "disabled" : ""}>Check with a vision model</button>
        <button type="button" data-action="agent-send" class="primary" ${!count ? "disabled" : ""}>Send to pending review</button>
      </div>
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
          <p>${esc(modelTitle(state.models, job.request.model_id))} · ${labelsOf(state, job.request.label_ids)}</p>${firstLine(check)}
          ${edited ? '<p class="saved-edits">Saved edits · Restore in the viewer to submit</p>' : inspectProposal(state, check) + maskAdvice(state, maskCheck(state, check.proposal_id))}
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
    `Send ${counted(rows.length, "mask")} to pending review?`,
    `<p>Each selected model mask will become a pending annotation. Reviewers still need to check it and record a decision.</p>
    <div class="mask-confirmation">${rows
      .map(
        ({ asset, job, check }) =>
          `<div><strong>${esc(asset.name)}</strong><p>${esc(modelTitle(state.models, job.request.model_id))} · ${labelsOf(state, job.request.label_ids)}</p>${firstLine(check)}${inspectProposal(state, check)}</div>`,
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
  if (job.kind === "mask_check") return checkResults(job, { state, modal });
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
      return `<div class="agent-result" data-work-mode="${compare ? "review" : "annotate"}"><div><h3>${esc(a?.name || "Removed sample")}</h3>${prepare ? firstLine(r) + inspectProposal(state, r) : rankedReason(r) + diversityHint(r)}</div>${actions}</div>`;
    })
    .join("");
  // A first annotation says what left the server, also when it stopped early.
  const sent = result.sent?.purpose === "first_annotation" ? result.sent : null;
  const failed = result.failed || [];
  modal(
    jobName(job.kind),
    `<p>${badge(job.status)} ${esc(job.error || job.progress_message || "")}</p>
 ${compare ? "<p>These differences are review prompts. Both masks can be wrong.</p>" : prepare ? "<p>Open a mask here or select masks in My Work to send them to pending review.</p>" : "<p>Case selection under Agents shows the ranking with current availability and assignment.</p>"}
 ${sent ? `<p>${counted(sent.images, "image")} of ${counted(sent.cases, "case")} sent to ${esc(sent.model)} at ${esc(sent.destination)}.</p>` : ""}
 ${rows}${failed.map((f) => `<p>${esc(f.name)} · ${esc(f.error)}</p>`).join("")}
 ${job.request.plan.first && failed.length ? "<p>A case listed with a reason has no mask. Annotate it in a viewer.</p>" : ""}`,
    async () => true,
    "Close",
  );
  return true;
}

// A label name as it is compared: "kidney_left" is "Kidney left".
const labelKey = (name) =>
  name.toLowerCase().replaceAll("_", " ").split(/\s+/).filter(Boolean).join(" ");

// The names in the Labels field of Generate masks, each once, as they were typed.
export function typedLabels(text) {
  const seen = new Set();
  return String(text || "")
    .split(",")
    .map((name) => name.split(/\s+/).filter(Boolean).join(" "))
    .filter((name) => {
      const key = labelKey(name);
      return key && !seen.has(key) && seen.add(key);
    });
}

function planning(ui, task, params = {}, ids = []) {
  const { state, modal, api, field, selectField, safely, watch } = ui,
    info = state.agents,
    project = state.project.id;
  const base = `/projects/${project}/agents`;
  const rank = task === "rank";
  // Hosted vision models that can be shown slices of a volume, and the local models
  // that draw a mask from their boxes, first choice first.
  const locators = new Set(task === "prepare" ? info.locators || [] : []);
  const segmenters = (info.segmenters || []).map((id) => [
    id,
    modelTitle(state.models, id),
  ]);
  const prepare = task === "prepare";
  // Only Generate masks names its labels, so only there a pretrained model is a choice
  // while the project has no label that it segments.
  const models = info.models
    .filter((m) => prepare || m.label_ids.length)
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
      "<div data-models></div><div data-structures></div><div data-first></div>" +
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
        ? `<p>${counted(ids.length, "ranked case")} selected</p>`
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
      // A ranking is shown with Case selection under Agents, and masks in My Work.
      state.page = { compare: "activity", rank: "agents" }[task] || "work";
      if (task === "rank") state.agent = "select";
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
  const compatible = () => {
    const usual = models.filter(
      (m) =>
        m.kinds.some((k) =>
          controls.kind?.value ? k === controls.kind.value : dimensions.has(k),
        ) &&
        (strategy() !== "entropy" || m.entropy),
    );
    // A hosted vision model reads one image at a time, so it is among the usual choices
    // whenever 2D images are selected. Where only volumes are, it is offered for a first
    // annotation, which shows it their slices.
    const hosted = models.filter(
      (m) => locators.has(m.model_id) && !usual.includes(m),
    );
    return [...usual, ...hosted.map((m) => ({ ...m, locator: true }))];
  };
  // Whether the chosen model makes a first annotation.
  const locating = () =>
    Boolean(
      compatible().find((m) => m.model_id === controls.first?.value)?.locator,
    );
  // The label names that were asked for when the dialog opened: several from chat for
  // Generate masks, or one.
  const asked = (
    params.targets?.length ? params.targets : [params.target]
  ).filter(Boolean);
  const wanted = () =>
    state.project.labels.find(
      (l) => l.id && asked.length && labelKey(l.name) === labelKey(asked[0]),
    );
  // A model that another menu of models was just turned to. Its version menu holds the
  // field, so the model is taken from here until the menus are drawn again.
  const picked = {};
  // A menu of models: each model once, and the version of the chosen one beside it
  // where it has several, the newest until another is chosen.
  function modelField(label, name, rows, chosen) {
    const note = (m) =>
      (m.remote ? " · Remote" : "") + (m.locator ? " · first annotation" : "");
    const records = rows.map((m) =>
      state.models.find((record) => record.id === m.model_id),
    );
    if (!rows.length || records.some((record) => !record))
      return selectField(
        label,
        name,
        options(
          rows.map((m) => [m.model_id, m.name + note(m)]),
          chosen,
        ),
      );
    const picker = modelPicker(state, records, chosen, name, label, (record) =>
      note(rows.find((m) => m.model_id === record.id)),
    );
    return `<label>${label}${picker.model}</label>${picker.version ? `<label>Version${picker.version}</label>` : ""}`;
  }
  function describe() {
    form.querySelector("[data-purpose]").textContent = rank
      ? methods[strategy()][1]
      : task === "compare"
        ? "Compare a prediction with a submitted annotation. No decision is changed."
        : locating()
          ? firstPurpose
          : "Generate one mask per case and check its shape. The masks appear in My Work. You choose which ones to send to Reviews.";
  }
  function refreshModels() {
    const count =
      !rank || strategy() === "entropy"
        ? 1
        : pairs.includes(strategy())
          ? 2
          : 0;
    const first =
        picked.first || controls.first?.value || params.model_ids?.[0],
      second = picked.second || controls.second?.value || params.model_ids?.[1];
    delete picked.first;
    delete picked.second;
    const choices = compatible();
    // A label that no local model here segments starts with a first annotation.
    const label = wanted();
    const unsupported =
      label &&
      !choices.some((m) => !m.locator && m.label_ids.includes(label.id));
    // With nothing asked for, the project's default model is the one a manager
    // expects to run. Names that were asked for open Generate masks on a model that
    // takes them all: the default if it does, otherwise the first that does.
    const usual = choices.find(
      (m) => m.model_id === state.project.annotation_model_id,
    );
    const keys = prepare ? asked.map(labelKey) : [];
    const takes = (m) =>
      !m.locator &&
      keys.every((key) =>
        [
          ...state.project.labels.filter((l) => m.label_ids.includes(l.id)),
          ...(m.names || []).map((name) => ({ name })),
        ].some((l) => labelKey(l.name) === key),
      );
    // A model that the dialog falls to by itself is taken at its newest version.
    const setup = (m) =>
      state.models.find((record) => record.id === m.model_id)?.learner_id;
    const newest = (m) =>
      (m &&
        setup(m) &&
        choices.findLast(
          (other) => setup(other) === setup(m) && !other.locator === !m.locator,
        )) ||
      m;
    const selected =
      choices.find((m) => m.model_id === first) ||
      (unsupported && choices.find((m) => m.locator)) ||
      (keys.length &&
        !(usual && takes(usual)) &&
        newest(choices.find(takes))) ||
      usual ||
      newest(choices[0]);
    const other = choices.filter(
      (m) =>
        m !== selected &&
        m.label_ids.some((id) => selected.label_ids.includes(id)) &&
        m.kinds.some((k) => selected.kinds.includes(k)),
    );
    form.querySelector("[data-models]").innerHTML = count
      ? modelField(
          count === 2 ? "First model" : "Model",
          "first",
          choices,
          selected?.model_id,
        ) +
        (count === 2 ? modelField("Second model", "second", other, second) : "")
      : "";
  }
  // The labels are named where the masks are made. The field takes the labels of the
  // project that the model segments and, for a pretrained model, whatever else it
  // segments: a name that is new to the project becomes a label when the run is
  // confirmed. The list under the field offers every name the model takes.
  // What the person named: typed, chosen from the list, or asked for when the dialog
  // opened. Until then the field shows what the chosen model makes by itself.
  let named = null;
  function namedLabels(model) {
    const one = locating();
    const all = state.project.labels.filter((l) => l.id);
    // A first annotation makes one label of any name. Unless one was asked for, it
    // opens on the one that no local model segments.
    const local = new Set(
      compatible()
        .filter((m) => !m.locator)
        .flatMap((m) => m.label_ids),
    );
    const own = one ? all : all.filter((l) => model.label_ids.includes(l.id));
    const more = one ? [] : model.names || [];
    const choices = [...own.map((l) => l.name), ...more];
    // A name is shown in the color it is drawn in: the project's for a label it has,
    // the standard one for a name that would become a label.
    const color = (name) =>
      all.find((l) => l.name === name)?.color || model.colors?.[name];
    // A name that was asked for is shown as the project or the model spells it.
    const spelled = (name) =>
      [...all.map((l) => l.name), ...choices].find(
        (known) => labelKey(known) === labelKey(name),
      ) || name.charAt(0).toUpperCase() + name.slice(1);
    const typed =
      named ??
      (asked.length
        ? typedLabels((one ? asked.slice(0, 1) : asked).map(spelled).join(","))
            .join(", ")
        : one
          ? (all.find((l) => !local.has(l.id)) || all[0])?.name || ""
          : "");
    const hint = one
      ? "One label at a time. A name that is new to this project becomes a label when you confirm."
      : `Separate names with commas.${own.length ? ` Leave it empty for every label of this project that ${esc(model.name)} segments.` : ""}${more.length ? " A name that is new to this project becomes a label when you confirm." : ""}`;
    return (
      field(
        one ? "Label" : "Labels",
        "labels",
        "text",
        `maxlength="2000" autocomplete="off" value="${esc(typed)}" placeholder="${one ? "Adrenal gland" : "Spleen, Liver"}"`,
        hint,
      ) +
      (choices.length
        ? `<details class="label-choices"${own.length ? "" : " open"}><summary>${one ? "Labels of this project" : `What ${esc(model.name)} segments`} · ${choices.length}</summary><div class="label-chips">${choices.map((name) => `<button type="button" class="label-chip" data-label-choice="${esc(name)}" aria-pressed="false">${labelDot(color(name))}${esc(name)}</button>`).join("")}</div></details>`
        : "")
    );
  }
  // The name being typed, after the last comma, while it is part of a name in the list
  // and not yet one of them: it narrows the list to the names that contain it.
  function typedPart(chips) {
    const part = labelKey(String(controls.labels?.value || "").split(",").pop());
    const keys = chips.map((chip) => labelKey(chip.dataset.labelChoice));
    return part && !keys.includes(part) && keys.some((key) => key.includes(part))
      ? part
      : "";
  }
  // Marks the names in the list that the field holds, and narrows the list.
  function markLabels() {
    const chips = [...form.querySelectorAll("[data-label-choice]")];
    const typed = new Set(typedLabels(controls.labels?.value).map(labelKey));
    const part = typedPart(chips);
    for (const chip of chips) {
      const key = labelKey(chip.dataset.labelChoice);
      chip.setAttribute("aria-pressed", String(typed.has(key)));
      chip.hidden = Boolean(part) && !typed.has(key) && !key.includes(part);
    }
  }
  function refreshLabels() {
    const selected = [controls.first, controls.second]
      .filter(Boolean)
      .map((c) => models.find((m) => m.model_id === c.value));
    const box = form.querySelector("[data-structures]");
    if (prepare) {
      box.innerHTML = selected[0] ? namedLabels(selected[0]) : "";
      return;
    }
    const labels = state.project.labels.filter(
      (l) => l.id && selected.every((m) => m?.label_ids.includes(l.id)),
    );
    const chosen =
      controls.target?.value ||
      labels.find((l) => asked.length && labelKey(l.name) === labelKey(asked[0]))
        ?.id;
    box.innerHTML = selected.length
      ? selectField(
          "Labels",
          "target",
          options([["", "All shared labels"]], chosen ?? "") +
            labels
              .map((l) => labelOption(l, String(l.id) === String(chosen)))
              .join(""),
        )
      : "";
    selectColors(box);
  }
  function refreshFirst() {
    const box = form.querySelector("[data-first]");
    const local = picked.segmenter || controls.segmenter?.value;
    delete picked.segmenter;
    // The options stay open while another local model is chosen.
    const open = box.querySelector?.("details")?.open;
    box.innerHTML = locating()
      ? `<details${open ? " open" : ""}><summary>Advanced options</summary>${selectField("Method", "method", options(firstMethods, controls.method?.value))}${
          segmenters.length
            ? modelField(
                "Local model",
                "segmenter",
                segmenters.map(([model_id, name]) => ({ model_id, name })),
                local,
              )
            : ""
        }<p class="muted">Locating asks the hosted model where the label is on a few slices, and the local model draws the mask. Outlining asks the hosted model to draw every slice: it sends many more images and uses no local model. The preview states the terms of the local model.</p></details>`
      : "";
  }
  // Names of a plan behind their colors: the project's for a label it has, and the
  // standard one for a name that the chosen model would add.
  function nameTags(names) {
    const standard = Object.entries(
      models.find((m) => m.model_id === controls.first?.value)?.colors || {},
    );
    return labelList(
      names.map((name) =>
        nameTag(
          name,
          state.project.labels.find(
            (l) => l.id && labelKey(l.name) === labelKey(name),
          )?.color ||
            standard.find(([known]) => labelKey(known) === labelKey(name))?.[1],
        ),
      ),
    );
  }
  function read() {
    const method = controls.method?.value || "locate";
    return {
      ...(locating()
        ? {
            first: {
              method,
              ...(method === "locate" && controls.segmenter?.value
                ? { segmenter_id: controls.segmenter.value }
                : {}),
            },
          }
        : {}),
      task,
      asset_ids: ids,
      ...(prepare ? { targets: typedLabels(controls.labels?.value) } : {}),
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
            : "No compatible automatic model for this selection. Check the model settings.",
        );
      // Half a name of the list is not asked for: the list shows what it could become.
      // A first annotation takes any name, so there it is one.
      if (
        prepare &&
        !locating() &&
        typedPart([...form.querySelectorAll("[data-label-choice]")])
      )
        throw new Error(
          "Finish the name you are typing, or choose it from the list.",
        );
      const p = await api(base + "/preview", "POST", request);
      if (ticket !== sequence || !summary.isConnected) return;
      const excluded = displayExclusions(p);
      summary.innerHTML = p.first
        ? firstPlan(p)
        : `<strong>${counted(p.limit, "case")} · ${counted(p.predictions, "prediction")}</strong><p>${counted(p.eligible, "eligible sample")} in ${counted(p.groups, "patient or slide group")}</p>
        ${p.targets.length ? `<p>${nameTags(p.targets)}</p>` : ""}
        ${p.added?.length ? `<p>New in this project: ${nameTags(p.added)}.</p>` : ""}
        ${strategy() === "cost" ? `<p>${counted(p.timed_cases, "timed correction")}. ${p.timed_cases < 3 ? "Using diversity and disagreement until three are available." : "Time estimates are approximate."}</p>` : ""}
        ${excluded ? `<small>Excluded · ${excluded}</small>` : ""}
        ${p.remote_models.length ? `<label class="warning"><input type="checkbox" name="remote" required> I approve sending images to ${esc(p.remote_models.join(", "))}. Charges may apply.</label>` : ""}`;
      submit.disabled = !p.limit;
      return { request, plan: p, sequence: ticket };
    } catch (e) {
      if (ticket === sequence) summary.textContent = e.message;
    }
  }
  const update = (name) => {
    if (["strategy", "kind", "first"].includes(name) || picked.second)
      refreshModels();
    if (["strategy", "kind", "first", "second"].includes(name)) refreshLabels();
    if (["strategy", "kind", "first"].includes(name) || picked.segmenter)
      refreshFirst();
    // Outlining uses no local model, so none can be chosen for it.
    if (controls.segmenter)
      controls.segmenter.disabled = controls.method?.value === "outline";
    markLabels();
    describe();
    pending = preview();
  };
  // A name is previewed when the typing pauses, and not letter by letter.
  let typing;
  form.addEventListener(
    "input",
    (e) => {
      if (!summary.isConnected || e.target.name === "remote") return;
      clearTimeout(typing);
      // A menu of models may hold no field: then its version menu does.
      const picker = e.target.dataset?.modelPicker;
      if (picker) picked[picker] = e.target.value;
      if (e.target.name !== "labels") {
        update(e.target.name || picker);
        // A menu that was drawn again keeps the keyboard where it was.
        if (e.target.isConnected === false)
          (picker
            ? form.querySelector(`[data-model-picker="${picker}"]`)
            : controls[e.target.name]
          )?.focus();
        return;
      }
      named = controls.labels.value;
      submit.disabled = true;
      markLabels();
      typing = setTimeout(() => update("labels"), 350);
    },
    { signal: dialogSignal() },
  );
  // A name of the list goes into the field, or out of it again.
  form.addEventListener(
    "click",
    (e) => {
      const chip = e.target.closest?.("[data-label-choice]");
      if (!chip || !summary.isConnected) return;
      const name = chip.dataset.labelChoice;
      // A name chosen from the narrowed list takes the place of what was typed of it.
      const part = typedPart([...form.querySelectorAll("[data-label-choice]")]);
      const names = typedLabels(controls.labels.value).filter(
        (n) => labelKey(n) !== part,
      );
      const kept = names.filter((n) => labelKey(n) !== labelKey(name));
      named = controls.labels.value = (
        kept.length < names.length ? kept : locating() ? [name] : [...names, name]
      ).join(", ");
      clearTimeout(typing);
      update("labels");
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
      panel.innerHTML = `<strong>${esc(result.reason)}</strong><p>${counted(result.training_groups, "training group")} · ${counted(result.validation_groups, "validation group")}</p><p>${counted(result.new_cases, "new or revised training case")}</p>
    ${
      result.evaluation_id
        ? `<h3>Latest evaluation</h3><p>${counted(result.regressions, "regression")}</p>${Object.entries(
            result.differences,
          )
            .map(
              ([id, delta]) =>
                `<p>${labelOf(state, id)} · Dice change ${delta > 0 ? "+" : ""}${delta.toFixed(3)}</p>`,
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
        "Edited label",
        "label_id",
        state.project.labels
          .filter((l) => l.id)
          .map((l) => labelOption(l))
          .join(""),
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
          `<p>${labelOf(state, request.label_id)} · Current mask in blue, additions in green and removals in red. Cropped source views.</p><div class="agent-preview">${planes.map((p) => `<label><span><input type="checkbox" name="selected" value="${p.index}"> K ${p.index} · +${p.added} / −${p.removed}</span><img alt="Suggested correction on slice ${p.index}" src="data:image/png;base64,${p.preview}"></label>`).join("")}</div>`,
          async (choices) => {
            const selected = choices.getAll("selected").map(Number);
            if (!selected.length) throw new Error("Select a slice to update.");
            const previous = await api(path + "?mode=" + d.mode);
            const updated = await save(d.id, await preview(selected));
            state.page = "work";
            return () =>
              modal(
                "Saved edits updated",
                '<p>Restore the updated mask in your viewer to inspect it. You can undo this update until you close this dialog.</p><label class="checkbox-row"><input name="undo" type="checkbox">Undo this update</label>',
                // The main button keeps the update; undoing it is a choice.
                async (kept) => {
                  if (kept.has("undo")) await save(updated.id, previous);
                },
                "Done",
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

// Capture the run and its revision when the manager opens the confirmation.
function manageRun(task, id, { state, modal, api, field }) {
  const { status, key } = state.agentDetail || {};
  if (
    !status?.agent ||
    status.project_id !== state.project.id ||
    key !== `label-${id}` ||
    state.agent !== key
  )
    throw new Error("Refresh the page to see the current run.");
  const { settings, agent, label } = status;
  if (settings.batch_size == null)
    throw new Error(
      "Restart the MONAI Label server to enable these run controls.",
    );
  const base = `/projects/${status.project_id}/labels/${status.label_id}/agent`;
  const base_version = settings.version;
  if (task === "batch-size") {
    modal(
      `Batch size · ${label}`,
      field(
        "Cases per batch",
        "batch_size",
        "number",
        `min="1" max="100" required value="${settings.batch_size}"`,
        "Choose 1–100 cases for each new batch of first annotations. Each volume counts as one case.",
      ) +
        '<p role="status" data-batch-estimate></p>' +
        '<p class="muted">Applies from the next batch. Pending masks and evaluation settings stay the same.</p>',
      async (form) => {
        await api(`${base}/settings`, "PUT", {
          base_version,
          batch_size: Number(form.get("batch_size")),
        });
      },
      "Save batch size",
    );
    const form = document.querySelector("#action-form");
    const input = form.elements.batch_size;
    const estimate = () => {
      form.querySelector("[data-batch-estimate]").textContent =
        input.validity.valid && agent.left
          ? `About ${counted(Math.ceil(agent.left / input.valueAsNumber), "round")} for the remaining ${counted(agent.left, "case")}.`
          : "";
    };
    input.oninput = estimate;
    estimate();
    return;
  }
  const remove = task === "delete";
  const title = remove
    ? "Delete run"
    : task === "stop"
      ? "Stop run"
      : "Resume run";
  const message = remove
    ? "This cancels any work started by this run and removes the run, its settings and its automatic approvals. You can start a fresh run later."
    : task === "stop"
      ? "This cancels queued and running steps for this run and prevents further steps until you resume. The run will be listed under Finished runs."
      : settings.continues
        ? `The run will continue automatically under your account.${status.sharing_approved ? ` It can send images to ${status.hosted.name} at ${status.sends_host} under the saved approval.` : ""}${settings.auto_accept ? " Auto-accept is enabled for eligible training cases." : ""}`
        : "The run will return to manual mode. A manager confirms each step.";
  modal(
    `${title} · ${label}?`,
    `<p>${esc(message)}</p>` +
      (task === "resume"
        ? ""
        : "<p>The project, label, images, masks, drafts, reviews, training setup and models are kept.</p>"),
    async () => {
      await api(remove ? base : `${base}/${task}`, remove ? "DELETE" : "POST", {
        base_version,
        learner_id: settings.learner_id,
      });
      if (
        remove &&
        state.project?.id === status.project_id &&
        state.agent === key
      ) {
        state.agent = state.agentTab = state.agentDetail = null;
      }
    },
    title,
  );
}

export async function agentAction(task, id, ui) {
  const { state } = ui;
  const params = typeof id === "object" && id ? id : {};
  if (task === "results") return ui.action("job-details", id);
  if (task === "release") return ui.action("reviewed-export");
  if (task === "correct")
    return correction(ui, typeof id === "string" ? id : null);
  if (task === "send") return sendMasks(ui);
  if (task === "checkall") {
    // From the Agents page: every generated mask that waits unchanged is checked.
    state.selectedMasks.clear();
    for (const { check, edited } of generatedMasks(state))
      if (!edited) state.selectedMasks.add(check.proposal_id);
  }
  if (task === "check" || task === "checkall")
    return checkMasks(
      ui,
      generatedMasks(state).filter(
        ({ check, edited }) =>
          !edited && state.selectedMasks.has(check.proposal_id),
      ),
    );
  if (
    ["stop", "resume", "delete", "batch-size"].includes(task) &&
    state.roles.includes("manager")
  )
    return manageRun(task, id, ui);
  if (!state.agents || (task !== "prepare" && !state.roles.includes("manager")))
    throw new Error("This action is unavailable for your project role.");
  if (task === "label") {
    // The assistant passes what was asked for. A button names the label by its number,
    // and after a colon a step to show or the settings. "new" asks for a label that
    // New label was not started for.
    if (typeof id !== "string" || !id) return labelAgent(ui, params);
    if (id === "new") return labelAgent(ui, { fresh: true });
    const [label, what] = id.split(":");
    return labelAgent(ui, {
      label_id: Number(label),
      ...(what === "advanced" ? { advanced: true } : what ? { step: what } : {}),
    });
  }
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
