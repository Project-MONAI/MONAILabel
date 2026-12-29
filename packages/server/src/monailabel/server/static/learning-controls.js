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

import { randomId } from "./random-id.js";
import {
  button,
  escapeHTML,
  modelTitle,
  targetNames,
} from "./ui.js";

export function evaluationSelection(state) {
  const activeSets = state.evaluationSets.filter((s) => !s.archived);
  const version = state.evaluationVersions.find(
    (v) => v.id === state.context.evaluation_version_id,
  );
  const setId = state.context.evaluation_set_id || version?.evaluation_set_id;
  const selectedSet =
    activeSets.find((s) => s.id === setId) ||
    (activeSets.length === 1 ? activeSets[0] : null);
  const currentVersion =
    selectedSet && version?.evaluation_set_id === selectedSet.id
      ? version
      : null;
  return { activeSets, selectedSet, currentVersion };
}

// SAM models are scored from boxes derived from the reference (the box-v1 prompt
// protocol). Other prompted models have no protocol and cannot be scored.
const PROMPT_SCORED = ["sam2", "medsam2"];
export const promptScored = (model) =>
  Boolean(model?.interaction) && PROMPT_SCORED.includes(model.provider);
export const scorable = (model) => !model.interaction || promptScored(model);

export function promptProtocolNote(record) {
  if (!record?.prompt_protocol) return "";
  const range = record.prompt_window
    ? `the fixed intensity window ${Number(record.prompt_window[0])} to ${Number(record.prompt_window[1])}`
    : "each volume’s 0.5 to 99.5 percentile intensity range";
  return `<p class="muted" data-prompt-protocol>Prompt protocol ${escapeHTML(record.prompt_protocol)}: each label is segmented from one tight box around its reference on each image or slice, without points. Volumes are shown at ${range}. Compare these scores only with scores under the same protocol.</p>`;
}

export function comparisonRequest(state) {
  const { model_id, baseline_id } = state.context;
  const { activeSets, selectedSet, currentVersion } =
    evaluationSelection(state);
  if (activeSets.length && !selectedSet)
    throw new Error("Choose an evaluation set.");
  const chosen = [model_id, baseline_id].map((id) =>
    state.models.find((m) => m.id === id && scorable(m)),
  );
  if (!chosen.every(Boolean))
    throw new Error(
      "Choose two models that support the same labels and image type.",
    );
  if (promptScored(chosen[0]) !== promptScored(chosen[1]))
    throw new Error(
      "A prompted model and an automatic model are scored differently and cannot be compared. Compare a fine-tuned version with its base model.",
    );
  if (model_id === baseline_id)
    throw new Error("Choose different models to compare.");
  return {
    evaluation_set_id: currentVersion ? null : selectedSet?.id || null,
    evaluation_version_id: currentVersion?.id || null,
    candidate_id: model_id,
    baseline_id,
  };
}

// The check depends on the request and on project data, not on job progress.
// One answer serves every re-render until either changes.
let preview = {};
export async function bindEvaluation(host, state, api) {
  const compare = host
    .closest(".card")
    ?.querySelector('[data-action="evaluate"]');
  let key = "";
  try {
    const request = comparisonRequest(state);
    key = JSON.stringify([state.project.id, state.dataVersion, request]);
    if (host.dataset.preview === key) return;
    host.dataset.preview = key;
    host.classList.remove("blocked", "ready");
    if (compare) compare.disabled = true;
    if (preview.key !== key) {
      host.textContent = "Checking held-out cases…";
      preview = {
        key,
        check: api(
          `/projects/${state.project.id}/evaluate/preview`,
          "POST",
          request,
        ),
      };
    }
    const check = await preview.check;
    if (!host.isConnected || host.dataset.preview !== key) return;
    if (check.blocker) {
      host.classList.add("blocked");
      const model = state.models.find((m) => m.id === request.candidate_id);
      const training = new Set(model.training_assets);
      const cases = [...state.assets, ...state.videos];
      const usedAll =
        check.missing_references &&
        cases.length &&
        cases.every((c) => training.has(c.id));
      const heading = usedAll
        ? `${modelTitle(state.models, model.id)} used ${cases.length === 1 ? "the only case" : `all ${cases.length} cases`} for training.`
        : "Comparison unavailable";
      host.innerHTML = `<div><strong>${escapeHTML(heading)}</strong><p>${escapeHTML(check.blocker)}</p></div>${check.missing_references ? button("Import evaluation data", "evaluation-import", request.evaluation_set_id || "") : ""}`;
      return;
    }
    const source = {
      model: "Saved with the model",
      set: "Evaluation set",
      project: "Project validation data",
    }[check.source];
    const count = check.sample_count;
    host.classList.add("ready");
    const remote = check.remote_models?.length
      ? ` · Images are sent to ${check.remote_models.join(" and ")}, outside this server`
      : "";
    host.textContent = `${count} held-out sample${count === 1 ? "" : "s"} · ${targetNames(state.project, check.label_ids)} · ${source}${remote}`;
    if (compare) compare.disabled = false;
  } catch (error) {
    if (preview.key === key) preview = {};
    if (!host.isConnected || (key && host.dataset.preview !== key)) return;
    host.dataset.preview = "";
    host.classList.remove("blocked", "ready");
    if (compare) compare.disabled = true;
    host.textContent = error.message;
  }
}

let evaluationKey = "";
// Button-driven learning uses the same API as assistant tools, without another model call.
export async function learningAction(name, id, ui) {
  const { state, api, modal, escapeHTML: esc, message, watch, safely } = ui;
  const prefix = `/projects/${state.project.id}`;
  if (name === "evaluate") {
    const projectId = state.project.id;
    const request = comparisonRequest(state);
    const start = async (allow_remote) => {
      // One key per attempt. It is kept while the outcome is unknown, so a
      // retry after a lost reply returns the same job instead of a second one.
      evaluationKey ||= randomId();
      let job;
      try {
        job = await api(
          `${prefix}/evaluate`,
          "POST",
          { ...request, allow_remote },
          { "Idempotency-Key": evaluationKey },
        );
        evaluationKey = "";
      } catch (failure) {
        if (failure.status) evaluationKey = "";
        throw failure;
      }
      state.page = "activity";
      safely(() => watch(job.id, projectId));
      await ui.refresh();
    };
    try {
      await start(false);
    } catch (failure) {
      if (failure.status !== 428) throw failure;
      // Held-out images leave this server only after the person approves it here.
      modal(
        "Send held-out images outside this server?",
        `<p>${esc(failure.message)}</p><label class="warning"><input type="checkbox" name="remote" required> I approve sending these images. Charges may apply.</label>`,
        () => start(true),
        "Compare",
      );
    }
  }
}
