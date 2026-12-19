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

import { button, escapeHTML, modelTitle, targetNames } from "./ui.js";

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

function comparisonRequest(state) {
  const { model_id, baseline_id } = state.context;
  const { activeSets, selectedSet, currentVersion } =
    evaluationSelection(state);
  if (activeSets.length && !selectedSet)
    throw new Error("Choose an evaluation set.");
  if (
    ![model_id, baseline_id].every((id) =>
      state.models.some((m) => m.id === id && !m.interaction),
    )
  )
    throw new Error(
      "Choose two models that support the same structures and image type.",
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

export async function bindEvaluation(host, state, api) {
  try {
    const request = comparisonRequest(state);
    host.textContent = "Checking held-out cases…";
    const check = await api(
      `/projects/${state.project.id}/evaluate/preview`,
      "POST",
      request,
    );
    if (!host.isConnected) return;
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
    host.textContent = `${count} held-out sample${count === 1 ? "" : "s"} · ${targetNames(state.project, check.label_ids)} · ${source}`;
    host.closest(".card").querySelector('[data-action="evaluate"]').disabled =
      false;
  } catch (error) {
    if (host.isConnected) host.textContent = error.message;
  }
}

// Button-driven learning uses the same API as assistant tools, without another model call.
export async function learningAction(name, id, ui) {
  const { state, api, modal, escapeHTML: esc, message, watch, safely } = ui;
  const prefix = `/projects/${state.project.id}`;
  if (name === "evaluate") {
    const projectId = state.project.id;
    const job = await api(
      `${prefix}/evaluate`,
      "POST",
      comparisonRequest(state),
    );
    state.page = "activity";
    safely(() => watch(job.id, projectId));
    await ui.refresh();
  } else if (name === "promote") {
    const evaluation = state.evaluations.find(
      (e) => e.id === (id || state.context.evaluation_id),
    );
    if (!evaluation?.eligible_labels.length)
      throw new Error(
        "Choose an evaluation with eligible targets before promoting a model.",
      );
    const model = state.models.find((m) => m.id === evaluation.candidate_id);
    const version = state.project.version;
    modal(
      "Change annotation defaults",
      `<p>Use <strong>${esc(modelTitle(state.models, model.id))}</strong> by default for these targets?</p><div class="checkboxes">${state.project.labels
        .filter((l) => evaluation.eligible_labels.includes(l.id))
        .map(
          (l) =>
            `<label><input type="checkbox" name="labels" value="${l.id}" checked>${esc(l.name)}</label>`,
        )
        .join("")}</div>`,
      async (form) => {
        const label_ids = form.getAll("labels").map(Number);
        if (!label_ids.length) throw new Error("Choose at least one target.");
        await api(`${prefix}/promote`, "POST", {
          evaluation_id: evaluation.id,
          label_ids,
          base_version: version,
        });
        message(
          `Annotation defaults updated to ${modelTitle(state.models, model.id)} for the selected targets.`,
        );
      },
      "Change defaults",
    );
  }
}
