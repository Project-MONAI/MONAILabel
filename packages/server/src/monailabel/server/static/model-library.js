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
  evaluationVersionOptions,
  evaluationVersionName,
} from "./evaluation-sets.js";
import { actionLabel, icon } from "./icons.js";
import { trainingSettingLabel } from "./training-settings.js";
import {
  counted,
  escapeHTML,
  badge,
  button,
  familyName,
  labelBadges,
  labelList,
  labelTagOf,
  labelTags,
  modelFamilies,
  modelTitle,
  shortDay,
  versionName,
} from "./ui.js";
import { availableTargets } from "./model-targets.js";
import { reviewItems } from "./review-items.js";
import {
  evaluationSelection,
  promptProtocolNote,
  scorable,
} from "./learning-controls.js";

// A day as New label states it, so that a comparison reads the same here and there.
export const day = (value) =>
  `${new Date(value).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  })} (UTC)`;
// The comparisons that New label made of a version on a label's held-out cases, newest
// first. No baseline is part of them, so they are no evaluation: the job keeps what
// each found, and the label's record keeps the rest.
const labelComparisons = (state, model) =>
  (state.jobs || [])
    .filter(
      (job) =>
        job.kind === "label_compare" &&
        job.status === "succeeded" &&
        job.result?.model_id === model.id,
    )
    .sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
export const latestEvaluation = (state, model) =>
  [...(state.evaluations || [])]
    .reverse()
    .find((e) => e.candidate_id === model.id);
// The held-out score of a version where it has one: the mean Dice of its latest
// evaluation, or what New label's latest comparison of it found, whichever is newer.
// An evaluation as it is read: a model is not scored on a case whose scored mask began
// as its own. The server works it out; without it the stored figures stand.
export const readingOf = (state, evaluation) =>
  (state.evaluationReadings || []).find(
    (reading) => reading.evaluation_id === evaluation?.id,
  );
// A null reading is deliberately unscored. Use stored means only for old responses.
export function evaluationMean(result, reading, side, digits = 3) {
  const mean = reading ? reading[`${side}_mean`] : result[side].mean_dice;
  return mean == null ? "Not scored" : mean.toFixed(digits);
}

export const evaluationJob = (state, result) =>
  state.jobs?.find(
    (job) => job.kind === "evaluate" && job.result?.evaluation_id === result.id,
  );

// What is known of a version on held-out cases: the mean Dice of its latest evaluation as
// it is read, or what New label's latest comparison of it found, whichever is newer, and
// the lowest Dice that one case has on its own. `evaluation` is set where the figures
// are an evaluation's.
export function heldOut(state, model) {
  const evaluation = latestEvaluation(state, model);
  const compared = labelComparisons(state, model)[0];
  const scores = Object.values(evaluation?.candidate?.per_class || {});
  const reading = readingOf(state, evaluation);
  const mean = reading
    ? reading.candidate_mean
    : (evaluation?.candidate?.mean_dice ??
      (scores.length
        ? scores.reduce((sum, score) => sum + Number(score), 0) / scores.length
        : null));
  if (
    compared &&
    (mean == null ||
      String(compared.created_at) > String(evaluation.created_at || ""))
  )
    return {
      dice: Number(compared.result.dice),
      lowest: compared.result.lowest_dice ?? null,
      evaluation: null,
    };
  // Without a reading the stored figures stand, each case's own among them.
  const each = (evaluation?.cases || [])
    .map((item) => item.candidate_dice)
    .filter((dice) => dice != null);
  const lowest = reading
    ? reading.candidate_lowest
    : each.length
      ? Math.min(...each)
      : null;
  return {
    dice: mean == null ? null : Number(mean),
    lowest: mean == null ? null : (lowest ?? null),
    evaluation: evaluation || null,
  };
}
const heldOutDice = (state, model) => heldOut(state, model).dice;
// One version as a menu names it: its held-out score where it has one, the day it was
// trained and the patient groups it was trained on. The score comes first, so that a
// narrow menu cuts the rest.
function versionText(state, family, version) {
  const dice = heldOutDice(state, version);
  return [
    versionName(family, version),
    dice == null ? "" : `Dice ${dice.toFixed(3)}`,
    shortDay(version.created_at),
    counted(version.training_groups?.length || 0, "group"),
  ]
    .filter(Boolean)
    .join(" · ");
}
// Versions of a model, newest first, as a menu that has `attributes`.
const versionSelect = (
  state,
  family,
  chosen,
  attributes,
  versions = family.versions,
) =>
  `<select ${attributes}>${[...versions]
    .reverse()
    .map(
      (version) =>
        `<option value="${escapeHTML(version.id)}" ${version.id === chosen?.id ? "selected" : ""}>${escapeHTML(versionText(state, family, version))}</option>`,
    )
    .join("")}</select>`;
// The same with its name above it, as the page shows it.
const versionMenu = (...args) =>
  `<label class="model-version">Version${versionSelect(...args)}</label>`;
// The version of a model that its window shows: the newest until another is chosen.
export const chosenVersion = (state, family) =>
  family.versions.find(
    (version) => version.id === state.modelVersions?.[family.key],
  ) || family.versions.at(-1);

const VISION = [
  "openai-polygons",
  "openai-chat-polygons",
  "anthropic-polygons",
];
// A remote adapter is still remote when its endpoint needs configuration.
const REMOTE = new Set([...VISION, "huggingface", "http-mask"]);
export const remoteModel = (model) => REMOTE.has(model.provider);
const TOTAL = ["totalsegmentator-ct", "totalsegmentator-mr"];
export const trained = (model) =>
  Boolean(model.snapshot_id || model.learner_id || model.mode);
const category = (model) =>
  ["vista3d", ...TOTAL].includes(model.provider)
    ? "radiology"
    : Boolean(model.interaction)
      ? "interactive"
      : VISION.includes(model.provider)
        ? "vision"
        : "other";
// What kind of model it is, as its card and its window say it.
export const modelKind = (model) =>
  trained(model)
    ? "Trained in this project"
    : VISION.includes(model.provider)
      ? "Vision-language model"
      : model.preset
        ? "Pretrained model"
        : "Added to this project";
// How one trained version began. A version that started from another version of the
// same model names it by its version: both have the model's name.
export function versionOrigin(state, model) {
  const found = state.models.find((item) => item.id === model.parent_id);
  const family =
    found?.learner_id && found.learner_id === model.learner_id
      ? modelFamilies(state.models).find((item) =>
          item.versions.includes(found),
        )
      : null;
  const parent = found && {
    name: family?.versions.length > 1 ? versionName(family, found) : found.name,
  };
  if (model.mode === "scratch") return "Trained from scratch";
  if (model.mode === "fine_tune")
    return parent ? `Fine-tuned from ${parent.name}` : "Fine-tuned model";
  if (model.mode === "continue")
    return parent ? `Continued from ${parent.name}` : "Continued training";
  return "Trained in this project";
}
// What a model takes and where it runs, in a few words.
export function modelScope(m) {
  if (TOTAL.includes(m.provider))
    return `${m.provider === "totalsegmentator-ct" ? "3D CT" : "3D MRI"} · 3 mm · local`;
  if (m.interaction)
    return m.interaction?.volume_only
      ? m.interaction.output_scopes.includes("full")
        ? "3D volume · local"
        : "Volume slice · local"
      : "2D / selected slice · local";
  if (m.provider === "vista3d") return "3D CT · local";
  if (m.provider === "nnunet-v2") return `3D ${m.config.modality} · nnU-Net v2`;
  if (m.provider === "monai-unet")
    return `${m.config.spatial_dims || 3}D U-Net`;
  if ([...VISION, "huggingface"].includes(m.provider))
    return "2D / selected slice";
  return m.provider === "pixel-gaussian"
    ? "Gaussian · local"
    : "2D / 3D mask service";
}
// The sign of a model beside its name, on its card and in its window.
export function modelSymbol(m) {
  const logo = !trained(m) && m.preset === "vista3d" ? "monai.ico" : null;
  const symbol = trained(m)
    ? "network"
    : m.provider === "totalsegmentator-mr"
      ? "magnet"
      : category(m) === "radiology"
        ? "scan"
        : m.interaction
          ? "segment"
          : category(m) === "vision"
            ? "vision"
            : "server";
  return {
    image: Boolean(logo),
    html: logo
      ? `<img src="/static/model-icons/${logo}" alt="" width="30" height="30">`
      : icon(symbol),
  };
}
// What a model segments, as the badges of its card: a fixed set by its size, prompts by
// their kind, and the project's own labels one by one in their colors.
export function modelCovers(state, m) {
  const fixed = TOTAL.includes(m.provider)
    ? m.provider === "totalsegmentator-ct"
      ? "117 labels"
      : "50 labels"
    : m.interaction
      ? "Box / point prompts"
      : m.read_only && m.provider === "vista3d"
        ? "CT anatomy"
        : VISION.includes(m.provider)
          ? "Prompt-defined labels"
          : "";
  return fixed ? badge(fixed) : labelBadges(state.project, m.label_ids);
}
// What a manager may do with a model from its card and from its window: one action, or
// the two of a model that was added, each as its words, its action and what it acts on.
// `note` says where the action leads.
export function modelActions(state, m, canManage) {
  if (!canManage) return { list: [], note: "" };
  const setup = state.learners.find((learner) => learner.id === m.learner_id);
  if (m.preset && m.connection_mode)
    return {
      list: [["Change provider", "model-provider", m.id]],
      note:
        m.connection_mode === "manual"
          ? "This project uses the provider that was selected for it"
          : "Automatic selection uses a connected provider that offers this model",
    };
  if (!m.preset)
    return setup
      ? {
          list: [["Manage model", "manage-training-model", setup.id]],
          note: "Training, evaluation set, rename and delete",
        }
      : {
          list: [
            ["Rename", "rename-model", m.id],
            ["Delete", "delete-model", m.id],
          ],
          note: "",
        };
  if (m.read_only && ["vista3d", ...TOTAL].includes(m.provider))
    return {
      list: [
        [
          'Create project model <span aria-hidden="true">→</span>',
          "derive-model",
          m.id,
        ],
      ],
      note: "Fine-tune a copy on this project’s reviewed masks",
    };
  return { list: [], note: "" };
}
// What a trained model's card says of its versions: how many there are and the newest,
// with its held-out Dice where it has one. One version is said by the day it was trained.
function versionsLine(state, family) {
  const latest = family.versions.at(-1);
  const dice = heldOutDice(state, latest);
  const score =
    dice == null ? "" : ` · Dice <strong>${dice.toFixed(3)}</strong>`;
  return `<p class="model-latest" data-model-versions>${
    family.versions.length > 1
      ? `${counted(family.versions.length, "version")} · latest <strong>${versionName(family, latest)}</strong>`
      : `Trained ${shortDay(latest.created_at)}`
  }${score}</p>`;
}

// A model chosen in a dialog from `list`: a menu with each model once, and a menu of the
// chosen model's versions where the list has several, newest first. The field `name`
// holds the version, and the menu of models is marked so that the dialog can draw both
// again when another model is chosen. `note` adds what a dialog says after a model's name.
export function modelPicker(
  state,
  list,
  chosen,
  name,
  label,
  note = () => "",
) {
  const families = modelFamilies(list, state.models);
  const family =
    families.find((item) => item.versions.some((m) => m.id === chosen)) ||
    families[0];
  const current =
    family.versions.find((m) => m.id === chosen) || family.versions.at(-1);
  const several = family.versions.length > 1;
  const models = families
    .map((item) => {
      const shown = item === family ? current : item.versions.at(-1);
      return `<option value="${escapeHTML(shown.id)}" ${item === family ? "selected" : ""}>${escapeHTML(familyName(state.models, item) + note(shown))}</option>`;
    })
    .join("");
  return {
    model: `<select data-model-picker="${name}"${several ? "" : ` name="${name}"`} aria-label="${label}">${models}</select>`,
    version: several
      ? versionSelect(
          state,
          family,
          current,
          `name="${name}" aria-label="Version of ${escapeHTML(current.name)}"`,
        )
      : "",
  };
}

export function modelLibrary(state, canManage, latestDecision) {
  const tab = state.modelsTab;
  const { activeSets, selectedSet, currentVersion } =
    evaluationSelection(state);
  const evaluationOptions = selectedSet
    ? evaluationVersionOptions(
        { ...state, evaluationSets: [selectedSet] },
        currentVersion?.id,
      )
    : "";
  const tabs = `<div class="tabs" role="group" aria-label="Model sections">${[
    ["annotation", "Annotation"],
    ["training", "Training"],
    ["evaluation", "Evaluation"],
  ]
    .map(
      ([id, label]) =>
        `<button data-action="model-tab" data-id="${id}" aria-pressed="${tab === id}" class="${tab === id ? "active" : ""}">${label}</button>`,
    )
    .join("")}</div>`;
  const location = state.modelLocation || "all";
  const query = state.searches?.models || "";
  const terms = query
    .trim()
    .toLocaleLowerCase()
    .replaceAll("_", " ")
    .split(/\s+/);
  function matches(family) {
    const m = family.versions.at(-1);
    if (location !== "all" && remoteModel(m) !== (location === "remote"))
      return false;
    if (!query.trim()) return true;
    const names = m.supported_targets || availableTargets(state, m) || [];
    const text = [
      familyName(state.models, family),
      m.provider,
      providerName(m),
      modelScope(m),
      ...names,
    ]
      .join(" ")
      .toLocaleLowerCase()
      .replaceAll("_", " ");
    return terms.every((term) => text.includes(term));
  }
  const predefined = state.models.filter((m) => m.preset && !trained(m));
  // One card for a model: what it is and what it covers. Its window has the rest, and
  // opens from the card wherever it is clicked outside a control.
  function card(family) {
    const m = family.versions.at(-1);
    const several = family.versions.length > 1;
    const name = familyName(state.models, family);
    const symbol = modelSymbol(m);
    const quick = modelActions(state, m, canManage()).list.map(
      ([text, action, id]) =>
        button(
          text,
          action,
          id,
          `model-text-action${action === "derive-model" ? " model-derive" : ""}`,
        ),
    );
    return `<article class="card" data-model-id="${escapeHTML(m.id)}"${several ? ` data-model-family="${escapeHTML(family.key)}"` : ""}>
      <div class="model-top"><span class="model-symbol${symbol.image ? " model-symbol-image" : ""}" aria-hidden="true">${symbol.html}</span><h3>${escapeHTML(name)}</h3></div>
      <p class="model-provenance">${escapeHTML(modelKind(m))} · Provider: ${escapeHTML(providerName(m))}${m.connection_mode ? ` · ${m.connection_mode === "manual" ? "Selected for this project" : "Automatic"}` : ""}</p>
      <div class="model-meta">${remoteModel(m) ? '<span class="badge remote-model">Remote inference</span>' : ""}${modelCovers(state, m)}${badge(modelScope(m))}${m.unreviewed_training ? badge("Trained on unreviewed predictions") : ""}</div>
      ${trained(m) ? versionsLine(state, family) : ""}
      <div class="model-card-footer">
        <button type="button" class="model-text-action model-open" data-action="model-window" data-id="${escapeHTML(m.id)}" aria-label="Details of ${escapeHTML(name)}">Details</button>
        ${quick.length > 1 ? `<div class="model-detail-actions">${quick.join("")}</div>` : quick.join("")}
      </div>
    </article>`;
  }
  function group(id, title, description, families) {
    const list = families.filter(matches);
    return list.length
      ? `<section class="model-group" aria-labelledby="model-group-${id}"><header class="model-group-header"><h2 id="model-group-${id}">${title}<span class="model-group-count" aria-label="${counted(list.length, "model")}">${list.length}</span></h2><p>${description}</p></header><div class="model-grid">${list.map(card).join("")}</div></section>`
      : "";
  }
  const accepted = (split) =>
    new Set(
      reviewItems(state)
        .filter(
          (a) => a.split === split && latestDecision(a)?.verdict === "accepted",
        )
        .map((a) => a.source_id || a.id),
    ).size;
  // A version with something to show under Evaluation: an evaluation of it, or a
  // comparison that New label made.
  const scored = (m) =>
    state.evaluations.some((e) => e.candidate_id === m.id) ||
    labelComparisons(state, m).length > 0;
  const groups =
    tab === "annotation"
      ? [
          group(
            "project",
            "Project models",
            "Trained or fine-tuned in this project.",
            modelFamilies(state.models.filter(trained), state.models),
          ),
          group(
            "added",
            "Added models",
            "Models and services connected to this project.",
            modelFamilies(state.models.filter((m) => !trained(m) && !m.preset)),
          ),
          group(
            "radiology",
            "Radiology segmentation",
            "Predefined models for CT and MRI anatomy.",
            modelFamilies(
              predefined.filter((m) => category(m) === "radiology"),
            ),
          ),
          group(
            "interactive",
            "Interactive segmentation",
            "Guide segmentation with boxes or points.",
            modelFamilies(
              predefined.filter((m) => category(m) === "interactive"),
            ),
          ),
          group(
            "vision",
            "Vision-language models",
            "Use text prompts to annotate images, slices and video frames.",
            modelFamilies(predefined.filter((m) => category(m) === "vision")),
          ),
          group(
            "other",
            "Other predefined models",
            "Additional annotation models.",
            modelFamilies(predefined.filter((m) => category(m) === "other")),
          ),
        ].join("")
      : "";
  const subtitle = {
    annotation: "Choose a model in your viewer or ask the assistant.",
    training: "Train a new version from accepted annotations.",
    evaluation:
      "Compare two models on the same cases, held out from training for both.",
  }[tab];
  return `<div class="section-heading"><p class="muted">${subtitle}</p><div class="toolbar">${canManage() && tab !== "evaluation" ? button("API keys", "credential") + button("Add model", "model", "", "primary") : ""}</div></div>
    ${tabs}
    ${tab === "evaluation" && state.missingReadings ? '<p role="status">Some scores are hidden while their references are unavailable. Refresh to try again.</p>' : ""}
    ${
      tab === "annotation" && state.models.length
        ? `<div class="list-filters model-filters">
      <label class="search-field">${icon("search")}<input type="search" aria-label="Search models in this project" data-search="models" placeholder="Search models, providers or labels" value="${escapeHTML(query)}"></label>
      <label><span class="sr-only">Inference location</span><select id="model-location" aria-label="Inference location">${[
        ["all", "All locations"],
        ["local", "Local only"],
        ["remote", "Remote only"],
      ]
        .map(
          ([key, text]) =>
            `<option value="${key}"${location === key ? " selected" : ""}>${text}</option>`,
        )
        .join("")}</select></label>
    </div>${groups || `<div class="empty"><p>No models match these filters.</p>${button("Reset filters", "reset-filters")}</div>`}`
        : ""
    }
    ${tab === "annotation" && !state.models.length ? '<div class="empty"><h3>No annotation models yet</h3><p>Connect a hosted model or an existing segmentation service.</p></div>' : ""}
    ${
      tab === "training"
        ? `<div class="section-heading"><div><h2>Training setups</h2><p class="muted">Accepted source files · ${accepted("train") + accepted("pool")}</p></div>${canManage() ? button("Create model", "model", "learner", "primary") : ""}</div>
    <div class="model-grid">${
      state.learners
        .map((l) => {
          const versions = state.models.filter((m) => m.learner_id === l.id);
          const completed = [...state.jobs]
            .reverse()
            .find(
              (j) =>
                j.kind === "train" &&
                j.request.learner_id === l.id &&
                j.status === "succeeded",
            );
          const running = state.jobs.some(
            (j) =>
              j.request.learner_id === l.id &&
              ["queued", "running"].includes(j.status),
          );
          return `<article class="card" data-learner-id="${l.id}"><div class="model-top"><h3>${escapeHTML(l.name)}</h3>${badge(running ? "training" : versions.length ? counted(versions.length, "trained version") : "Not trained")}</div><p>${escapeHTML(state.recipes.find((r) => r.id === l.recipe)?.name || l.recipe)} · ${labelTags(state.project, l.label_ids) || (l.inherit_targets ? "Choose organs when training" : "No targets")}</p><p class="muted">${["sam2", "medsam2"].includes(l.recipe) ? "Fine-tuned interactive model · box and point prompts" : ["monai-unet", "nnunet-v2", "vista3d", "totalsegmentator-ct", "totalsegmentator-mr"].includes(l.recipe) ? (l.recipe === "monai-unet" && l.config.spatial_dims === 2 ? "Local neural network · 2D images" : "Local neural network · scalar volumes") : "Intensity baseline · for checking the learning workflow"}</p><div class="toolbar">${canManage() && !running ? button("Start training", "start-training", l.id, "primary") : ""}${state.modelSplits.some((s) => s.learner_id === l.id) ? button("Evaluation set", "model-split", l.id) : ""}${completed ? button("Results", "job-details", completed.id) : ""}${canManage() && !running ? button("Rename", "rename-learner", l.id) + button("Delete", "delete-learner", l.id) : ""}</div><details><summary>Recommended training settings</summary><p class="muted">Override these when you start a training run.</p><dl class="details-list">${Object.entries(
            {
              ...state.recipes.find((r) => r.id === l.recipe)?.default_config,
              ...l.config,
            },
          )
            .map(
              ([key, value]) =>
                `<dt>${escapeHTML(trainingSettingLabel(key))}</dt><dd>${escapeHTML(typeof value === "object" ? JSON.stringify(value) : value)}</dd>`,
            )
            .join("")}</dl></details></article>`;
        })
        .join("") ||
      '<div class="empty"><h3>No training setups yet</h3><p>Choose a label of this project to train a model. Each model keeps its own training and validation split.</p></div>'
    }</div>`
        : ""
    }
    ${
      tab === "evaluation"
        ? `<section class="card"><div class="section-heading"><h2>Compare models</h2>${button("Manage evaluation sets", "evaluation-sets")}</div>${activeSets.length ? `<label>Evaluation set<select data-context="evaluation_set_id" aria-label="Evaluation set"><option value="" ${selectedSet ? "" : "selected"} disabled>Choose an evaluation set</option>${activeSets.map((s) => `<option value="${s.id}" ${selectedSet?.id === s.id ? "selected" : ""}>${escapeHTML(s.name)}</option>`).join("")}</select></label>` : ""}${selectedSet && state.evaluationVersions.filter((v) => v.evaluation_set_id === selectedSet.id).length > 1 ? `<details ${currentVersion ? "open" : ""}><summary>Evaluation options</summary><label>Reference version<select data-context="evaluation_version_id" aria-label="Reference version"><option value="">Latest saved version</option>${evaluationOptions}</select></label></details>` : ""}<div class="comparison-selectors">${modelChoice(state, "model_id", "Model to evaluate")}${modelChoice(state, "baseline_id", "Compare against")}</div>${canManage() ? `<div class="comparison-check" data-comparison-check role="status"></div><div class="toolbar"><button type="button" class="primary" data-action="evaluate" disabled>${actionLabel("Compare models", "compare")}</button></div>` : ""}</section>${modelFamilies(state.models)
            .filter((family) => family.versions.some(scored))
            .map((family) => {
              // One card for the model, with the versions that have a score: the
              // newest of them until another is chosen. What is chosen here is kept
              // apart from the version that the model's card shows under Annotation,
              // which may have no score.
              const versions = family.versions.filter(scored);
              const key = `evaluation:${family.key}`;
              const m =
                versions.find(
                  (version) => version.id === state.modelVersions?.[key],
                ) || versions.at(-1);
              const name = familyName(state.models, family);
              const one = versions.length === 1 && family.versions.length > 1;
              return `<article class="card" data-evaluated-model="${escapeHTML(m.id)}"><h3>${escapeHTML(one ? `${name} · ${versionName(family, m)}` : name)}</h3>${versions.length > 1 ? versionMenu(state, family, m, `data-model-version="${escapeHTML(key)}" aria-label="Evaluated version of ${escapeHTML(name)}"`, versions) : ""}${evaluationDetails(state, m)}</article>`;
            })
            .join("")}`
        : ""
    }
    `;
}
export function providerName(model) {
  if (!model.config.url) return remoteModel(model) ? "Remote service" : "Local";
  try {
    const host = new URL(model.config.url).hostname;
    if (host === "inference-api.nvidia.com") {
      const route = String(model.config.model || "")
        .split("/")
        .slice(0, -1)
        .join("/");
      return route ? `NVIDIA · ${route}` : "NVIDIA";
    }
    return (
      {
        "api.openai.com": "OpenAI",
        "api.anthropic.com": "Anthropic (Claude)",
        "generativelanguage.googleapis.com": "Google (Gemini)",
      }[host] || host
    );
  } catch {
    return "Custom service";
  }
}
// A model is chosen once and its version beside it, the newest unless another is
// chosen, so that the versions of one model do not fill the list.
function modelChoice(state, key, label) {
  const families = modelFamilies(state.models.filter(scorable), state.models);
  const current = state.context[key];
  const family = families.find((item) =>
    item.versions.some((version) => version.id === current),
  );
  const models = families
    .map(
      (item) =>
        `<option value="${escapeHTML(item === family ? current : item.versions.at(-1).id)}" ${item === family ? "selected" : ""}>${escapeHTML(familyName(state.models, item))}</option>`,
    )
    .join("");
  const versions =
    family && family.versions.length > 1
      ? versionMenu(
          state,
          family,
          family.versions.find((version) => version.id === current),
          `data-context-version="${key}" aria-label="Version of the ${label === "Compare against" ? "model to compare against" : "model to evaluate"}"`,
        )
      : "";
  return `<div class="model-choice"><label>${label}<select data-context="${key}" aria-label="${label}"><option value="">Select a model</option>${models}</select></label>${versions}</div>`;
}
// What New label found when it compared a version on a label's held-out cases.
export function comparisonDetails(state, model) {
  const [latest, ...earlier] = labelComparisons(state, model);
  if (!latest) return "";
  const found = latest.result;
  // In a sentence: the name stands on the line of the words that follow it.
  const label = labelList([
    labelTagOf(
      state.project,
      latest.request?.label_id,
      `Label ${latest.request?.label_id}`,
    ),
  ]);
  const first =
    found.first_dice == null
      ? ""
      : ` · first annotations ${Number(found.first_dice).toFixed(3)} on ${counted(found.first_cases, "case")}`;
  return `<p><strong>New label comparison</strong> · held-out cases, no baseline</p>
    <p class="muted" data-label-comparison>${label} · Dice ${Number(found.dice).toFixed(3)} on ${counted(found.held_out_cases, "held-out case")} in ${counted(found.held_out_groups, "patient group")} · ${day(latest.created_at)}${first}<br>${earlier.length ? `${counted(earlier.length, "earlier comparison")} of this version. ` : ""}Overview → New label → Record has every comparison of the label and the score each needed.</p>`;
}
// One side's Dice on one label. A model's Dice on a mask that began as its own is
// agreement with itself, so it is said on which cases the figure stands, or that the
// model is not scored and why.
export function scoreCell(stored, side, of) {
  if (!side) return Number(stored).toFixed(3);
  const one = side.own === 1;
  if (side.dice == null)
    return side.cases
      ? `Not scored<small>the accepted ${one ? "mask" : "masks"} of ${side.own} of these ${of} cases began as its own, and this comparison kept one score for all labels of a case</small>`
      : `Not scored<small>the accepted ${of === 1 ? "mask of this case" : "masks of these cases"} began as its own</small>`;
  const figure = Number(side.dice).toFixed(3);
  if (side.own)
    return `${figure}<small>on the ${counted(side.cases, "case")} whose accepted ${side.cases === 1 ? "mask" : "masks"} did not begin as its own</small>`;
  // Left out for the other model, a case is no part of the comparison.
  return side.cases < of
    ? `${figure}<small>on the ${counted(side.cases, "case")} that this model is scored on</small>`
    : figure;
}
// The rows of an evaluation's table: each label with each side's Dice as it is read.
export function scoreRows(state, result) {
  const reading = readingOf(state, result);
  return Object.entries(result.candidate.per_class)
    .map(
      ([id, score]) =>
        `<tr><td>${labelTagOf(state.project, id)}</td><td>${scoreCell(score, reading?.candidate[id], reading?.cases)}</td><td>${scoreCell(result.baseline.per_class[id], reading?.baseline[id], reading?.cases)}</td></tr>`,
    )
    .join("");
}
// The evaluation set of an evaluation and how many cases it held out.
export function heldOutCases(state, result) {
  const cases = new Set(result.validation_assets).size;
  return `${escapeHTML(evaluationVersionName(state, result.evaluation_version_id))} · ${cases} held-out ${cases === 1 ? "case" : "cases"}`;
}
function evaluationDetails(state, model) {
  if (!scorable(model)) return "";
  const result = latestEvaluation(state, model);
  const compared = comparisonDetails(state, model);
  if (!result)
    return compared || '<p class="muted">No held-out evaluation yet.</p>';
  const reading = readingOf(state, result);
  const job = evaluationJob(state, result);
  const lowest = reading?.candidate_lowest;
  const metric = (label, value) =>
    `<div><dt>${label}</dt><dd>${value}</dd></div>`;
  // Subtract only comparable means. Removing a case can change both the
  // population and the way individual case scores are combined.
  const paired =
    reading?.candidate_mean != null &&
    reading.baseline_mean != null &&
    !reading.candidate_excluded?.length &&
    !reading.baseline_excluded?.length &&
    Object.values(reading.baseline).every((side) => side.cases === reading.cases);
  const delta = paired ? reading.candidate_mean - reading.baseline_mean : 0;
  const difference = Math.abs(delta) < 0.00005
    ? "0.0000"
    : `${delta > 0 ? "+" : ""}${delta.toFixed(4)}`;
  const summary = reading || result.candidate.mean_dice != null
    ? `<div class="evaluation-summary"><dl>
        ${metric("Mean Dice", evaluationMean(result, reading, "candidate", 4))}
        ${metric("Baseline", evaluationMean(result, reading, "baseline", 4))}
        ${paired ? metric("Difference", difference) : ""}
        ${lowest == null ? "" : metric("Lowest case", lowest.toFixed(4))}
      </dl>${job ? button("Inspect cases", "job-details", job.id) : ""}</div>`
    : "";
  return `${summary}<p><strong>Held-out Dice</strong> · 0–1, higher is better</p>
    <table class="score-table"><thead><tr><th>Label</th><th>This model</th><th>Baseline</th></tr></thead><tbody>${scoreRows(state, result)}</tbody></table>
    <p class="muted">${heldOutCases(state, result)} · Baseline: ${escapeHTML(modelTitle(state.models, result.baseline_id))}</p>${promptProtocolNote(result)}${compared}`;
}
