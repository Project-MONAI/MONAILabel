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

// The window of a model, which its card on Models opens. The card says what the model is
// and what it covers. The window has the rest in groups: where it runs, the labels it
// annotates, the versions of a trained model with the comparison of the chosen one, and
// what a manager may do with it.

import { weightTerms } from "./agents.js";
import { icon } from "./icons.js";
import { promptProtocolNote, scorable } from "./learning-controls.js";
import {
  chosenVersion,
  comparisonDetails,
  day,
  heldOut,
  heldOutCases,
  latestEvaluation,
  modelActions,
  modelKind,
  modelScope,
  modelSymbol,
  providerName,
  remoteModel,
  scoreRows,
  trained,
  versionOrigin,
} from "./model-library.js";
import { availableTargets, targetCatalog } from "./model-targets.js";
import {
  badge,
  button,
  counted,
  escapeHTML,
  familyName,
  labelTags,
  modelFamilies,
  modelTitle,
  nameTag,
  shortDay,
  targetNames,
  versionName,
} from "./ui.js";

// More names than this are a list to look through, with a field to find one.
const FEW = 12;
const FIXED = ["vista3d", "totalsegmentator-ct", "totalsegmentator-mr"];
const link = (href, text) =>
  `<a href="${escapeHTML(href)}" target="_blank" rel="noopener noreferrer">${text}</a>`;

// The model that a card or an open window is of, by one of its versions or by its key.
export const modelFamily = (state, id) =>
  modelFamilies(state.models).find(
    (family) =>
      family.key === id || family.versions.some((model) => model.id === id),
  );

const group = (title, body, { count = null, aside = "", cls = "" } = {}) =>
  `<section class="model-window-group${cls ? ` ${cls}` : ""}"><header><h3>${title}${count == null ? "" : `<span class="model-group-count" data-label-count>${count}</span>`}</h3>${aside}</header>${body}</section>`;
const facts = (rows, cls = "model-facts") =>
  `<dl class="${cls}">${rows
    .filter(Boolean)
    .map(([name, value]) => `<div><dt>${name}</dt><dd>${value}</dd></div>`)
    .join("")}</dl>`;

// Where a model runs and what it is made of. `narrow` is a model whose few labels stand
// beside this group: its facts are one list.
function about(state, m, narrow) {
  const recipe = state.recipes.find((item) => item.id === m.provider);
  const url = m.config.url;
  const documentation = m.interaction
    ? `https://github.com/${
        m.provider === "sam2"
          ? "facebookresearch/sam2"
          : m.provider === "nninteractive"
            ? "MIC-DKFZ/nnInteractive"
            : "bowang-lab/MedSAM2"
      }`
    : recipe?.documentation_url;
  const license = {
    "totalsegmentator-ct":
      "Apache-2.0 · Local inference and fine-tuning. Weights download on first use.",
    "totalsegmentator-mr":
      "Apache-2.0 · Local inference and fine-tuning. Weights download on first use.",
    vista3d: `${link("https://huggingface.co/MONAI/vista3d/blob/c6dbe159632a4767696e09f91d74d729b82e73e6/LICENSE", "Weight license ↗")}: noncommercial research/evaluation only, including fine-tuned weights.`,
    nninteractive: `${weightTerms.nninteractive} Downloads on first use.`,
    medsam2: weightTerms.medsam2,
  }[m.provider];
  const provider = ["Provider", escapeHTML(providerName(m))];
  const connection = m.connection_mode && [
    "Connection",
    m.connection_mode === "manual" ? "Selected for this project" : "Automatic",
  ];
  const weights = !url && !remoteModel(m) && [
    "Weights",
    m.read_only
      ? "Pinned shared weights · reused locally"
      : "Local project checkpoint",
  ];
  const id = [
    "Model ID",
    `<code>${escapeHTML(m.config.model || m.provider)}</code>`,
  ];
  const endpoint = url && [
    "Inference URL",
    `<code class="model-endpoint">${escapeHTML(url)}</code>`,
  ];
  const source = documentation && [
    "Documentation",
    link(documentation, "Original model documentation ↗"),
  ];
  const terms = license && ["License", license];
  // Short facts stand on the left and the long ones on the right.
  const left = [provider, connection, !url && id, source];
  const right = [url ? id : weights, endpoint, terms];
  const lists =
    narrow || !right.some(Boolean)
      ? facts([provider, connection, weights, id, endpoint, source, terms])
      : `<div class="model-facts-columns">${facts(left)}${facts(right)}</div>`;
  return group(
    "About",
    lists +
      (remoteModel(m) ? '<p class="remote-notice">Remote inference sends image data to the configured endpoint. Check the provider and URL before use.</p>' : "") +
      (m.preset === "gemini-flash" && m.connection_mode === "automatic"
        ? '<p class="muted small">For Gemini 4, automatic selection prefers Carbon when a connected provider offers it with image support. Otherwise it uses the next compatible model.</p>'
        : ""),
  );
}

// What a model annotates. `beside` is set for a few labels of the project, which stand
// beside the group About. A long list is bounded, and has a field to find a name in it.
function labels(state, family, m) {
  if (m.interaction)
    return {
      beside: false,
      html: group(
        "Labels",
        `<p class="model-window-labels">${badge("Box / point prompts")}</p><p class="muted">${
          m.state_key
            ? `Fine-tuned on ${escapeHTML(targetNames(state.project, m.label_ids))}. Name a target and select its box or points in the viewer. It segments one image, region, frame or slice at a time; use ${m.provider === "sam2" ? "SAM 2.1" : "MedSAM2"} to propagate through a volume or video.`
            : "Name a target and select its box or points in the viewer. One object per request; labels are not restricted to a fixed organ list. MedSAM2 propagates a seed slice; nnInteractive uses prompts across a CT/MRI volume. SAM 2.1 and MedSAM2 can be fine-tuned into a project model under Training; nnInteractive is inference only."
        }</p>`,
      ),
    };
  const targets = availableTargets(state, m);
  if (targets === null)
    return {
      beside: false,
      html: group(
        "Labels",
        `<p class="model-window-labels">${badge("Prompt-defined labels")}</p><p class="muted">Labels are defined in your annotation prompt. Name them where masks are generated.</p>`,
      ),
    };
  if (!targets)
    return {
      beside: false,
      html: group(
        "Labels",
        '<p class="muted">The list of labels is loading. Refresh to try again.</p>',
      ),
    };
  const fixed =
    FIXED.includes(m.provider) && (m.read_only || m.inherit_targets);
  if (fixed || targets.length > FEW) {
    const names = targetCatalog(state, m);
    const numbered = names.some((item) => item.classId != null);
    return {
      beside: false,
      html: group(
        "Labels",
        `<div class="label-catalog" tabindex="0" role="group" aria-label="Supported labels"><ul>${names
          .map(
            (item) =>
              `<li data-label-name="${escapeHTML(item.name.toLowerCase())}"${item.classId == null ? "" : ` data-class-id="${escapeHTML(item.classId)}"`}>${nameTag(item.name, item.color)}${numbered ? `<span class="class-id">${escapeHTML(item.classId ?? "—")}</span>` : ""}</li>`,
          )
          .join(
            "",
          )}</ul><p class="muted" data-no-label hidden>No matching labels</p></div>${
          m.state_key
            ? `<p class="muted small">Trained labels: ${labelTags(state.project, m.label_ids)}</p>`
            : ""
        }`,
        {
          count: names.length,
          aside: `<p class="muted small">${m.provider === "vista3d" && fixed ? "What the original bundle segments by default." : "What this annotation model segments."}</p><label class="label-find">${icon("search")}<input type="search" data-label-find placeholder="${numbered ? "Find a label or class ID…" : "Find a label…"}" aria-label="Find a label" autocomplete="off"></label>`,
          cls: "catalog",
        },
      ),
    };
  }
  const same = family.versions.every(
    (version) =>
      version.label_ids.length === m.label_ids.length &&
      version.label_ids.every((id) => m.label_ids.includes(id)),
  );
  const note = !trained(m)
    ? "What this annotation model segments."
    : family.versions.length === 1
      ? "The labels this model was trained on."
      : same
        ? "The labels this model was trained on. Every version annotates the same ones."
        : `The labels ${versionName(family, m)} was trained on.`;
  return {
    beside: true,
    html: group(
      "Labels",
      `<p class="model-window-labels">${labelTags(state.project, m.label_ids) || '<span class="muted">No label of this project</span>'}</p><p class="muted small">${note}</p>`,
      { count: targets.length },
    ),
  };
}

// The model as the baseline of the next comparison under Evaluation: the way to choose
// it, or that it is chosen.
const baseline = (state, m) =>
  !scorable(m)
    ? ""
    : state.context?.baseline_id === m.id
      ? `<span class="baseline-chosen" data-baseline-chosen>${icon("check")}Evaluation baseline</span>`
      : button(
          "Use as evaluation baseline",
          "baseline",
          m.id,
          "model-text-action",
        );

// The latest evaluation of a model on held-out cases: each label's Dice beside the
// baseline's as they are read, on which cases, and what New label compared. `column`
// names the model's own figures.
function comparison(state, m, column) {
  const result = latestEvaluation(state, m);
  const compared = comparisonDetails(state, m);
  if (!result)
    return (
      compared ||
      '<p class="muted">No held-out evaluation yet. Compare it with another model under Evaluation.</p>'
    );
  const { lowest, evaluation } = heldOut(state, m);
  return `<table class="score-table"><thead><tr><th>Label</th><th>${column}</th><th>Baseline · ${escapeHTML(modelTitle(state.models, result.baseline_id))}</th></tr></thead><tbody>${scoreRows(state, result)}</tbody></table>
    <p class="score-caption">${heldOutCases(state, result)}${evaluation && lowest != null ? ` · lowest case ${Number(lowest).toFixed(3)}` : ""}</p>${promptProtocolNote(result)}${compared}`;
}

// The versions of a trained model, newest first, to choose one from, and under them what
// is known of the chosen one.
function versions(state, family, m) {
  const name = familyName(state.models, family);
  const several = family.versions.length > 1;
  const rows = [...family.versions]
    .reverse()
    .map((version) => {
      const { dice, lowest } = heldOut(state, version);
      const groups = version.training_groups?.length || 0;
      const on = groups ? counted(groups, "patient group") : "—";
      const when = version.created_at ? shortDay(version.created_at) : "—";
      const number = versionName(family, version);
      const score =
        dice == null
          ? `<span class="dice none">${latestEvaluation(state, version) ? "Not scored" : "Not compared yet"}</span>`
          : `<span class="dice"><svg class="dice-bar" viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true"><rect width="${(Math.max(0, Math.min(1, dice)) * 100).toFixed(1)}" height="8"/></svg><strong>${dice.toFixed(3)}</strong></span>`;
      const said = [
        `Version ${number.slice(1)}`,
        `trained ${when}`,
        groups ? `on ${on}` : "",
        dice == null ? "" : `held-out Dice ${dice.toFixed(3)}`,
        lowest == null ? "" : `lowest case ${Number(lowest).toFixed(3)}`,
      ]
        .filter(Boolean)
        .join(", ");
      return `<label class="version-row"><input type="radio" name="model-window-version" value="${escapeHTML(version.id)}" data-window-version="${escapeHTML(family.key)}" aria-label="${escapeHTML(said)}" ${version.id === m.id ? "checked" : ""}>
        <span class="version-name">${number}</span><span class="version-when">${when}</span><span class="version-on">${on}</span>${score}<span class="lowest${lowest == null ? " none" : ""}">${lowest == null ? "—" : Number(lowest).toFixed(3)}</span></label>`;
    })
    .join("");
  // Whether the chosen version has a comparison to show.
  const shown =
    scorable(m) &&
    Boolean(latestEvaluation(state, m) || comparisonDetails(state, m));
  const detail = `<div class="version-detail" data-version-detail="${escapeHTML(m.id)}">
      <header><h4>Version ${versionName(family, m).slice(1)}</h4>${m.unreviewed_training ? badge("Trained on unreviewed predictions") : ""}${shown ? '<p class="muted small">Its comparison on cases held out from its training</p>' : ""}${baseline(state, m)}</header>
      <div class="version-columns">
        <div class="version-comparison">${scorable(m) ? comparison(state, m, "This version") : ""}</div>
        ${facts(
          [
            ["How it began", escapeHTML(versionOrigin(state, m))],
            m.created_at && ["Trained", day(m.created_at)],
            m.training_groups?.length && [
              "Trained on",
              counted(m.training_groups.length, "patient group"),
            ],
          ],
          "version-facts",
        )}
      </div>
    </div>`;
  return group(
    "Versions",
    `<div class="version-list" role="radiogroup" aria-label="Version of ${escapeHTML(name)}">
      <div class="version-head" aria-hidden="true"><span></span><span>Version</span><span>Trained</span><span>Trained on</span><span>Held-out Dice</span><span>Lowest case</span></div>
      ${rows}
    </div>${detail}`,
    {
      count: family.versions.length,
      aside: `<p class="muted small">Held-out Dice · 0–1, higher is better.${several ? " Choose a version to see its comparison." : ""}</p>`,
      cls: "versions",
    },
  );
}

// The held-out comparison of a model that has no versions.
function compared(state, m) {
  if (!scorable(m)) return "";
  const control = baseline(state, m);
  return latestEvaluation(state, m) || comparisonDetails(state, m)
    ? group(
        "Held-out comparison",
        `<div class="model-comparison">${comparison(state, m, "This model")}</div>`,
        {
          aside: `<p class="muted small">Held-out Dice · 0–1, higher is better</p>${control}`,
        },
      )
    : group(
        "Held-out comparison",
        `<div class="comparison-empty"><p class="muted">No held-out evaluation yet. Compare it with another model under Evaluation.</p>${control}</div>`,
      );
}

// The window of one model as its parts: the sign, name and kind of its heading, its
// groups and its foot. A trained model is shown by the version that was chosen in the
// window, the newest until then.
export function modelWindow(state, family, canManage) {
  const m = chosenVersion(state, family);
  const latest = family.versions.at(-1);
  const named = labels(state, family, m);
  const top = about(state, m, named.beside);
  const { list, note } = modelActions(state, latest, canManage);
  return {
    key: family.key,
    title: familyName(state.models, family),
    symbol: modelSymbol(m),
    kind: `${modelKind(m)} · ${modelScope(m)}`,
    body:
      (named.beside
        ? `<div class="model-window-columns">${top}${named.html}</div>`
        : top + named.html) +
      (trained(m) ? versions(state, family, m) : compared(state, m)),
    footer: `${list.map(([text, action, id]) => button(text, action, id, "secondary")).join("")}${note ? `<span class="footer-note">${note}</span>` : ""}<button type="button" class="primary" data-action="close-dialog">Done</button>`,
  };
}

// Show the names of a long list that the field above it finds: by a part of the name,
// or by the class ID where the text is a number and the model numbers its classes.
export function filterLabels(root) {
  const find = root.querySelector("[data-label-find]");
  if (!find) return;
  const text = find.value.trim().toLowerCase();
  const items = [...root.querySelectorAll(".label-catalog li")];
  const byId =
    /^\d+$/.test(text) && items.some((item) => item.dataset.classId != null);
  let shown = 0;
  for (const item of items) {
    const match = byId
      ? Number(item.dataset.classId) === Number(text)
      : item.dataset.labelName.includes(text);
    item.hidden = !match;
    shown += match;
  }
  root.querySelector(".catalog [data-label-count]").textContent = text
    ? `${shown} of ${items.length}`
    : String(items.length);
  root.querySelector("[data-no-label]").hidden = shown > 0;
}
