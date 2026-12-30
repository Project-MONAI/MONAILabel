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

import { counted, escapeHTML as esc, labelDot } from "./ui.js";

function splitPreview(percentage, count, grouped, includeMasks) {
  // Only the importer knows how many groups remain in the selected range.
  // For one image per group, preview the same rounding on the requested count.
  const byCount = count !== null && !grouped;
  const held = byCount
    ? Math.min(count - 1, Math.ceil((count * percentage) / 100))
    : percentage;
  const portion = (n) => (byCount ? counted(n, "image") : `${n}%`);
  return `<span><strong>${portion((byCount ? count : 100) - held)} for annotation</strong>${includeMasks ? "Images + labels for review" : "Images only"}</span>
    <span><strong>${portion(held)} for evaluation</strong>Images + labels · Excluded from training</span>`;
}

export async function importDatasetTemplate(ui) {
  const { state, api, modal, field, selectField, watch, safely } = ui;
  const projectId = state.project.id;
  const catalog = await api(`/projects/${projectId}/dataset-templates`);
  modal(
    "Import sample dataset",
    '<div class="dataset-import-choices">' +
      selectField(
        "From where to import",
        "template_id",
        ["Radiology", "Pathology", "Endoscopy", "Video"]
          .map(
            (category) =>
              `<optgroup label="${category}">${catalog
                .filter((t) => t.category === category)
                .map((t) => `<option value="${t.id}">${esc(t.name)}</option>`)
                .join("")}</optgroup>`,
          )
          .join(""),
      ) +
      selectField(
        "Dataset use",
        "split",
        '<option value="pool">Annotation & training</option><option value="combined">Annotation + evaluation</option><option value="validation">Evaluation only</option>',
      ) +
      '<div id="dataset-content-choice"></div><div id="dataset-amount-choice"></div>' +
      '</div><div id="dataset-template-options"></div>',
    async (form) => {
      const template = catalog.find((t) => t.id === form.get("template_id"));
      if (!template.importable)
        throw new Error("Use the dataset website to download this collection.");
      const isVideo = template.kind === "video";
      const evaluation = !isVideo && form.get("split") === "validation";
      const combined = !isVideo && form.get("split") === "combined";
      const includeMasks = evaluation || form.get("include_masks") === "yes";
      const allSamples = form.get("amount") === "all";
      const targets = includeMasks || combined ? form.getAll("targets") : [];
      if (
        (includeMasks || combined) &&
        template.targets.length &&
        !targets.length
      )
        throw new Error("Choose the labels to import.");
      if (targets.length > 31)
        throw new Error("Choose up to 31 labels for one project.");
      const job = await api(`/projects/${projectId}/dataset-imports`, "POST", {
        template_id: template.id,
        include_masks: includeMasks,
        targets,
        split: evaluation ? "validation" : "pool",
        evaluation_percentage: combined
          ? Number(form.get("evaluation_percentage"))
          : null,
        evaluation_set_id:
          evaluation || combined ? form.get("evaluation_set") || null : null,
        section:
          !evaluation && !combined && form.get("include_masks") === "test"
            ? "test"
            : "training",
        offset: allSamples ? 0 : Number(form.get("skip") || 0),
        limit: allSamples ? null : Number(form.get("limit") || 1),
        channel: Number(form.get("channel") || 0),
      });
      state.page = "activity";
      safely(() => watch(job.id, projectId));
    },
    "Import samples",
  );
  const form = document.querySelector("#action-form");
  const attribution = (template) =>
    `<p><a href="${esc(template.source_url)}" target="_blank" rel="noopener">Dataset website ↗</a> · ${esc(template.license)}` +
    (template.labels_url
      ? ` · <a href="${esc(template.labels_url)}" target="_blank" rel="noopener">List of labels ↗</a>`
      : "") +
    (template.license_url
      ? ` · <a href="${esc(template.license_url)}" target="_blank" rel="noopener">Usage terms ↗</a>`
      : "") +
    "</p>" +
    (template.citation
      ? `<p class="muted">${esc(template.citation)}</p>`
      : "") +
    (template.grouping ? `<p class="muted">${esc(template.grouping)}</p>` : "");
  function renderOptions() {
    const template = catalog.find(
      (t) => t.id === form.elements.template_id.value,
    );
    const size =
      template.download_bytes >= 1e9
        ? `${(template.download_bytes / 1e9).toFixed(1)} GB`
        : `${(template.download_bytes / 1e6).toFixed(1)} MB`;
    const isVideo = template.kind === "video";
    // Kvasir frames have no patient IDs and share a single source group.
    const canSplit =
      template.importable &&
      template.has_masks &&
      !isVideo &&
      template.id !== "kvasir-instrument";
    const combinedOption = form.querySelector(
      '[name="split"] option[value="combined"]',
    );
    combinedOption.hidden = combinedOption.disabled = !canSplit;
    // The ten original Decathlon tasks start with a labeled holdout. Do not
    // carry that choice over when the user switches to a different collection.
    if (canSplit && /^Task\d{2}_/.test(template.id))
      form.elements.split.value = "combined";
    else if (form.elements.split.value === "combined")
      form.elements.split.value = "pool";
    form.elements.split.onchange = null;
    const amountChoice = document.querySelector("#dataset-amount-choice");
    amountChoice.innerHTML = "";
    form.elements.split.disabled = isVideo;
    form.elements.split.options[0].textContent = isVideo
      ? "Annotation only"
      : "Annotation & training";
    if (isVideo) {
      form.elements.split.value = "pool";
      document.querySelector("#dataset-content-choice").innerHTML = selectField(
        "What to import",
        "include_masks",
        '<option value="no">Video clip only</option>',
      );
      document.querySelector("#dataset-template-options").innerHTML =
        `<p>${esc(template.description)}</p>` +
        attribution(template) +
        `<p class="muted">${template.cached ? "Already downloaded." : `Downloads ${size}.`}</p>` +
        '<p id="dataset-import-summary" role="status">Imports one clip into Datasets. Open CVAT to draw and save instrument tracks, then submit them for review.</p>' +
        '<p class="muted">No reference tracks are included. Accepted polygon annotations can train a segmentation model; boxes alone cannot. Repeating the import preserves your annotations and CVAT drafts.</p>';
      form.querySelector('[type="submit"]').disabled = !template.importable;
      return;
    }
    const isArchive = template.id !== "openslide-cmu-small";
    const download = template.cached
      ? "Already downloaded."
      : `Downloads ${size}${isArchive ? ", even for a few samples" : ""}.`;
    if (isArchive && template.importable)
      amountChoice.innerHTML = selectField(
        "How much to import",
        "amount",
        '<option value="sample">Quick start · 5 samples</option><option value="all">All samples</option>',
      );
    const hasTestImages = template.sections.includes("test");
    const normalize = (name) => name.toLowerCase().replaceAll("_", " ");
    const projectTargets = template.targets.filter((target) =>
      state.project.labels.some(
        (label) => label.id && normalize(label.name) === normalize(target),
      ),
    );
    // A label of the project in its own color, any other name in its standard one.
    const colorOf = (target) =>
      state.project.labels.find(
        (label) => label.id && normalize(label.name) === normalize(target),
      )?.color || template.target_colors?.[target];
    const defaultTargets = projectTargets.length
      ? projectTargets.slice(0, 31)
      : template.targets.filter((target) =>
          ["liver", "spleen"].includes(target),
        );
    document.querySelector("#dataset-content-choice").innerHTML = selectField(
      "What to import",
      "include_masks",
      template.importable
        ? `<option value="no">Images only</option>` +
            (template.has_masks
              ? `<option value="yes">Images + labels</option>`
              : "") +
            (hasTestImages
              ? '<option value="test">Test images only (no labels)</option>'
              : "")
        : "<option>Download from dataset website</option>",
    );
    form.elements.include_masks.disabled = !template.importable;
    document.querySelector("#dataset-template-options").innerHTML =
      (template.importable
        ? '<div class="dataset-import-choices"><div id="template-percentage" hidden>' +
          field(
            "Reserve for evaluation (%)",
            "evaluation_percentage",
            "number",
            'required min="1" max="99" value="20" disabled',
          ) +
          "</div>" +
          '<div id="template-evaluation-set" hidden>' +
          selectField(
            "Evaluation set",
            "evaluation_set",
            '<option value="">' +
              esc(template.name) +
              " evaluation (automatic)</option>" +
              state.evaluationSets
                .filter((s) => !s.archived)
                .map((s) => `<option value="${s.id}">${esc(s.name)}</option>`)
                .join(""),
          ) +
          '</div></div><p id="dataset-import-summary" role="status"></p><p id="dataset-mask-summary" class="muted" hidden></p>' +
          '<details id="dataset-advanced"><summary>Advanced options</summary>' +
          (isArchive
            ? '<div class="form-grid">' +
              field(
                "Number of samples",
                "limit",
                "number",
                'required min="1" max="2000" value="5"',
              ) +
              field(
                "Skip this many samples",
                "skip",
                "number",
                'required min="0" max="10000" value="0"',
              ) +
              '</div><p class="muted">Imports a subset in a stable order. TNBC samples different patients first; other datasets use filename order. To try the next 5 samples, skip the first 5.</p>'
            : "") +
          (template.channels.length
            ? selectField(
                "Image type (modality)",
                "channel",
                template.channels
                  .map((c, i) => `<option value="${i}">${esc(c)}</option>`)
                  .join(""),
              ) +
              "<small>Imports one scalar modality. Modalities from the same case stay in one source group.</small>"
            : "") +
          (template.targets.length
            ? `<fieldset id="dataset-targets" hidden><legend>Labels to import (up to 31)</legend><input type="search" id="dataset-target-filter" aria-label="Find a label" placeholder="Find a label…"><div class="dataset-target-list">${template.targets.map((t) => `<label><input type="checkbox" name="targets" value="${esc(t)}" ${defaultTargets.includes(t) ? "checked" : ""}>${labelDot(colorOf(t))}${esc(t.replaceAll("_", " "))}</label>`).join("")}</div></fieldset>`
            : "") +
          '<p class="muted">Existing annotations are kept when you repeat an import. Keep samples from the same patient together when separating training and evaluation data.</p></details>'
        : '<p class="muted">This collection is available from its authors. Automatic import is not yet supported here. Download supported images, then use Import files; whole slides can be opened in QuPath.</p>') +
      `<div class="dataset-source"><p>${esc(template.description)} ${template.importable ? download : ""}</p>` +
      attribution(template) +
      "</div>";
    form.querySelector('[type="submit"]').disabled = !template.importable;
    if (template.importable) {
      const sync = () => {
        const masks = form.elements.include_masks;
        const evaluation = form.elements.split.value === "validation";
        const combined = form.elements.split.value === "combined";
        const share = form.elements.evaluation_percentage;
        document.querySelector("#template-percentage").hidden = !combined;
        share.disabled = !combined;
        form.querySelector("#field-include_masks-label").textContent = combined
          ? "For annotation"
          : "What to import";
        if (hasTestImages)
          form.querySelector(
            '[name="include_masks"] option[value="test"]',
          ).disabled = combined;
        if (combined && (masks.disabled || masks.value === "test"))
          masks.value = "no";
        if (evaluation && template.has_masks) masks.value = "yes";
        masks.disabled = evaluation;
        document.querySelector("#template-evaluation-set").hidden =
          !(evaluation || combined) || !template.has_masks;
        form.elements.evaluation_set.disabled = !(evaluation || combined);

        const targets = document.querySelector("#dataset-targets");
        if (targets) targets.hidden = !combined && masks.value !== "yes";
        const count = Number(form.elements.limit?.value || 1);
        const skip = Number(form.elements.skip?.value || 0);
        const allSamples = form.elements.amount?.value === "all";
        if (form.elements.amount) {
          form.elements.amount.options[0].textContent =
            count === 5 && skip === 0
              ? "Quick start · 5 samples"
              : `Custom subset · ${counted(count, "sample")}`;
          form.elements.limit.disabled = allSamples;
          form.elements.skip.disabled = allSamples;
        }
        const noun = hasTestImages
          ? masks.value === "test"
            ? "test image"
            : "image"
          : "sample";
        const section = count === 1 && !allSamples ? noun : `${noun}s`;
        const amount = allSamples
          ? "all"
          : `${isArchive ? "up to " : ""}${count}`;
        const assigned = {
          pool: "",
          train: " Added to your project's training set.",
          validation: " Reserved for evaluation and excluded from training.",
        }[form.elements.split.value];
        const summary = document.querySelector("#dataset-import-summary");
        const tooFew = combined && !allSamples && count < 2;
        const invalidShare = combined && !share.checkValidity();
        form.querySelector('[type="submit"]').disabled =
          (evaluation && !template.has_masks) || tooFew || invalidShare;
        summary.classList.toggle(
          "dataset-split-preview",
          combined && !tooFew && !invalidShare,
        );
        if (tooFew) {
          summary.textContent =
            "Choose at least 2 samples in Advanced options to reserve an evaluation group.";
        } else if (invalidShare) {
          summary.textContent = "Enter a whole percentage from 1 to 99.";
        } else if (combined) {
          summary.innerHTML = splitPreview(
            Number(share.value),
            allSamples ? null : count,
            template.id === "tnbc-nuclei",
            masks.value === "yes",
          );
        } else
          summary.textContent =
            evaluation && !template.has_masks
              ? "This dataset has no labels. Choose a labeled dataset for evaluation."
              : `Imports ${amount} ${section}${masks.value === "yes" ? " + labels" : ""}${!allSamples && skip ? `, skipping the first ${skip}` : ""}.${assigned}`;
        const maskSummary = document.querySelector("#dataset-mask-summary");
        maskSummary.hidden =
          tooFew || invalidShare || (!combined && masks.value !== "yes");
        const selected = [
          ...form.querySelectorAll('[name="targets"]:checked'),
        ].map((input) => input.value.replaceAll("_", " "));
        const names =
          selected.length <= 3
            ? selected.join(", ")
            : `${selected.length} labels`;
        maskSummary.textContent =
          (combined
            ? `Plan for ${amount} ${section}${!allSamples && skip ? `, skipping the first ${skip}` : ""}. The first groups go to evaluation, rounded up to keep patients together. `
            : "") +
          (targets
            ? `Masks: ${names || "none selected"}. Change the labels in Advanced options. `
            : "") +
          (evaluation || combined
            ? "Published reference labels are accepted on import and ready for evaluation."
            : "These are the dataset’s existing labels. Review them before training.") +
          (combined && state.assets?.length
            ? " Matching shared cases can become evaluation-only. Skip earlier samples in Advanced options to start after them."
            : "");
      };
      form.elements.include_masks.onchange = sync;
      if (form.elements.amount) form.elements.amount.onchange = sync;
      form.elements.split.onchange = sync;
      for (const input of form.querySelectorAll(
        '[name="limit"], [name="skip"], [name="targets"], [name="evaluation_percentage"]',
      ))
        input.oninput = sync;
      const filter = document.querySelector("#dataset-target-filter");
      if (filter)
        filter.oninput = () => {
          for (const row of form.querySelectorAll(".dataset-target-list label"))
            row.hidden = !row.textContent
              .toLowerCase()
              .includes(filter.value.toLowerCase());
        };
      sync();
    }
  }
  form.elements.template_id.value = "Task09_Spleen";
  form.elements.template_id.onchange = renderOptions;
  renderOptions();
}
