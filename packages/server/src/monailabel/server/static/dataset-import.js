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
import { randomId } from "./random-id.js";

const ORDINARY_BYTES = 128 * 1024 ** 2;
const sizeText = (bytes) =>
  bytes >= 1024 ** 3
    ? `${+(bytes / 1024 ** 3).toFixed(1)} GiB`
    : `${Math.round(bytes / 1024 ** 2)} MiB`;

// Why a file cannot be sent, or "" when it can. The server reads ordinary
// files whole, so only a slide it stores as sent may exceed their limit;
// slideBytes is the server's limit for those, and 0 when it accepts none.
export function importRefusal(image, mask, withLabels, slideBytes) {
  const ordinary = "Each file must be at most 128 MiB.";
  if (mask?.size > ORDINARY_BYTES) return ordinary;
  if (image.size <= ORDINARY_BYTES) return "";
  if (!slideBytes || !/\.(tiff?|svs)$/i.test(image.name)) return ordinary;
  if (withLabels)
    return "Whole slides are imported without labels. Choose Images only.";
  return image.size > slideBytes
    ? `Whole slides must be at most ${sizeText(slideBytes)}.`
    : "";
}

const stem = (name) =>
  name.toLowerCase().replace(/\.(nii\.gz|nii|png|tiff?|jpe?g|svs)$/, "");
const labelStem = (name) =>
  stem(name).replace(/[_-](mask|labels?|seg|segmentation)$/, "");

function pairReferenceFiles(images, labels) {
  if (!images.length || !labels.length)
    throw new Error("Choose images and their reference label files.");
  if (images.length === 1 && labels.length === 1)
    return [[images[0], labels[0]]];
  const used = new Set();
  const pairs = images.map((image) => {
    const exact = labels.filter(
      (label) => stem(label.name) === stem(image.name),
    );
    const matching = exact.length
      ? exact
      : labels.filter((label) => labelStem(label.name) === stem(image.name));
    if (matching.length !== 1 || used.has(matching[0]))
      throw new Error(
        `Match one label file to ${image.name}. Use the same filename, optionally ending in _mask or _labels.`,
      );
    used.add(matching[0]);
    return [image, matching[0]];
  });
  if (used.size !== labels.length)
    throw new Error(
      "Some label files have no matching image. Check the selected files.",
    );
  return pairs;
}

// A large file on a slow link is not a failure, so the transfer has no total
// limit. It ends when no bytes move for two minutes, or when the server takes
// more than thirty minutes to process a finished upload. The account header
// lets the server refuse a file sent after another account signed in.
export function upload(path, form, progress, user = "") {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api${path}`);
    if (user) request.setRequestHeader("X-Workspace-User", user);
    if (form instanceof File)
      request.setRequestHeader("Content-Type", "application/octet-stream");
    let timer;
    let stalled = "";
    const limit = (ms, text) => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        stalled = text;
        request.abort();
      }, ms);
    };
    const moving = () =>
      limit(
        120000,
        "The upload stalled. Check your connection and retry the import.",
      );
    request.upload.onprogress = (event) => {
      moving();
      if (event.lengthComputable) progress(event.loaded / event.total);
    };
    request.upload.onload = () =>
      limit(
        1800000,
        "The server is still processing this file. Check Datasets before importing it again.",
      );
    request.onabort = () => reject(new Error(stalled || "Import cancelled."));
    request.onload = () => {
      clearTimeout(timer);
      try {
        const result = JSON.parse(request.responseText);
        if (request.status >= 200 && request.status < 300) resolve(result);
        else
          reject(
            new Error(
              typeof result.detail === "string"
                ? result.detail
                : "Import failed. Check the selected files and settings.",
            ),
          );
      } catch {
        reject(new Error(`Server returned HTTP ${request.status}.`));
      }
    };
    request.onerror = () => {
      clearTimeout(timer);
      reject(new Error("Connection lost. Retry the import."));
    };
    moving();
    request.send(form);
  });
}

// What an import of images added. A file the project already has adds nothing,
// and saying "imported" for it would leave the list unchanged without a reason.
export function importedImages(fresh, present) {
  const had = present
    ? `${counted(present, "image")} ${present === 1 ? "was" : "were"} already in this project`
    : "";
  if (!fresh && had) return `Nothing new was imported: ${had}.`;
  return `Imported ${counted(fresh, "image")}${had ? `; ${had}` : ""}.`;
}

export function showDatasets(state, filter, page = 1) {
  state.page = "datasets";
  state.datasetFilter = filter;
  state.searches.datasets = "";
  state.pages.datasets = page;
}

export function importFiles(ui, defaultUse = "pool", setId = "") {
  const { state, api, modal, field, selectField, message } = ui;
  const projectId = state.project.id;
  const sets = state.evaluationSets.filter((s) => !s.archived);
  let currentSet = null;
  // Each uploaded file, and whether the project already had it.
  const imported = new Map();
  const known = new Set((state.assets || []).map((asset) => asset.id));
  const relatedGroup = `case:${randomId()}`;
  const initialName = state.project.labels.filter((l) => l.id);
  // The color of a name the project already has. A new name gets its color when the
  // import adds the label.
  const colorOf = (name) =>
    initialName.find(
      (l) => l.name.trim().toLowerCase() === name.trim().toLowerCase(),
    )?.color;
  const row = (value = 1, name = "") =>
    `<div class="reference-label-row"><label>Label value<input type="number" data-label-value min="1" max="65535" value="${value}" required></label><label>Label name<span class="label-select"><span class="select-dot">${labelDot(colorOf(name))}</span><input type="text" data-label-name list="reference-structure-names" maxlength="80" value="${esc(name)}" placeholder="e.g. Spleen" required></span></label><button type="button" data-remove-structure aria-label="Remove label" title="Remove label">×</button></div>`;
  modal(
    "Import files",
    '<div class="dataset-import-choices">' +
      selectField(
        "Dataset use",
        "split",
        '<option value="pool">Annotation & training</option><option value="validation">Evaluation only</option>',
      ) +
      selectField(
        "What to import",
        "content",
        '<option value="images">Images only</option><option value="labels">Images + labels</option>',
      ) +
      '</div><p data-purpose-help class="muted"></p>' +
      field(
        "Image files",
        "images",
        "file",
        "required multiple accept='.nii,.nii.gz,.png,.jpg,.jpeg,.tif,.tiff,.svs'",
        "Up to 128 MiB per file. Pyramidal TIFF and SVS whole slides can be larger.",
      ) +
      "<div data-label-options>" +
      field(
        "Label files",
        "labels",
        "file",
        "required multiple accept='.nii,.nii.gz,.png,.tif,.tiff'",
        "Match image filenames, for example case01.nii.gz and case01_mask.nii.gz.",
      ) +
      '<p data-pair-status role="status"></p>' +
      `<fieldset><legend>Labels in these files</legend><p class="muted">0 is background. Name each label that these label files cover.</p><datalist id="reference-structure-names">${initialName.map((l) => `<option value="${esc(l.name)}">`).join("")}</datalist><div data-label-rows>${row(1, initialName.length === 1 ? initialName[0].name : "")}</div><button type="button" data-add-structure>Add label</button></fieldset>` +
      '<div data-training-review><label class="reference-import-choice"><input type="checkbox" name="reviewed">These labels have been reviewed</label><p class="muted">Leave unchecked to review them after import.</p></div></div>' +
      "<div data-evaluation-options>" +
      selectField(
        "Evaluation set",
        "evaluation_set",
        '<option value="">Create a new set</option>' +
          sets
            .map((s) => `<option value="${s.id}">${esc(s.name)}</option>`)
            .join(""),
      ) +
      `<div data-set-name>${field("Set name", "set_name", "text", 'required maxlength="120" placeholder="e.g. External spleen references"')}</div></div>` +
      `<details><summary>Advanced options</summary><div data-label-options>${field("Label source (optional)", "source", "text", 'maxlength="500" placeholder="e.g. Expert-reviewed cohort"')}</div><label class="reference-import-choice"><input type="checkbox" name="related">All images are from the same patient or slide</label><div data-reference-group hidden>${field("Patient or slide ID (optional)", "group_id", "text", 'maxlength="200"', "Otherwise each image is a separate case.")}</div></details>` +
      '<div data-import-status hidden><p role="status"></p><progress max="1" value="0" aria-label="File import"></progress><ul></ul></div>',
    async (data) => {
      const evaluation = data.get("split") === "validation";
      const withLabels = evaluation || data.get("content") === "labels";
      const images = data
        .getAll("images")
        .filter((f) => f.size && !f.name.startsWith("._"));
      if (!images.length) throw new Error("Choose image files to import.");
      const pairs = withLabels
        ? pairReferenceFiles(
            images,
            data
              .getAll("labels")
              .filter((f) => f.size && !f.name.startsWith("._")),
          )
        : images.map((image) => [image, null]);
      const labels = {};
      if (withLabels) {
        document
          .querySelectorAll("[data-label-rows] .reference-label-row")
          .forEach((row) => {
            const value = Number(row.querySelector("[data-label-value]").value);
            const name = row.querySelector("[data-label-name]").value.trim();
            if (
              !name ||
              !Number.isInteger(value) ||
              value < 1 ||
              value > 65535 ||
              labels[value]
            )
              throw new Error(
                "Give each label a unique value and a name.",
              );
            labels[value] = name;
          });
        if (!Object.keys(labels).length)
          throw new Error("Add the labels that these files cover.");
      }
      currentSet ||=
        sets.find((s) => s.id === data.get("evaluation_set")) || null;
      const group = data.has("related")
        ? data.get("group_id").trim() || relatedGroup
        : null;
      const host = document.querySelector("[data-import-status]");
      host.hidden = false;
      const status = host.querySelector('[role="status"]'),
        progress = host.querySelector("progress"),
        list = host.querySelector("ul");
      list.replaceChildren();
      let failed = 0,
        present = 0,
        covered = null,
        slideBytes = null;
      const fields = [
        ...document.querySelectorAll("#action-form input, #action-form select"),
      ];
      const disabled = fields.map((input) => input.disabled);
      fields.forEach((input) => (input.disabled = true));
      try {
        for (const [index, [image, mask]] of pairs.entries()) {
          const item = document.createElement("li");
          list.append(item);
          status.textContent = `Importing ${index + 1} of ${pairs.length}: ${image.name}`;
          progress.value = 0;
          try {
            if (image.size > ORDINARY_BYTES && slideBytes === null)
              slideBytes = (
                await api(`/projects/${projectId}/slide-capabilities`)
              ).max_bytes;
            const refusal = importRefusal(image, mask, withLabels, slideBytes);
            if (refusal) throw new Error(refusal);
            const progressChanged = (value) => {
              progress.value = value;
              item.textContent = `${image.name} — ${value < 1 ? `uploading ${Math.round(value * 100)}%` : "processing…"}`;
            };
            if (withLabels) {
              const metadata = {
                split: data.get("split"),
                labels,
                reviewed: data.has("reviewed"),
                source: (data.get("source") || "").trim(),
                group_id: group,
                ...(evaluation
                  ? currentSet
                    ? {
                        evaluation_set_id: currentSet.id,
                        base_version: currentSet.version,
                      }
                    : { evaluation_set_name: data.get("set_name").trim() }
                  : {}),
              };
              const body = new FormData();
              body.set("metadata", JSON.stringify(metadata));
              body.set("image", image);
              body.set("labels", mask);
              const result = await upload(
                `/projects/${projectId}/label-imports`,
                body,
                progressChanged,
                state.user?.id,
              );
              currentSet = result.evaluation_set;
              covered = result.covered_labels;
            } else {
              const params = new URLSearchParams({
                name: image.name,
                split: data.get("split"),
                shared: "true",
              });
              if (group) params.set("group_id", group);
              const identity = `${params}:${image.size}:${image.lastModified}`;
              if (!imported.has(identity)) {
                const asset = await upload(
                  `/projects/${projectId}/assets/upload?${params}`,
                  image,
                  progressChanged,
                  state.user?.id,
                );
                imported.set(identity, known.has(asset?.id));
                known.add(asset?.id);
              }
              if (imported.get(identity)) {
                present++;
                item.textContent = `${image.name} — already in this project`;
                continue;
              }
            }
            item.textContent = `${image.name} — imported`;
          } catch (error) {
            failed++;
            item.className = "form-error";
            item.textContent = `${image.name} — ${error.message}`;
          }
        }
        if (failed) {
          status.textContent = `${pairs.length - failed - present} imported · ${present ? `${present} already in this project · ` : ""}${failed} failed. Successful imports are saved. Correct or remove the failed files, then retry.`;
          return false;
        }
        if (evaluation) {
          status.textContent = "Saving fixed evaluation references…";
          const version = await api(
            `/projects/${projectId}/evaluation-sets/${currentSet.id}/versions`,
            "POST",
            { base_version: currentSet.version, label_ids: covered },
          );
          if (state.page === "models" && state.modelsTab === "evaluation") {
            state.context.evaluation_set_id = currentSet.id;
            state.context.evaluation_version_id = version.id;
            delete state.context.snapshot_id;
          } else {
            showDatasets(state, `set:${currentSet.id}`, "last");
          }
        } else {
          showDatasets(state, "all", "last");
        }
        message(
          withLabels
            ? `Imported ${counted(pairs.length, "image/label pair")}${evaluation ? ` into ${currentSet.name}. Fixed references are ready for model comparison and excluded from training.` : "."}`
            : importedImages(pairs.length - present, present),
        );
      } finally {
        fields.forEach((input, index) => (input.disabled = disabled[index]));
      }
    },
    "Import files",
  );
  const form = document.querySelector("#action-form");
  form.elements.split.value = defaultUse;
  if (sets.some((s) => s.id === setId))
    form.elements.evaluation_set.value = setId;
  const sync = () => {
    const evaluation = form.elements.split.value === "validation";
    if (evaluation) form.elements.content.value = "labels";
    form.elements.content.disabled = evaluation;
    const withLabels = form.elements.content.value === "labels";
    for (const [selector, visible] of [
      ["[data-label-options]", withLabels],
      ["[data-evaluation-options]", evaluation],
    ]) {
      for (const panel of form.querySelectorAll(selector)) {
        panel.hidden = !visible;
        panel
          .querySelectorAll("input, select, button")
          .forEach((input) => (input.disabled = !visible));
      }
    }
    form.querySelector("[data-training-review]").hidden = evaluation;
    form.elements.reviewed.disabled = evaluation || !withLabels;
    const creating = evaluation && !form.elements.evaluation_set.value;
    form.querySelector("[data-set-name]").hidden = !creating;
    form.elements.set_name.disabled = !creating;
    form.querySelector("[data-purpose-help]").textContent = evaluation
      ? "Imported reference labels are ready for evaluation and excluded from every model’s training."
      : withLabels
        ? "Add images and existing labels. Each model manages its own split."
        : "Add images now; each model chooses its own training and validation split.";
  };
  form.elements.split.onchange = sync;
  form.elements.content.onchange = sync;
  form.elements.evaluation_set.onchange = () => {
    currentSet = null;
    sync();
  };
  form.elements.set_name.oninput = () => {
    currentSet = null;
  };
  const preview = () => {
    const images = [...form.elements.images.files].filter(
        (f) => !f.name.startsWith("._"),
      ),
      labels = [...form.elements.labels.files].filter(
        (f) => !f.name.startsWith("._"),
      );
    try {
      form.querySelector("[data-pair-status]").textContent =
        `${counted(pairReferenceFiles(images, labels).length, "image/label pair")} matched.`;
    } catch (error) {
      form.querySelector("[data-pair-status]").textContent =
        images.length || labels.length ? error.message : "";
    }
  };
  form.elements.related.onchange = () => {
    form.querySelector("[data-reference-group]").hidden =
      !form.elements.related.checked;
  };
  form.elements.images.onchange = preview;
  form.elements.labels.onchange = preview;
  form.querySelector("[data-add-structure]").onclick = () => {
    const values = [...form.querySelectorAll("[data-label-value]")].map((i) =>
      Number(i.value),
    );
    form
      .querySelector("[data-label-rows]")
      .insertAdjacentHTML("beforeend", row(Math.max(0, ...values) + 1));
  };
  form.querySelector("[data-label-rows]").oninput = (event) => {
    const name = event.target.closest("[data-label-name]");
    if (name)
      name.previousElementSibling.innerHTML = labelDot(colorOf(name.value));
  };
  form.querySelector("[data-label-rows]").onclick = (event) => {
    event.target
      .closest("[data-remove-structure]")
      ?.closest(".reference-label-row")
      ?.remove();
  };
  sync();
}
