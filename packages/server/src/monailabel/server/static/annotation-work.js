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

import { annotationGuide, button, escapeHTML as esc } from "./ui.js";
import { viewerButtons } from "./workspace-lists.js";

export function collaboration(state, byId, table) {
  const manager = state.roles.includes("manager");
  const pairs = (state.pairs || []).filter((p) => byId.has(p.asset_id));
  const notes = (state.pins || [])
    .filter((p) => byId.has(p.asset_id) && !p.resolved_by)
    .sort((a, b) => Number(b.help_requested) - Number(a.help_requested));
  return (
    (pairs.length
      ? `<section class="card"><h2>Independent readings</h2>${table(
          ["Sample", "Sealed", "Actions"],
          pairs.map(
            (p) =>
              `<tr><td>${esc(byId.get(p.asset_id).name)}</td><td>${p.submitted} / 2</td><td><div class="row-actions">${p.mine ? button("Start reading", "case-read", p.id) : ""}${p.can_reconcile ? button("Reconcile", "case-reconcile", p.id) : ""}${manager ? button("Cancel pair", "case-cancel", p.id) : ""}</div></td></tr>`,
          ),
        )}</section>`
      : "") +
    (notes.length
      ? `<section class="card"><h2>Pins and requests</h2>${table(
          ["Sample", "Comment", "Site"],
          notes.map(
            (p) =>
              `<tr><td>${esc(byId.get(p.asset_id).name)}<small>Rev ${p.base_revision}</small></td><td>${p.help_requested ? "<strong>Help requested</strong> · " : ""}${esc(p.message)}</td><td>${button("Locate", "case-pin", p.id)}</td></tr>`,
          ),
        )}</section>`
      : "")
  );
}

function videoPin(ui, asset, pin) {
  const { modal, api, state, field } = ui;
  const frame = pin?.position[2] ?? 0;
  let site = pin?.position;
  const resolve =
    pin &&
    (pin.author_id === state.user.id ||
      state.roles.some((r) => ["manager", "reviewer"].includes(r)));
  modal(
    asset.name,
    (pin
      ? `<p>${esc(pin.message)} · Revision ${pin.base_revision}</p>`
      : "<p>Choose a source frame and click the location to discuss.</p>") +
      field(
        "Frame (zero-based)",
        "frame",
        "number",
        `value="${frame}" min="0" max="${asset.frames - 1}" required ${pin ? "readonly" : ""}`,
      ) +
      '<canvas class="pin-frame" aria-label="Source video frame"></canvas><small id="video-site"></small>' +
      (pin
        ? ""
        : field("Comment", "note", "text", 'maxlength="1000" required') +
          '<label class="checkbox-row"><input name="help" type="checkbox">Request help</label>'),
    async (form) => {
      if (pin) {
        if (resolve)
          await api(
            "/projects/" +
              state.project.id +
              "/pins/" +
              pin.id +
              "/resolve-pin",
            "POST",
            {},
          );
        return;
      }
      if (!site || site[2] !== Number(form.get("frame")))
        throw Error("Choose a site on this frame.");
      await api("/videos/" + asset.id + "/pins", "POST", {
        base_revision: asset.revision,
        position: site,
        message: form.get("note"),
        help_requested: form.has("help"),
      });
    },
    pin ? (resolve ? "Resolve pin" : "Close") : "Add pin",
  );
  const canvas = document.querySelector(".pin-frame"),
    ctx = canvas.getContext("2d");
  const input = document.querySelector('#action-form [name="frame"]'),
    status = document.querySelector("#video-site");
  const load = () => {
    const number = Number(input.value);
    if (!pin) site = null;
    canvas.onclick = null;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    status.textContent = "Loading source frame…";
    const image = new Image();
    image.onload = () => {
      if (number !== Number(input.value)) return;
      canvas.width = asset.width;
      canvas.height = asset.height;
      const draw = () => {
        ctx.drawImage(image, 0, 0);
        if (!site) {
          status.textContent = "Click the frame to place a pin.";
          return;
        }
        status.textContent = "Row, column, frame · " + site.join(", ");
        ctx.beginPath();
        ctx.arc(
          site[1] + 0.5,
          site[0] + 0.5,
          Math.max(4, asset.width / 55),
          0,
          2 * Math.PI,
        );
        ctx.strokeStyle = "#ffcd58";
        ctx.lineWidth = Math.max(2, asset.width / 250);
        ctx.stroke();
      };
      if (!pin)
        canvas.onclick = (e) => {
          const r = canvas.getBoundingClientRect();
          site = [
            Math.floor(((e.clientY - r.top) * asset.height) / r.height),
            Math.floor(((e.clientX - r.left) * asset.width) / r.width),
            number,
          ];
          draw();
        };
      draw();
    };
    image.onerror = () => {
      status.textContent = "Unable to open the selected frame.";
    };
    image.src = `/api/videos/${asset.id}/frames/${number}/preview`;
  };
  input.onchange = load;
  load();
}

function imagePin(ui, asset, pin) {
  const { state, api, modal, field, selectField } = ui;
  const axes = asset.kind === "volume3d" ? ["I", "J", "K"] : ["Row", "Column"];
  const labels = state.project.labels.filter((l) => l.id);
  const review =
    asset.annotation_id &&
    state.roles.some((r) => ["manager", "reviewer"].includes(r));
  const resolve =
    pin &&
    (pin.author_id === state.user.id ||
      state.roles.some((r) => ["manager", "reviewer"].includes(r)));
  const site = axes
    .map((axis, i) =>
      field(
        axis,
        "pos" + i,
        "number",
        `min="0" max="${asset.spatial_shape[i] - 1}" required`,
      ),
    )
    .join("");
  const structure = labels.find((l) => l.id === pin?.label_id);
  const user = state.user.id;
  const prefix = "/projects/" + state.project.id;
  return modal(
    pin ? "Pinned location" : "Pin a location",
    `<p><strong>${esc(asset.name)}</strong> · Revision ${asset.revision}</p>` +
      (pin
        ? `<p>${pin.help_requested ? "<strong>Help requested</strong> · " : ""}${esc(pin.message)}</p>
      <p>${structure ? esc(structure.name) + " · " : ""}${axes.join(", ")} (zero-based) · <strong>${pin.position.join(", ")}</strong></p>
      ${pin.base_revision !== asset.revision ? `<p>This pin refers to earlier revision ${pin.base_revision}.</p>` : ""}
      <div data-work-mode="${review ? "review" : "annotation"}">${viewerButtons(state, asset)}</div>`
        : `<p>Enter zero-based source indices from your viewer. Source dimensions are ${asset.spatial_shape.join(" × ")}.</p><div class="pin-coordinates">${site}</div>` +
          selectField(
            "Structure",
            "structure",
            '<option value="">Whole sample</option>' +
              labels
                .map((l) => `<option value="${l.id}">${esc(l.name)}</option>`)
                .join(""),
          ) +
          field("Comment", "note", "text", 'maxlength="1000" required') +
          '<label class="checkbox-row"><input name="help" type="checkbox">Request help</label>'),
    async (form) => {
      const headers = { "X-Workspace-User": user };
      if (pin) {
        if (resolve)
          await api(
            prefix + "/pins/" + pin.id + "/resolve-pin",
            "POST",
            {},
            headers,
          );
        return;
      }
      await api(
        "/assets/" + asset.id + "/pins",
        "POST",
        {
          base_revision: asset.revision,
          position: axes.map((_, i) => Number(form.get("pos" + i))),
          label_id: Number(form.get("structure")) || null,
          message: form.get("note"),
          help_requested: form.has("help"),
        },
        headers,
      );
      state.page = "work";
    },
    pin ? (resolve ? "Resolve pin" : "Close") : "Add pin",
  );
}

async function inspect(ui, asset, { draft, pair, reconcile = false } = {}) {
  const { state, api, modal, field, selectField, latestDecision } = ui;
  const base = "/assets/" + asset.id;
  const readings = pair && base + "/pairs/" + pair.id + "/readings";
  const user = state.user.id;
  const project = state.project;
  const reading = pair && !reconcile;
  const review = draft?.mode === "review";
  const decision = review ? latestDecision(asset)?.id : undefined;
  const volume = asset.kind === "volume3d";
  const extension = volume ? "nii" : "png";
  const format = volume ? "NIfTI" : "PNG";
  const labels = project.labels.filter(
    (l) => l.id && (!pair || pair.labels.includes(l.id)),
  );
  let intro = `<p><strong>${esc(asset.name)}</strong> · Revision ${asset.revision}</p>`;
  if (reading) {
    const slot = await api(base + "/mask-draft?mode=annotation");
    if (
      state.project?.id !== project.id ||
      user !== state.user?.id ||
      slot.user_id !== user
    )
      return;
    if (slot.draft?.base_revision === asset.revision) draft = slot.draft;
    intro += `<p>Work independently in your viewer. Save a private draft or export a label map. Return here to seal your reading.</p>
      <div data-work-mode="annotation">${viewerButtons(state, asset)}</div>
      <div class="toolbar">${button("Refresh draft", "case-read", pair.id)}</div>`;
  } else if (reconcile) {
    intro += `<p>Compare both label maps in your viewer. Upload the agreed mask for separate review.</p>
      <div class="toolbar">${["A", "B"].map((letter, i) => `<a class="download-link" href="/api${readings}/${i}?${volume ? "nifti" : "png"}=true" download="reading-${letter}.${extension}">Download ${letter} · ${format}</a>`).join("")}</div>`;
  }
  const options =
    '<option value="">' +
    (pair ? "Choose a status" : "Uninspected") +
    '</option><option value="present">Present</option><option value="absent">Confirmed absent</option>' +
    (pair ? "" : '<option value="uncertain">Uncertain</option>');
  const coverage = labels
    .map((l) => selectField(esc(l.name), "label" + l.id, options))
    .join("");
  const saved = draft
    ? `<p>Private ${review ? "review" : "annotation"} draft saved ${esc(new Date(draft.created_at).toLocaleString())}.</p>`
    : "";
  const upload =
    !draft || reading
      ? field(
          draft
            ? "Replace draft for this reading only (optional)"
            : format + " label map",
          "mask",
          "file",
          `accept="${volume ? ".nii,.nii.gz" : ".png"}" ${draft ? "" : "required"}`,
          `Use ${volume ? "a scalar NIfTI with the original affine" : "a single-channel PNG"} and project label IDs on the ${asset.spatial_shape.join(" × ")} source grid.`,
        )
      : "";
  modal(
    reading
      ? "Independent reading"
      : reconcile
        ? "Reconcile readings"
        : "Record checked structures",
    intro +
      annotationGuide(state.project) +
      saved +
      upload +
      `<h3>Structure coverage</h3><p>${pair ? "Confirm every structure before submitting." : "Only present and confirmed absent structures count as inspected."}</p><div class="coverage-fields">${coverage}</div>` +
      (review
        ? "<p>Accepting records a Good decision for the inspected structures.</p>"
        : ""),
    async (form) => {
      const meta = {
        base_revision: asset.revision,
        present: [],
        absent: [],
        uncertain: [],
      };
      for (const l of labels) {
        const status = form.get("label" + l.id);
        if (status) meta[status].push(l.id);
        else if (pair)
          throw Error("Confirm every structure before submitting.");
      }
      if (!meta.present.length && !meta.absent.length)
        throw Error("Inspect at least one structure.");
      if (review) Object.assign(meta, { accept: true, decision_id: decision });
      if (reconcile) meta.pair_id = pair.id;
      const file = form.get("mask");
      const useFile = Boolean(file?.name);
      if (!useFile && !draft)
        throw Error("Select a label map from your viewer.");
      const source = useFile ? "?label_map=true" : "?draft_id=" + draft.id;
      await api(
        (reading ? readings : base + "/inspections") + source,
        "POST",
        useFile ? file : undefined,
        { "X-Edit": JSON.stringify(meta), "X-Workspace-User": user },
      );
      state.page = reading || review ? "work" : "review";
    },
    reading
      ? "Seal reading"
      : reconcile
        ? "Submit consensus"
        : review
          ? "Accept reviewed draft"
          : "Submit for review",
  );
}

export async function caseAction(name, id, ui) {
  const { state, api, modal, selectField } = ui,
    prefix = "/projects/" + state.project.id;
  if (name === "case-video")
    return videoPin(
      ui,
      state.videos.find((v) => v.id === id),
    );
  if (name === "case-pin") {
    const pin = state.pins.find((p) => p.id === id);
    const video = state.videos.find((v) => v.id === pin.asset_id);
    if (video) return videoPin(ui, video, pin);
    const asset = state.assets.find((a) => a.id === pin.asset_id);
    return imagePin(ui, asset, pin);
  }
  if (name === "case-location")
    return imagePin(
      ui,
      state.assets.find((a) => a.id === id),
    );
  if (name === "case-coverage") {
    const draft = state.drafts.find((d) => d.id === id);
    if (!draft) throw Error("Refresh My Work to check the latest draft.");
    return inspect(
      ui,
      state.assets.find((a) => a.id === draft.asset_id),
      { draft },
    );
  }
  if (name === "case-import")
    return inspect(
      ui,
      state.assets.find((a) => a.id === id),
    );
  if (name === "case-pair") {
    const sample = state.assets.find((a) => a.id === id);
    const choices = state.members.filter((m) =>
      m.roles.some((r) => ["manager", "annotator"].includes(r)),
    );
    if (choices.length < 2)
      throw Error("Add two project annotators in Team first.");
    const options =
      '<option value="">Choose a reader</option>' +
      choices
        .map((m) => `<option value="${esc(m.id)}">${esc(m.username)}</option>`)
        .join("");
    return modal(
      "Independent readings",
      `<p>${esc(sample.name)} · Ordinary submission pauses while both readers independently inspect every structure. A reviewer reconciles the masks after both readings are sealed.</p>` +
        selectField("First reader", "reader1", options) +
        selectField("Second reader", "reader2", options),
      async (form) => {
        await api(prefix + "/pairs", "POST", {
          asset_id: id,
          base_revision: sample.revision,
          members: [form.get("reader1"), form.get("reader2")],
        });
        state.page = "work";
      },
      "Assign readers",
    );
  }
  const p = state.pairs.find((p) => p.id === id);
  if (name === "case-cancel")
    return modal(
      "Cancel independent readings?",
      "<p>Sealed readings will remain outside review and training. Ordinary annotation will resume.</p>",
      () => api(prefix + "/pairs/" + p.id + "/cancel-pair", "POST", {}),
      "Cancel pair",
    );
  if (name === "case-read" || name === "case-reconcile") {
    if (!p) throw Error("Refresh My Work to check the reading assignment.");
    return inspect(
      ui,
      state.assets.find((a) => a.id === p.asset_id),
      { pair: p, reconcile: name === "case-reconcile" },
    );
  }
}
