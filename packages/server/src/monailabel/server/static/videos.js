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

import { escapeHTML as esc, button } from "./ui.js";
import { showDatasets, upload } from "./dataset-import.js";
import { reserveViewerTab, closePendingViewer } from "./viewer-launch.js";
import { followStartup } from "./cvat-startup.js";

export function videoButtons(state, asset) {
  if (!state.roles.some((role) => ["annotator", "manager"].includes(role)))
    return "";
  if (!state.videoCapabilities?.cvat)
    return '<span class="muted">CVAT unavailable</span>';
  return button("CVAT", "video-open", asset.id);
}

// Where a tracker lost its target: those tracks end early and can be continued in CVAT.
export function trackingLosses(state, document) {
  const names = new Map(state.project.labels.map((l) => [l.id, l.name]));
  const lost = document.tracks.flatMap((track, index) =>
    (track.losses || []).map(
      (loss) =>
        `${names.get(track.label_id) ?? "Track"} #${index + 1} at frame ${loss.frame}` +
        (loss.time == null ? "" : ` (${loss.time.toFixed(2)} s)`),
    ),
  );
  return lost.length
    ? `<p data-tracking-losses>Tracking lost its target: ${esc(lost.join("; "))}. Each track ends on the frame before, and the frames it could not follow are not used for training. To continue a track, open CVAT, go to a later frame and choose Continue here.</p>`
    : "";
}

export async function videoAction(name, id, ui) {
  const { state, api, modal, field, selectField, message, watch, safely } = ui;
  const projectId = state.project.id;
  if (name === "video-import") {
    return modal(
      "Import video",
      field(
        "Video clip",
        "clip",
        "file",
        "required accept='.mp4,.mov,.mkv,.avi,.webm'",
        "Up to 2 GiB; source frame timestamps are preserved.",
      ) +
        field(
          "Patient or procedure ID",
          "group_id",
          "text",
          "required maxlength='200'",
          "Use the same ID for related clips and exported images.",
        ) +
        selectField(
          "Dataset use",
          "split",
          '<option value="pool">Annotation</option><option value="validation">Evaluation only (reserved)</option>',
        ) +
        '<p data-video-progress role="status"></p>',
      async (form) => {
        const file = form.get("clip");
        const params = new URLSearchParams({
          name: file.name,
          group_id: form.get("group_id").trim(),
          split: form.get("split"),
        });
        const saved = await upload(
          `/projects/${projectId}/videos/upload?${params}`,
          file,
          (fraction) => {
            document.querySelector("[data-video-progress]").textContent =
              fraction === 1
                ? "Reading video frames…"
                : `Uploading ${Math.round(fraction * 100)}%`;
          },
          state.user?.id,
        );
        const reserved = saved.split === "validation";
        showDatasets(state, reserved ? "validation" : "shared", "last");
        message(
          reserved
            ? "Video imported for evaluation only. The procedure is excluded from training."
            : "Video imported. Open CVAT to annotate and track objects.",
        );
      },
      "Import video",
    );
  }
  const asset = state.videos.find((v) => v.id === id);
  if (!asset) throw new Error("This video is no longer available.");
  if (name === "video-open" || name === "video-inspect") {
    const viewerTab = reserveViewerTab();
    try {
      const job = await api(`/videos/${id}/editor`, "POST", {
        base_revision: asset.revision,
        mode: name === "video-inspect" ? "review" : "annotation",
      });
      message(
        state.videoCapabilities?.managed
          ? "Preparing CVAT. The first launch downloads and starts its services. The editor will open automatically when ready."
          : "Preparing CVAT. The editor will open automatically when ready; sign in to CVAT if prompted.",
      );
      safely(() => watch(job.id, projectId, viewerTab));
      // The tab that waits for the editor lists the steps as they run.
      followStartup(() => api(`/jobs/${job.id}`), viewerTab);
    } catch (error) {
      closePendingViewer(viewerTab);
      throw error;
    }
    return;
  }
  if (name === "video-submit") {
    const editors = (await api(`/videos/${id}/editors`)).filter(
      (e) => e.base_revision === asset.revision && !e.submitted_annotation_id,
    );
    if (!editors.length)
      throw new Error(
        "Open CVAT for this revision first, then save your tracks there.",
      );
    return modal(
      "Submit saved CVAT tracks",
      `<p>${esc(asset.name)} · revision ${asset.revision}</p><p>Save in CVAT before continuing. Browser edits that have not been saved in CVAT cannot be submitted. This creates a new pending review revision.</p>` +
        selectField(
          "CVAT task",
          "editor",
          editors
            .map(
              (e) =>
                `<option value="${e.id}">${esc(e.mode)} · task ${e.task_id}</option>`,
            )
            .join(""),
        ),
      async (form) => {
        await api(`/videos/${id}/cvat-submit`, "POST", {
          editor_id: form.get("editor"),
        });
        message(
          "Saved tracks submitted for review. Existing CVAT tasks remain available with their drafts.",
        );
      },
      "Submit for review",
    );
  }
  if (name === "video-tracks") {
    const tracks = await api(`/videos/${id}/tracks`);
    return modal(
      "Submitted track data",
      `<p>${esc(asset.name)} · revision ${tracks.base_revision}</p>${trackingLosses(state, tracks.document)}<pre>${esc(JSON.stringify(tracks.document, null, 2))}</pre>`,
      async () => {},
      "Close",
    );
  }
}
