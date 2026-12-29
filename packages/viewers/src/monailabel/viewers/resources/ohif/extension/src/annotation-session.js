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

import { api } from "./api";
import { panelSession } from "./panel-session";
import { eventTarget } from "@cornerstonejs/core";
import { Enums } from "@cornerstonejs/tools";
import {
  correctionClock,
  draftKept,
  voxelsChanged,
  watchPerson,
} from "./correction-time";
import { guardLeaving, maskRecovery } from "./drafts";
import { MaskTransfer } from "./masks";
import { initializeAnnotation } from "./initialize";
import { loadDecision, mayDecide } from "./review-decisions";
import { showChange } from "./review-overlays";
import { remember } from "./segmentation-edits";

/** Own loading at viewer scope, including when the assistant is closed on phones. */
export function startAnnotationSession(servicesManager, assetId) {
  const session = panelSession(servicesManager, assetId);
  const s = session.state.current;
  let failed = false,
    attempt = null;
  const fail = (error) => {
    if (s.closed) return;
    failed = true;
    session.set("ready", false);
    session.set("loadError", error.message);
  };
  const load = async () => {
    if (s.closed || failed || !s.transfer?.canPrepare()) return;
    if (!s.initialized)
      session.set(
        "loadingText",
        s.asset.annotation_id ? "Loading annotation…" : "Preparing annotation…",
      );
    try {
      if (!(await initializeAnnotation(s, api)) || s.closed) return;
      const review =
        new URLSearchParams(location.search).get("mode") === "review";
      if (
        !s.recovery &&
        session.get(review ? "canReview" : "permission", false)
      ) {
        s.recovery = maskRecovery({
          asset: s.asset,
          review,
          request: api,
          read: () => s.transfer.read(),
          write: (mask, draft) => {
            if (session.get("busy", false))
              throw new Error("Wait for the current operation.");
            const before = s.transfer.read();
            remember(s, before);
            s.proposal = draft.proposal_id ?? null;
            s.transfer.write(mask);
            // Putting the draft back is no edit. The time and the edits it
            // was saved with are the person's, and the count goes on from them.
            s.correction.resume(draft);
            // The viewer opens on its first image, and a generated mask or a
            // draft may lie far from it: show the image that holds it. Right
            // after opening the view may not be readable yet, so it is tried
            // again for a few seconds.
            const show = (tries) => {
              if (s.closed) return;
              const shown = showChange(
                servicesManager.services,
                s,
                before,
                mask,
              );
              if (shown === null && tries)
                setTimeout(() => show(tries - 1), 500);
            };
            show(8);
          },
          kept: () => draftKept(s.correction, s.proposal, review),
          notify: (value) => session.set("draft", value),
        });
      }
      session.set("ready", true);
      if (!s.welcomed) {
        s.welcomed = true;
        session.set("messages", (items = []) => [
          ...items,
          s.asset.name +
            (s.asset.annotation_id
              ? " · Saved annotation loaded. Inspect it or make corrections."
              : " · Ready to annotate. Describe what you want to segment."),
        ]);
      }
    } catch (error) {
      fail(error);
    }
  };
  const connect = async () => {
    failed = false;
    session.set("loadError", "");
    try {
      if (!assetId)
        throw new Error("Open a sample from the MONAI Label workspace.");
      if (!s.asset) {
        const asset = await api("/assets/" + assetId);
        const [source, project, choices, permissions] = await Promise.all([
          api("/assets/" + assetId + "/dicom"),
          api("/projects/" + asset.project_id),
          api("/projects/" + asset.project_id + "/models"),
          api("/projects/" + asset.project_id + "/permissions"),
        ]);
        const canReview = permissions.roles.some((role) =>
          ["manager", "reviewer"].includes(role),
        );
        // A review names the decision that was the latest when the case opened.
        // An annotation session records none, so it reads none.
        const review =
          new URLSearchParams(location.search).get("mode") === "review";
        const decision = mayDecide(review, canReview)
          ? await loadDecision(api, asset)
          : null;
        if (s.closed) return;
        session.set("decision", decision);
        Object.assign(s, {
          asset,
          source,
          project,
          transfer: new MaskTransfer(
            servicesManager.services,
            asset,
            source,
            project,
          ),
        });
        session.set("models", choices);
        const preferred =
          session.get("selected", "") ||
          project.annotation_model_id ||
          Object.values(project.defaults || {})[0];
        session.set(
          "selected",
          choices.find((model) => model.id === preferred)?.id ||
            choices[0]?.id ||
            "",
        );
        session.set(
          "permission",
          permissions.roles.some((role) =>
            ["manager", "annotator"].includes(role),
          ),
        );
        session.set("canReview", canReview);
      }
      if (!s.initialized) session.set("loadingText", "Waiting for the image…");
      await load();
    } catch (error) {
      fail(error);
    }
  };
  session.retry = () => {
    if (!attempt)
      attempt = connect().finally(() => {
        attempt = null;
      });
    return attempt;
  };
  const { viewportGridService, cornerstoneViewportService, displaySetService } =
    servicesManager.services;
  const subscriptions = [
    viewportGridService.subscribe(
      viewportGridService.EVENTS.VIEWPORTS_READY,
      load,
    ),
    cornerstoneViewportService.subscribe(
      cornerstoneViewportService.EVENTS.VIEWPORT_DATA_CHANGED,
      load,
    ),
    displaySetService.subscribe(
      displaySetService.EVENTS.DISPLAY_SETS_ADDED,
      load,
    ),
  ];
  // The person's time on this sample. A next sample is a new page and starts again.
  s.correction = correctionClock();
  const unwatch = watchPerson(window, s.correction);
  const modified = (event) => {
    if (event.detail?.segmentationId !== s.transfer?.id) return;
    s.recovery?.changed();
    // The panel counts its own writes where it makes them.
    if (voxelsChanged(event.detail)) s.correction.changed();
  };
  eventTarget.addEventListener(
    Enums.Events.SEGMENTATION_DATA_MODIFIED,
    modified,
  );
  // OHIF's own segmentation panel can also hide or show the mask.
  const represented = (event) => {
    if (event.detail?.segmentationId !== s.transfer?.id) return;
    const visible = s.transfer.shown();
    if (session.get("maskVisible", true) !== visible)
      session.set("maskVisible", visible);
  };
  eventTarget.addEventListener(
    Enums.Events.SEGMENTATION_REPRESENTATION_MODIFIED,
    represented,
  );
  const unguard = guardLeaving(window, () => Boolean(s.recovery?.unsaved));
  session.retry();
  return () => {
    unguard();
    unwatch();
    eventTarget.removeEventListener(
      Enums.Events.SEGMENTATION_REPRESENTATION_MODIFIED,
      represented,
    );
    eventTarget.removeEventListener(
      Enums.Events.SEGMENTATION_DATA_MODIFIED,
      modified,
    );
    s.recovery?.close();
    s.transfer?.close();
    s.closed = true;
    subscriptions.forEach(({ unsubscribe }) => unsubscribe());
  };
}
