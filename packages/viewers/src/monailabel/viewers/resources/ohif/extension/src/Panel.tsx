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

import React, { useEffect, useRef, useState } from "react";
import { createSpeech } from "./speech";
import { panelSession, usePanelState } from "./panel-session";
import { api } from "./api";
import { randomId } from "./random-id";
import "./panel.css";
import interactionIcons from "./interaction-icons.json";
import {
  drawHint,
  navigateHints,
  showHintTarget,
  spatialObjects,
  applySpatial,
  applyRegion,
  checkSpatial,
} from "./spatial-hints";
import { mergeMask } from "./masks";
import { showChange } from "./review-overlays";
import ReviewAids from "./ReviewAids";
import { coverageEdit, editHeader, heldLabels } from "./review-aids";
import { acceptanceHeader, measured, submissionPath } from "./correction-time";
import { settled, standingProposal } from "./drafts";
import { openNextSample } from "./next-sample";
import { STROKE_TOOL, STROKES, inputKey } from "./stroke-hints";
import {
  describeDecision,
  loadDecision,
  mayDecide,
  sendDecision,
} from "./review-decisions";
import {
  clearMask,
  remember,
  resultVoxels,
  revert,
} from "./segmentation-edits";
import { initializeAnnotation } from "./initialize";
import {
  fieldShortcut,
  runShortcut,
  shortcutHint,
  stepTarget,
} from "./shortcuts";
import SubmissionComplete from "./SubmissionComplete";
import { modelEntries, targetColor, versionDay } from "./model-menu";

function InteractionIcon({ name }) {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d={interactionIcons[name]}
        fill={name === "update" ? "currentColor" : "none"}
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export default function Panel({ servicesManager, hotkeysManager }) {
  const assetId = new URLSearchParams(location.search).get("assetId");
  const reviewMode =
    new URLSearchParams(location.search).get("mode") === "review";
  const session = panelSession(servicesManager, assetId);
  const [messages, setMessages] = usePanelState(session, "messages", []);
  const [prompt, setPrompt] = usePanelState(session, "prompt", "");
  const [models] = usePanelState(session, "models", []);
  const [selected, setSelected] = usePanelState(session, "selected", "");
  const [busy, setBusy] = usePanelState(session, "busy", false);
  const [jobStatus, setJobStatus] = usePanelState(session, "jobStatus", "");
  const [aidsStatus] = usePanelState(session, "aidsStatus", "");
  const [draft] = usePanelState(session, "draft", null);
  const [ready] = usePanelState(session, "ready", false);
  const [loadError] = usePanelState(session, "loadError", "");
  const [loadingText] = usePanelState(session, "loadingText", "Opening image…");
  const [completion, setCompletion] = usePanelState(
    session,
    "completion",
    null,
  );
  const [permission] = usePanelState(session, "permission", false);
  const [canReview] = usePanelState(session, "canReview", false);
  const deciding = mayDecide(reviewMode, canReview);
  // undefined: the latest review decision could not be read.
  const [decision, setDecision] = usePanelState(session, "decision", null);
  const [reviewComment, setReviewComment] = usePanelState(
    session,
    "reviewComment",
    "",
  );
  const [interaction, setInteraction] = usePanelState(session, "interaction", {
    mode: "navigate",
    target: "",
  });
  const [hintScope, setHintScope] = usePanelState(
    session,
    "hintScope",
    "current_slice",
  );
  const [maskVisible] = usePanelState(session, "maskVisible", true);
  const [voiceState, setVoiceState] = useState("idle");
  const [voiceNote, setVoiceNote] = useState("");
  const [voiceAvailable, setVoiceAvailable] = useState(false);
  const [readReplies, setReadReplies] = usePanelState(
    session,
    "readReplies",
    false,
  );
  const voice = useRef(null);
  const spokenReplies = useRef(false);
  const promptValue = useRef("");
  promptValue.current = prompt;
  spokenReplies.current = readReplies;
  useEffect(() => {
    const speech = createSpeech({
      getText: () => promptValue.current,
      onText: setPrompt,
      onState: setVoiceState,
      onError: setVoiceNote,
    });
    voice.current = speech;
    setVoiceAvailable(speech.available);
    setVoiceNote(speech.unavailable);
    return () => {
      speech.dispose();
      voice.current = null;
    };
  }, [session]);
  useEffect(
    () => () => {
      navigateHints(servicesManager.services);
      const current = session.get("interaction", { target: "" });
      session.set("interaction", { ...current, mode: "navigate" });
    },
    [assetId],
  );
  useEffect(() => {
    const stop = (event) => {
      if (event.key !== "Escape") return;
      navigateHints(servicesManager.services);
      const current = session.get("interaction", { target: "" });
      session.set("interaction", { ...current, mode: "navigate" });
    };
    window.addEventListener("keydown", stop, true);
    return () => window.removeEventListener("keydown", stop, true);
  }, [session, servicesManager]);
  const messagesEnd = useRef(null);
  // The line that greets a sample leaves the body at its top, where the
  // model is chosen. Every later message is brought into view.
  useEffect(() => {
    if (messages.length > 1)
      messagesEnd.current?.scrollIntoView({ block: "nearest" });
  }, [messages]);
  const state = session.state;
  const project = state.current?.project;
  const guidance = [
    project?.instructions,
    ...(project?.labels || []).map(({ id, name }) => {
      const note = project.structure_guide?.[id];
      return note && `${name}\n${note}`;
    }),
  ]
    .filter(Boolean)
    .join("\n\n");
  const log = (text) => {
    setMessages((items) => [...items, text]);
    if (spokenReplies.current && !text.startsWith("You: "))
      voice.current?.speak(text);
  };
  const run = async (task) => {
    if (busy) return;
    setBusy(true);
    try {
      await task();
    } catch (error) {
      log(error.message);
    } finally {
      setBusy(false);
    }
  };
  const updateScopes = (model) =>
    model?.annotation_scopes ||
    model?.interaction?.output_scopes || ["current_slice", "full"];
  const selectedModel = models.find((m) => m.id === selected);
  // A trained model is listed once. Its entry stands for the version chosen in the
  // Version menu beside it: the newest, until another is chosen.
  const remembered = useRef({});
  const entries = modelEntries(models, selected, remembered.current);
  const entry = entries.find((item) => item.chosen.id === selected);
  if (entry) remembered.current[entry.key] = selected;
  const targetDot = targetColor(
    interaction.target,
    state.current.project?.labels,
    selectedModel,
  );
  const specification = selectedModel?.interaction;
  const activateMode = (
    mode,
    target = interaction.target,
    model = selectedModel,
  ) => {
    const stroke = STROKES[mode];
    if (mode !== "navigate" && !target.trim())
      throw new Error("Choose or type a target label before placing hints.");
    if (mode !== "navigate" && !model?.interaction?.inputs?.[inputKey(mode)])
      throw new Error("The selected model does not accept this input.");
    if (mode === "navigate") navigateHints(servicesManager.services);
    else
      drawHint(
        servicesManager.services,
        stroke ? STROKE_TOOL : mode === "box" ? "RectangleROI" : "Probe",
        state.current.asset,
        stroke ? stroke.positive : mode !== "negative",
        target,
        stroke ? mode : null,
      );
    showHintTarget(
      servicesManager.services,
      state.current.asset,
      model?.interaction ? target : null,
    );
    setInteraction({ mode, target });
  };
  const targetNames =
    selectedModel?.supported_targets ??
    (state.current.project?.labels || [])
      .filter((label) => label.id)
      .map((label) => label.name);
  const chooseTarget = (target) => {
    navigateHints(servicesManager.services);
    showHintTarget(servicesManager.services, state.current.asset, target);
    setInteraction({ ...interaction, mode: "navigate", target });
  };
  // Tooltip, announced keys and the hook OHIF's hotkey presses.
  const shortcut = (action, tooltip) =>
    shortcutHint(hotkeysManager, action, tooltip);
  const initialize = async () => {
    if (!(await initializeAnnotation(state.current, api)))
      throw new Error("Wait for the source image to finish loading.");
  };
  const send = (spatial = false, outputScope = hintScope) =>
    run(async () => {
      voice.current?.cancel();
      const spatialUpdate = spatial === true;
      const text = spatialUpdate
        ? "Update the selected target segmentation."
        : prompt.trim();
      if (!text) return;
      if (!spatialUpdate) setPrompt("");
      log("You: " + text);
      const s = state.current;
      if (!permission && !canReview)
        throw new Error("Project permission is required.");
      await initialize();
      const before = s.transfer.read();
      // read() returns a detached source-grid snapshot. Exact comparison also
      // works on network HTTP origins, where Web Crypto's digest is unavailable.
      const checkDraft = (current, message) => {
        if (
          before.length !== current.length ||
          before.some((value, index) => value !== current[index])
        )
          throw new Error(message);
      };
      const context = {
        asset_id: s.asset.id,
        base_revision: s.asset.revision,
        interaction_mode: interaction.mode,
        interaction_target: interaction.target,
        slice: s.transfer.scope(),
        viewer_actions: [
          "box",
          "edit_spatial_prompts",
          "set_interaction_mode",
          // This build draws scribbles and lassos.
          "stroke_prompts",
          "clear_segments",
          "undo",
          "redo",
          ...(!reviewMode && permission ? ["submit"] : []),
          ...(deciding ? ["review_annotation"] : []),
        ],
      };
      context.spatial_objects = spatialObjects(
        servicesManager.services,
        s.asset,
      );
      if (selected) context.model_id = selected;
      const reply = await api(
        "/projects/" +
          s.project.id +
          (spatialUpdate ? "/spatial-inference" : "/assistant"),
        spatialUpdate
          ? {
              context,
              scope: outputScope,
            }
          : {
              message: text,
              context,
              conversation_id: s.conversationId || null,
              request_id: randomId(),
            },
      );
      s.conversationId = reply.conversation_id || s.conversationId;
      log(reply.message);
      if (
        reply.data?.model_id &&
        reply.data?.client_action !== "set_interaction_mode"
      )
        setSelected(reply.data.model_id);
      if (s.closed || state.current !== s)
        throw new Error("The viewer session changed. Retry the prompt.");
      if (reply.data?.client_action === "set_interaction_mode") {
        const action = reply.data;
        if (
          action.asset_id !== s.asset.id ||
          action.project_id !== s.project.id ||
          action.base_revision !== s.asset.revision
        )
          throw new Error(
            "Interaction mode belongs to another sample or revision.",
          );
        checkDraft(
          s.transfer.read(),
          "Your mask changed while interpreting the prompt. Retry it.",
        );
        checkSpatial(
          servicesManager.services,
          s.asset,
          action.expected,
          action.slice,
          s.transfer.scope(),
        );
        if (action.model_id) {
          setSelected(action.model_id);
          const scopes = updateScopes(
            models.find((m) => m.id === action.model_id),
          );
          setHintScope(
            selected === action.model_id && scopes.includes(hintScope)
              ? hintScope
              : scopes[scopes.length - 1],
          );
        }
        activateMode(
          action.mode,
          action.target,
          models.find((m) => m.id === action.model_id) || selectedModel,
        );
        return;
      }
      if (reply.data?.client_action === "edit_spatial_prompts") {
        applySpatial(
          servicesManager.services,
          s.asset,
          s.project.id,
          reply.data,
          s.transfer.scope(),
        );
        navigateHints(servicesManager.services);
        setInteraction({ ...interaction, mode: "navigate" });
        showHintTarget(
          servicesManager.services,
          s.asset,
          specification ? interaction.target : null,
        );
        log(
          "Spatial hints updated. Drag them to refine; segmentation unchanged.",
        );
        return;
      }
      if (reply.data?.client_action === "viewer_edit") {
        const edit = reply.data;
        if (
          edit.asset_id !== s.asset.id ||
          edit.project_id !== s.project.id ||
          edit.base_revision !== s.asset.revision
        )
          throw new Error(
            "Viewer action belongs to another sample or revision.",
          );
        checkDraft(
          s.transfer.read(),
          "Your mask changed while interpreting the prompt. Retry it.",
        );
        if (edit.operation === "submit") {
          await submitAnnotation();
          return;
        }
        if (!["undo", "redo"].includes(edit.operation))
          throw new Error("Unsupported viewer action.");
        s.transfer.write(revert(s, edit.operation, s.transfer.read()));
        s.correction.edit();
        log("Restored the previous mask.");
        return;
      }
      if (reply.data?.client_action === "clear_segments") {
        const action = reply.data;
        if (
          action.project_id !== s.project.id ||
          action.asset_id !== s.asset.id ||
          action.base_revision !== s.asset.revision ||
          action.label_ids.some(
            (id) => !s.project.labels.some((label) => label.id === id),
          )
        )
          throw new Error(
            "Clear request belongs to another sample, revision or label.",
          );
        if (
          action.slice &&
          (action.slice.axis !== context.slice.axis ||
            action.slice.index !== context.slice.index)
        )
          throw new Error(
            "Clear request differs from the requested source slice.",
          );
        checkDraft(
          s.transfer.read(),
          "Your mask changed while requesting the edit. Retry it.",
        );
        const cleared = clearMask(before, action, s.asset.spatial_shape);
        if (cleared.every((value, index) => value === before[index])) {
          log("No matching annotations to clear.");
          return;
        }
        remember(s, before);
        s.transfer.write(cleared);
        s.correction.edit();
        log("Cleared the requested annotation. Say ‘undo’ to restore it.");
        return;
      }
      if (reply.data?.project?.id === s.project.id) {
        s.project = reply.data.project;
        s.transfer.syncProject(s.project);
      }
      if (reply.data?.client_action === "review_annotation") {
        const action = reply.data;
        if (
          action.asset_id !== s.asset.id ||
          action.base_revision !== s.asset.revision
        )
          throw new Error(
            "Review action belongs to another sample or revision.",
          );
        checkDraft(
          s.transfer.read(),
          "Your mask changed while interpreting the review. Retry it.",
        );
        await reviewDecision(action.verdict, action.comment || "");
        return;
      }
      if (!reply.job_id) return;
      s.job = reply.job_id;
      let job;
      try {
        do {
          await new Promise((resolve) => setTimeout(resolve, 700));
          job = await api("/jobs/" + s.job);
          setJobStatus(job.progress_message || job.status);
        } while (["queued", "running"].includes(job.status));
      } finally {
        s.job = null;
        setJobStatus("");
      }
      if (job.status !== "succeeded") throw new Error(job.error || job.status);
      if (s.closed || state.current !== s)
        throw new Error("The viewer session changed.");
      if (job.result.region_id) {
        const region = await api("/regions/" + job.result.region_id);
        const added = applyRegion(
          servicesManager.services,
          s.asset,
          s.project.id,
          region,
          context.spatial_objects,
          context.slice,
          s.transfer.scope(),
        );
        log(
          added
            ? "Added an editable box. Drag its handles to adjust it."
            : "No target found; no box added.",
        );
        return;
      }
      if (!job.result.proposal_id) {
        log("Job completed.");
        return;
      }
      const proposal = await api("/proposals/" + job.result.proposal_id);
      const mask = await api(
        "/proposals/" + proposal.id + "/mask.bin",
        undefined,
        true,
      );
      if (proposal.spatial_prompt)
        checkSpatial(
          servicesManager.services,
          s.asset,
          context.spatial_objects,
          context.slice,
          s.transfer.scope(),
        );
      const current = s.transfer.read();
      checkDraft(
        current,
        "Local edits changed during inference. The proposal was not applied.",
      );
      if (
        proposal.asset_id !== s.asset.id ||
        proposal.base_revision !== s.asset.revision
      )
        throw new Error("Proposal belongs to another sample or revision.");
      const merged = mergeMask(current, mask, proposal, s.asset.spatial_shape);
      remember(s, current);
      s.transfer.write(merged);
      s.proposal = proposal.id;
      // A model update that left the mask as it was is not an edit of it.
      if (merged.some((value, index) => value !== current[index]))
        s.correction.edit();
      // A result with nothing in it is said to be one: on the first image of a volume,
      // where a person often asks, the label may not be there at all.
      log(
        resultVoxels(mask, proposal, s.asset.spatial_shape)
          ? "Applied the editable proposal. Inspect every required label before submitting for review."
          : proposal.slice
            ? "The model found nothing on this image, so nothing was added. Move to an image that shows the label, or ask for all slices."
            : "The model found nothing in this volume, so nothing was added. Check the label and the model.",
      );
      // A result on other images than the one shown would go unseen.
      showChange(servicesManager.services, s, current, merged);
    });
  // Leave this sample for the next one the server offers, in this tab.
  const openNext = () => {
    const s = state.current;
    return openNextSample({
      request: api,
      projectId: s.project.id,
      mode: reviewMode ? "review" : "annotation",
      current: s.asset.id,
      here: location.href,
      // Edits made since the last save go into the draft before leaving.
      save: () => settled(s.recovery?.save(), 10000),
      leave: (address) => location.assign(address),
      started: (id) => {
        s.job = id;
      },
      progress: setJobStatus,
    }).finally(() => {
      s.job = null;
      setJobStatus("");
    });
  };
  const nextSample = () =>
    run(async () => {
      const result = await openNext();
      if (!result.opened) log(result.message);
    });
  // After a saved submission or decision: go on, or say why this sample stays.
  const thenNext = async (done) => {
    let outcome;
    try {
      const result = await openNext();
      if (result.opened) return;
      outcome = { exhausted: true, note: result.message };
    } catch (error) {
      outcome = {
        note: "The next sample could not be opened. " + error.message,
      };
    }
    setCompletion({ ...done, ...outcome });
  };
  const submitAnnotation = async (announce = true) => {
    if (reviewMode)
      throw new Error(
        "Use the review actions to submit your decision and corrections.",
      );
    if (!permission) throw new Error("Annotator permission is required.");
    await initialize();
    const s = state.current;
    const mask = s.transfer.read();
    // A proposal that came back with a draft may no longer stand. The mask
    // is then submitted as one that began as none, and is never refused
    // over it.
    s.proposal = await standingProposal(api, s.proposal, s.asset);
    const annotation = await measured(s.correction, (effort) =>
      api(submissionPath(s.asset, s.project.labels, s.proposal, effort), mask),
    );
    s.asset = {
      ...s.asset,
      revision: annotation.revision,
      annotation_id: annotation.id,
    };
    s.proposal = null;
    await s.recovery?.submitted(annotation, mask);
    // A new revision starts without a review decision.
    setDecision(null);
    log(
      "Revision " +
        annotation.revision +
        " saved and waiting for review. Choose Next sample to go on, or keep working here.",
    );
    const done = {
      kind: "annotation",
      name: s.asset.name,
      revision: annotation.revision,
      projectId: s.asset.project_id,
      hasLocalEdits: s.transfer
        .read()
        .some((value, index) => value !== mask[index]),
    };
    if (announce) setCompletion(done);
    return done;
  };
  const submit = () => run(() => submitAnnotation());
  // `coverage` turns a Good decision into the one of the coverage form: it
  // builds the answers for the mask that is being sent.
  const reviewDecision = async (
    verdict,
    comment = reviewComment,
    announce = true,
    coverage = null,
  ) => {
    const s = state.current;
    if (!deciding || !s.asset?.annotation_id)
      throw new Error(
        "Open a submitted annotation for review, with reviewer permission.",
      );
    await initialize();
    const seen = session.get("decision", null);
    if (seen === undefined) {
      const latest = await loadDecision(api, s.asset);
      setDecision(latest);
      throw new Error(
        "The latest review decision was read again: " +
          describeDecision(latest) +
          ". Check it, then decide again.",
      );
    }
    const decide = (send) =>
      sendDecision(api, s.asset, seen, send).catch((error) => {
        if ("decision" in error) setDecision(error.decision);
        throw error;
      });
    let hasLocalEdits = false;
    if (verdict === "accepted") {
      const mask = s.transfer.read();
      // The coverage form names the proposal of a model's answer, if it stands.
      s.proposal = await standingProposal(api, s.proposal, s.asset);
      // Every Good sends the mask shown. The server keeps the numbers with
      // it when the reviewer changed it.
      const annotation = await measured(s.correction, (effort) =>
        decide((decision_id) =>
          coverage
            ? api("/assets/" + s.asset.id + "/inspections", mask, false, {
                "X-Edit": editHeader(coverage(mask, decision_id, effort)),
              })
            : api("/assets/" + s.asset.id + "/review-complete", mask, false, {
                "X-MONAILABEL-REVIEW": acceptanceHeader(
                  s.asset,
                  s.project.labels,
                  comment,
                  decision_id,
                  effort,
                ),
              }),
        ),
      );
      s.asset = {
        ...s.asset,
        revision: annotation.revision,
        annotation_id: annotation.id,
      };
      s.proposal = null;
      await s.recovery?.submitted(annotation, mask);
      // Good is now the latest decision, on a new annotation if the mask changed.
      setDecision(await loadDecision(api, s.asset).catch(() => undefined));
      hasLocalEdits = s.transfer
        .read()
        .some((value, index) => value !== mask[index]);
      log(
        "Review saved: Good · revision " +
          annotation.revision +
          ". Choose Next sample to go on, or keep working here.",
      );
    } else {
      const saved = await decide((decision_id) =>
        api("/annotations/" + s.asset.annotation_id + "/decision", {
          verdict: "changes_requested",
          comment,
          decision_id,
        }),
      );
      setDecision(saved);
      log(
        "Review saved: Needs changes · revision " +
          saved.revision +
          ". Choose Next sample to go on, or keep working here.",
      );
    }
    setReviewComment("");
    const done = {
      kind: verdict,
      name: s.asset.name,
      revision: s.asset.revision,
      projectId: s.asset.project_id,
      hasLocalEdits,
    };
    if (announce) setCompletion(done);
    return done;
  };
  const recordCoverage = (structures, answers) =>
    run(() =>
      reviewDecision(
        "accepted",
        reviewComment,
        true,
        (mask, decisionId, effort) =>
          coverageEdit(structures, answers, heldLabels(mask), {
            baseRevision: state.current.asset.revision,
            proposalId: state.current.proposal,
            accept: true,
            decisionId,
            comment: reviewComment,
            effort,
          }),
      ),
    );
  // Model and Version both choose the model that annotates, by its id.
  const chooseModel = (e) => {
    const model = models.find((m) => m.id === e.target.value);
    navigateHints(servicesManager.services);
    setSelected(e.target.value);
    showHintTarget(
      servicesManager.services,
      state.current.asset,
      model?.interaction ? interaction.target : null,
    );
    setInteraction({
      ...interaction,
      mode: "navigate",
    });
    const scopes = updateScopes(model);
    if (scopes.length)
      setHintScope(model.interaction ? scopes[scopes.length - 1] : scopes[0]);
  };
  // The model and its tools stay in reach while annotating. In review the
  // decision takes that place, and they scroll with the rest of the body.
  const tools = (
    <>
      <select
        aria-label="Annotation model"
        value={selected}
        disabled={busy || !ready}
        onChange={chooseModel}
      >
        {[...new Set(entries.map((item) => item.group))].map((group, index) => [
          index > 0 ? <hr key={group + "-separator"} /> : null,
          <optgroup key={group} label={group}>
            {entries
              .filter((item) => item.group === group)
              .map((item) => (
                <option key={item.key} value={item.chosen.id}>
                  {item.name}
                </option>
              ))}
          </optgroup>,
        ])}
      </select>
      {entry?.versions.length > 1 && (
        <select
          aria-label="Model version"
          title="The version of this trained model that annotates"
          value={selected}
          disabled={busy || !ready}
          onChange={chooseModel}
        >
          {[...entry.versions].reverse().map((model) => (
            <option key={model.id} value={model.id}>
              {versionDay(entry.versions, model)}
            </option>
          ))}
        </select>
      )}
      {selectedModel && (
        <section
          className="monailabel-interaction"
          aria-label="Interaction toolbar"
        >
          <div className="monailabel-target">
            {targetDot && (
              <svg
                className="monailabel-label-dot"
                viewBox="0 0 12 12"
                aria-hidden="true"
                focusable="false"
              >
                <rect width="12" height="12" rx="3" fill={targetDot} />
              </svg>
            )}
            <input
              aria-label="Target label"
              list="monailabel-interaction-labels"
              placeholder="Choose or type a target label"
              value={interaction.target}
              disabled={busy || !ready || !(permission || canReview)}
              maxLength={80}
              onChange={(e) => chooseTarget(e.target.value)}
            />
            {[
              ["previous-label", "Previous target label", -1, "m15 6-6 6 6 6"],
              ["next-label", "Next target label", 1, "m9 6 6 6-6 6"],
            ].map(([action, label, step, path]) => (
              <button
                key={action}
                aria-label={label}
                disabled={
                  busy ||
                  !ready ||
                  !(permission || canReview) ||
                  !targetNames.length
                }
                {...shortcut(action, label)}
                onClick={() =>
                  chooseTarget(
                    stepTarget(targetNames, interaction.target, step),
                  )
                }
              >
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                  focusable="false"
                >
                  <path d={path} />
                </svg>
              </button>
            ))}
          </div>
          <datalist id="monailabel-interaction-labels">
            {targetNames.map((name) => (
              <option key={name} value={name} />
            ))}
          </datalist>
          <div
            role="toolbar"
            aria-label={"Spatial prompts for " + interaction.target}
            title={
              (selectedModel?.name || "Spatial prompts") +
              " · " +
              interaction.target
            }
            className="monailabel-interaction-tools"
          >
            {[
              [
                "+ Point",
                "positive",
                "Positive point: click tissue to include",
              ],
              [
                "− Point",
                "negative",
                "Negative point: click tissue to exclude",
              ],
              ["Box", "box", "Box: draw around the target"],
              ...Object.entries(STROKES).map(([mode, stroke]) => [
                stroke.name,
                mode,
                stroke.title,
              ]),
            ]
              .filter(([, mode]) => specification?.inputs?.[inputKey(mode)])
              .map(([label, mode, title]) => (
                <button
                  key={label}
                  aria-label={label}
                  disabled={
                    busy ||
                    !ready ||
                    !(permission || canReview) ||
                    !interaction.target.trim()
                  }
                  aria-pressed={interaction.mode === mode}
                  title={title}
                  onClick={() =>
                    run(async () =>
                      activateMode(
                        interaction.mode === mode ? "navigate" : mode,
                      ),
                    )
                  }
                >
                  <InteractionIcon name={mode} />
                </button>
              ))}
            {Object.keys(specification?.inputs || {}).length > 0 && (
              <span
                // With the stroke tools the row is full: Update starts its own.
                className={
                  Object.keys(STROKES).some(
                    (mode) => specification.inputs[mode],
                  )
                    ? "monailabel-interaction-break"
                    : "monailabel-interaction-divider"
                }
                aria-hidden="true"
              />
            )}
            <div className="monailabel-update-action">
              <button
                className="monailabel-interaction-primary"
                aria-label="Update"
                {...shortcut(
                  "update",
                  "Run the selected model for the target label",
                )}
                disabled={
                  busy ||
                  !ready ||
                  !(permission || canReview) ||
                  !interaction.target.trim() ||
                  !selected
                }
                onClick={() => send(true)}
              >
                <InteractionIcon name="update" />
                <span>
                  {hintScope === "full" ? "Update volume" : "Update slice"}
                </span>
              </button>
              {updateScopes(selectedModel).length > 1 && (
                <details
                  className="monailabel-update-menu"
                  onBlur={(event) => {
                    if (!event.currentTarget.contains(event.relatedTarget))
                      event.currentTarget.open = false;
                  }}
                  onKeyDown={(event) => {
                    if (event.key === "Escape")
                      event.currentTarget.open = false;
                  }}
                >
                  <summary
                    aria-label="Update options"
                    aria-disabled={
                      busy ||
                      !ready ||
                      !(permission || canReview) ||
                      !interaction.target.trim()
                    }
                    onClick={(event) => {
                      if (
                        busy ||
                        !ready ||
                        !(permission || canReview) ||
                        !interaction.target.trim()
                      )
                        event.preventDefault();
                    }}
                    title="Choose slice or volume"
                  >
                    <svg
                      width="12"
                      height="12"
                      viewBox="0 0 12 12"
                      aria-hidden="true"
                    >
                      <path
                        d="m3 4 3 3 3-3"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.5"
                      />
                    </svg>
                  </summary>
                  <div>
                    {updateScopes(selectedModel).map((scope) => (
                      <button
                        key={scope}
                        disabled={
                          busy ||
                          !ready ||
                          !(permission || canReview) ||
                          !interaction.target.trim()
                        }
                        onClick={(event) => {
                          event.currentTarget.closest("details").open = false;
                          setHintScope(scope);
                          send(true, scope);
                        }}
                      >
                        {scope === "full" ? "Update volume" : "Update slice"}
                      </button>
                    ))}
                  </div>
                </details>
              )}
            </div>
          </div>
        </section>
      )}
      {draft?.message && (
        <div role="status" className="monailabel-loading">
          {draft.message}
          {draft.recoverable && (
            <button
              type="button"
              disabled={busy}
              onClick={() => state.current.recovery.restore()}
            >
              Restore draft
            </button>
          )}
          {draft.paused && (
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                // Deleting an earlier draft is always the user's own decision.
                if (
                  window.confirm(
                    "Replace the earlier draft with the mask in this viewer? The earlier draft will be deleted.",
                  )
                )
                  state.current.recovery.replace();
              }}
            >
              Replace with current mask
            </button>
          )}
        </div>
      )}
      {!ready && (
        <div
          role={loadError ? "alert" : "status"}
          className="monailabel-loading"
        >
          {loadError ? (
            <>
              <span>Could not open the annotation: {loadError}</span>
              <button onClick={() => session.retry()}>Retry</button>
            </>
          ) : (
            loadingText
          )}
        </div>
      )}
    </>
  );
  return (
    <div
      className="monailabel-assistant"
      onKeyDown={(event) => {
        // OHIF leaves keys pressed in a text field alone, which would make a
        // typed label or comment end the shortcuts until the focus moves.
        const action = fieldShortcut(
          event,
          hotkeysManager,
          /Mac|iPhone|iPad/.test(navigator.platform),
        );
        if (!action) return;
        event.preventDefault();
        runShortcut(document, action);
      }}
    >
      {completion && (
        <SubmissionComplete
          completion={completion}
          onKeepWorking={() => setCompletion(null)}
          onNext={openNext}
          beforeReturn={() => state.current.recovery?.save()}
        />
      )}
      <div className="monailabel-panel-heading">
        <h3>{reviewMode ? "Review" : "Annotation"}</h3>
        <button
          className="monailabel-mask-toggle"
          aria-label="Show mask"
          aria-pressed={maskVisible}
          disabled={!ready}
          {...shortcut("mask", maskVisible ? "Hide the mask" : "Show the mask")}
          onClick={() => state.current.transfer.show(!maskVisible)}
        >
          <svg
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
            focusable="false"
          >
            <path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12Z" />
            <circle cx="12" cy="12" r="3" />
            {!maskVisible && <path d="m4 4 16 16" />}
          </svg>
        </button>
        <a href="/" target="_blank" rel="noreferrer">
          Workspace ↗
        </a>
      </div>
      {!reviewMode && tools}
      {deciding && (
        <details className="monailabel-review" open>
          <summary>Review annotation</summary>
          {state.current.asset?.annotation_id && (
            <div aria-live="polite" style={{ marginBottom: 8 }}>
              {decision === undefined
                ? "The latest decision could not be read."
                : "Latest decision: " + describeDecision(decision)}
            </div>
          )}
          <input
            aria-label="Review comment"
            placeholder="Review comment (optional)"
            value={reviewComment}
            onChange={(e) => setReviewComment(e.target.value)}
          />
          <div className="monailabel-decisions">
            <button
              className="monailabel-button"
              disabled={!ready || busy || !state.current.asset?.annotation_id}
              {...shortcut("good", "Accept the mask shown in this viewer")}
              onClick={() => run(() => reviewDecision("accepted"))}
            >
              Good
            </button>
            <button
              className="monailabel-button"
              disabled={!ready || busy || !state.current.asset?.annotation_id}
              {...shortcut("changes", "Return the annotation for changes")}
              onClick={() => run(() => reviewDecision("changes_requested"))}
            >
              Bad / needs changes
            </button>
            <button
              className="monailabel-button"
              disabled={!ready || busy || !state.current.asset?.annotation_id}
              onClick={() => run(() => reviewDecision("accepted"))}
            >
              Good with corrections
            </button>
          </div>
          <div className="monailabel-next-actions">
            <button
              className="monailabel-button"
              disabled={!ready || busy || !state.current.asset?.annotation_id}
              {...shortcut(
                "main-next",
                "Accept the mask shown in this viewer and open the next sample",
              )}
              onClick={() =>
                run(async () =>
                  thenNext(
                    await reviewDecision("accepted", reviewComment, false),
                  ),
                )
              }
            >
              Good and next
            </button>
            <button
              className="monailabel-button"
              disabled={!ready || busy || !state.current.asset?.annotation_id}
              title="Return the annotation for changes and open the next sample"
              onClick={() =>
                run(async () =>
                  thenNext(
                    await reviewDecision(
                      "changes_requested",
                      reviewComment,
                      false,
                    ),
                  ),
                )
              }
            >
              Needs changes and next
            </button>
          </div>
        </details>
      )}
      {/* The one part that scrolls: what is above and below it stays put. */}
      <div className="monailabel-panel-body">
        {guidance && (
          <details className="monailabel-guide">
            <summary>Annotation guide</summary>
            <div>{guidance}</div>
          </details>
        )}
        {reviewMode && tools}
        {/* The aids compare what was submitted: they belong to a review. */}
        {reviewMode && (
          <ReviewAids
            session={session}
            services={servicesManager.services}
            mayEdit={canReview}
            mayComment={permission || canReview}
            ready={ready}
            busy={busy}
            run={run}
            log={log}
            onCoverage={recordCoverage}
          />
        )}
        <div role="log">
          {messages.map((message, i) => (
            <p key={i} style={{ marginBottom: 10 }}>
              {message}
            </p>
          ))}
          <div ref={messagesEnd} />
        </div>
      </div>
      {/* Outside the part that scrolls: a status covers nothing there. */}
      <div className="monailabel-panel-status">
        <small role="status" className="monailabel-aids-status">
          {aidsStatus}
        </small>
        {jobStatus && <small role="status">{jobStatus}</small>}
        <small id="monailabel-voice-status" role="status">
          {voiceNote ||
            (voiceState === "starting"
              ? "Starting microphone…"
              : voiceState === "listening"
                ? "Listening… tap the stop button when finished."
                : "")}
        </small>
      </div>
      <div className="monailabel-composer">
        <textarea
          aria-label="Annotation prompt"
          {...shortcut("prompt", "Focus the prompt box")}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.ctrlKey && e.key === "Enter") {
              e.preventDefault();
              send();
            }
          }}
          placeholder="Ask about this image…"
          rows={2}
        />
        <div className="monailabel-composer-actions">
          <label>
            <input
              type="checkbox"
              checked={readReplies}
              disabled={!voice.current?.canSpeak}
              onChange={(event) => {
                setReadReplies(event.target.checked);
                if (event.target.checked)
                  voice.current?.speak("Spoken replies on.");
                else voice.current?.stopSpeaking();
              }}
            />
            Read replies
          </label>
          <div className="monailabel-composer-buttons">
            {/* Beside the buttons it stands in for, so that nothing moves. */}
            {busy && (
              <button
                type="button"
                className="monailabel-button monailabel-cancel"
                onClick={() => {
                  const job = state.current.job;
                  if (job)
                    api("/jobs/" + job + "/cancel", {}).catch((e) =>
                      log(e.message),
                    );
                }}
              >
                Cancel job
              </button>
            )}
            <button
              type="button"
              className="monailabel-microphone"
              aria-label={
                voiceState === "idle" ? "Use microphone" : "Stop microphone"
              }
              aria-pressed={voiceState !== "idle"}
              aria-describedby="monailabel-voice-status"
              disabled={!voiceAvailable || !ready || busy}
              title={
                voice.current?.unavailable ||
                (voiceState === "idle" ? "Use microphone" : "Stop microphone")
              }
              onClick={() => {
                setVoiceNote("");
                if (voiceState === "idle") voice.current?.start();
                else voice.current?.stop();
              }}
            >
              {voiceState === "idle" ? (
                <svg
                  viewBox="0 0 24 24"
                  width="20"
                  height="20"
                  fill={name === "update" ? "currentColor" : "none"}
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <rect x="9" y="2" width="6" height="12" rx="3" />
                  <path d="M5 10v1a7 7 0 0 0 14 0v-1M12 18v4M8 22h8" />
                </svg>
              ) : (
                <svg
                  viewBox="0 0 24 24"
                  width="20"
                  height="20"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <rect x="5" y="5" width="14" height="14" rx="2" />
                </svg>
              )}
            </button>
            <button
              type="button"
              className="monailabel-send"
              aria-label="Send prompt"
              title="Send prompt (Ctrl+Enter)"
              aria-keyshortcuts="Control+Enter"
              disabled={!ready || busy || (!permission && !canReview)}
              onClick={send}
            >
              <svg
                viewBox="0 0 24 24"
                width="20"
                height="20"
                fill={name === "update" ? "currentColor" : "none"}
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="m6 10 6-6 6 6M12 4v16" />
              </svg>
            </button>
          </div>
        </div>
      </div>
      {(reviewMode ? canReview : permission) && (
        <div className="monailabel-next-actions">
          {!reviewMode && (
            <button
              className="monailabel-button"
              disabled={!ready || busy}
              {...shortcut(
                "submit",
                "Submit the mask in this viewer for review",
              )}
              onClick={submit}
            >
              Submit for review
            </button>
          )}
          {!reviewMode && (
            <button
              className="monailabel-button"
              disabled={!ready || busy}
              {...shortcut(
                "main-next",
                "Submit the mask in this viewer and open the next sample",
              )}
              onClick={() =>
                run(async () => thenNext(await submitAnnotation(false)))
              }
            >
              Submit and next
            </button>
          )}
          <button
            className="monailabel-button"
            disabled={busy}
            {...shortcut("next", "Open the next sample without submitting")}
            onClick={nextSample}
          >
            Next sample
          </button>
        </div>
      )}
    </div>
  );
}
