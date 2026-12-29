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
  accountHeaders,
  annotationGuide,
  labelDot,
  modelFamilies,
  responseJSON,
  versionDay,
} from "./ui.js";
import { randomId } from "./random-id.js";
import { seenDecision } from "./review-items.js";
import {
  describeShortcuts,
  shortcutAction,
  shortcutControl,
  stepTarget,
} from "./cvat-shortcuts.js";
import {
  frameRanges,
  openNext,
  rangeLabel,
  unitFromHash,
} from "./cvat-next.js";
import { reviewAids } from "./cvat-review-aids.js";

const $ = (s) => document.querySelector(s);
const editorId = location.pathname.split("/").at(-1);
let info,
  account = "",
  seen = null,
  reviewed,
  conversation,
  activeJob,
  // The ended track the person chose to continue, and the frame they chose it on.
  resume = null,
  chatting = false,
  writing = false,
  // The submitted frame ranges of this video, and the one under review: the one
  // the address names until another is chosen. None means the whole video.
  ranges = [],
  chosenRange = unitFromHash(location.hash) || "",
  videoDecision = null,
  deciding = false,
  // The frame to show once CVAT has loaded, when the address names a range.
  arrival = null,
  aids;
const iframe = $("#editor");
const bridge = () => iframe.contentWindow?.monaiVideo;
// CVAT's own layout needs about 1200 px. On a narrower screen the panel can be put
// away to give CVAT the whole width; the choice lasts for the browser session.
const PANEL = "monailabel.cvat.panel";
function showPanel(shown) {
  $("#panel").hidden = !shown;
  $("main").classList.toggle("panel-hidden", !shown);
  $("#panel-toggle").setAttribute("aria-expanded", String(shown));
  $("#panel-toggle").textContent = shown ? "Hide panel" : "Show panel";
}
function panelChoice(choice) {
  // A browser can refuse storage; the choice then lasts until the page is left.
  try {
    if (choice) sessionStorage.setItem(PANEL, choice);
    return sessionStorage.getItem(PANEL);
  } catch {
    return null;
  }
}
$("#panel-toggle").onclick = () => {
  const shown = $("#panel").hidden;
  showPanel(shown);
  panelChoice(shown ? "shown" : "hidden");
};
showPanel(panelChoice() !== "hidden");
const status = (message, error = false) => {
  $("#status").textContent = message;
  $("#status").classList.toggle("error", error);
  // A failure is not reported into a panel nobody can see.
  if (error) showPanel(true);
};
// Looking at the pixels under the annotations changes nothing in the draft: the
// shapes are only not drawn. CVAT is told again after it reloads.
let annotationsHidden = false,
  seenEdits;
function showAnnotations(shown) {
  annotationsHidden = !shown;
  $("#annotations-toggle").textContent = shown
    ? "Hide annotations"
    : "Show annotations";
  bridge()?.showAnnotations?.(shown);
}
$("#annotations-toggle").onclick = () => {
  showAnnotations(annotationsHidden);
  status(
    annotationsHidden
      ? "Annotations are hidden on the video. The draft is unchanged."
      : "Annotations are shown again.",
  );
};
describeShortcuts(document);
const mac = /mac/i.test(
  navigator.userAgentData?.platform || navigator.platform || "",
);
// A shortcut presses its control, so it can never do what the control would refuse.
function runShortcut(action) {
  const control = shortcutControl(document, action, $("#panel"));
  if (!control) return;
  // What the action reports, and the way to cancel it, are in the panel.
  if (action !== "mask") showPanel(true);
  if (action === "prompt") control.focus();
  else if (action.endsWith("-label")) {
    const names = [...$("#target-labels").options].map((o) => o.value);
    const name = stepTarget(
      names,
      control.value,
      action === "next-label" ? 1 : -1,
    );
    if (!name || name === control.value) return;
    control.value = name;
    control.oninput();
    status(`Target label: ${name}.`);
  } else control.click();
}
document.addEventListener("keydown", (event) => {
  const action = shortcutAction(event, mac);
  if (!action) return;
  event.preventDefault();
  runShortcut(action);
});
// Keys pressed while CVAT has the keyboard never reach this page: CVAT's frame
// sees them and sends the action here.
window.addEventListener("message", (event) => {
  if (
    event.origin === location.origin &&
    event.source === iframe.contentWindow &&
    typeof event.data?.monailabelShortcut === "string"
  )
    runShortcut(event.data.monailabelShortcut);
});
$("#prompt").onkeydown = (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    if (!$("#send").disabled) $("#chat").requestSubmit();
  }
};
async function api(path, method = "GET", body) {
  const response = await fetch("/api" + path, {
    method,
    headers: accountHeaders(account, body),
    body: body ? JSON.stringify(body) : undefined,
  });
  const result = await responseJSON(response);
  if (!response.ok)
    throw Object.assign(
      new Error(
        typeof result?.detail === "string"
          ? result.detail
          : "The request could not be completed.",
      ),
      { status: response.status },
    );
  return result;
}
// A verdict names the latest decision this reviewer was shown and the revision
// open here, so the server can refuse to replace a newer one unseen.
function showDecision(decision) {
  seen = decision;
  const verdict = {
    accepted: "Accepted",
    changes_requested: "Changes requested",
    pending: "Pending",
  }[seen?.verdict];
  $("#decision").textContent = seen
    ? `Latest decision: ${verdict}${seen.comment ? ` · ${seen.comment}` : ""}`
    : "";
}
const selectedRange = () =>
  ranges.find((range) => range.id === $("#review-item").value) || null;
// An editor opened for annotation is for annotating and submitting. It shows,
// reads and decides nothing of review, whatever the person's roles are.
const reviewing = () => info?.editor.mode === "review";
const canDecide = () =>
  reviewing() && info.roles.some((r) => ["manager", "reviewer"].includes(r));
// The editor session as it is now and, in a review, what there is to decide.
async function loadReview() {
  info = await api(`/cvat/editors/${editorId}`);
  if (!reviewing()) return;
  const decisions = await api(`/projects/${info.project.id}/decisions`);
  videoDecision = seenDecision(decisions, info.video.annotation_id);
  // A review decides the whole video or one of its submitted frame ranges.
  ranges = frameRanges(
    await api(`/projects/${info.project.id}/review-units`),
    decisions,
    info.video.id,
  );
  $("#review-item").replaceChildren(
    new Option("Whole video", ""),
    ...ranges.map((range) => new Option(rangeLabel(range), range.id)),
  );
  $("#review-item").value = ranges.some((range) => range.id === chosenRange)
    ? chosenRange
    : "";
  $("#review-item").hidden = !ranges.length;
  $('label[for="review-item"]').hidden = !ranges.length;
  showDecision(selectedRange() ? selectedRange().decision : videoDecision);
}
$("#review-item").onchange = safely(async () => {
  const range = selectedRange();
  chosenRange = range?.id || "";
  showDecision(range ? range.decision : videoDecision);
  aids?.refresh();
  if (range && bridge()?.ready()) {
    await bridge().setFrame(range.scope.start);
    status(`Reviewing ${range.name}.`);
  }
});
function safely(fn) {
  return async (event) => {
    event?.preventDefault();
    try {
      await fn();
    } catch (error) {
      status(error.message, true);
    }
  };
}
function canEdit() {
  return (
    info.roles.includes("manager") ||
    info.roles.includes(
      info.editor.mode === "review" ? "reviewer" : "annotator",
    )
  );
}
async function currentContext() {
  const native = await bridge().context();
  const labelId = Object.entries(info.editor.label_map).find(
    ([, cvatId]) => cvatId === native.label,
  )?.[0];
  const labels = info.project.labels.filter(
    (label) => label.id && info.editor.label_map[label.id],
  );
  return {
    viewer_actions:
      canEdit() && !info.editor.submitted_annotation_id
        ? [
            "clear_video_annotations",
            "video_interaction",
            "undo",
            "redo",
            "save_draft",
            "submit",
          ]
        : [],
    video: {
      hint_revision: hintRevision,
      object_key: objectIdentity,
      video_id: info.video.id,
      editor_id: editorId,
      frame: native.frame,
      client_id: native.client_id,
      label_id: labelId ? Number(labelId) : null,
      available_label_ids: Object.entries(info.editor.label_map)
        .filter(([, id]) => native.labels.includes(id))
        .map(([id]) => Number(id)),
      box: native.box,
      points: native.points,
      mask: native.mask,
      occluded: native.occluded,
      draft_signature: native.draft_signature,
      continue_client_id:
        resume?.frame === native.frame && resume.id === native.client_id
          ? resume.id
          : null,
    },
    base_revision: info.editor.base_revision,
    model_id: $("#detection-model").value || null,
    interaction_mode: inputMode,
    interaction_target: $("#target-label").value.trim(),
    spatial_prompt: selectedModel()?.interaction?.video_scopes?.length
      ? currentSpatial()
      : null,
    label_ids: labelId
      ? [Number(labelId)]
      : labels.length === 1
        ? [labels[0].id]
        : [],
  };
}
async function watch(jobId, guard) {
  activeJob = jobId;
  $("#cancel").hidden = false;
  try {
    for (;;) {
      const job = await api(`/jobs/${jobId}`);
      status(job.progress_message || "Working…");
      if (job.status === "succeeded") {
        if (job.result.video_proposal_id) {
          const proposal = await api(
            `/videos/${info.video.id}/tracking-proposals/${job.result.video_proposal_id}`,
          );
          if (guard && guard !== interactionSignature())
            throw new Error(
              "The frame, target or inputs changed. Run Update again; your draft is preserved.",
            );
          await applyResult(proposal);
        } else status("Done.");
        return;
      }
      if (["failed", "cancelled", "interrupted"].includes(job.status))
        throw new Error(job.error || `Job ${job.status}.`);
      await new Promise((resolve) => setTimeout(resolve, 800));
    }
  } finally {
    activeJob = null;
    $("#cancel").hidden = true;
  }
}
$("#cancel").onclick = safely(async () => {
  if (activeJob) {
    await api(`/jobs/${activeJob}/cancel`, "POST", {});
    status("Cancellation requested.");
  }
});
async function applyResult(proposal) {
  if (writing)
    throw new Error("Wait for the current draft operation to finish.");
  writing = true;
  iframe.inert = true;
  try {
    // Revalidate the saved revision and native draft immediately before applying.
    await api(`/videos/${info.video.id}/tracking-proposals/${proposal.id}`);
    // A result is never put into the draft unseen.
    showAnnotations(true);
    const addedId = await bridge().apply(
      proposal,
      info.editor.label_map[proposal.request.label_id],
    );
    if (addedId != null && proposal.request.spatial_prompt) {
      const old = objectIdentity;
      objectIdentity = String(addedId);
      labelObjects.set(
        $("#target-label").value.trim().toLocaleLowerCase(),
        objectIdentity,
      );
      for (const [key, hints] of [...inputHints]) {
        const parts = JSON.parse(key);
        if (parts[0] === old) {
          parts[0] = objectIdentity;
          inputHints.set(JSON.stringify(parts), hints);
          inputHints.delete(key);
        }
      }
      hintRevision = randomId();
      refreshObjects();
    }
    // A lost track's last keyframe only ends it; it carries no annotation.
    const keys = proposal.loss
      ? proposal.keyframes.slice(0, -1)
      : proposal.keyframes;
    const range =
      keys.length === 1
        ? `frame ${keys[0].frame}`
        : `frames ${keys[0].frame}–${keys.at(-1).frame}`;
    const shape = {
      box: "Bounding box",
      polygon: "Segmentation",
      mask: "Pixel mask",
    }[proposal.request.output];
    const source = proposal.detection
      ? ` using ${proposal.detection.model_name}`
      : "";
    const action = proposal.request.client_id === null ? "added" : "updated";
    message(
      `${shape} ${action} in your draft on ${range}${source}. Review and correct it before submitting.`,
    );
    const warnings = (proposal.warnings || []).join(" ");
    if (warnings) message(warnings);
    if (proposal.masks_key) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Segmentation details";
      const link = document.createElement("a");
      link.textContent = "Download original masks";
      link.href = `/api/videos/${info.video.id}/tracking-proposals/${proposal.id}/masks`;
      details.append(summary, link);
      $("#messages").append(details);
    }
    status(
      proposal.loss
        ? `Tracking lost the target at frame ${proposal.loss.frame}. ` +
            // A mask has no track to continue: its label takes the next mask drawn.
            (proposal.request.output === "mask"
              ? `The mask ends at frame ${proposal.loss.frame - 1}; go to a later frame, draw the mask there with the brush, select it and track again.`
              : `The track ends at frame ${proposal.loss.frame - 1}; go to a later frame and choose Continue here.`)
        : "Annotation added to draft. Use Undo proposal to take it back.",
      Boolean(proposal.loss),
    );
  } finally {
    writing = false;
    iframe.inert = false;
  }
}
let endedRender = "",
  endedPending = false;
// Offer the tracks that ended before this frame, so one can be continued here.
async function refreshEnded() {
  if (endedPending) return;
  endedPending = true;
  try {
    const tracks =
      canEdit() && !info.editor.submitted_annotation_id
        ? await bridge().ended()
        : [];
    const signature = JSON.stringify(tracks);
    if (signature !== endedRender) {
      endedRender = signature;
      const chosen = $("#resume-track").value;
      $("#resume-track").replaceChildren(
        ...tracks.map(
          (t) => new Option(`${t.name} · track ${t.id} (ended)`, String(t.id)),
        ),
      );
      if (tracks.some((t) => String(t.id) === chosen))
        $("#resume-track").value = chosen;
      $("#resume").hidden = !tracks.length;
    }
  } catch {
    // The viewer is between frames; the next tick reads it again.
  } finally {
    endedPending = false;
  }
}
$("#resume-here").onclick = safely(async () => {
  if (chatting || writing || activeJob || !$("#resume-track").value) return;
  writing = true;
  iframe.inert = true;
  try {
    const track = await bridge().reveal(Number($("#resume-track").value));
    resume = { ...track, frame: bridge().frame() };
    const label = info.project.labels.find(
      (l) => info.editor.label_map[l.id] === track.label,
    );
    if (label && track.shape === "polygon") {
      // Points and boxes placed next refine this track, not a new object.
      labelObjects.set(label.name.toLocaleLowerCase(), String(track.id));
      $("#target-label").value = label.name;
      $("#target-label").oninput();
    }
    message(
      `Track ${track.id} is shown again on frame ${resume.frame} with its last shape. Move it onto the target, then ask to track it from here; or ask to find the tool and continue. Frames before this one are not changed.`,
    );
    status("Track continued on this frame. Use CVAT Undo to revert.");
  } finally {
    writing = false;
    iframe.inert = false;
  }
});
// `onward` is set when the next sample is opened right after a submission.
async function save(submit, onward = false) {
  if (writing) return;
  writing = true;
  iframe.inert = true;
  try {
    await bridge().save();
    if (submit) {
      const result = await api(`/videos/${info.video.id}/cvat-submit`, "POST", {
        editor_id: editorId,
        // A proposal that was undone must not mark a track as lost by a tracker.
        undone_proposal_ids: bridge().undoneProposals(),
      });
      await loadReview();
      reviewed = result.revision;
      // What is compared from here on is the revision just submitted.
      aids?.refresh();
      $("#revision").textContent = `Revision ${result.revision} · submitted`;
      // A reviewer decides here on the correction they submitted themselves.
      $("#review").hidden = !canDecide();
      status(
        onward
          ? "Tracks submitted for review."
          : "Tracks submitted for review. Choose Next sample to go on, or return to the workspace to open the new revision.",
      );
    } else status("CVAT draft saved.");
  } finally {
    writing = false;
    iframe.inert = false;
  }
}
// Take back the last applied proposal as a whole. The caller holds the write lock.
async function takeBackProposal() {
  const { removed, restored } = await bridge().undoProposal();
  // CVAT numbers a restored track anew; follow it, and forget a track that is gone.
  const next = restored === null ? "new-" + randomId() : String(restored);
  for (const [label, identity] of [...labelObjects])
    if (identity === String(removed)) labelObjects.set(label, next);
  if (objectIdentity === String(removed)) {
    for (const [key, hints] of [...inputHints]) {
      const parts = JSON.parse(key);
      if (parts[0] === objectIdentity) {
        parts[0] = next;
        inputHints.set(JSON.stringify(parts), hints);
        inputHints.delete(key);
      }
    }
    objectIdentity = next;
  }
  if (resume?.id === removed)
    resume = restored === null ? null : { ...resume, id: restored };
  hintRevision = randomId();
  hintRender = "";
  objectsRender = "";
  message(
    "Undid the last applied proposal. The draft is as it was before it; CVAT's own undo history starts again from here.",
  );
  status("Proposal undone.");
}
$("#undo-proposal").onclick = safely(async () => {
  if (chatting || activeJob) return;
  if (writing)
    throw new Error("Wait for the current draft operation to finish.");
  writing = true;
  iframe.inert = true;
  try {
    await takeBackProposal();
  } finally {
    writing = false;
    iframe.inert = false;
  }
});
async function editDraft(action) {
  if (writing)
    throw new Error("Wait for the current draft operation to finish.");
  writing = true;
  iframe.inert = true;
  try {
    info = await api(`/cvat/editors/${editorId}`);
    if (
      !canEdit() ||
      info.editor.submitted_annotation_id ||
      action.project_id !== info.project.id ||
      action.video_id !== info.video.id ||
      action.editor_id !== editorId ||
      action.base_revision !== info.video.revision ||
      action.base_revision !== info.editor.base_revision
    )
      throw new Error(
        "This video session changed. Reopen it; your draft is preserved.",
      );
    if ((await bridge().snapshot()) !== action.draft_signature)
      throw new Error(
        "Your CVAT draft changed. Retry the request to keep your edits.",
      );
    if (action.client_action === "clear_video_annotations") {
      const count = await bridge().clear(
        action,
        action.label_ids.map((id) => info.editor.label_map[id]),
      );
      message(
        count
          ? "Cleared the requested annotations. Say ‘undo’ to restore them."
          : "No matching annotations on the requested frames.",
      );
      status(count ? "Draft updated. Submit when ready." : "Draft unchanged.");
    } else if (
      action.operation === "undo" &&
      (await bridge().proposalIsLast())
    ) {
      // A proposal is undone as a whole, not one keyframe at a time.
      await takeBackProposal();
    } else if (["undo", "redo"].includes(action.operation)) {
      await bridge().history(action.operation, action.draft_signature);
      status(
        action.operation === "undo"
          ? "Undid the last edit."
          : "Redid the last edit.",
      );
    } else if (["save_draft", "submit"].includes(action.operation)) {
      // save() owns the same write lock and rechecks submission on the server.
      writing = false;
      await save(action.operation === "submit");
    } else throw new Error("Unsupported CVAT draft operation.");
  } finally {
    writing = false;
    iframe.inert = false;
  }
}
// Leave for the sample the server names next. The draft is saved in CVAT first
// and the editor is held still meanwhile, so nothing drawn here is lost on the way.
// `done` is what was just submitted or decided, kept in front of the progress.
async function goNext(done = "") {
  if (writing)
    throw new Error("Wait for the current draft operation to finish.");
  writing = true;
  iframe.inert = true;
  const said = done ? done + " " : "";
  try {
    const result = await openNext({
      api,
      projectId: info.project.id,
      mode: info.editor.mode,
      current: info.video.id,
      unit: selectedRange()?.id,
      here: location.href,
      // A submitted editor has no draft left, and a reader has none to save.
      save:
        bridge()?.ready() && canEdit() && !info.editor.submitted_annotation_id
          ? () => bridge().save()
          : undefined,
      started: (id) => {
        activeJob = id;
        $("#cancel").hidden = false;
      },
      finished: () => {
        activeJob = null;
        $("#cancel").hidden = true;
      },
      progress: (text) => status(said + text),
      leave: (address) => location.assign(address),
    });
    if (!result.opened) status(said + result.message);
    else if (result.same) {
      // Another frame range of this video: the editor that is open shows it.
      chosenRange = result.unit.id;
      await loadReview();
      if (!selectedRange())
        throw new Error(
          "The next frame range changed. Choose Next sample again.",
        );
      aids?.refresh();
      if (bridge()?.ready()) await bridge().setFrame(result.unit.scope.start);
      status(`${said}Next: ${result.unit.name} of this video.`);
    }
  } finally {
    writing = false;
    iframe.inert = false;
  }
}
$("#save").onclick = safely(() => save(false));
$("#submit").onclick = safely(() => save(true));
$("#next-sample").onclick = safely(async () => {
  if (chatting || writing || activeJob) return;
  await goNext();
});
$("#submit-next").onclick = safely(async () => {
  if (chatting || writing || activeJob) return;
  await save(true, true);
  // Only a submission that went through moves on.
  if (info.editor.submitted_annotation_id)
    await goNext("Tracks submitted for review.");
});
for (const [id, verdict, next] of [
  ["accept", "accepted", false],
  ["changes", "changes_requested", false],
  ["accept-next", "accepted", true],
  ["changes-next", "changes_requested", true],
])
  $("#" + id).onclick = safely(async () => {
    if (!canDecide()) return;
    if (deciding || (next && (chatting || writing || activeJob))) return;
    const buttons = [$("#accept"), $("#changes")];
    buttons.forEach((button) => (button.disabled = true));
    deciding = true;
    const range = selectedRange();
    try {
      showDecision(
        await api(
          range
            ? `/review-units/${range.id}/decision`
            : `/videos/${info.video.id}/decision`,
          "POST",
          {
            base_revision: range ? range.revision : reviewed,
            verdict,
            comment: $("#review-comment").value.trim(),
            decision_id: seen?.id ?? null,
          },
        ),
      );
    } catch (error) {
      // Another decision or revision arrived first. Show the current one and
      // let the reviewer decide again; a newer revision is opened from the workspace.
      if (error.status === 409) {
        await loadReview().catch(() => {});
        $("#review").hidden ||= info.video.revision !== reviewed;
      }
      throw error;
    } finally {
      deciding = false;
      buttons.forEach((button) => (button.disabled = false));
    }
    $("#review-comment").value = "";
    const what = range ? range.name : "the submitted revision";
    const done =
      verdict === "accepted"
        ? `${range ? range.name : "Submitted revision"} accepted.`
        : `Changes requested for ${what}.`;
    status(done);
    // The list of ranges shows the decision just recorded.
    if (ranges.length) await loadReview().catch(() => {});
    if (next) await goNext(done);
  });
function message(text, user = false) {
  $("#welcome")?.remove();
  const node = document.createElement("p");
  node.textContent = text;
  node.className = user ? "user" : "assistant";
  $("#messages").append(node);
  $("#messages").scrollTop = $("#messages").scrollHeight;
}
async function refreshLabels() {
  writing = true;
  iframe.inert = true;
  try {
    const previous = bridge();
    const frame = previous.frame();
    // Save this task's draft before replacing the native session's label list.
    // This does not submit annotations or change their review status.
    await previous.save();
    info = await api(`/cvat/editors/${editorId}`);
    showTargetColor();
    iframe.contentWindow.location.reload();
    const deadline = Date.now() + 60000;
    while (bridge() === previous || !bridge()?.ready()) {
      if (Date.now() > deadline)
        throw new Error(
          "The viewer is still loading. Your draft is saved; retry when ready.",
        );
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    await bridge().setFrame(frame);
  } finally {
    writing = false;
    iframe.inert = false;
  }
}
$("#chat").onsubmit = safely(async () => {
  if (chatting || writing) return;
  if (!bridge())
    throw new Error("Wait for the video to load before asking the assistant.");
  const prompt = $("#prompt").value.trim();
  if (!prompt) return;
  $("#send").disabled = true;
  chatting = true;
  message(prompt, true);
  $("#prompt").value = "";
  try {
    for (let attempt = 0; attempt < 2; attempt++) {
      const reply = await api(
        `/projects/${info.project.id}/assistant`,
        "POST",
        {
          message: prompt,
          context: await currentContext(),
          conversation_id: conversation || null,
          request_id: randomId(),
        },
      );
      conversation = reply.conversation_id;
      message(reply.message);
      if (reply.data?.client_action === "refresh_video_labels") {
        status("Updating viewer labels…");
        await refreshLabels();
        if (attempt)
          throw new Error(
            "Viewer labels updated. Please repeat your annotation prompt.",
          );
        continue;
      }
      if (reply.data?.client_action === "video_interaction")
        await applyInputAction(reply.data);
      if (
        ["clear_video_annotations", "video_edit"].includes(
          reply.data?.client_action,
        )
      )
        await editDraft(reply.data);
      if (reply.job_id) await watch(reply.job_id);
      break;
    }
  } finally {
    chatting = false;
    $("#send").disabled = false;
  }
});
let hintRevision = randomId();
let inputMode = "navigate",
  objectIdentity = "new-" + randomId();
const inputHints = new Map(),
  labelObjects = new Map();
let hintRender = "",
  objectsRender = "";
const selectedModel = () =>
  info?.detection_models.find((m) => m.id === $("#detection-model").value);
// A trained model is listed once in Model. Its entry stands for one of its versions:
// the newest, until Version beside it or a request chooses another.
const entries = new Map();
const familyOf = (id) =>
  modelFamilies(info?.detection_models || []).find((family) =>
    family.versions.some((m) => m.id === id),
  );
function showVersions() {
  const family = familyOf($("#detection-model").value);
  const versions = family?.versions.length > 1 ? family.versions : [];
  $("#model-version").hidden = !versions.length;
  $('label[for="model-version"]').hidden = !versions.length;
  $("#model-version").replaceChildren(
    ...[...versions]
      .reverse()
      .map((m) => new Option(versionDay(family, m), m.id)),
  );
  if (versions.length) $("#model-version").value = $("#detection-model").value;
}
// Choose a model by its id, whichever version of its entry it is.
function chooseModel(id) {
  const entry = entries.get(familyOf(id)?.key);
  if (entry) entry.value = id;
  $("#detection-model").value = entry ? id : "";
  showVersions();
}
// The color of the label named in Target label: the project's, or the standard
// color the chosen model's name gets when it becomes a label.
function showTargetColor() {
  const name = $("#target-label").value.trim().toLocaleLowerCase();
  const named = ([key]) => key.toLocaleLowerCase() === name;
  const color =
    info?.project.labels.find((l) => l.id && named([l.name]))?.color ||
    Object.entries(selectedModel()?.target_colors || {}).find(named)?.[1];
  $("#target-color").innerHTML = color ? labelDot(color) : "";
  $("#target-color").hidden = !color;
}
// What the server answers when asked to track a range with the chosen model: a
// fine-tuned SAM version segments one frame at a time.
const rangeRefusal = () =>
  info?.range_refusals?.[$("#detection-model").value] || "";
const hintKey = () =>
  JSON.stringify([
    objectIdentity,
    $("#target-label").value.trim().toLocaleLowerCase(),
    bridge().frame(),
  ]);
function currentSpatial() {
  const hints = inputHints.get(hintKey()) || [];
  const points = hints
    .filter((h) => h.kind === "point")
    .map((h) => ({
      coordinates: [...h.coordinates[0]].reverse(),
      positive: h.positive,
    }));
  const box =
    hints
      .find((h) => h.kind === "box")
      ?.coordinates.map((p) => [...p].reverse()) || null;
  return box || points.some((p) => p.positive) ? { points, box } : null;
}
const interactionSignature = () =>
  JSON.stringify([
    hintKey(),
    selectedModel()?.id,
    inputHints.get(hintKey()) || [],
  ]);
function refreshObjects() {
  const label = info.project.labels.find(
    (l) =>
      l.name.toLocaleLowerCase() ===
      $("#target-label").value.trim().toLocaleLowerCase(),
  );
  const objects = (bridge()?.objects() || []).filter(
    (o) => o.label === info.editor.label_map[label?.id],
  );
  const signature = JSON.stringify([objects, objectIdentity]);
  if (signature === objectsRender) return;
  objectsRender = signature;
  $("#target-object").replaceChildren(
    new Option("New object", "new"),
    ...objects.map(
      (o) =>
        new Option(
          `${o.name} · ${o.mask ? "mask" : "object"} ${o.id}`,
          String(o.id),
        ),
    ),
  );
  $("#target-object").value = objects.some(
    (o) => String(o.id) === objectIdentity,
  )
    ? objectIdentity
    : "new";
}
function configureModel() {
  inputMode = "navigate";
  hintRender = "";
  const model = selectedModel();
  const inputs = model?.interaction?.video_scopes?.length
    ? model.interaction.inputs
    : {};
  $("#input-tools").replaceChildren();
  const paths = {
    positive: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18 M8 12h8 M12 8v8",
    negative: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18 M8 12h8",
    box: "M5 3H3v2 M8 3h8 M19 3h2v2 M21 8v8 M21 19v2h-2 M16 21H8 M5 21H3v-2 M3 16V8",
  };
  for (const [mode, kind, label] of [
    ["positive", "positive_point", "+ Point"],
    ["negative", "negative_point", "− Point"],
    ["box", "box", "Box"],
  ]) {
    if (!inputs[kind]) continue;
    const button = document.createElement("button");
    button.dataset.mode = mode;
    button.title = label;
    button.setAttribute("aria-label", label);
    button.disabled = true;
    button.setAttribute("aria-pressed", "false");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    const path = document.createElementNS(svg.namespaceURI, "path");
    path.setAttribute("d", paths[mode]);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.8");
    svg.append(path);
    button.append(svg);
    button.onclick = () => {
      inputMode = inputMode === mode ? "navigate" : mode;
      syncInteraction();
    };
    $("#input-tools").append(button);
  }
  $("#input-separator").hidden = !$("#input-tools").children.length;
  const names =
    model?.supported_targets ??
    info.project.labels.filter((l) => l.id).map((l) => l.name);
  $("#target-labels").replaceChildren(
    ...names.map((name) => new Option(name, name)),
  );
  $("#target-object").hidden = !Object.keys(inputs).length;
  $('label[for="target-object"]').hidden = $("#target-object").hidden;
  showTargetColor();
}
function syncInteraction() {
  refreshObjects();
  const disabled =
    chatting ||
    writing ||
    !!activeJob ||
    !canEdit() ||
    !!info.editor.submitted_annotation_id;
  for (const id of [
    "detection-model",
    "model-version",
    "target-label",
    "target-object",
    "track-count",
    "resume-track",
    "resume-here",
  ])
    $("#" + id).disabled = disabled;
  const hasTarget = !!$("#target-label").value.trim();
  for (const button of $("#input-tools").children) {
    button.disabled = disabled || !hasTarget;
    button.setAttribute(
      "aria-pressed",
      String(inputMode === button.dataset.mode),
    );
  }
  const canUpdate = hasTarget && !!selectedModel();
  const refusal = rangeRefusal();
  $("#update-frame").disabled = disabled || !canUpdate;
  $("#track-range").disabled = disabled || !canUpdate || !!refusal;
  $("#track-count").disabled = disabled || !!refusal;
  $("#range-refusal").textContent = refusal;
  $("#range-refusal").hidden = !refusal;
  $("#undo-proposal").disabled = disabled || !bridge().proposalApplied();
  $("#update-options summary").setAttribute("aria-disabled", String(disabled));
  const interactive = !!selectedModel()?.interaction?.video_scopes?.length;
  const options = {
    key: hintKey(),
    mode: interactive ? inputMode : "navigate",
    hints: interactive ? inputHints.get(hintKey()) || [] : [],
    width: info.video.width,
    height: info.video.height,
    disabled: disabled || !interactive,
    geometry: bridge().frame(),
  };
  const signature = JSON.stringify(options);
  if (signature !== hintRender) {
    hintRender = signature;
    const key = options.key;
    bridge()
      .configureHints(
        options,
        (hints) => {
          inputHints.set(key, hints);
          hintRevision = randomId();
          hintRender = "";
        },
        () => {
          inputMode = "navigate";
          hintRender = "";
        },
      )
      .catch((error) => status(error.message, true));
  }
}
$("#detection-model").onchange = () => {
  showVersions();
  configureModel();
};
$("#model-version").onchange = () => {
  chooseModel($("#model-version").value);
  configureModel();
};
$("#target-label").oninput = () => {
  showTargetColor();
  inputMode = "navigate";
  const label = $("#target-label").value.trim().toLocaleLowerCase();
  if (!labelObjects.has(label)) labelObjects.set(label, "new-" + randomId());
  objectIdentity = labelObjects.get(label);
  hintRender = "";
};
$("#target-object").onchange = () => {
  objectIdentity =
    $("#target-object").value === "new"
      ? "new-" + randomId()
      : $("#target-object").value;
  labelObjects.set(
    $("#target-label").value.trim().toLocaleLowerCase(),
    objectIdentity,
  );
  inputMode = "navigate";
  hintRender = "";
};
$("#update-options summary").onclick = (event) => {
  if (event.currentTarget.getAttribute("aria-disabled") === "true")
    event.preventDefault();
};
document.addEventListener("click", (event) => {
  if (!$("#update-options").contains(event.target))
    $("#update-options").open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    inputMode = "navigate";
    $("#update-options").open = false;
  }
});
async function applyInputAction(action) {
  if (
    action.video_id !== info.video.id ||
    action.editor_id !== editorId ||
    action.base_revision !== info.editor.base_revision ||
    action.frame !== bridge().frame() ||
    action.hint_revision !== hintRevision ||
    action.object_key !== objectIdentity ||
    action.draft_signature !== (await bridge().snapshot())
  )
    throw new Error(
      "The viewer changed. Retry the input request; your work is preserved.",
    );
  if (action.operation === "mode") {
    if (action.model_id) {
      chooseModel(action.model_id);
      configureModel();
    }
    if (action.target) {
      $("#target-label").value = action.target;
      $("#target-label").oninput();
    }
    inputMode = action.mode;
  } else {
    for (const [key, hints] of inputHints) {
      const [object, , frame] = JSON.parse(key);
      if (
        (!action.all_objects && object !== objectIdentity) ||
        (action.scope === "current_frame" && frame !== action.frame)
      )
        continue;
      inputHints.set(
        key,
        hints.filter(
          (h) =>
            !(
              (action.kind === "all" || action.kind === h.kind) &&
              (action.polarity === "all" ||
                (h.kind === "point" &&
                  h.positive === (action.polarity === "positive")))
            ),
        ),
      );
    }
    hintRevision = randomId();
  }
  hintRender = "";
  syncInteraction();
}

async function updateVideo(track) {
  if (chatting || writing || activeJob) return;
  const model = selectedModel(),
    target = $("#target-label").value.trim();
  if (!model || !target)
    throw new Error("Choose a model and target label first.");
  if (track && rangeRefusal()) throw new Error(rangeRefusal());
  const interactive = !!model.interaction?.video_scopes?.length;
  const hints = inputHints.get(hintKey()) || [];
  const points = hints
    .filter((h) => h.kind === "point")
    .map((h) => ({
      coordinates: [...h.coordinates[0]].reverse(),
      positive: h.positive,
    }));
  const box = hints
    .find((h) => h.kind === "box")
    ?.coordinates.map((p) => [...p].reverse());
  if (interactive && !box && !points.some((p) => p.positive))
    throw new Error("Add a positive point or draw a box around one object.");
  const frame = bridge().frame();
  const count = track ? Number($("#track-count").value) : 1;
  if (
    !Number.isInteger(count) ||
    count < 1 ||
    frame + count > info.video.frames
  )
    throw new Error("Choose a tracking range within the clip.");
  chatting = true;
  inputMode = "navigate";
  $("#update-options").open = false;
  status(track ? "Preparing tracking…" : "Preparing segmentation…");
  syncInteraction();
  try {
    const result = await api(
      `/videos/${info.video.id}/editors/${editorId}/target`,
      "POST",
      { base_revision: info.editor.base_revision, model_id: model.id, target },
    );
    if (result.refresh) await refreshLabels();
    const native = await bridge().context();
    if (native.frame !== frame)
      throw new Error("The frame changed. Retry Update on the intended frame.");
    const request = {
      editor_id: editorId,
      base_revision: info.editor.base_revision,
      model_id: model.id,
      label_id: result.label_id,
      frame,
      frame_count: count,
      draft_signature: native.draft_signature,
    };
    if (interactive) {
      request.spatial_prompt = { points, box: box || null };
      request.client_id = objectIdentity.startsWith("new-")
        ? null
        : Number(objectIdentity);
      // An object that is a pixel mask is updated as one, not doubled by an outline.
      if (
        request.client_id !== null &&
        (await bridge().mask(request.client_id))
      )
        request.output = "mask";
    } else {
      request.output = "polygon";
      request.prompt = "Segment one visible instance of " + target;
      // After Continue here the segmented tool extends that track.
      if (
        resume?.frame === frame &&
        resume.id === native.client_id &&
        resume.shape === "polygon" &&
        resume.label === info.editor.label_map[result.label_id]
      )
        request.client_id = resume.id;
    }
    const guard = interactionSignature();
    const job = await api(
      `/videos/${info.video.id}/${interactive ? "interactive" : "find-and-track"}`,
      "POST",
      request,
    );
    await watch(job.id, guard);
  } finally {
    chatting = false;
    hintRender = "";
  }
}
$("#update-frame").onclick = safely(() => updateVideo(false));
$("#track-range").onclick = safely(() => updateVideo(true));

async function start() {
  // Read once: a later sign-in on this browser must not act through this editor.
  account = (await api("/auth/me")).id;
  await loadReview();
  reviewed = info.video.revision;
  $("#title").textContent = info.video.name;
  $("aside h2").insertAdjacentHTML("afterend", annotationGuide(info.project));
  $("#revision").textContent =
    `Revision ${info.editor.base_revision} · ${info.editor.mode}`;
  $("#back").href = `/datasets?project=${info.project.id}`;
  const groups = [
    ...new Set(
      info.detection_models.map((m) => m.catalog_group || "Other models"),
    ),
  ];
  for (const [index, group] of groups.entries()) {
    if (index) $("#detection-model").append(document.createElement("hr"));
    const section = document.createElement("optgroup");
    section.label = group;
    for (const family of modelFamilies(info.detection_models).filter(
      (f) => (f.versions[0].catalog_group || "Other models") === group,
    )) {
      const newest = family.versions.at(-1);
      entries.set(family.key, new Option(newest.name, newest.id));
      section.append(entries.get(family.key));
    }
    $("#detection-model").append(section);
  }
  $("#target-label").value =
    info.project.labels.filter((l) => l.id).length === 1
      ? info.project.labels.find((l) => l.id).name
      : "";
  if (
    info.detection_models.some((m) => m.id === info.project.annotation_model_id)
  )
    chooseModel(info.project.annotation_model_id);
  labelObjects.set(
    $("#target-label").value.trim().toLocaleLowerCase(),
    objectIdentity,
  );
  configureModel();
  $("#review").hidden = !(
    canDecide() &&
    info.video.annotation_id &&
    info.video.revision === info.editor.base_revision
  );
  $("#review").open = reviewing();
  // A reviewer compares before deciding. Elsewhere the aids are not made, so
  // nothing is read for them and nothing is drawn over the video.
  $("#aids").hidden = !reviewing();
  $("#aids").open = reviewing();
  // Alt+Shift+Enter is the main action of the mode, then the next sample.
  $("#submit-next").hidden = reviewing();
  $(reviewing() ? "#accept-next" : "#submit-next").setAttribute(
    "data-shortcut",
    "and-next",
  );
  describeShortcuts(document);
  arrival = selectedRange()?.scope.start ?? null;
  if (reviewing()) {
    aids = reviewAids({
      root: document,
      api,
      bridge,
      info: () => info,
      range: selectedRange,
      // The revision this editor opened, or the one it has submitted since.
      revision: () =>
        info.editor.submitted_annotation_id
          ? reviewed
          : info.editor.base_revision,
      status,
      guard: safely,
    });
    safely(aids.refresh)();
  }
  $("#selection").textContent = "Checking that CVAT is running…";
  // CVAT's own page only says that services are not healthy. Say why instead.
  const problem = await api(`/cvat/editors/${editorId}/health`)
    .then((health) => health?.problem)
    .catch(() => null);
  if (typeof problem === "string" && problem) {
    iframe.hidden = true;
    $("#unavailable").textContent = problem;
    $("#unavailable").hidden = false;
    status(problem, true);
    return;
  }
  iframe.src = `/tasks/${info.editor.task_id}/jobs/${info.editor.job_id}`;
  setInterval(() => {
    const ready = Boolean(bridge()?.ready());
    const stale = Boolean(info.editor.submitted_annotation_id);
    $("#save").disabled = !ready || !canEdit() || chatting || writing;
    $("#submit").disabled =
      !ready || !canEdit() || chatting || writing || stale;
    $("#send").disabled = !ready || chatting || writing;
    $("#annotations-toggle").disabled = !ready;
    const busy = chatting || writing || !!activeJob;
    $("#next-sample").disabled = !ready || !canEdit() || busy;
    $("#submit-next").disabled = $("#submit").disabled || !!activeJob;
    $("#accept-next").disabled = $("#changes-next").disabled =
      !ready || busy || deciding;
    aids?.tick(ready);
    if (ready && arrival !== null) {
      // The range the address names is shown first.
      const frame = arrival;
      arrival = null;
      bridge()
        .setFrame(frame)
        .catch((error) => status(error.message, true));
    }
    if (ready) {
      // An edit made while the annotations are hidden would not be seen.
      const edits = bridge().edits?.();
      if (annotationsHidden && edits !== seenEdits) {
        showAnnotations(true);
        status("The draft was edited, so its annotations are shown again.");
      }
      seenEdits = edits;
      bridge().showAnnotations?.(!annotationsHidden);
      syncInteraction();
      refreshEnded();
      $("#selection").textContent =
        `Frame ${bridge().frame()} of ${info.video.frames - 1}` +
        (bridge().hasSelection()
          ? ` · ${bridge().selection()}`
          : " · No tool selected");
    } else
      // Which part of opening the editor is still running.
      $("#selection").textContent = bridge()
        ? "CVAT is loading the video and its tracks…"
        : "Loading CVAT's interface…";
  }, 250);
}
safely(start)();
