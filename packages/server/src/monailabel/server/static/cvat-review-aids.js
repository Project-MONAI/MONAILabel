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

import { nearestPixel } from "./cvat-masks.js";

// What a reviewer compares the draft with: the revision submitted before, the
// model results the revision was drawn from, the structures it shows and the
// pins on its frames. All of it is read from the server and drawn over the
// video. None of it is a CVAT object, so none of it can be edited, saved or
// submitted, and opening it runs no model.

const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

/** "Frame 4" or "Frames 4–9" for a range whose end is exclusive. */
export const frames = (start, stop) =>
  stop - start === 1 ? `Frame ${start}` : `Frames ${start}–${stop - 1}`;

/** One sentence on what the revision, or the frame range, under review changed. */
export function changesHeadline(changes) {
  if (!changes) return "";
  if (!changes.against)
    return changes.unit_id
      ? "This frame range is submitted for the first time: there is nothing earlier to compare it with."
      : "This is the first submitted revision: there is nothing earlier to compare it with.";
  const parts = (changes.labels || [])
    .map((label) => {
      const said = [
        label.added && `added on ${plural(label.added, "frame")}`,
        label.changed && `changed on ${plural(label.changed, "frame")}`,
        label.removed && `removed from ${plural(label.removed, "frame")}`,
      ].filter(Boolean);
      return said.length ? `${label.name} ${said.join(", ")}` : "";
    })
    .filter(Boolean);
  return parts.length
    ? `Since revision ${changes.against.revision}: ${parts.join("; ")}.`
    : `Nothing changed since revision ${changes.against.revision}.`;
}

/** A changed range and the structures that changed in it, for the jump list. */
export const placeText = (place, names) =>
  `${frames(place.start, place.stop)} · ${place.label_ids
    .map((id) => names.get(id) ?? "Label")
    .join(", ")}`;

/** How far the submitted tracks follow one stored model result. */
export function proposalText(proposal) {
  const total = proposal.kept + proposal.changed;
  return (
    `${proposal.model} · ${proposal.name} · ${frames(proposal.start, proposal.stop)}: ` +
    (proposal.changed
      ? `${proposal.kept} of ${plural(total, "frame")} kept as the model proposed.`
      : "kept as the model proposed.")
  );
}

export function structureText(structure) {
  return structure.state === "present"
    ? `${structure.name} · ${plural(structure.tracks, "track")} · ${plural(structure.count, "frame")} · from frame ${structure.position[2]}`
    : `${structure.name} · not annotated`;
}

export function pinText(pin) {
  return (
    (pin.help_requested ? "Help requested · " : "") +
    `Frame ${pin.position[2]} · ${pin.author || "A member"}: ${pin.message}` +
    (pin.current === false ? ` (revision ${pin.base_revision})` : "")
  );
}

const corners = ([left, top, right, bottom]) => [
  left,
  top,
  right,
  top,
  right,
  bottom,
  left,
  bottom,
];
const outline = (key) => (key.points ? [...key.points] : corners(key.box));

/**
 * The outline a track shows on a frame, as x and y pairs, or null when it shows
 * none. A shape is held up to the keyframe that ends its track and moves evenly
 * between two shapes, as the server's own preview draws it.
 */
export function shapeAt(track, frame) {
  const keys = track.keyframes || [];
  let index = -1;
  while (index + 1 < keys.length && keys[index + 1].frame <= frame) index++;
  const key = keys[index];
  if (!key || key.outside) return null;
  // A mask is held as it is until the next keyframe.
  if (key.rle) return { mask: key, exact: true };
  const next = keys[index + 1];
  if (key.frame === frame || !next || next.outside)
    return { points: outline(key), exact: true };
  const from = key.points || key.box;
  const to = next.points || next.box;
  // CVAT matches the vertices of two different outlines itself. Here the
  // keyframe's outline is shown and the caller says that it is.
  if (from.length !== to.length) return { points: outline(key), exact: false };
  const part = (frame - key.frame) / (next.frame - key.frame);
  const moved = from.map((value, i) => value + part * (to[i] - value));
  return { points: key.points ? moved : corners(moved), exact: true };
}

/**
 * What is drawn over one frame: the earlier revision inside the frames under
 * review, the chosen model result, and the open pins of that frame.
 */
export function overlayShapes({ frame, earlier, scope, proposal, pins }) {
  const shapes = [];
  if (earlier && (!scope || (frame >= scope.start && frame < scope.stop)))
    for (const track of earlier.tracks || []) {
      const shape = shapeAt(track, frame);
      if (shape) shapes.push({ kind: "earlier", ...shape });
    }
  const proposed = (proposal || []).find(
    (key) => key.frame === frame && !key.outside,
  );
  if (proposed)
    shapes.push({
      kind: "model",
      ...(proposed.rle ? { mask: proposed } : { points: outline(proposed) }),
      exact: true,
    });
  for (const pin of pins || [])
    if (pin.position[2] === frame)
      shapes.push({ kind: "pin", points: [pin.position[1], pin.position[0]] });
  return shapes;
}

/**
 * Where a new pin goes: the middle of the selected shape, or of the frame when
 * nothing is selected. On a pixel mask it is the pixel of the mask nearest to
 * the middle of its rectangle. Row, column and frame, as the server stores a pin.
 */
export function pinSite(native, video) {
  const mask = native.mask;
  const flat =
    native.box ||
    native.points ||
    (mask && [
      mask.left,
      mask.top,
      mask.left + mask.width - 1,
      mask.top + mask.height - 1,
    ]);
  let x = (video.width - 1) / 2;
  let y = (video.height - 1) / 2;
  if (flat?.length >= 4) {
    const xs = flat.filter((_, i) => i % 2 === 0);
    const ys = flat.filter((_, i) => i % 2 === 1);
    x = (Math.min(...xs) + Math.max(...xs)) / 2;
    y = (Math.min(...ys) + Math.max(...ys)) / 2;
  }
  if (mask && !native.box && !native.points)
    [x, y] = nearestPixel(mask, Math.round(x), Math.round(y)) || [x, y];
  const within = (value, size) =>
    Math.min(size - 1, Math.max(0, Math.round(value)));
  return [within(y, video.height), within(x, video.width), native.frame];
}

/**
 * The "Review aids" part of the panel. `info`, `range` and `revision` answer
 * what is open and which revision is compared now; `guard` reports a failure of
 * a button the way the panel does.
 */
export function reviewAids({
  root,
  api,
  bridge,
  info,
  range,
  revision,
  status,
  guard,
}) {
  const $ = (selector) => root.querySelector(selector);
  let changes = null,
    proposals = [],
    pins = [],
    // The earlier tracks and the model result that are drawn, once asked for.
    earlier = null,
    proposed = null,
    // Whether an earlier outline drawn now is only its keyframe's.
    inexact = false,
    asked = 0;
  const names = () =>
    new Map(info().project.labels.map((label) => [label.id, label.name]));
  const jump = async (frame) => {
    if (!bridge()?.ready())
      throw new Error("Wait for the video to load before jumping to a frame.");
    await bridge().setFrame(frame);
  };
  // A list that jumps to the frame chosen and then shows its heading again.
  function jumpList(select, heading, options) {
    select.replaceChildren(
      new Option(heading, ""),
      ...options.map(([text, frame]) => {
        const option = new Option(text, frame == null ? "" : String(frame));
        option.disabled = frame == null;
        return option;
      }),
    );
    select.hidden = !options.length;
    select.onchange = guard(async () => {
      const frame = select.value;
      select.value = "";
      if (frame !== "") await jump(Number(frame));
    });
  }
  const chosenProposal = () =>
    proposals.find((p) => p.proposal_id === $("#model-proposals").value) ||
    proposals[0] ||
    null;

  function showChanges(error) {
    $("#changes-summary").textContent = error || changesHeadline(changes);
    jumpList(
      $("#changes-places"),
      "Jump to changed frames…",
      (changes?.places || []).map((place) => [
        placeText(place, names()),
        place.start,
      ]),
    );
    if (changes?.omitted)
      $("#changes-summary").textContent +=
        ` The ${changes.places.length} longest of ${changes.places.length + changes.omitted} changed ranges are listed.`;
    const toggle = $("#changes-overlay");
    toggle.disabled = !changes?.against;
    if (toggle.disabled) toggle.checked = false;
    // Another range has another earlier revision.
    if (earlier?.from !== changes?.against?.tracks) earlier = null;
    if (toggle.checked && !earlier) toggle.onchange();
  }

  function showProposal() {
    const proposal = chosenProposal();
    jumpList(
      $("#model-places"),
      "Jump to frames that differ from the model…",
      (proposal?.places || []).map((place) => [
        frames(place.start, place.stop),
        place.start,
      ]),
    );
    const toggle = $("#model-overlay");
    toggle.disabled = !proposal;
    if (toggle.disabled) toggle.checked = false;
    if (proposed?.from !== proposal?.proposal_id) proposed = null;
    if (toggle.checked && !proposed) toggle.onchange();
    return proposal;
  }

  function showProposals(error, unmatched, submitted) {
    const select = $("#model-proposals");
    const kept = select.value;
    select.replaceChildren(
      ...proposals.map(
        (p) =>
          new Option(
            `${p.model} · ${p.name} · ${frames(p.start, p.stop)}`,
            p.proposal_id,
          ),
      ),
    );
    if (proposals.some((p) => p.proposal_id === kept)) select.value = kept;
    select.hidden = proposals.length < 2;
    const describe = () => {
      const proposal = showProposal();
      $("#model-summary").textContent = !submitted
        ? ""
        : error ||
          (proposal
            ? proposalText(proposal)
            : "No model result is held for this revision.") +
            (unmatched
              ? ` ${plural(unmatched, "model result")} of the same session left no shape in it.`
              : "");
    };
    select.onchange = describe;
    describe();
  }

  function showStructures(coverage) {
    jumpList(
      $("#structures"),
      "Jump to a label…",
      (coverage?.structures || []).map((structure) => [
        structureText(structure),
        structure.position?.[2] ?? null,
      ]),
    );
  }

  function showPins(error) {
    $("#pins").replaceChildren(
      ...pins.map((pin) => {
        const item = root.createElement("li");
        const text = root.createElement("span");
        text.textContent = pinText(pin);
        const go = root.createElement("button");
        go.textContent = "Go to";
        go.className = "secondary";
        go.onclick = guard(() => jump(pin.position[2]));
        item.append(text, go);
        if (pin.can_resolve) {
          const resolve = root.createElement("button");
          resolve.textContent = "Resolve";
          resolve.className = "secondary";
          resolve.onclick = guard(async () => {
            await api(
              `/projects/${info().project.id}/pins/${pin.id}/resolve-pin`,
              "POST",
              {},
            );
            // The list is read first, so the words appear with the pin gone.
            await refresh();
            status("Pin resolved.");
          });
          item.append(resolve);
        }
        return item;
      }),
    );
    $("#pins-summary").textContent =
      error ||
      (pins.length
        ? `${plural(pins.length, "open pin")} on this video.`
        : "No open pins on this video.");
  }

  function showCounts() {
    const parts = ["Review aids"];
    const changed = (changes?.places?.length || 0) + (changes?.omitted || 0);
    if (changed) parts.push(plural(changed, "changed range"));
    if (pins.length) parts.push(plural(pins.length, "open pin"));
    $("#aids-summary").textContent = parts.join(" · ");
  }

  $("#changes-overlay").onchange = guard(async () => {
    const from = changes?.against?.tracks;
    if (!$("#changes-overlay").checked || !from || earlier?.from === from)
      return;
    const answer = await api(from.slice("/api".length));
    // The answer to an older question is not drawn.
    if (changes?.against?.tracks === from)
      earlier = { from, tracks: answer.document.tracks };
  });
  $("#model-overlay").onchange = guard(async () => {
    const from = chosenProposal()?.proposal_id;
    if (!$("#model-overlay").checked || !from || proposed?.from === from)
      return;
    const answer = await api(
      `/videos/${info().video.id}/model-proposals/${from}`,
    );
    if (chosenProposal()?.proposal_id === from)
      proposed = { from, keyframes: answer.keyframes };
  });

  $("#pin-add").onclick = guard(async () => {
    const message = $("#pin-comment").value.trim();
    if (!message) throw new Error("Write a comment or a question.");
    if (!bridge()?.ready())
      throw new Error("Wait for the video to load before adding a pin.");
    const native = await bridge().context();
    const { video, editor } = info();
    const label = Object.entries(editor.label_map).find(
      ([, id]) => id === native.label,
    )?.[0];
    const pin = await api(`/videos/${video.id}/pins`, "POST", {
      base_revision: video.revision,
      position: pinSite(native, video),
      label_id: label ? Number(label) : null,
      message,
      help_requested: $("#pin-help").checked,
    });
    $("#pin-comment").value = "";
    $("#pin-help").checked = false;
    await refresh();
    status(`Pin added on frame ${pin.position[2]}.`);
  });

  /** Read everything again for the video and the review item that are open. */
  async function refresh() {
    const turn = ++asked;
    const { video } = info();
    const item = range();
    const prefix = `/videos/${video.id}`;
    const base = revision();
    const query = new URLSearchParams({ base_revision: base });
    if (item) {
      query.set("unit_id", item.id);
      query.set("unit_revision", item.revision);
    }
    const submitted = Boolean(video.annotation_id);
    const [changed, model, coverage, pinned] = await Promise.allSettled([
      submitted ? api(`${prefix}/changes?${query}`) : null,
      submitted ? api(`${prefix}/model-proposals?base_revision=${base}`) : null,
      api(`${prefix}/coverage`),
      api(`${prefix}/pins`),
    ]);
    // A later question was asked meanwhile: its answer is the one to show.
    if (turn !== asked) return;
    const failed = (result) =>
      result.status === "rejected" ? result.reason.message : "";
    changes = changed.value || null;
    showChanges(
      submitted ? failed(changed) : "Nothing is submitted for this video yet.",
    );
    proposals = Array.isArray(model.value?.proposals)
      ? model.value.proposals
      : [];
    showProposals(failed(model), model.value?.unmatched || 0, submitted);
    showStructures(coverage.value);
    pins = Array.isArray(pinned.value) ? pinned.value : [];
    showPins(failed(pinned));
    showCounts();
  }

  /** Keep the overlay with the frame that is shown. Called on every tick. */
  function tick(ready) {
    if (!ready || !bridge().showOverlay) return;
    const frame = bridge().frame();
    const drawn = {
      frame,
      earlier: $("#changes-overlay").checked ? earlier : null,
      scope: changes?.scope,
      proposal: $("#model-overlay").checked ? proposed?.keyframes : null,
      pins: $("#aids").open ? pins : [],
    };
    const key = JSON.stringify([
      frame,
      drawn.earlier?.from ?? "",
      drawn.scope ?? "",
      (drawn.proposal && proposed.from) ?? "",
      drawn.pins.map((pin) => pin.id),
    ]);
    // The shapes are worked out only when what is drawn changes.
    bridge().showOverlay(key, () => {
      const shapes = overlayShapes(drawn);
      inexact = shapes.some((shape) => shape.exact === false);
      return shapes;
    });
    $("#changes-inexact").hidden = !(drawn.earlier && inexact);
  }

  return { refresh, tick };
}
