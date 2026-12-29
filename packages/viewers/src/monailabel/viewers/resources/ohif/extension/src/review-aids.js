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

// Review aids: what changed since the earlier revision, the model's mask,
// structure coverage and pins. A mask read here is shown for comparison only;
// it is never merged into the mask that is edited, saved or submitted.

const UNREADABLE = "The server's answer could not be read. Reload the viewer.";
const MOVED = "A newer revision was submitted. Reload the viewer to review it.";
const identifier = (value) =>
  typeof value === "string" && /^[A-Za-z0-9_-]{1,128}$/.test(value);
const whole = (value) => Number.isInteger(value) && value >= 0;
const number = (value) => Number(value).toLocaleString("en-US");

const wait = (ms) => new Promise((done) => setTimeout(done, ms));

function must(condition) {
  if (!condition) throw new Error(UNREADABLE);
}

/**
 * The server compares a few masks at a time and answers 429 while it is busy.
 * Ask again after a moment before telling the person.
 */
export async function whenFree(load, { tries = 3, pause = wait } = {}) {
  for (let attempt = 1; ; attempt++)
    try {
      return await load();
    } catch (error) {
      if (error.status !== 429 || attempt >= tries) throw error;
      await pause(1200);
    }
}

/** An answer about another revision than the one in the viewer is not shown. */
function current(answer, assetId, revision) {
  must(answer && typeof answer === "object" && answer.asset_id === assetId);
  if (answer.revision !== revision) throw new Error(MOVED);
}

function position(value, dimensions = 3) {
  must(
    Array.isArray(value) && value.length === dimensions && value.every(whole),
  );
  return [...value];
}

// A model's mask is the part of its proposal that the model wrote.
const MASKS = {
  annotation: (id) => "/annotations/" + id + "/mask.bin",
  proposal: (id) => "/proposals/" + id + "/model-mask.bin",
};

/**
 * Where a comparison mask is read from. Only the mask of the revision or
 * proposal the answer names is accepted, never another address.
 */
export function overlayPath(kind, id, mask) {
  const path = Object.hasOwn(MASKS, kind) && identifier(id) && MASKS[kind](id);
  if (!path || mask !== "/api" + path)
    throw new Error("This comparison cannot be shown in the viewer.");
  return path;
}

/** The bytes of a comparison mask, refused unless they fit the source grid. */
export function overlayVoxels(bytes, shape) {
  if (
    !(bytes instanceof Uint8Array) ||
    bytes.length !== shape.reduce((a, b) => a * b, 1)
  )
    throw new Error("The comparison mask does not fit this image.");
  return bytes;
}

export function readChanges(answer) {
  must(answer && typeof answer === "object");
  const unit = answer.unit === "pixels" ? "pixels" : "voxels";
  if (!answer.against)
    return { against: null, unit, labels: [], places: [], omitted: 0 };
  const { kind } = answer.against;
  const id =
    kind === "proposal"
      ? answer.against.proposal_id
      : answer.against.annotation_id;
  must(Array.isArray(answer.labels) && Array.isArray(answer.places));
  const labels = answer.labels.map((item) => {
    must(whole(item.label_id) && whole(item.added) && whole(item.removed));
    return {
      labelId: item.label_id,
      name: String(item.name ?? item.label_id),
      added: item.added,
      removed: item.removed,
    };
  });
  const places = answer.places.map((item) => {
    must(whole(item.label_id) && whole(item.added) && whole(item.removed));
    return {
      labelId: item.label_id,
      added: item.added,
      removed: item.removed,
      position: position(item.position),
    };
  });
  return {
    against: {
      kind,
      id,
      revision: whole(answer.against.revision) ? answer.against.revision : null,
      path: overlayPath(kind, id, answer.against.mask),
    },
    unit,
    labels,
    places,
    omitted: whole(answer.omitted) ? answer.omitted : 0,
  };
}

/** What differs from the earlier revision, or from one model proposal. */
export async function loadChanges(request, annotationId, proposalId = null) {
  must(identifier(annotationId) && (!proposalId || identifier(proposalId)));
  const answer = await request(
    "/annotations/" +
      annotationId +
      "/changes" +
      (proposalId ? "?against_proposal=" + proposalId : ""),
  );
  must(answer?.annotation_id === annotationId);
  return readChanges(answer);
}

/** One line of the summary for each label that differs. */
export function changeLines(changes) {
  return changes.labels
    .filter((label) => label.added || label.removed)
    .map(
      (label) =>
        label.name +
        ": " +
        number(label.added) +
        " added, " +
        number(label.removed) +
        " removed",
    );
}

/** The changed slices that the list has no room for. */
export function omittedText(changes) {
  return (
    changes.omitted +
    " more changed " +
    (changes.omitted === 1 ? "slice is" : "slices are") +
    " not listed."
  );
}

/** Slices are numbered from one, as the viewer numbers them. */
export function placeText(place) {
  return "Slice " + (place[2] + 1) + " · I " + place[0] + ", J " + place[1];
}

export function placeName(place, changes) {
  const label = changes.labels.find((item) => item.labelId === place.labelId);
  return (
    "Slice " +
    (place.position[2] + 1) +
    " · " +
    (label ? label.name : "Label " + place.labelId) +
    " +" +
    number(place.added) +
    " −" +
    number(place.removed)
  );
}

function modelMask(item) {
  must(item && Array.isArray(item.models) && Array.isArray(item.label_ids));
  return {
    proposalId: item.proposal_id,
    name: item.models.map((model) => String(model.name)).join(" + ") || "Model",
    labelIds: item.label_ids.filter(whole),
    createdAt: typeof item.created_at === "string" ? item.created_at : "",
    path: overlayPath("proposal", item.proposal_id, item.mask),
  };
}

/** Stored comparisons of one model are told apart by when they were made. */
export function predictionName(item) {
  const made = new Date(item.createdAt);
  if (Number.isNaN(made.getTime())) return item.name;
  const two = (value) => String(value).padStart(2, "0");
  return (
    item.name +
    " · " +
    [made.getFullYear(), two(made.getMonth() + 1), two(made.getDate())].join(
      "-",
    ) +
    " " +
    two(made.getHours()) +
    ":" +
    two(made.getMinutes())
  );
}

export function readModelMasks(answer) {
  must(answer && Array.isArray(answer.predictions));
  must(Array.isArray(answer.models));
  return {
    origin: answer.origin ? modelMask(answer.origin) : null,
    predictions: answer.predictions.map(modelMask),
    models: answer.models.map((model) => {
      must(identifier(model.id));
      return { id: model.id, name: String(model.name) };
    }),
  };
}

export async function loadModelMasks(request, assetId, revision) {
  const answer = await request("/assets/" + assetId + "/model-masks");
  current(answer, assetId, revision);
  return readModelMasks(answer);
}

/**
 * Ask a model for a prediction to compare with. This is the one action here
 * that starts a model run; the prediction is stored for comparison only.
 */
export async function runComparison(
  request,
  assetId,
  modelId,
  baseRevision,
  { started = () => {}, progress = () => {}, pause = wait } = {},
) {
  let job = await request("/assets/" + assetId + "/model-masks", {
    model_id: modelId,
    base_revision: baseRevision,
  });
  started(job);
  while (["queued", "running"].includes(job.status)) {
    progress(job.progress_message || "Running the model for comparison…");
    await pause(700);
    job = await request("/jobs/" + job.id);
  }
  if (job.status !== "succeeded")
    throw new Error(
      job.error || "The comparison could not be made: " + job.status + ".",
    );
  must(identifier(job.result?.proposal_id));
  return job.result.proposal_id;
}

// The words of the coverage form in the web page.
export const COVERAGE = {
  present: "Present",
  absent: "Confirmed absent",
  uncertain: "Uncertain",
  uninspected: "Uninspected",
};

export function readCoverage(answer) {
  must(answer && Array.isArray(answer.structures));
  return {
    revision: whole(answer.revision) ? answer.revision : 0,
    recordable: answer.recordable === true,
    structures: answer.structures.map((item) => {
      must(whole(item.label_id) && item.label_id > 0);
      return {
        labelId: item.label_id,
        name: String(item.name ?? item.label_id),
        state: item.state in COVERAGE ? item.state : "uninspected",
        count: whole(item.count) ? item.count : 0,
        position: item.position ? position(item.position) : null,
      };
    }),
  };
}

export async function loadCoverage(request, assetId, revision) {
  const answer = await request("/assets/" + assetId + "/coverage");
  current(answer, assetId, revision);
  return readCoverage(answer);
}

/**
 * A voxel of a structure on the slice where it is largest, in the mask of the
 * viewer, so that edits that are not submitted yet count. Nothing when the
 * mask has none of it.
 */
export function structurePlace(mask, shape, labelId) {
  const [I, J, K] = shape;
  const counts = new Uint32Array(K);
  for (let index = 0; index < mask.length; index++)
    if (mask[index] === labelId) counts[index % K]++;
  let k = 0;
  for (let slice = 1; slice < K; slice++)
    if (counts[slice] > counts[k]) k = slice;
  // The voxel in the middle of the structure's voxels on that slice.
  let left = Math.ceil(counts[k] / 2);
  for (let i = 0; left && i < I; i++)
    for (let j = 0; j < J; j++)
      if (mask[(i * J + j) * K + k] === labelId && !--left) return [i, j, k];
  return null;
}

/** The labels that have at least one voxel in `mask`. */
export function heldLabels(mask) {
  const seen = new Uint8Array(256);
  for (let i = 0; i < mask.length; i++) seen[mask[i]] = 1;
  return new Set([...seen.keys()].filter((id) => id && seen[id]));
}

/**
 * The coverage answers as the inspection route takes them, checked against
 * the mask in the viewer first so that a wrong answer is named at once.
 * `answers` maps a label id to present, absent or uncertain.
 */
export function coverageEdit(structures, answers, held, options) {
  const edit = {
    base_revision: options.baseRevision,
    present: [],
    absent: [],
    uncertain: [],
  };
  for (const structure of structures) {
    const answer = answers[structure.labelId];
    if (!["present", "absent", "uncertain"].includes(answer)) continue;
    const has = held.has(structure.labelId);
    if (answer === "present" && !has)
      throw new Error(
        structure.name + " is marked present, but the mask has none of it.",
      );
    if (answer === "absent" && has)
      throw new Error(
        structure.name + " is marked absent, but the mask still has it.",
      );
    edit[answer].push(structure.labelId);
  }
  if (!edit.present.length && !edit.absent.length)
    throw new Error("Mark at least one label present or absent.");
  if (options.proposalId) edit.proposal_id = options.proposalId;
  if (options.accept)
    Object.assign(edit, {
      accept: true,
      decision_id: options.decisionId ?? null,
      comment: options.comment || "",
    });
  // The route keeps the person's time and edit count with the mask it saves.
  Object.assign(edit, options.effort);
  return edit;
}

/** A header value may hold only ASCII, so other characters are escaped. */
export function editHeader(edit) {
  return JSON.stringify(edit).replace(
    /[\u007f-￿]/g,
    (ch) => "\\u" + ch.charCodeAt(0).toString(16).padStart(4, "0"),
  );
}

export function readPins(answer) {
  must(Array.isArray(answer));
  return answer.map((item) => {
    must(identifier(item.id));
    return {
      id: item.id,
      position: position(item.position),
      labelId: whole(item.label_id) ? item.label_id : null,
      message: String(item.message ?? ""),
      author: String(item.author ?? ""),
      help: item.help_requested === true,
      current: item.current !== false,
      canResolve: item.can_resolve === true,
    };
  });
}

export async function loadPins(request, assetId) {
  return readPins(await request("/assets/" + assetId + "/pins"));
}

/** The body of a new pin, refused here as the server would refuse it. */
export function pinBody(
  { baseRevision, place, labelId, message, help },
  shape,
) {
  const text = (message || "").trim();
  if (!text) throw new Error("Write a comment or a question.");
  if (text.length > 1000)
    throw new Error("Keep the comment to 1000 characters.");
  if (
    !Array.isArray(place) ||
    place.length !== shape.length ||
    !place.every((value, axis) => whole(value) && value < shape[axis])
  )
    throw new Error("Choose a location in the image first.");
  return {
    base_revision: baseRevision,
    position: [...place],
    label_id: labelId || null,
    message: text,
    help_requested: help === true,
  };
}
