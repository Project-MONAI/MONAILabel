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

/* Pixel masks between a track document and CVAT's mask shapes. */

// A mask with more runs than a keyframe may hold is refused where it is selected.
export const MAX_RUNS = 100000;

/** CVAT's points of a mask: its runs, then its first and last column and row. */
export function toCvat(mask) {
  return [
    ...mask.rle,
    mask.left,
    mask.top,
    mask.left + mask.width - 1,
    mask.top + mask.height - 1,
  ];
}

/** The mask of a CVAT mask shape's points, or nothing when they hold no pixel. */
export function fromCvat(points) {
  if (!Array.isArray(points) || points.length < 6) return null;
  const [left, top, right, bottom] = points.slice(-4);
  const rle = points.slice(0, -4);
  const width = right - left + 1;
  const height = bottom - top + 1;
  if (
    !points.every((value) => Number.isInteger(value) && value >= 0) ||
    width <= 0 ||
    height <= 0 ||
    rle.slice(1).includes(0) ||
    rle.reduce((sum, run) => sum + run, 0) !== width * height
  )
    return null;
  return { left, top, width, height, rle };
}

/**
 * The pixel of a mask nearest to a place in the frame, as [x, y], or nothing
 * when the mask holds no pixel. The middle of a curved object's rectangle can
 * lie outside the object; a mark belongs on it.
 */
export function nearestPixel(mask, x, y) {
  const { left, top, width } = mask;
  let best = null;
  let near = Infinity;
  let at = 0;
  mask.rle.forEach((run, index) => {
    // A run can wrap over the end of a row: take it one row at a time.
    for (let from = at; index % 2 && from < at + run; ) {
      const row = Math.floor(from / width);
      const stop = Math.min(at + run, (row + 1) * width);
      const first = left + (from % width);
      const column = Math.min(first + stop - from - 1, Math.max(first, x));
      const far = (column - x) ** 2 + (top + row - y) ** 2;
      if (far < near) {
        near = far;
        best = [column, top + row];
      }
      from = stop;
    }
    at += run;
  });
  return best;
}

/**
 * The edge of a mask as an SVG path of one-pixel-high strips, in frame pixels.
 * A pixel is on the edge when one of the four beside it is not in the mask.
 */
export function outline(mask, offset = 0) {
  const { width, height } = mask;
  const pixels = new Uint8Array(width * height);
  let at = 0;
  mask.rle.forEach((run, index) => {
    if (index % 2) pixels.fill(1, at, at + run);
    at += run;
  });
  const inside = (x, y) =>
    x >= 0 && y >= 0 && x < width && y < height && pixels[y * width + x] === 1;
  let path = "";
  for (let y = 0; y < height; y++) {
    let start = -1;
    for (let x = 0; x <= width; x++) {
      const edge =
        inside(x, y) &&
        !(
          inside(x - 1, y) &&
          inside(x + 1, y) &&
          inside(x, y - 1) &&
          inside(x, y + 1)
        );
      if (edge && start < 0) start = x;
      if (!edge && start >= 0) {
        path += `M${mask.left + start + offset} ${mask.top + y + offset}h${x - start}v1h${start - x}z`;
        start = -1;
      }
    }
  }
  return path;
}

/**
 * The mask shapes a proposal puts into a draft, and the ones of the draft it replaces.
 *
 * A result tracked from a selected mask replaces the masks of that object on the frames
 * it covers: the masks of the same label and CVAT group. A new object takes a group of
 * its own, so tracking it again replaces only its masks.
 */
export function maskChange(draft, proposal, labelID) {
  const request = proposal.request;
  const keys = proposal.keyframes.filter((key) => !key.outside);
  const groups = [...draft.shapes, ...draft.tracks].map((s) => s.group || 0);
  let group = 1 + Math.max(0, ...groups);
  let removed = [];
  if (request.client_id !== null) {
    const seed = draft.shapes.find((s) => s.clientID === request.client_id);
    if (!seed || seed.type !== "mask" || seed.label_id !== labelID)
      throw new Error(
        "The selected mask is unavailable. No proposal was applied.",
      );
    group = seed.group || 0;
    // Where the tracker lost the target no mask stays that nobody tracked.
    const stop = proposal.loss ? proposal.loss.stop : keys.at(-1).frame + 1;
    removed = draft.shapes.filter(
      (s) =>
        s.type === "mask" &&
        s.label_id === labelID &&
        (s.group || 0) === group &&
        s.frame >= request.seed.frame &&
        s.frame < stop,
    );
  }
  return {
    added: keys.map((key) => ({
      type: "mask",
      frame: key.frame,
      label_id: labelID,
      group,
      source: "auto",
      occluded: key.occluded,
      outside: false,
      z_order: 0,
      rotation: 0,
      attributes: [],
      elements: [],
      points: toCvat(key),
    })),
    removed,
  };
}

/** What undoing a mask proposal puts back and takes out, from the draft before it. */
export function maskUndo(previous, draft) {
  const was = new Set(previous.shapes.map((s) => s.clientID));
  const now = new Set(draft.shapes.map((s) => s.clientID));
  return {
    // CVAT deletes a removed shape when it saves, so what comes back is a new one.
    back: previous.shapes
      .filter((s) => !now.has(s.clientID))
      .map(({ clientID: _number, id: _saved, ...shape }) => shape),
    added: draft.shapes.filter((s) => !was.has(s.clientID)),
  };
}

/** A draft as text without the numbers CVAT gives its objects, in one order. */
export function plain(draft) {
  const text = (object) =>
    JSON.stringify(object, (name, value) =>
      name === "id" || name === "clientID" ? undefined : value,
    );
  return JSON.stringify({
    shapes: draft.shapes.map(text).sort(),
    tracks: draft.tracks.map(text).sort(),
    tags: draft.tags.map(text).sort(),
  });
}
