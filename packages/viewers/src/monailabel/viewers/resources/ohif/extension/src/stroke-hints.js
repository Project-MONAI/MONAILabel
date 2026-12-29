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

// Scribble and lasso prompts. They are drawn with Cornerstone's freehand tool
// and sent as the stroke's vertices on the source grid; the server draws the
// line or fills the outline for the model.

/** Cornerstone's freehand contour tool, as OHIF registers it. */
export const STROKE_TOOL = "PlanarFreehandROI";
// The server's limits for one stroke and for all strokes of one request.
export const MAX_STROKE_VERTICES = 256;
export const MAX_REQUEST_VERTICES = 4096;

// One entry per interaction mode. The mode is also the key a model declares
// in `interaction.inputs`.
export const STROKES = {
  positive_scribble: {
    kind: "scribble",
    positive: true,
    name: "+ Scribble",
    title: "Include scribble: draw over tissue to include",
    color: "#4de666",
  },
  negative_scribble: {
    kind: "scribble",
    positive: false,
    name: "− Scribble",
    title: "Exclude scribble: draw over tissue to exclude",
    color: "#ff4d4d",
  },
  lasso: {
    kind: "lasso",
    positive: true,
    name: "Lasso",
    title: "Lasso: draw around the region to include",
    color: "#ffc757",
  },
};

/** The key of `model.interaction.inputs` that allows an interaction mode. */
export function inputKey(mode) {
  return mode === "box" || mode in STROKES ? mode : mode + "_point";
}

/**
 * How the freehand tool finishes a stroke of this mode: a scribble stays an
 * open line even when it ends where it began, a lasso always closes.
 */
export function strokeConfiguration(mode) {
  return STROKES[mode].kind === "lasso"
    ? { allowOpenContours: false, closeContourProximity: 10 }
    : { allowOpenContours: true, closeContourProximity: 0 };
}

/** The vertices one stroke may send so that `count` strokes fit a request. */
export function strokeLimit(count) {
  return Math.max(
    3,
    Math.min(
      MAX_STROKE_VERTICES,
      Math.floor(MAX_REQUEST_VERTICES / Math.max(1, count)),
    ),
  );
}

const apart = (a, b) =>
  Math.max(...a.map((value, i) => Math.abs(value - b[i])));

/**
 * The vertices to send for a stroke drawn through `points` (source grid, in
 * drawing order). The freehand tool records several points per pixel: keep
 * those at least one voxel apart, then spread what is left evenly over
 * `limit`. An open stroke keeps both ends; a closed one does not repeat its
 * first vertex, because the server closes it.
 */
export function thinStroke(
  points,
  limit = MAX_STROKE_VERTICES,
  closed = false,
) {
  const rounded = points.map((point) =>
    point.map((value) => Math.round(value * 1e5) / 1e5),
  );
  const kept = [];
  for (const point of rounded)
    if (!kept.length || apart(point, kept[kept.length - 1]) >= 1)
      kept.push(point);
  const end = rounded[rounded.length - 1];
  if (closed) {
    while (kept.length > 1 && apart(kept[kept.length - 1], kept[0]) < 1)
      kept.pop();
    // An outline smaller than a few voxels still needs its three corners.
    if (kept.length < 3 && rounded.length >= 3)
      return [0, 1, 2].map(
        (i) => rounded[Math.floor((i * rounded.length) / 3)],
      );
  } else if (kept.length && apart(end, kept[kept.length - 1]) > 0)
    kept.push(end);
  if (kept.length <= limit) return kept;
  return Array.from({ length: limit }, (_, i) =>
    closed
      ? kept[Math.floor((i * kept.length) / limit)]
      : kept[Math.round((i * (kept.length - 1)) / (limit - 1))],
  );
}

/**
 * The hint the server receives for one drawn stroke. `closed` says whether
 * the freehand tool closed the line that is shown; a scribble that was closed
 * while editing is sent as the loop it shows.
 */
export function strokeObject(
  { id, target, kind, positive, closed, selected },
  points,
  limit,
) {
  const lasso = kind === "lasso";
  const path =
    !lasso && closed && points.length ? [...points, points[0]] : points;
  return {
    id,
    target,
    kind,
    coordinates: thinStroke(path, limit, lasso),
    // A lasso always marks a region to include.
    positive: lasso || positive,
    selected,
  };
}

/**
 * Hints in the order they were drawn, the order in which a model replays them.
 * Each entry is `{ order, hint }`; hints of equal order keep a stable place.
 */
export function drawingOrder(entries) {
  return [...entries]
    .sort((a, b) => a.order - b.order || a.hint.id.localeCompare(b.hint.id))
    .map((entry) => entry.hint);
}
