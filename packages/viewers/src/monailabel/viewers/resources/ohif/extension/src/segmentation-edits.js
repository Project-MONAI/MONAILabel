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

/** Assistant history. Each snapshot keeps the proposal its mask came from. */
export function remember(s, mask, limit = 128 * 1024 ** 2) {
  s.undo.push({ mask, proposal: s.proposal });
  s.redo = [];
  // Keep the latest snapshot even when one mask is larger than the budget.
  while (
    s.undo.length > 1 &&
    (s.undo.length > 5 ||
      s.undo.reduce((sum, item) => sum + item.mask.length, 0) > limit)
  )
    s.undo.shift();
}

export function revert(s, operation, current) {
  const from = operation === "undo" ? s.undo : s.redo;
  const to = operation === "undo" ? s.redo : s.undo;
  if (!from.length)
    throw new Error("No assistant change to " + operation + ".");
  to.push({ mask: current, proposal: s.proposal });
  const snapshot = from.pop();
  s.proposal = snapshot.proposal;
  return snapshot.mask;
}

/** Source-grid edits leave the input snapshot intact for undo. */
export function clearMask(current, action, shape) {
  const slice = action.slice;
  if (
    action.image_region ||
    shape.length !== 3 ||
    shape.some((n) => !Number.isInteger(n) || n < 1) ||
    current.length !== shape.reduce((a, b) => a * b, 1)
  )
    throw new Error("Clear request does not match the source volume.");
  if (
    slice &&
    (!Number.isInteger(slice.axis) ||
      slice.axis < 0 ||
      slice.axis > 2 ||
      !Number.isInteger(slice.index) ||
      slice.index < 0 ||
      slice.index >= shape[slice.axis])
  )
    throw new Error("Choose a valid source slice to clear.");
  const labels = new Set(action.label_ids);
  if (
    !labels.size ||
    [...labels].some((id) => !Number.isInteger(id) || id < 1 || id > 255)
  )
    throw new Error("Choose foreground labels to clear.");
  const result = current.slice();
  const stride = slice
    ? shape.slice(slice.axis + 1).reduce((a, b) => a * b, 1)
    : 1;
  for (let i = 0; i < result.length; i++) {
    if (slice && Math.floor(i / stride) % shape[slice.axis] !== slice.index)
      continue;
    if (labels.has(result[i])) result[i] = 0;
  }
  return result;
}

/**
 * What makes the segments of a mask the project's labels, one entry for each
 * label. A label without a segment gets one. A segment that was there before
 * its label, or whose label the project renamed since the mask followed
 * `followed`, takes the project's name; a name the person gave a segment in
 * OHIF's list stays until then. Every segment takes its label's color, or
 * `color` where one is given for all of them.
 */
export function segmentChanges(labels, followed, segments, color = null) {
  return labels
    .filter((label) => label.id)
    .map((label) => {
      const segment = segments?.[label.id];
      const known = followed.some(
        (item) => item.id === label.id && item.name === label.name,
      );
      return {
        id: label.id,
        name: label.name,
        color: [
          ...(color || label.color)
            .slice(1)
            .match(/../g)
            .map((c) => parseInt(c, 16)),
          255,
        ],
        add: !segment,
        rename: Boolean(segment) && segment.label !== label.name && !known,
      };
    });
}

/**
 * Where to look after a model's result was applied, as a source position.
 * Nothing when the result changed no voxel, or when the image shown, slice
 * `shown.index` along `shown.axis`, holds a voxel it added or changed: a
 * person refining on that image stays there. Otherwise the image with the
 * most such voxels, the nearest one of equals, at the one of them that is
 * nearest to their centre.
 */
export function resultPlace(before, after, shape, shown) {
  const strides = [shape[1] * shape[2], shape[2], 1];
  const size = shape[shown.axis];
  const counts = new Uint32Array(size);
  for (let n = 0; n < after.length; n++)
    if (after[n] !== before[n])
      counts[Math.floor(n / strides[shown.axis]) % size]++;
  if (counts[shown.index]) return null;
  let best = -1;
  for (let index = 0; index < size; index++)
    if (
      counts[index] &&
      (best < 0 ||
        counts[index] > counts[best] ||
        (counts[index] === counts[best] &&
          Math.abs(index - shown.index) < Math.abs(best - shown.index)))
    )
      best = index;
  if (best < 0) return null;
  const [row, column] = [0, 1, 2].filter((axis) => axis !== shown.axis);
  const changed = [];
  for (let r = 0; r < shape[row]; r++)
    for (let c = 0; c < shape[column]; c++) {
      const n =
        best * strides[shown.axis] + r * strides[row] + c * strides[column];
      if (after[n] !== before[n]) changed.push([r, c]);
    }
  const centre = [0, 1].map(
    (axis) =>
      changed.reduce((sum, voxel) => sum + voxel[axis], 0) / changed.length,
  );
  const distance = (voxel) =>
    (voxel[0] - centre[0]) ** 2 + (voxel[1] - centre[1]) ** 2;
  const nearest = changed.reduce((near, voxel) =>
    distance(voxel) < distance(near) ? voxel : near,
  );
  const place = [0, 0, 0];
  place[shown.axis] = best;
  place[row] = nearest[0];
  place[column] = nearest[1];
  return place;
}

/**
 * How many voxels the model's result has where it was asked for: its labels in the
 * whole volume, or on the one image of a result for a slice. None means the model
 * found nothing there, and a person is told so instead of "applied".
 */
export function resultVoxels(prediction, proposal, shape) {
  const labels = new Set(proposal.label_ids);
  const scope = proposal.slice;
  const stride = scope && [shape[1] * shape[2], shape[2], 1][scope.axis];
  let count = 0;
  for (let n = 0; n < prediction.length; n++)
    if (
      labels.has(prediction[n]) &&
      (!scope || Math.floor(n / stride) % shape[scope.axis] === scope.index)
    )
      count++;
  return count;
}

export function mergeMask(current, prediction, proposal, shape) {
  if (current.length !== prediction.length)
    throw new Error("Mask dimensions differ.");
  const result = current.slice(),
    labels = new Set(proposal.label_ids);
  const [width, height, depth] = shape;
  for (let i = 0; i < width; i++)
    for (let j = 0; j < height; j++)
      for (let k = 0; k < depth; k++) {
        if (
          proposal.slice &&
          [i, j, k][proposal.slice.axis] !== proposal.slice.index
        )
          continue;
        const n = (i * height + j) * depth + k;
        if (labels.has(result[n])) result[n] = 0;
        if (labels.has(prediction[n])) {
          if (result[n])
            throw new Error(
              "Prediction overlaps another locally edited label.",
            );
          result[n] = prediction[n];
        }
      }
  return result;
}
