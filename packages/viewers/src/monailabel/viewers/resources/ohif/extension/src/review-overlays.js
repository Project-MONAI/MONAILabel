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

import { Enums as CoreEnums, eventTarget } from "@cornerstonejs/core";
import { Enums, segmentation } from "@cornerstonejs/tools";
import { mat4, vec3 } from "gl-matrix";

import { MaskTransfer } from "./masks";
import { resultPlace } from "./segmentation-edits";

const LABELMAP = Enums.SegmentationRepresentations.Labelmap;
const REPRESENTED = Enums.Events.SEGMENTATION_REPRESENTATION_MODIFIED;

/**
 * A mask shown for comparison: the earlier revision or a model's proposal.
 * It lives in a segmentation of its own, drawn as an outline. Drafts, Submit
 * and review decisions read the editable mask by its id and never this one.
 * `refused` is told when the person tries to make the comparison the mask
 * that the tools edit.
 */
export class ComparisonLayer {
  constructor(transfer, refused = () => {}) {
    this.editable = transfer;
    this.refused = refused;
    this.key = null;
    // The viewer's own segment list can select any layer for editing.
    this.guard = () =>
      queueMicrotask(() => this.layer && this.keepEditable() && this.refused());
  }
  /** Put the tools back on the mask being edited; says whether they had left. */
  keepEditable() {
    const service = this.editable.services.segmentationService;
    let left = false;
    for (const viewportId of service.getViewportIdsWithSegmentation(
      this.editable.id,
    ))
      if (
        service.getActiveSegmentation(viewportId)?.segmentationId !==
        this.editable.id
      ) {
        service.setActiveSegmentation(viewportId, this.editable.id);
        left = true;
      }
    return left;
  }
  async show(key, mask, color) {
    this.hide();
    const { services, asset, source, project } = this.editable;
    const layer = new MaskTransfer(services, asset, source, project, {
      id: "monailabel-compare:" + asset.id,
      label: "Comparison (read-only)",
      color,
    });
    await layer.prepare();
    layer.write(mask);
    segmentation.config.style.setStyle(
      { segmentationId: layer.id, type: LABELMAP },
      {
        renderFill: false,
        renderFillInactive: false,
        renderOutline: true,
        renderOutlineInactive: true,
        outlineWidth: 3,
        outlineWidthInactive: 3,
        outlineOpacity: 1,
        outlineOpacityInactive: 1,
      },
    );
    for (const label of project.labels.filter((item) => item.id))
      segmentation.segmentLocking.setSegmentIndexLocked(
        layer.id,
        label.id,
        true,
      );
    // Adding a layer must not move the tools off the mask being edited.
    this.keepEditable();
    services.cornerstoneViewportService.getRenderingEngine()?.render();
    this.layer = layer;
    this.key = key;
    eventTarget.addEventListener(REPRESENTED, this.guard);
  }
  hide() {
    if (!this.layer) return;
    eventTarget.removeEventListener(REPRESENTED, this.guard);
    const service = this.editable.services.segmentationService;
    if (service.getSegmentation(this.layer.id)) service.remove(this.layer.id);
    this.layer = null;
    this.key = null;
    this.keepEditable();
  }
}

const MOVED = CoreEnums.Events.CAMERA_MODIFIED;

function sourceMatrix(asset) {
  const matrix = mat4.fromValues(...asset.affine.flat());
  mat4.transpose(matrix, matrix);
  return mat4.multiply(
    matrix,
    mat4.fromScaling(mat4.create(), [-1, -1, 1]),
    matrix,
  );
}

function activeViewport(services) {
  const viewport = services.cornerstoneViewportService.getCornerstoneViewport(
    services.viewportGridService.getActiveViewportId(),
  );
  if (!viewport) throw new Error("Select the source viewport first.");
  return viewport;
}

/**
 * Show the slice that holds a source position and mark the place on it. The
 * mark follows the image while it is moved or zoomed, and goes when another
 * slice is shown or after a few seconds.
 */
export function jumpTo(services, asset, place) {
  const viewport = activeViewport(services);
  const matrix = sourceMatrix(asset);
  const world = vec3.transformMat4(vec3.create(), place, matrix);
  viewport.element.querySelector(".monailabel-place")?.remove();
  const mark = document.createElement("div");
  mark.className = "monailabel-place";
  let arrived = false;
  const clear = () => {
    mark.remove();
    viewport.element.removeEventListener(MOVED, follow);
  };
  function follow() {
    const { focalPoint, viewPlaneNormal } = viewport.getCamera();
    // How far one voxel reaches across the slices of this view.
    const step = Math.max(
      ...[0, 1, 2].map((axis) =>
        Math.abs(
          vec3.dot(matrix.slice(4 * axis, 4 * axis + 3), viewPlaneNormal),
        ),
      ),
    );
    const away = Math.abs(
      vec3.dot(
        vec3.subtract(vec3.create(), world, focalPoint),
        viewPlaneNormal,
      ),
    );
    if (away > step / 2 + 1e-3) {
      // Until the jump has arrived the earlier slice is still shown.
      if (arrived) clear();
      return;
    }
    arrived = true;
    const [x, y] = viewport.worldToCanvas(Array.from(world));
    mark.style.left = x + "px";
    mark.style.top = y + "px";
    if (!mark.isConnected) viewport.element.appendChild(mark);
  }
  viewport.element.addEventListener(MOVED, follow);
  viewport.jumpToWorld(Array.from(world));
  viewport.render();
  follow();
  setTimeout(clear, 6000);
}

/** The source position at the centre of the slice shown. */
export function viewPlace(services, asset) {
  const inverse = mat4.invert(mat4.create(), sourceMatrix(asset));
  const centre = activeViewport(services).getCamera().focalPoint;
  return Array.from(
    vec3.transformMat4(vec3.create(), centre, inverse),
    (value, axis) =>
      Math.min(Math.max(Math.round(value), 0), asset.spatial_shape[axis] - 1),
  );
}

/**
 * The source position of the next click in the image. The click is taken
 * before any tool sees it, so choosing a place draws and edits nothing.
 */
export function pickPlace(services, asset) {
  const viewport = activeViewport(services);
  const inverse = mat4.invert(mat4.create(), sourceMatrix(asset));
  let stop = () => {};
  const picked = new Promise((resolve, reject) => {
    const take = (event) => {
      event.preventDefault();
      event.stopPropagation();
      stop();
      const bounds = viewport.element.getBoundingClientRect();
      const world = viewport.canvasToWorld([
        event.clientX - bounds.left,
        event.clientY - bounds.top,
      ]);
      const place = Array.from(
        vec3.transformMat4(vec3.create(), world, inverse),
        Math.round,
      );
      if (place.some((v, axis) => v < 0 || v >= asset.spatial_shape[axis]))
        reject(new Error("Choose a location in the image first."));
      else resolve(place);
    };
    stop = () => {
      viewport.element.removeEventListener("mousedown", take, true);
      viewport.element.classList.remove("monailabel-picking");
    };
    viewport.element.addEventListener("mousedown", take, true);
    viewport.element.classList.add("monailabel-picking");
  });
  return { picked, cancel: () => stop() };
}

/**
 * Show a mask that was just put into the viewer when the image shown holds
 * nothing of what it added or changed: the image with the most of it, at a
 * voxel of it. A viewer opens on its first image, and a label may lie far from
 * that. True when the view moved, false when the image shown already holds
 * some of it or nothing changed, and null when the view cannot be read yet or
 * is off the source grid: it then stays as it is.
 */
export function showChange(services, s, before, after) {
  try {
    const place = resultPlace(
      before,
      after,
      s.asset.spatial_shape,
      s.transfer.scope(),
    );
    if (place) jumpTo(services, s.asset, place);
    return Boolean(place);
  } catch {
    return null;
  }
}
