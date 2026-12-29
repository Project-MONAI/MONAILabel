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

import { cache, eventTarget, Enums as CoreEnums } from "@cornerstonejs/core";
import { Enums, segmentation } from "@cornerstonejs/tools";
import { mat4, vec3 } from "gl-matrix";
import { measureWhenLoaded } from "./segment-statistics";
import { segmentChanges } from "./segmentation-edits";

const LOADING = {
  cache,
  eventTarget,
  events: {
    added: CoreEnums.Events.IMAGE_CACHE_IMAGE_ADDED,
    removed: CoreEnums.Events.IMAGE_CACHE_IMAGE_REMOVED,
    modified: Enums.Events.SEGMENTATION_DATA_MODIFIED,
  },
};

export class MaskTransfer {
  /**
   * `layer` describes a second, read-only mask of the same sample: its own
   * id and name, one color for every label, and never the active mask.
   */
  constructor(services, asset, source, project, layer = null) {
    Object.assign(this, { services, asset, source, project, layer });
    this.id = layer ? layer.id : "monailabel:" + asset.id;
  }
  sourceViewports() {
    const { viewportGridService, cornerstoneViewportService } = this.services;
    return [...viewportGridService.getState().viewports.keys()].filter((id) => {
      const viewport = cornerstoneViewportService.getCornerstoneViewport(id);
      const image = viewport?.getImageIds?.()?.[0];
      const uid =
        image && decodeURIComponent(image).match(/\/instances\/([0-9.]+)/)?.[1];
      return uid && this.source.instance_uids.includes(uid);
    });
  }
  canPrepare() {
    return (
      this.sourceViewports().length > 0 &&
      this.services.displaySetService
        .getActiveDisplaySets()
        .some(
          (d) =>
            d.SeriesInstanceUID === this.source.series_uid &&
            d.imageIds?.length,
        )
    );
  }
  syncProject(project) {
    const service = this.services.segmentationService;
    const current = service.getSegmentation(this.id);
    for (const change of segmentChanges(
      project.labels,
      this.project.labels,
      current?.segments,
      this.layer?.color,
    )) {
      if (current && change.add)
        service.addSegment(this.id, {
          segmentIndex: change.id,
          label: change.name,
          color: change.color,
        });
      else if (change.rename)
        service.setSegmentLabel(this.id, change.id, change.name);
      for (const id of service.getViewportIdsWithSegmentation(this.id))
        service.setSegmentColor(id, this.id, change.id, change.color);
    }
    this.project = project;
  }
  async prepare() {
    const { displaySetService, segmentationService } = this.services;
    const ds = displaySetService
      .getActiveDisplaySets()
      .find((d) => d.SeriesInstanceUID === this.source.series_uid);
    if (!ds?.imageIds?.length || !this.sourceViewports().length)
      throw new Error("Load the source DICOM series in a viewport first.");
    if (!segmentationService.getSegmentation(this.id)) {
      const segments = Object.fromEntries(
        this.project.labels
          .filter((l) => l.id)
          .map((l) => [l.id, { label: l.name }]),
      );
      await segmentationService.createLabelmapForDisplaySet(ds, {
        segmentationId: this.id,
        label: this.layer ? this.layer.label : "MONAI Label",
        segments,
      });
    }
    if (!this.images) {
      const data = segmentationService.getSegmentation(this.id)
        .representationData.Labelmap;
      this.images = [...data.imageIds];
      this.references = [...data.referencedImageIds];
      this.indices = this.references.map((reference) => {
        const uid = decodeURIComponent(reference).match(
          /\/instances\/([0-9.]+)/,
        )?.[1];
        const index = this.source.instance_uids.indexOf(uid);
        if (index < 0)
          throw new Error("The viewport contains a different DICOM series.");
        return index;
      });
      if (new Set(this.indices).size !== this.source.instance_uids.length)
        throw new Error("Incomplete source series.");
      // Before the first write: OHIF measures the mask a second after it. A
      // layer lives and ends with the mask it is compared with.
      if (!this.layer)
        this.stopMeasuring = measureWhenLoaded(
          LOADING,
          this.services,
          this.id,
          this.references,
        );
    }
    // A viewport added by a layout change must not bring a hidden mask back.
    const hidden = !this.shown();
    for (const viewportId of this.sourceViewports()) {
      if (
        !segmentationService
          .getViewportIdsWithSegmentation(this.id)
          .includes(viewportId)
      )
        await segmentationService.addSegmentationRepresentation(viewportId, {
          segmentationId: this.id,
        });
      // Tools edit the active mask: a read-only layer never becomes it.
      if (!this.layer)
        segmentationService.setActiveSegmentation(viewportId, this.id);
    }
    if (hidden) this.show(false);
    this.syncProject(this.project);
  }
  /** End what the mask keeps running. The viewer removes the mask itself. */
  close() {
    this.stopMeasuring?.();
    this.stopMeasuring = null;
  }
  /** Whether any viewport draws the mask. Hiding it never changes its voxels. */
  shown() {
    const ids =
      this.services.segmentationService.getViewportIdsWithSegmentation(this.id);
    return (
      !ids.length ||
      ids.some(
        (id) =>
          segmentation.config.visibility.getSegmentationRepresentationVisibility(
            id,
            {
              segmentationId: this.id,
              type: Enums.SegmentationRepresentations.Labelmap,
            },
          ) !== false,
      )
    );
  }
  show(visible) {
    for (const id of this.services.segmentationService.getViewportIdsWithSegmentation(
      this.id,
    ))
      segmentation.config.visibility.setSegmentationRepresentationVisibility(
        id,
        {
          segmentationId: this.id,
          type: Enums.SegmentationRepresentations.Labelmap,
        },
        visible,
      );
  }
  read() {
    if (!this.images) throw new Error("Initialize the annotation layer first.");
    const [width, height, depth] = this.asset.spatial_shape;
    const mask = new Uint8Array(width * height * depth);
    this.images.forEach((id, frame) => {
      const pixels = cache.getImage(id).voxelManager.getScalarData();
      if (pixels.length !== width * height)
        throw new Error("Segmentation frame dimensions changed.");
      const k = this.indices[frame];
      for (let j = 0; j < height; j++)
        for (let i = 0; i < width; i++)
          mask[(i * height + j) * depth + k] = pixels[j * width + i];
    });
    return mask;
  }
  write(mask) {
    const [width, height, depth] = this.asset.spatial_shape;
    if (mask.length !== width * height * depth)
      throw new Error(
        "Returned mask dimensions differ from the source volume.",
      );
    this.images.forEach((id, frame) => {
      const image = cache.getImage(id);
      const pixels = new Uint8Array(width * height);
      const k = this.indices[frame];
      for (let j = 0; j < height; j++)
        for (let i = 0; i < width; i++)
          pixels[j * width + i] = mask[(i * height + j) * depth + k];
      image.voxelManager.getScalarData().set(pixels);
    });
    segmentation.triggerSegmentationEvents.triggerSegmentationDataModified(
      this.id,
    );
    this.services.cornerstoneViewportService.getRenderingEngine()?.render();
  }
  scope() {
    const id = this.services.viewportGridService.getActiveViewportId();
    const viewport =
      this.services.cornerstoneViewportService.getCornerstoneViewport(id);
    if (!viewport) throw new Error("Select a source viewport first.");
    const displayed =
      viewport.getCurrentImageId?.() || viewport.getImageIds?.()?.[0];
    const uid =
      displayed &&
      decodeURIComponent(displayed).match(/\/instances\/([0-9.]+)/)?.[1];
    if (!uid || !this.source.instance_uids.includes(uid))
      throw new Error("Select the connected source series before annotation.");
    const camera = viewport.getCamera();
    const affine = mat4.fromValues(...this.asset.affine.flat());
    mat4.transpose(affine, affine);
    const lps = mat4.fromScaling(mat4.create(), [-1, -1, 1]);
    mat4.multiply(affine, lps, affine);
    const inverse = mat4.invert(mat4.create(), affine);
    const ijk = vec3.transformMat4(vec3.create(), camera.focalPoint, inverse);
    const directions = [0, 1, 2].map((i) =>
      vec3.normalize(vec3.create(), affine.slice(i * 4, i * 4 + 3)),
    );
    const chooseAxis = (vector) => {
      const scores = directions.map((d) => vec3.dot(d, vector));
      const axis = scores.reduce(
        (best, score, i) =>
          Math.abs(score) > Math.abs(scores[best]) ? i : best,
        0,
      );
      if (Math.abs(scores[axis]) < 0.9999)
        throw new Error(
          "Align the viewport with the source voxel axes before annotation.",
        );
      return [axis, scores[axis] < 0];
    };
    const [axis] = chooseAxis(camera.viewPlaneNormal);
    const index = Math.round(ijk[axis]);
    if (index < 0 || index >= this.asset.spatial_shape[axis])
      throw new Error("Viewport is outside the source volume.");
    const right = vec3.cross(
      vec3.create(),
      camera.viewUp,
      camera.viewPlaneNormal,
    );
    const down = vec3.negate(vec3.create(), camera.viewUp);
    const [columnAxis, flipColumns] = chooseAxis(right),
      [rowAxis, flipRows] = chooseAxis(down);
    const sourceAxes = [0, 1, 2].filter((a) => a !== axis);
    if (
      rowAxis === columnAxis ||
      !sourceAxes.includes(rowAxis) ||
      !sourceAxes.includes(columnAxis)
    )
      throw new Error("Viewport axes do not match the source grid.");
    const voi = viewport.getProperties().voiRange;
    if (!voi || voi.upper <= voi.lower)
      throw new Error("Set a valid intensity window first.");
    return {
      axis,
      index,
      window: [voi.lower, voi.upper],
      orientation: {
        transpose: rowAxis !== sourceAxes[0],
        flip_rows: flipRows,
        flip_columns: flipColumns,
      },
    };
  }
}

export { mergeMask } from "./segmentation-edits";
