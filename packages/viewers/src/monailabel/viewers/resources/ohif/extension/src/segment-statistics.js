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

// OHIF's own switch for the figures it shows with each segment.
const SWITCH = "panelSegmentation.disableUpdateSegmentationStats";

/**
 * OHIF measures every segment a second after a mask changes, over a volume of
 * the source images that are loaded at that moment. A series that is still
 * loading gives wrong figures, and cornerstone throws when the first slice of
 * that volume is one of the missing images, which OHIF reports as "Something
 * went wrong". So the measurement stays off until every source image of the
 * mask `id` is loaded, and a change it missed is then announced to OHIF again.
 *
 * `cornerstone` holds the image `cache`, the `eventTarget` and the names of
 * the `events` for an image `added` to or `removed` from the cache and for a
 * `modified` mask. Returns the function that ends it.
 */
export function measureWhenLoaded(cornerstone, services, id, images) {
  const { cache, eventTarget, events } = cornerstone;
  const { customizationService, segmentationService } = services;
  const wanted = new Set(images);
  const missing = new Set(images.filter((image) => !cache.isLoaded(image)));
  let held = false,
    changed = false;
  const settle = () => {
    if (held === missing.size > 0) return;
    held = !held;
    customizationService.setCustomizations({ [SWITCH]: { $set: held } });
    if (held || !changed) return;
    changed = false;
    // Only OHIF hears this: the mask itself did not change again.
    segmentationService._broadcastEvent(
      segmentationService.EVENTS.SEGMENTATION_DATA_MODIFIED,
      { segmentationId: id },
    );
  };
  const listeners = {
    [events.added]: ({ detail }) => {
      if (missing.delete(detail.image?.imageId)) settle();
    },
    // A full cache drops the images that were used least recently.
    [events.removed]: ({ detail }) => {
      if (!wanted.has(detail.imageId)) return;
      missing.add(detail.imageId);
      settle();
    },
    [events.modified]: ({ detail }) => {
      if (detail.segmentationId === id) changed = true;
    },
  };
  for (const [type, listener] of Object.entries(listeners))
    eventTarget.addEventListener(type, listener);
  settle();
  return () => {
    for (const [type, listener] of Object.entries(listeners))
      eventTarget.removeEventListener(type, listener);
    if (held)
      customizationService.setCustomizations({ [SWITCH]: { $set: false } });
  };
}
