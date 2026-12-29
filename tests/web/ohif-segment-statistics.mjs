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

import assert from "node:assert/strict";
import test from "node:test";

import { measureWhenLoaded } from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/segment-statistics.js";

const SWITCH = "panelSegmentation.disableUpdateSegmentationStats";
const SERIES = ["first", "middle", "last"];
const events = { added: "added", removed: "removed", modified: "modified" };

// A series of three images of which `loaded` are in the cache, and the mask "mask".
function fixture(loaded = []) {
  const cached = new Set(loaded);
  const eventTarget = new EventTarget();
  // What OHIF's switch was set to, and the changes announced to OHIF.
  const held = [];
  const announced = [];
  const send = (type, detail) =>
    eventTarget.dispatchEvent(Object.assign(new Event(type), { detail }));
  const services = {
    customizationService: {
      setCustomizations(entries) {
        assert.deepEqual(Object.keys(entries), [SWITCH]);
        assert.deepEqual(Object.keys(entries[SWITCH]), ["$set"]);
        held.push(entries[SWITCH].$set);
      },
    },
    segmentationService: {
      EVENTS: { SEGMENTATION_DATA_MODIFIED: "event::data_modified" },
      _broadcastEvent: (name, detail) => announced.push([name, detail]),
    },
  };
  return {
    held,
    announced,
    start: () =>
      measureWhenLoaded(
        {
          cache: { isLoaded: (image) => cached.has(image) },
          eventTarget,
          events,
        },
        services,
        "mask",
        SERIES,
      ),
    // The cache reports a loaded image as a record that names it.
    load(image) {
      cached.add(image);
      send(events.added, { image: { imageId: image, loaded: true } });
    },
    drop(image) {
      cached.delete(image);
      send(events.removed, { imageId: image });
    },
    modify: (segmentationId = "mask") =>
      send(events.modified, { segmentationId }),
  };
}

const ANNOUNCED = [["event::data_modified", { segmentationId: "mask" }]];

test("keeps OHIF's measurement off until every source image is loaded", () => {
  const f = fixture(["first"]);
  f.start();
  assert.deepEqual(f.held, [true]);
  f.load("middle");
  // An image of another series, or of the mask itself, changes nothing.
  f.load("elsewhere");
  assert.deepEqual(f.held, [true]);
  f.load("last");
  assert.deepEqual(f.held, [true, false]);
  // Nothing changed meanwhile, so there is nothing to measure again.
  assert.deepEqual(f.announced, []);
});

test("announces a change that was not measured, once the series is loaded", () => {
  const f = fixture();
  f.start();
  f.modify();
  f.load("last");
  f.load("first");
  assert.deepEqual(f.announced, []);
  f.load("middle");
  assert.deepEqual(f.held, [true, false]);
  assert.deepEqual(f.announced, ANNOUNCED);
  // OHIF measures later changes itself.
  f.modify();
  f.load("middle");
  assert.deepEqual(f.held, [true, false]);
  assert.deepEqual(f.announced, ANNOUNCED);
});

test("does not announce the change of another mask", () => {
  const f = fixture(["first", "middle"]);
  f.start();
  f.modify("comparison");
  f.load("last");
  assert.deepEqual(f.held, [true, false]);
  assert.deepEqual(f.announced, []);
});

test("leaves OHIF's switch alone when the series is already loaded", () => {
  const f = fixture(SERIES);
  f.start();
  f.modify();
  assert.deepEqual(f.held, []);
  assert.deepEqual(f.announced, []);
});

test("holds the measurement again when the cache drops a source image", () => {
  const f = fixture(SERIES);
  f.start();
  f.drop("elsewhere");
  assert.deepEqual(f.held, []);
  f.drop("middle");
  // The cache reports one removal twice when it makes room.
  f.drop("middle");
  assert.deepEqual(f.held, [true]);
  f.modify();
  f.load("middle");
  assert.deepEqual(f.held, [true, false]);
  assert.deepEqual(f.announced, ANNOUNCED);
  // That change is measured now: dropping and loading again announces nothing.
  f.drop("last");
  f.load("last");
  assert.deepEqual(f.held, [true, false, true, false]);
  assert.deepEqual(f.announced, ANNOUNCED);
});

test("ending it gives the switch back and stops listening", () => {
  const f = fixture(["first"]);
  const stop = f.start();
  f.modify();
  stop();
  assert.deepEqual(f.held, [true, false]);
  for (const image of SERIES) f.load(image);
  f.drop("first");
  assert.deepEqual(f.held, [true, false]);
  assert.deepEqual(f.announced, []);

  const loaded = fixture(SERIES);
  loaded.start()();
  assert.deepEqual(loaded.held, []);
});
