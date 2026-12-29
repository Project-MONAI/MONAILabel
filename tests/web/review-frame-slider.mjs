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
import { readFileSync } from "node:fs";
import test from "node:test";

const file = (name) =>
  readFileSync(
    new URL(
      `../../packages/server/src/monailabel/server/static/${name}`,
      import.meta.url,
    ),
    "utf8",
  );

test("the frame slider of a video range review takes the width of its column", () => {
  // A browser's own slider is about 130 px wide, which is several frames to
  // a pixel in a clip of a few hundred frames.
  const rule = file("style.css").match(
    /\.frame-controls \[type="range"\] \{([^}]*)\}/,
  )[1];
  assert.match(rule, /\bwidth: 100%;/);
  // In a wide window the controls sit beside the picture, in a column that is
  // never narrower than 300 px.
  assert.match(
    file("style.css"),
    /\.review-columns \{[^}]*grid-template-columns: minmax\(0, 3fr\) minmax\(300px, 2fr\);[^}]*grid-template-areas: "picture frames" "picture side";/,
  );
  // A window that is also tall puts the slider under the picture, in the wider
  // column, and holds the picture to the height that leaves.
  const tall = file("style.css").match(
    /@media \(min-width: 900px\) and \(min-height: 900px\) \{([\s\S]*?)\n\}\n/,
  )[1];
  assert.match(tall, /grid-template-areas: "picture side" "frames side";/);
  assert.match(
    tall,
    /\.review-columns:has\(> \.frame-controls\) \.review-preview \{\s*max-height: min\(55vh, 92dvh - \d+px\);/,
  );
  // The rule applies to the slider the dialog draws, beside its frame number
  // and its Previous and Next buttons.
  const dialog = file("review-inspection.js");
  assert.match(
    dialog,
    /<div class="frame-controls">[\s\S]*<output data-frame-number>[\s\S]*aria-label="Previous frame"[\s\S]*aria-label="Next frame"[\s\S]*<input id="review-frame" type="range" data-review-frame /,
  );
  // The slider's block is a part of the dialog's grid by itself, between the
  // picture and the other controls, so a stylesheet can place it under either.
  assert.match(
    dialog,
    /<div class="review-picture">[\s\S]*\$\{frames \? frameControls\(range\) : ""\}\s*<div class="review-side">\s*\$\{frames \? frameTracks : ""\}/,
  );
});
