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

import { outline as maskOutline } from "./cvat-masks.js";

// What a reviewer compares the draft with is drawn over the video. It is never
// a CVAT object: it takes no pointer, and nothing saves or submits it.
export const STYLES = {
  earlier: { stroke: "#f59e0b", dash: "8 5" },
  model: { stroke: "#d946ef", dash: "2 4" },
};
const PIN = "#e11d48";

export function createOverlay(canvas) {
  const ns = "http://www.w3.org/2000/svg";
  let group = null,
    drawn = null,
    scale = null;
  const element = (tag, attributes) => {
    const node = document.createElementNS(ns, tag);
    for (const [name, value] of Object.entries(attributes))
      node.setAttribute(name, value);
    return node;
  };
  function remove() {
    group?.remove();
    group = null;
  }
  return {
    /**
     * Draw the shapes `make` returns. `key` names what is drawn: the same key
     * draws nothing again unless CVAT dropped the drawing or changed its zoom.
     */
    show(key, make) {
      const content = canvas()?.html().querySelector("#cvat_canvas_content");
      const geometry = canvas()?.geometry;
      if (!content || !geometry) return;
      if (
        key === drawn &&
        geometry.scale === scale &&
        (!group || group.parentNode === content)
      )
        return;
      remove();
      drawn = key;
      scale = geometry.scale;
      const shapes = make();
      if (!shapes.length) return;
      const { offset } = geometry;
      group = element("g", {
        class: "monailabel-compare",
        "pointer-events": "none",
      });
      for (const shape of shapes) {
        if (shape.kind === "pin") {
          // A ring, so that the place it marks stays visible inside it.
          for (const [radius, color, width] of [
            [9, "white", 4],
            [9, PIN, 2],
          ])
            group.append(
              element("circle", {
                cx: shape.points[0] + offset,
                cy: shape.points[1] + offset,
                r: radius / scale,
                fill: "none",
                stroke: color,
                "stroke-width": width,
                "vector-effect": "non-scaling-stroke",
              }),
            );
          continue;
        }
        const style = STYLES[shape.kind];
        if (!style) continue;
        if (shape.mask) {
          // The edge of the mask, pixel by pixel, over a dark line as wide.
          const d = maskOutline(shape.mask, offset);
          for (const [fill, stroke] of [
            ["none", "rgba(0, 0, 0, 0.55)"],
            [style.stroke, "none"],
          ])
            group.append(
              element("path", {
                d,
                fill,
                stroke,
                "stroke-width": 2,
                "vector-effect": "non-scaling-stroke",
              }),
            );
          continue;
        }
        const points = [];
        for (let i = 0; i + 1 < shape.points.length; i += 2)
          points.push(
            `${shape.points[i] + offset},${shape.points[i + 1] + offset}`,
          );
        // A dark line under the dashes keeps them readable on a bright frame.
        for (const [color, width, dash] of [
          ["rgba(0, 0, 0, 0.55)", 4, ""],
          [style.stroke, 2, style.dash],
        ])
          group.append(
            element("polygon", {
              points: points.join(" "),
              fill: "none",
              stroke: color,
              "stroke-width": width,
              "stroke-dasharray": dash,
              "vector-effect": "non-scaling-stroke",
            }),
          );
      }
      content.append(group);
    },
    destroy() {
      remove();
      drawn = null;
    },
  };
}
