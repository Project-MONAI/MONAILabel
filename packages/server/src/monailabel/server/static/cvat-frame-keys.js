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

// Runs inside CVAT's page. Keys pressed while CVAT has the keyboard are given to
// this document only and never reach the page around it, so a shortcut of the
// MONAI Label panel is recognized here and its action is sent to that page.
import { claimedByHost, shortcutAction } from "./cvat-shortcuts.js";

const mac = /mac/i.test(
  navigator.userAgentData?.platform || navigator.platform || "",
);
window.addEventListener(
  "keydown",
  (event) => {
    const action = shortcutAction(event, mac);
    // A chord that CVAT's own settings give to one of its shortcuts stays CVAT's.
    if (
      !action ||
      claimedByHost(window.monaiVideo?.hostShortcuts() ?? [], action)
    )
      return;
    // First in line: CVAT does not read the same keys as one of its own.
    event.preventDefault();
    event.stopImmediatePropagation();
    window.parent.postMessage({ monailabelShortcut: action }, location.origin);
  },
  true,
);
