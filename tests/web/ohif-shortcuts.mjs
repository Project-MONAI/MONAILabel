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

import {
  SHORTCUT_COMMAND,
  SHORTCUTS,
  fieldShortcut,
  hotkeyBindings,
  runShortcut,
  shortcutHint,
  shortcutKeys,
  shortcutText,
  stepTarget,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/shortcuts.js";

// OHIF 3.14.0 `platform/core/src/defaults/hotkeyBindings.ts`. OHIF keeps one
// handler per key, so a shared key would silently replace OHIF's command.
const OHIF_KEYS = [
  ..."z+-=rlhvci.,nebag[]12345",
  ...["right", "left", "pageup", "pagedown", "down", "up", "home", "end"],
  ...["space", "esc", "backspace", "enter", "ctrl+z", "ctrl+y"],
];
// Chords with the same modifier that Chrome, Edge or Firefox act on in a page
// (feedback, toolbar, bookmarks bar and dialog focus), and the everyday ones.
const BROWSER_KEYS = [
  ...["alt+shift+i", "alt+shift+t", "alt+shift+b", "alt+shift+a"],
  ...["ctrl+s", "ctrl+p", "ctrl+r", "ctrl+n", "ctrl+t", "ctrl+w", "ctrl+u"],
  ...["ctrl+f", "ctrl+g", "ctrl+l", "ctrl+d", "ctrl+h", "ctrl+j", "ctrl+o"],
  ...["alt+left", "alt+right", "alt+d", "alt+f", "alt+e", "f5", "f6", "f11"],
];

// What OHIF's hotkey manager holds once the mode has registered the bindings.
function manager(change = {}) {
  return {
    hotkeyDefinitions: Object.fromEntries(
      hotkeyBindings().map((definition, index) => [
        "hash" + index,
        {
          ...definition,
          keys: change[definition.commandOptions.action] ?? definition.keys,
        },
      ]),
    ),
  };
}

test("every shortcut is one Alt+Shift chord that OHIF and browsers leave free", () => {
  const letters = Object.fromEntries(
    SHORTCUTS.map(({ action, keys }) => [action, keys]),
  );
  assert.deepEqual(letters, {
    update: "alt+shift+u",
    submit: "alt+shift+s",
    next: "alt+shift+n",
    "main-next": "alt+shift+enter",
    good: "alt+shift+g",
    changes: "alt+shift+r",
    "previous-label": "alt+shift+[",
    "next-label": "alt+shift+]",
    mask: "alt+shift+m",
    prompt: "alt+shift+p",
  });
  const keys = Object.values(letters);
  assert.equal(new Set(keys).size, keys.length);
  for (const key of keys) {
    assert.ok(!OHIF_KEYS.includes(key), key);
    assert.ok(!BROWSER_KEYS.includes(key), key);
    // Ctrl+Alt is AltGr on Windows and desktops bind Ctrl+Alt+Shift chords.
    assert.ok(!key.includes("ctrl") && !key.includes("meta"), key);
  }
});

test("the bindings are OHIF hotkey definitions that a person can rebind", () => {
  const bindings = hotkeyBindings();
  assert.equal(bindings.length, SHORTCUTS.length);
  for (const binding of bindings) {
    assert.equal(binding.commandName, SHORTCUT_COMMAND);
    assert.equal(binding.isEditable, true);
    // OHIF's Preferences translates labels and splits them at ":" and ".".
    assert.match(binding.label, /^MONAI Label · [^:.]+$/);
    assert.equal(binding.keys.length, 1);
  }
  assert.deepEqual(bindings[0].commandOptions, { action: "update" });
});

test("a tooltip shows the keys OHIF holds now, not the defaults", () => {
  assert.equal(shortcutKeys(manager(), "update"), "alt+shift+u");
  assert.deepEqual(shortcutHint(manager(), "update", "Run the model"), {
    "data-monailabel-shortcut": "update",
    title: "Run the model (Alt+Shift+U)",
    "aria-keyshortcuts": "Alt+Shift+U",
  });
  const changed = manager({ update: ["ctrl", "alt", "y"], mask: "" });
  assert.deepEqual(shortcutHint(changed, "update", "Run the model"), {
    "data-monailabel-shortcut": "update",
    title: "Run the model (Ctrl+Alt+Y)",
    "aria-keyshortcuts": "Control+Alt+Y",
  });
  // A shortcut the person removed, or a viewer that never registered them.
  assert.equal(
    shortcutHint(changed, "mask", "Hide the mask").title,
    "Hide the mask",
  );
  assert.deepEqual(shortcutHint(undefined, "mask", "Hide the mask"), {
    "data-monailabel-shortcut": "mask",
    title: "Hide the mask",
    "aria-keyshortcuts": undefined,
  });
  assert.equal(shortcutText("alt+shift+["), "Alt+Shift+[");
  assert.equal(shortcutText("ctrl++"), "Ctrl++");
  assert.equal(shortcutText("+"), "+");
  assert.equal(shortcutText("alt+shift+enter"), "Alt+Shift+Enter");
});

function control(state = {}) {
  const element = {
    disabled: false,
    clicks: 0,
    focused: 0,
    ariaDisabled: null,
    folded: false,
    ...state,
  };
  element.click = () => element.clicks++;
  element.focus = () => element.focused++;
  element.getAttribute = (name) =>
    name === "aria-disabled" ? element.ariaDisabled : null;
  element.closest = (selector) =>
    selector === "details:not([open])" && element.folded ? {} : null;
  return element;
}

// The assistant tab button is in the document only while that tab is hidden.
function panel(controls, tab = null) {
  return {
    querySelector(selector) {
      if (
        selector === '[data-monailabel-tab="assistant"][aria-selected="false"]'
      )
        return tab;
      const action = selector.match(
        /^\[data-monailabel-shortcut="([a-z-]+)"\]$/,
      )?.[1];
      return controls[action] || null;
    },
  };
}

test("a shortcut presses its control and brings the assistant tab forward", () => {
  const update = control();
  const tab = control();
  assert.equal(runShortcut(panel({ update }, tab), "update"), true);
  assert.deepEqual([update.clicks, update.focused, tab.clicks], [1, 0, 1]);
  const prompt = control();
  assert.equal(runShortcut(panel({ prompt }, tab), "prompt"), true);
  assert.deepEqual([prompt.clicks, prompt.focused, tab.clicks], [0, 1, 2]);
  // Hiding the mask keeps the person in the manual editing tools.
  const mask = control();
  assert.equal(runShortcut(panel({ mask }, tab), "mask"), true);
  assert.deepEqual([mask.clicks, tab.clicks], [1, 2]);
  // The assistant tab is already in front.
  assert.equal(runShortcut(panel({ update }), "update"), true);
  assert.equal(update.clicks, 2);
  // The tab is on screen before the prompt box is asked to take the focus.
  const order = [];
  const hidden = control();
  hidden.focus = () => order.push("focus");
  runShortcut(panel({ prompt: hidden }, tab), "prompt", (work) => {
    work();
    order.push("shown");
  });
  assert.deepEqual([order, tab.clicks], [["shown", "focus"], 3]);
});

test("a shortcut does nothing while its control is disabled, folded away or absent", () => {
  const tab = control();
  for (const state of [
    { disabled: true },
    { ariaDisabled: "true" },
    { folded: true },
  ]) {
    const submit = control(state);
    assert.equal(runShortcut(panel({ submit }, tab), "submit"), false);
    assert.equal(submit.clicks, 0);
  }
  // The side panel is closed, or the document has no panel at all.
  assert.equal(runShortcut(panel({}, tab), "submit"), false);
  assert.equal(runShortcut(null, "submit"), false);
  // Only the listed actions reach the document.
  const other = control();
  assert.equal(runShortcut(panel({ other }, tab), "other"), false);
  assert.equal(other.clicks, 0);
  // A refused shortcut does not switch tabs either.
  assert.equal(tab.clicks, 0);
});

function key(properties, tagName = "TEXTAREA") {
  return {
    target: { tagName },
    altKey: true,
    shiftKey: true,
    ctrlKey: false,
    metaKey: false,
    ...properties,
  };
}

test("in the panel's own fields a chord acts and typing is never taken", () => {
  const ohif = manager();
  assert.equal(fieldShortcut(key({ key: "U", code: "KeyU" }), ohif), "update");
  assert.equal(
    fieldShortcut(key({ key: "R", code: "KeyR" }, "INPUT"), ohif),
    "changes",
  );
  assert.equal(
    fieldShortcut(key({ key: "M", code: "KeyM" }, "SELECT"), ohif),
    "mask",
  );
  // Shift turns the bracket into a brace on a US keyboard.
  assert.equal(
    fieldShortcut(key({ key: "{", code: "BracketLeft" }), ohif),
    "previous-label",
  );
  assert.equal(
    fieldShortcut(key({ key: "}", code: "BracketRight" }), ohif),
    "next-label",
  );
  assert.equal(fieldShortcut(key({ key: "N", code: "KeyN" }), ohif), "next");
  assert.equal(
    fieldShortcut(key({ key: "Enter", code: "Enter" }), ohif),
    "main-next",
  );
  assert.equal(
    fieldShortcut(key({ key: "Enter", code: "NumpadEnter" }, "INPUT"), ohif),
    "main-next",
  );
  // Letters, capitals and other chords are text or belong to the browser.
  for (const typed of [
    // Enter alone is a new line, with Ctrl it sends the prompt.
    { key: "Enter", code: "Enter", altKey: false, shiftKey: false },
    { key: "Enter", code: "Enter", altKey: false },
    {
      key: "Enter",
      code: "Enter",
      altKey: false,
      shiftKey: false,
      ctrlKey: true,
    },
    { key: "u", code: "KeyU", altKey: false, shiftKey: false },
    { key: "U", code: "KeyU", altKey: false },
    { key: "u", code: "KeyU", shiftKey: false },
    { key: "U", code: "KeyU", ctrlKey: true },
    { key: "U", code: "KeyU", metaKey: true },
    { key: "X", code: "KeyX" },
    { key: "U", code: "KeyU", isComposing: true },
  ])
    assert.equal(fieldShortcut(key(typed), ohif), null, JSON.stringify(typed));
  // On macOS, Option+Shift+U types a character.
  assert.equal(
    fieldShortcut(key({ key: "¨", code: "KeyU" }), ohif, true),
    null,
  );
  // Outside a text field OHIF's own hotkey handling runs the command once.
  assert.equal(
    fieldShortcut(key({ key: "U", code: "KeyU" }, "BUTTON"), ohif),
    null,
  );
  assert.equal(
    fieldShortcut(key({ key: "U", code: "KeyU" }, "DIV"), ohif),
    null,
  );
});

test("a rebound shortcut is followed in a field only when it cannot type", () => {
  const ohif = manager({
    update: "ctrl+shift+y",
    submit: "s",
    mask: "shift+m",
  });
  assert.equal(
    fieldShortcut(
      key({ key: "Y", code: "KeyY", altKey: false, ctrlKey: true }),
      ohif,
    ),
    "update",
  );
  assert.equal(fieldShortcut(key({ key: "U", code: "KeyU" }), ohif), null);
  assert.equal(
    fieldShortcut(
      key({ key: "s", code: "KeyS", altKey: false, shiftKey: false }),
      ohif,
    ),
    null,
  );
  assert.equal(
    fieldShortcut(key({ key: "M", code: "KeyM", altKey: false }), ohif),
    null,
  );
  // Ctrl and Meta chords cannot type on macOS either.
  assert.equal(
    fieldShortcut(
      key({ key: "Y", code: "KeyY", altKey: false, ctrlKey: true }),
      ohif,
      true,
    ),
    "update",
  );
});

test("previous and next walk the label list and wrap around", () => {
  const names = ["Spleen", "Liver", "Left kidney"];
  assert.equal(stepTarget(names, "", 1), "Spleen");
  assert.equal(stepTarget(names, "", -1), "Left kidney");
  assert.equal(stepTarget(names, "spleen ", 1), "Liver");
  assert.equal(stepTarget(names, "Left kidney", 1), "Spleen");
  assert.equal(stepTarget(names, "Spleen", -1), "Left kidney");
  // A typed name that is not in the list starts from an end of it.
  assert.equal(stepTarget(names, "Pancreas", 1), "Spleen");
  assert.equal(stepTarget(names, "Pancreas", -1), "Left kidney");
  assert.equal(stepTarget([], "Pancreas", 1), "Pancreas");
});
