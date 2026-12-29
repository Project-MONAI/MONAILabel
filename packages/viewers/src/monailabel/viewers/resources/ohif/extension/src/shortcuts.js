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

// Keyboard shortcuts for the assistant panel. They are OHIF hotkeys, so OHIF
// lists them under Preferences > Hotkeys, lets the user rebind them and, as
// for its own keys, ignores them while a text field or a dialog has focus.

export const SHORTCUT_COMMAND = "monailabelShortcut";

// One row per panel control. `keys` uses OHIF's (Mousetrap) spelling.
export const SHORTCUTS = [
  { action: "update", keys: "alt+shift+u", label: "Update" },
  { action: "submit", keys: "alt+shift+s", label: "Submit for review" },
  { action: "next", keys: "alt+shift+n", label: "Next sample" },
  // The mode's main action: Submit and next, or Good and next in a review.
  {
    action: "main-next",
    keys: "alt+shift+enter",
    label: "Submit and next or Good and next",
  },
  { action: "good", keys: "alt+shift+g", label: "Review as Good" },
  { action: "changes", keys: "alt+shift+r", label: "Review as Needs changes" },
  {
    action: "previous-label",
    keys: "alt+shift+[",
    label: "Previous target label",
  },
  { action: "next-label", keys: "alt+shift+]", label: "Next target label" },
  { action: "mask", keys: "alt+shift+m", label: "Show or hide the mask" },
  { action: "prompt", keys: "alt+shift+p", label: "Focus the prompt box" },
];

/** The definitions a mode appends to OHIF's `ohif.hotkeyBindings`. */
export function hotkeyBindings() {
  return SHORTCUTS.map(({ action, keys, label }) => ({
    commandName: SHORTCUT_COMMAND,
    commandOptions: { action },
    // OHIF translates the label; a colon or a full stop would be read as a
    // translation namespace or key path and cut the text.
    label: "MONAI Label · " + label,
    keys: [keys],
    isEditable: true,
  }));
}

/** The keys OHIF holds for an action now: the user may have changed them. */
export function shortcutKeys(hotkeysManager, action) {
  const definition = Object.values(
    hotkeysManager?.hotkeyDefinitions || {},
  ).find(
    (item) =>
      item?.commandName === SHORTCUT_COMMAND &&
      item.commandOptions?.action === action,
  );
  const keys = definition?.keys;
  return (Array.isArray(keys) ? keys.join("+") : keys) || "";
}

const NAMES = {
  ctrl: "Ctrl",
  alt: "Alt",
  option: "Alt",
  shift: "Shift",
  meta: "Meta",
  command: "Meta",
  mod: "Ctrl",
  esc: "Esc",
  plus: "+",
};

/** `alt+shift+u` as a person reads it: `Alt+Shift+U`. */
export function shortcutText(keys) {
  if (!keys) return "";
  // As Mousetrap reads it, a plus sign after a separator is the key itself.
  const combo = keys === "+" ? "plus" : keys.replace(/\+{2}/g, "+plus");
  return combo
    .split("+")
    .map((key) => NAMES[key] || key.charAt(0).toUpperCase() + key.slice(1))
    .join("+");
}

/** Tooltip and announced shortcut of one control. */
export function shortcutHint(hotkeysManager, action, tooltip) {
  const text = shortcutText(shortcutKeys(hotkeysManager, action));
  return {
    "data-monailabel-shortcut": action,
    title: text ? tooltip + " (" + text + ")" : tooltip,
    // ARIA spells the modifier out.
    "aria-keyshortcuts": text.replace(/\bCtrl\b/g, "Control") || undefined,
  };
}

/**
 * Press the panel control of one shortcut. Nothing happens while the control
 * is absent (the panel is closed), disabled or folded away, so a shortcut can
 * never do what its button would refuse. A control behind the manual editing
 * tab is used after the assistant tab is brought back, so the result shows;
 * `flush` makes React show that tab before the control takes the focus.
 */
export function runShortcut(root, action, flush = (work) => work()) {
  if (!SHORTCUTS.some((item) => item.action === action)) return false;
  const control = root?.querySelector?.(
    '[data-monailabel-shortcut="' + action + '"]',
  );
  if (
    !control ||
    control.disabled ||
    control.getAttribute("aria-disabled") === "true" ||
    control.closest("details:not([open])")
  )
    return false;
  // Hiding the mask must not move the person away from the editing tools.
  const tab =
    action !== "mask" &&
    root.querySelector(
      '[data-monailabel-tab="assistant"][aria-selected="false"]',
    );
  if (tab) flush(() => tab.click());
  if (action === "prompt") control.focus();
  else control.click();
  return true;
}

const MODIFIERS = {
  alt: "altKey",
  option: "altKey",
  shift: "shiftKey",
  ctrl: "ctrlKey",
  meta: "metaKey",
  command: "metaKey",
};
// Where OHIF's spelling differs from the browser's, and the key in the same
// place on the keyboard for when a modifier changes the character.
const KEY_NAMES = { esc: "escape", return: "enter", space: " ", plus: "+" };
const KEY_CODES = { "[": "BracketLeft", "]": "BracketRight" };

function pressed(event, keys, mac) {
  const parts = (keys === "+" ? "plus" : keys.replace(/\+{2}/g, "+plus"))
    .toLowerCase()
    .split("+");
  const key = parts.pop();
  const held = new Set(
    parts.map((part) =>
      part === "mod" ? (mac ? "metaKey" : "ctrlKey") : MODIFIERS[part],
    ),
  );
  if (held.has(undefined)) return false;
  // Only a chord that cannot type a character may act inside a text field.
  // On macOS, Option and a key is a character.
  if (
    !held.has("ctrlKey") &&
    !held.has("metaKey") &&
    !(held.has("altKey") && !mac)
  )
    return false;
  if (
    ["altKey", "shiftKey", "ctrlKey", "metaKey"].some(
      (name) => Boolean(event[name]) !== held.has(name),
    )
  )
    return false;
  return (
    String(event.key).toLowerCase() === (KEY_NAMES[key] || key) ||
    event.code === (KEY_CODES[key] || "Key" + key.toUpperCase())
  );
}

/**
 * The shortcut pressed in one of the panel's own fields. OHIF's hotkeys stay
 * out of text fields, so a label, a comment or a prompt can be followed by
 * Update or a decision only through this. Typing is never taken: a chord
 * counts only when it cannot produce a character.
 */
export function fieldShortcut(event, hotkeysManager, mac = false) {
  const field = event.target;
  if (
    !["INPUT", "SELECT", "TEXTAREA"].includes(field?.tagName) &&
    !field?.isContentEditable
  )
    return null;
  if (event.isComposing) return null;
  const match = SHORTCUTS.find(({ action }) => {
    const keys = shortcutKeys(hotkeysManager, action);
    return keys && pressed(event, keys, mac);
  });
  return match ? match.action : null;
}

/** The label before or after `current` in the model's or project's list. */
export function stepTarget(names, current, step) {
  if (!names.length) return current;
  const index = names.findIndex(
    (name) => name.toLowerCase() === current.trim().toLowerCase(),
  );
  if (index < 0) return step > 0 ? names[0] : names[names.length - 1];
  return names[(index + step + names.length) % names.length];
}
