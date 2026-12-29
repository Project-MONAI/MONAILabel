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

// Keyboard shortcuts of the panel beside CVAT. The letters are the same in the
// Slicer, OHIF and QuPath panels. CVAT binds single keys and Ctrl, Shift or Alt
// with one key; none of its shortcuts holds Alt and Shift together.
//
// A key is named by its place on the keyboard: with Alt and Shift held, the
// character it would type depends on the layout and the operating system.
export const SHORTCUTS = [
  { action: "update", code: "KeyU", keys: "Alt+Shift+U" },
  { action: "submit", code: "KeyS", keys: "Alt+Shift+S" },
  { action: "next", code: "KeyN", keys: "Alt+Shift+N" },
  // The main action of the mode, then the next sample: Submit and next for an
  // annotator, Accept and next in a review.
  { action: "and-next", code: "Enter", keys: "Alt+Shift+Enter" },
  { action: "good", code: "KeyG", keys: "Alt+Shift+G" },
  { action: "changes", code: "KeyR", keys: "Alt+Shift+R" },
  {
    action: "previous-label",
    code: "BracketLeft",
    keys: "Alt+Shift+[",
    hint: "previous",
  },
  {
    action: "next-label",
    code: "BracketRight",
    keys: "Alt+Shift+]",
    hint: "next",
  },
  { action: "mask", code: "KeyM", keys: "Alt+Shift+M" },
  { action: "prompt", code: "KeyP", keys: "Alt+Shift+P" },
];

/** Whether the keys pressed now belong to a field a person types into. */
export function typing(target) {
  if (!target) return false;
  if (target.isContentEditable) return true;
  if (target.tagName === "TEXTAREA") return !target.readOnly;
  if (target.tagName !== "INPUT") return false;
  // A checkbox or a slider takes no text.
  return (
    !["button", "checkbox", "color", "file", "radio", "range"].includes(
      target.type,
    ) && !target.readOnly
  );
}

/**
 * The action of the chord pressed, or null. Typing is never taken: on macOS
 * Option with a key is a character, so a chord does nothing in a text field
 * there. Elsewhere Alt and Shift with a key types nothing.
 */
export function shortcutAction(event, mac = false) {
  if (
    !event.altKey ||
    !event.shiftKey ||
    event.ctrlKey ||
    event.metaKey ||
    event.repeat ||
    event.isComposing ||
    // The right Alt key of many layouts is a character key.
    event.getModifierState?.("AltGraph")
  )
    return null;
  const shortcut = SHORTCUTS.find((item) => item.code === event.code);
  if (!shortcut || (mac && typing(event.target))) return null;
  return shortcut.action;
}

// CVAT's other spellings of the same keys.
const SPELLINGS = { option: "alt", return: "enter" };

/**
 * Whether one of CVAT's own shortcuts, which a person can change in its
 * settings, is the same chord. CVAT then keeps the key.
 */
export function claimedByHost(sequences, action) {
  const shortcut = SHORTCUTS.find((item) => item.action === action);
  if (!shortcut) return false;
  const chord = (text) =>
    text
      .toLowerCase()
      .split("+")
      .map((part) => SPELLINGS[part] || part)
      .sort()
      .join("+");
  const wanted = chord(shortcut.keys);
  // "t h" is two keys one after the other, never one chord.
  return (sequences || []).some(
    (sequence) =>
      typeof sequence === "string" &&
      !/\s/.test(sequence.trim()) &&
      chord(sequence.trim()) === wanted,
  );
}

/** Name each shortcut in the tooltip of its control, and for assistive technology. */
export function describeShortcuts(root) {
  for (const control of root.querySelectorAll("[data-shortcut]")) {
    const rows = control.dataset.shortcut
      .split(/\s+/)
      .map((action) => SHORTCUTS.find((item) => item.action === action))
      .filter(Boolean);
    if (!rows.length) continue;
    const base = control.dataset.shortcutTitle ?? control.title ?? "";
    control.dataset.shortcutTitle = base;
    const keys = rows
      .map((row) => (row.hint ? `${row.keys} ${row.hint}` : row.keys))
      .join(", ");
    control.title = base ? `${base} (${keys})` : keys;
    control.setAttribute(
      "aria-keyshortcuts",
      rows.map((row) => row.keys).join(" "),
    );
  }
}

/**
 * The control a shortcut presses, or null when its button would not act: it is
 * disabled, folded away, or in a part of the panel that is not offered now.
 * `panel` may be hidden as a whole; the caller shows it again.
 */
export function shortcutControl(root, action, panel) {
  if (!SHORTCUTS.some((item) => item.action === action)) return null;
  const control = root.querySelector(`[data-shortcut~="${action}"]`);
  if (!control || control.disabled) return null;
  if (control.closest("details:not([open])")) return null;
  const concealed = control.closest("[hidden]");
  if (concealed && concealed !== panel) return null;
  return control;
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
