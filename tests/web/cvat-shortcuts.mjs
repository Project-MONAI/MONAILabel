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
import { runInNewContext } from "node:vm";

import {
  SHORTCUTS,
  claimedByHost,
  describeShortcuts,
  shortcutAction,
  shortcutControl,
  stepTarget,
  typing,
} from "../../packages/server/src/monailabel/server/static/cvat-shortcuts.js";

const statics = "../../packages/server/src/monailabel/server/static/";
const file = (name) =>
  readFileSync(new URL(statics + name, import.meta.url), "utf8");

// Every sequence of CVAT 2.86.0's shortcuts that holds Alt or Shift, read from
// the key map of a running editor. The rest are single keys and Ctrl chords.
const CVAT_KEYS = [
  ...["alt+b", "alt+del", "alt+i", "alt+j", "alt+k", "alt+l", "alt+m"],
  ...["alt+o", "alt+u", "command+shift+z", "ctrl+alt+enter", "ctrl+shift+r"],
  ...["ctrl+shift+z", "shift+1", "shift+2", "shift+3", "shift+4"],
  ...["shift+backspace", "shift+d", "shift+del", "shift+down", "shift+e"],
  ...["shift+f", "shift+g", "shift+left", "shift+n", "shift+right"],
  ...["shift+space", "shift+tab", "shift+up", "shift+v"],
];
// Chords with the same modifier that Chrome, Edge or Firefox act on in a page.
const BROWSER_KEYS = [
  "alt+shift+i",
  "alt+shift+t",
  "alt+shift+b",
  "alt+shift+a",
];

const chord = (code, more = {}) => ({
  altKey: true,
  shiftKey: true,
  ctrlKey: false,
  metaKey: false,
  repeat: false,
  isComposing: false,
  code,
  getModifierState: () => false,
  ...more,
});

test("the letters are the ones every viewer uses, and CVAT and browsers leave them free", () => {
  assert.deepEqual(
    Object.fromEntries(SHORTCUTS.map(({ action, keys }) => [action, keys])),
    {
      update: "Alt+Shift+U",
      submit: "Alt+Shift+S",
      next: "Alt+Shift+N",
      "and-next": "Alt+Shift+Enter",
      good: "Alt+Shift+G",
      changes: "Alt+Shift+R",
      "previous-label": "Alt+Shift+[",
      "next-label": "Alt+Shift+]",
      mask: "Alt+Shift+M",
      prompt: "Alt+Shift+P",
    },
  );
  const keys = SHORTCUTS.map((row) => row.keys.toLowerCase());
  assert.equal(new Set(keys).size, keys.length);
  for (const { action, keys, code } of SHORTCUTS) {
    assert.equal(claimedByHost(CVAT_KEYS, action), false, keys);
    assert.ok(!BROWSER_KEYS.includes(keys.toLowerCase()), keys);
    // Ctrl+Alt is AltGr on Windows and desktops bind Ctrl+Alt+Shift chords.
    assert.match(keys, /^Alt\+Shift\+(.|Enter)$/);
    // The place of the key that the chord names on a US keyboard.
    const key = keys.split("+").at(-1);
    assert.equal(
      code,
      { "[": "BracketLeft", "]": "BracketRight", Enter: "Enter" }[key] ??
        `Key${key}`,
    );
  }
});

test("a chord is known by the place of its key, with Alt and Shift and nothing else", () => {
  for (const { action, code } of SHORTCUTS)
    assert.equal(shortcutAction(chord(code)), action);
  // Alt and Shift change the character: a bracket arrives as a brace, and on
  // macOS a letter as a symbol.
  assert.equal(
    shortcutAction(chord("BracketLeft", { key: "{" })),
    "previous-label",
  );
  assert.equal(shortcutAction(chord("KeyU", { key: "¨" })), "update");
  // A key that types "u" on another layout is not the U key.
  assert.equal(shortcutAction(chord("KeyF", { key: "U" })), null);
  for (const change of [
    { altKey: false },
    { shiftKey: false },
    { ctrlKey: true },
    { metaKey: true },
    // A held key does not submit twice.
    { repeat: true },
    { isComposing: true },
    { getModifierState: (name) => name === "AltGraph" },
  ])
    assert.equal(
      shortcutAction(chord("KeyS", change)),
      null,
      JSON.stringify(change),
    );
  assert.equal(shortcutAction(chord("KeyQ")), null);
  assert.equal(shortcutAction(chord("Space")), null);
  // The Enter key of the number pad is another key.
  assert.equal(shortcutAction(chord("NumpadEnter")), null);
});

test("typing is never taken", () => {
  const field = (tagName, more = {}) => ({ tagName, type: "text", ...more });
  for (const target of [
    field("TEXTAREA"),
    field("INPUT"),
    field("INPUT", { type: "number" }),
    field("DIV", { isContentEditable: true }),
  ])
    assert.equal(typing(target), true, target.tagName);
  for (const target of [
    null,
    field("BUTTON"),
    field("SELECT"),
    field("INPUT", { type: "checkbox" }),
    field("INPUT", { type: "range" }),
    field("INPUT", { readOnly: true }),
    field("TEXTAREA", { readOnly: true }),
  ])
    assert.equal(typing(target), false, target?.tagName);
  // Option with a key is a character on macOS: in a field the chord types it.
  const prompt = field("TEXTAREA");
  assert.equal(shortcutAction(chord("KeyS", { target: prompt }), true), null);
  assert.equal(
    shortcutAction(chord("KeyS", { target: field("BUTTON") }), true),
    "submit",
  );
  // Elsewhere Alt and Shift with a key types nothing, so the chord acts.
  assert.equal(
    shortcutAction(chord("KeyS", { target: prompt }), false),
    "submit",
  );
});

test("CVAT keeps a chord that its own settings give to one of its shortcuts", () => {
  for (const sequence of [
    "alt+shift+u",
    "shift+alt+u",
    "Shift+Alt+U",
    "option+shift+u",
    " alt+shift+u ",
  ])
    assert.equal(claimedByHost([sequence], "update"), true, sequence);
  assert.equal(claimedByHost(["alt+shift+["], "previous-label"), true);
  for (const sequence of [
    "alt+u",
    "shift+u",
    "u",
    "ctrl+alt+shift+u",
    "alt+shift+s",
    // Two keys one after the other are not this chord.
    "alt+shift+u t",
    "g alt+shift+u",
    null,
    7,
  ])
    assert.equal(claimedByHost([sequence], "update"), false, String(sequence));
  assert.equal(claimedByHost(undefined, "update"), false);
  assert.equal(claimedByHost(["alt+shift+u"], "unknown"), false);
});

// A piece of the page: enough of an element for the shortcuts.
function element(more = {}) {
  const node = {
    tagName: "BUTTON",
    value: "",
    textContent: "",
    title: "",
    hidden: false,
    disabled: false,
    open: true,
    parent: null,
    dataset: {},
    attributes: {},
    children: [],
    options: [],
    classes: new Set(),
    clicks: 0,
    focused: 0,
    classList: {
      toggle: (name, on) =>
        on ? node.classes.add(name) : node.classes.delete(name),
    },
    append(...nodes) {
      node.children.push(...nodes);
    },
    replaceChildren(...nodes) {
      node.options = nodes;
    },
    setAttribute(name, value) {
      node.attributes[name] = value;
      if (name === "data-shortcut") node.dataset.shortcut = value;
    },
    insertAdjacentHTML() {},
    remove() {},
    focus() {
      node.focused += 1;
    },
    click() {
      node.clicks += 1;
    },
    closest(selector) {
      for (let at = node; at; at = at.parent)
        if (
          selector === "[hidden]"
            ? at.hidden
            : selector === "details:not([open])"
              ? at.tagName === "DETAILS" && !at.open
              : assert.fail(selector)
        )
          return at;
      return null;
    },
    ...more,
  };
  return node;
}

// The controls of cvat.html that a shortcut presses, nested as the page nests them.
function controls() {
  const html = file("cvat.html");
  const panel = element({ tagName: "ASIDE" });
  const review = element({ tagName: "DETAILS", parent: panel, hidden: true });
  const nodes = new Map([
    ["#panel", panel],
    ["#review", review],
  ]);
  for (const [tag, name, attributes] of [
    ...html.matchAll(/<(\w+)([^>]*\bdata-shortcut="[^"]+"[^>]*)>/g),
  ].map((found) => [found[0], found[1], found[2]])) {
    const read = (key) =>
      attributes.match(new RegExp(`\\b${key}="([^"]*)"`))?.[1];
    const id = read("id");
    assert.ok(id, tag);
    nodes.set(
      "#" + id,
      element({
        tagName: name.toUpperCase(),
        title: read("title") ?? "",
        disabled: /\sdisabled\b/.test(attributes),
        dataset: { shortcut: read("data-shortcut") },
        parent:
          id === "annotations-toggle"
            ? null
            : ["accept", "changes"].includes(id)
              ? review
              : panel,
      }),
    );
  }
  // The buttons that take the "and next" chord of their mode when the page starts.
  for (const [id, parent] of [
    ["submit-next", panel],
    ["accept-next", review],
    ["changes-next", review],
  ]) {
    const [, attributes] = html.match(
      new RegExp(`<button\\s([^>]*\\bid="${id}"[^>]*)>`),
    );
    nodes.set(
      "#" + id,
      element({
        title: attributes.match(/\btitle="([^"]*)"/)[1],
        disabled: /\sdisabled\b/.test(attributes),
        parent,
      }),
    );
  }
  const root = {
    querySelectorAll: (selector) => {
      assert.equal(selector, "[data-shortcut]");
      return [...nodes.values()].filter((node) => node.dataset.shortcut);
    },
    querySelector(selector) {
      const action = selector.match(/^\[data-shortcut~="([\w-]+)"\]$/)?.[1];
      if (action)
        return (
          [...nodes.values()].find((node) =>
            node.dataset.shortcut?.split(" ").includes(action),
          ) ?? null
        );
      if (!nodes.has(selector)) nodes.set(selector, element());
      return nodes.get(selector);
    },
  };
  return { root, nodes, panel, review, $: root.querySelector };
}

test("each shortcut has one control in the page, which names it in its tooltip", () => {
  const html = file("cvat.html");
  const expected = {
    "annotations-toggle": ["mask"],
    "target-label": ["previous-label", "next-label"],
    "update-frame": ["update"],
    prompt: ["prompt"],
    submit: ["submit"],
    "next-sample": ["next"],
    accept: ["good"],
    changes: ["changes"],
  };
  const { root, nodes } = controls();
  const found = Object.fromEntries(
    root
      .querySelectorAll("[data-shortcut]")
      .map((node) => [
        [...nodes].find(([, other]) => other === node)[0].slice(1),
        node.dataset.shortcut.split(" "),
      ]),
  );
  assert.deepEqual(found, expected);
  // "and-next" has no control in the markup: the page gives it to the main
  // action of the mode it was opened in.
  assert.deepEqual(
    [...Object.values(expected).flat(), "and-next"].sort(),
    SHORTCUTS.map((row) => row.action).sort(),
  );
  assert.doesNotMatch(html, /data-shortcut="[^"]*and-next/);
  // The decisions sit in the folded review section, the mask toggle outside the panel.
  const review = html.slice(html.indexOf('<details id="review"'));
  assert.match(
    review.slice(0, review.indexOf("</details>")),
    /id="accept"[^]*id="changes"/,
  );
  const header = html.slice(
    html.indexOf("<header>"),
    html.indexOf("</header>"),
  );
  assert.match(
    header,
    /id="annotations-toggle"[^>]*data-shortcut="mask"[^>]*disabled/,
  );
  // Nothing is pressed before the editor is ready.
  for (const id of ["update-frame", "submit", "next-sample", "submit-next"])
    assert.equal(nodes.get("#" + id).disabled, true, id);

  describeShortcuts(root);
  const titles = Object.fromEntries(
    Object.keys(expected).map((id) => [id, nodes.get("#" + id).title]),
  );
  assert.deepEqual(titles, {
    "annotations-toggle":
      "Show or hide the annotations drawn on the video (Alt+Shift+M)",
    "target-label": "Target label (Alt+Shift+[ previous, Alt+Shift+] next)",
    "update-frame": "Update the current frame (Alt+Shift+U)",
    prompt: "Ask about this video (Alt+Shift+P)",
    submit: "Save the draft and submit it for review (Alt+Shift+S)",
    "next-sample":
      "Save the draft in CVAT and open the next sample that waits for you (Alt+Shift+N)",
    accept: "Accept the submitted revision (Alt+Shift+G)",
    changes: "Request changes to the submitted revision (Alt+Shift+R)",
  });
  assert.equal(
    nodes.get("#submit").attributes["aria-keyshortcuts"],
    "Alt+Shift+S",
  );
  assert.equal(
    nodes.get("#target-label").attributes["aria-keyshortcuts"],
    "Alt+Shift+[ Alt+Shift+]",
  );
  // Described again, a tooltip does not grow.
  describeShortcuts(root);
  assert.equal(nodes.get("#submit").title, titles.submit);
  // A control without words of its own, and one that names no shortcut.
  const bare = element({ dataset: { shortcut: "update" } });
  const other = element({ title: "Other", dataset: { shortcut: "unknown" } });
  describeShortcuts({ querySelectorAll: () => [bare, other] });
  assert.equal(bare.title, "Alt+Shift+U");
  assert.equal(other.title, "Other");
  assert.equal(other.attributes["aria-keyshortcuts"], undefined);
});

test("a shortcut has no control while its button would not act", () => {
  const { root, nodes, panel, review } = controls();
  const submit = nodes.get("#submit");
  assert.equal(shortcutControl(root, "submit", panel), null);
  submit.disabled = false;
  assert.equal(shortcutControl(root, "submit", panel), submit);
  // A hidden panel is shown again by the caller; a hidden part of it is not offered.
  panel.hidden = true;
  assert.equal(shortcutControl(root, "submit", panel), submit);
  panel.hidden = false;
  const accept = nodes.get("#accept");
  assert.equal(shortcutControl(root, "good", panel), null);
  review.hidden = false;
  assert.equal(shortcutControl(root, "good", panel), accept);
  review.open = false;
  assert.equal(shortcutControl(root, "good", panel), null);
  review.open = true;
  accept.disabled = true;
  assert.equal(shortcutControl(root, "good", panel), null);
  assert.equal(shortcutControl(root, "changes", panel), nodes.get("#changes"));
  // Only the actions of the table are looked up in the page.
  const never = { querySelector: () => assert.fail("looked up") };
  for (const action of ["save", "", '"]', 'update"],[id="save'])
    assert.equal(shortcutControl(never, action, panel), null);
});

test("the target label steps through the list and wraps", () => {
  const names = ["Grasper", "Scissors", "Hook"];
  assert.equal(stepTarget(names, "Grasper", 1), "Scissors");
  assert.equal(stepTarget(names, "Hook", 1), "Grasper");
  assert.equal(stepTarget(names, "Grasper", -1), "Hook");
  assert.equal(stepTarget(names, " scissors ", -1), "Grasper");
  // A typed label that is not in the list, or none: the first or the last.
  assert.equal(stepTarget(names, "", 1), "Grasper");
  assert.equal(stepTarget(names, "Needle", -1), "Hook");
  assert.equal(stepTarget([], "Needle", 1), "Needle");
});

// The editor page around a scripted bridge. The test plays the server and the keyboard.
const settle = () => new Promise(setImmediate);
let page = 0;
async function editor({
  mode = "annotation",
  roles = ["annotator"],
  storage = new Map(),
} = {}) {
  const view = controls();
  const { $ } = view;
  const calls = [];
  const native = {
    ready: () => true,
    frame: () => 3,
    hasSelection: () => false,
    selection: () => "",
    objects: () => [],
    configureHints: async () => {},
    snapshot: async () => "s".repeat(64),
    ended: async () => [],
    proposalApplied: () => false,
    async context() {
      return {
        frame: 3,
        client_id: null,
        label: null,
        labels: [101, 102],
        box: null,
        points: null,
        occluded: false,
        draft_signature: "s".repeat(64),
      };
    },
    showAnnotations: (shown) => calls.push(["showAnnotations", shown]),
    apply: async (...args) => calls.push(["apply", ...args]),
    // CVAT's undo history, as the bridge reads it.
    history: "0:0",
    edits() {
      return this.history;
    },
  };
  // The page listens for more than one key.
  const handlers = { keydown: [], message: [], click: [] };
  const listen = (name, handler) => handlers[name].push(handler);
  let tick;
  const proposal = {
    id: "p1",
    request: { label_id: 1, client_id: null, output: "box" },
    keyframes: [
      { frame: 3, box: [1, 2, 3, 4], outside: false, occluded: false },
    ],
    warnings: [],
  };
  Object.assign(globalThis, {
    document: {
      ...view.root,
      addEventListener: listen,
      createElement: () => element(),
    },
    window: { addEventListener: listen },
    location: { pathname: "/cvat/editor-1", origin: "http://workspace.test" },
    Option: class {
      constructor(text, value) {
        Object.assign(this, { text, value });
      }
    },
    setInterval(callback) {
      tick = callback;
    },
    sessionStorage: {
      getItem: (key) => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value),
    },
    async fetch(url) {
      const reply = (json) => ({
        ok: true,
        status: 200,
        json: async () => json,
      });
      if (url === "/api/auth/me") return reply({ id: "user-1" });
      if (url === "/api/cvat/editors/editor-1")
        return reply({
          video: {
            id: "clip",
            name: "clip.mp4",
            revision: 1,
            frames: 40,
            annotation_id: "a1",
          },
          project: {
            id: "project",
            labels: [
              { id: 1, name: "Grasper" },
              { id: 2, name: "Scissors" },
            ],
          },
          editor: {
            mode,
            base_revision: 1,
            label_map: { 1: 101, 2: 102 },
            task_id: 11,
            job_id: 21,
          },
          roles,
          detection_models: [],
        });
      if (url === "/api/projects/project/decisions") return reply([]);
      if (url === "/api/projects/project/review-units") return reply([]);
      if (url === "/api/cvat/editors/editor-1/health")
        return reply({ problem: null });
      if (url === "/api/projects/project/assistant")
        return reply({
          message: "Locating.",
          job_id: "job-1",
          conversation_id: "c",
        });
      if (url === "/api/jobs/job-1")
        return reply({
          status: "succeeded",
          result: { video_proposal_id: "p1" },
        });
      if (url === "/api/videos/clip/tracking-proposals/p1")
        return reply(proposal);
      throw new Error(url);
    },
  });
  // The page reads the frame's window when the page is loaded.
  $("#editor").contentWindow = { monaiVideo: native };
  await import(`${statics}cvat.js?shortcuts=${++page}`);
  await settle();
  const press = (code, more = {}) => {
    const event = chord(code, { prevented: 0, ...more });
    event.preventDefault = () => (event.prevented += 1);
    for (const handler of handlers.keydown) handler(event);
    return event;
  };
  return {
    ...view,
    calls,
    native,
    proposal,
    press,
    // What CVAT's frame sends when the chord is pressed inside it.
    fromFrame(action, more = {}) {
      const event = {
        origin: "http://workspace.test",
        source: $("#editor").contentWindow,
        data: { monailabelShortcut: action },
        ...more,
      };
      for (const handler of handlers.message) handler(event);
    },
    async tick() {
      tick();
      await settle();
    },
    async ask(text) {
      $("#prompt").value = text;
      await $("#chat").onsubmit();
      await settle();
    },
  };
}

test("a chord presses its control, in the page and from CVAT's frame", async () => {
  const view = await editor();
  await view.tick();
  const { $ } = view;
  // Nothing in the project can be updated without a model: the button is disabled.
  assert.equal($("#update-frame").disabled, true);
  assert.equal(view.press("KeyU").prevented, 1);
  view.fromFrame("update");
  assert.equal($("#update-frame").clicks, 0);
  $("#update-frame").disabled = false;
  view.press("KeyU");
  assert.equal($("#update-frame").clicks, 1);
  view.fromFrame("update");
  assert.equal($("#update-frame").clicks, 2);
  assert.equal($("#submit").disabled, false);
  view.press("KeyS");
  view.fromFrame("submit");
  assert.equal($("#submit").clicks, 2);
  view.press("KeyP");
  view.fromFrame("prompt");
  assert.equal($("#prompt").focused, 2);
  assert.equal($("#prompt").clicks, 0);
  // Other keys are left to the browser and to the page.
  for (const event of [
    view.press("KeyS", { shiftKey: false }),
    view.press("KeyS", { ctrlKey: true }),
    view.press("KeyQ"),
  ])
    assert.equal(event.prevented, 0);
  assert.equal($("#submit").clicks, 2);
  // An annotator has no decision to give.
  assert.equal(view.review.hidden, true);
  view.press("KeyG");
  view.press("KeyR");
  assert.equal($("#accept").clicks + $("#changes").clicks, 0);
});

test("only CVAT's own frame can send an action, and only one of the table", async () => {
  const view = await editor();
  await view.tick();
  const { $ } = view;
  view.fromFrame("submit", { origin: "http://elsewhere.test" });
  view.fromFrame("submit", { source: {} });
  view.fromFrame("submit", { source: null });
  view.fromFrame("save");
  view.fromFrame("submit", { data: { monailabelShortcut: ["submit"] } });
  view.fromFrame("submit", { data: "submit" });
  view.fromFrame("submit", { data: null });
  assert.equal($("#submit").clicks + $("#save").clicks, 0);
  view.fromFrame("submit");
  assert.equal($("#submit").clicks, 1);
});

test("a reviewer's decisions are pressed only while the review section offers them", async () => {
  const view = await editor({ mode: "review", roles: ["reviewer"] });
  await view.tick();
  const { $ } = view;
  assert.equal(view.review.hidden, false);
  view.press("KeyG");
  view.fromFrame("changes");
  assert.deepEqual([$("#accept").clicks, $("#changes").clicks], [1, 1]);
  // Folded, the buttons cannot be pressed with the mouse either.
  view.review.open = false;
  view.press("KeyG");
  view.press("KeyR");
  assert.deepEqual([$("#accept").clicks, $("#changes").clicks], [1, 1]);
  // An account that may only look can neither submit nor decide.
  const reader = await editor({ mode: "review", roles: ["annotator"] });
  await reader.tick();
  assert.equal(reader.$("#submit").disabled, true);
  assert.equal(reader.review.hidden, true);
  for (const code of ["KeyS", "KeyG", "KeyR"]) reader.press(code);
  for (const action of ["submit", "good", "changes"]) reader.fromFrame(action);
  assert.equal(
    reader.$("#submit").clicks +
      reader.$("#accept").clicks +
      reader.$("#changes").clicks,
    0,
  );
});

test("a shortcut shows a hidden panel again, where its result is reported", async () => {
  const storage = new Map([["monailabel.cvat.panel", "hidden"]]);
  const view = await editor({ storage });
  await view.tick();
  const { $ } = view;
  assert.equal(view.panel.hidden, true);
  // A disabled control does nothing, and does not bring the panel back either.
  $("#submit").disabled = true;
  view.press("KeyS");
  assert.equal(view.panel.hidden, true);
  // Hiding the annotations is done on the video: the panel stays away.
  view.press("KeyM");
  assert.equal(view.panel.hidden, true);
  view.fromFrame("prompt");
  assert.equal(view.panel.hidden, false);
  assert.equal($("#prompt").focused, 1);
  // The person's own choice is kept for the next page.
  assert.equal(storage.get("monailabel.cvat.panel"), "hidden");
});

test("the target label steps through the project's labels", async () => {
  const view = await editor();
  await view.tick();
  const { $ } = view;
  assert.deepEqual(
    $("#target-labels").options.map((option) => option.value),
    ["Grasper", "Scissors"],
  );
  assert.equal($("#target-label").value, "");
  view.press("BracketRight");
  assert.equal($("#target-label").value, "Grasper");
  assert.equal($("#status").textContent, "Target label: Grasper.");
  view.fromFrame("next-label");
  assert.equal($("#target-label").value, "Scissors");
  view.press("BracketRight");
  assert.equal($("#target-label").value, "Grasper");
  view.press("BracketLeft", { key: "{" });
  assert.equal($("#target-label").value, "Scissors");
  assert.equal($("#status").textContent, "Target label: Scissors.");
  // While a job runs the field is disabled, and so is the shortcut.
  $("#target-label").disabled = true;
  view.press("BracketLeft");
  assert.equal($("#target-label").value, "Scissors");
});

test("annotations are hidden and shown on the video without touching the draft", async () => {
  const view = await editor();
  const { $ } = view;
  // Before CVAT is ready there is nothing to hide.
  assert.equal($("#annotations-toggle").disabled, true);
  await view.tick();
  assert.equal($("#annotations-toggle").disabled, false);
  assert.deepEqual(view.calls, [["showAnnotations", true]]);
  $("#annotations-toggle").click = $("#annotations-toggle").onclick;
  view.press("KeyM");
  assert.equal($("#annotations-toggle").textContent, "Show annotations");
  assert.equal(
    $("#status").textContent,
    "Annotations are hidden on the video. The draft is unchanged.",
  );
  // CVAT is told again on every tick: it forgets when it reloads its page.
  await view.tick();
  assert.deepEqual(view.calls.slice(1), [
    ["showAnnotations", false],
    ["showAnnotations", false],
  ]);
  view.fromFrame("mask");
  assert.equal($("#annotations-toggle").textContent, "Hide annotations");
  assert.equal($("#status").textContent, "Annotations are shown again.");
  assert.deepEqual(view.calls.at(-1), ["showAnnotations", true]);
  // Nothing but the view was asked of CVAT.
  assert.ok(view.calls.every(([name]) => name === "showAnnotations"));
});

test("a model result is never put into a draft whose annotations are hidden", async () => {
  const view = await editor();
  const { $ } = view;
  await view.tick();
  $("#annotations-toggle").click = $("#annotations-toggle").onclick;
  view.press("KeyM");
  assert.equal($("#annotations-toggle").textContent, "Show annotations");
  view.calls.length = 0;
  await view.ask("Locate the grasper on this frame");
  assert.deepEqual(view.calls, [
    ["showAnnotations", true],
    ["apply", view.proposal, 101],
  ]);
  assert.equal($("#annotations-toggle").textContent, "Hide annotations");
});

test("an edit made while the annotations are hidden shows them again", async () => {
  const view = await editor();
  const { $ } = view;
  await view.tick();
  $("#annotations-toggle").click = $("#annotations-toggle").onclick;
  view.native.history = "2:0";
  await view.tick();
  view.press("KeyM");
  // Looking at other frames, selecting and saving are not edits.
  await view.tick();
  await view.tick();
  assert.equal($("#annotations-toggle").textContent, "Show annotations");
  // A shape drawn now, or a step undone, would not be seen.
  for (const history of ["3:0", "2:1"]) {
    view.native.history = history;
    view.calls.length = 0;
    await view.tick();
    assert.equal($("#annotations-toggle").textContent, "Hide annotations");
    assert.equal(
      $("#status").textContent,
      "The draft was edited, so its annotations are shown again.",
    );
    assert.deepEqual(view.calls, [
      ["showAnnotations", true],
      ["showAnnotations", true],
    ]);
    view.press("KeyM");
    await view.tick();
    assert.equal($("#annotations-toggle").textContent, "Show annotations");
  }
  // An edit while they are shown says nothing.
  view.press("KeyM");
  $("#status").textContent = "";
  view.native.history = "4:0";
  await view.tick();
  assert.equal($("#status").textContent, "");
});

// CVAT's page: the keys pressed there are seen by the module the server adds to it.
async function frame(sequences) {
  let listener;
  const sent = [];
  globalThis.window = {
    monaiVideo: sequences && { hostShortcuts: () => sequences },
    addEventListener(name, handler, capture) {
      assert.equal(name, "keydown");
      // Before CVAT's own handlers, which stop some keys.
      assert.equal(capture, true);
      listener = handler;
    },
    parent: { postMessage: (...message) => sent.push(message) },
  };
  globalThis.location = { origin: "http://workspace.test" };
  await import(`${statics}cvat-frame-keys.js?frame=${++page}`);
  const press = (code, more = {}) => {
    const event = chord(code, { stopped: 0, prevented: 0, ...more });
    event.preventDefault = () => (event.prevented += 1);
    event.stopImmediatePropagation = () => (event.stopped += 1);
    listener(event);
    return event;
  };
  return { press, sent };
}

test("a chord pressed inside CVAT is sent to the page around it, and to nobody else", async () => {
  const { press, sent } = await frame(CVAT_KEYS);
  for (const { code } of SHORTCUTS) {
    const event = press(code);
    // CVAT and the browser do not act on the key as well.
    assert.deepEqual([event.prevented, event.stopped], [1, 1], code);
  }
  assert.deepEqual(
    sent,
    SHORTCUTS.map(({ action }) => [
      { monailabelShortcut: action },
      // Never "*": only a page of this server is told.
      "http://workspace.test",
    ]),
  );
  // CVAT's own keys pass untouched.
  sent.length = 0;
  for (const event of [
    press("KeyN", { altKey: false }),
    press("KeyM", { shiftKey: false }),
    press("KeyS", { ctrlKey: true, altKey: false, shiftKey: false }),
    press("Space", { altKey: false, shiftKey: false }),
    press("KeyU", { repeat: true }),
  ])
    assert.deepEqual([event.prevented, event.stopped], [0, 0]);
  assert.deepEqual(sent, []);
});

test("CVAT keeps a chord that a person gave to one of its own shortcuts", async () => {
  const { press, sent } = await frame([...CVAT_KEYS, "shift+alt+m"]);
  const kept = press("KeyM");
  assert.deepEqual([kept.prevented, kept.stopped], [0, 0]);
  press("KeyU");
  assert.deepEqual(
    sent.map(([message]) => message.monailabelShortcut),
    ["update"],
  );
  // Before CVAT has loaded there is no key map to ask.
  const early = await frame(null);
  early.press("KeyP");
  assert.equal(early.sent.length, 1);
});

test("the bridge reads CVAT's key map as it is now, and only hides what is drawn", () => {
  const classes = new Set();
  let keyMap = {
    SWITCH_LABEL: { sequences: ["ctrl+1", "ctrl+2"] },
    NEXT_FRAME: { sequences: ["f"] },
    BROKEN: {},
  };
  let annotation = { annotations: { history: { undo: [], redo: [] } } };
  let ready;
  const window = {
    cvatUI: {
      registerComponent: (register) =>
        register({
          store: {
            subscribe: () => () => {},
            getState: () => ({ shortcuts: { keyMap }, annotation }),
          },
          dispatch: async () => {},
          actionCreators: {},
        }),
    },
  };
  runInNewContext(file("cvat-bridge.js"), {
    window,
    document: {
      addEventListener: (_, callback) => (ready = callback),
      documentElement: {
        classList: {
          toggle: (name, on) => (on ? classes.add(name) : classes.delete(name)),
        },
      },
    },
    crypto: {},
  });
  ready();
  const bridge = window.monaiVideo;
  assert.deepEqual([...bridge.hostShortcuts()], ["ctrl+1", "ctrl+2", "f"]);
  keyMap = { NEXT_FRAME: { sequences: ["alt+shift+u"] } };
  assert.deepEqual([...bridge.hostShortcuts()], ["alt+shift+u"]);
  keyMap = undefined;
  assert.deepEqual([...bridge.hostShortcuts()], []);
  // An edit, and an undo or redo of one, change what the history reads as.
  assert.equal(bridge.edits(), "0:0");
  annotation = {
    annotations: { history: { undo: [["Created objects", 0]], redo: [] } },
  };
  assert.equal(bridge.edits(), "1:0");
  annotation = {
    annotations: { history: { undo: [], redo: [["Created objects", 0]] } },
  };
  assert.equal(bridge.edits(), "0:1");
  annotation = { annotations: {} };
  assert.equal(bridge.edits(), "0:0");
  bridge.showAnnotations(false);
  assert.deepEqual([...classes], ["monailabel-annotations-hidden"]);
  bridge.showAnnotations(true);
  assert.deepEqual([...classes], []);
  // Finished shapes, their handles and their texts; never the frame or a shape being drawn.
  const css = file("cvat-native.css");
  const rule = css.slice(css.indexOf(".monailabel-annotations-hidden"));
  assert.match(
    rule.replace(/\s+/g, " "),
    /^\.monailabel-annotations-hidden #cvat_canvas_content \.cvat_canvas_shape, \.monailabel-annotations-hidden #cvat_canvas_content \[class\*="svg_select"\], \.monailabel-annotations-hidden #cvat_canvas_text_content \{ visibility: hidden !important; \}/,
  );
});
