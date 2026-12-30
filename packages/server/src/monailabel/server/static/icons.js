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

// Small shared action icons. Text remains the primary label for consequential actions.
const paths = {
  plus: '<path d="M12 5v14M5 12h14"/>',
  edit: '<path d="m16 3 5 5-12 12-6 1 1-6Z M14 5l5 5"/>',
  trash: '<path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7"/>',
  upload: '<path d="M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6"/>',
  server:
    '<rect x="3" y="3" width="18" height="7" rx="2"/><rect x="3" y="14" width="18" height="7" rx="2"/><path d="M7 6.5h.01M7 17.5h.01M15 6.5h3M15 17.5h3"/>',
  library: '<path d="M3 3v18M8 3v18M13 3v18m4-18 4 17"/>',
  external: '<path d="M14 3h7v7m0-7L10 14M10 3H3v18h18v-7"/>',
  play: '<path d="m7 3 14 9-14 9Z"/>',
  key: '<circle cx="8" cy="8" r="5"/><path d="m12 12 9 9m-3-3 3-3m-6 0 3-3"/>',
  users:
    '<circle cx="9" cy="7" r="4"/><path d="M2 21v-3a7 7 0 0 1 14 0v3M17 3a4 4 0 0 1 0 8m2 4a5 5 0 0 1 3 4v2"/>',
  compare:
    '<path d="M12 3v18M3 8h6M15 8h6M3 16h6M15 16h6m-9-3 3 3-3 3m12-14-3 3 3 3"/>',
  search: '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>',
  scan: '<rect x="3" y="3" width="18" height="15" rx="4"/><circle cx="12" cy="10" r="4"/><path d="M9 14v7h6v-7M7 21h10"/>',
  magnet:
    '<path d="M5 15V9a7 7 0 0 1 14 0v6h-4V9a3 3 0 0 0-6 0v6ZM5 11h4m6 0h4M8 21h8M12 17v4"/>',
  segment:
    '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/><circle cx="12" cy="12" r="4"/><path d="M12 10v4m-2-2h4"/>',
  vision:
    '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
  network:
    '<circle cx="12" cy="4" r="2"/><circle cx="5" cy="12" r="2"/><circle cx="19" cy="12" r="2"/><circle cx="12" cy="20" r="2"/><path d="m10.5 5.5-4 5m7-5 4 5m-11 3 4 5m7-5-4 5M7 12h10"/>',
  conceal:
    '<path d="m3 3 18 18M9 5l3-.5c6 0 10 7.5 10 7.5l-3 4M5 7l-3 5s4 7 10 7l4-1M9 10a3 3 0 0 0 4 5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  check: '<path d="m4 12 5 5L20 6"/>',
  left: '<path d="m15 5-7 7 7 7"/>',
  right: '<path d="m9 5 7 7-7 7"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  logout: '<path d="M9 3H3v18h6m6-14 5 5-5 5M8 12h12"/>',
};
export const icon = (name) =>
  `<svg class="action-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${paths[name] || ""}</svg>`;
export const actionIcons = {
  project: "plus",
  model: "plus",
  user: "plus",
  member: "users",
  "rename-model": "edit",
  "rename-learner": "edit",
  "edit-project": "edit",
  "delete-model": "trash",
  "delete-learner": "trash",
  "delete-files": "trash",
  "delete-project": "trash",
  "agent-delete": "trash",
  "agent-resume": "play",
  dataset: "upload",
  "evaluation-import": "upload",
  dicom: "server",
  "dataset-template": "library",
  "work-ranked": "users",
  "agent-ranked": "segment",
  viewer: "external",
  ohif: "external",
  credential: "key",
  "start-training": "play",
  "evaluation-sets": "library",
  "evaluation-set-create": "plus",
};
export function actionLabel(text, name) {
  return name ? `${icon(name)}<span>${text}</span>` : text;
}
// Dialog confirmations keep their full action text; Cancel, Close and choices stay plain.
export function submitLabel(text) {
  const name = {
    "Import files": "upload",
    "Import samples": "upload",
    "Import selected": "upload",
    "Import all matches": "upload",
    Connect: "server",
    "Connect model": "plus",
    "Create project": "plus",
    "Create model": "plus",
    "Create user": "plus",
    "Rename model": "edit",
    "Delete model": "trash",
    "Delete project": "trash",
    "Delete files": "trash",
    "Start training": "play",
    "Compare models": "compare",
  }[text];
  return actionLabel(text, name);
}
export function paginationButton(direction, attributes) {
  const label = direction === "left" ? "Previous page" : "Next page";
  return `<button type="button" class="icon-control" aria-label="${label}" title="${label}" ${attributes}>${icon(direction)}</button>`;
}
export function staticIcons() {
  for (const [id, name] of [
    ["find-project", "search"],
    ["new-project", "plus"],
    ["edit-project", "edit"],
    ["delete-project", "trash"],
    ["logout", "logout"],
    ["new-conversation", "plus"],
  ]) {
    const node = document.getElementById(id);
    if (node) node.innerHTML = actionLabel(node.textContent.trim(), name);
  }
  const close = document.getElementById("close-dialog");
  if (close) {
    close.innerHTML = icon("close");
    close.title = "Close dialog";
  }
}
