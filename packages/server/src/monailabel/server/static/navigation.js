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

// Workspace sections have real URLs; API and viewer routes remain separate.
const paths = {
  overview: "/",
  work: "/work",
  agents: "/agents",
  datasets: "/datasets",
  models: "/models",
  review: "/reviews",
  activity: "/activity",
  team: "/team",
};

export function pageFromURL(url) {
  const path = url.pathname.replace(/\/$/, "") || "/";
  // Older OHIF sessions return to /?project=…&page=datasets (or review).
  const legacy = url.searchParams.get("page");
  if (path === "/" && Object.hasOwn(paths, legacy)) return legacy;
  return Object.keys(paths).find((page) => paths[page] === path) || "overview";
}

// What an address of the Agents page names: a run of New label such as "label-1", an
// agent such as "prepare", or one job such as "run-<job id>". Without it the page lists
// the runs and the agents.
export const agentFromURL = (url) => url.searchParams.get("agent");
// The tab of a run of New label that the address names.
export const tabFromURL = (url) => url.searchParams.get("tab");

// `agent` is what the Agents page shows and `tab` the tab of a run; no other page keeps
// either.
export function pageURL(page, current, projectId, agent = null, tab = null) {
  const url = new URL(current);
  url.pathname = paths[page];
  url.searchParams.delete("page");
  if (page === "agents" && agent) url.searchParams.set("agent", agent);
  else url.searchParams.delete("agent");
  if (page === "agents" && agent && tab) url.searchParams.set("tab", tab);
  else url.searchParams.delete("tab");
  // Keep explicit project links correct when the project changes. Ordinary
  // section URLs stay short; their project selection lives in session storage.
  if (url.searchParams.has("project")) {
    if (projectId) url.searchParams.set("project", projectId);
    else url.searchParams.delete("project");
  }
  return url;
}
