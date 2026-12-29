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

import { icon } from "./icons.js";
import {
  agentLink,
  annotationGuide,
  button,
  escapeHTML as esc,
  jobFinished,
  jobName,
} from "./ui.js";
import { generatedMasks } from "./agents.js";
import { projectAgents, runningRows } from "./agent-page.js";
import { runState } from "./agent-parts.js";
import { agentEntry } from "./label-agent.js";
import { labelsCard } from "./project-labels.js";

const page = (name, text, attr = "", style = "primary") =>
  `<button class="${style}" data-page="${name}" ${attr}>${text}</button>`;
const next = (stage, title, body, actions) =>
  `<div class="next-step"><span class="eyebrow">${stage}</span><h2>${title}</h2><p>${body}</p><div class="toolbar">${actions}</div></div>`;
const option = (symbol, title, description, link) =>
  `<div class="agent-option"><span class="agent-icon">${icon(symbol)}</span><div><h3>${title}</h3><p>${description}</p></div>${link}</div>`;
const plural = (n, s) => `${n} ${s}${n === 1 ? "" : "s"}`;

// An account with no role in any project sees no project. Say how it gets one.
const JOINING =
  '<p class="muted joining">Expecting to work in someone else’s project? Ask its manager or an administrator to give you a role. The project then appears in the project menu.</p>';

function onboarding(state) {
  // The server refuses project creation for this account, so do not offer it.
  if (!state.project && state.user?.can_create_projects === false)
    return `<section class="card">${next("MONAI Label", "Ask an administrator for a project", "On this server an administrator creates projects. Ask one to create your project and give you a role in it; it then appears in the project menu.", "")}</section>`;
  if (!state.project)
    return `<section class="card first-project">${next("MONAI Label", "Start an annotation project", "Name your project, then add data from local files, a DICOM archive or a sample dataset. Labels are named later, where masks are made.", button("Create project", "project", "", "primary"))}
    ${option("library", "Sample datasets", "No data of your own at hand? A new project can import a public collection, with its labels, under Datasets.", "")}${state.user?.is_admin ? "" : JOINING}</section>`;
  if (!state.roles.includes("manager"))
    return `<section class="card">${next("Project setup", "Waiting for samples", "Your project manager can import the first samples. Project instructions will appear here when available.", page("team", "View team"))}</section>`;
  return `<section class="card first-project">${next("Project setup", "Add your first samples", "Use the same project for annotation, independent review and model training.", button("Import files", "dataset", "", "primary") + button("Import video", "video-import"))}
  ${option("server", "DICOM archive", "Find supported series and shortlist one scan per patient.", button("Find series", "agent-acquire"))}
  ${option("library", "Sample datasets", "Choose a collection and the labels to import with it.", button("Sample datasets", "dataset-template"))}</section>`;
}

function priority(state, count, groups) {
  const manager = state.roles.includes("manager"),
    edit = manager || state.roles.includes("annotator"),
    review = manager || state.roles.includes("reviewer");
  const [accepted, pending, changes, unsubmitted] = groups;
  const drafts = state.drafts.filter(
    (d) =>
      !d.prepared &&
      state.assets.some(
        (a) => a.id === d.asset_id && a.revision === d.base_revision,
      ),
  );
  if (drafts.length)
    return next(
      "My work",
      "Continue editing",
      `You have ${plural(drafts.length, "saved edit")} on current revisions. Restore your edits in the viewer before submitting.`,
      page("work", "Resume work"),
    );
  if (count)
    return next(
      "My work",
      `${plural(count, "assignment")} ready`,
      "Open your next case or choose from the queue.",
      button("Open next", "work-next", "", "primary") +
        page("work", "My Work", "", "secondary"),
    );
  if (edit && changes)
    return next(
      "Annotation",
      "Resolve requested changes",
      "Read the reviewer’s comments and update the requested labels.",
      page("review", "See changes", 'data-review-filter="changes_requested"'),
    );
  const generated = generatedMasks(state);
  if (generated.length)
    return next(
      "My work",
      `${plural(generated.length, "generated mask")} ready`,
      "Inspect the masks or send them to your team for review.",
      page("work", "Open generated masks"),
    );
  if (review && pending)
    return next(
      "Review",
      `Review ${plural(pending, "submission")}`,
      "Check which labels are covered and inspect the mask before recording a decision.",
      page("review", "Open review queue", 'data-review-filter="pending"'),
    );
  if (edit && unsubmitted)
    return next(
      "Annotation",
      accepted ? "Continue annotating" : "Start annotating",
      "Open a sample in its viewer, check the labels and submit the mask for review.",
      page("datasets", "Choose a sample", 'data-filter="unannotated"'),
    );
  if (accepted && !(pending + changes + unsubmitted))
    return next(
      "Export",
      "All samples accepted",
      "Export the reviewed labels or use accepted samples to train and evaluate a model.",
      button("Check release", "reviewed-export", "", "primary") +
        (manager ? page("models", "Models", "", "secondary") : ""),
    );
  return next(
    "My work",
    "No tasks waiting",
    "Browse project samples or check your assignments.",
    page("work", "My Work"),
  );
}

function coverage(groups, total) {
  const status = [
    ["accepted", "Accepted"],
    ["pending", "Pending review"],
    ["changes_requested", "Needs changes"],
    ["unannotated", "Not submitted"],
  ];
  return `<div class="home-coverage"><div class="section-heading"><h2>Annotation progress</h2>${page("datasets", plural(total, "sample"), "", "stat")}</div>
  <div class="coverage-summary"><strong>${Math.floor((100 * groups[0]) / total)}%</strong> accepted</div>
  <svg class="work-meter" aria-hidden="true" viewBox="0 0 ${total} 1" preserveAspectRatio="none">${groups.map((n, i) => `<rect x="${groups.slice(0, i).reduce((a, b) => a + b, 0)}" width="${n}" height="1"/>`).join("")}</svg>
  <div class="work-legend">${status.map(([filter, label], i) => page(i === 3 ? "datasets" : "review", `<span>${label}</span><strong>${groups[i]}</strong>`, `data-${i === 3 ? "" : "review-"}filter="${filter}"`, i === 3 ? "legend-link" : "stat")).join("")}</div></div>`;
}

// The project's agents in short: those that can be used here, in the order of the Agents
// page, each with the button that opens its preview. A name opens the Agents page on
// that agent, which shows where it stands and its runs. New label is one entry, with a
// line for each label it was started for.
function recommendations(state, accepted) {
  const agents = projectAgents(state, accepted);
  // The runs that are under way, as the Agents page shows them, in short.
  const rows = runningRows(state, agents, true);
  // A label with a row above is not said again under New label.
  const ended = (state.labelAgents || []).filter(
    (item) => runState(item).tone === "done",
  );
  const actions = agents
    .map((agent) =>
      agent.key === "label"
        ? agentEntry(state, ended)
        : agent.label || agent.reason
          ? ""
          : option(
              agent.icon,
              agentLink(agent.key, agent.title),
              esc(agent.description),
              button(agent.action[0], agent.action[1]),
            ),
    )
    .filter(Boolean);
  return actions.length || rows.length
    ? `<section class="card agent-list"><div class="section-heading"><h2>Project agents</h2><button type="button" class="link-button" data-page="agents">All agents</button></div>${rows.length ? `<ul class="run-rows compact" aria-label="Running now">${rows.join("")}</ul>` : ""}${actions.join("")}</section>`
    : "";
}

export function home(
  state,
  all,
  count,
  groups,
  hasMasks = false,
  reports = "",
) {
  const project = state.project;
  const protocol = annotationGuide(project);
  // A project can have labels before it has samples, for example one made through the API.
  if (!all.length)
    return onboarding(state) + (project ? labelsCard(state) : "") + protocol;
  const manager = state.roles.includes("manager");
  const running = state.jobs.filter((j) => !jobFinished(j));
  const active = running.length
    ? `<div class="running-summary" role="status">${icon("clock")}<span>${esc(jobName(running.at(-1).kind))} in progress${running.length > 1 ? ` · ${running.length - 1} more` : ""}</span>${page("activity", "View activity", "", "link-button")}</div>`
    : "";
  return `<div class="work-summary">
    ${active}
    <section class="home-focus card">${priority(state, count, groups)}${coverage(groups, all.length)}</section>
    ${labelsCard(state)}
    ${protocol}
    ${recommendations(state, groups[0])}
    ${hasMasks || manager || reports.trim() ? `<section class="card reports"><div class="section-heading"><h2>Project tools</h2><div class="toolbar">${groups[0] && groups[0] < all.length ? button("Check release", "reviewed-export") : ""}${manager ? button("Import files", "dataset") : ""}${hasMasks ? button("Check masks", "quality-all") : ""}${manager && hasMasks ? button("Correction analytics", "work-corrections") : ""}</div></div>${reports}</section>` : ""}
  </div>`;
}
