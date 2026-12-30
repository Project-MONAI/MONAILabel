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

import {
  trainingSamples,
  bindTrainingSamples,
  trainingSampleRequest,
} from "./training-samples.js";
import { importFiles, showDatasets } from "./dataset-import.js";
import { randomId } from "./random-id.js";
import {
  labelChanges,
  labelDialog,
  saveLabel,
} from "./project-labels.js";
import { videoAction } from "./videos.js";
import {
  reserveViewerTab,
  openPreparedViewer,
  closePendingViewer,
  desktopTarget,
  viewerMode,
} from "./viewer-launch.js";
import { trainingResults } from "./training-results.js";
import { chatContent } from "./chat-content.js";
import { bindAssistantResize } from "./assistant-resize.js";
("use strict");
import { icon, actionLabel, submitLabel, staticIcons } from "./icons.js";
import { evaluationSetAction } from "./evaluation-sets.js";
import {
  trainingEvaluation,
  trainingEvaluationRequest,
  showModelSplit,
} from "./training-evaluation.js";
import { ownSubmission, reviewAction } from "./review-controls.js";
import {
  pendingReviews,
  reviewIndex,
  reviewItems,
  reviewStatus,
} from "./review-items.js";
import { inspectReview } from "./review-inspection.js";
import { bindEvaluation, learningAction } from "./learning-controls.js";
import { voiceInput } from "./voice-input.js";
import {
  trainingSettings,
  trainingOverrides,
  bindTrainingSettings,
} from "./training-settings.js";
import { modelAction } from "./model-actions.js";
import { setupModel } from "./model-setup.js";
import { importHostedModel } from "./model-import.js";
import { deleteProject, deleteFiles } from "./deletion.js";
import {
  accountChanged,
  agentOutcome,
  annotationGuide,
  assistantModel,
  badge,
  batchSegmented,
  batchStopped,
  begin,
  button,
  checkNotice,
  counted,
  datasetImported,
  deletedProject,
  detailsState,
  editing,
  errorDetail,
  escapeHTML,
  groupName,
  jobName,
  labelDot,
  labelOption,
  labelTag,
  pollJob,
  ranElsewhere,
  responseJSON,
  selectColors,
} from "./ui.js";
import {
  exportDataset,
  exportProgress,
  reviewedExport,
} from "./dataset-export.js";
import {
  datasets,
  samples,
  sampleType,
  sampleDimensions,
  sampleUse,
  reviewQueue,
  activity,
  team,
  visibleAssets,
  visibleReviews,
  pageSlice,
  SLIDE_WORK,
  submitted,
  wholeImageWork,
} from "./workspace-lists.js";
import { modelLibrary, modelPicker } from "./model-library.js";
import { filterLabels, modelFamily, modelWindow } from "./model-window.js";
import { structurePicker } from "./structure-picker.js";
import { importDatasetTemplate } from "./dataset-templates.js";
import { openDicomImport } from "./dicom-import.js";
import { bindReadiness } from "./readiness.js";
import { dashboard, myWork, workAction } from "./work.js";
import { agentAction, agentResults, generatedMasks } from "./agents.js";
import {
  agentFromURL,
  pageFromURL,
  pageURL,
  tabFromURL,
} from "./navigation.js";
import {
  agentDetail,
  agentsHeading,
  agentsPage,
  runCount,
} from "./agent-page.js";
import {
  accountAction,
  PASSWORD_HINT,
  PASSWORD_RULE,
  ssoProblem,
  USERNAME_HINT,
  USERNAME_RULE,
} from "./accounts.js";
import { workerAction } from "./workers.js";
// A small server-backed console: no build step, UI framework, or client-side secrets.
const $ = (selector) => document.querySelector(selector);
const desktopLaunchTarget = desktopTarget();
const workspaceId = randomId();
let viewerReturns = null;
try {
  if ("BroadcastChannel" in window)
    viewerReturns = new BroadcastChannel("monailabel-workspace-" + workspaceId);
} catch {
  // The viewer can return in its own tab when browser storage is restricted.
}
const voice = voiceInput(
  $("#chat-input"),
  $("#dictate"),
  $("#voice-status"),
  $("#read-replies"),
);

const state = {
  assignments: [],
  drafts: [],
  pairs: [],
  pins: [],
  labelAgents: [],
  labelUse: [],
  user: null,
  projects: [],
  project: null,
  assets: [],
  videos: [],
  videoCapabilities: {},
  dicomSeries: [],
  models: [],
  learners: [],
  recipes: [],
  jobs: [],
  ...reviewIndex(),
  evaluations: [],
  evaluationReadings: [],
  evaluationSets: [],
  evaluationVersions: [],
  selectedReviews: new Set(),
  selectedMasks: new Set(),
  credentials: [],
  roles: [],
  cancellableAnnotationJobs: [],
  ownSubmissions: new Set(),
  page: pageFromURL(new URL(location.href)),
  // The agent that the Agents page shows, as its address names it, and what the page
  // read for it beside the project's data.
  agent: agentFromURL(new URL(location.href)),
  agentTab: tabFromURL(new URL(location.href)),
  agentDetail: null,
  agentCaseFilter: "all",
  context: {},
  setup: false,
  conversations: new Map(),
  chatBusy: false,
  coordinator: null,
  reviewFilter: "pending",
  selectedFiles: new Set(),
  members: [],
  accounts: [],
  pages: { datasets: 1, review: 1, activity: 1 },
  searches: { datasets: "", review: "", activity: "", models: "" },
  modelLocation: "all",
  datasetFilter: "shared",
  activityFilter: "all",
  modelsTab: "annotation",
  // The version that each trained model's card shows: the newest until one is chosen.
  modelVersions: {},
};
const titles = {
  overview: "Overview",
  work: "My Work",
  agents: "Agents",
  datasets: "Datasets",
  models: "Models",
  review: "Reviews",
  activity: "Activity",
  team: "Team & roles",
};
let replaceNavigation = true;
// The markup last written to #content, and the project data behind it.
let rendered = null;
let renderedScope = "";
// The model whose window is open, by its key, and the window as it was last drawn. The
// model whose card opened the dialog is kept until the dialog closes, through a form
// that an action of the window opened in its place.
let windowKey = null;
let windowDrawn = null;
let windowOpener = null;
let projectData = "";
const running = new Set();
const canManage = () => state.roles.includes("manager");
// A server can keep project creation to administrators. It refuses the request
// either way; this only stops the page offering what the account cannot do.
const canCreateProjects = () => state.user?.can_create_projects !== false;
const selectedAsset = () =>
  state.assets.find((a) => a.id === state.context.asset_id);
const latestDecision = (a) => state.decisionsByAnnotation.get(a.annotation_id);
const statusOf = (a) => reviewStatus(state, a, latestDecision);

async function api(path, method = "GET", body, headers = {}) {
  const binary = body instanceof Blob;
  const user = state.user?.id;
  const options = {
    method,
    headers: {
      ...(user ? { "X-Workspace-User": user } : {}),
      ...(body
        ? {
            "Content-Type": binary
              ? "application/octet-stream"
              : "application/json",
          }
        : {}),
      ...headers,
    },
    body: binary ? body : body ? JSON.stringify(body) : undefined,
  };
  let response;
  for (let attempt = 0; ; attempt++) {
    try {
      response = await fetch(`/api${path}`, options);
      break;
    } catch {
      // A connection can reset during a project refresh. Never replay a write.
      if (method === "GET" && attempt === 0) {
        await new Promise((resolve) => setTimeout(resolve, 100));
        if (state.user?.id === user) continue;
      }
      throw new Error(
        "Cannot reach the server. Check your connection and retry.",
      );
    }
  }
  if (
    response.ok &&
    response.headers.get("Content-Type")?.startsWith("application/octet-stream")
  )
    return response.blob();
  const result = await responseJSON(response);
  if (!response.ok) {
    if (
      state.user &&
      (response.status === 401 ||
        accountChanged(response.status, result?.detail) ||
        ([403, 404].includes(response.status) &&
          path === `/projects/${state.project?.id}/changes`))
    ) {
      // Discard dialogs, chat and in-flight requests from the old session or
      // account. Viewer tabs own their drafts and are independent of this page.
      state.user = null;
      $("#dialog").close();
      $("#workspace").classList.add("hidden");
      sessionStorage.removeItem("project");
      location.replace(location.pathname);
    }
    throw Object.assign(new Error(errorDetail(result, response.status)), {
      status: response.status,
    });
  }
  return result;
}

// Job outcomes name the page that shows them: the assistant may be hidden.
function notice(message, page = "") {
  const node = $("#notice");
  node.textContent = message;
  if (message && page && state.page !== page) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "link-button";
    b.dataset.page = page;
    b.textContent = `Open ${titles[page]}`;
    node.append(" ", b);
  }
  node.classList.toggle("hidden", !message);
}
// Only assistant replies are Markdown. Lines composed here can contain file,
// model and case names, which stay literal text.
function message(text, role = "assistant", action = null, markdown = false) {
  const div = document.createElement("div");
  div.className = `message ${role}-message`;
  div.append(chatContent(text, !markdown));
  if (action) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = action.text;
    b.addEventListener("click", () => {
      b.disabled = true;
      action.run();
    });
    div.append(b);
  }
  $("#messages").append(div);
  if (role === "assistant") voice.speak(text);
  div.scrollIntoView({ block: "nearest" });
  return div;
}
function showAuth() {
  state.user = null;
  $("#workspace").classList.add("hidden");
  $("#auth").classList.remove("hidden");
  document.title = state.setup
    ? "Server setup · MONAI Label"
    : "Sign in · MONAI Label";
  $("#auth-title").textContent = state.setup ? "Set up MONAI Label" : "Sign in";
  // The first administrator always has a password, so setup offers no single sign-on.
  const sso = state.setup ? "" : state.sso;
  $("#sso-sign-in").classList.toggle("hidden", !sso);
  $("#sso-button").textContent = sso ? `Sign in with ${sso}` : "";
  $("#auth-note").textContent = state.setup
    ? "This server has no accounts yet. If you already have one, check that you opened the right server."
    : sso
      ? `Sign in with ${sso}, or with the username and password of an account on this server.`
      : "Use your account on this server to access your annotation workspace.";
  $("#login-button").textContent = state.setup
    ? "Create administrator account"
    : "Sign in";
  $("#password-hint").classList.toggle("hidden", !state.setup);
  $("#password").autocomplete = state.setup
    ? "new-password"
    : "current-password";
  $("#password").minLength = state.setup ? 12 : 0;
  setPasswordVisible(false);
}
function setPasswordVisible(visible) {
  const toggle = $("#reveal-password");
  $("#password").type = visible ? "text" : "password";
  toggle.title = visible ? "Hide password" : "Show password";
  toggle.setAttribute("aria-label", toggle.title);
  toggle.innerHTML = icon(visible ? "conceal" : "vision");
}
$("#reveal-password").addEventListener("click", () =>
  setPasswordVisible($("#password").type === "password"),
);
async function start() {
  try {
    const status = await api("/auth/status");
    state.setup = status.setup_required;
    // Present only when the server offers single sign-on: the provider's display name.
    state.sso = typeof status.sso === "string" ? status.sso : "";
  } catch {
    $("#connection").classList.remove("hidden");
    $("#connection p").textContent =
      "Could not connect to MONAI Label. Check the server address and your connection.";
    return;
  }
  $("#connection").classList.add("hidden");
  // A refused single sign-on returns here with a code. Show its message once.
  const problem = ssoProblem(location.search);
  if (problem) {
    const address = new URL(location.href);
    address.searchParams.delete("sso");
    history.replaceState(history.state, "", address);
    $("#auth-error").textContent = problem;
  }
  if (state.setup) return showAuth();
  try {
    state.user = await api("/auth/me");
  } catch {
    return showAuth();
  }
  $("#auth").classList.add("hidden");
  $("#workspace").classList.remove("hidden");
  $("#identity").textContent = state.user.username;
  $("#account-initial").textContent =
    Array.from(state.user.username)[0]?.toUpperCase() || "";
  // A single sign-on account has no password on this server.
  $("#account").title =
    `${state.user.username} · ` +
    (state.user.has_password === false
      ? "Account and sessions"
      : "Account and password");
  $("#account-role").textContent = state.user.is_admin
    ? "Administrator · Account"
    : "Account";
  $("#new-project").classList.toggle("hidden", !canCreateProjects());
  const destination = new URLSearchParams(location.search);
  await loadProjects(
    destination.get("project") || sessionStorage.getItem("project"),
  );
  if (["datasets", "review", "work"].includes(destination.get("page")))
    await returnToWorkList(destination.get("project"), destination.get("page"));
}
async function returnToWorkList(projectId, page) {
  if ($("#dialog").open)
    throw new Error("An unfinished form is open in this workspace.");
  if (!state.user || !["datasets", "review", "work"].includes(page))
    throw new Error("Sign in to return to your project.");
  if (state.project?.id !== projectId) await loadProjects(projectId);
  if (state.project?.id !== projectId)
    throw new Error("This project is no longer available.");
  state.page = page;
  state.reviewFilter = "pending";
  state.datasetFilter = "shared";
  if (page !== "work") {
    state.searches[page] = "";
    state.pages[page] = 1;
  }
  delete state.context.asset_id;
  await refresh();
  notice(
    page === "work"
      ? "My Work is up to date."
      : page === "review"
        ? "Review saved. Choose the next pending case."
        : "Annotation submitted for review. Choose your next sample.",
  );
}
if (viewerReturns)
  viewerReturns.onmessage = async ({ data }) => {
    if (
      data?.type !== "return" ||
      typeof data.projectId !== "string" ||
      typeof data.requestId !== "string"
    )
      return;
    try {
      await returnToWorkList(data.projectId, data.page);
      window.focus();
      viewerReturns.postMessage({
        type: "returned",
        requestId: data.requestId,
      });
    } catch {
      viewerReturns.postMessage({
        type: "unavailable",
        requestId: data.requestId,
      });
    }
  };
async function loadProjects(id) {
  state.projects = await api("/projects");
  $("#find-project").hidden = state.projects.length < 2;
  $("#project-select").innerHTML =
    '<option value="">Select a project</option>' +
    state.projects
      .map((p) => `<option value="${p.id}">${escapeHTML(p.name)}</option>`)
      .join("");
  await selectProject(
    state.projects.some((p) => p.id === id) ? id : state.projects[0]?.id,
  );
}
async function selectProject(id) {
  voice.cancel();
  // A notice is about the project it was shown in.
  if ((state.project?.id ?? null) !== (id ?? null)) notice("");
  state.project = state.projects.find((p) => p.id === id) ?? null;
  state.changeVersion = null;
  state.context = {};
  state.selectedFiles.clear();
  state.selectedMasks.clear();
  state.pages = { datasets: 1, review: 1, activity: 1 };
  state.searches = { datasets: "", review: "", activity: "", models: "" };
  state.modelLocation = "all";
  state.evaluations = [];
  state.missingReadings = false;
  state.evaluationReadings = [];
  state.evaluationSets = [];
  state.modelSplits = [];
  state.evaluationVersions = [];
  state.selectedReviews.clear();
  state.reviewFilter = "pending";
  state.activityFilter = "all";
  state.datasetFilter = "shared";
  state.members = [];
  state.assets = [];
  state.videos = [];
  state.dicomSeries = [];
  state.models = [];
  state.learners = [];
  state.recipes = [];
  state.jobs = [];
  Object.assign(state, reviewIndex());
  state.credentials = [];
  state.roles = [];
  state.cancellableAnnotationJobs = [];
  state.ownSubmissions = new Set();
  state.assignments = [];
  state.drafts = [];
  state.pairs = [];
  state.pins = [];
  state.labelAgents = [];
  state.labelUse = [];
  state.modelVersions = {};
  state.agentDetail = null;
  $("#project-select").value = state.project?.id ?? "";
  sessionStorage.setItem("project", state.project?.id ?? "");
  try {
    await refresh();
  } catch (error) {
    // Do not leave the previous project's page under the new selection.
    rendered = null;
    projectCrumb();
    $("#content").innerHTML =
      `<div class="empty">${icon("layers")}<h2>This project could not be loaded</h2><p>${escapeHTML(error.message)} Choose Refresh to try again.</p></div>`;
    throw error;
  }
}
function assistantAvailable() {
  return state.coordinator?.state === "ready";
}
function renderSuggestions() {
  const list = $(".welcome-message .suggestions");
  if (!list) return;
  // A member is offered the question about the work their role gives them.
  const mode = !state.project
    ? "workspace"
    : canManage()
      ? "manager"
      : state.roles.includes("reviewer")
        ? "reviewer"
        : "annotator";
  if (list.dataset.mode === mode) return;
  list.dataset.mode = mode;
  const prompts =
    mode === "workspace"
      ? [
          ...(canCreateProjects() ? ["Create a project"] : []),
          "List projects",
          "How do I get started?",
        ]
      : [
          "List models",
          "Show annotation progress",
          mode === "manager"
            ? "Import a dataset"
            : mode === "reviewer"
              ? "How do I review an annotation?"
              : "How do I annotate a sample?",
        ];
  list.replaceChildren(
    ...prompts.map((prompt) => {
      const suggestion = document.createElement("button");
      suggestion.dataset.prompt = suggestion.textContent = prompt;
      return suggestion;
    }),
  );
  updateSendButton();
}
function updateSendButton() {
  $("#assistant-working").classList.toggle("hidden", !state.chatBusy);
  for (const suggestion of document.querySelectorAll(".suggestions button")) {
    suggestion.disabled = state.chatBusy || !assistantAvailable();
  }
  $('#chat-form [type="submit"]').disabled =
    state.chatBusy || !assistantAvailable();
}
async function refreshAssistant() {
  const coordinator = await api("/assistant/status");
  state.coordinator = coordinator;
  $(".chat-footnote").textContent = assistantAvailable()
    ? `Assistant ${coordinator.state}`
    : coordinator.message;
  $(".chat-footnote").classList.toggle("ready", assistantAvailable());
  $(".chat-footnote").title = `${coordinator.model} · ${coordinator.message}`;
  const model = assistantModel(coordinator);
  $("#assistant-model").textContent = model && `Model: ${model}`;
  $("#assistant-model").title = coordinator.model || "";
  updateSendButton();
}
async function refresh({ automatic = false } = {}) {
  await refreshAssistant();
  if (state.project) {
    const prefix = `/projects/${state.project.id}`;
    // Read the counter first: a concurrent write will trigger another refresh.
    const change = await api(`${prefix}/changes`);
    const [
      project,
      assets,
      models,
      jobs,
      decisions,
      permissions,
      learners,
      recipes,
      dicomSeries,
      evaluations,
      evaluationSets,
      modelSplits,
      evaluationVersions,
      videos,
      videoCapabilities,
      reviewUnits,
      assignments,
      drafts,
      pairs,
      pins,
      labelAgents,
      labelUse,
      evaluationReadings,
    ] = await Promise.all([
      api(prefix),
      api(`${prefix}/assets`),
      api(`${prefix}/models`),
      api(`${prefix}/jobs`),
      api(`${prefix}/decisions`),
      api(`${prefix}/permissions`),
      api(`${prefix}/learners`),
      api(`${prefix}/recipes`),
      api(`${prefix}/dicom-series`),
      api(`${prefix}/evaluations`),
      api(`${prefix}/evaluation-sets`),
      api(`${prefix}/model-splits`),
      api(`${prefix}/evaluation-set-versions`),
      api(`${prefix}/videos`),
      api(`${prefix}/video-capabilities`),
      api(`${prefix}/review-units`),
      api(`${prefix}/assignments`),
      api(`${prefix}/drafts`),
      api(`${prefix}/pairs`),
      api(`${prefix}/pins`),
      // Where New label stands with each label it was started for, for everyone who
      // works in the project. A failed read costs My Work and the overview that part.
      api(`${prefix}/label-agents`).catch(() => []),
      // How many cases have a mask of each label. A failed read costs the overview's
      // list of labels its counts.
      api(`${prefix}/label-use`).catch(() => []),
      // Each evaluation's Dice as it counts: a model is not scored on a case whose
      // scored mask began as its own. Never substitute unadjusted scores.
      api(`${prefix}/evaluation-readings`).catch(() => []),
    ]);
    const [credentials, members, agents] = permissions.roles.includes("manager")
      ? await Promise.all([
          api(`${prefix}/credentials`),
          api(`${prefix}/members`),
          api(`${prefix}/agents`),
        ])
      : [
          [],
          [],
          permissions.roles.includes("annotator")
            ? await api(`${prefix}/agents`)
            : null,
        ];
    if (state.project?.id !== project.id) return;
    if (automatic && workspaceEditing()) return;
    if (state.changeVersion !== null && state.changeVersion > change.version)
      return;
    // Job progress bumps the change counter every few seconds. Checks that
    // depend only on project data are keyed by this value instead.
    const data = JSON.stringify([
      project.labels,
      credentials,
      assets,
      models,
      decisions,
      evaluationSets,
      evaluationVersions,
      modelSplits,
      videos,
      reviewUnits,
    ]);
    if (data !== projectData) {
      projectData = data;
      state.dataVersion = (state.dataVersion || 0) + 1;
    }
    state.projects = state.projects.map((item) =>
      item.id === project.id ? project : item,
    );
    const option = Array.from($("#project-select").options).find(
      (item) => item.value === project.id,
    );
    if (option) option.textContent = project.name;
    const read = new Set(evaluationReadings.map((r) => r.evaluation_id));
    const assessed = evaluations.filter((e) => read.has(e.id));
    Object.assign(state, {
      project,
      assets,
      models,
      jobs,
      ...reviewIndex(reviewUnits, decisions),
      credentials,
      members,
      agents,
      roles: permissions.roles,
      cancellableAnnotationJobs: permissions.cancellable_annotation_jobs,
      ownSubmissions: new Set(permissions.own_submissions || []),
      changeVersion: change.version,
      evaluations: assessed,
      missingReadings: assessed.length < evaluations.length,
      evaluationReadings,
      evaluationSets,
      modelSplits,
      evaluationVersions,
      learners,
      recipes,
      dicomSeries,
      videos,
      videoCapabilities,
      assignments,
      drafts,
      pairs,
      pins,
      labelUse,
      labelAgents,
    });
  }
  // Accounts are not project records. A failed read keeps the previous list
  // and must not block the project page.
  if (state.page === "team" && state.user?.is_admin)
    state.accounts = await api("/auth/users").catch(() => state.accounts);
  if (state.page === "team" && state.user?.is_admin)
    state.workers = await api("/worker-tokens").catch(() => state.workers);
  // The Agents page shows more of the chosen agent than the project's data holds.
  if (state.page === "agents" && state.project)
    state.agentDetail = await agentDetail(state, api).catch(() => null);
  render();
}
// The change counter covers what the Agents page shows of its chosen agent, so a
// refresh reads it. Opening the page or choosing another agent reads it at once.
async function loadAgent() {
  if (state.page !== "agents" || !state.project) return;
  const project = state.project.id,
    agent = state.agent;
  const detail = await agentDetail(state, api).catch(() => null);
  if (
    state.page !== "agents" ||
    state.project?.id !== project ||
    state.agent !== agent
  )
    return;
  state.agentDetail = detail;
  render();
}
// The two switches of a label on the Agents page save at once, as in the dialog.
async function labelSwitch(input) {
  const detail = state.agentDetail;
  try {
    if (!detail?.status)
      throw new Error("Wait until the page has read where the label stands.");
    await api(
      `/projects/${state.project.id}/labels/${Number(detail.key.slice(6))}/agent/settings`,
      "PUT",
      {
        base_version: detail.status.settings.version,
        [input.name]: input.checked,
      },
    );
  } finally {
    // A switch shows what is saved, not what was tried.
    rendered = null;
    await refresh().catch(() => {});
  }
}
// The line above a page's title. The project's menu in the sidebar names the project, so
// the line repeats the name only where the sidebar is folded away.
function projectCrumb() {
  $("#breadcrumb").textContent = state.project?.name ?? "Workspace";
  $("#breadcrumb").classList.add("project-only");
}
function render() {
  $("#project-select").title = state.project?.name || "Select a project";
  // Data refreshes keep the URL; section changes add one browser history entry.
  const destination = pageURL(
    state.page,
    location.href,
    state.project?.id,
    state.agent,
    state.agentTab,
  );
  if (destination.href !== location.href)
    history[replaceNavigation ? "replaceState" : "pushState"](
      null,
      "",
      destination,
    );
  replaceNavigation = false;
  document.title = `${titles[state.page]} · MONAI Label`;
  const existing = new Set(samples(state).map((a) => a.id));
  state.selectedFiles = new Set(
    [...state.selectedFiles].filter((id) => existing.has(id)),
  );
  if (state.selectedMasks.size) {
    const eligible = new Set(
      generatedMasks(state)
        .filter((m) => !m.edited)
        .map((m) => m.check.proposal_id),
    );
    for (const id of state.selectedMasks)
      if (!eligible.has(id)) state.selectedMasks.delete(id);
  }
  if (state.selectedReviews.size) {
    // A revision the account submitted itself cannot be selected for a decision
    // where the project requires a different reviewer.
    const submitted = new Set(
      reviewItems(state)
        .filter((a) => !ownSubmission(state, a))
        .map((a) => a.annotation_id),
    );
    for (const id of state.selectedReviews)
      if (!submitted.has(id)) state.selectedReviews.delete(id);
  }
  if (!state.selectedFiles.size && state.datasetFilter === "selected")
    state.datasetFilter = "all";
  if (!state.selectedReviews.size && state.reviewFilter === "selected")
    state.reviewFilter = "all";
  for (const id of ["edit-project", "delete-project"])
    $(`#${id}`).classList.toggle("hidden", !state.project || !canManage());
  // A run or an agent that the Agents page shows is the page's title, under the way
  // back to the list.
  const heading =
    state.page === "agents" && state.project ? agentsHeading(state) : null;
  // A run carries its label's colour and how it stands on the line of its title.
  if (heading?.html) $("#page-title").innerHTML = heading.html;
  else $("#page-title").textContent = heading?.title || titles[state.page];
  $("#page-title").classList.toggle("with-state", Boolean(heading?.html));
  if (heading?.crumb) $("#breadcrumb").innerHTML = heading.crumb;
  else projectCrumb();
  if (heading?.crumb) $("#breadcrumb").classList.remove("project-only");
  renderSuggestions();
  $("#chat-context").textContent = state.project
    ? `${state.project.name}${selectedAsset() ? ` / ${selectedAsset().name}` : ""}`
    : "No project selected";
  $("#chat-context").title = $("#chat-context").textContent;
  $("#asset-count").textContent =
    state.assets.length + state.videos.length || "";
  const pending = pendingReviews(state, statusOf);
  $("#review-count").textContent = pending.length || "";
  // The runs that are not finished, whoever they wait for.
  $("#agents-count").textContent =
    (state.project && runCount(state).runs) || "";
  document.querySelectorAll("nav button").forEach((b) => {
    const active = b.dataset.page === state.page;
    b.classList.toggle("active", active);
    if (active) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  const pages = {
    overview: () => dashboard(state, statusOf),
    work: () => myWork(state, statusOf, pending),
    agents: () => agentsPage(state, statusOf),
    datasets: () => datasets(state, canManage(), statusOf),
    models: () => modelLibrary(state, canManage, latestDecision),
    review: () =>
      annotationGuide(state.project) +
      reviewQueue(state, statusOf, latestDecision),
    activity: () => activity(state),
    team: () => team(state, canManage()),
  };
  const html =
    !state.project &&
    state.page !== "overview" &&
    !(state.page === "team" && state.user?.is_admin)
      ? requireProject()
      : pages[state.page]();
  // A refresh that changes nothing on this page leaves it alone, so job
  // progress elsewhere does not close sections or interrupt a click.
  if (html !== rendered) replaceContent(html);
  drawModelWindow();
  const comparison = $("#content [data-comparison-check]");
  if (comparison) bindEvaluation(comparison, state, api);
  const maskToggle = $("#select-masks");
  if (maskToggle)
    maskToggle.indeterminate =
      !maskToggle.checked && Boolean($("[data-mask-selection]:checked"));
  const selectReviews = $("#select-page-reviews");
  if (selectReviews) {
    const checks = [
      ...document.querySelectorAll("[data-review-selection]:enabled"),
    ];
    const count = checks.filter((input) => input.checked).length;
    selectReviews.checked = count > 0 && count === checks.length;
    selectReviews.indeterminate = count > 0 && count < checks.length;
  }
  const selectAll = $("#select-all-files");
  if (selectAll) {
    const visible = pageSlice(
      visibleAssets(state, statusOf),
      state,
      "datasets",
    );
    const count = visible.filter((a) => state.selectedFiles.has(a.id)).length;
    selectAll.checked = count === visible.length && count > 0;
    selectAll.indeterminate = count > 0 && count < visible.length;
  }
}
function replaceContent(html) {
  const content = $("#content");
  // Every section stays as the user left it, open or closed, while the same
  // page of the same project is shown. Another page starts from its defaults.
  const scope = `${state.project?.id || ""}|${state.page}`;
  const open = new Map(
    scope === renderedScope
      ? detailsState(content).map(([key, node]) => [key, node.open])
      : [],
  );
  renderedScope = scope;
  const focused = document.activeElement;
  const keepFocus =
    content.contains(focused) &&
    focused.matches("select,input[type=checkbox],[data-action=model-tab]");
  content.innerHTML = rendered = html;
  for (const [key, node] of detailsState(content))
    if (open.has(key)) node.open = open.get(key);
  if (keepFocus) {
    const controls = content.querySelectorAll(
      "select,input[type=checkbox],[data-action=model-tab]",
    );
    const match = [...controls].find((el) =>
      focused.id
        ? focused.id === el.id
        : Object.keys(focused.dataset).length &&
          Object.keys(focused.dataset).every(
            (key) => el.dataset[key] === focused.dataset[key],
          ),
    );
    match?.focus({ preventScroll: true });
  }
  // Preserve column context when narrow lists stack into cards.
  for (const table of content.querySelectorAll(".compact-table")) {
    const headings = [...table.querySelectorAll("thead th")].map((h) =>
      h.textContent.trim(),
    );
    for (const row of table.tBodies[0]?.rows || []) {
      for (const cell of row.cells) {
        const heading = headings[cell.cellIndex];
        if (
          heading &&
          !cell.querySelector("button, .badge, .row-actions") &&
          cell.cellIndex > 0 &&
          !cell.matches(".sample-cell")
        )
          cell.dataset.label = heading;
      }
    }
  }
}
// The change counter does not cover accounts: read them on opening the page.
function loadAccounts() {
  if (state.page === "team" && state.user?.is_admin)
    safely(async () => {
      state.accounts = await api("/auth/users");
      state.workers = await api("/worker-tokens").catch(() => state.workers);
      render();
    });
}
function requireProject() {
  if (!canCreateProjects())
    return `<div class="empty">${icon("layers")}<h2>Select a project</h2><p>Choose a project from the menu to view its datasets, models and team. On this server an administrator creates projects and gives you a role in them.</p></div>`;
  return `<div class="empty">${icon("layers")}<h2>Select or create a project</h2><p>Choose a project from the menu to view its datasets, models and team.</p>${button("Create project", "project", "", "primary")}</div>`;
}
function field(label, name, type = "text", attrs = "", hint = "") {
  return `<label><span id="field-${name}-label">${label}</span><input name="${name}" type="${type}" aria-labelledby="field-${name}-label" ${hint ? `aria-describedby="field-${name}-hint"` : ""} ${attrs}>${hint ? `<small id="field-${name}-hint">${hint}</small>` : ""}</label>`;
}
function selectField(label, name, options) {
  return `<label><span id="field-${name}-label">${label}</span><select name="${name}" aria-labelledby="field-${name}-label">${options}</select></label>`;
}
// An assistant reply never replaces or closes a dialog opened while waiting
// for it. The transcript keeps a button to continue once the dialog is closed.
function afterDialog(run) {
  if (!$("#dialog").open) return run();
  message("Close the open dialog, then continue here.", "assistant", {
    text: "Continue",
    run: () => safely(() => afterDialog(run)),
  });
}
// Every dialog but a model's window has a plain heading and a form.
function plainDialog() {
  windowKey = windowDrawn = null;
  $("#dialog").classList.remove("model-window");
  $("#dialog-symbol").hidden = true;
  $("#dialog-symbol").innerHTML = "";
  $("#dialog-kind").hidden = true;
  $("#dialog-kind").textContent = "";
}
// The window of a model on Models: what its card leaves out, in groups. It is drawn
// again in place when the project's data changes while it is open, and keeps the
// version that was chosen, the text in its field and where its lists stand.
function drawModelWindow() {
  if (!windowKey) return;
  const family = state.project && modelFamily(state, windowKey);
  if (!family || state.page !== "models") {
    // The model is gone, or the page is another one.
    if ($("#dialog").open) $("#dialog").close();
    else plainDialog();
    return;
  }
  const view = modelWindow(state, family, canManage());
  const drawn = JSON.stringify(view);
  if (drawn === windowDrawn) return;
  const form = $("#action-form");
  const again = windowDrawn !== null;
  const active = document.activeElement;
  const kept = again && {
    top: form.querySelector(".model-window-body")?.scrollTop,
    list: form.querySelector(".label-catalog")?.scrollTop,
    find: form.querySelector("[data-label-find]")?.value,
    focus: !form.contains(active)
      ? null
      : active.matches("[data-window-version]")
        ? "[data-window-version]:checked"
        : active.matches("[data-label-find]")
          ? "[data-label-find]"
          : active.dataset.action
            ? `[data-action="${active.dataset.action}"]`
            : active.matches("a[href]")
              ? `a[href="${CSS.escape(active.getAttribute("href"))}"]`
              : active.matches(".label-catalog")
                ? ".label-catalog"
                : null,
    caret: active.matches?.("[data-label-find]") ? active.selectionStart : null,
  };
  windowDrawn = drawn;
  $("#dialog-title").textContent = view.title;
  $("#dialog-symbol").innerHTML = view.symbol.html;
  $("#dialog-symbol").classList.toggle("model-symbol-image", view.symbol.image);
  $("#dialog-symbol").hidden = false;
  $("#dialog-kind").textContent = view.kind;
  $("#dialog-kind").hidden = false;
  form.innerHTML = `<div class="model-window-body">${view.body}</div><div class="model-window-footer">${view.footer}</div>`;
  form.onsubmit = (event) => event.preventDefault();
  if (!kept) return;
  const find = form.querySelector("[data-label-find]");
  if (find && kept.find) {
    find.value = kept.find;
    filterLabels(form);
  }
  if (kept.top) form.querySelector(".model-window-body").scrollTop = kept.top;
  const list = form.querySelector(".label-catalog");
  if (list && kept.list) list.scrollTop = kept.list;
  if (kept.focus) {
    // An action that is done leaves no control of its own: the window's last one.
    const next =
      form.querySelector(kept.focus) ||
      form.querySelector('[data-action="close-dialog"]');
    next.focus({ preventScroll: true });
    if (kept.caret !== null && next === find)
      find.setSelectionRange(kept.caret, kept.caret);
  }
}
function openModelWindow(id) {
  const family = modelFamily(state, id);
  if (!family) return;
  plainDialog();
  windowKey = windowOpener = family.key;
  $("#dialog").classList.add("model-window");
  drawModelWindow();
  if (!$("#dialog").open) $("#dialog").showModal();
  // The window is read before it is used: it opens on its name, not on a control.
  $("#dialog-title").focus();
}
function modal(title, html, submit, label = "Save") {
  plainDialog();
  $("#dialog-title").textContent = title;
  const form = $("#action-form");
  form.innerHTML =
    html +
    `<p class="form-error" role="alert"></p><button class="primary${/^(Delete|Discard|Remove|Revoke)\b/.test(label) ? " destructive" : ""}" type="submit">${submitLabel(label)}</button>`;
  selectColors(form);
  form.onsubmit = async (event) => {
    event.preventDefault();
    const b = form.querySelector('button[type="submit"]');
    form.querySelector(".form-error").textContent = "";
    b.disabled = true;
    const controls = [...form.querySelectorAll('button[type="button"]')].map(
      (button) => [button, button.disabled],
    );
    controls.forEach(([button]) => (button.disabled = true));
    $("#close-dialog").disabled = true;
    $("#dialog").dataset.busy = "true";
    try {
      const close = await submit(new FormData(form));
      try {
        // Keep the old revision's actions inaccessible until the view is current.
        await refresh();
      } catch (error) {
        // The change was saved. Report the failed reload where it stays visible.
        notice(`Saved, but the page could not be updated: ${error.message}`);
      } finally {
        if (close !== false) $("#dialog").close();
      }
      // Wait for the original close event before a follow-up dialog attaches listeners.
      if (typeof close === "function")
        $("#dialog").addEventListener("close", () => safely(close), {
          once: true,
        });
    } catch (error) {
      const alert = form.querySelector(".form-error");
      alert.textContent = error.message;
      alert.scrollIntoView({ block: "nearest" });
      // A conflict means this page is behind the server: show the current state.
      if (error.status === 409 && state.user) refresh().catch(() => {});
    } finally {
      b.disabled = false;
      controls.forEach(([button, disabled]) => (button.disabled = disabled));
      $("#close-dialog").disabled = false;
      delete $("#dialog").dataset.busy;
    }
  };
  if (!$("#dialog").open) $("#dialog").showModal();
}
async function openForm(kind, id) {
  if (!["project", "user"].includes(kind) && !state.project)
    throw new Error("Select a project first.");
  const prefix = `/projects/${state.project?.id}`;
  if (kind === "video-import") return action(kind, id);
  if (kind === "project" && !canCreateProjects())
    throw new Error(
      "Only administrators can create projects on this server. Ask an administrator to create the project and give you a role in it.",
    );
  if (kind === "project")
    return modal(
      "Create a project",
      field(
        "Project name",
        "name",
        "text",
        "required maxlength='120' placeholder='Abdominal segmentation'",
      ) +
        '<label>Instructions for annotators (optional)<textarea name="instructions" rows="4" maxlength="8000"></textarea></label>' +
        '<p class="muted">You name labels later, when you generate masks, start New label or import data that has labels.</p>',
      async (f) => {
        const p = await api("/projects", "POST", {
          name: f.get("name"),
          instructions: f.get("instructions"),
        });
        await loadProjects(p.id);
        message(
          `Created ${p.name}. Next, import files or choose an annotation model.`,
        );
      },
      "Create project",
    );
  if (kind === "dicom") {
    const projectId = state.project.id;
    return openDicomImport({
      api,
      projectId,
      shortlist: typeof id === "object" ? id : null,
      onImport: async (job) => {
        state.page = "activity";
        await refresh();
        safely(() => watch(job.id, projectId));
      },
    });
  }
  if (kind === "dataset")
    return importFiles({ state, api, modal, field, selectField, message });
  if (kind === "credential")
    return modal(
      "API keys",
      selectField(
        "API key to save",
        "id",
        '<option value="">Add a new key</option>' +
          state.credentials
            .map(
              (c) => `<option value="${c.id}">${escapeHTML(c.name)}</option>`,
            )
            .join(""),
      ) +
        field(
          "Key name",
          "name",
          "text",
          "required placeholder='e.g. Research account'",
        ) +
        field(
          "API key",
          "key",
          "password",
          "required autocomplete='off'",
          "Stored encrypted on this server. Existing keys are never sent back to your browser.",
        ),
      async (f) => {
        await api(`${prefix}/credentials`, "POST", {
          name: f.get("name"),
          api_key: f.get("key"),
          credential_id: f.get("id") || null,
        });
      },
    );
  if (kind === "model")
    return setupModel(
      { state, api, modal, field, selectField, escapeHTML, message },
      id,
    );
  if (kind === "model-provider")
    return importHostedModel(
      { state, api, modal, field, selectField, escapeHTML, message },
      "",
      state.models.find((m) => m.id === id),
    );
  if (kind === "derive-model") {
    const base = state.models.find((item) => item.id === id);
    const recipe = state.recipes.find((item) => item.id === base.provider);
    let chosen = () => [];
    modal(
      `Create a ${base.name} project model`,
      field(
        "Model name",
        "name",
        "text",
        'required maxlength="120" placeholder="e.g. Spleen specialist"',
      ) +
        `<p class="muted">Use this name in chat, for example “train Spleen specialist”.</p><p>Inherits all ${recipe?.supported_targets?.length || "supported"} labels of the base model. Optionally choose the labels to train first below; you can change them when starting fine-tuning.</p><div id="vista-structure-picker"></div>`,
      async (f) => {
        const name = f.get("name").trim();
        if (!name) throw new Error("Give this model a name to use in chat.");
        if (
          state.learners.some(
            (l) => l.name.trim().toLowerCase() === name.toLowerCase(),
          )
        )
          throw new Error(
            "A training setup with this name already exists. Choose a different name.",
          );
        const targets = chosen();
        if (!targets.length) {
          const learner = await api(`${prefix}/learners`, "POST", {
            name,
            recipe: base.provider,
            initial_model_id: id,
            inherit_targets: true,
          });
          state.context.learner_id = learner.id;
          state.modelsTab = "training";
          message(
            `Created ${name} with inherited targets. Choose annotated organs when starting fine-tuning. You can refer to this model by name in chat.`,
          );
          return;
        }
        const reply = await api(`${prefix}/assistant`, "POST", {
          message:
            `Create a ${base.name} project model named exactly ` +
            JSON.stringify(name) +
            " for fine-tuning from the selected base model, with these labels to train first: " +
            targets.join(", ") +
            ". Do not start training.",
          context: { model_id: id },
        });
        updateContext(reply.data);
        if (reply.data.project) state.project = reply.data.project;
        state.modelsTab = "training";
        message(reply.message, "assistant", null, true);
      },
      "Create model",
    );
    chosen = structurePicker($("#vista-structure-picker"), recipe);
    return;
  }
  if (modelAction(kind, id, { state, modal, field, api, escapeHTML, message }))
    return;
  if (kind === "dataset-template")
    return importDatasetTemplate({
      state,
      api,
      modal,
      field,
      selectField,
      watch,
      safely,
    });
  if (kind === "start-training") {
    state.context.learner_id = id;
    const saved = state.learners.find((l) => l.id === id);
    const learner = {
      ...saved,
      config: {
        ...state.recipes.find((r) => r.id === saved.recipe)?.default_config,
        ...saved.config,
      },
    };
    const parents = state.models.filter(
      (m) =>
        m.provider === learner.recipe &&
        (((learner.inherit_targets ||
          m.label_ids.join() === learner.label_ids.join()) &&
          m.state_key) ||
          m.id === learner.initial_model_id),
    );
    const trainingBody = (f) => {
      const targets = [
        "vista3d",
        "totalsegmentator-ct",
        "totalsegmentator-mr",
      ].includes(learner.recipe)
        ? [0, ...f.getAll("targets").map(Number)]
        : learner.label_ids;
      if (targets.length < 2)
        throw new Error("Choose at least one annotated organ to fine-tune.");
      return {
        mode: f.get("mode"),
        parent_model_id: f.get("parent") || null,
        ...trainingEvaluationRequest(f),
        ...trainingSampleRequest(f),
        label_ids: targets,
        config: trainingOverrides(f, learner),
      };
    };
    modal(
      `Train ${learner.name}`,
      selectField(
        "How to start training",
        "mode",
        (["sam2", "medsam2"].includes(learner.recipe)
          ? ""
          : '<option value="scratch">Start a new model</option>') +
          (parents.length
            ? '<option value="fine_tune">Improve an existing model (fine-tune)</option><option value="continue">Resume a previous training run</option>'
            : ""),
      ) +
        '<div id="training-parent"></div>' +
        trainingSettings(learner) +
        '<div id="training-evaluation"></div>' +
        (["vista3d", "totalsegmentator-ct", "totalsegmentator-mr"].includes(
          learner.recipe,
        )
          ? '<fieldset><legend>Labels to train</legend><div class="checkboxes">' +
            state.project.labels
              .filter(
                (label) =>
                  label.id &&
                  (
                    state.recipes.find((recipe) => recipe.id === learner.recipe)
                      ?.supported_targets || []
                  ).includes(label.name.toLowerCase()) &&
                  (learner.inherit_targets ||
                    learner.label_ids.includes(label.id)),
              )
              .map(
                (label) =>
                  `<label><input type="checkbox" name="targets" value="${label.id}" ${learner.label_ids.includes(label.id) ? "checked" : ""}>${labelDot(label.color)}${escapeHTML(label.name)}</label>`,
              )
              .join("") +
            "</div></fieldset>"
          : "") +
        trainingSamples() +
        '<div class="readiness"><button type="button" id="check-training">Check readiness</button><div role="status" id="training-preview"></div></div>',
      async (f) => {
        const projectId = state.project.id;
        const job = await api(
          `${prefix}/learners/${id}/train`,
          "POST",
          trainingBody(f),
        );
        state.context.learner_id = id;
        safely(() => watch(job.id, projectId));
        state.page = "activity";
      },
      "Start training",
    );
    const form = $("#action-form");
    bindReadiness(form, (f) =>
      api(`${prefix}/learners/${id}/readiness`, "POST", trainingBody(f)),
    );
    bindTrainingSettings(form);
    bindTrainingSamples(form, { state, learner, latestDecision });
    // The model to start from is chosen once and its version beside it, the newest
    // until another is chosen.
    const startFrom = (chosen) => {
      if (form.elements.mode.value === "scratch")
        return ($("#training-parent").innerHTML = "");
      const picker = modelPicker(
        state,
        parents,
        chosen,
        "parent",
        "Model to start from",
      );
      $("#training-parent").innerHTML =
        `<label>Model to start from${picker.model}</label>${picker.version ? `<label>Version${picker.version}</label>` : ""}`;
    };
    form.elements.mode.addEventListener("change", () => startFrom());
    $("#training-parent").addEventListener("change", (event) => {
      if (!event.target.dataset.modelPicker) return;
      startFrom(event.target.value);
      $("#training-parent [data-model-picker]").focus();
    });
    if (learner.initial_model_id) {
      form.elements.mode.value = "fine_tune";
      startFrom(learner.initial_model_id);
    }
    trainingEvaluation(form, { state, learner });
    return;
  }
  if (kind === "team") {
    state.page = "team";
    render();
    return loadAccounts();
  }
  if (kind === "user")
    return modal(
      "Create user",
      field("Username", "username", "text", USERNAME_RULE, USERNAME_HINT) +
        field("Password", "password", "password", PASSWORD_RULE, PASSWORD_HINT),
      async (f) => {
        const u = await api("/auth/users", "POST", {
          username: f.get("username"),
          password: f.get("password"),
        });
        message(
          `Created ${u.username}. Choose Assign roles to add them to ${state.project ? "this" : "a"} project.`,
        );
      },
    );
  if (kind === "remove-member") {
    const member = state.members.find((m) => m.id === id);
    if (!member) throw new Error("Refresh the team list and try again.");
    return modal(
      "Remove project access",
      `<p>Remove <strong>${escapeHTML(member.username)}</strong> from <strong>${escapeHTML(state.project.name)}</strong>? Their saved annotations, reviews and access to other projects will stay unchanged.</p>`,
      () => api(`${prefix}/members/${member.id}`, "DELETE"),
      "Remove access",
    );
  }
  if (kind === "member") {
    const users = state.user.is_admin ? await api("/auth/users") : [];
    const input = users.length
      ? selectField(
          "User",
          "user",
          users
            .map(
              (u) =>
                `<option value="${u.id}">${escapeHTML(u.username)}</option>`,
            )
            .join(""),
        )
      : id
        ? `<input type="hidden" name="user" value="${escapeHTML(id)}"><p>${escapeHTML(state.members.find((m) => m.user_id === id)?.username || "Project member")}</p>`
        : field(
            "Username",
            "username",
            "text",
            "required",
            "The account must already exist on this server.",
          );
    modal(
      id ? "Edit project roles" : "Assign project roles",
      input +
        '<fieldset><legend>Project access</legend><div class="checkboxes">' +
        ["manager", "annotator", "reviewer"]
          .map(
            (r) =>
              `<label><input type="checkbox" name="roles" value="${r}">${r[0].toUpperCase() + r.slice(1)}</label>`,
          )
          .join("") +
        "</div><small>Managers manage the project. Annotators create annotations. Reviewers check and accept them.</small></fieldset>",
      async (f) => {
        await api(`${prefix}/members`, "PUT", {
          user_id: f.get("user") || null,
          username: f.get("username") || null,
          roles: f.getAll("roles"),
        });
      },
    );
    const form = $("#action-form");
    if (id) form.elements.user.value = id;
    // Saving replaces a member's roles, so the form opens on the ones they have.
    const showRoles = () => {
      const member = state.members.find(
        (m) => m.user_id === form.elements.user?.value,
      );
      form.querySelectorAll('[name="roles"]').forEach((input) => {
        input.checked = Boolean(member?.roles.includes(input.value));
      });
    };
    showRoles();
    if (form.elements.user?.tagName === "SELECT")
      form.elements.user.onchange = showRoles;
    return;
  }
}
function updateContext(data) {
  for (const key of ["model_id", "learner_id", "snapshot_id", "evaluation_id"])
    if (data[key]) state.context[key] = data[key];
}
async function watch(jobId, originProject, viewerTab = null, fromWork = false) {
  try {
    await watchJob(jobId, originProject, viewerTab, fromWork);
  } catch (error) {
    closePendingViewer(viewerTab);
    throw error;
  }
}
async function watchJob(jobId, originProject, viewerTab, fromWork) {
  const bubble = message("Job queued. You can continue using the workspace.");
  const line = bubble.querySelector(".chat-content");
  // Progress is visual. Screen readers hear the queued line and the outcome.
  bubble.setAttribute("aria-live", "off");
  const job = await pollJob(
    () => api(`/jobs/${jobId}`),
    (job) => {
      const text = `${jobName(job.kind)} · ${job.status} · ${Math.round(job.progress * 100)}% ${job.progress_message || ""}`;
      if (line.textContent !== text) line.textContent = text;
    },
  );
  bubble.removeAttribute("aria-live");
  // The outcome can arrive while another project is open: it then names its own
  // project, and offers no page of the open one.
  const elsewhere = ranElsewhere(state.projects, state.project?.id, originProject);
  const told = (text) => (elsewhere ? `${elsewhere}: ${text}` : text);
  const tell = (text, page) => notice(told(text), elsewhere ? "" : page);
  const outcome = (text, page = "activity") => {
    tell(text, page);
    return message(told(text));
  };
  if (job.status !== "succeeded") {
    if (job.kind === "batch_annotate") {
      message(batchStopped(job.result));
      for (const failure of job.result?.failed || [])
        message(`${failure.name}: ${failure.error}`);
    }
    if (job.kind === "mask_check" && job.result?.sent) {
      message(`The mask check stopped. ${agentOutcome(job)}.`);
      if (state.project?.id === originProject) await refresh().catch(() => {});
    }
    throw Object.assign(new Error(told(job.error || `Job ${job.status}`)), {
      page: elsewhere ? "" : "activity",
    });
  }
  if (state.project?.id === originProject) {
    updateContext(job.result);
    // A completed job still opens its viewer if an unrelated list refresh fails.
    try {
      await refresh();
    } catch (error) {
      message(error.message);
    }
  }
  if (job.result.url) {
    const viewerName =
      job.kind === "video_editor"
        ? "CVAT"
        : { slicer: "3D Slicer", qupath: "QuPath" }[job.result.viewer] ||
          "OHIF";
    const viewerUrl = new URL(job.result.url, location.origin);
    const isOhif = viewerName === "OHIF";
    if (isOhif) {
      viewerUrl.searchParams.set("workspace", workspaceId);
      if (fromWork) viewerUrl.searchParams.set("returnTo", "work");
    }
    if (openPreparedViewer(viewerUrl.href, viewerTab, !isOhif)) {
      outcome(`${viewerName} opened${viewerTab ? " in a new tab" : ""}.`, "");
      return;
    }
    const ready = outcome(
      `${viewerName} is ready. Open the selected sample:`,
      "",
    );
    const link = document.createElement("a");
    link.href = viewerUrl.href;
    link.textContent = `Open ${viewerName} annotation viewer ↗`;
    link.target = "_blank";
    link.rel = "noopener";
    $("#notice").append(" ", link.cloneNode(true));
    ready.append(link);
    return;
  }
  if (job.kind === "mask_check") {
    const summary = told(checkNotice(job));
    line.textContent = summary;
    tell(checkNotice(job), "work");
    voice.speak(summary);
    return;
  }
  if (job.kind === "batch_annotate" && job.request?.plan) {
    const hint =
      state.page === "work" && state.project?.id === originProject
        ? "Open a mask or select the masks you want to send to Reviews."
        : "Open My Work to inspect or submit the masks.";
    const summary = told(
      `${agentOutcome(job)}.${job.result.proposal_ids?.length ? " " + hint : ""}`,
    );
    line.textContent = summary;
    notice(summary, elsewhere ? "" : "work");
    voice.speak(summary);
    for (const failure of job.result.failed || [])
      message(`${failure.name}: ${failure.error}`);
    return;
  }
  if (job.kind === "batch_annotate") {
    outcome(batchSegmented(job.result).sentence);
    for (const failure of job.result.failed)
      message(`${failure.name}: ${failure.error}`);
    return;
  }
  if (job.kind === "select") {
    const count = job.result.items.length;
    const shown =
      state.page === "agents" && state.project?.id === originProject;
    const summary = count
      ? `Ranked ${count} ${count === 1 ? "case" : "cases"}. ${shown ? "Open the first available case in a viewer to begin." : "See the ranking with Case selection under Agents."}`
      : "No eligible cases matched this selection.";
    line.textContent = told(summary);
    tell(summary, "agents");
    voice.speak(summary);
    return;
  }
  if (job.kind === "dataset_import") {
    if (job.result.video_ids?.length) {
      outcome(
        `Video import finished: ${job.result.video_ids.length} clip available in Datasets. Open CVAT to annotate, then submit the saved tracks for review.`,
      );
      return;
    }
    outcome(datasetImported(job.result));
    for (const failure of job.result.failed)
      message(`${failure.case}: ${failure.error}`);
    return;
  }
  if (job.kind === "dicom_import" && job.result.asset_ids) {
    outcome(
      `DICOM import finished: ${job.result.asset_ids.length} imported, ${job.result.skipped_asset_ids.length} already present, ${job.result.failed.length} failed.`,
    );
    for (const failure of job.result.failed)
      message(`${failure.series_uid}: ${failure.error}`);
    return;
  }
  outcome(
    job.kind === "viewer"
      ? "Viewer launch requested. It will open the selected sample with the annotation assistant. Check Activity for its local launch log."
      : `${jobName(job.kind)} completed. Results are available in Models and Activity.`,
  );
}
async function launchViewer(
  id,
  name,
  requested = state.page === "review" ? "review" : "annotation",
  preparedMask,
) {
  if (!id) throw new Error("Select a sample first.");
  const mode = viewerMode(
    state.roles,
    requested,
    submitted(state, state.assets.find((a) => a.id === id)),
  );
  if (!mode)
    throw new Error(
      "Reviewers can open a sample after its annotation is submitted.",
    );
  const fromWork = state.page === "work";
  const target = desktopLaunchTarget;
  const viewerTab =
    name === "ohif" || target === "browser" ? reserveViewerTab() : null;
  state.context.asset_id = id;
  render();
  const project = state.project.id;
  try {
    if (preparedMask) {
      await api(`/proposals/${preparedMask}/start-draft`, "POST");
      state.selectedMasks.delete(preparedMask);
      if ($("#dialog").open) $("#dialog").close();
    }
    const job = await api(
      `/assets/${id}/viewer?mode=${mode}&target=${target}${name ? "&name=" + name : ""}`,
      "POST",
    );
    const preparing = `Preparing ${name === "ohif" ? "OHIF" : state.assets.find((a) => a.id === id)?.kind === "volume3d" ? "3D Slicer" : "QuPath"}. The first launch may take several minutes.`;
    notice(preparing, "activity");
    message(preparing);
    // Preparation can take minutes. Neither the assistant composer nor the
    // button waits for it; watch() closes the reserved tab if the job fails.
    safely(() => watch(job.id, project, viewerTab, fromWork));
  } catch (error) {
    closePendingViewer(viewerTab);
    throw error;
  }
}
async function send(text) {
  if (state.chatBusy) return;
  if (!assistantAvailable())
    throw new Error(state.coordinator?.message || "Checking assistant status…");
  state.chatBusy = true;
  updateSendButton();
  $("#new-conversation").disabled = true;
  try {
    await sendPrompt(text);
  } finally {
    state.chatBusy = false;
    updateSendButton();
    $("#new-conversation").disabled = false;
  }
}
async function sendPrompt(text) {
  $(".welcome-message")?.remove();
  message(text, "user");
  const projectId = state.project?.id ?? null;
  const conversationKey = `${projectId || "workspace"}:${state.context.asset_id || ""}`;
  const reply = await api("/assistant", "POST", {
    message: text,
    project_id: projectId,
    context: state.context,
    conversation_id: state.conversations.get(conversationKey) || null,
    request_id: randomId(),
  });
  state.conversations.set(conversationKey, reply.conversation_id);
  message(reply.message, "assistant", null, true);
  const data = reply.data;
  const followUp = async () => {
    if (data.select_project) await loadProjects(data.select_project);
    // No project is null in the request and undefined in the page state.
    if ((state.project?.id ?? null) !== projectId && !data.select_project)
      return;
    updateContext(data);
    if (data.project && data.project.id === state.project?.id) {
      state.project = data.project;
    }
    if (["models", "datasets", "review"].includes(data.page)) {
      state.page = data.page;
      await refresh();
    }
    if (data.review_preview) {
      // The note says what the server left out of the proposal, and why.
      const preview = { ...data.review_preview, note: data.review_note };
      return afterDialog(() =>
        reviewAction(preview.verdict, reviewUI(), preview),
      );
    }
    if (data.agent?.task === "label" && data.label?.continues) {
      // A label that goes on by itself is followed on the Agents page, where its
      // switch and the way to its dialog are.
      state.agent = `label-${data.label.label_id}`;
      state.page = "agents";
      await refresh();
    } else if (data.agent)
      await afterDialog(() => action("agent-" + data.agent.task, data.agent));
    if (data.form) await afterDialog(() => openForm(data.form));
    if (data.client_action === "use_viewer")
      await launchViewer(data.asset_id || state.context.asset_id, data.viewer);
  };
  if (
    $("#dialog").open &&
    (data.select_project ||
      data.page ||
      data.review_preview ||
      data.agent ||
      data.form)
  )
    afterDialog(async () => {
      await followUp();
      render();
    });
  else await followUp();
  if (reply.job_id) {
    safely(() => watch(reply.job_id, projectId));
    await refresh();
  } else render();
}
async function action(name, id, mode, preparedMask) {
  if (name === "agents-open") {
    // A name of a run or of an agent, on any page, opens the Agents page on it. Without
    // a name it opens the list.
    state.agent = id || null;
    state.agentTab = null;
    state.page = "agents";
    closeNavigation();
    render();
    $("#page-title").focus({ preventScroll: true });
    window.scrollTo(0, 0);
    return loadAgent();
  }
  if (name === "agents-tab") {
    // A part of a run's page. The address keeps it, and the first part needs no name.
    if (id === "cases") state.agentCaseFilter = "all";
    state.agentTab = id && id !== "overview" ? id : null;
    render();
    $(`.run-tabs [data-id="${id}"]`)?.focus({ preventScroll: true });
    // A part may show more than was read for the one before.
    return loadAgent();
  }
  if (name === "agents-case-filter") {
    state.agentCaseFilter = id;
    if (state.agentTab !== "cases") {
      state.agentTab = "cases";
      await loadAgent();
    } else render();
    $(`.case-chips [data-id="${id}"]`)?.focus({ preventScroll: true });
    return;
  }
  if (name.startsWith("agent-") || name === "work-rank") {
    return agentAction(name === "work-rank" ? "rank" : name.slice(6), id, {
      state,
      api,
      modal,
      field,
      selectField,
      watch,
      safely,
      openForm,
      action,
      refresh,
    });
  }
  if (
    name.startsWith("work-") ||
    name.startsWith("case-") ||
    name.startsWith("quality-")
  )
    return workAction(name, id, {
      state,
      mode,
      api,
      modal,
      selectField,
      field,
      watch,
      safely,
      statusOf,
      latestDecision,
      notice,
    });
  if (name.startsWith("video-"))
    return videoAction(name, id, {
      state,
      api,
      modal,
      field,
      selectField,
      message,
      watch,
      safely,
    });
  if (name === "select-filtered-reviews") {
    visibleReviews(state, statusOf)
      .filter((a) => !ownSubmission(state, a))
      .forEach((a) => state.selectedReviews.add(a.annotation_id));
    return render();
  }
  if (name === "evaluation-sets" || name.startsWith("evaluation-set-"))
    return evaluationSetAction(name, id, {
      state,
      api,
      modal,
      field,
      refresh,
      render,
      notice,
      latestDecision,
    });
  if (name === "clear-review-selection") {
    state.selectedReviews.clear();
    return render();
  }
  if (name === "account" || name.startsWith("account-"))
    return accountAction(name, id, {
      state,
      api,
      modal,
      field,
      notice,
      reload: () => location.reload(),
    });
  if (name === "worker" || name.startsWith("worker-"))
    return workerAction(name, id, {
      state,
      api,
      modal,
      field,
      notice,
      render,
      origin: location.origin,
      // A token is shown once: closing its dialog removes it from the page.
      forget: () =>
        $("#dialog").addEventListener(
          "close",
          () => ($("#action-form").innerHTML = ""),
          { once: true },
        ),
    });
  notice("");
  if (name === "model-window") return openModelWindow(id);
  if (name === "close-dialog") return $("#dialog").close();
  if (name === "evaluate") {
    return learningAction(name, id, {
      state,
      api,
      modal,
      escapeHTML,
      message,
      watch,
      safely,
      refresh,
    });
  }
  if (name === "edit-project") {
    const project = state.project;
    return modal(
      "Edit project",
      field(
        "Project name",
        "name",
        "text",
        `required maxlength="120" value="${escapeHTML(project.name)}"`,
      ) +
        `<label>Instructions for annotators (optional)<textarea name="instructions" rows="4" maxlength="8000">${escapeHTML(project.instructions)}</textarea></label>` +
        `<label class="checkbox-row"><input type="checkbox" name="different_reviewer_required"${project.different_reviewer_required ? " checked" : ""}>Require a different reviewer</label>
        <p class="muted">When on, nobody can accept or request changes on a revision they submitted, including managers and administrators. Leave it off when one person annotates and reviews.</p>`,
      async (form) => {
        const saved = await api(`/projects/${project.id}`, "PATCH", {
          name: form.get("name").trim(),
          instructions: form.get("instructions"),
          base_version: project.version,
        });
        const different = form.get("different_reviewer_required") !== null;
        if (different !== Boolean(project.different_reviewer_required))
          await api(`/projects/${project.id}/review-policy`, "PUT", {
            different_reviewer_required: different,
            base_version: saved.version,
          });
        notice("Project settings saved.");
      },
      "Save changes",
    );
  }
  if (name === "all-labels") {
    // The overview's list of labels, in full or as it starts.
    state.allLabels =
      state.allLabels === state.project.id ? null : state.project.id;
    return render();
  }
  if (name === "edit-label") {
    const project = state.project;
    const label = project.labels.find((item) => item.id === Number(id));
    if (!label || !canManage())
      throw new Error("Project manager access is required.");
    // The version this dialog's next write is checked against: a save refused halfway
    // has already moved the project on.
    const at = { version: project.version };
    return modal(
      label.name,
      labelDialog(state, label),
      async (form) => {
        await saveLabel(
          api,
          project,
          label,
          at,
          labelChanges(project, label, form),
        );
        notice(`${label.name} saved.`);
      },
      "Save changes",
    );
  }
  if (name === "delete-project" || name === "delete-files") {
    if (!canManage()) throw new Error("Project manager access is required.");
    if (state.chatBusy)
      throw new Error(
        "Wait for the current prompt to finish before deleting data.",
      );
    const project = state.project;
    const assets = samples(state).filter((a) =>
      id ? a.id === id : state.selectedFiles.has(a.id),
    );
    const finished = async () => {
      for (const key of state.conversations.keys()) {
        if (
          name === "delete-project"
            ? key.startsWith(`${project.id}:`)
            : assets.some((a) => key === `${project.id}:${a.id}`)
        )
          state.conversations.delete(key);
      }
      if (name === "delete-project") {
        state.page = "overview";
        await loadProjects();
        notice(deletedProject(project.name, state.project?.name));
      } else {
        state.selectedFiles.clear();
        if (assets.some((a) => a.id === state.context.asset_id))
          state.context = {};
        await refresh();
        notice(
          `Deleted ${assets.length} file${assets.length === 1 ? "" : "s"}.`,
        );
      }
    };
    return (name === "delete-project" ? deleteProject : deleteFiles)({
      project,
      assets,
      api,
      modal,
      field,
      escapeHTML,
      finished,
    });
  }
  if (
    [
      "project",
      "dataset",
      "dicom",
      "model",
      "credential",
      "team",
      "user",
      "member",
      "remove-member",
      "start-training",
      "rename-learner",
      "delete-learner",
      "rename-model",
      "model-provider",
      "delete-model",
      "dataset-template",
      "derive-model",
    ].includes(name)
  )
    return openForm(name, id);
  if (name === "select") {
    state.context.asset_id = id;
    render();
    return message(
      `Selected ${selectedAsset().name}. Ask “view in ${selectedAsset().kind === "image2d" ? "QuPath" : "3D Slicer"}” to open it${selectedAsset().kind === "volume3d" ? ", or choose OHIF" : ""}.`,
    );
  }
  if (name === "review-unit")
    return inspectReview(id, {
      state,
      modal,
      api,
      refresh,
      latestDecision,
      openViewer: (item, mode) =>
        safely(() =>
          item.kind === "video"
            ? action(
                mode === "review" ? "video-inspect" : "video-open",
                item.source_id,
              )
            : launchViewer(item.source_id, "qupath", "annotation"),
        ),
    });
  if (name === "viewer") return launchViewer(id, undefined, mode, preparedMask);
  if (name === "ohif") return launchViewer(id, "ohif", mode, preparedMask);

  if (name === "baseline") {
    state.context.baseline_id = id;
    render();
    message(
      `Evaluation baseline: ${modelTitle(state.models, id)}.`,
    );
    return;
  }
  if (name === "manage-training-model") {
    // From a model's window: the training setup is on the page behind it.
    if ($("#dialog").open) $("#dialog").close();
    state.modelsTab = "training";
    render();
    document
      .querySelector(`[data-learner-id="${id}"]`)
      ?.scrollIntoView({ block: "center" });
    return;
  }
  if (name === "model-tab") {
    state.modelsTab = id;
    return render();
  }
  if (name === "export-seg") {
    const a = state.assets.find((item) => item.id === id);
    modal(
      "Export DICOM SEG",
      `<p>${escapeHTML(a.name)} · accepted revision ${a.revision}</p><p>The download includes patient and study identifiers from the original DICOM series. Segment codes use project labels.</p>` +
        selectField(
          "How were the annotations created?",
          "method",
          '<option value="">Choose a method</option><option value="MANUAL">Manual</option><option value="SEMIAUTOMATIC">Model-assisted</option>',
        ),
      async (form) => {
        if (!form.get("method"))
          throw new Error("Choose the annotation method.");
        const query = new URLSearchParams({
          annotation_id: a.annotation_id,
          method: form.get("method"),
        });
        const response = await fetch(
          `/api/assets/${a.id}/segmentation.dcm?${query}`,
        );
        if (!response.ok) throw new Error((await response.json()).detail);
        const link = document.createElement("a");
        link.href = URL.createObjectURL(await response.blob());
        link.download = "segmentation.dcm";
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      },
      "Download DICOM SEG",
    );
    return;
  }
  if (name === "sample-details") {
    const sample = samples(state).find((a) => a.id === id);
    if (!sample) throw new Error("This sample is no longer available.");
    modal(
      sample.name,
      `<dl class="details-list"><dt>Type</dt><dd>${sampleType(sample)}</dd><dt>Patient, slide or procedure group</dt><dd>${escapeHTML(groupName(sample.group_id) || "Not given: this file is a group of its own")}</dd><dt>Dimensions</dt><dd>${escapeHTML(sampleDimensions(sample))}</dd><dt>Revision</dt><dd>${sample.revision}</dd><dt>Status</dt><dd>${badge(sampleUse(sample))} ${badge(statusOf(sample))}</dd>${sample.kind === "video" ? "<dt>Training and evaluation</dt><dd>Accepted polygon ranges can train a 2D segmentation model. Tracking metrics are not available.</dd>" : ""}${sample.slide ? `<dt>Annotation and review</dt><dd>${SLIDE_WORK}</dd>` : ""}</dl><div class="toolbar">${canManage() && !sample.annotation_id && wholeImageWork(sample) && !state.pairs.some((p) => p.asset_id === id) ? button("Independent readings", "case-pair", id) : ""}${wholeImageWork(sample) && state.roles.some((r) => ["manager", "annotator"].includes(r)) && !state.pairs.some((p) => p.asset_id === id) && !state.unitsByAsset.has(id) ? button("Submit label map", "case-import", id) : ""}${wholeImageWork(sample) && state.roles.some((r) => ["manager", "annotator", "reviewer"].includes(r)) ? button("Pin a location", "case-location", id) : ""}${sample.kind === "video" ? button("Pin a frame", "case-video", id) + button("Track data", "video-tracks", id) + (state.videoCapabilities?.cvat && state.roles.some((role) => ["manager", "annotator", "reviewer"].includes(role)) ? button("Submit saved CVAT tracks", "video-submit", id) : "") : ""}${sample.annotation_id && sample.kind === "volume3d" ? `<a class="download-link" href="/api/assets/${id}/segmentation.nii" download>${actionLabel("Download mask", "external")}</a>` : ""}${statusOf(sample) === "accepted" && state.dicomSeries.some((s) => s.asset_id === id && !s.derived_from_nifti) ? button("Export DICOM SEG", "export-seg", id) : ""}${canManage() ? button("Delete file", "delete-files", id, "danger") : ""}</div>`,
      async () => true,
      "Close",
    );
    return;
  }
  if (name === "model-split") return showModelSplit({ state, modal }, id);
  if (name === "evaluation-import")
    return importFiles(
      { state, api, modal, field, selectField, message },
      "validation",
      id,
    );
  if (name === "reviewed-export") return reviewedExport({ state, api, modal });
  if (name === "export-dataset") return exportDataset({ state, api, modal });
  if (name === "job-details") {
    const job = state.jobs.find((j) => j.id === id);
    if (agentResults(job, { state, modal })) return;
    if (job.kind === "dataset_export")
      return exportProgress(job, { api, modal });
    if (
      ["train", "evaluate", "training_report", "batch_annotate"].includes(
        job.kind,
      )
    )
      return trainingResults(job, { state, api, modal, canManage });
    modal(
      jobName(job.kind),
      `<p>${badge(job.status)} · ${escapeHTML(new Date(job.created_at).toLocaleString())}</p><p>${escapeHTML(job.error || job.progress_message || "")}</p><details><summary>Technical details</summary><pre class="code">${escapeHTML(JSON.stringify({ request: job.request, result: job.result }, null, 2))}</pre></details>`,
      async () => true,
      "Close",
    );
    return;
  }
  if (name === "page") {
    state.pages[state.page] = Number(id);
    return render();
  }
  if (name === "select-filtered") {
    visibleAssets(state, statusOf).forEach((a) =>
      state.selectedFiles.add(a.id),
    );
    return render();
  }
  if (name === "clear-selection") {
    state.selectedFiles.clear();
    return render();
  }
  if (name === "show-selected") {
    const files = state.page === "datasets";
    if (files) state.datasetFilter = "selected";
    else state.reviewFilter = "selected";
    state.searches[state.page] = "";
    state.pages[state.page] = 1;
    render();
    $(files ? "#dataset-filter" : "#review-filter").focus();
    return;
  }
  if (name === "reset-filters") {
    state.searches[state.page] = "";
    if (state.page === "datasets") state.datasetFilter = "all";
    if (state.page === "activity") state.activityFilter = "all";
    if (state.page === "models") state.modelLocation = "all";
    if (state.page === "review") state.reviewFilter = "all";
    if (state.page in state.pages) state.pages[state.page] = 1;
    return render();
  }
  if (name === "cancel") {
    await api(`/jobs/${id}/cancel`, "POST");
    return refresh();
  }
}
function safely(work) {
  Promise.resolve()
    .then(work)
    .catch((error) => {
      notice(error.message, error.page);
      message(error.message);
      // A conflict means this page is behind the server: show the current state.
      if (error.status === 409 && state.user) refresh().catch(() => {});
    });
}
// Whether a click on the dialog fell beside its box, on the page that it covers, and
// was no end of a selection that began inside it.
function outside(event) {
  const box = $("#dialog").getBoundingClientRect();
  return (
    !String(getSelection()) &&
    (event.clientX < box.left ||
      event.clientX > box.right ||
      event.clientY < box.top ||
      event.clientY > box.bottom)
  );
}
document.addEventListener("click", (event) => {
  const b = event.target.closest("button");
  if (!b) {
    // A model's card opens its window wherever it is clicked outside a control, and a
    // click beside the window closes it.
    const card = event.target.closest(".model-grid article[data-model-id]");
    if (
      card &&
      !event.target.closest("a, input, select, label, summary") &&
      !String(getSelection())
    )
      safely(() => action("model-window", card.dataset.modelId));
    else if (windowKey && event.target === $("#dialog") && outside(event))
      $("#dialog").close();
    return;
  }
  if (b.dataset.page) {
    if (b.dataset.reviewFilter) {
      state.reviewFilter = b.dataset.reviewFilter;
      state.searches.review = b.dataset.reviewSample || "";
      state.pages.review = 1;
    }
    if (
      b.dataset.page === "datasets" &&
      (b.classList.contains("stat") || b.dataset.filter)
    )
      showDatasets(state, b.dataset.filter || "all");
    else state.page = b.dataset.page;
    // The Agents item opens the runs and the agents. A run or an agent is opened by
    // its name.
    if (b.dataset.page === "agents") state.agent = state.agentTab = null;
    closeNavigation();
    render();
    $("#page-title").focus({ preventScroll: true });
    window.scrollTo(0, 0);
    loadAccounts();
    safely(loadAgent);
  }
  if (b.dataset.action) {
    // A second click while the first is still running would repeat the request.
    const key = `${b.dataset.action}:${b.dataset.id || ""}`;
    if (!begin(running, key)) return;
    const task = b.closest("[data-work-mode]")?.dataset.workMode;
    safely(() =>
      Promise.resolve(
        action(
          b.dataset.action,
          b.dataset.id,
          task === "review" ? "review" : task ? "annotation" : undefined,
          b.closest("[data-open-mask]")?.dataset.openMask,
        ),
      ).finally(() => running.delete(key)),
    );
  }
  if (b.dataset.prompt) safely(() => send(b.dataset.prompt));
});
$("#login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const f = new FormData(event.target);
  $("#login-button").disabled = true;
  try {
    await api(state.setup ? "/auth/setup" : "/auth/login", "POST", {
      username: f.get("username"),
      password: f.get("password"),
    });
    event.target.reset();
    $("#auth-error").textContent = "";
    await start();
  } catch (error) {
    $("#auth-error").textContent = error.message;
  } finally {
    $("#login-button").disabled = false;
  }
});
// The server chooses the provider address; this page never builds or receives it.
$("#sso-button").addEventListener("click", () =>
  location.assign("/api/auth/oidc/login"),
);
$("#chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.chatBusy || !assistantAvailable()) return;
  voice.cancel();
  const text = $("#chat-input").value.trim();
  if (!text) return;
  $("#chat-input").value = "";
  safely(() => send(text));
});
$("#chat-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("#chat-form").requestSubmit();
  }
});
// A run, its selected tab and its case filters belong to the previous project.
// Explicit URLs (including browser history) still open the run they name.
async function switchProject(id) {
  if (id !== state.project?.id) {
    state.agent = state.agentTab = null;
    state.agentCaseFilter = "all";
    await selectProject(id);
  }
  if ($("#sidebar-content").classList.contains("mobile-open")) {
    closeNavigation();
    $("#page-title").focus();
  }
}
$("#project-select").addEventListener("change", (event) =>
  safely(() => switchProject(event.target.value)),
);
$("#find-project").addEventListener("click", () => {
  plainDialog();
  $("#dialog-title").textContent = "Find a project";
  const form = $("#action-form");
  form.onsubmit = (event) => event.preventDefault();
  form.innerHTML = `<label class="search-field project-search">${icon("search")}<input type="search" autofocus aria-label="Search projects" placeholder="Search by project or label"></label>
    <p class="muted" role="status"></p><div class="project-results"></div>`;
  const input = form.querySelector("input");
  const results = form.querySelector(".project-results");
  const entries = state.projects.map((project) => {
    const names = project.labels
      .filter((label) => label.id)
      .map((label) => label.name);
    const text = [project.name, ...names].join(" ").toLocaleLowerCase();
    return { project, names, text };
  });
  function filter() {
    const terms = input.value.trim().toLocaleLowerCase().split(/\s+/);
    const matches = entries.filter(({ text }) =>
      terms.every((term) => text.includes(term)),
    );
    form.querySelector('[role="status"]').textContent = matches.length
      ? counted(matches.length, "project")
      : "No matches. Try another name or label.";
    results.innerHTML = matches
      .map(({ project, names }) => {
        const current = project.id === state.project?.id;
        return `<button type="button" data-project="${escapeHTML(project.id)}"${current ? ' aria-current="true"' : ""}>
        <strong>${escapeHTML(project.name)}</strong>
        <small>${escapeHTML(names.join(", ") || "No labels yet")}</small>
        ${current ? "<span>Current</span>" : ""}
      </button>`;
      })
      .join("");
    results.scrollTop = 0;
  }
  results.onclick = (event) => {
    const row = event.target.closest("[data-project]");
    if (!row) return;
    $("#dialog").close();
    safely(() => switchProject(row.dataset.project));
  };
  input.oninput = filter;
  input.onkeydown = (event) => {
    if (event.isComposing) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      results.querySelector("button")?.focus();
    }
    if (event.key === "Enter" && results.childElementCount === 1)
      results.firstElementChild.click();
  };
  filter();
  $("#dialog").showModal();
  input.focus();
});
$("#refresh").addEventListener("click", () => {
  notice("");
  safely(refresh);
});
$("#new-project").addEventListener("click", () =>
  safely(() => openForm("project")),
);
$("#close-dialog").addEventListener("click", () => $("#dialog").close());
// Searching inside a dialog filters its list; Enter must not submit the form.
$("#action-form").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && event.target.matches('input[type="search"]'))
    event.preventDefault();
});
// Passwords and keys do not outlive their dialog.
$("#dialog").addEventListener("close", () => {
  for (const input of $("#action-form").querySelectorAll(
    'input[type="password"]',
  ))
    input.value = "";
  // A model's window, or the form that it handed over to, gives the focus back to the
  // model's card, which the page may have drawn again meanwhile.
  const opener = windowOpener;
  windowOpener = null;
  if (windowKey) $("#action-form").innerHTML = "";
  plainDialog();
  if (opener)
    [...document.querySelectorAll('#content [data-action="model-window"]')]
      .find((button) => modelFamily(state, button.dataset.id)?.key === opener)
      ?.focus();
});
$("#dialog").addEventListener("cancel", (event) => {
  if ($("#dialog").dataset.busy) event.preventDefault();
});
const welcome = $(".welcome-message").cloneNode(true);
$("#new-conversation").addEventListener("click", () => {
  voice.cancel();
  const key = `${state.project?.id || "workspace"}:${state.context.asset_id || ""}`;
  state.conversations.delete(key);
  $("#messages").replaceChildren(welcome.cloneNode(true));
  renderSuggestions();
  $("#chat-input").focus();
});
$("#logout").addEventListener("click", () =>
  safely(async () => {
    await api("/auth/logout", "POST");
    location.reload();
  }),
);
safely(start);

function reviewUI() {
  return {
    state,
    api,
    refresh,
    notice,
    modal,
    latestDecision,
    visible: new Set(
      pageSlice(visibleReviews(state, statusOf), state, "review").map(
        (a) => a.annotation_id,
      ),
    ),
  };
}

// Arrow keys and type-ahead change a closed select at once. A decision chosen
// from the keyboard is always confirmed in the dialog.
let decisionByKey = false;
for (const [type, value] of [
  ["keydown", true],
  ["pointerdown", false],
])
  document.addEventListener(
    type,
    (event) => {
      if (event.target.closest?.("[data-review-decision]"))
        decisionByKey = value;
    },
    true,
  );
document.addEventListener("change", (event) => {
  if (event.target.matches("[data-review-decision]")) {
    const input = event.target;
    const verdict = input.value;
    input.value = "";
    input.disabled = true;
    safely(async () => {
      try {
        await reviewAction(verdict, {
          ...reviewUI(),
          confirm: decisionByKey,
        });
      } finally {
        input.disabled = false;
      }
    });
  } else if (
    event.target.id === "select-masks" ||
    event.target.dataset.maskSelection
  ) {
    const inputs =
      event.target.id === "select-masks"
        ? document.querySelectorAll("[data-mask-selection]:enabled")
        : [event.target];
    for (const input of inputs) {
      if (event.target.checked)
        state.selectedMasks.add(input.dataset.maskSelection);
      else state.selectedMasks.delete(input.dataset.maskSelection);
    }
    render();
  } else if (event.target.id === "select-page-reviews") {
    const checked = event.target.checked;
    document
      .querySelectorAll("[data-review-selection]:enabled")
      .forEach((input) => {
        if (checked) state.selectedReviews.add(input.dataset.reviewSelection);
        else state.selectedReviews.delete(input.dataset.reviewSelection);
      });
    render();
  } else if (event.target.dataset.reviewSelection) {
    if (event.target.checked)
      state.selectedReviews.add(event.target.dataset.reviewSelection);
    else state.selectedReviews.delete(event.target.dataset.reviewSelection);
    render();
  } else if (event.target.id === "select-all-files") {
    pageSlice(visibleAssets(state, statusOf), state, "datasets").forEach(
      (a) => {
        if (event.target.checked) state.selectedFiles.add(a.id);
        else state.selectedFiles.delete(a.id);
      },
    );
    render();
  } else if (event.target.dataset.fileSelection) {
    if (event.target.checked)
      state.selectedFiles.add(event.target.dataset.fileSelection);
    else state.selectedFiles.delete(event.target.dataset.fileSelection);
    render();
  }
  // A model is chosen in one menu and its version in the one beside it: both set
  // the same choice.
  const context =
    event.target.dataset.context || event.target.dataset.contextVersion;
  if (context) {
    if (context === "model_id") delete state.context.snapshot_id;
    if (context === "evaluation_set_id") {
      delete state.context.evaluation_version_id;
      delete state.context.snapshot_id;
    }
    if (event.target.value) state.context[context] = event.target.value;
    else delete state.context[context];
    render();
  }
  // The version that a model's menu shows under Evaluation, and the one that is chosen
  // in a model's window.
  const versionOf =
    event.target.dataset.modelVersion || event.target.dataset.windowVersion;
  if (versionOf) {
    state.modelVersions[versionOf] = event.target.value;
    render();
  }
  if (
    ["continues", "treat_as_new"].includes(event.target.name) &&
    event.target.closest(".label-detail")
  )
    safely(() => labelSwitch(event.target));
  const filters = {
    "review-filter": "reviewFilter",
    "dataset-filter": "datasetFilter",
    "activity-filter": "activityFilter",
    "model-location": "modelLocation",
  };
  if (filters[event.target.id]) {
    state[filters[event.target.id]] = event.target.value;
    if (state.page in state.pages) state.pages[state.page] = 1;
    render();
  }
});
window.addEventListener("focus", () => updateIfChanged());
window.addEventListener("popstate", () =>
  safely(async () => {
    const destination = new URL(location.href);
    state.page = pageFromURL(destination);
    if (state.page === "agents") {
      state.agent = agentFromURL(destination);
      state.agentTab = tabFromURL(destination);
    }
    if (!state.user) return;
    const project = destination.searchParams.get("project");
    if (project && project !== state.project?.id) {
      replaceNavigation = true;
      await loadProjects(project);
    } else {
      render();
      loadAccounts();
      await loadAgent();
    }
  }),
);
document.addEventListener("visibilitychange", () => updateIfChanged());

document.addEventListener("input", (event) => {
  // The field above a long list of labels in a model's window finds a name in it.
  if (event.target.matches("[data-label-find]"))
    return filterLabels($("#action-form"));
  if (!event.target.dataset.search) return;
  const input = event.target;
  const position = input.selectionStart;
  state.searches[input.dataset.search] = input.value;
  if (input.dataset.search in state.pages) state.pages[input.dataset.search] = 1;
  render();
  const replacement = document.querySelector(
    `[data-search="${input.dataset.search}"]`,
  );
  replacement.focus();
  replacement.setSelectionRange(position, position);
});
// One small server counter covers every viewer and other users' committed changes.
// Defer while editing a form/search; the unchanged local counter retries afterwards.
let polling = false;
// A checkbox or list keeps focus after use. It defers updates only for a
// moment, long enough to choose from an open list; typing always defers them.
let controlUsed = 0;
for (const type of ["pointerdown", "keydown"])
  document.addEventListener(
    type,
    (event) => {
      if (event.target.closest?.("#content select, #content input"))
        controlUsed = Date.now();
    },
    true,
  );
// A model's window is no form: the page behind it and the window follow the project.
function workspaceEditing() {
  return (
    ($("#dialog").open && !windowKey) ||
    editing(document.activeElement, Date.now() - controlUsed)
  );
}
async function updateIfChanged() {
  if (polling || document.hidden || !state.user) return;
  polling = true;
  try {
    await refreshAssistant();
    if (!state.project) return;
    const projectId = state.project.id;
    const change = await api(`/projects/${projectId}/changes`);
    if (
      state.project?.id === projectId &&
      state.changeVersion !== change.version &&
      !workspaceEditing()
    ) {
      await refresh({ automatic: true });
    }
  } catch (error) {
    notice(error.message);
  } finally {
    polling = false;
  }
}
setInterval(updateIfChanged, 3000);

function showAssistant(open) {
  $("#workspace").classList.toggle("assistant-hidden", !open);
  $("#toggle-assistant").setAttribute("aria-expanded", String(open));
  $("#toggle-assistant").classList.toggle("active", open);
  syncAssistantOverlay();
  if (open) $("#chat-input").focus();
  else if ($("#assistant-panel").contains(document.activeElement))
    $("#toggle-assistant").focus();
}
const compactScreen = window.matchMedia("(max-width: 1199px)");
function syncAssistantOverlay() {
  const overlay =
    compactScreen.matches &&
    !$("#workspace").classList.contains("assistant-hidden");
  for (const el of document.querySelectorAll(
    ".sidebar, #workspace > main, .skip-link",
  ))
    el.inert = overlay;
}
compactScreen.addEventListener("change", () => {
  // Keep the page visible when a docked assistant would become an overlay.
  if (
    compactScreen.matches &&
    !$("#assistant-panel").contains(document.activeElement)
  ) {
    showAssistant(false);
    return;
  }
  syncAssistantOverlay();
});
$(".assistant-backdrop").addEventListener("click", () => showAssistant(false));
function closeNavigation() {
  $("#sidebar-content").classList.remove("mobile-open");
  $("#mobile-nav").setAttribute("aria-expanded", "false");
}
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || $("#dialog").open || !state.user) return;
  if ($("#sidebar-content").classList.contains("mobile-open")) {
    closeNavigation();
    $("#mobile-nav").focus();
  } else if (
    compactScreen.matches ||
    $("#assistant-panel").contains(document.activeElement)
  )
    showAssistant(false);
});
document.addEventListener("click", (event) => {
  if (!event.target.closest(".sidebar")) closeNavigation();
});
$("#toggle-assistant").addEventListener("click", () =>
  showAssistant($("#workspace").classList.contains("assistant-hidden")),
);
$("#close-assistant").addEventListener("click", () => {
  showAssistant(false);
  $("#toggle-assistant").focus();
});
if (window.innerWidth < 1200) showAssistant(false);
bindAssistantResize(
  $("#workspace"),
  $("#assistant-panel"),
  $("#assistant-resize"),
);

$("#mobile-nav").addEventListener("click", () => {
  const open = $("#sidebar-content").classList.toggle("mobile-open");
  $("#mobile-nav").setAttribute("aria-expanded", String(open));
});

staticIcons();
$("#logout").title = "Sign out";
$("#close-assistant").innerHTML = icon("close");
