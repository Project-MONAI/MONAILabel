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

import { watchDesktop } from "./desktop-lifecycle.js";
import { accountChanged, accountHeaders } from "./ui.js";
import {
  endPrompt,
  sessionDetails,
  viewerNames as names,
} from "./desktop-sessions.js";

const identifier = location.pathname.split("/")[2];
const status = document.querySelector("#status");

if (identifier) {
  window.addEventListener("pagehide", () => {
    navigator.sendBeacon(`/api/desktops/${identifier}/close-tab`);
  });
}

// Read once: a later sign-in on this browser must not act through this page.
let account = "";
let username = "";
async function request(path, method = "GET") {
  const response = await fetch(`/api/desktops${path}`, {
    method,
    headers: accountHeaders(account),
  });
  if (response.status === 401)
    throw new Error("Sign in to MONAI Label, then reopen this session.");
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    // Another account signed in from this browser: show its own sessions.
    if (accountChanged(response.status, detail)) location.reload();
    throw new Error(detail || "The desktop is unavailable.");
  }
  return response.status === 204 ? null : response.json();
}

async function end(session) {
  if (!confirm(endPrompt(session, username))) return;
  await request(`/${session.id}`, "DELETE");
  location.assign("/desktop");
}

function report(error) {
  const message = document.querySelector("#error");
  status.textContent = "";
  document.querySelector("header").hidden = false;
  message.textContent = error.message;
  message.hidden = false;
}

function fitDesktop(frame, viewer) {
  const viewport = document.querySelector("#viewport");
  // Native applications have minimum window sizes. On smaller screens, keep
  // their controls reachable while matching the browser's aspect ratio.
  const minimum = viewer === "slicer" ? [1440, 900] : [960, 800];
  const observer = new ResizeObserver(() => {
    const { width, height } = viewport.getBoundingClientRect();
    if (!width || !height) return;
    const scale = Math.min(1, width / minimum[0], height / minimum[1]);
    frame.style.width = `${Math.ceil(width / scale)}px`;
    frame.style.height = `${Math.ceil(height / scale)}px`;
    frame.style.transform = `scale(${scale})`;
  });
  observer.observe(viewport);
}

async function start() {
  const me = await fetch("/api/auth/me");
  if (me.ok) ({ id: account, username } = await me.json());
  if (identifier) {
    const info = await request(`/${identifier}`);
    document.title = `${names[info.viewer]} — MONAI Label`;
    const frame = document.querySelector("#display");
    document.querySelector("#viewport").hidden = false;
    fitDesktop(frame, info.viewer);
    const destination = info.mode === "review" ? "/reviews" : "/datasets";
    watchDesktop(
      frame,
      identifier,
      `${destination}?project=${info.project_id}`,
    );
    frame.src = `/desktop/${identifier}/client/vnc.html`;
  } else {
    document.querySelector("header").hidden = false;
    document.querySelector("#sessions").hidden = false;
    const sessions = await request("");
    status.textContent = sessions.length
      ? ""
      : "No running sessions. Open Slicer or QuPath from Datasets.";
    for (const session of sessions) {
      const row = document.createElement("div");
      row.className = "session";
      const link = document.createElement(session.url ? "a" : "span");
      if (session.url) link.href = session.url;
      const sample = document.createElement("strong");
      sample.textContent = session.name;
      const details = document.createElement("small");
      details.textContent = sessionDetails(session);
      link.append(sample, details);
      const button = document.createElement("button");
      button.textContent = "End session";
      button.onclick = () => end(session).catch(report);
      row.append(link, button);
      document.querySelector("#list").append(row);
    }
  }
}
start().catch(report);
