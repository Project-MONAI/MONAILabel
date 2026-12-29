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

import { escapeHTML as esc, button } from "./ui.js";

// Training workers, for administrators. A worker's token is shown once, in the
// dialog that follows its creation, and is kept nowhere else on this page.
// What a worker reports about itself is text from another machine: every
// value is escaped.
export const WORKERS_NOTE =
  "Machines that train this server's runs. A run's images and annotations are copied to the worker that trains it, so add only machines you control. Without a connected worker, training runs on this server.";

const when = (value) =>
  new Date(value).toLocaleString([], {
    dateStyle: "medium",
    timeStyle: "short",
  });

const STATUS = {
  online: '<span class="badge accepted">Online</span>',
  offline: '<span class="badge">Offline</span>',
};

function capabilities(worker) {
  const reported = worker.capabilities;
  if (!reported) return '<span class="muted">Not reported yet</span>';
  const gpus = (reported.gpus || []).map(
    (gpu) => `${gpu.name} · ${Math.round(gpu.memory_mb / 1024)} GB`,
  );
  return (
    `${esc((reported.recipes || []).join(", ") || "No recipes")}` +
    `<small>${esc(gpus.join("; ") || "No GPU")} · ${esc(reported.platform)}${worker.version ? ` · MONAI Label ${esc(worker.version)}` : ""}</small>`
  );
}

export function workerRows(state) {
  return [...(state.workers || [])]
    .sort((a, b) => a.name.localeCompare(b.name))
    .map(
      (w) =>
        `<tr><td><strong>${esc(w.name)}</strong><small>Added ${esc(when(w.created_at))}${w.created_by ? ` by ${esc(w.created_by)}` : ""}</small></td><td>${STATUS[w.status] || '<span class="badge">Never connected</span>'}${w.last_seen_at ? `<small>Last seen ${esc(when(w.last_seen_at))}</small>` : ""}</td><td>${capabilities(w)}</td><td>${
          w.task
            ? `Training ${esc(w.task.recipe)} · ${Math.round(w.task.progress * 100)}%`
            : '<span class="muted">Idle</span>'
        }</td><td><div class="row-actions">${button("Revoke", "worker-revoke", w.id, "danger")}</div></td></tr>`,
    );
}

const loopback = (host) =>
  host === "localhost" ||
  host === "[::1]" ||
  /^127(\.\d{1,3}){3}$/.test(host);

// The commands for the worker machine. The first line reads the token without
// echoing it, which keeps it out of the terminal and the shell history.
export function workerCommand(origin, localCA) {
  const address = new URL(origin);
  const notes = [];
  if (loopback(address.hostname))
    notes.push(
      "This page is open on the server's own machine. On another machine, use the address that machine reaches this server at.",
    );
  else if (address.protocol !== "https:")
    notes.push(
      "This server is reached over plain HTTP, which the worker refuses for another machine. Serve the workspace over HTTPS, or add --insecure-http on a network you trust: the token and the training data then travel unencrypted.",
    );
  if (localCA)
    notes.push(
      "This server signs its certificate with its own certificate authority. Copy .tls/ca.crt from the server's workspace folder to the worker first.",
    );
  return {
    lines: [
      "read -rs MONAILABEL_WORKER_TOKEN && export MONAILABEL_WORKER_TOKEN",
      `uv run monailabel worker --server ${address.origin}${localCA ? " --ca-file ca.crt" : ""}`,
    ],
    notes,
  };
}

function showToken(ui, created) {
  const { lines, notes } = workerCommand(ui.origin, created.local_ca);
  ui.modal(
    `Token for ${created.worker.name}`,
    `<p>Copy this token now. It is shown once: the server keeps only a hash of it.</p>
      <label><span>Worker token</span><textarea class="code" name="worker_token" rows="2" readonly spellcheck="false" aria-label="Worker token">${esc(created.token)}</textarea></label>
      <p>On the worker machine, in a MONAI Label checkout of this server's version (${esc(created.version)}) set up with <code>uv sync</code>, run:</p>
      <pre class="code">${esc(lines.join("\n"))}</pre>
      <p class="muted">The first line waits for the token: paste it and press Enter. ${esc(notes.join(" "))}</p>`,
    async () => true,
    "Done",
  );
  // However the dialog is closed, the token leaves the page with it.
  ui.forget();
}

export async function workerAction(name, id, ui) {
  const { state, api, modal, field, notice } = ui;
  if (!state.user?.is_admin)
    throw new Error("Only administrators manage training workers.");
  if (name === "worker-refresh") {
    state.workers = await api("/worker-tokens");
    return ui.render();
  }
  if (name === "worker")
    return modal(
      "Add a training worker",
      `<p>${esc(WORKERS_NOTE)}</p>${field("Name", "name", "text", 'required maxlength="80" autocomplete="off" placeholder="e.g. gpu-box"', "Shown in the worker list and in the log of each run it trains.")}`,
      async (form) => {
        const created = await api("/worker-tokens", "POST", {
          name: String(form.get("name")).trim(),
        });
        // The token dialog opens once this one has closed.
        return () => showToken(ui, created);
      },
      "Create worker",
    );
  const worker = (state.workers || []).find((w) => w.id === id);
  if (name !== "worker-revoke" || !worker)
    throw new Error("Refresh the worker list and try again.");
  return modal(
    `Revoke ${worker.name}?`,
    `<p>The token of <strong>${esc(worker.name)}</strong> stops working at once.${worker.task ? " The run it is training returns to the queue: another worker takes it, or it trains on this server." : ""} To connect the machine again, add it as a new worker.</p>`,
    async () => {
      await api(`/worker-tokens/${worker.id}`, "DELETE");
      notice(`Revoked ${worker.name}.`);
    },
    "Revoke worker",
  );
}
