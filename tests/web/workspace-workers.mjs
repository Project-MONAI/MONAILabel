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
  workerAction,
  workerCommand,
  workerRows,
} from "../../packages/server/src/monailabel/server/static/workers.js";
import { team } from "../../packages/server/src/monailabel/server/static/workspace-lists.js";

const token = "mlw_0123456789abcdef0123456789abcdef_secret-part";
const admin = { id: "u-ana", username: "ana", is_admin: true };
const workers = [
  {
    id: "w-spark",
    name: "spark",
    created_at: "2030-01-02T03:04:05Z",
    created_by: "ana",
    last_seen_at: "2030-01-02T04:00:00Z",
    status: "online",
    version: "1.0.0",
    capabilities: {
      recipes: ["monai-unet", "nnunet-v2"],
      gpus: [{ name: "GB10 <img src=x onerror=alert(1)>", memory_mb: 122880 }],
      platform: 'Linux aarch64"><script>',
      versions: {},
    },
    task: { recipe: "nnunet-v2", job_id: "j1", progress: 0.42 },
  },
  {
    id: "w-box",
    name: "box <b>",
    created_at: "2030-01-01T00:00:00Z",
    created_by: "",
    last_seen_at: null,
    status: "never connected",
    version: "",
    capabilities: null,
    task: null,
  },
];

// The workspace as workerAction sees it: requests, dialogs and notices are recorded.
function workspace(user = admin, origin = "https://label.example:8000") {
  const seen = { calls: [], dialogs: [], notices: [], renders: 0, forgets: 0 };
  return {
    seen,
    ui: {
      state: { user, workers, accounts: [], roles: ["manager"], members: [] },
      api: async (...call) => {
        seen.calls.push(call);
        if (call[1] === "POST")
          return {
            worker: { ...workers[1], name: call[2].name },
            token,
            local_ca: origin.includes("own-ca"),
            version: "1.0.0",
          };
        return call[1] === "DELETE" ? { revoked: true } : [workers[0]];
      },
      modal: (title, html, submit, label) =>
        seen.dialogs.push({ title, html, submit, label }),
      field: (label, name, type, attrs = "", hint = "") =>
        `<label>${label}<input name="${name}" type="${type}" ${attrs}>${hint}</label>`,
      notice: (text) => seen.notices.push(text),
      render: () => seen.renders++,
      forget: () => seen.forgets++,
      origin,
    },
  };
}
const form = (values) => ({ get: (name) => values[name] });

test("the worker list shows status, capabilities and the current run, escaped", () => {
  const [box, spark] = workerRows({ workers });
  assert.match(box, /<strong>box &lt;b&gt;<\/strong>/);
  assert.match(box, />Never connected<.*Not reported yet.*Idle/s);
  assert.doesNotMatch(box, /Last seen| by /);
  assert.match(spark, /badge accepted">Online<.*Last seen/s);
  assert.match(spark, /monai-unet, nnunet-v2/);
  assert.match(spark, /120 GB · Linux aarch64.*MONAI Label 1\.0\.0/);
  assert.match(spark, /Training nnunet-v2 · 42%/);
  assert.match(spark, /Added .* by ana/);
  // What a worker says about itself never becomes markup.
  assert.doesNotMatch(box + spark, /<b>|<img|<script|aarch64">/);
  assert.match(spark, /GB10 &lt;img src=x onerror=alert\(1\)&gt;/);
  for (const [row, id] of [
    [box, "w-box"],
    [spark, "w-spark"],
  ])
    assert.match(
      row,
      new RegExp(`class="danger" data-action="worker-revoke" data-id="${id}"`),
    );
  assert.deepEqual(workerRows({}), []);
});

test("only administrators see Training workers on the Team page", () => {
  const { ui } = workspace();
  const page = team({ ...ui.state, project: null }, false);
  assert.match(
    page,
    /<h2>Accounts<\/h2>.*<h2>Training workers<\/h2>.*data-action="worker"/s,
  );
  assert.match(page, /images and annotations are copied to the worker/);
  assert.match(page, /data-action="worker-refresh".*data-action="worker-revoke"/s);
  // Without workers the section is a heading, a note and one button.
  const none = team({ ...ui.state, project: null, workers: [] }, false);
  assert.match(none, /Training workers.*data-action="worker"/s);
  assert.doesNotMatch(none, /worker-refresh|worker-revoke|<th scope="col">Now/);
  const member = { ...ui.state, user: { id: "u-ben", is_admin: false } };
  for (const project of [null, { id: "p" }])
    assert.doesNotMatch(
      team({ ...member, project }, Boolean(project)),
      /Training workers|data-action="worker/,
    );
});

test("creating a worker shows its token once with the command to run", async () => {
  const { ui, seen } = workspace();
  await workerAction("worker", "", ui);
  const [create] = seen.dialogs;
  assert.equal(create.title, "Add a training worker");
  assert.equal(create.label, "Create worker");
  assert.match(create.html, /name="name".*required maxlength="80"/);
  assert.match(create.html, /add only machines you control/);
  const next = await create.submit(form({ name: "  gpu <i>box</i> " }));
  assert.deepEqual(seen.calls, [
    ["/worker-tokens", "POST", { name: "gpu <i>box</i>" }],
  ]);
  // The token appears in the follow-up dialog only, never in the page state.
  assert.equal(seen.dialogs.length, 1);
  assert.doesNotMatch(JSON.stringify(ui.state), /mlw_/);
  assert.equal(seen.forgets, 0);
  next();
  // The page is asked to drop the dialog's content when it closes.
  assert.equal(seen.forgets, 1);
  const shown = seen.dialogs[1];
  assert.equal(shown.title, "Token for gpu <i>box</i>");
  assert.equal(shown.label, "Done");
  assert.equal(shown.html.split(token).length, 2);
  assert.match(shown.html, /shown once/);
  assert.match(shown.html, /this server's version \(1\.0\.0\)/);
  assert.match(
    shown.html,
    /read -rs MONAILABEL_WORKER_TOKEN &amp;&amp; export MONAILABEL_WORKER_TOKEN\nuv run monailabel worker --server https:\/\/label\.example:8000<\/pre>/,
  );
  // The command reads the token from the terminal: it is never part of a command line.
  assert.doesNotMatch(shown.html.split("<pre")[1], /mlw_/);
  assert.equal(await shown.submit(), true);
});

test("the command fits how this server is reached", () => {
  const secure = workerCommand("https://label.example", false);
  assert.deepEqual(secure.notes, []);
  assert.equal(
    secure.lines[1],
    "uv run monailabel worker --server https://label.example",
  );
  const own = workerCommand("https://own-ca.example:8443/#/team", true);
  assert.equal(
    own.lines[1],
    "uv run monailabel worker --server https://own-ca.example:8443 --ca-file ca.crt",
  );
  assert.match(own.notes.join(" "), /Copy \.tls\/ca\.crt/);
  for (const local of [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://[::1]:8000",
  ])
    assert.match(
      workerCommand(local, false).notes.join(" "),
      /use the address that machine reaches this server at/,
    );
  // Plain HTTP on a network is refused by the worker; the flag is never added for you.
  const plain = workerCommand("http://10.0.0.5:8000", false);
  assert.match(plain.notes.join(" "), /plain HTTP.*--insecure-http.*unencrypted/);
  assert.doesNotMatch(plain.lines.join(" "), /insecure/);
  assert.match(
    workerCommand("http://127.0.0.1.example", false).notes.join(" "),
    /plain HTTP/,
  );
});

test("revoking a worker asks first and names what happens to its run", async () => {
  const { ui, seen } = workspace();
  await workerAction("worker-revoke", "w-spark", ui);
  const [dialog] = seen.dialogs;
  assert.equal(dialog.title, "Revoke spark?");
  assert.equal(dialog.label, "Revoke worker");
  assert.match(dialog.html, /stops working at once.*returns to the queue/);
  assert.deepEqual(seen.calls, []);
  await dialog.submit();
  assert.deepEqual(seen.calls, [["/worker-tokens/w-spark", "DELETE"]]);
  assert.deepEqual(seen.notices, ["Revoked spark."]);
  await workerAction("worker-revoke", "w-box", ui);
  assert.match(seen.dialogs[1].html, /<strong>box &lt;b&gt;<\/strong>/);
  assert.doesNotMatch(seen.dialogs[1].html, /returns to the queue/);
  await assert.rejects(
    workerAction("worker-revoke", "w-gone", ui),
    /Refresh the worker list/,
  );
  await assert.rejects(workerAction("worker-other", "w-box", ui), /Refresh/);
});

test("refreshing reads the list again", async () => {
  const { ui, seen } = workspace();
  await workerAction("worker-refresh", "", ui);
  assert.deepEqual(seen.calls, [["/worker-tokens"]]);
  assert.deepEqual(ui.state.workers, [workers[0]]);
  assert.equal(seen.renders, 1);
});

test("an account that is not an administrator is offered nothing", async () => {
  const { ui, seen } = workspace({ id: "u-ben", is_admin: false });
  for (const name of ["worker", "worker-refresh", "worker-revoke"])
    await assert.rejects(
      workerAction(name, "w-spark", ui),
      /Only administrators/,
    );
  assert.deepEqual(seen.calls, []);
  assert.deepEqual(seen.dialogs, []);
});
