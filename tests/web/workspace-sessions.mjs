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
  accountAction,
  sessionRows,
} from "../../packages/server/src/monailabel/server/static/accounts.js";

const id = (letter) => letter.repeat(64);
const session = (letter, label, current = false) => ({
  id: id(letter),
  label,
  created_at: "2030-01-02T08:00:00Z",
  expires_at: "2030-01-02T20:00:00Z",
  current,
});
const listed = [
  session("a", "Password sign-in", true),
  session("b", "API token"),
  session("c", "Slicer <b>viewer</b>"),
];

// The page as accountAction sees it. The server answers from `sessions` and
// forgets a session once it is ended.
function workspace(sessions = listed) {
  const seen = { calls: [], dialogs: [], notices: [], reloads: 0 };
  const server = { sessions: [...sessions], refuse: null };
  return {
    seen,
    server,
    ui: {
      state: { user: { id: "u", username: "ana", is_admin: false } },
      api: async (path, method = "GET") => {
        seen.calls.push([path, method]);
        if (path === "/auth/sessions") return server.sessions;
        const ended = server.sessions.find(
          (s) => path === `/auth/sessions/${s.id}`,
        );
        if (server.refuse || !ended)
          throw Object.assign(new Error("Session not found."), {
            status: server.refuse || 404,
          });
        server.sessions = server.sessions.filter((s) => s !== ended);
        return { signed_out: true, current: ended.current };
      },
      modal: (title, html, submit, label) =>
        seen.dialogs.push({ title, html, submit, label }),
      field: (label, name) => `<label>${label}<input name="${name}"></label>`,
      notice: (text) => seen.notices.push(text),
      reload: () => seen.reloads++,
    },
  };
}

test("each session is one row with its label, times and its own Sign out", () => {
  const rows = sessionRows(listed);
  assert.equal(rows.length, 3);
  const [current, token, viewer] = rows;
  assert.match(current, /<strong>Password sign-in<\/strong>/);
  assert.match(current, /This session/);
  assert.doesNotMatch(token, /This session/);
  assert.match(token, /<strong>API token<\/strong>/);
  // A label is text, whatever it contains.
  assert.match(viewer, /Slicer &lt;b&gt;viewer&lt;\/b&gt;/);
  assert.doesNotMatch(viewer, /<b>/);
  for (const [row, letter] of [
    [current, "a"],
    [token, "b"],
    [viewer, "c"],
  ]) {
    assert.match(
      row,
      new RegExp(
        `data-action="account-session" data-id="${id(letter)}">.*Sign out`,
      ),
    );
    assert.match(row, /Expires /);
    assert.match(row, /2030/);
  }
});

test("Account lists the sessions the server reports, with both ways to sign out", async () => {
  const { ui, seen } = workspace();
  await accountAction("account", "", ui);
  assert.deepEqual(seen.calls, [["/auth/sessions", "GET"]]);
  const { title, html } = seen.dialogs.pop();
  assert.equal(title, "Account");
  assert.match(html, /<legend>Sessions<\/legend>/);
  assert.equal(html.match(/data-action="account-session"/g).length, 3);
  assert.equal(html.match(/This session/g).length, 1);
  assert.match(html, /data-action="account-sign-out"/);
  assert.match(html, /<legend>Change password<\/legend>/);

  // A failed read leaves the page as it was instead of an empty list.
  const offline = workspace();
  offline.ui.api = async () => {
    throw new Error("Cannot reach the server.");
  };
  await assert.rejects(
    accountAction("account", "", offline.ui),
    /Cannot reach/,
  );
  assert.deepEqual(offline.seen.dialogs, []);
});

test("signing out another session keeps this page signed in and shows the new list", async () => {
  const { ui, seen } = workspace();
  await accountAction("account-session", id("b"), ui);
  assert.deepEqual(seen.calls, [
    [`/auth/sessions/${id("b")}`, "DELETE"],
    ["/auth/sessions", "GET"],
  ]);
  assert.equal(seen.reloads, 0);
  const { html } = seen.dialogs.pop();
  assert.match(
    html,
    /role="status"[^>]*>Signed out that session and the tokens created from it\./,
  );
  assert.equal(html.match(/data-action="account-session"/g).length, 2);
  assert.doesNotMatch(html, new RegExp(id("b")));
});

test("signing out the session this page uses reloads to the sign-in page", async () => {
  const { ui, seen } = workspace();
  await accountAction("account-session", id("a"), ui);
  assert.deepEqual(seen.calls, [[`/auth/sessions/${id("a")}`, "DELETE"]]);
  assert.equal(seen.reloads, 1);
  assert.deepEqual(seen.dialogs, []);
});

test("a session that already ended is reported, and other refusals are not hidden", async () => {
  const gone = workspace(listed.slice(0, 2));
  await accountAction("account-session", id("c"), gone.ui);
  assert.equal(gone.seen.reloads, 0);
  assert.match(
    gone.seen.dialogs.pop().html,
    /role="status"[^>]*>That session had already ended\./,
  );

  const refused = workspace();
  refused.server.refuse = 403;
  await assert.rejects(
    accountAction("account-session", id("b"), refused.ui),
    /Session not found/,
  );
  assert.deepEqual(refused.seen.dialogs, []);
  assert.equal(refused.seen.reloads, 0);
});

test("only a session id from the list is ever sent", async () => {
  const { ui, seen } = workspace();
  for (const bad of [
    "",
    "../users/u-ben",
    id("a").slice(1),
    `${id("a")}/x`,
    id("A"),
    id("g"),
  ])
    await assert.rejects(
      accountAction("account-session", bad, ui),
      /Open Account again and choose a session\./,
    );
  assert.deepEqual(seen.calls, []);
  assert.deepEqual(seen.dialogs, []);
});
