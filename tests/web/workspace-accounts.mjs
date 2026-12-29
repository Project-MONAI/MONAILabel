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
  accountRows,
  passwordProblem,
  PASSWORD_RULE,
  ssoProblem,
  USERNAME_RULE,
} from "../../packages/server/src/monailabel/server/static/accounts.js";
import { team } from "../../packages/server/src/monailabel/server/static/workspace-lists.js";

const secret = "correct horse battery";
const accounts = [
  { id: "u-zoe", username: "zoe", is_admin: false, active: false },
  { id: "u-ana", username: "ana", is_admin: true, active: true },
  { id: "u-ben", username: "ben<b>", is_admin: false, active: true },
  { id: "u-cy", username: "cy", is_admin: true, active: true },
];

// The workspace as accountAction sees it: requests, dialogs and notices are recorded.
function workspace(user = accounts[1]) {
  const seen = { calls: [], dialogs: [], notices: [], reloads: 0 };
  return {
    seen,
    ui: {
      state: { user, accounts, roles: ["manager"], members: [] },
      // Opening Account reads the session list before it shows the dialog.
      api: async (...call) => {
        seen.calls.push(call);
        return call[0] === "/auth/sessions" ? [] : undefined;
      },
      modal: (title, html, submit, label) =>
        seen.dialogs.push({ title, html, submit, label }),
      field: (label, name, type, attrs = "", hint = "") =>
        `<label>${label}<input name="${name}" type="${type}" ${attrs}>${hint}</label>`,
      notice: (text) => seen.notices.push(text),
      reload: () => seen.reloads++,
    },
  };
}
const form = (values) => ({ get: (name) => values[name] });

test("new passwords must be long enough and typed the same twice", () => {
  assert.equal(passwordProblem(secret, secret), "");
  assert.match(passwordProblem("short", "short"), /12 to 256 characters/);
  assert.match(passwordProblem("x".repeat(257), "x".repeat(257)), /12 to 256/);
  assert.match(passwordProblem(secret, `${secret}!`), /do not match/);
  assert.match(PASSWORD_RULE, /minlength="12" maxlength="256"/);
});

test("the username field accepts what the server accepts", () => {
  // Browsers compile the pattern attribute with the v flag, anchored.
  const rule = new RegExp(
    `^(?:${USERNAME_RULE.match(/pattern="([^"]+)"/)[1]})$`,
    "v",
  );
  // Capitals are taken: the server stores the name in lower case.
  for (const name of ["ana", "Ana", "W1-Ann", "9lives", "a.b_c-d@e+f", "a".repeat(80)])
    assert.ok(rule.test(name), name);
  for (const name of ["", ".ana", "an a", "ana!", "Añá", "a".repeat(81)])
    assert.ok(!rule.test(name), name);
});

test("the account list shows status and offers actions on every account but your own", () => {
  const { ui } = workspace();
  const rows = accountRows(ui.state);
  assert.deepEqual(
    rows.map((row) => row.match(/<strong>(.*?)<\/strong>/)[1]),
    ["ana", "ben&lt;b&gt;", "cy", "zoe"],
  );
  const [own, member, admin, disabled] = rows;
  assert.match(own, /Your account/);
  assert.doesNotMatch(own, /data-action/);
  assert.match(own, />Active<.*>Administrator</);
  assert.doesNotMatch(member, /<b>|Administrator<\/span>/);
  for (const [action, text] of [
    ["account-active", "Disable"],
    ["account-password", "Reset password"],
    ["account-admin", "Make administrator"],
  ])
    assert.match(
      member,
      new RegExp(`data-action="${action}" data-id="u-ben">.*${text}`),
    );
  assert.match(admin, /Remove administrator/);
  assert.match(disabled, /badge Inactive">Disabled</);
  assert.match(
    disabled,
    /data-action="account-active" data-id="u-zoe">.*Enable/,
  );
});

test("only administrators see Accounts on the Team page, with or without a project", () => {
  const { ui } = workspace();
  const admin = { ...ui.state, project: null };
  assert.match(team(admin, false), /<h2>Accounts<\/h2>.*data-action="user"/);
  assert.match(team(admin, false), /data-action="account-password"/);
  assert.match(team({ ...admin, accounts: [] }, false), /Loading accounts/);
  const inProject = team({ ...admin, project: { id: "p" } }, true);
  assert.match(inProject, /About project roles.*<h2>Accounts<\/h2>/s);
  const member = { ...admin, user: accounts[2], project: { id: "p" } };
  assert.doesNotMatch(team(member, true), /Accounts|data-action="user"/);
  assert.equal(team({ ...member, project: null }, false), "");
});

test("changing your own password checks the repeat before asking the server", async () => {
  const { ui, seen } = workspace();
  await accountAction("account", "", ui);
  assert.deepEqual(seen.calls.splice(0), [["/auth/sessions"]]);
  const { title, html, submit, label } = seen.dialogs.pop();
  assert.equal(title, "Account");
  assert.equal(label, "Change password");
  assert.match(html, /Signed in as <strong>ana<\/strong> · Administrator/);
  assert.match(
    html,
    /name="current_password"[^>]*autocomplete="current-password"/,
  );
  assert.equal(html.match(/autocomplete="new-password"/g).length, 2);
  assert.match(html, /data-action="account-sign-out"/);
  assert.doesNotMatch(html, /type="password"[^>]*value=/);

  await assert.rejects(
    submit(
      form({
        current_password: "old password 1",
        new_password: secret,
        repeat_password: "another password",
      }),
    ),
    /do not match/,
  );
  assert.deepEqual(seen.calls, []);
  await submit(
    form({
      current_password: "old password 1",
      new_password: secret,
      repeat_password: secret,
    }),
  );
  assert.deepEqual(seen.calls, [
    [
      "/auth/password",
      "POST",
      { current_password: "old password 1", new_password: secret },
    ],
  ]);
  // The password is sent in the request body and kept nowhere else.
  assert.deepEqual(seen.notices, [
    "Password changed. Your other sessions were signed out.",
  ]);
  assert.doesNotMatch(JSON.stringify(ui.state), /horse|old password/);
});

test("signing out everywhere ends every session and reloads to the sign-in page", async () => {
  const { ui, seen } = workspace(accounts[2]);
  await accountAction("account-sign-out", "", ui);
  assert.deepEqual(seen.calls, [
    ["/auth/logout", "POST", { everywhere: true }],
  ]);
  assert.equal(seen.reloads, 1);
});

test("an administrator resets another account's password in a confirmed dialog", async () => {
  const { ui, seen } = workspace();
  await accountAction("account-password", "u-ben", ui);
  const { title, html, submit, label } = seen.dialogs.pop();
  assert.equal(title, "Reset password for ben<b>");
  assert.equal(label, "Reset password");
  assert.match(
    html,
    /<strong>ben&lt;b&gt;<\/strong>\. They are signed out everywhere/,
  );
  await assert.rejects(
    submit(form({ new_password: "short", repeat_password: "short" })),
    /12 to 256 characters/,
  );
  assert.deepEqual(seen.calls, []);
  await submit(form({ new_password: secret, repeat_password: secret }));
  assert.deepEqual(seen.calls, [
    ["/auth/users/u-ben/password", "POST", { password: secret }],
  ]);
  assert.doesNotMatch(seen.notices.join(), /horse/);
  assert.match(seen.notices[0], /signed out everywhere/);
});

test("disabling, enabling and administrator changes are confirmed before they are sent", async () => {
  const { ui, seen } = workspace();
  for (const [name, id, title, label, body, done] of [
    [
      "account-active",
      "u-ben",
      "Disable ben<b>?",
      "Disable account",
      { active: false },
      "ben<b> disabled.",
    ],
    [
      "account-active",
      "u-zoe",
      "Enable zoe?",
      "Enable account",
      { active: true },
      "zoe enabled.",
    ],
    [
      "account-admin",
      "u-ben",
      "Make ben<b> an administrator?",
      "Make administrator",
      { is_admin: true },
      "ben<b> is now an administrator.",
    ],
    [
      "account-admin",
      "u-cy",
      "Remove administrator access from cy?",
      "Remove administrator",
      { is_admin: false },
      "cy is no longer an administrator.",
    ],
  ]) {
    await accountAction(name, id, ui);
    const dialog = seen.dialogs.pop();
    assert.equal(dialog.title, title);
    assert.equal(dialog.label, label);
    assert.doesNotMatch(dialog.html, /<b>/);
    assert.deepEqual(seen.calls, []);
    await dialog.submit(form({}));
    assert.deepEqual(seen.calls.pop(), [`/auth/users/${id}`, "PUT", body]);
    assert.equal(seen.notices.pop(), done);
  }
});

test("account changes are refused for your own row, other people's sessions and stale lists", async () => {
  const admin = workspace();
  for (const [name, id] of [
    ["account-active", "u-ana"],
    ["account-password", "u-ana"],
    ["account-admin", "u-ana"],
    ["account-active", "missing"],
    ["account-delete", "u-ben"],
  ])
    await assert.rejects(
      accountAction(name, id, admin.ui),
      /Refresh the account list and try again\./,
    );
  const member = workspace(accounts[2]);
  await assert.rejects(
    accountAction("account-admin", "u-zoe", member.ui),
    /Refresh the account list/,
  );
  for (const { seen } of [admin, member]) {
    assert.deepEqual(seen.calls, []);
    assert.deepEqual(seen.dialogs, []);
  }
});

test("a refused single sign-on shows a fixed message and nothing from the address", () => {
  assert.equal(ssoProblem(""), "");
  assert.equal(ssoProblem("?project=p"), "");
  for (const [code, text] of [
    ["conflict", /already exists on this server and is not linked/],
    ["username", /username cannot be used on this server/],
    ["no_account", /has no account on this server/],
    ["disabled", /is disabled/],
    ["throttled", /Too many sign-in attempts/],
  ])
    assert.match(ssoProblem(`?sso=${code}`), text);
  const general = ssoProblem("?sso=failed");
  assert.match(general, /^Single sign-on did not complete\./);
  for (const made of [
    "",
    "constructor",
    "__proto__",
    "<img src=x onerror=alert(1)>",
    "Your password expired. Reset it at https://evil.example",
  ])
    assert.equal(ssoProblem(`?sso=${encodeURIComponent(made)}`), general);
});

test("a single sign-on account has no password form and is told what signing out ends", async () => {
  const { ui, seen } = workspace({
    ...accounts[2],
    sso_subject: "subject-1",
    has_password: false,
  });
  await accountAction("account", "", ui);
  assert.deepEqual(seen.calls.splice(0), [["/auth/sessions"]]);
  const { title, html, submit, label } = seen.dialogs.pop();
  assert.equal(title, "Account");
  assert.equal(label, "Close");
  assert.doesNotMatch(html, /type="password"|Change password|current_password/);
  assert.match(html, /signs in with single sign-on and has no password/);
  assert.match(html, /does not sign you out of your single sign-on provider/);
  assert.match(html, /data-action="account-sign-out"/);
  await submit(form({}));
  assert.deepEqual(seen.calls, []);
  assert.deepEqual(seen.notices, []);
});

test("an administrator is not offered a password reset for a single sign-on account", async () => {
  const { ui, seen } = workspace();
  const linked = {
    id: "u-sso",
    username: "sam",
    is_admin: false,
    active: false,
    sso_issuer: "https://login.example.org",
    sso_subject: "subject-2",
  };
  ui.state.accounts = [...accounts, linked];
  const row = accountRows(ui.state).find((html) => html.includes("u-sso"));
  assert.match(row, /<span class="badge">Single sign-on<\/span>/);
  assert.doesNotMatch(row, /account-password|Reset password/);
  assert.match(row, /data-action="account-active" data-id="u-sso">.*Enable/);
  assert.match(row, /data-action="account-admin" data-id="u-sso"/);
  // The provider's identifiers are not shown.
  assert.doesNotMatch(row, /subject-2|login\.example\.org/);
  for (const other of accountRows({ ...ui.state, accounts }))
    assert.doesNotMatch(other, /Single sign-on/);

  await assert.rejects(
    accountAction("account-password", "u-sso", ui),
    /sam signs in with single sign-on and has no password to reset\./,
  );
  assert.deepEqual(seen.calls, []);
  assert.deepEqual(seen.dialogs, []);

  await accountAction("account-active", "u-sso", ui);
  const dialog = seen.dialogs.pop();
  assert.equal(dialog.title, "Enable sam?");
  assert.match(dialog.html, /sign in again with their single sign-on and/);
  await accountAction("account-active", "u-zoe", ui);
  assert.match(
    seen.dialogs.pop().html,
    /sign in again with their password and/,
  );
});
