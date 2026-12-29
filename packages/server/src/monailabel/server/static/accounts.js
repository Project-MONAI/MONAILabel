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

// Your own password and sessions, and an administrator's account list.
// Passwords travel only in a request body: never in a URL, the workspace
// state, browser storage or the assistant transcript.
// The server stores a username in lower case, so the field takes capitals too.
export const USERNAME_HINT =
  "1 to 80 characters: letters, digits and . _ - @ +, starting with a letter or digit. Capitals are stored in lower case.";
export const USERNAME_RULE =
  'required maxlength="80" pattern="[A-Za-z0-9][A-Za-z0-9._@+\\-]{0,79}" autocomplete="off" autocapitalize="none" spellcheck="false"';
export const PASSWORD_RULE =
  'required minlength="12" maxlength="256" autocomplete="new-password"';
export const PASSWORD_HINT = "12 to 256 characters.";

export function passwordProblem(password, repeat) {
  if (password.length < 12 || password.length > 256)
    return "Use a password of 12 to 256 characters.";
  return password === repeat ? "" : "The two new passwords do not match.";
}

const newPassword = (field) =>
  field(
    "New password",
    "new_password",
    "password",
    PASSWORD_RULE,
    PASSWORD_HINT,
  ) +
  field("Repeat new password", "repeat_password", "password", PASSWORD_RULE);

function chosenPassword(form) {
  const password = form.get("new_password");
  const problem = passwordProblem(password, form.get("repeat_password"));
  if (problem) throw new Error(problem);
  return password;
}

// A refused single sign-on returns to the page with ?sso=<code>. Every message
// is one of these: nothing from the address is ever shown.
const SSO_PROBLEMS = {
  conflict:
    "An account with your username already exists on this server and is not linked to your single sign-on identity. Ask an administrator.",
  username:
    "Your single sign-on username cannot be used on this server. Ask an administrator.",
  no_account:
    "Your single sign-on identity has no account on this server. Ask an administrator.",
  disabled: "Your account on this server is disabled. Ask an administrator.",
  throttled: "Too many sign-in attempts. Try again in one minute.",
};

export function ssoProblem(search) {
  const code = new URLSearchParams(search).get("sso");
  if (code === null) return "";
  return Object.hasOwn(SSO_PROBLEMS, code)
    ? SSO_PROBLEMS[code]
    : "Single sign-on did not complete. Try again, or ask an administrator if it keeps failing.";
}

// An account made by single sign-on has no password on this server.
const singleSignOn = (account) => Boolean(account.sso_subject);

export function accountBadges(account) {
  return (
    `<span class="badge ${account.active === false ? "Inactive" : "accepted"}">${account.active === false ? "Disabled" : "Active"}</span>` +
    (account.is_admin ? ' <span class="badge">Administrator</span>' : "") +
    (singleSignOn(account) ? ' <span class="badge">Single sign-on</span>' : "")
  );
}

// Administrators change other accounts here. Their own password and sessions
// are under Account, where the current password is required.
export function accountRows(state) {
  return [...(state.accounts || [])]
    .sort((a, b) => a.username.localeCompare(b.username))
    .map(
      (u) =>
        `<tr><td><span class="member-initial" aria-hidden="true">${esc(Array.from(u.username)[0]?.toUpperCase())}</span><strong>${esc(u.username)}</strong></td><td>${accountBadges(u)}</td><td><div class="row-actions">${
          u.id === state.user.id
            ? '<span class="muted">Your account</span>'
            : button(
                u.active === false ? "Enable" : "Disable",
                "account-active",
                u.id,
              ) +
              (singleSignOn(u)
                ? ""
                : button("Reset password", "account-password", u.id)) +
              button(
                u.is_admin ? "Remove administrator" : "Make administrator",
                "account-admin",
                u.id,
              )
        }</div></td></tr>`,
    );
}

const when = (value) =>
  new Date(value).toLocaleString([], {
    dateStyle: "medium",
    timeStyle: "short",
  });

// One row per sign-in, token and viewer of this account. The server sends an
// id for each, never the token itself.
export function sessionRows(sessions) {
  return sessions.map(
    (s) =>
      `<tr><td><strong>${esc(s.label)}</strong>${s.current ? ' <span class="badge accepted">This session</span>' : ""}</td><td>${esc(when(s.created_at))}<small>Expires ${esc(when(s.expires_at))}</small></td><td><div class="row-actions">${button("Sign out", "account-session", s.id)}</div></td></tr>`,
  );
}

async function showAccount(ui, status = "") {
  const { state, api, modal, field, notice } = ui;
  const sessions = await api("/auth/sessions");
  const summary = `<p>Signed in as <strong>${esc(state.user.username)}</strong>${state.user.is_admin ? " · Administrator" : ""}.</p>
      <fieldset><legend>Sessions</legend><p class="muted">Where this account is signed in, including tokens and viewers. Signing one out also ends the tokens created from it.</p><p role="status" data-session-status>${esc(status)}</p><div class="table-wrap"><table class="compact-table"><thead><tr><th scope="col">Session</th><th scope="col">Started</th><th scope="col">Actions</th></tr></thead><tbody>${sessionRows(sessions).join("")}</tbody></table></div><div class="toolbar">${button("Sign out everywhere", "account-sign-out")}</div></fieldset>`;
  // The server reports whether this account has a password to change.
  if (state.user.has_password === false)
    return modal(
      "Account",
      `${summary}
      <p class="muted">This account signs in with single sign-on and has no password on this server. Signing out here does not sign you out of your single sign-on provider.</p>`,
      async () => true,
      "Close",
    );
  return modal(
    "Account",
    `${summary}
      <fieldset><legend>Change password</legend><input type="text" name="username" autocomplete="username" value="${esc(state.user.username)}" hidden>${field("Current password", "current_password", "password", 'required maxlength="256" autocomplete="current-password"')}${newPassword(field)}<small>Your other sessions and tokens are signed out. This browser stays signed in.</small></fieldset>`,
    async (form) => {
      await api("/auth/password", "POST", {
        current_password: form.get("current_password"),
        new_password: chosenPassword(form),
      });
      notice("Password changed. Your other sessions were signed out.");
    },
    "Change password",
  );
}

export async function accountAction(name, id, ui) {
  const { state, api, modal, field, notice } = ui;
  if (name === "account-sign-out") {
    // Ends every session and token of this account, including this one.
    await api("/auth/logout", "POST", { everywhere: true });
    return ui.reload();
  }
  if (name === "account") return showAccount(ui);
  if (name === "account-session") {
    if (!/^[0-9a-f]{64}$/.test(id))
      throw new Error("Open Account again and choose a session.");
    let ended;
    try {
      ended = await api(`/auth/sessions/${id}`, "DELETE");
    } catch (error) {
      if (error.status !== 404) throw error;
      // It expired or was signed out elsewhere since the list was read.
      return showAccount(ui, "That session had already ended.");
    }
    // Ending the session this page uses signs the page out.
    if (ended.current) return ui.reload();
    return showAccount(
      ui,
      "Signed out that session and the tokens created from it.",
    );
  }
  const account = (state.accounts || []).find((u) => u.id === id);
  if (
    !["account-password", "account-active", "account-admin"].includes(name) ||
    !state.user.is_admin ||
    !account ||
    account.id === state.user.id
  )
    throw new Error("Refresh the account list and try again.");
  const who = `<strong>${esc(account.username)}</strong>`;
  if (name === "account-password" && singleSignOn(account))
    throw new Error(
      `${account.username} signs in with single sign-on and has no password to reset.`,
    );
  if (name === "account-password")
    return modal(
      `Reset password for ${account.username}`,
      `<p>Set a new password for ${who}. They are signed out everywhere and sign in again with the new password.</p>${newPassword(field)}`,
      async (form) => {
        await api(`/auth/users/${account.id}/password`, "POST", {
          password: chosenPassword(form),
        });
        notice(
          `Password reset for ${account.username}. They were signed out everywhere.`,
        );
      },
      "Reset password",
    );
  const disable = account.active !== false;
  const [title, text, change, label, done] =
    name === "account-active"
      ? disable
        ? [
            `Disable ${account.username}?`,
            `${who} can no longer sign in or use the workspace. Their annotations, reviews and project roles are kept, and the account can be enabled again.`,
            { active: false },
            "Disable account",
            "disabled",
          ]
        : [
            `Enable ${account.username}?`,
            `${who} can sign in again with their ${singleSignOn(account) ? "single sign-on" : "password"} and project roles.`,
            { active: true },
            "Enable account",
            "enabled",
          ]
      : account.is_admin
        ? [
            `Remove administrator access from ${account.username}?`,
            `${who} keeps the account and its project roles, but can no longer open every project or manage accounts.`,
            { is_admin: false },
            "Remove administrator",
            "is no longer an administrator",
          ]
        : [
            `Make ${account.username} an administrator?`,
            `${who} will be able to open every project, manage all accounts, and add DICOM servers and custom model endpoints.`,
            { is_admin: true },
            "Make administrator",
            "is now an administrator",
          ];
  return modal(
    title,
    `<p>${text}</p>`,
    async () => {
      await api(`/auth/users/${account.id}`, "PUT", change);
      notice(`${account.username} ${done}.`);
    },
    label,
  );
}
