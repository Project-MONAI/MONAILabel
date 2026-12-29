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
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(
  new URL(
    "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/drafts.js",
    import.meta.url,
  ),
);
const { maskRecovery, guardLeaving, settled } = await import(
  `data:text/javascript;base64,${source.toString("base64")}`
);
const { api } = await import(
  "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/api.js"
);

const conflict = (message) =>
  Object.assign(new Error(message), { status: 409 });

// The request handler follows the server's draft rules: one slot per account,
// a compare-and-swap version and a base revision that must be current.
function fixture(draft = null, review = true) {
  const state = {
    mask: new Uint8Array(2),
    requests: [],
    statuses: [],
    draft,
    revision: 3,
    user: "editor",
  };
  state.saves = () => state.requests.filter((r) => r.headers);
  state.recovery = maskRecovery({
    asset: { id: "sample", revision: 3 },
    review,
    retryDelay: 5,
    read: () => state.mask.slice(),
    write: (mask) => {
      state.mask = mask;
    },
    notify: (status) => {
      state.status = status;
      state.statuses.push(status.message);
    },
    request: async (path, body, raw, headers) => {
      state.requests.push({ path, body, headers });
      if (state.offline) throw new TypeError("Failed to fetch");
      if (state.failure) throw state.failure;
      if (raw) return state.content || new Uint8Array([1, 0]);
      if (!body)
        return path === "/assets/sample"
          ? { id: "sample", revision: state.revision }
          : { user_id: state.user, draft: state.draft };
      if (path.includes("discard-draft")) {
        if (!path.includes(`/drafts/${state.draft?.id}/`))
          throw conflict("This draft has changed or was discarded.");
        state.draft = null;
        return;
      }
      const base = Number(path.match(/base_revision=(\d+)/)[1]);
      if (headers["X-Draft-Owner"] !== state.user)
        throw conflict("Account changed. Reopen the viewer.");
      if (base !== state.revision)
        throw conflict("A newer revision was submitted.");
      if (
        (state.draft?.id || "new") !== headers["X-Draft-Version"] ||
        (state.draft && state.draft.base_revision !== base)
      )
        throw conflict("A different draft was saved.");
      state.draft = { id: "v" + state.requests.length, base_revision: base };
      state.content = body;
      if (state.lose) {
        // The server saved the draft, but its reply never arrives.
        state.lose = false;
        throw new TypeError("Failed to fetch");
      }
      return state.draft;
    },
  });
  return state;
}
// Most cases start after the viewer has read its draft slot.
async function connected(draft, review) {
  const state = fixture(draft, review);
  await state.recovery.save();
  return state;
}
async function until(check, text) {
  const deadline = Date.now() + 3000;
  while (!check()) {
    assert.ok(Date.now() < deadline, "Timed out waiting for " + text);
    await new Promise((resolve) => setTimeout(resolve, 2));
  }
}
const edit = async (s, index = 0) => {
  s.mask[index] = 1;
  s.recovery.changed();
  await s.recovery.save();
};

for (const base_revision of [2, 3]) {
  test(`an unrestored revision ${base_revision} draft pauses saving, says so, and is replaced only on request`, async () => {
    const s = fixture({ id: "earlier", base_revision });
    await s.recovery.save();
    assert.match(s.status.message, /New edits are not being saved/);
    assert.match(
      s.status.message,
      base_revision === 3 ? /Restore it, or replace it/ : /My Work.*replace it/,
    );
    assert.equal(s.status.paused, true);
    assert.equal(s.status.recoverable, base_revision === 3);
    await edit(s);
    await edit(s, 1);
    assert.equal(s.saves().length, 0);
    assert.equal(s.draft.id, "earlier");
    assert.equal(s.recovery.unsaved, true);
    assert.ok(s.statuses.every((text) => !/saved$|pending/.test(text)));
    assert.match(s.status.message, /New edits are not being saved/);

    await s.recovery.replace();
    await until(() => s.status.message === "Private draft saved", "the save");
    assert.match(s.requests.at(-2).path, /drafts\/earlier\/discard-draft/);
    assert.equal(s.saves().at(-1).headers["X-Draft-Version"], "new");
    assert.deepEqual([...s.saves().at(-1).body], [1, 1]);
    assert.equal(s.status.paused, false);
    assert.equal(s.recovery.unsaved, false);
    s.recovery.close();
  });
}

test("replacing an earlier draft without local edits only frees the slot", async () => {
  const s = fixture({ id: "earlier", base_revision: 2 });
  await s.recovery.replace();
  await until(() => s.status.message === "", "the empty status");
  assert.equal(s.draft, null);
  assert.equal(s.saves().length, 0);
  assert.equal(s.recovery.unsaved, false);
  await edit(s);
  assert.equal(s.status.message, "Private draft saved");
});

test("a generated mask never loads over local edits and the pause is explained", async () => {
  const s = fixture(
    { id: "generated", base_revision: 3, prepared: true, proposal_id: "p" },
    false,
  );
  s.mask[1] = 1;
  s.recovery.changed();
  await s.recovery.save();
  assert.deepEqual([...s.mask], [0, 1]);
  assert.match(s.status.message, /New edits are not being saved/);
  assert.equal(s.status.recoverable, true);
});

test("a failed save is retried with backoff until it succeeds", async () => {
  const s = await connected();
  s.offline = true;
  await edit(s);
  assert.equal(s.status.message, "Draft not synced. Failed to fetch Retrying…");
  assert.equal(s.recovery.unsaved, true);
  await until(() => s.saves().length >= 3, "two retries");
  s.offline = false;
  await until(() => s.status.message === "Private draft saved", "the save");
  assert.deepEqual([...s.saves().at(-1).body], [1, 0]);
  assert.equal(s.recovery.unsaved, false);
  const count = s.requests.length;
  await new Promise((resolve) => setTimeout(resolve, 40));
  assert.equal(s.requests.length, count);
});

test("the first slot request is retried and edits made meanwhile are saved", async () => {
  const s = fixture();
  s.offline = true;
  s.mask[0] = 1;
  s.recovery.changed();
  await until(() => s.requests.length >= 3, "slot retries");
  assert.match(s.status.message, /^Draft not synced\. .*Retrying…$/);
  assert.equal(s.saves().length, 0);
  assert.equal(s.recovery.unsaved, true);
  s.offline = false;
  await until(() => s.status.message === "Private draft pending…", "the slot");
  await s.recovery.save();
  assert.equal(s.status.message, "Private draft saved");
  assert.equal(s.saves()[0].headers["X-Draft-Owner"], "editor");
});

test("an expired session keeps retrying and saves after signing in again", async () => {
  const s = await connected();
  s.failure = Object.assign(new Error("Sign in to MONAI Label."), {
    status: 401,
  });
  await edit(s);
  assert.match(s.status.message, /Sign in to MONAI Label\. Retrying…$/);
  s.failure = null;
  await until(() => s.status.message === "Private draft saved", "the save");
});

test("a rejected mask is not resent until the next edit", async () => {
  const s = await connected();
  s.failure = Object.assign(new Error("Draft contains unknown labels."), {
    status: 400,
  });
  await edit(s);
  assert.equal(
    s.status.message,
    "Draft not synced. Draft contains unknown labels.",
  );
  await new Promise((resolve) => setTimeout(resolve, 40));
  assert.equal(s.saves().length, 1);
  s.failure = null;
  await edit(s, 1);
  assert.equal(s.status.message, "Private draft saved");
});

test("after a conflict the slot is read again and another viewer's draft is never overwritten silently", async () => {
  const s = await connected();
  await edit(s);
  s.draft = { id: "other-viewer", base_revision: 3 };
  await edit(s, 1);
  assert.match(
    s.status.message,
    /^Another tab or viewer saved a different draft\./,
  );
  assert.match(s.status.message, /New edits are not being saved/);
  assert.equal(s.status.paused, true);
  const sent = s.saves().length;
  s.mask[0] = 0;
  s.recovery.changed();
  await s.recovery.save();
  await new Promise((resolve) => setTimeout(resolve, 40));
  assert.equal(s.saves().length, sent);
  assert.equal(s.draft.id, "other-viewer");
  assert.equal(s.recovery.unsaved, true);

  await s.recovery.replace();
  await until(() => s.status.message === "Private draft saved", "the save");
  assert.equal(s.saves().at(-1).headers["X-Draft-Version"], "new");
  assert.deepEqual([...s.saves().at(-1).body], [0, 1]);
});

test("a draft discarded elsewhere frees the slot instead of failing forever", async () => {
  const s = await connected();
  await edit(s);
  s.draft = null;
  await edit(s, 1);
  await until(() => s.status.message === "Private draft saved", "the save");
  assert.deepEqual(
    s.saves().map((r) => r.headers["X-Draft-Version"]),
    ["new", "v2", "new"],
  );
});

test("a revision submitted elsewhere stops saving with a plain, lasting message", async () => {
  const s = await connected();
  await edit(s);
  s.revision = 4;
  await edit(s, 1);
  assert.match(s.status.message, /^A newer revision was submitted\./);
  assert.match(s.status.message, /not being saved and cannot be submitted/);
  const sent = s.saves().length;
  s.mask[0] = 0;
  s.recovery.changed();
  await s.recovery.save();
  await new Promise((resolve) => setTimeout(resolve, 40));
  assert.equal(s.saves().length, sent);
  assert.match(s.status.message, /^A newer revision was submitted\./);
  assert.equal(s.recovery.unsaved, true);
});

test("this viewer's own submission is not mistaken for a newer revision", async () => {
  const s = await connected();
  await edit(s);
  // The submission lands on the server before a queued save reaches it.
  s.revision = 4;
  await edit(s, 1);
  assert.match(s.status.message, /^A newer revision was submitted\./);
  await s.recovery.submitted({ revision: 4 }, s.mask);
  assert.equal(s.status.message, "");
  assert.equal(s.draft, null);
  assert.equal(s.recovery.unsaved, false);
  s.mask[0] = 0;
  s.recovery.changed();
  await s.recovery.save();
  assert.equal(s.status.message, "Private draft saved");
  assert.match(s.saves().at(-1).path, /base_revision=4$/);
});

test("a failed cleanup after submission is retried and never reported as saved", async () => {
  const s = await connected();
  await edit(s);
  s.revision = 4;
  s.offline = true;
  await s.recovery.submitted({ revision: 4 }, s.mask);
  assert.equal(s.status.message, "Draft not synced. Failed to fetch Retrying…");
  assert.equal(s.draft.id, "v2");
  s.offline = false;
  await until(() => s.draft === null, "the cleanup");
  await until(() => s.status.message === "", "the empty status");
  assert.equal(s.saves().length, 1);
  await edit(s, 1);
  assert.equal(s.status.message, "Private draft saved");
  assert.equal(s.saves().at(-1).headers["X-Draft-Version"], "new");
});

test("submitting clears the leave warning while an unrestored draft stays paused", async () => {
  const s = fixture({ id: "earlier", base_revision: 3 });
  await edit(s);
  assert.equal(s.recovery.unsaved, true);
  s.revision = 4;
  await s.recovery.submitted({ revision: 4 }, s.mask);
  assert.equal(s.recovery.unsaved, false);
  assert.equal(s.draft.id, "earlier");
  assert.match(s.status.message, /older draft is kept in My Work/);
  assert.match(s.status.message, /New edits are not being saved/);
  assert.equal(s.status.recoverable, false);
  assert.equal(s.status.paused, true);
});

test("leaving asks for confirmation only while edits exist only in the viewer", () => {
  const target = new EventTarget();
  let unsaved = true;
  const leave = () => {
    const event = new Event("beforeunload", { cancelable: true });
    target.dispatchEvent(event);
    return event.defaultPrevented;
  };
  const unguard = guardLeaving(target, () => unsaved);
  assert.equal(leave(), true);
  unsaved = false;
  assert.equal(leave(), false);
  unsaved = true;
  unguard();
  assert.equal(leave(), false);
});

test("a refused request keeps its status and an expired session says how to continue", async () => {
  const original = globalThis.fetch;
  const refuse = (status, detail) => {
    globalThis.fetch = async () => ({
      ok: false,
      status,
      json: async () => ({ detail }),
    });
  };
  try {
    refuse(401, "Not authenticated");
    const expired = await api("/assets/source").catch((error) => error);
    assert.equal(expired.status, 401);
    assert.equal(
      expired.message,
      "Sign in to MONAI Label in another tab, then continue here. Edits in this viewer are kept.",
    );
    refuse(409, "A different draft was saved.");
    const refused = await api(
      "/assets/source/mask-draft?mode=annotation",
      new Uint8Array(1),
    ).catch((error) => error);
    assert.equal(refused.status, 409);
    assert.equal(refused.message, "A different draft was saved.");
  } finally {
    globalThis.fetch = original;
  }
});

test("a save whose reply was lost is recognised as this viewer's own draft", async () => {
  const s = await connected();
  s.lose = true;
  await edit(s);
  assert.equal(s.status.message, "Draft not synced. Failed to fetch Retrying…");
  const committed = s.draft.id;
  // The retry names the version from before the lost reply and is refused.
  await until(() => s.status.message === "Private draft saved", "the save");
  assert.deepEqual(
    s.saves().map((r) => r.headers["X-Draft-Version"]),
    ["new", "new", committed],
  );
  assert.ok(s.statuses.every((text) => !/Another tab or viewer/.test(text)));
  assert.equal(s.status.paused, false);
  assert.equal(s.recovery.unsaved, false);
  await edit(s, 1);
  assert.equal(s.status.message, "Private draft saved");
  assert.deepEqual([...s.content], [1, 1]);
  s.recovery.close();
});

test("a draft with other content after a lost reply is never adopted", async () => {
  const s = await connected();
  s.lose = true;
  await edit(s);
  // Another tab of the same account then saved a different mask.
  s.draft = { id: "other-tab", base_revision: 3 };
  s.content = new Uint8Array([2, 2]);
  await until(() => s.status.paused, "the pause");
  assert.match(
    s.status.message,
    /^Another tab or viewer saved a different draft\./,
  );
  const sent = s.saves().length;
  await edit(s, 1);
  await new Promise((resolve) => setTimeout(resolve, 40));
  assert.equal(s.saves().length, sent);
  assert.equal(s.draft.id, "other-tab");
  assert.deepEqual([...s.content], [2, 2]);
  s.recovery.close();
});

test("a failed replace keeps the earlier draft and does not claim to retry", async () => {
  const s = await connected({ id: "earlier", base_revision: 3 });
  await edit(s);
  for (const failure of [
    new TypeError("Failed to fetch"),
    Object.assign(new Error("Server error"), { status: 500 }),
  ]) {
    s.failure = failure;
    await s.recovery.replace();
    assert.equal(
      s.status.message,
      "Could not replace the earlier draft. " +
        failure.message +
        " New edits are still not being saved. Try again.",
    );
    assert.equal(s.status.paused, true);
    const sent = s.requests.length;
    await new Promise((resolve) => setTimeout(resolve, 40));
    assert.equal(s.requests.length, sent);
    assert.equal(s.draft.id, "earlier");
  }
  assert.ok(s.statuses.every((text) => !text.endsWith("Retrying…")));
  // An earlier draft that changed meanwhile is read again and never deleted unasked.
  s.failure = null;
  s.draft = { id: "newer", base_revision: 3 };
  await s.recovery.replace();
  assert.equal(s.status.paused, true);
  assert.equal(s.draft.id, "newer");
  await s.recovery.replace();
  await until(() => s.status.message === "Private draft saved", "the save");
  assert.equal(s.saves().length, 1);
  s.recovery.close();
});

test("leaving waits for a save, but not for a stalled one", async () => {
  let finished = false;
  await settled(
    new Promise((resolve) => setTimeout(resolve, 5)).then(() => {
      finished = true;
    }),
    1000,
  );
  assert.equal(finished, true);
  const started = Date.now();
  await settled(new Promise(() => {}), 20);
  assert.ok(Date.now() - started < 500);
  await settled(Promise.reject(new Error("offline")), 1000);
  await settled(undefined, 1000);
});
