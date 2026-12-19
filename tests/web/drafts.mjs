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
const { maskRecovery } = await import(
  `data:text/javascript;base64,${source.toString("base64")}`
);

function fixture(draft = null, review = true) {
  const state = { mask: new Uint8Array(2), requests: [], draft };
  state.recovery = maskRecovery({
    asset: { id: "sample", revision: 3 },
    review,
    read: () => state.mask.slice(),
    write: (mask) => {
      state.mask = mask;
    },
    notify: (status) => {
      state.status = status;
    },
    request: async (path, body, raw, headers) => {
      state.requests.push({ path, body, headers });
      if (raw) return new Uint8Array([1, 0]);
      if (!body) return { user_id: "editor", draft: state.draft };
      if (path.includes("discard-draft")) {
        state.draft = null;
        return;
      }
      if (state.reject) throw new Error("Newer draft exists.");
      if (state.beforeSave) await state.beforeSave();
      return (state.draft = {
        id: "v" + state.requests.length,
        base_revision: 3,
      });
    },
  });
  return state;
}

test("a generated mask loads automatically on a clean annotation grid only", async () => {
  const prepared = {
    id: "generated",
    base_revision: 3,
    prepared: true,
    proposal_id: "mask",
  };
  const s = fixture(prepared, false);
  await s.recovery.save();
  assert.deepEqual([...s.mask], [1, 0]);
  assert.equal(s.status.recoverable, false);
  assert.match(s.status.message, /Generated mask loaded/);
  for (const other of [
    fixture(prepared),
    fixture({ ...prepared, base_revision: 1 }, false),
    fixture({ ...prepared, prepared: false }, false),
  ]) {
    await other.recovery.save();
    assert.deepEqual([...other.mask], [0, 0]);
  }
});

test("autosaves identify the account and observed draft, undo clears just that version", async () => {
  const s = fixture();
  s.mask[0] = 1;
  s.recovery.changed();
  await s.recovery.save();
  assert.deepEqual(s.requests[1].headers, {
    "X-Draft-Version": "new",
    "X-Draft-Owner": "editor",
  });
  assert.equal(
    s.requests[1].path,
    "/assets/sample/mask-draft?mode=review&base_revision=3",
  );
  s.mask[1] = 1;
  s.recovery.changed();
  assert.match(s.status.message, /pending/);
  await s.recovery.save();
  assert.equal(s.requests[2].headers["X-Draft-Version"], "v2");
  s.mask.fill(0);
  s.recovery.changed();
  await s.recovery.save();
  assert.equal(
    s.requests[3].path,
    "/assets/sample/drafts/v3/discard-draft?mode=review",
  );
  assert.equal(s.draft, null);
});

test("a completed write cannot report unsynced edits as saved", async () => {
  const s = fixture();
  let resume;
  let started;
  const saving = new Promise((resolve) => {
    started = resolve;
  });
  s.beforeSave = () =>
    new Promise((resolve) => {
      resume = resolve;
      started();
    });
  s.mask[0] = 1;
  s.recovery.changed();
  const pending = s.recovery.save();
  await saving;
  s.mask[1] = 1;
  s.recovery.changed();
  resume();
  await pending;
  assert.match(s.status.message, /pending/);
  s.beforeSave = null;
  await s.recovery.save();
  assert.deepEqual([...s.requests[2].body], [1, 1]);
  assert.equal(s.status.message, "Private draft saved");
});

test("restoring preserves unsaved local edits until explicitly undone", async () => {
  const s = fixture({ id: "saved", base_revision: 3 });
  s.mask[1] = 1;
  s.recovery.changed();
  await s.recovery.save();
  assert.equal(s.requests.length, 1);
  assert.equal(s.status.recoverable, true);
  await s.recovery.restore();
  assert.match(s.status.message, /Undo local edits/);
  assert.deepEqual([...s.mask], [0, 1]);
  s.mask.fill(0);
  await s.recovery.restore();
  assert.deepEqual([...s.mask], [1, 0]);
  await s.recovery.submitted({ revision: 4 }, s.mask);
  assert.equal(s.draft, null);
});

test("older and unclaimed drafts survive submission in a different tab", async () => {
  for (const base_revision of [2, 3]) {
    const s = fixture({ id: "saved", base_revision });
    await s.recovery.submitted({ revision: 4 }, s.mask);
    assert.equal(s.requests.length, 1);
    assert.equal(s.status.recoverable, false);
    assert.equal(s.draft.id, "saved");
  }
});

test("save conflicts keep local edits and do not discard another tab's draft", async () => {
  const s = fixture();
  s.reject = true;
  s.mask[1] = 1;
  s.recovery.changed();
  await s.recovery.save();
  assert.match(s.status.message, /Newer draft/);
  assert.deepEqual([...s.mask], [0, 1]);
  await s.recovery.submitted({ revision: 4 }, s.mask);
  assert.equal(s.requests.length, 2);
});
