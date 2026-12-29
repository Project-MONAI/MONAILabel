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

// Editors supply masks on the source grid in C order. `kept` says what a
// draft holds beside its mask: the time and the edits measured so far, and
// the proposal the mask began as. `write` is given the draft it puts back.
export function maskRecovery({
  asset,
  review,
  request,
  read,
  write,
  notify,
  kept = () => ({}),
  retryDelay = 2000,
}) {
  const mode = review ? "review" : "annotation";
  const base = `/assets/${asset.id}`;
  const slot = `${base}/mask-draft?mode=${mode}`;
  let revision = asset.revision;
  let owner,
    draft,
    timer,
    reconnect,
    shown,
    failures = 0,
    pending = false, // the slot holds a draft this viewer has not loaded
    foreign = false, // which another tab or viewer saved during this session
    stale = false, // a newer revision was submitted elsewhere
    closed = false,
    writing = false,
    dirty = false;
  // Masks sent in saves whose outcome this viewer does not know.
  let unconfirmed = [];
  let baseline = read();
  const same = (a, b) => a.length === b.length && !a.some((v, i) => v !== b[i]);
  const status = (message) => {
    if (closed) return;
    const value = {
      message,
      recoverable: Boolean(pending && draft?.base_revision === revision),
      paused: pending,
    };
    // Edits arrive in bursts; repeat a notice only when it changes.
    const key = JSON.stringify(value);
    if (key !== shown) notify(value);
    shown = key;
  };
  // While saving cannot run, say so plainly and keep saying it.
  const blocked = () => {
    if (stale)
      status(
        "A newer revision was submitted. Edits here are not being saved and cannot be submitted. Reload to open the new revision.",
      );
    else if (pending) {
      const current = draft.base_revision === revision;
      status(
        (foreign
          ? "Another tab or viewer saved a different draft."
          : current
            ? "An earlier draft is available."
            : "An older draft is kept in My Work.") +
          " New edits are not being saved. " +
          (current
            ? "Restore it, or replace it with the current mask."
            : "Download it there if you need it, then replace it with the current mask."),
      );
    }
    return stale || pending;
  };
  const error = (e) => status("Draft not synced. " + e.message);
  const delay = () => Math.min(30000, retryDelay * 2 ** failures++);
  const schedule = (wait) => {
    clearTimeout(timer);
    timer = setTimeout(save, wait);
  };
  let chain = Promise.resolve();
  function run(operation) {
    chain = chain.then(operation).catch(error);
    return chain;
  }
  function connect() {
    clearTimeout(reconnect);
    return run(async () => {
      if (closed || owner) return;
      let result;
      try {
        result = await request(slot);
      } catch (e) {
        // Nothing can be saved without the slot, so keep asking for it.
        status("Draft not synced. " + e.message + " Retrying…");
        reconnect = setTimeout(connect, delay());
        return;
      }
      failures = 0;
      owner = result.user_id;
      draft = result.draft;
      pending = Boolean(draft);
      if (
        !review &&
        draft?.prepared &&
        draft.base_revision === revision &&
        same(read(), baseline)
      )
        return applyDraft();
      if (blocked() || !dirty) return;
      status("Private draft pending…");
      schedule(1500);
    });
  }
  const remove = async () => {
    if (!draft) return;
    await request(`${base}/drafts/${draft.id}/discard-draft?mode=${mode}`, {});
    draft = null;
  };
  // A 409 means the slot, the account or the revision changed elsewhere. Read
  // the current state instead of sending the same stale version again.
  async function failed(e) {
    if (closed) return;
    let reason = e;
    if (e.status === 409 && owner) {
      try {
        const [now, source] = await Promise.all([request(slot), request(base)]);
        if (now.user_id === owner && source.revision !== revision) {
          stale = true;
          blocked();
          return;
        }
        if (
          now.user_id === owner &&
          (now.draft?.id || null) !== (draft?.id || null)
        ) {
          // A save whose reply was lost leaves this viewer's own mask in the
          // slot under an id it never received. Only a draft whose content
          // differs from what was sent is someone else's.
          let own = false;
          if (unconfirmed.length && now.draft?.base_revision === revision) {
            const stored = await request(
              `${base}/drafts/${now.draft.id}?mode=${mode}`,
              undefined,
              true,
            );
            own = unconfirmed.some((sent) => same(sent, stored));
          }
          draft = now.draft;
          pending = foreign = Boolean(draft) && !own;
          unconfirmed = [];
          if (blocked()) return;
          // This viewer's own draft, or a free slot after a discard: saving goes on.
          status(dirty ? "Private draft pending…" : "");
          schedule(0);
          return;
        }
      } catch (again) {
        reason = again;
      }
    }
    const retry =
      !(reason.status >= 400 && reason.status < 500) ||
      [401, 408, 409, 429].includes(reason.status);
    status("Draft not synced. " + reason.message + (retry ? " Retrying…" : ""));
    if (retry) schedule(delay());
  }
  function save() {
    clearTimeout(timer);
    return run(async () => {
      // This viewer's own draft from before its submission is removed first.
      const obsolete = Boolean(draft) && draft.base_revision !== revision;
      if (closed || pending || stale || !owner || !(dirty || obsolete)) return;
      const current = read();
      // What was measured up to this mask, read with it.
      const stated = new URLSearchParams(kept()).toString();
      writing = true;
      dirty = false;
      try {
        const unchanged = same(current, baseline);
        if (obsolete || unchanged) await remove();
        if (unchanged) {
          failures = 0;
          if (!dirty) status("");
          return;
        }
        status("Saving private draft…");
        draft = await request(
          `${slot}&base_revision=${revision}` + (stated && "&" + stated),
          current,
          false,
          { "X-Draft-Version": draft?.id || "new", "X-Draft-Owner": owner },
        );
        failures = 0;
        unconfirmed = [];
        if (!dirty) status("Private draft saved");
      } catch (e) {
        dirty = true;
        // A lost reply may hide a save the server completed. Keep what was
        // sent, at most two masks, to recognise it in the slot later.
        if (
          !(e.status >= 400 && e.status < 500) &&
          !unconfirmed.some((sent) => same(sent, current))
        )
          unconfirmed = [...unconfirmed.slice(-1), current];
        await failed(e);
      } finally {
        writing = false;
      }
    });
  }
  function changed() {
    if (closed) return;
    const first = !dirty;
    dirty = true;
    if (blocked() || !owner) return;
    // An earlier write may still be in flight. Only acknowledge the current mask.
    if (first) status("Private draft pending…");
    schedule(1500);
  }
  async function applyDraft() {
    if (!pending || !draft || draft.base_revision !== revision) return;
    const mask = await request(
      `${base}/drafts/${draft.id}?mode=${mode}`,
      undefined,
      true,
    );
    if (closed) return;
    if (!same(read(), baseline))
      throw new Error("Undo local edits before restoring this draft.");
    if (mask.length !== baseline.length)
      throw new Error("Draft dimensions changed.");
    write(mask, draft);
    pending = foreign = false;
    dirty = false;
    status(
      draft.prepared
        ? "Generated mask loaded. Inspect it before submitting."
        : "Restored your draft.",
    );
  }
  function restore() {
    return run(applyDraft);
  }
  // The user chose to give up the earlier draft. Saving resumes with this mask.
  function replace() {
    clearTimeout(timer);
    return run(async () => {
      if (closed || !pending) return;
      try {
        await remove();
      } catch (e) {
        // A changed or discarded draft is read again.
        if (e.status === 409) return failed(e);
        // The earlier draft is still there. Only the user asks again.
        return status(
          "Could not replace the earlier draft. " +
            e.message +
            " New edits are still not being saved. Try again.",
        );
      }
      pending = foreign = false;
      dirty = true;
      status("Private draft pending…");
      schedule(0);
    });
  }
  function submitted(annotation, mask) {
    clearTimeout(timer);
    return run(async () => {
      revision = annotation.revision;
      stale = false;
      unconfirmed = [];
      baseline = mask.slice();
      dirty = !same(read(), baseline);
      // Never discard a pending draft that this viewer did not restore.
      if (blocked()) return;
      try {
        await remove();
      } catch (e) {
        // The submission is final. The next save retries this cleanup.
        return failed(e);
      }
      failures = 0;
      status("");
      if (!dirty || closed) return;
      status("Private draft pending…");
      schedule(1500);
    });
  }
  connect();
  return {
    changed,
    get unsaved() {
      return dirty || writing;
    },
    save,
    restore,
    replace,
    submitted,
    close() {
      closed = true;
      clearTimeout(timer);
      clearTimeout(reconnect);
    },
  };
}

// The proposal that a submission of the sample may name: the one given while
// the server still takes it, and none otherwise. One that came back with a
// draft may have been decided since, or belong to a revision that is gone,
// and a mask that names such a one is refused.
export async function standingProposal(request, proposalId, asset) {
  if (!proposalId) return null;
  let found;
  try {
    found = await request("/proposals/" + encodeURIComponent(proposalId));
  } catch (e) {
    // It is gone, or it is another person's preview of a refinement.
    if (e.status === 403 || e.status === 404) return null;
    throw e;
  }
  return found?.asset_id === asset.id &&
    found.status === "pending" &&
    found.base_revision === asset.revision
    ? proposalId
    : null;
}

// Wait for `work`, but no longer than `limit` ms: a stalled request must not
// keep the user from leaving. The leave prompt still covers unsaved edits.
export function settled(work, limit) {
  let timer;
  return Promise.race([
    Promise.resolve(work).catch(() => {}),
    new Promise((resolve) => {
      timer = setTimeout(resolve, limit);
    }),
  ]).finally(() => clearTimeout(timer));
}

// Ask before the tab closes or navigates while edits exist only in this viewer.
export function guardLeaving(target, unsaved) {
  const ask = (event) => {
    if (!unsaved()) return;
    event.preventDefault();
    event.returnValue = "";
  };
  target.addEventListener("beforeunload", ask);
  return () => target.removeEventListener("beforeunload", ask);
}
