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

// Editors supply masks on the source grid in C order.
export function maskRecovery({ asset, review, request, read, write, notify }) {
  const mode = review ? "review" : "annotation";
  const base = `/assets/${asset.id}`;
  const slot = `${base}/mask-draft?mode=${mode}`;
  let revision = asset.revision;
  let owner,
    draft,
    timer,
    pending = false,
    closed = false,
    writing = false,
    dirty = false;
  let baseline = read();
  const same = (a, b) => a.length === b.length && !a.some((v, i) => v !== b[i]);
  const status = (message) => {
    if (!closed)
      notify({
        message,
        recoverable: Boolean(pending && draft?.base_revision === revision),
      });
  };
  const error = (e) => status("Draft not synced. " + e.message);
  let chain = request(slot)
    .then((result) => {
      owner = result.user_id;
      draft = result.draft;
      pending = Boolean(draft);
      if (!review && draft?.prepared && draft.base_revision === revision)
        return applyDraft();
      if (pending)
        status(
          draft.base_revision === revision
            ? "An earlier draft is available."
            : "Older draft preserved. Download it in My Work.",
        );
    })
    .catch(error);
  function run(operation) {
    chain = chain.then(operation).catch(error);
    return chain;
  }
  const remove = async () => {
    if (!draft) return;
    await request(`${base}/drafts/${draft.id}/discard-draft?mode=${mode}`, {});
    draft = null;
  };
  function save() {
    clearTimeout(timer);
    return run(async () => {
      if (!dirty || closed || pending || !owner) return;
      const current = read();
      writing = true;
      dirty = false;
      try {
        if (same(current, baseline)) {
          await remove();
          if (!dirty) status("");
          return;
        }
        status("Saving private draft…");
        draft = await request(
          `${slot}&base_revision=${revision}`,
          current,
          false,
          { "X-Draft-Version": draft?.id || "new", "X-Draft-Owner": owner },
        );
        if (!dirty) status("Private draft saved");
      } catch (e) {
        dirty = true;
        throw e;
      } finally {
        writing = false;
      }
    });
  }
  function changed() {
    if (closed) return;
    // An earlier write may still be in flight. Only acknowledge the current mask.
    if (!dirty && !pending && owner) status("Private draft pending…");
    dirty = true;
    clearTimeout(timer);
    timer = setTimeout(save, 1500);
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
    write(mask, draft.proposal_id);
    pending = false;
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
  function submitted(annotation, mask) {
    clearTimeout(timer);
    return run(async () => {
      revision = annotation.revision;
      baseline = mask.slice();
      // Never discard a pending draft that this viewer did not restore.
      if (pending) {
        status("Earlier draft retained in My Work.");
        return;
      }
      await remove();
      dirty = false;
      status("");
      if (!closed && !same(read(), baseline)) changed();
    });
  }
  return {
    changed,
    get unsaved() {
      return dirty || writing;
    },
    save,
    restore,
    submitted,
    close() {
      closed = true;
      clearTimeout(timer);
    },
  };
}
