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

/* Native CVAT adapter for the managed viewer. */
(() => {
  Object.defineProperty(window, "cvat", {
    configurable: true,
    set(core) {
      core.config.backendAPI = "/cvat-api";
      Object.defineProperty(window, "cvat", {
        value: core,
        configurable: true,
      });
    },
  });
  document.addEventListener(
    "plugins.ready",
    () => {
      window.cvatUI.registerComponent(({ store, dispatch, actionCreators }) => {
        const state = () => store.getState().annotation;
        let lastSelected = null;
        const unsubscribe = store.subscribe(() => {
          const active = state().annotations.activatedStateID;
          if (active !== null) lastSelected = active;
        });
        const job = () => {
          const value = state().job.instance;
          if (!value)
            throw new Error("Wait for the CVAT video to finish loading.");
          return value;
        };
        let snapshotContent = null;
        let snapshotSignature = null;
        const snapshot = async () => {
          const content = JSON.stringify(await job().annotations.export());
          if (content !== snapshotContent) {
            // Bind a session-local token to the exact draft, including every
            // track/keyframe. getRandomValues also works on network HTTP origins.
            snapshotSignature = Array.from(
              crypto.getRandomValues(new Uint8Array(32)),
              (byte) => byte.toString(16).padStart(2, "0"),
            ).join("");
            snapshotContent = content;
          }
          return snapshotSignature;
        };
        const selected = () => {
          const a = state().annotations;
          const candidates = a.states.filter(
            (s) =>
              (s.objectType === "track"
                ? ["rectangle", "polygon"].includes(s.shapeType)
                : // A mask is a shape of its own frame; CVAT has no mask tracks.
                  s.objectType === "shape" && s.shapeType === "mask") &&
              !s.outside &&
              !s.lock &&
              !s.rotation,
          );
          return (
            candidates.find(
              (s) => s.clientID === (a.activatedStateID ?? lastSelected),
            ) || (candidates.length === 1 ? candidates[0] : null)
          );
        };
        const refresh = () =>
          dispatch(
            actionCreators.changeFrameAsync(
              state().player.frame.number,
              false,
              undefined,
              true,
            ),
          );
        // A track hidden on this frame that began earlier is one a person can continue.
        const resumable = (s, frame) =>
          s.objectType === "track" &&
          ["rectangle", "polygon"].includes(s.shapeType) &&
          s.outside &&
          !s.lock &&
          !s.rotation &&
          s.keyframes?.first != null &&
          s.keyframes.first < frame;
        const geometry = (s) =>
          s.shapeType === "polygon"
            ? { points: [...s.points] }
            : { box: [...s.points] };
        let endedFor = [];
        let endedTracks = [];
        let hints, loadingHints;
        let overlay, loadingOverlay;
        // The last proposal put into the draft, with the draft before and after it.
        let applied = null;
        // Proposals taken back in this session; CVAT's history cannot return them.
        const undone = [];
        // A draft as text without server IDs: saving assigns them and edits nothing.
        const content = (draft) =>
          JSON.stringify(draft, (name, value) =>
            name === "id" ? undefined : value,
          );
        const exported = async () => content(await job().annotations.export());
        // The same with one track's session number put back: CVAT renumbers a
        // restored track and lists it last, and nothing else about it may differ.
        const numbered = (draft, from, to) =>
          content({
            ...draft,
            tracks: draft.tracks
              .map((t) => (t.clientID === from ? { ...t, clientID: to } : t))
              .sort((a, b) => a.clientID - b.clientID),
          });
        window.monaiVideo = {
          async configureHints(options, onChange, onStop) {
            if (!hints) {
              loadingHints ??= import("/static/cvat-hints.js").then(
                ({ createHints }) => createHints(() => state().canvas.instance),
              );
              try {
                hints = await loadingHints;
              } finally {
                loadingHints = null;
              }
            }
            hints.configure(options, onChange, onStop);
          },
          clearHintOverlay() {
            hints?.destroy();
          },
          // Shapes to compare the draft with. They are drawn over the video and
          // never added to the draft. `make` is asked only when `key` is new.
          showOverlay(key, make) {
            if (overlay) return overlay.show(key, make);
            loadingOverlay ??= import("/static/cvat-overlay.js")
              .then(({ createOverlay }) => {
                overlay = createOverlay(() => state().canvas.instance);
              })
              .catch(() => {
                // The next call asks for the module again.
                loadingOverlay = null;
              });
          },
          // The shapes are not drawn; nothing about them changes in the draft.
          showAnnotations(shown) {
            document.documentElement.classList.toggle(
              "monailabel-annotations-hidden",
              !shown,
            );
          },
          // Every key sequence of CVAT's shortcuts, as its settings have them now.
          hostShortcuts: () =>
            Object.values(store.getState().shortcuts?.keyMap || {}).flatMap(
              (shortcut) => shortcut.sequences || [],
            ),
          // Changes with every edit and with every undo or redo of one, and with
          // nothing else: not with another frame, a selection or a save.
          edits: () => {
            const { undo = [], redo = [] } = state().annotations.history || {};
            return `${undo.length}:${redo.length}`;
          },
          // What the panel's inputs can update on this frame: polygon tracks and masks.
          objects: () =>
            state()
              .annotations.states.filter(
                (s) =>
                  ((s.objectType === "track" && s.shapeType === "polygon") ||
                    (s.objectType === "shape" && s.shapeType === "mask")) &&
                  !s.outside &&
                  !s.lock,
              )
              .map((s) => ({
                id: s.clientID,
                label: s.label.id,
                name: s.label.name,
                mask: s.shapeType === "mask",
              })),
          // Whether an object is a pixel mask, on whichever frame it was drawn.
          async mask(clientID) {
            const draft = await job().annotations.export();
            return (draft.shapes || []).some(
              (s) => s.clientID === clientID && s.type === "mask",
            );
          },
          ready: () =>
            Boolean(
              state().job.instance &&
              state().player.frame.data &&
              !state().job.fetching &&
              !state().player.frame.fetching,
            ),
          frame: () => state().player.frame.number,
          async setFrame(frame) {
            await dispatch(actionCreators.changeFrameAsync(frame));
          },
          hasSelection: () => Boolean(selected()),
          selection: () => {
            const s = selected();
            return s
              ? `${s.label.name} · ${s.shapeType === "mask" ? "mask" : "track"} ${s.clientID}`
              : "Draw a rectangle using Track, or select an existing visible, unlocked rectangle or polygon track or a mask";
          },
          snapshot,
          async ended() {
            const frame = this.frame();
            const states = state().annotations.states;
            // CVAT replaces the state list on every edit, so this follows the draft.
            if (endedFor[0] !== frame || endedFor[1] !== states) {
              endedTracks = (await job().annotations.get(frame, true, []))
                .filter((s) => resumable(s, frame))
                .map((s) => ({
                  id: s.clientID,
                  label: s.label.id,
                  name: s.label.name,
                  shape: s.shapeType,
                }));
              endedFor = [frame, states];
            }
            return endedTracks;
          },
          async reveal(clientID) {
            const frame = this.frame();
            const find = async (number) =>
              (await job().annotations.get(number, true, [])).find(
                (s) => s.clientID === clientID,
              );
            const s = await find(frame);
            if (!s || !resumable(s, frame))
              throw new Error(
                "That track has not ended before this frame, or it is locked. Nothing was changed.",
              );
            // Show the track on this frame only: later frames stay as they were until
            // it is tracked again, and earlier frames are not touched.
            const next = frame < job().stopFrame ? await find(frame + 1) : null;
            if (next && !next.keyframe) {
              next.outside = true;
              next.keyframe = true;
              await next.save();
            }
            s.outside = false;
            s.keyframe = true;
            await s.save();
            lastSelected = clientID;
            await refresh();
            return { id: clientID, label: s.label.id, shape: s.shapeType };
          },
          async context() {
            if (!this.ready())
              throw new Error(
                "Wait for the selected video frame to finish loading.",
              );
            const s = selected();
            let mask = null;
            if (s?.shapeType === "mask") {
              const { fromCvat, MAX_RUNS } =
                await import("/static/cvat-masks.js");
              mask = fromCvat([...s.points]);
              if (!mask)
                throw new Error(
                  "The selected mask holds no pixels. Draw it again with the brush.",
                );
              if (mask.rle.length > MAX_RUNS)
                throw new Error(
                  "The selected mask is too detailed to track from. Erase its stray pixels or draw a polygon.",
                );
            }
            return {
              frame: this.frame(),
              client_id: s?.clientID ?? null,
              label: s?.label.id ?? null,
              labels: job().labels.map((label) => label.id),
              box: s?.shapeType === "rectangle" ? [...s.points] : null,
              points: s?.shapeType === "polygon" ? [...s.points] : null,
              mask,
              occluded: s?.occluded ?? false,
              draft_signature: await snapshot(),
            };
          },
          async save() {
            await job().annotations.save();
          },
          async clear(request, labelIDs) {
            const { clearAnnotations } = await import("/static/cvat-edits.js");
            if ((await snapshot()) !== request.draft_signature)
              throw new Error(
                "The CVAT draft changed. Retry the clear request to keep your edits.",
              );
            const count = await clearAnnotations(job(), request, labelIDs);
            await refresh();
            return count;
          },
          async history(operation, signature) {
            if (!["undo", "redo"].includes(operation))
              throw new Error("Unknown history operation.");
            if ((await snapshot()) !== signature)
              throw new Error(
                "The CVAT draft changed. Retry the history request.",
              );
            if (!(await job().actions.get())[operation].length)
              throw new Error(
                `There is nothing to ${operation}. The draft was not changed.`,
              );
            await job().actions[operation]();
            await refresh();
          },
          proposalApplied: () => applied !== null,
          // Whether the proposal is still the last thing that changed the draft.
          async proposalIsLast() {
            return applied !== null && (await exported()) === applied.after;
          },
          undoneProposals: () => [...undone],
          async undoProposal() {
            if (!applied)
              throw new Error(
                "There is no applied proposal to undo. The draft was not changed.",
              );
            const record = applied;
            const draft = await job().annotations.export();
            if (content(draft) !== record.after)
              throw new Error(
                "The draft changed after the proposal was applied, so the proposal was not undone and your edits are kept. Use CVAT Undo to step back through them.",
              );
            const previous = JSON.parse(record.before);
            const inexact =
              "The proposal could not be undone exactly, so the draft was left as it was.";
            if (record.masks) {
              const { maskUndo, plain } = await import("/static/cvat-masks.js");
              const { back, added } = maskUndo(previous, draft);
              // One change takes out every mask the proposal put in and puts back
              // the ones it replaced.
              await job().annotations.commit(
                { shapes: back, tracks: [], tags: [] },
                { shapes: added, tracks: [], tags: [] },
                record.frame,
              );
              if (plain(await job().annotations.export()) !== plain(previous)) {
                await job().actions.undo();
                await refresh();
                throw new Error(inexact);
              }
              // CVAT's own Undo would otherwise put the proposal back.
              await job().actions.clear();
              applied = null;
              if (record.id) undone.push(record.id);
              await refresh();
              return { removed: record.shape, restored: null };
            }
            const known = new Set(previous.tracks.map((t) => t.clientID));
            // The proposal changed one track, or added the only one that is new.
            const changed = draft.tracks.filter((t) =>
              record.track === null
                ? !known.has(t.clientID)
                : t.clientID === record.track,
            );
            const current = changed[0];
            const earlier = previous.tracks.find(
              (t) => t.clientID === record.track,
            );
            if (changed.length !== 1 || (record.track !== null && !earlier))
              throw new Error(inexact);
            const restored = { tracks: [] };
            if (earlier) {
              // The server ID stays, so saving updates the same track.
              const { clientID: _number, ...track } = earlier;
              restored.tracks.push({ ...track, id: track.id ?? current.id });
            }
            const present = new Set(draft.tracks.map((t) => t.clientID));
            // One change takes back every keyframe the proposal wrote.
            await job().annotations.commit(
              restored,
              { tracks: [current], shapes: [], tags: [] },
              record.frame,
            );
            const result = await job().annotations.export();
            const put = result.tracks.find((t) => !present.has(t.clientID));
            const copy = put?.clientID ?? null;
            if (
              numbered(result, copy, record.track) !==
                numbered(previous, null, null) ||
              put?.id !== restored.tracks[0]?.id
            ) {
              await job().actions.undo();
              await refresh();
              throw new Error(inexact);
            }
            // CVAT's own Undo would otherwise put the proposal back.
            await job().actions.clear();
            applied = null;
            if (record.id) undone.push(record.id);
            if (lastSelected === current.clientID) lastSelected = copy;
            await refresh();
            return { removed: current.clientID, restored: copy };
          },
          async apply(proposal, labelID) {
            const request = proposal.request;
            if ((await snapshot()) !== request.draft_signature)
              throw new Error(
                "The CVAT draft changed while tracking. Run tracking again to keep your edits.",
              );
            // Only the newest proposal can be taken back in one step.
            applied = null;
            const previous = snapshotContent;
            const changes = [];
            const loss = proposal.loss;
            const last = proposal.keyframes.at(-1).frame;
            if (request.output === "mask") {
              if (!job().labels.some((label) => label.id === labelID))
                throw new Error(
                  "The proposed tool label is unavailable in this CVAT task.",
                );
              const { maskChange } = await import("/static/cvat-masks.js");
              const { added, removed } = maskChange(
                await job().annotations.export(),
                proposal,
                labelID,
              );
              const before = new Set(
                state().annotations.states.map((s) => s.clientID),
              );
              // One undoable native change: a mask shape on every frame of the result.
              await job().annotations.commit(
                { shapes: added, tracks: [], tags: [] },
                { shapes: removed, tracks: [], tags: [] },
                request.seed.frame,
              );
              await refresh();
              const shape =
                state().annotations.states.find((s) => !before.has(s.clientID))
                  ?.clientID ?? null;
              applied = {
                id: proposal.id,
                before: previous,
                after: await exported(),
                masks: true,
                shape,
                frame: request.seed.frame,
              };
              return shape;
            }
            if (request.client_id === null) {
              if (!job().labels.some((label) => label.id === labelID))
                throw new Error(
                  "The proposed tool label is unavailable in this CVAT task.",
                );
              const before = new Set(
                state().annotations.states.map((s) => s.clientID),
              );
              const keys = [...proposal.keyframes];
              // A track that lost its target already ends on its last keyframe.
              if (!loss && last < job().stopFrame)
                keys.push({ ...keys.at(-1), frame: last + 1, outside: true });
              // One undoable native addition; existing objects and IDs are untouched.
              await job().annotations.commit(
                {
                  tracks: [
                    {
                      label_id: labelID,
                      frame: request.seed.frame,
                      group: 0,
                      source: "auto",
                      attributes: [],
                      elements: [],
                      shapes: keys.map((key) => ({
                        type: key.points ? "polygon" : "rectangle",
                        frame: key.frame,
                        points: [...(key.points || key.box)],
                        outside: key.outside,
                        occluded: key.occluded,
                        rotation: 0,
                        z_order: 0,
                        attributes: [],
                      })),
                    },
                  ],
                },
                {},
                request.seed.frame,
              );
              await refresh();
              applied = {
                id: proposal.id,
                before: previous,
                after: await exported(),
                track: null,
                frame: request.seed.frame,
              };
              return state().annotations.states.find(
                (s) => !before.has(s.clientID),
              )?.clientID;
            }
            const keys = [...proposal.keyframes];
            const find = async (frame) =>
              (await job().annotations.get(frame, true, [])).find(
                (s) => s.clientID === request.client_id,
              );
            // Where the tracker lost the target the track stays ended: a keyframe it
            // had there must not show the object again on a frame nobody tracked.
            const stop = loss ? loss.stop : last + 1;
            for (let frame = last + 1; frame < stop; frame++) {
              const old = await find(frame);
              if (old?.keyframe && !old.outside)
                keys.push({
                  frame,
                  ...geometry(old),
                  outside: true,
                  occluded: old.occluded,
                });
            }
            // Preserve interpolation beyond the requested range.
            if (stop <= job().stopFrame) {
              const boundary = await find(stop);
              if (boundary && !boundary.keyframe)
                keys.push({
                  frame: stop,
                  ...geometry(boundary),
                  outside: boundary.outside,
                  occluded: boundary.occluded,
                });
            }
            for (const key of keys) {
              const s = await find(key.frame);
              if (
                !s ||
                s.label.id !== labelID ||
                s.lock ||
                s.objectType !== "track" ||
                s.shapeType !==
                  (request.output === "polygon" ? "polygon" : "rectangle")
              )
                throw new Error(
                  "The selected track is unavailable or locked. No proposal was applied.",
                );
              changes.push([s, key]);
            }
            // All operations below modify native objects; unrelated tracks and their IDs survive.
            for (const [s, key] of changes) {
              s.points = [...(key.points || key.box)];
              s.outside = key.outside;
              s.occluded = key.occluded;
              s.keyframe = true;
              await s.save();
            }
            await refresh();
            applied = {
              id: proposal.id,
              before: previous,
              after: await exported(),
              track: request.client_id,
              frame: request.seed.frame,
            };
          },
        };
        return {
          name: "MONAI Label video",
          destructor() {
            hints?.destroy();
            overlay?.destroy();
            unsubscribe();
            delete window.monaiVideo;
          },
        };
      });
    },
    { once: true },
  );
})();
