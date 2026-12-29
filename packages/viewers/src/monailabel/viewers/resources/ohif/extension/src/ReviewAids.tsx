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

import React, { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { usePanelState } from "./panel-session";
import {
  COVERAGE,
  changeLines,
  loadChanges,
  loadCoverage,
  loadModelMasks,
  loadPins,
  omittedText,
  overlayVoxels,
  pinBody,
  predictionName,
  placeName,
  placeText,
  runComparison,
  structurePlace,
  whenFree,
} from "./review-aids";
import {
  ComparisonLayer,
  jumpTo,
  pickPlace,
  viewPlace,
} from "./review-overlays";

// One color for a whole comparison mask, unlike the label colors of the mask.
const EARLIER = "#facc15",
  MODEL = "#22d3ee";

/** Each part loads on its own, so one refusal does not hide the others. */
async function part(load) {
  try {
    return { value: await whenFree(load) };
  } catch (error) {
    return { error: error.message };
  }
}

/**
 * What changed, the model's mask, structure coverage and pins for the sample
 * of a review session. Nothing is read until the section is opened, and no
 * model runs unless the person asks for a comparison.
 */
export default function ReviewAids({
  session,
  services,
  mayEdit,
  mayComment,
  ready,
  busy,
  run,
  log,
  onCoverage,
}) {
  const s = session.state.current;
  const [open, setOpen] = usePanelState(session, "aidsOpen", false);
  const [aids, setAids] = usePanelState(session, "aids", null);
  const [shown, setShown] = usePanelState(session, "aidsShown", null);
  const [against, setAgainst] = usePanelState(session, "aidsAgainst", null);
  const [answers, setAnswers] = usePanelState(session, "aidsAnswers", {});
  const [model, setModel] = usePanelState(session, "aidsModel", "");
  const [note, setNote] = usePanelState(session, "aidsPinNote", "");
  const [place, setPlace] = usePanelState(session, "aidsPinPlace", null);
  const [help, setHelp] = usePanelState(session, "aidsPinHelp", false);
  const [picking, setPicking] = useState(false);
  // What an action did. The panel shows it on its status line.
  const [, setStatus] = usePanelState(session, "aidsStatus", "");
  const pick = useRef(null);
  const reading = useRef(false);
  const section = useRef(null);
  const revision = s.asset?.revision;
  const loaded = aids?.revision;

  const hideLayer = () => {
    s.comparison?.hide();
    setShown(null);
    setAgainst(null);
  };
  const refresh = async () => {
    if (reading.current) return;
    reading.current = true;
    const asset = s.asset;
    // A comparison belongs to the revision it was loaded for.
    hideLayer();
    setStatus("");
    try {
      // One after the other: the server compares few masks at a time.
      const changes = await part(() =>
        asset.annotation_id ? loadChanges(api, asset.annotation_id) : null,
      );
      const masks = await part(() =>
        loadModelMasks(api, asset.id, asset.revision),
      );
      const coverage = await part(() =>
        loadCoverage(api, asset.id, asset.revision),
      );
      const pins = await part(() => loadPins(api, asset.id));
      setAids({ revision: asset.revision, changes, masks, coverage, pins });
      setAnswers({});
    } finally {
      reading.current = false;
    }
  };
  // A comparison is shown only while the section is open, where its switch
  // is. Opening the section again reads what the server holds now.
  const openOrClose = (wanted) => {
    if (wanted === open) return;
    if (!wanted) {
      hideLayer();
      pick.current?.cancel();
      setPicking(false);
      setAids(null);
      setStatus("");
    }
    setOpen(wanted);
  };
  useEffect(() => {
    if (open && ready && loaded !== revision) refresh();
  }, [open, ready, loaded, revision]);
  useEffect(() => () => pick.current?.cancel(), []);
  // An opened section starts at the top of the part of the panel that
  // scrolls: once for the heading and once more when its content has come.
  const filled = Boolean(aids);
  useEffect(() => {
    const body = section.current?.parentElement;
    if (!open || !body) return;
    body.scrollTop +=
      section.current.getBoundingClientRect().top -
      body.getBoundingClientRect().top;
  }, [open, filled]);
  // The section can be closed while a request is on its way: then nothing
  // is shown and there is no list left to bring up to date.
  const stillOpen = () => session.get("aidsOpen", false);
  const update = (parts) => {
    const held = session.get("aids", null);
    if (held) setAids({ ...held, ...parts });
    return Boolean(held);
  };

  const show = async (key, path, color, proposalId = null) => {
    const mask = overlayVoxels(
      await whenFree(() => api(path, undefined, true)),
      s.asset.spatial_shape,
    );
    if (!stillOpen()) return false;
    s.comparison ||= new ComparisonLayer(s.transfer, () =>
      session.set(
        "aidsStatus",
        "The comparison is read-only. The tools stay on the MONAI Label mask.",
      ),
    );
    await s.comparison.show(key, mask, color);
    if (!stillOpen()) {
      hideLayer();
      return false;
    }
    setShown(key);
    setAgainst(
      proposalId && s.asset.annotation_id
        ? await part(() => loadChanges(api, s.asset.annotation_id, proposalId))
        : null,
    );
    return true;
  };
  const toggle = (key, path, color, proposalId = null) =>
    run(async () => {
      if (shown === key) {
        hideLayer();
        setStatus("The comparison is hidden.");
        return;
      }
      if (await show(key, path, color, proposalId))
        setStatus("Showing a read-only outline for comparison.");
    });
  const go = (position) => {
    try {
      jumpTo(services, s.asset, position);
      setStatus("Showing " + placeText(position) + ".");
    } catch (error) {
      log(error.message);
    }
  };
  // The mask in the viewer is searched, so edits made here count.
  const goToStructure = (item) => {
    try {
      const found = structurePlace(
        s.transfer.read(),
        s.asset.spatial_shape,
        item.labelId,
      );
      if (found) go(found);
      else setStatus("The mask in this viewer has no " + item.name + ".");
    } catch (error) {
      log(error.message);
    }
  };
  const compare = () =>
    run(async () => {
      const proposalId = await runComparison(
        api,
        s.asset.id,
        model,
        s.asset.revision,
        {
          started: (job) => {
            s.job = job.id;
          },
          progress: setStatus,
        },
      ).finally(() => {
        s.job = null;
      });
      const masks = await part(() =>
        loadModelMasks(api, s.asset.id, s.asset.revision),
      );
      if (!update({ masks })) return;
      // The person asked for this comparison, so it is shown at once.
      const made = masks.value?.predictions.find(
        (item) => item.proposalId === proposalId,
      );
      if (!made) {
        setStatus("The comparison is ready. Reopen Review aids to show it.");
        return;
      }
      if (await show(made.proposalId, made.path, MODEL, made.proposalId))
        setStatus("Showing the comparison with " + made.name + ".");
    });
  const choosePlace = () => {
    if (picking) {
      pick.current?.cancel();
      setPicking(false);
      setStatus("No place was chosen.");
      return;
    }
    try {
      pick.current = pickPlace(services, s.asset);
    } catch (error) {
      return log(error.message);
    }
    setPicking(true);
    setStatus(
      "Click the place in the image, or choose the button again to cancel.",
    );
    pick.current.picked
      .then((position) => {
        setPlace(position);
        setStatus("Pin place: " + placeText(position) + ".");
      })
      .catch((error) => setStatus(error.message))
      .finally(() => setPicking(false));
  };
  const addPin = () =>
    run(async () => {
      const body = pinBody(
        {
          baseRevision: s.asset.revision,
          place: place || viewPlace(services, s.asset),
          message: note,
          help,
        },
        s.asset.spatial_shape,
      );
      await api("/assets/" + s.asset.id + "/pins", body);
      setNote("");
      setPlace(null);
      setHelp(false);
      update({ pins: await part(() => loadPins(api, s.asset.id)) });
      setStatus("Pin added at " + placeText(body.position) + ".");
    });
  const resolve = (pin) =>
    run(async () => {
      await api(
        "/projects/" + s.asset.project_id + "/pins/" + pin.id + "/resolve-pin",
        {},
      );
      update({ pins: await part(() => loadPins(api, s.asset.id)) });
      setStatus("Pin resolved.");
    });

  const changes = aids?.changes,
    masks = aids?.masks,
    coverage = aids?.coverage,
    pins = aids?.pins;
  const summary = (value, heading) => {
    const lines = changeLines(value);
    return (
      <>
        <p>{lines.length ? heading : heading + " nothing differs."}</p>
        {lines.length > 0 && (
          <ul>
            {lines.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        )}
        {value.places.length > 0 && (
          <ul className="monailabel-aid-places" aria-label="Changed slices">
            {value.places.map((item, index) => (
              <li key={index}>
                <button disabled={!ready} onClick={() => go(item.position)}>
                  {placeName(item, value)}
                </button>
              </li>
            ))}
          </ul>
        )}
        {value.omitted > 0 && <p>{omittedText(value)}</p>}
      </>
    );
  };
  const maskToggle = (item, text) => (
    <button
      key={item.proposalId}
      aria-pressed={shown === item.proposalId}
      disabled={!ready || busy}
      title="Show this model mask as a read-only outline"
      onClick={() => toggle(item.proposalId, item.path, MODEL, item.proposalId)}
    >
      {text}
    </button>
  );
  const answered = Object.values(answers).some((value) =>
    ["present", "absent"].includes(value),
  );
  return (
    <details
      ref={section}
      className="monailabel-aids"
      open={open}
      onToggle={(event) => openOrClose(event.currentTarget.open)}
    >
      <summary>Review aids</summary>
      {!aids && <p>Loading…</p>}
      {aids && (
        <div className="monailabel-aids-body">
          <section aria-label="What changed">
            <h4>What changed</h4>
            {changes.error && <p>{changes.error}</p>}
            {!changes.error && !changes.value && (
              <p>Nothing is submitted for this sample yet.</p>
            )}
            {changes.value && !changes.value.against && (
              <p>This is the first submitted revision.</p>
            )}
            {changes.value?.against && (
              <>
                {summary(
                  changes.value,
                  "Since revision " + changes.value.against.revision + ":",
                )}
                <button
                  aria-pressed={shown === "earlier"}
                  disabled={!ready || busy}
                  title="Show the earlier revision as a read-only outline"
                  onClick={() =>
                    toggle("earlier", changes.value.against.path, EARLIER)
                  }
                >
                  Show revision {changes.value.against.revision}
                </button>
              </>
            )}
          </section>
          <section aria-label="Compare with the model">
            <h4>Compare with the model</h4>
            {masks.error && <p>{masks.error}</p>}
            {masks.value && (
              <>
                {!masks.value.origin && !masks.value.predictions.length && (
                  <p>No model mask is stored for this sample.</p>
                )}
                <div className="monailabel-aid-row">
                  {masks.value.origin &&
                    maskToggle(
                      masks.value.origin,
                      "Started from " + masks.value.origin.name,
                    )}
                  {masks.value.predictions.map((item) =>
                    maskToggle(item, predictionName(item)),
                  )}
                </div>
                {against?.value &&
                  summary(against.value, "Against the model mask shown:")}
                {against?.error && <p>{against.error}</p>}
                {masks.value.models.length > 0 && mayComment && (
                  <div className="monailabel-aid-row">
                    <select
                      aria-label="Model to compare with"
                      value={model}
                      disabled={busy}
                      onChange={(event) => setModel(event.target.value)}
                    >
                      <option value="">Choose a model…</option>
                      {masks.value.models.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.name}
                        </option>
                      ))}
                    </select>
                    <button
                      disabled={!ready || busy || !model}
                      title="Run this model on the sample and keep its mask for comparison only"
                      onClick={compare}
                    >
                      Run for comparison
                    </button>
                  </div>
                )}
              </>
            )}
          </section>
          <section aria-label="Labels">
            <h4>Labels</h4>
            {coverage.error && <p>{coverage.error}</p>}
            {coverage.value && (
              <>
                <ul className="monailabel-aid-structures">
                  {coverage.value.structures.map((item) => (
                    <li key={item.labelId}>
                      <span>
                        {item.name} · {COVERAGE[item.state]}
                      </span>
                      <button
                        disabled={!ready}
                        aria-label={"Go to " + item.name}
                        title={
                          "Show the slice where " +
                          item.name +
                          " is largest in the mask of this viewer"
                        }
                        onClick={() => goToStructure(item)}
                      >
                        Go to
                      </button>
                      {coverage.value.recordable && mayEdit && (
                        <select
                          aria-label={"Coverage of " + item.name}
                          value={answers[item.labelId] || ""}
                          disabled={busy}
                          onChange={(event) =>
                            setAnswers({
                              ...answers,
                              [item.labelId]: event.target.value,
                            })
                          }
                        >
                          <option value="">{COVERAGE.uninspected}</option>
                          <option value="present">{COVERAGE.present}</option>
                          <option value="absent">{COVERAGE.absent}</option>
                          <option value="uncertain">
                            {COVERAGE.uncertain}
                          </option>
                        </select>
                      )}
                    </li>
                  ))}
                </ul>
                {coverage.value.recordable && mayEdit && (
                  <button
                    disabled={!ready || busy || !answered}
                    title="Accept the mask in this viewer with these coverage answers"
                    onClick={() =>
                      onCoverage(coverage.value.structures, answers)
                    }
                  >
                    Good with coverage
                  </button>
                )}
                {!coverage.value.recordable && (
                  <p>Coverage answers cannot be recorded for this sample.</p>
                )}
              </>
            )}
          </section>
          <section aria-label="Pins">
            <h4>Pins</h4>
            {pins.error && <p>{pins.error}</p>}
            {pins.value && !pins.value.length && <p>No open pins.</p>}
            {pins.value && pins.value.length > 0 && (
              <ul className="monailabel-aid-pins">
                {pins.value.map((pin) => (
                  <li key={pin.id}>
                    <span>
                      {pin.help && <strong>Help requested · </strong>}
                      {pin.message}
                      <small>
                        {[
                          pin.author,
                          placeText(pin.position),
                          s.project.labels.find(
                            (label) => label.id && label.id === pin.labelId,
                          )?.name,
                          pin.current ? "" : "earlier revision",
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                      </small>
                    </span>
                    <button
                      disabled={!ready}
                      aria-label={"Go to pin: " + pin.message}
                      onClick={() => go(pin.position)}
                    >
                      Go to
                    </button>
                    {pin.canResolve && (
                      <button
                        disabled={busy}
                        aria-label={"Resolve pin: " + pin.message}
                        onClick={() => resolve(pin)}
                      >
                        Resolve
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}
            {mayComment && (
              <>
                <textarea
                  aria-label="Pin comment"
                  placeholder="Comment or question for this place"
                  maxLength={1000}
                  rows={2}
                  value={note}
                  onChange={(event) => setNote(event.target.value)}
                />
                <p>
                  Place:{" "}
                  {place ? placeText(place) : "the centre of the slice shown"}
                </p>
                <label className="monailabel-aid-check">
                  <input
                    type="checkbox"
                    checked={help}
                    onChange={(event) => setHelp(event.target.checked)}
                  />
                  Request help
                </label>
                <div className="monailabel-aid-row">
                  <button
                    aria-pressed={picking}
                    disabled={!ready || busy}
                    title="Click a place in the image for the pin"
                    onClick={choosePlace}
                  >
                    Choose in image
                  </button>
                  <button
                    disabled={!ready || busy || !note.trim()}
                    title="Add a pin with this comment at the place"
                    onClick={addPin}
                  >
                    Add pin
                  </button>
                </div>
              </>
            )}
          </section>
        </div>
      )}
    </details>
  );
}
