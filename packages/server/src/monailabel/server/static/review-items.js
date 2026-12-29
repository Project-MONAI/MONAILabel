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

// Index each refresh in server order so the last decision per revision wins.
export function reviewIndex(units = [], decisions = []) {
  const unitsByAsset = new Map();
  for (const unit of units) {
    if (!unitsByAsset.has(unit.asset_id)) unitsByAsset.set(unit.asset_id, []);
    unitsByAsset.get(unit.asset_id).push(unit);
  }
  return {
    unitsByAsset,
    decisionsByAnnotation: new Map(decisions.map((d) => [d.annotation_id, d])),
  };
}

// The decision a reviewer was shown for one saved revision. A whole-video
// decision is also copied to its frame ranges under other annotation ids.
export const seenDecision = (decisions, annotationId) =>
  (annotationId &&
    decisions.findLast((d) => d.annotation_id === annotationId)) ||
  null;

// Reviews belong to a complete source or to its independently submitted regions/ranges.
export function reviewItems(state) {
  return [...state.assets, ...(state.videos || [])].flatMap((source) => {
    const units = state.unitsByAsset.get(source.id) || [];
    return units.length
      ? units
          .filter((u) => u.annotation_id)
          .map((unit) => ({
            ...source,
            ...unit,
            unit_id: unit.id,
            source_id: source.id,
            source_name: source.name,
            name: `${source.name} · ${unit.name}`,
          }))
      : source.annotation_id
        ? [source]
        : [];
  });
}

export function pendingReviews(state, statusOf) {
  return reviewItems(state).filter((item) => statusOf(item) === "pending");
}

function unitStatus(unit, latestDecision) {
  return unit.annotation_id
    ? latestDecision(unit)?.verdict || "pending"
    : "unannotated";
}

export function reviewStatus(state, source, latestDecision) {
  const units = source.unit_id ? [] : state.unitsByAsset.get(source.id) || [];
  if (!units.length) return unitStatus(source, latestDecision);
  const verdicts = units.map((unit) => unitStatus(unit, latestDecision));
  return verdicts.includes("changes_requested")
    ? "changes_requested"
    : verdicts.includes("pending")
      ? "pending"
      : verdicts.includes("unannotated")
        ? "unannotated"
        : "accepted";
}

export function reviewSummary(state, source, latestDecision) {
  const units = state.unitsByAsset.get(source.id) || [];
  const names = {
    accepted: "accepted",
    pending: "pending",
    changes_requested: "need changes",
    unannotated: "not submitted",
  };
  return Object.entries(names)
    .map(([verdict, name]) => {
      const count = units.filter(
        (u) => unitStatus(u, latestDecision) === verdict,
      ).length;
      // One unit "needs changes"; the other words read the same for one and many.
      return count
        ? `${count} ${count === 1 ? name.replace("need ", "needs ") : name}`
        : "";
    })
    .filter(Boolean)
    .join(" · ");
}
