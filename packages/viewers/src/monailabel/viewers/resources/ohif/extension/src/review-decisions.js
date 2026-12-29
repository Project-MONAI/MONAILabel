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

// A review names the decision its reviewer last saw, so the server can refuse
// it when a colleague decided in the meantime.

/**
 * A decision is recorded in a review session, by a person who may review. An
 * annotation session has none: no decision buttons, nothing for their
 * shortcuts to press and no decision the assistant may ask this viewer for.
 */
export function mayDecide(reviewMode, canReview) {
  return Boolean(reviewMode && canReview);
}

/** The newest decision for one annotation. The server lists them oldest first. */
export function latestDecision(decisions, annotationId) {
  for (let i = decisions.length - 1; i >= 0; i--)
    if (decisions[i].annotation_id === annotationId) return decisions[i];
  return null;
}

export async function loadDecision(request, asset) {
  if (!asset.annotation_id) return null;
  return latestDecision(
    await request("/projects/" + asset.project_id + "/decisions"),
    asset.annotation_id,
  );
}

export function describeDecision(decision) {
  const verdict =
    { accepted: "Good", changes_requested: "Needs changes" }[
      decision?.verdict
    ] || "Pending review";
  return verdict + (decision?.comment ? " · " + decision.comment : "");
}

/**
 * Send one decision with the id of the decision `seen` by this reviewer.
 * When the server refuses it because another decision arrived, load that one
 * for the reviewer to read. It is never sent again with the new id.
 */
export async function sendDecision(request, asset, seen, send) {
  try {
    return await send(seen ? seen.id : null);
  } catch (error) {
    if (error.status !== 409) throw error;
    const latest = await loadDecision(request, asset);
    // Another conflict, such as a newer revision, keeps its own message.
    if ((latest ? latest.id : null) === (seen ? seen.id : null)) throw error;
    const changed = new Error(
      "Another reviewer's decision arrived: " +
        describeDecision(latest) +
        ". Your review was not saved. Check it, then decide again.",
    );
    changed.decision = latest;
    throw changed;
  }
}
