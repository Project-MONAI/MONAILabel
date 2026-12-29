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
import { createPortal } from "react-dom";
import { settled } from "./drafts";
import { returnToWorkspace } from "./return-to-workspace";

export default function SubmissionComplete({
  completion,
  onKeepWorking,
  beforeReturn,
  onNext,
}) {
  const dialog = useRef(null);
  const returnButton = useRef(null);
  const nextButton = useRef(null);
  const [returning, setReturning] = useState(false);
  const [opening, setOpening] = useState(false);
  // Why this sample stays open after "and next": nothing waits, or a failure.
  const [note, setNote] = useState(completion.note || "");
  const [exhausted, setExhausted] = useState(Boolean(completion.exhausted));
  const leaving = returning || opening;
  const annotation = completion.kind === "annotation";
  const needsChanges = completion.kind === "changes_requested";
  useEffect(() => {
    const element = dialog.current;
    element.showModal();
    return () => element.close();
  }, []);
  useEffect(() => {
    // The way on comes first; without one, the way back.
    (exhausted ? returnButton : nextButton).current.focus();
  }, [exhausted]);

  return createPortal(
    <dialog
      ref={dialog}
      className="monailabel-complete"
      aria-labelledby="submission-title"
      aria-describedby="submission-description"
      onKeyDownCapture={(event) => {
        // Keep OHIF's global editing shortcuts out of the completion dialog.
        event.stopPropagation();
        if (event.key === "Escape") {
          event.preventDefault();
          if (!leaving) onKeepWorking();
        }
      }}
      onCancel={(event) => {
        event.preventDefault();
        if (!leaving) onKeepWorking();
      }}
    >
      <svg
        className="monailabel-complete-icon"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        aria-hidden="true"
      >
        <circle cx="12" cy="12" r="10" />
        <path d="m7 12 3 3 7-7" />
      </svg>
      <h2 id="submission-title">
        {annotation ? "Annotation submitted" : "Review submitted"}
      </h2>
      <p className="monailabel-complete-sample">
        {completion.name} · Revision {completion.revision}
      </p>
      <div id="submission-description">
        <p>
          {annotation
            ? "Your annotation is saved and waiting for review. You can move on to another sample."
            : needsChanges
              ? "Your review is saved as Needs changes. This sample has been returned for correction."
              : "Your review is saved as Good, including any segmentation corrections."}
        </p>
        {!exhausted && (
          <p>
            {annotation
              ? "Open the next sample, or return to Datasets to choose one."
              : "Open the next pending case, or return to Reviews to choose one."}
          </p>
        )}
        <p role="status">{note}</p>
        {(needsChanges || completion.hasLocalEdits) && (
          <p className="monailabel-complete-note">
            {needsChanges
              ? "Local segmentation edits are not included in a Needs changes decision."
              : "Edits made while submitting are still local. Keep working to submit them."}
          </p>
        )}
      </div>
      <div className="monailabel-complete-actions">
        <button disabled={leaving} onClick={onKeepWorking}>
          Keep working
        </button>
        <button
          ref={returnButton}
          className={exhausted ? "monailabel-complete-primary" : undefined}
          disabled={leaving}
          onClick={async () => {
            setReturning(true);
            // Save edits made since the submission before leaving this viewer.
            await settled(beforeReturn?.(), 10000);
            await returnToWorkspace(
              completion.projectId,
              annotation ? "datasets" : "review",
            );
            // A declined leave prompt keeps this page open. Offer the choice again.
            setTimeout(() => setReturning(false), 2000);
          }}
        >
          {returning ? "Returning…" : "Return to workspace"}
        </button>
        {!exhausted && (
          <button
            ref={nextButton}
            className="monailabel-complete-primary"
            disabled={leaving}
            onClick={async () => {
              setOpening(true);
              setNote("");
              try {
                const result = await onNext();
                if (!result.opened) {
                  setExhausted(true);
                  setNote(result.message);
                }
              } catch (error) {
                setNote(
                  "The next sample could not be opened. " + error.message,
                );
              } finally {
                setOpening(false);
              }
            }}
          >
            {opening ? "Opening…" : "Next sample"}
          </button>
        )}
      </div>
    </dialog>,
    document.body,
  );
}
