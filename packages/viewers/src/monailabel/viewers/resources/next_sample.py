# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Moving on to the next sample from the Slicer panel. Loaded in Slicer's Python.

The server names the next sample: it keeps the order and the rules of My Work and Reviews.
The panel only makes sure that no edit is lost when the open sample is left.
"""

import time
import urllib.parse

import qt
import volume_drafts
import volume_files

# Attribute, text and tooltip. The decision buttons keep their names and add "and next".
BUTTONS = (
    (
        "save_next_button",
        "Submit and next",
        "Submit the complete annotation for review and open the next sample",
    ),
    (
        "good_next_button",
        "Accept current mask and next",
        "Accept the segmentation, including your corrections, and open the next sample",
    ),
    (
        "bad_next_button",
        "Request changes and next",
        "Return the annotation without submitting local edits and open the next sample",
    ),
    (
        "next_button",
        "Next sample",
        "Open the next sample that is waiting for you, without submitting this one",
    ),
)
UNSAVED = (
    "Recent edits to this sample are not in your saved draft. Opening a sample now discards them."
)
# How long, and how often, a draft is tried before the person is asked instead.
PATIENCE, ATTEMPTS = 20.0, 3


def add_controls(dock):
    """Add the buttons below the ones they extend. Also runs on an in-place update."""
    for name, text, tip in BUTTONS:
        if getattr(dock, name, None) is not None:
            continue
        button = qt.QPushButton(text)
        button.setObjectName("monailabel-" + name.replace("_button", "").replace("_", "-"))
        button.setToolTip(tip)
        setattr(dock, name, button)
        index = -1
        if name == "save_next_button":
            index = dock.layout.indexOf(dock.save_button)
        elif name != "next_button":
            # The two decision buttons share a row. Their longer forms go below it.
            rows = [dock.layout.itemAt(i).layout() for i in range(dock.layout.count())]
            found = [i for i, row in enumerate(rows) if row and row.indexOf(dock.good_button) >= 0]
            index = found[0] + (name == "bad_next_button") if found else -1
        if index < 0:
            dock.layout.addWidget(button)
        else:
            dock.layout.insertWidget(index + 1, button)


def allowed(dock):
    """Whether this account works in the queue of the session's mode."""
    return bool(dock.can_review if dock.review_mode else dock.can_annotate)


def refresh(dock, busy, reviewable):
    """Follow the panel's state. Called whenever it enables or disables its controls."""
    waiting = busy or bool(getattr(dock, "leaving", None))
    # The queue is the one of the session's mode, so a decision moves on only in a review.
    deciding = bool(reviewable and dock.review_mode)
    states = {
        "save_next_button": (dock.can_annotate, dock.can_annotate and not dock.review_mode),
        "good_next_button": (deciding, deciding),
        "bad_next_button": (deciding, deciding),
    }
    states["next_button"] = (allowed(dock), allowed(dock))
    for name, (usable, shown) in states.items():
        button = getattr(dock, name, None)
        if button is not None:
            button.setEnabled(not waiting and bool(usable))
            button.setVisible(bool(shown))


def unsaved(dock):
    """Whether leaving the open sample loses edits: neither submitted nor in its draft."""
    recovery = dock.recovery
    if not recovery or not recovery.unsaved():
        return False
    try:
        # A mask that was just submitted is safe before the draft helper has noticed it.
        return volume_drafts.fingerprint(dock.current_mask()) != recovery.baseline
    except Exception:
        return True


def start(dock, done=None):
    """Go to the sample that the server names next.

    `done` is the title of a submission that was just completed. Edits that are not in
    the draft are saved first. If they cannot be saved, the person decides.
    """
    if dock.future or dock.job_id or dock.loading or getattr(dock, "leaving", None):
        return
    if unsaved(dock):
        dock.leaving = {"since": time.monotonic(), "done": done, "attempts": 0}
        dock.set_busy(False)
        tick(dock)
        return
    ask(dock, done)


def tick(dock):
    """Leave the open sample once its edits are in the draft."""
    leaving = getattr(dock, "leaving", None)
    if not leaving:
        return
    if dock.future or dock.job_id or dock.loading:
        # Something else was started meanwhile. Moving on is asked for again.
        dock.leaving = None
        return
    recovery = dock.recovery
    if recovery is not None and recovery.saving is not None:
        # A save is on its way. It may be an earlier one, so the edits are checked after it.
        return
    if not unsaved(dock):
        dock.leaving = None
        ask(dock, leaving["done"])
    elif (
        leaving["attempts"] >= ATTEMPTS
        or recovery.failures
        or time.monotonic() - leaving["since"] > PATIENCE
        or not recovery.flush()
    ):
        # The draft cannot take these edits now. Only the person gives them up.
        dock.leaving = None
        if dock.confirm(UNSAVED, "Unsaved edits"):
            ask(dock, leaving["done"], confirmed=True)
        else:
            dock.set_busy(False)
    else:
        leaving["attempts"] += 1


def ask(dock, done=None, confirmed=False):
    query = {"viewer": "slicer", "mode": "review" if dock.review_mode else "annotation"}
    if dock.asset:
        query["current"] = dock.asset["id"]
    path = f"/api/projects/{dock.project_id}/next-sample?" + urllib.parse.urlencode(query)
    dock.run(lambda: dock.request(path), lambda answer: answered(dock, answer, done, confirmed))


def answered(dock, answer, done, confirmed):
    item = answer.get("next")
    if not item:
        # The server's own sentence when nothing is waiting.
        message = answer.get("message") or "No more samples are waiting for you in this project."
        if done:
            dock.submission_complete(done, message, offer_next=False)
        else:
            dock.append_message("Assistant", message)
        return
    waiting = answer.get("remaining") or 0
    dock.append_message(
        "Assistant",
        # The name as the panel shows it for an open sample.
        f"Opening the next sample: {volume_files.volume_name(item['name'])}."
        + (f" {waiting} more waiting." if waiting else ""),
    )
    dock.open_asset(item["asset_id"], item["name"], confirmed=confirmed)
