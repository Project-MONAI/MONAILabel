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

// Run with the built extension in QuPath's classpath.
import org.monailabel.qupath.Backend
import org.monailabel.qupath.DecisionChanged
import org.monailabel.qupath.HttpFailure
import org.monailabel.qupath.ReviewDecisions

def decision = { id, annotation, verdict, comment = "" -> [id: id, annotation_id: annotation, verdict: verdict, comment: comment] }
def decisions = [
    decision("d1", "a1", "accepted"),
    decision("d2", "a2", "changes_requested", "Trim the margin"),
    decision("d3", "a2", "pending"),
    decision("d4", "a3", "accepted"),
]
assert ReviewDecisions.latest(decisions, "a2").id == "d3"
assert ReviewDecisions.latest(decisions, "missing") == null
assert ReviewDecisions.latest(decisions, null) == null
assert decisions*.id == ["d1", "d2", "d3", "d4"]
assert ReviewDecisions.describe(decisions[1]) == "Needs changes · Trim the margin"
assert ReviewDecisions.describe(decisions[0]) == "Good"
assert ReviewDecisions.describe(decisions[2]) == "Pending review"
assert ReviewDecisions.describe(null) == "Pending review"

// Review belongs to a review session: an annotation session has none of it, also for a manager.
assert ReviewDecisions.offered(true, true)
assert !ReviewDecisions.offered(false, true) && !ReviewDecisions.offered(true, false) && !ReviewDecisions.offered(false, false)
assert ReviewDecisions.NOT_REVIEWING == "Review decisions are recorded in review mode. Open this sample from Reviews to decide on it. Nothing was recorded here."

// "No decision yet" reaches the server as null. Without the key it cannot check the review.
assert ReviewDecisions.json.toJson([verdict: "accepted", decision_id: null]) == '{"verdict":"accepted","decision_id":null}'
assert Backend.json.toJson([verdict: "accepted", decision_id: null]) == '{"verdict":"accepted"}'
assert ReviewDecisions.json.toJson([base_revision: 3L, covered_labels: [0L, 1L], comment: "", decision_id: "d2"]) ==
    '{"base_revision":3,"covered_labels":[0,1],"comment":"","decision_id":"d2"}'

// The server's rule: the decision named by the viewer must still be the latest.
def sent = []
def reloads = 0
def server = { List stored, Map seen, String verdict ->
    ReviewDecisions.send(seen, {
        sent.add(seen?.id)
        if (ReviewDecisions.latest(stored, "a2")?.id != seen?.id)
            throw new HttpFailure("A review decision changed. Refresh reviews and try again.", 409)
        def saved = decision("d" + (stored.size() + 1), "a2", verdict)
        stored.add(saved)
        saved
    }, { reloads++; ReviewDecisions.latest(stored, "a2") })
}
def stored = []
def first = server(stored, null, "changes_requested")
assert server(stored, first, "accepted").verdict == "accepted"
assert sent == [null, first.id] && reloads == 0

// A colleague's decision is loaded and reported. It is not answered with the new id.
stored = [decision("d1", "a2", "accepted")]
def seen = stored[0]
stored.add(decision("d2", "a2", "changes_requested", "Missed nuclei"))
sent.clear()
DecisionChanged changed = null
try { server(stored, seen, "accepted") } catch (DecisionChanged error) { changed = error }
assert changed.message == "Another reviewer's decision arrived: Needs changes · Missed nuclei. Your review was not saved. Check it, then decide again."
assert changed.decision.id == "d2" && sent == ["d1"] && reloads == 1 && stored.size() == 2
assert server(stored, changed.decision, "accepted").verdict == "accepted"

// Other conflicts and failures keep their own message.
def refuse = { Exception failure -> ReviewDecisions.send(seen, { throw failure }, { reloads++; seen }) }
def superseded = new HttpFailure("This annotation was superseded. Review the current revision.", 409)
def caught = null
try { refuse(superseded) } catch (HttpFailure error) { caught = error }
assert caught.is(superseded) && reloads == 2
def denied = new HttpFailure("Reviewer permission is required.", 403)
try { refuse(denied) } catch (HttpFailure error) { caught = error }
assert caught.is(denied) && reloads == 2
def offline = new IOException("Connection refused")
try { refuse(offline) } catch (IOException error) { caught = error }
assert caught.is(offline) && reloads == 2
println "QUPATH_REVIEW_DECISIONS_OK"
