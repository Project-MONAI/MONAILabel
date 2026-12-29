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
package org.monailabel.qupath

import com.google.gson.GsonBuilder

/** A review names the decision its reviewer last saw, so a colleague's newer one is never overwritten unseen. */
class ReviewDecisions {
    // "No decision yet" must reach the server as null. Backend.json leaves null entries out.
    static final json = new GsonBuilder().serializeNulls().create()
    /** What the conversation says to a review decision that reaches an annotation session. */
    static final String NOT_REVIEWING = 'Review decisions are recorded in review mode. Open this sample from Reviews to decide on it. Nothing was recorded here.'

    /**
     * Whether the panel shows and records anything of review: the decision buttons, the comment, the review
     * aids and the chat's review action. Only in a review session, for an account that may review; an
     * annotation session has none of it, whatever the roles of the account.
     */
    static boolean offered(boolean reviewMode, boolean canReview) { reviewMode && canReview }

    /** The newest decision for one annotation. The server lists them oldest first. */
    static Map latest(List decisions, Object annotationId) {
        annotationId == null ? null : (Map)decisions.reverse().find { it.annotation_id == annotationId }
    }

    static String describe(Map decision) {
        String verdict = [accepted: 'Good', changes_requested: 'Needs changes'][decision?.verdict] ?: 'Pending review'
        decision?.comment ? verdict + ' · ' + decision.comment : verdict
    }

    /**
     * Send one review that names the decision `seen`. When the server refuses it because another
     * decision arrived, report that one for the reviewer to read. It is never sent again here.
     */
    static Object send(Map seen, Closure request, Closure reload) {
        try { return request() }
        catch (HttpFailure error) {
            if (error.status != 409) throw error
            Map latest = (Map)reload()
            // Another conflict, such as a newer revision, keeps its own message.
            if (latest?.id == seen?.id) throw error
            throw new DecisionChanged(latest)
        }
    }
}

class DecisionChanged extends IOException {
    final Map decision
    DecisionChanged(Map decision) {
        super("Another reviewer's decision arrived: " + ReviewDecisions.describe(decision) + '. Your review was not saved. Check it, then decide again.')
        this.decision = decision
    }
}
