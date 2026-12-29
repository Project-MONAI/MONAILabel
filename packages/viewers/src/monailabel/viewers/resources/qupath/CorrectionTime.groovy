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

import javafx.event.EventType
import javafx.scene.input.KeyEvent
import javafx.scene.input.MouseEvent
import javafx.scene.input.RotateEvent
import javafx.scene.input.ScrollEvent
import javafx.scene.input.ZoomEvent

/**
 * How long a person worked on the open sample in QuPath, and how many times they changed its
 * labels. The server keeps both numbers with a submitted revision. A second counts when the
 * person used the mouse or the keyboard in QuPath within the cut-off before it. An edit is one
 * action that left the labelled areas different. Neither number says what was done, or when.
 */
class CorrectionTime {
    /** How long after the latest input the person still counts as at work, in milliseconds. */
    static final long IDLE = 30000L
    /** The most the server accepts. */
    static final long MOST_SECONDS = 604800L, MOST_EDITS = 1000000L
    /** Where a QuPath draft keeps both numbers. */
    static final String KEPT = 'MONAILabel.CorrectionTime'
    /** JavaFX's events for input from the person. A pointer that only moves is not one of them; a drag is, for as long as it lasts. */
    static final Set<EventType> INPUT = [MouseEvent.MOUSE_PRESSED, MouseEvent.MOUSE_DRAGGED, MouseEvent.MOUSE_RELEASED,
        ScrollEvent.SCROLL, ZoomEvent.ZOOM, RotateEvent.ROTATE, KeyEvent.KEY_PRESSED] as Set

    /**
     * The annotations that are labels: each with its class and its shape. QuPath replaces the
     * shape of an object that is edited and never alters it, so an edit shows as another shape,
     * class or object. A selection box has no class, and a line no area.
     */
    static Map labels(Collection objects) {
        Map found = new IdentityHashMap()
        objects.each { if (it.pathClass != null && it.ROI?.isArea()) found[it] = [it.pathClass, it.ROI] }
        found
    }
    static boolean same(Map labels, Map others) {
        labels.size() == others.size() && labels.every { object, now ->
            def before = others[object]
            before != null && now[0] == before[0] && now[1].is(before[1])
        }
    }

    /** Milliseconds that only go forward. */
    final Closure now
    long idle
    /** Milliseconds at work up to the latest input, and when that input was. */
    private long counted = 0L
    private Long latest
    private long edits = 0L
    /** What the last report covered, until its outcome is known. */
    private long reportedSeconds = 0L, reportedEdits = 0L
    private Map shown = [:]

    CorrectionTime(Closure now = { System.nanoTime().intdiv(1000000L) }, long idle = IDLE) { this.now = now; this.idle = idle }

    /** What the time since the latest input adds: no more than the cut-off. */
    private long since(long at) { latest == null ? 0L : Math.min(at - latest, idle) }

    synchronized void input() {
        long at = now() as long
        counted += since(at); latest = at
    }
    synchronized long seconds() { (counted + since(now() as long)).intdiv(1000L) }
    synchronized long getEdits() { edits }

    /** Look at QuPath's annotations. With `count`, it is one edit when their labels are not the ones seen last. */
    synchronized void look(Collection objects, boolean count) {
        Map found = labels(objects)
        if (count && !same(found, shown)) edits++
        shown = found
    }

    /** The two numbers for a request that saves the mask, within what the server accepts. */
    synchronized Map report() {
        reportedSeconds = seconds(); reportedEdits = edits
        [active_seconds: Math.min(reportedSeconds, MOST_SECONDS), edits: Math.min(reportedEdits, MOST_EDITS)]
    }
    /** The server saved the mask of the last report: both numbers start again. What came after the report is kept. */
    synchronized void submitted() {
        counted -= reportedSeconds * 1000L; edits -= reportedEdits
        reportedSeconds = 0L; reportedEdits = 0L
    }

    /** Both numbers as a draft keeps them. */
    synchronized List kept() { [seconds(), edits] }
    /** Another sample, or this one again from the server: both numbers start at zero, or where its draft `kept` them. */
    synchronized void begin(Object kept = null) {
        boolean usable = kept instanceof List && kept.size() == 2 && kept.every { it instanceof Number && it >= 0 }
        counted = usable ? Math.min(kept[0] as long, MOST_SECONDS) * 1000L : 0L
        edits = usable ? Math.min(kept[1] as long, MOST_EDITS) : 0L
        latest = null; reportedSeconds = 0L; reportedEdits = 0L
    }
}
