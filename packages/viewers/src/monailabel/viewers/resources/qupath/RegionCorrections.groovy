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

import javafx.application.Platform

/**
 * A reviewer's corrections inside a submitted region of a whole slide. The labels shown in the
 * region become its next revision on the server, which records Good on it. Only that region is
 * sent, and only when it is still at the revision shown here.
 */
class RegionCorrections {
    static final String SELECT = 'Select the outline of one submitted region to accept it with your corrections.'
    static final String NOT_SHOWN = 'This region is not shown from the server. Choose Load submitted regions, then select its outline.'
    static final String CHANGED = 'This region has a newer revision on the server, so your corrections were not saved. They stay on screen. ' +
        'Choose Load submitted regions to see the current revision: the objects it replaces are kept in a file.'
    /** Good and Needs changes are about the submitted labels; this says how edited ones are accepted. */
    static final String EDITED = 'The labels shown in this region differ from its submitted revision. ' +
        'Choose Good with corrections to accept them as its next revision, or undo your changes before deciding.'

    static Map metadata(long revision, List labels, String comment, Map seen) {
        [base_revision: revision, covered_labels: labels.collect { it.id }, comment: comment ?: '', decision_id: seen?.id]
    }

    /**
     * Send the labels shown in one region as its reviewer's corrections. `backend` answers
     * `request(path)` and `correctSlideRegion(unit, metadata, mask)`. A region that is no longer
     * at the revision shown is refused before anything is sent. `noticed` is told a colleague's
     * newer decision, which is never answered automatically.
     */
    static Map send(backend, String projectId, String assetId, String region, long shown, List labels,
                    String comment, Map seen, byte[] mask, Closure noticed = null) {
        def unit = ((List)backend.request('/api/projects/' + projectId + '/review-units')).find {
            it.asset_id == assetId && it.scope.kind == 'region' && SlideRegions.key((Map)it.scope.region) == region
        }
        if (unit == null || (unit.revision as long) != shown) throw new IllegalStateException(CHANGED)
        Map previous = (Map)seen[(String)unit.id]
        try {
            def review = ReviewDecisions.send(previous,
                { backend.correctSlideRegion((String)unit.id, metadata(shown, labels, comment, previous), mask) },
                { ReviewDecisions.latest((List)backend.request('/api/projects/' + projectId + '/decisions'), unit.annotation_id) })
            return [unit: unit, review: review]
        } catch (DecisionChanged changed) {
            noticed?.call((String)unit.id, changed.decision)
            throw changed
        } catch (HttpFailure refused) {
            // The remaining conflict: the region was revised after it was looked up.
            if (refused.status == 409) throw new IllegalStateException(CHANGED)
            throw refused
        }
    }

    /** What the reviewer reads once the server holds the review. */
    static String saved(Map unit, Map review, long reviewed) {
        long revision = review.annotation.revision as long
        revision == reviewed ?
            'Review saved: Good · ' + unit.name + ' · revision ' + revision + '. Nothing in it was changed.' :
            'Review saved: Good with corrections · ' + unit.name + ' · revision ' + revision + ' corrects revision ' + reviewed + '.'
    }

    final AnnotationPanel panel
    RegionCorrections(AnnotationPanel panel) { this.panel = panel }

    /** Accept the selected region of the slide as it is shown here. */
    void accept(String suppliedComment = null) {
        def imageData = panel.imageData
        def regions = panel.slideRegions
        def selected = imageData.hierarchy.selectionModel.selectedObjects
        if (selected.size() != 1 || !SelectionRegion.guide(selected.first())) throw new IllegalArgumentException(SELECT)
        def region = SelectionRegion.captureObject(selected.first(), imageData.server.width, imageData.server.height)
        String id = SlideRegions.key((Map)region.scope)
        Long shown = regions.revisions[id]
        if (!shown) throw new IllegalArgumentException(NOT_SHOWN)
        byte[] mask = SlideRegions.encode(SelectionRegion.labels(imageData), region, panel.project.labels)
        String comment = suppliedComment == null ? panel.reviewComment.text : suppliedComment
        String pid = panel.project.id, aid = panel.asset.id
        List labels = panel.project.labels
        Map known = new HashMap(regions.seen)
        panel.background({
            send(panel.backend, pid, aid, id, shown, labels, comment, known, mask) { String unit, Map decision ->
                Platform.runLater { regions.seen[unit] = decision }
            }
        }, { result ->
            Map annotation = (Map)result.review.annotation
            regions.revisions[id] = annotation.revision as long
            regions.seen[(String)result.unit.id] = (Map)result.review.decision
            // A slide's own revision counts the revisions of its regions.
            if ((annotation.revision as long) != shown) panel.asset = panel.asset + [revision: annotation.source_revision]
            regions.stamp(); panel.saveAfterSubmission(); panel.reviewComment.clear()
            panel.saved(saved((Map)result.unit, (Map)result.review, shown))
        })
    }
}
