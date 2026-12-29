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
import qupath.lib.io.PathIO
import qupath.lib.objects.PathObjects
import qupath.lib.roi.RoiTools
import java.nio.file.Files

/**
 * Region work on a whole slide. A label map has the size of its region and is placed at the
 * region's corner; nothing the size of the slide is ever built. Each submitted region has
 * its own revisions on the server.
 */
class SlideRegions {
    static final String UNIT = 'MONAILabel.ReviewUnit'
    static final String REVISIONS = 'MONAILabel.RegionRevisions'
    static final String PROPOSALS = 'MONAILabel.RegionProposals'
    /** Regions fetched by one load; each may hold as many pixels as a whole ordinary image. */
    static final int LOAD_LIMIT = 16
    /** Shown where an ordinary image offers its full image, which a slide never sends. */
    static final String PROMPT = 'Draw and select a box or area first'

    /** One text for a region, however its numbers were parsed. */
    static String key(Map scope) {
        def runs = scope.runs == null ? '' : scope.runs.collect { (it[0] as long) + '-' + (it[1] as long) }.join(',')
        return [scope.x as long, scope.y as long, scope.width as long, scope.height as long, runs].join(':')
    }
    /** A region with the pixels its outline covers, as a selection in the viewer has them. */
    static Map selection(Map scope) {
        byte[] pixels = new byte[(scope.width as int) * (scope.height as int)]
        if (scope.runs == null) Arrays.fill(pixels, (byte)1)
        else scope.runs.each { run -> Arrays.fill(pixels, run[0] as int, run[1] as int, (byte)1) }
        return [scope: scope, pixels: pixels]
    }
    static boolean touches(object, Map scope) {
        def roi = object.ROI
        double x = scope.x as double, y = scope.y as double
        return roi != null && roi.boundsX < x + (scope.width as double) && roi.boundsX + roi.boundsWidth > x &&
            roi.boundsY < y + (scope.height as double) && roi.boundsY + roi.boundsHeight > y
    }
    /** Whether an outline covers exactly the pixels of a region. */
    static boolean same(object, Map scope, int width, int height) {
        try { return key((Map)SelectionRegion.captureObject(object, width, height).scope) == key(scope) }
        catch (IllegalArgumentException ignored) { return false }
    }
    /** The outline of a region at its place on the image, traced from its own pixels only. */
    static outline(Map region) {
        byte[] covered = new byte[region.pixels.length]
        for (int i = 0; i < covered.length; i++) covered[i] = (byte)(region.pixels[i] != 0 ? 1 : 0)
        def scope = region.scope
        return MaskObjects.decode(covered, scope.width as int, scope.height as int, [[id: 1, name: 'Selection']])[0].ROI
            .translate(scope.x as double, scope.y as double)
    }
    /** Class IDs of the label objects inside a region, row by row from its corner. */
    static byte[] encode(Collection objects, Map region, List labels) {
        def scope = region.scope
        def local = objects.findAll { touches(it, scope) }.collect { object ->
            PathObjects.createAnnotationObject(object.ROI.translate(-(scope.x as double), -(scope.y as double)), object.pathClass)
        }
        byte[] mask = MaskObjects.encode(local, scope.width as int, scope.height as int, labels)
        for (int i = 0; i < mask.length; i++) if (region.pixels[i] == 0) mask[i] = 0
        return mask
    }
    /** Label objects of a region's label map, at their place on the slide. */
    static List decode(byte[] mask, Map scope, List labels) {
        MaskObjects.decode(mask, scope.width as int, scope.height as int, labels).collect { object ->
            def placed = PathObjects.createAnnotationObject(object.ROI.translate(scope.x as double, scope.y as double), object.pathClass)
            placed.setName(object.name); placed
        }
    }
    /** The label objects that a new label map of the region would cut or remove. */
    static List inside(Collection objects, Map region, cut = null) {
        cut = cut ?: outline(region)
        objects.findAll {
            !SelectionRegion.guide(it) && it.ROI?.isArea() && touches(it, region.scope) && it.ROI.geometry.intersects(cut.geometry)
        }
    }
    /** Every object, with the label objects inside the region replaced by those of `mask`. */
    static List replacement(Collection objects, byte[] mask, List labels, Map region) {
        def cut = outline(region)
        def affected = inside(objects, region, cut)
        List result = []
        objects.each { object ->
            if (!affected.contains(object)) { result.add(object); return }
            def remainder = RoiTools.combineROIs(object.ROI, cut, RoiTools.CombineOp.SUBTRACT)
            if (!remainder.isEmpty()) {
                def preserved = PathObjects.createAnnotationObject(remainder, object.pathClass)
                preserved.setName(object.name); preserved.getMetadata().putAll(object.getMetadata())
                preserved.setLocked(object.isLocked()); result.add(preserved)
            }
        }
        return result + decode(mask, region.scope, labels)
    }

    final AnnotationPanel panel
    /** The revision of each region that the objects shown here were loaded from or submitted as. */
    Map<String, Long> revisions = [:]
    /** The latest review decision of each submitted region that this reviewer was shown. */
    Map<String, Map> seen = [:]
    /** The region whose labels came from the proposal a submission may name. */
    String proposalKey
    /** The proposal of each region that an annotated area left here, until the region is submitted. */
    Map<String, String> proposals = [:]

    SlideRegions(AnnotationPanel panel) { this.panel = panel }

    /** A slide's own revision only counts submissions; a draft here is not based on it. */
    void adopt(Object data) {
        if (data instanceof Map && data.asset_id == panel.asset.id && data.base_revision != null)
            panel.asset = panel.asset + [revision: data.base_revision]
    }
    void stamp() {
        panel.imageData.setProperty(REVISIONS, new HashMap(revisions))
        panel.imageData.setProperty(PROPOSALS, new HashMap(proposals))
    }
    /** Another sample opens: what was known about the regions of the last one no longer applies. */
    void forget() { revisions = [:]; seen = [:]; proposalKey = null; proposals = [:] }
    /** Whether the selection is the outline of a submitted region that was shown for review. */
    boolean chosen() {
        def selected = panel.imageData?.hierarchy?.selectionModel?.selectedObjects
        selected != null && selected.size() == 1 && SelectionRegion.guide(selected.first()) && selected.first().getMetadata()[UNIT] != null
    }
    /** Regions to fetch, with the one asked for first: a load takes a limited number of them. */
    static List first(List units, String wanted) { wanted ? units.sort(false) { it.id == wanted ? 0 : 1 } : units }
    /** A request about a region names that region's revision, 0 before it is submitted; nothing else on a slide has one. */
    void base(Map context, Map region) {
        if (region) context.base_revision = revisions[key((Map)region.scope)] ?: 0L
        else context.remove('base_revision')
    }

    void opened(List units) {
        revisions = new HashMap((Map)(panel.imageData.getProperty(REVISIONS) ?: [:]))
        proposals = new HashMap((Map)(panel.imageData.getProperty(PROPOSALS) ?: [:]))
        panel.serverButton.text = 'Load submitted regions'
        // Review buttons follow the regions shown, which a restored draft brings with it.
        panel.controls()
        def submitted = units.findAll { it.scope.kind == 'region' }
        if (!submitted) return
        boolean drawn = panel.imageData.hierarchy.annotationObjects.any { !SelectionRegion.guide(it) }
        if (drawn) panel.log(submitted.size() + ' region(s) of this slide are submitted. Choose Load submitted regions to see those not shown here.')
        else Platform.runLater { load() }
    }

    /** Show submitted regions that are not shown here at their current revision. `wanted` names one to fetch first. */
    void load(String wanted = null, Closure then = null) {
        if (panel.busy) return
        String pid = panel.project.id, aid = panel.asset.id
        Map known = new HashMap(revisions)
        boolean review = panel.canReview
        panel.background({
            def latest = panel.backend.request('/api/assets/' + aid)
            def units = ((List)panel.backend.request('/api/projects/' + pid + '/review-units')).findAll { it.asset_id == aid && it.scope.kind == 'region' }
            def decisions = review ? (List)panel.backend.request('/api/projects/' + pid + '/decisions') : []
            def missing = first(units.findAll { known[key((Map)it.scope.region)] != (it.revision as long) }, wanted)
            Map masks = [:]
            missing.take(LOAD_LIMIT).each { unit ->
                masks[unit.id] = panel.backend.request('/api/review-units/' + unit.id + '/region-mask?base_revision=' + (unit.revision as long), null, true)
            }
            [asset: latest, units: units, decisions: decisions, masks: masks, waiting: missing.size() - masks.size()]
        }, { result -> show(result); then?.call() })
    }
    private void show(Map result) {
        panel.checkImage()
        def imageData = panel.imageData
        List objects = new ArrayList(imageData.hierarchy.annotationObjects)
        List replaced = []
        List lines = []
        result.units.each { unit ->
            Map scope = (Map)unit.scope.region
            Map decision = ReviewDecisions.latest((List)result.decisions, unit.annotation_id)
            seen[(String)unit.id] = decision
            if (!result.masks.containsKey(unit.id)) return
            def region = selection(scope)
            replaced.addAll(inside(objects, region))
            objects = replacement(objects, (byte[])result.masks[unit.id], panel.project.labels, region)
            // The outline a person drew for this region is reused; otherwise one is added.
            def guide = objects.find { it.getMetadata()[UNIT] == unit.id } ?: objects.find { drawn ->
                SelectionRegion.guide(drawn) && touches(drawn, scope) && same(drawn, scope, imageData.server.width, imageData.server.height)
            }
            if (guide == null) {
                guide = PathObjects.createAnnotationObject(outline(region), null)
                guide.getMetadata().put(SelectionRegion.ROLE, 'true'); objects.add(guide)
            }
            guide.getMetadata().put(UNIT, (String)unit.id)
            if (!guide.name) guide.setName((String)unit.name)
            revisions[key(scope)] = unit.revision as long
            // Its labels are now the server's, not those of a proposal made here.
            proposals.remove(key(scope))
            lines.add(unit.name + ' · revision ' + (unit.revision as long) + (panel.canReview ? ' · ' + ReviewDecisions.describe(decision) : ''))
        }
        def kept = null
        if (replaced) {
            // Nothing drawn here is discarded without a copy.
            kept = Files.createTempFile(panel.root, 'replaced-objects-', '.geojson')
            PathIO.exportObjectsAsGeoJSON(kept.toFile(), replaced)
        }
        if (lines) { panel.remember(); panel.replaceObjects(objects) }
        panel.asset = result.asset
        stamp()
        panel.log((lines ? 'Loaded ' + lines.join('; ') + '.' : 'Every submitted region is already shown at its current revision.') +
            (result.waiting ? ' ' + result.waiting + ' more region(s) are waiting: choose Load submitted regions again.' : '') +
            (kept ? ' The objects they replaced are kept in ' + kept + ', which QuPath can import.' : ''))
        if (lines) {
            try { panel.saveDraft() }
            catch (Exception error) { panel.log('The local draft could not be updated. ' + error.message) }
        }
    }

    /** Put a proposal for the selected region into the objects shown; other objects stay. */
    void apply(Map proposal, byte[] mask, Map region) {
        if (proposal.asset_id != panel.asset.id) throw new IllegalStateException('Proposal belongs to another sample.')
        if (!proposal.image_region || !region) throw new IllegalStateException('No matching viewer region.')
        String id = key(region.scope)
        if (key((Map)proposal.image_region) != id)
            throw new IllegalStateException('Returned proposal scope differs from the requested selection.')
        if ((proposal.base_revision as long) != (revisions[id] ?: 0L))
            throw new IllegalStateException('This region changed on the server. Choose Load submitted regions before annotating it again.')
        def imageData = panel.imageData
        def selected = proposal.label_ids.collect { it as int }
        byte[] current = encode(SelectionRegion.labels(imageData), region, panel.project.labels)
        byte[] merged = SelectionRegion.merge(current, mask, selected, region.scope.width as int)
        def objects = replacement(imageData.hierarchy.annotationObjects, merged, panel.project.labels, region)
        panel.remember(); panel.replaceObjects(objects)
        imageData.hierarchy.selectionModel.setSelectedObject(region.object)
        if (!panel.submissionRegions.any { key((Map)it) == id }) panel.submissionRegions.add(new HashMap(region.scope))
        proposalKey = id; panel.proposalId = proposal.id
        panel.log('Applied labels inside the selected region of the slide. The outline and the annotations outside it are preserved. Correct them, then submit the region for review.')
    }

    /** Submit each drafted or selected region with a label map of its own pixels. */
    void submit() {
        def imageData = panel.imageData
        SelectionRegion.markSelectedGuides(imageData)
        List scopes = new ArrayList(panel.submissionRegions)
        def selected = imageData.hierarchy.selectionModel.selectedObjects
        if (selected.size() == 1 && SelectionRegion.guide(selected.first())) {
            Map scope = (Map)SelectionRegion.capture(imageData).scope
            if (!scopes.any { key((Map)it) == key(scope) }) scopes.add(scope)
        }
        if (!scopes) throw new IllegalArgumentException('Select the outline of the region to submit. A whole slide is submitted one region at a time.')
        def labels = SelectionRegion.labels(imageData)
        List covered = panel.project.labels.collect { it.id }
        String proposal = panel.proposalId, proposed = proposalKey, aid = panel.asset.id
        List work = scopes.collect { Map scope ->
            def metadata = [region: scope, base_revision: revisions[key(scope)] ?: 0L, covered_labels: covered]
            String named = proposal && proposed == key(scope) ? proposal : proposals[key(scope)]
            if (named) metadata.proposal_id = named
            [scope: scope, metadata: metadata, mask: encode(labels, selection(scope), panel.project.labels)]
        }
        panel.background({
            List saved = []
            String failure = null
            for (item in work) {
                try {
                    Map metadata = (Map)item.metadata
                    // A proposal that came back with a draft may no longer stand for its region. The region is then submitted as one that began as none.
                    if (metadata.proposal_id && !panel.backend.standingProposal((String)metadata.proposal_id, [id: aid, revision: metadata.base_revision]))
                        metadata = metadata.findAll { it.key != 'proposal_id' }
                    saved.add([scope: item.scope, annotation: panel.backend.submitSlideRegion(aid, metadata, (byte[])item.mask)])
                }
                catch (Exception error) { failure = error.message ?: error.toString(); break }
            }
            [saved: saved, failure: failure]
        }, { result ->
            result.saved.each { item ->
                String id = key((Map)item.scope)
                revisions[id] = item.annotation.revision as long
                panel.submissionRegions.removeAll { key((Map)it) == id }
                if (id == proposed) { panel.proposalId = null; proposalKey = null }
                proposals.remove(id)
                // A new revision starts without a review decision.
                seen.remove((String)item.annotation.unit_id)
            }
            if (result.saved) {
                panel.asset = panel.asset + [revision: result.saved.last().annotation.source_revision]
                stamp(); panel.saveAfterSubmission()
            }
            String text = (result.saved ? 'Submitted ' + result.saved.size() + ' region(s) of this slide for independent review.' : 'No region was submitted.') +
                (result.failure ? ' ' + (work.size() - result.saved.size()) + ' region(s) were not submitted: ' + result.failure : '')
            // Only a submission that went through whole moves on to the next sample.
            if (result.failure || !result.saved) panel.log(text) else panel.saved(text)
        })
    }

    /** Record a review decision on the selected region, as it is stored on the server. */
    void decide(String verdict, String suppliedComment) {
        def imageData = panel.imageData
        def selected = imageData.hierarchy.selectionModel.selectedObjects
        if (selected.size() != 1) throw new IllegalArgumentException('Select the outline of one submitted region to review it.')
        def region = SelectionRegion.captureObject(selected.first(), imageData.server.width, imageData.server.height)
        String id = key((Map)region.scope)
        // An ordinary image is shown at one revision, so its regions are at the server's own.
        Long shownRevision = revisions[id]
        boolean slide = panel.asset.slide
        if (!shownRevision && slide) throw new IllegalArgumentException('This region is not shown from the server. Choose Load submitted regions, then select its outline.')
        byte[] shown = encode(SelectionRegion.labels(imageData), region, panel.project.labels)
        String comment = suppliedComment == null ? panel.reviewComment.text : suppliedComment
        String pid = panel.project.id, aid = panel.asset.id
        Map known = new HashMap(seen)
        panel.background({
            def unit = ((List)panel.backend.request('/api/projects/' + pid + '/review-units')).find {
                it.asset_id == aid && it.scope.kind == 'region' && key((Map)it.scope.region) == id
            }
            if (unit == null || (shownRevision && (unit.revision as long) != shownRevision))
                throw new IllegalStateException(slide ? 'This region changed on the server. Choose Load submitted regions to see its current revision.' :
                    'This region is no longer submitted for review. Open the sample again to see what is.')
            long revision = unit.revision as long
            byte[] stored = (byte[])panel.backend.request('/api/review-units/' + unit.id + '/region-mask?base_revision=' + revision, null, true)
            // A decision is about the submitted labels, so they must be the ones on screen.
            if (!Arrays.equals(stored, shown))
                throw new IllegalStateException(slide ? RegionCorrections.EDITED :
                    'The labels shown in this region differ from its submitted revision. Submit the region, or load it again, before deciding.')
            Map previous = (Map)known[(String)unit.id]
            byte[] body = ReviewDecisions.json.toJson([base_revision: revision, verdict: verdict, comment: comment, decision_id: previous?.id]).getBytes('UTF-8')
            String decisions = '/api/projects/' + pid + '/decisions'
            try {
                def saved = ReviewDecisions.send(previous,
                    { panel.backend.request('/api/review-units/' + unit.id + '/decision', body, false, ['Content-Type': 'application/json']) },
                    { ReviewDecisions.latest((List)panel.backend.request(decisions), unit.annotation_id) })
                return [unit: unit, decision: saved, revision: revision]
            } catch (DecisionChanged changed) {
                // A colleague's newer decision is shown. It is never answered automatically.
                Platform.runLater { seen[(String)unit.id] = changed.decision }
                throw changed
            }
        }, { result ->
            seen[(String)result.unit.id] = (Map)result.decision
            panel.reviewComment.clear()
            panel.saved('Review saved: ' + (verdict == 'accepted' ? 'Good' : 'Needs changes') + ' · ' + result.unit.name + ' · revision ' + result.revision + '.')
        })
    }
}
