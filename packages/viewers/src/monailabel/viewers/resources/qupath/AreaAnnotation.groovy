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
import javafx.scene.control.Alert
import javafx.scene.control.ButtonType
import qupath.lib.objects.PathObjects
import qupath.lib.roi.ROIs
import qupath.lib.roi.RectangleROI
import qupath.lib.roi.RoiTools

/**
 * Annotation of an area of a whole slide that is larger than one region. The server annotates
 * it in tiles as one job and answers with a label map for each of a few regions. Neither the
 * slide nor anything of the area's size is sent or held here.
 */
class AreaAnnotation {
    /** The tiles an ordinary image is annotated in. */
    static final Map TILING = [tile_size: 256, overlap: 32]
    /** The most tiles the server annotates in one request. */
    static final int MAX_TILES = 4096
    static final String TYPED = 'This selection is larger than one region. Choose ▶ Update region to annotate it in tiles, as several regions.'
    static final String RECTANGLE = 'An area larger than one region is annotated as a rectangle. Draw it with the rectangle tool, select it and choose ▶ Update region.'
    static final String LABELED = 'The selected rectangle is a labeled object. Draw a rectangle without a class around the area to annotate it in tiles.'
    static final String TARGET = 'Choose one of this project\'s labels as the target before annotating an area.'
    static final String OCCUPIED = 'This area already holds annotations or regions. Select an area clear of them, or remove them first.'
    static final String CANCELLED = 'The annotation of the area was cancelled. Nothing was changed.'
    static final String CHANGED = 'The area or the objects in it changed while it was annotated, so the result is not shown. Annotate the area again.'
    static final String DECLINED = 'Nothing was sent. The area was not annotated.'

    /** The rectangle of a selection that holds more pixels than one region may; null when it is one region. */
    static Map area(object, int width, int height) {
        def roi = object?.ROI
        if (roi == null || !object.isAnnotation() || !roi.isArea()) return null
        int x = Math.max(0, (int)Math.floor(roi.boundsX)), y = Math.max(0, (int)Math.floor(roi.boundsY))
        int right = Math.min(width, (int)Math.ceil(roi.boundsX + roi.boundsWidth))
        int bottom = Math.min(height, (int)Math.ceil(roi.boundsY + roi.boundsHeight))
        if (right <= x || bottom <= y || (long)(right - x) * (bottom - y) <= MaskObjects.MAX_PIXELS) return null
        if (!(roi instanceof RectangleROI)) throw new IllegalArgumentException(RECTANGLE)
        [x: x, y: y, width: right - x, height: bottom - y]
    }
    static int tiles(Map area) {
        int step = (TILING.tile_size as int) - 2 * (TILING.overlap as int)
        (int)Math.ceil((area.width as int) / (double)step) * (int)Math.ceil((area.height as int) / (double)step)
    }
    /** Said here, before anything is asked of the server, with what a person can do about it. */
    static void requireBounded(Map area) {
        int needed = tiles(area), step = (TILING.tile_size as int) - 2 * (TILING.overlap as int), side = 64 * step
        if (needed > MAX_TILES) throw new IllegalArgumentException(String.format(Locale.US,
            'This area of %,d × %,d pixels needs %,d tiles, and one request annotates at most %,d, for example %,d × %,d pixels. ' +
            'Select a smaller area, or annotate it in parts.', area.width as int, area.height as int, needed, MAX_TILES, side, side))
    }
    static Map label(List labels, String target) {
        def found = labels.find { (it.id as int) != 0 && it.name.toString().equalsIgnoreCase((target ?: '').trim()) }
        if (found == null) throw new IllegalArgumentException(TARGET)
        (Map)found
    }
    static Map request(Map area, Map label, String modelId, boolean remote) {
        def body = [area: area, label_ids: [label.id], image_tiling: TILING, allow_remote: remote]
        if (modelId) body.model_id = modelId
        body
    }
    /** Whether anything but the area's own outline lies in it: an area never replaces work. */
    static boolean occupied(Collection objects, drawn, Map area) {
        objects.any { !it.is(drawn) && SlideRegions.touches(it, area) }
    }
    /** The outline of one region of the area, as a selection drawn by hand is marked. */
    static outline(Map scope, plane) {
        def guide = PathObjects.createAnnotationObject(
            ROIs.createRectangleROI(scope.x as double, scope.y as double, scope.width as double, scope.height as double, plane), null)
        guide.getMetadata().put(SelectionRegion.ROLE, 'true')
        guide
    }
    /**
     * The objects of an area's regions, each given as [scope, objects]. A label keeps one object
     * for what lies inside each region, so an edit costs what it costs in one region, and has
     * one more for the structures that reach a border of a region: there the pieces of one
     * structure are joined, so none is cut or counted twice.
     */
    static List stitch(Collection found) {
        List kept = []
        Map crossing = [:], names = [:]
        found.each { item ->
            Map scope = (Map)item.scope
            double left = scope.x as double, top = scope.y as double
            double right = left + (scope.width as double), bottom = top + (scope.height as double)
            item.objects.each { object ->
                def (edge, inside) = RoiTools.splitROI(object.ROI).split {
                    it.boundsX <= left || it.boundsY <= top || it.boundsX + it.boundsWidth >= right || it.boundsY + it.boundsHeight >= bottom
                }
                if (edge.isEmpty()) { kept.add(object); return }
                ((List)crossing.computeIfAbsent(object.pathClass) { [] }).addAll(edge)
                names[object.pathClass] = object.name
                if (!inside.isEmpty()) kept.add(named(RoiTools.union(inside), object.pathClass, (String)object.name))
            }
        }
        crossing.each { pathClass, pieces -> kept.add(named(RoiTools.union((List)pieces), pathClass, (String)names[pathClass])) }
        kept
    }
    private static named(roi, pathClass, String name) {
        def object = PathObjects.createAnnotationObject(roi, pathClass)
        object.setName(name)
        object
    }
    static String done(int regions, int tiles) {
        'Annotated the area in ' + String.format(Locale.US, '%,d', tiles) + (tiles == 1 ? ' tile, as ' : ' tiles, as ') + regions + ' region(s) with an outline each. ' +
            'An object that crosses a border between two regions is kept whole. Correct the objects, then submit the regions for review.'
    }
    /** What the panel shows of a job that waits or runs. */
    static String state(Map job) { job.status + (job.progress_message ? ' · ' + job.progress_message : '') }
    /**
     * Start the job, follow it and fetch its regions as objects. `started` is told the job, for
     * Cancel, and `progress` each state of it. When the server first asks for agreement to
     * send tiles to a remote model, its question is returned and nothing was started.
     */
    static Map annotate(backend, String assetId, Map body, List labels, Closure started, Closure progress, long pause = 500) {
        Map job
        try { job = (Map)backend.request('/api/assets/' + assetId + '/slide/area-annotations', body) }
        catch (HttpFailure refused) {
            // Tiles leave the server only after the person agreed to it here.
            if (refused.status != 428 || body.allow_remote) throw refused
            return [confirm: refused.message]
        }
        String id = job.id
        started(id)
        while (job.status in ['queued', 'running']) {
            progress(job)
            Thread.sleep(pause)
            job = (Map)backend.request('/api/jobs/' + id)
        }
        if (job.status == 'cancelled') throw new IOException(CANCELLED)
        if (job.status != 'succeeded') throw new IOException((String)(job.error ?: job.status))
        // One region at a time: its label map becomes objects and is let go.
        List regions = job.result.proposal_ids.collect { proposalId ->
            Map proposal = (Map)backend.request('/api/proposals/' + proposalId)
            if (proposal.asset_id != assetId) throw new IllegalStateException('Proposal belongs to another sample.')
            byte[] mask = (byte[])backend.request('/api/proposals/' + proposalId + '/mask.bin', null, true)
            [proposal: proposal, objects: SlideRegions.decode(mask, (Map)proposal.image_region, labels)]
        }
        [regions: regions, tiles: job.result.tiles as int]
    }

    final AnnotationPanel panel
    /** Asks the person whether tiles may be sent to a remote model; the server words the question. */
    Closure<Boolean> confirm = { String question ->
        def dialog = new Alert(Alert.AlertType.CONFIRMATION, question, ButtonType.OK, ButtonType.CANCEL)
        dialog.initOwner(panel.qupath.stage); dialog.headerText = 'Send tiles of this slide to a remote model?'
        def answer = dialog.showAndWait()
        answer.isPresent() && answer.get() == ButtonType.OK
    }
    AreaAnnotation(AnnotationPanel panel) { this.panel = panel }

    /** The selected area of this slide when it is larger than one region. */
    Map selected() {
        if (!panel.asset?.slide) return null
        def chosen = panel.imageData.hierarchy.selectionModel.selectedObjects
        chosen.size() == 1 ? area(chosen.first(), panel.imageData.server.width, panel.imageData.server.height) : null
    }

    /** Annotate the selected area `box` for the panel's target, with its selected model. */
    void begin(Map box) {
        def imageData = panel.imageData
        def drawn = imageData.hierarchy.selectionModel.selectedObjects.first()
        // The outline is replaced by those of its regions; a labeled object never is.
        if (drawn.pathClass != null) throw new IllegalArgumentException(LABELED)
        drawn.getMetadata().put(SelectionRegion.ROLE, 'true')
        Map target = label(panel.project.labels, panel.targetChoice.editor.text)
        requireBounded(box)
        if (occupied(imageData.hierarchy.annotationObjects, drawn, box)) throw new IllegalStateException(OCCUPIED)
        panel.history.appendText('You: Update ' + target.name + ' in the selected area\n')
        start(box, drawn, target, (String)panel.modelChoice.selectionModel.selectedItem?.id, false)
    }

    private void start(Map box, drawn, Map target, String modelId, boolean remote) {
        String aid = panel.asset.id
        List labels = panel.project.labels
        Map body = request(box, target, modelId, remote)
        panel.background({
            try {
                return annotate(panel.backend, aid, body, labels,
                    { String id -> panel.jobId = id; Platform.runLater { panel.controls() } },
                    { Map job -> Platform.runLater { panel.status.text = state(job) } })
            } finally { panel.jobId = null }
        }, { result ->
            if (result.confirm) {
                if (confirm.call((String)result.confirm)) start(box, drawn, target, modelId, true)
                else panel.log(DECLINED)
                return
            }
            show((List)result.regions, result.tiles as int, drawn, box)
        })
    }

    private void show(List found, int count, drawn, Map box) {
        panel.checkImage()
        def imageData = panel.imageData
        def regions = panel.slideRegions
        List objects = new ArrayList(imageData.hierarchy.annotationObjects)
        // What was drawn or loaded here meanwhile is never replaced or covered.
        if (!objects.any { it.is(drawn) } || occupied(objects, drawn, box) ||
                area(drawn, imageData.server.width, imageData.server.height) != box)
            throw new IllegalStateException(CHANGED)
        // The regions take the place of the outline that was drawn around all of them.
        objects.removeAll { it.is(drawn) }
        panel.remember()
        found.each { item ->
            Map scope = (Map)item.proposal.image_region
            String id = SlideRegions.key(scope)
            objects.add(outline(scope, drawn.ROI.imagePlane))
            if (!panel.submissionRegions.any { SlideRegions.key((Map)it) == id })
                panel.submissionRegions.add([x: scope.x, y: scope.y, width: scope.width, height: scope.height])
            regions.proposals[id] = (String)item.proposal.id
        }
        objects.addAll(stitch(found.collect { [scope: (Map)it.proposal.image_region, objects: it.objects] }))
        panel.replaceObjects(objects)
        imageData.hierarchy.selectionModel.clearSelection()
        regions.stamp()
        panel.log(done(found.size(), count))
    }
}
