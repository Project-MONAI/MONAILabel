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

import javafx.scene.control.Alert
import javafx.scene.control.Button
import javafx.scene.control.ButtonType
import javafx.scene.control.Tooltip
import javafx.scene.layout.FlowPane
import javafx.scene.layout.HBox
import javafx.scene.layout.Priority
import javafx.scene.layout.Region
import qupath.lib.objects.PathObjects

/**
 * Going on to another sample without the web page. The server names the next sample: it keeps
 * the order and the rules of My Work and Reviews. The panel makes sure that no edit is lost when
 * the open sample is left, and stays on it whenever something is refused.
 */
class NextSample {
    static final String NOTHING = 'No more samples are waiting for you in this project.'
    static final String UNUSABLE = 'This viewer cannot open the next sample. Return to the workspace to choose it.'
    static final String UNSAVED = 'Recent edits to this sample are not in your saved QuPath draft. Opening another sample now discards them.'

    /** The question for the server: what follows the open sample, and the region under review, in this mode. */
    static String path(String projectId, boolean review, String current, String unit) {
        Map query = [viewer: 'qupath', mode: review ? 'review' : 'annotation']
        if (current) query.current = current
        // A region is a position only within its sample.
        if (current && unit) query.current_unit = unit
        '/api/projects/' + projectId + '/next-sample?' +
            query.collect { name, value -> name + '=' + URLEncoder.encode((String)value, 'UTF-8') }.join('&')
    }

    /**
     * What the server's answer asks for: its message when nothing waits, otherwise the item to
     * open, or to jump to when it is another region of the open sample. An item that this viewer
     * does not open, or that belongs to the other mode, is refused instead of being tried.
     */
    static Map plan(Map answer, boolean review, String current) {
        Map item = answer?.next instanceof Map ? (Map)answer.next : null
        if (item == null) return [message: (answer?.message ?: NOTHING).toString()]
        boolean named = item.asset_id instanceof String && item.asset_id && item.name instanceof String
        boolean whole = item.unit == null
        Map unit = item.unit instanceof Map ? (Map)item.unit : null
        Map scope = unit?.scope instanceof Map ? (Map)unit.scope : null
        Map area = scope?.region instanceof Map ? (Map)scope.region : null
        // Regions are offered for review only; each has its own revision.
        boolean region = review && unit?.id instanceof String && unit.name instanceof String && unit.revision instanceof Number &&
            scope?.kind == 'region' && ['x', 'y', 'width', 'height'].every { area?.get(it) instanceof Number }
        boolean jump = named && item.asset_id == current
        if (!named || item.kind != 'image2d' || item.open != null || item.task != (review ? 'review' : 'annotate') ||
            !(whole || region) || (jump && whole))
            throw new IllegalStateException(UNUSABLE)
        [item: item, unit: unit, jump: jump, remaining: answer.remaining instanceof Number ? (answer.remaining as long) : 0L]
    }

    /** What the panel says before it moves on. */
    static String announce(Map step) {
        String text = step.jump ? 'Next region of this sample: ' + step.unit.name + '.' :
            'Opening the next sample: ' + step.item.name + (step.unit ? ' · ' + step.unit.name : '') + '.'
        text + ((step.remaining as long) > 0 ? ' ' + step.remaining + ' more waiting.' : '')
    }

    /**
     * Whether the open sample may be left. Its edits are saved first; when they cannot be saved,
     * only the person gives them up. `save` answers as DraftGuard.request does.
     */
    static boolean mayLeave(boolean changed, Closure<Map> save, Closure<Boolean> discard) {
        if (!changed) return true
        Map outcome = save()
        outcome.saved ? true : discard((String)outcome.message)
    }

    final AnnotationPanel panel
    final Button submitNext = new Button('Submit and next')
    final Button goodNext = new Button('Good and next')
    final Button changesNext = new Button('Needs changes and next')
    final Button nextButton = new Button('Next sample')
    final FlowPane decisions = new FlowPane(8, 6, goodNext, changesNext)
    /** "… and next" waits for its submission or decision to be saved. */
    boolean pending = false
    /** What to do once the panel has finished what it is loading. */
    Closure later

    NextSample(AnnotationPanel panel) { this.panel = panel }

    void install() {
        submitNext.setId('monailabel-submit-next'); goodNext.setId('monailabel-good-next')
        changesNext.setId('monailabel-changes-next'); nextButton.setId('monailabel-next')
        submitNext.setOnAction { after { panel.submit() } }
        goodNext.setOnAction { after { panel.reviewDecision('accepted') } }
        changesNext.setOnAction { after { panel.reviewDecision('changes_requested') } }
        nextButton.setOnAction { start() }
        submitNext.tooltip = new Tooltip(PanelShortcuts.tip('Submit the annotation shown here for review and open the next sample', 'and-next'))
        goodNext.tooltip = new Tooltip(PanelShortcuts.tip('Accept the annotation shown here and open the next sample', 'and-next'))
        changesNext.tooltip = new Tooltip('Return the annotation for changes and open the next sample')
        panel.shortcuts.bind('next', nextButton, 'Open the next sample that waits for you, without submitting this one')
        // Each "… and next" is beside or below the button it extends, so the panel grows by one line at most.
        def rows = panel.pane.children
        int at = rows.indexOf(panel.submitButton)
        rows.remove(panel.submitButton)
        def submitting = new FlowPane(8, 6, panel.submitButton, submitNext)
        submitting.visibleProperty().bind(panel.submitButton.visibleProperty()); submitting.managedProperty().bind(panel.submitButton.managedProperty())
        rows.add(at, submitting)
        rows.add(rows.indexOf(panel.reviewButtons) + 1, decisions)
        // Moving on without a submission or a decision is the rarer step: it is at the top, away from them.
        def gap = new Region(); HBox.setHgrow(gap, Priority.ALWAYS)
        panel.header.children.addAll(gap, nextButton)
        controls()
    }

    /** Follow the panel's state. The queue is the one of the session's mode. */
    void controls() {
        boolean review = panel.reviewMode
        submitNext.visible = panel.canAnnotate && !review; submitNext.disable = panel.submitButton.disable
        [goodNext, changesNext].each { it.visible = panel.canReview && review; it.disable = panel.goodButton.disable }
        nextButton.visible = review ? panel.canReview : panel.canAnnotate
        nextButton.disable = panel.busy || !panel.imageData
        [submitNext, goodNext, changesNext, nextButton].each { it.managed = it.visible }
        decisions.visible = goodNext.visible; decisions.managed = decisions.visible
        // One chord for the main action of the mode.
        Button main = review ? goodNext : submitNext
        panel.shortcuts.bound['and-next'] = [control: main, run: { main.fire() }]
    }

    /** Submit or decide, and go on only when that was saved. A refusal keeps the sample open. */
    void after(Closure action) {
        if (panel.busy) return
        pending = true
        action()
        // Nothing was sent: the reason is on screen and there is nothing to wait for.
        if (!panel.busy) pending = false
    }
    /** The panel saved a submission or a review decision. */
    void saved() {
        if (!pending) return
        pending = false; start()
    }
    /** Run something once the panel has finished what it is loading. */
    void whenIdle(Closure work) {
        if (panel.busy) later = work else work()
    }
    /** A background job of the panel has ended. `applied`: its result is shown. */
    void settled(boolean applied) {
        pending = false
        Closure work = later
        if (!applied) { later = null; return }
        if (work != null && !panel.busy) { later = null; work() }
    }

    /** The region under review: the selected outline of a region that was shown for review. */
    String reviewed() {
        if (!panel.reviewMode || !panel.slideRegions.chosen()) return null
        (String)panel.imageData.hierarchy.selectionModel.selectedObjects.first().getMetadata()[SlideRegions.UNIT]
    }

    /** Ask the server what is next, and go there. */
    void start() {
        if (panel.busy || !panel.imageData) return
        try {
            panel.checkImage()
            String pid = panel.project.id, current = panel.asset.id, unit = reviewed()
            boolean review = panel.reviewMode
            panel.background({ plan((Map)panel.backend.request(path(pid, review, current, unit)), review, current) },
                { Map step -> arrived(step) })
        } catch (Exception error) { panel.log(error.message ?: error.toString()) }
    }

    private void arrived(Map step) {
        if (step.message) { panel.log((String)step.message); return }
        panel.checkImage()
        if (step.jump) { panel.log(announce(step)); show((Map)step.unit); return }
        if (!leave()) { panel.log('Stayed on ' + panel.asset.name + '.'); return }
        String pid = panel.project.id, here = panel.asset.id, there = step.item.asset_id
        Map mode = [mode: panel.reviewMode ? 'review' : 'annotation']
        // The desktop is listed under the sample that stays open.
        def stay = { try { panel.backend.request('/api/assets/' + here + '/viewer-session', mode) } catch (Exception ignored) {} }
        panel.log(announce(step))
        panel.background({
            // The server checks that this viewer may show the sample. A browser desktop is then listed under it.
            panel.backend.request('/api/assets/' + there + '/viewer-session', mode)
            try { return panel.read(pid, there) }
            catch (Exception error) { stay(); throw error }
        }, { Map data ->
            try {
                // Edits made while the sample was fetched are kept as well.
                if (!leave()) throw new IllegalStateException('Stayed on ' + panel.asset.name + '.')
                panel.opened(data)
            } catch (Exception error) {
                if (panel.asset.id == here) Thread.startDaemon(stay)
                throw error
            }
            if (step.unit) whenIdle { show((Map)step.unit) }
        })
    }

    /** Keep the edits of the open sample in its draft. When that fails, only the person gives them up. */
    boolean leave() {
        def imageData = panel.imageData
        mayLeave(imageData.isChanged(), { panel.keepDraft() }, { String reason ->
            def dialog = new Alert(Alert.AlertType.CONFIRMATION, UNSAVED + '\n\n' + reason, ButtonType.OK, ButtonType.CANCEL)
            dialog.initOwner(panel.qupath.stage); dialog.headerText = 'Open the next sample without these edits?'
            def answer = dialog.showAndWait()
            boolean agreed = answer.isPresent() && answer.get() == ButtonType.OK
            // QuPath would ask about the same edits once more.
            if (agreed) imageData.setChanged(false)
            agreed
        })
    }

    /** Show one submitted region for review: its labels, with its outline selected and in view. */
    void show(Map unit, boolean load = true) {
        Map scope = (Map)unit.scope.region
        def regions = panel.slideRegions
        if (panel.asset.slide && regions.revisions[SlideRegions.key(scope)] != (unit.revision as long)) {
            // Only the regions of a slide that were fetched are on screen.
            if (load) regions.load((String)unit.id) { show(unit, false) }
            else panel.log(unit.name + ' is not shown at its current revision. Choose Load submitted regions.')
            return
        }
        def imageData = panel.imageData
        def hierarchy = imageData.hierarchy
        def guide = hierarchy.annotationObjects.find { it.getMetadata()[SlideRegions.UNIT] == unit.id } ?: hierarchy.annotationObjects.find {
            SelectionRegion.guide(it) && SlideRegions.touches(it, scope) && SlideRegions.same(it, scope, imageData.server.width, imageData.server.height)
        }
        if (guide == null) {
            guide = PathObjects.createAnnotationObject(SlideRegions.outline(SlideRegions.selection(scope)), null)
            guide.getMetadata().put(SelectionRegion.ROLE, 'true'); guide.setName((String)unit.name)
            hierarchy.addObject(guide)
        }
        guide.getMetadata().put(SlideRegions.UNIT, (String)unit.id)
        hierarchy.selectionModel.setSelectedObject(guide)
        def viewer = panel.qupath.viewer
        viewer.centerROI(guide.ROI)
        // The whole region with some of what surrounds it, beside the review aids when they are open.
        panel.aids.bring(scope, 1.25d, 0d)
        panel.controls()
    }
}
