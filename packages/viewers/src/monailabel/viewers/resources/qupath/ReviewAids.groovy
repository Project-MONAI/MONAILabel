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

import javafx.animation.PauseTransition
import javafx.application.Platform
import javafx.event.EventHandler
import javafx.geometry.Insets
import javafx.scene.Scene
import javafx.scene.control.Button
import javafx.scene.control.CheckBox
import javafx.scene.control.ChoiceBox
import javafx.scene.control.Label
import javafx.scene.control.ListView
import javafx.scene.control.ScrollPane
import javafx.scene.control.TextField
import javafx.scene.control.ToggleButton
import javafx.scene.control.Tooltip
import javafx.scene.input.KeyEvent
import javafx.scene.input.MouseButton
import javafx.scene.input.MouseEvent
import javafx.scene.layout.GridPane
import javafx.scene.layout.HBox
import javafx.scene.layout.Priority
import javafx.scene.layout.Region
import javafx.scene.layout.VBox
import javafx.stage.Stage
import javafx.stage.StageStyle
import javafx.util.Duration
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * What a reviewer looks at beside the annotation: what changed since the earlier revision, a
 * model's mask, the state of each structure and the sample's pins. They are offered in a review
 * session only. Everything is read from the server for the revision on screen and shown in its
 * own window; comparisons are drawn by ReviewOverlay and never become objects. Only two things
 * here write: a pin, and the coverage answers, which accept the annotation as the web form does.
 */
class ReviewAids {
    static final String NONE = 'Nothing is submitted for this sample yet.'
    static final String FIRST = 'This is the first submitted revision.'
    static final String REGION = 'Select the outline of a submitted region, then choose Refresh, to see what changed in it.'
    static final String MOVED = 'The server holds another revision than the one shown here. Open the sample again, then compare.'
    static final String STALE = 'The objects shown here belong to another revision than the server holds. Choose Load server revision first.'
    static final String GONE = 'That model mask is no longer stored: a newer run replaced it. The list was read again.'
    /** How often the window's first place is looked at again, 150 ms apart. */
    static final int PLACED_CHECKS = 8
    static final String CHOOSE = 'Choose Present or Confirmed absent for at least one label.'
    static final String EARLIER = 'Show the earlier revision as a read-only outline'
    static final String MODEL = 'Show this model mask as a read-only outline'
    static final Map<String, String> STATES = [present: 'Present', absent: 'Confirmed absent', uncertain: 'Uncertain', uninspected: 'Uninspected']
    /** The answers of the web page's coverage form, with the field each is sent in. */
    static final Map<String, String> ANSWERS = ['Present': 'present', 'Confirmed absent': 'absent', 'Uncertain': 'uncertain']

    /** What the aids describe: the region under review, else the submitted annotation of an ordinary image. */
    static Map subject(Map asset, String unit, Long unitRevision) {
        if (unit) return [kind: 'unit', id: unit, revision: unitRevision]
        if (asset.slide) return [kind: 'slide']
        asset.annotation_id ? [kind: 'annotation', id: asset.annotation_id, revision: asset.revision as long] : [kind: 'none']
    }
    static String changesPath(Map subject) {
        subject.kind == 'unit' ? '/api/review-units/' + subject.id + '/changes?base_revision=' + subject.revision :
            '/api/annotations/' + subject.id + '/changes'
    }
    /** An answer is used only when it describes the revision on screen. */
    static Map current(Map answer, long shown) {
        if (!(answer?.revision instanceof Number) || (answer.revision as long) != shown) throw new IllegalStateException(MOVED)
        answer
    }
    /** The label maps the server may point to for a comparison. Any other path is not fetched. */
    static String maskPath(Object path) {
        if (!(path instanceof String) || !(path ==~ '/api/(annotations/[\\w-]+/mask\\.bin|review-units/[\\w-]+/revisions/\\d+/region-mask|proposals/[\\w-]+/model-mask\\.bin)'))
            throw new IllegalStateException('The server named no label map to compare with.')
        (String)path
    }
    /** One line for each structure that differs. */
    static List<String> summary(Map answer) {
        ((List)answer.labels).findAll { (it.added as long) || (it.removed as long) }.collect {
            it.name + ': ' + (it.added as long) + ' added, ' + (it.removed as long) + ' removed'
        }
    }
    /** The part of the image a place covers: its bounds, or its position alone. Rows and columns become y and x. */
    static Map area(Map place) {
        List bounds = (List)place.bounds, position = (List)place.position
        if (bounds) return [x: bounds[0][1] as double, y: bounds[0][0] as double,
            width: (bounds[1][1] as double) - (bounds[0][1] as double) + 1d, height: (bounds[1][0] as double) - (bounds[0][0] as double) + 1d]
        [x: position[1] as double, y: position[0] as double, width: 1d, height: 1d]
    }
    static String place(Map place, Map names) {
        (names[place.label_id as int] ?: 'Label ' + (place.label_id as long)) + ' · ' + (place.added as long) + ' added, ' + (place.removed as long) +
            ' removed · row ' + (place.position[0] as long) + ', column ' + (place.position[1] as long)
    }
    static String structure(Map row) {
        long count = row.count as long
        row.name + ' · ' + (STATES[row.state] ?: row.state) + (count ? ' · ' + count + (count == 1 ? ' pixel' : ' pixels') : '')
    }
    /** The changed places that the list has no room for. */
    static String omitted(long count) {
        count + (count == 1 ? ' smaller changed place is' : ' smaller changed places are') + ' not listed.'
    }
    static String maskName(Map entry) {
        String models = ((List)entry.models).collect { it.name }.join(', ')
        entry.origin ? 'Started from ' + models : 'Prediction of ' + models + ' · ' + entry.created_at.toString().take(16).replace('T', ' ')
    }
    static String pin(Map pin, Map names) {
        (pin.help_requested ? 'Help requested · ' : '') + pin.author + (pin.label_id == null ? '' : ' · ' + (names[pin.label_id as int] ?: pin.label_id)) +
            ' · ' + pin.message + (pin.current ? '' : ' · on an earlier revision')
    }
    /** The coverage answers by field, from the answer chosen for each structure. */
    static Map answers(Map chosen) {
        Map result = [present: [], absent: [], uncertain: []]
        chosen.each { id, word -> if (ANSWERS[word]) ((List)result[ANSWERS[word]]).add(id as int) }
        result.each { name, ids -> ((List)ids).sort(true) }
        result
    }
    /** What the coverage form sends with the mask: it accepts the annotation and names the decision the reviewer saw. */
    static Map inspection(long revision, Map answers, String decisionId, String comment, String proposalId) {
        if (!answers.present && !answers.absent) throw new IllegalArgumentException(CHOOSE)
        Map meta = [base_revision: revision] + answers
        if (proposalId) meta.proposal_id = proposalId
        meta + [accept: true, decision_id: decisionId, comment: comment ?: '']
    }
    /** A header value must be ASCII, also for a comment in another script. */
    static String ascii(String json) {
        json.toCharArray().collect { ch -> ((int)ch) > 127 ? String.format('\\u%04x', (int)ch) : ch.toString() }.join('')
    }

    final AnnotationPanel panel
    final ReviewOverlay overlay
    final Button button = new Button('Review aids')
    final ExecutorService reads = Executors.newCachedThreadPool { Runnable work -> def thread = new Thread(work, 'monailabel-review-aids'); thread.daemon = true; thread }
    Stage window
    final Label note = new Label()
    final Button refreshButton = new Button('Refresh')
    final Label changedTitle = new Label('What changed')
    final VBox changed = new VBox(6), compared = new VBox(6), structures = new VBox(6), pinned = new VBox(6)
    final VBox modelPart = new VBox(6), structurePart = new VBox(6)
    final CheckBox earlier = new CheckBox(EARLIER)
    final CheckBox modelShown = new CheckBox(MODEL)
    final ChoiceBox<String> maskChoice = new ChoiceBox<String>()
    final ChoiceBox<String> modelChoice = new ChoiceBox<String>()
    final Button runButton = new Button('Run for comparison')
    final Button stopButton = new Button('Cancel run')
    final Label against = new Label()
    final Button recordButton = new Button('Good with coverage')
    final TextField pinText = new TextField()
    final CheckBox pinHelp = new CheckBox('Request help')
    final ToggleButton pinButton = new ToggleButton('Add pin')
    final Map<Integer, ChoiceBox<String>> answerBoxes = [:]
    /** What is being read or shown, and for which sample and revision the answers in `data` are. */
    Map about, shown
    Map data = [:]
    List<Map> maskEntries = [], modelEntries = []
    /** Answers that arrive for a sample or revision that was left are dropped. */
    int ticket = 0
    String jobId
    boolean listening = false

    ReviewAids(AnnotationPanel panel) { this.panel = panel; overlay = new ReviewOverlay(panel) }

    void install() {
        button.setId('monailabel-aids')
        button.tooltip = new Tooltip('See what changed since the earlier revision, compare with a model mask, check each label and read or add pins. Nothing shown there is saved or submitted with the annotation')
        button.setOnAction { open() }
        // Beside Send and Cancel, which keep their place: the row has room and is always there.
        def gap = new Region(); HBox.setHgrow(gap, Priority.ALWAYS)
        ((HBox)panel.sendButton.parent).children.addAll(gap, button)
    }
    private Label line(String text) { def label = new Label(text); label.wrapText = true; label.maxWidth = Double.MAX_VALUE; label }
    private Label heading(Label label) { label.style = '-fx-font-weight: bold;'; label }

    private void build() {
        // A tool window beside the image. A desktop that maximizes ordinary windows, as the browser desktop does, leaves it its size.
        window = new Stage(StageStyle.UTILITY); window.initOwner(panel.qupath.stage); window.title = 'Review aids'
        note.wrapText = true; note.setId('monailabel-aids-note'); against.wrapText = true
        earlier.setId('monailabel-aids-earlier'); modelShown.setId('monailabel-aids-model'); pinButton.setId('monailabel-aids-pin')
        refreshButton.setOnAction { refresh() }
        refreshButton.tooltip = new Tooltip('Read the aids again for the sample, or the region, that is selected now')
        earlier.setOnAction { compare('earlier') }
        modelShown.setOnAction { compare('model') }
        maskChoice.selectionModel.selectedIndexProperty().addListener { observable, before, now ->
            // The outline on screen is always the one that is named.
            if (modelShown.selected) { modelShown.selected = false; overlay.clear('model'); against.text = '' }
        }
        runButton.tooltip = new Tooltip('Run this model on the sample and keep its mask for comparison only')
        runButton.setOnAction { predict() }
        stopButton.setOnAction {
            String id = jobId
            if (id && id != 'starting') Thread.startDaemon { try { panel.backend.request('/api/jobs/' + id + '/cancel', [:]) } catch (Exception ignored) {} }
        }
        recordButton.setOnAction { record() }
        recordButton.tooltip = new Tooltip('Accept the annotation shown here with these coverage answers')
        pinText.promptText = 'Comment or question for this place'
        pinButton.tooltip = new Tooltip('Add a pin with this comment: click its place in the image next')
        pinButton.setOnAction {
            if (!pinButton.selected) { note.text = 'No place was chosen.'; return }
            if (!pinText.text.trim()) { pinButton.selected = false; note.text = 'Write a comment or a question.'; return }
            // One click has one meaning: the prompt tools are put away.
            panel.hints.navigate(); panel.controls()
            note.text = 'Click the place in the image, or choose the button again to cancel.'
        }
        modelPart.children.addAll(heading(new Label('Compare with the model')), compared)
        structurePart.children.addAll(heading(new Label('Labels')), structures)
        def content = new VBox(10, new HBox(10, refreshButton), note, heading(changedTitle), changed, modelPart, structurePart,
            heading(new Label('Pins')), pinned, pinText, new HBox(10, pinHelp, pinButton))
        content.padding = new Insets(12)
        def scroll = new ScrollPane(content); scroll.fitToWidth = true
        window.scene = new Scene(scroll, 460, 620)
        // The panel's keys work from this window too; what is typed in its comment field is typed.
        window.scene.addEventHandler(KeyEvent.KEY_PRESSED, panel.shortcuts.handler)
        window.scene.addEventFilter(KeyEvent.KEY_PRESSED, panel.shortcuts.filter)
        window.setOnHidden { forget() }
    }
    /** A click in the image places a pin while Add pin is chosen. */
    private void listen() {
        if (listening) return
        listening = true
        def viewer = panel.qupath.viewer
        viewer.view.addEventFilter(MouseEvent.ANY, { MouseEvent event ->
            if (!pinButton.selected || panel.qupath.imageData != panel.imageData) return
            if (event.button != MouseButton.PRIMARY && !event.primaryButtonDown) return
            if (!(event.eventType in [MouseEvent.MOUSE_PRESSED, MouseEvent.MOUSE_DRAGGED, MouseEvent.MOUSE_RELEASED, MouseEvent.MOUSE_CLICKED])) return
            event.consume()
            if (event.eventType != MouseEvent.MOUSE_RELEASED) return
            def local = viewer.view.sceneToLocal(event.sceneX, event.sceneY)
            def point = viewer.componentPointToImagePoint(local.x, local.y, null, false)
            addPin((long)Math.floor(point.y), (long)Math.floor(point.x))
        } as EventHandler)
    }

    void open() {
        if (!ReviewDecisions.offered(panel.reviewMode, panel.canReview)) return
        boolean first = window == null
        if (first) build()
        overlay.install(); listen()
        if (first) beside()
        window.show(); window.toFront()
        if (first) settle(PLACED_CHECKS)
        refresh()
    }
    /** Over the image's right edge, clear of the panel. Says whether the window had to be moved there. */
    private boolean beside() {
        def owner = panel.qupath.stage
        double x = owner.x + Math.max(0d, owner.width - 490d), y = owner.y + 110d
        if (Math.abs(window.x - x) <= 2d && Math.abs(window.y - y) <= 2d) return false
        window.x = x; window.y = y
        true
    }
    /**
     * A window manager may put a new window somewhere else once it is shown, also at a corner of
     * the screen with its title bar out of reach. For its first second the window is put back.
     */
    private void settle(int checks) {
        if (checks <= 0) return
        def wait = new PauseTransition(Duration.millis(150))
        wait.setOnFinished { if (window.showing) { beside(); settle(checks - 1) } }
        wait.play()
    }
    /** Follow the panel's state. */
    void controls() {
        // An annotation session has no way in to the aids.
        boolean offered = ReviewDecisions.offered(panel.reviewMode, panel.canReview)
        button.visible = offered; button.managed = offered
        button.disable = !panel.imageData
        if (window == null) return
        runButton.disable = jobId != null; stopButton.disable = jobId == null || jobId == 'starting'
        recordButton.disable = panel.busy
        // Another region was chosen for review: the aids follow it.
        if (window.showing && about != null && unit() != (about.kind == 'unit' ? about.id : null)) refresh()
    }
    /** Another sample opens. */
    void sample() {
        forget()
        Platform.runLater { if (window?.showing) refresh() }
    }
    /** A submission or a decision changed what the server holds. */
    void outdated() {
        if (window?.showing) refresh() else forget()
    }
    /** Nothing of what was read stays on screen. */
    void forget() {
        ticket++; about = null; shown = null; data = [:]; jobId = null
        overlay.clear()
        if (window == null) return
        earlier.selected = false; modelShown.selected = false; pinButton.selected = false
        against.text = ''; note.text = ''; answerBoxes.clear()
        [changed, compared, structures, pinned].each { it.children.clear() }
        controls()
    }
    /** The review unit of the selected outline, when one region is chosen. */
    private String unit() {
        panel.slideRegions.chosen() ? (String)panel.imageData.hierarchy.selectionModel.selectedObjects.first().getMetadata()[SlideRegions.UNIT] : null
    }
    /** Whether what is shown still describes the sample and revision on screen. Otherwise it is read again. */
    private boolean fresh() {
        boolean same = shown != null && panel.imageData != null && panel.qupath.imageData == panel.imageData && !panel.stale &&
            panel.asset?.id == shown.asset && (panel.asset.revision as long) == (shown.revision as long)
        if (!same) refresh()
        same
    }

    void refresh() {
        forget()
        if (!panel.imageData) return
        try {
            panel.checkImage()
            if (panel.stale) throw new IllegalStateException(STALE)
        } catch (Exception error) { note.text = error.message; return }
        Map asset = panel.asset
        String pid = panel.project.id, aid = asset.id
        boolean slide = asset.slide
        long revision = asset.revision as long
        String chosen = unit()
        def server = panel.imageData.server
        Map scope = chosen ? (Map)SelectionRegion.captureObject(panel.imageData.hierarchy.selectionModel.selectedObjects.first(), server.width, server.height).scope : null
        // A slide shows each region at the revision that was loaded; an ordinary image is at one revision.
        Map topic = subject(asset, chosen, chosen && slide ? (Long)panel.slideRegions.revisions[SlideRegions.key(scope)] : null)
        about = topic
        int mine = ticket
        note.text = 'Loading…'
        reads.submit {
            Map result = [:]
            // Each part stands alone: one that is refused shows its reason and nothing else.
            def read = { String name, Closure work ->
                try { result[name] = work() } catch (Exception error) { result[name] = [refused: error.message ?: error.toString()] }
            }
            read('pins') { [list: panel.backend.request('/api/assets/' + aid + '/pins')] }
            // An ordinary image is on screen at one revision. When the server holds another, nothing is compared with it.
            def same = { if (!slide) current((Map)panel.backend.request('/api/assets/' + aid), revision) }
            if (topic.kind == 'unit') read('changes') {
                same()
                if (topic.revision == null) {
                    // The regions of an ordinary image are at the revision of the image.
                    def found = ((List)panel.backend.request('/api/projects/' + pid + '/review-units')).find { it.id == topic.id }
                    if (found == null) throw new IllegalStateException(MOVED)
                    topic.revision = found.revision as long
                }
                panel.backend.request(changesPath(topic))
            }
            if (topic.kind == 'annotation') read('changes') { same(); current((Map)panel.backend.request(changesPath(topic)), revision) }
            if (!slide) {
                read('masks') { current((Map)panel.backend.request('/api/assets/' + aid + '/model-masks'), revision) }
                read('coverage') { current((Map)panel.backend.request('/api/assets/' + aid + '/coverage'), revision) }
            }
            Platform.runLater {
                if (mine != ticket) return
                shown = [asset: aid, revision: revision, scope: scope]; data = result; note.text = ''
                if (fresh()) { renderChanges(); renderMasks(); renderCoverage(); renderPins() }
            }
        }
    }

    private Map names() { panel.project.labels.collectEntries { [(it.id as int): it.name] } }
    private void renderChanges() {
        changed.children.clear()
        changedTitle.text = about.kind == 'unit' ? 'What changed in the selected region' : 'What changed'
        Map changes = (Map)data.changes
        if (about.kind == 'slide') { changed.children.add(line(REGION)); return }
        if (about.kind == 'none') { changed.children.add(line(NONE)); return }
        if (changes.refused) { changed.children.add(line((String)changes.refused)); return }
        if (changes.against == null) { changed.children.add(line(FIRST)); return }
        List lines = summary(changes)
        changed.children.add(line('Since revision ' + (changes.against.revision as long) + (lines ? ', in pixels:' : ': nothing differs.')))
        lines.each { changed.children.add(line((String)it)) }
        changed.children.add(earlier)
        List places = (List)changes.places
        if (!places) return
        def list = new ListView<String>(); list.setId('monailabel-aids-places')
        Map names = names()
        list.items.setAll(places.collect { place((Map)it, names) })
        list.prefHeight = Math.min(places.size(), 5) * 26 + 6; list.minHeight = list.prefHeight
        list.selectionModel.selectedIndexProperty().addListener { observable, before, now ->
            if ((now as int) >= 0 && fresh()) jump(area((Map)places[now as int]))
        }
        changed.children.addAll(line('Changed places. Choose one to see it:'), list)
        if ((changes.omitted as long) > 0) changed.children.add(line(omitted(changes.omitted as long)))
    }
    private void renderMasks() {
        compared.children.clear(); maskEntries = []; modelEntries = []
        boolean slide = panel.asset.slide
        // A slide has no label map of its own to compare with a model.
        modelPart.visible = !slide; modelPart.managed = !slide
        if (slide) return
        Map masks = (Map)data.masks
        if (masks.refused) { compared.children.add(line((String)masks.refused)); return }
        if (masks.origin) maskEntries.add((Map)masks.origin + [origin: true])
        maskEntries.addAll((List)masks.predictions)
        if (!maskEntries) compared.children.add(line('No model mask is stored for this sample.'))
        else {
            maskChoice.items.setAll(maskEntries.collect { maskName(it) }); maskChoice.selectionModel.select(0)
            compared.children.addAll(maskChoice, modelShown, against)
        }
        modelEntries = (List)masks.models
        if (modelEntries) {
            modelChoice.items.setAll(modelEntries.collect { (String)it.name }); modelChoice.selectionModel.select(0)
            compared.children.addAll(line('Model to compare with'), modelChoice, new HBox(8, runButton, stopButton))
        }
        controls()
    }
    private void renderCoverage() {
        structures.children.clear(); answerBoxes.clear()
        boolean slide = panel.asset.slide
        structurePart.visible = !slide; structurePart.managed = !slide
        if (slide) return
        Map coverage = (Map)data.coverage
        if (coverage.refused) { structures.children.add(line((String)coverage.refused)); return }
        boolean may = coverage.recordable && panel.canReview
        def grid = new GridPane(); grid.hgap = 8; grid.vgap = 4
        ((List)coverage.structures).eachWithIndex { row, int index ->
            def text = line(structure((Map)row)); GridPane.setHgrow(text, Priority.ALWAYS)
            def show = new Button('Show'); show.disable = row.position == null; show.minWidth = Region.USE_PREF_SIZE
            show.tooltip = new Tooltip('Show where ' + row.name + ' is in the image')
            show.setOnAction { if (fresh()) jump(area([position: row.position])) }
            grid.addRow(index, text, show)
            if (may) {
                def box = new ChoiceBox<String>(); box.items.setAll([''] + ANSWERS.keySet()); box.value = ''
                answerBoxes[row.label_id as int] = box; grid.add(box, 2, index)
            }
        }
        structures.children.add(grid)
        if (may) structures.children.add(recordButton)
        else if (!coverage.recordable) structures.children.add(line('Coverage answers cannot be recorded for this sample.'))
        controls()
    }
    private void renderPins() {
        pinned.children.clear(); overlay.pins = []
        Map pins = (Map)data.pins
        boolean refused = pins.refused != null
        [pinText, pinHelp, pinButton].each { it.disable = refused }
        if (refused) { pinned.children.add(line((String)pins.refused)); return }
        if (!pins.list) pinned.children.add(line('No open pins.'))
        Map names = names()
        ((List)pins.list).eachWithIndex { item, int index ->
            def text = line((index + 1) + '. ' + pin((Map)item, names)); HBox.setHgrow(text, Priority.ALWAYS)
            def show = new Button('Show'); show.setOnAction { if (fresh()) jump(area([position: item.position])) }
            def resolve = new Button('Resolve'); resolve.disable = !item.can_resolve
            [show, resolve].each { it.minWidth = Region.USE_PREF_SIZE }
            resolve.setOnAction { resolvePin((Map)item) }
            pinned.children.add(new HBox(8, text, show, resolve))
            overlay.pins.add([index + 1, item.position[1] as double, item.position[0] as double])
        }
        overlay.viewer?.repaint()
    }

    /**
     * Show a part of the image with some of what surrounds it, `room` times its size and never
     * closer than `closest`. This window may cover a side of the image: the part is shown in the
     * wider side that is left free. Answers the center of the part.
     */
    List<Double> bring(Map area, double room, double closest) {
        def viewer = panel.qupath.viewer
        def view = viewer.view.localToScreen(viewer.view.boundsInLocal)
        double across = Math.max(1d, viewer.view.width), aside = 0d
        if (view != null && window?.showing && window.y < view.maxY && window.y + window.height > view.minY) {
            double before = Math.max(0d, Math.min(window.x, view.maxX) - view.minX), after = Math.max(0d, view.maxX - Math.max(window.x + window.width, view.minX))
            double left = view.minX, right = view.maxX
            if (before >= after) right = view.minX + before else left = view.maxX - after
            across = Math.max(1d, right - left); aside = (view.minX + view.maxX) / 2d - (left + right) / 2d
        }
        double fit = Math.max((area.width as double) / across, (area.height as double) / Math.max(1d, viewer.view.height))
        viewer.setDownsampleFactor(Math.max(closest, room * fit), -1, -1, true)
        double x = (area.x as double) + (area.width as double) / 2d, y = (area.y as double) + (area.height as double) / 2d
        viewer.setCenterPixelLocation(x + aside * viewer.downsampleFactor, y)
        [x, y]
    }
    /** Show a place with what surrounds it, never closer than the image's own pixels, and mark its center. */
    private void jump(Map area) {
        overlay.mark = bring(area, 2d, 1d); panel.qupath.viewer.repaint()
    }
    /** Draw, or remove, the outline of the earlier revision or of the chosen model mask. */
    private void compare(String layer) {
        CheckBox box = layer == 'model' ? modelShown : earlier
        if (!box.selected) { overlay.clear(layer); against.text = layer == 'model' ? '' : against.text; note.text = 'The comparison is hidden.'; return }
        if (!fresh()) { box.selected = false; return }
        Map source = layer == 'model' ? (maskChoice.selectionModel.selectedIndex < 0 ? null : maskEntries[maskChoice.selectionModel.selectedIndex]) : (Map)data.changes?.against
        String path
        try { path = maskPath(source?.mask) } catch (Exception error) { box.selected = false; note.text = error.message; return }
        // A region's label map holds the region's own pixels; every other one has the size of the image.
        Map scope = source.kind == 'unit' ? (Map)shown.scope : null
        def server = panel.imageData.server
        int width = server.width, height = server.height, mine = ticket
        List labels = panel.project.labels
        String annotation = layer == 'model' ? (String)data.masks.annotation_id : null
        String aid = shown.asset
        long revision = shown.revision as long
        note.text = 'Loading the comparison…'
        reads.submit {
            try {
                List shapes = ReviewOverlay.outlines((byte[])panel.backend.request(path, null, true), width, height, scope, labels)
                List lines = annotation ? summary((Map)panel.backend.request('/api/annotations/' + annotation + '/changes?against_proposal=' + source.proposal_id)) : null
                Platform.runLater {
                    if (mine != ticket || !box.selected) return
                    overlay.set(layer, shapes); note.text = 'Showing a read-only outline for comparison.'
                    if (lines != null) against.text = 'Against the model mask shown: ' + (lines ? lines.join('; ') : 'nothing differs') + '.'
                }
            } catch (Exception error) {
                // The server keeps the newest prediction of a model: one that was listed can be gone. The list is read again.
                Map masks = null
                if (layer == 'model' && error instanceof HttpFailure && ((HttpFailure)error).status in [404, 422])
                    try { masks = current((Map)panel.backend.request('/api/assets/' + aid + '/model-masks'), revision) } catch (Exception ignored) {}
                Platform.runLater {
                    if (mine != ticket) return
                    box.selected = false; overlay.clear(layer)
                    if (masks != null) { data.masks = masks; renderMasks() }
                    note.text = masks != null ? GONE : (error.message ?: error.toString())
                }
            }
        }
    }
    /** The explicit model run: a job whose mask is kept for comparison only. */
    private void predict() {
        int index = modelChoice.selectionModel.selectedIndex
        if (jobId || index < 0 || !fresh()) return
        Map chosen = modelEntries[index]
        String aid = shown.asset
        long revision = shown.revision as long
        int mine = ticket
        jobId = 'starting'; controls(); note.text = 'Starting ' + chosen.name + '…'
        reads.submit {
            try {
                Map job = (Map)panel.backend.request('/api/assets/' + aid + '/model-masks', [model_id: chosen.id, base_revision: revision])
                String id = job.id
                Platform.runLater { if (mine == ticket) { jobId = id; controls() } }
                while (job.status in ['queued', 'running']) {
                    // The sample was left: the job goes on, and its mask is listed the next time.
                    if (mine != ticket) return
                    Thread.sleep(700)
                    job = (Map)panel.backend.request('/api/jobs/' + id)
                    String progress = chosen.name + ': ' + job.status + (job.progress_message ? ' · ' + job.progress_message : '')
                    Platform.runLater { if (mine == ticket) note.text = progress }
                }
                if (job.status != 'succeeded') throw new IOException((job.error ?: job.status).toString())
                String proposal = job.result.proposal_id
                Map masks = current((Map)panel.backend.request('/api/assets/' + aid + '/model-masks'), revision)
                Platform.runLater {
                    if (mine != ticket) return
                    jobId = null; data.masks = masks; renderMasks()
                    int made = maskEntries.findIndexOf { it.proposal_id == proposal }
                    if (made >= 0) { maskChoice.selectionModel.select(made); modelShown.selected = true; compare('model') }
                }
            } catch (Exception error) {
                Platform.runLater { if (mine == ticket) { jobId = null; controls(); note.text = error.message ?: error.toString() } }
            }
        }
    }
    /** Accept the annotation on screen with the coverage answers, as the web form does. */
    private void record() {
        if (panel.busy || !ReviewDecisions.offered(panel.reviewMode, panel.canReview) || !fresh()) return
        try {
            if (!panel.decisionRead)
                throw new IllegalStateException('The latest review decision could not be read. Choose Good once to read it again, then record the coverage.')
            def imageData = panel.imageData
            Map asset = panel.asset, seen = panel.decision
            Map meta = inspection(asset.revision as long, answers(answerBoxes.collectEntries { id, box -> [(id): box.value] }),
                (String)seen?.id, panel.reviewComment.text, panel.proposalId)
            byte[] mask = MaskObjects.encode(SelectionRegion.labels(imageData), imageData.server.width, imageData.server.height, panel.project.labels)
            String remembered = panel.proposalId
            String aid = asset.id, decisions = '/api/projects/' + panel.project.id + '/decisions', annotationId = asset.annotation_id
            panel.background({
                // A proposal that came back with a draft may no longer stand. The answers then name none.
                Map stated = panel.backend.standingProposal(remembered, asset) ? meta : meta.findAll { it.key != 'proposal_id' }
                String header = ascii(ReviewDecisions.json.toJson(stated))
                def send = { panel.backend.request('/api/assets/' + aid + '/inspections', mask, false, ['X-Edit': header]) }
                def annotation
                // A colleague's newer decision is shown. It is never answered automatically.
                try { annotation = ReviewDecisions.send(seen, send, { ReviewDecisions.latest((List)panel.backend.request(decisions), annotationId) }) }
                catch (DecisionChanged newer) { Platform.runLater { panel.decision = newer.decision }; throw newer }
                try { return [annotation: annotation, read: true, decision: ReviewDecisions.latest((List)panel.backend.request(decisions), annotation.id)] }
                catch (Exception ignored) { return [annotation: annotation, read: false] }
            }, { result ->
                def annotation = result.annotation
                panel.asset = panel.asset + [revision: annotation.revision, annotation_id: annotation.id]
                panel.decision = (Map)result.decision; panel.decisionRead = result.read
                panel.proposalId = null; panel.submissionRegions.clear(); panel.wholeImageDraft = false
                panel.saveAfterSubmission()
                panel.reviewComment.clear()
                panel.saved('Review saved: Good with coverage · revision ' + annotation.revision + '.')
            })
        } catch (Exception error) { note.text = error.message ?: error.toString() }
    }
    private void addPin(long row, long column) {
        pinButton.selected = false
        if (!fresh()) return
        def server = panel.imageData.server
        if (row < 0 || column < 0 || row >= server.height || column >= server.width) { note.text = 'Choose a location on the image.'; return }
        String aid = shown.asset, message = pinText.text.trim()
        boolean slide = panel.asset.slide, help = pinHelp.selected
        long revision = shown.revision as long
        int mine = ticket
        reads.submit {
            try {
                // A slide shows no single revision: a pin names the slide's own, read now.
                long base = slide ? (panel.backend.request('/api/assets/' + aid).revision as long) : revision
                panel.backend.request('/api/assets/' + aid + '/pins', [base_revision: base, position: [row, column], message: message, help_requested: help])
                Platform.runLater {
                    if (mine != ticket) return
                    pinText.clear(); pinHelp.selected = false
                    reloadPins('Pin added at row ' + row + ', column ' + column + '.')
                }
            } catch (Exception error) { Platform.runLater { if (mine == ticket) note.text = error.message ?: error.toString() } }
        }
    }
    private void resolvePin(Map pin) {
        if (!fresh()) return
        int mine = ticket
        reads.submit {
            try {
                panel.backend.request('/api/projects/' + pin.project_id + '/pins/' + pin.id + '/resolve-pin', [:])
                Platform.runLater { if (mine == ticket) reloadPins('Pin resolved.') }
            } catch (Exception error) { Platform.runLater { if (mine == ticket) note.text = error.message ?: error.toString() } }
        }
    }
    private void reloadPins(String done) {
        String aid = shown.asset
        int mine = ticket
        reads.submit {
            Map pins
            try { pins = [list: panel.backend.request('/api/assets/' + aid + '/pins')] }
            catch (Exception error) { pins = [refused: error.message ?: error.toString()] }
            Platform.runLater { if (mine == ticket) { data.pins = pins; renderPins(); note.text = done } }
        }
    }
}
