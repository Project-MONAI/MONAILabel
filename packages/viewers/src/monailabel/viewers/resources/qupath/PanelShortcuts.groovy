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
import javafx.event.EventHandler
import javafx.scene.Node
import javafx.scene.control.ComboBoxBase
import javafx.scene.control.Control
import javafx.scene.control.Spinner
import javafx.scene.control.TextInputControl
import javafx.scene.control.ToggleButton
import javafx.scene.control.Tooltip
import javafx.scene.input.KeyCode
import javafx.scene.input.KeyCodeCombination
import javafx.scene.input.KeyCombination
import javafx.scene.input.KeyEvent
import javafx.scene.paint.Color
import javafx.scene.shape.SVGPath

/** The panel's keyboard shortcuts: the letters of the other viewers with Alt+Shift, which QuPath leaves free. */
class PanelShortcuts {
    static final Map<String, KeyCode> KEYS = [update: KeyCode.U, submit: KeyCode.S, good: KeyCode.G, changes: KeyCode.R,
        'previous-label': KeyCode.OPEN_BRACKET, 'next-label': KeyCode.CLOSE_BRACKET, mask: KeyCode.M, prompt: KeyCode.P,
        next: KeyCode.N, 'and-next': KeyCode.ENTER]
    /**
     * Taken before QuPath sees it. QuPath's viewer answers Enter whatever else is held: it opens
     * the properties of a selected annotation, and a region is usually selected. Enter alone stays its own.
     */
    static final Set<String> EARLY = ['and-next'] as Set
    static final String EYE = 'M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12Z M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6'

    static KeyCombination keys(String action) {
        new KeyCodeCombination(KEYS[action], KeyCombination.ALT_DOWN, KeyCombination.SHIFT_DOWN)
    }
    /** The action a key press asks for. While a text field has the keyboard there is none: its keys are typed. */
    static String action(KeyEvent event, boolean typing) {
        typing || event.eventType != KeyEvent.KEY_PRESSED ? null : KEYS.keySet().find { keys(it).match(event) }
    }
    /** A tooltip that names the keys of its control. Enter is spelled out, where JavaFX draws an arrow. */
    static String tip(String text, String... actions) {
        text + ' (' + actions.collect { keys(it).displayText.replace('\u21b5', 'Enter') }.join(', ') + ')'
    }
    /** The name before or after the chosen one, around the ends. With none chosen, the first or the last. */
    static String step(List names, String chosen, int direction) {
        if (!names) return null
        int index = names.findIndexOf { it.toString().equalsIgnoreCase(chosen?.trim()) }
        if (index < 0) return direction > 0 ? names.first() : names.last()
        names[Math.floorMod(index + direction, names.size())]
    }
    /** Whether the keyboard is in a field that takes text. The conversation is read-only, so it is not one. */
    static boolean typing(Object focused) {
        (focused instanceof TextInputControl || focused instanceof ComboBoxBase || focused instanceof Spinner) && focused.editable
    }
    /** Whether a control is on screen: in a showing window, and not in a tab or pane that is put away. */
    static boolean shown(Node node) {
        if (!node.scene?.window?.showing) return false
        for (Node part = node; part != null; part = part.parent) if (!part.visible) return false
        true
    }

    final AnnotationPanel panel
    final ToggleButton maskButton = new ToggleButton()
    /** For each action, the control whose state says whether it may run, and what it runs. */
    final Map<String, Map> bound = [:]
    final EventHandler<KeyEvent> handler = { KeyEvent event -> pressed(event, false) } as EventHandler<KeyEvent>
    final EventHandler<KeyEvent> filter = { KeyEvent event -> pressed(event, true) } as EventHandler<KeyEvent>

    PanelShortcuts(AnnotationPanel panel) { this.panel = panel }

    void bind(String action, Control control, String text, Closure run = { control.fire() }) {
        bound[action] = [control: control, run: run]
        control.tooltip = new Tooltip(tip(text, action))
    }
    void install() {
        def icon = new SVGPath(); icon.fill = Color.TRANSPARENT; icon.stroke = Color.web('#536779'); icon.strokeWidth = 1.8
        icon.scaleX = 0.8; icon.scaleY = 0.8
        maskButton.graphic = icon; maskButton.prefWidth = 30; maskButton.prefHeight = 30
        maskButton.setId('monailabel-mask'); maskButton.setAccessibleText('Show mask')
        // QuPath's own Show annotations: its toolbar button and its A key stay in step with this one.
        maskButton.selectedProperty().addListener { observable, before, now -> icon.content = EYE + (now ? '' : ' M4 4l16 16') }
        maskButton.selectedProperty().bindBidirectional(panel.qupath.overlayOptions.showAnnotationsProperty())
        icon.content = EYE + (maskButton.selected ? '' : ' M4 4l16 16')
        def toolbar = panel.interactionToolbar.children
        toolbar.add(toolbar.indexOf(panel.inputSeparator) + 1, maskButton)

        bind('update', panel.updateButton, 'Run the selected model for the target label')
        bind('submit', panel.submitButton, 'Submit the annotation shown here for review')
        bind('good', panel.goodButton, 'Accept the annotation shown here')
        bind('changes', panel.badButton, 'Return the annotation for changes')
        bind('mask', maskButton, 'Show or hide the annotations; nothing in them changes')
        ['previous-label': -1, 'next-label': 1].each { name, direction ->
            bound[name] = [control: panel.targetChoice, run: {
                def target = step(panel.targetChoice.items, panel.targetChoice.editor.text, direction)
                if (target != null) panel.targetChoice.editor.text = target
            }]
        }
        panel.targetChoice.tooltip = new Tooltip(tip('Choose or type a target label, or step to the previous and the next one', 'previous-label', 'next-label'))
        // The prompt can be reached from a put-away panel: it is shown first.
        bound.prompt = [control: panel.prompt, always: true, run: {
            panel.show()
            if (panel.floating) panel.stage.requestFocus()
            Platform.runLater { panel.prompt.requestFocus() }
        }]
        panel.prompt.tooltip = new Tooltip(tip('Ctrl+Enter sends the prompt; from anywhere else, put the cursor here', 'prompt'))
        panel.sendButton.tooltip = new Tooltip('Send the prompt (Ctrl+Enter)')
        // Docked, the panel shares the main window's scene; popped out, it has its own.
        [panel.qupath.stage.scene, panel.stage.scene].each {
            it.addEventHandler(KeyEvent.KEY_PRESSED, handler); it.addEventFilter(KeyEvent.KEY_PRESSED, filter)
        }
    }
    /** `early`: on the way to the control that has the keyboard, before it or QuPath can answer. */
    void pressed(KeyEvent event, boolean early) {
        String name = action(event, typing(event.target))
        def entry = bound[name]
        if (!entry || EARLY.contains(name) != early) return
        Control control = entry.control
        // A shortcut does what its control would do now: nothing while it is disabled or not on screen.
        if (!(entry.always || shown(control))) return
        // An early key is kept from QuPath while the panel is on screen, so a disabled button does nothing at all.
        if (control.disabled && !early) return
        event.consume()
        if (!control.disabled) entry.run()
    }
}
