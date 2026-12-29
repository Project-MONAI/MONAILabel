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

import javafx.beans.binding.Bindings
import javafx.geometry.Pos
import javafx.scene.control.Button
import javafx.scene.control.Label
import javafx.scene.control.Labeled
import javafx.scene.control.Tooltip
import javafx.scene.layout.Pane
import javafx.scene.layout.StackPane
import javafx.scene.text.Font
import javafx.scene.text.Text
import javafx.scene.text.TextBoundsType

/** Keeps the panel's controls where they are while its messages and button texts change. */
class PanelLayout {
    /** The lines the panel always keeps for its status; a longer message ends in an ellipsis. */
    static final int STATUS_LINES = 3
    /** What Load prepared mask does, and when it can be used. */
    static final String PREPARED = 'Load the generated mask that was opened from My Work for this sample as editable objects'
    static final String NOT_PREPARED = 'Available when a generated mask was opened from My Work for this sample and is not loaded here'
    /** The same for Load server revision, which on a slide loads its submitted regions. */
    static final String SERVER = 'Show the revision that the server holds. The objects it replaces are kept in a file'
    static final String NOT_STALE = 'Available when the draft shown here is based on another revision than the server holds'
    static final String REGIONS = 'Show the submitted regions of this slide that are not shown here at their current revision'

    /**
     * The height a label needs to show some lines of text in a font. A label lays its lines out on
     * whole pixels, which is higher than the same text measured on its own, and it drops the last
     * line when it is exactly as high as its lines: so one pixel more.
     */
    static double height(Font font, int lines) {
        def probe = new Text((['Ag'] * lines).join('\n')); probe.font = font
        probe.boundsType = TextBoundsType.LOGICAL_VERTICAL_CENTER
        Math.ceil(probe.layoutBounds.height) + 1
    }
    /** The width of the widest of some texts in a font. */
    static double width(Font font, List<String> texts) {
        Math.ceil(texts.collect { String text -> def probe = new Text(text); probe.font = font; probe.layoutBounds.width }.max())
    }
    /**
     * A status of constant height. It used to grow and shrink with its message, which moved every
     * control above it, also under a pointer about to click. The whole message is in its tooltip
     * and in the conversation.
     */
    static void status(Label status) {
        status.wrapText = true; status.alignment = Pos.TOP_LEFT; status.maxWidth = Double.MAX_VALUE
        def fixed = Bindings.createDoubleBinding({ ->
            (double)(height(status.font, STATUS_LINES) + status.insets.top + status.insets.bottom)
        }, status.fontProperty(), status.insetsProperty())
        [status.minHeightProperty(), status.prefHeightProperty(), status.maxHeightProperty()].each { it.bind(fixed) }
        def whole = new Tooltip(); whole.wrapText = true; whole.maxWidth = 480
        whole.textProperty().bind(status.textProperty())
        status.tooltip = whole
    }
    /**
     * A button that keeps its place while there is nothing for it to do. Adding and removing it
     * moved the controls beside and above it, also under a pointer about to click. A disabled
     * button shows no tooltip, so the pane that holds it shows the one that says when it can be used.
     */
    static Pane kept(Button button) {
        def holder = new StackPane(button)
        holder.visibleProperty().bind(button.visibleProperty()); holder.managedProperty().bind(button.managedProperty())
        button.tooltip = new Tooltip(); Tooltip.install(holder, button.tooltip)
        holder
    }
    /** A button as wide as the widest text it shows, so that a change of its text moves no neighbour. */
    static void widest(Labeled control, List<String> texts) {
        control.minWidthProperty().bind(Bindings.createDoubleBinding({ ->
            def edge = control.insets, inner = control.labelPadding
            // One pixel more than the text needs, so that rounding never makes one text wider than another.
            (double)(width(control.font, texts) + edge.left + edge.right + inner.left + inner.right + 1)
        }, control.fontProperty(), control.insetsProperty(), control.labelPaddingProperty()))
    }
}
