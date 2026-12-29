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

import java.awt.BasicStroke
import java.awt.Color
import java.awt.Font
import java.awt.geom.Ellipse2D
import qupath.lib.gui.viewer.overlays.PathOverlay
import qupath.lib.roi.RoiTools

/**
 * What a reviewer compares the annotation with, drawn over the image: an earlier revision, a
 * model's mask, the sample's pins and the place last jumped to. None of it is an object of the
 * image, so no draft, submission, review decision or model request can contain it.
 */
class ReviewOverlay {
    static final Color NEUTRAL = new Color(245, 158, 11)
    /** The layers a comparison can be drawn in, each with its own dashes. */
    static final Map<String, float[]> DASHES = [earlier: [9f, 6f] as float[], model: [2f, 5f] as float[]]

    static Color color(Object text) {
        text instanceof String && text ==~ /#[0-9a-fA-F]{6}/ ? new Color(Integer.decode((String)text)) : NEUTRAL
    }
    /**
     * The outlines of a label map, in the colors of its structures. `scope` places the map of a
     * region on the image; the map of a whole image has none.
     */
    static List<Map> outlines(byte[] mask, int width, int height, Map scope, List labels) {
        def traced = scope == null ? MaskObjects.decode(mask, width, height, labels) : SlideRegions.decode(mask, scope, labels)
        Map colors = labels.collectEntries { [(it.name): color(it.color)] }
        traced.collect { [name: it.name, color: colors[it.name] ?: NEUTRAL, shape: RoiTools.getShape(it.ROI)] }
    }

    final AnnotationPanel panel
    def viewer
    final Map<String, List<Map>> layers = [:]
    /** Open pins as [number, x, y]. */
    List<List> pins = []
    /** The place last jumped to, as [x, y]. */
    List mark

    ReviewOverlay(AnnotationPanel panel) { this.panel = panel }

    void install() {
        // The viewer keeps its overlay when another sample opens in it.
        if (viewer != null) return
        viewer = panel.qupath.viewer
        viewer.customOverlayLayers.add({ g, region, downsample, image, complete ->
            if (image != panel.imageData || !(layers || pins || mark)) return
            def graphics = g.create()
            try {
                layers.each { name, shapes ->
                    // In Groovy a float times a float is a double, which no stroke takes.
                    float[] dash = DASHES[name].collect { (float)(it * downsample) } as float[]
                    shapes.each { item ->
                        // A dark line under the color keeps a dashed outline readable on any stain.
                        graphics.setStroke(new BasicStroke((float)(4 * downsample))); graphics.setColor(new Color(0, 0, 0, 140)); graphics.draw(item.shape)
                        graphics.setStroke(new BasicStroke((float)(2 * downsample), BasicStroke.CAP_BUTT, BasicStroke.JOIN_ROUND, 10f, dash, 0f))
                        graphics.setColor(item.color); graphics.draw(item.shape)
                    }
                }
                graphics.setStroke(new BasicStroke((float)(2 * downsample)))
                if (mark) {
                    double r = 16 * downsample
                    def ring = new Ellipse2D.Double((mark[0] as double) - r, (mark[1] as double) - r, 2 * r, 2 * r)
                    graphics.setStroke(new BasicStroke((float)(4 * downsample))); graphics.setColor(new Color(0, 0, 0, 140)); graphics.draw(ring)
                    graphics.setStroke(new BasicStroke((float)(2 * downsample))); graphics.setColor(Color.WHITE); graphics.draw(ring)
                }
                graphics.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 1).deriveFont((float)(11 * downsample)))
                def metrics = graphics.fontMetrics
                pins.each { pin ->
                    double r = 9 * downsample, x = pin[1] as double, y = pin[2] as double
                    def dot = new Ellipse2D.Double(x - r, y - r, 2 * r, 2 * r)
                    graphics.setColor(NEUTRAL); graphics.fill(dot)
                    graphics.setColor(Color.BLACK); graphics.draw(dot)
                    String text = pin[0].toString()
                    graphics.drawString(text, (float)(x - metrics.stringWidth(text) / 2d), (float)(y + metrics.ascent / 2d - downsample))
                }
            } catch (Exception error) {
                // A comparison that cannot be drawn is taken away: it must never keep the image from being shown.
                clear()
                javafx.application.Platform.runLater { panel.log('The comparison could not be drawn: ' + (error.message ?: error.toString())) }
            } finally { graphics.dispose() }
        } as PathOverlay)
    }
    void set(String layer, List<Map> shapes) { layers[layer] = shapes; viewer?.repaint() }
    void clear(String layer) { layers.remove(layer); viewer?.repaint() }
    void clear() { layers.clear(); pins = []; mark = null; viewer?.repaint() }
}
