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

import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.FutureTask
import javafx.application.Platform
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.roi.RoiTools

/**
 * The cell types of classified objects, sent with the mask they describe and shown again from a saved revision.
 * A cell type names its object by one pixel of it; the mask stays the only record of where objects are.
 */
class CellTypes {
    static final int MAX = 4096
    /** The class of an object the model abstained on. It is not a cell type. */
    static final String UNCLASSIFIED = 'Unclassified'

    /** What an object's class says beside its project label, or null. */
    static String category(object) {
        def pathClass = object.pathClass
        if (pathClass == null || !pathClass.isDerivedClass()) return null
        String name = pathClass.toString().substring(pathClass.baseClass.toString().length()).replaceFirst(/^:\s*/, '').trim()
        name && name != UNCLASSIFIED ? name : null
    }
    /** A pixel that `mask` holds as `label` and whose center lies in `roi`, as near its centroid as there is one. */
    static List pixel(roi, byte[] mask, int width, int height, int label) {
        int cx = (int)Math.floor(roi.centroidX), cy = (int)Math.floor(roi.centroidY)
        int reach = (int)Math.ceil(Math.max(roi.boundsWidth, roi.boundsHeight)) + 1
        def held = { int x, int y ->
            x >= 0 && y >= 0 && x < width && y < height && Byte.toUnsignedInt(mask[y * width + x]) == label &&
                roi.contains(x + 0.5d, y + 0.5d)
        }
        for (int ring = 0; ring <= reach; ring++)
            for (int y = cy - ring; y <= cy + ring; y++) {
                boolean edge = y == cy - ring || y == cy + ring
                // Only the border of each square around the centroid is new.
                for (int x = cx - ring; x <= cx + ring; x += edge || ring == 0 ? 1 : 2 * ring)
                    if (held(x, y)) return [x, y]
            }
        null
    }
    /** One cell type for every connected part of every classified object that `mask` holds. */
    static List collect(Collection objects, byte[] mask, int width, int height, List labels) {
        def ids = labels.collectEntries { [(it.name): (it.id as int)] }
        List found = []
        objects.each { object ->
            String category = category(object)
            if (category == null) return
            if (category.length() > 80)
                throw new IllegalArgumentException('Name a cell type in up to 80 characters. This one is longer: ' + category)
            int label = ids[MaskObjects.labelName(object)] as int
            RoiTools.splitROI(object.ROI).each { part ->
                def at = pixel(part, mask, width, height, label)
                if (at != null) found.add([label_id: label, x: at[0], y: at[1], category: category])
            }
        }
        if (found.size() > MAX)
            throw new IllegalArgumentException('An annotation holds at most ' + String.format('%,d', MAX) + ' cell types, and this one has ' +
                String.format('%,d', found.size()) + '. Submit fewer classified objects.')
        found
    }
    /** The cell types of the objects a panel shows, read on the JavaFX thread wherever this is called from. */
    static List shown(panel, byte[] mask) {
        def read = { collect(SelectionRegion.labels(panel.imageData), mask, panel.imageData.server.width as int, panel.imageData.server.height as int, (List)panel.project.labels) }
        if (Platform.isFxApplicationThread()) return (List)read()
        def task = new FutureTask(read as Callable)
        Platform.runLater(task)
        try { return (List)task.get() } catch (ExecutionException failed) { throw failed.cause }
    }
    /** An object of a project label with its cell type as QuPath shows one: a class of its own under the label's. */
    static Object typed(roi, String base, String category) {
        def object = PathObjects.createAnnotationObject(roi, PathClass.fromString(base + ': ' + category))
        object.setName(base + ' · ' + category)
        object.getMetadata().put('MONAILabel.Classification', category)
        object
    }
    /** The objects of a decoded mask, with each object that a cell type names shown on its own under that type. */
    static List apply(List objects, List cellTypes, List labels) {
        if (!cellTypes) return objects
        def names = labels.collectEntries { [(it.id as int): it.name] }
        List shown = []
        objects.each { object ->
            String base = MaskObjects.labelName(object)
            List mine = cellTypes.findAll { names[it.label_id as int] == base }
            if (!mine) { shown.add(object); return }
            List rest = []
            RoiTools.splitROI(object.ROI).each { part ->
                def type = mine.find { part.contains((it.x as double) + 0.5d, (it.y as double) + 0.5d) }
                if (type == null) rest.add(part) else shown.add(typed(part, base, (String)type.category))
            }
            if (rest) {
                def untyped = PathObjects.createAnnotationObject(RoiTools.union(rest), object.pathClass)
                untyped.setName(object.name)
                shown.add(untyped)
            }
        }
        shown
    }
    /** The cell types of a saved revision of an image; a revision without any has an empty list. */
    static List read(backend, String assetId, String annotationId) {
        (List)(((List)backend.request('/api/assets/' + assetId + '/annotations')).find { it.id == annotationId }?.cell_types ?: [])
    }
    /** "3 cell types (Immune: 1, Tumor: 2)", or nothing where there are none. */
    static String summary(List cellTypes) {
        if (!cellTypes) return ''
        cellTypes.size() + (cellTypes.size() == 1 ? ' cell type (' : ' cell types (') +
            cellTypes.countBy { (String)it.category }.sort().collect { name, count -> name + ': ' + count }.join(', ') + ')'
    }
}
