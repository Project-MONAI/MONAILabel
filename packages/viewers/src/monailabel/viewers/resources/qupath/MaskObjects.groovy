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

import java.awt.image.BufferedImage
import java.security.MessageDigest
import qupath.lib.analysis.images.ContourTracing
import qupath.lib.analysis.images.SimpleImages
import qupath.lib.objects.classes.PathClass
import qupath.lib.roi.RoiTools

/** Pixel-exact transfer between the service's row-major masks and native editable ROIs. */
class MaskObjects {
    /** The most pixels a mask of one whole image may have; a whole slide has far more. */
    static final long MAX_PIXELS = 16777216L
    static String labelName(object) { object.pathClass?.baseClass?.toString() }
    /** A project label's QuPath class in the project's color; without one QuPath keeps the color it derives from the name. */
    static PathClass pathClass(Map label) {
        def pathClass = PathClass.fromString((String)label.name)
        // Classes are shared by name, and fromString(name, color) leaves an existing one as it was.
        if (label.color instanceof String && label.color ==~ /#[0-9a-fA-F]{6}/) {
            int rgb = Integer.decode((String)label.color)
            pathClass.setColor((rgb >> 16) & 0xff, (rgb >> 8) & 0xff, rgb & 0xff)
        }
        return pathClass
    }
    /** The classes QuPath offers for a project: its foreground labels. */
    static List classes(List labels) { labels.findAll { (it.id as int) != 0 }.collect { pathClass((Map)it) } }
    /** Refuse before allocating: a mask of a whole slide would be gigabytes. */
    static void requireBounded(int width, int height) {
        if ((long)width * height > MAX_PIXELS)
            throw new IllegalArgumentException('Whole slides are read by region. Select a region instead of using the whole image.')
    }
    static List decode(byte[] mask, int width, int height, List labels) {
        requireBounded(width, height)
        if (mask.length != width * height) throw new IllegalArgumentException('Mask dimensions differ from the sample.')
        float[] pixels = new float[mask.length]
        for (int i = 0; i < mask.length; i++) pixels[i] = Byte.toUnsignedInt(mask[i])
        def objects = ContourTracing.createAnnotations(SimpleImages.createFloatImage(pixels, width, height), null, 1, -1)
        def known = labels.collectEntries { [(it.id as int): it] }
        for (def object : objects) {
            int id = Integer.parseInt(object.name)
            if (!known.containsKey(id)) throw new IllegalArgumentException('Unknown mask label ' + id)
            object.setPathClass(pathClass((Map)known[id]))
            object.setName((String)known[id].name)
        }
        return objects
    }
    static byte[] encode(Collection objects, int width, int height, List labels) {
        requireBounded(width, height)
        def names = labels.collectEntries { [(it.name): (it.id as int)] }
        def image = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY)
        byte[] result = new byte[width * height]
        // Render each label independently to detect conflicting classes rather than overwrite.
        def grouped = objects.groupBy { object ->
            def name = labelName(object)
            if (!names.containsKey(name) || names[name] == 0)
                throw new IllegalArgumentException('Classify every annotation with a project foreground label before submitting.')
            if (!object.ROI.isArea()) throw new IllegalArgumentException('Only area annotations can be submitted as segmentation.')
            if (object.ROI.z != 0 || object.ROI.t != 0) throw new IllegalArgumentException('This connection supports a single 2D image plane.')
            name
        }
        grouped.each { name, items ->
            def g = image.createGraphics()
            g.setBackground(java.awt.Color.BLACK); g.clearRect(0, 0, width, height)
            g.setColor(java.awt.Color.WHITE)
            items.each { g.fill(RoiTools.getShape(it.ROI)) }
            g.dispose()
            byte[] pixels = (byte[])image.raster.dataBuffer.data
            for (int i = 0; i < result.length; i++) if (pixels[i] != 0) {
                if (result[i] != 0) throw new IllegalArgumentException('Different classes overlap. Resolve them before submitting.')
                result[i] = (byte)(int)names[name]
            }
        }
        return result
    }
    static String signature(Collection objects) {
        def text = objects.collect { [it.getID(), it.pathClass?.toString(), it.ROI?.geometry?.toText()] }.toString()
        return MessageDigest.getInstance('SHA-256').digest(text.getBytes('UTF-8')).encodeHex().toString()
    }
}
