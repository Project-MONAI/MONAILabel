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
import javafx.beans.value.ChangeListener
import qupath.lib.gui.viewer.QuPathViewer

/**
 * Keeps an image that fills its viewer filling it when the viewer changes size. QuPath fits an image once, as it
 * opens, and a browser desktop takes the size of its browser only after that: the image would stay as large as
 * the first screen allowed, with its sides outside the viewer. A view that someone zoomed or moved is left alone.
 */
class FittedView {
    final QuPathViewer viewer
    // The size the viewer had when the view was last looked at.
    double width, height
    boolean pending

    FittedView(QuPathViewer viewer) {
        this.viewer = viewer
        width = viewer.view.width; height = viewer.view.height
        def resized = { observable, previous, current -> resize() } as ChangeListener
        viewer.view.widthProperty().addListener(resized); viewer.view.heightProperty().addListener(resized)
    }

    /** Whether a view shows the whole image, centered and as large as a viewer of this size allows. */
    static boolean fitted(double downsample, double centerX, double centerY, double imageWidth, double imageHeight, double width, double height) {
        if (width <= 0 || height <= 0 || imageWidth <= 0 || imageHeight <= 0) return false
        double fit = Math.max(imageWidth / width, imageHeight / height)
        Math.abs(downsample - fit) <= fit * 1e-6 &&
            Math.abs(centerX - imageWidth / 2) <= imageWidth * 1e-6 && Math.abs(centerY - imageHeight / 2) <= imageHeight * 1e-6
    }

    void resize() {
        if (pending) return
        pending = true
        // The width and the height change one after the other. The view is looked at once, with both.
        Platform.runLater {
            pending = false
            // A viewer without a size shows nothing. The view is looked at when it has one again.
            if (viewer.view.width <= 0 || viewer.view.height <= 0) return
            def server = viewer.imageData?.server
            boolean filled = server != null && fitted(viewer.downsampleFactor, viewer.centerPixelX, viewer.centerPixelY,
                server.width, server.height, width, height)
            width = viewer.view.width; height = viewer.view.height
            if (filled) viewer.zoomToFit()
        }
    }
}
