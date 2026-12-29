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

import qupath.lib.gui.QuPathGUI
import qupath.lib.images.ImageData
import qupath.lib.images.servers.ImageServerProvider
import qupath.lib.projects.ProjectIO
import qupath.lib.projects.Projects
import java.awt.image.BufferedImage

/** The QuPath project that holds one sample and its local draft. */
class SampleProject {
    static final String KEPT = 'QuPath kept the sample that is open. Nothing was changed.'

    /**
     * Show a sample in QuPath, from its saved project where it has one. QuPath may keep what is
     * open instead, for example when its own question about unsaved changes is cancelled: that
     * is an error here, raised before the panel has taken anything of the new sample.
     */
    static Map open(QuPathGUI qupath, Map data) {
        Map asset = (Map)data.asset
        def projectFile = data.root.resolve('project.qpproj').toFile()
        def nativeProject
        boolean restoring = projectFile.exists()
        if (restoring) nativeProject = ProjectIO.loadProject(projectFile, BufferedImage)
        else {
            nativeProject = Projects.createProject(data.root.toFile(), BufferedImage)
            def server = asset.slide ? new SlideServerBuilder().buildServer(SlideServerBuilder.address((String)asset.id)) :
                ImageServerProvider.buildServer(data.image.toString(), BufferedImage)
            def added = nativeProject.addImage(server.builder); added.setImageName(asset.name)
            added.saveImageData(new ImageData(server, ImageData.ImageType.BRIGHTFIELD_H_E))
            server.close(); nativeProject.syncChanges()
        }
        nativeProject.setPathClasses(MaskObjects.classes(data.project.labels))
        def entry = nativeProject.imageList[0]
        def guard = new DraftGuard(entry.entryPath)
        qupath.setProject(nativeProject)
        if (!nativeProject.is(qupath.project)) throw new IllegalStateException(KEPT)
        qupath.openImageEntry(entry)
        if (qupath.imageData == null || !entry.is(nativeProject.getEntry(qupath.imageData)))
            throw new IllegalStateException('QuPath could not open ' + asset.name + '. Open it again from the web page.')
        [entry: entry, guard: guard, restoring: restoring]
    }
}
