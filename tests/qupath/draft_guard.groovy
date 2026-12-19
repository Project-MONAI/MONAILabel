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

// Run with the built extension in QuPath's classpath.
import org.monailabel.qupath.DraftGuard
import java.awt.image.BufferedImage
import javax.imageio.ImageIO
import java.nio.file.Files
import qupath.lib.projects.Projects
import qupath.lib.images.ImageData
import qupath.lib.images.servers.ImageServerProvider
import qupath.lib.objects.PathObjects
import qupath.lib.objects.hierarchy.events.PathObjectHierarchyListener
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.ROIs

def root = Files.createTempDirectory("qupath-drafts-")
def server
try {
    def file = root.resolve("image.png")
    ImageIO.write(new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB), "png", file.toFile())
    def project = Projects.createProject(root.toFile(), BufferedImage)
    server = ImageServerProvider.buildServer(file.toString(), BufferedImage)
    def entry = project.addImage(server.builder)
    def data = new ImageData(server, ImageData.ImageType.BRIGHTFIELD_H_E)
    entry.saveImageData(data)
    def writer = new DraftGuard(entry.entryPath)
    def stale = new DraftGuard(entry.entryPath)
    boolean changed = false
    data.hierarchy.addListener({ event ->
        if (!event.isChanging()) changed = true
    } as PathObjectHierarchyListener)
    def area = ROIs.createRectangleROI(1, 1, 8, 8, ImagePlane.getDefaultPlane())
    data.hierarchy.addObject(PathObjects.createAnnotationObject(area))
    assert changed
    writer.save { entry.saveImageData(data); project.syncChanges() }
    data.setProperty("MONAILabel.BaseRevision", 3)
    writer.save { entry.saveImageData(data); project.syncChanges() }
    boolean refused = false
    try { stale.save { throw new AssertionError("Overwriting a newer draft") } }
    catch (IllegalStateException ignored) { refused = true }
    assert refused
    def loaded = entry.readImageData()
    assert loaded.hierarchy.annotationObjects.size() == 1
    assert loaded.getProperty("MONAILabel.BaseRevision") == 3
    loaded.server.close()
    println "QUPATH_DRAFT_ROUNDTRIP_AND_STALE_SAVE_OK"
} finally {
    server?.close()
    root.toFile().deleteDir()
}
