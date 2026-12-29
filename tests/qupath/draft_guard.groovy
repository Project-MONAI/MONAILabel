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
import qupath.lib.io.PathIO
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

    // A save outside the guard, as QuPath makes when an image closes, is replaced only when the user says so.
    entry.saveImageData(data)
    assert writer.changed()
    String message = null
    try { writer.save { throw new AssertionError("Overwriting a native save unasked") } }
    catch (IllegalStateException error) { message = error.message }
    assert message.contains("Choose Save QuPath draft")
    writer.adopt()
    assert !writer.changed()
    data.setProperty("MONAILabel.BaseRevision", 4)
    writer.save { entry.saveImageData(data); project.syncChanges() }
    def adopted = entry.readImageData()
    assert adopted.getProperty("MONAILabel.BaseRevision") == 4
    adopted.server.close()

    // A restored project is a draft of the server revision only when it says so.
    def submitted = [revision: 3L, annotation_id: "annotation"]
    assert DraftGuard.basis(3, submitted, true) == "current"
    assert DraftGuard.basis(3L, submitted, false) == "current"
    assert DraftGuard.basis(2, submitted, true) == "stale"
    assert DraftGuard.basis(null, submitted, true) == "stale"
    assert DraftGuard.basis(2, submitted, false) == "load"
    assert DraftGuard.basis(null, submitted, false) == "load"
    assert DraftGuard.basis(null, [revision: 0L, annotation_id: null], true) == "current"
    assert DraftGuard.basis(null, [revision: 0L, annotation_id: null], false) == "load"
    assert DraftGuard.basis(1, [revision: 2L, annotation_id: null], true) == "stale"

    // Objects replaced by the server revision are kept in a file QuPath can import.
    def kept = Files.createTempFile(root, "replaced-objects-", ".geojson")
    PathIO.exportObjectsAsGeoJSON(kept.toFile(), data.hierarchy.annotationObjects)
    assert PathIO.readObjects(kept.toFile()).size() == 1
    println "QUPATH_DRAFT_ROUNDTRIP_AND_STALE_SAVE_OK"
} finally {
    server?.close()
    root.toFile().deleteDir()
}
