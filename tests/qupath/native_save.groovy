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
import org.monailabel.qupath.NativeSave
import org.controlsfx.control.action.Action
import javafx.event.ActionEvent
import java.awt.image.BufferedImage
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.StandardOpenOption
import java.util.function.Consumer
import javax.imageio.ImageIO
import qupath.lib.images.ImageData
import qupath.lib.images.servers.ImageServerProvider
import qupath.lib.objects.PathObjects
import qupath.lib.projects.Projects
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.ROIs

def root = Files.createTempDirectory("qupath-native-save-")
def server
try {
    def file = root.resolve("image.png")
    ImageIO.write(new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB), "png", file.toFile())
    def project = Projects.createProject(root.toFile(), BufferedImage)
    server = ImageServerProvider.buildServer(file.toString(), BufferedImage)
    def entry = project.addImage(server.builder)
    def data = new ImageData(server, ImageData.ImageType.BRIGHTFIELD_H_E)
    entry.saveImageData(data)
    def guard = new DraftGuard(entry.entryPath)
    def onDisk = { ->
        def loaded = entry.readImageData()
        try { [loaded.getProperty("MONAILabel.ProposalID"), loaded.hierarchy.annotationObjects.size()] }
        finally { loaded.server.close() }
    }

    // QuPath's Save writes the entry itself. Routed, it asks the assistant first, which saves
    // the draft with its state through the guard, as the panel does for its own button.
    int own = 0, asked = 0
    boolean connected = true, agree = false
    String proposal = null
    List<Map> outcomes = []
    def action = new Action({ ActionEvent event -> own++; entry.saveImageData(data) } as Consumer<ActionEvent>)
    NativeSave.route(action) {
        if (!connected) return false
        outcomes << guard.request({ asked++; agree }) {
            data.setProperty("MONAILabel.ProposalID", proposal)
            guard.save { entry.saveImageData(data); project.syncChanges() }
        }
        true
    }
    def save = { String state -> proposal = state; action.handle(new ActionEvent()); outcomes.empty ? null : outcomes[-1] }

    data.hierarchy.addObject(PathObjects.createAnnotationObject(ROIs.createRectangleROI(1, 1, 8, 8, ImagePlane.getDefaultPlane())))
    def outcome = save("first")
    assert outcome.saved && outcome.message == "Saved QuPath draft. It is not submitted for review."
    assert own == 0 && asked == 0
    assert onDisk() == ["first", 1]
    assert !guard.changed()

    // Another window saved its copy. Declining keeps that copy and says the draft is not saved.
    def theirs = entry.readImageData()
    theirs.hierarchy.clearAll(); theirs.setProperty("MONAILabel.ProposalID", "theirs")
    entry.saveImageData(theirs); theirs.server.close()
    outcome = save("declined")
    assert !outcome.saved && outcome.declined
    assert outcome.message == "QuPath draft not saved. The copy saved outside this assistant was kept."
    assert own == 0 && asked == 1
    assert onDisk() == ["theirs", 0]

    // While another window holds the save, an agreement to replace saves nothing and is not kept.
    agree = true
    def lockFile = entry.entryPath.resolve(".monailabel-save.lock")
    FileChannel.open(lockFile, StandardOpenOption.CREATE, StandardOpenOption.WRITE).withCloseable { channel ->
        def lock = channel.lock()
        try { outcome = save("locked") } finally { lock.release() }
    }
    assert !outcome.saved && !outcome.declined
    assert outcome.message == "QuPath draft not saved. Another QuPath window is saving this project. Try again."
    assert own == 0 && asked == 2
    assert onDisk() == ["theirs", 0]
    agree = false
    assert !save("declined again").saved
    assert asked == 3 && onDisk() == ["theirs", 0]

    // Agreeing replaces that copy, and later saves no longer ask.
    agree = true
    assert save("replaced").saved
    assert asked == 4 && onDisk() == ["replaced", 1]
    assert save("again").saved
    assert asked == 4 && own == 0 && onDisk() == ["again", 1]

    // A write that fails is reported with its reason.
    outcomes << guard.request({ throw new AssertionError("Nothing was saved elsewhere") }) {
        guard.save { throw new IOException("No space left on device") }
    }
    assert !outcomes[-1].saved && outcomes[-1].message == "QuPath draft not saved. No space left on device"

    // A refused save is never reported as saved.
    assert outcomes.size() == 7
    outcomes.each { assert it.message.startsWith(it.saved ? "Saved QuPath draft." : "QuPath draft not saved.") }

    // An image that is not the connected sample is saved by QuPath as before.
    connected = false
    save("other image")
    assert own == 1 && outcomes.size() == 7
    assert onDisk() == ["again", 1]
    assert guard.changed()

    // QuPath disables Save without an image. Neither save runs then.
    connected = true
    action.disabled = true
    save("disabled")
    assert own == 1 && outcomes.size() == 7
    println "QUPATH_NATIVE_SAVE_USES_THE_GUARDED_DRAFT_SAVE_OK"
} finally {
    server?.close()
    root.toFile().deleteDir()
}
