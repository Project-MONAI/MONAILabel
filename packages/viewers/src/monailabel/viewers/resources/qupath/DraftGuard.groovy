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

import java.nio.channels.FileChannel
import java.nio.channels.OverlappingFileLockException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption
import java.nio.file.attribute.BasicFileAttributes

/** Coordinate saves to the native QuPath entry across open assistant windows. */
class DraftGuard {
    private final Path path
    private List observed

    DraftGuard(Path directory) {
        path = directory.resolve('data.qpdata')
        observed = stamp()
    }

    private List stamp() {
        if (Files.notExists(path)) return null
        def attrs = Files.readAttributes(path, BasicFileAttributes)
        [attrs.fileKey(), attrs.lastModifiedTime(), attrs.size()]
    }

    /**
     * How a restored project relates to the server's revision. 'current': it is a draft of it.
     * 'load': it holds no work, so the server's revision is shown. 'stale': its work belongs to
     * another or an unknown revision, which must not be submitted or reviewed as this one.
     */
    static String basis(Object saved, Map asset, boolean content) {
        if (saved != null && (saved as long) == (asset.revision as long)) return 'current'
        if (!content) return 'load'
        saved == null && !asset.annotation_id ? 'current' : 'stale'
    }

    /** Whether the entry was saved by QuPath itself or another window since this one read it. */
    boolean changed() { stamp() != observed }

    /** The user chose to replace that saved copy with the objects in this window. */
    void adopt() { observed = stamp() }

    /**
     * A save the person asked for, with the panel's button or QuPath's own Save. A copy saved
     * elsewhere is replaced only when they agree, and the save then passes through save() as any
     * other. Says whether the draft was saved and what to tell them, so a save that was refused
     * is never taken for one that was made.
     */
    Map request(Closure<Boolean> replace, Closure guarded) {
        def before = observed
        try {
            if (changed()) {
                if (!replace())
                    return [saved: false, declined: true, message: 'QuPath draft not saved. The copy saved outside this assistant was kept.']
                adopt()
            }
            guarded()
            return [saved: true, message: 'Saved QuPath draft. It is not submitted for review.']
        } catch (Exception error) {
            // Their agreement covered this save only.
            observed = before
            return [saved: false, message: 'QuPath draft not saved. ' + (error.message ?: error.toString())]
        }
    }

    void save(Closure operation) {
        def lockFile = path.resolveSibling('.monailabel-save.lock')
        FileChannel.open(lockFile, StandardOpenOption.CREATE, StandardOpenOption.WRITE).withCloseable { channel ->
            def lock
            // Held within this QuPath, the lock is refused with an exception.
            try { lock = channel.tryLock() } catch (OverlappingFileLockException ignored) { lock = null }
            if (lock == null) throw new IllegalStateException('Another QuPath window is saving this project. Try again.')
            if (changed())
                throw new IllegalStateException('This QuPath project was saved outside this assistant, by QuPath itself or another window. Choose Save QuPath draft to replace that copy with the objects here.')
            operation()
            observed = stamp()
        }
    }
}
