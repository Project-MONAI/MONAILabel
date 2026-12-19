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

    void save(Closure operation) {
        def lockFile = path.resolveSibling('.monailabel-save.lock')
        FileChannel.open(lockFile, StandardOpenOption.CREATE, StandardOpenOption.WRITE).withCloseable { channel ->
            def lock = channel.tryLock()
            if (lock == null || stamp() != observed)
                throw new IllegalStateException('This QuPath project changed elsewhere. Keep your window open and export your edits before reopening it.')
            operation()
            observed = stamp()
        }
    }
}
