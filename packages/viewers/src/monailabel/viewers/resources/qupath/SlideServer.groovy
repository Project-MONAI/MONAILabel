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
import javax.imageio.ImageIO
import qupath.lib.images.servers.AbstractTileableImageServer
import qupath.lib.images.servers.ImageChannel
import qupath.lib.images.servers.ImageServer
import qupath.lib.images.servers.ImageServerBuilder
import qupath.lib.images.servers.ImageServerMetadata
import qupath.lib.images.servers.PixelType
import qupath.lib.images.servers.TileRequest

/** A whole slide shown from tiles the service sends. The slide file never comes to this computer. */
class SlideServer extends AbstractTileableImageServer {
    static final int TILE = 512
    private final Backend backend
    private final URI uri
    private final String assetId
    private final ImageServerMetadata original

    SlideServer(Backend backend, URI uri, Map asset) {
        this.backend = backend; this.uri = uri; this.assetId = (String)asset.id
        List levels = (List)asset.slide.levels
        int width = levels[0].width as int, height = levels[0].height as int
        def resolutions = new ImageServerMetadata.ImageResolutionLevel.Builder(width, height)
        levels.each { resolutions.addLevel(it.width as int, it.height as int) }
        def metadata = new ImageServerMetadata.Builder()
            .width(width).height(height).rgb(true).pixelType(PixelType.UINT8)
            .channels(ImageChannel.getDefaultRGBChannels())
            .levels(resolutions.build()).preferredTileSize(TILE, TILE).name((String)asset.name)
        List microns = (List)asset.slide.microns_per_pixel
        if (microns) metadata.pixelSizeMicrons(microns[0] as double, microns[1] as double)
        original = metadata.build()
    }
    @Override
    protected BufferedImage readTile(TileRequest tile) throws IOException {
        // Coordinates are in the pixel grid of the requested pyramid level.
        byte[] data = (byte[])backend.request('/api/assets/' + assetId + '/slide/region?level=' + tile.level +
            '&x=' + tile.tileX + '&y=' + tile.tileY + '&width=' + tile.tileWidth + '&height=' + tile.tileHeight, null, true)
        def decoded = ImageIO.read(new ByteArrayInputStream(data))
        if (decoded == null || decoded.width != tile.tileWidth || decoded.height != tile.tileHeight)
            throw new IOException('The service returned an invalid slide tile.')
        // QuPath shows packed RGB; the JPEG decoder returns byte triples.
        def image = new BufferedImage(decoded.width, decoded.height, BufferedImage.TYPE_INT_RGB)
        def graphics = image.createGraphics()
        graphics.drawImage(decoded, 0, 0, null); graphics.dispose()
        return image
    }
    @Override Collection<URI> getURIs() { [uri] }
    @Override String getServerType() { 'MONAI Label whole slide' }
    @Override ImageServerMetadata getOriginalMetadata() { original }
    @Override
    protected ImageServerBuilder.ServerBuilder<BufferedImage> createServerBuilder() {
        ImageServerBuilder.DefaultImageServerBuilder.createInstance(SlideServerBuilder, getMetadata(), uri)
    }
    @Override protected String createID() { 'MONAI Label whole slide: ' + uri }
}

/**
 * Opens slide addresses with the connected session. A saved QuPath project keeps the
 * address only, never the server location or a credential.
 */
class SlideServerBuilder implements ImageServerBuilder<BufferedImage> {
    static final String SCHEME = 'monailabel'
    /** Set by the panel when it connects, before any slide is opened. */
    static volatile Backend backend

    static URI address(String assetId) { new URI(SCHEME, 'slide', '/' + assetId, null) }
    static boolean slide(URI uri) { uri != null && uri.scheme == SCHEME && uri.host == 'slide' && uri.path ==~ '/[0-9a-f]{32}' }

    @Override
    ImageServerBuilder.UriImageSupport<BufferedImage> checkImageSupport(URI uri, String... args) throws IOException {
        if (!slide(uri) || backend == null)
            return ImageServerBuilder.UriImageSupport.createInstance(SlideServerBuilder, 0f, [])
        ImageServerBuilder.UriImageSupport.createInstance(SlideServerBuilder, 4f,
            ImageServerBuilder.DefaultImageServerBuilder.createInstance(SlideServerBuilder, uri, args))
    }
    @Override
    ImageServer<BufferedImage> buildServer(URI uri, String... args) throws Exception {
        if (!slide(uri)) throw new IllegalArgumentException('This is not a MONAI Label slide address.')
        if (backend == null) throw new IllegalStateException('Open the slide from the MONAI Label web page.')
        Map asset = (Map)backend.request('/api/assets/' + uri.path.substring(1))
        if (!asset.slide) throw new IllegalArgumentException('This sample is not a whole slide.')
        return new SlideServer(backend, uri, asset)
    }
    @Override String getName() { 'MONAI Label whole slide' }
    @Override String getDescription() { 'Whole slides shown from tiles sent by the MONAI Label service' }
    @Override Class<BufferedImage> getImageType() { BufferedImage }
}
