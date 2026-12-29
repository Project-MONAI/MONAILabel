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

// Run with an installed, current extension: QuPath script tests/qupath/area_annotation.groovy
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.ROIs
import qupath.lib.roi.RoiTools
import org.monailabel.qupath.AreaAnnotation
import org.monailabel.qupath.Backend
import org.monailabel.qupath.HttpFailure
import org.monailabel.qupath.SelectionRegion
import org.monailabel.qupath.SlideRegions

int slideWidth = 100000, slideHeight = 80000
def plane = ImagePlane.getDefaultPlane()
def box = { double x, double y, double w, double h, String name = null -> PathObjects.createAnnotationObject(
    ROIs.createRectangleROI(x, y, w, h, plane), name == null ? null : PathClass.fromString(name)) }
def labels = [[id: 0, name: 'Background'], [id: 1, name: 'Nuclei'], [id: 2, name: 'Stroma']]
def refused = { Closure work ->
    try { work(); return null } catch (Exception error) { return error }
}

// A selection within the pixel limit of one region is annotated as before; a larger rectangle is an area.
assert AreaAnnotation.area(box(90000, 70000, 4096, 4096), slideWidth, slideHeight) == null
assert AreaAnnotation.area(box(90000.4, 70000.6, 4096, 4097), slideWidth, slideHeight) == [x: 90000, y: 70000, width: 4097, height: 4098]
// It is clipped to the slide, as a region is.
assert AreaAnnotation.area(box(95000, 75000, 9000, 9000), slideWidth, slideHeight) == [x: 95000, y: 75000, width: 5000, height: 5000]
assert AreaAnnotation.area(null, slideWidth, slideHeight) == null
assert AreaAnnotation.area(PathObjects.createAnnotationObject(ROIs.createPointsROI(5d, 5d, plane)), slideWidth, slideHeight) == null
// Only a rectangle is divided into regions; a small ellipse stays one region.
def ellipse = { double side -> PathObjects.createAnnotationObject(ROIs.createEllipseROI(1000, 1000, side, side, plane)) }
assert AreaAnnotation.area(ellipse(4000), slideWidth, slideHeight) == null
def round = refused { AreaAnnotation.area(ellipse(5000), slideWidth, slideHeight) }
assert round instanceof IllegalArgumentException && round.message == AreaAnnotation.RECTANGLE

// The tiles of an area, and the sentence when there are too many of them.
assert AreaAnnotation.tiles([x: 0, y: 0, width: 12288, height: 12288]) == 4096
assert AreaAnnotation.tiles([x: 7, y: 9, width: 193, height: 192]) == 2
AreaAnnotation.requireBounded([x: 0, y: 0, width: 12288, height: 12288])
def large = refused { AreaAnnotation.requireBounded([x: 0, y: 0, width: 20000, height: 15000]) }
assert large instanceof IllegalArgumentException
assert large.message == 'This area of 20,000 × 15,000 pixels needs 8,295 tiles, and one request annotates at most 4,096, ' +
    'for example 12,288 × 12,288 pixels. Select a smaller area, or annotate it in parts.'

// The target is one of the project's structures, whatever its case.
assert AreaAnnotation.label(labels, ' nuclei ').id == 1
[null, '', 'Background', 'Glands'].each { name ->
    def unknown = refused { AreaAnnotation.label(labels, name) }
    assert unknown instanceof IllegalArgumentException && unknown.message == AreaAnnotation.TARGET
}

// The request names the area, the structure and the model; tiles stay on the server unless agreed.
def area = [x: 1000, y: 2000, width: 8192, height: 4096]
assert Backend.json.toJson(AreaAnnotation.request(area, labels[1], 'm1', false)) ==
    '{"area":{"x":1000,"y":2000,"width":8192,"height":4096},"label_ids":[1],"image_tiling":{"tile_size":256,"overlap":32},"allow_remote":false,"model_id":"m1"}'
def agreed = AreaAnnotation.request(area, labels[2], null, true)
assert agreed.allow_remote == true && agreed.label_ids == [2] && !agreed.containsKey('model_id')

// An area never replaces work: anything in it but its own outline is in the way.
def drawn = box(1000, 2000, 8192, 4096)
assert !AreaAnnotation.occupied([drawn], drawn, area)
assert !AreaAnnotation.occupied([drawn, box(9192, 2000, 50, 50, 'Nuclei'), box(100, 100, 50, 50)], drawn, area)
assert AreaAnnotation.occupied([drawn, box(9100, 2000, 200, 50, 'Nuclei')], drawn, area)
assert AreaAnnotation.occupied([drawn, box(3000, 3000, 64, 64)], drawn, area)

// The outline of a region of the area is a selection guide of exactly that region.
def left = [x: 1000L, y: 2000L, width: 4096L, height: 4096L], right = [x: 5096L, y: 2000L, width: 4096L, height: 4096L]
def guide = AreaAnnotation.outline(left, plane)
assert SelectionRegion.guide(guide) && SlideRegions.same(guide, left, slideWidth, slideHeight)
assert SlideRegions.key(SelectionRegion.captureObject(guide, slideWidth, slideHeight).scope) == SlideRegions.key(left)

// A server that answers one area request with a job, its states, and a label map for each region.
def nuclei = { List<List<Integer>> blocks ->
    byte[] mask = new byte[4096 * 4096]
    blocks.each { b -> for (int y = b[1]; y < b[1] + b[3]; y++) Arrays.fill(mask, y * 4096 + b[0], y * 4096 + b[0] + b[2], (byte)(b.size() > 4 ? b[4] : 1)) }
    mask
}
// Two nuclei of the left region reach its right border; one of them goes on in the right region.
Map masks = [
    p1: nuclei([[100, 100, 40, 30], [4076, 500, 20, 24], [4086, 900, 10, 10]]),
    p2: nuclei([[0, 500, 12, 24], [300, 300, 50, 50], [0, 2000, 8, 8], [2000, 2000, 60, 60, 2]]),
]
def calls = []
def server = { List states, Closure first = null, String owner = 's1' ->
    int polled = 0
    new Expando(request: { String path, Object body = null, boolean binary = false ->
        calls << [path, body, binary]
        if (path.endsWith('/slide/area-annotations')) return first ? first() : [id: 'j1', status: 'queued', progress_message: '']
        if (path == '/api/jobs/j1') return states[Math.min(polled++, states.size() - 1)]
        if (path.endsWith('/mask.bin')) return masks[path.split('/')[3]]
        String id = path.split('/')[3]
        [id: id, asset_id: owner, base_revision: 0L, label_ids: [1L], image_region: id == 'p1' ? left : right]
    })
}
def running = { String message -> [id: 'j1', status: 'running', progress_message: message] }
def finished = [id: 'j1', status: 'succeeded', progress_message: 'Tile 882 of 882 · region 2 of 2 · Detector',
    result: [proposal_ids: ['p1', 'p2'], regions: 2L, tiles: 882L]]
def started = [], shown = []
def follow = { backend, Map body = AreaAnnotation.request(area, labels[1], 'm1', false) ->
    AreaAnnotation.annotate(backend, 's1', body, labels, { started << it }, { shown << AreaAnnotation.state(it) }, 1L)
}

def result = follow(server([running('Tile 1 of 882 · region 1 of 2 · Detector'), running('Tile 500 of 882 · region 2 of 2 · Detector'), finished]))
assert started == ['j1']
// A job that waits has no tile to name yet.
assert shown == ['queued', 'running · Tile 1 of 882 · region 1 of 2 · Detector', 'running · Tile 500 of 882 · region 2 of 2 · Detector']
assert calls.first()[0] == '/api/assets/s1/slide/area-annotations' && calls.first()[1].area == area
// Each region's label map is fetched on its own, as bytes, and placed at the region's corner.
assert calls.findAll { it[0].startsWith('/api/proposals/') }.collect { [it[0], it[2]] } ==
    [['/api/proposals/p1', false], ['/api/proposals/p1/mask.bin', true], ['/api/proposals/p2', false], ['/api/proposals/p2/mask.bin', true]]
assert result.tiles == 882 && result.regions.collect { it.proposal.id } == ['p1', 'p2']
assert result.regions[0].objects.collect { [it.pathClass.name, it.ROI.boundsX, it.ROI.boundsY] } == [['Nuclei', 1100.0d, 2100.0d]]
assert result.regions[1].objects.collect { it.pathClass.name }.toSet() == ['Nuclei', 'Stroma'].toSet()

// Stitched, the nuclei inside each region stay one object of that region, and those on a border are
// one more object in which a nucleus that crosses the border is whole: the six pieces of nuclei in
// the two label maps are five nuclei.
def pieces = result.regions.collectMany { it.objects }
assert pieces.findAll { it.pathClass.name == 'Nuclei' }.sum { RoiTools.splitROI(it.ROI).size() } == 6
def stitched = AreaAnnotation.stitch(result.regions.collect { [scope: it.proposal.image_region, objects: it.objects] })
def nucleiObjects = stitched.findAll { it.pathClass.name == 'Nuclei' }
assert stitched.size() == 4 && nucleiObjects.every { it.name == 'Nuclei' && !SelectionRegion.guide(it) }
def shapes = { roi -> RoiTools.splitROI(roi).collect { [it.boundsX, it.boundsY, it.boundsWidth, it.boundsHeight] }.toSet() }
assert nucleiObjects.collect { shapes(it.ROI) } == [
    [[1100.0d, 2100.0d, 40.0d, 30.0d]].toSet(),
    [[5396.0d, 2300.0d, 50.0d, 50.0d]].toSet(),
    [[5076.0d, 2500.0d, 32.0d, 24.0d], [5086.0d, 2900.0d, 10.0d, 10.0d], [5096.0d, 4000.0d, 8.0d, 8.0d]].toSet()]
// Nothing is added or lost by it, and a class with nothing on a border stays the object it was.
assert Math.abs(nucleiObjects.sum { it.ROI.getArea() } - pieces.findAll { it.pathClass.name == 'Nuclei' }.sum { it.ROI.getArea() }) < 1e-6
assert stitched.find { it.pathClass.name == 'Stroma' }.is(pieces.find { it.pathClass.name == 'Stroma' })
// What Submit sends for each region is the label map the server proposed.
result.regions.each { item ->
    Map scope = (Map)item.proposal.image_region
    assert Arrays.equals(SlideRegions.encode(stitched, SlideRegions.selection(scope), labels), (byte[])masks[item.proposal.id])
}
assert AreaAnnotation.done(2, 882) == 'Annotated the area in 882 tiles, as 2 region(s) with an outline each. ' +
    'An object that crosses a border between two regions is kept whole. Correct the objects, then submit the regions for review.'
assert AreaAnnotation.done(16, 4096).startsWith('Annotated the area in 4,096 tiles, as 16 region(s)')
assert AreaAnnotation.done(1, 1).startsWith('Annotated the area in 1 tile, as 1 region(s) with an outline each. ')

// A cancelled job changes nothing here, and a failed one says why: no label map is fetched.
calls.clear(); started.clear()
def cancelled = refused { follow(server([running('Tile 3 of 882 · region 1 of 2 · Detector'), [id: 'j1', status: 'cancelled']])) }
assert cancelled instanceof IOException && cancelled.message == AreaAnnotation.CANCELLED
def failed = refused { follow(server([[id: 'j1', status: 'failed', error: 'Tile 21 of 882 · region 1 of 2 · Detector: The model returned no mask.']])) }
assert failed instanceof IOException && failed.message == 'Tile 21 of 882 · region 1 of 2 · Detector: The model returned no mask.'
assert !calls.any { it[0].startsWith('/api/proposals/') }
// A label map of another sample is never shown on this one.
def foreign = refused { follow(server([finished], null, 's2')) }
assert foreign instanceof IllegalStateException && foreign.message == 'Proposal belongs to another sample.'

// Tiles go to a remote model only after the person agreed: the server's question comes back and
// nothing was started. A refusal for another reason, or one that follows the agreement, is an error.
calls.clear(); started.clear(); shown.clear()
String question = 'This area would send 882 tiles of the slide to Remote detector, outside this server. Confirm remote processing to go on.'
def asking = server([finished], { throw new HttpFailure(question, 428) })
assert follow(asking) == [confirm: question]
assert started == [] && shown == [] && calls.size() == 1 && calls[0][1].allow_remote == false
def insisted = refused { follow(asking, AreaAnnotation.request(area, labels[1], 'm1', true)) }
assert insisted instanceof HttpFailure && insisted.status == 428
def overlapping = refused { follow(server([finished], { throw new HttpFailure('This area overlaps Region 1. Select an area clear of the submitted regions, or select that region to revise it.', 409) })) }
assert overlapping instanceof HttpFailure && overlapping.status == 409 && overlapping.message.startsWith('This area overlaps Region 1.')
assert started == []
println 'AREA_ANNOTATION_OK'
