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

// Run with an installed, current extension: QuPath script tests/qupath/slide_regions.groovy
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.ROIs
import org.monailabel.qupath.SelectionRegion
import org.monailabel.qupath.SlideRegions

// A slide of 8 gigapixels: nothing below may build an array of its size.
int slideWidth = 100000, slideHeight = 80000
def plane = ImagePlane.getDefaultPlane()
def box = { double x, double y, double w, double h, String name = null -> PathObjects.createAnnotationObject(
    ROIs.createRectangleROI(x, y, w, h, plane), name == null ? null : PathClass.fromString(name)) }
def labels = [[id: 0, name: 'Background'], [id: 1, name: 'Nuclei'], [id: 2, name: 'Stroma']]
def count = { byte[] mask, int id -> int n = 0; for (byte value : mask) if (value == (byte)id) n++; n }

// One text names a region however its numbers were parsed.
def scope = [x: 90000, y: 70000, width: 64, height: 48]
assert SlideRegions.key(scope) == '90000:70000:64:48:'
assert SlideRegions.key([x: 90000L, y: 70000.0d, width: 64.0d, height: 48L]) == SlideRegions.key(scope)
assert SlideRegions.key(scope + [runs: [[0.0d, 64L]]]) == '90000:70000:64:48:0-64'
assert SlideRegions.key(scope + [runs: [[0, 64]]]) != SlideRegions.key(scope)

// A selection drawn far from the origin is captured with its own pixels only.
def drawn = box(90000, 70000, 64, 48)
def region = SelectionRegion.captureObject(drawn, slideWidth, slideHeight)
assert region.scope == scope && region.pixels.length == 64 * 48
assert SlideRegions.same(drawn, scope, slideWidth, slideHeight)
assert !SlideRegions.same(box(90001, 70000, 64, 48), scope, slideWidth, slideHeight)
assert !SlideRegions.same(box(200000, 70000, 64, 48), scope, slideWidth, slideHeight)
assert SlideRegions.selection(scope).pixels.length == 64 * 48
assert count(SlideRegions.selection(scope).pixels, 1) == 64 * 48
assert count(SlideRegions.selection(scope + [runs: [[0, 64 * 40]]]).pixels, 1) == 64 * 40

// Labels are encoded from the region's corner, clipped to it, and decoded back in place.
def inside = box(90010, 70008, 6, 4, 'Nuclei')
def crossing = box(90060, 70040, 10, 12, 'Stroma')
def far = box(100, 200, 30, 30, 'Nuclei')
def touching = box(90064, 70000, 5, 5, 'Nuclei')
byte[] mask = SlideRegions.encode([inside, crossing, far, touching], region, labels)
assert mask.length == 64 * 48
assert count(mask, 1) == 6 * 4 && count(mask, 2) == 4 * 8
assert mask[8 * 64 + 10] == (byte)1 && mask[40 * 64 + 60] == (byte)2 && mask[0] == (byte)0
def placed = SlideRegions.decode(mask, scope, labels)
assert placed.collect { [it.pathClass.name, it.ROI.boundsX, it.ROI.boundsY, it.ROI.boundsWidth, it.ROI.boundsHeight] }.toSet() ==
    [['Nuclei', 90010.0d, 70008.0d, 6.0d, 4.0d], ['Stroma', 90060.0d, 70040.0d, 4.0d, 8.0d]].toSet()
assert Arrays.equals(SlideRegions.encode(placed, region, labels), mask)

// Pixels outside an irregular outline are never labelled.
def upper = SlideRegions.selection(scope + [runs: [[0, 64 * 40]]])
byte[] clipped = SlideRegions.encode([inside, crossing], upper, labels)
assert count(clipped, 1) == 6 * 4 && count(clipped, 2) == 0
def outline = SlideRegions.outline(upper)
assert [outline.boundsX, outline.boundsY, outline.boundsWidth, outline.boundsHeight] == [90000.0d, 70000.0d, 64.0d, 40.0d]

// A new label map replaces what is inside the region and keeps everything else.
def guide = box(90000, 70000, 64, 48)
guide.getMetadata().put(SelectionRegion.ROLE, 'true')
crossing.setName('kept name')
def objects = [guide, inside, crossing, far, touching]
assert SlideRegions.inside(objects, region).toSet() == [inside, crossing].toSet()
byte[] next = new byte[64 * 48]
for (int y = 20; y < 24; y++) for (int x = 30; x < 38; x++) next[y * 64 + x] = (byte)1
def replaced = SlideRegions.replacement(objects, next, labels, region)
assert replaced.containsAll([guide, far, touching]) && !replaced.contains(inside) && !replaced.contains(crossing)
def remainder = replaced.find { it.name == 'kept name' }
assert remainder.pathClass.name == 'Stroma'
// The part of the object outside the region is what remains of it.
assert remainder.ROI.getArea() == 10 * 12 - 4 * 8
assert Arrays.equals(SlideRegions.encode(replaced.findAll { !SelectionRegion.guide(it) }, region, labels), next)
assert replaced.size() == 5
// The objects given are not changed.
assert objects == [guide, inside, crossing, far, touching] && crossing.ROI.boundsWidth == 10.0d

// A region larger than the limit of one label map is refused, not allocated.
try {
    SelectionRegion.captureObject(box(0, 0, slideWidth, slideHeight), slideWidth, slideHeight)
    assert false
} catch (IllegalArgumentException refused) { assert refused.message.contains('Select a smaller region') }
// A request about a region names the revision of that region, not of the slide.
def state = new SlideRegions(null)
def context = [asset_id: 'slide', base_revision: 7]
state.base(context, region)
assert context.base_revision == 0L
state.revisions[SlideRegions.key(scope)] = 3L
state.base(context, region)
assert context.base_revision == 3L
state.base(context, upper)
assert context.base_revision == 0L
state.base(context, null)
assert !context.containsKey('base_revision') && context.asset_id == 'slide'
assert !SlideRegions.PROMPT.toLowerCase().contains('full image')
println 'SLIDE_REGIONS_OK'
