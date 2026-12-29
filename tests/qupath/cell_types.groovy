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

// Run with an installed, current extension: QuPath script tests/qupath/cell_types.groovy
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.ROIs
import qupath.lib.roi.RoiTools
import org.monailabel.qupath.Backend
import org.monailabel.qupath.CellTypes
import org.monailabel.qupath.MaskObjects

int width = 64, height = 48
def labels = [[id: 0, name: 'Background'], [id: 1, name: 'Nuclei'], [id: 2, name: 'Stroma']]
def plane = ImagePlane.getDefaultPlane()
def fill = { byte[] pixels, int span, int x, int y, int w, int h, int label ->
    for (int row = y; row < y + h; row++) for (int column = x; column < x + w; column++) pixels[row * span + column] = (byte)label
}
// Three nuclei and a piece of stroma, as a saved revision holds them.
byte[] mask = new byte[width * height]
fill(mask, width, 6, 4, 8, 8, 1); fill(mask, width, 30, 4, 10, 8, 1); fill(mask, width, 44, 20, 8, 8, 1); fill(mask, width, 10, 30, 10, 10, 2)
def saved = [[label_id: 1, x: 9, y: 7, category: 'Tumor'], [label_id: 1, x: 34, y: 8, category: 'Immune'], [label_id: 2, x: 14, y: 34, category: 'Fibroblast']]
def seen = { Collection objects ->
    objects.collect { [it.pathClass.toString(), it.name, RoiTools.splitROI(it.ROI).collect { [it.boundsX as int, it.boundsY as int, it.boundsWidth as int, it.boundsHeight as int] }] }.toSet()
}

// A revision without cell types is shown as it always was: the decoded objects themselves.
def decoded = MaskObjects.decode(mask, width, height, labels)
assert CellTypes.apply(decoded, [], labels).is(decoded) && CellTypes.apply(decoded, null, labels).is(decoded)
assert CellTypes.collect(decoded, mask, width, height, labels) == []

// Each object that a cell type names is shown on its own under that type; the rest of its label stays together.
def shown = CellTypes.apply(decoded, saved, labels)
assert seen(shown) == [
    ['Nuclei: Tumor', 'Nuclei · Tumor', [[6, 4, 8, 8]]],
    ['Nuclei: Immune', 'Nuclei · Immune', [[30, 4, 10, 8]]],
    ['Nuclei', 'Nuclei', [[44, 20, 8, 8]]],
    ['Stroma: Fibroblast', 'Stroma · Fibroblast', [[10, 30, 10, 10]]]].toSet()
assert shown.collect { MaskObjects.labelName(it) }.toSet() == ['Nuclei', 'Stroma'].toSet()
assert shown.findAll { CellTypes.category(it) }.every { it.metadata['MONAILabel.Classification'] == CellTypes.category(it) }
assert decoded.every { !it.pathClass.isDerivedClass() }
// The types do not change a pixel of the label map.
assert Arrays.equals(mask, MaskObjects.encode(shown, width, height, labels))
// A cell type belongs to the label it names: one of another label at a pixel of a nucleus is not that nucleus's.
assert seen(CellTypes.apply(decoded, [[label_id: 2, x: 9, y: 7, category: 'Tumor']], labels)) == seen(decoded)

// Submitting states them again, each by the pixel at the middle of its object.
def stated = CellTypes.collect(shown, mask, width, height, labels)
assert stated.toSet() == [[label_id: 1, x: 10, y: 8, category: 'Tumor'], [label_id: 1, x: 35, y: 8, category: 'Immune'],
    [label_id: 2, x: 15, y: 35, category: 'Fibroblast']].toSet()
assert Backend.json.toJson(stated.find { it.category == 'Tumor' }) == '{"label_id":1,"x":10,"y":8,"category":"Tumor"}'
assert seen(CellTypes.apply(MaskObjects.decode(mask, width, height, labels), stated, labels)) == seen(shown)

// A reviewer changes a class in QuPath, takes one away, and leaves the model's abstention as it is.
def tumor = shown.find { it.pathClass.toString() == 'Nuclei: Tumor' }
def immune = shown.find { it.pathClass.toString() == 'Nuclei: Immune' }
tumor.setPathClass(PathClass.fromString('Nuclei: Immune'))
immune.setPathClass(PathClass.fromString('Nuclei'))
assert CellTypes.collect(shown, mask, width, height, labels).toSet() ==
    [[label_id: 1, x: 10, y: 8, category: 'Immune'], [label_id: 2, x: 15, y: 35, category: 'Fibroblast']].toSet()
immune.setPathClass(PathClass.fromString('Nuclei: Unclassified'))
assert CellTypes.category(immune) == null && CellTypes.collect(shown, mask, width, height, labels).size() == 2
assert CellTypes.category(PathObjects.createAnnotationObject(ROIs.createRectangleROI(0, 0, 2, 2, plane))) == null
assert CellTypes.category(PathObjects.createAnnotationObject(ROIs.createRectangleROI(0, 0, 2, 2, plane), PathClass.fromString('Nuclei: Tumor: Positive'))) == 'Tumor: Positive'

// One classified object of several separate parts names each part.
def both = PathObjects.createAnnotationObject(RoiTools.union([tumor.ROI, immune.ROI]), PathClass.fromString('Nuclei: Tumor'))
assert CellTypes.collect([both], mask, width, height, labels).collect { [it.x, it.y, it.category] }.toSet() == [[10, 8, 'Tumor'], [35, 8, 'Tumor']].toSet()

// Pixels of one label that meet only at a corner are two objects, here as on the server.
byte[] corner = new byte[width * height]
fill(corner, width, 4, 4, 4, 4, 1); fill(corner, width, 8, 8, 4, 4, 1)
def parts = RoiTools.splitROI(MaskObjects.decode(corner, width, height, labels)[0].ROI)
assert parts.collect { [it.boundsX as int, it.boundsY as int] }.toSet() == [[4, 4], [8, 8]].toSet()
def cornered = CellTypes.apply(MaskObjects.decode(corner, width, height, labels), [[label_id: 1, x: 7, y: 7, category: 'Tumor']], labels)
assert seen(cornered) == [['Nuclei: Tumor', 'Nuclei · Tumor', [[4, 4, 4, 4]]], ['Nuclei', 'Nuclei', [[8, 8, 4, 4]]]].toSet()

// An object whose middle lies outside it is named by a pixel that it does hold.
byte[] ring = new byte[width * height]
fill(ring, width, 10, 10, 20, 20, 1); fill(ring, width, 14, 14, 12, 12, 0)
def hollow = MaskObjects.decode(ring, width, height, labels)[0]
hollow.setPathClass(PathClass.fromString('Nuclei: Tumor'))
def named = CellTypes.collect([hollow], ring, width, height, labels)
assert named.size() == 1 && ring[(named[0].y as int) * width + (named[0].x as int)] == (byte)1
assert Math.abs((named[0].x as int) - 20) <= 6 && Math.abs((named[0].y as int) - 20) <= 6
// An object that holds no pixel of the mask has nothing to name.
def speck = PathObjects.createAnnotationObject(ROIs.createRectangleROI(50.1, 40.1, 0.3, 0.3, plane), PathClass.fromString('Nuclei: Tumor'))
assert CellTypes.collect([speck], MaskObjects.encode([speck], width, height, labels), width, height, labels) == []

// What cannot be saved is said before anything is sent.
def refused = { Closure work -> try { work(); return null } catch (IllegalArgumentException error) { return error.message } }
tumor.setPathClass(PathClass.fromString('Nuclei: ' + 'x' * 81))
assert refused { CellTypes.collect([tumor], mask, width, height, labels) } == 'Name a cell type in up to 80 characters. This one is longer: ' + 'x' * 81
int side = 130
byte[] many = new byte[side * side]
def specks = []
for (int y = 0; y < side; y += 2) for (int x = 0; x < side; x += 2) {
    many[y * side + x] = (byte)1
    specks.add(PathObjects.createAnnotationObject(ROIs.createRectangleROI(x, y, 1, 1, plane), PathClass.fromString('Nuclei: Tumor')))
}
assert specks.size() == 4225
assert refused { CellTypes.collect(specks, many, side, side, labels) } ==
    'An annotation holds at most 4,096 cell types, and this one has 4,225. Submit fewer classified objects.'
assert CellTypes.collect(specks.take(4096), many, side, side, labels).size() == 4096

// The panel says what a revision holds.
assert CellTypes.summary(saved) == '3 cell types (Fibroblast: 1, Immune: 1, Tumor: 1)'
assert CellTypes.summary(saved.take(1) + saved.take(1)) == '2 cell types (Tumor: 2)'
assert CellTypes.summary(saved.take(1)) == '1 cell type (Tumor: 1)'
assert CellTypes.summary([]) == '' && CellTypes.summary(null) == ''

// The cell types shown are those of the revision that is loaded, not of another one.
def reads = []
def server = new Expando(request: { String path -> reads << path; [[id: 'a1', cell_types: null], [id: 'a2', cell_types: saved]] })
assert CellTypes.read(server, 's1', 'a2') == saved && CellTypes.read(server, 's1', 'a1') == [] && CellTypes.read(server, 's1', 'a3') == []
assert reads.toSet() == ['/api/assets/s1/annotations'].toSet()

// One place states the cell types: with every mask of an ordinary image that is saved, and with no other request.
assert ['/api/assets/s1/review-mask?base_revision=3&covered_labels=0', '/api/assets/s1/review-complete', '/api/assets/s1/inspections',
    '/api/assets/s1/region-submissions'].every { Backend.savesMask(it) }
assert !['/api/assets/s1/slide/region-submissions', '/api/review-units/u1/review-complete', '/api/assets/s1/mask-draft?mode=annotation',
    '/api/assets/s1/refine', '/api/assets/s1/review-mask/more', '/api/projects/p1/assets/s1/review-mask', '/api/annotations/a1/mask.bin'].any { Backend.savesMask(it) }
// Beside the mask of a whole image they are a part of their own; a submission by region carries them in its metadata.
assert Backend.stated([:], saved) == [cell_types: saved] && Backend.stated([:], []) == [cell_types: []]
assert Backend.stated([metadata: [base_revision: 2, regions: [[x: 0, y: 0, width: 4, height: 4]]]], saved.take(1)) ==
    [metadata: [base_revision: 2, regions: [[x: 0, y: 0, width: 4, height: 4]], cell_types: saved.take(1)]]
assert new String(Backend.form('b', Backend.stated([:], saved.take(1)), [1, 2] as byte[]), 'ISO-8859-1') ==
    '--b\r\nContent-Disposition: form-data; name="cell_types"\r\n\r\n[{"label_id":1,"x":9,"y":7,"category":"Tumor"}]\r\n' +
    '--b\r\nContent-Disposition: form-data; name="mask"; filename="mask.bin"\r\nContent-Type: application/octet-stream\r\n\r\n\u0001\u0002\r\n--b--\r\n'
assert new String(Backend.form('b', [metadata: [base_revision: 1]], [7] as byte[]), 'ISO-8859-1') ==
    '--b\r\nContent-Disposition: form-data; name="metadata"\r\n\r\n{"base_revision":1}\r\n' +
    '--b\r\nContent-Disposition: form-data; name="mask"; filename="mask.bin"\r\nContent-Type: application/octet-stream\r\n\r\n\u0007\r\n--b--\r\n'

// A pixel names an object only when the mask holds it there, and only when it lies in that object.
byte[] sparse = new byte[width * height]
sparse[5 * width + 7] = (byte)1
assert CellTypes.pixel(tumor.ROI, sparse, width, height, 1) == [7, 5] && CellTypes.pixel(tumor.ROI, sparse, width, height, 2) == null
fill(ring, width, 18, 18, 4, 4, 1)
def nested = RoiTools.splitROI(MaskObjects.decode(ring, width, height, labels)[0].ROI).collect {
    PathObjects.createAnnotationObject(it, PathClass.fromString(it.boundsWidth > 10 ? 'Nuclei: Tumor' : 'Nuclei: Immune'))
}
def inner = { it.x >= 18 && it.x < 22 && it.y >= 18 && it.y < 22 }
def around = CellTypes.collect(nested, ring, width, height, labels)
assert around.size() == 2 && inner(around.find { it.category == 'Immune' }) && !inner(around.find { it.category == 'Tumor' })

println('CELL_TYPES_OK')
