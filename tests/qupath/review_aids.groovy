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

// Run with an installed, current extension: QuPath script tests/qupath/review_aids.groovy
import java.awt.Color
import java.awt.Shape
import qupath.lib.objects.PathObject
import org.monailabel.qupath.ReviewAids
import org.monailabel.qupath.ReviewDecisions
import org.monailabel.qupath.ReviewOverlay

try {
    def refused = { String sentence, Closure work ->
        try { work(); return false } catch (IllegalStateException | IllegalArgumentException error) { return error.message == sentence }
    }

    // The aids describe the region under review, else the submitted annotation of an ordinary image.
    assert ReviewAids.subject([id: 'a1', slide: true, revision: 4], 'u1', 2L) == [kind: 'unit', id: 'u1', revision: 2L]
    assert ReviewAids.subject([id: 'a1', slide: true, revision: 4], null, null) == [kind: 'slide']
    assert ReviewAids.subject([id: 'a1', slide: false, revision: 3, annotation_id: 'n3'], null, null) == [kind: 'annotation', id: 'n3', revision: 3L]
    assert ReviewAids.subject([id: 'a1', slide: false, revision: 0, annotation_id: null], null, null) == [kind: 'none']
    assert ReviewAids.changesPath([kind: 'annotation', id: 'n3']) == '/api/annotations/n3/changes'
    assert ReviewAids.changesPath([kind: 'unit', id: 'u1', revision: 2L]) == '/api/review-units/u1/changes?base_revision=2'

    // An answer about another revision than the one on screen is not shown.
    assert ReviewAids.current([revision: 3, labels: []], 3L).labels == []
    assert refused(ReviewAids.MOVED) { ReviewAids.current([revision: 4], 3L) }
    assert refused(ReviewAids.MOVED) { ReviewAids.current([:], 3L) }
    assert refused(ReviewAids.MOVED) { ReviewAids.current(null, 0L) }

    // Only the label maps the contract names are fetched for a comparison.
    ['/api/annotations/77c2-ab/mask.bin', '/api/review-units/u1/revisions/2/region-mask', '/api/proposals/c3d4/model-mask.bin'].each {
        assert ReviewAids.maskPath(it) == it
    }
    String unnamed = 'The server named no label map to compare with.'
    [null, 7, '', '/api/proposals/c3d4/mask.bin', 'https://elsewhere.example/api/annotations/n1/mask.bin', '/api/annotations/../assets/a1/mask.bin',
     '/api/annotations/n1/mask.bin?x=1', '/api/review-units/u1/region-mask', '/api/assets/a1/image'].each { path ->
        assert refused(unnamed) { ReviewAids.maskPath(path) }
    }

    // A comparison in words: structures that differ, and the places to look at.
    def changes = [labels: [[label_id: 1, name: 'Nuclei', added: 412, removed: 96], [label_id: 2, name: 'Stroma', added: 0, removed: 0],
        [label_id: 3, name: 'Lumen', added: 0, removed: 7]]]
    assert ReviewAids.summary(changes) == ['Nuclei: 412 added, 96 removed', 'Lumen: 0 added, 7 removed']
    assert ReviewAids.summary([labels: []]) == []
    def names = [1: 'Nuclei', 2: 'Stroma']
    def spot = [label_id: 1, added: 300, removed: 0, position: [118, 92], bounds: [[110, 80], [129, 99]]]
    assert ReviewAids.place(spot, names) == 'Nuclei · 300 added, 0 removed · row 118, column 92'
    assert ReviewAids.place(spot + [label_id: 9], names) == 'Label 9 · 300 added, 0 removed · row 118, column 92'
    // Rows and columns become y and x; bounds are inclusive.
    assert ReviewAids.area(spot) == [x: 80d, y: 110d, width: 20d, height: 20d]
    assert ReviewAids.area([position: [118, 92]]) == [x: 92d, y: 118d, width: 1d, height: 1d]
    // The places that the list has no room for: one of them is counted as one.
    assert ReviewAids.omitted(1L) == '1 smaller changed place is not listed.'
    assert ReviewAids.omitted(4L) == '4 smaller changed places are not listed.'

    // Structures and model masks are named as the web page names them.
    assert ReviewAids.structure([name: 'Nuclei', state: 'present', count: 15234]) == 'Nuclei · Present · 15234 pixels'
    assert ReviewAids.structure([name: 'Stroma', state: 'absent', count: 0]) == 'Stroma · Confirmed absent'
    assert ReviewAids.structure([name: 'Lumen', state: 'uninspected', count: 40]) == 'Lumen · Uninspected · 40 pixels'
    assert ReviewAids.structure([name: 'Gland', state: 'uncertain', count: 0]) == 'Gland · Uncertain'
    assert ReviewAids.structure([name: 'Lumen', state: 'present', count: 1]) == 'Lumen · Present · 1 pixel'
    assert ReviewAids.maskName([origin: true, models: [[id: 'm1', name: 'Fixture model']]]) == 'Started from Fixture model'
    assert ReviewAids.maskName([models: [[name: 'U-Net v3'], [name: 'B']], created_at: '2026-12-22T10:15:42.123456+00:00']) == 'Prediction of U-Net v3, B · 2026-12-22 10:15'
    assert ReviewAids.pin([author: 'alice', label_id: 1, message: 'Check the lower pole.', help_requested: false, current: true], names) == 'alice · Nuclei · Check the lower pole.'
    assert ReviewAids.pin([author: 'bob', label_id: null, message: 'Is this debris?', help_requested: true, current: false], names) ==
        'Help requested · bob · Is this debris? · on an earlier revision'

    // The coverage answers are the form's: one field per answer, and at least one structure confirmed.
    // They are a reviewer's, so what is sent always accepts the annotation and names the decision last seen.
    def chosen = [3: 'Uncertain', 1: 'Present', 2: 'Confirmed absent', 4: '', 5: 'Present']
    assert ReviewAids.answers(chosen) == [present: [1, 5], absent: [2], uncertain: [3]]
    assert ReviewAids.inspection(3L, ReviewAids.answers(chosen), 'd7', 'Fine.', null) ==
        [base_revision: 3L, present: [1, 5], absent: [2], uncertain: [3], accept: true, decision_id: 'd7', comment: 'Fine.']
    assert ReviewAids.inspection(3L, ReviewAids.answers([1: 'Present']), null, null, 'p9').proposal_id == 'p9'
    def accepted = ReviewAids.inspection(3L, ReviewAids.answers([2: 'Confirmed absent']), null, null, null)
    assert accepted == [base_revision: 3L, present: [], absent: [2], uncertain: [], accept: true, decision_id: null, comment: '']
    // "No decision yet" reaches the server as null, so a colleague's decision is never overwritten unseen.
    assert ReviewDecisions.json.toJson(accepted).contains('"decision_id":null')
    assert refused(ReviewAids.CHOOSE) { ReviewAids.inspection(3L, ReviewAids.answers([1: 'Uncertain', 2: '']), null, null, null) }
    assert refused(ReviewAids.CHOOSE) { ReviewAids.inspection(3L, ReviewAids.answers([:]), 'd7', null, null) }
    assert ReviewAids.ascii('{"comment":"Größe 核"}') == '{"comment":"Gr\\u00f6\\u00dfe \\u6838"}'

    // A comparison is drawn from shapes with the structure's color: they are not objects of an image.
    def labels = [[id: 0, name: 'Background', color: '#000000'], [id: 1, name: 'Nuclei', color: '#00ff00'], [id: 2, name: 'Stroma']]
    byte[] mask = new byte[12 * 8]
    for (int y = 2; y < 5; y++) for (int x = 3; x < 9; x++) mask[y * 12 + x] = (byte)1
    mask[7 * 12 + 11] = (byte)2
    def whole = ReviewOverlay.outlines(mask, 12, 8, null, labels)
    assert whole.size() == 2 && whole.every { it.shape instanceof Shape && !(it.shape instanceof PathObject) && it.keySet() == ['name', 'color', 'shape'] as Set }
    def nuclei = whole.find { it.name == 'Nuclei' }, stroma = whole.find { it.name == 'Stroma' }
    assert nuclei.color == new Color(0, 255, 0) && stroma.color == ReviewOverlay.NEUTRAL
    assert [nuclei.shape.bounds2D.x, nuclei.shape.bounds2D.y, nuclei.shape.bounds2D.width, nuclei.shape.bounds2D.height] == [3d, 2d, 6d, 3d]
    // A region's label map holds the region's own pixels and is drawn at the region's place.
    def placed = ReviewOverlay.outlines(mask, 0, 0, [x: 90000, y: 70000, width: 12, height: 8], labels).find { it.name == 'Nuclei' }
    assert [placed.shape.bounds2D.x, placed.shape.bounds2D.y, placed.shape.bounds2D.width, placed.shape.bounds2D.height] == [90003d, 70002d, 6d, 3d]
    assert refused('Mask dimensions differ from the sample.') { ReviewOverlay.outlines(mask, 12, 9, null, labels) }
    assert ReviewOverlay.DASHES.keySet() == ['earlier', 'model'] as Set
    println 'QUPATH_REVIEW_AIDS_OK'
    System.exit(0)
} catch (Throwable error) {
    // A failed assertion would otherwise leave QuPath waiting instead of ending the run.
    error.printStackTrace(); System.exit(1)
}
