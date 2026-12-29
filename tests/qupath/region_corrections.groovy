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

// Run with an installed, current extension: QuPath script tests/qupath/region_corrections.groovy
import org.monailabel.qupath.Backend
import org.monailabel.qupath.DecisionChanged
import org.monailabel.qupath.HttpFailure
import org.monailabel.qupath.RegionCorrections
import org.monailabel.qupath.SlideRegions

def labels = [[id: 0, name: 'Background'], [id: 1, name: 'Nuclei'], [id: 2, name: 'Stroma']]
def scope = [x: 90000, y: 70000, width: 4, height: 2]
String region = SlideRegions.key(scope)
byte[] mask = [0, 1, 1, 0, 2, 2, 0, 0] as byte[]
def unit = { long revision, String annotation = 'a' + revision ->
    [id: 'u1', asset_id: 's1', name: 'Region 1', revision: revision, annotation_id: annotation, scope: [kind: 'region', region: scope]]
}
def decision = { id, annotation, verdict, comment = '' -> [id: id, annotation_id: annotation, verdict: verdict, comment: comment] }

// A server that holds the review units and decisions of one project and answers one correction.
def reads = [], sent = []
def server = { List units, List decisions, Closure answer ->
    new Expando(
        request: { String path -> reads << path; path.endsWith('/review-units') ? units : decisions },
        correctSlideRegion: { String id, Map metadata, byte[] pixels -> sent << [unit: id, metadata: metadata, mask: pixels]; answer() })
}
def correct = { backend, long shown, Map seen = [:], String comment = '', Closure noticed = null ->
    RegionCorrections.send(backend, 'p1', 's1', region, shown, labels, comment, seen, mask, noticed)
}
def refused = { Closure work ->
    try { work(); return null } catch (Exception error) { return error }
}

// The request names the revision shown and the decision its reviewer last saw.
assert RegionCorrections.metadata(3L, labels, 'Edge trimmed', decision('d2', 'a3', 'changes_requested')) ==
    [base_revision: 3L, covered_labels: [0, 1, 2], comment: 'Edge trimmed', decision_id: 'd2']
assert Backend.json.toJson(RegionCorrections.metadata(3L, labels, null, null)) == '{"base_revision":3,"covered_labels":[0,1,2],"comment":""}'

// A corrected region: its label map and nothing else is sent once, for the revision shown.
def review = [annotation: [id: 'a2', unit_id: 'u1', revision: 2L, source_revision: 5L, corrects: 'a1'], decision: decision('d1', 'a2', 'accepted')]
def result = correct(server([unit(1)], [], { review }), 1L, [:], 'Edge trimmed')
assert result.unit.id == 'u1' && result.review.is(review)
assert sent.size() == 1 && sent[0].unit == 'u1' && sent[0].mask.is(mask)
assert sent[0].metadata == [base_revision: 1L, covered_labels: [0, 1, 2], comment: 'Edge trimmed', decision_id: null]
assert reads == ['/api/projects/p1/review-units']
assert RegionCorrections.saved(result.unit, review, 1L) == 'Review saved: Good with corrections · Region 1 · revision 2 corrects revision 1.'
// With nothing changed the server records Good on the revision that was reviewed.
def unchanged = [annotation: [id: 'a1', unit_id: 'u1', revision: 1L, source_revision: 4L, corrects: null], decision: decision('d1', 'a1', 'accepted')]
assert RegionCorrections.saved(unit(1), unchanged, 1L) == 'Review saved: Good · Region 1 · revision 1. Nothing in it was changed.'

// A region that was revised meanwhile, or is no longer submitted, is refused before anything is sent.
sent.clear()
def stale = refused { correct(server([unit(2)], [], { review }), 1L) }
assert stale instanceof IllegalStateException && stale.message == RegionCorrections.CHANGED
def gone = refused { correct(server([unit(1) + [asset_id: 's2']], [], { review }), 1L) }
assert gone instanceof IllegalStateException && gone.message == RegionCorrections.CHANGED
def moved = refused { correct(server([unit(1) + [scope: [kind: 'region', region: scope + [x: 90001]]]], [], { review }), 1L) }
assert moved instanceof IllegalStateException && moved.message == RegionCorrections.CHANGED
assert sent.empty
assert RegionCorrections.CHANGED.contains('They stay on screen') && RegionCorrections.CHANGED.contains('Load submitted regions')

// A colleague's newer decision is reported to the reviewer. The correction is not sent again.
def seen = decision('d1', 'a1', 'changes_requested', 'Missed nuclei')
def newer = decision('d2', 'a1', 'accepted')
def told = []
def changed = refused {
    correct(server([unit(1)], [seen, newer], { throw new HttpFailure('The review decision changed. Refresh before reviewing.', 409) }),
        1L, [u1: seen], '') { String id, Map latest -> told << [id, latest.id] }
}
assert changed instanceof DecisionChanged && changed.decision.id == 'd2'
assert sent.size() == 1 && sent[0].metadata.decision_id == 'd1' && told == [['u1', 'd2']]

// A revision that arrived after the region was looked up: the server's conflict says the same.
sent.clear()
def raced = refused { correct(server([unit(1)], [seen], { throw new HttpFailure('This review item changed. Reopen its current revision.', 409) }), 1L, [u1: seen]) }
assert raced instanceof IllegalStateException && raced.message == RegionCorrections.CHANGED && sent.size() == 1

// Any other refusal keeps the server's own sentence.
def forbidden = refused { correct(server([unit(1)], [], { throw new HttpFailure('Review access is required.', 403) }), 1L) }
assert forbidden instanceof HttpFailure && forbidden.status == 403 && forbidden.message == 'Review access is required.'

// Good and Needs changes stay about the submitted labels; edited ones are accepted on purpose.
assert RegionCorrections.EDITED.contains('Good with corrections') && RegionCorrections.EDITED.contains('undo your changes')

println 'REGION_CORRECTIONS_OK'
