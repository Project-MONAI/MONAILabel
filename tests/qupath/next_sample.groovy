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

// Run with an installed, current extension: QuPath script tests/qupath/next_sample.groovy
import org.monailabel.qupath.NextSample
import org.monailabel.qupath.SlideRegions

try {
    // The question names this viewer, the mode's queue, the open sample and the region under review.
    assert NextSample.path('p1', false, 'a1', null) == '/api/projects/p1/next-sample?viewer=qupath&mode=annotation&current=a1'
    assert NextSample.path('p1', true, 'a1', 'u 1') == '/api/projects/p1/next-sample?viewer=qupath&mode=review&current=a1&current_unit=u+1'
    assert NextSample.path('p1', true, null, 'u1') == '/api/projects/p1/next-sample?viewer=qupath&mode=review'

    def item = { Map changes = [:] -> [asset_id: 'a2', kind: 'image2d', name: 'b.png', revision: 1, task: 'annotate', unit: null, open: null] + changes }
    def region = { Map changes = [:] -> [id: 'u1', name: 'Region 1', revision: 2,
        scope: [kind: 'region', region: [x: 10, y: 20, width: 30, height: 40]]] + changes }

    // Nothing waits: the server's sentence is shown as it is.
    assert NextSample.plan([next: null, message: 'No more samples are waiting for you in this project.', remaining: 0], false, 'a1') ==
        [message: 'No more samples are waiting for you in this project.']
    assert NextSample.plan([next: null], true, 'a1') == [message: NextSample.NOTHING]
    assert NextSample.NOTHING == 'No more samples are waiting for you in this project.'

    // Another sample is opened; another region of the open sample is jumped to.
    def other = NextSample.plan([next: item(), remaining: 3], false, 'a1')
    assert other.item.asset_id == 'a2' && other.unit == null && !other.jump && other.remaining == 3L
    assert NextSample.announce(other) == 'Opening the next sample: b.png. 3 more waiting.'
    def part = NextSample.plan([next: item(task: 'review', unit: region()), remaining: 0], true, 'a1')
    assert part.unit.id == 'u1' && !part.jump
    assert NextSample.announce(part) == 'Opening the next sample: b.png · Region 1.'
    def here = NextSample.plan([next: item(asset_id: 'a1', task: 'review', unit: region()), remaining: 1], true, 'a1')
    assert here.jump && NextSample.announce(here) == 'Next region of this sample: Region 1. 1 more waiting.'

    // An answer this viewer cannot follow is refused instead of being tried.
    def refused = { Map answer, boolean review ->
        try { NextSample.plan(answer, review, 'a1'); return false }
        catch (IllegalStateException error) { return error.message == NextSample.UNUSABLE }
    }
    assert refused([next: item(kind: 'volume')], false)
    assert refused([next: item(kind: 'video')], false)
    assert refused([next: item(open: [url: '/ohif/viewer'])], false)
    assert refused([next: item(asset_id: null)], false) && refused([next: item(asset_id: '')], false) && refused([next: item(name: null)], false)
    // The other mode's work is not taken up from this session.
    assert refused([next: item(task: 'review')], false) && refused([next: item()], true)
    // A region is offered for review only, and needs its place and its revision.
    assert refused([next: item(unit: region())], false)
    assert refused([next: item(task: 'review', unit: region(revision: null))], true)
    assert refused([next: item(task: 'review', unit: region(scope: [kind: 'frames', start: 0, stop: 4]))], true)
    assert refused([next: item(task: 'review', unit: region(scope: [kind: 'region', region: [x: 1, y: 2, width: 3]]))], true)
    assert refused([next: item(task: 'review', unit: 'u1')], true)
    // The open sample itself is never "next" as a whole.
    assert refused([next: item(asset_id: 'a1')], false) && refused([next: item(asset_id: 'a1', task: 'review')], true)

    // Leaving a sample: nothing to save, saved, or given up by the person alone.
    int saves = 0
    List asked = []
    def save = { Map outcome -> return { saves++; outcome } }
    assert NextSample.mayLeave(false, save([saved: false, message: 'never called']), { asked << it; false })
    assert saves == 0 && asked == []
    assert NextSample.mayLeave(true, save([saved: true, message: 'QuPath draft saved.']), { asked << it; false })
    assert saves == 1 && asked == []
    assert !NextSample.mayLeave(true, save([saved: false, message: 'The draft was not replaced.']), { asked << it; false })
    assert saves == 2 && asked == ['The draft was not replaced.']
    assert NextSample.mayLeave(true, save([saved: false, message: 'The draft was not replaced.']), { asked << it; true })
    assert saves == 3 && asked.size() == 2
    assert NextSample.UNSAVED.contains('discards them')

    // The region to show is fetched first, since one load takes a limited number of regions.
    def units = [[id: 'u1'], [id: 'u2'], [id: 'u3']]
    assert SlideRegions.first(units, 'u3')*.id == ['u3', 'u1', 'u2']
    assert SlideRegions.first(units, null)*.id == ['u1', 'u2', 'u3'] && SlideRegions.first(units, 'gone')*.id == ['u1', 'u2', 'u3']
    assert units*.id == ['u1', 'u2', 'u3']
    println 'QUPATH_NEXT_SAMPLE_OK'
    System.exit(0)
} catch (Throwable error) {
    // A failed assertion would otherwise leave QuPath waiting instead of ending the run.
    error.printStackTrace(); System.exit(1)
}
