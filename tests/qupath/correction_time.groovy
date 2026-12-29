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

// Run with an installed, current extension: QuPath script tests/qupath/correction_time.groovy
import javafx.scene.input.KeyEvent
import javafx.scene.input.MouseEvent
import javafx.scene.input.RotateEvent
import javafx.scene.input.ScrollEvent
import javafx.scene.input.ZoomEvent
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.ROIs
import org.monailabel.qupath.Backend
import org.monailabel.qupath.CorrectionTime
import org.monailabel.qupath.HttpFailure

try {
    // The clock is given its time, so nothing here waits for it.
    long at = 5000000L
    def after = { long milliseconds -> at += milliseconds }
    def clock = new CorrectionTime({ at })
    assert CorrectionTime.IDLE == 30000L && clock.idle == CorrectionTime.IDLE

    // Before the person does anything no time counts, however long the sample is open.
    after(90000)
    assert clock.seconds() == 0 && clock.edits == 0 && clock.report() == [active_seconds: 0L, edits: 0L]
    // The time between two inputs counts, in whole seconds.
    clock.input(); after(4000); clock.input(); after(2900)
    assert clock.seconds() == 6
    // After the latest input the cut-off counts, and no more: at it, just past it, and long past it.
    after(27100); assert clock.seconds() == 34
    after(1); assert clock.seconds() == 34
    after(600000); assert clock.seconds() == 34
    // Coming back counts from then on. The time away is not made up.
    clock.input(); assert clock.seconds() == 34
    after(1500); clock.input(); after(500); assert clock.seconds() == 36
    // A shorter cut-off, as the desktop check sets it.
    long shortened = 0L
    def brief = new CorrectionTime({ shortened }, 2000L)
    brief.input(); shortened += 9000; brief.input(); shortened += 1000
    assert brief.seconds() == 3

    // A report is in whole numbers and changes nothing: a submission that is refused keeps the clock and the count.
    assert clock.report() == [active_seconds: 36L, edits: 0L]
    assert clock.report().values().every { it instanceof Long }
    after(3000); clock.input()
    assert clock.report() == [active_seconds: 39L, edits: 0L]
    // Once the server saved the mask both start again. What the person did after the report is kept for the next one.
    after(2000); clock.input()
    clock.submitted()
    assert clock.seconds() == 2 && clock.report() == [active_seconds: 2L, edits: 0L]
    clock.submitted(); assert clock.seconds() == 0
    // Without a report nothing is taken away, also when it is said twice.
    after(5000); clock.input(); clock.submitted(); clock.submitted()
    assert clock.seconds() == 5

    // Another sample starts at zero, and time does not run on from the sample before it.
    clock.begin()
    assert clock.kept() == [0L, 0L]
    after(20000); assert clock.seconds() == 0
    // A draft keeps both numbers, and a reopened draft goes on from them.
    clock.begin([125L, 7L])
    assert clock.kept() == [125L, 7L] && clock.edits == 7
    clock.input(); after(3000)
    assert clock.kept() == [128L, 7L] && clock.kept().every { it instanceof Long }
    // A report made for the sample that was left takes nothing from the one that is open.
    clock.report(); clock.begin([10L, 2L]); clock.submitted()
    assert clock.kept() == [10L, 2L]
    // What a draft does not hold as two counts is not used.
    [null, 'ten', 7L, [], [5L], [5L, 2L, 1L], [-1L, 2L], [5L, -2L], [5L, 'two'], [a: 5L, b: 2L]].each {
        clock.begin([9L, 9L]); clock.begin(it)
        assert clock.kept() == [0L, 0L] : it
    }

    // Both numbers stay within what the server accepts, from a draft and in a report.
    assert CorrectionTime.MOST_SECONDS == 604800L && CorrectionTime.MOST_EDITS == 1000000L
    clock.begin([Long.MAX_VALUE, Long.MAX_VALUE])
    assert clock.kept() == [604800L, 1000000L]
    def lasting = new CorrectionTime({ at }, Long.MAX_VALUE.intdiv(4L))
    lasting.begin([0L, 1000000L]); lasting.input(); after(700000L * 1000L)
    def plane = ImagePlane.getDefaultPlane()
    def area = { double x, String name -> PathObjects.createAnnotationObject(ROIs.createRectangleROI(x, 10, 20, 20, plane), name ? PathClass.fromString(name) : null) }
    lasting.look([area(0, 'Nuclei')], true)
    assert lasting.seconds() == 700000 && lasting.edits == 1000001
    assert lasting.report() == [active_seconds: 604800L, edits: 1000000L]
    // The whole of what was reported is over once it is saved, not only what the server could take.
    lasting.submitted()
    assert lasting.kept() == [0L, 0L]
    // The clock the panel uses goes forward in milliseconds.
    def real = new CorrectionTime()
    long started = real.now() as long
    Thread.sleep(60)
    assert (real.now() as long) - started in 50L..5000L

    // Edits. What is on screen when a sample opens is where counting starts.
    def nuclei = area(0, 'Nuclei'), stroma = area(40, 'Stroma'), box = area(80, null)
    def line = PathObjects.createAnnotationObject(ROIs.createLineROI(0, 0, 30, 30, plane), PathClass.fromString('Nuclei'))
    def edits = new CorrectionTime({ at })
    edits.look([nuclei, stroma], false)
    assert edits.edits == 0
    // Looking again, in another order, is no edit; nor is a name.
    edits.look([stroma, nuclei], true); nuclei.setName('First')
    edits.look([nuclei, stroma], true)
    assert edits.edits == 0
    // A selection box has no class and a line no area: neither is a label.
    edits.look([nuclei, stroma, box, line], true)
    assert edits.edits == 0
    // An object that is moved or reshaped has another shape.
    nuclei.setROI(ROIs.createRectangleROI(5, 12, 20, 20, plane))
    edits.look([nuclei, stroma, box, line], true)
    assert edits.edits == 1
    edits.look([nuclei, stroma, box, line], true)
    assert edits.edits == 1
    // A class given to a box makes it a label, and another cell type is a change as well.
    box.setPathClass(PathClass.fromString('Stroma'))
    edits.look([nuclei, stroma, box, line], true)
    assert edits.edits == 2
    stroma.setPathClass(PathClass.fromString('Stroma: Fibroblast'))
    edits.look([nuclei, stroma, box, line], true)
    assert edits.edits == 3
    // An object created, and one deleted.
    def added = area(120, 'Nuclei')
    edits.look([nuclei, stroma, box, line, added], true)
    assert edits.edits == 4
    edits.look([nuclei, box, line, added], true)
    assert edits.edits == 5
    // One for another in the same place, as an undo puts it back.
    edits.look([nuclei, box, line, PathObjects.createAnnotationObject(added.ROI, added.pathClass)], true)
    assert edits.edits == 6
    // One action is one edit, however much it changes.
    nuclei.setROI(ROIs.createRectangleROI(7, 12, 20, 20, plane)); box.setPathClass(PathClass.fromString('Nuclei'))
    edits.look([nuclei, box, area(160, 'Stroma'), area(200, 'Stroma')], true)
    assert edits.edits == 7
    // What is loaded from the server is seen and not counted, and counting goes on from it.
    def loaded = [area(0, 'Nuclei')]
    edits.look(loaded, false)
    assert edits.edits == 7
    edits.look(loaded, true)
    assert edits.edits == 7
    edits.look([], true)
    assert edits.edits == 8
    assert edits.report() == [active_seconds: 0L, edits: 8L]

    // Input is a pressed button or key, a drag, the wheel or a gesture. A pointer that only moves is none.
    assert CorrectionTime.INPUT == [MouseEvent.MOUSE_PRESSED, MouseEvent.MOUSE_DRAGGED, MouseEvent.MOUSE_RELEASED, ScrollEvent.SCROLL,
        ZoomEvent.ZOOM, RotateEvent.ROTATE, KeyEvent.KEY_PRESSED] as Set
    [MouseEvent.MOUSE_MOVED, MouseEvent.MOUSE_ENTERED, MouseEvent.MOUSE_EXITED, MouseEvent.MOUSE_ENTERED_TARGET, MouseEvent.MOUSE_EXITED_TARGET,
     MouseEvent.ANY, KeyEvent.KEY_RELEASED, KeyEvent.KEY_TYPED].each { assert !CorrectionTime.INPUT.contains(it) }

    // Each request that saves the mask of a whole image carries both numbers where the server reads them.
    def numbers = [active_seconds: 75L, edits: 6L]
    // An annotation submitted, also by Submit and next: in its address.
    def submit = '/api/assets/s1/review-mask?base_revision=3&covered_labels=0&covered_labels=1&proposal_id=p1'
    def kept = ['Content-Type': 'multipart/form-data; boundary=b']
    assert Backend.placed(submit, kept, numbers) == [submit + '&active_seconds=75&edits=6', kept]
    assert Backend.placed('/api/assets/s1/review-mask', [:], numbers) == ['/api/assets/s1/review-mask?active_seconds=75&edits=6', [:]]
    // A review with corrections, also by Good and next: in the header that names the decision the reviewer saw, which stays as it was written.
    def review = '{"base_revision":3,"covered_labels":[0,1],"comment":"Gr\\u00fcn \\u003e 5 {}","decision_id":null}'
    def complete = Backend.placed('/api/assets/s1/review-complete', kept + ['X-MONAILABEL-REVIEW': review], numbers)
    assert complete[0] == '/api/assets/s1/review-complete'
    assert complete[1] == kept + ['X-MONAILABEL-REVIEW': review[0..-2] + ',"active_seconds":75,"edits":6}']
    def read = Backend.json.fromJson((String)complete[1]['X-MONAILABEL-REVIEW'], Map)
    assert read == [base_revision: 3L, covered_labels: [0L, 1L], comment: 'Grün > 5 {}', decision_id: null, active_seconds: 75L, edits: 6L]
    assert read.containsKey('decision_id') && complete[1]['X-MONAILABEL-REVIEW'].every { ((int)it.charAt(0)) < 128 }
    // A submission with coverage answers, and a reviewer's: in the header of those answers.
    def answers = '{"base_revision":3,"present":[1],"absent":[2],"uncertain":[],"accept":true,"decision_id":"d1","comment":""}'
    def coverage = Backend.placed('/api/assets/s1/inspections', ['X-Edit': answers], numbers)
    assert coverage == ['/api/assets/s1/inspections', ['X-Edit': answers[0..-2] + ',"active_seconds":75,"edits":6}']]
    // A header that says nothing else, or is not there, says the two numbers.
    assert Backend.placed('/api/assets/s1/inspections', ['X-Edit': '{}'], numbers)[1] == ['X-Edit': '{"active_seconds":75,"edits":6}']
    assert Backend.placed('/api/assets/s1/review-complete?x=1', [:], numbers) ==
        ['/api/assets/s1/review-complete?x=1', ['X-MONAILABEL-REVIEW': '{"active_seconds":75,"edits":6}']]
    // A submission by region, a region of a slide and a request that saves no mask state neither.
    ['/api/assets/s1/region-submissions', '/api/assets/s1/slide/region-submissions', '/api/review-units/u1/review-complete',
     '/api/annotations/a1/decision', '/api/assets/s1/review', '/api/assets/s1/review-mask/more', '/api/projects/p1/assets/s1/review-mask',
     '/api/assets/s1/drafts/d1/discard-draft?mode=annotation'].each { path ->
        def headers = ['X-Edit': answers, 'X-MONAILABEL-REVIEW': review]
        assert Backend.placed(path, headers, numbers) == [path, headers] : path
    }

    // A saved mask goes with the report of the clock, which starts again once the server has it.
    def working = new CorrectionTime({ at })
    working.input(); after(12000); working.look([area(0, 'Nuclei')], true)
    def sent = []
    def saving = { String path, Map headers -> sent << [path, headers, working.kept()]; [revision: 4] }
    assert Backend.timed(working, '/api/assets/s1/review-mask?base_revision=3', kept, saving) == [revision: 4]
    // The numbers were still the clock's while the request was on its way.
    assert sent == [['/api/assets/s1/review-mask?base_revision=3&active_seconds=12&edits=1', kept, [12L, 1L]]]
    assert working.kept() == [0L, 0L]
    // A second submission of the same sample reports only what came since.
    working.input(); after(3000)
    Backend.timed(working, '/api/assets/s1/review-complete', ['X-MONAILABEL-REVIEW': review], saving)
    assert sent[1][1] == ['X-MONAILABEL-REVIEW': review[0..-2] + ',"active_seconds":3,"edits":0}']
    assert working.kept() == [0L, 0L]
    // A refusal reaches the panel as it is and keeps both numbers for the next attempt.
    working.input(); after(8000); working.look([], true)
    def refusal = new HttpFailure('The annotation changed. Reload before applying.', 409)
    def thrown = null
    try { Backend.timed(working, '/api/assets/s1/inspections', ['X-Edit': answers]) { String path, Map headers -> throw refusal } }
    catch (HttpFailure failure) { thrown = failure }
    assert thrown.is(refusal) && working.kept() == [8L, 1L]
    working.input(); after(2000)
    Backend.timed(working, '/api/assets/s1/inspections', ['X-Edit': answers], saving)
    assert sent[2][1] == ['X-Edit': answers[0..-2] + ',"active_seconds":10,"edits":1}'] && working.kept() == [0L, 0L]
    // A submission by region states nothing, and is a submission: the clock starts again after it.
    working.input(); after(6000)
    Backend.timed(working, '/api/assets/s1/region-submissions', kept, saving)
    assert sent[3] == ['/api/assets/s1/region-submissions', kept, [6L, 0L]] && working.kept() == [0L, 0L]

    // A reopened draft brings the proposal its mask began as. A submission names it only while the server
    // still takes it for the sample and the revision the mask is based on.
    def pending = [id: 'p1', asset_id: 's1', status: 'pending', base_revision: 3L]
    def asked = []
    def server = { found -> return { String id -> asked << id; if (found instanceof Throwable) throw found; found } }
    assert Backend.standing('p1', 's1', 3L, server(pending)) == 'p1' && asked == ['p1']
    assert Backend.stands(pending, 's1', 3L) && Backend.stands(pending + [base_revision: 3], 's1', 3L)
    // A mask that began as no proposal asks nothing.
    [null, ''].each { assert Backend.standing(it, 's1', 3L, server(pending)) == null }
    assert asked == ['p1']
    // It was decided, made for comparison only, for another sample, or for a revision that is gone.
    [[status: 'accepted'], [status: 'rejected'], [status: 'comparison'], [asset_id: 's2'], [base_revision: 2L], [base_revision: 4L],
     [base_revision: null], [base_revision: '3']].each {
        assert Backend.standing('p1', 's1', 3L, server(pending + it)) == null : it
        assert !Backend.stands(pending + it, 's1', 3L) : it
    }
    // It is gone, or it is another person's preview of a refinement.
    [new HttpFailure('Proposal not found.', 404), new HttpFailure('This refinement preview is private.', 403)].each {
        assert Backend.standing('p1', 's1', 3L, server(it)) == null : it.message
    }
    // An answer that is no proposal names none.
    [null, 'p1', [], [:], [id: 'p1']].each { assert Backend.standing('p1', 's1', 3L, server(it)) == null : it }
    // What could not be asked about is not sent either way: the person submits again.
    [new HttpFailure('The server is starting.', 503), new HttpFailure('Sign in again.', 401), new IOException('Connection reset')].each { trouble ->
        def caught = null
        try { Backend.standing('p1', 's1', 3L, server(trouble)) } catch (IOException failure) { caught = failure }
        assert caught.is(trouble) : trouble.message
    }
    assert asked.size() == 1 + 8 + 2 + 5 + 3

    println 'QUPATH_CORRECTION_TIME_OK'
    System.exit(0)
} catch (Throwable error) {
    // A failed assertion would otherwise leave QuPath waiting instead of ending the run.
    error.printStackTrace(); System.exit(1)
}
