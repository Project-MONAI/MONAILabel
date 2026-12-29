# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The managed CVAT editor in a real browser.

Its start-up steps, its keyboard shortcuts, going on to the next sample, and what a
reviewer compares a submitted revision with.
"""

import re
import subprocess
import time
from unittest.mock import patch

import pytest
import test_cvat_managed
from test_video_cvat import (
    create_project,
    draw_rectangle,
    expect,
    frame,
    import_video,
    login_workspace,
    open_editor,
)

pytestmark = pytest.mark.video_e2e
# This module's own server and CVAT stack: the first test watches CVAT start.
video_stack = test_cvat_managed.video_stack

REVIEW_READS = re.compile(
    r"/api/(projects/[^/]+/(decisions|review-units)|"
    r"videos/[^/]+/(changes|model-proposals|coverage|pins))\b"
)


def review_reads(context):
    """What the editor pages of this browser ask the server for their review section and aids."""
    asked = []
    context.on(
        "request",
        lambda r: (
            asked.append(r.url.split("/api/")[-1])
            if REVIEW_READS.search(r.url) and "/cvat/editor/" in r.frame.url
            else None
        ),
    )
    return asked


STEPS = """() => [...document.querySelectorAll('[data-viewer-steps] li')].map((item) => [
    item.textContent,
    item.getAttribute('aria-current'),
    getComputedStyle(item, '::before').content,
])"""
WAITING = r"Waiting for CVAT to prepare its database and start \(\d+ s\)\."


def test_the_waiting_tab_and_the_editor_name_each_step_of_the_start(
    video_stack, browser_session, video_http, synthetic_clip
):
    from playwright.sync_api import Error

    stack = video_stack
    context, _ = browser_session
    page = context.new_page()
    login_workspace(page, stack)
    project = create_project(page, "Start-up steps", labels=("Grasper",))
    import_video(page, stack, project, synthetic_clip)
    assert not stack.app.state.services.video_editors.client, "CVAT must not be running yet"
    with page.expect_popup() as opened:
        page.get_by_role("button", name="CVAT", exact=True).click()
    tab = opened.value
    lists, editor = [], []
    deadline = time.monotonic() + 420
    while not editor or not editor[-1].startswith("Frame "):
        assert time.monotonic() < deadline, (lists[-1:], editor)
        try:
            if "/cvat/editor/" in tab.url:
                text = tab.locator("#selection").inner_text(timeout=1000)
                if text and text not in editor[-1:]:
                    editor.append(text)
            elif (steps := tab.evaluate(STEPS)) and steps not in lists[-1:]:
                lists.append(steps)
        except Error:
            # The tab is between the loading page and the editor.
            pass
        page.wait_for_timeout(40)

    texts = [text for steps in lists for text, _, _ in steps]
    assert "Starting CVAT's services." in texts
    assert any(re.fullmatch(WAITING, text) for text in texts), texts
    for steps in lists:
        # Finished steps are ticked, the last one is marked as running.
        assert [mark for _, _, mark in steps] == ['"✓ "'] * (len(steps) - 1) + ['"▸ "']
        assert [current for _, current, _ in steps] == [None] * (len(steps) - 1) + ["step"]
        # A counter changes its step in place: the list does not grow by one line a second.
        assert sum(bool(re.fullmatch(WAITING, text)) for text, _, _ in steps) <= 1
        assert len(steps) <= 16
    # The list only grows: a finished step stays where it was.
    for earlier, later in zip(lists, lists[1:], strict=False):
        assert [text for text, _, _ in later[: len(earlier) - 1]] == [
            text for text, _, _ in earlier[:-1]
        ]
    # Nothing of the server is shown: no path, port, account, image name or Docker output.
    manager = stack.app.state.services.video_editors.manager
    private = (
        str(stack.root),
        manager.project,
        str(manager.url).rsplit(":", 1)[-1],
        stack.password,
        "monailabel_service",
        "docker",
        "sha256",
        "cvat/",
        "/",
    )
    assert not [text for text in texts if any(secret in text for secret in private)]
    # The editor page then says what it is still loading, until CVAT shows the frame.
    assert "CVAT is loading the video and its tracks…" in editor, editor
    assert editor[-1] == "Frame 0 of 5 · No tool selected"
    assert set(editor[:-1]) <= {
        "Reading the editor session…",
        "Checking that CVAT is running…",
        "Loading CVAT's interface…",
        "CVAT is loading the video and its tracks…",
    }
    tab.screenshot(path=stack.artifacts / "startup-editor.png")


def test_shortcuts_work_with_the_keyboard_inside_cvat(
    video_stack, browser_session, video_http, synthetic_clip
):
    stack = video_stack
    context, errors = browser_session
    page = context.new_page()
    login_workspace(page, stack)
    project = create_project(page, "Keyboard shortcuts", labels=("Grasper", "Scissors"))
    video = import_video(page, stack, project, synthetic_clip)
    asked = review_reads(context)
    opened, page = open_editor(page, video_http, video["id"], keep_page=True)
    native = page.frame_locator("#editor")
    expect(native.locator("#cvat_canvas_background")).to_be_visible(timeout=60000)
    expect(native.locator(".cvat-spinner")).to_have_count(0)
    cvat = page.frames[1]
    status = page.locator("#status")
    # This account manages the project. Its editor was opened to annotate, so it shows
    # nothing of review and reads nothing for it.
    session = video_http.get(f"/api/cvat/editors/{opened['editor_id']}").json()
    assert "manager" in session["roles"] and session["editor"]["mode"] == "annotation"
    section, aids = page.locator("#review"), page.locator("#aids")
    expect(page.locator("#revision")).to_have_text("Revision 0 · annotation")
    expect(page.locator("#annotations-toggle")).to_be_enabled(timeout=30000)
    expect(section).to_be_hidden()
    expect(aids).to_be_hidden()
    assert asked == []
    page.screenshot(path=stack.artifacts / "annotation-mode-before-submission.png")
    posts = []
    page.on(
        "request",
        lambda r: posts.append(r.url.split("/api/")[-1]) if r.method == "POST" else None,
    )

    def keyboard_in_cvat():
        """Click the video: from here on the keys go to CVAT's frame, not to the panel."""
        native.locator("#cvat_canvas_background").click(position={"x": 12, "y": 12}, force=True)
        assert page.evaluate("document.activeElement.id") == "editor"

    # Each control names its chord, and CVAT has no shortcut on any of them.
    titles = page.evaluate(
        "Object.fromEntries([...document.querySelectorAll('[data-shortcut]')]"
        ".map((control) => [control.id, control.title]))"
    )
    assert titles == {
        "annotations-toggle": "Show or hide the annotations drawn on the video (Alt+Shift+M)",
        "target-label": "Target label (Alt+Shift+[ previous, Alt+Shift+] next)",
        "update-frame": "Update the current frame (Alt+Shift+U)",
        "prompt": "Ask about this video (Alt+Shift+P)",
        "submit": "Save the draft and submit it for review (Alt+Shift+S)",
        "next-sample": (
            "Save the draft in CVAT and open the next sample that waits for you (Alt+Shift+N)"
        ),
        "submit-next": (
            "Submit for review, then open the next sample that waits for you (Alt+Shift+Enter)"
        ),
        "accept": "Accept the submitted revision (Alt+Shift+G)",
        "changes": "Request changes to the submitted revision (Alt+Shift+R)",
    }
    sequences = cvat.evaluate("window.monaiVideo.hostShortcuts()")
    assert len(sequences) > 100
    assert not [s for s in sequences if {"alt", "shift"} <= set(s.lower().split("+"))]

    draw_rectangle(cvat, "Grasper", [60, 50, 150, 130])
    shape = (
        "getComputedStyle(document.querySelector('#cvat_canvas_content .cvat_canvas_shape'))"
        ".visibility"
    )
    draft = cvat.evaluate("window.monaiVideo.snapshot()")
    assert cvat.evaluate(shape) == "visible"

    # Show and hide the annotations: the shape is not drawn, the draft is the same.
    keyboard_in_cvat()
    page.keyboard.press("Alt+Shift+KeyM")
    expect(page.get_by_role("button", name="Show annotations")).to_be_visible()
    expect(status).to_have_text("Annotations are hidden on the video. The draft is unchanged.")
    assert cvat.evaluate(shape) == "hidden"
    assert cvat.evaluate("window.monaiVideo.snapshot()") == draft
    page.screenshot(path=stack.artifacts / "shortcut-annotations-hidden.png")
    page.keyboard.press("Alt+Shift+KeyM")
    expect(page.get_by_role("button", name="Hide annotations")).to_be_visible()
    assert cvat.evaluate(shape) == "visible"
    assert cvat.evaluate("window.monaiVideo.snapshot()") == draft
    # A shape drawn while they are hidden would not be seen: the edit shows them again.
    page.keyboard.press("Alt+Shift+KeyM")
    expect(page.get_by_role("button", name="Show annotations")).to_be_visible()
    draw_rectangle(cvat, "Scissors", [170, 150, 260, 200])
    expect(page.get_by_role("button", name="Hide annotations")).to_be_visible()
    expect(status).to_have_text("The draft was edited, so its annotations are shown again.")
    assert cvat.evaluate(shape) == "visible"

    # Next and previous target label, through the project's labels and around.
    target = page.get_by_role("combobox", name="Target label")
    keyboard_in_cvat()
    for key, name in (
        ("BracketRight", "Grasper"),
        ("BracketRight", "Scissors"),
        ("BracketRight", "Grasper"),
        ("BracketLeft", "Scissors"),
    ):
        page.keyboard.press(f"Alt+Shift+{key}")
        expect(target).to_have_value(name)
        expect(status).to_have_text(f"Target label: {name}.")

    # Update is not offered without a model: the chord does nothing.
    keyboard_in_cvat()
    expect(page.get_by_role("button", name="▶ Update frame")).to_be_disabled()
    page.keyboard.press("Alt+Shift+KeyU")
    # CVAT's own keys are still CVAT's: F and D step through the frames.
    page.keyboard.press("f")
    expect(page.locator("#selection")).to_contain_text("Frame 1 of 5")
    page.keyboard.press("d")
    expect(page.locator("#selection")).to_contain_text("Frame 0 of 5")
    assert posts == []

    # Focus the prompt box; what is typed there, capitals and brackets too, stays text.
    page.keyboard.press("Alt+Shift+KeyP")
    prompt = page.get_by_role("textbox", name="Ask about this video")
    expect(prompt).to_be_focused()
    page.keyboard.type("Where is the Grasper? [SUMP]")
    expect(prompt).to_have_value("Where is the Grasper? [SUMP]")
    prompt.fill("")

    # A hidden panel stays away for the view, and comes back for what is reported in it.
    panel = page.get_by_role("complementary", name="MONAI Label Assistant")
    page.get_by_role("button", name="Hide panel").click()
    keyboard_in_cvat()
    page.keyboard.press("Alt+Shift+KeyM")
    expect(page.get_by_role("button", name="Show annotations")).to_be_visible()
    expect(panel).to_be_hidden()
    page.keyboard.press("Alt+Shift+KeyM")
    expect(page.get_by_role("button", name="Hide annotations")).to_be_visible()
    page.keyboard.press("Alt+Shift+KeyP")
    expect(panel).to_be_visible()
    expect(prompt).to_be_focused()

    # A decision cannot be given on a draft: the review section is not offered. It is
    # hidden, not only folded, so its chords do nothing when it is unfolded either.
    section.evaluate("(details) => (details.open = true)")
    keyboard_in_cvat()
    page.keyboard.press("Alt+Shift+KeyG")
    page.keyboard.press("Alt+Shift+KeyR")
    # Submit, with the keyboard still in CVAT.
    page.keyboard.press("Alt+Shift+KeyS")
    expect(status).to_have_text(
        "Tracks submitted for review. Choose Next sample to go on, "
        "or return to the workspace to open the new revision.",
        timeout=30000,
    )
    expect(page.locator("#revision")).to_have_text("Revision 1 · submitted")
    assert posts == [f"videos/{video['id']}/cvat-submit"]
    videos = video_http.get(f"/api/projects/{project}/videos").json()
    assert [clip["revision"] for clip in videos] == [1]

    # After the submission the editor still shows nothing of review: a manager decides
    # on their own submission in review mode, not from here.
    expect(section).to_be_hidden()
    expect(aids).to_be_hidden()
    assert section.evaluate("(details) => details.open")
    keyboard_in_cvat()
    page.keyboard.press("Alt+Shift+KeyG")
    page.keyboard.press("Alt+Shift+KeyR")
    page.keyboard.press("f")
    expect(page.locator("#selection")).to_contain_text("Frame 1 of 5")
    assert len(posts) == 1
    assert video_http.get(f"/api/projects/{project}/decisions").json() == []
    # Nothing was read for the review section or the review aids, and nothing is drawn.
    assert asked == []
    expect(native.locator("g.monailabel-compare")).to_have_count(0)
    # What the status line says is offered: the next sample, and the way back.
    expect(page.get_by_role("button", name="Next sample", exact=True)).to_be_enabled()
    expect(page.get_by_role("link", name="← Workspace")).to_be_visible()
    page.screenshot(path=stack.artifacts / "annotation-mode-after-submission.png")

    # Opened for review, the same video shows both parts and reads for them.
    open_video(page, stack, video_http, video["id"], 1, "review")
    expect(page.locator("#revision")).to_have_text("Revision 1 · review")
    # The panel was hidden in this tab before, and that choice lasts for the session.
    page.get_by_role("button", name="Show panel").click()
    expect(section).to_be_visible()
    expect(aids).to_be_visible()
    assert section.evaluate("(details) => details.open")
    assert aids.evaluate("(details) => details.open")
    expect(page.locator("#changes-summary")).to_have_text(
        "This is the first submitted revision: there is nothing earlier to compare it with."
    )
    expect(page.locator("#pins-summary")).to_have_text("No open pins on this video.")
    assert {re.sub(r"\?.*", "", path).rsplit("/", 1)[-1] for path in asked} == {
        "decisions",
        "review-units",
        "changes",
        "model-proposals",
        "coverage",
        "pins",
    }
    page.screenshot(path=stack.artifacts / "review-mode-same-video.png")
    sent = len(posts)
    # Folded away, the decisions' chords do nothing.
    page.get_by_text("Review submitted revision").click()
    assert not section.evaluate("(details) => details.open")
    keyboard_in_cvat()
    page.keyboard.press("Alt+Shift+KeyG")
    page.keyboard.press("Alt+Shift+KeyR")
    page.keyboard.press("f")
    expect(page.locator("#selection")).to_contain_text("Frame 1 of 5")
    assert len(posts) == sent
    # Unfolded, Good and Needs changes are given from inside CVAT.
    page.get_by_text("Review submitted revision").click()
    page.get_by_label("Review comment (optional)").fill("Reviewed with the keyboard")
    keyboard_in_cvat()
    page.keyboard.press("Alt+Shift+KeyG")
    expect(status).to_have_text("Submitted revision accepted.")
    expect(page.locator("#decision")).to_contain_text("Accepted · Reviewed with the keyboard")
    keyboard_in_cvat()
    page.keyboard.press("Alt+Shift+KeyR")
    expect(status).to_have_text("Changes requested for the submitted revision.")
    assert posts[sent:] == [f"videos/{video['id']}/decision"] * 2
    decisions = video_http.get(f"/api/projects/{project}/decisions").json()
    assert {(d["verdict"], d["revision"]) for d in decisions} == {
        ("accepted", 1),
        ("changes_requested", 1),
    }
    page.screenshot(path=stack.artifacts / "shortcut-decisions.png")
    assert not errors


def clips(stack, count):
    """Short clips that differ from each other, so that one project takes all of them."""
    made = []
    for name, source in (
        ("first-procedure", "testsrc"),
        ("second-procedure", "testsrc2"),
        ("third-procedure", "smptebars"),
    )[:count]:
        clip = stack.root / f"{name}.mp4"
        if not clip.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"{source}=size=320x240:rate=10",
                    "-frames:v",
                    "6",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(clip),
                ],
                check=True,
                capture_output=True,
                timeout=30,
            )
        made.append(clip)
    return made


def loaded(page):
    """The editor page once CVAT shows the video and the panel's buttons act."""
    native = page.frame_locator("#editor")
    expect(native.locator("#cvat_canvas_background")).to_be_visible(timeout=90000)
    expect(native.locator(".cvat-spinner")).to_have_count(0)
    expect(page.locator("#annotations-toggle")).to_be_enabled(timeout=30000)
    return native


def open_video(page, stack, http, video_id, revision, mode, unit=None):
    """Start the editor job the workspace starts, and follow the address it answers."""
    response = http.post(
        f"/api/videos/{video_id}/editor", json={"base_revision": revision, "mode": mode}
    )
    assert response.status_code == 202, response.text
    result = test_cvat_managed.wait_job(http, response.json()["id"])
    page.goto(stack.url + result["url"] + (f"#unit={unit}" if unit else ""))
    return result, loaded(page)


def editor_of(page):
    return page.url.split("/cvat/editor/")[1].split("#")[0]


def cvat_of(page):
    return next(inner for inner in page.frames if "/tasks/" in inner.url)


def keyboard_in_cvat(page):
    """Click the video: from here on the keys go to CVAT's frame, not to the panel."""
    page.frame_locator("#editor").locator("#cvat_canvas_background").click(
        position={"x": 12, "y": 12}, force=True
    )
    assert page.evaluate("document.activeElement.id") == "editor"


def leaves(page, action):
    """Do `action`, wait for the editor of another video, and for it to be ready."""
    before = editor_of(page)
    action()
    page.wait_for_url(lambda url: "/cvat/editor/" in url and before not in url, timeout=120000)
    return loaded(page)


def watch(page):
    """What the page sends to this server besides reading, and any dialog it raises."""
    posts, dialogs = [], []
    page.on(
        "request",
        lambda r: (
            posts.append(r.url.split("/api/")[-1])
            if r.method == "POST" and "/api/" in r.url and "/cvat-api/" not in r.url
            else None
        ),
    )
    page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.accept()))
    return posts, dialogs


def test_submit_and_next_and_next_sample_go_through_the_videos_that_wait(
    video_stack, browser_session, video_http
):
    stack = video_stack
    context, errors = browser_session
    page = context.new_page()
    login_workspace(page, stack)
    project = create_project(page, "Next sample", labels=("Grasper", "Scissors"))
    videos = [import_video(page, stack, project, clip, group=clip.stem) for clip in clips(stack, 3)]
    identifiers = {video["name"]: video["id"] for video in videos}
    status, title = page.locator("#status"), page.locator("#title")

    def revisions():
        listed = video_http.get(f"/api/projects/{project}/videos").json()
        return {video["name"]: video["revision"] for video in listed}

    def draft(editor):
        job = video_http.get(f"/api/cvat/editors/{editor}").json()["editor"]["job_id"]
        return video_http.get(f"/cvat-api/jobs/{job}/annotations").json()["tracks"]

    # The server names the video that waits first; its editor is opened as the workspace does.
    waiting = video_http.get(
        f"/api/projects/{project}/next-sample", params={"viewer": "cvat", "mode": "annotation"}
    ).json()
    # Two more wait behind it.
    assert waiting["remaining"] == 2
    _, native = open_video(page, stack, video_http, waiting["next"]["asset_id"], 0, "annotation")
    posts, dialogs = watch(page)
    first = title.inner_text()
    assert identifiers[first] == waiting["next"]["asset_id"]

    # Submit and next: the tracks are submitted, then this tab opens the next video.
    draw_rectangle(cvat_of(page), "Grasper", [60, 50, 150, 130])
    native = leaves(page, page.get_by_role("button", name="Submit and next", exact=True).click)
    second, second_editor = title.inner_text(), editor_of(page)
    assert second != first
    assert revisions() == {**dict.fromkeys(identifiers, 0), first: 1}

    # Next sample with the keyboard in CVAT: the shape that was only drawn is saved first.
    draw_rectangle(cvat_of(page), "Scissors", [30, 40, 100, 120])
    assert draft(second_editor) == []
    keyboard_in_cvat(page)
    native = leaves(page, lambda: page.keyboard.press("Alt+Shift+KeyN"))
    third = title.inner_text()
    assert len({first, second, third}) == 3
    assert len(draft(second_editor)) == 1
    assert revisions()[second] == 0, "Next sample must not submit"

    # Alt+Shift+Enter is Submit and next: the video left as a draft is the one still waiting.
    draw_rectangle(cvat_of(page), "Grasper", [80, 60, 170, 140])
    keyboard_in_cvat(page)
    native = leaves(page, lambda: page.keyboard.press("Alt+Shift+Enter"))
    assert (title.inner_text(), editor_of(page)) == (second, second_editor)
    expect(native.locator(".cvat-objects-sidebar-state-item")).to_have_count(1)
    expect(native.locator(".cvat-objects-sidebar-state-item")).to_contain_text("Scissors")

    # After the last one the editor stays and says that nothing waits.
    page.get_by_role("button", name="Submit and next", exact=True).click()
    expect(status).to_have_text(
        "Tracks submitted for review. No more samples are waiting for you in this project.",
        timeout=60000,
    )
    assert editor_of(page) == second_editor
    assert set(revisions().values()) == {1}
    page.screenshot(path=stack.artifacts / "next-nothing-waiting.png")
    # A submitted editor has nothing to submit again; Next sample says the same.
    expect(page.get_by_role("button", name="Submit and next", exact=True)).to_be_disabled()
    expect(page.get_by_role("button", name="Next sample", exact=True)).to_be_enabled()
    sent = len(posts)
    keyboard_in_cvat(page)
    page.keyboard.press("Alt+Shift+Enter")
    page.keyboard.press("Alt+Shift+KeyN")
    expect(status).to_have_text("No more samples are waiting for you in this project.")
    assert len(posts) == sent
    assert posts == [
        f"videos/{identifiers[first]}/cvat-submit",
        f"videos/{identifiers[second]}/editor",
        f"videos/{identifiers[third]}/editor",
        f"videos/{identifiers[third]}/cvat-submit",
        f"videos/{identifiers[second]}/editor",
        f"videos/{identifiers[second]}/cvat-submit",
    ]
    # Each draft was saved before its editor was left: the browser never had to ask.
    assert not dialogs
    assert not errors


def test_a_reviewer_compares_a_revision_and_goes_through_its_frame_ranges(
    video_stack, browser_session, video_http
):
    stack = video_stack
    context, errors = browser_session
    page = context.new_page()
    login_workspace(page, stack)
    project = create_project(page, "Review aids", labels=("Grasper", "Scissors"))
    one, two = (
        import_video(page, stack, project, clip, group=clip.stem) for clip in clips(stack, 2)
    )
    status, selection = page.locator("#status"), page.locator("#selection")
    grasper, scissors = [40, 40, 120, 120], [180, 60, 260, 150]

    def submit_tracks(video, tracks):
        response = video_http.post(
            f"/api/videos/{video['id']}/review",
            json={"base_revision": 0, "document": {"tracks": tracks}},
        )
        assert response.status_code == 201, response.text

    # First revisions: a grasper on frames 0–1 and scissors on frames 4–5 of the first video.
    submit_tracks(
        one,
        [
            {
                "id": "grasper",
                "label_id": 1,
                "keyframes": [
                    {"frame": 0, "box": grasper},
                    {"frame": 2, "box": grasper, "outside": True},
                ],
            },
            {"id": "scissors", "label_id": 2, "keyframes": [{"frame": 4, "box": scissors}]},
        ],
    )
    submit_tracks(
        two, [{"id": "grasper", "label_id": 1, "keyframes": [{"frame": 0, "box": grasper}]}]
    )

    # Its second revision is a reviewer's correction, made in CVAT in review mode: the
    # scissors are tracked by the model (a script in place of SAM 2.1) and the grasper is
    # moved by hand.
    tracker = test_cvat_managed.LosingTracker(99)
    _, native = open_video(page, stack, video_http, one["id"], 1, "review")
    cvat = cvat_of(page)
    summary = page.locator("#changes-summary")
    expect(summary).to_have_text(
        "This is the first submitted revision: there is nothing earlier to compare it with."
    )
    frame(cvat, 4)
    expect(selection).to_contain_text("Frame 4 of 5")
    native.locator(".cvat_canvas_shape:visible").click(force=True)
    expect(selection).to_contain_text("Scissors")
    with patch.object(stack.app.state.services.video_tracking, "provider", tracker):
        reply = test_cvat_managed.send_action(
            page,
            stack,
            "Track this tool for 2 frames",
            "track_selected_video_tool",
            {"frame_count": 2},
        )
        test_cvat_managed.wait_job(video_http, reply["job_id"])
        expect(status).to_contain_text("Annotation added to draft", timeout=10000)
    assert tracker.calls == [(4, 2)]
    frame(cvat, 0)
    expect(selection).to_contain_text("Frame 0 of 5")
    shape = native.locator(".cvat_canvas_shape:visible").bounding_box()
    middle = shape["x"] + shape["width"] / 2, shape["y"] + shape["height"] / 2
    page.mouse.move(*middle)
    page.mouse.down()
    page.mouse.move(middle[0] + 90, middle[1] + 60, steps=8)
    page.mouse.up()
    page.locator("#submit").click()
    expect(status).to_contain_text("Tracks submitted for review.", timeout=30000)
    # In the same editor the aids now compare the revision just submitted, and the
    # reviewer is offered the decision on it.
    whole = "Since revision 1: Grasper changed on 2 frames; Scissors changed on 1 frame."
    expect(summary).to_have_text(whole)
    expect(page.locator("#accept")).to_be_visible()

    units = {
        unit["name"]: unit
        for unit in video_http.get(f"/api/projects/{project}/review-units").json()
        if unit["asset_id"] == one["id"]
    }
    assert sorted(units) == ["Frames 0–1", "Frames 4–5"]
    later = units["Frames 4–5"]["id"]

    # A reviewer opens the range the address names.
    opened, native = open_video(page, stack, video_http, one["id"], 2, "review", unit=later)
    cvat = cvat_of(page)
    posts, dialogs = watch(page)
    item = page.get_by_label("Review item")
    expect(item).to_have_value(later)
    expect(selection).to_contain_text("Frame 4 of 5")
    assert item.locator("option").all_inner_texts() == [
        "Whole video",
        "Frames 0–1 · pending",
        "Frames 4–5 · pending",
    ]
    assert page.locator("#aids").evaluate("(details) => details.open")
    # A frame range is compared with its own earlier revision, the whole video with the last.
    expect(summary).to_have_text("Since revision 1: Scissors changed on 1 frame.")
    item.select_option("")
    expect(summary).to_have_text(whole)
    expect(page.locator("#aids-summary")).to_have_text("Review aids · 2 changed ranges")
    places = page.get_by_label("Jump to changed frames", exact=True)
    assert places.locator("option").all_inner_texts() == [
        "Jump to changed frames…",
        "Frames 0–1 · Grasper",
        "Frame 5 · Scissors",
    ]

    # The earlier revision is drawn over the video where it was, and is not part of the draft.
    job = video_http.get(f"/api/cvat/editors/{opened['editor_id']}").json()["editor"]["job_id"]
    saved = f"/cvat-api/jobs/{job}/annotations"
    before = video_http.get(saved).json()["tracks"]
    draft = cvat.evaluate("window.monaiVideo.snapshot()")
    overlay = native.locator("g.monailabel-compare")
    expect(overlay).to_have_count(0)
    page.get_by_label("Show the earlier revision on the video").check()
    places.select_option(label="Frames 0–1 · Grasper")
    expect(selection).to_contain_text("Frame 0 of 5")
    expect(places).to_have_value("")
    expect(overlay.locator("polygon")).to_have_count(2)
    points = [
        [float(value) for value in point.split(",")]
        for point in overlay.locator("polygon").last.get_attribute("points").split()
    ]
    margin = points[0][0] - grasper[0]
    assert points == [
        [x + margin, y + margin] for x, y in ((40, 40), (120, 40), (120, 120), (40, 120))
    ]
    # The grasper itself was moved away from there.
    now = native.locator(".cvat_canvas_shape:visible").bounding_box()
    then = overlay.locator("polygon").last.bounding_box()
    assert now["x"] - then["x"] > 40 and now["y"] - then["y"] > 20
    assert overlay.evaluate("(group) => getComputedStyle(group).pointerEvents") == "none"
    # Hiding the draft's annotations leaves what they are compared with.
    keyboard_in_cvat(page)
    page.keyboard.press("Alt+Shift+KeyM")
    expect(page.get_by_role("button", name="Show annotations")).to_be_visible()
    expect(overlay.locator("polygon")).to_have_count(2)
    page.screenshot(path=stack.artifacts / "review-earlier-revision.png")
    page.keyboard.press("Alt+Shift+KeyM")
    expect(page.get_by_role("button", name="Hide annotations")).to_be_visible()
    # On a frame where the earlier revision shows nothing, nothing is drawn.
    frame(cvat, 2)
    expect(selection).to_contain_text("Frame 2 of 5")
    expect(overlay).to_have_count(0)

    # The model result is the stored one: showing it runs no model.
    expect(page.locator("#model-summary")).to_have_text(
        "SAM 2.1 · Scissors · Frames 4–5: kept as the model proposed."
    )
    page.get_by_label("Show the model result on the video").check()
    frame(cvat, 5)
    expect(selection).to_contain_text("Frame 5 of 5")
    # The earlier outline of the scissors and, three pixels on, what the model proposed.
    expect(overlay.locator("polygon")).to_have_count(4)
    earlier, model = (
        overlay.locator("polygon").nth(index).get_attribute("points").split()[0].split(",")
        for index in (1, 3)
    )
    assert float(model[0]) - float(earlier[0]) == pytest.approx(3, abs=0.01)
    page.locator("#model-summary").scroll_into_view_if_needed()
    page.screenshot(path=stack.artifacts / "review-model-result.png")
    assert tracker.calls == [(4, 2)]
    assert posts == []
    # Neither drawing is in the draft, and saving stores exactly what was there.
    assert cvat.evaluate("window.monaiVideo.snapshot()") == draft
    page.locator("#save").click()
    expect(status).to_have_text("CVAT draft saved.")
    assert video_http.get(saved).json()["tracks"] == before
    page.get_by_label("Show the earlier revision on the video").uncheck()
    page.get_by_label("Show the model result on the video").uncheck()
    expect(overlay).to_have_count(0)

    # Structures: where each one is first seen.
    structures = page.get_by_label("Jump to a label", exact=True)
    assert structures.locator("option").all_inner_texts() == [
        "Jump to a label…",
        "Grasper · 1 track · 2 frames · from frame 0",
        "Scissors · 1 track · 2 frames · from frame 4",
    ]
    structures.select_option(label="Scissors · 1 track · 2 frames · from frame 4")
    expect(selection).to_contain_text("Frame 4 of 5")

    # A refusal from the bottom of the panel is readable there, in a short window too.
    page.set_viewport_size({"width": 1600, "height": 700})
    page.locator("#panel").evaluate("(panel) => panel.scrollTo(0, panel.scrollHeight)")
    page.get_by_role("button", name="Add pin").click()
    expect(status).to_have_text("Write a comment or a question.")
    expect(status).to_be_in_viewport(ratio=1)
    page.screenshot(path=stack.artifacts / "review-status-while-scrolled.png")
    page.set_viewport_size({"width": 1600, "height": 1100})

    # A pin on the selected object: listed, drawn on its frame, found again and resolved.
    native.locator(".cvat_canvas_shape:visible").click(force=True)
    expect(selection).to_contain_text("Scissors")
    page.get_by_label("Pin this frame").fill("Is the tip inside the box?")
    page.get_by_label("Request help").check()
    page.get_by_role("button", name="Add pin").click()
    expect(status).to_have_text("Pin added on frame 4.")
    expect(page.locator("#pins li span")).to_have_text(
        f"Help requested · Frame 4 · {stack.username}: Is the tip inside the box?"
    )
    expect(page.locator("#aids-summary")).to_have_text(
        "Review aids · 2 changed ranges · 1 open pin"
    )
    expect(overlay.locator("circle")).to_have_count(2)
    (pin,) = video_http.get(f"/api/videos/{one['id']}/pins").json()
    assert pin["position"] == [105, 220, 4]
    assert (pin["label_id"], pin["help_requested"], pin["base_revision"]) == (2, True, 2)
    page.locator("#pin-add").scroll_into_view_if_needed()
    page.screenshot(path=stack.artifacts / "review-pin.png")
    frame(cvat, 0)
    expect(selection).to_contain_text("Frame 0 of 5")
    expect(overlay).to_have_count(0)
    page.locator("#pins").get_by_role("button", name="Go to").click()
    expect(selection).to_contain_text("Frame 4 of 5")
    expect(overlay.locator("circle")).to_have_count(2)
    page.locator("#pins").get_by_role("button", name="Resolve").click()
    expect(status).to_have_text("Pin resolved.")
    expect(page.locator("#pins-summary")).to_have_text("No open pins on this video.")
    expect(overlay).to_have_count(0)
    assert posts == [
        f"videos/{one['id']}/pins",
        f"projects/{project}/pins/{pin['id']}/resolve-pin",
    ]

    # Accept and next, with the keyboard in CVAT: the next frame range of this video.
    item.select_option(label="Frames 0–1 · pending")
    expect(status).to_have_text("Reviewing Frames 0–1.")
    expect(selection).to_contain_text("Frame 0 of 5")
    expect(summary).to_have_text("Since revision 1: Grasper changed on 2 frames.")
    comment = page.get_by_label("Review comment (optional)")
    comment.fill("Tip is inside")
    here = editor_of(page)
    keyboard_in_cvat(page)
    page.keyboard.press("Alt+Shift+Enter")
    expect(status).to_have_text(
        "Frames 0–1 accepted. Next: Frames 4–5 of this video.", timeout=30000
    )
    expect(item).to_have_value(later)
    expect(selection).to_contain_text("Frame 4 of 5")
    assert item.locator("option").all_inner_texts() == [
        "Whole video",
        "Frames 0–1 · accepted",
        "Frames 4–5 · pending",
    ]
    expect(summary).to_have_text("Since revision 1: Scissors changed on 1 frame.")
    assert editor_of(page) == here
    page.screenshot(path=stack.artifacts / "review-next-range.png")

    # Request changes and next: the decision is recorded, then the next video's range opens.
    comment.fill("Frame 5 drifts")
    native = leaves(
        page, page.get_by_role("button", name="Request changes and next", exact=True).click
    )
    assert page.locator("#title").inner_text() == two["name"]
    (range_two,) = (
        unit
        for unit in video_http.get(f"/api/projects/{project}/review-units").json()
        if unit["asset_id"] == two["id"]
    )
    assert page.url.endswith("#unit=" + range_two["id"])
    expect(item).to_have_value(range_two["id"])
    expect(summary).to_have_text(
        "This frame range is submitted for the first time: "
        "there is nothing earlier to compare it with."
    )
    decisions = video_http.get(f"/api/projects/{project}/decisions").json()
    assert {(d["annotation_id"], d["verdict"], d["comment"]) for d in decisions} == {
        (units["Frames 0–1"]["annotation_id"], "accepted", "Tip is inside"),
        (units["Frames 4–5"]["annotation_id"], "changes_requested", "Frame 5 drifts"),
    }

    # The last review: the decision is recorded and the editor says that nothing waits.
    page.get_by_role("button", name="Accept and next", exact=True).click()
    expect(status).to_have_text(
        f"{range_two['name']} accepted. No more samples are waiting for you in this project.",
        timeout=30000,
    )
    assert posts[2:] == [
        f"review-units/{units['Frames 0–1']['id']}/decision",
        f"review-units/{later}/decision",
        f"videos/{two['id']}/editor",
        f"review-units/{range_two['id']}/decision",
    ]
    assert not dialogs
    assert not errors


class RingTracker:
    """SAM 2 replaced by a script: a ring beside a small second part, three pixels on a frame.

    Given the pixels of a brushed mask to start from, it moves those instead.
    """

    def track(
        self, source, width, height, seed, frame_count, progress, output="box", seed_mask=None
    ):
        import io

        import numpy as np
        from PIL import Image

        from monailabel.core.ports import VideoTrackingResult
        from monailabel.providers.video_geometry import mask_png, polygon_from_mask

        if seed_mask:
            first = np.asarray(Image.open(io.BytesIO(seed_mask)).convert("L")) > 0
        else:
            left, top, right, bottom = (round(value) for value in seed.box)
            first = np.zeros((height, width), dtype=bool)
            first[top:bottom, left:right] = True
            first[top + 20 : bottom - 20, left + 25 : right - 25] = False
            first[top : top + 8, right + 6 : right + 14] = True
        keys, masks = [], {}
        for number in range(seed.frame, seed.frame + frame_count):
            moved = np.roll(first, 3 * (number - seed.frame), axis=1).astype(np.uint8)
            keys.append(polygon_from_mask(moved, number)[0])
            masks[number] = mask_png(moved)
        return VideoTrackingResult(keys, masks, [], None)


def test_a_result_with_a_hole_is_a_pixel_mask_that_is_brushed_submitted_and_reviewed(
    video_stack, browser_session, video_http
):
    from monailabel.core.video import MaskKeyframe, mask_pixels
    from monailabel.providers.video_geometry import outline_loss

    stack = video_stack
    context, errors = browser_session
    page = context.new_page()
    login_workspace(page, stack)
    project = create_project(page, "Pixel masks", labels=("Grasper", "Scissors"))
    (clip,) = clips(stack, 1)
    video = import_video(page, stack, project, clip, group=clip.stem)
    status, selection = page.locator("#status"), page.locator("#selection")
    opened, native = open_video(page, stack, video_http, video["id"], 0, "annotation")
    cvat = cvat_of(page)
    job = video_http.get(f"/api/cvat/editors/{opened['editor_id']}").json()["editor"]["job_id"]
    saved = f"/cvat-api/jobs/{job}/annotations"
    masks = native.locator("#cvat_canvas_content image.cvat_canvas_shape")

    def at(x, y):
        image = native.locator("#cvat_canvas_background").bounding_box()
        return image["x"] + x * image["width"] / 320, image["y"] + y * image["height"] / 240

    def drag(start, end):
        page.mouse.move(*at(*start))
        page.mouse.down()
        page.mouse.move(*at(*end), steps=8)
        page.mouse.up()

    def track(prompt, arguments):
        reply = test_cvat_managed.send_action(
            page, stack, prompt, "track_selected_video_tool", arguments
        )
        result = test_cvat_managed.wait_job(video_http, reply["job_id"])
        expect(status).to_contain_text("Annotation added to draft", timeout=10000)
        return video_http.get(
            f"/api/videos/{video['id']}/tracking-proposals/{result['video_proposal_id']}"
        ).json()

    def shapes():
        page.locator("#save").click()
        expect(status).to_have_text("CVAT draft saved.")
        return sorted(
            (shape["frame"], shape["type"], shape["group"])
            for shape in video_http.get(saved).json()["shapes"]
        )

    with patch.object(stack.app.state.services.video_tracking, "provider", RingTracker()):
        # The model's result has a hole and a second part: it arrives as a pixel mask.
        draw_rectangle(cvat, "Grasper", [60, 60, 140, 120])
        native.locator(".cvat_canvas_shape:visible").last.click(force=True)
        expect(selection).to_contain_text("Grasper · track")
        track("Segment this tool for 2 frames", {"frame_count": 2, "output": "polygon"})
        note = (
            "have holes or several parts that an outline cannot show, so the result is a "
            "pixel mask on every frame. Correct it with CVAT's brush and eraser."
        )
        messages = page.locator("#messages")
        expect(messages).to_contain_text("Pixel mask added in your draft on frames 0–1.")
        expect(messages).to_contain_text("2 frames " + note)
        expect(masks).to_have_count(1)
        assert shapes() == [(0, "mask", 1), (1, "mask", 1)]
        # One step takes every frame of it back; the rectangle it came from stays.
        page.get_by_role("button", name="Undo proposal").click()
        expect(status).to_have_text("Proposal undone.")
        expect(masks).to_have_count(0)
        assert shapes() == []
        assert len(video_http.get(saved).json()["tracks"]) == 1
        native.locator(".cvat_canvas_shape:visible").last.click(force=True)
        expect(selection).to_contain_text("Grasper · track")
        proposed = track("Segment this tool for 3 frames", {"frame_count": 3, "output": "polygon"})
        expect(messages).to_contain_text("3 frames " + note)
        assert proposed["request"]["output"] == "mask"
        assert shapes() == [(0, "mask", 1), (1, "mask", 1), (2, "mask", 1)]
        page.screenshot(path=stack.artifacts / "mask-proposal.png")

        # Hide annotations hides a mask like any other shape.
        page.get_by_role("button", name="Hide annotations").click()
        assert masks.evaluate("(node) => getComputedStyle(node).visibility") == "hidden"
        page.get_by_role("button", name="Show annotations").click()
        assert masks.evaluate("(node) => getComputedStyle(node).visibility") == "visible"

        # CVAT's eraser takes the left edge off the mask of frame 1. The second part of the
        # mask lies outside the rectangle, so a click there selects the mask.
        frame(cvat, 1)
        expect(selection).to_contain_text("Frame 1 of 5")
        page.mouse.click(*at(153, 64))
        expect(selection).to_contain_text("Grasper · mask")
        item = native.locator(".cvat-objects-sidebar-state-item", has_text="MASK")
        item.locator(".cvat-object-item-menu-button").click()
        native.locator(".cvat-object-item-menu:visible").get_by_text("Edit", exact=True).click()
        expect(native.locator(".cvat-brush-tools-toolbox")).to_be_visible()
        native.locator(".cvat-brush-tools-eraser").click()
        drag((64, 56), (64, 124))
        page.screenshot(path=stack.artifacts / "mask-eraser.png")
        native.locator(".cvat-brush-tools-finish").click()
        expect(native.locator(".cvat-brush-tools-toolbox")).not_to_be_visible()

        # A mask of the other label is drawn with the brush, selected, and tracked from.
        frame(cvat, 4)
        expect(selection).to_contain_text("Frame 4 of 5")
        native.locator(".cvat-draw-mask-control").click()
        popover = native.locator(".cvat-draw-mask-popover")
        expect(popover).to_be_visible()
        popover.locator(".ant-select-selection-item").click()
        native.locator(
            '.ant-select-dropdown:not(.ant-select-dropdown-hidden) [data-label="Scissors"]'
        ).click()
        popover.get_by_role("button", name="Shape", exact=True).click()
        expect(native.locator(".cvat-brush-tools-toolbox")).to_be_visible()
        drag((200, 150), (240, 170))
        drag((200, 170), (240, 190))
        native.locator(".cvat-brush-tools-finish").click()
        page.keyboard.press("Escape")
        expect(native.locator(".cvat-brush-tools-toolbox")).not_to_be_visible()
        expect(masks).to_have_count(1)
        page.mouse.click(*at(220, 160))
        expect(selection).to_contain_text("Scissors · mask")
        followed = track("Track this for 2 frames", {"frame_count": 2})
        expect(messages).to_contain_text("Pixel mask updated in your draft on frames 4–5.")
        assert followed["request"]["output"] == "mask"
        assert followed["request"]["client_id"] is not None
        frame(cvat, 5)
        expect(selection).to_contain_text("Frame 5 of 5")
        expect(masks).to_have_count(1)
        page.screenshot(path=stack.artifacts / "mask-tracked-from-brush.png")
        # The brushed mask was replaced by the tracked ones of the same object, not doubled.
        assert shapes() == [
            (0, "mask", 1),
            (1, "mask", 1),
            (2, "mask", 1),
            (4, "mask", 0),
            (5, "mask", 0),
        ]

    page.locator("#submit").click()
    expect(status).to_contain_text("Tracks submitted for review.", timeout=30000)
    tracks = f"/api/videos/{video['id']}/revisions/1/tracks"
    box, grasper, scissors = video_http.get(tracks).json()["document"]["tracks"]
    assert [track["label_id"] for track in (box, grasper, scissors)] == [1, 1, 2]
    assert "box" in box["keyframes"][0]
    keys = [MaskKeyframe.model_validate(item) for item in grasper["keyframes"]]
    # The label's mask ends with a copy of its last mask marked outside.
    assert [(key.frame, key.outside) for key in keys] == [
        (0, False),
        (1, False),
        (2, False),
        (3, True),
    ]
    model = [MaskKeyframe.model_validate(item) for item in proposed["keyframes"]]
    # What the model proposed is stored pixel for pixel, with its hole and its second part.
    assert keys[0] == model[0] and keys[2] == model[2]
    assert outline_loss(mask_pixels(keys[0], 320, 240).astype("uint8")) > 0.05
    # The erased frame lost its left edge and nothing else was moved.
    assert keys[1].left > model[1].left
    assert keys[1].left + keys[1].width == model[1].left + model[1].width
    brushed, moved = (MaskKeyframe.model_validate(item) for item in scissors["keyframes"])
    # The brushed frame keeps the person's own pixels; the tracker moved them three on.
    assert (brushed.frame, moved.frame, moved.outside) == (4, 5, False)
    assert moved == brushed.model_copy(update={"frame": 5, "left": brushed.left + 3})
    assert brushed == MaskKeyframe.model_validate(followed["keyframes"][0])

    # The reviewer's editor shows the masks of the revision, and the aids draw masks too.
    _, native = open_video(page, stack, video_http, video["id"], 1, "review")
    cvat = cvat_of(page)
    masks = native.locator("#cvat_canvas_content image.cvat_canvas_shape")
    overlay = native.locator("g.monailabel-compare")
    expect(masks).to_have_count(1)

    def drawn():
        """Where the frame and the last edge of the overlay are, once CVAT has fitted the frame."""
        background, earlier = native.locator("#cvat_canvas_background"), None
        while (image := background.bounding_box()) != earlier:
            earlier = image
            page.wait_for_timeout(250)
        return image, image["width"] / 320, overlay.locator("path").last.bounding_box()

    # The model's own mask beside the corrected one. The result that was taken back is
    # listed too: the revision holds the mask it proposed for the first frame.
    results = page.locator("#model-proposals")
    expect(results.locator("option")).to_have_text(
        [
            "SAM 2.1 · Grasper · Frames 0–1",
            "SAM 2.1 · Grasper · Frames 0–2",
            "SAM 2.1 · Scissors · Frames 4–5",
        ]
    )
    results.select_option(label="SAM 2.1 · Grasper · Frames 0–2")
    expect(page.locator("#model-summary")).to_have_text(
        "SAM 2.1 · Grasper · Frames 0–2: 2 of 3 frames kept as the model proposed."
    )
    page.get_by_label("Show the model result on the video").check()
    page.get_by_label("Jump to frames that differ from the model result").select_option(
        label="Frame 1"
    )
    expect(selection).to_contain_text("Frame 1 of 5")
    expect(overlay.locator("path")).to_have_count(2)
    expect(overlay.locator("polygon")).to_have_count(0)
    image, scale, edge = drawn()
    # The model's edge starts where the eraser took the mask away.
    assert edge["x"] == pytest.approx(image["x"] + model[1].left * scale, abs=2)
    assert masks.bounding_box()["x"] > edge["x"] + 2 * scale
    page.screenshot(path=stack.artifacts / "mask-review-model-result.png")
    page.get_by_label("Show the model result on the video").uncheck()
    expect(overlay).to_have_count(0)

    # Structures count a mask's frames, and a pin goes onto a selected mask.
    structures = page.get_by_label("Jump to a label", exact=True)
    assert structures.locator("option").all_inner_texts() == [
        "Jump to a label…",
        "Grasper · 2 tracks · 6 frames · from frame 0",
        "Scissors · 1 track · 2 frames · from frame 4",
    ]
    page.mouse.click(*at(153, 64))
    expect(selection).to_contain_text("Grasper · mask")
    page.get_by_label("Pin this frame").fill("Is the left edge right?")
    page.get_by_role("button", name="Add pin").click()
    expect(status).to_have_text("Pin added on frame 1.")
    (pin,) = video_http.get(f"/api/videos/{video['id']}/pins").json()
    # Row, column and frame. The pin lies on the mask, on the pixel nearest to the middle
    # of its rectangle: the eraser took that middle's side away, so it is not the middle.
    row, column, pinned = pin["position"]
    assert pinned == 1
    held, start = set(), 0
    for index, run in enumerate(keys[1].rle):
        if index % 2:
            held.update(
                (keys[1].top + n // keys[1].width, keys[1].left + n % keys[1].width)
                for n in range(start, start + run)
            )
        start += run
    assert (row, column) in held
    middle = (keys[1].top + (keys[1].height - 1) / 2, keys[1].left + (keys[1].width - 1) / 2)

    def far(place):
        return (place[0] - middle[0]) ** 2 + (place[1] - middle[1]) ** 2

    nearest = min(far(place) for place in held)
    assert nearest > 0.5 and far((row, column)) <= nearest + 1.5
    assert pin["label_id"] == 1

    # A later revision without the scissors, to compare with: sent as the API takes it.
    response = video_http.post(
        f"/api/videos/{video['id']}/review",
        json={"base_revision": 1, "document": {"tracks": [box, grasper]}},
    )
    assert response.status_code == 201, response.text
    _, native = open_video(page, stack, video_http, video["id"], 2, "review")
    cvat = cvat_of(page)
    masks = native.locator("#cvat_canvas_content image.cvat_canvas_shape")
    overlay = native.locator("g.monailabel-compare")
    expect(page.locator("#changes-summary")).to_have_text(
        "Since revision 1: Scissors removed from 2 frames."
    )
    page.get_by_label("Show the earlier revision on the video").check()
    page.get_by_label("Jump to changed frames", exact=True).select_option(
        label="Frames 4–5 · Scissors"
    )
    expect(selection).to_contain_text("Frame 4 of 5")
    # The earlier rectangle as an outline, and the edge of the earlier scissors mask.
    expect(overlay.locator("polygon")).to_have_count(2)
    expect(overlay.locator("path")).to_have_count(2)
    image, scale, edge = drawn()
    assert edge["x"] == pytest.approx(image["x"] + brushed.left * scale, abs=2)
    assert edge["width"] == pytest.approx(brushed.width * scale, abs=2)
    assert edge["height"] == pytest.approx(brushed.height * scale, abs=2)
    # The revision under review has no scissors there any more.
    expect(masks).to_have_count(0)
    page.screenshot(path=stack.artifacts / "mask-review-earlier-revision.png")
    assert not errors
