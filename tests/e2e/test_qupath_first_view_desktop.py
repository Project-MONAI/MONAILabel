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

"""The first view of a slide in a QuPath desktop whose browser is not the size it starts at."""

import time

import pytest
import slide_fixture
import test_browser_desktop as desktops
from test_video_cvat import login_workspace

from monailabel.viewers import browser_desktop

pytestmark = pytest.mark.desktop_e2e

# The fixture of the desktop suite: a disposable workspace whose desktops report their state.
desktop_stack = desktops.desktop_stack

VIEW_PROBE = """
        // Test observation only; the production extension handles all viewer actions.
        def views = new javafx.animation.Timeline()
        views.cycleCount = javafx.animation.Timeline.INDEFINITE
        views.keyFrames.add(new javafx.animation.KeyFrame(
            javafx.util.Duration.millis(100), { tick ->
            try {
                def viewer = qupath.viewer
                def server = viewer.imageData?.server
                def corner = { double x, double y ->
                    def at = viewer.imagePointToComponentPoint(
                        new java.awt.geom.Point2D.Double(x, y), null, false)
                    [at.x, at.y]
                }
                def view = viewer.view
                def middle = view.localToScreen(view.width / 2, view.height / 2)
                new File('/session/view.json').text = Backend.json.toJson([
                    asset_id: panel?.asset?.id,
                    screen: [javafx.stage.Screen.primary.bounds.width,
                             javafx.stage.Screen.primary.bounds.height],
                    view: [view.width, view.height],
                    pointer: middle == null ? null : [middle.x, middle.y],
                    downsample: server == null ? null : viewer.downsampleFactor,
                    center: server == null ? null : [viewer.centerPixelX, viewer.centerPixelY],
                    size: server == null ? null : [server.width, server.height],
                    image: server == null ? null :
                        corner(0d, 0d) + corner(server.width as double, server.height as double),
                ])
            } catch (Throwable problem) {
                new File('/session/view.json').text = Backend.json.toJson(
                    [error: problem.toString()])
            }
        } as javafx.event.EventHandler))
        views.play()
"""


@pytest.fixture
def qupath_desktop(desktop_stack, tmp_path):
    extension = browser_desktop.RESOURCES / "qupath" / "MonaiLabelExtension.groovy"
    # Only the copy that the desktop suite stages for its containers is extended.
    assert tmp_path in extension.parents
    marker = "void show(QuPathGUI qupath) {"
    text = extension.read_text()
    assert text.count(marker) == 1
    extension.write_text(text.replace(marker, marker + VIEW_PROBE))
    return desktop_stack


def test_qupath_keeps_a_slide_fitted_until_someone_zooms(qupath_desktop, monkeypatch, tmp_path):
    from playwright.sync_api import expect, sync_playwright

    stack, client = qupath_desktop
    # A picture of a megapixel counts as a slide: too large to decode whole.
    monkeypatch.setattr("monailabel.server.slides.service.MAX_IMAGE_PIXELS", 200000)
    labels = [
        {"id": 0, "name": "Background", "color": "#000000"},
        {"id": 1, "name": "Nuclei", "color": "#00ff00"},
    ]
    project = client.post("/api/projects", {"name": "First view", "labels": labels})
    path = tmp_path / "tissue.tif"
    # Wider than high, as a scanned slide is.
    tissue = slide_fixture.picture(900, 1260, seed=7)
    slide_fixture.write_slide(
        path, slide_fixture.pyramid(tissue, 3, tile=256, compression=slide_fixture.LZW)
    )
    response = client.http.post(
        f"/api/projects/{project['id']}/assets/upload",
        params={"name": "tissue.tif"},
        content=path.read_bytes(),
    )
    assert response.status_code == 201 and response.json()["slide"], response.text
    slide = response.json()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--host-resolver-rules=MAP desktop.test 127.0.0.1", "--no-proxy-server"]
        )
        try:
            # Not the size a desktop starts at: its screen is resized once the page connects,
            # which is after QuPath has opened the slide and fitted it to the first screen.
            context = browser.new_context(viewport={"width": 1440, "height": 960})
            page = context.new_page()
            login_workspace(page, stack)
            page.goto(f"{stack.url}/datasets?project={project['id']}")
            row = page.locator("#content tr").filter(has_text=slide["name"])
            with page.expect_popup(timeout=10000) as popup:
                row.get_by_role("button", name="QuPath", exact=True).click()
            desktop = popup.value
            desktop.wait_for_url("**/desktop/*", timeout=240000)
            expect(desktop.locator("#display")).to_be_visible()
            runtime = stack.app.state.services.desktops.runtime
            report = runtime.root / desktop.url.rsplit("/", 1)[-1] / "view.json"

            def shown(width, height, also=lambda value: True):
                """The view once the desktop has this size and QuPath has stopped changing it."""
                desktops.fitted_desktop(desktop)
                previous, since = None, time.monotonic()

                def settled(value):
                    nonlocal previous, since
                    assert "error" not in value, value
                    if value != previous:
                        previous, since = value, time.monotonic()
                    return (
                        value.get("asset_id") == slide["id"]
                        and value.get("image")
                        and value["screen"] == [width, height]
                        and also(value)
                        and time.monotonic() - since >= 2
                    )

                return desktops.observed(report, settled, desktop, timeout=120)

            def whole(view):
                """Whether the whole slide is inside the viewer, and as large as fits there."""
                left, top, right, bottom = view["image"]
                width, height = view["view"]
                inside = left >= -1 and top >= -1 and right <= width + 1 and bottom <= height + 1
                filled = max((right - left) / width, (bottom - top) / height)
                return inside and filled == pytest.approx(1, abs=0.01)

            first = shown(1440, 960)
            desktop.screenshot(path=str(stack.artifacts / "qupath-first-view.png"))
            assert first["size"] == [1260, 900] and whole(first), first

            # The view follows the viewer for as long as nobody has changed it.
            desktop.set_viewport_size({"width": 1280, "height": 900})
            smaller = shown(1280, 900)
            assert smaller["view"] != first["view"] and whole(smaller), smaller

            # A person zooms in with the wheel. From then on the view is theirs.
            desktop.mouse.move(*smaller["pointer"])
            desktop.mouse.wheel(0, -600)
            zoomed = shown(1280, 900, lambda v: v["downsample"] < smaller["downsample"] * 0.9)
            assert not whole(zoomed)
            desktop.set_viewport_size({"width": 1440, "height": 960})
            kept = shown(1440, 960)
            desktop.screenshot(path=str(stack.artifacts / "qupath-zoomed-view.png"))
            assert kept["view"] == first["view"]
            assert kept["downsample"] == zoomed["downsample"] and kept["center"] == zoomed["center"]
        finally:
            browser.close()
