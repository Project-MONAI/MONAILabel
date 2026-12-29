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

"""Run every script under tests/slicer and tests/qupath inside the real viewer.

Each script is a check that a person can run by hand in Slicer or QuPath. Here each one
runs in a container of the product's desktop image, with the installed viewer, a private X
display for its mouse and keyboard, no network and this checkout mounted read-only. The
scripts answer for the server themselves, so none is started.

A script passes when its viewer exits without an error after printing a line that ends in
`_OK`. A QuPath script that does not end the run itself leaves QuPath waiting after a
failed assertion: that script fails here at its time limit, with the assertion in its output.
"""

import contextlib
import os
import secrets
import shutil
import subprocess
from pathlib import Path

import pytest

from monailabel.viewers.browser_desktop import BrowserDesktop

ROOT = Path(__file__).resolve().parents[2]
# The Slicer scripts load the bridge from this place in the checkout that holds them.
RESOURCES = "packages/viewers/src/monailabel/viewers/resources"
SCRIPTS = sorted((ROOT / "tests/slicer").glob("*.py")) + sorted(
    (ROOT / "tests/qupath").glob("*.groovy")
)
# Seconds. The slowest script draws with the mouse for a few minutes under software rendering.
LIMITS = {"slicer": 900, "qupath": 180}

# Runs in the container in place of the desktop's own start-up, which opens the panel for a
# person. The display is the same one, without a window manager: the scripts give a window
# the keyboard themselves.
PROGRAM = '''
"""Give one command a private X display and end with the command's status."""

import os
import secrets
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def install_extension(executable, source, session):
    # As a QuPath desktop does at its start: QuPath compiles the extension and installs it.
    classes = session / "classes"
    classes.mkdir()
    build = [executable, "script", str(source / "build.groovy")]
    subprocess.run([*build, "--args", str(source), "--args", str(classes)], check=True)
    jar = session / "monailabel-qupath.jar"
    with zipfile.ZipFile(jar, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in classes.rglob("*.class"):
            archive.write(path, str(path.relative_to(classes)))
        archive.writestr(
            "META-INF/services/qupath.lib.gui.extensions.QuPathExtension",
            "org.monailabel.qupath.MonaiLabelExtension\\n",
        )
        archive.writestr(
            "META-INF/services/qupath.lib.images.servers.ImageServerBuilder",
            "org.monailabel.qupath.SlideServerBuilder\\n",
        )
    install = [executable, "script", str(source / "install.groovy")]
    subprocess.run([*install, "--args", str(jar), "--args", str(session / "qupath")], check=True)


def main():
    os.umask(0o077)
    session = Path("/session")
    (session / "tmp").mkdir(exist_ok=True)
    Path("/tmp/.X11-unix").mkdir(mode=0o1777, exist_ok=True)
    os.environ["XAUTHORITY"] = str(session / ".Xauthority")
    cookie = ["xauth", "add", os.environ["DISPLAY"], ".", secrets.token_hex(16)]
    subprocess.run(cookie, check=True, stderr=subprocess.DEVNULL)
    display = subprocess.Popen(
        [
            "Xtigervnc",
            os.environ["DISPLAY"],
            "-geometry",
            "1600x1000",
            "-depth",
            "24",
            "-nolisten",
            "tcp",
            "-auth",
            os.environ["XAUTHORITY"],
            "-rfbport",
            "-1",
            "-rfbunixpath",
            "/tmp/rfb.sock",
            "-SecurityTypes",
            "None",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            if display.poll() is not None:
                raise RuntimeError("The private display could not start.")
            if subprocess.run(["xdpyinfo"], capture_output=True).returncode == 0:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("The private display did not become ready.")
        if sys.argv[1] == "install-extension":
            install_extension(sys.argv[2], Path(sys.argv[3]), session)
            return 0
        return subprocess.run(sys.argv[1:]).returncode
    finally:
        display.terminate()


sys.exit(main())
'''


def problem(status, output):
    """Why a script's run does not count as passed, or None when it does."""
    if status is None:
        return "did not finish within its time limit"
    if status:
        return f"ended with status {status}"
    if not any(line.rstrip().endswith("_OK") for line in output.splitlines()):
        return "printed no line ending in _OK"
    return None


class Viewers:
    """The installed viewers and the containers that run one command in them."""

    def __init__(self, root, artifacts):
        self.root, self.artifacts = root, artifacts
        # The desktop suite's tools: the viewers are installed there once.
        self.runtime = BrowserDesktop(
            root / "desktops", "viewer-scripts", ROOT / "workspace/.cache/tools"
        )
        self.image = self.runtime.prepare(print)
        (root / "program").mkdir()
        (root / "program/display.py").write_text(PROGRAM)
        self.installed = {}
        self.containers = "monailabel-viewer-script-" + secrets.token_hex(6)

    def viewer(self, name):
        """The folder of an installed viewer and its executable inside a container."""
        if name not in self.installed:
            installation = self.runtime.viewers.ensure(name, progress=print)
            executable = Path(installation.executable).resolve()
            folder = executable.parent if name == "slicer" else executable.parent.parent
            path = "/viewer/" + executable.relative_to(folder).as_posix()
            if name == "qupath":
                # One QuPath home with the current extension, as a person's installation has.
                shutil.rmtree(self.root / "qupath", ignore_errors=True)
                (self.root / "qupath").mkdir()
                arguments = ["install-extension", path, f"/repository/{RESOURCES}/qupath"]
                status, output = self.container(name, folder, "install-extension", arguments, 600)
                assert status == 0, f"The QuPath extension was not built:\n{output[-6000:]}"
            self.installed[name] = (folder, path)
        return self.installed[name]

    def container(self, viewer, folder, name, arguments, limit):
        """Run the program in a container as a desktop gets one: the status and the output."""
        kept = self.artifacts / f"{viewer}-{name}"
        kept.mkdir(exist_ok=True)
        session = self.root / "qupath"
        settings = []
        if viewer == "slicer":
            # Each Slicer starts from nothing, with its own settings, as a desktop's does.
            session = self.root / f"slicer-{name}"
            profile = session / ".config/slicer.org"
            profile.mkdir(parents=True)
            (profile / "Slicer.ini").write_text(
                "[ApplicationUpdate]\nAutoUpdateCheck=false\n\n[Extensions]\nAutoUpdateCheck=false\n"
            )
            release = folder / "slicer.org"
            with contextlib.suppress(OSError):
                release.mkdir(exist_ok=True)
            if release.is_dir():
                owner = f"uid={os.getuid()},gid={os.getgid()},mode=0700"
                settings = ["--tmpfs", f"/viewer/slicer.org:rw,nosuid,size=16m,{owner}"]
        container = f"{self.containers}-{viewer}-{name}"
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            container,
            "--init",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,size=1g",
            "--shm-size",
            "1g",
            "--pids-limit",
            "512",
            "--memory",
            "8g",
            "--cpus",
            "4",
            "--env",
            "MONAILABEL_TEST_SCREENSHOTS=/kept",
            "--volume",
            f"{session}:/session:rw",
            "--volume",
            f"{kept}:/kept:rw",
            "--volume",
            f"{folder}:/viewer:ro",
            "--volume",
            f"{self.root / 'program'}:/program:ro",
            "--volume",
            f"{ROOT / 'tests' / viewer}:/repository/tests/{viewer}:ro",
            "--volume",
            f"{ROOT / RESOURCES}:/repository/{RESOURCES}:ro",
            *settings,
            "--entrypoint",
            "python3",
            self.image,
            "/program/display.py",
            *arguments,
        ]
        log = kept / "output.log"
        try:
            with log.open("w") as output:
                status = subprocess.run(
                    command, stdout=output, stderr=subprocess.STDOUT, timeout=limit
                ).returncode
        except subprocess.TimeoutExpired:
            status = None
        finally:
            # Ending the Docker client at the time limit leaves its container running.
            subprocess.run(["docker", "rm", "--force", container], capture_output=True, timeout=60)
        return status, log.read_text(errors="replace")

    def run(self, script):
        """Run one script as its header says a person does."""
        viewer = script.parent.name
        folder, executable = self.viewer(viewer)
        place = f"/repository/tests/{viewer}/{script.name}"
        command = [executable, "script", place]
        if viewer == "slicer":
            command = [executable, "--no-splash", "--python-script", place]
        return self.container(viewer, folder, script.stem, command, LIMITS[viewer])


@pytest.fixture(scope="module")
def viewers(tmp_path_factory):
    assert shutil.which("docker"), "Install Docker to run --desktop-e2e."
    artifacts = ROOT / "test-results" / ("viewer-scripts-" + secrets.token_hex(6))
    artifacts.mkdir(parents=True, mode=0o700)
    print(f"\nViewer script artifacts: {artifacts}", flush=True)
    return Viewers(tmp_path_factory.mktemp("viewer-scripts"), artifacts)


@pytest.mark.desktop_e2e
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_script_passes_inside_its_viewer(viewers, script):
    status, output = viewers.run(script)
    reason = problem(status, output)
    assert reason is None, (
        f"{script.relative_to(ROOT)} {reason}. Its output ends:\n{output[-6000:]}"
    )


def test_scripts_of_both_viewers_are_found():
    # Without a script the check above passes with nothing run.
    assert {path.parent.name for path in SCRIPTS} == {"slicer", "qupath"}
    assert len({(path.parent.name, path.stem) for path in SCRIPTS}) == len(SCRIPTS)


@pytest.mark.parametrize(
    "status,output,reason",
    [
        (0, "Switch to module\nSLICER_FIRST_OK\nSLICER_SECOND_OK\n", None),
        (0, "QUPATH_CHECK_OK  \n", None),
        (1, "SLICER_FIRST_OK\nAssertionError\n", "ended with status 1"),
        (None, "SLICER_FIRST_OK\n", "did not finish within its time limit"),
        (0, "", "printed no line ending in _OK"),
        (0, "slide regions: ok\nNOT_OK_YET\n", "printed no line ending in _OK"),
    ],
)
def test_a_run_passes_only_with_a_clean_exit_and_a_passed_check(status, output, reason):
    assert problem(status, output) == reason
