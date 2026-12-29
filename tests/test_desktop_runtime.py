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

"""Container cleanup remains reliable even when native log files are untrusted."""

import configparser
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from monailabel.viewers.browser_desktop import BrowserDesktop


@pytest.mark.parametrize("log_failure", [False, True])
def test_stop_preserves_host_files_and_removes_runtime(tmp_path, monkeypatch, log_failure):
    runtime = BrowserDesktop(tmp_path / "sessions", "fixture", tmp_path / "tools")
    runtime.sockets = tmp_path / "sockets"
    directory = runtime.root / "viewer"
    directory.mkdir(parents=True)
    launch = directory / "launch.json"
    launch.write_text("private launch configuration")
    connection = runtime.socket("viewer").parent
    connection.mkdir(parents=True)
    target = tmp_path / "preserved.txt"
    target.write_text("Keep this host file")
    (directory / "runtime.log").symlink_to(target)
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        return "container" if args[0] == "ps" else ""

    def logs(*args, **kwargs):
        if log_failure:
            raise subprocess.TimeoutExpired("docker logs", 30)
        return SimpleNamespace(stdout="Viewer output", stderr="")

    monkeypatch.setattr(runtime, "run", run)
    monkeypatch.setattr(subprocess, "run", logs)
    runtime.stop("viewer")
    assert calls[-1] == ("rm", "-f", runtime.name("viewer"))
    assert not launch.exists()
    assert not connection.exists()
    assert target.read_text() == "Keep this host file"
    if not log_failure:
        log = directory / "runtime.log"
        assert not log.is_symlink()
        assert log.read_text() == "Viewer output"
        assert stat.S_IMODE(log.stat().st_mode) == 0o600


@pytest.mark.parametrize("claimed", ["symlink", "dangling", "shared", "other_account", "file"])
def test_start_refuses_a_socket_directory_claimed_by_another_account(
    tmp_path, monkeypatch, claimed
):
    from monailabel.core.errors import DomainError
    from monailabel.viewers import browser_desktop

    runtime = BrowserDesktop(tmp_path / "sessions", "fixture", tmp_path / "tools")
    runtime.sockets = tmp_path / "sockets"
    elsewhere = tmp_path / "elsewhere"
    if claimed == "symlink":
        elsewhere.mkdir(mode=0o700)
        runtime.sockets.symlink_to(elsewhere)
    elif claimed == "dangling":
        runtime.sockets.symlink_to(elsewhere)
    elif claimed == "shared":
        runtime.sockets.mkdir()
        runtime.sockets.chmod(0o755)
    elif claimed == "file":
        runtime.sockets.touch()
    else:
        uid = browser_desktop.os.getuid()
        monkeypatch.setattr(browser_desktop.os, "getuid", lambda: uid + 1)
    # Nothing is provisioned, created or mounted once the check fails.
    monkeypatch.setattr(runtime, "prepare", lambda progress: pytest.fail("provisioned"))
    with pytest.raises(DomainError, match="not private"):
        runtime.start("viewer", "slicer", {}, lambda message: None)
    assert not (runtime.root / "viewer").exists()
    assert not elsewhere.exists() or not list(elsewhere.iterdir())
    if claimed in {"symlink", "shared", "other_account"}:
        with pytest.raises(DomainError, match="not private"):
            runtime.private_sockets()


def test_socket_directory_needs_a_parent_that_others_cannot_rearrange(tmp_path):
    from monailabel.core.errors import DomainError

    runtime = BrowserDesktop(tmp_path / "sessions", "fixture", tmp_path / "tools")
    shared = tmp_path / "shared"
    shared.mkdir()
    runtime.sockets = shared / "sockets"
    runtime.private_sockets(create=True)
    # Anyone who can write the parent could swap the checked directory for their own.
    shared.chmod(0o777)
    with pytest.raises(DomainError, match="not private"):
        runtime.private_sockets()
    # A sticky directory such as /tmp lets each account rename only its own entries.
    shared.chmod(0o1777)
    runtime.private_sockets()


@pytest.mark.parametrize("planted", ["link", "file", "missing"])
def test_display_connects_only_to_the_desktops_own_socket(tmp_path, planted, monkeypatch):
    import socketserver
    import threading

    from monailabel.core.errors import DomainError

    class Other(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.sendall(b"another service")

    # AF_UNIX limits the address length, even if pytest uses a long temp root.
    monkeypatch.chdir(tmp_path)
    runtime = BrowserDesktop(tmp_path / "sessions", "fixture", tmp_path / "tools")
    runtime.sockets = Path("sockets")
    runtime.private_sockets(create=True)
    entry = runtime.socket("viewer")
    entry.parent.mkdir(mode=0o700)
    elsewhere = Path("service.sock")
    with socketserver.ThreadingUnixStreamServer(str(elsewhere), Other) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            # The viewer can write its socket directory, so it can plant anything there.
            if planted == "link":
                entry.symlink_to(elsewhere.absolute())
            elif planted == "file":
                entry.touch()
            with pytest.raises((DomainError, OSError)):
                runtime.display_socket("viewer")
            # The desktop's own display server is reached as before.
            entry.unlink(missing_ok=True)
            with socketserver.ThreadingUnixStreamServer(str(entry), Other) as display:
                threading.Thread(target=display.handle_request, daemon=True).start()
                connection = runtime.display_socket("viewer")
                try:
                    connection.setblocking(True)
                    assert connection.recv(64) == b"another service"
                finally:
                    connection.close()
        finally:
            server.shutdown()
            worker.join()


def test_unused_socket_directory_is_not_created_by_a_display_check(tmp_path):
    runtime = BrowserDesktop(tmp_path / "sessions", "fixture", tmp_path / "tools")
    runtime.sockets = tmp_path / "sockets"
    runtime.private_sockets()
    assert not runtime.sockets.exists()


def started(tmp_path, monkeypatch, viewer="slicer", executable="slicer/Slicer", during=None):
    """Start a desktop with Docker replaced: the runtime and the arguments of its run.

    `during` is called with the arguments while the replaced Docker creates the container.
    """
    monkeypatch.setenv("MONAILABEL_DESKTOP_SOCKET_DIR", str(tmp_path / "socket-mount"))
    monkeypatch.delenv("MONAILABEL_DESKTOP_NETWORK", raising=False)
    runtime = BrowserDesktop(
        tmp_path / "workspace/sessions",
        "fixture",
        tmp_path / "tools",
        serve_api=lambda identifier, path: None,
    )
    assert runtime.sockets.is_relative_to(tmp_path / "socket-mount")
    path = tmp_path / "tools" / executable
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    monkeypatch.setattr(runtime, "prepare", lambda progress: "fixture-image")
    monkeypatch.setattr(
        runtime.viewers,
        "ensure",
        lambda *args, **kwargs: SimpleNamespace(executable=str(path)),
    )
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        if args[0] == "ps":
            # Docker lists what its containers mount: here, what the one above was given.
            return ",".join(a.rsplit(":", 2)[0] for a in calls[0] if a.endswith((":ro", ":rw")))
        if during:
            during(args)
        (runtime.root / "viewer/started").touch()
        runtime.socket("viewer").touch()
        return ""

    monkeypatch.setattr(runtime, "run", run)
    monkeypatch.setattr(runtime, "running", lambda identifier: True)
    runtime.start("viewer", viewer, {"url": "http://127.0.0.1:8000"}, lambda message: None)
    return runtime, calls[0]


def memory_folders(run):
    return [run[index + 1] for index, argument in enumerate(run) if argument == "--tmpfs"]


def test_server_container_stages_host_visible_bridges(tmp_path, monkeypatch):
    from monailabel.viewers.browser_desktop import RESOURCES

    runtime, run = started(tmp_path, monkeypatch)
    mount = next(arg for arg in run if arg.endswith(":/bridges:ro"))
    # The server container and the desktop see the API socket at the same host path.
    assert f"{tmp_path}/socket-mount/monailabel-desktop-fixture/viewer-api:/api:ro" in run
    from pathlib import Path

    assert stat.S_IMODE(runtime.sockets.stat().st_mode) == 0o700
    bridges = Path(mount.removesuffix(":/bridges:ro"))
    assert bridges.is_relative_to(runtime.viewers.root)
    assert bridges != RESOURCES
    assert (bridges / "slicer_bridge.py").read_bytes() == (
        RESOURCES / "slicer_bridge.py"
    ).read_bytes()


def test_slicer_desktop_keeps_its_settings_to_itself_and_checks_for_no_updates(
    tmp_path, monkeypatch
):
    runtime, run = started(tmp_path, monkeypatch)
    installation = tmp_path / "tools/slicer"
    # Slicer writes a release's settings inside its installation. That stays read-only;
    # the one folder is the desktop's own, in memory, and belongs to the viewer's account.
    assert f"{installation}:/viewer:ro" in run
    own = [folder.split(":") for folder in memory_folders(run) if folder.startswith("/viewer")]
    assert [place for place, _ in own] == ["/viewer/slicer.org"]
    assert {"rw", f"uid={os.getuid()}", f"gid={os.getgid()}"} <= set(own[0][1].split(","))
    # Docker needs the folder to mount on. Nothing is put in the installation's copy.
    assert list((installation / "slicer.org").iterdir()) == []
    settings = configparser.ConfigParser()
    # Slicer reads these names as they are written.
    settings.optionxform = str
    settings.read(runtime.root / "viewer/.config/slicer.org/Slicer.ini")
    assert settings["ApplicationUpdate"]["AutoUpdateCheck"] == "false"
    assert settings["Extensions"]["AutoUpdateCheck"] == "false"


def test_slicer_desktop_starts_in_an_installation_it_cannot_prepare(tmp_path, monkeypatch):
    # Stands for an installation this account cannot write: the folder cannot be made.
    installation = tmp_path / "tools/slicer"
    installation.mkdir(parents=True)
    (installation / "slicer.org").touch()
    _, run = started(tmp_path, monkeypatch)
    assert memory_folders(run) == ["/tmp:rw,nosuid,size=1g"]


def test_other_viewers_get_no_slicer_settings(tmp_path, monkeypatch):
    runtime, run = started(tmp_path, monkeypatch, "qupath", "qupath/bin/QuPath")
    assert memory_folders(run) == ["/tmp:rw,nosuid,size=1g"]
    assert not (tmp_path / "tools/qupath/slicer.org").exists()
    assert not (runtime.root / "viewer/.config").exists()


def earlier_build(tmp_path, digit, lock=True):
    """The staged bridge folder of an earlier build, as a start leaves it."""
    folder = tmp_path / "tools/desktop" / ("bridges-" + digit * 20)
    folder.mkdir(parents=True)
    (folder / "slicer_bridge.py").write_text("An earlier build")
    if lock:
        folder.with_name(folder.name + ".lock").touch()
    return folder


def whole(folder):
    lock = folder.with_name(folder.name + ".lock")
    return (folder / "slicer_bridge.py").read_text() == "An earlier build" and lock.is_file()


def cleaned(tmp_path, monkeypatch, mounts=(), listing=None):
    """Remove unused bridge folders with Docker replaced: the current folder and the calls."""
    runtime = BrowserDesktop(tmp_path / "sessions", "fixture", tmp_path / "tools")
    current = tmp_path / "tools/desktop" / ("bridges-" + "c" * 20)
    current.mkdir(parents=True, exist_ok=True)
    (current / "slicer_bridge.py").write_text("The current build")
    current.with_name(current.name + ".lock").touch()
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        if listing:
            return listing()
        # One line for each container, with the folders it mounts.
        return f"{tmp_path}/sessions/viewer,{current}\n" + "".join(f"{m}\n" for m in mounts)

    monkeypatch.setattr(runtime, "run", run)
    runtime.remove_unused_bridges(current)
    return current, calls


def test_unused_bridge_folders_of_earlier_builds_are_removed(tmp_path, monkeypatch):
    for digit in "ab":
        earlier_build(tmp_path, digit)
    earlier_build(tmp_path, "d", lock=False)
    # A lock whose folder is gone, as an interrupted start leaves it.
    (tmp_path / "tools/desktop" / ("bridges-" + "e" * 20 + ".lock")).touch()
    current, calls = cleaned(tmp_path, monkeypatch)
    assert sorted(path.name for path in current.parent.iterdir()) == [
        current.name,
        current.name + ".lock",
    ]
    assert (current / "slicer_bridge.py").read_text() == "The current build"
    # Every container is asked for, whatever its state, with its mounts written out in full.
    assert calls == [("ps", "--all", "--no-trunc", "--format", "{{.Mounts}}")]


def test_many_earlier_builds_are_removed_a_few_locks_at_a_time(tmp_path, monkeypatch):
    from filelock import FileLock, Timeout

    directory = tmp_path / "tools/desktop"
    folders = [directory / f"bridges-{index:020x}" for index in range(70)]
    for folder in folders:
        folder.mkdir(parents=True)
        folder.with_name(folder.name + ".lock").touch()
    held = []

    def listing():
        taken = 0
        for lock in directory.glob("bridges-*.lock"):
            try:
                with FileLock(str(lock), timeout=0):
                    pass
            except Timeout:
                taken += 1
        held.append(taken)
        return f"{directory}/bridges-{'c' * 20}\n"

    current, _ = cleaned(tmp_path, monkeypatch, listing=listing)
    assert not any(folder.exists() for folder in folders)
    assert len(list(current.parent.iterdir())) == 2
    # Each lock is an open file, and a server needs most of its files for its own work.
    assert held == [32, 32, 6]


def test_bridge_folders_in_use_are_kept(tmp_path, monkeypatch):
    from filelock import FileLock

    mounted = earlier_build(tmp_path, "a")
    # Another server reaches the same tools directory by another path.
    aliased = earlier_build(tmp_path, "b")
    locked = earlier_build(tmp_path, "d")
    unused = earlier_build(tmp_path, "e")
    # A server that is staging this folder, or starting a desktop from it, holds its lock.
    with FileLock(str(locked) + ".lock", timeout=0):
        current, _ = cleaned(
            tmp_path,
            monkeypatch,
            mounts=[f"/tmp/api,{mounted}", f"/home/user/.cache/tools/desktop/{aliased.name}"],
        )
        assert whole(locked)
    assert whole(mounted) and whole(aliased) and whole(locked)
    assert (current / "slicer_bridge.py").read_text() == "The current build"
    assert not unused.exists() and not unused.with_name(unused.name + ".lock").exists()


def test_only_bridge_folders_and_their_locks_are_removed(tmp_path, monkeypatch):
    directory = tmp_path / "tools/desktop"
    (directory / "novnc-1.6.0").mkdir(parents=True)
    (directory / "novnc-1.6.0/vnc.html").touch()
    (directory / "setup.lock").touch()
    for name in (
        "bridges-" + "a" * 19,
        "bridges-" + "a" * 21,
        "bridges-" + "A" * 20,
        "bridges-" + "g" * 20,
        "bridges-" + "a" * 20 + ".old",
        "Bridges-" + "a" * 20,
        "old-bridges-" + "a" * 20,
        "tmpk3v9x2",
    ):
        (directory / name).mkdir()
        (directory / name / "kept.txt").touch()
        (directory / (name + ".lock")).touch()
    # A file where a folder would be, and a folder where a lock would be.
    (directory / ("bridges-" + "b" * 20)).write_text("Not a folder")
    (directory / ("bridges-" + "b" * 20 + ".lock")).touch()
    earlier_build(tmp_path, "d", lock=False).with_name("bridges-" + "d" * 20 + ".lock").mkdir()
    before = sorted(path.relative_to(directory) for path in directory.rglob("*"))
    current, calls = cleaned(tmp_path, monkeypatch)
    after = sorted(path.relative_to(directory) for path in directory.rglob("*"))
    assert [path for path in after if path.parts[0] not in {current.name, current.name + ".lock"}]
    assert [path for path in after if not path.parts[0].startswith(current.name)] == before
    # Nothing here is a build's folder, so Docker is not asked what is in use.
    assert calls == []


def test_links_under_bridge_names_are_not_followed(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept.txt").write_text("Keep this host file")
    directory = tmp_path / "tools/desktop"
    directory.mkdir(parents=True)
    link = directory / ("bridges-" + "a" * 20)
    link.symlink_to(outside, target_is_directory=True)
    link.with_name(link.name + ".lock").touch()
    dangling = directory / ("bridges-" + "b" * 20)
    dangling.symlink_to(tmp_path / "missing")
    # A real folder whose lock is a link: taking the lock would write outside.
    guarded = earlier_build(tmp_path, "d", lock=False)
    guarded.with_name(guarded.name + ".lock").symlink_to(outside / "kept.txt")
    # A removed folder gives up its links, never what they point to.
    holding = earlier_build(tmp_path, "e")
    (holding / "link").symlink_to(outside, target_is_directory=True)
    cleaned(tmp_path, monkeypatch)
    assert link.is_symlink() and link.with_name(link.name + ".lock").is_file()
    assert dangling.is_symlink()
    assert (guarded / "slicer_bridge.py").is_file()
    assert guarded.with_name(guarded.name + ".lock").is_symlink()
    assert not holding.exists()
    assert [path.name for path in outside.iterdir()] == ["kept.txt"]
    assert (outside / "kept.txt").read_text() == "Keep this host file"
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("answer", ["refused", "broken", "nothing", "other mounts"])
def test_bridge_folders_are_kept_when_docker_does_not_show_what_is_in_use(
    tmp_path, monkeypatch, answer
):
    from monailabel.core.errors import DomainError

    earlier = earlier_build(tmp_path, "a")

    def listing():
        if answer == "refused":
            raise DomainError("Browser desktop setup failed.", status=503)
        if answer == "broken":
            raise RuntimeError("Unexpected")
        # A container engine that lists something else than the folders in use: this
        # desktop's own folder, which a container mounts by now, is not in its answer.
        return "" if answer == "nothing" else "/session,/bridges,/api\n"

    # The start that asked goes on: nothing is raised.
    current, calls = cleaned(tmp_path, monkeypatch, listing=listing)
    assert len(calls) == 1
    assert whole(earlier)
    assert (current / "slicer_bridge.py").read_text() == "The current build"


def test_a_bridge_folder_that_cannot_be_removed_stays_whole(tmp_path, monkeypatch):
    from pathlib import Path

    stuck, other = earlier_build(tmp_path, "a"), earlier_build(tmp_path, "b")
    (stuck / "qupath").mkdir()
    (stuck / "qupath/MonaiLabelExtension.groovy").touch()
    rename = Path.rename

    def refuse(self, target):
        if self == stuck:
            raise PermissionError(13, "Permission denied")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", refuse)
    current, _ = cleaned(tmp_path, monkeypatch)
    assert whole(stuck) and (stuck / "qupath/MonaiLabelExtension.groovy").is_file()
    assert not other.exists()
    # Nothing is left behind from the attempt.
    assert sorted(path.name for path in current.parent.iterdir()) == sorted(
        [current.name, current.name + ".lock", stuck.name, stuck.name + ".lock"]
    )


def test_start_holds_its_bridge_folder_until_a_container_mounts_it(tmp_path, monkeypatch):
    from filelock import FileLock, Timeout

    earlier = earlier_build(tmp_path, "a")
    seen = []

    def during(arguments):
        mount = next(arg for arg in arguments if arg.endswith(":/bridges:ro"))
        lock = mount.removesuffix(":/bridges:ro") + ".lock"
        # Another server cannot take the lock, so it leaves the folder alone.
        with pytest.raises(Timeout), FileLock(lock, timeout=0):
            pass
        # The earlier folders are removed only once Docker can list this one as mounted.
        seen.append(whole(earlier))

    runtime, run = started(tmp_path, monkeypatch, during=during)
    assert seen == [True]
    bridges = next(arg for arg in run if arg.endswith(":/bridges:ro")).removesuffix(":/bridges:ro")
    with FileLock(bridges + ".lock", timeout=0):
        pass
    assert not earlier.exists() and not earlier.with_name(earlier.name + ".lock").exists()
    assert sorted(path.name for path in (tmp_path / "tools/desktop").iterdir()) == sorted(
        [bridges.rsplit("/", 1)[1], bridges.rsplit("/", 1)[1] + ".lock"]
    )


def test_start_from_a_staged_folder_removes_nothing(tmp_path, monkeypatch):
    runtime, run = started(tmp_path, monkeypatch)
    earlier = earlier_build(tmp_path, "a")
    calls = []

    def docker(*args, **kwargs):
        calls.append(args[0])
        (runtime.root / "second/started").touch()
        runtime.socket("second").touch()
        return ""

    monkeypatch.setattr(runtime, "run", docker)
    runtime.start("second", "slicer", {"url": "http://127.0.0.1:8000"}, lambda message: None)
    # Folders are looked through when a new one is staged, not at every start.
    assert calls == ["run"] and whole(earlier)
