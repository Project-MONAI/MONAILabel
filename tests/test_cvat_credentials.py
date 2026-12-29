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

"""The managed CVAT stack's own services take passwords made for each installation."""

import os
import re
import shutil
import stat
import subprocess
import sys

import pytest
import yaml

from monailabel.core.errors import DomainError
from monailabel.viewers import cvat_runtime
from monailabel.viewers.cvat_runtime import (
    CREDENTIALS,
    VERSION,
    CvatManager,
    new_credentials,
    stack_credentials,
)

COMPOSE = cvat_runtime.RESOURCES / "compose.yaml"
BACKENDS = ("server", "importer", "chunks", "utilities")


@pytest.fixture
def compose():
    return yaml.safe_load(COMPOSE.read_text())


def written(path, values, mode=0o600):
    path.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    path.chmod(mode)
    return values


def refusal(refused, caplog, path, tmp_path, values=()):
    """What the page is told: the place in words. The path is in the server log alone."""
    message = str(refused.value)
    assert refused.value.status == 503
    assert (
        "They are kept in the file credentials.env in the CVAT folder of MONAI Label's cache "
        "on the server." in message
    )
    assert str(path) not in message and str(tmp_path) not in message
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == cvat_runtime.__name__ and record.levelname == "WARNING"
    ]
    assert len(lines) == 1 and lines[0].endswith(f": {path}")
    # Neither text has anything that was read from the file.
    assert not any(value and value in message + caplog.text for value in values)
    caplog.clear()
    return message


# Generation and storage


def test_passwords_are_generated_once_and_reused(tmp_path):
    path = tmp_path / "credentials.env"
    first = stack_credentials(path)
    assert set(first) == set(CREDENTIALS)
    # 32 random bytes each, and no two services share one.
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{43}", value) for value in first.values())
    assert len(set(first.values())) == len(CREDENTIALS)
    content = path.read_bytes()
    assert stack_credentials(path) == first
    assert stack_credentials(path) == first
    assert path.read_bytes() == content
    # Compose reads the same lines.
    assert dict(line.split("=", 1) for line in content.decode().splitlines()) == first


def test_each_installation_has_its_own_passwords(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = stack_credentials(tmp_path / "a" / "credentials.env")
    other = stack_credentials(tmp_path / "b" / "credentials.env")
    assert not set(one.values()) & set(other.values())


def test_the_file_is_private_from_the_moment_it_exists(tmp_path, monkeypatch):
    path = tmp_path / "credentials.env"
    modes = []
    link = os.link

    def watched(source, target):
        # What is linked into place is already complete and already private.
        details = os.stat(source)
        modes.append((stat.S_IMODE(details.st_mode), details.st_size))
        link(source, target)

    monkeypatch.setattr(cvat_runtime.os, "link", watched)
    # A permissive umask must not widen it.
    previous = os.umask(0)
    try:
        values = stack_credentials(path)
    finally:
        os.umask(previous)
    assert modes == [(0o600, len(path.read_bytes()))]
    details = path.stat()
    assert stat.S_IMODE(details.st_mode) == 0o600 and details.st_uid == os.geteuid()
    assert stat.S_ISREG(path.lstat().st_mode) and details.st_nlink == 1
    # Nothing else is left beside it to read.
    assert [entry.name for entry in tmp_path.iterdir()] == ["credentials.env"]
    assert all(value in path.read_text() for value in values.values())


def test_passwords_another_process_just_saved_are_kept(tmp_path, monkeypatch):
    path = tmp_path / "credentials.env"
    theirs = new_credentials()
    ours = new_credentials()

    def generate():
        # The other process finishes between our look and our write.
        written(path, theirs)
        return ours

    monkeypatch.setattr(cvat_runtime, "new_credentials", generate)
    assert stack_credentials(path) == theirs
    assert not any(value in path.read_text() for value in ours.values())
    assert [entry.name for entry in tmp_path.iterdir()] == ["credentials.env"]


def test_a_failed_write_leaves_no_partial_file(tmp_path, monkeypatch):
    path = tmp_path / "credentials.env"

    def full(_descriptor):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cvat_runtime.os, "fsync", full)
    with pytest.raises(OSError):
        stack_credentials(path)
    assert list(tmp_path.iterdir()) == []


def test_passwords_that_did_not_reach_the_file_are_refused(tmp_path, monkeypatch, caplog):
    path = tmp_path / "credentials.env"
    # The file is gone again before it is read back.
    monkeypatch.setattr(cvat_runtime.os, "link", lambda source, target: None)
    with pytest.raises(DomainError, match="could not be saved") as refused:
        stack_credentials(path)
    assert refusal(refused, caplog, path, tmp_path).endswith("Open the editor again.")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o620, 0o602, 0o660, 0o644, 0o666])
def test_a_file_other_accounts_can_read_or_change_is_refused(tmp_path, mode, caplog):
    path = tmp_path / "credentials.env"
    values = written(path, new_credentials(), mode)
    content = path.read_bytes()
    with pytest.raises(DomainError, match="only the account") as refused:
        stack_credentials(path)
    refusal(refused, caplog, path, tmp_path, values.values())
    # It is neither trusted nor quietly replaced.
    assert path.read_bytes() == content and stat.S_IMODE(path.stat().st_mode) == mode


def test_a_file_of_another_account_is_refused(tmp_path, monkeypatch, caplog):
    path = tmp_path / "credentials.env"
    values = written(path, new_credentials())
    someone_else = os.geteuid() + 1
    monkeypatch.setattr(cvat_runtime.os, "geteuid", lambda: someone_else)
    with pytest.raises(DomainError, match="only the account") as refused:
        stack_credentials(path)
    refusal(refused, caplog, path, tmp_path, values.values())


def test_a_link_in_place_of_the_file_is_not_followed(tmp_path, caplog):
    elsewhere = tmp_path / "elsewhere.env"
    values = written(elsewhere, new_credentials())
    path = tmp_path / "credentials.env"
    path.symlink_to(elsewhere)
    with pytest.raises(DomainError, match="cannot be read safely") as refused:
        stack_credentials(path)
    # The log names the link, not the file it points to.
    refusal(refused, caplog, path, tmp_path, values.values())

    # A link to nothing is not written through either.
    absent = tmp_path / "absent.env"
    path.unlink()
    path.symlink_to(absent)
    with pytest.raises(DomainError, match="cannot be read safely") as refused:
        stack_credentials(path)
    refusal(refused, caplog, path, tmp_path)
    assert not absent.exists() and path.is_symlink()


def test_a_directory_or_pipe_in_place_of_the_file_is_refused(tmp_path, caplog):
    path = tmp_path / "credentials.env"
    path.mkdir(mode=0o700)
    with pytest.raises(DomainError, match="only the account") as refused:
        stack_credentials(path)
    refusal(refused, caplog, path, tmp_path)
    path.rmdir()
    os.mkfifo(path, 0o600)
    # Nobody writes to the pipe: a read that waited for one would never return.
    with pytest.raises(DomainError, match="only the account") as refused:
        stack_credentials(path)
    refusal(refused, caplog, path, tmp_path)


@pytest.mark.parametrize(
    "damage",
    [
        lambda values: {k: v for k, v in values.items() if k != CREDENTIALS[0]},
        lambda values: values | {CREDENTIALS[1]: ""},
        lambda values: values | {CREDENTIALS[1]: "short"},
        lambda values: values | {CREDENTIALS[2]: values[CREDENTIALS[2]] + " $(id)"},
        lambda values: values | {CREDENTIALS[2]: "'" + values[CREDENTIALS[2]] + "'"},
        lambda values: values | {"COMPOSE_FILE": "/tmp/other.yaml" + "x" * 32},
        lambda values: {},
    ],
)
def test_an_incomplete_or_altered_file_is_refused_without_quoting_it(tmp_path, damage, caplog):
    path = tmp_path / "credentials.env"
    good = new_credentials()
    values = written(path, damage(good))
    content = path.read_bytes()
    with pytest.raises(DomainError, match="incomplete") as refused:
        stack_credentials(path)
    message = refusal(refused, caplog, path, tmp_path, values.values())
    assert message.endswith(
        "To have new passwords generated, delete that file and open the editor again. "
        "Saved drafts are kept."
    )
    assert path.read_bytes() == content


def test_deleting_the_file_is_the_way_to_new_passwords(tmp_path):
    path = tmp_path / "credentials.env"
    first = stack_credentials(path)
    path.unlink()
    second = stack_credentials(path)
    assert not set(first.values()) & set(second.values())
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


# The Compose file


def test_the_compose_file_holds_no_password_of_its_own(compose):
    text = COMPOSE.read_text()
    required = {
        name: "${" + name + ":?Set the CVAT service passwords described in docs/video.md}"
        for name in CREDENTIALS
    }
    # Each password is a reference that has no default and stops Compose when unset.
    assert set(re.findall(r"\$\{(MONAILABEL_CVAT_\w+_PASSWORD)[^}]*\}", text)) == set(CREDENTIALS)
    assert sorted(re.findall(r"\$\{MONAILABEL_CVAT_\w+_PASSWORD[^}]*\}", text)) == sorted(
        required.values()
    )
    database, queue, cache = (required[name] for name in CREDENTIALS)
    seen = 0
    for name, service in compose["services"].items():
        for key, value in (service.get("environment") or {}).items():
            if "PASSWORD" in key or "SECRET" in key or "TOKEN" in key:
                seen += 1
                assert value in required.values(), (name, key)
    assert seen == 4 * len(BACKENDS) + 3
    for name in BACKENDS:
        environment = compose["services"][name]["environment"]
        assert environment["CVAT_POSTGRES_PASSWORD"] == database
        assert environment["CVAT_REDIS_INMEM_PASSWORD"] == queue
        assert environment["RQ_REDIS_PASSWORD"] == queue
        assert environment["CVAT_REDIS_ONDISK_PASSWORD"] == cache
    services = compose["services"]
    assert services["database"]["environment"]["POSTGRES_PASSWORD"] == database
    assert services["redis"]["environment"] == {"REDIS_PASSWORD": queue}
    assert services["cache"]["environment"] == {"KVROCKS_PASSWORD": cache}
    # The database no longer lets every address in without one.
    assert "POSTGRES_HOST_AUTH_METHOD" not in text


def test_no_service_is_started_with_a_password_as_an_argument(compose):
    services = compose["services"]
    scripts = {
        "database": services["database"]["entrypoint"],
        "redis": services["redis"]["command"],
        "cache": services["cache"]["entrypoint"],
    }
    for name, command in scripts.items():
        assert command[:2] == ["sh", "-c"] and len(command) == 3, name
        script = command[2].replace("\\\n", " ")
        # What stays running is started without any variable in its arguments.
        final = [line.strip() for line in script.splitlines() if line.strip()][-1]
        assert final.startswith("exec ") and "$" not in final, name
        assert "requirepass" not in final and "PASSWORD" not in final, name
    assert "exec docker-entrypoint.sh redis-server /tmp/redis.conf" in scripts["redis"][2]
    assert "exec kvrocks -c /tmp/kvrocks.conf" in scripts["cache"][2]
    # Redis and Kvrocks read theirs from a file only their own account can read.
    for name, variable in (("redis", "$$REDIS_PASSWORD"), ("cache", "$$KVROCKS_PASSWORD")):
        script = scripts[name][2]
        assert script.startswith("umask 077\n"), name
        (line,) = [line for line in script.splitlines() if variable in line]
        assert line.startswith("printf ") and re.search(r">>? /tmp/\w+\.conf$", line), name
    for name, service in services.items():
        for part in ("command", "entrypoint"):
            value = service.get(part)
            words = value if isinstance(value, list) else str(value or "").split()
            assert not any(str(word).startswith("--requirepass") for word in words), name
            assert not any(str(word).startswith("--password") for word in words), name


def test_the_scheduler_takes_the_queue_password_from_its_environment(compose):
    """CVAT's own file passes `--password` to the scheduler, where `ps` shows it."""
    utilities = compose["services"]["utilities"]
    assert utilities["configs"] == [
        {"source": "scheduler", "target": "/opt/cvat/supervisord/reusable/rqscheduler.conf"}
    ]
    content = compose["configs"]["scheduler"]["content"]
    assert "python3 /opt/cvat/rqscheduler.py" in content
    assert "password" not in content.lower() and "PASSWORD" not in content
    # The scheduler falls back to this variable when given no option.
    assert utilities["environment"]["RQ_REDIS_PASSWORD"].startswith(
        "${MONAILABEL_CVAT_REDIS_PASSWORD:?"
    )
    # Only the utilities worker runs the scheduler, and no host file is mounted for it.
    assert [name for name, service in compose["services"].items() if "configs" in service] == [
        "utilities"
    ]


def test_only_loopback_ports_are_published(compose):
    published = {
        name: service["ports"]
        for name, service in compose["services"].items()
        if "ports" in service
    }
    assert set(published) == {"server", "gateway"}
    for name, ports in published.items():
        assert len(ports) == 1 and ports[0].startswith("127.0.0.1:"), name
    # The database, queue, cache and permission service publish nothing at all.
    for name in ("database", "redis", "cache", "opa", "importer", "chunks", "utilities", "ui"):
        service = compose["services"][name]
        assert "ports" not in service and "network_mode" not in service, name


needs_docker = pytest.mark.skipif(not shutil.which("docker"), reason="needs the Docker CLI")


@needs_docker
def test_compose_refuses_to_start_without_passwords():
    environment = {k: v for k, v in os.environ.items() if k not in CREDENTIALS}
    command = ["docker", "compose", "-p", "monailabel-cvat-check", "-f", str(COMPOSE), "config"]
    refused = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60)
    assert refused.returncode != 0
    assert "Set the CVAT service passwords described in docs/video.md" in refused.stderr
    for missing in CREDENTIALS:
        partial = environment | {name: "x" * 43 for name in CREDENTIALS if name != missing}
        again = subprocess.run(command, env=partial, capture_output=True, text=True, timeout=60)
        assert again.returncode != 0 and missing in again.stderr
    # An empty value is no password either.
    empty = environment | dict.fromkeys(CREDENTIALS, "")
    assert subprocess.run(command, env=empty, capture_output=True, timeout=60).returncode != 0


@needs_docker
def test_the_rendered_stack_publishes_loopback_only_and_uses_the_given_passwords():
    values = new_credentials()
    environment = os.environ | values
    rendered = subprocess.run(
        ["docker", "compose", "-p", "monailabel-cvat-check", "-f", str(COMPOSE), "config"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    stack = yaml.safe_load(rendered.stdout)
    ports = [port for service in stack["services"].values() for port in service.get("ports", [])]
    assert len(ports) == 2 and all(port["host_ip"] == "127.0.0.1" for port in ports)
    database, queue, cache = (values[name] for name in CREDENTIALS)
    assert stack["services"]["database"]["environment"]["POSTGRES_PASSWORD"] == database
    for name in BACKENDS:
        environment = stack["services"][name]["environment"]
        assert environment["CVAT_POSTGRES_PASSWORD"] == database
        assert environment["CVAT_REDIS_INMEM_PASSWORD"] == queue
        assert environment["CVAT_REDIS_ONDISK_PASSWORD"] == cache
    # The scripts reach the containers with their own variables intact.
    queue_start = stack["services"]["redis"]["command"][2].replace("$$", "$")
    assert '"$REDIS_PASSWORD" > /tmp/redis.conf' in queue_start
    for name in ("database", "redis", "cache"):
        text = yaml.safe_dump(stack["services"][name] | {"environment": {}})
        assert not any(value in text for value in values.values()), name


# An installation made before there were passwords


def database_start(compose, tmp_path, *, hba, password, version="15\n", failing=False):
    """Run the database service's start script against a data directory of files."""
    script = compose["services"]["database"]["entrypoint"][2].replace("$$", "$")
    tools = tmp_path / "tools"
    record = tmp_path / "record"
    data = tmp_path / "data"
    for directory in (tools, record, data):
        directory.mkdir(exist_ok=True)
    for name, body in {
        # Stands in for dropping privileges: runs the rest as the same account.
        "su-exec": 'echo "$1" >> "$RECORD/accounts"\nshift\nexec "$@"\n',
        "postgres": (
            'echo "$*" >> "$RECORD/postgres.arguments"\n'
            'cat >> "$RECORD/postgres.input"\n'
            "echo 'backend> statement and its password echoed by the server'\n"
            "echo 'STATEMENT: echoed on the error stream too' >&2\n"
            'exit "${POSTGRES_EXIT:-0}"\n'
        ),
        "docker-entrypoint.sh": (
            'echo "$*" > "$RECORD/started"\n'
            'if [ -f "$PGDATA/pg_hba.conf" ]; then cat "$PGDATA/pg_hba.conf" > "$RECORD/hba"; fi\n'
        ),
    }.items():
        (tools / name).write_text("#!/bin/sh\n" + body)
        (tools / name).chmod(0o755)
    if version:
        (data / "PG_VERSION").write_text(version)
    if hba is not None:
        (data / "pg_hba.conf").write_text(hba)
        (data / "pg_hba.conf").chmod(0o600)
    result = subprocess.run(
        ["sh", "-c", script],
        env={
            "PATH": f"{tools}:{os.environ['PATH']}",
            "PGDATA": str(data),
            "POSTGRES_PASSWORD": password,
            "POSTGRES_DB": "cvat",
            "RECORD": str(record),
            "POSTGRES_EXIT": "1" if failing else "0",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result, record, data


# What `postgres:15-alpine` wrote for the earlier Compose file, which asked for `trust`.
EARLIER = (
    "# TYPE  DATABASE        USER            ADDRESS                 METHOD\n"
    "local   all             all                                     trust\n"
    "host    all             all             127.0.0.1/32            trust\n"
    "host    all             all             ::1/128                 trust\n"
    "local   replication     all                                     trust\n"
    "\n"
    "host all all all trust\n"
)
linux = pytest.mark.skipif(sys.platform != "linux", reason="runs the container's shell script")


@linux
def test_an_earlier_database_gets_its_password_before_it_listens(compose, tmp_path):
    password = new_credentials()[CREDENTIALS[0]]
    result, record, data = database_start(compose, tmp_path, hba=EARLIER, password=password)
    assert result.returncode == 0
    # Nothing reaches the container's log, not even what the database echoes back.
    assert result.stdout == "" and result.stderr == ""
    # The password goes in on standard input, to a database that is not on the network.
    assert (record / "postgres.input").read_text() == (
        f"ALTER ROLE CURRENT_USER PASSWORD '{password}'\n"
    )
    arguments = (record / "postgres.arguments").read_text()
    assert arguments == f"--single -D {data} postgres\n" and password not in arguments
    assert (record / "accounts").read_text().split() == ["postgres", "postgres"]
    # By the time the database starts for real, other addresses need the password.
    assert (record / "started").read_text() == "postgres\n"
    expected = EARLIER.replace("host all all all trust", "host all all all scram-sha-256")
    assert (record / "hba").read_text() == expected
    assert (data / "pg_hba.conf").read_text() == expected
    assert stat.S_IMODE((data / "pg_hba.conf").stat().st_mode) == 0o600

    # Every later start repeats it without changing anything further.
    again, record, data = database_start(compose, tmp_path, hba=None, password=password)
    assert again.returncode == 0 and (data / "pg_hba.conf").read_text() == expected
    assert (record / "postgres.input").read_text().count("ALTER ROLE") == 2


@linux
def test_new_passwords_reach_a_database_that_already_has_one(compose, tmp_path):
    current = EARLIER.replace("host all all all trust", "host all all all scram-sha-256")
    first, second = (new_credentials()[CREDENTIALS[0]] for _ in range(2))
    database_start(compose, tmp_path, hba=current, password=first)
    result, record, data = database_start(compose, tmp_path, hba=None, password=second)
    assert result.returncode == 0
    assert (record / "postgres.input").read_text().splitlines() == [
        f"ALTER ROLE CURRENT_USER PASSWORD '{first}'",
        f"ALTER ROLE CURRENT_USER PASSWORD '{second}'",
    ]
    assert (data / "pg_hba.conf").read_text() == current


@linux
def test_a_database_whose_password_cannot_be_set_does_not_start(compose, tmp_path):
    password = new_credentials()[CREDENTIALS[0]]
    result, record, data = database_start(
        compose, tmp_path, hba=EARLIER, password=password, failing=True
    )
    assert result.returncode == 1
    assert not (record / "started").exists()
    assert result.stdout == ""
    assert result.stderr == (
        "The database password could not be set, so the database stays stopped.\n"
    )
    assert password not in result.stderr
    assert (data / "pg_hba.conf").read_text() == EARLIER


@linux
def test_a_new_database_is_left_to_the_image(compose, tmp_path):
    """The image sets the password and SCRAM itself when it creates a database."""
    result, record, data = database_start(
        compose, tmp_path, hba=None, password="unused" * 8, version=""
    )
    assert result.returncode == 0 and result.stdout == "" and result.stderr == ""
    assert not (record / "postgres.input").exists()
    assert (record / "started").read_text() == "postgres\n"


@linux
def test_a_quote_in_an_operators_own_password_cannot_end_the_statement(compose, tmp_path):
    password = "it's; DROP ROLE root; --'"
    result, record, _ = database_start(compose, tmp_path, hba=EARLIER, password=password)
    assert result.returncode == 0
    assert (record / "postgres.input").read_text() == (
        "ALTER ROLE CURRENT_USER PASSWORD 'it''s; DROP ROLE root; --'''\n"
    )


# The manager


class Docker:
    """Stands in for the Docker CLI and records everything it is given."""

    def __init__(self, root, version="2.40.3"):
        self.root = root
        self.version = version
        self.calls = []

    def __call__(self, args, *, input=None, environment=None):
        self.calls.append((list(args), input, dict(environment or {})))
        output = ""
        if args[:3] == ["docker", "compose", "version"]:
            output = self.version + "\n"
        elif args[:2] == ["docker", "info"]:
            output = str(self.root) + "\n"
        elif "config" in args:
            output = "cvat/server:v2.86.0\npostgres:15-alpine\n"
        return subprocess.CompletedProcess(args, 0, output, "")

    def everything(self):
        return "\n".join(
            " ".join(args) + "\n" + (input or "") + "\n" + repr(environment)
            for args, input, environment in self.calls
        )


class About:
    status_code = 200

    @staticmethod
    def json():
        return {"version": VERSION}


class Http:
    def __init__(self, **_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    @staticmethod
    def get(_path):
        return About()


@pytest.fixture
def docker(tmp_path, monkeypatch):
    fake = Docker(tmp_path)
    monkeypatch.setattr(cvat_runtime.shutil, "which", lambda _name: "/usr/bin/docker")
    # The images of this machine's architecture are not what these tests are about.
    monkeypatch.setattr(cvat_runtime, "image_environment", dict)
    monkeypatch.setattr(CvatManager, "_run", staticmethod(fake))
    monkeypatch.setattr(cvat_runtime.httpx, "Client", Http)
    return fake


def managed(tmp_path):
    manager = CvatManager(tmp_path / "cache", "0123456789ab")
    # The browser interface is already unpacked, so no image is read for it.
    manager.dist.mkdir(parents=True)
    (manager.dist / "index.html").write_text("<!doctype html>")
    return manager


def test_the_manager_gives_compose_a_file_and_no_password(tmp_path, docker, caplog, capsys):
    manager = managed(tmp_path)
    messages = []
    with caplog.at_level("DEBUG"):
        url = manager.ensure("monailabel_service", "service-account-password", messages.append)
    path = manager.root / "credentials.env"
    values = dict(line.split("=", 1) for line in path.read_text().splitlines())
    assert set(values) == set(CREDENTIALS)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(manager.root.stat().st_mode) == 0o700
    composed = [args for args, _, _ in docker.calls if "-p" in args]
    assert composed and all(
        args[:6]
        == [
            "docker",
            "compose",
            "--env-file",
            str(manager.root / "compose.env"),
            "--env-file",
            str(path),
        ]
        for args in composed
    )
    assert ["up", "-d", "server", "importer", "chunks", "utilities"] in [a[-6:] for a in composed]
    # Not in an argument, not in what a command is sent or given as its environment,
    # and not in anything said or logged.
    shown = "\n".join(
        [docker.everything(), *messages, caplog.text, *capsys.readouterr(), url, repr(manager)]
    )
    assert not any(value in shown for value in values.values())
    assert "credentials.env" in shown
    # The port file beside it stays free of them too.
    assert "PASSWORD" not in (manager.root / "compose.env").read_text()
    assert "PASSWORD" not in (manager.root / "runtime.json").read_text()

    # The next start, and the next process, use the same passwords.
    content = path.read_bytes()
    manager.ensure("monailabel_service", "service-account-password", messages.append)
    CvatManager(tmp_path / "cache", "0123456789ab").ensure("monailabel_service", "p", print)
    assert path.read_bytes() == content


def test_an_installation_without_passwords_gets_them_and_keeps_its_volumes(tmp_path, docker):
    """What an earlier release left: a port, a running stack, no credentials file."""
    manager = managed(tmp_path)
    (manager.root / "runtime.json").write_text('{"port": 45678, "version": "2.86.0"}')
    (manager.root / "compose.env").write_text("MONAILABEL_CVAT_API_PORT=45678\n")
    assert manager.ensure("monailabel_service", "p", lambda _text: None) == "http://127.0.0.1:45678"
    assert stat.S_IMODE((manager.root / "credentials.env").stat().st_mode) == 0o600
    # It is brought up in place, under the same project, on the same port.
    words = [word for args, _, _ in docker.calls for word in args]
    assert manager.project in words and "up" in words
    # Nothing that could discard a volume, and so a saved draft, is ever run.
    assert not {"down", "rm", "prune", "--volumes", "-v", "volume", "kill"} & set(words)
    assert "MONAILABEL_CVAT_API_PORT=45678" in (manager.root / "compose.env").read_text()


def test_unsafe_passwords_stop_the_stack_from_being_started(tmp_path, docker, caplog):
    manager = managed(tmp_path)
    manager.root.mkdir(parents=True, exist_ok=True)
    values = written(manager.root / "credentials.env", new_credentials(), 0o644)
    with pytest.raises(DomainError, match="only the account") as refused:
        manager.ensure("monailabel_service", "p", lambda _text: None)
    # This is the error of the editor's job, which every project member can read.
    refusal(refused, caplog, manager.root / "credentials.env", tmp_path, values.values())
    assert not [args for args, _, _ in docker.calls if "up" in args]
    assert manager.url is None


def test_a_shell_variable_cannot_replace_a_stored_password(monkeypatch):
    """Compose prefers its own environment to `--env-file`, so ours never carries one."""
    seen = {}

    def run(args, **options):
        seen.update(options["env"])
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(cvat_runtime.subprocess, "run", run)
    for name in CREDENTIALS:
        monkeypatch.setenv(name, "from-the-shell")
    CvatManager._run(["docker", "compose", "up"])
    assert not set(CREDENTIALS) & set(seen)


def test_a_failed_command_repeats_neither_its_input_nor_its_output(monkeypatch):
    secret = new_credentials()[CREDENTIALS[0]]

    def run(args, **options):
        return subprocess.CompletedProcess(args, 1, f"password={secret}", f"FATAL: {secret}")

    monkeypatch.setattr(cvat_runtime.subprocess, "run", run)
    with pytest.raises(DomainError) as failed:
        CvatManager._run(["docker", "compose", "up"], input=f"password = {secret!r}")
    assert secret not in str(failed.value) and secret not in repr(failed.value)
    assert failed.value.__cause__ is None and failed.value.__context__ is None


def test_listing_and_pulling_images_needs_no_stored_password(tmp_path, docker):
    assert CvatManager.prepare_images(download=False) == [
        "cvat/server:v2.86.0",
        "postgres:15-alpine",
    ]
    CvatManager.prepare_images(progress=lambda _text: None)
    composed = [(args, environment) for args, _, environment in docker.calls if "-p" in args]
    assert [args[-2:] for args, _ in composed] == [
        ["config", "--images"],
        ["config", "--images"],
        [str(COMPOSE), "pull"],
    ]
    for args, environment in composed:
        # Values made for the one command satisfy the Compose file; none is an argument.
        assert set(environment) == set(CREDENTIALS)
        assert all(re.fullmatch(r"[A-Za-z0-9_-]{43}", value) for value in environment.values())
        assert not any(value in " ".join(args) for value in environment.values())
        assert "--env-file" not in args and "up" not in args
    # No two runs share them, and nothing is saved.
    assert len({value for _, environment in composed for value in environment.values()}) == 6
    assert not list(tmp_path.rglob("credentials.env"))


@pytest.mark.parametrize("version", ["2.20.3", "v2.23.0", "2.3.3", "1.29.2"])
def test_a_compose_too_old_to_hide_the_scheduler_password_is_refused(tmp_path, docker, version):
    docker.version = version
    manager = managed(tmp_path)
    with pytest.raises(DomainError) as refused:
        manager.ensure("monailabel_service", "p", lambda _text: None)
    assert refused.value.status == 503
    assert "2.23.1 or newer" in str(refused.value) and version.lstrip("v") in str(refused.value)
    with pytest.raises(DomainError, match="2.23.1 or newer"):
        CvatManager.prepare_images(download=False)
    # Nothing was started and no password was made for a stack that cannot run.
    assert [args[:3] for args, _, _ in docker.calls] == [["docker", "compose", "version"]] * 2
    assert not (manager.root / "credentials.env").exists()


@pytest.mark.parametrize("version", ["2.23.1", "v2.24.0", "2.40.3", "5.1.3", "5.1.3-desktop.1"])
def test_a_current_compose_is_accepted(tmp_path, docker, version):
    docker.version = version
    assert managed(tmp_path).ensure("monailabel_service", "p", lambda _text: None)
