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

"""Account-owned browser desktops with reconnectable, private native drafts."""

import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from monailabel.core.errors import Conflict, DomainError, NotFound
from monailabel.core.models import Asset, Role, User
from monailabel.server.auth import Auth, LoginSession
from monailabel.server.desktops.models import DesktopSession
from monailabel.server.desktops.relay import ApiRelays
from monailabel.server.jobs import JobContext
from monailabel.server.network import allowed_hosts
from monailabel.server.storage import Session, Store
from monailabel.viewers.browser_desktop import BrowserDesktop, local_name

logger = logging.getLogger(__name__)
CLOSE_DELAY_SECONDS = 10.0
DISABLED = "Browser desktops are turned off on this server."


def desktop_limit() -> int:
    # Zero turns browser desktops off.
    return max(0, int(os.environ.get("MONAILABEL_DESKTOP_LIMIT", "8")))


class DesktopSessions:
    def __init__(self, store: Store, auth: Auth, directory: Path):
        self.store = store
        self.auth = auth
        namespace = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:12]
        # A desktop has no network. The server listens on a socket for each one and
        # relays its viewer's connections to its own address.
        self.relays = ApiRelays()
        self.runtime = BrowserDesktop(
            directory / "viewers" / "desktop", namespace, serve_api=self.relays.open
        )
        # Serialize provisioning and slot allocation without blocking connected viewers.
        self.launch_lock = threading.Lock()
        self.lock = threading.RLock()
        self.starting: set[str] = set()
        self.connections: dict[str, int] = {}
        self.pending_close: dict[str, threading.Timer] = {}
        self.closing = False
        self.restore()

    def restore(self) -> None:
        """Serve the desktops that kept running while the server was stopped."""
        for desktop in self.store.list(DesktopSession):
            path = self.runtime.api_socket(desktop.id)
            if desktop.ended or not path.parent.is_dir():
                continue
            try:
                self.runtime.private_sockets()
                self.relays.open(desktop.id, path)
            except DomainError:
                # Its viewer stays without the API; ending the desktop still works.
                logger.error("Could not serve the API to desktop %s again", desktop.id)

    def viewer_url(self, backend_url: str, ca_certificate: str | None) -> str:
        """The address at which a desktop's viewer finds this server."""
        if not self.runtime.isolated:
            return backend_url
        listener = self.relays.listener
        if listener is None:
            raise DomainError(
                "Browser desktops reach the server over IPv4. "
                "Open the workspace through an IPv4 address.",
                status=503,
            )
        hosts = allowed_hosts()
        if listener.scheme == "https" and not ca_certificate:
            # The administrator's certificate: only the name the browser used, or the
            # configured one, is known to match it.
            names = [urlsplit(backend_url).hostname or ""]
            refusal = (
                "Open the workspace by a host name that its certificate covers. "
                "A browser desktop cannot use an IP address for it."
            )
        else:
            # The generated certificate covers every one of these names.
            names = ["127.0.0.1", "localhost", *sorted(hosts)]
            refusal = (
                "Add localhost to MONAILABEL_ALLOWED_HOSTS so that browser desktops "
                "can reach the server."
            )
        # The viewer connects to its own loopback under a name the host check accepts.
        accepted = (
            name
            for name in names
            if local_name(name)
            and any(
                pattern == "*"
                or name == pattern
                or (pattern.startswith("*") and name.endswith(pattern[1:]))
                for pattern in hosts
            )
        )
        name = next(accepted, None)
        if name is None:
            raise DomainError(refusal, status=503)
        return f"{listener.scheme}://{name}:{listener.port}"

    def connected(self, identifier: str, user: User) -> None:
        with self.lock:
            self.owned(identifier, user)
            self.connections[identifier] = self.connections.get(identifier, 0) + 1
            self.cancel_close(identifier)

    def disconnected(self, identifier: str) -> None:
        with self.lock:
            remaining = self.connections.get(identifier, 1) - 1
            if remaining:
                self.connections[identifier] = remaining
            else:
                self.connections.pop(identifier, None)

    def close_tab(self, identifier: str, user: User) -> None:
        with self.lock:
            desktop = self.store.get(DesktopSession, identifier)
            if desktop.user_id != user.id:
                raise DomainError("This desktop belongs to another account.", status=403)
            if self.closing or desktop.ended:
                return
            self.cancel_close(identifier)
            timer = threading.Timer(CLOSE_DELAY_SECONDS, self.end_disconnected, args=(identifier,))
            timer.daemon = True
            self.pending_close[identifier] = timer
            timer.start()

    def cancel_close(self, identifier: str) -> None:
        if timer := self.pending_close.pop(identifier, None):
            timer.cancel()

    def end_disconnected(self, identifier: str) -> None:
        with self.lock:
            # A refresh reconnects during the grace period. Another open tab also
            # keeps the viewer alive; a network disconnect alone never ends a draft.
            if self.closing or self.pending_close.get(identifier) is not threading.current_thread():
                return
            self.pending_close.pop(identifier)
            if self.connections.get(identifier):
                return
            try:
                desktop = self.store.get(DesktopSession, identifier)
                if not desktop.ended:
                    self._end(desktop)
            except Exception:
                logger.exception("Could not end browser desktop after its tab closed")

    def close(self) -> None:
        with self.lock:
            self.closing = True
            for timer in self.pending_close.values():
                timer.cancel()
            self.pending_close.clear()
        self.relays.shutdown()

    def owned(self, identifier: str, user: User) -> DesktopSession:
        if not user.active:
            raise DomainError("Your account is disabled.", status=403)
        if not desktop_limit():
            raise DomainError(DISABLED, status=403)
        desktop = self.store.get(DesktopSession, identifier)
        if desktop.user_id != user.id:
            raise DomainError("This desktop belongs to another account.", status=403)
        if desktop.ended:
            raise DomainError("This desktop session has ended. Open the sample again.", status=410)
        self.auth.require(
            user, desktop.project_id, "review" if desktop.mode == "review" else "read"
        )
        self.store.get(Asset, desktop.asset_id)
        return desktop

    def inspect(self, identifier: str, user: User) -> DesktopSession:
        desktop = self.owned(identifier, user)
        if identifier in self.starting:
            raise DomainError("The desktop is still starting. Wait for its launch job.", status=409)
        if not self.runtime.running(identifier):
            self.end(identifier, user)
            raise DomainError("The desktop has stopped. Open the sample again.", status=410)
        return desktop

    def credential(
        self, desktop: DesktopSession, session: Session | None = None
    ) -> LoginSession | None:
        """A desktop's bridge credential, or nothing once it has been deleted."""
        try:
            return (session or self.store).get(LoginSession, desktop.credential_id)
        except NotFound:
            # Sign-ins delete sessions that expired over a day ago, and a desktop can
            # run for longer than that. A deleted one may have been revoked first, so
            # it counts as revoked: never renewed, and nothing is left to revoke.
            return None

    def renew(self, desktop: DesktopSession, token: str) -> None:
        # The native bridge keeps its token in memory. Reconnecting an authenticated
        # browser renews it without restarting the viewer or replacing its draft.
        # ``token`` is that browser's session: the credential lasts no longer than
        # the sign-in behind it allows.
        with self.store.transaction() as session:
            if session.get(DesktopSession, desktop.id).ended:
                raise DomainError("The desktop session has ended.", status=410)
            credential = self.credential(desktop, session)
            if credential is None or credential.revoked:
                # A freshly authenticated owner can recover the viewer draft,
                # but reconnecting must never restore a revoked bridge token.
                return
            session.update(self.auth.renewed(session, credential, token))

    def open(
        self,
        asset: Asset,
        user: User,
        viewer: Literal["slicer", "qupath"],
        mode: Literal["annotation", "review"],
        backend_url: str,
        context: JobContext,
        ca_certificate: str | None = None,
        *,
        origin: str,
    ) -> DesktopSession:
        """Start a desktop, or return the caller's running one for the same sample.

        ``origin`` is the token of the session that asked. The viewer's credential
        inherits its sign-in time, so opening desktops never extends a sign-in.
        """
        with self.launch_lock:
            limit = desktop_limit()
            if not limit:
                raise DomainError(DISABLED, status=403)
            # Recheck after any provisioning queue delay or account/role change.
            context.progress(0, "Preparing the browser desktop.")
            user = self.store.get(User, user.id)
            if not user.active:
                raise DomainError("Your account is disabled.", status=403)
            self.auth.require(user, asset.project_id, "review" if mode == "review" else "read")
            asset = self.store.get(Asset, asset.id)
            active = [s for s in self.store.list(DesktopSession) if not s.ended]
            for previous in active:
                # A disabled account or removed member must not keep holding a slot.
                if self.abandoned(previous) or not self.runtime.running(previous.id):
                    with self.lock:
                        self._end(previous)
                    continue
                if (previous.user_id, previous.asset_id, previous.viewer, previous.mode) == (
                    user.id,
                    asset.id,
                    viewer,
                    mode,
                ):
                    credential = self.credential(previous)
                    if credential is None or credential.revoked:
                        continue
                    with self.lock:
                        self.renew(previous, origin)
                        return previous
            active = [s for s in self.store.list(DesktopSession) if not s.ended]
            # One account cannot take every slot from the other users.
            own = max(1, int(os.environ.get("MONAILABEL_DESKTOP_USER_LIMIT", "4")))
            if sum(s.user_id == user.id for s in active) >= own:
                raise DomainError(
                    "Your account has reached its desktop limit. "
                    "End an unused session from Browser desktops.",
                    status=409,
                )
            if len(active) >= limit:
                raise DomainError(
                    "All desktop slots are in use. End an unused session from Browser desktops.",
                    status=409,
                )
            backend_url = self.viewer_url(backend_url, ca_certificate)
            token = self.auth.issue(
                user,
                origin=origin,
                label=f"{'Slicer' if viewer == 'slicer' else 'QuPath'} browser desktop",
            )
            desktop = DesktopSession(
                project_id=asset.project_id,
                user_id=user.id,
                asset_id=asset.id,
                viewer=viewer,
                mode=mode,
                credential_id=hashlib.sha256(token.encode()).hexdigest(),
            )
            self.starting.add(desktop.id)
            try:
                with self.store.transaction() as session:
                    session.insert(desktop)

                def progress(message: str) -> None:
                    context.progress(0.5, message)
                    self.owned(desktop.id, self.store.get(User, user.id))

                self.runtime.start(
                    desktop.id,
                    viewer,
                    {
                        "url": backend_url,
                        "project_id": asset.project_id,
                        "asset_id": asset.id,
                        "mode": mode,
                        "shared_filesystem": False,
                        "token": token,
                        "ca_certificate": ca_certificate,
                    },
                    progress,
                )
                with self.lock:
                    user = self.store.get(User, user.id)
                    self.owned(desktop.id, user)
                    context.progress(1, "Browser desktop is ready.")
                    return desktop
            except Exception:
                try:
                    # An explicit end during setup can precede container creation.
                    with self.lock:
                        self._end(desktop)
                except Exception:
                    logger.exception("Could not clean up a failed browser desktop launch")
                raise
            finally:
                self.starting.discard(desktop.id)

    def retarget(
        self, token: str | None, user: User, asset: Asset, mode: str
    ) -> DesktopSession | None:
        """Record that the desktop whose viewer holds ``token`` moves on to ``asset``.

        The viewer loads another sample of the same project in the same mode without a
        new desktop. Nothing is returned for a credential that belongs to no desktop,
        such as a native viewer's.
        """
        if not token:
            return None
        credential = hashlib.sha256(token.encode()).hexdigest()
        with self.lock:
            desktop = next(
                (
                    item
                    for item in self.store.list(DesktopSession)
                    if item.credential_id == credential and not item.ended
                ),
                None,
            )
            if desktop is None:
                return None
            self.owned(desktop.id, user)
            if desktop.project_id != asset.project_id:
                raise Conflict(
                    "This desktop shows samples of another project. "
                    "Open the sample from the web page."
                )
            if desktop.mode != mode:
                raise Conflict(
                    f"This desktop was opened for {desktop.mode}. Open the sample from "
                    f"the web page to {'review' if mode == 'review' else 'annotate'} it."
                )
            if (desktop.viewer == "slicer") != (asset.kind == "volume3d"):
                raise DomainError("Use Slicer for volumes or QuPath for 2D pathology images.")
            with self.store.transaction() as session:
                # Read again: the desktop may have ended since it was found.
                desktop = session.get(DesktopSession, desktop.id)
                if desktop.ended:
                    raise DomainError(
                        "This desktop session has ended. Open the sample again.", status=410
                    )
                session.get(Asset, asset.id)
                desktop = desktop.model_copy(update={"asset_id": asset.id})
                session.update(desktop)
            return desktop

    def manages(self, user: User, project_id: str) -> bool:
        # Administrators hold every role in every project.
        return Role.MANAGER in self.auth.roles(user, project_id)

    def abandoned(self, desktop: DesktopSession) -> bool:
        try:
            return not self.auth.roles(self.store.get(User, desktop.user_id), desktop.project_id)
        except DomainError:
            return True

    def end(self, identifier: str, user: User) -> None:
        with self.lock:
            desktop = self.store.get(DesktopSession, identifier)
            if desktop.user_id != user.id and not self.manages(user, desktop.project_id):
                raise DomainError("This desktop belongs to another account.", status=403)
            if not desktop.ended:
                self._end(desktop)

    def end_for_user(self, user_id: str, project_id: str | None = None) -> None:
        """End a disabled account's or removed member's desktops and bridge tokens."""
        with self.lock:
            for desktop in self.store.list(DesktopSession):
                if desktop.ended or desktop.user_id != user_id:
                    continue
                if project_id is not None and desktop.project_id != project_id:
                    continue
                try:
                    self._end(desktop)
                except Exception:
                    # The token is already revoked; the next launch retries the removal.
                    logger.exception("Could not end a browser desktop")

    def _end(self, desktop: DesktopSession) -> None:
        self.cancel_close(desktop.id)
        # Revoke even when Docker is unavailable; keep a failed stop retryable.
        with self.store.transaction() as session:
            if credential := self.credential(desktop, session):
                session.update(credential.revoke())
        # Closed before the container is removed, and even if that fails.
        self.relays.close(desktop.id)
        self.runtime.stop(desktop.id)
        with self.store.transaction() as session:
            session.update(desktop.model_copy(update={"ended": True}))
