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

"""Password identities, revocable sessions, and project-scoped permissions."""

import hashlib
import hmac
import os
import re
import secrets
import threading
from collections import deque
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from time import monotonic

from pydantic import Field

from monailabel.core.errors import Conflict, DomainError, NotFound
from monailabel.core.models import Contract, Job, Membership, Record, Role, User
from monailabel.server.storage import Session, Store

ANNOTATION_JOBS = frozenset(
    {
        "annotate",
        "annotate_area",
        "batch_annotate",
        "bounding_box",
        "classify",
        "mask_check",
        "model_comparison",
        "roi",
        "video_find_tracking",
        "video_interactive",
        "video_tracking",
    }
)


class Password(Record):
    salt: str
    digest: str


LIFETIME = timedelta(hours=12)
# Sign-in names are ASCII so look-alike characters and markup cannot imitate another account.
USERNAME = re.compile(r"[a-z0-9][a-z0-9._@+-]{0,79}")
PROJECT_CREATION = ("everyone", "administrators")
PASSWORD_SIGN_IN = "Password sign-in"
SSO_SIGN_IN = "Single sign-on"
API_TOKEN = "API token"


def project_creation() -> str:
    """Who may create projects: every account unless the deployment says administrators."""
    value = os.environ.get("MONAILABEL_PROJECT_CREATION", "everyone")
    if value not in PROJECT_CREATION:
        # An unrecognised value must stop the server, never fall back to the open default.
        raise ValueError(
            "MONAILABEL_PROJECT_CREATION must be one of: " + ", ".join(PROJECT_CREATION) + "."
        )
    return value


class LoginSession(Record):
    user_id: str
    expires_at: datetime
    revoked: bool = False
    # The session whose token created this one, and the sign-in its chain began with.
    parent_id: str | None = None
    authenticated_at: datetime | None = None
    # What the server created the session for. Sessions from earlier versions have none.
    label: str = Field(default="", max_length=80)

    def revoke(self) -> "LoginSession":
        return self.model_copy(update={"revoked": True, "expires_at": datetime.now(UTC)})


class SessionInfo(Contract):
    """One of an account's sign-ins as shown to that account, without its token."""

    id: str
    label: str
    created_at: datetime
    expires_at: datetime
    current: bool


def digest(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1).hex()


def session_id(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def no_password() -> DomainError:
    return DomainError(
        "This account signs in with single sign-on and has no password.",
        code="no_password",
        status=409,
    )


class Auth:
    def __init__(self, store: Store):
        self.store = store
        # A workspace has one server process. Bound both the history of failed
        # sign-ins and the number of simultaneous memory-intensive scrypt checks.
        self._attempts: deque[tuple[float, str, str]] = deque(maxlen=2048)
        self._lock = threading.Lock()
        self._checks = threading.BoundedSemaphore(4)
        self.project_creation = project_creation()

    def create_user(self, username: str, password: str, *, bootstrap: bool = False) -> User:
        username = username.strip().casefold()
        if not USERNAME.fullmatch(username):
            raise DomainError(
                "Use a username of up to 80 letters, digits and . _ - @ + "
                "that starts with a letter or digit."
            )
        self._check_password(password)
        if bootstrap and self.store.list(User):
            # Avoid doing expensive password work after setup. The transaction
            # below still checks for simultaneous first-time setup requests.
            raise Conflict("An administrator already exists. Sign in instead.")
        salt = secrets.token_hex(16)
        hashed = digest(password, salt)
        with self.store.transaction() as session:
            users = session.list(User)
            if bootstrap and users:
                raise Conflict("An administrator already exists. Sign in instead.")
            if any(u.username == username for u in users):
                raise Conflict("Username already exists.")
            user = User(username=username, is_admin=bootstrap)
            session.insert(user)
            session.insert(Password(id=user.id, salt=salt, digest=hashed))
        return user

    @staticmethod
    def _check_password(password: str) -> None:
        if len(password) < 12 or len(password) > 256:
            raise DomainError("Use a password between 12 and 256 characters.")

    def _reserve(self, username: str, client: str) -> tuple[float, str, str]:
        """Count a password check before hashing; the caller releases ``_checks``."""
        with self._lock:
            now = monotonic()
            while self._attempts and self._attempts[0][0] <= now - 60:
                self._attempts.popleft()
            names = [host for _, name, host in self._attempts if name == username]
            if (
                # One address cannot lock an account for everyone else: the tight
                # limit is per account and address, with a higher ceiling per account.
                sum(host == client for host in names) >= 8
                or len(names) >= 100
                or sum(host == client for _, _, host in self._attempts) >= 40
                or not self._checks.acquire(blocking=False)
            ):
                raise DomainError(
                    "Too many sign-in attempts. Try again in one minute.",
                    code="login_throttled",
                    status=429,
                )
            # Reserve before hashing so concurrent attempts count towards every limit.
            attempt = (now, username, client)
            self._attempts.append(attempt)
            return attempt

    def _forget(self, attempt: tuple[float, str, str]) -> None:
        with self._lock:
            if attempt in self._attempts:
                self._attempts.remove(attempt)

    def sso_attempt(self, client: str) -> tuple[float, str, str]:
        """Count a single sign-on answer from ``client`` before anything in it is checked.

        No account is known until the provider's answer has been verified, so only the
        limit per client address applies. Password sign-ins count towards the same limit.
        """
        with self._lock:
            now = monotonic()
            while self._attempts and self._attempts[0][0] <= now - 60:
                self._attempts.popleft()
            if sum(host == client for _, _, host in self._attempts) >= 40:
                raise DomainError(
                    "Too many sign-in attempts. Try again in one minute.",
                    code="login_throttled",
                    status=429,
                )
            # An empty name is no account's, so it never counts against one.
            attempt = (now, "", client)
            self._attempts.append(attempt)
            return attempt

    def sso_sign_in(
        self,
        issuer: str,
        subject: str,
        username: str | None,
        *,
        create: bool,
        attempt: tuple[float, str, str] | None = None,
    ) -> tuple[User, str]:
        """Sign in the account of a verified single sign-on identity.

        The identity is the provider's issuer and subject. ``username`` names the account
        only when this first sign-in creates it. It never links the identity to an
        existing account: whoever controls that name at the provider would take over
        the account.
        """
        with self.store.transaction() as session:
            users = session.list(User)
            user = next(
                (u for u in users if u.sso_issuer == issuer and u.sso_subject == subject), None
            )
            if user is None:
                if not users:
                    # The first account is the administrator, created on the server's machine.
                    raise DomainError(
                        "Create the initial administrator first.", code="sso_setup", status=403
                    )
                if not create:
                    raise DomainError(
                        "This single sign-on identity has no account on this server.",
                        code="sso_no_account",
                        status=403,
                    )
                if username is None or not USERNAME.fullmatch(username):
                    raise DomainError(
                        "The single sign-on username cannot be used on this server.",
                        code="sso_username",
                        status=403,
                    )
                if any(u.username == username for u in users):
                    raise DomainError(
                        "Another account already has the single sign-on username.",
                        code="sso_conflict",
                        status=409,
                    )
                user = User(username=username, sso_issuer=issuer, sso_subject=subject)
                session.insert(user)
            elif not user.active:
                raise DomainError("Account is disabled.", code="sso_disabled", status=403)
        token = self.issue(user, label=SSO_SIGN_IN)
        if attempt:
            self._forget(attempt)
        return user, token

    def has_password(self, user_id: str) -> bool:
        """Whether the account can sign in with a password; single sign-on accounts cannot."""
        try:
            self.store.get(Password, user_id)
        except NotFound:
            return False
        return True

    def _require_password(self, user_id: str) -> None:
        # Giving the account a password would let it bypass its sign-in at the provider.
        if not self.has_password(user_id):
            raise no_password()

    def login(self, username: str, password: str, client: str) -> tuple[User, str]:
        username = username.strip().casefold()
        attempt = self._reserve(username, client)
        try:
            result = self._verify(username, password)
            self._forget(attempt)
            return result
        finally:
            self._checks.release()

    def _verify(self, username: str, password: str) -> tuple[User, str]:
        user = next((u for u in self.store.list(User) if u.username == username), None)
        stored = None
        if user:
            # A single sign-on account has no password and answers like an unknown name.
            with suppress(NotFound):
                stored = self.store.get(Password, user.id)
        hashed = digest(password, stored.salt if stored else "00" * 16)
        if (
            not user
            or not user.active
            or not stored
            or not hmac.compare_digest(hashed, stored.digest)
        ):
            raise DomainError("Invalid username or password.", status=401)
        return user, self.issue(user, label=PASSWORD_SIGN_IN)

    def issue(
        self,
        user: User,
        parent: str | None = None,
        *,
        label: str = "",
        origin: str | None = None,
    ) -> str:
        """Start a session, or with ``parent`` create a token from an existing one.

        A token created from another session ends when that session signs out and
        cannot outlive 24 hours after the sign-in the chain began with.
        ``origin`` is the session that asked for a viewer's credential. The credential
        keeps that sign-in time and its limit, but not the sign-out: an open viewer
        can still save after the browser signs out.
        ``label`` tells the account what the session is for when it lists its sign-ins.
        """
        token = secrets.token_urlsafe(32)
        now = datetime.now(UTC)
        with self.store.transaction() as session:
            if not session.get(User, user.id).active:
                raise DomainError("Account is disabled.", status=401)
            expires, parent_id, authenticated = now + LIFETIME, None, now
            if parent or origin:
                source = self._live(session, user.id, parent or origin or "", now)
                parent_id = source.id if parent else None
                authenticated = source.authenticated_at or source.created_at
                expires = min(expires, authenticated + 2 * LIFETIME)
            session.connection.execute(
                "DELETE FROM records WHERE kind='LoginSession' "
                "AND json_extract(data,'$.expires_at')<?",
                ((now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S"),),
            )
            session.insert(
                LoginSession(
                    id=session_id(token),
                    user_id=user.id,
                    expires_at=expires,
                    parent_id=parent_id,
                    authenticated_at=authenticated,
                    label=label,
                )
            )
        return token

    @staticmethod
    def _live(session: Session, user_id: str, token: str, now: datetime) -> LoginSession:
        """The account's session behind ``token``, which must still be signed in."""
        try:
            source = session.get(LoginSession, session_id(token))
        except NotFound:
            raise DomainError("Session is invalid. Sign in again.", status=401) from None
        # It may have signed out since the request was authenticated.
        if source.user_id != user_id or source.revoked or source.expires_at <= now:
            raise DomainError("Session expired. Sign in again.", status=401)
        return source

    def renewed(self, session: Session, credential: LoginSession, token: str) -> LoginSession:
        """A viewer's credential, extended on the authority of the session behind ``token``.

        The credential takes over that session's sign-in time. However often it is
        renewed, it ends 24 hours after a sign-in at the latest.
        """
        now = datetime.now(UTC)
        source = self._live(session, credential.user_id, token, now)
        authenticated = source.authenticated_at or source.created_at
        expires = min(now + LIFETIME, authenticated + 2 * LIFETIME)
        if expires <= credential.expires_at:
            # An older session of the same account never shortens what a newer one gave.
            return credential
        return credential.model_copy(
            update={"expires_at": expires, "authenticated_at": authenticated}
        )

    def authenticate(self, token: str | None) -> User:
        if not token:
            raise DomainError("Sign in to continue.", status=401)
        try:
            with self.store.transaction() as db:
                session = db.get(LoginSession, session_id(token))
                user = db.get(User, session.user_id)
        except DomainError as exc:
            raise DomainError("Session is invalid. Sign in again.", status=401) from exc
        if session.revoked or session.expires_at <= datetime.now(UTC) or not user.active:
            raise DomainError("Session expired or user disabled. Sign in again.", status=401)
        return user

    @staticmethod
    def _revoke_sessions(session: Session, user_id: str, keep: str | None = None) -> None:
        for item in session.list(LoginSession):
            if item.user_id == user_id and not item.revoked and item.id != keep:
                session.update(item.revoke())

    @staticmethod
    def _revoke_chain(session: Session, item: LoginSession) -> set[str]:
        """Revoke one session and every token created from it, returning what ended."""
        live = [
            s for s in session.list(LoginSession) if s.user_id == item.user_id and not s.revoked
        ]
        ended = {item.id}
        while more := {s.id for s in live if s.parent_id in ended} - ended:
            ended |= more
        for candidate in live:
            if candidate.id in ended:
                session.update(candidate.revoke())
        return ended

    def revoke(self, token: str, *, everywhere: bool = False) -> None:
        """Sign out one session and the tokens created from it, or the whole account."""
        with self.store.transaction() as session:
            item = session.get(LoginSession, session_id(token))
            if everywhere:
                self._revoke_sessions(session, item.user_id)
                return
            self._revoke_chain(session, item)

    def sessions(self, user: User, token: str | None = None) -> list[SessionInfo]:
        """The account's own active sessions. ``token`` marks the one making the request."""
        current = session_id(token) if token else None
        now = datetime.now(UTC)
        return [
            SessionInfo(
                id=item.id,
                label=item.label or ("Token" if item.parent_id else "Sign-in"),
                created_at=item.created_at,
                expires_at=item.expires_at,
                current=item.id == current,
            )
            for item in self.store.list(LoginSession)
            if item.user_id == user.id and not item.revoked and item.expires_at > now
        ]

    def end_session(self, user: User, identifier: str, token: str | None = None) -> bool:
        """Sign out one of the account's own sessions and the tokens created from it.

        Returns whether that ended the session making the request.
        """
        with self.store.transaction() as session:
            try:
                item = session.get(LoginSession, identifier)
            except NotFound:
                item = None
            if (
                item is None
                or item.user_id != user.id
                or item.revoked
                or item.expires_at <= datetime.now(UTC)
            ):
                # Another account's session answers exactly like one that never existed.
                raise DomainError("Session not found.", code="not_found", status=404)
            ended = self._revoke_chain(session, item)
        return token is not None and session_id(token) in ended

    def _set_password(self, user_id: str, password: str, keep: str | None) -> None:
        salt = secrets.token_hex(16)
        hashed = digest(password, salt)
        with self.store.transaction() as session:
            session.get(User, user_id)
            try:
                session.get(Password, user_id)
            except NotFound:
                raise no_password() from None
            session.update(Password(id=user_id, salt=salt, digest=hashed))
            # A new password ends every other session and token of the account.
            self._revoke_sessions(session, user_id, keep)

    def change_password(
        self, user: User, current: str, password: str, client: str, token: str | None
    ) -> None:
        self._check_password(password)
        self._require_password(user.id)
        attempt = self._reserve(user.username, client)
        try:
            stored = self.store.get(Password, user.id)
            if not hmac.compare_digest(digest(current, stored.salt), stored.digest):
                # Not 401: the session is valid and the workspace must stay open.
                raise DomainError("Current password is incorrect.", status=403)
            self._forget(attempt)
        finally:
            self._checks.release()
        self._set_password(user.id, password, session_id(token) if token else None)

    def reset_password(self, user_id: str, password: str) -> None:
        self._check_password(password)
        self.store.get(User, user_id)
        self._require_password(user_id)
        self._set_password(user_id, password, None)

    def set_active(self, user_id: str, active: bool) -> User:
        with self.store.transaction() as session:
            user = session.get(User, user_id)
            # Also cover accounts disabled before revocation was persisted.
            if not active or not user.active:
                self._revoke_sessions(session, user.id)
            updated = user.model_copy(update={"active": active})
            session.update(updated)
        return updated

    def set_admin(self, user_id: str, is_admin: bool) -> User:
        with self.store.transaction() as session:
            updated = session.get(User, user_id).model_copy(update={"is_admin": is_admin})
            session.update(updated)
        return updated

    def can_create_projects(self, user: User) -> bool:
        return user.active and (user.is_admin or self.project_creation == "everyone")

    def require_project_creation(self, user: User) -> None:
        """Every route, form and tool that creates a project checks this first."""
        # Read the account again: an assistant turn can outlast a change of administrator.
        if not self.can_create_projects(self.store.get(User, user.id)):
            raise DomainError(
                "Only administrators can create projects on this server. Ask an "
                "administrator to create the project and give you a role in it.",
                code="project_creation_restricted",
                status=403,
            )

    def roles(self, user: User, project_id: str) -> set[Role]:
        if not user.active:
            return set()
        if user.is_admin:
            return set(Role)
        return {
            role
            for m in self.store.list(Membership, project_id)
            if m.user_id == user.id
            for role in m.roles
        }

    def require(self, user: User, project_id: str, action: str = "read") -> None:
        roles = self.roles(user, project_id)
        allowed = {
            "read": set(Role),
            "annotate": {Role.MANAGER, Role.ANNOTATOR},
            "edit": {Role.MANAGER, Role.ANNOTATOR, Role.REVIEWER},
            "review": {Role.MANAGER, Role.REVIEWER},
            "manage": {Role.MANAGER},
        }[action]
        if not roles & allowed:
            raise DomainError("Your project role does not allow this action.", status=403)

    def require_cancel(self, user: User, job: Job) -> None:
        # A reviewer may start a model comparison and has no other way to stop it.
        own = job.kind == "model_comparison" and job.request.get("user_id") == user.id
        action = "read" if own else "annotate" if job.kind in ANNOTATION_JOBS else "manage"
        self.require(user, job.project_id, action)

    def add_member(self, project_id: str, user_id: str, roles: list[Role]) -> Membership:
        self.store.get(User, user_id)
        with self.store.transaction() as session:
            previous = next(
                (m for m in session.list(Membership, project_id) if m.user_id == user_id), None
            )
            if previous:
                if (
                    Role.MANAGER in previous.roles
                    and Role.MANAGER not in roles
                    and not any(
                        Role.MANAGER in m.roles and session.get(User, m.user_id).active
                        for m in session.list(Membership, project_id)
                        if m.id != previous.id
                    )
                ):
                    raise DomainError("Give another active member the manager role first.")
                member = previous.model_copy(update={"roles": roles})
                session.update(member)
                self._clear_assignments(session, member.id, roles)
            else:
                member = Membership(project_id=project_id, user_id=user_id, roles=roles)
                session.insert(member)
        return member

    @staticmethod
    def _clear_assignments(session: Session, membership_id: str, roles: list[Role]) -> None:
        for role, task in ((Role.ANNOTATOR, "annotate"), (Role.REVIEWER, "review")):
            if Role.MANAGER not in roles and role not in roles:
                session.connection.execute(
                    "DELETE FROM records WHERE kind='Assignment' AND "
                    "json_extract(data,'$.membership_id')=? AND json_extract(data,'$.task')=?",
                    (membership_id, task),
                )

    def remove_member(self, project_id: str, membership_id: str, user: User) -> Membership:
        with self.store.transaction() as session:
            member = session.get(Membership, membership_id)
            if member.project_id != project_id:
                raise DomainError("Membership belongs to another project.", status=403)
            if member.user_id == user.id or session.get(User, member.user_id).is_admin:
                raise DomainError("Choose another project member without administrator access.")
            self._clear_assignments(session, membership_id, [])
            session.connection.execute(
                "DELETE FROM records WHERE kind='Membership' AND id=? AND project_id=?",
                (membership_id, project_id),
            )
        return member
