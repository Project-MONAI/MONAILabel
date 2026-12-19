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
import secrets
import threading
from collections import deque
from datetime import UTC, datetime, timedelta
from time import monotonic

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.models import Job, Membership, Record, Role, User
from monailabel.server.storage import Session, Store

ANNOTATION_JOBS = frozenset(
    {
        "annotate",
        "batch_annotate",
        "bounding_box",
        "classify",
        "roi",
        "video_find_tracking",
        "video_interactive",
        "video_tracking",
    }
)


class Password(Record):
    salt: str
    digest: str


class LoginSession(Record):
    user_id: str
    expires_at: datetime
    revoked: bool = False

    def revoke(self) -> "LoginSession":
        return self.model_copy(update={"revoked": True, "expires_at": datetime.now(UTC)})


def digest(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1).hex()


class Auth:
    def __init__(self, store: Store):
        self.store = store
        # A workspace has one server process. Bound both the history of failed
        # sign-ins and the number of simultaneous memory-intensive scrypt checks.
        self._attempts: deque[tuple[float, str, str]] = deque(maxlen=2048)
        self._lock = threading.Lock()
        self._checks = threading.BoundedSemaphore(4)

    def create_user(self, username: str, password: str, *, bootstrap: bool = False) -> User:
        username = username.strip().casefold()
        if not username or len(username) > 80 or len(password) < 12 or len(password) > 256:
            raise DomainError("Use a username and a password between 12 and 256 characters.")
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

    def login(self, username: str, password: str, client: str) -> tuple[User, str]:
        username = username.strip().casefold()
        with self._lock:
            now = monotonic()
            while self._attempts and self._attempts[0][0] <= now - 60:
                self._attempts.popleft()
            if (
                sum(name == username for _, name, _ in self._attempts) >= 8
                or sum(host == client for _, _, host in self._attempts) >= 40
                or not self._checks.acquire(blocking=False)
            ):
                raise DomainError(
                    "Too many sign-in attempts. Try again in one minute.",
                    code="login_throttled",
                    status=429,
                )
            # Reserve before hashing so concurrent attempts count towards both limits.
            attempt = (now, username, client)
            self._attempts.append(attempt)
        try:
            result = self._verify(username, password)
            with self._lock:
                if attempt in self._attempts:
                    self._attempts.remove(attempt)
            return result
        finally:
            self._checks.release()

    def _verify(self, username: str, password: str) -> tuple[User, str]:
        user = next((u for u in self.store.list(User) if u.username == username), None)
        stored = self.store.get(Password, user.id) if user else None
        hashed = digest(password, stored.salt if stored else "00" * 16)
        if (
            not user
            or not user.active
            or not stored
            or not hmac.compare_digest(hashed, stored.digest)
        ):
            raise DomainError("Invalid username or password.", status=401)
        return user, self.issue(user)

    def issue(self, user: User) -> str:
        token = secrets.token_urlsafe(32)
        with self.store.transaction() as session:
            if not session.get(User, user.id).active:
                raise DomainError("Account is disabled.", status=401)
            session.insert(
                LoginSession(
                    id=hashlib.sha256(token.encode()).hexdigest(),
                    user_id=user.id,
                    expires_at=datetime.now(UTC) + timedelta(hours=12),
                )
            )
        return token

    def authenticate(self, token: str | None) -> User:
        if not token:
            raise DomainError("Sign in to continue.", status=401)
        try:
            with self.store.transaction() as db:
                session = db.get(LoginSession, hashlib.sha256(token.encode()).hexdigest())
                user = db.get(User, session.user_id)
        except DomainError as exc:
            raise DomainError("Session is invalid. Sign in again.", status=401) from exc
        if session.revoked or session.expires_at <= datetime.now(UTC) or not user.active:
            raise DomainError("Session expired or user disabled. Sign in again.", status=401)
        return user

    def revoke(self, token: str) -> None:
        with self.store.transaction() as session:
            item = session.get(LoginSession, hashlib.sha256(token.encode()).hexdigest())
            session.update(item.revoke())

    def set_active(self, user_id: str, active: bool) -> User:
        with self.store.transaction() as session:
            user = session.get(User, user_id)
            # Also cover accounts disabled before revocation was persisted.
            if not active or not user.active:
                for token in session.list(LoginSession):
                    if token.user_id == user.id and not token.revoked:
                        session.update(token.revoke())
            updated = user.model_copy(update={"active": active})
            session.update(updated)
        return updated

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
        self.require(user, job.project_id, "annotate" if job.kind in ANNOTATION_JOBS else "manage")

    def add_member(self, project_id: str, user_id: str, roles: list[Role]) -> Membership:
        self.store.get(User, user_id)
        with self.store.transaction() as session:
            previous = next(
                (m for m in session.list(Membership, project_id) if m.user_id == user_id), None
            )
            if previous:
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
