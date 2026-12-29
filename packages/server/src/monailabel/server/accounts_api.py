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

"""Sign-in, initial owner setup, and administrator user management."""

from fastapi import APIRouter, Request, Response
from pydantic import Field, SecretStr

from monailabel.core.errors import DomainError
from monailabel.core.models import Contract, User
from monailabel.server.access import Administrator, Principal, Service, request_token
from monailabel.server.auth import API_TOKEN, PASSWORD_SIGN_IN, SessionInfo

router = APIRouter(prefix="/api/auth")


class Login(Contract):
    username: str = Field(min_length=1, max_length=80)
    password: SecretStr = Field(min_length=1, max_length=256)


def session_cookie(response: Response, token: str, request: Request) -> None:
    response.set_cookie(
        "monailabel_session",
        token,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
        max_age=43200,
    )
    response.headers["Cache-Control"] = "no-store"


@router.get("/status")
def status(request: Request, service: Service) -> dict[str, bool | str]:
    result: dict[str, bool | str] = {"setup_required": not service.store.list(User)}
    sso = getattr(request.app.state, "sso", None)
    if sso is not None:
        # The sign-in page names its button. Nothing else about the provider is public.
        result["sso"] = sso.settings.name
    return result


@router.post("/setup", status_code=201)
def setup(body: Login, response: Response, request: Request, service: Service) -> User:
    if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
        raise DomainError("Create the initial administrator from localhost.", status=403)
    user = service.auth.create_user(body.username, body.password.get_secret_value(), bootstrap=True)
    session_cookie(response, service.auth.issue(user, label=PASSWORD_SIGN_IN), request)
    return user


@router.post("/login")
def login(body: Login, response: Response, request: Request, service: Service) -> User:
    user, token = service.auth.login(
        body.username,
        body.password.get_secret_value(),
        request.client.host if request.client else "",
    )
    session_cookie(response, token, request)
    return user


class Account(User):
    """The signed-in account and what this server lets it do outside a project."""

    can_create_projects: bool
    # False for an account that signs in with single sign-on only.
    has_password: bool


@router.get("/me")
def me(user: Principal, service: Service) -> Account:
    return Account(
        **user.model_dump(),
        can_create_projects=service.auth.can_create_projects(user),
        has_password=service.auth.has_password(user.id),
    )


@router.post("/token")
def token(request: Request, user: Principal, service: Service) -> dict[str, str]:
    return {"token": service.auth.issue(user, request_token(request), label=API_TOKEN)}


@router.get("/sessions")
def sessions(request: Request, user: Principal, service: Service) -> list[SessionInfo]:
    return service.auth.sessions(user, request_token(request))


@router.delete("/sessions/{session_id}")
def end_session(
    session_id: str, response: Response, request: Request, user: Principal, service: Service
) -> dict[str, bool]:
    current = service.auth.end_session(user, session_id, request_token(request))
    if current:
        response.delete_cookie("monailabel_session")
    return {"signed_out": True, "current": current}


class Logout(Contract):
    everywhere: bool = False


@router.post("/logout")
def logout(
    response: Response,
    request: Request,
    user: Principal,
    service: Service,
    body: Logout | None = None,
) -> dict[str, bool]:
    value = request_token(request)
    if value:
        service.auth.revoke(value, everywhere=bool(body and body.everywhere))
    response.delete_cookie("monailabel_session")
    return {"logged_out": True}


class PasswordChange(Contract):
    current_password: SecretStr = Field(min_length=1, max_length=256)
    new_password: SecretStr = Field(min_length=1, max_length=256)


@router.post("/password")
def change_password(
    body: PasswordChange, request: Request, user: Principal, service: Service
) -> dict[str, bool]:
    service.auth.change_password(
        user,
        body.current_password.get_secret_value(),
        body.new_password.get_secret_value(),
        request.client.host if request.client else "",
        request_token(request),
    )
    return {"updated": True}


@router.get("/users")
def users(user: Administrator, service: Service) -> list[User]:
    return service.store.list(User)


@router.post("/users", status_code=201)
def create_user(body: Login, user: Administrator, service: Service) -> User:
    return service.auth.create_user(body.username, body.password.get_secret_value())


class AccountUpdate(Contract):
    active: bool | None = None
    is_admin: bool | None = None


@router.put("/users/{user_id}")
def update_user(user_id: str, body: AccountUpdate, user: Administrator, service: Service) -> User:
    # Changing only other accounts keeps at least one active administrator.
    if user_id == user.id:
        raise DomainError("You cannot disable or demote your own administrator account.")
    if body.active is None and body.is_admin is None:
        raise DomainError("Choose an account change.")
    updated = service.store.get(User, user_id)
    if body.is_admin is not None:
        updated = service.auth.set_admin(user_id, body.is_admin)
    if body.active is not None:
        updated = service.auth.set_active(user_id, body.active)
        if not body.active:
            # Sessions are revoked above; a running desktop is a session too.
            service.desktops.end_for_user(user_id)
    return updated


class NewPassword(Contract):
    password: SecretStr = Field(min_length=1, max_length=256)


@router.post("/users/{user_id}/password")
def reset_password(
    user_id: str, body: NewPassword, user: Administrator, service: Service
) -> dict[str, bool]:
    if user_id == user.id:
        raise DomainError("Change your own password from your account, with the current one.")
    service.auth.reset_password(user_id, body.password.get_secret_value())
    return {"updated": True}
