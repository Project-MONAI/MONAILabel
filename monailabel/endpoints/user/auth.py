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
import logging
from typing import List, Sequence, Union

import jwt
import requests
from cachetools import TTLCache, cached
from fastapi import Depends, HTTPException, Security, status
from fastapi.security import OAuth2PasswordBearer
from jwt import InvalidAudienceError, InvalidTokenError
from passlib.context import CryptContext
from pydantic import BaseModel

from monailabel.config import settings
from monailabel.interfaces.datastore import DatastoreUser, current_user

logger = logging.getLogger(__name__)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


class Token(BaseModel):
    access_token: str
    token_type: str


# re-fetched hourly, so a rotated or revoked realm key does not stay trusted until the server restarts
@cached(cache=TTLCache(maxsize=8, ttl=3600))
def get_public_key(realm_uri) -> str:
    logger.info(f"Fetching public key for: {realm_uri}")
    r = requests.get(url=realm_uri, timeout=settings.MONAI_LABEL_AUTH_TIMEOUT)
    r.raise_for_status()
    j = r.json()

    key = j["public_key"]
    return f"-----BEGIN PUBLIC KEY-----\n{key}\n-----END PUBLIC KEY-----"


@cached(cache={})
def open_id_configuration(realm_uri):
    """Fetch and cache the OpenID discovery configuration for ``realm_uri``.

    HTTP errors propagate before JSON parsing, so failed responses are not
    cached and a later call can retry discovery.
    """
    response = requests.get(
        url=f"{realm_uri}/.well-known/openid-configuration",
        timeout=settings.MONAI_LABEL_AUTH_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def token_uri():
    return open_id_configuration(settings.MONAI_LABEL_AUTH_REALM_URI).get("token_endpoint")


class User(BaseModel):
    username: str
    email: Union[str, None] = None
    name: Union[str, None] = None
    roles: List[str] = []


DEFAULT_USER = User(
    username="admin",
    email="admin@monailabel.com",
    name="UNK",
    roles=[
        settings.MONAI_LABEL_AUTH_ROLE_ADMIN,
        settings.MONAI_LABEL_AUTH_ROLE_REVIEWER,
        settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR,
        settings.MONAI_LABEL_AUTH_ROLE_USER,
    ],
)


def check_audience(payload) -> None:
    """The token has to be issued for this application, not only by the same realm.

    Every client of a realm gets tokens that are signed with the same key, so a token of another application
    of the realm would otherwise be accepted here with the roles it carries. A token names the client it was
    issued to in ``azp`` and the services it is meant for in ``aud``; one of them has to be this application's
    client id (or one of MONAI_LABEL_AUTH_AUDIENCE). Raises :class:`InvalidAudienceError` (an InvalidTokenError).
    """
    accepted = settings.MONAI_LABEL_AUTH_AUDIENCE or settings.MONAI_LABEL_AUTH_CLIENT_ID
    allowed = {a.strip() for a in accepted.split(",") if a.strip()}
    if not allowed or "*" in allowed:
        return

    aud = payload.get("aud")
    named = set(aud) if isinstance(aud, (list, tuple)) else {aud}
    named.add(payload.get("azp"))
    if not allowed.intersection(n for n in named if isinstance(n, str)):
        raise InvalidAudienceError(f"Token is not issued for this application (expected one of: {sorted(allowed)})")


def from_token(token: str):
    if not settings.MONAI_LABEL_AUTH_ENABLE:
        return DEFAULT_USER

    options = {
        "verify_signature": True,
        "verify_aud": False,  # checked by check_audience (accepts "azp" as well as "aud")
        "verify_exp": True,
        "require": ["exp"],  # a token without an expiry would be valid forever
    }

    # PyJWT >= 2 requires the accepted algorithms. The realm key is an RSA public key, so only the RSA
    # signature algorithms are accepted (never "none" or the HMAC ones, which would take that key as a secret).
    key = get_public_key(settings.MONAI_LABEL_AUTH_REALM_URI)
    payload = jwt.decode(token, key, algorithms=["RS256", "RS384", "RS512"], options=options)
    check_audience(payload)

    username: str = payload.get(settings.MONAI_LABEL_AUTH_TOKEN_USERNAME)
    email: str = payload.get(settings.MONAI_LABEL_AUTH_TOKEN_EMAIL)
    name: str = payload.get(settings.MONAI_LABEL_AUTH_TOKEN_NAME)

    kr = settings.MONAI_LABEL_AUTH_TOKEN_ROLES.split("#")
    if len(kr) > 1:
        p = payload
        for r in kr:
            roles = p.get(r)
            p = roles
    else:
        roles = payload.get(kr[0])
    roles = [] if not roles else roles

    return User(username=username, email=email, name=name, roles=roles)


async def get_current_user(token: str = Depends(oauth2_scheme) if settings.MONAI_LABEL_AUTH_ENABLE else ""):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        return from_token(token)
    except InvalidTokenError as e:
        logger.error(e)
        raise credentials_exception


def can_annotate(user: User) -> bool:
    """True if the user may write labels (the role required by ``PUT /datastore/label``); always True without auth."""
    return not settings.MONAI_LABEL_AUTH_ENABLE or settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR in user.roles


async def _request_user(user: User = Security(get_current_user)):
    """Carry the authenticated identity through app callbacks and inference saves."""
    if not settings.MONAI_LABEL_AUTH_ENABLE:
        yield user
        return
    token = current_user.set(DatastoreUser(user.username, settings.MONAI_LABEL_AUTH_ROLE_ADMIN in user.roles))
    try:
        yield user
    finally:
        current_user.reset(token)


class RBAC:
    def __init__(self, roles: Union[str, Sequence[str]]):
        self.roles = roles

    async def __call__(self, user: User = Security(_request_user)):
        if not settings.MONAI_LABEL_AUTH_ENABLE:
            return user

        roles = self.roles
        if isinstance(roles, str):
            roles = (
                [roles]
                if roles != "*"
                else [
                    settings.MONAI_LABEL_AUTH_ROLE_ADMIN,
                    settings.MONAI_LABEL_AUTH_ROLE_REVIEWER,
                    settings.MONAI_LABEL_AUTH_ROLE_ANNOTATOR,
                    settings.MONAI_LABEL_AUTH_ROLE_USER,
                ]
            )

        for role in roles:
            if role in user.roles:
                return user

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f'Role "{role}" is required to perform this action',
        )
