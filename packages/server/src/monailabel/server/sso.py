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

"""Optional single sign-on: the OpenID Connect authorization code flow with PKCE.

The provider proves who the person is; the account, its session and its project roles
stay this server's. Every check that fails ends the attempt.
"""

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from ipaddress import ip_address
from typing import Any
from urllib.parse import quote_plus, urlencode, urlsplit

import httpx
from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

from monailabel.core.errors import DomainError
from monailabel.core.models import User
from monailabel.server import jose
from monailabel.server.access import Service
from monailabel.server.accounts_api import session_cookie
from monailabel.server.auth import USERNAME

logger = logging.getLogger(__name__)

OPTIONS = (
    "issuer",
    "client_id",
    "client_secret_env",
    "name",
    "username_claim",
    "scopes",
    "create_accounts",
)
ENVIRONMENT = "MONAILABEL_OIDC_"
FLOW_COOKIE = "monailabel_oidc"
FLOW_PATH = "/api/auth/oidc"
# How long a person has to sign in at the provider before the attempt lapses.
FLOW_SECONDS = 600
FLOW_USE = "oidc-sign-in"
USED_LIMIT = 4096
RESPONSE_LIMIT = 256 * 1024
RESPONSE_SECONDS = 20
PROVIDER_CALLS = 4
METADATA_SECONDS = 3600
# After a failed provider request, and between key refreshes for an unknown key name.
RETRY_SECONDS = 10
KEY_REFRESH_SECONDS = 60
HOST = re.compile(r"[a-z0-9]([a-z0-9.-]{0,251}[a-z0-9])?(:[0-9]{1,5})?", re.IGNORECASE)
VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
VISIBLE = re.compile(r"[\x21-\x7e]+")
SCOPE = re.compile(r"[\x21\x23-\x5b\x5d-\x7e]+")
OAUTH_ERROR = re.compile(r"[a-z_]{1,40}")
# Replaced in tests; every provider request goes through this one client.
Client = httpx.Client


class SsoError(Exception):
    """A refused sign-in. ``code`` selects the sign-in page's message; the text is logged."""

    def __init__(self, reason: str, code: str = "failed"):
        super().__init__(reason)
        self.code = code


@dataclass(frozen=True)
class OidcSettings:
    issuer: str
    client_id: str
    client_secret: str | None = field(default=None, repr=False)
    name: str = "single sign-on"
    username_claims: tuple[str, ...] = ("preferred_username", "email")
    scopes: tuple[str, ...] = ("openid", "profile", "email")
    create_accounts: bool = True


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _provider_url(value: object, *, plain_http: bool, query: bool = True) -> str | None:
    """A provider address to redirect or connect to, or None when it is not acceptable."""
    if not isinstance(value, str) or not VISIBLE.fullmatch(value):
        return None
    try:
        url = urlsplit(value)
        url.port  # noqa: B018 - reading it validates the port
    except ValueError:
        return None
    host = url.hostname
    if (
        not host
        or url.username is not None
        or url.password is not None
        or "#" in value
        or (not query and "?" in value)
        or not (url.scheme == "https" or (url.scheme == "http" and plain_http and _loopback(host)))
    ):
        return None
    return value


def oidc_settings(options: Mapping[str, str | None] | None = None) -> OidcSettings | None:
    """Read the single sign-on settings, or None when there are none.

    Command-line values apply first, then ``MONAILABEL_OIDC_*``. A mistake stops the
    server: it never starts with a part of the configuration or with a looser one.
    """
    values: dict[str, str] = {}
    for option in OPTIONS:
        value = (options or {}).get(option)
        if value is None:
            value = os.environ.get(ENVIRONMENT + option.upper())
        if value is not None:
            values[option] = value.strip()
    if not values:
        return None
    issuer, client_id = values.get("issuer"), values.get("client_id")
    if not issuer or not client_id:
        raise ValueError(
            "Single sign-on needs both --oidc-issuer and --oidc-client-id "
            "(MONAILABEL_OIDC_ISSUER and MONAILABEL_OIDC_CLIENT_ID). Set both, or no "
            "single sign-on setting at all."
        )
    if _provider_url(issuer, plain_http=True, query=False) is None:
        raise ValueError(
            "--oidc-issuer must be an https URL without a query, fragment or credentials. "
            "http is accepted only for a provider on this machine."
        )
    if len(client_id) > 255 or not all(" " <= character <= "~" for character in client_id):
        raise ValueError("--oidc-client-id must be up to 255 printable ASCII characters.")
    secret = None
    if "client_secret_env" in values:
        variable = values["client_secret_env"]
        # Never repeat the value: someone may have passed the secret itself.
        if not VARIABLE.fullmatch(variable):
            raise ValueError(
                "--oidc-client-secret-env takes the name of an environment variable that "
                "holds the client secret, never the secret."
            )
        secret = os.environ.get(variable)
        if not secret:
            raise ValueError(
                f"The environment variable {variable} named by --oidc-client-secret-env is "
                "not set. Omit the option for a public client."
            )
    name = values.get("name", "single sign-on")
    if not 1 <= len(name) <= 40 or not name.isprintable():
        raise ValueError("--oidc-name must be 1 to 40 printable characters.")
    claims: tuple[str, ...] = ("preferred_username", "email")
    if "username_claim" in values:
        claim = values["username_claim"]
        if len(claim) > 128 or not VISIBLE.fullmatch(claim):
            raise ValueError("--oidc-username-claim must be one claim name without spaces.")
        claims = (claim,)
    scopes = tuple(dict.fromkeys(values.get("scopes", "openid profile email").split()))
    if "openid" not in scopes or not all(SCOPE.fullmatch(scope) for scope in scopes):
        raise ValueError(
            "--oidc-scopes must be scope names separated by spaces and include openid."
        )
    create = values.get("create_accounts", "yes")
    if create not in {"yes", "no"}:
        raise ValueError("--oidc-create-accounts must be yes or no.")
    return OidcSettings(
        issuer=issuer,
        client_id=client_id,
        client_secret=secret,
        name=name,
        username_claims=claims,
        scopes=scopes,
        create_accounts=create == "yes",
    )


@dataclass(frozen=True)
class Provider:
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    client_authentication: frozenset[str]
    # The provider puts its issuer in every answer to the browser (RFC 9207).
    names_itself: bool
    loaded: float


@dataclass(frozen=True)
class Identity:
    subject: str
    username: str | None
    # Why the provider's name cannot become a username, for the log.
    problem: str = ""


class SingleSignOn:
    """One provider's sign-in flow. All of its state is in memory and ends with the server."""

    def __init__(self, settings: OidcSettings, cipher: Fernet):
        self.settings = settings
        self._cipher = cipher
        # A sign-in started before a restart cannot finish after it, when the record
        # of the answers already used is gone.
        self._boot = secrets.token_urlsafe(16)
        self._http = Client(
            # No proxy, credential file or other setting from the environment may
            # redirect these requests or add to them; SSL_CERT_FILE still names the
            # certificate authorities, as for the server's other connections.
            trust_env=False,
            verify=httpx.create_ssl_context(),
            follow_redirects=False,
            timeout=httpx.Timeout(10, connect=5),
            headers={"Accept": "application/json", "Accept-Encoding": "identity"},
        )
        self._lock = threading.Lock()
        self._loading = threading.Lock()
        self._calls = threading.BoundedSemaphore(PROVIDER_CALLS)
        self._provider: Provider | None = None
        self._keys: tuple[jose.SigningKey, ...] = ()
        self._keys_loaded = float("-inf")
        self._retry = float("-inf")
        self._used: dict[str, float] = {}

    def close(self) -> None:
        self._http.close()

    # Provider requests

    def _request(self, method: str, url: str, **options: Any) -> tuple[int, dict[str, Any]]:
        """One bounded request to the provider; the answer must be a JSON object."""
        deadline = time.monotonic() + RESPONSE_SECONDS
        body = bytearray()
        try:
            with self._http.stream(method, url, **options) as response:
                if 300 <= response.status_code < 400:
                    # A redirect could send the code or the client secret to another host.
                    raise SsoError("The provider answered with a redirect, which is not followed.")
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    # A compressed answer could expand far beyond the limit in one block.
                    raise SsoError("The provider compressed its answer although asked not to.")
                for block in response.iter_bytes():
                    body += block
                    if len(body) > RESPONSE_LIMIT or time.monotonic() > deadline:
                        raise SsoError("The provider's answer is too large or too slow.")
                status = response.status_code
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            # The exception text can hold the address; its type says enough.
            raise SsoError(f"A provider request failed ({type(error).__name__}).") from None
        try:
            document = json.loads(body)
        except ValueError:
            document = None
        if not isinstance(document, dict):
            raise SsoError(f"The provider answered HTTP {status} without a JSON object.")
        return status, document

    @contextmanager
    def _slot(self) -> Iterator[None]:
        """Bound the request threads that wait on the provider at one time."""
        if not self._calls.acquire(blocking=False):
            raise SsoError("Too many sign-ins are waiting for the provider.")
        try:
            yield
        finally:
            self._calls.release()

    def _discover(self) -> Provider:
        with self._loading:
            provider, now = self._provider, time.monotonic()
            if provider and now - provider.loaded < METADATA_SECONDS:
                return provider
            if now < self._retry:
                raise SsoError("The provider could not be reached moments ago.")
            self._retry = now + RETRY_SECONDS
            issuer = self.settings.issuer
            status, document = self._request(
                "GET", issuer.rstrip("/") + "/.well-known/openid-configuration"
            )
            if status != 200:
                raise SsoError(f"The provider's discovery document answered HTTP {status}.")
            # A document for another issuer would name another party's endpoints and keys.
            if document.get("issuer") != issuer:
                raise SsoError("The discovery document is for another issuer than the configured.")
            plain = issuer.startswith("http://")
            endpoints = {
                name: _provider_url(document.get(name), plain_http=plain)
                for name in ("authorization_endpoint", "token_endpoint", "jwks_uri")
            }
            for name, endpoint in endpoints.items():
                if endpoint is None:
                    raise SsoError(f"The discovery document has no usable {name}.")
            methods = document.get("code_challenge_methods_supported")
            if methods is not None and (not isinstance(methods, list) or "S256" not in methods):
                raise SsoError("The provider does not support PKCE with S256.")
            authentication = document.get(
                "token_endpoint_auth_methods_supported", ["client_secret_basic"]
            )
            if not isinstance(authentication, list):
                raise SsoError("The discovery document's client authentication is not a list.")
            provider = Provider(
                authorization_endpoint=str(endpoints["authorization_endpoint"]),
                token_endpoint=str(endpoints["token_endpoint"]),
                jwks_uri=str(endpoints["jwks_uri"]),
                client_authentication=frozenset(m for m in authentication if isinstance(m, str)),
                names_itself=document.get("authorization_response_iss_parameter_supported") is True,
                loaded=time.monotonic(),
            )
            self._provider, self._retry = provider, float("-inf")
            return provider

    def _signing_keys(
        self, provider: Provider, *, refresh: bool = False
    ) -> tuple[jose.SigningKey, ...]:
        """The provider's keys, read again hourly and, at most once a minute, on request."""
        with self._loading:
            age = time.monotonic() - self._keys_loaded
            if age < (KEY_REFRESH_SECONDS if refresh else METADATA_SECONDS):
                return self._keys
            status, document = self._request("GET", provider.jwks_uri)
            if status != 200:
                raise SsoError(f"The provider's key document answered HTTP {status}.")
            try:
                keys = jose.signing_keys(document)
            except jose.TokenError as error:
                raise SsoError(str(error)) from None
            if not keys:
                raise SsoError("The provider publishes no usable signing key.")
            self._keys, self._keys_loaded = keys, time.monotonic()
            return keys

    def _exchange(self, provider: Provider, code: str, verifier: str, redirect_uri: str) -> object:
        settings = self.settings
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": verifier,
        }
        headers = {}
        if settings.client_secret is None:
            form["client_id"] = settings.client_id
        elif "client_secret_basic" in provider.client_authentication:
            pair = f"{quote_plus(settings.client_id)}:{quote_plus(settings.client_secret)}"
            headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
        elif "client_secret_post" in provider.client_authentication:
            form |= {"client_id": settings.client_id, "client_secret": settings.client_secret}
        else:
            raise SsoError("The provider accepts no client-secret authentication this server has.")
        status, document = self._request(
            "POST", provider.token_endpoint, data=form, headers=headers
        )
        if status != 200:
            error = document.get("error")
            known = isinstance(error, str) and OAUTH_ERROR.fullmatch(error)
            raise SsoError(
                f"The token endpoint answered HTTP {status}" + (f" ({error})." if known else ".")
            )
        return document.get("id_token")

    def _claims(self, provider: Provider, token: object, nonce: str) -> dict[str, Any]:
        def verified(keys: Sequence[jose.SigningKey]) -> dict[str, Any]:
            return jose.id_token_claims(
                token,
                keys,
                issuer=self.settings.issuer,
                client_id=self.settings.client_id,
                nonce=nonce,
                now=time.time(),
            )

        keys = self._signing_keys(provider)
        try:
            try:
                return verified(keys)
            except jose.UnknownKey:
                # The provider may have changed its keys since they were read.
                renewed = self._signing_keys(provider, refresh=True)
                if renewed is keys:
                    raise
                return verified(renewed)
        except jose.TokenError as error:
            raise SsoError(str(error)) from None

    # The browser flow

    def begin(self, redirect_uri: str) -> tuple[str, str]:
        """Start an attempt: the provider address to open and the cookie that binds it."""
        provider = self._provider
        if provider is None or time.monotonic() - provider.loaded >= METADATA_SECONDS:
            with self._slot():
                provider = self._discover()
        state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        query = urlencode(
            {
                "response_type": "code",
                "client_id": self.settings.client_id,
                "redirect_uri": redirect_uri,
                "scope": " ".join(self.settings.scopes),
                "state": state,
                "nonce": nonce,
                "code_challenge": challenge.rstrip(b"=").decode(),
                "code_challenge_method": "S256",
            }
        )
        flow = {
            "use": FLOW_USE,
            "boot": self._boot,
            "state": state,
            "nonce": nonce,
            "verifier": verifier,
            "redirect": redirect_uri,
        }
        endpoint = provider.authorization_endpoint
        sealed = self._cipher.encrypt(json.dumps(flow).encode()).decode()
        # Without the padding the value needs no quoting in a cookie.
        return endpoint + ("&" if "?" in endpoint else "?") + query, sealed.rstrip("=")

    def _flow(self, cookie: str | None) -> dict[str, str]:
        if not cookie:
            raise SsoError("The browser sent no sign-in in progress.")
        try:
            sealed = cookie + "=" * (-len(cookie) % 4)
            flow = json.loads(self._cipher.decrypt(sealed.encode(), ttl=FLOW_SECONDS))
        except (InvalidToken, ValueError):
            flow = None
        if (
            not isinstance(flow, dict)
            # The workspace key also protects saved credentials; only a value made here counts.
            or flow.get("use") != FLOW_USE
            or flow.get("boot") != self._boot
            or not all(
                isinstance(flow.get(name), str) and flow[name]
                for name in ("state", "nonce", "verifier", "redirect")
            )
        ):
            raise SsoError("The sign-in in progress is not valid or has expired.")
        return flow

    def _use(self, state: str) -> None:
        now = time.monotonic()
        with self._lock:
            for used in [key for key, expires in self._used.items() if expires <= now]:
                del self._used[used]
            if state in self._used:
                raise SsoError("The provider's answer was already used.")
            if len(self._used) >= USED_LIMIT:
                # Forgetting an answer to make room would allow it a second time.
                raise SsoError("Too many sign-ins were answered in the last minutes.")
            self._used[state] = now + FLOW_SECONDS

    def _username(self, claims: Mapping[str, Any]) -> tuple[str | None, str]:
        for claim in self.settings.username_claims:
            value = claims.get(claim)
            if value is None or value == "":
                continue
            if not isinstance(value, str):
                return None, f"the {claim} claim is not text"
            verified = claims.get("email_verified")
            if claim == "email" and not (verified is True or verified == "true"):
                # Anyone can type an address they do not own into an unverified profile.
                return None, "the provider has not verified the email address"
            name = value.strip()
            # Folding other scripts to ASCII would turn a look-alike into another name.
            if not name.isascii() or not USERNAME.fullmatch(name.lower()):
                return None, f"the {claim} claim does not fit the username rules"
            return name.lower(), ""
        return None, "the ID token has no " + " or ".join(self.settings.username_claims) + " claim"

    def complete(
        self,
        *,
        cookie: str | None,
        states: Sequence[str],
        codes: Sequence[str],
        errors: Sequence[str],
        issuers: Sequence[str],
        redirect_uri: str,
    ) -> Identity:
        """Check the provider's answer for the attempt this browser started."""
        flow = self._flow(cookie)
        if len(states) != 1 or not hmac.compare_digest(states[0].encode(), flow["state"].encode()):
            raise SsoError("The answer does not belong to this browser's sign-in.")
        if redirect_uri != flow["redirect"]:
            raise SsoError("The answer arrived at another address than the sign-in started from.")
        self._use(flow["state"])
        if issuers and (len(issuers) != 1 or issuers[0] != self.settings.issuer):
            # An answer that says who sent it must come from the configured provider.
            raise SsoError("The answer names another issuer than the configured.")
        if errors:
            known = len(errors) == 1 and OAUTH_ERROR.fullmatch(errors[0])
            raise SsoError(
                "The provider did not sign the person in" + (f" ({errors[0]})." if known else ".")
            )
        if len(codes) != 1 or not 1 <= len(codes[0]) <= 8192:
            raise SsoError("The answer has no single authorization code.")
        with self._slot():
            provider = self._discover()
            if provider.names_itself and not issuers:
                raise SsoError("The answer does not name its issuer, which this provider does.")
            token = self._exchange(provider, codes[0], flow["verifier"], redirect_uri)
            claims = self._claims(provider, token, flow["nonce"])
        username, problem = self._username(claims)
        return Identity(subject=claims["sub"], username=username, problem=problem)


router = APIRouter(prefix=FLOW_PATH)
# What the sign-in page may say; anything else is "failed".
PAGE_CODES = {
    "sso_conflict": "conflict",
    "sso_username": "username",
    "sso_no_account": "no_account",
    "sso_disabled": "disabled",
    "login_throttled": "throttled",
}


def configured(request: Request) -> SingleSignOn:
    sso = getattr(request.app.state, "sso", None)
    if not isinstance(sso, SingleSignOn):
        raise DomainError(
            "Single sign-on is not configured on this server.", code="not_found", status=404
        )
    return sso


def callback_url(request: Request) -> str:
    """This server's callback address as the browser reached it.

    The host already passed the allow-list and the scheme comes from the connection
    or a trusted proxy. The exact address must be registered at the provider.
    """
    hosts = request.headers.getlist("host")
    if len(hosts) != 1 or not HOST.fullmatch(hosts[0]):
        raise SsoError("The request has no single host name with an optional port.")
    return f"{request.url.scheme}://{hosts[0].lower()}{FLOW_PATH}/callback"


def _refused(error: Exception, code: str) -> RedirectResponse:
    """Back to the sign-in page with a fixed message; the reason stays in the server log."""
    logger.warning("Single sign-on refused: %s", error)
    response = RedirectResponse(f"/?sso={code}", status_code=303)
    response.delete_cookie(FLOW_COOKIE, path=FLOW_PATH)
    return response


@router.get("/login")
def login(request: Request, service: Service) -> RedirectResponse:
    sso = configured(request)
    try:
        if not service.store.list(User):
            raise SsoError("The initial administrator has not been created yet.")
        address, cookie = sso.begin(callback_url(request))
    except SsoError as error:
        return _refused(error, error.code)
    response = RedirectResponse(address, status_code=303)
    response.set_cookie(
        FLOW_COOKIE,
        cookie,
        max_age=FLOW_SECONDS,
        path=FLOW_PATH,
        httponly=True,
        # Lax, unlike the session: the browser must send it when the provider returns.
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    return response


@router.get("/callback")
def callback(request: Request, service: Service) -> RedirectResponse:
    sso = configured(request)
    query = request.query_params
    try:
        attempt = service.auth.sso_attempt(request.client.host if request.client else "")
        identity = sso.complete(
            cookie=request.cookies.get(FLOW_COOKIE),
            states=query.getlist("state"),
            codes=query.getlist("code"),
            errors=query.getlist("error"),
            issuers=query.getlist("iss"),
            redirect_uri=callback_url(request),
        )
        try:
            _, token = service.auth.sso_sign_in(
                sso.settings.issuer,
                identity.subject,
                identity.username,
                create=sso.settings.create_accounts,
                attempt=attempt,
            )
        except DomainError as error:
            if error.code == "sso_username":
                raise SsoError(f"{error} Reason: {identity.problem}.", "username") from None
            if error.code == "sso_conflict":
                # The name passed the username rules, so it is safe to write to the log.
                raise SsoError(
                    f"The username {identity.username} belongs to another account. An "
                    "identity is never linked to an existing account by its name.",
                    "conflict",
                ) from None
            raise
    except SsoError as error:
        return _refused(error, error.code)
    except DomainError as error:
        return _refused(error, PAGE_CODES.get(error.code, "failed"))
    response = RedirectResponse("/", status_code=303)
    session_cookie(response, token, request)
    response.delete_cookie(FLOW_COOKIE, path=FLOW_PATH)
    return response
