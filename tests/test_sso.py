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

"""Single sign-on with OpenID Connect against a provider that runs inside the test."""

import base64
import hashlib
import hmac
import html
import json
import logging
import re
import secrets
import socket
import sys
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, quote, urlencode, urlsplit

import httpx
import pytest
import uvicorn
import yaml
from chat_fixture import ScriptedChat
from cryptography import x509
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient
from starlette import testclient

from monailabel.core.errors import DomainError
from monailabel.core.models import User
from monailabel.server import jose, main, network, sso
from monailabel.server.app import create_app
from monailabel.server.auth import LIFETIME, LoginSession, session_id
from monailabel.server.sso import OidcSettings, SingleSignOn, oidc_settings

ISSUER = "https://idp.example.org/realms/lab"
CLIENT_ID = "monailabel"
SECRET = "client-secret-7f3a-never-shown"
ACCESS_TOKEN = "access-token-91c2-never-used"
PASSWORD = "test-password-1234"
OWNER = {"username": "owner", "password": PASSWORD}
CALLBACK = "http://testserver/api/auth/oidc/callback"

RSA = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_RSA = rsa.generate_private_key(public_exponent=65537, key_size=2048)
WEAK_RSA = rsa.generate_private_key(public_exponent=65537, key_size=1024)
EC = {
    "ES256": ec.generate_private_key(ec.SECP256R1()),
    "ES384": ec.generate_private_key(ec.SECP384R1()),
    "ES512": ec.generate_private_key(ec.SECP521R1()),
}
DIGESTS = {"256": hashes.SHA256, "384": hashes.SHA384, "512": hashes.SHA512}


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def jwk(key, kid, **members):
    numbers = key.public_key().public_numbers()
    if isinstance(key, rsa.RSAPrivateKey):
        size = (numbers.n.bit_length() + 7) // 8
        document = {"kty": "RSA", "n": b64(numbers.n.to_bytes(size, "big")), "e": "AQAB"}
    else:
        size = (key.curve.key_size + 7) // 8
        document = {
            "kty": "EC",
            "crv": {256: "P-256", 384: "P-384", 521: "P-521"}[key.curve.key_size],
            "x": b64(numbers.x.to_bytes(size, "big")),
            "y": b64(numbers.y.to_bytes(size, "big")),
        }
    return document | {"kid": kid, "use": "sig"} | members


def signature(message, key, alg):
    if alg.startswith("HS"):
        return hmac.new(key, message, "sha" + alg[2:]).digest()
    digest = DIGESTS[alg[2:]]()
    if alg.startswith("RS"):
        return key.sign(message, padding.PKCS1v15(), digest)
    if alg.startswith("PS"):
        scheme = padding.PSS(mgf=padding.MGF1(digest), salt_length=digest.digest_size)
        return key.sign(message, scheme, digest)
    size = (key.curve.key_size + 7) // 8
    r, s = decode_dss_signature(key.sign(message, ec.ECDSA(digest)))
    return r.to_bytes(size, "big") + s.to_bytes(size, "big")


def token(claims, key=RSA, alg="RS256", kid="rsa-1", **header):
    """A compact token signed the way a provider, or an attacker, would sign it."""
    head = {"alg": alg, "typ": "JWT"} | ({"kid": kid} if kid else {}) | header
    message = f"{b64(json.dumps(head).encode())}.{b64(json.dumps(claims).encode())}"
    return f"{message}.{b64(signature(message.encode(), key, alg))}"


def id_claims(**changes):
    now = int(time.time())
    return {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "sub": "subject-ana",
        "exp": now + 300,
        "iat": now,
        "nonce": "the-nonce",
    } | changes


KEYS = jose.signing_keys(
    {
        "keys": [
            jwk(RSA, "rsa-1"),
            jwk(EC["ES256"], "ec-256"),
            jwk(EC["ES384"], "ec-384"),
            jwk(EC["ES512"], "ec-521"),
        ]
    }
)


def checked(value, keys=KEYS, **expected):
    expected = {"issuer": ISSUER, "client_id": CLIENT_ID, "nonce": "the-nonce"} | expected
    return jose.id_token_claims(value, keys, now=time.time(), **expected)


# Token verification


@pytest.mark.parametrize(
    "alg,key,kid",
    [
        ("RS256", RSA, "rsa-1"),
        ("RS384", RSA, "rsa-1"),
        ("RS512", RSA, "rsa-1"),
        ("PS256", RSA, "rsa-1"),
        ("PS384", RSA, "rsa-1"),
        ("PS512", RSA, "rsa-1"),
        ("ES256", EC["ES256"], "ec-256"),
        ("ES384", EC["ES384"], "ec-384"),
        ("ES512", EC["ES512"], "ec-521"),
    ],
)
def test_a_token_signed_with_a_published_key_is_accepted(alg, key, kid):
    claims = id_claims(preferred_username="ana")
    assert checked(token(claims, key, alg, kid)) == claims


@pytest.mark.parametrize("alg", ["none", "None", "NONE", "nOnE"])
def test_an_unsigned_token_is_refused(alg):
    head = b64(json.dumps({"alg": alg, "typ": "JWT"}).encode())
    body = b64(json.dumps(id_claims()).encode())
    with pytest.raises(jose.TokenError, match="not a signed compact token"):
        checked(f"{head}.{body}.")
    # Naming no algorithm while still carrying some signature is no better.
    with pytest.raises(jose.TokenError, match="algorithm is not allowed"):
        checked(f"{head}.{body}.{b64(b'signature')}")


@pytest.mark.parametrize("alg", ["HS256", "HS384", "HS512"])
def test_a_shared_secret_signature_made_with_the_public_key_is_refused(alg):
    # Everyone knows the public key; used as a shared secret it would sign anything.
    public = RSA.public_key()
    for secret in (
        public.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        ),
        public.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.PKCS1),
    ):
        with pytest.raises(jose.TokenError, match="algorithm is not allowed"):
            checked(token(id_claims(), secret, alg))
    # A provider document that lists a shared secret gives it no standing either.
    shared = {"kty": "oct", "kid": "shared", "k": b64(b"0" * 32), "alg": alg}
    assert jose.signing_keys({"keys": [shared]}) == ()


@pytest.mark.parametrize(
    "alg,key,kid",
    [
        # The algorithm asks for one type of key and names a key of another.
        ("ES256", EC["ES256"], "rsa-1"),
        ("RS256", RSA, "ec-256"),
        ("PS256", RSA, "ec-256"),
        # The right family on the wrong curve.
        ("ES256", EC["ES256"], "ec-384"),
        ("ES384", EC["ES384"], "ec-521"),
        ("ES512", EC["ES512"], "ec-256"),
    ],
)
def test_the_algorithm_must_match_the_type_of_the_named_key(alg, key, kid):
    with pytest.raises(jose.TokenError, match="does not match the type of its key"):
        checked(token(id_claims(), key, alg, kid))


def test_a_key_published_for_one_algorithm_verifies_no_other():
    keys = jose.signing_keys({"keys": [jwk(RSA, "rsa-1", alg="RS256")]})
    assert checked(token(id_claims()), keys)["sub"] == "subject-ana"
    with pytest.raises(jose.TokenError, match="does not match the type of its key"):
        checked(token(id_claims(), RSA, "PS256"), keys)


def test_a_token_naming_an_unpublished_key_is_refused_as_unknown():
    with pytest.raises(jose.UnknownKey):
        checked(token(id_claims(), OTHER_RSA, kid="rsa-2"))
    # The name of a published key does not make another key's signature valid.
    with pytest.raises(jose.TokenError, match="signature is not valid"):
        checked(token(id_claims(), OTHER_RSA, kid="rsa-1"))


def test_a_token_without_a_key_name_needs_exactly_one_usable_key():
    one = jose.signing_keys({"keys": [jwk(RSA, "rsa-1"), jwk(EC["ES256"], "ec-256")]})
    assert checked(token(id_claims(), kid=None), one)["sub"] == "subject-ana"
    two = jose.signing_keys({"keys": [jwk(RSA, "rsa-1"), jwk(OTHER_RSA, "rsa-2")]})
    with pytest.raises(jose.TokenError, match="does not identify a single signing key"):
        checked(token(id_claims(), kid=None), two)
    with pytest.raises(jose.UnknownKey):
        checked(token(id_claims(), kid=None), jose.signing_keys({"keys": [jwk(EC["ES256"], "e")]}))
    # Two keys published under one name are as ambiguous as none.
    same = jose.signing_keys({"keys": [jwk(RSA, "rsa-1"), jwk(OTHER_RSA, "rsa-1")]})
    with pytest.raises(jose.TokenError, match="does not identify a single signing key"):
        checked(token(id_claims()), same)


def test_a_changed_payload_or_signature_is_refused():
    head, body, mark = token(id_claims()).split(".")
    forged = b64(json.dumps(id_claims(sub="subject-owner")).encode())
    with pytest.raises(jose.TokenError, match="signature is not valid"):
        checked(f"{head}.{forged}.{mark}")
    flipped = bytearray(base64.urlsafe_b64decode(mark + "=="))
    flipped[5] ^= 1
    with pytest.raises(jose.TokenError, match="signature is not valid"):
        checked(f"{head}.{body}.{b64(bytes(flipped))}")
    # The header is signed too: another algorithm cannot be swapped in afterwards.
    swapped = b64(json.dumps({"alg": "PS256", "typ": "JWT", "kid": "rsa-1"}).encode())
    with pytest.raises(jose.TokenError, match="signature is not valid"):
        checked(f"{swapped}.{body}.{mark}")


def test_an_ec_signature_must_have_the_fixed_width_of_its_curve():
    head, body, _ = token(id_claims(), EC["ES256"], "ES256", "ec-256").split(".")
    der = EC["ES256"].sign(f"{head}.{body}".encode(), ec.ECDSA(hashes.SHA256()))
    with pytest.raises(jose.TokenError, match="wrong length"):
        checked(f"{head}.{body}.{b64(der)}")


@pytest.mark.parametrize(
    "value",
    [
        None,
        b"bytes",
        "",
        "one-part",
        "two.parts",
        "four.parts.are.wrong",
        # Five parts are an encrypted token.
        "a.b.c.d.e",
        "..",
        "!!!.e30.c2ln",
        f"{b64(b'not json')}.e30.c2ln",
        f"{b64(b'[]')}.e30.c2ln",
        f"{b64(b'{"alg":"RS256","alg":"none"}')}.e30.c2ln",
        f"{b64(b'{"alg":"RS256","n":NaN}')}.e30.c2ln",
        f"{b64(b'{"alg":["RS256"]}')}.e30.c2ln",
        # One half of a character pair, in the header and in a correctly signed payload.
        f"{b64(b'{"alg":"RS256","kid":"rsa-1\\ud83d"}')}.e30.c2ln",
        token(id_claims(sub="subject-\ud83d")),
        # Numbers that JSON does not have.
        token(id_claims(other=float("nan"))),
        token(id_claims(exp=float("inf"))),
        "x" * (jose.MAX_TOKEN + 1),
    ],
)
def test_malformed_tokens_are_refused(value):
    with pytest.raises(jose.TokenError):
        checked(value)


def test_tokens_asking_for_more_than_this_server_implements_are_refused():
    with pytest.raises(jose.TokenError, match="extension"):
        checked(token(id_claims(), crit=["b64"], b64=False))
    # An access token is a signed token of another type.
    with pytest.raises(jose.TokenError, match="type JWT"):
        checked(token(id_claims(), typ="at+jwt"))
    with pytest.raises(jose.TokenError, match="key name is not text"):
        checked(token(id_claims(), kid=7))
    # A key carried by the token itself is never used: only its name is looked up.
    carried = token(id_claims(), OTHER_RSA, kid="rsa-2", jwk=jwk(OTHER_RSA, "rsa-2"))
    with pytest.raises(jose.UnknownKey):
        checked(carried)
    # The payload must be one JSON object.
    head = b64(json.dumps({"alg": "RS256", "kid": "rsa-1"}).encode())
    for payload in (b"[]", b'{"sub":"a","sub":"b"}', b"\xff"):
        message = f"{head}.{b64(payload)}"
        value = f"{message}.{b64(signature(message.encode(), RSA, 'RS256'))}"
        with pytest.raises(jose.TokenError, match="JSON"):
            checked(value)


def test_only_sound_signature_keys_are_taken_from_a_key_document():
    good = jwk(RSA, "rsa-1")
    point = jwk(EC["ES256"], "off-curve")
    point["y"] = b64(b"\x01" * 32)
    short = jwk(EC["ES256"], "short")
    short["x"] = b64(b"\x01" * 31)
    # The same point with one more leading zero is not the encoding a provider publishes.
    padded = jwk(EC["ES256"], "padded")
    padded["x"] = b64(b"\x00" + base64.urlsafe_b64decode(padded["x"] + "="))
    document = {
        "keys": [
            good,
            jwk(RSA, "encryption", use="enc"),
            jwk(RSA, "wrapping", key_ops=["wrapKey"]),
            jwk(RSA, "other-alg", alg="RSA-OAEP"),
            jwk(WEAK_RSA, "weak"),
            jwk(RSA, "even") | {"e": b64(b"\x02")},
            jwk(RSA, 7),
            {"kty": "RSA", "kid": "empty"},
            {"kty": "OKP", "kid": "ed", "crv": "Ed25519", "x": b64(b"\x01" * 32)},
            {"kty": "EC", "kid": "curve", "crv": "secp256k1", "x": "AQ", "y": "AQ"},
            point,
            short,
            padded,
            "not a key",
        ]
    }
    assert [key.kid for key in jose.signing_keys(document)] == ["rsa-1"]
    # A token naming one of the others is refused as signed with an unknown key.
    with pytest.raises(jose.UnknownKey):
        checked(token(id_claims(), WEAK_RSA, kid="weak"), jose.signing_keys(document))
    for broken in ({}, {"keys": {}}, [], "keys", None):
        with pytest.raises(jose.TokenError, match="not a JWK Set"):
            jose.signing_keys(broken)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"iss": "https://idp.example.org/realms/other"}, "another issuer"),
        ({"iss": ISSUER + "/"}, "another issuer"),
        ({"iss": None}, "another issuer"),
        ({"aud": "another-client"}, "another audience"),
        ({"aud": ["another-client"]}, "another audience"),
        ({"aud": []}, "another audience"),
        ({"aud": None}, "another audience"),
        ({"aud": [CLIENT_ID, 7]}, "another audience"),
        # Several audiences need the authorized party, and it must be this client.
        ({"aud": [CLIENT_ID, "another-client"]}, "another client"),
        ({"aud": [CLIENT_ID, "another-client"], "azp": "another-client"}, "another client"),
        ({"azp": "another-client"}, "another client"),
        ({"exp": int(time.time()) - jose.LEEWAY - 5, "iat": int(time.time()) - 600}, "expired"),
        ({"exp": None}, "exp claim"),
        ({"exp": "tomorrow"}, "exp claim"),
        ({"exp": True}, "exp claim"),
        ({"iat": int(time.time()) + 3600}, "not valid yet"),
        ({"iat": None}, "iat claim"),
        ({"nbf": int(time.time()) + 3600}, "not valid yet"),
        ({"nbf": "soon"}, "nbf claim"),
        ({"nonce": "another-nonce"}, "this sign-in attempt"),
        ({"nonce": None}, "this sign-in attempt"),
        ({"nonce": ["the-nonce"]}, "this sign-in attempt"),
        ({"sub": None}, "no subject"),
        ({"sub": ""}, "no subject"),
        ({"sub": 7}, "no subject"),
        ({"sub": "s" * 256}, "no subject"),
    ],
)
def test_an_id_token_for_someone_or_something_else_is_refused(changes, reason):
    claims = {name: value for name, value in id_claims(**changes).items() if value is not None}
    with pytest.raises(jose.TokenError, match=reason):
        checked(token(claims))


def test_small_clock_differences_and_several_audiences_are_accepted():
    now = int(time.time())
    for changes in (
        {"exp": now - jose.LEEWAY + 20},
        {"iat": now + jose.LEEWAY - 20, "nbf": now + jose.LEEWAY - 20},
        {"aud": [CLIENT_ID]},
        {"aud": [CLIENT_ID, "another-client"], "azp": CLIENT_ID},
    ):
        assert checked(token(id_claims(**changes)))["sub"] == "subject-ana"


# The provider and the browser


class Provider:
    """An OpenID Connect provider that answers through a mock transport."""

    def __init__(self):
        self.issuer = ISSUER
        # Where the provider is reached, which a dishonest one states differently.
        self.base = ISSUER
        self.keys = [jwk(RSA, "rsa-1", alg="RS256"), jwk(EC["ES256"], "ec-256")]
        self.person = {
            "sub": "subject-ana",
            "preferred_username": "ana",
            "email": "ana@example.org",
            "email_verified": True,
        }
        self.metadata = {}
        self.claims = lambda claims: claims
        self.sign = token
        self.answers = {}
        self.calls = []
        self.exchanges = []
        self.codes = {}
        self.secrets = [SECRET, ACCESS_TOKEN]
        self.options = {}

    def discovery(self):
        return {
            "issuer": self.issuer,
            "authorization_endpoint": self.base + "/authorize",
            "token_endpoint": self.base + "/token",
            "jwks_uri": self.base + "/keys",
            "code_challenge_methods_supported": ["plain", "S256"],
            "token_endpoint_auth_methods_supported": ["client_secret_basic", "client_secret_post"],
        } | self.metadata

    def handle(self, request):
        address = str(request.url)
        self.calls.append(address)
        for path, answer in self.answers.items():
            if address.endswith(path):
                return answer(request) if callable(answer) else answer
        if address == self.base + "/.well-known/openid-configuration":
            return httpx.Response(200, json=self.discovery())
        if address == self.base + "/keys":
            return httpx.Response(200, json={"keys": self.keys})
        if address == self.base + "/token" and request.method == "POST":
            return self.exchange(request)
        return httpx.Response(404, json={"error": "not_found"})

    def exchange(self, request):
        form = {name: values[0] for name, values in parse_qs(request.content.decode()).items()}
        self.exchanges.append(form | {"authorization": request.headers.get("authorization")})
        asked = self.codes.pop(form.get("code"), None)
        challenge = b64(hashlib.sha256(form.get("code_verifier", "").encode()).digest())
        if (
            asked is None
            or form.get("grant_type") != "authorization_code"
            or form.get("redirect_uri") != asked["redirect_uri"]
            or challenge != asked["code_challenge"]
        ):
            return httpx.Response(400, json={"error": "invalid_grant"})
        now = int(time.time())
        claims = {
            "iss": self.issuer,
            "aud": asked["client_id"],
            "exp": now + 300,
            "iat": now,
            "nonce": asked["nonce"],
        } | self.person
        value = self.sign(self.claims(claims))
        self.secrets.append(value)
        return httpx.Response(
            200,
            json={
                "access_token": ACCESS_TOKEN,
                "token_type": "Bearer",
                "expires_in": 300,
                "id_token": value,
            },
        )

    def authorize(self, address, **changes):
        """The person signs in at the provider, which sends the browser back with a code."""
        assert address.startswith(self.base + "/authorize?")
        asked = {name: values[0] for name, values in parse_qs(urlsplit(address).query).items()}
        code = "code-" + secrets.token_urlsafe(24)
        self.codes[code] = asked
        self.secrets.append(code)
        answer = {"code": code, "state": asked["state"]} | changes
        return asked["redirect_uri"] + "?" + urlencode({k: v for k, v in answer.items() if v})

    def fetched(self, path):
        return sum(address.endswith(path) for address in self.calls)


@pytest.fixture
def idp(monkeypatch):
    provider = Provider()

    def client(**options):
        provider.options = options
        return httpx.Client(**options | {"transport": httpx.MockTransport(provider.handle)})

    monkeypatch.setattr(sso, "Client", client)
    return provider


def settings(**changes):
    return OidcSettings(
        **{"issuer": ISSUER, "client_id": CLIENT_ID, "client_secret": SECRET, "name": "Lab ID"}
        | changes
    )


@contextmanager
def serving(directory, configuration, *, owner=True, **options):
    app = create_app(directory, chat_provider=ScriptedChat(), sso=configuration, **options)
    with TestClient(app, client=("127.0.0.1", 50000)) as admin:
        if owner:
            assert admin.post("/api/auth/setup", json=OWNER).status_code == 201
        yield admin


@pytest.fixture
def site(tmp_path, idp):
    """A workspace with single sign-on; the client is its administrator's browser."""
    with serving(tmp_path, settings()) as admin:
        yield admin


def browser(site, address="203.0.113.7", **options):
    return TestClient(site.app, client=(address, 50001), follow_redirects=False, **options)


def start(visitor, **options):
    response = visitor.get("/api/auth/oidc/login", **options)
    assert response.status_code == 303, response.text
    return response.headers["location"]


def sign_in(visitor, idp, **changes):
    return visitor.get(idp.authorize(start(visitor), **changes))


def cookies(response, name):
    return [c for c in response.headers.get_list("set-cookie") if c.startswith(name + "=")]


def refused(response, code="failed"):
    """The browser is back on the sign-in page with a fixed message and no session."""
    assert response.status_code == 303, response.text
    assert response.headers["location"] == f"/?sso={code}"
    assert not cookies(response, "monailabel_session")
    # The attempt is over: its cookie is removed.
    assert 'monailabel_oidc="";' in cookies(response, "monailabel_oidc")[0]
    assert response.text == ""
    return True


def accounts(site):
    return {user["username"]: user for user in site.get("/api/auth/users").json()}


def stored_session(site, value):
    return site.app.state.services.store.get(LoginSession, session_id(value))


# Sign-in


def test_single_sign_on_is_off_unless_configured(http):
    assert http.get("/api/auth/status").json() == {"setup_required": False}
    assert http.app.state.sso is None
    for path in ("/api/auth/oidc/login", "/api/auth/oidc/callback?code=c&state=s"):
        response = http.get(path, follow_redirects=False)
        assert response.status_code == 404
        assert response.json()["detail"] == "Single sign-on is not configured on this server."
    me = http.get("/api/auth/me").json()
    assert me["has_password"] is True and me["sso_issuer"] is None and me["sso_subject"] is None


def test_the_sign_in_page_learns_only_the_display_name(site):
    assert browser(site).get("/api/auth/status").json() == {
        "setup_required": False,
        "sso": "Lab ID",
    }


def test_sign_in_starts_at_the_provider_with_state_nonce_and_a_pkce_challenge(site, idp):
    visitor = browser(site)
    response = visitor.get("/api/auth/oidc/login")
    address = urlsplit(response.headers["location"])
    assert response.status_code == 303
    assert f"{address.scheme}://{address.netloc}{address.path}" == ISSUER + "/authorize"
    asked = {name: values for name, values in parse_qs(address.query).items()}
    assert asked.keys() == {
        "response_type",
        "client_id",
        "redirect_uri",
        "scope",
        "state",
        "nonce",
        "code_challenge",
        "code_challenge_method",
    }
    assert asked["response_type"] == ["code"] and asked["client_id"] == [CLIENT_ID]
    assert asked["redirect_uri"] == [CALLBACK]
    assert asked["scope"] == ["openid profile email"]
    assert asked["code_challenge_method"] == ["S256"]
    for name in ("state", "nonce", "code_challenge"):
        assert len(asked[name][0]) == 43
    # The attempt is kept in a short-lived cookie that scripts cannot read.
    (cookie,) = cookies(response, "monailabel_oidc")
    attributes = {part.strip().lower() for part in cookie.split(";")[1:]}
    assert attributes == {"httponly", "max-age=600", "path=/api/auth/oidc", "samesite=lax"}
    # It is sealed: neither the nonce nor the state can be read or replaced in it.
    sealed = cookie.split(";")[0].split("=", 1)[1]
    opened = base64.urlsafe_b64decode(sealed + "=" * (-len(sealed) % 4))
    assert asked["nonce"][0].encode() not in opened and asked["state"][0].encode() not in opened
    # Every attempt has its own values.
    again = parse_qs(urlsplit(start(browser(site))).query)
    for name in ("state", "nonce", "code_challenge"):
        assert again[name] != asked[name]


def test_first_sign_in_creates_an_account_and_a_normal_session(site, idp):
    visitor = browser(site)
    response = sign_in(visitor, idp)
    assert response.status_code == 303 and response.headers["location"] == "/"
    assert response.text == ""

    # The same cookie, lifetime and protections as a password sign-in.
    password = browser(site).post("/api/auth/login", json=OWNER)
    (expected,) = cookies(password, "monailabel_session")
    (cookie,) = cookies(response, "monailabel_session")
    assert cookie.split(";")[1:] == expected.split(";")[1:]
    assert {part.strip().lower() for part in cookie.split(";")[1:]} == {
        "httponly",
        "max-age=43200",
        "path=/",
        "samesite=strict",
    }
    assert response.headers["cache-control"] == "no-store"
    assert 'monailabel_oidc="";' in cookies(response, "monailabel_oidc")[0]

    me = visitor.get("/api/auth/me").json()
    assert me["username"] == "ana" and me["active"] is True
    assert me["is_admin"] is False and me["has_password"] is False
    assert (me["sso_issuer"], me["sso_subject"]) == (ISSUER, "subject-ana")
    assert [s["label"] for s in visitor.get("/api/auth/sessions").json()] == ["Single sign-on"]
    assert accounts(site)["ana"]["id"] == me["id"]

    # The code was redeemed once, with the verifier of the challenge and the client secret.
    (exchange,) = idp.exchanges
    assert exchange["grant_type"] == "authorization_code"
    assert exchange["redirect_uri"] == CALLBACK
    assert len(exchange["code_verifier"]) == 43
    basic = base64.b64encode(f"{CLIENT_ID}:{SECRET}".encode()).decode()
    assert exchange["authorization"] == f"Basic {basic}"
    assert "client_secret" not in exchange and "client_id" not in exchange


def test_the_identity_not_the_name_selects_the_account(site, idp):
    first = browser(site)
    sign_in(first, idp)
    account = first.get("/api/auth/me").json()
    # The person is renamed at the provider, even to the administrator's name.
    idp.person |= {"preferred_username": "owner", "email": "owner@example.org"}
    second = browser(site)
    assert sign_in(second, idp).headers["location"] == "/"
    assert second.get("/api/auth/me").json() == account
    assert accounts(site).keys() == {"owner", "ana"}
    assert idp.fetched("/.well-known/openid-configuration") == 1 and idp.fetched("/keys") == 1


def test_the_same_subject_from_another_issuer_is_another_person(tmp_path, idp):
    with serving(tmp_path, settings()) as site:
        visitor = browser(site)
        sign_in(visitor, idp)
        ana = visitor.get("/api/auth/me").json()
    # The server now trusts another provider, where the subject belongs to someone else.
    idp.base = idp.issuer = "https://login.example.net"
    with serving(tmp_path, settings(issuer=idp.issuer), owner=False) as site:
        assert refused(sign_in(browser(site), idp), "conflict")
        idp.person |= {"preferred_username": "eve"}
        visitor = browser(site)
        assert sign_in(visitor, idp).headers["location"] == "/"
        eve = visitor.get("/api/auth/me").json()
        assert eve["id"] != ana["id"] and eve["username"] == "eve"
        assert (eve["sso_issuer"], eve["sso_subject"]) == (idp.issuer, ana["sso_subject"])
        stored = site.app.state.services.store.list(User)
        assert sorted(u.username for u in stored) == ["ana", "eve", "owner"]


def test_a_public_client_sends_no_secret_and_relies_on_pkce(tmp_path, idp):
    with serving(tmp_path, settings(client_secret=None)) as site:
        visitor = browser(site)
        assert sign_in(visitor, idp).headers["location"] == "/"
        (exchange,) = idp.exchanges
        assert exchange["authorization"] is None and "client_secret" not in exchange
        assert exchange["client_id"] == CLIENT_ID and len(exchange["code_verifier"]) == 43


def test_the_secret_is_posted_when_the_provider_takes_it_no_other_way(tmp_path, idp):
    idp.metadata["token_endpoint_auth_methods_supported"] = ["client_secret_post"]
    with serving(tmp_path, settings()) as site:
        assert sign_in(browser(site), idp).headers["location"] == "/"
        (exchange,) = idp.exchanges
        assert exchange["authorization"] is None
        assert (exchange["client_id"], exchange["client_secret"]) == (CLIENT_ID, SECRET)
    idp.metadata["token_endpoint_auth_methods_supported"] = ["private_key_jwt"]
    with serving(tmp_path / "other", settings()) as site:
        assert refused(sign_in(browser(site), idp))
        assert len(idp.exchanges) == 1


def test_names_from_the_provider_follow_the_username_rules(site, idp, caplog):
    idp.person = {"sub": "subject-case", "preferred_username": "  Dr.Jane_Doe+ct@Example.org "}
    visitor = browser(site)
    assert sign_in(visitor, idp).headers["location"] == "/"
    assert visitor.get("/api/auth/me").json()["username"] == "dr.jane_doe+ct@example.org"

    for index, name in enumerate(
        ["two words", "<img src=x>", "-dash", "a" * 81, "admın", "anaK", 7, ["ana"]]
    ):
        idp.person = {"sub": f"subject-{index}", "preferred_username": name}
        caplog.clear()
        assert refused(sign_in(browser(site), idp), "username")
        assert "claim" in caplog.text and "<img" not in caplog.text
    assert accounts(site).keys() == {"owner", "dr.jane_doe+ct@example.org"}


def test_email_names_an_account_only_when_the_provider_verified_it(site, idp, caplog):
    idp.person = {"sub": "subject-eve", "email": "owner@example.org"}
    for verified in (None, False, "false", 1, "yes"):
        idp.person["email_verified"] = verified
        assert refused(sign_in(browser(site), idp), "username")
        assert "has not verified the email address" in caplog.text
    assert accounts(site).keys() == {"owner"}
    for verified, subject in ((True, "subject-eve"), ("true", "subject-bob")):
        idp.person = {"sub": subject, "email": f"{subject}@example.org", "email_verified": verified}
        visitor = browser(site)
        assert sign_in(visitor, idp).headers["location"] == "/"
        assert visitor.get("/api/auth/me").json()["username"] == f"{subject}@example.org"
    # Without any name there is nothing to call the account.
    idp.person = {"sub": "subject-nameless"}
    assert refused(sign_in(browser(site), idp), "username")
    assert "no preferred_username or email claim" in caplog.text


def test_a_configured_claim_is_the_only_source_of_the_name(tmp_path, idp):
    with serving(tmp_path, settings(username_claims=("upn",))) as site:
        assert refused(sign_in(browser(site), idp), "username")
        idp.person["upn"] = "ana.lab"
        visitor = browser(site)
        assert sign_in(visitor, idp).headers["location"] == "/"
        assert visitor.get("/api/auth/me").json()["username"] == "ana.lab"


# Refused answers


def test_a_callback_without_a_started_sign_in_is_refused(site, idp, caplog):
    visitor = browser(site)
    assert refused(visitor.get("/api/auth/oidc/callback?code=anything&state=anything"))
    assert "no sign-in in progress" in caplog.text
    assert refused(visitor.get("/api/auth/oidc/callback"))
    assert idp.calls == [] and accounts(site).keys() == {"owner"}
    assert visitor.get("/api/auth/me").status_code == 401


def test_an_answer_with_the_wrong_state_is_refused(site, idp, caplog):
    visitor = browser(site)
    assert refused(sign_in(visitor, idp, state="another-state"))
    assert "does not belong to this browser's sign-in" in caplog.text
    for query in ("code=c", "code=c&state=", "code=c&state=a&state=b"):
        start(visitor)
        assert refused(visitor.get(f"/api/auth/oidc/callback?{query}"))
    # Nothing was redeemed at the provider.
    assert idp.exchanges == [] and accounts(site).keys() == {"owner"}


def test_an_answer_that_names_its_sender_must_name_the_configured_provider(site, idp, caplog):
    other = "https://idp.example.org/realms/other"
    assert refused(sign_in(browser(site), idp, iss=other))
    assert "names another issuer" in caplog.text
    twice = start(visitor := browser(site))
    assert refused(visitor.get(idp.authorize(twice, iss=ISSUER) + "&" + urlencode({"iss": ISSUER})))
    assert idp.exchanges == [] and accounts(site).keys() == {"owner"}
    assert sign_in(browser(site), idp, iss=ISSUER).headers["location"] == "/"


def test_a_provider_that_always_names_itself_is_held_to_it(tmp_path, idp, caplog):
    idp.metadata = {"authorization_response_iss_parameter_supported": True}
    with serving(tmp_path, settings()) as site:
        assert refused(sign_in(browser(site), idp))
        assert "does not name its issuer" in caplog.text
        assert idp.exchanges == [] and accounts(site).keys() == {"owner"}
        assert sign_in(browser(site), idp, iss=ISSUER).headers["location"] == "/"


def test_an_answer_cannot_be_moved_to_another_browser(site, idp, caplog):
    # Someone starts a sign-in as themselves and sends the finished link to a victim,
    # who would then work in the sender's account.
    sender, victim = browser(site), browser(site, "203.0.113.8")
    link = idp.authorize(start(sender))
    assert refused(victim.get(link))
    assert "no sign-in in progress" in caplog.text
    # Not even into a browser that has its own sign-in under way.
    start(victim)
    assert refused(victim.get(link))
    assert "does not belong to this browser's sign-in" in caplog.text
    assert idp.exchanges == [] and victim.get("/api/auth/me").status_code == 401


def test_an_answer_is_used_once(site, idp, caplog):
    visitor = browser(site)
    link = idp.authorize(start(visitor))
    attempt = visitor.cookies.get("monailabel_oidc")
    assert visitor.get(link).headers["location"] == "/"
    # The same link with the same cookie, replayed.
    again = browser(site, headers={"cookie": f"monailabel_oidc={attempt}"})
    assert refused(again.get(link))
    assert "already used" in caplog.text
    assert len(idp.exchanges) == 1


def test_a_refused_answer_also_uses_up_the_attempt(site, idp):
    visitor = browser(site)
    link = idp.authorize(start(visitor), error="access_denied")
    attempt = visitor.cookies.get("monailabel_oidc")
    assert refused(visitor.get(link))
    again = browser(site, headers={"cookie": f"monailabel_oidc={attempt}"})
    assert refused(again.get(link.replace("error=access_denied", "error=")))
    assert idp.exchanges == []


def test_an_attempt_expires_and_cannot_be_forged_or_carried_over_a_restart(site, idp, caplog):
    single = site.app.state.sso
    cipher = site.app.state.services.secrets.cipher
    visitor = browser(site)
    link = idp.authorize(start(visitor))
    attempt = visitor.cookies.get("monailabel_oidc")
    flow = json.loads(cipher.decrypt((attempt + "=" * (-len(attempt) % 4)).encode()))
    assert flow.keys() == {"use", "boot", "state", "nonce", "verifier", "redirect"}

    def answer(value):
        return browser(site, headers={"cookie": f"monailabel_oidc={value}"}).get(link)

    sealed = json.dumps(flow).encode()
    # Older than ten minutes.
    old = cipher.encrypt_at_time(sealed, int(time.time()) - sso.FLOW_SECONDS - 5).decode()
    assert refused(answer(old))
    # Sealed with another key, changed, or not sealed at all.
    assert refused(answer(Fernet(Fernet.generate_key()).encrypt(sealed).decode()))
    assert refused(answer(attempt[:-4] + "AAAA"))
    assert refused(answer(base64.urlsafe_b64encode(sealed).decode()))
    # Started before a restart, when the record of used answers was lost.
    earlier = cipher.encrypt(json.dumps(flow | {"boot": "earlier"}).encode()).decode()
    assert refused(answer(earlier))
    # Another value sealed with the workspace key, such as a saved credential.
    for other in (b"sk-a-saved-api-key", json.dumps(flow | {"use": "credential"}).encode()):
        assert refused(answer(cipher.encrypt(other).decode()))
    assert caplog.text.count("not valid or has expired") == 7
    assert idp.exchanges == [] and single._used == {}
    # The untouched attempt still completes.
    assert answer(attempt).headers["location"] == "/"


def test_no_more_answers_are_accepted_than_can_be_remembered(site, idp, monkeypatch, caplog):
    monkeypatch.setattr(sso, "USED_LIMIT", 2)
    for _ in range(2):
        assert sign_in(browser(site), idp).headers["location"] == "/"
    # Forgetting one to make room would allow it a second time.
    assert refused(sign_in(browser(site), idp))
    assert "Too many sign-ins were answered" in caplog.text
    assert len(idp.exchanges) == 2


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"nonce": "another-nonce"}, "does not belong to this sign-in attempt"),
        ({"exp": int(time.time()) - 3600, "iat": int(time.time()) - 7200}, "has expired"),
        ({"iss": "https://idp.example.org/realms/other"}, "another issuer"),
        ({"aud": "another-client"}, "another audience"),
        ({"aud": [CLIENT_ID, "another-client"], "azp": "another-client"}, "another client"),
        ({"iat": int(time.time()) + 3600}, "not valid yet"),
        ({"sub": ""}, "no subject"),
    ],
)
def test_an_id_token_with_wrong_claims_is_refused(site, idp, caplog, change, reason):
    idp.claims = lambda claims: claims | change
    visitor = browser(site)
    assert refused(sign_in(visitor, idp))
    assert reason in caplog.text
    assert accounts(site).keys() == {"owner"} and visitor.get("/api/auth/me").status_code == 401


@pytest.mark.parametrize("claim", ["sub", "nonce", "preferred_username", "given_name"])
def test_a_claim_that_is_not_text_a_database_can_hold_is_refused(site, idp, caplog, claim):
    # JSON can escape one half of a character pair on its own.
    idp.claims = lambda claims: claims | {claim: "ana\ud83d"}
    visitor = browser(site)
    assert refused(sign_in(visitor, idp))
    assert "A part of the token is not JSON." in caplog.text
    assert accounts(site).keys() == {"owner"} and visitor.get("/api/auth/me").status_code == 401


def unsigned(claims):
    head = b64(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    return f"{head}.{b64(json.dumps(claims).encode())}."


def shared_secret(claims):
    public = RSA.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return token(claims, public, "HS256")


def tampered(claims):
    head, _, mark = token(claims).split(".")
    return f"{head}.{b64(json.dumps(claims | {'sub': 'subject-owner'}).encode())}.{mark}"


@pytest.mark.parametrize(
    "sign,reason",
    [
        (unsigned, "not a signed compact token"),
        (shared_secret, "algorithm is not allowed"),
        (lambda claims: token(claims, OTHER_RSA, kid="rsa-9"), "key the provider does not publish"),
        (lambda claims: token(claims, OTHER_RSA), "signature is not valid"),
        (lambda claims: token(claims, EC["ES256"], "ES256", "rsa-1"), "does not match the type"),
        (lambda claims: token(claims, RSA, "PS256"), "does not match the type"),
        (tampered, "signature is not valid"),
        (lambda claims: None, "missing or too long"),
        (lambda claims: {"token": "nested"}, "missing or too long"),
        (lambda claims: token(claims) + "." + token(claims), "not a signed compact token"),
    ],
    ids=[
        "alg-none",
        "hmac-with-public-key",
        "unknown-kid",
        "another-key-under-a-published-name",
        "ec-algorithm-for-an-rsa-key",
        "algorithm-the-key-is-not-published-for",
        "tampered-payload",
        "no-id-token",
        "id-token-not-text",
        "two-tokens",
    ],
)
def test_an_id_token_that_is_not_signed_by_the_provider_is_refused(site, idp, caplog, sign, reason):
    idp.sign = sign
    visitor = browser(site)
    assert refused(sign_in(visitor, idp))
    assert reason in caplog.text
    assert accounts(site).keys() == {"owner"} and visitor.get("/api/auth/me").status_code == 401


def test_keys_are_read_again_for_an_unknown_name_but_not_more_than_once_a_minute(
    site, idp, monkeypatch
):
    assert sign_in(browser(site), idp).headers["location"] == "/"
    # The provider changes its key.
    idp.keys = [jwk(OTHER_RSA, "rsa-2")]
    idp.sign = lambda claims: token(claims, OTHER_RSA, kid="rsa-2")
    for _ in range(3):
        assert refused(sign_in(browser(site), idp))
    assert idp.fetched("/keys") == 1
    # A minute later the new key is found, and the old one is no longer accepted.
    monkeypatch.setattr(sso, "KEY_REFRESH_SECONDS", 0)
    assert sign_in(browser(site), idp).headers["location"] == "/"
    assert idp.fetched("/keys") == 2
    monkeypatch.setattr(sso, "KEY_REFRESH_SECONDS", 60)
    idp.sign = token
    assert refused(sign_in(browser(site), idp))
    assert idp.fetched("/keys") == 2


def test_keys_are_read_again_every_hour(site, idp, monkeypatch):
    assert sign_in(browser(site), idp).headers["location"] == "/"
    idp.keys = [jwk(OTHER_RSA, "rsa-1")]
    monkeypatch.setattr(sso, "METADATA_SECONDS", 0)
    # The withdrawn key no longer verifies, although the token names a known key.
    assert refused(sign_in(browser(site), idp))
    assert idp.fetched("/keys") == 2 and idp.fetched("/.well-known/openid-configuration") == 3


@pytest.mark.parametrize(
    "answer,reason",
    [
        (httpx.Response(400, json={"error": "invalid_grant"}), "HTTP 400 (invalid_grant)"),
        (httpx.Response(401, json={"error": "<script>"}), "HTTP 401."),
        (httpx.Response(500, text="Internal error"), "HTTP 500 without a JSON object"),
        (httpx.Response(200, text="<html>Sign in</html>"), "HTTP 200 without a JSON object"),
        (httpx.Response(200, json=["id_token"]), "HTTP 200 without a JSON object"),
        (httpx.Response(200, json={"access_token": ACCESS_TOKEN}), "missing or too long"),
        (httpx.Response(200, content=b"{" + b" " * sso.RESPONSE_LIMIT + b"}"), "too large"),
        (
            lambda request: httpx.Response(
                200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"{}")
            ),
            "compressed",
        ),
    ],
    ids=[
        "invalid-grant",
        "error-not-a-code",
        "server-error",
        "not-json",
        "not-an-object",
        "no-id-token",
        "too-large",
        "compressed",
    ],
)
def test_a_token_endpoint_failure_is_refused(site, idp, caplog, answer, reason):
    idp.answers["/token"] = answer
    visitor = browser(site)
    assert refused(sign_in(visitor, idp))
    assert reason in caplog.text and "<script>" not in caplog.text
    assert accounts(site).keys() == {"owner"} and visitor.get("/api/auth/me").status_code == 401


def test_an_unreachable_provider_is_refused_and_not_asked_again_at_once(site, idp, caplog):
    def down(request):
        raise httpx.ConnectError("connection refused to " + str(request.url))

    idp.answers["/.well-known/openid-configuration"] = down
    visitor = browser(site)
    for _ in range(3):
        assert refused(visitor.get("/api/auth/oidc/login"))
    assert idp.fetched("/.well-known/openid-configuration") == 1
    assert "A provider request failed (ConnectError)" in caplog.text
    assert "could not be reached moments ago" in caplog.text
    # The log names the kind of failure, not the address or the exception text.
    assert "connection refused" not in caplog.text


def test_sign_in_works_again_when_the_provider_is_back(site, idp, monkeypatch):
    monkeypatch.setattr(sso, "RETRY_SECONDS", 0)
    idp.answers["/.well-known/openid-configuration"] = httpx.Response(503, json={})
    assert refused(browser(site).get("/api/auth/oidc/login"))
    del idp.answers["/.well-known/openid-configuration"]
    assert sign_in(browser(site), idp).headers["location"] == "/"


@pytest.mark.parametrize(
    "metadata,reason",
    [
        ({"issuer": "https://idp.example.org/realms/other"}, "another issuer"),
        ({"issuer": ISSUER + "/"}, "another issuer"),
        ({"issuer": None}, "another issuer"),
        ({"token_endpoint": "http://idp.example.org/token"}, "no usable token_endpoint"),
        ({"token_endpoint": "http://127.0.0.1:9/token"}, "no usable token_endpoint"),
        ({"token_endpoint": None}, "no usable token_endpoint"),
        ({"jwks_uri": "file:///etc/passwd"}, "no usable jwks_uri"),
        ({"jwks_uri": "https://user:pass@idp.example.org/keys"}, "no usable jwks_uri"),
        ({"authorization_endpoint": "javascript:alert(1)"}, "no usable authorization_endpoint"),
        ({"authorization_endpoint": "//evil.example/authorize"}, "no usable authorization"),
        ({"authorization_endpoint": ISSUER + "/authorize#x"}, "no usable authorization"),
        ({"code_challenge_methods_supported": ["plain"]}, "PKCE with S256"),
        ({"token_endpoint_auth_methods_supported": "client_secret_basic"}, "is not a list"),
    ],
)
def test_a_discovery_document_that_cannot_be_trusted_is_refused(
    site, idp, caplog, metadata, reason
):
    idp.metadata = metadata
    response = browser(site).get("/api/auth/oidc/login")
    assert refused(response)
    assert reason in caplog.text
    # The browser was sent nowhere and nothing but the discovery document was read.
    assert idp.calls == [ISSUER + "/.well-known/openid-configuration"]


@pytest.mark.parametrize("path", ["/.well-known/openid-configuration", "/keys", "/token"])
def test_a_redirect_to_another_host_is_never_followed(site, idp, caplog, path):
    idp.answers[path] = httpx.Response(
        307, headers={"location": "https://evil.example" + path}, json={"issuer": ISSUER}
    )
    visitor = browser(site)
    response = visitor.get("/api/auth/oidc/login")
    if response.headers["location"].startswith(ISSUER):
        response = visitor.get(idp.authorize(response.headers["location"]))
    assert refused(response)
    assert "redirect, which is not followed" in caplog.text
    assert not any("evil.example" in address for address in idp.calls)
    assert accounts(site).keys() == {"owner"}


def test_a_disabled_account_stays_refused(site, idp):
    visitor = browser(site)
    sign_in(visitor, idp)
    account = visitor.get("/api/auth/me").json()
    disabled = site.put(f"/api/auth/users/{account['id']}", json={"active": False})
    assert disabled.status_code == 200
    # Disabling ended the session, and a new sign-in at the provider does not bring it back.
    assert visitor.get("/api/auth/me").status_code == 401
    again = browser(site)
    assert refused(sign_in(again, idp), "disabled")
    assert again.get("/api/auth/me").status_code == 401
    assert [s for s in site.app.state.services.store.list(LoginSession) if not s.revoked] == [
        stored_session(site, site.cookies["monailabel_session"])
    ]
    # Enabled again, the same identity returns to the same account.
    assert site.put(f"/api/auth/users/{account['id']}", json={"active": True}).is_success
    assert sign_in(again, idp).headers["location"] == "/"
    assert again.get("/api/auth/me").json()["id"] == account["id"]


@pytest.mark.parametrize("name", ["owner", "Owner", " OWNER "])
def test_an_identity_is_never_attached_to_a_local_account_of_the_same_name(site, idp, caplog, name):
    before = site.get("/api/auth/me").json()
    idp.person = {"sub": "subject-eve", "preferred_username": name}
    visitor = browser(site)
    assert refused(sign_in(visitor, idp), "conflict")
    assert "The username owner belongs to another account" in caplog.text
    # The administrator's account is as it was: no identity, the same password, no new session.
    assert visitor.get("/api/auth/me").status_code == 401
    assert site.get("/api/auth/me").json() == before
    assert accounts(site).keys() == {"owner"}
    assert browser(site).post("/api/auth/login", json=OWNER).status_code == 200
    assert len(site.get("/api/auth/sessions").json()) == 2


def test_a_name_taken_by_another_identity_or_made_later_is_not_shared(site, idp):
    sign_in(browser(site), idp)
    # Another person at the provider with the same name.
    idp.person = idp.person | {"sub": "subject-other"}
    assert refused(sign_in(browser(site), idp), "conflict")
    # A local account cannot take the name of a single sign-on account either.
    taken = site.post("/api/auth/users", json={"username": "ana", "password": PASSWORD})
    assert taken.status_code == 409
    assert [u["sso_subject"] for u in accounts(site).values()] == [None, "subject-ana"]


def test_no_account_is_created_when_creation_is_off(tmp_path, idp, caplog):
    with serving(tmp_path, settings(create_accounts=False)) as site:
        visitor = browser(site)
        assert refused(sign_in(visitor, idp), "no_account")
        assert "has no account on this server" in caplog.text
        assert accounts(site).keys() == {"owner"}
        assert visitor.get("/api/auth/me").status_code == 401
        # A local account of that name is not an account of this identity.
        site.post("/api/auth/users", json={"username": "ana", "password": PASSWORD})
        assert refused(sign_in(browser(site), idp), "no_account")
        assert accounts(site)["ana"]["sso_subject"] is None


def test_an_identity_that_has_an_account_signs_in_when_creation_is_off(tmp_path, idp):
    with serving(tmp_path, settings()) as site:
        visitor = browser(site)
        sign_in(visitor, idp)
        account = visitor.get("/api/auth/me").json()
    with serving(tmp_path, settings(create_accounts=False), owner=False) as site:
        visitor = browser(site)
        assert sign_in(visitor, idp).headers["location"] == "/"
        assert visitor.get("/api/auth/me").json() == account
        idp.person = {"sub": "subject-new", "preferred_username": "new"}
        assert refused(sign_in(browser(site), idp), "no_account")


def test_the_provider_can_decline(site, idp, caplog):
    visitor = browser(site)
    assert refused(visitor.get(idp.authorize(start(visitor), error="access_denied", code="")))
    assert "did not sign the person in (access_denied)" in caplog.text
    # Its description is not written anywhere.
    link = idp.authorize(start(visitor), error="<b>Denied</b>", error_description="token=abc")
    assert refused(visitor.get(link))
    assert "Denied" not in caplog.text and "token=abc" not in caplog.text
    assert idp.exchanges == []


def test_single_sign_on_waits_for_the_first_administrator(tmp_path, idp):
    with serving(tmp_path, settings(), owner=False) as site:
        visitor = browser(site)
        assert refused(visitor.get("/api/auth/oidc/login"))
        assert idp.calls == []
        # Even a verified identity cannot become the first account.
        with pytest.raises(DomainError) as error:
            site.app.state.services.auth.sso_sign_in(ISSUER, "subject-ana", "ana", create=True)
        assert error.value.code == "sso_setup"
        assert site.get("/api/auth/status").json() == {"setup_required": True, "sso": "Lab ID"}
        assert site.post("/api/auth/setup", json=OWNER).status_code == 201
        assert site.get("/api/auth/me").json()["is_admin"] is True
        assert sign_in(visitor, idp).headers["location"] == "/"
        assert visitor.get("/api/auth/me").json()["is_admin"] is False


# Where the browser is sent


@pytest.mark.parametrize(
    "query",
    [
        "next=https://evil.example/",
        "next=//evil.example/&return_to=//evil.example/",
        "redirect_uri=https://evil.example/callback",
        "redirect=https://evil.example&returnTo=https://evil.example&url=https://evil.example",
        "state=chosen&nonce=chosen&code_challenge=chosen",
    ],
)
def test_no_parameter_chooses_where_the_browser_goes(site, idp, query):
    visitor = browser(site)
    address = start(visitor, params=query)
    assert address.startswith(ISSUER + "/authorize?") and "evil" not in address
    asked = parse_qs(urlsplit(address).query)
    assert asked["redirect_uri"] == [CALLBACK]
    assert "chosen" not in address
    # The answer always ends on the workspace page of this server.
    response = visitor.get(idp.authorize(address) + "&" + query.replace("state=chosen&", ""))
    assert response.status_code == 303 and response.headers["location"] == "/"
    # And a refusal on its sign-in page.
    failed = browser(site).get("/api/auth/oidc/callback?" + query)
    assert failed.headers["location"] == "/?sso=failed"


def test_the_callback_address_is_this_servers_own_origin(site, idp):
    visitor = browser(site)
    asked = parse_qs(urlsplit(start(visitor, headers={"host": "testserver:8443"})).query)
    assert asked["redirect_uri"] == ["http://testserver:8443/api/auth/oidc/callback"]
    # A host outside the allow-list never reaches single sign-on.
    for host in ("evil.example", "testserver.evil.example", "evil.example:80@testserver"):
        outside = visitor.get("/api/auth/oidc/login", headers={"host": host})
        assert outside.status_code == 400 and "location" not in outside.headers
    # One that only starts like an allowed host names no address at all.
    for host in ("testserver:80@evil.example", "testserver:80/evil.example", "testserver:x"):
        assert refused(visitor.get("/api/auth/oidc/login", headers={"host": host}))
    assert not any("evil" in address for address in idp.calls)


def test_an_answer_at_another_address_than_the_attempt_started_from_is_refused(site, idp, caplog):
    visitor = browser(site)
    link = idp.authorize(start(visitor))
    assert refused(visitor.get(link, headers={"host": "testserver:8443"}))
    assert "another address than the sign-in started from" in caplog.text
    assert idp.exchanges == []


def test_behind_a_trusted_proxy_the_callback_and_cookies_are_https(tmp_path, idp):
    proxies = network.proxy_networks(["10.0.0.5"])
    forwarded = {"x-forwarded-for": "203.0.113.9", "x-forwarded-proto": "https"}
    with serving(tmp_path, settings(), trusted_proxies=proxies) as site:
        visitor = browser(site, "10.0.0.5", headers=forwarded)
        response = visitor.get("/api/auth/oidc/login")
        asked = parse_qs(urlsplit(response.headers["location"]).query)
        assert asked["redirect_uri"] == ["https://testserver/api/auth/oidc/callback"]
        assert "; Secure" in cookies(response, "monailabel_oidc")[0]
        done = visitor.get(idp.authorize(response.headers["location"]))
        assert done.headers["location"] == "/"
        assert "; Secure" in cookies(done, "monailabel_session")[0]
        assert idp.exchanges[0]["redirect_uri"] == "https://testserver/api/auth/oidc/callback"
        # The same header from any other peer changes nothing.
        other = browser(site, "203.0.113.9", headers=forwarded)
        response = other.get("/api/auth/oidc/login")
        asked = parse_qs(urlsplit(response.headers["location"]).query)
        assert asked["redirect_uri"] == [CALLBACK]
        assert "; Secure" not in cookies(response, "monailabel_oidc")[0]


# Secrets


def test_no_secret_code_or_token_reaches_a_log_or_a_response(site, idp, caplog):
    caplog.set_level(logging.DEBUG)
    shown = []

    def visit(visitor, address):
        response = visitor.get(address)
        shown.append(
            response.text + "\n" + "\n".join(f"{k}: {v}" for k, v in response.headers.items())
        )
        return response

    def attempt(**changes):
        visitor = browser(site)
        address = visit(visitor, "/api/auth/oidc/login").headers["location"]
        return visitor, visit(visitor, idp.authorize(address, **changes))

    visitor, done = attempt()
    assert done.headers["location"] == "/"
    session = visitor.cookies["monailabel_session"]
    # Refusals of every kind: at the token endpoint, in the token and in the account.
    idp.claims = lambda claims: claims | {"nonce": "another-nonce"}
    assert refused(attempt()[1])
    idp.claims = lambda claims: claims
    idp.person = {"sub": "subject-eve", "preferred_username": "owner"}
    assert refused(attempt()[1], "conflict")
    idp.answers["/token"] = httpx.Response(400, json={"error": "invalid_client"})
    assert refused(attempt()[1])
    del idp.answers["/token"]
    assert refused(attempt(state="another-state")[1])
    assert refused(attempt(error="access_denied")[1])
    shown.append(site.get("/api/auth/status").text + site.get("/api/auth/users").text)
    shown.append(visitor.get("/api/auth/me").text + visitor.get("/api/auth/sessions").text)

    verifiers = [exchange["code_verifier"] for exchange in idp.exchanges]
    hidden = [*idp.secrets, *verifiers]
    assert len(hidden) >= 12 and all(len(value) > 20 for value in hidden)
    # The browser of this test logs the addresses it opens itself; the rest is the server's.
    opened = [
        record
        for record in caplog.records
        if record.name == testclient.httpx.__name__ and "http://testserver/" in record.getMessage()
    ]
    assert len(opened) == len(shown) + 2
    logged = "\n".join(r.getMessage() for r in caplog.records if r not in opened)
    assert "Single sign-on refused" in logged and "idp.example.org" in logged
    for value in hidden:
        assert value not in logged
        for text in shown:
            assert value not in text
    # The session token appears once, in the cookie that carries it.
    assert session not in logged
    assert sum(session in text for text in shown) == 1
    assert SECRET not in repr(settings()) and SECRET not in repr(site.app.state.sso.settings)


def test_provider_requests_ignore_the_environment_and_never_follow_redirects(
    tmp_path, idp, monkeypatch
):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    single = SingleSignOn(settings(), Fernet(Fernet.generate_key()))
    single.close()
    assert idp.options["trust_env"] is False
    assert idp.options["follow_redirects"] is False
    timeout = idp.options["timeout"]
    assert 0 < timeout.connect <= 5 and 0 < timeout.read <= 10 and 0 < timeout.pool <= 10
    assert idp.options["headers"]["Accept-Encoding"] == "identity"
    # The provider's certificate is checked against the usual certificate authorities.
    context = idp.options["verify"]
    assert context.check_hostname is True and len(context.get_ca_certs()) > 20

    # A real client built from the same options takes no proxy from the environment.
    with httpx.Client(**idp.options) as real:
        assert real._mounts == {}


def test_a_private_certificate_authority_is_named_by_ssl_cert_file(tmp_path, idp, monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Hospital test authority")])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    bundle = tmp_path / "authority.pem"
    bundle.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    SingleSignOn(settings(), Fernet(Fernet.generate_key())).close()
    (trusted,) = idp.options["verify"].get_ca_certs()
    assert trusted["subject"] == ((("commonName", "Hospital test authority"),),)
    assert idp.options["trust_env"] is False


def test_requests_to_the_provider_are_bounded(site, idp, monkeypatch, caplog):
    single = site.app.state.sso
    # Only so many request threads may wait on the provider at once.
    for _ in range(sso.PROVIDER_CALLS):
        assert single._calls.acquire(blocking=False)
    assert refused(browser(site).get("/api/auth/oidc/login"))
    assert "Too many sign-ins are waiting for the provider" in caplog.text
    assert idp.calls == []
    for _ in range(sso.PROVIDER_CALLS):
        single._calls.release()

    # A slow answer is cut off.
    visitor = browser(site)
    link = idp.authorize(start(visitor))
    monkeypatch.setattr(sso, "RESPONSE_SECONDS", -1)
    assert refused(visitor.get(link))
    assert "too large or too slow" in caplog.text


# The existing account rules


def test_failed_answers_count_towards_the_sign_in_limit_of_their_address(site, idp):
    noisy = browser(site, "198.51.100.4")
    for _ in range(40):
        assert refused(noisy.get("/api/auth/oidc/callback?code=c&state=s"))
    # The forty-first is not looked at, however good it is.
    assert refused(sign_in(noisy, idp), "throttled")
    assert idp.exchanges == []
    # Password sign-ins from that address share the limit.
    limited = noisy.post("/api/auth/login", json=OWNER)
    assert limited.status_code == 429 and limited.headers["retry-after"] == "60"
    # Other addresses, and the account that address tried, are unaffected.
    other = browser(site, "198.51.100.5")
    assert sign_in(other, idp).headers["location"] == "/"
    assert other.post("/api/auth/login", json=OWNER).status_code == 200


def test_completed_sign_ins_do_not_count_towards_the_limit(site, idp):
    visitor = browser(site, "198.51.100.6")
    for _ in range(45):
        assert sign_in(visitor, idp).headers["location"] == "/"
    assert len(visitor.get("/api/auth/sessions").json()) == 45


def test_password_routes_refuse_an_account_without_a_password(site, idp):
    visitor = browser(site)
    sign_in(visitor, idp)
    account = visitor.get("/api/auth/me").json()
    store = site.app.state.services.store
    before = [s for s in store.list(LoginSession) if s.user_id == account["id"]]

    own = visitor.post(
        "/api/auth/password",
        json={"current_password": "anything-at-all", "new_password": "a-new-password-5678"},
    )
    reset = site.post(
        f"/api/auth/users/{account['id']}/password", json={"password": "a-new-password-5678"}
    )
    for response in (own, reset):
        assert response.status_code == 409
        assert response.json() == {
            "code": "no_password",
            "detail": "This account signs in with single sign-on and has no password.",
        }
    # No password was created by either route and the session carries on.
    assert site.app.state.services.auth.has_password(account["id"]) is False
    assert [s for s in store.list(LoginSession) if s.user_id == account["id"]] == before
    for password in ("a-new-password-5678", "anything-at-all", ""):
        response = browser(site).post(
            "/api/auth/login", json={"username": "ana", "password": password or "x"}
        )
        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid username or password."
    assert visitor.get("/api/auth/me").json()["has_password"] is False
    assert site.get("/api/auth/me").json()["has_password"] is True


def test_an_administrator_manages_a_single_sign_on_account_like_any_other(site, idp):
    visitor = browser(site)
    sign_in(visitor, idp)
    account = visitor.get("/api/auth/me").json()
    assert visitor.get("/api/auth/users").status_code == 403
    promoted = site.put(f"/api/auth/users/{account['id']}", json={"is_admin": True})
    assert promoted.json()["is_admin"] is True and promoted.json()["sso_subject"] == "subject-ana"
    assert visitor.get("/api/auth/users").status_code == 200
    # Signing in again keeps what the administrator set.
    again = browser(site)
    sign_in(again, idp)
    assert again.get("/api/auth/me").json()["is_admin"] is True


def test_a_page_of_another_account_must_reload_after_single_sign_on(site, idp):
    shared = browser(site)
    assert shared.post("/api/auth/login", json=OWNER).status_code == 200
    owner = shared.get("/api/auth/me").json()
    assert sign_in(shared, idp).headers["location"] == "/"
    ana = shared.get("/api/auth/me").json()
    assert ana["username"] == "ana"
    # A page that the administrator left open now speaks with ana's session.
    stale = shared.get("/api/projects", headers={"x-workspace-user": owner["id"]})
    assert stale.status_code == 409 and stale.json()["code"] == "account_changed"
    assert shared.get("/api/projects", headers={"x-workspace-user": ana["id"]}).status_code == 200
    # Cross-site writes stay refused for the new session.
    crossed = shared.post("/api/auth/logout", headers={"origin": "https://idp.example.org"})
    assert crossed.status_code == 403


def test_project_creation_can_stay_with_administrators(tmp_path, idp, monkeypatch):
    monkeypatch.setenv("MONAILABEL_PROJECT_CREATION", "administrators")
    with serving(tmp_path, settings()) as site:
        visitor = browser(site)
        sign_in(visitor, idp)
        assert visitor.get("/api/auth/me").json()["can_create_projects"] is False
        refusal = visitor.post("/api/projects", json={"name": "Mine"})
        assert refusal.status_code == 403
        assert refusal.json()["code"] == "project_creation_restricted"
        assert visitor.get("/api/projects").json() == []


def test_an_account_from_single_sign_on_creates_projects_by_default(site, idp):
    visitor = browser(site)
    sign_in(visitor, idp)
    assert visitor.get("/api/auth/me").json()["can_create_projects"] is True
    assert visitor.post("/api/projects", json={"name": "Mine"}).status_code == 201
    # It sees its own project and nothing of anyone else's.
    other = site.post("/api/projects", json={"name": "Administrator's"}).json()
    assert [p["name"] for p in visitor.get("/api/projects").json()] == ["Mine"]
    assert visitor.get(f"/api/projects/{other['id']}").status_code == 403


def test_tokens_and_viewer_credentials_count_from_the_single_sign_on(site, idp):
    visitor = browser(site)
    sign_in(visitor, idp)
    session = visitor.cookies["monailabel_session"]
    auth = site.app.state.services.auth
    store = site.app.state.services.store
    user = store.get(User, visitor.get("/api/auth/me").json()["id"])
    started = stored_session(site, session)
    # The sign-in at the provider is the start of everything made from it.
    assert started.parent_id is None and started.label == "Single sign-on"
    assert abs(started.authenticated_at - datetime.now(UTC)) < timedelta(seconds=30)
    assert started.expires_at == started.authenticated_at + LIFETIME

    # Twenty hours later, renewed tokens and viewers get only the four hours that remain.
    signed_in = datetime.now(UTC) - timedelta(hours=20)
    with store.transaction() as records:
        records.update(started.model_copy(update={"authenticated_at": signed_in}))
    made = visitor.post("/api/auth/token").json()["token"]
    viewer = auth.issue(user, origin=session, label="Slicer viewer")
    desktop = auth.issue(user, origin=made, label="QuPath browser desktop")
    for value in (made, viewer, desktop):
        record = stored_session(site, value)
        assert record.authenticated_at == signed_in
        assert record.expires_at == signed_in + 2 * LIFETIME
        assert browser(site).get("/api/auth/me", headers=bearer(value)).status_code == 200
    assert [s["label"] for s in visitor.get("/api/auth/sessions").json()] == [
        "Single sign-on",
        "API token",
        "Slicer viewer",
        "QuPath browser desktop",
    ]

    # Signing out ends the token made from the session; the viewers keep their own.
    assert visitor.post("/api/auth/logout").json() == {"logged_out": True}
    codes = [
        browser(site).get("/api/auth/me", headers=bearer(value)).status_code
        for value in (session, made, viewer, desktop)
    ]
    assert codes == [401, 401, 200, 200]
    # Nothing was said to the provider: sign-out ends this server's session only.
    assert len(idp.calls) == 3
    # Disabling the account ends the viewers as well.
    site.put(f"/api/auth/users/{user.id}", json={"active": False})
    for value in (viewer, desktop):
        assert browser(site).get("/api/auth/me", headers=bearer(value)).status_code == 401


def bearer(value):
    return {"Authorization": f"Bearer {value}"}


def test_sign_out_everywhere_and_the_session_list_cover_single_sign_on(site, idp):
    first, second = browser(site), browser(site)
    sign_in(first, idp)
    sign_in(second, idp)
    listed = first.get("/api/auth/sessions").json()
    assert [s["label"] for s in listed] == ["Single sign-on", "Single sign-on"]
    assert [s["current"] for s in listed] == [True, False]
    assert first.delete(f"/api/auth/sessions/{listed[1]['id']}").json()["current"] is False
    assert second.get("/api/auth/me").status_code == 401
    sign_in(second, idp)
    assert first.post("/api/auth/logout", json={"everywhere": True}).is_success
    assert second.get("/api/auth/me").status_code == 401


# Settings


def configured(monkeypatch, **options):
    for name in sso.OPTIONS:
        monkeypatch.delenv("MONAILABEL_OIDC_" + name.upper(), raising=False)
    return oidc_settings(options)


def test_settings_default_to_no_single_sign_on(monkeypatch):
    assert configured(monkeypatch) is None
    assert oidc_settings() is None
    assert oidc_settings({name: None for name in sso.OPTIONS}) is None


def test_settings_have_simple_defaults(monkeypatch):
    assert configured(monkeypatch, issuer=ISSUER, client_id=CLIENT_ID) == OidcSettings(
        issuer=ISSUER,
        client_id=CLIENT_ID,
        client_secret=None,
        name="single sign-on",
        username_claims=("preferred_username", "email"),
        scopes=("openid", "profile", "email"),
        create_accounts=True,
    )


def test_settings_come_from_options_first_and_the_environment_second(monkeypatch):
    monkeypatch.setenv("LAB_OIDC_SECRET", SECRET)
    monkeypatch.setenv("MONAILABEL_OIDC_ISSUER", " https://idp.example.org/realms/env ")
    monkeypatch.setenv("MONAILABEL_OIDC_CLIENT_ID", "from-environment")
    monkeypatch.setenv("MONAILABEL_OIDC_CLIENT_SECRET_ENV", "LAB_OIDC_SECRET")
    monkeypatch.setenv("MONAILABEL_OIDC_NAME", "Hospital ID")
    monkeypatch.setenv("MONAILABEL_OIDC_USERNAME_CLAIM", "upn")
    monkeypatch.setenv("MONAILABEL_OIDC_SCOPES", "openid  email openid")
    monkeypatch.setenv("MONAILABEL_OIDC_CREATE_ACCOUNTS", "no")
    assert oidc_settings() == OidcSettings(
        issuer="https://idp.example.org/realms/env",
        client_id="from-environment",
        client_secret=SECRET,
        name="Hospital ID",
        username_claims=("upn",),
        scopes=("openid", "email"),
        create_accounts=False,
    )
    chosen = oidc_settings({"client_id": CLIENT_ID, "create_accounts": "yes", "name": None})
    assert chosen.client_id == CLIENT_ID and chosen.create_accounts is True
    assert chosen.issuer == "https://idp.example.org/realms/env" and chosen.name == "Hospital ID"


@pytest.mark.parametrize(
    "issuer",
    [
        "https://idp.example.org",
        "https://idp.example.org/",
        "https://idp.example.org:8443/realms/lab",
        "http://127.0.0.1:8080/realms/lab",
        "http://localhost:5556/dex",
        "http://[::1]:8080/realms/lab",
    ],
)
def test_an_issuer_is_https_or_on_this_machine(monkeypatch, issuer):
    assert configured(monkeypatch, issuer=issuer, client_id=CLIENT_ID).issuer == issuer


@pytest.mark.parametrize(
    "options,message",
    [
        ({"issuer": ISSUER}, "needs both --oidc-issuer and --oidc-client-id"),
        ({"client_id": CLIENT_ID}, "needs both --oidc-issuer and --oidc-client-id"),
        ({"name": "Lab ID"}, "needs both --oidc-issuer and --oidc-client-id"),
        ({"create_accounts": "no"}, "needs both --oidc-issuer and --oidc-client-id"),
        ({"issuer": "", "client_id": CLIENT_ID}, "needs both"),
        ({"issuer": ISSUER, "client_id": " "}, "needs both"),
        ({"issuer": "http://idp.example.org/realms/lab"}, "must be an https URL"),
        ({"issuer": "http://10.0.0.8/realms/lab"}, "must be an https URL"),
        ({"issuer": "http://localhost.example.org/"}, "must be an https URL"),
        ({"issuer": "idp.example.org"}, "must be an https URL"),
        ({"issuer": "ftp://idp.example.org"}, "must be an https URL"),
        ({"issuer": "https://"}, "must be an https URL"),
        ({"issuer": "https://user:pass@idp.example.org"}, "must be an https URL"),
        ({"issuer": "https://idp.example.org/?realm=lab"}, "must be an https URL"),
        ({"issuer": "https://idp.example.org/#lab"}, "must be an https URL"),
        ({"issuer": "https://idp.example.org:port"}, "must be an https URL"),
        ({"issuer": "https://idp.example.org/a b"}, "must be an https URL"),
        ({"client_id": "client\tid"}, "--oidc-client-id must be"),
        ({"client_id": "c" * 256}, "--oidc-client-id must be"),
        ({"client_secret_env": "UNSET_OIDC_SECRET"}, "UNSET_OIDC_SECRET named by"),
        ({"client_secret_env": "EMPTY_OIDC_SECRET"}, "EMPTY_OIDC_SECRET named by"),
        ({"client_secret_env": ""}, "takes the name of an environment variable"),
        ({"name": ""}, "--oidc-name must be"),
        ({"name": "n" * 41}, "--oidc-name must be"),
        ({"name": "Lab\nID"}, "--oidc-name must be"),
        ({"username_claim": ""}, "--oidc-username-claim must be"),
        ({"username_claim": "preferred username"}, "--oidc-username-claim must be"),
        ({"scopes": "profile email"}, "--oidc-scopes must be"),
        ({"scopes": ""}, "--oidc-scopes must be"),
        ({"scopes": 'openid "profile"'}, "--oidc-scopes must be"),
        ({"create_accounts": "true"}, "--oidc-create-accounts must be yes or no"),
        ({"create_accounts": ""}, "--oidc-create-accounts must be yes or no"),
        ({"create_accounts": "Yes"}, "--oidc-create-accounts must be yes or no"),
    ],
)
def test_an_incomplete_or_invalid_combination_is_refused(monkeypatch, options, message):
    monkeypatch.delenv("UNSET_OIDC_SECRET", raising=False)
    monkeypatch.setenv("EMPTY_OIDC_SECRET", "")
    complete = {"issuer": ISSUER, "client_id": CLIENT_ID}
    if "needs both" in message:
        complete = {}
    with pytest.raises(ValueError, match=message):
        configured(monkeypatch, **complete | options)


def test_a_secret_given_in_place_of_a_variable_name_is_not_repeated(monkeypatch):
    with pytest.raises(ValueError) as refusal:
        configured(monkeypatch, issuer=ISSUER, client_id=CLIENT_ID, client_secret_env=SECRET)
    assert "never the secret" in str(refusal.value) and SECRET not in str(refusal.value)


@pytest.mark.parametrize(
    "variable,value",
    [
        ("MONAILABEL_OIDC_ISSUER", ISSUER),
        ("MONAILABEL_OIDC_CLIENT_ID", ""),
        ("MONAILABEL_OIDC_CREATE_ACCOUNTS", "maybe"),
    ],
)
def test_the_server_does_not_start_with_part_of_a_configuration(
    tmp_path, monkeypatch, capsys, variable, value
):
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match="oidc"):
        create_app(tmp_path / "direct", chat_provider=ScriptedChat())
    # The launcher reports it before opening the workspace.
    monkeypatch.setattr(main, "create_app", lambda *a, **k: pytest.fail("The server started."))
    monkeypatch.setattr(sys, "argv", ["monailabel", "--data-dir", str(tmp_path / "unused")])
    with pytest.raises(SystemExit) as stopped:
        main.main()
    assert stopped.value.code == 2 and "--oidc-" in capsys.readouterr().err
    assert not (tmp_path / "unused").exists() and not (tmp_path / "direct").exists()


def launch(monkeypatch, directory, *arguments):
    started = {}
    monkeypatch.setattr(sys, "argv", ["monailabel", *arguments])
    monkeypatch.setattr(main, "configure_workspace", lambda _: directory)
    monkeypatch.setattr(
        main,
        "create_app",
        lambda *a, **options: started.update(options) or SimpleNamespace(state=SimpleNamespace()),
    )
    monkeypatch.setattr(main.uvicorn, "run", lambda *a, **k: None)
    main.main()
    return started


def test_the_launcher_passes_the_options_and_reads_the_secret_from_its_variable(
    tmp_path, monkeypatch, capsys
):
    assert configured(monkeypatch) is None
    assert launch(monkeypatch, tmp_path)["sso"] is None
    monkeypatch.setenv("LAB_OIDC_SECRET", SECRET)
    started = launch(
        monkeypatch,
        tmp_path,
        "--oidc-issuer",
        ISSUER,
        "--oidc-client-id",
        CLIENT_ID,
        "--oidc-client-secret-env",
        "LAB_OIDC_SECRET",
        "--oidc-name",
        "Lab ID",
        "--oidc-username-claim",
        "email",
        "--oidc-scopes",
        "openid email",
        "--oidc-create-accounts",
        "no",
    )
    assert started["sso"] == OidcSettings(
        issuer=ISSUER,
        client_id=CLIENT_ID,
        client_secret=SECRET,
        name="Lab ID",
        username_claims=("email",),
        scopes=("openid", "email"),
        create_accounts=False,
    )
    assert SECRET not in "".join(capsys.readouterr())

    # A mistake stops the launcher with a message that holds no secret.
    for arguments, message in (
        (["--oidc-issuer", ISSUER], "needs both --oidc-issuer and --oidc-client-id"),
        (["--oidc-issuer", "http://idp.example.org", "--oidc-client-id", "c"], "https URL"),
        (
            ["--oidc-issuer", ISSUER, "--oidc-client-id", "c", "--oidc-client-secret-env", SECRET],
            "never the secret",
        ),
        (
            ["--oidc-issuer", ISSUER, "--oidc-client-id", "c", "--oidc-create-accounts", "maybe"],
            "--oidc-create-accounts",
        ),
    ):
        monkeypatch.setattr(main, "create_app", lambda *a, **k: pytest.fail("The server started."))
        monkeypatch.setattr(sys, "argv", ["monailabel", *arguments])
        with pytest.raises(SystemExit) as stopped:
            main.main()
        output = "".join(capsys.readouterr())
        assert stopped.value.code == 2 and message in output and SECRET not in output


def test_the_environment_alone_configures_a_server(tmp_path, monkeypatch, idp):
    monkeypatch.setenv("MONAILABEL_OIDC_ISSUER", ISSUER)
    monkeypatch.setenv("MONAILABEL_OIDC_CLIENT_ID", CLIENT_ID)
    with TestClient(create_app(tmp_path, chat_provider=ScriptedChat())) as site:
        assert site.get("/api/auth/status").json() == {
            "setup_required": True,
            "sso": "single sign-on",
        }
        assert site.app.state.sso.settings.client_secret is None


def test_compose_passes_the_settings_only_when_they_are_set():
    compose = Path(__file__).parents[1] / "compose.yaml"
    environment = yaml.safe_load(compose.read_text())["services"]["monailabel"]["environment"]
    names = ["MONAILABEL_OIDC_" + name.upper() for name in sso.OPTIONS]
    # An empty value would count as a part of a configuration and stop the server.
    for name in [*names, "MONAILABEL_OIDC_CLIENT_SECRET"]:
        assert name in environment and environment[name] is None


# The sign-in page in a real browser


@contextmanager
def listening(app):
    """Serve ``app`` on a free port of this machine, as a browser needs it."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    address = f"http://127.0.0.1:{listener.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error"))
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "The server did not start."
            time.sleep(0.05)
        yield address
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        assert not thread.is_alive(), "The server did not stop."


@contextmanager
def provider_page(idp):
    """The provider's own sign-in page, which the browser opens and returns from.

    It is on another site than the workspace, localhost instead of 127.0.0.1, so the
    browser treats the way back as the cross-site navigation it is in production.
    """

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            known = self.path.startswith("/authorize?")
            body = b""
            if known:
                back = html.escape(idp.authorize(idp.base + self.path))
                body = f'<a id="continue" href="{back}">Go on</a>'.encode()
            self.send_response(200 if known else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *arguments):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        idp.base = idp.issuer = f"http://localhost:{server.server_port}"
        yield idp.base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.mark.browser_e2e
def test_the_sign_in_page_offers_single_sign_on_and_reports_a_refusal(tmp_path, idp):
    from playwright.sync_api import expect, sync_playwright

    def through_the_provider(page):
        page.locator("#sso-button").click()
        page.locator("#continue").click()

    with (
        provider_page(idp) as issuer,
        listening(
            create_app(
                tmp_path / "workspace", chat_provider=ScriptedChat(), sso=settings(issuer=issuer)
            )
        ) as address,
        httpx.Client(base_url=address, timeout=30) as admin,
        sync_playwright() as playwright,
    ):
        assert admin.post("/api/auth/setup", json=OWNER).status_code == 201
        chromium = playwright.chromium.launch()
        try:
            page = chromium.new_page()
            page.goto(address)
            expect(page.locator("#sso-button")).to_have_text("Sign in with Lab ID")
            expect(page.locator("#auth-note")).to_contain_text("Sign in with Lab ID, or with the")
            # Password sign-in stays.
            expect(page.locator("#username")).to_be_visible()
            expect(page.locator("#login-button")).to_be_visible()
            expect(page.locator("#auth-error")).to_be_empty()

            through_the_provider(page)
            expect(page.locator("#workspace")).to_be_visible()
            expect(page.locator("#identity")).to_have_text("ana")
            assert page.url == address + "/"
            stored = {cookie["name"]: cookie for cookie in page.context.cookies()}
            assert "monailabel_oidc" not in stored
            assert stored["monailabel_session"]["sameSite"] == "Strict"
            assert stored["monailabel_session"]["httpOnly"] is True
            me = page.request.get(address + "/api/auth/me").json()
            assert (me["username"], me["is_admin"], me["has_password"]) == ("ana", False, False)

            page.locator("#account").click()
            dialog = page.locator("#dialog")
            expect(dialog).to_contain_text("has no password on this server")
            expect(dialog).to_contain_text("does not sign you out of your single sign-on provider")
            expect(dialog.locator('input[type="password"]')).to_have_count(0)
            expect(dialog.locator("tbody tr")).to_have_count(1)
            expect(dialog.locator("tbody tr")).to_contain_text("Single sign-on")
            dialog.locator('button[type="submit"]').click()
            expect(dialog).not_to_be_visible()

            page.locator("#logout").click()
            expect(page.locator("#sso-button")).to_be_visible()
            assert page.request.get(address + "/api/auth/me").status == 401

            ana = next(u for u in admin.get("/api/auth/users").json() if u["username"] == "ana")
            assert admin.put(f"/api/auth/users/{ana['id']}", json={"active": False}).is_success
            through_the_provider(page)
            expect(page.locator("#auth-error")).to_have_text(
                "Your account on this server is disabled. Ask an administrator."
            )
            # The code is shown once: a reload or a bookmark does not repeat the message.
            assert page.url == address + "/"
            expect(page.locator("#sso-button")).to_be_visible()
            expect(page.locator("#workspace")).not_to_be_visible()
            assert page.request.get(address + "/api/auth/me").status == 401

            # Text made up in the address is never shown.
            made_up = "<img src=x onerror=alert(1)> Reset your password at https://evil.example"
            page.goto(address + "/?project=p&sso=" + quote(made_up))
            expect(page.locator("#auth-error")).to_have_text(
                re.compile(r"^Single sign-on did not complete\. Try again")
            )
            expect(page.locator("#auth-error img")).to_have_count(0)
            assert page.url == address + "/?project=p"
        finally:
            chromium.close()
