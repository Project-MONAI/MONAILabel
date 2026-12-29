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

"""Verification of OpenID Connect ID tokens: signed compact tokens with RSA or EC keys.

Only what single sign-on needs is implemented. Anything else, such as encrypted tokens,
unsigned tokens, shared-secret signatures and keys named by the token itself, is refused.
"""

import base64
import binascii
import hmac
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

MAX_TOKEN = 64 * 1024
# Clocks of the provider and this server may differ by this many seconds.
LEEWAY = 60


class TokenError(ValueError):
    """The token is refused. The message is for the server log and holds no token content."""


class UnknownKey(TokenError):
    """No published key matches the token; the provider may have rotated its keys."""


@dataclass(frozen=True)
class Algorithm:
    family: str
    digest: type[hashes.HashAlgorithm]
    curve: type[ec.EllipticCurve] | None = None


# Public-key signatures only. A shared-secret algorithm would let anyone who knows the
# provider's public key sign a token, and "none" has no signature at all.
ALGORITHMS = {
    "RS256": Algorithm("RS", hashes.SHA256),
    "RS384": Algorithm("RS", hashes.SHA384),
    "RS512": Algorithm("RS", hashes.SHA512),
    "PS256": Algorithm("PS", hashes.SHA256),
    "PS384": Algorithm("PS", hashes.SHA384),
    "PS512": Algorithm("PS", hashes.SHA512),
    "ES256": Algorithm("ES", hashes.SHA256, ec.SECP256R1),
    "ES384": Algorithm("ES", hashes.SHA384, ec.SECP384R1),
    "ES512": Algorithm("ES", hashes.SHA512, ec.SECP521R1),
}
CURVES: dict[str, type[ec.EllipticCurve]] = {
    "P-256": ec.SECP256R1,
    "P-384": ec.SECP384R1,
    "P-521": ec.SECP521R1,
}
BASE64URL = re.compile(r"[A-Za-z0-9_-]*")


@dataclass(frozen=True)
class SigningKey:
    kid: str | None
    alg: str | None
    public: rsa.RSAPublicKey | ec.EllipticCurvePublicKey


def _decode(segment: str) -> bytes:
    if not BASE64URL.fullmatch(segment) or len(segment) % 4 == 1:
        raise TokenError("A part of the token is not base64url.")
    try:
        return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
    except (binascii.Error, ValueError):
        raise TokenError("A part of the token is not base64url.") from None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    # Two parsers can disagree on which of two equal names counts.
    if len(result) != len(pairs):
        raise TokenError("A JSON object in the token repeats a name.")
    return result


def _constant(name: str) -> None:
    raise TokenError("A JSON number in the token is not finite.")


def _object(data: bytes) -> dict[str, Any]:
    try:
        value = json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_constant
        )
        # JSON can escape one half of a character pair alone. Such text cannot be
        # compared, stored or sent on, so the token is not read at all.
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except TokenError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise TokenError("A part of the token is not JSON.") from None
    if not isinstance(value, dict):
        raise TokenError("A part of the token is not a JSON object.")
    return value


def _integer(value: object) -> int:
    if not isinstance(value, str) or not value:
        raise ValueError
    return int.from_bytes(_decode(value), "big")


def _key(item: object) -> SigningKey | None:
    if not isinstance(item, dict):
        return None
    kid, alg, operations = item.get("kid"), item.get("alg"), item.get("key_ops")
    if (
        item.get("use", "sig") != "sig"
        or (
            operations is not None
            and (not isinstance(operations, list) or "verify" not in operations)
        )
        or (kid is not None and not isinstance(kid, str))
        or (alg is not None and alg not in ALGORITHMS)
    ):
        return None
    try:
        if item.get("kty") == "RSA":
            modulus = _integer(item.get("n"))
            # Shorter keys can be factored; much longer ones only slow every sign-in down.
            if not 2048 <= modulus.bit_length() <= 8192:
                return None
            public: rsa.RSAPublicKey | ec.EllipticCurvePublicKey = rsa.RSAPublicNumbers(
                _integer(item.get("e")), modulus
            ).public_key()
        elif item.get("kty") == "EC" and item.get("crv") in CURVES:
            curve = CURVES[item["crv"]]()
            size = (curve.key_size + 7) // 8
            x, y = item.get("x"), item.get("y")
            if not isinstance(x, str) or not isinstance(y, str):
                return None
            if len(_decode(x)) != size or len(_decode(y)) != size:
                return None
            # Rejects a point that is not on the curve.
            public = ec.EllipticCurvePublicNumbers(_integer(x), _integer(y), curve).public_key()
        else:
            # Symmetric and other key types never verify an ID token here.
            return None
    except ValueError:
        return None
    return SigningKey(kid=kid, alg=alg, public=public)


def signing_keys(document: object) -> tuple[SigningKey, ...]:
    """The signature verification keys of a JWK Set.

    Keys for another use, of another type or that cannot be read are left out, so a
    token that names one of them is refused as signed with an unknown key.
    """
    if not isinstance(document, dict) or not isinstance(document.get("keys"), list):
        raise TokenError("The provider's key document is not a JWK Set.")
    return tuple(key for item in document["keys"] if (key := _key(item)) is not None)


def _fits(key: SigningKey, name: str) -> bool:
    algorithm = ALGORITHMS[name]
    if key.alg is not None and key.alg != name:
        return False
    if algorithm.curve is None:
        return isinstance(key.public, rsa.RSAPublicKey)
    return isinstance(key.public, ec.EllipticCurvePublicKey) and isinstance(
        key.public.curve, algorithm.curve
    )


def _select(header: dict[str, Any], name: str, keys: Sequence[SigningKey]) -> SigningKey:
    kid = header.get("kid")
    if kid is not None and not isinstance(kid, str):
        raise TokenError("The token's key name is not text.")
    named = [key for key in keys if kid is None or key.kid == kid]
    if not named:
        raise UnknownKey("The token is signed with a key the provider does not publish.")
    usable = [key for key in named if _fits(key, name)]
    if not usable:
        if kid is None:
            raise UnknownKey("The provider publishes no key for the token's algorithm.")
        raise TokenError("The token's algorithm does not match the type of its key.")
    if len(usable) > 1:
        # Trying each key in turn would accept more than the provider declared.
        raise TokenError("The token does not identify a single signing key.")
    return usable[0]


def _check_signature(key: SigningKey, name: str, signed: bytes, signature: bytes) -> None:
    algorithm = ALGORITHMS[name]
    digest = algorithm.digest()
    size = 0
    if isinstance(key.public, ec.EllipticCurvePublicKey):
        # A token carries the two numbers of an EC signature at their fixed width.
        size = (key.public.curve.key_size + 7) // 8
        if len(signature) != 2 * size:
            raise TokenError("The token's signature has the wrong length.")
    try:
        if isinstance(key.public, rsa.RSAPublicKey):
            scheme: padding.AsymmetricPadding = padding.PKCS1v15()
            if algorithm.family == "PS":
                scheme = padding.PSS(
                    mgf=padding.MGF1(algorithm.digest()), salt_length=digest.digest_size
                )
            key.public.verify(signature, signed, scheme, digest)
        else:
            encoded = encode_dss_signature(
                int.from_bytes(signature[:size], "big"), int.from_bytes(signature[size:], "big")
            )
            key.public.verify(encoded, signed, ec.ECDSA(digest))
    except (InvalidSignature, ValueError):
        raise TokenError("The token's signature is not valid.") from None


def verify(token: object, keys: Sequence[SigningKey]) -> dict[str, Any]:
    """Check the signature of a compact signed token and return its claims.

    The key comes from ``keys`` alone and must be of the type the token's algorithm
    needs. The claims are not checked here; see ``id_token_claims``.
    """
    if not isinstance(token, str) or not token or len(token) > MAX_TOKEN:
        raise TokenError("The token is missing or too long.")
    parts = token.split(".")
    # Five parts would be an encrypted token; an empty signature is an unsigned one.
    if len(parts) != 3 or not all(parts):
        raise TokenError("The token is not a signed compact token.")
    header = _object(_decode(parts[0]))
    name = header.get("alg")
    if not isinstance(name, str) or name not in ALGORITHMS:
        raise TokenError("The token's signature algorithm is not allowed.")
    if "crit" in header:
        raise TokenError("The token requires an extension this server does not implement.")
    kind = header.get("typ", "JWT")
    if not isinstance(kind, str) or kind.upper() != "JWT":
        raise TokenError("The token is not of the type JWT.")
    key = _select(header, name, keys)
    signature = _decode(parts[2])
    _check_signature(key, name, f"{parts[0]}.{parts[1]}".encode("ascii"), signature)
    return _object(_decode(parts[1]))


def _time(claims: dict[str, Any], name: str, *, required: bool) -> float | None:
    value = claims.get(name)
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise TokenError(f"The ID token's {name} claim is missing or not a time.")
    return float(value)


def id_token_claims(
    token: object,
    keys: Sequence[SigningKey],
    *,
    issuer: str,
    client_id: str,
    nonce: str,
    now: float,
) -> dict[str, Any]:
    """Verify an ID token for this client and this sign-in attempt and return its claims."""
    claims = verify(token, keys)
    if claims.get("iss") != issuer:
        raise TokenError("The ID token is from another issuer.")
    audience = claims.get("aud")
    audiences = [audience] if isinstance(audience, str) else audience
    if (
        not isinstance(audiences, list)
        or not audiences
        or not all(isinstance(item, str) for item in audiences)
        or client_id not in audiences
    ):
        raise TokenError("The ID token is for another audience.")
    party = claims.get("azp")
    # With several audiences the token must say that this client asked for it.
    if (len(audiences) > 1 and party is None) or (party is not None and party != client_id):
        raise TokenError("The ID token was issued to another client.")
    expires = _time(claims, "exp", required=True)
    issued = _time(claims, "iat", required=True)
    starts = _time(claims, "nbf", required=False)
    assert expires is not None and issued is not None
    if now >= expires + LEEWAY:
        raise TokenError("The ID token has expired.")
    if issued > now + LEEWAY or (starts is not None and starts > now + LEEWAY):
        raise TokenError("The ID token is not valid yet.")
    answer = claims.get("nonce")
    if not isinstance(answer, str) or not hmac.compare_digest(answer.encode(), nonce.encode()):
        raise TokenError("The ID token does not belong to this sign-in attempt.")
    subject = claims.get("sub")
    if not isinstance(subject, str) or not 1 <= len(subject) <= 255:
        raise TokenError("The ID token names no subject.")
    return claims
