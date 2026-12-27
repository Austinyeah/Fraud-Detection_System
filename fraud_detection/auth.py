"""API-key authentication and simple role checks."""

from __future__ import annotations

import hmac
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Principal:
    name: str
    role: str


class AuthError(PermissionError):
    """Raised when a request is unauthenticated or unauthorized."""


def load_api_keys() -> dict[str, Principal]:
    """Parse FRAUD_API_KEYS as role:secret pairs separated by commas.

    Example: investigator:dev-investigator-key,admin:dev-admin-key
    """

    raw = os.environ.get("FRAUD_API_KEYS", "").strip()
    keys: dict[str, Principal] = {}
    if not raw:
        return keys
    for item in raw.split(","):
        if ":" not in item:
            continue
        role, secret = item.split(":", 1)
        role = role.strip()
        secret = secret.strip()
        if role and secret:
            keys[secret] = Principal(name=role, role=role)
    return keys


def authenticate(api_key: str | None) -> Principal:
    keys = load_api_keys()
    if not keys:
        raise AuthError("FRAUD_API_KEYS is not configured.")
    if not api_key:
        raise AuthError("Missing API key.")
    provided = api_key.encode("utf-8")
    for secret, principal in keys.items():
        expected = secret.encode("utf-8")
        if len(expected) == len(provided) and hmac.compare_digest(expected, provided):
            return principal
    raise AuthError("Invalid API key.")


def require_role(principal: Principal, allowed: set[str]) -> None:
    if principal.role not in allowed and principal.role != "admin":
        raise AuthError(f"Role '{principal.role}' is not permitted for this action.")
