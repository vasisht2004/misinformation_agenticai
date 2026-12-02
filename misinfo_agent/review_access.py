"""Authorization for the Streamlit review desk; Python callers are trusted operators."""
from __future__ import annotations

import math
import time
from collections.abc import Mapping


def reviewer_identity(claims: Mapping, allowed: list[str], *, now: float | None = None) -> str:
    """Use provider issuer + stable subject, never a user-editable display name."""
    if not claims.get("is_logged_in"):
        raise PermissionError("Sign in to access the review desk.")
    issuer, subject = str(claims.get("iss") or ""), str(claims.get("sub") or "")
    try:
        expires = float(claims.get("exp", 0))
    except (TypeError, ValueError):
        expires = 0
    if not math.isfinite(expires) or expires <= (time.time() if now is None else now):
        raise PermissionError("Your identity token has expired. Sign out and sign in again.")
    identity = issuer + "|" + subject
    if not issuer or not subject or identity not in allowed:
        raise PermissionError("This account is not on the reviewer allowlist.")
    return identity
