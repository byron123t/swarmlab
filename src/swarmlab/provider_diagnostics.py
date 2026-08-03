from __future__ import annotations

import errno
import re
import socket
from typing import Any, Mapping
from urllib.error import URLError


def safe_transport_diagnostic(error: BaseException) -> dict[str, Any]:
    """Classify a transport failure without leaking credentials or request data."""

    reason = error.reason if isinstance(error, URLError) else error
    message = " ".join(str(reason).split())
    message = re.sub(
        r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?[^\s,;\"}]+",
        r"\1[REDACTED]",
        message,
    )[:500]
    category = "transport"
    error_number = getattr(reason, "errno", None)
    if isinstance(reason, (TimeoutError, socket.timeout)):
        category = "timeout"
    elif isinstance(reason, socket.gaierror):
        category = "dns"
    elif error_number in {errno.ECONNREFUSED, 61, 111, 10061}:
        category = "connection_refused"
    elif error_number in {errno.ECONNRESET, 54, 104, 10054}:
        category = "connection_reset"
    elif "timed out" in message.lower():
        category = "timeout"
    elif "name or service not known" in message.lower() or "nodename nor servname" in message.lower():
        category = "dns"
    return {
        "classification": category,
        "reason_type": type(reason).__name__,
        "errno": error_number,
        "message": message or type(reason).__name__,
    }


def exception_diagnostic(error: BaseException) -> dict[str, Any]:
    value: dict[str, Any] = {
        "type": type(error).__name__,
        "message": str(error)[:1200],
    }
    diagnostic = getattr(error, "diagnostic", None)
    if isinstance(diagnostic, Mapping):
        value["diagnostic"] = dict(diagnostic)
    if isinstance(error, URLError):
        value["transport"] = safe_transport_diagnostic(error)
    elif isinstance(error.__cause__, URLError):
        value["transport"] = safe_transport_diagnostic(error.__cause__)
    return value


def transport_error_message(label: str, error: BaseException) -> str:
    diagnostic = safe_transport_diagnostic(error)
    detail = diagnostic["message"]
    return f"{label} {diagnostic['classification']}: {detail}"
