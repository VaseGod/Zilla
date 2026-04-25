"""Edge sanitization layer — OpenAI Privacy Filter (1.5B/50M MoE) integration.

This module is the *first* hop on every outbound prompt. It redacts PII before
any payload leaves the trust boundary toward a frontier API (Phase 2 Plan
Agent) or an external tool. The real implementation calls the Privacy Filter
MoE endpoint; this scaffold ships a deterministic regex fallback so the rest
of the pipeline is testable without weights.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable

import httpx

PRIVACY_FILTER_URL = os.getenv(
    "PRIVACY_FILTER_URL", "http://localhost:8090/v1/redact"
)

# Conservative fallback patterns. Order matters — longer / more-specific first.
_FALLBACK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}\b")),
    ("SSN",   re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("IPV4",  re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("API_KEY", re.compile(r"\b(?:sk|pk|ak)-[A-Za-z0-9]{20,}\b")),
)


@dataclass
class RedactionResult:
    sanitized: str
    entities: list[dict[str, str]] = field(default_factory=list)
    used_fallback: bool = False

    @property
    def redacted_count(self) -> int:
        return len(self.entities)


class PrivacyFilter:
    """Client for the OpenAI Privacy Filter MoE (1.5B router / 50M experts).

    The real service exposes POST /v1/redact returning ``{sanitized, entities}``.
    If the service is unreachable, we fall back to regex redaction so the
    pipeline fails closed (sanitized) rather than open (leaks PII).
    """

    def __init__(
        self,
        endpoint: str = PRIVACY_FILTER_URL,
        timeout: float = 2.0,
        entity_types: Iterable[str] | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.timeout = timeout
        self.entity_types = tuple(entity_types) if entity_types else None

    def redact(self, text: str) -> RedactionResult:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    self.endpoint,
                    json={"text": text, "entity_types": self.entity_types},
                )
                resp.raise_for_status()
                payload = resp.json()
                return RedactionResult(
                    sanitized=payload["sanitized"],
                    entities=payload.get("entities", []),
                )
        except (httpx.HTTPError, KeyError, ValueError):
            return self._fallback_redact(text)

    @staticmethod
    def _fallback_redact(text: str) -> RedactionResult:
        entities: list[dict[str, str]] = []
        sanitized = text
        for label, pattern in _FALLBACK_PATTERNS:
            def _sub(match: re.Match[str], _label: str = label) -> str:
                entities.append({"type": _label, "value": match.group(0)})
                return f"[REDACTED:{_label}]"

            sanitized = pattern.sub(_sub, sanitized)
        return RedactionResult(sanitized=sanitized, entities=entities, used_fallback=True)


def sanitize(text: str) -> str:
    """Module-level convenience wrapper for one-shot redaction."""
    return PrivacyFilter().redact(text).sanitized


__all__ = ["PrivacyFilter", "RedactionResult", "sanitize"]
