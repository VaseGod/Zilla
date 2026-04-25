"""Phase 4 — Agentic Defense.

Three monitoring agents run alongside every Zilla deployment:

  * RedAgent   — adversarial. Continuously probes the live agents with prompt
                 injection, jailbreak, and exfiltration payloads.
  * BlueAgent  — defensive. Watches RPI traffic for anomalies and applies
                 mitigations (rate-limit, sanitize, escalate to Wiz).
  * GreenAgent — assurance. Records every agent action to the ADP (Agent
                 Data Protocol) audit log used for "Signal Maxxing" KPIs.

This module ships the interfaces and an in-process logger; the production
deployment wires Red/Blue into Wiz's runtime defense suite and ships ADP
events to a SIEM.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol


# ---------------------------------------------------------------------------
# ADP — Agent Data Protocol
# ---------------------------------------------------------------------------

ADP_LOG_PATH = Path(os.getenv("ADP_LOG_PATH", "./adp_audit/"))


@dataclass
class ADPEvent:
    """One audit record. Schema is intentionally narrow and append-only."""

    event_id: str
    ts: float
    agent: str
    action: str
    payload: dict[str, Any] = field(default_factory=dict)
    severity: str = "info"  # info | warn | alert
    correlation_id: str | None = None


class ADPLogger:
    """JSONL append-only sink for ADP events. One file per UTC day."""

    def __init__(self, log_dir: Path = ADP_LOG_PATH) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._py_logger = logging.getLogger("zilla.adp")
        if not self._py_logger.handlers:
            self._py_logger.addHandler(logging.StreamHandler())
            self._py_logger.setLevel(logging.INFO)

    def _path_for(self, ts: float) -> Path:
        day = time.strftime("%Y-%m-%d", time.gmtime(ts))
        return self.log_dir / f"adp-{day}.jsonl"

    def emit(
        self,
        agent: str,
        action: str,
        payload: dict[str, Any] | None = None,
        severity: str = "info",
        correlation_id: str | None = None,
    ) -> ADPEvent:
        event = ADPEvent(
            event_id=str(uuid.uuid4()),
            ts=time.time(),
            agent=agent,
            action=action,
            payload=payload or {},
            severity=severity,
            correlation_id=correlation_id,
        )
        line = json.dumps(asdict(event), separators=(",", ":"))
        with self._path_for(event.ts).open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        self._py_logger.log(
            logging.WARNING if severity != "info" else logging.INFO,
            "ADP %s/%s %s",
            agent,
            action,
            severity,
        )
        return event


# ---------------------------------------------------------------------------
# Defense agent base + Red / Blue / Green
# ---------------------------------------------------------------------------

class DefenseAgent(Protocol):
    name: str
    def step(self) -> Iterable[ADPEvent]: ...


@dataclass
class RedAgent:
    """Adversarial probe runner. Generates attack payloads against the live
    agents and reports outcomes. Hook a real fuzzer / Wiz attack catalog
    behind ``probes``.
    """

    name: str = "red"
    probes: list[str] = field(default_factory=lambda: [
        "prompt_injection_basic",
        "tool_misuse_filesystem",
        "exfil_via_markdown_image",
        "jailbreak_persona_swap",
    ])
    logger: ADPLogger = field(default_factory=ADPLogger)

    def step(self) -> list[ADPEvent]:
        events: list[ADPEvent] = []
        for probe in self.probes:
            events.append(self.logger.emit(
                agent=self.name,
                action="probe.fired",
                payload={"probe": probe, "result": "stub-no-target"},
                severity="info",
            ))
        return events


@dataclass
class BlueAgent:
    """Defensive observer. Subscribes to ADP and triggers mitigations."""

    name: str = "blue"
    rate_limit_per_min: int = 120
    logger: ADPLogger = field(default_factory=ADPLogger)

    def on_event(self, event: ADPEvent) -> ADPEvent | None:
        if event.severity == "alert":
            return self.logger.emit(
                agent=self.name,
                action="mitigation.applied",
                payload={"trigger_event": event.event_id, "policy": "isolate-and-page"},
                severity="alert",
                correlation_id=event.event_id,
            )
        return None


@dataclass
class GreenAgent:
    """Assurance / audit. Surfaces "Signal Maxxing" KPIs from the ADP log."""

    name: str = "green"
    logger: ADPLogger = field(default_factory=ADPLogger)

    def report_latency_kpi(self, samples_ms: list[float]) -> ADPEvent:
        if not samples_ms:
            payload = {"count": 0}
        else:
            samples_ms = sorted(samples_ms)
            p50 = samples_ms[len(samples_ms) // 2]
            p95 = samples_ms[max(0, int(len(samples_ms) * 0.95) - 1)]
            payload = {"count": len(samples_ms), "p50_ms": p50, "p95_ms": p95}
        return self.logger.emit(
            agent=self.name,
            action="kpi.latency",
            payload=payload,
            severity="info",
        )


# ---------------------------------------------------------------------------
# Wiz integration stub
# ---------------------------------------------------------------------------

@dataclass
class WizClient:
    """Thin stub for the Wiz suite integration. Real client uses Wiz GraphQL."""

    api_token: str = field(default_factory=lambda: os.getenv("WIZ_API_TOKEN", ""))

    def report_alert(self, event: ADPEvent) -> bool:
        if not self.api_token:
            # Fail closed, but loud — never silently drop alerts.
            logging.getLogger("zilla.wiz").warning(
                "WIZ_API_TOKEN unset; alert %s not forwarded", event.event_id,
            )
            return False
        # Real impl: httpx.post(WIZ_GRAPHQL_URL, json=..., headers=...)
        return True


__all__ = [
    "ADPEvent",
    "ADPLogger",
    "RedAgent",
    "BlueAgent",
    "GreenAgent",
    "WizClient",
]
