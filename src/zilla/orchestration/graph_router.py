"""Phase 3 — Graph-based ADK router.

Routes incoming agent tasks to the appropriate executor based on a complexity
score. Simple, narrow tasks stay on the local Qwen service to keep latency
low and data on-prem; complex / cross-domain tasks are escalated to Gemini
3.1 Pro via the Agentic Data Cloud.

This is an interface stub — the full ADK graph (nodes for retrieval, tool
use, multi-agent fan-out) plugs in here.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Protocol


class Route(str, Enum):
    LOCAL_QWEN = "local_qwen"
    FRONTIER_GEMINI = "frontier_gemini"


@dataclass
class TaskEnvelope:
    task: str
    estimated_tokens: int = 0
    requires_tools: bool = False
    requires_multimodal: bool = False
    cross_domain: bool = False
    metadata: dict[str, str] = field(default_factory=dict)


class Executor(Protocol):
    def __call__(self, envelope: TaskEnvelope) -> str: ...


# ---------------------------------------------------------------------------
# Complexity scoring
# ---------------------------------------------------------------------------

# Heuristics — intentionally simple; the production version is a learned
# classifier trained on routing telemetry.
_COMPLEX_KEYWORDS = re.compile(
    r"\b("
    r"refactor|architect|cross[- ]?cloud|orchestrat|migrat|optimi[sz]e|"
    r"prove|formal|theorem|long[- ]?context|multi[- ]?modal|vision|video|"
    r"audio|legal|compliance|strategy|design"
    r")\b",
    re.IGNORECASE,
)

LOCAL_TOKEN_BUDGET = int(os.getenv("ZILLA_LOCAL_TOKEN_BUDGET", "8000"))


def complexity_score(envelope: TaskEnvelope) -> float:
    """Return a score in [0, 1]. Higher == route to frontier."""
    score = 0.0
    if envelope.requires_multimodal:
        score += 0.4
    if envelope.cross_domain:
        score += 0.3
    if envelope.requires_tools:
        score += 0.15
    if envelope.estimated_tokens > LOCAL_TOKEN_BUDGET:
        score += 0.25
    if _COMPLEX_KEYWORDS.search(envelope.task):
        score += 0.25
    return min(score, 1.0)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

@dataclass
class GraphRouter:
    """Two-node ADK graph: classify -> dispatch.

    Real deployments extend this to a fan-out graph (research / planner /
    tool-use sub-agents), but the routing primitive lives here.
    """

    threshold: float = 0.5
    local_executor: Executor | None = None
    frontier_executor: Executor | None = None
    on_decision: Callable[[TaskEnvelope, Route, float], None] | None = None

    def decide(self, envelope: TaskEnvelope) -> tuple[Route, float]:
        score = complexity_score(envelope)
        route = Route.FRONTIER_GEMINI if score >= self.threshold else Route.LOCAL_QWEN
        if self.on_decision:
            self.on_decision(envelope, route, score)
        return route, score

    def dispatch(self, envelope: TaskEnvelope) -> str:
        route, score = self.decide(envelope)
        executor = (
            self.frontier_executor if route is Route.FRONTIER_GEMINI else self.local_executor
        )
        if executor is None:
            return f"[router-stub] would route to {route.value} (score={score:.2f})"
        return executor(envelope)


# ---------------------------------------------------------------------------
# Default executor stubs
# ---------------------------------------------------------------------------

def local_qwen_executor(envelope: TaskEnvelope) -> str:
    base = os.getenv("QWEN_BASE_URL", "http://localhost:8000/v1")
    return f"[qwen@{base}] handled: {envelope.task[:80]}"


def frontier_gemini_executor(envelope: TaskEnvelope) -> str:
    project = os.getenv("GCP_PROJECT_ID", "<unset-gcp-project>")
    return f"[gemini-3.1-pro@{project}] handled: {envelope.task[:80]}"


def default_router() -> GraphRouter:
    return GraphRouter(
        local_executor=local_qwen_executor,
        frontier_executor=frontier_gemini_executor,
    )


__all__ = [
    "Route",
    "TaskEnvelope",
    "GraphRouter",
    "complexity_score",
    "default_router",
    "local_qwen_executor",
    "frontier_gemini_executor",
]
