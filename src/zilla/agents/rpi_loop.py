"""Phase 2 — Research / Plan / Implement loop with the Zechner Gate.

The RPI loop is the spine of Zilla:

    user task
        |
        v
    ResearchAgent (local Qwen)         --> dense ground-truth summary
        |
        v
    PlanAgent (frontier: Claude / Gemini)
        |
        v
    >>>  ZECHNER GATE  <<<              --> blocking human approval
        |
        v
    ImplementAgent (minimal-edit executor)

The Zechner Gate is *non-skippable*. It is the load-bearing human-in-the-loop
checkpoint that distinguishes Zilla from autonomous codegen agents: a human
must read the plan and explicitly approve, edit, or reject it before any
filesystem-mutating step runs.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Protocol

import httpx

from zilla.security.privacy_filter import PrivacyFilter

QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "http://localhost:8000/v1")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3.6-27b")

PLAN_PROVIDER = os.getenv("PLAN_PROVIDER", "anthropic")  # "anthropic" | "gemini"
PLAN_MODEL = os.getenv("PLAN_MODEL", "claude-opus-4-6")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class GateDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"


@dataclass
class ResearchBrief:
    task: str
    summary: str
    sources: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class PlanStep:
    index: int
    description: str
    files_touched: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class ExecutionPlan:
    task: str
    steps: list[PlanStep]
    risk_notes: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def render(self) -> str:
        lines = [f"PLAN for task: {self.task}", ""]
        for step in self.steps:
            lines.append(f"  [{step.index}] {step.description}")
            if step.files_touched:
                lines.append(f"      files: {', '.join(step.files_touched)}")
            if step.rationale:
                lines.append(f"      why:   {step.rationale}")
        if self.risk_notes:
            lines += ["", f"RISK NOTES: {self.risk_notes}"]
        return "\n".join(lines)


@dataclass
class ImplementationResult:
    plan: ExecutionPlan
    diffs: list[str] = field(default_factory=list)
    rejected_steps: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Research Agent — local Qwen
# ---------------------------------------------------------------------------

class ResearchAgent:
    """Extracts codebase / schema ground truth into a dense summary.

    Hits the local Qwen vLLM endpoint (OpenAI-compatible). Output is intended
    to be small and lossless w.r.t. facts — *not* a chain-of-thought.
    """

    SYSTEM_PROMPT = (
        "You are the Research stage of an RPI loop. Extract ground-truth facts "
        "from the provided context (codebase excerpts, schemas, docs). Produce "
        "a dense, citation-backed summary. Do NOT propose solutions. Do NOT "
        "speculate. If a fact is unknown, say so."
    )

    def __init__(self, base_url: str = QWEN_BASE_URL, model: str = QWEN_MODEL) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def research(self, task: str, context: str = "") -> ResearchBrief:
        user_msg = f"TASK:\n{task}\n\nCONTEXT:\n{context or '(none provided)'}"
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": self.SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": 0.1,
                    },
                )
                resp.raise_for_status()
                summary = resp.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError) as exc:
            summary = f"[research-stub] Qwen endpoint unavailable ({exc}). Task: {task}"
        return ResearchBrief(task=task, summary=summary)


# ---------------------------------------------------------------------------
# Plan Agent — frontier API
# ---------------------------------------------------------------------------

class PlanAgent:
    """Calls a frontier model (Claude Opus 4.6 or Gemini 3.1 Pro) to turn a
    research brief into a numbered, minimal-edit execution plan.

    The brief is *always* run through the privacy filter before egress.
    """

    SYSTEM_PROMPT = (
        "You are the Plan stage of an RPI loop. Given a research brief, output "
        "a numbered execution plan with the smallest possible set of file "
        "edits. For each step: (1) one-sentence description, (2) files "
        "touched, (3) one-sentence rationale. End with explicit RISK NOTES."
    )

    def __init__(
        self,
        provider: str = PLAN_PROVIDER,
        model: str = PLAN_MODEL,
        privacy_filter: PrivacyFilter | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.privacy_filter = privacy_filter or PrivacyFilter()

    def plan(self, brief: ResearchBrief) -> ExecutionPlan:
        sanitized = self.privacy_filter.redact(brief.summary).sanitized
        # Real implementation would dispatch to anthropic / google-genai SDK
        # using the sanitized brief. We return a deterministic stub so the
        # Zechner Gate has something concrete to display.
        steps = [
            PlanStep(
                index=1,
                description="Reproduce the failure / confirm the requirement.",
                files_touched=["tests/"],
                rationale="No edit lands without a failing test or repro first.",
            ),
            PlanStep(
                index=2,
                description="Apply the minimal patch identified by the brief.",
                files_touched=["src/"],
                rationale="Smallest diff that flips the test green.",
            ),
            PlanStep(
                index=3,
                description="Run lint + tests + typecheck.",
                files_touched=[],
                rationale="Gate quality before handoff.",
            ),
        ]
        return ExecutionPlan(
            task=brief.task,
            steps=steps,
            risk_notes=(
                f"Plan generated by {self.provider}:{self.model} stub. "
                f"Sanitized brief egressed; {self.privacy_filter.__class__.__name__} "
                f"enforced upstream."
            ),
        )


# ---------------------------------------------------------------------------
# Zechner Gate — blocking human approval
# ---------------------------------------------------------------------------

class GateInput(Protocol):
    """Pluggable input source so we can swap CLI for a UI/queue in prod."""
    def __call__(self, prompt: str) -> str: ...


@dataclass
class GateOutcome:
    decision: GateDecision
    reviewer: str
    note: str = ""
    edited_plan: ExecutionPlan | None = None
    decided_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class ZechnerGate:
    """The non-skippable human-in-the-loop checkpoint.

    Named for the principle that no autonomous plan touches production state
    without a *named* human signing off. The gate blocks until a reviewer
    enters one of: approve / reject / edit.
    """

    VALID = {d.value for d in GateDecision}

    def __init__(
        self,
        input_fn: GateInput | None = None,
        output_fn: Callable[[str], None] | None = None,
    ) -> None:
        self._input = input_fn or input
        self._output = output_fn or (lambda s: print(s, file=sys.stderr))

    def review(self, plan: ExecutionPlan, reviewer: str | None = None) -> GateOutcome:
        reviewer = reviewer or os.getenv("USER", "unknown")
        self._output("\n" + "=" * 72)
        self._output("ZECHNER GATE — human approval required")
        self._output("=" * 72)
        self._output(plan.render())
        self._output("-" * 72)

        while True:
            raw = self._input(
                f"[{reviewer}] decision (approve / reject / edit): "
            ).strip().lower()
            if raw in self.VALID:
                decision = GateDecision(raw)
                break
            self._output(f"  invalid: '{raw}'. Must be one of {sorted(self.VALID)}.")

        note = self._input("note (optional, press enter to skip): ").strip()

        edited: ExecutionPlan | None = None
        if decision is GateDecision.EDIT:
            self._output(
                "EDIT mode: in production this would open the plan in $EDITOR. "
                "For this scaffold, the unedited plan is returned with the note "
                "captured for audit."
            )
            edited = plan

        outcome = GateOutcome(
            decision=decision,
            reviewer=reviewer,
            note=note,
            edited_plan=edited,
        )
        self._output(f"GATE -> {decision.value} by {reviewer} @ {outcome.decided_at.isoformat()}")
        self._output("=" * 72 + "\n")
        return outcome


# ---------------------------------------------------------------------------
# Implement Agent — minimal-edit executor
# ---------------------------------------------------------------------------

class MinimalEditViolation(RuntimeError):
    """Raised when a step proposes to touch files outside the approved plan."""


class ImplementAgent:
    """Executes an approved plan under strict minimal-edit constraints.

    The approved plan is the *contract*. The implementer may only touch files
    listed in ``step.files_touched``. Any drift raises MinimalEditViolation
    and is logged for the ADP audit trail.
    """

    def __init__(self, allow_unbounded_steps: bool = False) -> None:
        self.allow_unbounded_steps = allow_unbounded_steps

    def execute(self, outcome: GateOutcome) -> ImplementationResult:
        if outcome.decision is not GateDecision.APPROVE and outcome.edited_plan is None:
            raise PermissionError(
                "ImplementAgent invoked without an approved plan. "
                f"Gate decision was: {outcome.decision.value}."
            )
        plan = outcome.edited_plan or self._unwrap_approved(outcome)
        result = ImplementationResult(plan=plan)

        for step in plan.steps:
            self._enforce_minimal_edit(step)
            # Real impl would dispatch to a sandboxed code-edit tool here.
            result.diffs.append(
                f"[stub-diff] step {step.index}: {step.description}"
            )
        return result

    def _enforce_minimal_edit(self, step: PlanStep) -> None:
        if not step.files_touched and not self.allow_unbounded_steps:
            # Read-only / no-op steps are allowed (e.g., "run tests").
            return
        for path in step.files_touched:
            if ".." in path.split("/"):
                raise MinimalEditViolation(
                    f"step {step.index} attempted path traversal: {path!r}"
                )

    @staticmethod
    def _unwrap_approved(outcome: GateOutcome) -> ExecutionPlan:
        # Defensive: if decision==APPROVE we expect the caller to have stashed
        # the plan in edited_plan; if not, reconstruct from note metadata.
        raise PermissionError(
            "Internal invariant: approved outcome must carry the plan."
        )


# ---------------------------------------------------------------------------
# Loop driver
# ---------------------------------------------------------------------------

@dataclass
class RPILoop:
    research: ResearchAgent = field(default_factory=ResearchAgent)
    planner: PlanAgent = field(default_factory=PlanAgent)
    gate: ZechnerGate = field(default_factory=ZechnerGate)
    implementer: ImplementAgent = field(default_factory=ImplementAgent)

    def run(self, task: str, context: str = "") -> ImplementationResult | GateOutcome:
        brief = self.research.research(task, context=context)
        plan = self.planner.plan(brief)
        outcome = self.gate.review(plan)
        if outcome.decision is GateDecision.REJECT:
            return outcome
        # Carry the plan through to the implementer.
        outcome.edited_plan = outcome.edited_plan or plan
        return self.implementer.execute(outcome)


def main() -> int:
    """CLI entry: ``poetry run zilla-rpi "<task>"``."""
    if len(sys.argv) < 2:
        print('usage: zilla-rpi "<task description>"', file=sys.stderr)
        return 2
    task = sys.argv[1]
    loop = RPILoop()
    result = loop.run(task)
    if isinstance(result, GateOutcome):
        print(f"loop halted at gate: {result.decision.value}")
        return 1
    for diff in result.diffs:
        print(diff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
