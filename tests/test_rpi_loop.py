"""Smoke test: full RPI loop with a scripted Zechner Gate.

Exercises the loop end-to-end without any network calls — Qwen and the
frontier planner both fall back to their offline stubs.
"""

from __future__ import annotations

from zilla.agents.rpi_loop import (
    GateDecision,
    GateOutcome,
    ImplementationResult,
    RPILoop,
    ZechnerGate,
)


def _scripted_gate(decision: str) -> ZechnerGate:
    answers = iter([decision, "scripted-test"])
    return ZechnerGate(input_fn=lambda _prompt: next(answers), output_fn=lambda _s: None)


def test_loop_approves_and_executes() -> None:
    loop = RPILoop(gate=_scripted_gate("approve"))
    result = loop.run("add a healthcheck endpoint")
    assert isinstance(result, ImplementationResult)
    assert result.diffs, "implementer should produce at least one stub diff"
    assert result.plan.steps, "plan must carry through to the implementer"


def test_loop_halts_on_reject() -> None:
    loop = RPILoop(gate=_scripted_gate("reject"))
    result = loop.run("rm -rf the prod database")
    assert isinstance(result, GateOutcome)
    assert result.decision is GateDecision.REJECT
