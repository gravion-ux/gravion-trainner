"""Benchmark a local model against an evaluation dataset.

The benchmark answers three questions with measurements: how well does the
model answer, how fast does it answer, and which method should be tried
next. Every number in the report comes from the run itself.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from typing import Any, Protocol

from .evaluator import EvalCase, score_output
from .improvement import experiment_gate


class CompletionClient(Protocol):
    """Anything that can answer a prompt with text."""

    def complete(self, prompt: str) -> str:
        """Return the answer for one prompt."""
        ...


def benchmark_cases(
    cases: list[EvalCase],
    client: CompletionClient,
    *,
    slot: str = "",
    label: str = "local",
) -> dict[str, Any]:
    """Run every case against a model and record what happened.

    A case that raises is counted as a failure and scores zero, so one bad
    answer never hides the rest of the run.
    """
    if not cases:
        raise ValueError("At least one evaluation case is required")

    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    failures = 0
    total_score = 0.0

    for case in cases:
        started = time.perf_counter()
        error = ""
        try:
            output = client.complete(case.prompt)
        except Exception as exc:  # noqa: BLE001 - one broken case must not stop the run
            output = ""
            error = exc.__class__.__name__
            failures += 1
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)

        if error:
            scored = {"score": 0.0, "matched": [], "missing": list(case.expected_contains)}
        else:
            scored = score_output(output, case.expected_contains)
        total_score += float(scored["score"])
        results.append(
            {
                "id": case.case_id,
                "prompt": case.prompt,
                "score": float(scored["score"]),
                "matched": list(scored["matched"]),
                "missing": list(scored["missing"]),
                "latency_seconds": round(elapsed, 6),
                "output": output,
                "error": error,
            }
        )

    ordered = sorted(latencies)

    def percentile(fraction: float) -> float:
        if not ordered:
            return 0.0
        index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
        return round(ordered[index], 6)

    return {
        "slot": slot,
        "label": label,
        "case_count": len(results),
        "average_score": round(total_score / len(results), 4),
        "metrics": {
            "requests": len(results),
            "failures": failures,
            "latency_p50_seconds": percentile(0.5),
            "latency_p95_seconds": percentile(0.95),
            "mean_latency_seconds": round(sum(ordered) / len(ordered), 6) if ordered else 0.0,
        },
        "results": results,
        "notice": (
            "Heuristic keyword coverage measures how much of the expected answer "
            "appears in the reply. It is not a measure of reasoning or safety."
        ),
    }


def summarize_results(report: dict[str, Any]) -> dict[str, Any]:
    """The numbers that describe where a model is weak."""
    results = report.get("results") or []
    if not results:
        raise ValueError("The report carries no results to summarize")
    scored = sorted(results, key=lambda item: (float(item.get("score", 0.0)), str(item.get("id", ""))))
    weakest = scored[0]
    perfect = sum(1 for item in results if float(item.get("score", 0.0)) >= 1.0)
    failing = sum(1 for item in results if float(item.get("score", 0.0)) <= 0.0)
    metrics = report.get("metrics") or {}
    return {
        "case_count": len(results),
        "average_score": round(float(report.get("average_score", 0.0)), 4),
        "weakest_case": str(weakest.get("id", "")),
        "weakest_score": round(float(weakest.get("score", 0.0)), 4),
        "perfect_cases": perfect,
        "failing_cases": failing,
        "failures": int(metrics.get("failures", 0)),
        "latency_p95_seconds": metrics.get("latency_p95_seconds"),
    }


def propose_methods_from_results(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank the next methods from the measured numbers of a run.

    The ranking is deterministic: the same run always proposes the same
    methods in the same order, so two runs can be compared.
    """
    summary = summarize_results(report)
    total = int(summary["case_count"])
    if total <= 0:
        raise ValueError("The report carries no cases")
    weak_share = round(float(summary["failing_cases"]) / total, 4)
    perfect_share = round(int(summary["perfect_cases"]) / total, 4)
    latency = summary.get("latency_p95_seconds")
    slow = bool(latency is not None and float(latency) > 5.0)

    methods: list[dict[str, Any]] = []
    if summary["failing_cases"]:
        methods.append(
            {
                "method": "seed_expansion",
                "target": summary["weakest_case"],
                "priority_score": round(0.40 + 0.55 * weak_share, 4),
                "reason": (
                    f"{summary['failing_cases']} of {total} cases scored zero, and the weakest "
                    f"case is {summary['weakest_case']}."
                ),
            }
        )
    if perfect_share < 1.0:
        methods.append(
            {
                "method": "prompt_repair",
                "target": summary["weakest_case"],
                "priority_score": round(0.35 + 0.40 * (1.0 - perfect_share), 4),
                "reason": "Cases that miss part of the expected answer often need a clearer prompt.",
            }
        )
    methods.extend(
        [
            {
                "method": "context_window_check",
                "target": "all_cases",
                "priority_score": 0.30 if slow else 0.10,
                "reason": (
                    "The slowest answers were long enough to suggest a context or length limit."
                    if slow
                    else "The answer times were short, so the context length is not the bottleneck."
                ),
            },
            {
                "method": "quantization_review",
                "target": "model_slot",
                "priority_score": 0.25 if slow else 0.08,
                "reason": "A heavier quantization is the first thing to try when answers are slow.",
            },
            {
                "method": "cross_generator_check",
                "target": "model_slot",
                "priority_score": 0.20,
                "reason": "A second generator on the same cases exposes wording the model never learned.",
            },
        ]
    )
    return sorted(methods, key=lambda item: (-float(item["priority_score"]), str(item["method"])))


def _exact_score(value: Any) -> Fraction:
    """Turn a stored score into the exact number it spells.

    The shared gate decides on exact values, and so does this one: a
    float score states a decimal accuracy, so its exact value is the
    decimal it spells. Deciding on the rounded difference instead
    would read a real gain as no gain.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Fraction)):
        raise ValueError("The score must be a finite number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("The score must be a finite number")
        return Fraction(Decimal(str(value)))
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("The score must be a finite number")
        if value.as_tuple().exponent < -10_000:
            # Fraction(Decimal) materializes 10**exponent: an
            # exponent this far out names a value below float
            # resolution, so its float conversion already decides it.
            return Fraction(float(value))
        return Fraction(value)
    return Fraction(value)


def gate_against_baseline(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    tests_passed: bool = True,
    min_gain: float = 0.0,
) -> dict[str, Any]:
    """Accept a candidate model only when it measurably improved."""
    if "average_score" not in baseline:
        raise ValueError("The baseline report carries no average_score")
    if "average_score" not in candidate:
        raise ValueError("The candidate report carries no average_score")
    gate = experiment_gate(
        baseline["average_score"],
        candidate["average_score"],
        tests_passed,
        min_gain,
    )
    if not gate["accepted"]:
        return gate
    # The shared gate accepts an unchanged score, because a
    # mistake-log fix that changes no answer can still be kept.
    # A benchmark candidate replaces the model that is already in
    # use, so it has to score strictly higher: new weights ship
    # only when the measured accuracy improves, and a hold would
    # put the same model back under a new name.
    gain = _exact_score(candidate["average_score"]) - _exact_score(baseline["average_score"])
    if gain <= 0:
        return {
            **gate,
            "accepted": False,
            "reason": "Rejected: the candidate did not improve on the baseline.",
        }
    return gate


def run_against_slot(
    cases: list[EvalCase],
    slot: Any,
    *,
    label: str = "local",
    server: Any = None,
) -> dict[str, Any]:
    """Benchmark a slot, starting its server when one is given."""
    if server is not None:
        client = server.client(model=slot.slot)
        return benchmark_cases(cases, client, slot=slot.slot, label=label)
    raise ValueError("A running server is required to benchmark a slot")


def build_runner(complete: Callable[[str], str]) -> CompletionClient:
    """Wrap a plain function so it can be used as a client."""

    class _Runner:
        def complete(self, prompt: str) -> str:
            return complete(prompt)

    return _Runner()
