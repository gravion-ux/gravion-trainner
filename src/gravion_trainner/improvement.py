from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .evaluator import EvalCase, score_output

MAX_MISTAKE_BYTES = 5 * 1024 * 1024
MAX_MISTAKES = 10_000


_FIELD_ALIASES = {
    "prompt": ("prompt",),
    "rejected": ("rejected", "rejected_output", "rejected_response"),
    "corrected": ("corrected", "corrected_output", "corrected_response"),
}
_ROUTE_FIELDS = ("route", "module", "expected_intent", "expected_route", "model_id")


def _aliased_value(raw: dict[str, Any], fields: tuple[str, ...]) -> Any:
    fallback: Any = None
    for field in fields:
        if field in raw:
            value = raw[field]
            if fallback is None:
                fallback = value
            if isinstance(value, str) and value.strip():
                return value
    return fallback


def load_mistakes(path: str | Path) -> list[dict[str, Any]]:
    """Load mistake records from JSONL.

    Each record needs non-empty ``prompt``, ``rejected`` and ``corrected``
    strings. The Gravion AI log spellings (``rejected_output`` /
    ``corrected_output``, route in ``module``) and the Rasgulla AI
    spellings (``rejected_response`` / ``corrected_response``, route
    in ``expected_intent``) are accepted as aliases, so the project
    mistake logs load without a conversion step. Optional fields:
    ``route`` (string), ``score_before`` and ``score_after`` (numbers
    between 0 and 1).
    """
    mistakes_path = Path(path)
    try:
        if mistakes_path.stat().st_size > MAX_MISTAKE_BYTES:
            raise ValueError(f"Mistake log exceeds the {MAX_MISTAKE_BYTES}-byte limit")
        lines = mistakes_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read mistake log: {exc}") from exc
    except UnicodeError as exc:
        raise ValueError("Mistake log must be valid UTF-8 JSONL") from exc

    mistakes: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL on line {line_number}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Line {line_number} must contain a JSON object")
        record: dict[str, Any] = {}
        for field, aliases in _FIELD_ALIASES.items():
            value = _aliased_value(raw, aliases)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Line {line_number} requires a non-empty string field {field}")
            record[field] = value.strip()
        route = _aliased_value(raw, _ROUTE_FIELDS)
        if route is None:
            route = "unknown"
        if not isinstance(route, str) or not route.strip():
            raise ValueError(f"Line {line_number}: route must be a non-empty string")
        record["route"] = route.strip()
        for field in ("score_before", "score_after"):
            if field in raw:
                value = raw[field]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                    raise ValueError(f"Line {line_number}: {field} must be a number between 0 and 1")
                record[field] = float(value)
        mistakes.append(record)
        if len(mistakes) > MAX_MISTAKES:
            raise ValueError(f"Mistake log exceeds the {MAX_MISTAKES}-record limit")
    if not mistakes:
        raise ValueError("Mistake log has no records")
    return mistakes


def build_preference_pairs(mistakes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build rejected-vs-corrected preference pairs from mistake records.

    A record whose rejected and corrected outputs are identical
    carries no preference signal, so it contributes no pair
    instead of a pair that teaches nothing.
    """
    return [
        {
            "prompt": mistake["prompt"],
            "rejected": mistake["rejected"],
            "corrected": mistake["corrected"],
            "route": mistake.get("route", "unknown"),
        }
        for mistake in mistakes
        if str(mistake["rejected"]).strip() != str(mistake["corrected"]).strip()
    ]


def summarize_mistakes(mistakes: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize mistake numbers: route counts, weakest route and margins."""
    if not mistakes:
        raise ValueError("At least one mistake record is required")
    by_route = Counter(str(mistake.get("route", "unknown")) for mistake in mistakes)
    weakest_route, weakest_count = sorted(by_route.items(), key=lambda item: (-item[1], item[0]))[0]
    # Only finite margins count: a NaN or infinite score from
    # a direct caller must not poison the average (and every
    # priority derived from it) into NaN.
    margins = [
        margin
        for mistake in mistakes
        if "score_before" in mistake and "score_after" in mistake
        for margin in [float(mistake["score_after"]) - float(mistake["score_before"])]
        if math.isfinite(margin)
    ]
    return {
        "total": len(mistakes),
        "by_route": dict(sorted(by_route.items())),
        "weakest_route": weakest_route,
        "weakest_route_share": round(weakest_count / len(mistakes), 4),
        "average_margin": round(sum(margins) / len(margins), 4) if margins else None,
        "preference_pair_count": len(build_preference_pairs(mistakes)),
    }


def propose_methods(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank improvement methods from mistake numbers.

    Scores are deterministic heuristics for ordering experiments. A method
    only ships when the experiment gate accepts measured results.
    """
    total = int(summary.get("total", 0))
    if total <= 0:
        raise ValueError("Summary total must be positive")
    weakest_share = float(summary.get("weakest_route_share", 0.0))
    average_margin = summary.get("average_margin")
    margin_signal = 0.5 if average_margin is None else max(0.0, min(1.0, 1.0 - float(average_margin)))

    methods = [
        {
            "method": "seed_expansion",
            "target": summary.get("weakest_route", "unknown"),
            "priority_score": round(0.45 + 0.55 * weakest_share, 4),
            "reason": "Weakest route carries the largest share of mistakes.",
        },
        {
            "method": "preference_pair_training",
            "target": "all_routes",
            "priority_score": round(0.40 + 0.40 * margin_signal, 4),
            "reason": "Rejected-vs-corrected pairs directly encode the fixes.",
        },
        {
            "method": "margin_retrain",
            "target": summary.get("weakest_route", "unknown"),
            "priority_score": round(0.30 + 0.50 * margin_signal, 4),
            "reason": "Low score margins point at weak decision boundaries.",
        },
        {
            "method": "route_rule_fix",
            "target": summary.get("weakest_route", "unknown"),
            "priority_score": round(0.25 + 0.45 * weakest_share, 4),
            "reason": "Repeated mistakes on one route often need a routing fix.",
        },
        {
            "method": "dialogue_cross_check",
            "target": "all_routes",
            "priority_score": 0.35,
            "reason": "Cross-model disagreements expose mistakes single-model eval misses.",
        },
        {
            "method": "catalog_repair",
            "target": "catalog",
            "priority_score": 0.20,
            "reason": "Stale catalog entries can misroute otherwise correct models.",
        },
    ]
    return sorted(methods, key=lambda item: (-float(item["priority_score"]), str(item["method"])))


def experiment_gate(
    baseline_score: float,
    candidate_score: float,
    tests_passed: bool,
    min_gain: float = 0.0,
) -> dict[str, Any]:
    """Accept a candidate only when tests pass and the score improves."""
    for name, value in (
        ("baseline_score", baseline_score),
        ("candidate_score", candidate_score),
        ("min_gain", min_gain),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
    if not isinstance(tests_passed, bool):
        raise ValueError("tests_passed must be a boolean")
    delta = round(float(candidate_score) - float(baseline_score), 4)
    accepted = tests_passed and delta > float(min_gain)
    if not tests_passed:
        reason = "Rejected: regression tests did not pass."
    elif accepted:
        reason = "Accepted: tests passed and the score improved."
    else:
        reason = "Rejected: score did not improve beyond the minimum gain."
    return {
        "accepted": accepted,
        "baseline_score": round(float(baseline_score), 4),
        "candidate_score": round(float(candidate_score), 4),
        "delta": delta,
        "tests_passed": tests_passed,
        "reason": reason,
    }


def dialogue_cross_check(
    cases: list[EvalCase],
    responders: dict[str, Callable[[str], str]],
) -> dict[str, Any]:
    """Ask several responders the same prompts and flag disagreements.

    Responders are plain callables so local models, endpoint clients and
    test doubles can all take part. A case is a disagreement when the best
    and worst scores differ by at least 0.5.
    """
    if not cases:
        raise ValueError("At least one evaluation case is required")
    if not responders:
        raise ValueError("At least one responder is required")

    results = []
    disagreements = []
    consensus_total = 0.0
    for case in cases:
        scores: dict[str, float] = {}
        outputs: dict[str, str] = {}
        for name, responder in responders.items():
            output = responder(case.prompt)
            scores[name] = float(score_output(output, case.expected_contains)["score"])
            outputs[name] = output
        best = max(scores.values())
        worst = min(scores.values())
        consensus = round(sum(scores.values()) / len(scores), 4)
        consensus_total += consensus
        disagreement = round(best - worst, 4) >= 0.5
        entry = {
            "id": case.case_id,
            "scores": scores,
            "consensus_score": consensus,
            "spread": round(best - worst, 4),
            "disagreement": disagreement,
            "outputs": outputs,
        }
        results.append(entry)
        if disagreement:
            disagreements.append(case.case_id)

    return {
        "case_count": len(cases),
        "responders": sorted(responders),
        "average_consensus_score": round(consensus_total / len(cases), 4),
        "disagreements": disagreements,
        "results": results,
        "notice": "Disagreements are review candidates, not proof of which responder is right.",
    }
