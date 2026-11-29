from __future__ import annotations

import argparse
import http.client
import json
from pathlib import Path
import sys

from .evaluator import OpenAICompatibleClient, evaluate, load_dataset
from .improvement import (
    build_preference_pairs,
    dialogue_cross_check,
    load_mistakes,
    propose_methods,
    summarize_mistakes,
)
from .parameters import (
    DEFAULT_TARGET_PARAMETERS,
    capacity_plan,
    count_catalog_parameters,
    count_parameters_in_paths,
)
from .projects import project_registry


def _write_json(path: str, payload: dict) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gravion-trainner",
        description="Evaluate models and run experiment-gated self-improvement for the Gravion projects",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cmd = sub.add_parser("evaluate")
    cmd.add_argument("--dataset", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--base-url")
    cmd.add_argument("--model")

    sub.add_parser("projects")

    cmd = sub.add_parser("params")
    cmd.add_argument("--weights", nargs="*", default=[])
    cmd.add_argument("--catalog")
    cmd.add_argument("--target", type=int, default=DEFAULT_TARGET_PARAMETERS)
    cmd.add_argument("--output")

    cmd = sub.add_parser("improve")
    cmd.add_argument("--mistakes", required=True)
    cmd.add_argument("--output", required=True)

    cmd = sub.add_parser("dialogue")
    cmd.add_argument("--dataset", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--base-url")
    cmd.add_argument("--model-a", required=True)
    cmd.add_argument("--model-b", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            cases = load_dataset(args.dataset)
            client = OpenAICompatibleClient(base_url=args.base_url, model=args.model)
            report = evaluate(cases, client)
            output = _write_json(args.output, report)
            print(f"Evaluated {report['case_count']} case(s); average heuristic coverage: {report['average_score']:.1%}")
            print(f"Report: {output}")
            return 0

        if args.command == "projects":
            print(json.dumps({"projects": project_registry()}, indent=2, ensure_ascii=False))
            return 0

        if args.command == "params":
            counts = count_parameters_in_paths(args.weights)
            payload = {"counts": counts}
            current = counts["current_parameters"]
            if args.catalog:
                catalog = count_catalog_parameters(args.catalog)
                payload["catalog"] = catalog
                current = catalog["catalog_parameters"]
            payload["capacity_plan"] = capacity_plan(args.target, current)
            if args.output:
                output = _write_json(args.output, payload)
                print(f"Report: {output}")
            else:
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        if args.command == "improve":
            mistakes = load_mistakes(args.mistakes)
            summary = summarize_mistakes(mistakes)
            payload = {
                "summary": summary,
                "preference_pairs": build_preference_pairs(mistakes),
                "methods": propose_methods(summary),
                "gate_rule": "Ship a method only when regression tests pass and the measured score improves.",
            }
            output = _write_json(args.output, payload)
            print(f"Analyzed {summary['total']} mistake(s); weakest route: {summary['weakest_route']}")
            print(f"Report: {output}")
            return 0

        if args.command == "dialogue":
            cases = load_dataset(args.dataset)
            client_a = OpenAICompatibleClient(base_url=args.base_url, model=args.model_a)
            client_b = OpenAICompatibleClient(base_url=args.base_url, model=args.model_b)
            report = dialogue_cross_check(
                cases,
                {args.model_a: client_a.complete, args.model_b: client_b.complete},
            )
            output = _write_json(args.output, report)
            print(
                f"Compared {report['case_count']} case(s); "
                f"average consensus: {report['average_consensus_score']:.1%}; "
                f"disagreements: {len(report['disagreements'])}"
            )
            print(f"Report: {output}")
            return 0

        parser.error(f"unknown command: {args.command}")
        return 2
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
        print(f"gravion-trainner: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
