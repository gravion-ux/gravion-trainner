from __future__ import annotations

import argparse
import http.client
import json
import sys
from pathlib import Path

from .benchmark import (
    benchmark_cases,
    gate_against_baseline,
    propose_methods_from_results,
    summarize_results,
)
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


def _model_store_report(action: str, store: str | None, slot_name: str | None) -> dict:
    """List, verify or measure the capacity of the local model store."""
    from .model_store import (
        capacity_report,
        discover_slots,
        host_resources,
        verify_slot,
    )

    slots = discover_slots(store)
    if slot_name:
        slots = [slot for slot in slots if slot.slot == slot_name]
        if not slots:
            raise ValueError(f"no slot named {slot_name!r} in the model store")

    if action == "verify":
        return {"action": action, "slots": [verify_slot(slot) for slot in slots]}

    if action == "capacity":
        host = host_resources()
        return {
            "action": action,
            "host": host,
            "slots": [capacity_report(slot, host) for slot in slots],
        }

    return {
        "action": action,
        "count": len(slots),
        "slots": [
            {
                "slot": slot.slot,
                "display_name": slot.name,
                "format": slot.format,
                "parameter_count": slot.parameter_count,
                "quantization": slot.quantization,
                "context_length": slot.context_length,
                "directory": str(slot.directory),
            }
            for slot in slots
        ],
    }


def _register_slot(args) -> dict:
    """Write a manifest for a directory of weights and report what was written."""
    from .model_store import register_slot

    slot = register_slot(
        args.weights_dir,
        slot=args.slot,
        parameter_count=args.parameter_count,
        quantization=args.quantization,
        context_length=args.context_length,
        display_name=args.display_name,
        server=args.server,
        attribution=args.attribution,
        store=args.store,
        model_format=args.format,
        copy=args.copy,
    )
    return {
        "action": "register",
        "slot": slot.slot,
        "directory": str(slot.directory),
        "display_name": slot.name,
        "format": slot.format,
        "parameter_count": slot.parameter_count,
        "quantization": slot.quantization,
        "context_length": slot.context_length,
        "files": [
            {"name": item.name, "bytes": item.bytes, "sha256": item.sha256} for item in slot.files
        ],
        "attribution": slot.attribution,
    }


def _run_benchmark(cases: list, args) -> dict:
    """Benchmark the dataset against a store slot or a chat endpoint."""
    if args.slot:
        from .model_store import ModelServer, discover_slots

        slots = {slot.slot: slot for slot in discover_slots(args.store)}
        if args.slot not in slots:
            raise ValueError(f"no slot named {args.slot!r} in the model store")
        slot = slots[args.slot]
        with ModelServer(slot).running() as server:
            return benchmark_cases(cases, server.client(model=slot.slot), slot=slot.slot)

    client = OpenAICompatibleClient(base_url=args.base_url, model=args.model)
    return benchmark_cases(cases, client, slot=args.model or "endpoint")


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

    cmd = sub.add_parser("models", help="Inspect, verify or register the local model store")
    cmd.add_argument(
        "--action",
        choices=("list", "verify", "capacity", "register"),
        default="list",
    )
    cmd.add_argument("--store", help="model store directory (default: $GRAVION_MODEL_STORE)")
    cmd.add_argument("--slot", help="slot name to inspect, or to create when registering")
    cmd.add_argument("--output")
    cmd.add_argument("--weights-dir", help="directory holding the weight files to register")
    cmd.add_argument("--parameter-count", type=int, default=0)
    cmd.add_argument("--quantization", default="")
    cmd.add_argument("--context-length", type=int, default=0)
    cmd.add_argument("--display-name", default="")
    cmd.add_argument("--format", choices=("gguf", "safetensors"), default="gguf")
    cmd.add_argument(
        "--server",
        action="append",
        default=[],
        help="one part of the server command (repeatable; {model}, {weights_dir}, {host}, {port} are filled in)",
    )
    cmd.add_argument("--attribution", default="", help="path of the NOTICE file that credits the weights")
    cmd.add_argument("--copy", action="store_true", help="copy the weights into the store when registering")

    cmd = sub.add_parser("benchmark")
    cmd.add_argument("--dataset", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--base-url")
    cmd.add_argument("--model")
    cmd.add_argument("--store")
    cmd.add_argument("--slot")
    cmd.add_argument("--baseline")
    cmd.add_argument("--min-gain", type=float, default=0.0)
    cmd.add_argument("--allow-unreachable", action="store_true")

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

        if args.command == "models":
            if args.action == "register":
                if not args.weights_dir:
                    raise ValueError("--weights-dir is required when registering a slot")
                if not args.slot:
                    raise ValueError("--slot is required when registering a slot")
                payload = _register_slot(args)
            else:
                payload = _model_store_report(args.action, args.store, args.slot)
            if args.output:
                output = _write_json(args.output, payload)
                print(f"Report: {output}")
            else:
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        if args.command == "benchmark":
            cases = load_dataset(args.dataset)
            report = _run_benchmark(cases, args)
            if report["metrics"]["failures"] == report["case_count"] and not args.allow_unreachable:
                raise RuntimeError("the model answered none of the cases")
            payload = {
                "benchmark": report,
                "summary": summarize_results(report),
                "methods": propose_methods_from_results(report),
                "gate_rule": "Ship a candidate only when the measured score improves.",
            }
            if args.baseline:
                baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
                baseline_report = baseline.get("benchmark", baseline)
                payload["gate"] = gate_against_baseline(
                    baseline_report, report, min_gain=args.min_gain
                )
            output = _write_json(args.output, payload)
            print(
                f"Benchmarked {report['case_count']} case(s); average coverage: "
                f"{report['average_score']:.1%}; p95 {report['metrics']['latency_p95_seconds']}s"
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
