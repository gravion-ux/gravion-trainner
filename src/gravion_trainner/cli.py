from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import unicodedata

from .accuracy import accuracy_report, compact_report
from .benchmark import (
    benchmark_cases,
    gate_against_baseline,
    propose_methods_from_results,
    summarize_results,
)
from .evaluator import (
    MAX_DATASET_BYTES,
    MAX_DATASET_LINE_BYTES,
    OpenAICompatibleClient,
    evaluate,
    load_dataset,
)
from .improvement import (
    build_preference_pairs,
    dedupe_mistakes,
    dialogue_cross_check,
    load_mistakes,
    mistake_regression_cases,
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


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A JSON object carrying the same key twice keeps
    # only the last value under a plain decode, so an
    # earlier expected label or baseline accuracy
    # would vanish silently, as in the dataset and
    # mistake loaders: fail loudly instead of scoring
    # against a value nobody can inspect.
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"JSON object repeats key: {key}")
        decoded[key] = value
    return decoded


def _write_json(path: str, payload: dict) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reports are consumed as JSON by later tracking steps, so reject
    # NaN and infinities instead of emitting Python-only JSON tokens.
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # Write beside the target and rename over it: a
    # failed encode or an interrupted write must not
    # truncate the previous verified report into a
    # partial file later steps would read as corrupt.
    handle, temp_name = tempfile.mkstemp(
        dir=output.parent, prefix=output.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temp_name, output)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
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

    cmd = sub.add_parser("accuracy")
    cmd.add_argument("--records", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--baseline")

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
            print(json.dumps(report["compact"], sort_keys=True))
            print(f"Report: {output}")
            return 0

        if args.command == "projects":
            print(json.dumps({"projects": project_registry()}, indent=2, ensure_ascii=False))
            return 0

        if args.command == "params":
            if not args.weights and not args.catalog:
                raise ValueError("params requires --weights or --catalog")
            if args.weights and args.catalog:
                # Stored weights and catalog counts are
                # different counting bases for the same
                # capacity plan: accepting both would let
                # one total silently stand in for the
                # other, so the run must name the one
                # basis its current count comes from.
                raise ValueError(
                    "params accepts --weights or --catalog, not both"
                )
            payload = {}
            current = 0
            if args.weights:
                counts = count_parameters_in_paths(args.weights)
                if not counts["per_file"]:
                    # Every listed weights file is missing, so
                    # no stored weights were counted: reporting
                    # zero would present a mistyped path as a
                    # verified empty model in the capacity
                    # plan, as with an empty weights file.
                    raise ValueError(
                        "No weights files could be counted; missing: "
                        + ", ".join(counts["missing"])
                    )
                payload["counts"] = counts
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
            _, dedup = dedupe_mistakes(mistakes)
            regression_cases = mistake_regression_cases(mistakes)
            payload = {
                "summary": summary,
                "dedup": dedup,
                "preference_pairs": build_preference_pairs(mistakes),
                "regression_cases": [
                    {"id": case.case_id, "intent": case.intent, "prompt": case.prompt, "expected_contains": case.expected_contains}
                    for case in regression_cases
                ],
                "methods": propose_methods(summary),
                "gate_rule": "Ship a method only when regression tests pass, accuracy improves or holds, and no per-intent regression blocks promotion.",
            }
            payload["compact"] = compact_report({**summary, "dedup": dedup})
            output = _write_json(args.output, payload)
            print(json.dumps(payload["compact"], sort_keys=True))
            print(f"Report: {output}")
            return 0

        if args.command == "accuracy":
            # Records and baseline files carry the same
            # size limits as dataset files: an unbounded
            # read would load an oversized file whole
            # instead of failing with the limit verdict
            # the loaders give.
            records_path = Path(args.records)
            if records_path.stat().st_size > MAX_DATASET_BYTES:
                raise ValueError(
                    f"Records file exceeds the {MAX_DATASET_BYTES}-byte limit"
                )
            records = []
            for line_number, line in enumerate(
                records_path.read_text(encoding="utf-8-sig").splitlines(), start=1
            ):
                if line.strip() and not line.lstrip().startswith("#"):
                    if len(line.encode("utf-8")) > MAX_DATASET_LINE_BYTES:
                        raise ValueError(
                            f"Line {line_number} exceeds the per-line size limit"
                        )
                    try:
                        records.append(
                            json.loads(line, object_pairs_hook=_reject_duplicate_keys)
                        )
                    except RecursionError as exc:
                        # A record nested past the decoder
                        # limit must fail as a value error
                        # the command reports, not leak a
                        # RecursionError crash, as with the
                        # dataset and mistake loaders.
                        raise ValueError(
                            f"Invalid JSONL on line {line_number}"
                        ) from exc
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSONL on line {line_number}"
                        ) from exc
                    except ValueError as exc:
                        raise ValueError(f"Line {line_number}: {exc}") from exc
            baseline = None
            if args.baseline:
                baseline_path = Path(args.baseline)
                if baseline_path.stat().st_size > MAX_DATASET_BYTES:
                    raise ValueError(
                        f"Baseline file exceeds the {MAX_DATASET_BYTES}-byte limit"
                    )
                try:
                    baseline = json.loads(
                        baseline_path.read_text(encoding="utf-8-sig"),
                        object_pairs_hook=_reject_duplicate_keys,
                    )
                except RecursionError as exc:
                    raise ValueError("Baseline file must contain valid JSON") from exc
            report = accuracy_report(records, baseline=baseline)
            payload = {**report, "compact": compact_report(report)}
            output = _write_json(args.output, payload)
            print(json.dumps(payload["compact"], sort_keys=True))
            print(f"Report: {output}")
            return 0

        if args.command == "dialogue":
            cases = load_dataset(args.dataset)
            client_a = OpenAICompatibleClient(base_url=args.base_url, model=args.model_a)
            client_b = OpenAICompatibleClient(base_url=args.base_url, model=args.model_b)
            def _fold_model_name(name: str) -> str:
                return " ".join(
                    unicodedata.normalize("NFC", name).split()
                ).casefold()

            if _fold_model_name(client_a.model) == _fold_model_name(
                client_b.model
            ):
                # Two spellings of one model compare the
                # model against itself: the client strips
                # padding, so "--model-a ' m1 '" beside
                # "--model-b m1" names one responder twice
                # and the cross-check would report a
                # self-agreement as a comparison. Names
                # fold the way responder names fold in
                # the cross-check, so a case variant
                # fails here with the dialogue verdict
                # instead of travelling on as two
                # responders the cross-check then
                # rejects as one duplicated name.
                raise ValueError("dialogue requires two different models")
            # Responder names are the model ids the
            # clients carry: the client strips padding,
            # so a padded --model-a spelling reports the
            # model itself instead of its padding.
            report = dialogue_cross_check(
                cases,
                {client_a.model: client_a.complete, client_b.model: client_b.complete},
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
