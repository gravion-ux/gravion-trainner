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
from .evaluator import (
    MAX_DATASET_BYTES,
    MAX_DATASET_LINE_BYTES,
    OpenAICompatibleClient,
    evaluate,
    load_dataset,
)
from .holdout import stratified_holdout_split
from .improvement import (
    _preference_pairs_from_unique,
    _regression_cases_from_unique,
    _summarize_mistakes,
    dedupe_mistakes,
    dialogue_cross_check,
    load_mistakes,
    propose_methods,
    select_checkpoint,
)
from .parameters import (
    DEFAULT_TARGET_PARAMETERS,
    capacity_plan,
    count_catalog_parameters,
    count_parameters_in_paths,
)
from .private_data import train_private_demo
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

    cmd = sub.add_parser("split")
    cmd.add_argument("--dataset", required=True)
    cmd.add_argument("--train-output", required=True)
    cmd.add_argument("--holdout-output", required=True)
    cmd.add_argument("--holdout-fraction", type=float, default=0.2)
    cmd.add_argument("--seed", type=int, default=42)

    cmd = sub.add_parser("checkpoint")
    cmd.add_argument("--history", required=True)
    cmd.add_argument("--current")
    cmd.add_argument("--tolerance", type=float, default=0.0)
    cmd.add_argument("--output")

    cmd = sub.add_parser("private-demo")
    cmd.add_argument("--source", required=True,
                     help="label-folder directory, .jsonl or .csv of your own data")
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--holdout-fraction", type=float, default=0.25)
    cmd.add_argument("--seed", type=int, default=42)

    cmd = sub.add_parser("accuracy")
    cmd.add_argument("--records", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--baseline")

    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            cases = load_dataset(args.dataset)
            client = OpenAICompatibleClient(base_url=args.base_url, model=args.model)
            report = evaluate(cases, client)
            output = _write_json(args.output, report)
            print(json.dumps(report["compact"], sort_keys=True))
            # The printed compact carries only counts
            # and scores, so a client failure on one
            # case stayed hidden behind the accuracy
            # number and only the JSON report named it:
            # name each failed case with its failure
            # type here, in case order, as the dialogue
            # summary names its per-case failures.
            failed = [
                (result["id"], result["failure"])
                for result in report["results"]
                if "failure" in result
            ]
            if failed:
                print(
                    "Failures: "
                    + "; ".join(
                        f"{case_id} ({failure})"
                        for case_id, failure in failed
                    )
                )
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
            # One dedupe feeds the summary, the pairs
            # and the regression cases: deduping the
            # same records once per section repeated
            # the same verdicts several times per run.
            unique, dedup = dedupe_mistakes(mistakes)
            summary = _summarize_mistakes(mistakes, unique, dedup)
            regression_cases = _regression_cases_from_unique(unique)
            payload = {
                "summary": summary,
                "dedup": dedup,
                "preference_pairs": _preference_pairs_from_unique(unique),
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
                except json.JSONDecodeError as exc:
                    # A baseline that is not valid JSON
                    # must fail with the file verdict, not
                    # leak the raw decoder message with no
                    # file context, as the records loader
                    # names its own invalid lines.
                    raise ValueError(
                        "Baseline file must contain valid JSON"
                    ) from exc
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
            # The summary line is what a reader quotes
            # from the run: a responder that failed cases
            # must be named there with its failed count,
            # not hidden behind the consensus number and
            # the JSON report alone, as evaluate names
            # its per-case failures in the report. A
            # count alone still hides which cases failed:
            # a responder failing one of two cases reads
            # the same as one failing the other, so the
            # line names each failed case id per responder.
            failure_cases: dict[str, list[str]] = {}
            for entry in report["results"]:
                for name in entry.get("failures", {}):
                    failure_cases.setdefault(name, []).append(entry["id"])
            if failure_cases:
                print(
                    "Failures: "
                    + "; ".join(
                        f"{name} {len(case_ids)} case(s): {', '.join(case_ids)}"
                        for name, case_ids in sorted(
                            failure_cases.items(),
                            key=lambda item: " ".join(
                                unicodedata.normalize("NFC", item[0]).split()
                            ).casefold(),
                        )
                    )
                )
            print(f"Report: {output}")
            return 0

        if args.command == "private-demo":
            report = train_private_demo(
                args.source,
                holdout_fraction=args.holdout_fraction,
                seed=args.seed,
            )
            output = _write_json(args.output, report)
            print(json.dumps({
                "documents": report["documents"],
                "labels": report["labels"],
                "before_accuracy": report["before"]["accuracy"],
                "after_accuracy": report["after"]["accuracy"],
                "network_used": report["network_used"],
            }, sort_keys=True))
            print(f"Report: {output}")
            return 0

        if args.command == "split":
            cases = load_dataset(args.dataset)
            train, holdout, report = stratified_holdout_split(
                cases,
                holdout_fraction=args.holdout_fraction,
                seed=args.seed,
            )
            for output_path, split_cases in (
                (args.train_output, train),
                (args.holdout_output, holdout),
            ):
                lines = "".join(
                    json.dumps(
                        {
                            "id": case.case_id,
                            "prompt": case.prompt,
                            "expected_contains": case.expected_contains,
                            "intent": case.intent,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                    for case in split_cases
                )
                destination = Path(output_path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(lines, encoding="utf-8")
            print(json.dumps(report, sort_keys=True))
            return 0

        if args.command == "checkpoint":
            history_path = Path(args.history)
            if history_path.stat().st_size > MAX_DATASET_BYTES:
                raise ValueError(
                    f"History file exceeds the {MAX_DATASET_BYTES}-byte limit"
                )
            try:
                history = json.loads(
                    history_path.read_text(encoding="utf-8-sig"),
                    object_pairs_hook=_reject_duplicate_keys,
                )
            except (json.JSONDecodeError, RecursionError) as exc:
                raise ValueError("History file must contain valid JSON") from exc
            if isinstance(history, dict):
                history = history.get("checkpoints")
            decision = select_checkpoint(
                history, current=args.current, tolerance=args.tolerance
            )
            if args.output:
                output = _write_json(args.output, decision)
                print(f"Report: {output}")
            print(json.dumps(decision, sort_keys=True))
            return 0
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
        print(f"gravion-trainner: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
