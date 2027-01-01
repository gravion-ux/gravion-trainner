from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import stat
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


def _same_path(first: str | Path, second: str | Path) -> bool:
    # Two spellings of one file (``./x`` beside ``x``, a
    # symlink, a hard link) must count as the same path:
    # comparing the raw strings would let an alias slip
    # past the overwrite guard below and destroy the
    # input the run just read.
    first_path, second_path = Path(first), Path(second)
    try:
        if first_path.resolve() == second_path.resolve():
            return True
    except (OSError, RuntimeError):
        pass
    try:
        return os.path.samefile(first_path, second_path)
    except OSError:
        return False


def _reject_output_over_input(
    output: str | Path,
    inputs: list[tuple[str, str | Path]],
    output_label: str = "--output",
) -> None:
    # Writing a report over its own input succeeds once
    # and destroys the source for every later run: the
    # dataset, mistake log or weights file is replaced
    # by the report derived from it. Fail before any
    # work, with both files untouched, instead.
    for label, source in inputs:
        if _same_path(output, source):
            raise ValueError(
                f"{output_label} must not overwrite {label}: {source}"
            )


def _regular_file_size(path: Path, label: str) -> int:
    # A FIFO, device or socket stats as size zero, so
    # it passes the size limit and the read then
    # blocks forever waiting for a writer: refuse
    # anything that is not a regular file, as the
    # weights loader already refuses a FIFO. A missing
    # path still fails at stat with its own error.
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{label} is not a regular file: {path}")
    return info.st_size


def _staging_prefix(name: str) -> str:
    # The staging name carries the target name plus a
    # random tail, capped well under the 255-byte
    # filename limit. A target name that is not valid
    # UTF-8 arrives surrogate-escaped from the OS, and
    # encoding it as plain UTF-8 refused a report path
    # the filesystem accepts with a raw codec error:
    # round-trip through the filesystem encoding so
    # such names stage, back up and land like any
    # other, while the byte cap still holds.
    return os.fsencode(name + ".")[:100].decode(
        "utf-8", "surrogateescape"
    )


def _write_texts_atomically(pairs: list[tuple[str | Path, str]]) -> list[Path]:
    # Stage every file beside its target first, then
    # rename them all over: a failed encode, mkdir or
    # interrupted write must not truncate a previous
    # verified file into a partial one later steps
    # would read as corrupt, and a multi-file output
    # (the split pair) must not land half-updated when
    # staging the second file fails.
    # A target that is already a directory only fails
    # at rename time, after an earlier pair has landed:
    # staging beside it succeeds, so the split pair
    # landed half-updated (fresh train, directory where
    # the holdout belongs). Refuse directory targets
    # before staging anything. A symlink to a directory
    # is not refused: the rename replaces the link
    # itself, which is a writable file target.
    for path, _text in pairs:
        output = Path(path)
        if output.is_dir() and not output.is_symlink():
            raise IsADirectoryError(
                f"output path is a directory: {output}"
            )
        # A FIFO, socket or device target would be
        # silently replaced by a regular file at rename
        # time, and no backup below could restore it if
        # a later pair then failed: refuse anything that
        # already exists and is neither a regular file
        # nor a symlink before staging anything.
        if (
            os.path.lexists(output)
            and not output.is_symlink()
            and not output.is_file()
        ):
            raise ValueError(
                f"output path is not a regular file: {output}"
            )
        # A target with another hard link names the same
        # file under a second path: the rename replaces
        # only this name, so the other path silently kept
        # the stale report while this one updated, and
        # the pair diverged with no sign either changed.
        # Refuse before staging, as with a FIFO target;
        # a symlink to such a file is fine, since the
        # rename replaces the link itself.
        if output.is_file() and not output.is_symlink():
            try:
                links = output.stat().st_nlink
            except OSError:
                links = 1
            if links > 1:
                raise ValueError(
                    f"output path has multiple hard links: {output}"
                )
    # One target nested inside another (the holdout
    # under the train file's own path) only failed
    # while staging: creating the nested parent made
    # a directory where the first target belongs, the
    # rename onto it failed, and the stray directory
    # stayed behind blocking every retry. Refuse
    # overlapping targets -- equal, or one inside the
    # other -- before staging or creating anything.
    # The landing spot (resolved parent plus final
    # name) is judged, as the rename replaces a final
    # symlink itself rather than following it.
    landing_spots: list[Path] = []
    for path, _text in pairs:
        output = Path(path)
        try:
            landing_spots.append(output.parent.resolve() / output.name)
        except (OSError, RuntimeError):
            landing_spots.append(Path(os.path.abspath(output)))
    for index, spot in enumerate(landing_spots):
        for other in landing_spots[index + 1:]:
            if spot == other or spot in other.parents or other in spot.parents:
                raise ValueError(
                    f"output paths must not overlap: {spot} and {other}"
                )
    staged: list[tuple[str, Path]] = []
    # Parent directories this call creates while
    # staging: a staging failure after the first
    # target's new parent was made (the second
    # target's parent is a file) left the empty
    # directory tree behind, looking like output
    # that landed. Rollback removes the directories
    # it created, deepest first, while they are
    # still empty.
    created_dirs: list[Path] = []
    # One backup per staged target, taken before any
    # rename: (backup file, symlink target). A rename
    # can still fail after an earlier pair has landed
    # (the target changed under the run, permissions
    # moved), and without a backup that left the pair
    # half-updated -- fresh train beside the stale
    # holdout the staging order was meant to prevent.
    backups: list[tuple[str | None, str | None]] = []
    landed = 0
    try:
        for path, text in pairs:
            output = Path(path)
            missing_parents: list[Path] = []
            ancestor = output.parent
            while not ancestor.exists() and ancestor != ancestor.parent:
                missing_parents.append(ancestor)
                ancestor = ancestor.parent
            output.parent.mkdir(parents=True, exist_ok=True)
            for directory in reversed(missing_parents):
                if directory.is_dir() and directory not in created_dirs:
                    created_dirs.append(directory)
            # The staging name carries the target name
            # plus a random tail: a valid target name
            # near the 255-byte filename limit pushed
            # the staging name past it and the write
            # failed with a name-too-long error on a
            # file the filesystem accepts. Cap the
            # prefix well under the limit; the random
            # tail still keeps staging names unique.
            prefix = _staging_prefix(output.name)
            handle, temp_name = tempfile.mkstemp(
                dir=output.parent, prefix=prefix, suffix=".tmp"
            )
            staged.append((temp_name, output))
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(text)
            # mkstemp stages owner-only (0600), so
            # overwriting a report or split side the
            # owner had shared (0644, 0640) silently
            # locked every other reader out on each
            # rerun. Carry the replaced file's own
            # permission bits onto the staged file;
            # a brand-new target keeps the private
            # staging default. Special bits are not
            # carried: a report never needs setuid.
            if output.is_file():
                try:
                    mode = stat.S_IMODE(output.stat().st_mode) & 0o777
                except OSError:
                    mode = None
                if mode is not None:
                    os.chmod(temp_name, mode)
            # The rename replaces the whole file, so any
            # extended attributes the owner kept on the
            # previous report or split side (ownership
            # notes, tracking tags) vanished on every
            # rerun even though its permissions now
            # survive. Carry the user attributes onto
            # the staged file too. A symlink target keeps
            # its own attributes -- the link is what is
            # replaced -- and a filesystem without
            # attribute support simply skips the copy.
            if (
                output.is_file()
                and not output.is_symlink()
                and hasattr(os, "listxattr")
            ):
                try:
                    attribute_names = os.listxattr(output)
                except OSError:
                    attribute_names = []
                for attribute in attribute_names:
                    if not attribute.startswith("user."):
                        continue
                    try:
                        os.setxattr(
                            temp_name,
                            attribute,
                            os.getxattr(output, attribute),
                        )
                    except OSError:
                        pass
        for temp_name, output in staged:
            if output.is_symlink():
                backups.append((None, os.readlink(output)))
            elif output.exists():
                prefix = _staging_prefix(output.name)
                handle, backup_name = tempfile.mkstemp(
                    dir=output.parent, prefix=prefix, suffix=".tmp"
                )
                os.close(handle)
                os.unlink(backup_name)
                try:
                    # A hard link keeps the previous file
                    # itself, so restoring it brings back
                    # its exact content and mode.
                    os.link(output, backup_name)
                except OSError:
                    with open(output, "rb") as source, open(
                        backup_name, "wb"
                    ) as sink:
                        sink.write(source.read())
                backups.append((backup_name, None))
            else:
                backups.append((None, None))
        for temp_name, output in staged:
            os.replace(temp_name, output)
            landed += 1
    except BaseException:
        # Roll back whatever already landed, newest
        # first, so a failed pair leaves every previous
        # file (or absence, or symlink) as it was.
        for index in range(landed - 1, -1, -1):
            _temp_name, output = staged[index]
            backup_name, link_target = backups[index]
            try:
                if backup_name is not None:
                    os.replace(backup_name, output)
                elif link_target is not None:
                    os.unlink(output)
                    os.symlink(link_target, output)
                else:
                    os.unlink(output)
            except OSError:
                pass
        for temp_name, _output in staged:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
        for backup_name, _link_target in backups[landed:]:
            if backup_name is not None:
                try:
                    os.unlink(backup_name)
                except OSError:
                    pass
        for directory in sorted(
            created_dirs, key=lambda item: len(item.parts), reverse=True
        ):
            try:
                # Only ever removes a directory this call
                # created and that is still empty: a
                # directory someone else filled meanwhile
                # refuses rmdir and stays.
                os.rmdir(directory)
            except OSError:
                pass
        raise
    for backup_name, _link_target in backups:
        if backup_name is not None:
            try:
                os.unlink(backup_name)
            except OSError:
                pass
    return [output for _temp_name, output in staged]




def _write_json(path: str, payload: dict) -> Path:
    # Reports are consumed as JSON by later tracking steps, so reject
    # NaN and infinities instead of emitting Python-only JSON tokens.
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return _write_texts_atomically([(path, text)])[0]


def main(argv: list[str] | None = None) -> int:
    if argv is not None and (
        not isinstance(argv, (list, tuple))
        or any(not isinstance(argument, str) for argument in argv)
    ):
        # A bare string would be parsed character by
        # character as one-letter commands, and a
        # non-string argument crashes the parser with a
        # raw TypeError: both are caller errors, so name
        # them with the command's own error verdict and
        # exit code instead of a traceback or a misleading
        # invalid-choice message about its first letter.
        print(
            "gravion-trainner: argv must be a list of strings",
            file=sys.stderr,
        )
        return 2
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
            _reject_output_over_input(
                args.output, [("--dataset", args.dataset)]
            )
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
            if args.output:
                _reject_output_over_input(
                    args.output,
                    [("--weights", weights) for weights in args.weights]
                    + ([("--catalog", args.catalog)] if args.catalog else []),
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
            _reject_output_over_input(
                args.output, [("--mistakes", args.mistakes)]
            )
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
            _reject_output_over_input(
                args.output,
                [("--records", args.records)]
                + ([("--baseline", args.baseline)] if args.baseline else []),
            )
            records_path = Path(args.records)
            if _regular_file_size(records_path, "--records") > MAX_DATASET_BYTES:
                raise ValueError(
                    f"Records file exceeds the {MAX_DATASET_BYTES}-byte limit"
                )
            records = []
            try:
                records_text = records_path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError as exc:
                # Non-UTF-8 records leaked the raw codec
                # message with no file context, unlike an
                # invalid JSONL line naming its line: fail
                # with the records file verdict instead.
                raise ValueError(
                    "Records file must contain valid UTF-8"
                ) from exc
            for line_number, line in enumerate(
                records_text.splitlines(), start=1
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
                if _regular_file_size(baseline_path, "--baseline") > MAX_DATASET_BYTES:
                    raise ValueError(
                        f"Baseline file exceeds the {MAX_DATASET_BYTES}-byte limit"
                    )
                try:
                    baseline = json.loads(
                        baseline_path.read_text(encoding="utf-8-sig"),
                        object_pairs_hook=_reject_duplicate_keys,
                    )
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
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
                except ValueError as exc:
                    # An integer past the int-from-string
                    # digit limit fails the decode with
                    # that raw limit error, naming no
                    # file, as in the weights counter:
                    # the baseline verdict names it,
                    # while a repeated key keeps its own.
                    if str(exc).startswith("JSON object repeats key"):
                        raise
                    raise ValueError(
                        "Baseline file must contain valid JSON"
                    ) from exc
            report = accuracy_report(records, baseline=baseline)
            payload = {**report, "compact": compact_report(report)}
            output = _write_json(args.output, payload)
            print(json.dumps(payload["compact"], sort_keys=True))
            print(f"Report: {output}")
            return 0

        if args.command == "dialogue":
            _reject_output_over_input(
                args.output, [("--dataset", args.dataset)]
            )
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
            _reject_output_over_input(
                args.output, [("--source", args.source)]
            )
            source_path = Path(args.source)
            if source_path.is_dir():
                # A label-folder source is a directory, so
                # the exact-path guard above cannot see an
                # output landing on a training document
                # inside it (destroying that document) or
                # beside them (the report then trains as a
                # document of its folder's label next run):
                # refuse any output inside the source tree.
                try:
                    output_path = Path(args.output)
                    # Resolving the whole output follows a
                    # final symlink out of the tree, but the
                    # atomic rename replaces that link itself:
                    # a link inside the source pointing
                    # outside still landed the report inside
                    # the tree as a regular file. Judge the
                    # landing spot too -- the resolved parent
                    # directory plus the final name -- beside
                    # the resolved and spelled-out paths, so
                    # symlinked parents into the tree and
                    # symlinked final names out of it are
                    # both seen.
                    candidates = {
                        output_path.resolve(),
                        Path(os.path.abspath(output_path)),
                        output_path.parent.resolve() / output_path.name,
                    }
                    roots = {
                        source_path.resolve(),
                        Path(os.path.abspath(source_path)),
                    }
                    inside_source = any(
                        root == candidate or root in candidate.parents
                        for candidate in candidates
                        for root in roots
                    )
                except (OSError, RuntimeError):
                    inside_source = False
                if inside_source:
                    raise ValueError(
                        "--output must not be inside the --source "
                        f"directory: {args.source}"
                    )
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
            # One path for both sides silently kept only
            # the holdout (written second) and reported
            # success with the training side destroyed,
            # and either side naming the dataset replaced
            # the source cases with one half of them.
            _reject_output_over_input(
                args.train_output,
                [
                    ("--holdout-output", args.holdout_output),
                    ("--dataset", args.dataset),
                ],
                output_label="--train-output",
            )
            _reject_output_over_input(
                args.holdout_output,
                [("--dataset", args.dataset)],
                output_label="--holdout-output",
            )
            cases = load_dataset(args.dataset)
            train, holdout, report = stratified_holdout_split(
                cases,
                holdout_fraction=args.holdout_fraction,
                seed=args.seed,
            )

            def _split_lines(split_cases: list) -> str:
                return "".join(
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

            # Both sides land together or neither does:
            # staging both before either rename keeps a
            # failed holdout write from leaving a fresh
            # train file beside a stale holdout.
            _write_texts_atomically(
                [
                    (args.train_output, _split_lines(train)),
                    (args.holdout_output, _split_lines(holdout)),
                ]
            )
            print(json.dumps(report, sort_keys=True))
            return 0

        if args.command == "checkpoint":
            if args.output:
                _reject_output_over_input(
                    args.output, [("--history", args.history)]
                )
            history_path = Path(args.history)
            if _regular_file_size(history_path, "--history") > MAX_DATASET_BYTES:
                raise ValueError(
                    f"History file exceeds the {MAX_DATASET_BYTES}-byte limit"
                )
            try:
                history = json.loads(
                    history_path.read_text(encoding="utf-8-sig"),
                    object_pairs_hook=_reject_duplicate_keys,
                )
            except (
                json.JSONDecodeError,
                UnicodeDecodeError,
                RecursionError,
            ) as exc:
                # Non-UTF-8 history bytes are not valid
                # JSON either: name the history file
                # instead of leaking the raw codec error.
                raise ValueError("History file must contain valid JSON") from exc
            except ValueError as exc:
                # An integer past the int-from-string
                # digit limit fails the decode with that
                # raw limit error, naming no file, as in
                # the baseline loader: the history
                # verdict names it, while a repeated key
                # keeps its own verdict.
                if str(exc).startswith("JSON object repeats key"):
                    raise
                raise ValueError(
                    "History file must contain valid JSON"
                ) from exc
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
