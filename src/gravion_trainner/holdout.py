"""Fixed holdout splits with cross-split leakage checks.

Promotion decisions are only as honest as the data behind them: a
holdout that shares exact or near-duplicate cases with the training
set measures memorisation, not generalisation. This module builds a
deterministic, intent-stratified train/holdout split (the same seed
always yields the same split, whatever order the cases arrive in)
and moves any holdout case that leaks against the training side back
into training, so the surviving holdout is clean by construction.

By Priyanshu Kumar Thakur.
"""
from __future__ import annotations

import hashlib
import math
import unicodedata
from decimal import Decimal
from fractions import Fraction
from typing import Any

from .evaluator import EvalCase, _case_tokens, case_fingerprint


def _exact_number(value: Any, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, Decimal, Fraction)
    ):
        raise ValueError(f"{name} must be a finite number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        # A float states a decimal quantity, as in the
        # accuracy gates: its exact value is the decimal
        # it spells, not its binary expansion.
        return Fraction(Decimal(str(value)))
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{name} must be a finite number")
    # Judge the range on the stored value before any
    # exact conversion, as the dedupe threshold does:
    # Fraction(Decimal("1E+10000000")) materializes a
    # ten-million-digit integer for a fraction that is
    # plainly outside 0..1, so a tiny stated value
    # could hang the split instead of taking the range
    # verdict both callers already give.
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    if isinstance(value, Decimal):
        if value.as_tuple().exponent < -10_000:
            return Fraction(float(value))
    return Fraction(value)


def _is_blank_rendering(char: str) -> bool:
    # Variation selectors, the combining grapheme
    # joiner and filler letters render as nothing
    # (or only restyle a neighbour) yet carry mark
    # or letter categories, as the dataset loader
    # and dedupe already name them for case ids.
    code = ord(char)
    return (
        char in "\u034f\u115f\u1160\u2800\u3164\uffa0"
        or 0x180B <= code <= 0x180D
        or code == 0x180F
        or 0xFE00 <= code <= 0xFE0F
        or 0xE0100 <= code <= 0xE01EF
    )


def _contains_unassigned_or_private_use(value: str) -> bool:
    # An unassigned or private-use character has
    # no agreed rendering, so it shows as a box
    # or blank in listings while comparing as a
    # different identity, as the dataset loader
    # and dedupe already name it for case ids.
    return any(
        unicodedata.category(char) in ("Cn", "Co") for char in value
    )


def _contains_orphan_mark(value: str) -> bool:
    # A combining mark with no letter or digit
    # before it has nothing to combine with, so
    # it renders on a dotted placeholder or
    # vanishes in listings while comparing as a
    # different identity. A mark riding on a
    # letter stays valid, as the loader and
    # dedupe already judge it.
    return any(
        unicodedata.category(char).startswith("M")
        and (index == 0 or value[index - 1] in "-_ .")
        for index, char in enumerate(value)
    )


def _folded_identity(value: str) -> str:
    # Identities fold the way the dataset loader folds
    # case ids and intents (NFC, whitespace runs
    # collapsed, case-folded): a direct caller spelling
    # one identity two ways names one case or intent,
    # not two, exactly as a loaded dataset would.
    return " ".join(unicodedata.normalize("NFC", value).split()).casefold()


def _validated_cases(cases: Any, label: str) -> list[EvalCase]:
    if not isinstance(cases, (list, tuple)):
        raise ValueError(f"{label} must be a list of eval cases")
    validated = list(cases)
    seen_ids: set[str] = set()
    for case in validated:
        if not isinstance(case, EvalCase):
            raise ValueError(f"{label} must be eval case records")
        if not isinstance(case.case_id, str) or not case.case_id.strip():
            raise ValueError("case id must be a non-empty string")
        if any(
            unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for char in case.case_id
        ):
            # The loader and dedupe reject an id carrying
            # an invisible character (a lone surrogate
            # included): a direct caller gets the same
            # verdict here instead of a raw codec error
            # from the split's seed hash, or a leakage
            # check that silently names a case no report
            # write can encode.
            raise ValueError(
                "case id must not contain invisible characters"
            )
        if any(_is_blank_rendering(char) for char in case.case_id):
            # The loader and dedupe reject an id carrying
            # a blank-rendering character because it
            # shows as the clean spelling (or as
            # nothing) while keying a separate case: a
            # direct caller gets the same verdict here
            # instead of a split or leakage report
            # naming a case nobody can see.
            raise ValueError(
                "case id must not contain blank-rendering characters"
            )
        if _contains_unassigned_or_private_use(case.case_id):
            # The loader and dedupe reject an id
            # carrying an unassigned or private-use
            # character because it shows as a box
            # or blank while keying a separate
            # case: a direct caller gets the same
            # verdict here instead of a split or
            # leakage report naming a case nobody
            # can read.
            raise ValueError(
                "case id must not contain unassigned or "
                "private-use characters"
            )
        if _contains_orphan_mark(case.case_id):
            # The loader and dedupe reject an id
            # carrying an orphan combining mark
            # because it renders on a placeholder
            # or vanishes while keying a separate
            # case the same way: a direct caller
            # gets the same verdict here.
            raise ValueError(
                "case id must not contain orphan combining marks"
            )
        # Ids compare folded, as the loader compares
        # them: "Case 1" beside "case  1" is one case
        # listed twice, and keeping both would write a
        # split the loader then refuses to read back.
        folded_id = _folded_identity(case.case_id)
        if folded_id in seen_ids:
            raise ValueError(f"duplicate case id: {case.case_id}")
        seen_ids.add(folded_id)
        # Fingerprinting applies the loader's own field
        # verdicts (prompt, intent, expected phrases) to
        # direct callers bypassing the loader.
        case_fingerprint(case)
    return validated


def check_split_leakage(
    train: list[EvalCase],
    holdout: list[EvalCase],
    near_threshold: float = 0.9,
) -> list[dict[str, Any]]:
    """Return exact/near-duplicate pairs shared across the two sides.

    A pair leaks when the cases fingerprint identically or their
    prompt-plus-expectation token similarity reaches
    ``near_threshold``. Intent is deliberately not required to
    match: the same prompt filed under two intents still teaches
    the answer the holdout then asks for.
    """
    threshold = _exact_number(near_threshold, "near_threshold")
    if not 0 <= threshold <= 1:
        raise ValueError("near_threshold must be between 0 and 1")
    train_cases = _validated_cases(train, "train")
    holdout_cases = _validated_cases(holdout, "holdout")
    # A case id on both sides is an identity clash, not a
    # clean split, even when the two records differ: every
    # downstream join, report and regression check keys on
    # the id, so the holdout row would silently stand in
    # for (or be overwritten by) its training namesake.
    # Within one side a repeated id already fails in
    # _validated_cases; across sides it fails here instead
    # of reporting no leakage for different content.
    # The clash check folds ids the same way, so a
    # training "Case-1" beside a holdout "case-1" is
    # the same identity clash as one exact spelling
    # on both sides, not a clean split.
    shared_ids = sorted(
        {_folded_identity(case.case_id) for case in train_cases}
        & {_folded_identity(case.case_id) for case in holdout_cases}
    )
    if shared_ids:
        raise ValueError(
            "case id appears in both train and holdout: "
            + ", ".join(shared_ids)
        )
    train_fingerprints = [case_fingerprint(case) for case in train_cases]
    train_tokens = [_case_tokens(case) for case in train_cases]
    leaks: list[dict[str, Any]] = []
    for held in holdout_cases:
        held_tokens = _case_tokens(held)
        held_fingerprint = case_fingerprint(held)
        for trained, tokens, fingerprint in zip(
            train_cases, train_tokens, train_fingerprints
        ):
            union = held_tokens | tokens
            similarity = (
                Fraction(len(held_tokens & tokens), len(union))
                if union
                else Fraction(1)
            )
            if fingerprint == held_fingerprint:
                kind = "exact"
            elif similarity >= threshold and similarity > 0:
                kind = "near"
            else:
                continue
            leaks.append(
                {
                    "train_id": trained.case_id,
                    "holdout_id": held.case_id,
                    "kind": kind,
                    "similarity": round(float(similarity), 4),
                }
            )
    leaks.sort(key=lambda leak: (leak["holdout_id"], leak["train_id"]))
    return leaks


def stratified_holdout_split(
    cases: list[EvalCase],
    holdout_fraction: float = 0.2,
    seed: int = 42,
    near_threshold: float = 0.9,
) -> tuple[list[EvalCase], list[EvalCase], dict[str, Any]]:
    """Split cases into a leakage-clean train set and fixed holdout.

    The split is stratified by intent: every intent with at least
    two cases contributes to both sides, so no intent is promoted
    on data it never trained on or held out entirely. A singleton
    intent stays in training and is named in the report, because
    holding out its only example would leave nothing to learn it
    from. Selection inside an intent is keyed by a hash of the
    seed and case id, so the same seed reproduces the same split
    regardless of input order or platform.

    Holdout cases that leak against the training side (exact or
    near duplicates) are moved back into training and named in
    ``leakage_removed``; if that empties the holdout the split is
    refused rather than reporting a promotion set of nothing.
    """
    fraction = _exact_number(holdout_fraction, "holdout_fraction")
    if not 0 < fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    try:
        str(seed)
    except ValueError as exc:
        # A seed past the int-to-string digit limit
        # leaked that raw limit error from the seed
        # hash below (and no report write could encode
        # it either), as the private-demo split already
        # names its oversized seed before reading data.
        raise ValueError("seed is too large") from exc
    validated = _validated_cases(cases, "cases")
    if not validated:
        raise ValueError("At least one evaluation case is required")

    by_intent: dict[str, list[EvalCase]] = {}
    for case in validated:
        # Strata fold intent the way the loader and the
        # fingerprint fold it: "Support" beside
        # "support" is one intent with two cases, not
        # two singleton intents a split then refuses
        # to hold out at all.
        by_intent.setdefault(_folded_identity(case.intent), []).append(case)

    holdout_ids: set[str] = set()
    singleton_intents: list[str] = []
    for intent in sorted(by_intent):
        group = sorted(
            by_intent[intent],
            key=lambda case: hashlib.sha256(
                f"{seed}\0{case.case_id}".encode("utf-8")
            ).hexdigest(),
        )
        if len(group) == 1:
            singleton_intents.append(intent)
            continue
        # Round half up on the exact fraction, then keep
        # both sides represented for this intent.
        wanted = int(len(group) * fraction + Fraction(1, 2))
        wanted = max(1, min(len(group) - 1, wanted))
        holdout_ids.update(case.case_id for case in group[:wanted])

    if not holdout_ids:
        raise ValueError(
            "No intent has two or more cases, so no holdout can be "
            "formed without leaving an intent untrained"
        )

    # Move leaked holdout cases back to training until the
    # holdout is clean; a moved case can itself leak against
    # a remaining holdout case, so re-check after each pass.
    leakage_removed: list[str] = []
    while True:
        train = [case for case in validated if case.case_id not in holdout_ids]
        holdout = [case for case in validated if case.case_id in holdout_ids]
        leaks = check_split_leakage(train, holdout, near_threshold)
        if not leaks:
            break
        leaked_ids = sorted({leak["holdout_id"] for leak in leaks})
        leakage_removed.extend(leaked_ids)
        holdout_ids.difference_update(leaked_ids)
        if not holdout_ids:
            raise ValueError(
                "Every holdout case leaks against the training set; "
                "dedupe the dataset before splitting"
            )

    train = [case for case in validated if case.case_id not in holdout_ids]
    holdout = [case for case in validated if case.case_id in holdout_ids]
    per_intent = {
        intent: {
            "total": len(group),
            "train": sum(1 for case in group if case.case_id not in holdout_ids),
            "holdout": sum(1 for case in group if case.case_id in holdout_ids),
        }
        for intent, group in sorted(by_intent.items())
    }
    report = {
        "seed": seed,
        "holdout_fraction": round(float(fraction), 4),
        "total": len(validated),
        "train_count": len(train),
        "holdout_count": len(holdout),
        "per_intent": per_intent,
        "singleton_intents": singleton_intents,
        "leakage_removed": sorted(leakage_removed),
    }
    return train, holdout, report
