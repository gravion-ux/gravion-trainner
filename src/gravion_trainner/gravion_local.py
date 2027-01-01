"""Local Gravion responder: evaluate Gravion models with no API key.

Gravion models ship JSON weights and expose predict(prompt, threshold)
returning an answer-class string or None. This adapter wraps any such
model as the plain ``Callable[[str], str]`` responder the evaluator and
improvement checks already accept, so Gravion catalog models can be
measured, mistake-checked and promotion-gated fully offline.

By Priyanshu Kumar Thakur.
"""
from __future__ import annotations

import json
import math
import os
import unicodedata
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable


class GravionLocalError(RuntimeError):
    """Raised when a local Gravion model cannot be loaded or run."""


def _validated_threshold(threshold: float) -> float:
    # A threshold outside 0..1 (or NaN, which compares
    # false against every confidence) would silently
    # accept or reject every prediction, so the run
    # would measure the threshold typo, not the model.
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, Decimal, Fraction)
    ):
        raise GravionLocalError("threshold must be a number between 0 and 1")
    if isinstance(threshold, float) and not math.isfinite(threshold):
        raise GravionLocalError("threshold must be a number between 0 and 1")
    if isinstance(threshold, Decimal) and not threshold.is_finite():
        raise GravionLocalError("threshold must be a number between 0 and 1")
    if not 0 <= threshold <= 1:
        raise GravionLocalError("threshold must be a number between 0 and 1")
    return float(threshold)


def _validated_fallback(fallback: str) -> str:
    if not isinstance(fallback, str):
        raise GravionLocalError("fallback must be a string")
    if any(0xD800 <= ord(character) <= 0xDFFF for character in fallback):
        # A lone surrogate cannot be encoded into a
        # report, as in the private-data loader: refuse
        # it here instead of returning an answer every
        # later write then crashes on.
        raise GravionLocalError(
            "fallback must not contain lone surrogates"
        )
    if fallback and _is_blank_answer(fallback):
        # A whitespace-only, invisible-only or
        # blank-rendering-only fallback is the blank
        # answer the prediction check already refuses:
        # returning it on abstention would score as a
        # real response instead of the empty fallback.
        # Invisible characters beside visible text stay.
        raise GravionLocalError(
            "fallback must contain visible text"
        )
    return fallback


def _is_blank_answer(value: str) -> bool:
    # Whitespace is not the only blank spelling: a
    # prediction of zero-width spaces, a byte-order
    # mark, control characters or blank-rendering
    # fillers shows as nothing yet strip() leaves it
    # standing, so it scored as a real answer instead
    # of the abstention a whitespace prediction takes.
    # Invisible characters beside visible text stay:
    # joiners carry real spelling in many scripts.
    for character in value.strip():
        code = ord(character)
        if unicodedata.category(character) in (
            "Cc", "Cf", "Cs", "Zl", "Zp",
        ):
            continue
        if (
            character in "\u034f\u115f\u1160\u2800\u3164\uffa0"
            or 0x180B <= code <= 0x180D
            or code == 0x180F
            or 0xFE00 <= code <= 0xFE0F
            or 0xE0100 <= code <= 0xE01EF
        ):
            continue
        return False
    return True


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A weights object carrying the same key twice keeps
    # only the last value under a plain decode, so part
    # of the stored model would vanish silently, as in
    # the dataset and mistake loaders.
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"JSON object repeats key: {key}")
        decoded[key] = value
    return decoded


def gravion_responder(model: Any, *, threshold: float = 0.3,
                      fallback: str = "") -> Callable[[str], str]:
    """Wrap a Gravion model object as a responder callable."""
    checked_threshold = _validated_threshold(threshold)
    fallback = _validated_fallback(fallback)
    try:
        predict = getattr(model, "predict", None)
    except GravionLocalError:
        raise
    except Exception as exc:
        # A predict attribute that itself fails to load
        # (a lazy weights property) leaked its raw error
        # past the local verdict callers wrap, as a
        # failing prediction already takes that verdict.
        raise GravionLocalError(
            f"local model prediction failed: {exc}"
        ) from exc
    if not callable(predict):
        raise GravionLocalError("model has no callable predict(prompt, threshold)")

    def respond(prompt: str) -> str:
        if not isinstance(prompt, str):
            # A non-string prompt is a caller error, not
            # a question the model answered or abstained
            # on: name it here instead of handing it to
            # predict(), whose raw error (or silent
            # answer, for a lenient model) would measure
            # the caller typo, not the model.
            raise GravionLocalError("prompt must be a string")
        if any(0xD800 <= ord(character) <= 0xDFFF for character in prompt):
            # A lone surrogate cannot be encoded into a
            # report, as a lone-surrogate prediction
            # already fails below: refuse it before the
            # model instead of measuring a prompt no
            # write can record.
            raise GravionLocalError(
                "prompt must not contain lone surrogates"
            )
        if _is_blank_answer(prompt):
            # A blank, invisible-only or blank-rendering-
            # only prompt asks nothing, as the endpoint
            # client already refuses: returning a
            # prediction or the fallback for it would
            # score a measurement of nothing. Invisible
            # characters beside visible text stay.
            raise GravionLocalError("prompt must contain visible text")
        try:
            result = predict(prompt, threshold=checked_threshold)
        except GravionLocalError:
            raise
        except Exception as exc:
            raise GravionLocalError(
                f"local model prediction failed: {exc}"
            ) from exc
        if result is not None and not isinstance(result, str):
            # predict() answers with a string or None: a
            # number or bytes object is a broken model,
            # not a no-match, and silently scoring it as
            # the fallback would measure a model that
            # never answered as one that merely abstained.
            raise GravionLocalError(
                "local model prediction must be a string or None"
            )
        # A whitespace-only prediction is no answer, the
        # same as None: returning it would score as a
        # real response instead of the caller's fallback.
        if isinstance(result, str) and any(
            0xD800 <= ord(character) <= 0xDFFF for character in result
        ):
            # A lone-surrogate prediction cannot be
            # encoded into a report, as in the
            # private-data loader: name it as the local
            # failure it is instead of returning an
            # answer that crashes the first write.
            raise GravionLocalError(
                "local model prediction must not contain "
                "lone surrogates"
            )
        if isinstance(result, str) and not _is_blank_answer(result):
            return result
        return fallback

    return respond


def load_gravion_responder(weights_path: str | Path, *,
                           threshold: float = 0.3,
                           fallback: str = "") -> Callable[[str], str]:
    """Load Gravion JSON weights via the gravion_ai package, if installed."""
    checked_threshold = _validated_threshold(threshold)
    fallback = _validated_fallback(fallback)
    if not isinstance(weights_path, (str, os.PathLike)) or not isinstance(
        os.fspath(weights_path), str
    ):
        # A non-path argument is a caller error: name it
        # with the weights verdict instead of leaking a
        # raw TypeError from Path(), as the weights
        # counters name their non-path arguments.
        raise GravionLocalError("weights path must be a string or path")
    path_text = os.fspath(weights_path)
    if "\x00" in path_text or any(
        0xD800 <= ord(char) <= 0xDFFF
        and not 0xDC80 <= ord(char) <= 0xDCFF
        for char in path_text
    ):
        # A path carrying a null byte or a lone
        # surrogate outside the surrogateescape range
        # names no file any filesystem can hold: it
        # took the misleading not-found verdict quoting
        # a path no report write could encode, as the
        # weights counters already refuse it. Real
        # non-UTF-8 file names stay valid.
        raise GravionLocalError(
            "weights path must not contain lone surrogates or null bytes"
        )
    path = Path(weights_path)
    if not path.is_file():
        raise GravionLocalError(f"weights file not found: {path}")
    try:
        # utf-8-sig, as every other loader here reads:
        # weights saved by a Windows editor carry a BOM,
        # and plain utf-8 left the decoder to refuse a
        # valid artifact the parameter counter accepts.
        artifact = json.loads(
            path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except RecursionError as exc:
        # Weights nested past the decoder limit must
        # fail with the weights verdict, not leak a
        # RecursionError, as in the parameter counter.
        raise GravionLocalError(
            "cannot read weights JSON: nested too deeply"
        ) from exc
    except (OSError, ValueError) as exc:
        raise GravionLocalError(f"cannot read weights JSON: {exc}") from exc
    if not isinstance(artifact, dict):
        raise GravionLocalError("weights JSON must be an object artifact")
    try:
        from gravion_ai.core_model import GravionCoreLocalModel
    except ImportError as exc:
        raise GravionLocalError(
            "gravion_ai package is not installed; install Gravion AI or "
            "pass a model object to gravion_responder() directly"
        ) from exc
    try:
        model = GravionCoreLocalModel(artifact, source=str(path))
    except GravionLocalError:
        raise
    except Exception as exc:
        # A JSON object with the wrong shape passes the
        # decode checks above and only fails inside the
        # model constructor: name that with the local
        # verdict callers wrap, instead of leaking the
        # constructor's raw KeyError or TypeError.
        raise GravionLocalError(
            f"cannot load weights artifact: {exc}"
        ) from exc
    return gravion_responder(model, threshold=checked_threshold, fallback=fallback)
