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
from pathlib import Path
from typing import Any, Callable


class GravionLocalError(RuntimeError):
    """Raised when a local Gravion model cannot be loaded."""


def gravion_responder(model: Any, *, threshold: float = 0.3,
                      fallback: str = "") -> Callable[[str], str]:
    """Wrap a Gravion model object as a responder callable."""
    predict = getattr(model, "predict", None)
    if not callable(predict):
        raise GravionLocalError("model has no callable predict(prompt, threshold)")

    def respond(prompt: str) -> str:
        result = predict(prompt, threshold=threshold)
        return result if isinstance(result, str) and result else fallback

    return respond


def load_gravion_responder(weights_path: str | Path, *,
                           threshold: float = 0.3,
                           fallback: str = "") -> Callable[[str], str]:
    """Load Gravion JSON weights via the gravion_ai package, if installed."""
    path = Path(weights_path)
    if not path.is_file():
        raise GravionLocalError(f"weights file not found: {path}")
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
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
    model = GravionCoreLocalModel(artifact, source=str(path))
    return gravion_responder(model, threshold=threshold, fallback=fallback)
