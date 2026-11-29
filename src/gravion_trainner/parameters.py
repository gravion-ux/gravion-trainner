from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_TARGET_PARAMETERS = 30_000_000_000
_MILESTONES = (100_000_000, 1_000_000_000, 7_000_000_000, 30_000_000_000)


def count_numeric_leaves(value: Any) -> int:
    """Count numeric leaves in decoded JSON data, excluding booleans."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return 1
    if isinstance(value, list):
        return sum(count_numeric_leaves(item) for item in value)
    if isinstance(value, dict):
        return sum(count_numeric_leaves(item) for item in value.values())
    return 0


def count_parameters_in_json_file(path: str | Path) -> int:
    """Count parameters stored as numeric leaves in one JSON weights file."""
    weights_path = Path(path)
    try:
        decoded = json.loads(weights_path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(f"Cannot read weights file: {exc}") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Weights file must contain valid JSON: {weights_path}") from exc
    return count_numeric_leaves(decoded)


def count_parameters_in_paths(paths: list[str | Path]) -> dict[str, Any]:
    """Count parameters across JSON weights files, reporting missing files."""
    per_file: dict[str, int] = {}
    missing: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            missing.append(str(path))
            continue
        per_file[str(path)] = count_parameters_in_json_file(path)
    return {
        "current_parameters": sum(per_file.values()),
        "per_file": per_file,
        "missing": missing,
        "counting_rule": "Numeric leaves in stored JSON weights files, excluding booleans.",
    }


def count_catalog_parameters(path: str | Path) -> dict[str, Any]:
    """Sum ``parameter_count`` values from a model catalog JSON file.

    Catalogs such as Gravion AI's ``models.json`` record each model's
    parameter count as computed from its stored weights, which can differ
    from a raw numeric-leaf count of sparse weight files.
    """
    catalog_path = Path(path)
    try:
        decoded = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(f"Cannot read catalog file: {exc}") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Catalog file must contain valid JSON: {catalog_path}") from exc
    models = decoded.get("models", decoded) if isinstance(decoded, dict) else decoded
    if not isinstance(models, list):
        raise ValueError("Catalog must contain a list of models")
    total = 0
    counted = 0
    for model in models:
        if not isinstance(model, dict) or "parameter_count" not in model:
            continue
        value = model["parameter_count"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Catalog parameter_count values must be non-negative integers")
        total += value
        counted += 1
    return {
        "catalog_parameters": total,
        "models_counted": counted,
        "counting_rule": "Sum of parameter_count values recorded in the catalog.",
    }


def _storage_gb(parameters: int, bytes_per_parameter: float) -> float:
    return round(parameters * bytes_per_parameter / 1_000_000_000, 3)


def capacity_plan(
    target_parameters: int = DEFAULT_TARGET_PARAMETERS,
    current_parameters: int = 0,
) -> dict[str, Any]:
    """Plan storage and training memory for a parameter target.

    The target is a planning goal only. This function never claims that the
    target weights already exist; ``current_parameters`` must come from an
    actual count of stored weights.
    """
    if isinstance(target_parameters, bool) or not isinstance(target_parameters, int) or target_parameters <= 0:
        raise ValueError("target_parameters must be a positive integer")
    if isinstance(current_parameters, bool) or not isinstance(current_parameters, int) or current_parameters < 0:
        raise ValueError("current_parameters must be a non-negative integer")

    milestones = []
    for milestone in _MILESTONES:
        if milestone <= target_parameters:
            milestones.append(
                {
                    "parameters": milestone,
                    "fp16_storage_gb": _storage_gb(milestone, 2),
                    "int8_storage_gb": _storage_gb(milestone, 1),
                    "int4_storage_gb": _storage_gb(milestone, 0.5),
                    "reached": current_parameters >= milestone,
                }
            )

    return {
        "target_parameters": target_parameters,
        "current_parameters": current_parameters,
        "gap_parameters": max(target_parameters - current_parameters, 0),
        "target_reached": current_parameters >= target_parameters,
        "storage_gb": {
            "fp16": _storage_gb(target_parameters, 2),
            "int8": _storage_gb(target_parameters, 1),
            "int4": _storage_gb(target_parameters, 0.5),
        },
        # Mixed-precision Adam estimate: fp16 weights + fp16 gradients +
        # fp32 master weights + two fp32 Adam moments = 16 bytes/parameter.
        "training_memory_gb_estimate": _storage_gb(target_parameters, 16),
        "milestones": milestones,
        "notice": (
            "Capacity plan only: the target weights do not exist until they are "
            "trained and counted from stored weight files."
        ),
    }
