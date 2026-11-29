"""Gravion Trainner evaluation and self-improvement toolkit.

Public API
----------
``load_dataset``              parse and validate a JSONL evaluation dataset
``evaluate``                  run the cases against a model client
``score_output``              score one model output
``OpenAICompatibleClient``    the OpenAI-compatible HTTP client
``project_registry``          Gravion projects the trainer can improve
``capacity_plan``             honest storage/training plan for a parameter target
``count_parameters_in_paths`` count parameters from stored JSON/.npz weights files
``load_mistakes``             parse a JSONL mistake log
``summarize_mistakes``        mistake numbers by route and margin
``propose_methods``           rank improvement methods from mistake numbers
``experiment_gate``           accept only test-passing accuracy improvements or holds
``dialogue_cross_check``      compare several responders on the same prompts
``accuracy_report``           per-intent accuracy, confusions and regressions
``promotion_gate``            block promotion on tests or accuracy regressions
``dedupe_cases``              remove exact and near-duplicate eval cases
``dedupe_mistakes``           remove exact and near-duplicate mistakes
``mistake_regression_cases``  regression cases built from fixed mistakes
``check_mistake_regressions`` verify fixed mistakes stay fixed
``compact_report``            short structured progress summary
"""
from .accuracy import accuracy_report, compact_report, promotion_gate
from .evaluator import (
    EvalCase,
    OpenAICompatibleClient,
    case_fingerprint,
    dedupe_cases,
    evaluate,
    load_dataset,
    score_output,
)
from .improvement import (
    build_preference_pairs,
    check_mistake_regressions,
    dedupe_mistakes,
    dialogue_cross_check,
    experiment_gate,
    load_mistakes,
    mistake_fingerprint,
    mistake_regression_cases,
    propose_methods,
    summarize_mistakes,
)
from .parameters import (
    capacity_plan,
    count_catalog_parameters,
    count_parameters_in_npz_file,
    count_parameters_in_paths,
)
from .projects import project_registry

__all__ = [
    "EvalCase",
    "OpenAICompatibleClient",
    "__version__",
    "accuracy_report",
    "build_preference_pairs",
    "capacity_plan",
    "case_fingerprint",
    "check_mistake_regressions",
    "compact_report",
    "count_catalog_parameters",
    "count_parameters_in_npz_file",
    "count_parameters_in_paths",
    "dedupe_cases",
    "dedupe_mistakes",
    "dialogue_cross_check",
    "evaluate",
    "experiment_gate",
    "load_dataset",
    "load_mistakes",
    "mistake_fingerprint",
    "mistake_regression_cases",
    "project_registry",
    "promotion_gate",
    "propose_methods",
    "score_output",
    "summarize_mistakes",
]

__version__ = "0.3.0"
