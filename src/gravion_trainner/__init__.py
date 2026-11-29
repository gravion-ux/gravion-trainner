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
``experiment_gate``           accept only test-passing score improvements
``dialogue_cross_check``      compare several responders on the same prompts
"""
from .evaluator import (
    EvalCase,
    OpenAICompatibleClient,
    evaluate,
    load_dataset,
    score_output,
)
from .improvement import (
    build_preference_pairs,
    dialogue_cross_check,
    experiment_gate,
    load_mistakes,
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
    "build_preference_pairs",
    "capacity_plan",
    "count_catalog_parameters",
    "count_parameters_in_npz_file",
    "count_parameters_in_paths",
    "dialogue_cross_check",
    "evaluate",
    "experiment_gate",
    "load_dataset",
    "load_mistakes",
    "project_registry",
    "propose_methods",
    "score_output",
    "summarize_mistakes",
]

__version__ = "0.2.0"
