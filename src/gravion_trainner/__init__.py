"""Gravion Trainner evaluation and self-improvement toolkit.

Public API
----------
``load_dataset``              parse and validate a JSONL evaluation dataset
``evaluate``                  run the cases against a model client
``score_output``              score one model output
``OpenAICompatibleClient``    the OpenAI-compatible HTTP client
``project_registry``          Gravion projects the trainer can improve
``capacity_plan``             honest storage/training plan for a parameter target
``count_parameters_in_paths`` count parameters from stored JSON weights files
``load_mistakes``             parse a JSONL mistake log
``summarize_mistakes``        mistake numbers by route and margin
``propose_methods``           rank improvement methods from mistake numbers
``experiment_gate``           accept only test-passing score improvements
``dialogue_cross_check``      compare several responders on the same prompts
``benchmark_cases``           run a dataset against a model and record the numbers
``summarize_results``         the weakest cases of a benchmark run
``propose_methods_from_results`` rank the next methods from a benchmark run
``discover_slots``            the local model slots installed in the model store
``verify_slot``               check that the weight files of a slot are intact
``capacity_report``           what a slot needs and what this machine has
``LocalModelClient``          talk to a locally served model
"""
from .benchmark import (
    benchmark_cases,
    gate_against_baseline,
    propose_methods_from_results,
    summarize_results,
)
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
from .model_store import (
    LocalModelClient,
    ModelServer,
    capacity_report,
    discover_slots,
    host_resources,
    verify_slot,
)
from .parameters import (
    capacity_plan,
    count_catalog_parameters,
    count_parameters_in_paths,
)
from .projects import project_registry

__all__ = [
    "EvalCase",
    "LocalModelClient",
    "ModelServer",
    "OpenAICompatibleClient",
    "__version__",
    "benchmark_cases",
    "build_preference_pairs",
    "capacity_plan",
    "capacity_report",
    "count_catalog_parameters",
    "count_parameters_in_paths",
    "dialogue_cross_check",
    "discover_slots",
    "evaluate",
    "experiment_gate",
    "gate_against_baseline",
    "host_resources",
    "load_dataset",
    "load_mistakes",
    "project_registry",
    "propose_methods",
    "propose_methods_from_results",
    "score_output",
    "summarize_mistakes",
    "summarize_results",
    "verify_slot",
]

__version__ = "0.3.0"
