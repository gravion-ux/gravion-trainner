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
``stratified_holdout_split``  deterministic stratified train/holdout split
``check_split_leakage``       exact/near duplicates shared across a split
``select_checkpoint``         promote/keep/rollback from checkpoint history
``gravion_responder``         wrap a local Gravion model as a responder
``load_gravion_responder``    load Gravion JSON weights as a responder
``train_private_demo``        train locally on your own labelled data, no network
``benchmark_cases``           run a dataset against a model and record the numbers
``summarize_results``         the weakest cases of a benchmark run
``propose_methods_from_results`` rank the next methods from a benchmark run
``discover_slots``            the local model slots installed in the model store
``verify_slot``               check that the weight files of a slot are intact
``capacity_report``           what a slot needs and what this machine has
``LocalModelClient``          talk to a locally served model
"""
from .accuracy import accuracy_report, compact_report, promotion_gate
from .benchmark import (
    benchmark_cases,
    gate_against_baseline,
    propose_methods_from_results,
    summarize_results,
)
from .evaluator import (
    EvalCase,
    OpenAICompatibleClient,
    case_fingerprint,
    dedupe_cases,
    evaluate,
    load_dataset,
    score_output,
)
from .gravion_local import (
    GravionLocalError,
    gravion_responder,
    load_gravion_responder,
)
from .holdout import check_split_leakage, stratified_holdout_split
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
    select_checkpoint,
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
    count_parameters_in_npz_file,
    count_parameters_in_paths,
)
from .private_data import PrivateDataError, load_private_documents, train_private_demo
from .projects import project_registry

__all__ = [
    "EvalCase",
    "GravionLocalError",
    "LocalModelClient",
    "ModelServer",
    "OpenAICompatibleClient",
    "PrivateDataError",
    "__version__",
    "accuracy_report",
    "benchmark_cases",
    "build_preference_pairs",
    "capacity_plan",
    "capacity_report",
    "case_fingerprint",
    "check_mistake_regressions",
    "check_split_leakage",
    "compact_report",
    "count_catalog_parameters",
    "count_parameters_in_npz_file",
    "count_parameters_in_paths",
    "dedupe_cases",
    "dedupe_mistakes",
    "dialogue_cross_check",
    "discover_slots",
    "evaluate",
    "experiment_gate",
    "gravion_responder",
    "gate_against_baseline",
    "host_resources",
    "load_dataset",
    "load_gravion_responder",
    "load_mistakes",
    "load_private_documents",
    "mistake_fingerprint",
    "mistake_regression_cases",
    "project_registry",
    "promotion_gate",
    "propose_methods",
    "propose_methods_from_results",
    "score_output",
    "select_checkpoint",
    "stratified_holdout_split",
    "summarize_mistakes",
    "train_private_demo",
    "summarize_results",
    "verify_slot",
]

__version__ = "0.3.0"
