"""Final Project KK 02 - Remixing Metaheuristic self-contained package (lazy exports)."""

from __future__ import annotations

from typing import Any

_EXPORT_MODULES = {
    "BALANCE_GROUP10": ".datasets_and_models",
    "CLASSIFIERS6": ".datasets_and_models",
    "DATASETS10_ORDERED": ".datasets_and_models",
    "FEAT_HIGH6_DATASETS10": ".datasets_and_models",
    "FEAT_LOW4_DATASETS10": ".datasets_and_models",
    "IMBALANCE_GROUP10": ".datasets_and_models",
    "LARGE_DATASETS10": ".datasets_and_models",
    "SEEDS_NEW": ".datasets_and_models",
    "SMALL_DATASETS10": ".datasets_and_models",
    "WF_PRUNE": ".datasets_and_models",
    "detect_t4_hybrid": ".datasets_and_models",
    "load_dataset": ".datasets_and_models",
    "run_extra_joint3_pmgsgo_clfhpo": ".extra_clf_hpo_pmgsgo",
    "ALL_COMBOS": ".remix_engine",
    "get_worker_combos": ".remix_engine",
    "run_worker_batch": ".remix_engine",
    "build_master_report": ".reporting",
    "setup_runtime_env": ".reporting",
}

__all__ = list(_EXPORT_MODULES.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MODULES:
        import importlib
        mod = importlib.import_module(_EXPORT_MODULES[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
