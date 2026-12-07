"""Datasets, classifier spaces, Seamless Hybrid T4/CPU routing, and metrics."""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    CatBoostClassifier = None
    HAS_CATBOOST = False

SMALL_DATASETS10: List[str] = ["cleveland", "statlog", "hungarian", "spectf", "arrhythmia"]
LARGE_DATASETS10: List[str] = ["cardio", "framingham", "brfss", "myocardial", "heart_2020"]
DATASETS10_ORDERED: List[str] = SMALL_DATASETS10 + LARGE_DATASETS10

BALANCE_GROUP10: List[str] = ["cleveland", "statlog", "cardio", "arrhythmia"]
IMBALANCE_GROUP10: List[str] = ["hungarian", "spectf", "myocardial", "framingham", "heart_2020", "brfss"]
FEAT_HIGH6_DATASETS10: List[str] = ["arrhythmia", "myocardial", "spectf", "brfss", "heart_2020", "framingham"]
FEAT_LOW4_DATASETS10: List[str] = ["cleveland", "statlog", "hungarian", "cardio"]

CLASSIFIERS6: Tuple[str, ...] = ("xgb", "knn", "cat", "svm", "rf", "stack")
SEEDS_NEW: Tuple[int, ...] = (101, 202, 303)
WF_PRUNE: float = 0.01

EVAL_5_METRICS: List[Tuple[str, str]] = [
    ("test_average_precision", "AP (%)"),
    ("test_balanced_accuracy", "BA (%)"),
    ("test_recall", "Recall+ (%)"),
    ("test_specificity", "Recall- (%)"),
    ("test_f1", "F1-Score (%)"),
]

HP_SPACES: Dict[str, Dict[str, Tuple[float, float, str]]] = {
    "svm": {
        "C": (0.01, 100.0, "log"),
        "gamma": (0.001, 1.0, "log"),
    },
    "knn": {
        "k": (1, 25, "int"),
    },
    "rf": {
        "n_estimators": (30, 200, "int"),
        "max_depth": (2, 20, "int"),
        "min_samples_leaf": (1, 10, "int"),
    },
    "xgb": {
        "n_estimators": (40, 250, "int"),
        "max_depth": (2, 10, "int"),
        "learning_rate": (0.01, 0.3, "log"),
        "subsample": (0.6, 1.0, "float"),
        "colsample_bytree": (0.6, 1.0, "float"),
    },
    "cat": {
        "iterations": (60, 300, "int"),
        "depth": (2, 10, "int"),
        "learning_rate": (0.01, 0.3, "log"),
        "l2_leaf_reg": (1.0, 10.0, "float"),
    },
    "stack": {
        "rf_n_estimators": (30, 150, "int"),
        "svm_C": (0.1, 10.0, "log"),
        "meta_C": (0.1, 10.0, "log"),
    },
}

DEFAULT_HPS: Dict[str, Dict[str, Any]] = {
    "cat": {"iterations": 150, "depth": 4, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
    "knn": {"k": 5},
    "rf": {"n_estimators": 120, "max_depth": 8, "min_samples_leaf": 1},
    "stack": {"rf_n_estimators": 60, "svm_C": 1.0, "meta_C": 1.0},
    "svm": {"C": 1.0, "gamma": 0.1},
    "xgb": {
        "n_estimators": 120,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
    },
}

_GPU_CACHE: Optional[bool] = None


def detect_t4_hybrid() -> bool:
    """Probe whether XGBoost CUDA acceleration is operational (cached per process)."""
    global _GPU_CACHE
    if _GPU_CACHE is not None:
        return _GPU_CACHE
    try:
        X_tmp = np.random.default_rng(0).normal(size=(24, 6)).astype(np.float32)
        y_tmp = np.array([0, 1] * 12, dtype=int)
        clf = XGBClassifier(
            n_estimators=2,
            max_depth=2,
            tree_method="hist",
            device="cuda",
            eval_metric="logloss",
            verbosity=0,
        )
        clf.fit(X_tmp, y_tmp)
        _GPU_CACHE = True
    except Exception:
        _GPU_CACHE = False
    return _GPU_CACHE


def regime_params(ds_name: str) -> Tuple[str, int, int, int, int]:
    """Return (size_tag, max_evals, t_iter, patience_limit, snapshot_eval)."""
    if ds_name in SMALL_DATASETS10:
        return ("small_200eval", 200, 6, 2, 160)
    return ("large_420eval", 420, 10, 3, 160)


def should_use_cuda(clf_name: str, n_rows: int, n_cols: int, device_mode: str = "auto") -> bool:
    if device_mode == "cpu" or clf_name != "xgb":
        return False
    if device_mode == "cuda":
        return detect_t4_hybrid()
    return (n_rows * max(1, n_cols) >= 40_000) and detect_t4_hybrid()


def resolve_workers(workers: Optional[int], clf_name: str, data: Dict[str, Any], device_mode: str = "auto") -> int:
    """Resolve max safe parallel worker count: hybrid cap <=2 on active CUDA fits, max CPU otherwise."""
    cpu_cnt = max(1, os.cpu_count() or 2)
    base = int(workers) if (workers is not None and int(workers) >= 1) else max(1, min(cpu_cnt, 8))
    if should_use_cuda(clf_name, data["trx"].shape[0], data["trx"].shape[1], device_mode):
        return max(1, min(base, 2))
    return base


def decode_hp(clf_name: str, u_hp: Sequence[float]) -> Dict[str, Any]:
    spec = HP_SPACES[clf_name]
    u = np.clip(np.asarray(u_hp, dtype=float), 0.0, 1.0)
    out: Dict[str, Any] = {}
    for idx, (pname, (lo, hi, kind)) in enumerate(spec.items()):
        v = float(u[idx]) if idx < len(u) else 0.5
        if kind == "int":
            out[pname] = max(int(lo), min(int(hi), int(round(lo + v * (hi - lo)))))
        elif kind == "log":
            out[pname] = float(np.exp(np.log(lo) + v * (np.log(hi) - np.log(lo))))
        else:
            out[pname] = float(lo + v * (hi - lo))
    return out


def encode_default_hp(clf_name: str) -> np.ndarray:
    spec = HP_SPACES[clf_name]
    defaults = DEFAULT_HPS[clf_name]
    vec = np.zeros(len(spec), dtype=float)
    for idx, (pname, (lo, hi, kind)) in enumerate(spec.items()):
        val = float(defaults[pname])
        if kind == "log":
            vec[idx] = (np.log(val) - np.log(lo)) / (np.log(hi) - np.log(lo))
        else:
            vec[idx] = (val - lo) / (hi - lo)
    return np.clip(vec, 0.0, 1.0)


def load_dataset(dataset_name: str, data_dir: str | Path = "data") -> Dict[str, Any]:
    path = Path(data_dir) / f"{dataset_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")
    d = np.load(path, allow_pickle=True)
    return {
        "name": dataset_name,
        "trx": d["trx"].astype(float),
        "tryy": d["tryy"].astype(int),
        "vax": d["vax"].astype(float),
        "vay": d["vay"].astype(int),
        "fte": d["fte"].astype(float),
        "yte": d["yte"].astype(int),
        "features": [str(f) for f in d["features"].tolist()],
    }


def build_classifier(
    clf_name: str, hp: Dict[str, Any], pos_weight: float = 1.0, seed: int = 101, use_cuda: bool = False
) -> Any:
    cw = {0: 1.0, 1: float(pos_weight)} if abs(pos_weight - 1.0) > 1e-6 else None

    if clf_name == "svm":
        return SVC(
            C=float(hp["C"]),
            gamma=float(hp["gamma"]),
            kernel="rbf",
            probability=True,
            class_weight=cw,
            random_state=seed,
        )
    if clf_name == "knn":
        return KNeighborsClassifier(n_neighbors=int(hp["k"]), n_jobs=1)
    if clf_name == "rf":
        return RandomForestClassifier(
            n_estimators=int(hp["n_estimators"]),
            max_depth=int(hp["max_depth"]),
            min_samples_leaf=int(hp["min_samples_leaf"]),
            class_weight=cw,
            n_jobs=1,
            random_state=seed,
        )
    if clf_name == "xgb":
        kwargs: Dict[str, Any] = {
            "n_estimators": int(hp["n_estimators"]),
            "max_depth": int(hp["max_depth"]),
            "learning_rate": float(hp["learning_rate"]),
            "subsample": float(hp["subsample"]),
            "colsample_bytree": float(hp["colsample_bytree"]),
            "scale_pos_weight": float(pos_weight),
            "n_jobs": 1,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "verbosity": 0,
            "random_state": seed,
        }
        if use_cuda:
            kwargs["device"] = "cuda"
        return XGBClassifier(**kwargs)
    if clf_name == "cat":
        if not HAS_CATBOOST:
            raise ImportError("catboost belum terpasang. Jalankan: pip install catboost")
        return CatBoostClassifier(
            iterations=int(hp["iterations"]),
            depth=int(hp["depth"]),
            learning_rate=float(hp["learning_rate"]),
            l2_leaf_reg=float(hp["l2_leaf_reg"]),
            scale_pos_weight=float(pos_weight),
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
            random_seed=seed,
        )
    if clf_name == "stack":
        rf_est = RandomForestClassifier(
            n_estimators=int(hp["rf_n_estimators"]),
            max_depth=8,
            min_samples_leaf=1,
            class_weight=cw,
            n_jobs=1,
            random_state=seed,
        )
        svm_est = SVC(
            C=float(hp["svm_C"]),
            gamma=0.1,
            kernel="rbf",
            probability=True,
            class_weight=cw,
            random_state=seed,
        )
        meta_est = LogisticRegression(C=float(hp["meta_C"]), max_iter=500, random_state=seed)
        return StackingClassifier(
            estimators=[("rf", rf_est), ("svm", svm_est)],
            final_estimator=meta_est,
            cv=3,
            n_jobs=1,
        )
    raise ValueError(f"Classifier tidak dikenal: {clf_name}")


def predict_proba_calibrated(
    model: Any,
    X: np.ndarray,
    clf_name: str,
    pos_weight: float = 1.0,
    threshold: float = 0.5,
    prob_temp: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        cls0 = int(model.classes_[0])
        p = np.ones(len(X), dtype=float) if cls0 == 1 else np.zeros(len(X), dtype=float)
    else:
        pos_col = int(np.where(model.classes_ == 1)[0][0])
        p = proba[:, pos_col].astype(float)

    if clf_name == "knn" and abs(pos_weight - 1.0) > 1e-6:
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        p = (pos_weight * p) / (pos_weight * p + (1.0 - p))

    if abs(prob_temp - 1.0) > 1e-6:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        logits = np.log(p_clip / (1.0 - p_clip)) / float(prob_temp)
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    p = np.clip(p, 0.0, 1.0)
    y_pred = (p >= float(threshold)).astype(int)
    return p, y_pred


def _fit_and_predict_safe(
    clf_name: str,
    hp: Dict[str, Any],
    X_res: np.ndarray,
    y_res: np.ndarray,
    eval_arrays: Sequence[np.ndarray],
    pos_weight: float,
    threshold: float,
    prob_temp: float,
    seed: int,
    device_mode: str = "auto",
) -> List[Tuple[np.ndarray, np.ndarray]]:
    hp_eff = dict(hp)
    if clf_name == "knn":
        hp_eff["k"] = max(1, min(int(hp_eff["k"]), len(y_res)))

    prior = float(np.mean(y_res)) if len(y_res) > 0 else 0.5
    is_degenerate = (
        X_res.shape[0] == 0
        or X_res.shape[1] == 0
        or len(np.unique(y_res)) < 2
        or bool(np.all(np.ptp(X_res, axis=0) <= 1e-12))
    )

    if not is_degenerate:
        use_cuda = should_use_cuda(clf_name, X_res.shape[0], X_res.shape[1], device_mode=device_mode)
        if use_cuda:
            try:
                clf = build_classifier(clf_name, hp_eff, pos_weight=pos_weight, seed=seed, use_cuda=True)
                clf.fit(X_res, y_res)
                return [
                    predict_proba_calibrated(
                        clf, X_eval, clf_name=clf_name, pos_weight=pos_weight, threshold=threshold, prob_temp=prob_temp
                    )
                    for X_eval in eval_arrays
                ]
            except Exception:
                pass
        try:
            clf = build_classifier(clf_name, hp_eff, pos_weight=pos_weight, seed=seed, use_cuda=False)
            clf.fit(X_res, y_res)
            return [
                predict_proba_calibrated(
                    clf, X_eval, clf_name=clf_name, pos_weight=pos_weight, threshold=threshold, prob_temp=prob_temp
                )
                for X_eval in eval_arrays
            ]
        except Exception as exc:
            msg = str(exc).lower()
            if "constant or ignored" not in msg and "at least 2 classes" not in msg and "0 feature" not in msg:
                raise

    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for X_eval in eval_arrays:
        p = np.full(len(X_eval), prior, dtype=float)
        pred = (p >= float(threshold)).astype(int)
        out.append((p, pred))
    return out


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    try:
        roc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc = 0.5
    try:
        ap = float(average_precision_score(y_true, y_prob))
    except Exception:
        ap = float(np.mean(y_true))

    return {
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        f"{prefix}_average_precision": ap,
        f"{prefix}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_specificity": spec,
        f"{prefix}_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_roc_auc": roc,
        f"{prefix}_mcc": float(matthews_corrcoef(y_true, y_pred)),
        f"{prefix}_tp": int(tp),
        f"{prefix}_fp": int(fp),
        f"{prefix}_fn": int(fn),
        f"{prefix}_tn": int(tn),
    }


def atomic_save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def atomic_save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_existing_df(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def latin_hypercube_block(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, dim), dtype=float)
    for d in range(dim):
        perm = rng.permutation(n)
        out[:, d] = (perm + rng.random(n)) / float(n)
    return np.clip(out, 0.0, 1.0)
