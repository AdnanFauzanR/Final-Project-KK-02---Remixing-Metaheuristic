"""Variable-dimension class imbalance search space (8 methods x 4 paradigms) + No-Imbalance passthrough."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC, SVMSMOTE
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

MAX_IMB_DIM = 6

FEATURE_SCHEMAS: Dict[str, Dict[str, List[str]]] = {
    "cleveland": {
        "categorical": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "numeric": ["age", "trestbps", "chol", "thalach", "oldpeak"],
    },
    "statlog": {
        "categorical": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "numeric": ["age", "trestbps", "chol", "thalach", "oldpeak"],
    },
    "hungarian": {
        "categorical": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "numeric": ["age", "trestbps", "chol", "thalach", "oldpeak"],
    },
    "cardio": {
        "categorical": ["gender", "cholesterol", "gluc", "smoke", "alco", "active"],
        "numeric": ["age", "height", "weight", "ap_hi", "ap_lo"],
    },
    "framingham": {
        "categorical": ["male", "education", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"],
        "numeric": ["age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"],
    },
    "brfss": {
        "categorical": [
            "General_Health", "Checkup", "Exercise", "Skin_Cancer", "Other_Cancer",
            "Depression", "Diabetes", "Arthritis", "Sex", "Age_Category", "Smoking_History",
        ],
        "numeric": [
            "Height_(cm)", "Weight_(kg)", "BMI", "Alcohol_Consumption",
            "Fruit_Consumption", "Green_Vegetables_Consumption", "FriedPotato_Consumption",
        ],
    },
    "spectf": {
        "categorical": [],
        "numeric": [f"F{roi}{phase}" for roi in range(1, 23) for phase in ("R", "S")],
    },
    "heart_2020": {
        "categorical": [
            "Smoking", "AlcoholDrinking", "Stroke", "DiffWalking", "Sex", "AgeCategory",
            "Race", "Diabetic", "PhysicalActivity", "GenHealth", "Asthma", "KidneyDisease", "SkinCancer",
        ],
        "numeric": ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"],
    },
}


def register_schemas_from_data_dir(data_dir: str | Path) -> None:
    info_path = Path(data_dir) / "info.json"
    if not info_path.exists():
        return
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for ds_name, meta in info.items():
            if ds_name not in FEATURE_SCHEMAS and ("categorical_features" in meta or "numeric_features" in meta):
                FEATURE_SCHEMAS[ds_name] = {
                    "categorical": list(meta.get("categorical_features", [])),
                    "numeric": list(meta.get("numeric_features", [])),
                }
    except Exception:
        pass


register_schemas_from_data_dir(Path(__file__).resolve().parent.parent / "data")

GROUP_NAMES: Dict[int, str] = {
    0: "oversampling",
    1: "undersampling",
    2: "hybrid",
    3: "algorithm_level",
}

GROUP_SPECS_V5: Dict[int, Dict[int, Dict[str, Any]]] = {
    0: {
        0: {"name": "smote_enc", "label": "SMOTE-ENC (Primary)", "dim": 4,
            "params": ["sampling_strategy", "k_neighbors", "assoc_scale", "safe_ratio_min"]},
        1: {"name": "native_smote_routed", "label": "Type-Routed Native SMOTE (Backup)", "dim": 4,
            "params": ["sampling_strategy", "k_neighbors", "m_neighbors", "out_step"]},
    },
    1: {
        0: {"name": "cluster_under", "label": "Cluster-Based Undersampling (Primary)", "dim": 4,
            "params": ["sampling_strategy", "n_clusters", "selection_mode", "cat_weight"]},
        1: {"name": "fast_iht", "label": "Fast IHT (Backup)", "dim": 3,
            "params": ["sampling_strategy", "estimator", "hardness_mix"]},
    },
    2: {
        0: {"name": "smote_enc_cluster", "label": "SMOTE-ENC + Cluster Downsampling (Primary)", "dim": 6,
            "params": ["over_strength", "final_ratio", "k_neighbors", "assoc_scale", "n_clusters", "selection_mode"]},
        1: {"name": "smote_enc_gower_enn", "label": "SMOTE-ENC + Gower-ENN (Backup)", "dim": 5,
            "params": ["over_strength", "final_ratio", "k_smote", "k_enn", "enn_support_thresh"]},
    },
    3: {
        0: {"name": "adaptive_cost_sensitive", "label": "Adaptive Cost-Sensitive (Primary)", "dim": 3,
            "params": ["weight_mode", "pos_weight_mult", "prior_smooth"]},
        1: {"name": "threshold_calibration", "label": "Threshold + Calibration (Backup)", "dim": 2,
            "params": ["decision_threshold", "prob_temp"]},
    },
}

METHOD_DIMS_V5: Dict[Tuple[int, int], int] = {
    (g, s): int(spec["dim"])
    for g, slots in GROUP_SPECS_V5.items()
    for s, spec in slots.items()
}


def detect_feature_regime(
    selected_feature_names: Sequence[str],
    dataset_name: str,
    X: np.ndarray | None = None,
) -> Dict[str, Any]:
    schema = FEATURE_SCHEMAS.get(dataset_name, {})
    cat_set = set(schema.get("categorical", []))
    num_set = set(schema.get("numeric", []))

    cat_idx: List[int] = []
    num_idx: List[int] = []
    for i, name in enumerate(selected_feature_names):
        if name in cat_set:
            cat_idx.append(i)
        elif name in num_set:
            num_idx.append(i)
        elif X is not None:
            if len(np.unique(np.round(X[:, i], 6))) <= 15:
                cat_idx.append(i)
            else:
                num_idx.append(i)
        else:
            num_idx.append(i)

    if cat_idx and num_idx:
        regime = "mixed"
    elif num_idx and not cat_idx:
        regime = "all_numeric"
    else:
        regime = "all_categorical"
    return {"regime": regime, "cat_idx": cat_idx, "num_idx": num_idx}


def _lerp(u: float, lo: float, hi: float) -> float:
    return float(lo + np.clip(u, 0.0, 1.0) * (hi - lo))


def _lerp_int(u: float, lo: int, hi: int) -> int:
    val = int(round(lo + np.clip(u, 0.0, 1.0) * (hi - lo)))
    return max(lo, min(hi, val))


def _pick_choice(u: float, choices: Sequence[Any]) -> Any:
    return choices[int(np.floor(np.clip(u, 0.0, 0.999999) * len(choices)))]


def decode_imbalance_params_v5(group_id: int, method_slot: int, u_imb: Sequence[float]) -> Dict[str, Any]:
    dim = METHOD_DIMS_V5[(int(group_id), int(method_slot))]
    u_raw = np.clip(np.asarray(u_imb, dtype=float), 0.0, 1.0)
    if len(u_raw) < dim:
        u_raw = np.pad(u_raw, (0, dim - len(u_raw)), constant_values=0.5)
    u = u_raw[:dim]

    if group_id == 0 and method_slot == 0:
        return {"sampling_strategy": _lerp(u[0], 0.25, 1.0), "k_neighbors": _lerp_int(u[1], 3, 15),
                "assoc_scale": _lerp(u[2], 0.5, 2.0), "safe_ratio_min": _lerp(u[3], 0.0, 0.5)}
    if group_id == 0 and method_slot == 1:
        return {"sampling_strategy": _lerp(u[0], 0.25, 1.0), "k_neighbors": _lerp_int(u[1], 3, 15),
                "m_neighbors": _lerp_int(u[2], 5, 20), "out_step": _lerp(u[3], 0.1, 1.0)}
    if group_id == 1 and method_slot == 0:
        return {"sampling_strategy": _lerp(u[0], 0.25, 1.0), "n_clusters": _lerp_int(u[1], 3, 20),
                "selection_mode": _pick_choice(u[2], ["proportional_random", "medoid_core", "boundary_aware"]),
                "cat_weight": _lerp(u[3], 0.2, 2.0)}
    if group_id == 1 and method_slot == 1:
        return {"sampling_strategy": _lerp(u[0], 0.25, 1.0), "estimator": _pick_choice(u[1], ["LR", "DT", "ET"]),
                "hardness_mix": _lerp(u[2], 0.0, 1.0), "cv_folds": 3}
    if group_id == 2 and method_slot == 0:
        return {"over_strength": _lerp(u[0], 0.05, 0.75), "final_ratio": _lerp(u[1], 0.50, 1.0),
                "k_neighbors": _lerp_int(u[2], 3, 15), "assoc_scale": _lerp(u[3], 0.5, 2.0),
                "n_clusters": _lerp_int(u[4], 3, 20),
                "selection_mode": _pick_choice(u[5], ["proportional_random", "medoid_core", "boundary_aware"])}
    if group_id == 2 and method_slot == 1:
        return {"over_strength": _lerp(u[0], 0.05, 0.75), "final_ratio": _lerp(u[1], 0.50, 1.0),
                "k_smote": _lerp_int(u[2], 3, 15), "k_enn": _lerp_int(u[3], 3, 9),
                "enn_support_thresh": _lerp(u[4], 0.35, 0.75)}
    if group_id == 3 and method_slot == 0:
        return {"weight_mode": _pick_choice(u[0], ["none", "sqrt_ir", "linear_ir"]),
                "pos_weight_mult": _lerp(u[1], 0.5, 2.5), "prior_smooth": _lerp(u[2], 0.0, 0.3),
                "max_weight_cap": 15.0}
    return {"decision_threshold": _lerp(u[0], 0.20, 0.80), "prob_temp": _lerp(u[1], 0.5, 2.0)}


def _compute_meet_in_the_middle_targets(n_min: int, n_maj: int, over_strength: float, final_ratio: float) -> Tuple[int, int]:
    if n_min >= n_maj:
        return n_min, n_maj
    n_min_t = max(n_min, min(n_maj, int(round(n_min + np.clip(over_strength, 0.0, 1.0) * (n_maj - n_min)))))
    n_maj_t = min(n_maj, max(n_min_t, int(round(n_min_t / max(float(final_ratio), 1e-6)))))
    return n_min_t, n_maj_t


def _encode_discrete_columns(X: np.ndarray, cat_idx: Sequence[int]) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    X_int = np.zeros((X.shape[0], len(cat_idx)), dtype=np.int64)
    uniques: Dict[int, np.ndarray] = {}
    for pos, col_i in enumerate(cat_idx):
        col = np.round(X[:, col_i], 6)
        u_vals, inv = np.unique(col, return_inverse=True)
        uniques[col_i] = np.array([X[inv == k, col_i][0] for k in range(len(u_vals))], dtype=float)
        X_int[:, pos] = inv
    return X_int, uniques


def _build_mixed_embedding(X: np.ndarray, cat_idx: Sequence[int], num_idx: Sequence[int], cat_weight: float = 1.0) -> np.ndarray:
    parts: List[np.ndarray] = []
    if num_idx:
        X_num = X[:, num_idx].astype(float)
        std = np.std(X_num, axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        parts.append((X_num - np.mean(X_num, axis=0)) / std)
    if cat_idx:
        X_int, _ = _encode_discrete_columns(X, cat_idx)
        for pos in range(X_int.shape[1]):
            n_cat = int(X_int[:, pos].max()) + 1
            if n_cat <= 1:
                continue
            parts.append(np.eye(n_cat, dtype=float)[X_int[:, pos]] * float(cat_weight) / np.sqrt(max(1, n_cat)))
    if not parts:
        return np.zeros((X.shape[0], 1), dtype=float)
    return np.hstack(parts)


def _compute_mixed_distance_matrix(A: np.ndarray, B: np.ndarray, cat_idx: Sequence[int], num_idx: Sequence[int], cat_weight: float = 1.0) -> np.ndarray:
    n_a, n_b = A.shape[0], B.shape[0]
    total_dist = np.zeros((n_a, n_b), dtype=float)
    total_weight = 0.0
    if num_idx:
        A_num, B_num = A[:, num_idx].astype(float), B[:, num_idx].astype(float)
        rng = np.ptp(np.vstack([A_num, B_num]), axis=0)
        valid = rng > 1e-9
        if np.any(valid):
            total_dist += np.abs((A_num[:, valid] / rng[valid])[:, None, :] - (B_num[:, valid] / rng[valid])[None, :, :]).sum(axis=2)
            total_weight += float(np.sum(valid))
    if cat_idx:
        A_cat, B_cat = np.round(A[:, cat_idx], 6), np.round(B[:, cat_idx], 6)
        total_dist += float(cat_weight) * (np.abs(A_cat[:, None, :] - B_cat[None, :, :]) > 1e-6).sum(axis=2).astype(float)
        total_weight += float(cat_weight) * len(cat_idx)
    return total_dist if total_weight <= 1e-12 else (total_dist / total_weight)


def _smote_enc_resample(
    X: np.ndarray, y: np.ndarray, cat_idx: Sequence[int], num_idx: Sequence[int],
    target_n_min: int, k_neighbors: int = 5, assoc_scale: float = 1.0, safe_ratio_min: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng(101)
    min_mask = y == 1
    X_min = X[min_mask]
    n_min = X_min.shape[0]
    n_to_gen = int(target_n_min) - n_min
    if n_to_gen <= 0 or n_min == 0:
        return X.copy(), y.copy()
    if n_min == 1:
        return np.vstack([X, np.repeat(X_min, n_to_gen, axis=0)]), np.concatenate([y, np.ones(n_to_gen, dtype=y.dtype)])

    X_enc = np.zeros_like(X, dtype=float)
    if num_idx:
        X_num = X[:, num_idx].astype(float)
        X_enc[:, num_idx] = X_num
        stds = np.std(X_num[min_mask], axis=0)
        pos_s = stds[stds > 1e-9]
        med_std = float(np.median(pos_s)) if len(pos_s) > 0 else 1.0
    else:
        med_std = 1.0

    cat_uniques: Dict[int, np.ndarray] = {}
    X_int = np.zeros((X.shape[0], 0), dtype=np.int64)
    if cat_idx:
        p_min_global = float(np.mean(y == 1))
        ir_total = float(len(y))
        X_int, cat_uniques = _encode_discrete_columns(X, cat_idx)
        for pos, col_i in enumerate(cat_idx):
            col_codes = X_int[:, pos]
            n_cats = len(cat_uniques[col_i])
            code_scores = np.zeros(n_cats, dtype=float)
            for c_val in range(n_cats):
                c_mask = col_codes == c_val
                t_c = float(np.sum(c_mask))
                if t_c <= 0:
                    continue
                o_c = float(np.sum(c_mask & min_mask))
                e_c = t_c * p_min_global
                chi = (o_c - e_c) / np.sqrt(max(e_c * (1.0 - p_min_global), 1e-9))
                code_scores[c_val] = (o_c / ir_total + 0.1 * chi) * med_std * float(assoc_scale)
            X_enc[:, col_i] = code_scores[col_codes]

    X_enc_min = X_enc[min_mask]
    k_eff = max(1, min(int(k_neighbors), n_min - 1))
    seed_indices = np.arange(n_min)
    if safe_ratio_min > 1e-6 and X.shape[0] > k_eff + 1:
        k_check = min(max(k_eff, 5), X.shape[0] - 1)
        d_all = np.linalg.norm(X_enc_min[:, None, :] - X_enc[None, :, :], axis=2)
        nn_all = np.argsort(d_all, axis=1)[:, 1 : k_check + 1]
        safe_idx = np.where(np.mean(y[nn_all] == 1, axis=1) >= float(safe_ratio_min))[0]
        if len(safe_idx) >= 2:
            seed_indices = safe_idx

    d_min = np.linalg.norm(X_enc_min[:, None, :] - X_enc_min[None, :, :], axis=2)
    np.fill_diagonal(d_min, np.inf)
    nn_min = np.argsort(d_min, axis=1)[:, :k_eff]

    chosen_seeds = rng.choice(seed_indices, size=n_to_gen, replace=True)
    chosen_nbrs = nn_min[chosen_seeds, rng.integers(0, k_eff, size=n_to_gen)]
    alphas = rng.uniform(0.0, 1.0, size=(n_to_gen, 1))
    synth = np.zeros((n_to_gen, X.shape[1]), dtype=float)
    if num_idx:
        x_a = X_min[chosen_seeds][:, num_idx]
        synth[:, num_idx] = x_a + alphas * (X_min[chosen_nbrs][:, num_idx] - x_a)
    if cat_idx:
        for pos, col_i in enumerate(cat_idx):
            orig_vals = cat_uniques[col_i]
            if len(orig_vals) == 1:
                synth[:, col_i] = orig_vals[0]
                continue
            pool = np.hstack([X_int[min_mask, pos][chosen_seeds][:, None], X_int[min_mask, pos][nn_min[chosen_seeds]]])
            counts = np.zeros((n_to_gen, len(orig_vals)), dtype=np.int64)
            for c_val in range(len(orig_vals)):
                counts[:, c_val] = np.sum(pool == c_val, axis=1)
            synth[:, col_i] = orig_vals[np.argmax(counts + rng.uniform(0.0, 1e-3, size=counts.shape), axis=1)]

    return np.vstack([X, synth]), np.concatenate([y, np.ones(n_to_gen, dtype=y.dtype)])


def _native_smote_routed(
    X: np.ndarray, y: np.ndarray, cat_idx: Sequence[int], num_idx: Sequence[int],
    regime: str, params: Dict[str, Any], seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_min, n_maj = int(np.sum(y == 1)), int(np.sum(y == 0))
    target_n_min = max(n_min, int(round(float(params["sampling_strategy"]) * n_maj)))
    if target_n_min <= n_min or n_min < 2:
        return X.copy(), y.copy()
    k_eff = max(1, min(int(params["k_neighbors"]), n_min - 1))
    m_eff = max(1, min(int(params["m_neighbors"]), len(y) - 1))
    strategy = {1: target_n_min}
    rng = np.random.default_rng(seed)
    try:
        if regime == "all_numeric":
            return SVMSMOTE(sampling_strategy=strategy, k_neighbors=k_eff, m_neighbors=m_eff,
                            out_step=float(params["out_step"]), random_state=seed).fit_resample(X, y)
        if regime == "mixed":
            X_work = X.copy()
            X_int, cat_uniques = _encode_discrete_columns(X, cat_idx)
            for pos, col_i in enumerate(cat_idx):
                X_work[:, col_i] = X_int[:, pos]
            X_res, y_res = SMOTENC(categorical_features=list(cat_idx), sampling_strategy=strategy,
                                   k_neighbors=k_eff, random_state=seed).fit_resample(X_work, y)
            for pos, col_i in enumerate(cat_idx):
                codes = np.clip(np.round(X_res[:, col_i]).astype(int), 0, len(cat_uniques[col_i]) - 1)
                X_res[:, col_i] = cat_uniques[col_i][codes]
            return X_res, y_res
        X_int, cat_uniques = _encode_discrete_columns(X, cat_idx)
        X_res_int, y_res = SMOTEN(sampling_strategy=strategy, k_neighbors=k_eff, random_state=seed).fit_resample(X_int, y)
        X_res = np.zeros((X_res_int.shape[0], X.shape[1]), dtype=float)
        for pos, col_i in enumerate(cat_idx):
            codes = np.clip(np.round(X_res_int[:, pos]).astype(int), 0, len(cat_uniques[col_i]) - 1)
            X_res[:, col_i] = cat_uniques[col_i][codes]
        return X_res, y_res
    except Exception:
        return _smote_enc_resample(X, y, cat_idx, num_idx, target_n_min=target_n_min, k_neighbors=k_eff, rng=rng)


def _cluster_undersample(
    X: np.ndarray, y: np.ndarray, cat_idx: Sequence[int], num_idx: Sequence[int],
    target_n_maj: int, n_clusters: int, selection_mode: str, cat_weight: float,
    rng: np.random.Generator, seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    maj_idx, min_idx = np.where(y == 0)[0], np.where(y == 1)[0]
    n_maj = len(maj_idx)
    target_n_maj = max(1, min(n_maj, int(target_n_maj)))
    if target_n_maj >= n_maj:
        return X.copy(), y.copy()
    emb = _build_mixed_embedding(X, cat_idx, num_idx, cat_weight=cat_weight)
    emb_maj, emb_min = emb[maj_idx], emb[min_idx]
    k_c = max(1, min(int(n_clusters), n_maj))
    if k_c == 1:
        labels = np.zeros(n_maj, dtype=int)
        centers = np.mean(emb_maj, axis=0, keepdims=True)
    else:
        km_cls = MiniBatchKMeans if n_maj > 1500 else KMeans
        km = km_cls(n_clusters=k_c, random_state=seed, n_init=3)
        labels = km.fit_predict(emb_maj)
        centers = km.cluster_centers_

    counts = np.bincount(labels, minlength=k_c)
    raw_q = counts * (float(target_n_maj) / float(n_maj))
    quotas = np.minimum(np.floor(raw_q).astype(int), counts)
    rem = target_n_maj - int(np.sum(quotas))
    if rem > 0:
        for cid in np.argsort(-(raw_q - quotas)):
            if rem <= 0:
                break
            if quotas[cid] < counts[cid]:
                quotas[cid] += 1
                rem -= 1
    min_centroid = np.mean(emb_min, axis=0) if len(emb_min) else np.zeros(emb.shape[1])
    chosen_maj: List[np.ndarray] = []
    for cid in range(k_c):
        q = int(quotas[cid])
        if q <= 0:
            continue
        members = np.where(labels == cid)[0]
        if q >= len(members):
            chosen_maj.append(maj_idx[members])
            continue
        if selection_mode == "medoid_core":
            pick = members[np.argsort(np.linalg.norm(emb_maj[members] - centers[cid], axis=1))[:q]]
        elif selection_mode == "boundary_aware":
            pick = members[np.argsort(np.linalg.norm(emb_maj[members] - min_centroid, axis=1))[:q]]
        else:
            pick = rng.choice(members, size=q, replace=False)
        chosen_maj.append(maj_idx[pick])
    keep_idx = np.sort(np.concatenate([min_idx] + chosen_maj))
    return X[keep_idx], y[keep_idx]


def _fast_iht_undersample(
    X: np.ndarray, y: np.ndarray, params: Dict[str, Any], rng: np.random.Generator, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    maj_idx, min_idx = np.where(y == 0)[0], np.where(y == 1)[0]
    n_maj, n_min = len(maj_idx), len(min_idx)
    target_n_maj = max(1, min(n_maj, int(round(n_min / max(float(params["sampling_strategy"]), 1e-6)))))
    if target_n_maj >= n_maj:
        return X.copy(), y.copy()
    cv_folds = min(int(params["cv_folds"]), max(2, min(n_min, n_maj)))
    est_name = str(params["estimator"])
    probs_maj = np.full(len(y), 0.5, dtype=float)
    if cv_folds >= 2 and n_min >= 2 and n_maj >= 2:
        for tr_i, va_i in StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(X, y):
            if est_name == "LR":
                est = LogisticRegression(max_iter=200, random_state=seed)
            elif est_name == "DT":
                est = DecisionTreeClassifier(max_depth=5, random_state=seed)
            else:
                est = ExtraTreesClassifier(n_estimators=20, max_depth=6, n_jobs=1, random_state=seed)
            est.fit(X[tr_i], y[tr_i])
            p = est.predict_proba(X[va_i])
            if p.shape[1] == 2:
                probs_maj[va_i] = p[:, 0]
    ease_scores = probs_maj[maj_idx]
    mix = float(params["hardness_mix"])
    if mix <= 0.15:
        keep_local = np.argsort(-ease_scores)[:target_n_maj]
    else:
        w = np.power(np.clip(ease_scores, 0.02, 1.0), 1.0 + 2.0 * (1.0 - mix))
        keep_local = rng.choice(len(maj_idx), size=target_n_maj, replace=False, p=w / np.sum(w))
    keep_idx = np.sort(np.concatenate([min_idx, maj_idx[keep_local]]))
    return X[keep_idx], y[keep_idx]


def _gower_enn_clean_and_trim_v5(
    X: np.ndarray, y: np.ndarray, cat_idx: Sequence[int], num_idx: Sequence[int],
    target_n_maj: int, k_enn: int, enn_support_thresh: float, rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    maj_idx, min_idx = np.where(y == 0)[0], np.where(y == 1)[0]
    n_maj = len(maj_idx)
    if n_maj <= target_n_maj or len(y) < 4:
        return X.copy(), y.copy()
    k_eff = max(1, min(int(k_enn), len(y) - 1))
    n_all = X.shape[0]
    majority_support = np.zeros(n_maj, dtype=float)
    chunk = 512
    for start in range(0, n_maj, chunk):
        end = min(n_maj, start + chunk)
        d = _compute_mixed_distance_matrix(X[maj_idx[start:end]], X, cat_idx, num_idx, cat_weight=1.0)
        for r_i, orig_i in enumerate(maj_idx[start:end]):
            d[r_i, orig_i] = np.inf
        nn = np.argpartition(d, kth=min(k_eff, n_all - 1) - 1, axis=1)[:, :k_eff]
        majority_support[start:end] = np.mean(y[nn] == 0, axis=1)
    clean_mask = majority_support >= float(enn_support_thresh)
    n_clean = int(np.sum(clean_mask))
    if n_clean > target_n_maj:
        pick = rng.choice(maj_idx[clean_mask], size=target_n_maj, replace=False)
    elif n_clean == target_n_maj:
        pick = maj_idx[clean_mask]
    else:
        pick = maj_idx[np.argsort(-(majority_support + rng.uniform(0.0, 1e-4, size=n_maj)))[:target_n_maj]]
    keep_idx = np.sort(np.concatenate([min_idx, pick]))
    return X[keep_idx], y[keep_idx]


def _compute_ir_weight(y: np.ndarray, weight_mode: str, pos_weight_mult: float, max_weight_cap: float, prior_smooth: float = 0.0) -> float:
    ir = float(max(1, int(np.sum(y == 0)))) / float(max(1, int(np.sum(y == 1))))
    if weight_mode == "none":
        base = 1.0
    elif weight_mode == "sqrt_ir":
        base = float(np.sqrt(max(ir, 1.0)))
    else:
        base = float(max(ir, 1.0))
    w = (1.0 - float(prior_smooth)) * (base * float(pos_weight_mult)) + float(prior_smooth) * 1.0
    return float(np.clip(w, 0.25, float(max_weight_cap)))


def apply_no_imbalance(X: np.ndarray, y: np.ndarray, feature_regime: str = "mixed") -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Baseline passthrough when class-imbalance handling is disabled."""
    return X.copy(), y.copy(), {
        "group_id": -1,
        "group_name": "none",
        "method_slot": -1,
        "method_name": "none",
        "method_dim": 0,
        "regime": feature_regime,
        "params": {},
        "pos_weight": 1.0,
        "threshold": 0.5,
        "prob_temp": 1.0,
    }


def apply_imbalance_method_v5(
    X: np.ndarray, y: np.ndarray, group_id: int, method_slot: int, u_imb: Sequence[float],
    cat_idx: Sequence[int], num_idx: Sequence[int], seed: int = 101, feature_regime: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Apply variable-dimension imbalance method inside a CV fold."""
    params = decode_imbalance_params_v5(group_id, method_slot, u_imb)
    if feature_regime is None:
        feature_regime = "mixed" if (cat_idx and num_idx) else ("all_numeric" if num_idx else "all_categorical")

    rng = np.random.default_rng(seed)
    n_min, n_maj = int(np.sum(y == 1)), int(np.sum(y == 0))
    spec = GROUP_SPECS_V5[int(group_id)][int(method_slot)]
    pos_weight, threshold, prob_temp = 1.0, 0.5, 1.0

    if group_id == 0 and method_slot == 0:
        X_res, y_res = _smote_enc_resample(
            X, y, cat_idx=cat_idx, num_idx=num_idx,
            target_n_min=max(n_min, int(round(float(params["sampling_strategy"]) * n_maj))),
            k_neighbors=int(params["k_neighbors"]), assoc_scale=float(params["assoc_scale"]),
            safe_ratio_min=float(params["safe_ratio_min"]), rng=rng,
        )
    elif group_id == 0 and method_slot == 1:
        X_res, y_res = _native_smote_routed(X, y, cat_idx=cat_idx, num_idx=num_idx, regime=feature_regime, params=params, seed=seed)
    elif group_id == 1 and method_slot == 0:
        X_res, y_res = _cluster_undersample(
            X, y, cat_idx=cat_idx, num_idx=num_idx,
            target_n_maj=max(1, min(n_maj, int(round(n_min / max(float(params["sampling_strategy"]), 1e-6))))),
            n_clusters=int(params["n_clusters"]), selection_mode=str(params["selection_mode"]),
            cat_weight=float(params["cat_weight"]), rng=rng, seed=seed,
        )
    elif group_id == 1 and method_slot == 1:
        X_res, y_res = _fast_iht_undersample(X, y, params=params, rng=rng, seed=seed)
    elif group_id == 2 and method_slot == 0:
        n_min_t, n_maj_t = _compute_meet_in_the_middle_targets(n_min, n_maj, float(params["over_strength"]), float(params["final_ratio"]))
        X_over, y_over = _smote_enc_resample(X, y, cat_idx=cat_idx, num_idx=num_idx, target_n_min=n_min_t,
                                             k_neighbors=int(params["k_neighbors"]), assoc_scale=float(params["assoc_scale"]), rng=rng)
        X_res, y_res = _cluster_undersample(X_over, y_over, cat_idx=cat_idx, num_idx=num_idx, target_n_maj=n_maj_t,
                                            n_clusters=int(params["n_clusters"]), selection_mode=str(params["selection_mode"]),
                                            cat_weight=1.0, rng=rng, seed=seed)
    elif group_id == 2 and method_slot == 1:
        n_min_t, n_maj_t = _compute_meet_in_the_middle_targets(n_min, n_maj, float(params["over_strength"]), float(params["final_ratio"]))
        X_over, y_over = _smote_enc_resample(X, y, cat_idx=cat_idx, num_idx=num_idx, target_n_min=n_min_t,
                                             k_neighbors=int(params["k_smote"]), rng=rng)
        X_res, y_res = _gower_enn_clean_and_trim_v5(X_over, y_over, cat_idx=cat_idx, num_idx=num_idx, target_n_maj=n_maj_t,
                                                    k_enn=int(params["k_enn"]), enn_support_thresh=float(params["enn_support_thresh"]), rng=rng)
    elif group_id == 3 and method_slot == 0:
        X_res, y_res = X.copy(), y.copy()
        pos_weight = _compute_ir_weight(y, str(params["weight_mode"]), float(params["pos_weight_mult"]),
                                        max_weight_cap=float(params.get("max_weight_cap", 15.0)),
                                        prior_smooth=float(params["prior_smooth"]))
    else:
        X_res, y_res = X.copy(), y.copy()
        threshold = float(params["decision_threshold"])
        prob_temp = float(params["prob_temp"])

    return X_res, y_res, {
        "group_id": int(group_id),
        "group_name": GROUP_NAMES[int(group_id)],
        "method_slot": int(method_slot),
        "method_name": spec["name"],
        "method_dim": int(spec["dim"]),
        "regime": feature_regime,
        "params": params,
        "pos_weight": float(pos_weight),
        "threshold": float(threshold),
        "prob_temp": float(prob_temp),
    }
