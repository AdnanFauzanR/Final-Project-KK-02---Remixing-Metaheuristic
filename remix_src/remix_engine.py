"""Unified Remixing Engine: Stages 1-7 (39 combos) + Fitness Ablation (3 new + 1 reused).

All evaluations enforce zero data leakage (strict 3-fold inner StratifiedKFold on trx/tryy)
and identical w_f = 0.01 pruning penalty across all combinations.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.samplers import TPESampler
from optuna.trial import TrialState, create_trial
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold

from .datasets_and_models import (
    BALANCE_GROUP10,
    CLASSIFIERS6,
    DATASETS10_ORDERED,
    DEFAULT_HPS,
    FEAT_HIGH6_DATASETS10,
    FEAT_LOW4_DATASETS10,
    HP_SPACES,
    IMBALANCE_GROUP10,
    LARGE_DATASETS10,
    SEEDS_NEW,
    SMALL_DATASETS10,
    WF_PRUNE,
    _fit_and_predict_safe,
    atomic_save_df,
    atomic_save_json,
    compute_metrics,
    decode_hp,
    encode_default_hp,
    latin_hypercube_block,
    load_dataset,
    load_existing_df,
    regime_params,
    resolve_workers,
)
from .fs_optimizers import (
    MIN_FEATURES,
    _plan_stagnation_slots,
    compute_leakage_free_prior,
    fs_init_individual,
    fs_propose_phase1,
    fs_propose_phase2,
    fs_update_archive,
    fs_warm_start_backup,
)
from .imbalance_space import (
    GROUP_NAMES,
    GROUP_SPECS_V5,
    MAX_IMB_DIM,
    METHOD_DIMS_V5,
    apply_imbalance_method_v5,
    apply_no_imbalance,
    detect_feature_regime,
    register_schemas_from_data_dir,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

ALL_METHOD_KEYS_V5: List[str] = [f"g{g}_s{s}" for g in range(4) for s in range(2)]
REMIX_KEY_COLS: List[str] = ["combo_id", "dataset", "classifier", "seed"]


def _build_combo_registry() -> List[Dict[str, Any]]:
    combos: List[Dict[str, Any]] = []

    def _add(
        combo_id: str, stage: str, stage_num: int, fs_opt: str, imb_opt: str, hpo_opt: str,
        fitness_mode: str, worker_id: int, label: str,
    ) -> None:
        combos.append({
            "combo_id": combo_id,
            "stage": stage,
            "stage_num": stage_num,
            "fs_opt": fs_opt,
            "imb_opt": imb_opt,
            "hpo_opt": hpo_opt,
            "fitness_mode": fitness_mode,
            "worker_id": worker_id,
            "combo_label": label,
        })

    fs_tags = {"ma": "MA", "ibbsa": "IBBSA", "bba": "BBA", "bmao_v3": "BMAOV3"}
    imb_tags = {"pmg_sgo": "PMGSGO", "std_sgo": "STDSGO", "optuna_tpe": "OPTUNA"}

    # Worker 1 (12 combos): Stage 1 (4) + Stage 2 (1) + Stage 3 (3) + Stage 4 (4)
    for fs, f_lbl in [("ma", "MA"), ("ibbsa", "IBBSA"), ("bba", "BBA"), ("bmao_v3", "BMAOV3")]:
        _add(f"S1_FS_{fs_tags[fs]}", "1_FS_Only", 1, fs, "none", "none", "proposed", 1, f"FS Only ({f_lbl})")
    _add("S2_HPO_SGO", "2_HPO_Only", 2, "none", "none", "sgo", "proposed", 1, "HPO Only (SGO)")
    for imb, i_lbl in [("pmg_sgo", "PMG-SGO"), ("std_sgo", "SGO"), ("optuna_tpe", "Optuna")]:
        _add(f"S3_IMB_{imb_tags[imb]}", "3_Imb_Only", 3, "none", imb, "none", "proposed", 1, f"Imbalance Only ({i_lbl})")
    for fs, f_lbl in [("ma", "MA"), ("ibbsa", "IBBSA"), ("bba", "BBA"), ("bmao_v3", "BMAOV3")]:
        _add(f"S4_FSHPO_{fs_tags[fs]}_SGO", "4_FS_HPO", 4, fs, "none", "sgo", "proposed", 1, f"FS ({f_lbl}) + HPO (SGO)")

    # Worker 2 (11 combos): Stage 5 part A (FS + PMG-SGO / SGO = 8) + Stage 6 (HPO + Imb = 3)
    for imb, i_lbl in [("pmg_sgo", "PMG-SGO"), ("std_sgo", "SGO")]:
        for fs, f_lbl in [("ma", "MA"), ("ibbsa", "IBBSA"), ("bba", "BBA"), ("bmao_v3", "BMAOV3")]:
            _add(f"S5_FSIMB_{fs_tags[fs]}_{imb_tags[imb]}", "5_FS_Imb", 5, fs, imb, "none", "proposed", 2, f"FS ({f_lbl}) + Imb ({i_lbl})")
    for imb, i_lbl in [("pmg_sgo", "PMG-SGO"), ("std_sgo", "SGO"), ("optuna_tpe", "Optuna")]:
        _add(f"S6_HPOIMB_SGO_{imb_tags[imb]}", "6_HPO_Imb", 6, "none", imb, "sgo", "proposed", 2, f"HPO (SGO) + Imb ({i_lbl})")

    # Worker 3 (10 combos): Stage 5 part B (FS + Optuna = 4) + Stage 7 part A (PMG-SGO x4 FS + SGO x2 FS = 6)
    for fs, f_lbl in [("ma", "MA"), ("ibbsa", "IBBSA"), ("bba", "BBA"), ("bmao_v3", "BMAOV3")]:
        _add(f"S5_FSIMB_{fs_tags[fs]}_OPTUNA", "5_FS_Imb", 5, fs, "optuna_tpe", "none", "proposed", 3, f"FS ({f_lbl}) + Imb (Optuna)")
    for fs, f_lbl in [("ma", "MA"), ("ibbsa", "IBBSA"), ("bba", "BBA"), ("bmao_v3", "BMAOV3")]:
        _add(f"S7_J3_PMGSGO_{fs_tags[fs]}_SGO", "7_Joint3", 7, fs, "pmg_sgo", "sgo", "proposed", 3, f"Joint-3 (PMG-SGO + {f_lbl} + SGO)")
    for fs, f_lbl in [("ma", "MA"), ("ibbsa", "IBBSA")]:
        _add(f"S7_J3_STDSGO_{fs_tags[fs]}_SGO", "7_Joint3", 7, fs, "std_sgo", "sgo", "proposed", 3, f"Joint-3 (SGO + {f_lbl} + SGO)")

    # Worker 4 (9 combos): Stage 7 part B (SGO x2 FS + Optuna x4 FS = 6) + Fitness Ablation (3 new; Proposed reused from W3)
    for fs, f_lbl in [("bba", "BBA"), ("bmao_v3", "BMAOV3")]:
        _add(f"S7_J3_STDSGO_{fs_tags[fs]}_SGO", "7_Joint3", 7, fs, "std_sgo", "sgo", "proposed", 4, f"Joint-3 (SGO + {f_lbl} + SGO)")
    for fs, f_lbl in [("ma", "MA"), ("ibbsa", "IBBSA"), ("bba", "BBA"), ("bmao_v3", "BMAOV3")]:
        _add(f"S7_J3_OPTUNA_{fs_tags[fs]}_SGO", "7_Joint3", 7, fs, "optuna_tpe", "sgo", "proposed", 4, f"Joint-3 (Optuna + {f_lbl} + SGO)")

    for fm, flbl in [("acc_only", "Accuracy Only (w_f=0.01)"), ("ba_only", "BA Only (w_f=0.01)"), ("ap_only", "AP Only (w_f=0.01)")]:
        _add(f"FIT_{fm.upper()}", "8_Fitness_Ablation", 8, "bmao_v3", "pmg_sgo", "sgo", fm, 4, f"Fitness Ablation: {flbl}")

    return combos


ALL_COMBOS: List[Dict[str, Any]] = _build_combo_registry()
COMBO_MAP: Dict[str, Dict[str, Any]] = {c["combo_id"]: c for c in ALL_COMBOS}


def get_worker_combos(worker_id: int) -> List[Dict[str, Any]]:
    return [c for c in ALL_COMBOS if int(c["worker_id"]) == int(worker_id)]


def _compute_fitness_scalar(cv_ap: float, cv_ba: float, cv_acc: float, n_sel: int, n_total: int, fitness_mode: str) -> float:
    feat_ratio = float(n_sel) / float(max(1, n_total))
    if fitness_mode == "proposed":
        return 0.495 * (1.0 - cv_ap) + 0.495 * (1.0 - cv_ba) + WF_PRUNE * feat_ratio
    if fitness_mode == "acc_only":
        return 0.99 * (1.0 - cv_acc) + WF_PRUNE * feat_ratio
    if fitness_mode == "ba_only":
        return 0.99 * (1.0 - cv_ba) + WF_PRUNE * feat_ratio
    if fitness_mode == "ap_only":
        return 0.99 * (1.0 - cv_ap) + WF_PRUNE * feat_ratio
    raise ValueError(f"fitness_mode tidak dikenal: {fitness_mode}")


def _eval_remix_candidate(
    data: Dict[str, Any], clf_name: str, mask: np.ndarray,
    group_id: int, method_slot: int, u_imb: np.ndarray, hp: Dict[str, Any],
    seed: int, fitness_mode: str = "proposed", device_mode: str = "auto",
) -> Tuple[float, float, float, Dict[str, Any]]:
    """Top-level picklable inner 3-fold CV evaluator across all stages and fitness modes."""
    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool):
        mask_bool[0] = True

    X_tr_sub = data["trx"][:, mask_bool]
    y_tr = data["tryy"]
    sel_names = [f for f, m in zip(data["features"], mask_bool) if m]
    reg_info = detect_feature_regime(sel_names, data["name"], X_tr_sub)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_tr), dtype=float)
    oof_preds = np.zeros(len(y_tr), dtype=int)
    last_meta: Dict[str, Any] = {}

    for f_i, (tr_idx, va_idx) in enumerate(skf.split(X_tr_sub, y_tr)):
        X_f_tr, y_f_tr = X_tr_sub[tr_idx], y_tr[tr_idx]
        X_f_va = X_tr_sub[va_idx]
        if int(group_id) < 0:
            X_res, y_res, meta = apply_no_imbalance(X_f_tr, y_f_tr, feature_regime=reg_info["regime"])
        else:
            X_res, y_res, meta = apply_imbalance_method_v5(
                X_f_tr, y_f_tr, group_id=group_id, method_slot=method_slot, u_imb=u_imb,
                cat_idx=reg_info["cat_idx"], num_idx=reg_info["num_idx"],
                seed=seed * 31 + f_i, feature_regime=reg_info["regime"],
            )
        last_meta = meta
        [(p, pred)] = _fit_and_predict_safe(
            clf_name=clf_name, hp=hp, X_res=X_res, y_res=y_res, eval_arrays=[X_f_va],
            pos_weight=meta["pos_weight"], threshold=meta["threshold"], prob_temp=meta["prob_temp"],
            seed=seed + f_i, device_mode=device_mode,
        )
        oof_probs[va_idx] = p
        oof_preds[va_idx] = pred

    try:
        cv_ap = float(average_precision_score(y_tr, oof_probs))
    except Exception:
        cv_ap = float(np.mean(y_tr))
    cv_ba = float(balanced_accuracy_score(y_tr, oof_preds))
    cv_acc = float(accuracy_score(y_tr, oof_preds))
    cv_rec = float(recall_score(y_tr, oof_preds, zero_division=0))

    last_meta = dict(last_meta)
    last_meta["cv_recall"] = cv_rec
    last_meta["cv_accuracy"] = cv_acc

    fit = _compute_fitness_scalar(cv_ap, cv_ba, cv_acc, int(np.sum(mask_bool)), len(data["features"]), fitness_mode)
    return float(fit), float(cv_ap), float(cv_ba), last_meta


def _run_eval_batch(
    parallel_ctx: Any, items: List[Dict[str, Any]], cur_evals: int, max_evals: int,
    data: Dict[str, Any], clf_name: str, seed: int, fitness_mode: str, workers: int, device_mode: str,
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float, float, Dict[str, Any]]]]:
    rem = int(max_evals) - int(cur_evals)
    if rem <= 0:
        return [], []
    if len(items) > rem:
        items = items[:rem]
    if parallel_ctx is not None and workers > 1 and len(items) > 1:
        res = parallel_ctx(
            delayed(_eval_remix_candidate)(
                data, clf_name, it["mask"], it["group_id"], it["method_slot"],
                it["x_imb"], it["hp"], seed, fitness_mode, device_mode,
            )
            for it in items
        )
        return items, res
    res = [
        _eval_remix_candidate(
            data, clf_name, it["mask"], it["group_id"], it["method_slot"],
            it["x_imb"], it["hp"], seed, fitness_mode, device_mode,
        )
        for it in items
    ]
    return items, res


def _sgo_improving(x_cur: np.ndarray, x_gb: np.ndarray, rng: np.random.Generator, c: float = 0.2) -> np.ndarray:
    return np.clip(c * x_cur + rng.random(len(x_cur)) * (x_gb - x_cur), 0.0, 1.0)


def _sgo_acquiring(x_cur: np.ndarray, x_peer: np.ndarray, x_gb: np.ndarray, peer_better: bool, rng: np.random.Generator) -> np.ndarray:
    r1, r2 = rng.random(len(x_cur)), rng.random(len(x_cur))
    if peer_better:
        return np.clip(x_cur + r1 * (x_peer - x_cur) + r2 * (x_gb - x_cur), 0.0, 1.0)
    return np.clip(x_cur + r1 * (x_cur - x_peer) + r2 * (x_gb - x_cur), 0.0, 1.0)


def _decode_flat_method_genes(g_val: float, s_val: float) -> Tuple[int, int]:
    return min(3, max(0, int(np.floor(np.clip(g_val, 0.0, 0.999999) * 4.0)))), (0 if float(s_val) < 0.5 else 1)


def _make_cand(
    group_id: int, method_slot: int, x_fs: np.ndarray, mask: np.ndarray,
    x_imb: np.ndarray, x_hp: np.ndarray, hp: Dict[str, Any],
    fit: float, cv_ap: float, cv_ba: float, meta: Dict[str, Any],
    v_fs: np.ndarray | None = None,
) -> Dict[str, Any]:
    cand: Dict[str, Any] = {
        "group_id": int(group_id),
        "method_slot": int(method_slot),
        "x_fs": np.asarray(x_fs, dtype=float).tolist(),
        "mask": np.asarray(mask, dtype=int).tolist(),
        "x_imb": np.asarray(x_imb, dtype=float).tolist(),
        "x_hp": np.asarray(x_hp, dtype=float).tolist(),
        "hp": hp,
        "fit": float(fit),
        "cv_ap": float(cv_ap),
        "cv_ba": float(cv_ba),
        "meta": meta,
        "pbest_x_fs": np.asarray(x_fs, dtype=float).tolist(),
        "pbest_fit": float(fit),
    }
    if v_fs is not None:
        cand["v_fs"] = np.asarray(v_fs, dtype=float).tolist()
    return cand


# ---------------------------------------------------------------------------
# Engine A: Single-Group (imb_opt == 'none') or Flat SGO N=40 (imb_opt == 'std_sgo')
# ---------------------------------------------------------------------------

def _run_flat_or_noimb_engine(
    data: Dict[str, Any], clf_name: str, fs_opt: str, imb_opt: str, hpo_opt: str, fitness_mode: str,
    max_evals: int, seed: int, workers: int, ckpt_file: Path, device_mode: str,
) -> Dict[str, Any]:
    use_imb = imb_opt == "std_sgo"
    use_hpo = hpo_opt == "sgo"
    pop_size = 40 if use_imb else 20

    p_feats = len(data["features"])
    non_const_mask = np.ptp(data["trx"], axis=0) > 1e-12
    min_feat = min(MIN_FEATURES, max(1, int(np.sum(non_const_mask)) if np.any(non_const_mask) else p_feats))
    rho = compute_leakage_free_prior(data, seed, non_const_mask) if fs_opt == "bmao_v3" else None
    d_hp = len(HP_SPACES[clf_name])
    default_x_hp = encode_default_hp(clf_name)
    default_hp_dict = dict(DEFAULT_HPS[clf_name])
    max_iters_loop = max(2, math.ceil(max(0, max_evals - pop_size) / float(2 * pop_size)) + 2)
    t_wall0 = time.perf_counter()

    resumed = False
    if ckpt_file.exists():
        try:
            st = json.loads(ckpt_file.read_text(encoding="utf-8"))
            rng = np.random.default_rng()
            rng.bit_generator.state = st["rng_state"]
            start_iter = int(st["last_iter"]) + 1
            pop = list(st["pop"])
            fs_archive = list(st["fs_archive"])
            fs_stagn = int(st["fs_stagn"])
            fs_best_fit = float(st["fs_best_fit"])
            n_evals = int(st["n_evals"])
            best_cand = st["best_cand"]
            convergence_trace = list(st["convergence_trace"])
            elapsed_prior = float(st["elapsed_prior"])
            resumed = True
            print(f"    [ckpt-resume] iter={start_iter} evals={n_evals}/{max_evals}")
        except Exception:
            resumed = False

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        if not resumed:
            rng = np.random.default_rng(seed)
            start_iter, fs_archive, fs_stagn, fs_best_fit, n_evals, best_cand = 1, [], 0, math.inf, 0, None
            convergence_trace: List[float] = []
            elapsed_prior = 0.0

            init_items: List[Dict[str, Any]] = []
            hp_lhs = latin_hypercube_block(pop_size, d_hp, rng) if use_hpo else None
            if use_imb:
                # 8 methods x 5 = 40 stratified LHS
                base_m, rem_m = pop_size // 8, pop_size % 8
                fs_cache: List[np.ndarray] = []
                idx_global = 0
                for m_idx in range(8):
                    g_id, s_id = m_idx // 2, m_idx % 2
                    cnt_m = base_m + (1 if m_idx < rem_m else 0)
                    imb_lhs = latin_hypercube_block(cnt_m, MAX_IMB_DIM, rng)
                    for k in range(cnt_m):
                        x_fs, v_fs, mask = fs_init_individual(fs_opt, idx_global, pop_size, p_feats, rng, rho, min_feat, non_const_mask, fs_cache)
                        x_hp = hp_lhs[idx_global].copy() if hp_lhs is not None else default_x_hp.copy()
                        init_items.append({
                            "g_gene": float(rng.uniform(g_id * 0.25 + 0.01, (g_id + 1) * 0.25 - 0.01)),
                            "s_gene": float(rng.uniform(0.02, 0.48) if s_id == 0 else rng.uniform(0.52, 0.98)),
                            "group_id": g_id, "method_slot": s_id,
                            "x_fs": x_fs, "v_fs": v_fs, "mask": mask,
                            "x_imb": imb_lhs[k].copy(), "x_hp": x_hp,
                            "hp": decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict),
                        })
                        idx_global += 1
            else:
                fs_cache = []
                for i in range(pop_size):
                    x_fs, v_fs, mask = fs_init_individual(fs_opt, i, pop_size, p_feats, rng, rho, min_feat, non_const_mask, fs_cache)
                    x_hp = hp_lhs[i].copy() if hp_lhs is not None else default_x_hp.copy()
                    init_items.append({
                        "g_gene": -1.0, "s_gene": -1.0,
                        "group_id": -1, "method_slot": -1,
                        "x_fs": x_fs, "v_fs": v_fs, "mask": mask,
                        "x_imb": np.zeros(1, dtype=float), "x_hp": x_hp,
                        "hp": decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict),
                    })

            init_items, init_res = _run_eval_batch(parallel_ctx, init_items, n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
            pop: List[Dict[str, Any]] = []
            for item, (fit, cv_ap, cv_ba, meta) in zip(init_items, init_res):
                cand = _make_cand(item["group_id"], item["method_slot"], item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])
                cand["g_gene"] = float(item["g_gene"])
                cand["s_gene"] = float(item["s_gene"])
                pop.append(cand)
                if fs_opt == "bmao_v3":
                    fs_archive = fs_update_archive(fs_archive, item["mask"], fit, cv_ap, meta, p_feats)
                n_evals += 1
                if best_cand is None or fit < best_cand["fit"]:
                    best_cand = copy.deepcopy(cand)
            fs_best_fit = float(best_cand["fit"])
            convergence_trace.append(float(best_cand["fit"]))
            atomic_save_json(ckpt_file, {
                "last_iter": 0, "pop": pop, "fs_archive": fs_archive, "fs_stagn": fs_stagn, "fs_best_fit": fs_best_fit,
                "n_evals": n_evals, "best_cand": best_cand, "convergence_trace": convergence_trace,
                "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall0), "rng_state": rng.bit_generator.state,
            })

        for t in range(start_iter, max_iters_loop + 1):
            if n_evals >= max_evals:
                break
            prog = min(1.0, n_evals / max(1, max_evals))
            gb = min(pop, key=lambda c: c["fit"])
            order_p = np.argsort([c["fit"] for c in pop])
            v_gb = np.asarray([gb["g_gene"], gb["s_gene"], *gb["x_imb"]], dtype=float) if use_imb else None
            x_gb_hp = np.asarray(gb["x_hp"], dtype=float)

            # Phase 1
            p1_items: List[Dict[str, Any]] = []
            for i, cur in enumerate(pop):
                if use_imb:
                    assert v_gb is not None
                    v_new = _sgo_improving(np.asarray([cur["g_gene"], cur["s_gene"], *cur["x_imb"]], dtype=float), v_gb, rng, c=0.2)
                    g_id, s_id = _decode_flat_method_genes(v_new[0], v_new[1])
                    g_g, s_g, x_imb = float(v_new[0]), float(v_new[1]), v_new[2:].copy()
                else:
                    g_id, s_id, g_g, s_g, x_imb = -1, -1, -1.0, -1.0, np.zeros(1, dtype=float)
                x_hp = _sgo_improving(np.asarray(cur["x_hp"], dtype=float), x_gb_hp, rng, c=0.2) if use_hpo else default_x_hp.copy()
                hp_dict = decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict)
                x_fs, v_fs, mask = fs_propose_phase1(fs_opt, pop, i, gb, order_p, prog, t, p_feats, rng, rho, min_feat, non_const_mask)
                p1_items.append({
                    "i": i, "g_gene": g_g, "s_gene": s_g, "group_id": g_id, "method_slot": s_id,
                    "x_fs": x_fs, "v_fs": v_fs, "mask": mask, "x_imb": x_imb, "x_hp": x_hp, "hp": hp_dict,
                })

            p1_items, p1_res = _run_eval_batch(parallel_ctx, p1_items, n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
            for item, (fit, cv_ap, cv_ba, meta) in zip(p1_items, p1_res):
                i = item["i"]
                n_evals += 1
                if fs_opt == "bmao_v3":
                    fs_archive = fs_update_archive(fs_archive, item["mask"], fit, cv_ap, meta, p_feats)
                if fit < pop[i]["fit"]:
                    cand = _make_cand(item["group_id"], item["method_slot"], item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])
                    cand["g_gene"], cand["s_gene"] = float(item["g_gene"]), float(item["s_gene"])
                    pop[i] = cand
                    if fit < best_cand["fit"]:
                        best_cand = copy.deepcopy(cand)
            if n_evals >= max_evals:
                convergence_trace.append(float(best_cand["fit"]))
                break

            # Phase 2
            gb = min(pop, key=lambda c: c["fit"])
            order_p = np.argsort([c["fit"] for c in pop])
            slots_p = _plan_stagnation_slots(len(pop), order_p, max(2, len(pop) // 4), fs_stagn, 3) if fs_opt == "bmao_v3" else {"elite": set(), "regen": set(), "repro": set(), "recovery": set()}
            regen_list = sorted(slots_p["regen"])
            v_gb = np.asarray([gb["g_gene"], gb["s_gene"], *gb["x_imb"]], dtype=float) if use_imb else None
            x_gb_hp = np.asarray(gb["x_hp"], dtype=float)

            p2_items: List[Dict[str, Any]] = []
            for i, cur in enumerate(pop):
                peers = [k for k in range(len(pop)) if k != i]
                peer = pop[int(rng.choice(peers))] if peers else cur
                peer_better = peer["fit"] < cur["fit"]
                if use_imb:
                    assert v_gb is not None
                    v_cur = np.asarray([cur["g_gene"], cur["s_gene"], *cur["x_imb"]], dtype=float)
                    v_peer = np.asarray([peer["g_gene"], peer["s_gene"], *peer["x_imb"]], dtype=float)
                    v_new = _sgo_acquiring(v_cur, v_peer, v_gb, peer_better, rng)
                    g_id, s_id = _decode_flat_method_genes(v_new[0], v_new[1])
                    g_g, s_g, x_imb = float(v_new[0]), float(v_new[1]), v_new[2:].copy()
                else:
                    g_id, s_id, g_g, s_g, x_imb = -1, -1, -1.0, -1.0, np.zeros(1, dtype=float)
                x_hp = _sgo_acquiring(np.asarray(cur["x_hp"], dtype=float), np.asarray(peer["x_hp"], dtype=float), x_gb_hp, peer_better, rng) if use_hpo else default_x_hp.copy()
                hp_dict = decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict)
                x_fs, v_fs, mask = fs_propose_phase2(fs_opt, pop, i, peer, gb, order_p, slots_p, regen_list, fs_archive, p_feats, rng, rho, min_feat, non_const_mask)
                p2_items.append({
                    "i": i, "g_gene": g_g, "s_gene": s_g, "group_id": g_id, "method_slot": s_id,
                    "x_fs": x_fs, "v_fs": v_fs, "mask": mask, "x_imb": x_imb, "x_hp": x_hp, "hp": hp_dict,
                })

            p2_items, p2_res = _run_eval_batch(parallel_ctx, p2_items, n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
            for item, (fit, cv_ap, cv_ba, meta) in zip(p2_items, p2_res):
                i = item["i"]
                n_evals += 1
                if fs_opt == "bmao_v3":
                    fs_archive = fs_update_archive(fs_archive, item["mask"], fit, cv_ap, meta, p_feats)
                if fit < pop[i]["fit"]:
                    cand = _make_cand(item["group_id"], item["method_slot"], item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])
                    cand["g_gene"], cand["s_gene"] = float(item["g_gene"]), float(item["s_gene"])
                    pop[i] = cand
                    if fit < best_cand["fit"]:
                        best_cand = copy.deepcopy(cand)

            cur_best = min(c["fit"] for c in pop)
            if regen_list:
                fs_stagn = 0
                fs_best_fit = min(fs_best_fit, cur_best)
            elif cur_best < fs_best_fit - 1e-12:
                fs_stagn = 0
                fs_best_fit = cur_best
            else:
                fs_stagn += 1

            convergence_trace.append(float(best_cand["fit"]))
            atomic_save_json(ckpt_file, {
                "last_iter": int(t), "pop": pop, "fs_archive": fs_archive, "fs_stagn": fs_stagn, "fs_best_fit": fs_best_fit,
                "n_evals": n_evals, "best_cand": best_cand, "convergence_trace": convergence_trace,
                "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall0), "rng_state": rng.bit_generator.state,
            })
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    return {
        "global_champion": best_cand,
        "n_evals": int(n_evals),
        "opt_seconds": float(elapsed_prior + (time.perf_counter() - t_wall0)),
        "convergence_trace": convergence_trace,
        "switch_log": [],
    }


# ---------------------------------------------------------------------------
# Engine B: PMG-SGO Imbalance (4 Paradigm Groups x 5 = 20, True Variable-Dim 2D-6D)
# ---------------------------------------------------------------------------

def _run_pmg_sgo_engine(
    data: Dict[str, Any], clf_name: str, fs_opt: str, hpo_opt: str, fitness_mode: str,
    max_evals: int, t_iter: int, patience_limit: int, seed: int, workers: int, ckpt_file: Path, device_mode: str,
) -> Dict[str, Any]:
    use_hpo = hpo_opt == "sgo"
    n_groups, n_per_group = 4, 5
    p_feats = len(data["features"])
    non_const_mask = np.ptp(data["trx"], axis=0) > 1e-12
    min_feat = min(MIN_FEATURES, max(1, int(np.sum(non_const_mask)) if np.any(non_const_mask) else p_feats))
    rho = compute_leakage_free_prior(data, seed, non_const_mask) if fs_opt == "bmao_v3" else None
    d_hp = len(HP_SPACES[clf_name])
    default_x_hp = encode_default_hp(clf_name)
    default_hp_dict = dict(DEFAULT_HPS[clf_name])
    eff_t_iter = min(t_iter, max(2, (int(max_evals) - 20) // 40))
    t_wall0 = time.perf_counter()

    resumed = False
    if ckpt_file.exists():
        try:
            st = json.loads(ckpt_file.read_text(encoding="utf-8"))
            rng = np.random.default_rng()
            rng.bit_generator.state = st["rng_state"]
            start_iter = int(st["last_iter"]) + 1
            groups = {int(k): v for k, v in st["groups"].items()}
            active_slot = {int(k): int(v) for k, v in st["active_slot"].items()}
            switched = {int(k): bool(v) for k, v in st["switched"].items()}
            patience = {int(k): int(v) for k, v in st["patience"].items()}
            archive_primary = {int(k): v for k, v in st["archive_primary"].items()}
            prev_best = {int(k): float(v) for k, v in st["prev_best"].items()}
            fs_archive = {int(k): list(v) for k, v in st["fs_archive"].items()}
            fs_stagn = {int(k): int(v) for k, v in st["fs_stagn"].items()}
            fs_gbest_fit = {int(k): float(v) for k, v in st["fs_gbest_fit"].items()}
            n_evals = int(st["n_evals"])
            convergence_trace = list(st["convergence_trace"])
            switch_log = list(st["switch_log"])
            elapsed_prior = float(st["elapsed_prior"])
            resumed = True
            print(f"    [ckpt-resume] PMG-SGO iter={start_iter} evals={n_evals}/{max_evals}")
        except Exception:
            resumed = False

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        if not resumed:
            rng = np.random.default_rng(seed)
            start_iter = 1
            active_slot = {g: 0 for g in range(n_groups)}
            switched = {g: False for g in range(n_groups)}
            patience = {g: 0 for g in range(n_groups)}
            archive_primary: Dict[int, Optional[Dict[str, Any]]] = {g: None for g in range(n_groups)}
            fs_archive: Dict[int, List[Dict[str, Any]]] = {g: [] for g in range(n_groups)}
            fs_stagn = {g: 0 for g in range(n_groups)}
            fs_gbest_fit = {g: math.inf for g in range(n_groups)}
            n_evals = 0
            convergence_trace: List[float] = []
            switch_log: List[Dict[str, Any]] = []
            elapsed_prior = 0.0

            init_items: List[Dict[str, Any]] = []
            for g in range(n_groups):
                imb_lhs = latin_hypercube_block(n_per_group, METHOD_DIMS_V5[(g, 0)], rng)
                hp_lhs = latin_hypercube_block(n_per_group, d_hp, rng) if use_hpo else None
                fs_cache: List[np.ndarray] = []
                for i in range(n_per_group):
                    x_fs, v_fs, mask = fs_init_individual(fs_opt, i, n_per_group, p_feats, rng, rho, min_feat, non_const_mask, fs_cache)
                    x_hp = hp_lhs[i].copy() if hp_lhs is not None else default_x_hp.copy()
                    init_items.append({
                        "group_id": g, "method_slot": 0, "x_fs": x_fs, "v_fs": v_fs, "mask": mask,
                        "x_imb": imb_lhs[i].copy(), "x_hp": x_hp, "hp": decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict),
                    })

            init_items, init_res = _run_eval_batch(parallel_ctx, init_items, n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
            groups: Dict[int, List[Dict[str, Any]]] = {g: [] for g in range(n_groups)}
            for item, (fit, cv_ap, cv_ba, meta) in zip(init_items, init_res):
                cand = _make_cand(item["group_id"], item["method_slot"], item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])
                groups[item["group_id"]].append(cand)
                if fs_opt == "bmao_v3":
                    fs_archive[item["group_id"]] = fs_update_archive(fs_archive[item["group_id"]], item["mask"], fit, cv_ap, meta, p_feats)
                n_evals += 1
            prev_best = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}
            fs_gbest_fit = dict(prev_best)
            convergence_trace.append(float(min(prev_best.values())))
            atomic_save_json(ckpt_file, {
                "last_iter": 0, "groups": groups, "active_slot": active_slot, "switched": switched,
                "patience": patience, "archive_primary": archive_primary, "prev_best": prev_best,
                "fs_archive": fs_archive, "fs_stagn": fs_stagn, "fs_gbest_fit": fs_gbest_fit,
                "n_evals": n_evals, "convergence_trace": convergence_trace, "switch_log": switch_log,
                "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall0), "rng_state": rng.bit_generator.state,
            })

        def _get_glob_cand() -> Dict[str, Any]:
            all_c = [c for g in range(n_groups) for c in groups[g]]
            for g in range(n_groups):
                if archive_primary[g] is not None:
                    all_c.append(archive_primary[g])  # type: ignore[arg-type]
            return min(all_c, key=lambda c: c["fit"])

        for t in range(start_iter, max(eff_t_iter + 1, start_iter + 25)):
            if n_evals >= max_evals:
                break
            prog = min(1.0, n_evals / max(1, max_evals))
            gbest_cands = {g: min(groups[g], key=lambda c: c["fit"]) for g in range(n_groups)}

            # Phase 1
            p1_items: List[Dict[str, Any]] = []
            for g in range(n_groups):
                gb = gbest_cands[g]
                order_g = np.argsort([c["fit"] for c in groups[g]])
                x_gb_imb, x_gb_hp = np.asarray(gb["x_imb"], dtype=float), np.asarray(gb["x_hp"], dtype=float)
                for i in range(n_per_group):
                    cur = groups[g][i]
                    x_imb = _sgo_improving(np.asarray(cur["x_imb"], dtype=float), x_gb_imb, rng, c=0.2)
                    x_hp = _sgo_improving(np.asarray(cur["x_hp"], dtype=float), x_gb_hp, rng, c=0.2) if use_hpo else default_x_hp.copy()
                    hp_dict = decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict)
                    x_fs, v_fs, mask = fs_propose_phase1(fs_opt, groups[g], i, gb, order_g, prog, t, p_feats, rng, rho, min_feat, non_const_mask)
                    p1_items.append({
                        "g": g, "i": i, "group_id": g, "method_slot": active_slot[g],
                        "x_fs": x_fs, "v_fs": v_fs, "mask": mask, "x_imb": x_imb, "x_hp": x_hp, "hp": hp_dict,
                    })
            p1_items, p1_res = _run_eval_batch(parallel_ctx, p1_items, n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
            for item, (fit, cv_ap, cv_ba, meta) in zip(p1_items, p1_res):
                g, i = item["g"], item["i"]
                n_evals += 1
                if fs_opt == "bmao_v3":
                    fs_archive[g] = fs_update_archive(fs_archive[g], item["mask"], fit, cv_ap, meta, p_feats)
                if fit < groups[g][i]["fit"]:
                    groups[g][i] = _make_cand(g, active_slot[g], item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])
            if n_evals >= max_evals:
                convergence_trace.append(float(_get_glob_cand()["fit"]))
                break

            # Phase 2
            gbest_cands = {g: min(groups[g], key=lambda c: c["fit"]) for g in range(n_groups)}
            p2_items: List[Dict[str, Any]] = []
            fs_patience = min(patience_limit + 1, 4)
            regen_groups: set[int] = set()
            for g in range(n_groups):
                gb = gbest_cands[g]
                order_g = np.argsort([c["fit"] for c in groups[g]])
                slots_g = _plan_stagnation_slots(n_per_group, order_g, max(1, n_per_group // 3), fs_stagn[g], fs_patience) if fs_opt == "bmao_v3" else {"elite": set(), "regen": set(), "repro": set(), "recovery": set()}
                regen_list = sorted(slots_g["regen"])
                if regen_list:
                    regen_groups.add(g)
                x_gb_imb, x_gb_hp = np.asarray(gb["x_imb"], dtype=float), np.asarray(gb["x_hp"], dtype=float)
                for i in range(n_per_group):
                    cur = groups[g][i]
                    peers = [k for k in range(n_per_group) if k != i]
                    peer = groups[g][int(rng.choice(peers))] if peers else cur
                    peer_better = peer["fit"] < cur["fit"]
                    x_imb = _sgo_acquiring(np.asarray(cur["x_imb"], dtype=float), np.asarray(peer["x_imb"], dtype=float), x_gb_imb, peer_better, rng)
                    x_hp = _sgo_acquiring(np.asarray(cur["x_hp"], dtype=float), np.asarray(peer["x_hp"], dtype=float), x_gb_hp, peer_better, rng) if use_hpo else default_x_hp.copy()
                    hp_dict = decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict)
                    x_fs, v_fs, mask = fs_propose_phase2(fs_opt, groups[g], i, peer, gb, order_g, slots_g, regen_list, fs_archive[g], p_feats, rng, rho, min_feat, non_const_mask)
                    p2_items.append({
                        "g": g, "i": i, "group_id": g, "method_slot": active_slot[g],
                        "x_fs": x_fs, "v_fs": v_fs, "mask": mask, "x_imb": x_imb, "x_hp": x_hp, "hp": hp_dict,
                    })

            p2_items, p2_res = _run_eval_batch(parallel_ctx, p2_items, n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
            for item, (fit, cv_ap, cv_ba, meta) in zip(p2_items, p2_res):
                g, i = item["g"], item["i"]
                n_evals += 1
                if fs_opt == "bmao_v3":
                    fs_archive[g] = fs_update_archive(fs_archive[g], item["mask"], fit, cv_ap, meta, p_feats)
                if fit < groups[g][i]["fit"]:
                    groups[g][i] = _make_cand(g, active_slot[g], item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])

            if fs_opt == "bmao_v3":
                for g in range(n_groups):
                    cur_g_best = min(c["fit"] for c in groups[g])
                    if g in regen_groups:
                        fs_stagn[g] = 0
                        fs_gbest_fit[g] = min(fs_gbest_fit[g], cur_g_best)
                    elif cur_g_best < fs_gbest_fit[g] - 1e-12:
                        fs_stagn[g] = 0
                        fs_gbest_fit[g] = cur_g_best
                    else:
                        fs_stagn[g] += 1

            # Patience-guided switching
            cur_best_fit = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}
            ranked_g = sorted(range(n_groups), key=lambda g: cur_best_fit[g])
            rank_map = {g: rk + 1 for rk, g in enumerate(ranked_g)}
            to_switch: List[int] = []
            for g in range(n_groups):
                if rank_map[g] == 1:
                    patience[g] = 0
                elif (prev_best[g] - cur_best_fit[g]) >= 0.005:
                    pass
                else:
                    patience[g] += 1
                if patience[g] >= patience_limit and (not switched[g]) and (t <= eff_t_iter - patience_limit) and ((int(max_evals) - n_evals) >= n_per_group):
                    to_switch.append(g)

            if to_switch:
                sw_items: List[Dict[str, Any]] = []
                for g in to_switch:
                    best_p = copy.deepcopy(min(groups[g], key=lambda c: c["fit"]))
                    archive_primary[g] = best_p
                    active_slot[g] = 1
                    switched[g] = True
                    patience[g] = 0
                    switch_log.append({
                        "iter": int(t), "group_id": int(g), "group_name": GROUP_NAMES[g],
                        "from_method": GROUP_SPECS_V5[g][0]["name"], "to_method": GROUP_SPECS_V5[g][1]["name"],
                    })
                    imb_lhs = latin_hypercube_block(n_per_group, METHOD_DIMS_V5[(g, 1)], rng)
                    base_x = np.asarray(best_p["x_fs"], dtype=float)
                    base_mask = np.asarray(best_p["mask"], dtype=bool)
                    base_hp = np.asarray(best_p["x_hp"], dtype=float)
                    for i in range(n_per_group):
                        x_fs, v_fs, mask = fs_warm_start_backup(fs_opt, i, base_x, base_mask, p_feats, rng, rho, min_feat, non_const_mask)
                        x_hp = (base_hp.copy() if i == 0 else np.clip(base_hp + rng.normal(0.0, 0.08, size=d_hp), 0.0, 1.0)) if use_hpo else default_x_hp.copy()
                        sw_items.append({
                            "g": g, "i": i, "group_id": g, "method_slot": 1, "x_fs": x_fs, "v_fs": v_fs, "mask": mask,
                            "x_imb": imb_lhs[i].copy(), "x_hp": x_hp, "hp": decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict),
                        })
                sw_items, sw_res = _run_eval_batch(parallel_ctx, sw_items, n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
                for item, (fit, cv_ap, cv_ba, meta) in zip(sw_items, sw_res):
                    g, i = item["g"], item["i"]
                    n_evals += 1
                    groups[g][i] = _make_cand(g, 1, item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])
                    if fs_opt == "bmao_v3":
                        fs_archive[g] = fs_update_archive(fs_archive[g], item["mask"], fit, cv_ap, meta, p_feats)
                cur_best_fit = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}
                if fs_opt == "bmao_v3":
                    for g in to_switch:
                        fs_stagn[g] = 0
                        fs_gbest_fit[g] = cur_best_fit[g]

            prev_best = dict(cur_best_fit)
            convergence_trace.append(float(_get_glob_cand()["fit"]))
            atomic_save_json(ckpt_file, {
                "last_iter": int(t), "groups": groups, "active_slot": active_slot, "switched": switched,
                "patience": patience, "archive_primary": archive_primary, "prev_best": prev_best,
                "fs_archive": fs_archive, "fs_stagn": fs_stagn, "fs_gbest_fit": fs_gbest_fit,
                "n_evals": n_evals, "convergence_trace": convergence_trace, "switch_log": switch_log,
                "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall0), "rng_state": rng.bit_generator.state,
            })
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    group_champions = {}
    for g in range(n_groups):
        active_b = min(groups[g], key=lambda c: c["fit"])
        if archive_primary[g] is not None and archive_primary[g]["fit"] <= active_b["fit"]:  # type: ignore[index]
            group_champions[g] = copy.deepcopy(archive_primary[g])  # type: ignore[arg-type]
        else:
            group_champions[g] = copy.deepcopy(active_b)
    global_champ = copy.deepcopy(min(group_champions.values(), key=lambda c: c["fit"]))

    return {
        "global_champion": global_champ,
        "n_evals": int(n_evals),
        "opt_seconds": float(elapsed_prior + (time.perf_counter() - t_wall0)),
        "convergence_trace": convergence_trace,
        "switch_log": switch_log,
    }


# ---------------------------------------------------------------------------
# Engine C: Optuna TPE (Conditional Var-Dim Imbalance + Pluggable FS + SGO HPO)
# ---------------------------------------------------------------------------

def _imb_dists(mkey: str, g_id: int, s_id: int) -> Dict[str, Any]:
    dists: Dict[str, Any] = {"imb_method_key": CategoricalDistribution(ALL_METHOD_KEYS_V5)}
    for j in range(METHOD_DIMS_V5[(g_id, s_id)]):
        dists[f"m_{mkey}_p{j}"] = FloatDistribution(0.0, 1.0)
    return dists


def _run_optuna_tpe_engine(
    data: Dict[str, Any], clf_name: str, fs_opt: str, hpo_opt: str, fitness_mode: str,
    max_evals: int, seed: int, workers: int, ckpt_file: Path, device_mode: str,
) -> Dict[str, Any]:
    """TPE optimizes conditional variable-dim Imbalance; FS (MA/IBBSA/BBA/BMAO) & SGO HPO co-evolve."""
    use_hpo = hpo_opt == "sgo"
    n_startup, batch_size = min(40, int(max_evals)), 20
    p_feats = len(data["features"])
    non_const_mask = np.ptp(data["trx"], axis=0) > 1e-12
    min_feat = min(MIN_FEATURES, max(1, int(np.sum(non_const_mask)) if np.any(non_const_mask) else p_feats))
    rho = compute_leakage_free_prior(data, seed, non_const_mask) if fs_opt == "bmao_v3" else None
    d_hp = len(HP_SPACES[clf_name])
    default_x_hp = encode_default_hp(clf_name)
    default_hp_dict = dict(DEFAULT_HPS[clf_name])
    t_wall0 = time.perf_counter()

    sampler = TPESampler(seed=int(seed), n_startup_trials=n_startup, multivariate=True, constant_liar=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    resumed = False
    if ckpt_file.exists():
        try:
            st = json.loads(ckpt_file.read_text(encoding="utf-8"))
            rng = np.random.default_rng()
            rng.bit_generator.state = st["rng_state"]
            trial_records = list(st["trial_records"])
            for tr in trial_records:
                mkey = tr["params"]["imb_method_key"]
                g_s, s_s = mkey.split("_")
                study.add_trial(create_trial(
                    params=tr["params"], distributions=_imb_dists(mkey, int(g_s[1:]), int(s_s[1:])),
                    value=float(tr["value"]), state=TrialState.COMPLETE,
                ))
            pop = list(st["pop"])
            fs_archive = list(st["fs_archive"])
            fs_stagn = int(st["fs_stagn"])
            fs_best_fit = float(st["fs_best_fit"])
            n_evals = int(st["n_evals"])
            step_idx = int(st["step_idx"])
            best_cand = st["best_cand"]
            convergence_trace = list(st["convergence_trace"])
            elapsed_prior = float(st["elapsed_prior"])
            resumed = True
            print(f"    [ckpt-resume] Optuna-TPE evals={n_evals}/{max_evals}")
        except Exception:
            resumed = False

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        if not resumed:
            rng = np.random.default_rng(int(seed) * 1009 + 7)
            trial_records, fs_archive, fs_stagn, fs_best_fit, n_evals, step_idx, best_cand = [], [], 0, math.inf, 0, 1, None
            convergence_trace: List[float] = []
            elapsed_prior = 0.0

            base_m, rem_m = n_startup // 8, n_startup % 8
            startup_items: List[Dict[str, Any]] = []
            hp_lhs = latin_hypercube_block(n_startup, d_hp, rng) if use_hpo else None
            fs_cache: List[np.ndarray] = []
            idx_s = 0
            for m_idx in range(8):
                g_id, s_id = m_idx // 2, m_idx % 2
                mkey = f"g{g_id}_s{s_id}"
                d_m = METHOD_DIMS_V5[(g_id, s_id)]
                cnt_m = base_m + (1 if m_idx < rem_m else 0)
                imb_lhs = latin_hypercube_block(cnt_m, d_m, rng)
                for k in range(cnt_m):
                    x_fs, v_fs, mask = fs_init_individual(fs_opt, idx_s, n_startup, p_feats, rng, rho, min_feat, non_const_mask, fs_cache)
                    x_hp = hp_lhs[idx_s].copy() if hp_lhs is not None else default_x_hp.copy()
                    x_imb = imb_lhs[k].copy()
                    params = {"imb_method_key": mkey, **{f"m_{mkey}_p{j}": float(x_imb[j]) for j in range(d_m)}}
                    startup_items.append({
                        "pop_idx": idx_s % batch_size, "group_id": g_id, "method_slot": s_id, "mkey": mkey,
                        "x_fs": x_fs, "v_fs": v_fs, "mask": mask, "x_imb": x_imb, "x_hp": x_hp,
                        "hp": decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict), "params": params,
                    })
                    idx_s += 1

            startup_items, st_res = _run_eval_batch(parallel_ctx, startup_items, n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
            pop_slots: Dict[int, Dict[str, Any]] = {}
            for item, (fit, cv_ap, cv_ba, meta) in zip(startup_items, st_res):
                study.add_trial(create_trial(
                    params=item["params"], distributions=_imb_dists(item["mkey"], item["group_id"], item["method_slot"]),
                    value=float(fit), state=TrialState.COMPLETE,
                ))
                trial_records.append({"params": dict(item["params"]), "value": float(fit)})
                n_evals += 1
                if fs_opt == "bmao_v3":
                    fs_archive = fs_update_archive(fs_archive, item["mask"], fit, cv_ap, meta, p_feats)
                cand = _make_cand(item["group_id"], item["method_slot"], item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])
                pi = int(item["pop_idx"])
                if pi not in pop_slots or fit < pop_slots[pi]["fit"]:
                    pop_slots[pi] = copy.deepcopy(cand)
                if best_cand is None or fit < best_cand["fit"]:
                    best_cand = copy.deepcopy(cand)

            pop = [pop_slots[k] for k in sorted(pop_slots.keys())]
            fs_best_fit = float(best_cand["fit"])
            convergence_trace.append(float(best_cand["fit"]))
            atomic_save_json(ckpt_file, {
                "trial_records": trial_records, "pop": pop, "fs_archive": fs_archive, "fs_stagn": fs_stagn, "fs_best_fit": fs_best_fit,
                "n_evals": n_evals, "step_idx": step_idx, "best_cand": best_cand, "convergence_trace": convergence_trace,
                "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall0), "rng_state": rng.bit_generator.state,
            })

        while n_evals < max_evals:
            cur_bs = min(batch_size, int(max_evals) - int(n_evals))
            prog = min(1.0, n_evals / max(1, max_evals))
            phase2 = (step_idx % 2 == 0)
            gb = min(pop, key=lambda c: c["fit"])
            order_p = np.argsort([c["fit"] for c in pop])
            slots_p = _plan_stagnation_slots(len(pop), order_p, max(2, len(pop) // 4), fs_stagn, 3) if (phase2 and fs_opt == "bmao_v3") else {"elite": set(), "regen": set(), "repro": set(), "recovery": set()}
            regen_list = sorted(slots_p["regen"])
            x_gb_hp = np.asarray(gb["x_hp"], dtype=float)

            asked: List[Tuple[optuna.Trial, Dict[str, Any]]] = []
            for b_i in range(cur_bs):
                i = b_i % len(pop)
                cur = pop[i]
                trial = study.ask()
                mkey = trial.suggest_categorical("imb_method_key", ALL_METHOD_KEYS_V5)
                g_s, s_s = mkey.split("_")
                g_id, s_id = int(g_s[1:]), int(s_s[1:])
                x_imb = np.asarray([trial.suggest_float(f"m_{mkey}_p{j}", 0.0, 1.0) for j in range(METHOD_DIMS_V5[(g_id, s_id)])], dtype=float)

                if phase2:
                    peers = [k for k in range(len(pop)) if k != i]
                    peer = pop[int(rng.choice(peers))] if peers else cur
                    peer_better = peer["fit"] < cur["fit"]
                    x_hp = _sgo_acquiring(np.asarray(cur["x_hp"], dtype=float), np.asarray(peer["x_hp"], dtype=float), x_gb_hp, peer_better, rng) if use_hpo else default_x_hp.copy()
                    x_fs, v_fs, mask = fs_propose_phase2(fs_opt, pop, i, peer, gb, order_p, slots_p, regen_list, fs_archive, p_feats, rng, rho, min_feat, non_const_mask)
                else:
                    x_hp = _sgo_improving(np.asarray(cur["x_hp"], dtype=float), x_gb_hp, rng, c=0.2) if use_hpo else default_x_hp.copy()
                    x_fs, v_fs, mask = fs_propose_phase1(fs_opt, pop, i, gb, order_p, prog, max(1, step_idx // 2), p_feats, rng, rho, min_feat, non_const_mask)

                asked.append((trial, {
                    "pop_idx": i, "group_id": g_id, "method_slot": s_id, "mkey": mkey,
                    "x_fs": x_fs, "v_fs": v_fs, "mask": mask, "x_imb": x_imb,
                    "x_hp": x_hp, "hp": decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict),
                }))

            b_items, b_res = _run_eval_batch(parallel_ctx, [x[1] for x in asked], n_evals, max_evals, data, clf_name, seed, fitness_mode, workers, device_mode)
            for (trial, _), item, (fit, cv_ap, cv_ba, meta) in zip(asked, b_items, b_res):
                study.tell(trial, float(fit))
                tr_p = {"imb_method_key": item["mkey"], **{f"m_{item['mkey']}_p{j}": float(item["x_imb"][j]) for j in range(len(item["x_imb"]))}}
                trial_records.append({"params": tr_p, "value": float(fit)})
                n_evals += 1
                if fs_opt == "bmao_v3":
                    fs_archive = fs_update_archive(fs_archive, item["mask"], fit, cv_ap, meta, p_feats)
                pi = int(item["pop_idx"])
                if fit < pop[pi]["fit"]:
                    pop[pi] = _make_cand(item["group_id"], item["method_slot"], item["x_fs"], item["mask"], item["x_imb"], item["x_hp"], item["hp"], fit, cv_ap, cv_ba, meta, v_fs=item["v_fs"])
                    if fit < best_cand["fit"]:
                        best_cand = copy.deepcopy(pop[pi])

            if phase2:
                cur_best = min(c["fit"] for c in pop)
                if regen_list:
                    fs_stagn = 0
                    fs_best_fit = min(fs_best_fit, cur_best)
                elif cur_best < fs_best_fit - 1e-12:
                    fs_stagn = 0
                    fs_best_fit = cur_best
                else:
                    fs_stagn += 1

            step_idx += 1
            convergence_trace.append(float(best_cand["fit"]))
            atomic_save_json(ckpt_file, {
                "trial_records": trial_records, "pop": pop, "fs_archive": fs_archive, "fs_stagn": fs_stagn, "fs_best_fit": fs_best_fit,
                "n_evals": n_evals, "step_idx": step_idx, "best_cand": best_cand, "convergence_trace": convergence_trace,
                "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall0), "rng_state": rng.bit_generator.state,
            })
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    return {
        "global_champion": best_cand,
        "n_evals": int(n_evals),
        "opt_seconds": float(elapsed_prior + (time.perf_counter() - t_wall0)),
        "convergence_trace": convergence_trace,
        "switch_log": [],
    }


# ---------------------------------------------------------------------------
# Final Hold-Out Evaluation & Worker Batch Orchestrator
# ---------------------------------------------------------------------------

def _evaluate_remix_final(
    data: Dict[str, Any], clf_name: str, cand: Dict[str, Any], seed: int, device_mode: str = "auto"
) -> Dict[str, Any]:
    mask_bool = np.asarray(cand["mask"], dtype=bool)
    if not np.any(mask_bool):
        mask_bool[0] = True
    X_tr_sub, y_tr = data["trx"][:, mask_bool], data["tryy"]
    X_va_sub, y_va = data["vax"][:, mask_bool], data["vay"]
    X_te_sub, y_te = data["fte"][:, mask_bool], data["yte"]
    sel_names = [f for f, m in zip(data["features"], mask_bool) if m]
    reg_info = detect_feature_regime(sel_names, data["name"], X_tr_sub)
    gid, sid = int(cand["group_id"]), int(cand["method_slot"])

    t0 = time.perf_counter()
    if gid < 0:
        X_res, y_res, meta = apply_no_imbalance(X_tr_sub, y_tr, feature_regime=reg_info["regime"])
    else:
        X_res, y_res, meta = apply_imbalance_method_v5(
            X_tr_sub, y_tr, group_id=gid, method_slot=sid, u_imb=cand["x_imb"],
            cat_idx=reg_info["cat_idx"], num_idx=reg_info["num_idx"], seed=seed, feature_regime=reg_info["regime"],
        )
    [(va_prob, va_pred), (te_prob, te_pred)] = _fit_and_predict_safe(
        clf_name=clf_name, hp=cand["hp"], X_res=X_res, y_res=y_res, eval_arrays=[X_va_sub, X_te_sub],
        pos_weight=meta["pos_weight"], threshold=meta["threshold"], prob_temp=meta["prob_temp"],
        seed=seed, device_mode=device_mode,
    )
    fit_seconds = time.perf_counter() - t0

    n_total = len(data["features"])
    n_sel = int(np.sum(mask_bool))
    out: Dict[str, Any] = {
        "n_features_total": int(n_total),
        "n_selected": int(n_sel),
        "feature_reduction_ratio": float(1.0 - n_sel / float(n_total)),
        "fit_seconds": float(fit_seconds),
        "selected_features": json.dumps(sel_names),
        "best_hp": json.dumps(cand["hp"]),
        "imb_group": str(meta["group_name"]),
        "imb_method": str(meta["method_name"]),
        "imb_method_dim": int(meta.get("method_dim", 0)),
    }
    out.update(compute_metrics(y_va, va_prob, va_pred, "val"))
    out.update(compute_metrics(y_te, te_prob, te_pred, "test"))
    return out


def _normalize_remix_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in ("combo_id", "dataset", "classifier"):
        if col in out.columns:
            out[col] = out[col].astype(str)
    if "seed" in out.columns:
        out["seed"] = pd.to_numeric(out["seed"], errors="coerce").fillna(-1).astype(int)
    return out


def _upsert_remix_rows(csv_path: Path, new_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    existing = _normalize_remix_df(load_existing_df(csv_path))
    new_df = _normalize_remix_df(pd.DataFrame(new_rows))
    combined = new_df if existing.empty else pd.concat([existing, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=REMIX_KEY_COLS, keep="last").reset_index(drop=True)
    atomic_save_df(combined, csv_path)
    return combined


def run_worker_batch(
    worker_id: int,
    root_dir: str | Path = ".",
    data_dir: Optional[str | Path] = None,
    workers: Optional[int] = None,
    datasets: Sequence[str] = DATASETS10_ORDERED,
    classifiers: Sequence[str] = CLASSIFIERS6,
    seeds: Sequence[int] = SEEDS_NEW,
    combo_ids: Optional[Sequence[str]] = None,
    device_mode: str = "auto",
    max_evals_override: Optional[int] = None,
) -> pd.DataFrame:
    """Run all assigned Remixing Metaheuristic combinations for Worker 1..4 with full checkpoint/resume."""
    root = Path(root_dir)
    d_dir = Path(data_dir) if data_dir is not None else (root / "data")
    register_schemas_from_data_dir(d_dir)

    combos = [COMBO_MAP[cid] for cid in combo_ids] if combo_ids is not None else get_worker_combos(worker_id)
    out_csv = root / "results" / f"worker_0{int(worker_id)}_results.csv"
    ckpt_dir = root / "checkpoints" / f"worker_{int(worker_id)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df_cur = _normalize_remix_df(load_existing_df(out_csv))
    done = (
        set(tuple(r) for r in df_cur[REMIX_KEY_COLS].itertuples(index=False, name=None))
        if (not df_cur.empty and all(c in df_cur.columns for c in REMIX_KEY_COLS))
        else set()
    )

    total = len(combos) * len(datasets) * len(classifiers) * len(seeds)
    rem_start = sum(
        1 for cb in combos for ds in datasets for cl in classifiers for sd in seeds
        if (cb["combo_id"], ds, cl, int(sd)) not in done
    )
    print(f"[Worker {worker_id}] Combos={len(combos)} | Total={total} | Done={total - rem_start} | Remaining={rem_start}", flush=True)

    idx = 0
    run_times: List[float] = []
    data_cache: Dict[str, Dict[str, Any]] = {}

    for cb in combos:
        cid = cb["combo_id"]
        for ds_name in datasets:
            if ds_name not in data_cache:
                data_cache[ds_name] = load_dataset(ds_name, data_dir=d_dir)
            data = data_cache[ds_name]
            size_tag, reg_evals, reg_t, reg_p, _ = regime_params(ds_name)
            eff_evals = int(max_evals_override) if max_evals_override is not None else reg_evals
            bal_grp = "balance" if ds_name in BALANCE_GROUP10 else "imbalance"
            feat_grp = "high_6 (>=15F)" if ds_name in FEAT_HIGH6_DATASETS10 else "low_4 (<=13F)"

            for clf_name in classifiers:
                eff_w = resolve_workers(workers, clf_name, data, device_mode=device_mode)
                for sd in seeds:
                    idx += 1
                    key = (cid, ds_name, clf_name, int(sd))
                    if key in done:
                        print(f"[W{worker_id} {idx:4d}/{total}] SKIP (done): {cid} | {ds_name:10s} | {clf_name:5s} | s={sd}")
                        continue

                    print(f"[W{worker_id} {idx:4d}/{total}] RUN  : {cid} ({cb['combo_label']}) | {ds_name:10s} | {clf_name:5s} | s={sd} | evals={eff_evals}", flush=True)
                    ckpt_p = ckpt_dir / f"{cid}_{ds_name}_{clf_name}_s{sd}.json"
                    if cb["imb_opt"] == "pmg_sgo":
                        res = _run_pmg_sgo_engine(
                            data, clf_name, cb["fs_opt"], cb["hpo_opt"], cb["fitness_mode"],
                            eff_evals, reg_t, reg_p, int(sd), eff_w, ckpt_p, device_mode,
                        )
                    elif cb["imb_opt"] == "optuna_tpe":
                        res = _run_optuna_tpe_engine(
                            data, clf_name, cb["fs_opt"], cb["hpo_opt"], cb["fitness_mode"],
                            eff_evals, int(sd), eff_w, ckpt_p, device_mode,
                        )
                    else:
                        res = _run_flat_or_noimb_engine(
                            data, clf_name, cb["fs_opt"], cb["imb_opt"], cb["hpo_opt"], cb["fitness_mode"],
                            eff_evals, int(sd), eff_w, ckpt_p, device_mode,
                        )

                    row = _evaluate_remix_final(data, clf_name, res["global_champion"], int(sd), device_mode=device_mode)
                    row.update({
                        "combo_id": cid,
                        "combo_label": cb["combo_label"],
                        "stage": cb["stage"],
                        "stage_num": int(cb["stage_num"]),
                        "fs_opt": cb["fs_opt"],
                        "imb_opt": cb["imb_opt"],
                        "hpo_opt": cb["hpo_opt"],
                        "fitness_mode": cb["fitness_mode"],
                        "worker_id": int(worker_id),
                        "dataset": ds_name,
                        "dataset_size_group": size_tag,
                        "dataset_balance_group": bal_grp,
                        "dataset_feat_group_6_4": feat_grp,
                        "classifier": clf_name,
                        "seed": int(sd),
                        "n_evals": int(res["n_evals"]),
                        "best_fit": float(res["global_champion"]["fit"]),
                        "opt_seconds": float(res["opt_seconds"]),
                        "n_switches": int(len(res["switch_log"])),
                    })
                    _upsert_remix_rows(out_csv, [row])
                    if ckpt_p.exists():
                        ckpt_p.unlink()
                    done.add(key)

                    run_times.append(float(row["opt_seconds"]))
                    print(
                        f"    DONE -> AP={row['test_average_precision']*100:.2f}% BA={row['test_balanced_accuracy']*100:.2f}% "
                        f"Rec+={row['test_recall']*100:.2f}% Rec-={row['test_specificity']*100:.2f}% F1={row['test_f1']*100:.2f}% "
                        f"| CM=[TP:{row['test_tp']} FP:{row['test_fp']} FN:{row['test_fn']} TN:{row['test_tn']}] "
                        f"| {row['opt_seconds']:.1f}s (avg={np.mean(run_times):.1f}s)",
                        flush=True,
                    )

    return _normalize_remix_df(load_existing_df(out_csv))
