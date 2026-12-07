"""Extra Experiment: BMAOv3 (FS) + PMG-SGO (Imbalance) + PMG-SGO (Classifier+HPO: 6 Groups x 5 = 30 Agents)."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .datasets_and_models import (
    BALANCE_GROUP10,
    CLASSIFIERS6,
    DATASETS10_ORDERED,
    FEAT_HIGH6_DATASETS10,
    FEAT_LOW4_DATASETS10,
    HP_SPACES,
    SEEDS_NEW,
    SMALL_DATASETS10,
    atomic_save_df,
    atomic_save_json,
    decode_hp,
    latin_hypercube_block,
    load_dataset,
    load_existing_df,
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
)
from .imbalance_space import MAX_IMB_DIM, METHOD_DIMS_V5, register_schemas_from_data_dir
from .remix_engine import _eval_remix_candidate, _evaluate_remix_final, _sgo_acquiring, _sgo_improving

EXTRA_KEY_COLS: List[str] = ["dataset", "seed"]


def _extra_regime_params(ds_name: str) -> Tuple[str, int, int, int]:
    """Return (size_tag, max_evals, t_iter, patience_limit) for 6x5=30 active agents."""
    if ds_name in SMALL_DATASETS10:
        return ("small_300eval", 300, 5, 2)
    return ("large_600eval", 600, 10, 3)


def _eval_extra_batch(
    parallel_ctx: Any, items: List[Dict[str, Any]], cur_evals: int, max_evals: int,
    data: Dict[str, Any], seed: int, workers: int, device_mode: str,
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float, float, Dict[str, Any]]]]:
    rem = int(max_evals) - int(cur_evals)
    if rem <= 0:
        return [], []
    if len(items) > rem:
        items = items[:rem]
    if parallel_ctx is not None and workers > 1 and len(items) > 1:
        res = parallel_ctx(
            delayed(_eval_remix_candidate)(
                data, it["clf_name"], it["mask"], it["group_id"], it["method_slot"],
                it["x_imb"], it["hp"], seed, "proposed", device_mode,
            )
            for it in items
        )
        return items, res
    res = [
        _eval_remix_candidate(
            data, it["clf_name"], it["mask"], it["group_id"], it["method_slot"],
            it["x_imb"], it["hp"], seed, "proposed", device_mode,
        )
        for it in items
    ]
    return items, res


def _run_extra_cell(
    data: Dict[str, Any], max_evals: int, t_iter: int, patience_limit: int,
    seed: int, workers: int, ckpt_file: Path, device_mode: str,
) -> Dict[str, Any]:
    """6 Classifier Groups x 5 Agents = 30/iter: each group runs BMAOv3 + PMG-SGO Imbalance + SGO HPO."""
    clfs = list(CLASSIFIERS6)
    n_clf_groups = len(clfs)
    n_per_clf = 5
    p_feats = len(data["features"])
    non_const_mask = np.ptp(data["trx"], axis=0) > 1e-12
    min_feat = min(MIN_FEATURES, max(1, int(np.sum(non_const_mask)) if np.any(non_const_mask) else p_feats))
    rho = compute_leakage_free_prior(data, seed, non_const_mask)
    t_wall0 = time.perf_counter()

    resumed = False
    if ckpt_file.exists():
        try:
            st = json.loads(ckpt_file.read_text(encoding="utf-8"))
            rng = np.random.default_rng()
            rng.bit_generator.state = st["rng_state"]
            start_iter = int(st["last_iter"]) + 1
            clf_pops = {int(c): list(v) for c, v in st["clf_pops"].items()}
            imb_slot = {int(c): {int(g): int(s) for g, s in gv.items()} for c, gv in st["imb_slot"].items()}
            imb_sw = {int(c): {int(g): bool(s) for g, s in gv.items()} for c, gv in st["imb_sw"].items()}
            imb_pat = {int(c): {int(g): int(s) for g, s in gv.items()} for c, gv in st["imb_pat"].items()}
            imb_prev = {int(c): {int(g): float(s) for g, s in gv.items()} for c, gv in st["imb_prev"].items()}
            imb_arch = {int(c): {int(g): v for g, v in gv.items()} for c, gv in st["imb_arch"].items()}
            fs_archive = {int(c): list(v) for c, v in st["fs_archive"].items()}
            fs_stagn = {int(c): int(v) for c, v in st["fs_stagn"].items()}
            fs_best = {int(c): float(v) for c, v in st["fs_best"].items()}
            n_evals = int(st["n_evals"])
            elapsed_prior = float(st["elapsed_prior"])
            resumed = True
            print(f"    [ckpt-resume] EXTRA {data['name']} s={seed} iter={start_iter} ({n_evals}/{max_evals})")
        except Exception:
            resumed = False

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        if not resumed:
            rng = np.random.default_rng(seed)
            start_iter, n_evals, elapsed_prior = 1, 0, 0.0
            imb_slot = {c: {g: 0 for g in range(4)} for c in range(n_clf_groups)}
            imb_sw = {c: {g: False for g in range(4)} for c in range(n_clf_groups)}
            imb_pat = {c: {g: 0 for g in range(4)} for c in range(n_clf_groups)}
            imb_prev = {c: {g: math.inf for g in range(4)} for c in range(n_clf_groups)}
            imb_arch: Dict[int, Dict[int, Optional[Dict[str, Any]]]] = {c: {g: None for g in range(4)} for c in range(n_clf_groups)}
            fs_archive: Dict[int, List[Dict[str, Any]]] = {c: [] for c in range(n_clf_groups)}
            fs_stagn = {c: 0 for c in range(n_clf_groups)}
            fs_best = {c: math.inf for c in range(n_clf_groups)}

            init_items: List[Dict[str, Any]] = []
            for c_idx, clf_name in enumerate(clfs):
                d_hp = len(HP_SPACES[clf_name])
                hp_lhs = latin_hypercube_block(n_per_clf, d_hp, rng)
                imb_lhs = latin_hypercube_block(n_per_clf, MAX_IMB_DIM, rng)
                for i in range(n_per_clf):
                    gid = i if i < 4 else int(rng.integers(0, 4))
                    x_fs, v_fs, mask = fs_init_individual("bmao_v3", i, n_per_clf, p_feats, rng, rho, min_feat, non_const_mask)
                    init_items.append({
                        "c_idx": c_idx, "i": i, "clf_name": clf_name,
                        "group_id": gid, "method_slot": 0,
                        "x_fs": x_fs, "v_fs": v_fs, "mask": mask,
                        "x_imb": imb_lhs[i].copy(), "x_hp": hp_lhs[i].copy(),
                        "hp": decode_hp(clf_name, hp_lhs[i]),
                    })

            init_items, init_res = _eval_extra_batch(parallel_ctx, init_items, n_evals, max_evals, data, seed, workers, device_mode)
            clf_pops: Dict[int, List[Dict[str, Any]]] = {c: [] for c in range(n_clf_groups)}
            for it, (fit, cv_ap, cv_ba, meta) in zip(init_items, init_res):
                c_idx = int(it["c_idx"])
                cand = {
                    "c_idx": c_idx, "clf_name": it["clf_name"],
                    "group_id": int(it["group_id"]), "method_slot": int(it["method_slot"]),
                    "x_fs": np.asarray(it["x_fs"], dtype=float).tolist(),
                    "v_fs": np.asarray(it["v_fs"], dtype=float).tolist(),
                    "mask": np.asarray(it["mask"], dtype=int).tolist(),
                    "pbest_x_fs": np.asarray(it["x_fs"], dtype=float).tolist(),
                    "x_imb": np.asarray(it["x_imb"], dtype=float).tolist(),
                    "x_hp": np.asarray(it["x_hp"], dtype=float).tolist(),
                    "hp": it["hp"], "fit": float(fit), "cv_ap": float(cv_ap), "cv_ba": float(cv_ba), "meta": meta,
                }
                clf_pops[c_idx].append(cand)
                fs_archive[c_idx] = fs_update_archive(fs_archive[c_idx], it["mask"], fit, cv_ap, meta, p_feats)
                g_cur = int(cand["group_id"])
                if fit < imb_prev[c_idx][g_cur]:
                    imb_prev[c_idx][g_cur] = float(fit)
                n_evals += 1
            for c_idx in range(n_clf_groups):
                fs_best[c_idx] = min(ca["fit"] for ca in clf_pops[c_idx])
            atomic_save_json(ckpt_file, {
                "last_iter": 0, "clf_pops": clf_pops, "imb_slot": imb_slot, "imb_sw": imb_sw, "imb_pat": imb_pat,
                "imb_prev": imb_prev, "imb_arch": imb_arch, "fs_archive": fs_archive, "fs_stagn": fs_stagn,
                "fs_best": fs_best, "n_evals": n_evals, "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall0),
                "rng_state": rng.bit_generator.state,
            })

        eff_t_iter = max(2, math.ceil(max(0, max_evals - 30) / 60.0) + 2)
        for t in range(start_iter, max(eff_t_iter + 1, start_iter + 1)):
            if n_evals >= max_evals:
                break
            prog = min(1.0, n_evals / max(1, max_evals))

            # Phase 1 across all 6 classifier groups (30 agents)
            p1_items: List[Dict[str, Any]] = []
            for c_idx, clf_name in enumerate(clfs):
                pop = clf_pops[c_idx]
                gb = min(pop, key=lambda ca: ca["fit"])
                order_p = np.argsort([ca["fit"] for ca in pop])
                x_gb_imb, x_gb_hp = np.asarray(gb["x_imb"], dtype=float), np.asarray(gb["x_hp"], dtype=float)
                for i, cur in enumerate(pop):
                    gid = int(cur["group_id"]) if int(cur["group_id"]) >= 0 else 0
                    sid = imb_slot[c_idx][gid]
                    x_imb = _sgo_improving(np.asarray(cur["x_imb"], dtype=float), x_gb_imb, rng, c=0.2)
                    x_hp = _sgo_improving(np.asarray(cur["x_hp"], dtype=float), x_gb_hp, rng, c=0.2)
                    x_fs, v_fs, mask = fs_propose_phase1("bmao_v3", pop, i, gb, order_p, prog, t, p_feats, rng, rho, min_feat, non_const_mask)
                    p1_items.append({
                        "c_idx": c_idx, "i": i, "clf_name": clf_name, "group_id": gid, "method_slot": sid,
                        "x_fs": x_fs, "v_fs": v_fs, "mask": mask, "x_imb": x_imb, "x_hp": x_hp, "hp": decode_hp(clf_name, x_hp),
                    })
            p1_items, p1_res = _eval_extra_batch(parallel_ctx, p1_items, n_evals, max_evals, data, seed, workers, device_mode)
            for it, (fit, cv_ap, cv_ba, meta) in zip(p1_items, p1_res):
                c_idx, i = int(it["c_idx"]), int(it["i"])
                n_evals += 1
                fs_archive[c_idx] = fs_update_archive(fs_archive[c_idx], it["mask"], fit, cv_ap, meta, p_feats)
                if fit < clf_pops[c_idx][i]["fit"]:
                    clf_pops[c_idx][i] = {
                        "c_idx": c_idx, "clf_name": it["clf_name"], "group_id": it["group_id"], "method_slot": it["method_slot"],
                        "x_fs": np.asarray(it["x_fs"], dtype=float).tolist(), "v_fs": np.asarray(it["v_fs"], dtype=float).tolist(),
                        "mask": np.asarray(it["mask"], dtype=int).tolist(), "pbest_x_fs": np.asarray(it["x_fs"], dtype=float).tolist(),
                        "x_imb": np.asarray(it["x_imb"], dtype=float).tolist(), "x_hp": np.asarray(it["x_hp"], dtype=float).tolist(),
                        "hp": it["hp"], "fit": float(fit), "cv_ap": float(cv_ap), "cv_ba": float(cv_ba), "meta": meta,
                    }
            if n_evals >= max_evals:
                break

            # Phase 2 across all 6 classifier groups (30 agents)
            p2_items: List[Dict[str, Any]] = []
            regen_clfs: set[int] = set()
            for c_idx, clf_name in enumerate(clfs):
                pop = clf_pops[c_idx]
                gb = min(pop, key=lambda ca: ca["fit"])
                order_p = np.argsort([ca["fit"] for ca in pop])
                slots_p = _plan_stagnation_slots(n_per_clf, order_p, max(1, n_per_clf // 3), fs_stagn[c_idx], min(patience_limit + 1, 4))
                regen_list = sorted(slots_p["regen"])
                if regen_list:
                    regen_clfs.add(c_idx)
                x_gb_imb, x_gb_hp = np.asarray(gb["x_imb"], dtype=float), np.asarray(gb["x_hp"], dtype=float)
                for i, cur in enumerate(pop):
                    peers = [k for k in range(n_per_clf) if k != i]
                    peer = pop[int(rng.choice(peers))]
                    peer_better = peer["fit"] < cur["fit"]
                    gid = int(gb["group_id"]) if (rng.random() < 0.35) else int(cur["group_id"])
                    sid = imb_slot[c_idx][gid]
                    x_imb = _sgo_acquiring(np.asarray(cur["x_imb"], dtype=float), np.asarray(peer["x_imb"], dtype=float), x_gb_imb, peer_better, rng)
                    x_hp = _sgo_acquiring(np.asarray(cur["x_hp"], dtype=float), np.asarray(peer["x_hp"], dtype=float), x_gb_hp, peer_better, rng)
                    x_fs, v_fs, mask = fs_propose_phase2("bmao_v3", pop, i, peer, gb, order_p, slots_p, regen_list, fs_archive[c_idx], p_feats, rng, rho, min_feat, non_const_mask)
                    p2_items.append({
                        "c_idx": c_idx, "i": i, "clf_name": clf_name, "group_id": gid, "method_slot": sid,
                        "x_fs": x_fs, "v_fs": v_fs, "mask": mask, "x_imb": x_imb, "x_hp": x_hp, "hp": decode_hp(clf_name, x_hp),
                    })
            p2_items, p2_res = _eval_extra_batch(parallel_ctx, p2_items, n_evals, max_evals, data, seed, workers, device_mode)
            for it, (fit, cv_ap, cv_ba, meta) in zip(p2_items, p2_res):
                c_idx, i = int(it["c_idx"]), int(it["i"])
                n_evals += 1
                fs_archive[c_idx] = fs_update_archive(fs_archive[c_idx], it["mask"], fit, cv_ap, meta, p_feats)
                if fit < clf_pops[c_idx][i]["fit"]:
                    clf_pops[c_idx][i] = {
                        "c_idx": c_idx, "clf_name": it["clf_name"], "group_id": it["group_id"], "method_slot": it["method_slot"],
                        "x_fs": np.asarray(it["x_fs"], dtype=float).tolist(), "v_fs": np.asarray(it["v_fs"], dtype=float).tolist(),
                        "mask": np.asarray(it["mask"], dtype=int).tolist(), "pbest_x_fs": np.asarray(it["x_fs"], dtype=float).tolist(),
                        "x_imb": np.asarray(it["x_imb"], dtype=float).tolist(), "x_hp": np.asarray(it["x_hp"], dtype=float).tolist(),
                        "hp": it["hp"], "fit": float(fit), "cv_ap": float(cv_ap), "cv_ba": float(cv_ba), "meta": meta,
                    }

            # Update FS stagnation + per-classifier-group Imbalance patience switching
            for c_idx in range(n_clf_groups):
                cur_c_best = min(ca["fit"] for ca in clf_pops[c_idx])
                if c_idx in regen_clfs:
                    fs_stagn[c_idx] = 0
                    fs_best[c_idx] = min(fs_best[c_idx], cur_c_best)
                elif cur_c_best < fs_best[c_idx] - 1e-12:
                    fs_stagn[c_idx] = 0
                    fs_best[c_idx] = cur_c_best
                else:
                    fs_stagn[c_idx] += 1

                g_bests = {
                    g: min([ca["fit"] for ca in clf_pops[c_idx] if int(ca["group_id"]) == g], default=math.inf)
                    for g in range(4)
                }
                win_g = min(range(4), key=lambda g: g_bests[g])
                for g in range(4):
                    if not np.isfinite(g_bests[g]):
                        continue
                    if g == win_g:
                        imb_pat[c_idx][g] = 0
                    elif (imb_prev[c_idx][g] - g_bests[g]) < 0.005:
                        imb_pat[c_idx][g] += 1
                    if np.isfinite(g_bests[g]):
                        imb_prev[c_idx][g] = min(imb_prev[c_idx][g], g_bests[g])
                    if imb_pat[c_idx][g] >= patience_limit and not imb_sw[c_idx][g]:
                        cands_g = [ca for ca in clf_pops[c_idx] if int(ca["group_id"]) == g]
                        if cands_g:
                            imb_arch[c_idx][g] = copy.deepcopy(min(cands_g, key=lambda ca: ca["fit"]))
                        imb_slot[c_idx][g] = 1
                        imb_sw[c_idx][g] = True
                        imb_pat[c_idx][g] = 0
                        for idx_a, ca in enumerate(clf_pops[c_idx]):
                            if int(ca["group_id"]) == g:
                                ca["method_slot"] = 1
                                ca["x_imb"] = rng.random(MAX_IMB_DIM).tolist()

            atomic_save_json(ckpt_file, {
                "last_iter": int(t), "clf_pops": clf_pops, "imb_slot": imb_slot, "imb_sw": imb_sw, "imb_pat": imb_pat,
                "imb_prev": imb_prev, "imb_arch": imb_arch, "fs_archive": fs_archive, "fs_stagn": fs_stagn,
                "fs_best": fs_best, "n_evals": n_evals, "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall0),
                "rng_state": rng.bit_generator.state,
            })
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    group_champions: Dict[str, Dict[str, Any]] = {}
    for c_idx, clf_name in enumerate(clfs):
        pool = list(clf_pops[c_idx]) + [v for v in imb_arch[c_idx].values() if v is not None]
        group_champions[clf_name] = copy.deepcopy(min(pool, key=lambda ca: ca["fit"]))
    global_champ = copy.deepcopy(min(group_champions.values(), key=lambda ca: ca["fit"]))

    return {
        "global_champion": global_champ,
        "group_champions": group_champions,
        "n_evals": int(n_evals),
        "opt_seconds": float(elapsed_prior + (time.perf_counter() - t_wall0)),
    }


def run_extra_joint3_pmgsgo_clfhpo(
    root_dir: str | Path = ".",
    data_dir: Optional[str | Path] = None,
    workers: Optional[int] = None,
    datasets: Sequence[str] = DATASETS10_ORDERED,
    seeds: Sequence[int] = SEEDS_NEW,
    device_mode: str = "auto",
    max_evals_override: Optional[int] = None,
) -> pd.DataFrame:
    """Run Extra Experiment: BMAOv3 + PMG-SGO(Imb) + PMG-SGO(6 Classifier x 5 Agents)."""
    root = Path(root_dir)
    d_dir = Path(data_dir) if data_dir is not None else (root / "data")
    register_schemas_from_data_dir(d_dir)

    out_csv = root / "results" / "extra_joint3_pmgsgo_clfhpo_results.csv"
    ckpt_dir = root / "checkpoints" / "extra"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df_cur = load_existing_df(out_csv)
    if not df_cur.empty and "dataset" in df_cur.columns and "seed" in df_cur.columns:
        df_cur["dataset"] = df_cur["dataset"].astype(str)
        df_cur["seed"] = pd.to_numeric(df_cur["seed"], errors="coerce").fillna(-1).astype(int)
        done = set(zip(df_cur["dataset"], df_cur["seed"]))
    else:
        done = set()

    total = len(datasets) * len(seeds)
    idx = 0
    for ds_name in datasets:
        data = load_dataset(ds_name, data_dir=d_dir)
        size_tag, reg_evals, reg_t, reg_p = _extra_regime_params(ds_name)
        eff_evals = int(max_evals_override) if max_evals_override is not None else reg_evals
        eff_w = resolve_workers(workers, "xgb", data, device_mode=device_mode)
        bal_grp = "balance" if ds_name in BALANCE_GROUP10 else "imbalance"
        feat_grp = "high_6 (>=15F)" if ds_name in FEAT_HIGH6_DATASETS10 else "low_4 (<=13F)"

        for sd in seeds:
            idx += 1
            key = (ds_name, int(sd))
            if key in done:
                print(f"[EXTRA {idx:2d}/{total}] SKIP (done): {ds_name:10s} | s={sd}")
                continue

            print(f"[EXTRA {idx:2d}/{total}] RUN  : {ds_name:10s} ({size_tag}, evals={eff_evals}) | s={sd} | w={eff_w}", flush=True)
            ckpt_p = ckpt_dir / f"EXTRA_{ds_name}_s{sd}.json"
            res = _run_extra_cell(data, eff_evals, reg_t, reg_p, int(sd), eff_w, ckpt_p, device_mode)
            gc = res["global_champion"]
            win_clf = str(gc["clf_name"])
            row = _evaluate_remix_final(data, win_clf, gc, int(sd), device_mode=device_mode)
            row.update({
                "combo_id": "EXTRA_J3_BMAO_PMGSGO_CLFHPO",
                "combo_label": "Extra: BMAOv3 + PMG-SGO(Imb) + PMG-SGO(6 Clf x 5)",
                "dataset": ds_name,
                "dataset_size_group": size_tag,
                "dataset_balance_group": bal_grp,
                "dataset_feat_group_6_4": feat_grp,
                "winning_classifier": win_clf,
                "seed": int(sd),
                "n_evals": int(res["n_evals"]),
                "best_fit": float(gc["fit"]),
                "opt_seconds": float(res["opt_seconds"]),
                "group_fits_json": json.dumps({k: round(float(v["fit"]), 5) for k, v in res["group_champions"].items()}),
            })

            existing = load_existing_df(out_csv)
            new_df = pd.DataFrame([row])
            comb = new_df if existing.empty else pd.concat([existing, new_df], ignore_index=True)
            comb["dataset"] = comb["dataset"].astype(str)
            comb["seed"] = pd.to_numeric(comb["seed"], errors="coerce").fillna(-1).astype(int)
            comb = comb.drop_duplicates(subset=EXTRA_KEY_COLS, keep="last").reset_index(drop=True)
            atomic_save_df(comb, out_csv)
            if ckpt_p.exists():
                ckpt_p.unlink()
            done.add(key)

            print(
                f"    DONE -> Clf={win_clf} + {row['imb_method']} | AP={row['test_average_precision']*100:.2f}% "
                f"BA={row['test_balanced_accuracy']*100:.2f}% Rec+={row['test_recall']*100:.2f}% "
                f"Rec-={row['test_specificity']*100:.2f}% F1={row['test_f1']*100:.2f}% | "
                f"CM=[TP:{row['test_tp']} FP:{row['test_fp']} FN:{row['test_fn']} TN:{row['test_tn']}] ({row['opt_seconds']:.1f}s)",
                flush=True,
            )

    return load_existing_df(out_csv)
