"""Self-contained Feature Selection Optimizers: MA, IBBSA (OBL/GWO), BBA, and BMAO (V3 Proposed)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

MIN_FEATURES = 2
A1, A2, BETA = 1.0, 1.5, 0.5
G0, G1 = 0.9, 0.4
D0, DELTA = 0.1, 0.9
FL0 = 0.1
VMAX = 6.0


def repair_mask(
    mask: np.ndarray,
    score: np.ndarray,
    min_features: int = MIN_FEATURES,
    non_const_mask: np.ndarray | None = None,
) -> np.ndarray:
    out = np.asarray(mask, dtype=int).copy()
    sc = np.asarray(score, dtype=float).copy()
    if non_const_mask is not None:
        nc = np.asarray(non_const_mask, dtype=bool)
        if np.any(nc):
            out[~nc] = 0
            sc[~nc] = -1e9
            eff_min = min(int(min_features), int(np.sum(nc)))
        else:
            eff_min = min(int(min_features), len(out))
    else:
        eff_min = min(int(min_features), len(out))

    if int(out.sum()) < eff_min:
        top = np.argsort(-sc)[:eff_min]
        out[:] = 0
        out[top] = 1
    return out


def _sigmoid_prob(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-6.0 * (np.clip(arr, 0.0, 1.0) - 0.5)))


def _vshape_tanh_prob(v: np.ndarray) -> np.ndarray:
    return np.abs(np.tanh(np.asarray(v, dtype=float)))


def positions_from_mask(mask: np.ndarray, rng: np.random.Generator, jitter: float = 0.05) -> np.ndarray:
    m = np.asarray(mask, dtype=int)
    x = np.where(m == 1, 0.75, 0.25)
    return np.clip(x + jitter * rng.standard_normal(len(m)), 0.0, 1.0)


def compute_feature_prior(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X_arr, y_arr = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    pi1 = float(np.mean(y_arr == 1)) if len(y_arr) else 0.0
    denom = max(1.0 - pi1, 1e-9)
    rho = np.zeros(X_arr.shape[1], dtype=float)
    has_both = len(np.unique(y_arr)) >= 2
    for j in range(X_arr.shape[1]):
        xj = X_arr[:, j]
        if not has_both or not np.isfinite(xj).any() or np.nanstd(xj) < 1e-12:
            continue
        xc = np.nan_to_num(xj)
        ap = max(float(average_precision_score(y_arr, xc)), float(average_precision_score(y_arr, -xc)))
        rho[j] = np.clip((ap - pi1) / denom, 0.0, 1.0)
    lo, hi = float(rho.min()), float(rho.max())
    if hi - lo < 1e-12:
        return np.full(X_arr.shape[1], 0.5)
    return 0.1 + 0.8 * (rho - lo) / (hi - lo)


def compute_leakage_free_prior(data: Dict[str, Any], seed: int, non_const_mask: np.ndarray) -> np.ndarray:
    X_tr, y_tr = data["trx"], data["tryy"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    rho = np.mean([compute_feature_prior(X_tr[tr], y_tr[tr]) for tr, _ in skf.split(X_tr, y_tr)], axis=0)
    if np.any(non_const_mask):
        rho = np.where(non_const_mask, rho, 0.0)
    return rho


def initial_mask_vshape(
    x: np.ndarray, rng: np.random.Generator, prior: np.ndarray | None,
    min_features: int, non_const_mask: np.ndarray,
) -> np.ndarray:
    if prior is not None:
        p = np.clip(np.asarray(prior, dtype=float), 0.05, 0.95)
        mask = (rng.random(len(p)) < p).astype(int)
        score = p
    else:
        mask = (rng.random(len(x)) < 0.5).astype(int)
        score = np.abs(np.asarray(x, dtype=float) - 0.5)
    return repair_mask(mask, score, min_features=min_features, non_const_mask=non_const_mask)


def mask_from_vshape_flip(
    v: np.ndarray, parent_mask: np.ndarray, rng: np.random.Generator,
    prior: np.ndarray | None, min_features: int, non_const_mask: np.ndarray,
) -> np.ndarray:
    parent = np.asarray(parent_mask, dtype=int)
    flips = (rng.random(len(parent)) < _vshape_tanh_prob(v)).astype(int)
    mask = parent ^ flips
    score = np.abs(np.asarray(v, dtype=float))
    if prior is not None:
        score = score + np.asarray(prior, dtype=float)
    return repair_mask(mask, score, min_features=min_features, non_const_mask=non_const_mask)


def _binarize_sigmoid(
    x: np.ndarray, rng: np.random.Generator, min_features: int, non_const_mask: np.ndarray,
) -> np.ndarray:
    probs = _sigmoid_prob(x)
    mask = (rng.random(len(x)) < probs).astype(int)
    return repair_mask(mask, probs, min_features=min_features, non_const_mask=non_const_mask)


def _minority_recovery_mask(
    best_mask: np.ndarray, rho: np.ndarray, rng: np.random.Generator,
    min_features: int, non_const_mask: np.ndarray, max_flip_frac: float = 0.30,
) -> np.ndarray:
    m = np.asarray(best_mask, dtype=int).copy()
    rho_arr = np.asarray(rho, dtype=float)
    flip = ((m == 0) & (rng.random(len(m)) < 0.5 * rho_arr)) | ((m == 1) & (rng.random(len(m)) < 0.5 * (1.0 - rho_arr)))
    idx = np.where(flip)[0]
    cap = max(1, int(np.floor(max_flip_frac * len(m))))
    if len(idx) > cap:
        strength = np.where(m[idx] == 0, rho_arr[idx], 1.0 - rho_arr[idx])
        keep = idx[np.argsort(-strength)[:cap]]
        flip[:] = False
        flip[keep] = True
    m[flip] = 1 - m[flip]
    return repair_mask(m, np.abs(m - np.asarray(best_mask, dtype=int)) + rho_arr, min_features=min_features, non_const_mask=non_const_mask)


def _anchored_opposition(
    best_mask: np.ndarray, rho: np.ndarray, rng: np.random.Generator,
    min_features: int, non_const_mask: np.ndarray,
    keep_frac: float = 0.20, anchor_prob: float = 0.70, mutation: float = 0.10,
) -> np.ndarray:
    g = np.asarray(best_mask, dtype=int)
    rho_arr = np.asarray(rho, dtype=float)
    opp = 1 - g
    anchors = np.argsort(-rho_arr)[: max(1, int(np.floor(keep_frac * len(g))))]
    keep = rng.random(len(anchors)) < anchor_prob
    opp[anchors[keep]] = g[anchors[keep]]
    mut = rng.random(len(g)) < mutation
    opp[mut] = 1 - opp[mut]
    return repair_mask(opp, rho_arr, min_features=min_features, non_const_mask=non_const_mask)


def _dominates(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def fs_update_archive(
    archive: List[Dict[str, Any]], mask: np.ndarray, fit: float, cv_ap: float, meta: Dict[str, Any], p_feats: int, k: int = 3
) -> List[Dict[str, Any]]:
    cv_rec = float(meta.get("cv_recall", cv_ap))
    m_arr = np.asarray(mask, dtype=int)
    obj = (1.0 - float(cv_ap), 1.0 - cv_rec, int(m_arr.sum()) / float(max(p_feats, 1)))
    if not (np.isfinite(obj[0]) and np.isfinite(obj[1])):
        return list(archive)
    item = {"mask": m_arr.tolist(), "fit": float(fit), "obj": list(obj)}
    uniq: Dict[bytes, Dict[str, Any]] = {}
    for it in list(archive) + [item]:
        key = np.asarray(it["mask"], dtype=int).tobytes()
        if key not in uniq or float(it["fit"]) < float(uniq[key]["fit"]):
            uniq[key] = it
    pool = list(uniq.values())
    non = [it for it in pool if not any(_dominates(tuple(o["obj"]), tuple(it["obj"])) for o in pool if o is not it)]
    non.sort(key=lambda t: (sum(t["obj"]), float(t["fit"])))
    return non[:k]


def _archive_parent(archive: Sequence[Dict[str, Any]], rng: np.random.Generator) -> Optional[Dict[str, Any]]:
    if not archive:
        return None
    if len(archive) == 1:
        return dict(archive[0])
    i, j = rng.choice(len(archive), size=2, replace=False)
    a, b = archive[int(i)], archive[int(j)]
    return dict(a if float(a["fit"]) <= float(b["fit"]) else b)


def _plan_stagnation_slots(N: int, order: Sequence[int], n_regen: int, stagn: int, patience: int) -> Dict[str, set[int]]:
    ord_list = [int(i) for i in order]
    elite = set(ord_list[: min(2, len(ord_list))])
    regen = (set(ord_list[-n_regen:]) - elite) if stagn >= patience else set()
    available = [i for i in ord_list if i not in elite and i not in regen]
    repro = set(available[-2:]) if len(available) >= 2 else set(available)
    recovery: set[int] = set()
    if 2 <= stagn < patience:
        cand = [i for i in available if i not in repro]
        n_rec = max(1, min(len(cand), max(1, N // 2 - len(repro)))) if cand else 0
        recovery = set(cand[-n_rec:]) if n_rec > 0 else set()
    return {"elite": elite, "regen": regen, "repro": repro, "recovery": recovery}


def _male_velocity(
    x_i: np.ndarray, v_i: np.ndarray, pbest_x: np.ndarray, gbest_x: np.ndarray,
    g_t: float, d_t: float, rng: np.random.Generator, p: int, best_male: bool = False,
) -> np.ndarray:
    rp2 = float(np.sum((x_i - pbest_x) ** 2))
    rg2 = float(np.sum((x_i - gbest_x) ** 2))
    v = g_t * v_i + A1 * np.exp(-BETA * rp2) * (pbest_x - x_i) + A2 * np.exp(-BETA * rg2) * (gbest_x - x_i)
    if best_male and d_t > 0:
        v = v + d_t * rng.uniform(-1.0, 1.0, p)
    return np.clip(v, -VMAX, VMAX)


def _female_velocity(
    x_i: np.ndarray, v_i: np.ndarray, male_x: np.ndarray, male_fit: float, female_fit: float,
    g_t: float, fl_t: float, rng: np.random.Generator, p: int,
) -> np.ndarray:
    if male_fit < female_fit:
        rmf2 = float(np.sum((x_i - male_x) ** 2))
        v = g_t * v_i + A2 * np.exp(-BETA * rmf2) * (male_x - x_i)
    else:
        v = g_t * v_i + fl_t * rng.uniform(-1.0, 1.0, p)
    return np.clip(v, -VMAX, VMAX)


# ---------------------------------------------------------------------------
# Unified Population Initialization & Phase Proposals (Pluggable Across All Stages)
# ---------------------------------------------------------------------------

def fs_init_individual(
    fs_opt: str, i: int, pop_len: int, p_feats: int, rng: np.random.Generator,
    rho: Optional[np.ndarray], min_feat: int, non_const_mask: np.ndarray,
    base_x_cache: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_fs, v_fs, mask) for individual index i during population initialization."""
    if fs_opt == "none":
        return np.ones(p_feats, dtype=float), np.zeros(p_feats, dtype=float), np.ones(p_feats, dtype=bool)

    if fs_opt == "bmao_v3":
        prior_i = rho if (rho is not None and i < (pop_len // 2)) else None
        mask = initial_mask_vshape(rng.random(p_feats), rng, prior=prior_i, min_features=min_feat, non_const_mask=non_const_mask)
        return positions_from_mask(mask, rng), rng.uniform(-VMAX, VMAX, size=p_feats), mask.astype(bool)

    if fs_opt == "ibbsa":
        # OBL pairing: first half uniform [0,1]^p, second half opposition (1 - x)
        half = max(1, pop_len // 2)
        if base_x_cache is not None and i >= half and (i - half) < len(base_x_cache):
            x_fs = np.clip(1.0 - base_x_cache[i - half], 0.0, 1.0)
        else:
            x_fs = rng.random(p_feats)
            if base_x_cache is not None:
                base_x_cache.append(x_fs.copy())
        mask = _binarize_sigmoid(x_fs, rng, min_features=min_feat, non_const_mask=non_const_mask)
        return x_fs, np.zeros(p_feats, dtype=float), mask.astype(bool)

    if fs_opt == "bba":
        x_fs = rng.random(p_feats)
        mask = repair_mask((rng.random(p_feats) < x_fs).astype(int), x_fs, min_features=min_feat, non_const_mask=non_const_mask)
        return positions_from_mask(mask, rng), np.zeros(p_feats, dtype=float), mask.astype(bool)

    if fs_opt == "ma":
        x_fs = rng.random(p_feats)
        v_fs = rng.uniform(-VMAX, VMAX, size=p_feats)
        mask = _binarize_sigmoid(x_fs, rng, min_features=min_feat, non_const_mask=non_const_mask)
        return x_fs, v_fs, mask.astype(bool)

    raise ValueError(f"FS optimizer tidak dikenal: {fs_opt}")


def fs_propose_phase1(
    fs_opt: str, pop: List[Dict[str, Any]], i: int, gb: Dict[str, Any],
    order: np.ndarray, prog: float, t_idx: int, p_feats: int,
    rng: np.random.Generator, rho: Optional[np.ndarray], min_feat: int, non_const_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase 1 proposal (Improving / Exploitation)."""
    if fs_opt == "none":
        return np.ones(p_feats, dtype=float), np.zeros(p_feats, dtype=float), np.ones(p_feats, dtype=bool)

    cur = pop[i]
    cur_x = np.asarray(cur["x_fs"], dtype=float)
    cur_v = np.asarray(cur.get("v_fs", np.zeros(p_feats)), dtype=float)
    cur_m = np.asarray(cur["mask"], dtype=int)
    x_gb = np.asarray(gb["x_fs"], dtype=float)
    m_gb = np.asarray(gb["mask"], dtype=int)

    if fs_opt == "bmao_v3":
        g_t = G0 + (G1 - G0) * prog
        d_t = D0 * (DELTA ** max(0, t_idx - 1))
        fl_t = FL0 * (1.0 - prog) + 0.01
        nm = max(1, len(pop) // 2)
        males = order[:nm]
        male_rank = {int(idx): rk for rk, idx in enumerate(males)}
        if i in male_rank:
            pb_x = np.asarray(cur.get("pbest_x_fs", cur_x), dtype=float)
            v_fs = _male_velocity(cur_x, cur_v, pb_x, x_gb, g_t, d_t, rng, p_feats, best_male=(male_rank[i] == 0))
        else:
            fem_idx = [int(k) for k in order[nm:]]
            rk = fem_idx.index(i) if i in fem_idx else 0
            m_cand = pop[int(males[rk % len(males)])]
            v_fs = _female_velocity(cur_x, cur_v, np.asarray(m_cand["x_fs"], dtype=float), float(m_cand["fit"]), float(cur["fit"]), g_t, fl_t, rng, p_feats)
        x_fs = np.clip(cur_x + v_fs, 0.0, 1.0)
        mask = mask_from_vshape_flip(v_fs, cur_m, rng, prior=rho, min_features=min_feat, non_const_mask=non_const_mask)
        return x_fs, v_fs, mask.astype(bool)

    if fs_opt == "ma":
        g_t = G0 + (G1 - G0) * prog
        d_t = D0 * (DELTA ** max(0, t_idx - 1))
        fl_t = FL0 * (1.0 - prog) + 0.01
        nm = max(1, len(pop) // 2)
        males = order[:nm]
        male_rank = {int(idx): rk for rk, idx in enumerate(males)}
        if i in male_rank:
            pb_x = np.asarray(cur.get("pbest_x_fs", cur_x), dtype=float)
            v_fs = _male_velocity(cur_x, cur_v, pb_x, x_gb, g_t, d_t, rng, p_feats, best_male=(male_rank[i] == 0))
        else:
            fem_idx = [int(k) for k in order[nm:]]
            rk = fem_idx.index(i) if i in fem_idx else 0
            m_cand = pop[int(males[rk % len(males)])]
            v_fs = _female_velocity(cur_x, cur_v, np.asarray(m_cand["x_fs"], dtype=float), float(m_cand["fit"]), float(cur["fit"]), g_t, fl_t, rng, p_feats)
        x_fs = np.clip(cur_x + v_fs, 0.0, 1.0)
        mask = _binarize_sigmoid(x_fs, rng, min_features=min_feat, non_const_mask=non_const_mask)
        return x_fs, v_fs, mask.astype(bool)

    if fs_opt == "ibbsa":
        # c1 = 2 * exp(-(4t/T)^2), alpha-beta-delta GWO leader average for followers
        c1 = 2.0 * math.exp(-((4.0 * prog) ** 2))
        a_i = int(order[0])
        b_i = int(order[min(1, len(order) - 1)])
        d_i = int(order[min(2, len(order) - 1)])
        y_gwo = (
            np.asarray(pop[a_i]["x_fs"], dtype=float)
            + np.asarray(pop[b_i]["x_fs"], dtype=float)
            + np.asarray(pop[d_i]["x_fs"], dtype=float)
        ) / 3.0
        if i == a_i:
            step = c1 * rng.random(p_feats)
            x_fs = np.where(rng.random(p_feats) < 0.5, x_gb - step, x_gb + step)
        else:
            x_fs = 0.5 * (cur_x + y_gwo)
        x_fs = np.clip(x_fs, 0.0, 1.0)
        mask = _binarize_sigmoid(x_fs, rng, min_features=min_feat, non_const_mask=non_const_mask)
        return x_fs, np.zeros(p_feats, dtype=float), mask.astype(bool)

    if fs_opt == "bba":
        # Rank within group: top site = tight neighborhood bit-flip, selected = medium flip, non-selected = scout
        rk = list(order).index(i)
        n_sites = max(2, len(pop) // 2)
        if rk < max(1, len(pop) // 4):
            flip_p = 0.08
            cand_m = m_gb ^ (rng.random(p_feats) < flip_p).astype(int)
            score = np.where(cand_m == 1, 0.8, 0.2) + rng.uniform(0.0, 0.05, size=p_feats)
        elif rk < n_sites:
            flip_p = 0.16
            cand_m = cur_m ^ (rng.random(p_feats) < flip_p).astype(int)
            score = cur_x + rng.uniform(0.0, 0.1, size=p_feats)
        else:
            cand_m = (rng.random(p_feats) < 0.5).astype(int)
            score = rng.random(p_feats)
        mask = repair_mask(cand_m, score, min_features=min_feat, non_const_mask=non_const_mask)
        return positions_from_mask(mask, rng), np.zeros(p_feats, dtype=float), mask.astype(bool)

    raise ValueError(f"FS optimizer tidak dikenal: {fs_opt}")


def fs_propose_phase2(
    fs_opt: str, pop: List[Dict[str, Any]], i: int, peer: Dict[str, Any], gb: Dict[str, Any],
    order: np.ndarray, slots: Dict[str, set[int]], regen_list: List[int],
    fs_archive: Sequence[Dict[str, Any]], p_feats: int,
    rng: np.random.Generator, rho: Optional[np.ndarray], min_feat: int, non_const_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase 2 proposal (Acquiring / Crossover / Peer Foraging)."""
    if fs_opt == "none":
        return np.ones(p_feats, dtype=float), np.zeros(p_feats, dtype=float), np.ones(p_feats, dtype=bool)

    cur = pop[i]
    cur_x = np.asarray(cur["x_fs"], dtype=float)
    cur_v = np.asarray(cur.get("v_fs", np.zeros(p_feats)), dtype=float)
    cur_m = np.asarray(cur["mask"], dtype=int)
    peer_x = np.asarray(peer["x_fs"], dtype=float)
    peer_v = np.asarray(peer.get("v_fs", np.zeros(p_feats)), dtype=float)
    peer_m = np.asarray(peer["mask"], dtype=int)
    m_gb = np.asarray(gb["mask"], dtype=int)
    x_gb = np.asarray(gb["x_fs"], dtype=float)

    if fs_opt == "bmao_v3":
        assert rho is not None
        if i in slots["regen"]:
            r_idx = regen_list.index(i)
            if r_idx % 2 == 0:
                mask = _anchored_opposition(m_gb, rho, rng, min_features=min_feat, non_const_mask=non_const_mask)
                v_fs = 0.1 * rng.standard_normal(p_feats)
            else:
                mask = initial_mask_vshape(rng.random(p_feats), rng, prior=rho, min_features=min_feat, non_const_mask=non_const_mask)
                v_fs = rng.uniform(-VMAX, VMAX, size=p_feats)
            return positions_from_mask(mask, rng), v_fs, mask.astype(bool)
        if i in slots["recovery"]:
            mask = _minority_recovery_mask(m_gb, rho, rng, min_features=min_feat, non_const_mask=non_const_mask)
            return positions_from_mask(mask, rng), 0.1 * rng.standard_normal(p_feats), mask.astype(bool)

        if i in slots["repro"] and len(order) >= 2:
            repro_list = sorted(slots["repro"])
            rk = repro_list.index(i)
            p1_c = pop[int(order[0]) if rk % 2 == 0 else int(order[1])]
            p2_c = pop[int(order[1]) if rk % 2 == 0 else int(order[0])]
            noise_std = 0.02
        else:
            p1_c, p2_c = cur, peer
            noise_std = 0.0
        p1_x = np.asarray(p1_c["x_fs"], dtype=float)
        p1_v = np.asarray(p1_c.get("v_fs", np.zeros(p_feats)), dtype=float)
        p1_m = np.asarray(p1_c["mask"], dtype=int)
        p2_x = np.asarray(p2_c["x_fs"], dtype=float)
        p2_v = np.asarray(p2_c.get("v_fs", np.zeros(p_feats)), dtype=float)
        p2_m = np.asarray(p2_c["mask"], dtype=int)
        if fs_archive and rng.random() < 0.35:
            ap = _archive_parent(fs_archive, rng)
            if ap is not None:
                p2_m = np.asarray(ap["mask"], dtype=int)
                p2_x = positions_from_mask(p2_m, rng)
                p2_v = rng.uniform(-1.0, 1.0, size=p_feats)
        coin = rng.random(p_feats) < 0.5
        x_fs = np.where(coin, p1_x, p2_x)
        if noise_std > 0:
            x_fs = x_fs + noise_std * rng.standard_normal(p_feats)
        x_fs = np.clip(x_fs, 0.0, 1.0)
        v_fs = 0.5 * np.where(coin, p1_v, p2_v)
        base_m = np.where(coin, p1_m, p2_m)
        mask = mask_from_vshape_flip(v_fs, base_m, rng, prior=rho, min_features=min_feat, non_const_mask=non_const_mask)
        return x_fs, v_fs, mask.astype(bool)

    if fs_opt == "ma":
        coin = rng.random(p_feats) < 0.5
        x_fs = np.clip(np.where(coin, cur_x, peer_x), 0.0, 1.0)
        v_fs = 0.5 * np.where(coin, cur_v, peer_v)
        mask = _binarize_sigmoid(x_fs, rng, min_features=min_feat, non_const_mask=non_const_mask)
        return x_fs, v_fs, mask.astype(bool)

    if fs_opt == "ibbsa":
        if float(peer["fit"]) < float(cur["fit"]):
            x_fs = np.clip(cur_x + rng.random(p_feats) * (peer_x - cur_x) + 0.25 * (x_gb - cur_x), 0.0, 1.0)
        else:
            # OBL exploration jump blended with current best
            x_opp = 1.0 - cur_x
            x_fs = np.clip(0.5 * x_opp + 0.5 * x_gb, 0.0, 1.0)
        mask = _binarize_sigmoid(x_fs, rng, min_features=min_feat, non_const_mask=non_const_mask)
        return x_fs, np.zeros(p_feats, dtype=float), mask.astype(bool)

    if fs_opt == "bba":
        if float(peer["fit"]) < float(cur["fit"]):
            # Waggle dance recruitment toward better peer + global best
            coin = rng.random(p_feats) < 0.45
            cand_m = np.where(coin, peer_m, cur_m) ^ (rng.random(p_feats) < 0.05).astype(int)
        else:
            # Scout / random neighborhood perturbation
            cand_m = cur_m ^ (rng.random(p_feats) < 0.22).astype(int)
        score = np.where(cand_m == 1, 0.7, 0.3) + 0.3 * np.where(m_gb == 1, 1.0, 0.0)
        mask = repair_mask(cand_m, score, min_features=min_feat, non_const_mask=non_const_mask)
        return positions_from_mask(mask, rng), np.zeros(p_feats, dtype=float), mask.astype(bool)

    raise ValueError(f"FS optimizer tidak dikenal: {fs_opt}")


def fs_warm_start_backup(
    fs_opt: str, i: int, base_x: np.ndarray, base_mask: np.ndarray, p_feats: int,
    rng: np.random.Generator, rho: Optional[np.ndarray], min_feat: int, non_const_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warm-start FS state when PMG-SGO triggers Primary -> Backup substitution."""
    if fs_opt == "none":
        return np.ones(p_feats, dtype=float), np.zeros(p_feats, dtype=float), np.ones(p_feats, dtype=bool)
    if i == 0:
        return base_x.copy(), np.zeros(p_feats, dtype=float), base_mask.astype(bool).copy()
    if fs_opt == "bmao_v3":
        assert rho is not None
        mask = _minority_recovery_mask(base_mask.astype(int), rho, rng, min_features=min_feat, non_const_mask=non_const_mask)
        return positions_from_mask(mask, rng), 0.1 * rng.standard_normal(p_feats), mask.astype(bool)
    if fs_opt == "ma":
        x_fs = np.clip(base_x + rng.normal(0.0, 0.15, size=p_feats), 0.0, 1.0)
        return x_fs, rng.uniform(-VMAX, VMAX, size=p_feats), _binarize_sigmoid(x_fs, rng, min_feat, non_const_mask).astype(bool)
    if fs_opt == "ibbsa":
        x_fs = np.clip(base_x + rng.normal(0.0, 0.15, size=p_feats), 0.0, 1.0)
        return x_fs, np.zeros(p_feats, dtype=float), _binarize_sigmoid(x_fs, rng, min_feat, non_const_mask).astype(bool)
    if fs_opt == "bba":
        mask = repair_mask(base_mask.astype(int) ^ (rng.random(p_feats) < 0.12).astype(int), base_x, min_feat, non_const_mask)
        return positions_from_mask(mask, rng), np.zeros(p_feats, dtype=float), mask.astype(bool)
    raise ValueError(f"FS optimizer tidak dikenal: {fs_opt}")
