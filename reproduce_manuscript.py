"""Standalone Reproducibility Script for Manuscript Tables and Publication Figures.

Reads directly from tracked repository data and results:
  - data/info.json and data/*.npz
  - results/worker_01..04_results.csv
  - results/extra_joint3_pmgsgo_clfhpo_results.csv
  - results/stats_and_xai/*.csv (auto-generated via run_stats_and_xai.py if missing)

Outputs all exact manuscript tables (pure standard metrics: AP, BA, Rec+, Rec-, F1, FR, Time;
zero custom Composite score) and all 8 clean publication figures (Figma-editable SVG + 300 DPI PNG)
into: results/manuscript_reproducibility/
"""

from __future__ import annotations

import glob
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_stats_and_xai import BEST7_IDS, nemenyi_cd

OUT_DIR = ROOT / "results" / "manuscript_reproducibility"
SVG_DIR = OUT_DIR / "figures"
PNG_DIR = SVG_DIR / "_preview_png"

# Global Figma-friendly SVG settings & clean typography
plt.rcParams.update({
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Unified 3-color + neutral semantic palette across all 8 figures
NAVY = "#1B365D"
TEAL = "#0E7C7B"
CORAL = "#D95F02"
SLATE = "#64748B"
LIGHT_BG = "#F4F7FA"
BORDER_GRAY = "#CBD5E1"

TITLES = {
    1: "figure 1-End-to-End Fold-Isolated Optimization Methodology",
    2: "figure 2-BMAO and General PMG-SGO Architectures",
    3: "figure 3-Fitness Objective Evaluation and Minority Recall Preservation",
    4: "figure 4-Metaheuristic Feature Selection Performance and Dimensionality Stratification",
    5: "figure 5-Imbalance Paradigm Adaptation and Optimizer Computational Efficiency",
    6: "figure 6-Classifier Hyperparameter Sensitivity and Joint Classifier Selection",
    7: "figure 7-Seven-Configuration Pareto Trade-Off and Ten-Cohort F1-Score Heatmap",
    8: "figure 8-Non-Parametric Statistical Significance and Clinical XAI Screening Validation",
}

DS_ORDER = [
    "cleveland", "statlog", "cardio", "arrhythmia",
    "hungarian", "framingham", "brfss", "heart_2020", "spectf", "myocardial",
]
DS_LABELS = [
    "Cleveland (Bal)", "Statlog (Bal)", "Cardio (Bal)", "Arrhythmia (Bal)",
    "Hungarian (Imb)", "Framingham (Imb)", "BRFSS 2021 (Imb)",
    "Heart 2020 (Imb)", "SPECTF (Imb)", "Myocardial (Imb)",
]
BEST7_SPECS = [
    ("C1", "S1_FS_IBBSA", "C1: FS Only (IBBSA)"),
    ("C2", "S2_HPO_SGO", "C2: HPO Only (SGO)"),
    ("C3", "S3_IMB_STDSGO", "C3: Imb Only (Std-SGO)"),
    ("C4", "S4_FSHPO_BMAOV3_SGO", "C4: FS+HPO (BMAO+SGO)"),
    ("C5", "S5_FSIMB_MA_OPTUNA", "C5: FS+Imb (MA+Optuna)"),
    ("C6", "S6_HPOIMB_SGO_OPTUNA", "C6: HPO+Imb (SGO+Optuna)"),
    ("C7", "S7_J3_PMGSGO_BMAOV3_SGO", "C7: Joint-3 (Proposed)"),
]


def holm_adjust(p_vals: List[float]) -> List[float]:
    p_arr = np.asarray(p_vals, dtype=float)
    m = len(p_arr)
    order = np.argsort(p_arr)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        val = (m - rank_i) * p_arr[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def ensure_stats_and_xai() -> None:
    req = [
        ROOT / "results" / "stats_and_xai" / "stats_hpo_6classifiers_wilcoxon.csv",
        ROOT / "results" / "stats_and_xai" / "xai_shap_framingham.csv",
        ROOT / "results" / "stats_and_xai" / "clinical_screening_validation_imbalance6.csv",
    ]
    if not all(p.exists() for p in req):
        print("[INFO] Missing stats/XAI CSVs — running run_stats_and_xai.py first...")
        proc = subprocess.run([sys.executable, str(ROOT / "run_stats_and_xai.py")], cwd=str(ROOT), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"run_stats_and_xai.py failed (exit code={proc.returncode})")


# ---------------------------------------------------------------------------
# PART 1: EXACT MANUSCRIPT TABLES (STANDARD METRICS ONLY, ZERO COMPOSITE)
# ---------------------------------------------------------------------------
def compute_and_export_tables(df: pd.DataFrame, extra: pd.DataFrame, info: Dict[str, Any]) -> Dict[str, Any]:
    # Table 2: Dataset Audit
    t2_rows = []
    ds_audit = {}
    for ds in DS_ORDER:
        npz = np.load(ROOT / "data" / f"{ds}.npz", allow_pickle=True)
        y_te = npz["yte"]
        m = info[ds]
        bal = "Balanced" if ds in {"cleveland", "statlog", "cardio", "arrhythmia"} else "Imbalanced"
        dim = "High (>=15F)" if int(m["d_features"]) >= 15 else "Low (<=13F)"
        eval_lim = 200 if ds in {"cleveland", "statlog", "hungarian", "spectf", "arrhythmia"} else 420
        row = {
            "Dataset": ds,
            "Balance_Group": bal,
            "Rows_Raw": int(m["rows_raw"]),
            "Rows_Used": int(m["rows_used"]),
            "Duplicates_Removed": int(m.get("duplicates_removed", 0)),
            "Features_Clean": int(m["d_features"]),
            "Dim_Group": dim,
            "N_Train": int(m["n_train"]),
            "N_Val": int(m["n_val"]),
            "N_Test": int(m["n_test"]),
            "Test_Pos_Count": int(np.sum(y_te == 1)),
            "Test_Pos_Pct": round(100.0 * float(np.mean(y_te == 1)), 2),
            "Eval_Limit": eval_lim,
        }
        t2_rows.append(row)
        ds_audit[ds] = row
    pd.DataFrame(t2_rows).to_csv(OUT_DIR / "table2_dataset_audit.csv", index=False)

    # Table 4: Fitness Evaluation (720 runs = 180 per scheme)
    s7_prop = df[df["combo_id"] == "S7_J3_PMGSGO_BMAOV3_SGO"].copy()
    s7_prop["fitness_scheme"] = "proposed"
    s8_fit = df[df["stage_num"] == 8].copy()
    s8_fit["fitness_scheme"] = s8_fit["fitness_mode"]
    fit_df = pd.concat([s7_prop, s8_fit], ignore_index=True)

    fit_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    t4_rows = []
    for fm, flbl in [
        ("proposed", "Proposed (AP+BA+FS)"),
        ("ba_only", "BA Only (wf=0.01)"),
        ("ap_only", "AP Only (wf=0.01)"),
        ("acc_only", "Accuracy Only (wf=0.01)"),
    ]:
        fit_summary[fm] = {}
        for st_key, st_lbl, sub in [
            ("overall", "Overall (10 DS)", fit_df[fit_df["fitness_scheme"] == fm]),
            ("balanced", "Balanced (4 DS)", fit_df[(fit_df["fitness_scheme"] == fm) & (fit_df["dataset_balance_group"] == "balance")]),
            ("imbalanced", "Imbalanced (6 DS)", fit_df[(fit_df["fitness_scheme"] == fm) & (fit_df["dataset_balance_group"] == "imbalance")]),
        ]:
            d = {
                "n": int(len(sub)),
                "ap": round(100.0 * sub["test_average_precision"].mean(), 2),
                "ba": round(100.0 * sub["test_balanced_accuracy"].mean(), 2),
                "rec_pos": round(100.0 * sub["test_recall"].mean(), 2),
                "rec_neg": round(100.0 * sub["test_specificity"].mean(), 2),
                "f1": round(100.0 * sub["test_f1"].mean(), 2),
                "fr": round(100.0 * sub["feature_reduction_ratio"].mean(), 2),
                "time": round(float(sub["opt_seconds"].mean()), 2),
            }
            fit_summary[fm][st_key] = d
            t4_rows.append({"Stratum": st_lbl, "Fitness_Scheme": flbl, "N_Runs": d["n"],
                            "AP_Pct": d["ap"], "BA_Pct": d["ba"], "RecPos_Pct": d["rec_pos"],
                            "RecNeg_Pct": d["rec_neg"], "F1_Pct": d["f1"], "FR_Pct": d["fr"], "Time_s": d["time"]})
    pd.DataFrame(t4_rows).sort_values(["Stratum"]).to_csv(OUT_DIR / "table4_fitness_evaluation.csv", index=False)

    # Table 5: 4 FS Selectors (C1, C4, C5, C7 -> 1,440 runs/selector)
    fs_df = df[df["stage_num"].isin([1, 4, 5, 7])].copy()
    fs_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    t5_rows = []
    for fk, flbl in [("bmao_v3", "BMAO (Proposed)"), ("bba", "BBA"), ("ibbsa", "IBBSA"), ("ma", "Canonical MA")]:
        fs_summary[fk] = {}
        for st_key, st_lbl, mask in [
            ("overall", "Overall (n=1,440)", fs_df["fs_opt"] == fk),
            ("high_dim", "High Dim (>=15F, n=864)", (fs_df["fs_opt"] == fk) & (fs_df["dataset_feat_group_6_4"].str.startswith("high"))),
            ("low_dim", "Low Dim (<=13F, n=576)", (fs_df["fs_opt"] == fk) & (fs_df["dataset_feat_group_6_4"].str.startswith("low"))),
        ]:
            sub = fs_df[mask]
            d = {
                "n": int(len(sub)),
                "ap": round(100.0 * sub["test_average_precision"].mean(), 2),
                "ba": round(100.0 * sub["test_balanced_accuracy"].mean(), 2),
                "rec_pos": round(100.0 * sub["test_recall"].mean(), 2),
                "rec_neg": round(100.0 * sub["test_specificity"].mean(), 2),
                "f1": round(100.0 * sub["test_f1"].mean(), 2),
                "fr": round(100.0 * sub["feature_reduction_ratio"].mean(), 2),
                "time": round(float(sub["opt_seconds"].mean()), 2),
            }
            fs_summary[fk][st_key] = d
            t5_rows.append({"Stratum": st_lbl, "FS_Optimizer": flbl, "N_Runs": d["n"],
                            "AP_Pct": d["ap"], "BA_Pct": d["ba"], "RecPos_Pct": d["rec_pos"],
                            "RecNeg_Pct": d["rec_neg"], "F1_Pct": d["f1"], "FR_Pct": d["fr"], "Time_s": d["time"]})
    pd.DataFrame(t5_rows).to_csv(OUT_DIR / "table5_fs_4selectors.csv", index=False)

    # Table 6a & 6b: 8 Imbalance Methods + 3 Imbalance Optimizers (C3, C5, C6, C7)
    no_imb_i = df[df["stage_num"].isin([1, 2, 4]) & (df["dataset_balance_group"] == "imbalance")]
    no_imb_b = df[df["stage_num"].isin([1, 2, 4]) & (df["dataset_balance_group"] == "balance")]
    imb_df = df[df["stage_num"].isin([3, 5, 6, 7])].copy()

    imb_methods_summary: Dict[str, Any] = {
        "no_imb_imb6": {
            "n": int(len(no_imb_i)),
            "ap": round(100.0 * no_imb_i["test_average_precision"].mean(), 2),
            "ba": round(100.0 * no_imb_i["test_balanced_accuracy"].mean(), 2),
            "rec_pos": round(100.0 * no_imb_i["test_recall"].mean(), 2),
            "rec_neg": round(100.0 * no_imb_i["test_specificity"].mean(), 2),
            "f1": round(100.0 * no_imb_i["test_f1"].mean(), 2),
        },
        "no_imb_bal4": {
            "n": int(len(no_imb_b)),
            "ap": round(100.0 * no_imb_b["test_average_precision"].mean(), 2),
            "ba": round(100.0 * no_imb_b["test_balanced_accuracy"].mean(), 2),
        },
    }
    t6a_rows = [{
        "Strategy": "No Imbalance (C1, C2, C4)",
        "Imb6_n": int(len(no_imb_i)), "Imb6_Share_Pct": None,
        "Bal4_n": int(len(no_imb_b)), "Bal4_Share_Pct": None,
        "Imb_AP_Pct": imb_methods_summary["no_imb_imb6"]["ap"],
        "Imb_BA_Pct": imb_methods_summary["no_imb_imb6"]["ba"],
        "Imb_RecPos_Pct": imb_methods_summary["no_imb_imb6"]["rec_pos"],
        "Imb_F1_Pct": imb_methods_summary["no_imb_imb6"]["f1"],
        "Bal_AP_Pct": imb_methods_summary["no_imb_bal4"]["ap"],
        "Mean_Time_All_s": None,
    }]
    for mk in [
        "smote_enc", "native_smote_routed", "cluster_under", "fast_iht",
        "smote_enc_cluster", "smote_enc_gower_enn", "adaptive_cost_sensitive", "threshold_calibration",
    ]:
        si = imb_df[(imb_df["imb_method"] == mk) & (imb_df["dataset_balance_group"] == "imbalance")]
        sb = imb_df[(imb_df["imb_method"] == mk) & (imb_df["dataset_balance_group"] == "balance")]
        sa = imb_df[imb_df["imb_method"] == mk]
        d = {
            "imb_n": int(len(si)), "imb_pct": round(100.0 * len(si) / 3240.0, 1),
            "bal_n": int(len(sb)), "bal_pct": round(100.0 * len(sb) / 2160.0, 1),
            "imb_ap": round(100.0 * si["test_average_precision"].mean(), 2),
            "imb_ba": round(100.0 * si["test_balanced_accuracy"].mean(), 2),
            "imb_rec_pos": round(100.0 * si["test_recall"].mean(), 2),
            "imb_f1": round(100.0 * si["test_f1"].mean(), 2),
            "bal_ap": round(100.0 * sb["test_average_precision"].mean(), 2),
            "mean_time_all": round(float(sa["opt_seconds"].mean()), 2),
        }
        imb_methods_summary[mk] = d
        t6a_rows.append({
            "Strategy": mk,
            "Imb6_n": d["imb_n"], "Imb6_Share_Pct": d["imb_pct"],
            "Bal4_n": d["bal_n"], "Bal4_Share_Pct": d["bal_pct"],
            "Imb_AP_Pct": d["imb_ap"], "Imb_BA_Pct": d["imb_ba"],
            "Imb_RecPos_Pct": d["imb_rec_pos"], "Imb_F1_Pct": d["imb_f1"],
            "Bal_AP_Pct": d["bal_ap"], "Mean_Time_All_s": d["mean_time_all"],
        })
    pd.DataFrame(t6a_rows).to_csv(OUT_DIR / "table6a_imbalance_8methods.csv", index=False)

    imb_opt_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    t6b_rows = []
    for opt_k in ["pmg_sgo", "std_sgo", "optuna_tpe"]:
        imb_opt_summary[opt_k] = {}
        for st_k, sub in [
            ("overall", imb_df[imb_df["imb_opt"] == opt_k]),
            ("balanced", imb_df[(imb_df["imb_opt"] == opt_k) & (imb_df["dataset_balance_group"] == "balance")]),
            ("imbalanced", imb_df[(imb_df["imb_opt"] == opt_k) & (imb_df["dataset_balance_group"] == "imbalance")]),
        ]:
            d = {
                "n": int(len(sub)),
                "ap": round(100.0 * sub["test_average_precision"].mean(), 2),
                "ba": round(100.0 * sub["test_balanced_accuracy"].mean(), 2),
                "rec_pos": round(100.0 * sub["test_recall"].mean(), 2),
                "f1": round(100.0 * sub["test_f1"].mean(), 2),
                "time": round(float(sub["opt_seconds"].mean()), 2),
                "switches": round(float(sub["n_switches"].mean()), 2),
            }
            imb_opt_summary[opt_k][st_k] = d
            t6b_rows.append({"Optimizer": opt_k, "Stratum": st_k, **d})
    pd.DataFrame(t6b_rows).to_csv(OUT_DIR / "table6b_imbalance_3optimizers.csv", index=False)

    # Table 7: HPO 6 Classifiers (C2 baseline + paired Wilcoxon + Joint Clf+HPO wins)
    hpo_df = pd.read_csv(ROOT / "results" / "stats_and_xai" / "stats_hpo_6classifiers_wilcoxon.csv")
    c2 = df[df["stage_num"] == 2]
    wins_by_clf = extra["winning_classifier"].value_counts().to_dict()
    t7_rows = []
    for _, row in hpo_df.iterrows():
        ck = str(row["clf_key"])
        sc = c2[c2["classifier"] == ck]
        t7_rows.append({
            "Classifier": row["Classifier"],
            "C2_AP_Pct": round(100.0 * sc["test_average_precision"].mean(), 2),
            "C2_BA_Pct": round(100.0 * sc["test_balanced_accuracy"].mean(), 2),
            "C2_F1_Pct": round(100.0 * sc["test_f1"].mean(), 2),
            "C2_Time_s": round(float(sc["opt_seconds"].mean()), 2),
            "dAP_C6_C3_pp": row["dAP_S6_S3"],
            "dAP_C7_C5_pp": row["dAP_S7_S5"],
            "Holm_p_C6_C3": row["Holm_p_AP_S6_S3"],
            "Holm_p_C7_C5": row["Holm_p_AP_S7_S5"],
            "Joint_Clf_Wins_of_30": int(wins_by_clf.get(ck, 0)),
        })
    pd.DataFrame(t7_rows).to_csv(OUT_DIR / "table7_hpo_6classifiers.csv", index=False)

    # Table 8: Best 7 Configurations (C1..C7) + Joint Clf+HPO (30 runs) + Exhaustive C7 comparison
    best7_summary: Dict[str, Dict[str, float]] = {}
    t8_rows = []
    for code, cid, lbl in BEST7_SPECS:
        sub = df[df["combo_id"] == cid]
        d = {
            "ap": round(100.0 * sub["test_average_precision"].mean(), 2),
            "ba": round(100.0 * sub["test_balanced_accuracy"].mean(), 2),
            "rec_pos": round(100.0 * sub["test_recall"].mean(), 2),
            "rec_neg": round(100.0 * sub["test_specificity"].mean(), 2),
            "f1": round(100.0 * sub["test_f1"].mean(), 2),
            "fr": round(100.0 * sub["feature_reduction_ratio"].mean(), 2),
            "time": round(float(sub["opt_seconds"].mean()), 2),
        }
        best7_summary[code] = d
        t8_rows.append({"Configuration": lbl, "N_Runs": int(len(sub)),
                        "AP_Pct": d["ap"], "BA_Pct": d["ba"], "RecPos_Pct": d["rec_pos"],
                        "RecNeg_Pct": d["rec_neg"], "F1_Pct": d["f1"], "FR_Pct": d["fr"], "Time_s": d["time"]})

    s7_opt = df[df["combo_id"] == "S7_J3_PMGSGO_BMAOV3_SGO"]
    s7_exh_time = float(s7_opt.groupby(["dataset", "seed"])["opt_seconds"].sum().mean())
    s7_cv_best = s7_opt.loc[s7_opt.groupby(["dataset", "seed"])["best_fit"].idxmin()]
    ex_d = {
        "ap": round(100.0 * extra["test_average_precision"].mean(), 2),
        "ba": round(100.0 * extra["test_balanced_accuracy"].mean(), 2),
        "rec_pos": round(100.0 * extra["test_recall"].mean(), 2),
        "rec_neg": round(100.0 * extra["test_specificity"].mean(), 2),
        "f1": round(100.0 * extra["test_f1"].mean(), 2),
        "fr": round(100.0 * extra["feature_reduction_ratio"].mean(), 2),
        "time": round(float(extra["opt_seconds"].mean()), 2),
        "s7_exhaustive_sum_time": round(s7_exh_time, 2),
        "s7_cv_best_ap": round(100.0 * s7_cv_best["test_average_precision"].mean(), 2),
        "s7_cv_best_ba": round(100.0 * s7_cv_best["test_balanced_accuracy"].mean(), 2),
        "s7_cv_best_f1": round(100.0 * s7_cv_best["test_f1"].mean(), 2),
        "wins_by_clf": {k: int(v) for k, v in wins_by_clf.items()},
    }
    t8_rows.append({"Configuration": "Joint Clf+HPO (30 runs)", "N_Runs": int(len(extra)),
                    "AP_Pct": ex_d["ap"], "BA_Pct": ex_d["ba"], "RecPos_Pct": ex_d["rec_pos"],
                    "RecNeg_Pct": ex_d["rec_neg"], "F1_Pct": ex_d["f1"], "FR_Pct": ex_d["fr"], "Time_s": ex_d["time"]})
    pd.DataFrame(t8_rows).to_csv(OUT_DIR / "table8_best7_and_joint_clfhpo.csv", index=False)

    # Table 9: Non-Parametric Tests on Standard Metrics (F1, AP, BA, FR, Time)
    t9_rows = []

    # 1. Fitness schemes (n=60)
    for mcol, mlbl in [("test_f1", "F1"), ("test_average_precision", "AP"), ("test_balanced_accuracy", "BA")]:
        pf = fit_df.pivot_table(index=["dataset", "classifier"], columns="fitness_scheme", values=mcol)[["proposed", "ba_only", "ap_only", "acc_only"]]
        c2, pv = friedmanchisquare(*[pf[c].values for c in pf.columns])
        rk = pf.rank(axis=1, ascending=False).mean()
        raw_ps = [float(wilcoxon(pf["proposed"], pf[o]).pvalue) for o in ["ba_only", "ap_only", "acc_only"]]
        adj_ps = holm_adjust(raw_ps)
        t9_rows.append({
            "Family": f"1. Fitness Schemes ({mlbl})",
            "Blocks": len(pf),
            "Friedman_chi2": round(float(c2), 2),
            "Friedman_p": f"{pv:.2e}",
            "Key_Ranks": f"Proposed={rk['proposed']:.3f}, BA={rk['ba_only']:.3f}, AP={rk['ap_only']:.3f}, Acc={rk['acc_only']:.3f}",
            "Pairwise_Holm_p": f"vs BA={adj_ps[0]:.2e}; vs AP={adj_ps[1]:.2e}; vs Acc={adj_ps[2]:.2e}",
        })

    # 2. Four FS Selectors (n=60)
    for mcol, mlbl, asc in [
        ("test_f1", "F1", False),
        ("test_average_precision", "AP", False),
        ("test_balanced_accuracy", "BA", False),
        ("feature_reduction_ratio", "FR", False),
        ("opt_seconds", "Time", True),
    ]:
        pfs = fs_df.pivot_table(index=["dataset", "classifier"], columns="fs_opt", values=mcol)[["bmao_v3", "bba", "ibbsa", "ma"]]
        c2, pv = friedmanchisquare(*[pfs[c].values for c in pfs.columns])
        rk = pfs.rank(axis=1, ascending=asc).mean()
        t9_rows.append({
            "Family": f"2. Four FS Selectors ({mlbl})",
            "Blocks": len(pfs),
            "Friedman_chi2": round(float(c2), 2),
            "Friedman_p": f"{pv:.2e}",
            "Key_Ranks": f"BMAO={rk['bmao_v3']:.3f}, BBA={rk['bba']:.3f}, IBBSA={rk['ibbsa']:.3f}, MA={rk['ma']:.3f}",
            "Pairwise_Holm_p": "",
        })

    # 3. Three Imbalance Optimizers (n=600 matched blocks)
    piv_imb = imb_df.groupby(["stage_num", "fs_opt", "dataset", "classifier", "imb_opt"]).agg(
        ap=("test_average_precision", "mean"),
        ba=("test_balanced_accuracy", "mean"),
        f1=("test_f1", "mean"),
        time=("opt_seconds", "mean"),
    ).reset_index()
    for mcol, mlbl in [("ap", "AP"), ("ba", "BA"), ("f1", "F1"), ("time", "Time")]:
        pm = piv_imb.pivot(index=["stage_num", "fs_opt", "dataset", "classifier"], columns="imb_opt", values=mcol).dropna()
        c2, pv = friedmanchisquare(pm["pmg_sgo"], pm["std_sgo"], pm["optuna_tpe"])
        extra_p = ""
        if mcol == "time":
            p_std = float(wilcoxon(pm["pmg_sgo"], pm["std_sgo"]).pvalue)
            p_opt = float(wilcoxon(pm["pmg_sgo"], pm["optuna_tpe"]).pvalue)
            extra_p = f"PMG vs Std-SGO={p_std:.2e}; PMG vs Optuna={p_opt:.2e}"
        t9_rows.append({
            "Family": f"3. Three Imb. Optimizers ({mlbl})",
            "Blocks": len(pm),
            "Friedman_chi2": round(float(c2), 2),
            "Friedman_p": f"{pv:.2e}",
            "Key_Ranks": "Matched blocks across C3, C5, C6, C7",
            "Pairwise_Holm_p": extra_p,
        })

    # 4 & 5. Best 7 Configurations (n=60 blocks & intact N=10 cohorts)
    sub7 = df[df["combo_id"].isin(BEST7_IDS)]
    for mcol, mlbl in [("test_f1", "F1"), ("test_average_precision", "AP"), ("test_balanced_accuracy", "BA")]:
        p60 = sub7.pivot_table(index=["dataset", "classifier"], columns="combo_id", values=mcol)[BEST7_IDS]
        c2_60, pv_60 = friedmanchisquare(*[p60[c].values for c in BEST7_IDS])
        rk_60 = p60.rank(axis=1, ascending=False).mean()
        others = [c for c in BEST7_IDS if c != "S7_J3_PMGSGO_BMAOV3_SGO"]
        raw_ps = [float(wilcoxon(p60["S7_J3_PMGSGO_BMAOV3_SGO"], p60[o]).pvalue) for o in others]
        adj_ps = dict(zip(others, holm_adjust(raw_ps)))
        cd_60 = nemenyi_cd(7, len(p60), 0.05)
        t9_rows.append({
            "Family": f"4. Best 7 Configs ({mlbl}, n=60)",
            "Blocks": len(p60),
            "Friedman_chi2": round(float(c2_60), 2),
            "Friedman_p": f"{pv_60:.2e}",
            "Key_Ranks": f"C6={rk_60['S6_HPOIMB_SGO_OPTUNA']:.3f}, C7={rk_60['S7_J3_PMGSGO_BMAOV3_SGO']:.3f}, CD={cd_60:.3f}",
            "Pairwise_Holm_p": f"C7 vs C6={adj_ps['S6_HPOIMB_SGO_OPTUNA']:.3f}; vs C1={adj_ps['S1_FS_IBBSA']:.2e}; vs C2={adj_ps['S2_HPO_SGO']:.2e}; vs C4={adj_ps['S4_FSHPO_BMAOV3_SGO']:.2e}",
        })

        p10 = sub7.groupby(["dataset", "combo_id"])[mcol].mean().unstack()[BEST7_IDS]
        c2_10, pv_10 = friedmanchisquare(*[p10[c].values for c in BEST7_IDS])
        rk_10 = p10.rank(axis=1, ascending=False).mean()
        cd_10 = nemenyi_cd(7, len(p10), 0.05)
        t9_rows.append({
            "Family": f"5. Best 7 Configs ({mlbl}, N=10)",
            "Blocks": len(p10),
            "Friedman_chi2": round(float(c2_10), 2),
            "Friedman_p": f"{pv_10:.2e}",
            "Key_Ranks": f"C6={rk_10['S6_HPOIMB_SGO_OPTUNA']:.2f}, C7={rk_10['S7_J3_PMGSGO_BMAOV3_SGO']:.2f}, CD={cd_10:.2f}",
            "Pairwise_Holm_p": "Intact 10-cohort check",
        })

    pd.DataFrame(t9_rows).to_csv(OUT_DIR / "table9_nonparametric_tests_standard_metrics.csv", index=False)

    return {
        "ds_audit": ds_audit,
        "fit_summary": fit_summary,
        "fs_summary": fs_summary,
        "imb_methods_summary": imb_methods_summary,
        "imb_opt_summary": imb_opt_summary,
        "extra_summary": ex_d,
        "best7_summary": best7_summary,
    }


# ---------------------------------------------------------------------------
# PART 2: ALL 8 CLEAN OPTION-3A PUBLICATION FIGURES (SVG + 300 DPI PNG)
# ---------------------------------------------------------------------------
def save_both(fig: plt.Figure, fig_num: int) -> None:
    stem = TITLES[fig_num]
    svg_path = SVG_DIR / f"{stem}.svg"
    png_path = PNG_DIR / f"{stem}.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved Fig {fig_num}: {svg_path.name}")


def style_clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#94A3B8", zorder=0)
    ax.set_axisbelow(True)


def draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=NAVY, lw=1.6, title_color=NAVY,
             body_color="#334155", title_fs=10.5, body_fs=8.8, header_fill=None, radius=0.015):
    box = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={radius}",
                         facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(box)
    if header_fill:
        hh = min(h * 0.30, 0.056)
        hdr = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle=f"round,pad=0.004,rounding_size={radius}",
                             facecolor=header_fill, edgecolor=ec, linewidth=lw, zorder=4)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color="white", zorder=5)
        if body:
            ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                    fontsize=body_fs, color=body_color, linespacing=1.18, zorder=5)
    elif body:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=5)
        ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center",
                fontsize=body_fs, color=body_color, linespacing=1.25, zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=5)


def arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.6, ls="-", rad=0.0):
    arr = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=6.5,head_width=4.0",
                          color=color, linewidth=lw, linestyle=ls, zorder=6)
    ax.add_patch(arr)


def build_fig1() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for (x0, w0, fc, ec, ls, lw) in [
        (0.012, 0.225, LIGHT_BG, BORDER_GRAY, "-", 1.2),
        (0.255, 0.235, "#EFF6F6", TEAL, "--", 1.4),
        (0.510, 0.240, "#EEF2F7", NAVY, "-", 1.6),
        (0.770, 0.218, LIGHT_BG, BORDER_GRAY, "-", 1.2),
    ]:
        ax.add_patch(FancyBboxPatch((x0, 0.03), w0, 0.93, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=1))
    ax.text(0.125, 0.932, "PHASE 1: COHORT PARTITION", ha="center", va="center", fontsize=10.2, fontweight="bold", color=SLATE)
    ax.text(0.372, 0.932, "PHASE 2: FOLD-ISOLATED PREP", ha="center", va="center", fontsize=10.2, fontweight="bold", color=TEAL)
    ax.text(0.630, 0.932, "PHASE 3: JOINT-3 ENGINE", ha="center", va="center", fontsize=10.2, fontweight="bold", color=NAVY)
    ax.text(0.879, 0.932, "PHASE 4: AUDIT & XAI", ha="center", va="center", fontsize=10.2, fontweight="bold", color=SLATE)

    draw_box(ax, 0.026, 0.65, 0.197, 0.24, "10 Public CVD Cohorts", "4 Bal: Cleveland, Statlog,\nCardio, Arrhythmia\n6 Imb: Hungarian, SPECTF,\nFramingham, BRFSS,\nHeart 2020, Myocardial", ec=SLATE, header_fill=SLATE, title_fs=10.0, body_fs=8.0)
    draw_box(ax, 0.026, 0.36, 0.197, 0.22, "Stratified 3-Way Split", "70% Train | 15% Val | 15% Test\nSeeds: 101, 202, 303", ec=NAVY, header_fill=NAVY, title_fs=10.0, body_fs=8.4)
    draw_box(ax, 0.026, 0.07, 0.197, 0.22, "Dimensionality & Eval Limits", "6 High-Dim (>=15F)\n4 Low-Dim (<=13F)\nSmall: 200 | Large: 420", ec=SLATE, header_fill=SLATE, title_fs=9.6, body_fs=8.3)
    draw_box(ax, 0.268, 0.65, 0.209, 0.24, "Train-Only Transformers", "70% Train Fit Only:\n1.5x IQR Outlier Clip\nMedian Imputation\nMin-Max Scaling", ec=TEAL, header_fill=TEAL, title_fs=10.0, body_fs=8.3)
    draw_box(ax, 0.268, 0.36, 0.209, 0.22, "Inner 3-Fold Stratified CV", "Fold Train (k-1) Fit Only:\nResampling & Priors\nNative Val Fold", ec=TEAL, header_fill=TEAL, title_fs=9.8, body_fs=8.3)
    draw_box(ax, 0.268, 0.07, 0.209, 0.22, "Imbalance-Aware Objective", "0.495 (1 - AP_CV)\n+ 0.495 (1 - BA_CV)\n+ 0.01 (|m| / p)", ec=NAVY, header_fill=NAVY, title_fs=9.8, body_fs=8.4)
    draw_box(ax, 0.526, 0.65, 0.208, 0.24, "BMAO Feature Selection", "Binary Mayfly + V-Flip XOR\nM1-M4 Operators\nvs. BBA, IBBSA, MA", ec=NAVY, header_fill=NAVY, title_fs=10.0, body_fs=8.2)
    draw_box(ax, 0.526, 0.36, 0.208, 0.22, "PMG-SGO Imbalance Ctrl", "4 Isolated Groups (2D-6D)\nRank-Gated Patience Switch\nvs. Std-SGO & Optuna", ec=TEAL, header_fill=TEAL, title_fs=9.8, body_fs=8.2)
    draw_box(ax, 0.526, 0.07, 0.208, 0.23, "SGO HPO & Joint Clf+HPO", "XGB, Cat, RF, SVM, KNN, Stack\nConfigs C1-C7 (7,020 runs)\nFit (720) + Joint Clf (30)", ec=NAVY, header_fill=NAVY, title_fs=9.6, body_fs=8.1)
    draw_box(ax, 0.783, 0.65, 0.192, 0.24, "Holdout Test Metrics", "AP, BA, Recall+, Recall-,\nF1-Score, FR (%) & Time (s)", ec=SLATE, header_fill=SLATE, title_fs=9.8, body_fs=8.3)
    draw_box(ax, 0.783, 0.36, 0.192, 0.22, "Non-Parametric Tests", "Friedman Omnibus Test\nNemenyi CD (alpha = 0.05)\nWilcoxon-Holm (n=60, N=10)", ec=NAVY, header_fill=NAVY, title_fs=9.8, body_fs=8.2)
    draw_box(ax, 0.783, 0.07, 0.192, 0.22, "Clinical XAI & Screening", "Global SHAP & Local LIME\nPooled Screening FNR/NPV\n7,770-Run Audit", ec=TEAL, header_fill=TEAL, title_fs=9.8, body_fs=8.2)

    for args in [
        (0.125, 0.65, 0.125, 0.58, SLATE), (0.125, 0.36, 0.125, 0.29, SLATE),
        (0.223, 0.47, 0.268, 0.75, TEAL), (0.372, 0.65, 0.372, 0.58, TEAL),
        (0.372, 0.36, 0.372, 0.29, NAVY), (0.477, 0.47, 0.526, 0.75, NAVY),
        (0.477, 0.47, 0.526, 0.47, TEAL), (0.477, 0.18, 0.526, 0.18, NAVY),
        (0.734, 0.77, 0.783, 0.77, SLATE), (0.734, 0.47, 0.783, 0.47, NAVY),
        (0.734, 0.18, 0.783, 0.18, TEAL), (0.879, 0.65, 0.879, 0.58, SLATE),
        (0.879, 0.36, 0.879, 0.29, NAVY),
    ]:
        arrow(ax, *args)
    save_both(fig, 1)


def build_fig2() -> None:
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 6.8), gridspec_kw={"wspace": 0.08})
    for ax in (axL, axR):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.015, 0.02), 0.97, 0.90, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    facecolor=LIGHT_BG, edgecolor=BORDER_GRAY, linewidth=1.2, zorder=1))
    axL.text(0.50, 0.96, "(a) Enhanced Binary Mayfly Algorithm (BMAO)", ha="center", va="center", fontsize=12.0, fontweight="bold", color=NAVY)
    draw_box(axL, 0.05, 0.75, 0.90, 0.145, "M1: Fold-Isolated Minority Prior Initialization", "3-fold CV prior rho_j in [0.1, 0.9]\n50% prior-weighted | 50% uniform Bernoulli", ec=NAVY, header_fill=NAVY, title_fs=10.2, body_fs=8.8)
    draw_box(axL, 0.04, 0.55, 0.44, 0.155, "Swarm Velocity Updates", "Male (top 50%): pbest & gbest + d_t\nFemale (bottom 50%): mate or fl_t", ec=TEAL, header_fill=TEAL, title_fs=9.4, body_fs=7.8)
    draw_box(axL, 0.51, 0.55, 0.45, 0.155, "V-Shaped XOR Binarization", "P(flip_j) = |tanh(v_j)|,  v_j in [-6, 6]\nChild mask m_new = m_parent XOR flip", ec=NAVY, header_fill=NAVY, title_fs=9.4, body_fs=7.8)
    draw_box(axL, 0.05, 0.32, 0.285, 0.19, "M2: Recovery", "Moderate Stagnation\n(stagn >= 2)\nActivate high-prior &\nprune weak (<=30% flips)", ec=TEAL, header_fill=TEAL, title_fs=9.5, body_fs=8.0)
    draw_box(axL, 0.357, 0.32, 0.286, 0.19, "M3: Pareto Archive", "Capacity k = 3\n(1-AP, 1-Rec+, |m|/p)\nTournament parent\nselection (p = 0.35)", ec=NAVY, header_fill=NAVY, title_fs=9.5, body_fs=8.0)
    draw_box(axL, 0.665, 0.32, 0.285, 0.19, "M4: Opposition", "Severe Stagnation\n(stagn >= patience)\nInvert gbest, anchor\ntop 20% rho (p = 0.70)", ec=CORAL, header_fill=CORAL, title_fs=9.5, body_fs=8.0)
    draw_box(axL, 0.04, 0.05, 0.92, 0.21, "Disjoint Slot Allocation & Hard Elitism", "Improving (Elite + Swarm + M3) | Moderate (+ M2)\nSevere (+ M4) | Score F(z) & Update Archive", ec=NAVY, fc="white", title_fs=9.8, body_fs=8.2)
    for args in [(0.27, 0.75, 0.27, 0.705, NAVY), (0.48, 0.63, 0.52, 0.63, NAVY), (0.73, 0.56, 0.73, 0.51, NAVY),
                 (0.50, 0.56, 0.50, 0.51, NAVY), (0.25, 0.56, 0.20, 0.51, TEAL), (0.20, 0.32, 0.20, 0.26, TEAL),
                 (0.50, 0.32, 0.50, 0.26, NAVY), (0.80, 0.32, 0.80, 0.26, CORAL)]:
        arrow(axL, *args)

    axR.text(0.50, 0.96, "(b) General Patience-Guided Multi-Group SGO (PMG-SGO)", ha="center", va="center", fontsize=12.0, fontweight="bold", color=NAVY)
    draw_box(axR, 0.05, 0.77, 0.90, 0.125, "Semantic Subspace Partitioning & LHS Initialization", "Partition heterogeneous domain into K isolated groups G_0 ... G_(K-1)\nM agents per group in native subspace D_(g,0)", ec=NAVY, header_fill=NAVY, title_fs=10.0, body_fs=8.6)
    draw_box(axR, 0.05, 0.56, 0.275, 0.16, "Group G_0", "Dim D_(0,0) | Slot s=0\nIntra-group SGO:\nImproving & Acquiring", ec=TEAL, header_fill=TEAL, title_fs=9.6, body_fs=8.0)
    draw_box(axR, 0.362, 0.56, 0.275, 0.16, "Group G_1", "Dim D_(1,0) | Slot s=0\nIntra-group SGO:\nStrict subspace isolation", ec=TEAL, header_fill=TEAL, title_fs=9.6, body_fs=8.0)
    draw_box(axR, 0.675, 0.56, 0.275, 0.16, "Group G_(K-1)", "Dim D_(K-1,0) | Slot s=0\nIntra-group SGO:\nZero cross-group aliasing", ec=TEAL, header_fill=TEAL, title_fs=9.6, body_fs=8.0)
    draw_box(axR, 0.04, 0.33, 0.57, 0.17, "Rank-Gated Patience Monitor", "Rank groups g = 0 ... K-1 by best fitness\nIf Rank(g) > 1 and gain < eps (= 0.005):\nP_g <- P_g + 1  (else reset P_g = 0)", ec=NAVY, header_fill=NAVY, title_fs=9.4, body_fs=7.8)
    draw_box(axR, 0.64, 0.33, 0.32, 0.17, "Lazy Backup Switch", "If P_g >= P* & evals left:\nArchive best A_g\nSwitch -> Slot S(g,1)", ec=CORAL, header_fill=CORAL, title_fs=9.2, body_fs=7.8)
    draw_box(axR, 0.04, 0.05, 0.92, 0.21, "Per-Group Anti-Regression Archive & Global Champion", "Archive A_g preserves best Slot 0 state\nF(g_champ) <= min F(Slot 0)\nGlobal Champion: argmin_{g} min(F(G_g), F(A_g))", ec=NAVY, fc="white", title_fs=9.6, body_fs=8.1)
    for args in [(0.19, 0.77, 0.19, 0.72, NAVY), (0.50, 0.77, 0.50, 0.72, NAVY), (0.81, 0.77, 0.81, 0.72, NAVY),
                 (0.19, 0.56, 0.25, 0.50, TEAL), (0.50, 0.56, 0.45, 0.50, TEAL), (0.81, 0.56, 0.58, 0.50, TEAL),
                 (0.60, 0.415, 0.635, 0.415, CORAL), (0.32, 0.33, 0.32, 0.27, NAVY), (0.79, 0.33, 0.79, 0.27, CORAL)]:
        arrow(axR, *args)
    save_both(fig, 2)


def build_fig3(vm: Dict[str, Any]) -> None:
    fit = vm["fit_summary"]
    schemes = [("proposed", "Proposed\n(AP+BA+FS)"), ("ba_only", "BA Only\n(wf=0.01)"),
               ("ap_only", "AP Only\n(wf=0.01)"), ("acc_only", "Accuracy Only\n(wf=0.01)")]
    metrics = [("ap", "AP (%)", NAVY), ("ba", "BA (%)", TEAL), ("rec_pos", "Recall+ (%)", CORAL),
               ("rec_neg", "Recall- (%)", SLATE), ("f1", "F1-Score (%)", "#475569")]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 0.95], "wspace": 0.24})
    for ax, st_key, sub_title in [
        (axes[0], "overall", "(a) Overall 10 Cohorts (n = 180 runs/scheme)"),
        (axes[1], "imbalanced", "(b) 6 Imbalanced Cohorts (n = 108 runs/scheme)"),
    ]:
        x = np.arange(len(schemes)); w = 0.165
        for idx, (m_key, m_lbl, col) in enumerate(metrics):
            vals = [fit[sk][st_key][m_key] for sk, _ in schemes]
            bars = ax.bar(x + (idx - 2) * w, vals, width=w, color=col, label=m_lbl, edgecolor="white", linewidth=0.5, zorder=3)
            for bi, (b, v) in enumerate(zip(bars, vals)):
                if m_key in ("ap", "ba", "rec_pos"):
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom",
                            fontsize=8.3, fontweight="bold" if (schemes[bi][0] == "proposed" or m_key == "rec_pos") else "normal",
                            color=col, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in schemes], fontsize=9.8, fontweight="bold")
        ax.set_ylabel("Score (%)", fontsize=10.8, fontweight="bold"); ax.set_ylim(0, 114)
        ax.set_title(sub_title, fontsize=11.0, fontweight="bold", pad=10); style_clean_ax(ax, "y")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.08, -0.16), ncol=5, frameon=True, fontsize=9.5)

    ax3 = axes[2]; x3 = np.arange(len(schemes)); w3 = 0.38
    fr_vals = [fit[sk]["imbalanced"]["fr"] for sk, _ in schemes]
    tm_vals = [fit[sk]["imbalanced"]["time"] for sk, _ in schemes]
    b_fr = ax3.bar(x3 - w3 / 2, fr_vals, width=w3, color=TEAL, label="Feature Reduction (%)", zorder=3)
    b_tm = ax3.bar(x3 + w3 / 2, tm_vals, width=w3, color=NAVY, label="Runtime (s/run)", zorder=3)
    for b, v in zip(b_fr, fr_vals):
        ax3.text(b.get_x() + b.get_width() / 2 - 0.03, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)
    for b, v in zip(b_tm, tm_vals):
        ax3.text(b.get_x() + b.get_width() / 2 + 0.03, v + 1.5, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=NAVY)
    ax3.set_xticks(x3); ax3.set_xticklabels(["Proposed", "BA Only", "AP Only", "Acc. Only"], fontsize=9.8, fontweight="bold")
    ax3.set_ylabel("Percentage (%) / Runtime (s)", fontsize=10.5, fontweight="bold"); ax3.set_ylim(0, 96)
    ax3.set_title("(c) Sparsity & Cost (Imbalanced Cohorts)", fontsize=11.0, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", frameon=True, fontsize=9.0); style_clean_ax(ax3, "y")
    save_both(fig, 3)


def build_fig4(vm: Dict[str, Any]) -> None:
    fs = vm["fs_summary"]
    methods = [("bmao_v3", "BMAO\n(Proposed)"), ("bba", "BBA"), ("ibbsa", "IBBSA"), ("ma", "Canonical MA")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"wspace": 0.22})
    x = np.arange(len(methods)); w = 0.34
    b1 = ax1.bar(x - w / 2, [fs[k]["overall"]["fr"] for k, _ in methods], width=w, color=TEAL, label="Feature Reduction (%)", zorder=3)
    b2 = ax1.bar(x + w / 2, [fs[k]["overall"]["time"] for k, _ in methods], width=w, color=NAVY, label="Optimization Runtime (s/run)", zorder=3)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=TEAL)
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.2f}s", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=NAVY)
    ax1.set_xticks(x); ax1.set_xticklabels([l for _, l in methods], fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("Feature Reduction (%) / Runtime (s)", fontsize=10.8, fontweight="bold"); ax1.set_ylim(0, 140)
    ax1.set_title("(a) Overall Parsimony & Speed Efficiency (n = 1,440/selector)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5); style_clean_ax(ax1, "y")

    bh = ax2.bar(x - w / 2, [fs[k]["high_dim"]["fr"] for k, _ in methods], width=w, color=NAVY, label="High-Dim (>=15 Features, n = 864)", zorder=3)
    bl = ax2.bar(x + w / 2, [fs[k]["low_dim"]["fr"] for k, _ in methods], width=w, color=TEAL, label="Low-Dim (<=13 Features, n = 576)", zorder=3)
    for b in bh:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=NAVY)
    for b in bl:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=TEAL)
    ax2.set_xticks(x); ax2.set_xticklabels([l for _, l in methods], fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("Feature Reduction (%)", fontsize=10.8, fontweight="bold"); ax2.set_ylim(0, 68)
    ax2.set_title("(b) Dimensionality Stratification: High (>=15F) vs. Low (<=13F)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=9.5); style_clean_ax(ax2, "y")
    save_both(fig, 4)


def build_fig5(vm: Dict[str, Any]) -> None:
    im = vm["imb_methods_summary"]; opt = vm["imb_opt_summary"]
    m_order = [
        ("smote_enc", "SMOTE-ENC"), ("native_smote_routed", "Native SMOTE"),
        ("cluster_under", "Cluster Under."), ("fast_iht", "Fast IHT"),
        ("smote_enc_cluster", "SMOTE-ENC+Cluster"), ("smote_enc_gower_enn", "SMOTE-ENC+GowerENN"),
        ("adaptive_cost_sensitive", "Adaptive Cost"), ("threshold_calibration", "Threshold+Cal."),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), gridspec_kw={"width_ratios": [1.05, 1.2, 0.95], "wspace": 0.25})
    ax1 = axes[0]; y = np.arange(len(m_order)); h = 0.36
    ip = [im[k]["imb_pct"] for k, _ in m_order]; bp = [im[k]["bal_pct"] for k, _ in m_order]
    ax1.barh(y + h / 2, ip, height=h, color=CORAL, label="Imbalanced-6 (n = 3,240)", zorder=3)
    ax1.barh(y - h / 2, bp, height=h, color=TEAL, label="Balanced-4 (n = 2,160)", zorder=3)
    for yi, iv, bv in zip(y, ip, bp):
        ax1.text(iv + 0.6, yi + h / 2, f"{iv:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color=CORAL)
        ax1.text(bv + 0.6, yi - h / 2, f"{bv:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color=TEAL)
    ax1.set_yticks(y); ax1.set_yticklabels([l for _, l in m_order], fontsize=9.4, fontweight="bold")
    ax1.set_xlabel("Optimizer Selection Frequency (%)", fontsize=10.3, fontweight="bold"); ax1.set_xlim(0, 44)
    ax1.set_title("(a) Automatic Paradigm Adaptation", fontsize=11.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.8); style_clean_ax(ax1, "x")

    ax2 = axes[1]; x2 = np.arange(len(m_order)); w2 = 0.36
    rv = [im[k]["imb_rec_pos"] for k, _ in m_order]; bav = [im[k]["imb_ba"] for k, _ in m_order]
    ax2.bar(x2 - w2 / 2, rv, width=w2, color=CORAL, label="Recall+ (%) on Imb-6", zorder=3)
    ax2.bar(x2 + w2 / 2, bav, width=w2, color=NAVY, label="Balanced Accuracy (%) on Imb-6", zorder=3)
    base_rec = im["no_imb_imb6"]["rec_pos"]
    ax2.axhline(base_rec, color=SLATE, linestyle="--", linewidth=1.6, label=f"No-Imbalance Recall+ ({base_rec:.1f}%)", zorder=4)
    for xi, r_, b_ in zip(x2, rv, bav):
        ax2.text(xi - w2 / 2, r_ + 1.2, f"{r_:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CORAL, rotation=90)
        ax2.text(xi + w2 / 2, b_ + 1.2, f"{b_:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY, rotation=90)
    ax2.set_xticks(x2); ax2.set_xticklabels([l for _, l in m_order], rotation=28, ha="right", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Percentage (%)", fontsize=10.3, fontweight="bold"); ax2.set_ylim(0, 108)
    ax2.set_title("(b) Minority Sensitivity Recovery (Imb-6)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5); style_clean_ax(ax2, "y")

    ax3 = axes[2]; o_keys = [("pmg_sgo", "PMG-SGO"), ("std_sgo", "Std-SGO"), ("optuna_tpe", "Optuna TPE")]
    x3 = np.arange(len(o_keys)); w3 = 0.36
    b1 = ax3.bar(x3 - w3 / 2, [opt[k]["balanced"]["time"] for k, _ in o_keys], width=w3, color=TEAL, label="Balanced-4 Time (s)", zorder=3)
    b2 = ax3.bar(x3 + w3 / 2, [opt[k]["imbalanced"]["time"] for k, _ in o_keys], width=w3, color=NAVY, label="Imbalanced-6 Time (s)", zorder=3)
    for b in b1:
        ax3.text(b.get_x() + b.get_width() / 2 - 0.03, b.get_height() + 2.0, f"{b.get_height():.1f}s", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)
    for b in b2:
        ax3.text(b.get_x() + b.get_width() / 2 + 0.03, b.get_height() + 2.0, f"{b.get_height():.1f}s", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=NAVY)
    ax3.set_xticks(x3); ax3.set_xticklabels([l for _, l in o_keys], fontsize=9.8, fontweight="bold")
    ax3.set_ylabel("Optimization Runtime (s/run)", fontsize=10.3, fontweight="bold"); ax3.set_ylim(0, 146)
    ax3.set_title("(c) Optimizer Runtime (p = 1.45e-34)", fontsize=11.0, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", frameon=True, fontsize=8.6); style_clean_ax(ax3, "y")
    save_both(fig, 5)


def build_fig6(vm: Dict[str, Any]) -> None:
    hpo_df = pd.read_csv(ROOT / "results" / "stats_and_xai" / "stats_hpo_6classifiers_wilcoxon.csv")
    wins = vm["extra_summary"]["wins_by_clf"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.24})
    x = np.arange(len(hpo_df)); w = 0.34
    b1 = ax1.bar(x - w / 2, hpo_df["dAP_S6_S3"], width=w, color=TEAL, label="HPO+Imb vs. Imb Only (C6 - C3)", zorder=3)
    b2 = ax1.bar(x + w / 2, hpo_df["dAP_S7_S5"], width=w, color=NAVY, label="Joint-3 vs. FS+Imb (C7 - C5)", zorder=3)
    ax1.axhline(0, color="#1E293B", linewidth=1.0)
    for b, d, hp in zip(b1, hpo_df["dAP_S6_S3"], hpo_df["Holm_p_AP_S6_S3"]):
        sig = "***" if hp < 0.001 else ("*" if hp < 0.05 else "ns")
        ax1.text(b.get_x() + b.get_width() / 2, d + 0.16 if d >= 0 else d - 0.22, f"{d:+.2f}\n({sig})",
                 ha="center", va="bottom" if d >= 0 else "top", fontsize=8.4, fontweight="bold" if sig != "ns" else "normal", color=TEAL)
    for b, d, hp in zip(b2, hpo_df["dAP_S7_S5"], hpo_df["Holm_p_AP_S7_S5"]):
        sig = "***" if hp < 0.001 else ("*" if hp < 0.05 else "ns")
        yp = d + 0.65 if (0.0 <= d <= 1.05) else (d + 0.16 if d >= 0 else d - 0.22)
        ax1.text(b.get_x() + b.get_width() / 2, yp, f"{d:+.2f}\n({sig})",
                 ha="center", va="bottom" if d >= 0 else "top", fontsize=8.4, fontweight="bold" if sig != "ns" else "normal", color=NAVY)
    ax1.set_xticks(x); ax1.set_xticklabels([c.replace("Random Forest", "Random\nForest") for c in hpo_df["Classifier"]], fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Paired AP Gain (Percentage Points)", fontsize=10.5, fontweight="bold"); ax1.set_ylim(-1.2, 7.6)
    ax1.set_title("(a) Paired Wilcoxon HPO Gains Across 6 Classifiers (n = 30/model)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.2); style_clean_ax(ax1, "y")

    clf_labels = ["CatBoost\n(8 wins)", "Stacking\n(7 wins)", "Random\nForest (6)", "RBF-SVM\n(5 wins)", "XGBoost\n(3 wins)", "KNN\n(1 win)"]
    clf_counts = [wins.get("cat", 0), wins.get("stack", 0), wins.get("rf", 0), wins.get("svm", 0), wins.get("xgb", 0), wins.get("knn", 0)]
    y2 = np.arange(len(clf_labels))
    bars = ax2.barh(y2, clf_counts, height=0.58, color=[NAVY, TEAL, SLATE, CORAL, "#475569", "#94A3B8"], zorder=3)
    for b, cnt in zip(bars, clf_counts):
        ax2.text(cnt + 0.18, b.get_y() + b.get_height() / 2, f"{cnt}/30 ({100*cnt/30:.1f}%)", va="center", ha="left", fontsize=9.5, fontweight="bold")
    ax2.invert_yaxis(); ax2.set_yticks(y2); ax2.set_yticklabels(clf_labels, fontsize=9.6, fontweight="bold")
    ax2.set_xlabel("Winning Runs Out of 30 (10 Cohorts x 3 Seeds)", fontsize=10.5, fontweight="bold"); ax2.set_xlim(0, 11.2)
    ax2.set_title("(b) Joint Classifier Selection Wins (n = 30)", fontsize=10.8, fontweight="bold", pad=10); style_clean_ax(ax2, "x")
    save_both(fig, 6)


def build_fig7(df: pd.DataFrame, vm: Dict[str, Any]) -> None:
    b7 = vm["best7_summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.28})
    pts = [
        ("C1", "C1: FS Only", SLATE, (14, -8)), ("C2", "C2: HPO Only", SLATE, (12, 8)),
        ("C3", "C3: Imb Only", TEAL, (-12, 14)), ("C4", "C4: FS+HPO", CORAL, (-22, 22)),
        ("C5", "C5: FS+Imb", CORAL, (-26, -34)), ("C6", "C6: HPO+Imb", TEAL, (16, 12)),
        ("C7", "C7: Joint-3", NAVY, (16, -24)),
    ]
    for key, lbl, col, offset in pts:
        tm, f1v, fr = b7[key]["time"], b7[key]["f1"], b7[key]["fr"]
        ax1.scatter(tm, f1v, s=160 + fr * 11.0, color=col, edgecolor="#0F172A" if key == "C7" else "white",
                    linewidth=2.0 if key == "C7" else 1.2, alpha=0.92, zorder=4)
        ax1.annotate(f"{lbl}\n{f1v:.2f}% | {fr:.1f}% FR", (tm, f1v), xytext=offset, textcoords="offset points",
                     fontsize=8.6, fontweight="bold" if key in ("C6", "C7") else "normal", color=col)
    ax1.plot([b7["C7"]["time"], b7["C6"]["time"]], [b7["C7"]["f1"], b7["C6"]["f1"]], linestyle="--", color=NAVY, linewidth=1.4, zorder=3)
    ax1.set_xlabel("Mean Optimization Runtime (s/run)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Mean Test F1-Score (%)", fontsize=10.5, fontweight="bold")
    ax1.set_xlim(32, 308); ax1.set_ylim(48.5, 63.2)
    ax1.set_title("(a) F1-Score vs. Runtime & Pruning (Bubble = FR%)", fontsize=10.8, fontweight="bold", pad=10); style_clean_ax(ax1, "both")

    sub7 = df[df["combo_id"].isin(BEST7_IDS)].copy()
    sub7["f1_pct"] = 100.0 * sub7["test_f1"]
    mat = sub7.pivot_table(index="dataset", columns="combo_id", values="f1_pct").loc[DS_ORDER, BEST7_IDS].values
    im_h = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=8, vmax=88)
    cbar = fig.colorbar(im_h, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("Test F1-Score (%)", fontsize=9.8, fontweight="bold")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            ax2.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=8.3,
                     fontweight="bold" if c in (5, 6) else "normal", color="white" if val >= 56 else "#0F172A")
    ax2.set_xticks(np.arange(7)); ax2.set_xticklabels(["C1\nFS", "C2\nHPO", "C3\nImb", "C4\nFS+HPO", "C5\nFS+Imb", "C6\nHPO+Imb", "C7\nJoint-3"], fontsize=8.8, fontweight="bold")
    ax2.set_yticks(np.arange(len(DS_LABELS))); ax2.set_yticklabels(DS_LABELS, fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) Ten-Cohort F1-Score Heatmap (%)", fontsize=10.8, fontweight="bold", pad=10)
    save_both(fig, 7)


def build_fig8(df: pd.DataFrame) -> None:
    sub7 = df[df["combo_id"].isin(BEST7_IDS)].copy()
    sub7["F1 (%)"] = 100.0 * sub7["test_f1"]
    piv_f1 = sub7.pivot_table(index=["dataset", "classifier"], columns="combo_id", values="F1 (%)")[BEST7_IDS]
    _, p_7 = friedmanchisquare(*[piv_f1[c].values for c in BEST7_IDS])
    ranks_7 = piv_f1.rank(axis=1, ascending=False).mean()
    cd_7 = nemenyi_cd(k=7, n=len(piv_f1), alpha=0.05)

    shap_fram = pd.read_csv(ROOT / "results" / "stats_and_xai" / "xai_shap_framingham.csv")
    clin = pd.read_csv(ROOT / "results" / "stats_and_xai" / "clinical_screening_validation_imbalance6.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), gridspec_kw={"width_ratios": [1.22, 0.95, 0.98], "wspace": 0.28})
    ax1 = axes[0]
    short_names = {
        "S6_HPOIMB_SGO_OPTUNA": "C6: HPO+Imb (SGO+Optuna)",
        "S7_J3_PMGSGO_BMAOV3_SGO": "C7: Joint-3 (Proposed)",
        "S3_IMB_STDSGO": "C3: Imb Only (Std-SGO)",
        "S5_FSIMB_MA_OPTUNA": "C5: FS+Imb (MA+Optuna)",
        "S2_HPO_SGO": "C2: HPO Only (SGO)",
        "S4_FSHPO_BMAOV3_SGO": "C4: FS+HPO (BMAO+SGO)",
        "S1_FS_IBBSA": "C1: FS Only (IBBSA)",
    }
    ordered = ranks_7.sort_values(ascending=True)
    ax1.set_xlim(7.4, -1.6); ax1.set_ylim(-4.6, 2.35)
    ax1.hlines(1.35, 1.0, 7.0, color="#1E293B", lw=1.8)
    for tick in range(1, 8):
        ax1.vlines(tick, 1.24, 1.46, color="#1E293B", lw=1.5)
        ax1.text(tick, 1.62, str(tick), ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax1.hlines(2.02, 7.0 - cd_7, 7.0, color=CORAL, lw=2.5)
    ax1.vlines([7.0 - cd_7, 7.0], 1.90, 2.14, color=CORAL, lw=1.8)
    ax1.text(7.0 - cd_7 / 2, 2.18, f"CD = {cd_7:.3f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=CORAL)

    vals = ordered.values; keys = list(ordered.index)
    for idx, (k, v) in enumerate(zip(keys, vals)):
        y_row = -0.35 - idx * 0.56
        col = NAVY if "S7_" in k else (TEAL if "S6_" in k else "#334155")
        ax1.plot([v, v], [1.35, y_row], color=col, lw=1.4, linestyle=":")
        ax1.scatter([v], [1.35], color=col, s=55, zorder=5)
        ax1.text(v - 0.14, y_row, f"{short_names[k]} ({v:.2f})", ha="left", va="center",
                 fontsize=8.4, fontweight="bold" if ("S7_" in k or "S6_" in k) else "normal", color=col)
    cliques = []
    for i in range(len(vals)):
        j = i
        while j + 1 < len(vals) and (vals[j + 1] - vals[i]) <= cd_7 + 1e-9:
            j += 1
        if j > i and not any(ci <= i and j <= cj for ci, cj in cliques):
            cliques.append((i, j))
    for ci, (s_i, e_i) in enumerate(cliques):
        ax1.hlines(0.92 - ci * 0.28, vals[s_i] - 0.08, vals[e_i] + 0.08, color="#0F172A", lw=3.2)
    ax1.set_title(f"(a) Friedman-Nemenyi CD on F1 (n = 60, p = {p_7:.2e})", fontsize=10.5, fontweight="bold", pad=8)
    ax1.axis("off")

    ax2 = axes[1]; y_f = np.arange(len(shap_fram))
    ax2.barh(y_f, shap_fram["mean_abs_shap"], height=0.58, color=NAVY, zorder=3)
    for yi, (_, row) in enumerate(shap_fram.iterrows()):
        ax2.text(row["mean_abs_shap"] + 0.015, yi, f"{row['mean_abs_shap']:.3f} ({row['bmaov3_selection_pct']:.0f}% sel.)",
                 va="center", ha="left", fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.invert_yaxis(); ax2.set_yticks(y_f); ax2.set_yticklabels(shap_fram["feature"], fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Mean |SHAP| Impact (and BMAO Frequency)", fontsize=9.8, fontweight="bold"); ax2.set_xlim(0, 1.12)
    ax2.set_title("(b) Framingham Consensus Biomarkers (SHAP)", fontsize=10.5, fontweight="bold", pad=8); style_clean_ax(ax2, "x")

    ax3 = axes[2]; x3 = np.arange(3); w3 = 0.34
    b_fnr = ax3.bar(x3 - w3 / 2, clin["FNR (%)"].values, width=w3, color=CORAL, label="False Negative Rate (%)", zorder=3)
    b_npv = ax3.bar(x3 + w3 / 2, clin["NPV (%)"].values, width=w3, color=TEAL, label="Negative Predictive Value (%)", zorder=3)
    for b in b_fnr:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=CORAL)
    for b in b_npv:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=TEAL)
    ax3.set_xticks(x3); ax3.set_xticklabels(["No Imbalance\n(C1, C2, C4)", "C7: Joint-3\n(51.7% FR)", "C6: HPO+Imb\n(0% FR)"], fontsize=9.0, fontweight="bold")
    ax3.set_ylabel("Pooled Clinical Rate (%)", fontsize=10.2, fontweight="bold"); ax3.set_ylim(0, 122)
    ax3.set_title("(c) Clinical Screening Safety (6 Imbalanced Cohorts)", fontsize=10.5, fontweight="bold", pad=8)
    ax3.legend(loc="upper right", frameon=True, fontsize=8.6); style_clean_ax(ax3, "y")
    save_both(fig, 8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)

    ensure_stats_and_xai()

    info = json.loads((ROOT / "data" / "info.json").read_text(encoding="utf-8"))
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results" / "worker_0*_results.csv")))], ignore_index=True)
    extra = pd.read_csv(ROOT / "results" / "extra_joint3_pmgsgo_clfhpo_results.csv")

    print("Exporting standard-metric manuscript tables to results/manuscript_reproducibility/ ...")
    vm = compute_and_export_tables(df, extra, info)

    print("Generating 8 clean publication figures (SVG + 300 DPI PNG) ...")
    build_fig1()
    build_fig2()
    build_fig3(vm)
    build_fig4(vm)
    build_fig5(vm)
    build_fig6(vm)
    build_fig7(df, vm)
    build_fig8(df)

    print(f"Done! All tables & figures saved under: {OUT_DIR}")


if __name__ == "__main__":
    main()
