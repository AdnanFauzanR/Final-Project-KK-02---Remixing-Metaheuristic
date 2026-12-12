"""Generate 16 publication- & PPT-ready charts across 5 analytical sections into one folder."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Global Styling & Constants
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

METRIC_COLS: List[Tuple[str, str]] = [
    ("test_average_precision", "AP (%)"),
    ("test_balanced_accuracy", "BA (%)"),
    ("test_recall", "Recall+ (%)"),
    ("test_specificity", "Recall- (%)"),
    ("test_f1", "F1-Score (%)"),
]
METRIC_NAMES = [lbl for _, lbl in METRIC_COLS]
METRIC_COLORS = {
    "AP (%)": "#1f77b4",
    "BA (%)": "#2ca02c",
    "Recall+ (%)": "#ff7f0e",
    "Recall- (%)": "#9467bd",
    "F1-Score (%)": "#d62728",
}

FIT_ORDER = ["FIT_PROPOSED_001", "FIT_BA_ONLY", "FIT_AP_ONLY", "FIT_ACC_ONLY"]
FIT_LABELS = {
    "FIT_PROPOSED_001": "Proposed\n(0.495 AP + 0.495 BA\n+ 0.01 FS)",
    "FIT_BA_ONLY": "BA Only\n(w_f = 0.01)",
    "FIT_AP_ONLY": "AP Only\n(w_f = 0.01)",
    "FIT_ACC_ONLY": "Accuracy Only\n(w_f = 0.01)",
}
FIT_SHORT = {
    "FIT_PROPOSED_001": "Proposed (AP+BA+FS)",
    "FIT_BA_ONLY": "BA Only",
    "FIT_AP_ONLY": "AP Only",
    "FIT_ACC_ONLY": "Accuracy Only",
}
FIT_COLORS = {
    "FIT_PROPOSED_001": "#1b9e77",
    "FIT_BA_ONLY": "#386cb0",
    "FIT_AP_ONLY": "#e6ab02",
    "FIT_ACC_ONLY": "#d95f02",
}

FS_ORDER = ["bmao_v3", "bba", "ibbsa", "ma"]
FS_LABELS = {"bmao_v3": "BMAO-V3", "bba": "BBA", "ibbsa": "IBBSA", "ma": "MA"}
FS_COLORS = {
    "bmao_v3": "#1b9e77",
    "bba": "#386cb0",
    "ibbsa": "#7570b3",
    "ma": "#e6ab02",
}

IMB_ORDER = [
    "smote_enc",
    "native_smote_routed",
    "cluster_under",
    "fast_iht",
    "smote_enc_cluster",
    "smote_enc_gower_enn",
    "adaptive_cost_sensitive",
    "threshold_calibration",
]
IMB_LABELS = {
    "smote_enc": "SMOTE-ENC",
    "native_smote_routed": "Native SMOTE (Routed)",
    "cluster_under": "Cluster Undersampling",
    "fast_iht": "Fast IHT",
    "smote_enc_cluster": "SMOTE-ENC + Cluster",
    "smote_enc_gower_enn": "SMOTE-ENC + Gower-ENN",
    "adaptive_cost_sensitive": "Adaptive Cost-Sensitive",
    "threshold_calibration": "Threshold + Calibration",
}
IMB_PARADIGM = {
    "smote_enc": "Oversampling",
    "native_smote_routed": "Oversampling",
    "cluster_under": "Undersampling",
    "fast_iht": "Undersampling",
    "smote_enc_cluster": "Hybrid",
    "smote_enc_gower_enn": "Hybrid",
    "adaptive_cost_sensitive": "Algorithm-Level",
    "threshold_calibration": "Algorithm-Level",
}
PARADIGM_ORDER = ["Oversampling", "Undersampling", "Hybrid", "Algorithm-Level"]
PARADIGM_COLORS = {
    "Oversampling": "#2b83ba",
    "Undersampling": "#d95f02",
    "Hybrid": "#1b9e77",
    "Algorithm-Level": "#7570b3",
}

IMB_OPT_ORDER = ["pmg_sgo", "std_sgo", "optuna_tpe"]
IMB_OPT_LABELS = {"pmg_sgo": "PMG-SGO", "std_sgo": "SGO", "optuna_tpe": "Optuna TPE"}
IMB_OPT_COLORS = {"pmg_sgo": "#1b9e77", "std_sgo": "#386cb0", "optuna_tpe": "#d95f02"}

CLF_ORDER = ["xgb", "cat", "stack", "rf", "svm", "knn"]
CLF_LABELS = {
    "xgb": "XGBoost",
    "cat": "CatBoost",
    "stack": "Stacking",
    "rf": "Random Forest",
    "svm": "SVM",
    "knn": "KNN",
}
CLF_COLORS = {
    "xgb": "#1b9e77",
    "cat": "#386cb0",
    "stack": "#7570b3",
    "rf": "#e6ab02",
    "svm": "#d95f02",
    "knn": "#666666",
}

BALANCE_DS = ["cleveland", "statlog", "cardio", "arrhythmia"]
IMBALANCE_DS = ["hungarian", "spectf", "myocardial", "framingham", "heart_2020", "brfss"]

BEST_7_SPECS: List[Tuple[str, str, str]] = [
    ("1_FS_Only", "S1_FS_IBBSA", "Exp 1: FS Only\n(IBBSA)"),
    ("2_HPO_Only", "S2_HPO_SGO", "Exp 2: HPO Only\n(SGO)"),
    ("3_Imb_Only", "S3_IMB_STDSGO", "Exp 3: Imb Only\n(SGO)"),
    ("4_FS_HPO", "S4_FSHPO_BMAOV3_SGO", "Exp 4: FS+HPO\n(BMAO-V3+SGO)"),
    ("5_FS_Imb", "S5_FSIMB_MA_OPTUNA", "Exp 5: FS+Imb\n(MA+Optuna)"),
    ("6_HPO_Imb", "S6_HPOIMB_SGO_OPTUNA", "Exp 6: HPO+Imb\n(SGO+Optuna)"),
    ("7_Joint3", "S7_J3_PMGSGO_BMAOV3_SGO", "Exp 7: Joint-3\n(PMG-SGO+BMAO-V3+SGO)"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_all_data(root: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    res_dir = root / "results"
    frames = [pd.read_csv(p) for p in sorted(res_dir.glob("worker_0*_results.csv"))]
    if not frames:
        raise FileNotFoundError(f"Tidak ditemukan worker_0*_results.csv di {res_dir}")
    raw = pd.concat(frames, ignore_index=True)
    raw["combo_id"] = raw["combo_id"].astype(str)
    raw["dataset"] = raw["dataset"].astype(str)
    raw["classifier"] = raw["classifier"].astype(str)
    raw["seed"] = pd.to_numeric(raw["seed"], errors="coerce").fillna(-1).astype(int)
    raw = raw.drop_duplicates(
        subset=["combo_id", "dataset", "classifier", "seed"], keep="last"
    ).reset_index(drop=True)

    df17 = raw[pd.to_numeric(raw["stage_num"], errors="coerce").between(1, 7)].copy()
    df_fit = raw[pd.to_numeric(raw["stage_num"], errors="coerce") == 8].copy()

    prop = df17[df17["combo_id"] == "S7_J3_PMGSGO_BMAOV3_SGO"].copy()
    if prop.empty:
        raise ValueError("Kombinasi S7_J3_PMGSGO_BMAOV3_SGO tidak ditemukan di data.")
    prop["combo_id"] = "FIT_PROPOSED_001"
    prop["combo_label"] = "Proposed Fitness (0.495 AP + 0.495 BA + 0.01 FS)"
    prop["stage"] = "8_Fitness_Ablation"
    prop["stage_num"] = 8
    prop["fitness_mode"] = "proposed"
    df_fit = pd.concat([prop, df_fit], ignore_index=True)
    df_fit = df_fit.drop_duplicates(
        subset=["combo_id", "dataset", "classifier", "seed"], keep="last"
    ).reset_index(drop=True)

    extra_path = res_dir / "extra_joint3_pmgsgo_clfhpo_results.csv"
    df_extra = pd.read_csv(extra_path) if extra_path.exists() else pd.DataFrame()

    for df in (df17, df_fit):
        for raw_col, pct_col in METRIC_COLS:
            df[pct_col] = df[raw_col] * 100.0
        df["Feat_Red (%)"] = df["feature_reduction_ratio"] * 100.0
        df["Composite (%)"] = 0.5 * df["AP (%)"] + 0.5 * df["BA (%)"]

    return df17, df_fit, df_extra


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.28, color="#888888")
        ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)
    return out_path


def add_header(fig: plt.Figure, title: str, subtitle: str, y_title: float = 0.99, y_sub: float = 0.935) -> None:
    fig.suptitle(title, fontsize=13, fontweight="bold", y=y_title, color="#111111")
    fig.text(0.5, y_sub, subtitle, ha="center", va="top", fontsize=9.5, color="#555555")


def grouped_bars(
    ax: plt.Axes,
    df_agg: pd.DataFrame,
    group_labels: Sequence[str],
    series_cols: Sequence[str],
    colors: Dict[str, str] | Sequence[str],
    series_display: Dict[str, str] | None = None,
    fmt: str = "{:.1f}",
    fontsize: float = 7.5,
    width_total: float = 0.78,
    ylim: Tuple[float, float] = (0, 108),
    rotate_x: float = 0,
    highlight_col: str | None = None,
    stagger_y: float = 0.0,
) -> List[mpatches.Patch]:
    n_groups = len(group_labels)
    n_series = len(series_cols)
    x = np.arange(n_groups)
    w = width_total / n_series
    handles: List[mpatches.Patch] = []

    for i, col in enumerate(series_cols):
        offset = (i - (n_series - 1) / 2.0) * w
        vals = df_agg[col].values
        color = colors[col] if isinstance(colors, dict) else colors[i]
        edge = "#111111" if (highlight_col and col == highlight_col) else "white"
        lw = 1.2 if (highlight_col and col == highlight_col) else 0.5
        bars = ax.bar(x + offset, vals, width=w * 0.92, color=color, edgecolor=edge, linewidth=lw)
        lbl = series_display.get(col, col) if series_display else col
        handles.append(mpatches.Patch(facecolor=color, edgecolor=edge, label=lbl))
        extra_stagger = stagger_y if (stagger_y > 0 and i % 2 == 1) else 0.0
        for b, v in zip(bars, vals):
            if np.isnan(v):
                continue
            va = "bottom" if v >= 0 else "top"
            pad = 0.012 * (ylim[1] - ylim[0]) + extra_stagger
            y_pos = v + pad if v >= 0 else v - pad
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                y_pos,
                fmt.format(v),
                ha="center",
                va=va,
                fontsize=fontsize,
                fontweight="bold" if (highlight_col and col == highlight_col) else "normal",
                color="#222222",
            )

    ax.set_xticks(x)
    ha = "right" if rotate_x > 0 else "center"
    ax.set_xticklabels(group_labels, rotation=rotate_x, ha=ha, fontsize=9)
    ax.set_ylim(*ylim)
    style_ax(ax, "y")
    return handles


# ---------------------------------------------------------------------------
# BAGIAN 1: UJI FITNESS EVALUATION (3 Charts)
# ---------------------------------------------------------------------------
def plot_section1_fitness(df_fit: pd.DataFrame, out_dir: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []

    # 01a: Overall 10 Dataset (5 metrics x 4 fitness)
    agg = df_fit.groupby("combo_id")[METRIC_NAMES + ["Feat_Red (%)", "opt_seconds"]].mean().loc[FIT_ORDER]
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    handles = grouped_bars(
        ax,
        agg,
        [FIT_LABELS[c] for c in FIT_ORDER],
        METRIC_NAMES,
        METRIC_COLORS,
        fmt="{:.2f}",
        fontsize=7.8,
        ylim=(0, 108),
    )
    ax.set_ylabel("Persentase (%)")
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    add_header(
        fig,
        "Uji Fitness Evaluation (w_f = 0.01): Overall 10 Dataset",
        "Perbandingan 5 metrik utama (n = 180 run/skema pada Joint-3 PMG-SGO + BMAO-V3 + SGO)",
        y_title=1.01,
        y_sub=0.955,
    )
    # Callout on Proposed (point cleanly to top of green BA bar without crossing labels)
    ax.annotate(
        "Unggul pada AP (63.64%),\nBA (76.47%), & F1 (60.13%)",
        xy=(-0.156, 79.8),
        xytext=(0.58, 93.5),
        fontsize=8.2,
        fontweight="bold",
        color="#1b9e77",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eefaf5", ec="#1b9e77", lw=1),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.2),
    )
    fig.subplots_adjust(top=0.81)
    p = save_fig(fig, out_dir, "01a_fitness_evaluation_overall.png")
    records.append({
        "file": p.name,
        "section": "1. Uji Fitness Evaluation",
        "desc": "Perbandingan 5 metrik utama (AP, BA, Recall+, Recall-, F1) untuk 4 fungsi fitness pada Overall 10 Dataset.",
        "insight": "Proposed (0.495 AP + 0.495 BA + 0.01 FS) meraih AP tertinggi (63.64%), BA tertinggi (76.47%), dan F1 tertinggi (60.13%).",
    })

    # 01b: Balance (4) vs Imbalance (6)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.7), sharey=True)
    for ax, grp, title_sub in zip(
        axes,
        ["balance", "imbalance"],
        ["Dataset Balance (4 Dataset, n = 72/skema)", "Dataset Imbalance (6 Dataset, n = 108/skema)"],
    ):
        sub = df_fit[df_fit["dataset_balance_group"] == grp]
        ag = sub.groupby("combo_id")[METRIC_NAMES].mean().loc[FIT_ORDER]
        handles = grouped_bars(
            ax,
            ag,
            [FIT_LABELS[c] for c in FIT_ORDER],
            METRIC_NAMES,
            METRIC_COLORS,
            fmt="{:.1f}",
            fontsize=6.9,
            width_total=0.82,
            ylim=(0, 115),
            stagger_y=2.6 if grp == "balance" else 0.0,
        )
        ax.set_title(title_sub, fontsize=10.5, pad=8)
        ax.set_ylabel("Persentase (%)" if grp == "balance" else "")
    imb_acc_recp = df_fit[(df_fit["dataset_balance_group"] == "imbalance") & (df_fit["combo_id"] == "FIT_ACC_ONLY")]["Recall+ (%)"].mean()
    imb_prop_recp = df_fit[(df_fit["dataset_balance_group"] == "imbalance") & (df_fit["combo_id"] == "FIT_PROPOSED_001")]["Recall+ (%)"].mean()
    imb_prop_ap = df_fit[(df_fit["dataset_balance_group"] == "imbalance") & (df_fit["combo_id"] == "FIT_PROPOSED_001")]["AP (%)"].mean()
    axes[1].annotate(
        f"Bias mayoritas: Recall+ jatuh\nke {imb_acc_recp:.1f}% pada Accuracy Only",
        xy=(3.0, imb_acc_recp + 4.0),
        xytext=(1.70, 102.5),
        fontsize=8.1,
        fontweight="bold",
        color="#b23a00",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff4ed", ec="#d95f02", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2),
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=5,
        frameon=False,
        fontsize=9.2,
    )
    add_header(
        fig,
        "Uji Fitness Evaluation: Dataset Balance vs Imbalance",
        "Menguji ketahanan fungsi fitness pada 4 dataset seimbang vs 6 dataset tidak seimbang",
        y_title=0.99,
        y_sub=0.94,
    )
    fig.subplots_adjust(top=0.77, wspace=0.08)
    p = save_fig(fig, out_dir, "01b_fitness_evaluation_balance_vs_imbalance.png")
    records.append({
        "file": p.name,
        "section": "1. Uji Fitness Evaluation",
        "desc": "Perbandingan 5 metrik untuk 4 fungsi fitness yang dipisah antara 4 dataset Balance dan 6 dataset Imbalance.",
        "insight": f"Pada dataset Imbalance, Accuracy Only menghasilkan Recall+ sangat rendah ({imb_acc_recp:.1f}%), sedangkan Proposed menjaga Recall+ ({imb_prop_recp:.1f}%) & AP terbaik ({imb_prop_ap:.1f}%).",
    })

    # 01c: Recall+ vs Recall- trade-off on Imbalance + Feature Reduction & Runtime
    fig = plt.figure(figsize=(14.4, 5.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1, 1], hspace=0.46, wspace=0.38)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_top_r = fig.add_subplot(gs[0, 1])
    ax_bot_r = fig.add_subplot(gs[1, 1])

    imb_fit = df_fit[df_fit["dataset_balance_group"] == "imbalance"].groupby("combo_id")[
        ["Recall+ (%)", "Recall- (%)", "BA (%)", "AP (%)"]
    ].mean().loc[FIT_ORDER]
    handles = grouped_bars(
        ax_left,
        imb_fit,
        [FIT_LABELS[c] for c in FIT_ORDER],
        ["Recall+ (%)", "Recall- (%)", "BA (%)"],
        METRIC_COLORS,
        fmt="{:.1f}",
        fontsize=8.2,
        ylim=(0, 110),
    )
    ax_left.set_title("Trade-Off Recall+ vs Recall- pada Dataset Imbalance (6)", fontsize=10.5, pad=10)
    ax_left.set_ylabel("Persentase (%)")
    ax_left.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.9, fontsize=8.5, ncol=3)

    ov_fit = df_fit.groupby("combo_id")[["Feat_Red (%)", "opt_seconds"]].mean().loc[FIT_ORDER]
    y_pos = np.arange(len(FIT_ORDER))
    colors_fit = [FIT_COLORS[c] for c in FIT_ORDER]
    bars_fr = ax_top_r.barh(y_pos, ov_fit["Feat_Red (%)"], color=colors_fit, height=0.58, edgecolor="white")
    ax_top_r.set_yticks(y_pos)
    ax_top_r.set_yticklabels([FIT_SHORT[c] for c in FIT_ORDER], fontsize=8.8)
    ax_top_r.invert_yaxis()
    ax_top_r.set_xlim(0, 76)
    ax_top_r.set_title("Rata-Rata Reduksi Fitur (%) — Overall 10 Dataset", fontsize=10, pad=6)
    style_ax(ax_top_r, "x")
    for b, v in zip(bars_fr, ov_fit["Feat_Red (%)"]):
        ax_top_r.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")

    bars_sec = ax_bot_r.barh(y_pos, ov_fit["opt_seconds"], color=colors_fit, height=0.58, edgecolor="white")
    ax_bot_r.set_yticks(y_pos)
    ax_bot_r.set_yticklabels([FIT_SHORT[c] for c in FIT_ORDER], fontsize=8.8)
    ax_bot_r.invert_yaxis()
    ax_bot_r.set_xlim(0, 78)
    ax_bot_r.set_title("Rata-Rata Waktu Optimasi per 1 Run (detik)", fontsize=10, pad=6)
    ax_bot_r.set_xlabel("Detik / Run")
    style_ax(ax_bot_r, "x")
    for b, v in zip(bars_sec, ov_fit["opt_seconds"]):
        ax_bot_r.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.2f} s", va="center", fontsize=8.5, fontweight="bold")

    add_header(
        fig,
        "Analisis Trade-Off Fitness: Sensitivitas Imbalance, Reduksi Fitur & Waktu",
        "Mengapa Accuracy Only tidak cocok untuk data medis tidak seimbang dan efisiensi Proposed Fitness",
        y_title=1.01,
        y_sub=0.95,
    )
    fig.subplots_adjust(top=0.83)
    p = save_fig(fig, out_dir, "01c_fitness_tradeoff_recall_and_reduction.png")
    records.append({
        "file": p.name,
        "section": "1. Uji Fitness Evaluation",
        "desc": "Trade-off Recall+ vs Recall- pada dataset Imbalance serta perbandingan reduksi fitur dan waktu optimasi per run.",
        "insight": f"Accuracy Only memang memangkas fitur paling agresif (62.74%) namun gagal mendeteksi kelas positif pada data imbalance (Recall+ {imb_acc_recp:.1f}% vs {imb_prop_recp:.1f}% pada Proposed).",
    })
    return records


# ---------------------------------------------------------------------------
# BAGIAN 2: UJI BERDASARKAN FEATURE SELECTION (4 Feature Selection) (3 Charts)
# ---------------------------------------------------------------------------
def plot_section2_fs(df17: pd.DataFrame, out_dir: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    fs_df = df17[df17["fs_opt"] != "none"].copy()

    # 02a: Overall 5 metrics + Feat Red + Runtime
    agg = fs_df.groupby("fs_opt")[METRIC_NAMES + ["Feat_Red (%)", "opt_seconds"]].mean().loc[FS_ORDER]
    fig = plt.figure(figsize=(14.2, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], hspace=0.45, wspace=0.22)
    ax_l = fig.add_subplot(gs[:, 0])
    ax_tr = fig.add_subplot(gs[0, 1])
    ax_br = fig.add_subplot(gs[1, 1])

    handles = grouped_bars(
        ax_l,
        agg,
        [FS_LABELS[f] for f in FS_ORDER],
        METRIC_NAMES,
        METRIC_COLORS,
        fmt="{:.2f}",
        fontsize=7.3,
        ylim=(0, 106),
    )
    ax_l.set_title("5 Metrik Evaluasi Rata-Rata Across Semua Tahap FS (n = 1.440 / Metode)", fontsize=10.5, pad=10)
    ax_l.set_ylabel("Persentase (%)")
    ax_l.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=5, frameon=False, fontsize=8.3)

    y_pos = np.arange(len(FS_ORDER))
    c_fs = [FS_COLORS[f] for f in FS_ORDER]

    b1 = ax_tr.barh(y_pos, agg["Feat_Red (%)"], color=c_fs, height=0.58)
    ax_tr.set_yticks(y_pos)
    ax_tr.set_yticklabels([FS_LABELS[f] for f in FS_ORDER], fontsize=9, fontweight="bold")
    ax_tr.invert_yaxis()
    ax_tr.set_xlim(0, 62)
    ax_tr.set_title("Reduksi Fitur Rata-Rata (%)", fontsize=10, pad=6)
    style_ax(ax_tr, "x")
    for b, v in zip(b1, agg["Feat_Red (%)"]):
        ax_tr.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")

    b2 = ax_br.barh(y_pos, agg["opt_seconds"], color=c_fs, height=0.58)
    ax_br.set_yticks(y_pos)
    ax_br.set_yticklabels([FS_LABELS[f] for f in FS_ORDER], fontsize=9, fontweight="bold")
    ax_br.invert_yaxis()
    ax_br.set_xlim(0, 142)
    ax_br.set_title("Waktu Optimasi Rata-Rata (detik / run)", fontsize=10, pad=6)
    ax_br.set_xlabel("Detik / Run")
    style_ax(ax_br, "x")
    for b, v in zip(b2, agg["opt_seconds"]):
        ax_br.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.2f} s", va="center", fontsize=8.5, fontweight="bold")

    add_header(
        fig,
        "Uji 4 Metode Feature Selection: Performa, Reduksi Fitur & Efisiensi Waktu",
        "Agregasi seluruh eksperimen berbasis Feature Selection (Stage 1, 4, 5, dan 7; total 5.760 run)",
        y_title=1.01,
        y_sub=0.95,
    )
    fig.subplots_adjust(top=0.82)
    p = save_fig(fig, out_dir, "02a_fs_4metode_overall_5metrics_dan_reduksi.png")
    records.append({
        "file": p.name,
        "section": "2. Uji Feature Selection (4 Metode)",
        "desc": "Perbandingan 4 optimizer Feature Selection (BMAO-V3, BBA, IBBSA, MA) pada 5 metrik, rasio reduksi fitur, dan waktu eksekusi.",
        "insight": "BMAO-V3 unggul di AP (62.44%), BA (74.29%), F1 (57.57%), reduksi fitur tertinggi (52.05%), sekaligus waktu tercepat (82.17 detik/run).",
    })

    # 02b: 2x2 across 4 FS stages
    fs_stages = ["1_FS_Only", "4_FS_HPO", "5_FS_Imb", "7_Joint3"]
    fs_stage_lbls = ["1_FS_Only", "4_FS_HPO", "5_FS_Imb", "7_Joint3"]
    piv_ap = fs_df.pivot_table(index="stage", columns="fs_opt", values="AP (%)").loc[fs_stages, FS_ORDER]
    piv_ba = fs_df.pivot_table(index="stage", columns="fs_opt", values="BA (%)").loc[fs_stages, FS_ORDER]
    piv_f1 = fs_df.pivot_table(index="stage", columns="fs_opt", values="F1-Score (%)").loc[fs_stages, FS_ORDER]
    piv_fr = fs_df.pivot_table(index="stage", columns="fs_opt", values="Feat_Red (%)").loc[fs_stages, FS_ORDER]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 8.6))
    panels = [
        (axes[0, 0], piv_ap, "AP (%) — Zoomed Scale [58–66%]", (58.0, 66.0), "{:.2f}", 0.42),
        (axes[0, 1], piv_ba, "Balanced Accuracy / BA (%) — Zoomed [66–79%]", (66.0, 79.0), "{:.2f}", 0.65),
        (axes[1, 0], piv_f1, "F1-Score (%) — Zoomed Scale [48–63%]", (48.0, 63.0), "{:.2f}", 0.72),
        (axes[1, 1], piv_fr, "Reduksi Fitur (%) — [40–58%]", (40.0, 58.0), "{:.1f}", 0.0),
    ]
    for ax, piv, ttl, ylim, fmt, stag in panels:
        handles = grouped_bars(
            ax,
            piv,
            fs_stage_lbls,
            FS_ORDER,
            FS_COLORS,
            series_display=FS_LABELS,
            fmt=fmt,
            fontsize=6.9,
            width_total=0.83,
            ylim=ylim,
            stagger_y=stag,
        )
        ax.set_title(ttl, fontsize=10.5, pad=8)
        ax.set_ylabel("Persentase (%)")

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=4,
        frameon=False,
        fontsize=9.8,
    )
    add_header(
        fig,
        "Perbandingan 4 Metode Feature Selection di Setiap Tahap Eksperimen",
        "Evolusi performa dan konsistensi reduksi fitur BMAO-V3, BBA, IBBSA, dan MA dari Stage 1 hingga Stage 7",
        y_title=0.985,
        y_sub=0.945,
    )
    fig.subplots_adjust(top=0.84, hspace=0.30, wspace=0.18)
    p = save_fig(fig, out_dir, "02b_fs_4metode_per_stage.png")
    records.append({
        "file": p.name,
        "section": "2. Uji Feature Selection (4 Metode)",
        "desc": "Perbandingan 4 metode FS di masing-masing tahap (1_FS_Only, 4_FS_HPO, 5_FS_Imb, 7_Joint3) pada AP, BA, F1, dan Reduksi Fitur.",
        "insight": "BMAO-V3 konsisten memimpin reduksi fitur di keempat tahap (51.29%–53.55%) sambil tetap kompetitif atau terbaik di AP, BA, dan F1.",
    })

    # 02c: High (>=15F, 6 datasets) vs Low (<=13F, 4 datasets)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5), sharey=True)
    cols_show = ["AP (%)", "BA (%)", "F1-Score (%)", "Feat_Red (%)"]
    cols_disp = {**{c: c for c in cols_show}, "Feat_Red (%)": "Reduksi Fitur (%)"}
    c_cols = {**METRIC_COLORS, "Feat_Red (%)": "#17becf"}
    for ax, grp, ttl in zip(
        axes,
        ["high_6 (>=15F)", "low_4 (<=13F)"],
        ["Dataset Fitur Tinggi (>=15 Fitur, 6 Dataset)", "Dataset Fitur Rendah (<=13 Fitur, 4 Dataset)"],
    ):
        sub = fs_df[fs_df["dataset_feat_group_6_4"] == grp]
        ag = sub.groupby("fs_opt")[cols_show].mean().loc[FS_ORDER]
        handles = grouped_bars(
            ax,
            ag,
            [FS_LABELS[f] for f in FS_ORDER],
            cols_show,
            c_cols,
            series_display=cols_disp,
            fmt="{:.2f}",
            fontsize=6.9,
            width_total=0.82,
            ylim=(0, 100),
            stagger_y=2.2 if grp.startswith("low") else 0.0,
        )
        ax.set_title(ttl, fontsize=10.5, pad=8)
        ax.set_ylabel("Persentase (%)" if grp.startswith("high") else "")

    axes[0].annotate(
        "Pemangkasan fitur tertinggi\n55.42% pada fitur dimensi tinggi",
        xy=(0.27, 55.42),
        xytext=(0.75, 82.0),
        fontsize=8.2,
        fontweight="bold",
        color="#0e7490",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfeff", ec="#17becf", lw=1),
        arrowprops=dict(arrowstyle="->", color="#0e7490", lw=1.2),
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=4,
        frameon=False,
        fontsize=9.5,
    )
    add_header(
        fig,
        "Uji 4 Metode Feature Selection: Dataset Fitur Tinggi (6) vs Fitur Rendah (4)",
        "Stratifikasi rasio 6:4 jumlah fitur awal (n = 864/FS untuk >=15F; n = 576/FS untuk <=13F)",
        y_title=0.99,
        y_sub=0.94,
    )
    fig.subplots_adjust(top=0.77, wspace=0.08)
    p = save_fig(fig, out_dir, "02c_fs_4metode_fitur_tinggi_vs_rendah.png")
    records.append({
        "file": p.name,
        "section": "2. Uji Feature Selection (4 Metode)",
        "desc": "Perbandingan AP, BA, F1-Score, dan Reduksi Fitur 4 metode FS pada kelompok Fitur Tinggi (>=15F) vs Fitur Rendah (<=13F).",
        "insight": "Pada dataset Fitur Tinggi (>=15F), BMAO-V3 memangkas 55.42% fitur (vs 47.95%–48.64% metode lain) dengan F1 dan BA tertinggi.",
    })
    return records


# ---------------------------------------------------------------------------
# BAGIAN 3: UJI METHOD IMBALANCE (8 Metode, Imbalance & Balance) (3 Charts)
# ---------------------------------------------------------------------------
def plot_section3_imbalance(df17: pd.DataFrame, out_dir: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    imb_df = df17[df17["imb_method"] != "none"].copy()
    noimb_df = df17[df17["imb_method"] == "none"].copy()

    # 03a: 8 Methods Performance on Imbalance (6) vs Balance (4)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), sharey=True)
    y_pos = np.arange(len(IMB_ORDER))
    bar_h = 0.25
    show_m = ["AP (%)", "BA (%)", "F1-Score (%)"]

    for ax, grp, ttl in zip(
        axes,
        ["imbalance", "balance"],
        ["Dataset Imbalance (6 Dataset)", "Dataset Balance (4 Dataset)"],
    ):
        sub = imb_df[imb_df["dataset_balance_group"] == grp]
        ag = sub.groupby("imb_method")[show_m].mean().reindex(IMB_ORDER)
        cnts = sub.groupby("imb_method").size().reindex(IMB_ORDER).fillna(0).astype(int)
        base = noimb_df[noimb_df["dataset_balance_group"] == grp][show_m].mean()

        # Subtle paradigm shading
        for idx, start, end in [(0, -0.5, 1.5), (1, 1.5, 3.5), (2, 3.5, 5.5), (3, 5.5, 7.5)]:
            if idx % 2 == 0:
                ax.axhspan(start, end, color="#f4f6f9", zorder=0)
            if end < 7.5:
                ax.axhline(end, color="#cccccc", linestyle="-", linewidth=0.7, zorder=1)

        for mi, mcol in enumerate(show_m):
            offset = (mi - 1) * bar_h
            vals = ag[mcol].values
            bars = ax.barh(
                y_pos + offset,
                vals,
                height=bar_h * 0.9,
                color=METRIC_COLORS[mcol],
                edgecolor="white",
                label=mcol if grp == "imbalance" else None,
                zorder=3,
            )
            for b, v in zip(bars, vals):
                if np.isnan(v):
                    continue
                ax.text(v + 0.7, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=7.3, zorder=4)

        # Reference lines for No-Imbalance baseline (placed cleanly outside bar range)
        ax.axvline(base["AP (%)"], color=METRIC_COLORS["AP (%)"], linestyle=":", linewidth=1.3, zorder=2)
        ax.axvline(base["BA (%)"], color=METRIC_COLORS["BA (%)"], linestyle="--", linewidth=1.3, zorder=2)
        ax.text(
            base["BA (%)"] + 0.8, -0.78, f"No-Imb BA={base['BA (%)']:.1f}%",
            fontsize=7.4, color=METRIC_COLORS["BA (%)"], fontweight="bold", va="center",
        )
        ax.text(
            base["AP (%)"] + 0.8, 7.82, f"No-Imb AP={base['AP (%)']:.1f}%",
            fontsize=7.4, color=METRIC_COLORS["AP (%)"], fontweight="bold", va="center",
        )

        # Annotate counts cleanly at far right
        for idx, meth in enumerate(IMB_ORDER):
            ax.text(101.5, idx, f"n={cnts[meth]}", va="center", ha="left", fontsize=7.8, color="#555555")

        ax.set_xlim(0, 113)
        ax.set_ylim(8.2, -1.15)
        ax.set_title(ttl, fontsize=10.8, pad=8)
        ax.set_xlabel("Persentase (%)")
        style_ax(ax, "x")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{IMB_LABELS[m]}\n[{IMB_PARADIGM[m]}]" for m in IMB_ORDER], fontsize=8.7)

    handles = [mpatches.Patch(facecolor=METRIC_COLORS[m], label=m) for m in show_m]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=3, frameon=False, fontsize=9.5)
    add_header(
        fig,
        "Uji 8 Metode Imbalance: Performa pada Dataset Imbalance (6) vs Balance (4)",
        "Metrik rata-rata saat metode terpilih oleh optimizer (Stage 3, 5, 6, 7); garis putus-putus = baseline tanpa imbalance handling",
        y_title=0.985,
        y_sub=0.945,
    )
    fig.subplots_adjust(top=0.83, wspace=0.14)
    p = save_fig(fig, out_dir, "03a_imbalance_8metode_imbalance_vs_balance_metrics.png")
    records.append({
        "file": p.name,
        "section": "3. Uji Method Imbalance (8 Metode)",
        "desc": "Perbandingan AP, BA, dan F1-Score seluruh 8 metode imbalance pada kelompok Dataset Imbalance (6) dan Balance (4) lengkap dengan garis baseline No-Imbalance.",
        "insight": "Pada Imbalance (6), seluruh metode meningkatkan BA jauh melampaui baseline No-Imbalance (61.7%); SMOTE-ENC mencatat AP 71.0% & F1 63.0%, sementara pada Balance (4) SMOTE-ENC + Cluster & Cluster Undersampling stabil di >84% AP.",
    })

    # 03b: Selection Frequency (%) & Paradigm Share (Balance vs Imbalance)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    tot_imb = len(imb_df[imb_df["dataset_balance_group"] == "imbalance"])
    tot_bal = len(imb_df[imb_df["dataset_balance_group"] == "balance"])
    cnt_imb = imb_df[imb_df["dataset_balance_group"] == "imbalance"]["imb_method"].value_counts().reindex(IMB_ORDER).fillna(0)
    cnt_bal = imb_df[imb_df["dataset_balance_group"] == "balance"]["imb_method"].value_counts().reindex(IMB_ORDER).fillna(0)
    pct_imb = 100.0 * cnt_imb / tot_imb
    pct_bal = 100.0 * cnt_bal / tot_bal

    y_pos = np.arange(len(IMB_ORDER))
    h = 0.36
    b_i = ax_l.barh(y_pos - h / 2, pct_imb.values, height=h, color="#d95f02", label=f"Dataset Imbalance (n={tot_imb})")
    b_b = ax_l.barh(y_pos + h / 2, pct_bal.values, height=h, color="#2b83ba", label=f"Dataset Balance (n={tot_bal})")
    for b, p_v, c_v in zip(b_i, pct_imb.values, cnt_imb.values):
        ax_l.text(p_v + 0.6, b.get_y() + b.get_height() / 2, f"{p_v:.1f}% ({int(c_v)})", va="center", fontsize=7.8, color="#9a3e00", fontweight="bold")
    for b, p_v, c_v in zip(b_b, pct_bal.values, cnt_bal.values):
        ax_l.text(p_v + 0.6, b.get_y() + b.get_height() / 2, f"{p_v:.1f}% ({int(c_v)})", va="center", fontsize=7.8, color="#1d5f8a", fontweight="bold")
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels([IMB_LABELS[m] for m in IMB_ORDER], fontsize=9)
    ax_l.invert_yaxis()
    ax_l.set_xlim(0, 44)
    ax_l.set_xlabel("Proporsi Terpilih (%)")
    ax_l.set_title("Frekuensi Terpilihnya 8 Metode Imbalance", fontsize=10.5, pad=8)
    ax_l.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)
    style_ax(ax_l, "x")

    # Right panel: 4 Paradigms
    imb_df["paradigm"] = imb_df["imb_method"].map(IMB_PARADIGM)
    p_imb = 100.0 * imb_df[imb_df["dataset_balance_group"] == "imbalance"]["paradigm"].value_counts().reindex(PARADIGM_ORDER).fillna(0) / tot_imb
    p_bal = 100.0 * imb_df[imb_df["dataset_balance_group"] == "balance"]["paradigm"].value_counts().reindex(PARADIGM_ORDER).fillna(0) / tot_bal
    par_df = pd.DataFrame({"Imbalance (6)": p_imb, "Balance (4)": p_bal})
    handles_r = grouped_bars(
        ax_r,
        par_df,
        PARADIGM_ORDER,
        ["Imbalance (6)", "Balance (4)"],
        {"Imbalance (6)": "#d95f02", "Balance (4)": "#2b83ba"},
        fmt="{:.1f}%",
        fontsize=8.3,
        ylim=(0, 62),
        rotate_x=12,
    )
    ax_r.set_title("Distribusi Pilihan 4 Paradigma Imbalance", fontsize=10.5, pad=8)
    ax_r.set_ylabel("Proporsi Terpilih (%)")
    ax_r.legend(handles=handles_r, loc="upper right", frameon=True, framealpha=0.92, fontsize=8.8)

    add_header(
        fig,
        "Preferensi Optimizer terhadap 8 Metode & 4 Paradigma Imbalance (Imbalance vs Balance)",
        "Menunjukkan bagaimana optimizer mengadaptasi strategi resampling berdasarkan karakteristik ketidakseimbangan dataset",
        y_title=0.99,
        y_sub=0.94,
    )
    fig.subplots_adjust(top=0.81, wspace=0.22)
    p = save_fig(fig, out_dir, "03b_imbalance_8metode_frekuensi_pilihan_bal_vs_imb.png")
    records.append({
        "file": p.name,
        "section": "3. Uji Method Imbalance (8 Metode)",
        "desc": "Frekuensi terpilihnya masing-masing 8 metode dan 4 paradigma imbalance pada kelompok Imbalance (6) vs Balance (4).",
        "insight": "Pada dataset Imbalance (6), Undersampling dominan (51.0%, terutama Fast IHT 34.8%) karena efisiensi pada dataset besar; pada Balance (4), Oversampling dominan (39.6%, SMOTE-ENC 28.4%).",
    })

    # 03c: Recall+ vs Recall- on Imbalance (6) + 3 Imbalance Optimizers comparison
    fig = plt.figure(figsize=(14.5, 5.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.2, 0.9], hspace=0.45, wspace=0.28)
    ax_l = fig.add_subplot(gs[:, 0])
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rb = fig.add_subplot(gs[1, 1])

    imb6 = imb_df[imb_df["dataset_balance_group"] == "imbalance"].groupby("imb_method")[["Recall+ (%)", "Recall- (%)"]].mean().reindex(IMB_ORDER)
    base_noimb_recp = noimb_df[noimb_df["dataset_balance_group"] == "imbalance"]["Recall+ (%)"].mean()
    base_noimb_recn = noimb_df[noimb_df["dataset_balance_group"] == "imbalance"]["Recall- (%)"].mean()

    y_pos = np.arange(len(IMB_ORDER))
    h = 0.35
    b_rp = ax_l.barh(y_pos - h / 2, imb6["Recall+ (%)"], height=h, color=METRIC_COLORS["Recall+ (%)"], label="Recall+ (%) [Sensitivitas]")
    b_rn = ax_l.barh(y_pos + h / 2, imb6["Recall- (%)"], height=h, color=METRIC_COLORS["Recall- (%)"], label="Recall- (%) [Spesifisitas]")
    for b, v in zip(b_rp, imb6["Recall+ (%)"]):
        ax_l.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.8, fontweight="bold", color="#b85400")
    for b, v in zip(b_rn, imb6["Recall- (%)"]):
        ax_l.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.8, color="#5c3682")

    ax_l.axvline(base_noimb_recp, color=METRIC_COLORS["Recall+ (%)"], linestyle="--", linewidth=1.4)
    ax_l.text(base_noimb_recp + 1.0, -0.78, f"Baseline Tanpa Imb: Recall+ = {base_noimb_recp:.1f}%", fontsize=7.8, fontweight="bold", color="#b85400",
              va="center", bbox=dict(boxstyle="round,pad=0.2", fc="#fff8ef", ec="#ff7f0e", lw=0.8))
    ax_l.axvline(base_noimb_recn, color=METRIC_COLORS["Recall- (%)"], linestyle=":", linewidth=1.3)
    ax_l.text(base_noimb_recn - 1.0, -0.78, f"No-Imb Rec- = {base_noimb_recn:.1f}%", fontsize=7.5, fontweight="bold", color="#5c3682", ha="right", va="center")
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels([IMB_LABELS[m] for m in IMB_ORDER], fontsize=8.8)
    ax_l.set_ylim(7.75, -1.25)
    ax_l.set_xlim(0, 102)
    ax_l.set_xlabel("Persentase (%)")
    ax_l.set_title("Recall+ vs Recall- pada Dataset Imbalance (6)", fontsize=10.5, pad=24)
    ax_l.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8.5)
    style_ax(ax_l, "x")

    # Right-top: 3 Optimizers (AP, BA, F1 on Imbalance vs Balance)
    opt_agg = imb_df.groupby(["dataset_balance_group", "imb_opt"])[["AP (%)", "BA (%)", "F1-Score (%)", "opt_seconds"]].mean()
    opt_plot_df = pd.DataFrame({
        "Imb: AP (%)": [opt_agg.loc[("imbalance", o), "AP (%)"] for o in IMB_OPT_ORDER],
        "Imb: BA (%)": [opt_agg.loc[("imbalance", o), "BA (%)"] for o in IMB_OPT_ORDER],
        "Bal: AP (%)": [opt_agg.loc[("balance", o), "AP (%)"] for o in IMB_OPT_ORDER],
        "Bal: BA (%)": [opt_agg.loc[("balance", o), "BA (%)"] for o in IMB_OPT_ORDER],
    }, index=IMB_OPT_ORDER)
    h_opt = grouped_bars(
        ax_rt,
        opt_plot_df,
        [IMB_OPT_LABELS[o] for o in IMB_OPT_ORDER],
        ["Imb: AP (%)", "Imb: BA (%)", "Bal: AP (%)", "Bal: BA (%)"],
        {"Imb: AP (%)": "#e6550d", "Imb: BA (%)": "#fd8d3c", "Bal: AP (%)": "#2b83ba", "Bal: BA (%)": "#6baed6"},
        fmt="{:.1f}",
        fontsize=7.3,
        ylim=(35, 109),
    )
    ax_rt.set_title("Performa 3 Optimizer Imbalance (Imb vs Bal)", fontsize=10, pad=8)
    ax_rt.set_ylabel("Persentase (%)")
    ax_rt.legend(handles=h_opt, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=7.6)

    # Right-bottom: Runtime of 3 Optimizers on Balance vs Imbalance
    rt_df = pd.DataFrame({
        "Imbalance (6)": [opt_agg.loc[("imbalance", o), "opt_seconds"] for o in IMB_OPT_ORDER],
        "Balance (4)": [opt_agg.loc[("balance", o), "opt_seconds"] for o in IMB_OPT_ORDER],
    }, index=IMB_OPT_ORDER)
    h_rt = grouped_bars(
        ax_rb,
        rt_df,
        [IMB_OPT_LABELS[o] for o in IMB_OPT_ORDER],
        ["Imbalance (6)", "Balance (4)"],
        {"Imbalance (6)": "#d95f02", "Balance (4)": "#2b83ba"},
        fmt="{:.1f}s",
        fontsize=7.8,
        ylim=(0, 150),
    )
    ax_rb.set_title("Rata-Rata Waktu Optimizer Imbalance (detik / run)", fontsize=10, pad=6)
    ax_rb.set_ylabel("Detik / Run")
    ax_rb.legend(handles=h_rt, loc="upper left", frameon=False, fontsize=8)

    add_header(
        fig,
        "Dampak Imbalance Handling pada Recall+ serta Perbandingan 3 Optimizer Imbalance",
        "Kenaikan drastis Recall+ (>66–77% vs 27.4% tanpa imbalance) dan keunggulan kecepatan PMG-SGO",
        y_title=0.995,
        y_sub=0.945,
    )
    fig.subplots_adjust(top=0.82)
    p = save_fig(fig, out_dir, "03c_imbalance_8metode_recall_tradeoff_dan_optimizer.png")
    records.append({
        "file": p.name,
        "section": "3. Uji Method Imbalance (8 Metode)",
        "desc": "Perbandingan Recall+ vs Recall- 8 metode pada dataset Imbalance (6) serta performa dan waktu 3 optimizer imbalance (PMG-SGO, SGO, Optuna).",
        "insight": "Imbalance handling melambungkan Recall+ dari 27.4% menjadi 66–77%, sementara PMG-SGO unggul efisiensi waktu (92.5s di Imbalance, 51.5s di Balance) dengan performa setara SGO/Optuna.",
    })
    return records


# ---------------------------------------------------------------------------
# BAGIAN 4: UJI HPO PADA 6 CLASSIFIER (3 Charts)
# ---------------------------------------------------------------------------
def plot_section4_hpo(df17: pd.DataFrame, df_extra: pd.DataFrame, out_dir: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []

    # 04a: Stage 2 (HPO Only) 5 metrics + runtime across 6 classifiers
    s2 = df17[df17["stage_num"] == 2].copy()
    agg2 = s2.groupby("classifier")[METRIC_NAMES + ["opt_seconds", "Composite (%)"]].mean().loc[CLF_ORDER]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.65, 1.0]})
    handles = grouped_bars(
        ax_l,
        agg2,
        [CLF_LABELS[c] for c in CLF_ORDER],
        METRIC_NAMES,
        METRIC_COLORS,
        fmt="{:.1f}",
        fontsize=7.5,
        ylim=(0, 108),
    )
    ax_l.set_title("5 Metrik Evaluasi 6 Classifier — Stage 2: HPO Only (n = 30 / classifier)", fontsize=10.5, pad=8)
    ax_l.set_ylabel("Persentase (%)")
    ax_l.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=5, frameon=False, fontsize=8.5)

    y_pos = np.arange(len(CLF_ORDER))
    c_clf = [CLF_COLORS[c] for c in CLF_ORDER]
    bars_t = ax_r.barh(y_pos, agg2["opt_seconds"], color=c_clf, height=0.58)
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels([CLF_LABELS[c] for c in CLF_ORDER], fontsize=9.2, fontweight="bold")
    ax_r.invert_yaxis()
    ax_r.set_xlim(0, 495)
    ax_r.set_xlabel("Detik / Run")
    ax_r.set_title("Waktu HPO Rata-Rata per 1 Run (Stage 2)", fontsize=10.5, pad=8)
    style_ax(ax_r, "x")
    for b, v in zip(bars_t, agg2["opt_seconds"]):
        ax_r.text(v + 6.0, b.get_y() + b.get_height() / 2, f"{v:.1f} s", va="center", fontsize=8.8, fontweight="bold")

    add_header(
        fig,
        "Uji HPO (SGO) pada 6 Classifier: Performa 5 Metrik & Biaya Waktu",
        "Evaluasi Stage 2 (HPO Only) across 10 dataset × 3 seed per classifier",
        y_title=0.99,
        y_sub=0.94,
    )
    fig.subplots_adjust(top=0.81, wspace=0.22)
    p = save_fig(fig, out_dir, "04a_hpo_6classifier_stage2_5metrics.png")
    records.append({
        "file": p.name,
        "section": "4. Uji HPO pada 6 Classifier",
        "desc": "Performa 5 metrik dan waktu komputasi HPO (Stage 2) pada 6 classifier (XGBoost, CatBoost, Stacking, RF, SVM, KNN).",
        "insight": "XGBoost (BA 72.33%, F1 56.14%) & CatBoost (AP 65.20%) memimpin akurasi dengan waktu 35–60s; Stacking setara (AP 64.70%) namun paling lambat (407.9s/run).",
    })

    # 04b: Paired HPO Delta Gain (4-1, 6-3, 7-5) for AP & BA per classifier
    piv_ap = df17.pivot_table(index="classifier", columns="stage", values="AP (%)").loc[CLF_ORDER]
    piv_ba = df17.pivot_table(index="classifier", columns="stage", values="BA (%)").loc[CLF_ORDER]
    gain_ap = pd.DataFrame({
        "FS+HPO vs FS Only": piv_ap["4_FS_HPO"] - piv_ap["1_FS_Only"],
        "HPO+Imb vs Imb Only": piv_ap["6_HPO_Imb"] - piv_ap["3_Imb_Only"],
        "Joint-3 vs FS+Imb": piv_ap["7_Joint3"] - piv_ap["5_FS_Imb"],
    })
    gain_ba = pd.DataFrame({
        "FS+HPO vs FS Only": piv_ba["4_FS_HPO"] - piv_ba["1_FS_Only"],
        "HPO+Imb vs Imb Only": piv_ba["6_HPO_Imb"] - piv_ba["3_Imb_Only"],
        "Joint-3 vs FS+Imb": piv_ba["7_Joint3"] - piv_ba["5_FS_Imb"],
    })
    pair_cols = ["FS+HPO vs FS Only", "HPO+Imb vs Imb Only", "Joint-3 vs FS+Imb"]
    pair_colors = {
        "FS+HPO vs FS Only": "#386cb0",
        "HPO+Imb vs Imb Only": "#1b9e77",
        "Joint-3 vs FS+Imb": "#e6ab02",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6))
    h1 = grouped_bars(
        ax1,
        gain_ap,
        [CLF_LABELS[c] for c in CLF_ORDER],
        pair_cols,
        pair_colors,
        fmt="{:+.2f}",
        fontsize=7.1,
        width_total=0.82,
        ylim=(-1.6, 7.6),
        stagger_y=0.28,
    )
    ax1.axhline(0, color="#222222", linewidth=1.0)
    ax1.set_title("Perubahan AP (%) akibat Penambahan HPO (ΔAP)", fontsize=10.5, pad=8)
    ax1.set_ylabel("Delta AP (Poin Persentase)")

    grouped_bars(
        ax2,
        gain_ba,
        [CLF_LABELS[c] for c in CLF_ORDER],
        pair_cols,
        pair_colors,
        fmt="{:+.2f}",
        fontsize=7.1,
        width_total=0.82,
        ylim=(-1.5, 4.3),
        stagger_y=0.18,
    )
    ax2.axhline(0, color="#222222", linewidth=1.0)
    ax2.set_title("Perubahan Balanced Accuracy (%) akibat Penambahan HPO (ΔBA)", fontsize=10.5, pad=8)
    ax2.set_ylabel("Delta BA (Poin Persentase)")

    fig.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=3, frameon=False, fontsize=9.5)
    add_header(
        fig,
        "Dampak Penambahan HPO pada 6 Classifier (Perbandingan Berpasangan Tanpa vs Dengan HPO)",
        "Selisih metrik (Dengan HPO − Tanpa HPO) pada tiga skenario: FS, Imbalance, dan Joint-3",
        y_title=0.99,
        y_sub=0.94,
    )
    fig.subplots_adjust(top=0.77, wspace=0.18)
    p = save_fig(fig, out_dir, "04b_hpo_impact_tanpa_vs_dengan_hpo_6classifier.png")
    records.append({
        "file": p.name,
        "section": "4. Uji HPO pada 6 Classifier",
        "desc": "Grafik selisih berpasangan (ΔAP dan ΔBA) sebelum vs sesudah penambahan HPO pada 6 classifier di tiga konteks (FS, Imb, Joint-3).",
        "insight": "KNN paling diuntungkan oleh HPO (AP melonjak +2.57 hingga +6.12 poin, BA +1.61 hingga +3.16 poin), diikuti XGBoost (+0.89 hingga +1.57 poin AP).",
    })

    # 04c: Across all 4 HPO stages (AP & BA) + Extra Winning Classifier counts
    hpo_stages = ["2_HPO_Only", "4_FS_HPO", "6_HPO_Imb", "7_Joint3"]
    hpo_lbls = ["2_HPO_Only", "4_FS_HPO", "6_HPO_Imb", "7_Joint3"]
    p_ap = df17.pivot_table(index="stage", columns="classifier", values="AP (%)").loc[hpo_stages, CLF_ORDER]
    p_ba = df17.pivot_table(index="stage", columns="classifier", values="BA (%)").loc[hpo_stages, CLF_ORDER]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 0.85]})
    for ax, piv, ttl, ylim in [
        (ax1, p_ap, "AP (%) di 4 Tahap HPO", (48, 69)),
        (ax2, p_ba, "Balanced Accuracy (%) di 4 Tahap HPO", (64, 81)),
    ]:
        for clf in CLF_ORDER:
            ax.plot(
                hpo_lbls,
                piv[clf].values,
                marker="o",
                linewidth=2.1,
                markersize=6.5,
                color=CLF_COLORS[clf],
                label=CLF_LABELS[clf],
            )
        ax.set_ylim(*ylim)
        ax.set_title(ttl, fontsize=10.5, pad=8)
        ax.set_ylabel("Persentase (%)")
        ax.tick_params(axis="x", rotation=12)
        style_ax(ax, "y")

    # Right panel: Extra Joint-3 PMG-SGO Clf+HPO Winning Classifier counts
    if not df_extra.empty and "winning_classifier" in df_extra.columns:
        vc = df_extra["winning_classifier"].value_counts().reindex(CLF_ORDER).fillna(0).astype(int).sort_values(ascending=True)
        y_c = np.arange(len(vc))
        bars_w = ax3.barh(y_c, vc.values, color=[CLF_COLORS[c] for c in vc.index], height=0.58)
        ax3.set_yticks(y_c)
        ax3.set_yticklabels([CLF_LABELS[c] for c in vc.index], fontsize=9, fontweight="bold")
        ax3.set_xlim(0, 10.2)
        ax3.set_xlabel("Jumlah Menang (dari 30 Run)")
        ax3.set_title("Uji Extra (Clf+HPO):\nClassifier Pemenang", fontsize=10.5, pad=8)
        style_ax(ax3, "x")
        for b, v in zip(bars_w, vc.values):
            ax3.text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v} ({100*v/30:.0f}%)", va="center", fontsize=8.5, fontweight="bold")

    handles_l = [plt.Line2D([0], [0], color=CLF_COLORS[c], marker="o", lw=2.2, label=CLF_LABELS[c]) for c in CLF_ORDER]
    fig.legend(handles=handles_l, loc="upper center", bbox_to_anchor=(0.40, 0.90), ncol=6, frameon=False, fontsize=9)
    add_header(
        fig,
        "Konsistensi 6 Classifier di Seluruh Tahap HPO & Frekuensi Pemenang Joint-3 Clf+HPO",
        "Tren AP dan BA pada 4 tahap ber-HPO serta hasil kompetisi 6 classifier dalam Uji Extra (30 run)",
        y_title=0.99,
        y_sub=0.94,
    )
    fig.subplots_adjust(top=0.77, wspace=0.25)
    p = save_fig(fig, out_dir, "04c_hpo_6classifier_across_all_hpo_stages.png")
    records.append({
        "file": p.name,
        "section": "4. Uji HPO pada 6 Classifier",
        "desc": "Tren AP & BA 6 classifier di seluruh tahap ber-HPO (Stage 2, 4, 6, 7) serta frekuensi menang tiap classifier pada Uji Extra Clf+HPO.",
        "insight": "CatBoost, XGBoost, dan Stacking stabil di puncak AP/BA; pada seleksi otomatis Uji Extra, CatBoost menang 8x (27%), Stacking 7x (23%), dan RF 6x (20%).",
    })
    return records


# ---------------------------------------------------------------------------
# BAGIAN 5: UJI PERBANDINGAN OVERALL BEST DI 7 EKSPERIMEN (4 Charts)
# ---------------------------------------------------------------------------
def plot_section5_overall_best(df17: pd.DataFrame, out_dir: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    best_ids = [cid for _, cid, _ in BEST_7_SPECS]
    best_lbls = [lbl for _, _, lbl in BEST_7_SPECS]
    sub_b = df17[df17["combo_id"].isin(best_ids)].copy()

    # 05a: Overall 10 Dataset — 2-row clean layout: Top strip = Composite Score, Bottom = 5 Metrics
    agg = sub_b.groupby("combo_id")[METRIC_NAMES + ["Composite (%)", "Feat_Red (%)", "opt_seconds"]].mean().loc[best_ids]
    fig, (ax_top, ax) = plt.subplots(
        2, 1, figsize=(14.8, 6.8), sharex=True, gridspec_kw={"height_ratios": [0.36, 1.0], "hspace": 0.14}
    )

    x = np.arange(len(best_ids))
    line = ax_top.plot(
        x,
        agg["Composite (%)"].values,
        color="#1b9e77",
        marker="D",
        markersize=7.5,
        linewidth=2.3,
        label="Composite 0.5·(AP+BA)",
        zorder=5,
    )
    ax_top.set_ylim(63.5, 73.2)
    ax_top.set_ylabel("Skor (%)", fontsize=9.5)
    ax_top.set_title("Skor Komposit 0.5·(AP + BA) (%)", fontsize=10, pad=5)
    style_ax(ax_top, "y")
    for xi, comp_v in zip(x, agg["Composite (%)"].values):
        ax_top.text(
            xi,
            comp_v + 0.65,
            f"{comp_v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", fc="#eefaf5", ec="#1b9e77", lw=0.8),
        )

    handles = grouped_bars(
        ax,
        agg,
        best_lbls,
        METRIC_NAMES,
        METRIC_COLORS,
        fmt="{:.1f}",
        fontsize=7.4,
        ylim=(0, 108),
    )
    ax.set_ylabel("Persentase (%)")
    fig.legend(
        handles=handles + line,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=6,
        frameon=False,
        fontsize=9.0,
    )
    add_header(
        fig,
        "Perbandingan Overall Best di 7 Eksperimen (Overall 10 Dataset)",
        "Kombinasi terbaik per tahap berdasarkan skor komposit 0.5·(AP + BA), n = 180 run/eksperimen",
        y_title=0.985,
        y_sub=0.945,
    )
    fig.subplots_adjust(top=0.83)
    p = save_fig(fig, out_dir, "05a_overall_best_7experimen_5metrics.png")
    j3_comp = float(agg.loc["S7_J3_PMGSGO_BMAOV3_SGO", "Composite (%)"])
    s6_comp = float(agg.loc["S6_HPOIMB_SGO_OPTUNA", "Composite (%)"])
    j3_fr = float(agg.loc["S7_J3_PMGSGO_BMAOV3_SGO", "Feat_Red (%)"])
    j3_sec = float(agg.loc["S7_J3_PMGSGO_BMAOV3_SGO", "opt_seconds"])
    records.append({
        "file": p.name,
        "section": "5. Uji Overall Best 7 Eksperimen",
        "desc": "Perbandingan 5 metrik utama dan Skor Komposit 0.5·(AP+BA) untuk kombinasi terbaik di setiap tahap dari 7 eksperimen.",
        "insight": f"Exp 6 (HPO+Imb: SGO+Optuna) meraih skor komposit tertinggi ({s6_comp:.2f}%, tanpa reduksi fitur), sementara Exp 7 Joint-3 (PMG-SGO+BMAO-V3+SGO) meraih {j3_comp:.2f}% sekaligus memangkas {j3_fr:.2f}% fitur.",
    })

    # 05b: Balance (4) vs Imbalance (6) for 7 Overall Best
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.0), sharey=True)
    m4 = ["AP (%)", "BA (%)", "Recall+ (%)", "F1-Score (%)"]
    for ax, grp, ttl in zip(
        axes,
        ["balance", "imbalance"],
        ["Dataset Balance (4 Dataset, n = 72/eksperimen)", "Dataset Imbalance (6 Dataset, n = 108/eksperimen)"],
    ):
        ag = sub_b[sub_b["dataset_balance_group"] == grp].groupby("combo_id")[m4].mean().loc[best_ids]
        handles_b = grouped_bars(
            ax,
            ag,
            [lbl.replace("\n", " ") for lbl in best_lbls],
            m4,
            METRIC_COLORS,
            fmt="{:.1f}",
            fontsize=6.6,
            width_total=0.84,
            ylim=(0, 104),
            rotate_x=20,
            stagger_y=2.6 if grp == "balance" else 0.0,
        )
        ax.set_title(ttl, fontsize=10.5, pad=8)
        ax.set_ylabel("Persentase (%)" if grp == "balance" else "")

    fig.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=4, frameon=False, fontsize=9.5)
    add_header(
        fig,
        "Perbandingan Overall Best 7 Eksperimen: Dataset Balance vs Imbalance",
        "Menunjukkan lompatan AP, BA, Recall+, dan F1 pada data tidak seimbang sejak komponen Imbalance diaktifkan (Exp 3, 5, 6, 7)",
        y_title=0.99,
        y_sub=0.94,
    )
    fig.subplots_adjust(top=0.77, bottom=0.22, wspace=0.08)
    p = save_fig(fig, out_dir, "05b_overall_best_7experimen_balance_vs_imbalance.png")
    records.append({
        "file": p.name,
        "section": "5. Uji Overall Best 7 Eksperimen",
        "desc": "Performa AP, BA, Recall+, dan F1-Score dari 7 kombinasi terbaik pada kelompok Balance (4) vs Imbalance (6).",
        "insight": "Pada Imbalance (6), tahap tanpa imbalance handling (Exp 1, 2, 4) hanya mencapai BA ~61–62%, sedangkan Exp 3, 6, dan 7 melonjak ke BA 73–74% & Recall+ >71%.",
    })

    # 05c: Pareto Efficiency Scatter (Runtime vs Composite vs Feat_Red) + Horizontal Bars
    fig = plt.figure(figsize=(14.8, 5.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], hspace=0.45, wspace=0.28)
    ax_sc = fig.add_subplot(gs[:, 0])
    ax_fr = fig.add_subplot(gs[0, 1])
    ax_tm = fig.add_subplot(gs[1, 1])

    short_exp = [
        "Exp 1 (IBBSA)",
        "Exp 2 (SGO)",
        "Exp 3 (SGO)",
        "Exp 4 (BMAO-V3+SGO)",
        "Exp 5 (MA+Optuna)",
        "Exp 6 (SGO+Optuna)",
        "Exp 7 (Joint-3)",
    ]
    xs = agg["opt_seconds"].values
    ys = agg["Composite (%)"].values
    frs = agg["Feat_Red (%)"].values

    # Highlight ideal zone top-left
    ax_sc.axvspan(40, 100, ymin=0.58, ymax=0.98, color="#e9f7ef", alpha=0.65, zorder=0)
    ax_sc.text(44, 71.75, "Zona Ideal: Cepat, Skor Tinggi, & Reduksi Fitur Signifikan", fontsize=8.3, color="#1b9e77", fontweight="bold")

    sc = ax_sc.scatter(
        xs,
        ys,
        s=150 + frs * 9.0,
        c=frs,
        cmap="viridis",
        vmin=0,
        vmax=60,
        edgecolors="#111111",
        linewidths=1.3,
        alpha=0.92,
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax_sc, pad=0.02, aspect=26)
    cbar.set_label("Reduksi Fitur (%)", fontsize=9)

    offsets = [
        (10, -14),   # Exp 1
        (12, 6),     # Exp 2
        (10, 6),     # Exp 3
        (12, -14),   # Exp 4
        (-95, -22),  # Exp 5
        (22, -4),    # Exp 6 (cleanly right of point, below Zona Ideal header)
        (14, -18),   # Exp 7
    ]
    for xi, yi, frv, lbl, (dx, dy) in zip(xs, ys, frs, short_exp, offsets):
        ax_sc.annotate(
            f"{lbl}\n({yi:.2f}%, {xi:.1f}s, FR {frv:.1f}%)",
            xy=(xi, yi),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if "Exp 7" in lbl or "Exp 6" in lbl else "normal",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#aaaaaa", alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8),
            zorder=5,
        )

    ax_sc.set_xlim(35, 300)
    ax_sc.set_ylim(64.2, 72.5)
    ax_sc.set_xlabel("Rata-Rata Waktu Optimasi per 1 Run (detik)")
    ax_sc.set_ylabel("Skor Komposit 0.5·(AP + BA) (%)")
    ax_sc.set_title("Pareto Efisiensi: Kecepatan vs Performa vs Reduksi Fitur", fontsize=10.5, pad=8)
    style_ax(ax_sc, "both")

    # Right bars: Feature Reduction and Runtime
    y_pos = np.arange(len(best_ids))
    bar_colors = ["#1b9e77" if i == 6 else ("#386cb0" if i == 5 else "#8da0cb") for i in range(7)]
    b_fr = ax_fr.barh(y_pos, frs, color=bar_colors, height=0.6)
    ax_fr.set_yticks(y_pos)
    ax_fr.set_yticklabels(short_exp, fontsize=8.3)
    ax_fr.invert_yaxis()
    ax_fr.set_xlim(0, 66)
    ax_fr.set_title("Reduksi Fitur Rata-Rata (%)", fontsize=10, pad=6)
    style_ax(ax_fr, "x")
    for b, v in zip(b_fr, frs):
        ax_fr.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8, fontweight="bold")

    b_tm = ax_tm.barh(y_pos, xs, color=bar_colors, height=0.6)
    ax_tm.set_yticks(y_pos)
    ax_tm.set_yticklabels(short_exp, fontsize=8.3)
    ax_tm.invert_yaxis()
    ax_tm.set_xlim(0, 305)
    ax_tm.set_xlabel("Detik / Run")
    ax_tm.set_title("Waktu Optimasi Rata-Rata (detik / run)", fontsize=10, pad=6)
    style_ax(ax_tm, "x")
    for b, v in zip(b_tm, xs):
        ax_tm.text(v + 3.5, b.get_y() + b.get_height() / 2, f"{v:.2f} s", va="center", fontsize=8, fontweight="bold")

    add_header(
        fig,
        "Analisis Efisiensi 7 Eksperimen Terbaik: Skor Komposit, Reduksi Fitur & Runtime",
        f"Exp 7 (Joint-3 PMG-SGO + BMAO-V3 + SGO) paling efisien: tercepat ({j3_sec:.1f}s/run), reduksi fitur {j3_fr:.1f}%, dan skor {j3_comp:.2f}%",
        y_title=0.995,
        y_sub=0.945,
    )
    fig.subplots_adjust(top=0.82)
    p = save_fig(fig, out_dir, "05c_overall_best_7experimen_efisiensi_fitur_dan_waktu.png")
    records.append({
        "file": p.name,
        "section": "5. Uji Overall Best 7 Eksperimen",
        "desc": "Plot Pareto (Runtime vs Composite Score vs Reduksi Fitur) dan grafik batang reduksi fitur serta waktu komputasi dari 7 kombinasi terbaik.",
        "insight": f"Exp 7 Joint-3 merupakan yang tercepat dari seluruh 7 eksperimen ({j3_sec:.2f} detik/run) sekaligus memangkas {j3_fr:.2f}% fitur dengan selisih skor hanya {s6_comp - j3_comp:.2f}% dari Exp 6.",
    })

    # 05d: Heatmap 10 Datasets x 7 Best Experiments
    ds_order = BALANCE_DS + IMBALANCE_DS
    ds_labels = {
        "cleveland": "Cleveland [Bal, 13F]",
        "statlog": "Statlog [Bal, 13F]",
        "cardio": "Cardio [Bal, 11F]",
        "arrhythmia": "Arrhythmia [Bal, 279F]",
        "hungarian": "Hungarian [Imb, 13F]",
        "spectf": "SPECTF [Imb, 44F]",
        "myocardial": "Myocardial [Imb, 111F]",
        "framingham": "Framingham [Imb, 15F]",
        "heart_2020": "Heart 2020 [Imb, 17F]",
        "brfss": "BRFSS [Imb, 18F]",
    }
    piv_ds = sub_b.pivot_table(index="dataset", columns="combo_id", values="Composite (%)").loc[ds_order, best_ids]
    overall_row = pd.DataFrame([agg["Composite (%)"]], index=["OVERALL MEAN (10)"])
    mat_df = pd.concat([piv_ds, overall_row])

    fig, ax = plt.subplots(figsize=(13.2, 6.8))
    vals = mat_df.values
    im = ax.imshow(vals, cmap="YlGnBu", aspect="auto", vmin=32, vmax=92)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, aspect=28)
    cbar.set_label("Skor Komposit 0.5·(AP + BA) (%)", fontsize=9.5)

    ax.set_xticks(np.arange(len(best_ids)))
    ax.set_xticklabels(short_exp, rotation=15, ha="right", fontsize=9.2, fontweight="bold")
    y_lbls = [ds_labels[d] for d in ds_order] + ["OVERALL MEAN (10 Dataset)"]
    ax.set_yticks(np.arange(len(y_lbls)))
    ax.set_yticklabels(y_lbls, fontsize=9.2)
    ax.get_yticklabels()[-1].set_fontweight("bold")

    # Separator lines: Balance/Imbalance and Overall Mean
    ax.axhline(3.5, color="#ffffff", linewidth=2.5)
    ax.axhline(3.5, color="#222222", linewidth=1.2, linestyle="--")
    ax.axhline(9.5, color="#ffffff", linewidth=2.8)
    ax.axhline(9.5, color="#111111", linewidth=1.6)

    for i in range(vals.shape[0]):
        row_max = np.max(vals[i])
        for j in range(vals.shape[1]):
            v = vals[i, j]
            is_best = abs(v - row_max) < 1e-6
            txt_color = "white" if v > 66 else "#111111"
            txt = f"{v:.2f}*" if is_best else f"{v:.2f}"
            ax.text(
                j, i, txt,
                ha="center", va="center",
                fontsize=8.6,
                fontweight="bold" if is_best else "normal",
                color=txt_color,
            )
            if is_best:
                rect = mpatches.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, edgecolor="#ff7f0e", linewidth=2.0)
                ax.add_patch(rect)

    add_header(
        fig,
        "Heatmap Skor Komposit 0.5·(AP + BA) (%) Across 10 Dataset × 7 Eksperimen Terbaik",
        "Angka bertanda bintang (*) & kotak oranye menandai eksperimen terbaik di masing-masing dataset",
        y_title=0.99,
        y_sub=0.945,
    )
    fig.subplots_adjust(top=0.84, bottom=0.14)
    p = save_fig(fig, out_dir, "05d_overall_best_7experimen_heatmap_10dataset.png")
    records.append({
        "file": p.name,
        "section": "5. Uji Overall Best 7 Eksperimen",
        "desc": "Heatmap performa skor komposit 0.5·(AP+BA) seluruh 10 dataset (4 Balance + 6 Imbalance) pada 7 eksperimen terbaik.",
        "insight": "Exp 6 dan Exp 7 konsisten unggul di dataset sulit & berfitur tinggi/imbalance (SPECTF, Myocardial, Framingham, BRFSS, Arrhythmia).",
    })
    return records


def write_index_markdown(out_dir: Path, records: List[Dict[str, str]]) -> None:
    lines = [
        "# Indeks Grafik Laporan & PPT — Remixing Metaheuristic",
        "",
        f"Seluruh grafik resolusi tinggi (**300 DPI**) disimpan dalam satu folder: `results/grafik_laporan_ppt/`.",
        "",
        "## Daftar Grafik (16 File)",
        "",
        "| No | File Grafik | Bagian Analisis | Deskripsi Singkat | Insight Utama |",
        "| --- | --- | --- | --- | --- |",
    ]
    for idx, r in enumerate(records, start=1):
        lines.append(
            f"| {idx} | `{r['file']}` | {r['section']} | {r['desc']} | {r['insight']} |"
        )
    lines.append("")
    (out_dir / "INDEX_GRAFIK.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "results" / "grafik_laporan_ppt"
    out_dir.mkdir(parents=True, exist_ok=True)

    df17, df_fit, df_extra = load_all_data(root)
    print(f"Loaded rows -> Poin 1-7: {len(df17)}, Fitness: {len(df_fit)}, Extra: {len(df_extra)}")

    records: List[Dict[str, str]] = []
    records.extend(plot_section1_fitness(df_fit, out_dir))
    records.extend(plot_section2_fs(df17, out_dir))
    records.extend(plot_section3_imbalance(df17, out_dir))
    records.extend(plot_section4_hpo(df17, df_extra, out_dir))
    records.extend(plot_section5_overall_best(df17, out_dir))

    write_index_markdown(out_dir, records)
    print(f"Berhasil menghasilkan {len(records)} grafik + INDEX_GRAFIK.md di: {out_dir}")
    for r in records:
        p = out_dir / r["file"]
        print(f"  - {r['file']} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
