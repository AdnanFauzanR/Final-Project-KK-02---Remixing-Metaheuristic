"""Centralized Colab/Kaggle/Local Auto-Setup & Master Merging/Confusion-Matrix Reporter."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .datasets_and_models import (
    BALANCE_GROUP10,
    DATASETS10_ORDERED,
    FEAT_HIGH6_DATASETS10,
    FEAT_LOW4_DATASETS10,
    IMBALANCE_GROUP10,
    detect_t4_hybrid,
)


def _ensure_packages() -> None:
    needed = [
        pkg for pkg, mod in [("catboost", "catboost"), ("optuna", "optuna"), ("imbalanced-learn", "imblearn")]
        if importlib.util.find_spec(mod) is None
    ]
    if needed:
        print("Memasang paket tambahan yang belum tersedia:", needed, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=False)


def _safe_find_project_root(
    search_dirs: Sequence[Path],
    folder_name: str = "Final Project KK 02 - Remixing Metaheuristic",
    max_depth: int = 4,
) -> Optional[Path]:
    """Safely locate project root containing 'remix_src/' without unbounded rglob or Drive traps."""
    prune_names = {
        "__pycache__", "node_modules", "checkpoints", "results", "data",
        "Shared with me", ".shortcut-targets-by-id", "sample_data",
    }
    for base in search_dirs:
        if not base.exists():
            continue
        for exact in (base, base / folder_name, base / "Colab Notebooks" / folder_name):
            try:
                if (exact / "remix_src").is_dir():
                    return exact.resolve()
            except OSError:
                pass

    for base in search_dirs:
        if not base.exists():
            continue
        base_depth = len(base.parts)
        for cur_str, dirnames, _ in os.walk(str(base), topdown=True, onerror=lambda _e: None):
            cur_p = Path(cur_str)
            if (cur_p / "remix_src").is_dir():
                return cur_p.resolve()
            cur_depth = len(cur_p.parts) - base_depth
            if cur_depth >= max_depth:
                dirnames[:] = []
                continue
            pruned: List[str] = []
            for d in sorted(dirnames):
                if d.startswith(".") or d in prune_names:
                    continue
                if cur_p == Path("/content") and d == "drive":
                    continue
                pruned.append(d)
            dirnames[:] = pruned
    return None


def setup_runtime_env(project_folder_name: str = "Final Project KK 02 - Remixing Metaheuristic") -> Tuple[Path, Path, Path]:
    """One-click auto-setup for Google Colab, Kaggle, or Local execution."""
    import warnings
    os.environ["PYTHONWARNINGS"] = "ignore"
    warnings.filterwarnings("ignore")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(v, "1")

    in_colab = (importlib.util.find_spec("google.colab") is not None) and (not os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
    in_kaggle = (not in_colab) and (bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/input").exists())

    if in_kaggle:
        platform = "Kaggle"
        _ensure_packages()
        found_root = _safe_find_project_root([Path("/kaggle/input")], project_folder_name, max_depth=5)
        assert found_root is not None, "Folder 'remix_src' tidak ditemukan di /kaggle/input! Pastikan Input Dataset sudah ditambahkan."
        project_root = found_root
        npz_hits = sorted(Path("/kaggle/input").rglob("arrhythmia.npz"))
        data_dir = npz_hits[0].parent if npz_hits else (project_root / "data")

        work_dir = Path("/kaggle/working/remix_out")
        (work_dir / "results").mkdir(parents=True, exist_ok=True)
        (work_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

        for csv_p in sorted(Path("/kaggle/input").rglob("*.csv")):
            if csv_p.name.startswith(("worker_", "extra_")):
                dst = work_dir / "results" / csv_p.name
                if (not dst.exists()) or csv_p.stat().st_size > dst.stat().st_size:
                    shutil.copy2(csv_p, dst)
                    print(f"[AUTO-RESUME] Imported {csv_p.name} -> {dst}")
        for ck_dir in sorted(Path("/kaggle/input").rglob("checkpoints")):
            if ck_dir.is_dir():
                shutil.copytree(ck_dir, work_dir / "checkpoints", dirs_exist_ok=True)
                print(f"[AUTO-RESUME] Imported checkpoints from {ck_dir}")

    elif in_colab:
        platform = "Google Colab"
        _ensure_packages()
        try:
            from google.colab import drive  # type: ignore
            if not Path("/content/drive/MyDrive").exists():
                drive.mount("/content/drive")
        except Exception as exc:
            print(f"[INFO] Drive mount status: {exc}")

        cwd = Path.cwd().resolve()
        search_dirs = [
            Path(__file__).resolve().parent.parent,
            cwd,
            *cwd.parents[:3],
            Path("/content"),
            Path("/content/drive/MyDrive"),
            Path("/content/drive/Shareddrives"),
        ]
        found_root = _safe_find_project_root(search_dirs, project_folder_name, max_depth=4)
        if found_root is None:
            top_drive = []
            if Path("/content/drive/MyDrive").exists():
                top_drive = [p.name for p in sorted(Path("/content/drive/MyDrive").iterdir())[:20]]
            raise FileNotFoundError(
                f"Folder '{project_folder_name}' (berisi 'remix_src/') tidak ditemukan di Colab/Drive. Isi MyDrive={top_drive}"
            )
        project_root = found_root
        data_dir = project_root / "data"
        work_dir = project_root
        (work_dir / "results").mkdir(parents=True, exist_ok=True)
        (work_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    else:
        platform = "Local"
        cwd = Path.cwd().resolve()
        cands = [p for p in [cwd, *cwd.parents] if (p / "remix_src").is_dir()]
        assert cands, f"Folder 'remix_src' tidak ditemukan dari {cwd}."
        project_root = cands[0]
        data_dir = project_root / "data"
        work_dir = project_root
        (work_dir / "results").mkdir(parents=True, exist_ok=True)
        (work_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    missing = [d for d in DATASETS10_ORDERED if not (data_dir / f"{d}.npz").exists()]
    assert not missing, f"Dataset .npz hilang di {data_dir}: {missing}"

    t4_ok = detect_t4_hybrid()
    runtime_lbl = "T4 Hybrid Accelerator" if t4_ok else "Multi-Core Accelerator"
    print("=" * 78)
    print(f"Platform : {platform} | Runtime: {runtime_lbl}")
    print(f"Project  : {project_root}")
    print(f"Save Dir : {work_dir / 'results'}")
    print(f"Datasets : 10/10 ready (missing={missing})")
    print("=" * 78)
    return project_root, data_dir, work_dir


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".2f") -> str:
    if df.empty:
        return "_(belum ada data)_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells: List[str] = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("nan" if np.isnan(v) else format(float(v), float_fmt))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _strata_list(df: pd.DataFrame) -> List[Tuple[str, str, pd.DataFrame]]:
    if df.empty:
        return []
    candidates = [
        ("1_Overall", "overall_10", df),
        ("2_Balance_vs_Imbalance", "balance_4", df[df["dataset"].isin(BALANCE_GROUP10)]),
        ("2_Balance_vs_Imbalance", "imbalance_6", df[df["dataset"].isin(IMBALANCE_GROUP10)]),
        ("3_Feature_Count_6_4", "feat_high_6 (>=15F)", df[df["dataset"].isin(FEAT_HIGH6_DATASETS10)]),
        ("3_Feature_Count_6_4", "feat_low_4 (<=13F)", df[df["dataset"].isin(FEAT_LOW4_DATASETS10)]),
    ]
    return [(c, s, sub) for c, s, sub in candidates if not sub.empty]


def _agg_metrics_and_cm(sm: pd.DataFrame) -> Dict[str, Any]:
    tp = int(sm["test_tp"].sum())
    fp = int(sm["test_fp"].sum())
    fn = int(sm["test_fn"].sum())
    tn = int(sm["test_tn"].sum())
    tot_test = tp + fp + fn + tn
    avg_sec = float(sm["opt_seconds"].mean())
    return {
        "N_Runs": int(len(sm)),
        "AP (%)": round(float(sm["test_average_precision"].mean() * 100.0), 2),
        "BA (%)": round(float(sm["test_balanced_accuracy"].mean() * 100.0), 2),
        "Recall+ (%)": round(float(sm["test_recall"].mean() * 100.0), 2),
        "Recall- (%)": round(float(sm["test_specificity"].mean() * 100.0), 2),
        "F1-Score (%)": round(float(sm["test_f1"].mean() * 100.0), 2),
        "Feat_Red (%)": round(float(sm["feature_reduction_ratio"].mean() * 100.0), 2),
        "Avg_Sec_Per_1_Run": round(avg_sec, 2),
        "Est_180_Runs_Hours": round((avg_sec * 180.0) / 3600.0, 2),
        "Actual_Total_Hours": round(float(sm["opt_seconds"].sum()) / 3600.0, 2),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Total_Test": tot_test,
        "Agg_TPR_Rec+ (%)": round((100.0 * tp / (tp + fn)) if (tp + fn) > 0 else 0.0, 2),
        "Agg_TNR_Rec- (%)": round((100.0 * tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 2),
        "Agg_FPR (%)": round((100.0 * fp / (tn + fp)) if (tn + fp) > 0 else 0.0, 2),
        "Agg_FNR (%)": round((100.0 * fn / (tp + fn)) if (tp + fn) > 0 else 0.0, 2),
    }


def build_master_report(root_dir: str | Path = ".") -> Dict[str, Any]:
    """Merge Worker 1-4 CSVs (+ Extra CSV), compute 5 metrics & Confusion Matrices across 3 strata."""
    root = Path(root_dir)
    res_dir = root / "results"
    rep_dir = res_dir / "master_report"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # Auto-discover worker CSVs inside results/ or root
    csv_files: List[Path] = []
    for search_dir in (res_dir, root):
        if search_dir.exists():
            csv_files.extend(sorted(search_dir.glob("worker_0*_results.csv")))
            csv_files.extend(sorted(search_dir.glob("worker_*_results.csv")))
    seen_p = set()
    frames: List[pd.DataFrame] = []
    for p in csv_files:
        rp = str(p.resolve())
        if rp in seen_p or not p.exists():
            continue
        seen_p.add(rp)
        try:
            d = pd.read_csv(p)
            if not d.empty:
                frames.append(d)
        except Exception:
            pass

    if not frames:
        return {"rows_poin1_7": 0, "rows_fitness": 0, "rows_extra": 0, "report_path": ""}

    raw_df = pd.concat(frames, ignore_index=True)
    raw_df["combo_id"] = raw_df["combo_id"].astype(str)
    raw_df["dataset"] = raw_df["dataset"].astype(str)
    raw_df["classifier"] = raw_df["classifier"].astype(str)
    raw_df["seed"] = pd.to_numeric(raw_df["seed"], errors="coerce").fillna(-1).astype(int)
    raw_df = raw_df.drop_duplicates(subset=["combo_id", "dataset", "classifier", "seed"], keep="last").reset_index(drop=True)

    # Separate Poin 1-7 (stages 1..7) vs Fitness Ablation (stage 8 + auto-reuse Proposed from S7)
    df_17 = raw_df[pd.to_numeric(raw_df["stage_num"], errors="coerce").between(1, 7)].copy()
    df_fit = raw_df[pd.to_numeric(raw_df["stage_num"], errors="coerce") == 8].copy()

    prop_rows = df_17[df_17["combo_id"] == "S7_J3_PMGSGO_BMAOV3_SGO"].copy()
    if not prop_rows.empty:
        prop_rows["combo_id"] = "FIT_PROPOSED_001"
        prop_rows["combo_label"] = "Proposed Fitness (0.495 AP + 0.495 BA + 0.01 FS)"
        prop_rows["stage"] = "8_Fitness_Ablation"
        prop_rows["stage_num"] = 8
        prop_rows["fitness_mode"] = "proposed"
        df_fit = pd.concat([prop_rows, df_fit], ignore_index=True)
        df_fit = df_fit.drop_duplicates(subset=["combo_id", "dataset", "classifier", "seed"], keep="last").reset_index(drop=True)

    # 1. Per-1-run detail table (Poin 1-7)
    per1_cols = [
        "stage", "combo_id", "combo_label", "dataset", "dataset_balance_group", "dataset_feat_group_6_4",
        "classifier", "seed", "imb_method", "n_selected", "n_features_total", "opt_seconds",
        "test_tp", "test_fp", "test_fn", "test_tn",
    ]
    if not df_17.empty:
        per1 = df_17[[c for c in per1_cols if c in df_17.columns]].copy()
        per1["AP (%)"] = (df_17["test_average_precision"] * 100.0).round(2)
        per1["BA (%)"] = (df_17["test_balanced_accuracy"] * 100.0).round(2)
        per1["Recall+ (%)"] = (df_17["test_recall"] * 100.0).round(2)
        per1["Recall- (%)"] = (df_17["test_specificity"] * 100.0).round(2)
        per1["F1-Score (%)"] = (df_17["test_f1"] * 100.0).round(2)
        per1 = per1.sort_values(["stage", "combo_id", "dataset", "classifier", "seed"]).reset_index(drop=True)
        per1.to_csv(rep_dir / "master_per_1_run_detail.csv", index=False)

    # 2. Combo-level summary & Confusion Matrix across 3 strata (Poin 1-7)
    combo_rows: List[Dict[str, Any]] = []
    stage_rows: List[Dict[str, Any]] = []
    cm_rows: List[Dict[str, Any]] = []

    if not df_17.empty:
        combo_order = (
            df_17[["stage_num", "stage", "combo_id", "combo_label"]]
            .drop_duplicates()
            .sort_values(["stage_num", "combo_id"])
            .to_dict("records")
        )
        for cond, stratum, s_df in _strata_list(df_17):
            # Per Stage
            for stg_name, g_df in s_df.groupby("stage", sort=True):
                agg = _agg_metrics_and_cm(g_df)
                stage_rows.append({"Condition": cond, "Stratum": stratum, "Stage": stg_name, **agg})
            # Per Combo
            for cb in combo_order:
                sc = s_df[s_df["combo_id"] == cb["combo_id"]]
                if sc.empty:
                    continue
                agg = _agg_metrics_and_cm(sc)
                combo_rows.append({
                    "Condition": cond, "Stratum": stratum, "Stage": cb["stage"],
                    "Combo_ID": cb["combo_id"], "Combo_Label": cb["combo_label"], **agg,
                })
                cm_rows.append({
                    "Condition": cond, "Stratum": stratum, "Stage": cb["stage"],
                    "Combo_ID": cb["combo_id"], "Combo_Label": cb["combo_label"],
                    "N_Runs": agg["N_Runs"], "TP": agg["TP"], "FP": agg["FP"], "FN": agg["FN"], "TN": agg["TN"],
                    "Total_Test": agg["Total_Test"], "Recall+ (%)": agg["Recall+ (%)"], "Recall- (%)": agg["Recall- (%)"],
                    "Agg_TPR (%)": agg["Agg_TPR_Rec+ (%)"], "Agg_TNR (%)": agg["Agg_TNR_Rec- (%)"],
                    "Agg_FPR (%)": agg["Agg_FPR (%)"], "Agg_FNR (%)": agg["Agg_FNR (%)"],
                })

    combo_df = pd.DataFrame(combo_rows)
    stage_df = pd.DataFrame(stage_rows)
    cm_df = pd.DataFrame(cm_rows)
    combo_df.to_csv(rep_dir / "master_stage1_to_7_summary_3strata.csv", index=False)
    stage_df.to_csv(rep_dir / "master_stage_overview_3strata.csv", index=False)
    cm_df.to_csv(rep_dir / "master_confusion_matrices_3strata.csv", index=False)

    # 3. Fitness Ablation Summary across 3 strata
    fit_rows: List[Dict[str, Any]] = []
    if not df_fit.empty:
        fit_ord = [c for c in ["FIT_PROPOSED_001", "FIT_ACC_ONLY", "FIT_BA_ONLY", "FIT_AP_ONLY"] if c in set(df_fit["combo_id"])]
        for cond, stratum, s_df in _strata_list(df_fit):
            for cid in fit_ord:
                sf = s_df[s_df["combo_id"] == cid]
                if sf.empty:
                    continue
                fit_rows.append({
                    "Condition": cond, "Stratum": stratum, "Combo_ID": cid,
                    "Fitness_Label": str(sf["combo_label"].iloc[0]), **_agg_metrics_and_cm(sf),
                })
    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(rep_dir / "master_fitness_ablation_summary.csv", index=False)

    # 4. Extra Joint-3 PMG-SGO Clf+HPO Summary
    extra_df_raw = pd.DataFrame()
    for p in (res_dir / "extra_joint3_pmgsgo_clfhpo_results.csv", root / "extra_joint3_pmgsgo_clfhpo_results.csv"):
        if p.exists():
            try:
                extra_df_raw = pd.read_csv(p)
                if not extra_df_raw.empty:
                    break
            except Exception:
                pass
    extra_sum_rows: List[Dict[str, Any]] = []
    if not extra_df_raw.empty:
        for cond, stratum, s_df in _strata_list(extra_df_raw):
            extra_sum_rows.append({"Condition": cond, "Stratum": stratum, **_agg_metrics_and_cm(s_df)})
    extra_sum_df = pd.DataFrame(extra_sum_rows)
    extra_sum_df.to_csv(rep_dir / "master_extra_clfhpo_summary.csv", index=False)

    # 5. Publication/PPT Figures (300 DPI)
    figs: List[str] = []
    if not stage_df.empty:
        ov = stage_df[stage_df["Stratum"] == "overall_10"]
        if not ov.empty:
            fig, ax = plt.subplots(figsize=(13.5, 5.4))
            m_cols = ["AP (%)", "BA (%)", "Recall+ (%)", "Recall- (%)", "F1-Score (%)"]
            piv = ov.set_index("Stage")[m_cols]
            piv.plot(kind="bar", ax=ax, rot=15, width=0.76)
            ax.set_title("Perbandingan 5 Metrik Utama Across 7 Tahap Remixing (Overall 10 Dataset)", fontsize=11.5, fontweight="bold")
            ax.set_ylabel("Persentase (%)")
            ax.set_xlabel("")
            ax.set_ylim(0, 108)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(loc="lower right", fontsize=8.5, ncol=5)
            for cont in ax.containers:
                ax.bar_label(cont, fmt="%.1f", fontsize=7, padding=1.5)
            plt.tight_layout()
            p1 = rep_dir / "fig1_stage_comparison_5metrics.png"
            plt.savefig(p1, dpi=300)
            plt.close(fig)
            figs.append(p1.name)

    if not cm_df.empty:
        # Plot top Joint-3 Proposed (or best available) Confusion Matrix across 3 strata
        best_cid = "S7_J3_PMGSGO_BMAOV3_SGO" if "S7_J3_PMGSGO_BMAOV3_SGO" in set(cm_df["Combo_ID"]) else str(cm_df["Combo_ID"].iloc[0])
        sub_cm = cm_df[cm_df["Combo_ID"] == best_cid]
        strata_show = [s for s in ["overall_10", "balance_4", "imbalance_6", "feat_high_6 (>=15F)", "feat_low_4 (<=13F)"] if s in set(sub_cm["Stratum"])]
        if strata_show:
            fig, axes = plt.subplots(1, len(strata_show), figsize=(3.4 * len(strata_show), 3.6))
            if len(strata_show) == 1:
                axes = [axes]
            for ax, st_name in zip(axes, strata_show):
                r0 = sub_cm[sub_cm["Stratum"] == st_name].iloc[0]
                mat = np.array([[int(r0["TN"]), int(r0["FP"])], [int(r0["FN"]), int(r0["TP"])]], dtype=float)
                row_sums = mat.sum(axis=1, keepdims=True)
                pct = np.where(row_sums > 0, 100.0 * mat / row_sums, 0.0)
                ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
                for ii in range(2):
                    for jj in range(2):
                        lbl = ["TN", "FP", "FN", "TP"][ii * 2 + jj]
                        ax.text(jj, ii, f"{lbl}\n{int(mat[ii, jj]):,}\n({pct[ii, jj]:.1f}%)", ha="center", va="center",
                                color="white" if pct[ii, jj] > 55 else "black", fontsize=8.5, fontweight="bold")
                ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
                ax.set_yticks([0, 1]); ax.set_yticklabels(["True 0", "True 1"], fontsize=8)
                ax.set_title(st_name, fontsize=9, fontweight="bold")
            plt.suptitle(f"Confusion Matrix Agregat 3 Strata — {best_cid}", fontsize=11, fontweight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.92])
            p2 = rep_dir / "fig2_confusion_matrices_3strata.png"
            plt.savefig(p2, dpi=300)
            plt.close(fig)
            figs.append(p2.name)

    if not fit_df.empty and len(set(fit_df["Combo_ID"])) >= 2:
        ov_f = fit_df[fit_df["Stratum"] == "overall_10"]
        if not ov_f.empty:
            fig, ax = plt.subplots(figsize=(10.5, 4.8))
            m_cols = ["AP (%)", "BA (%)", "Recall+ (%)", "Recall- (%)", "F1-Score (%)"]
            ov_f.set_index("Combo_ID")[m_cols].plot(kind="bar", ax=ax, rot=10, width=0.72)
            ax.set_title("Uji Fitness Evaluation (w_f=0.01): Overall 10 Dataset", fontsize=11, fontweight="bold")
            ax.set_ylabel("Persentase (%)"); ax.set_ylim(0, 108); ax.grid(axis="y", alpha=0.3)
            for cont in ax.containers:
                ax.bar_label(cont, fmt="%.1f", fontsize=7.5, padding=2)
            plt.tight_layout()
            p3 = rep_dir / "fig3_fitness_ablation.png"
            plt.savefig(p3, dpi=300)
            plt.close(fig)
            figs.append(p3.name)

    if not extra_df_raw.empty and "winning_classifier" in extra_df_raw.columns:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        extra_df_raw["winning_classifier"].value_counts().plot(kind="bar", ax=ax, color="#1b9e77", rot=0)
        ax.set_title("Uji Extra: Frekuensi Classifier Pemenang Across 30 Run", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Jumlah Menang"); ax.grid(axis="y", alpha=0.3)
        for cont in ax.containers:
            ax.bar_label(cont, fontsize=8.5, padding=2)
        plt.tight_layout()
        p4 = rep_dir / "fig4_extra_winning_classifiers.png"
        plt.savefig(p4, dpi=300)
        plt.close(fig)
        figs.append(p4.name)

    # 6. Write Master Report Markdown
    rep_md = rep_dir / "REPORT_MASTER_REMIXING.md"
    lines = [
        "# REPORT MASTER — Final Project KK 02: Remixing Metaheuristic",
        "",
        f"- **Total Run Poin 1–7**: `{len(df_17)}` | **Fitness Ablation**: `{len(df_fit)}` | **Extra**: `{len(extra_df_raw)}`",
        f"- **5 Metrik Evaluasi**: `AP (%)`, `BA (%)`, `Recall+ (%)`, `Recall- (%)`, `F1-Score (%)`",
        "",
        "## 1. Ringkasan Per Tahap (Stage 1–7 Across Overall, Balance/Imbalance, Fitur 6:4)",
        "",
        _df_to_markdown(stage_df, float_fmt=".2f"),
        "",
        "## 2. Ringkasan 39 Kombinasi Poin 1–7 + Estimasi Waktu 180 Run (Overall 10 Dataset)",
        "",
        _df_to_markdown(combo_df[combo_df["Stratum"] == "overall_10"] if not combo_df.empty else pd.DataFrame(), float_fmt=".2f"),
        "",
        "## 3. Confusion Matrix Agregat (Overall, Balance/Imbalance, Fitur 6:4)",
        "",
        _df_to_markdown(cm_df, float_fmt=".2f"),
        "",
        "## 4. Uji Fitness Evaluation (`w_f = 0.01`)",
        "",
        _df_to_markdown(fit_df, float_fmt=".2f"),
        "",
        "## 5. Uji Extra: Joint-3 PMG-SGO Classifier+HPO (`6 x 5 = 30 Agen`)",
        "",
        _df_to_markdown(extra_sum_df, float_fmt=".2f"),
        "",
        "## 6. Grafik",
        "",
        *[f"- `results/master_report/{f}`" for f in figs],
        "",
    ]
    rep_md.write_text("\n".join(lines), encoding="utf-8")

    return {
        "rows_poin1_7": int(len(df_17)),
        "rows_fitness": int(len(df_fit)),
        "rows_extra": int(len(extra_df_raw)),
        "figures": figs,
        "report_path": str(rep_md),
    }
