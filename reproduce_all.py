"""One-click reproducible pipeline for all results, statistics, XAI/clinical audits,
manuscript tables (Revisi 2 standard metrics), and publication-grade SVG/PNG figures.

Usage:
    python reproduce_all.py             # Full scientific reproducibility pipeline
    python reproduce_all.py --with-ppt  # Also update local PPT if update_ppt_latest.py exists
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def run_step(script_name: str, root: Path) -> None:
    script_path = root / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")
    print(f"\n{'=' * 72}")
    print(f"[RUN] {script_name}")
    print("=" * 72)
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, str(script_path)], cwd=str(root), check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Failed running {script_name} (exit code={proc.returncode})")
    print(f"[OK] {script_name} completed in {dt:.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end reproducibility pipeline.")
    parser.add_argument(
        "--with-ppt",
        action="store_true",
        help="Optionally run local update_ppt_latest.py if present (ignored in public repo).",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    t_all = time.perf_counter()

    run_step("generate_report_charts.py", root)
    run_step("run_stats_and_xai.py", root)
    run_step("reproduce_manuscript.py", root)

    if args.with_ppt:
        ppt_script = root / "update_ppt_latest.py"
        if ppt_script.exists():
            run_step("update_ppt_latest.py", root)
        else:
            print("[SKIP] --with-ppt specified, but update_ppt_latest.py is not present.")

    total_dt = time.perf_counter() - t_all
    print(f"\n{'=' * 72}")
    print(f"REPRODUCE ALL COMPLETED in {total_dt:.2f} s!")
    print(f"  - Report Charts (PNG)     : {root / 'results' / 'grafik_laporan_ppt'}")
    print(f"  - Stats & XAI CSVs        : {root / 'results' / 'stats_and_xai'}")
    print(f"  - Manuscript Tables (CSV) : {root / 'results' / 'manuscript_reproducibility'}")
    print(f"  - Manuscript Figs (SVG)   : {root / 'results' / 'manuscript_reproducibility' / 'figures'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
