"""One-click reproducible pipeline: generate all 22 charts, formal statistics, XAI/clinical validation."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


def run_step(script_name: str, root: Path) -> None:
    script_path = root / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Skrip tidak ditemukan: {script_path}")
    print(f"\n{'=' * 72}")
    print(f"[RUN] {script_name}")
    print("=" * 72)
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, str(script_path)], cwd=str(root), check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Gagal menjalankan {script_name} (exit code={proc.returncode})")
    print(f"[OK] {script_name} selesai dalam {dt:.2f} detik")


def main() -> None:
    root = Path(__file__).resolve().parent
    t_all = time.perf_counter()

    run_step("generate_report_charts.py", root)
    run_step("run_stats_and_xai.py", root)
    run_step("update_ppt_latest.py", root)

    ppt_main = root / "Remixing BMAOV3 & PMG-SGO (Template ITS).pptx"
    ppt_final = root / "Remixing BMAOV3 & PMG-SGO (Template ITS)_FINAL.pptx"
    ppt_out = ppt_final if (ppt_final.exists() and (not ppt_main.exists() or ppt_final.stat().st_mtime >= ppt_main.stat().st_mtime)) else ppt_main

    total_dt = time.perf_counter() - t_all
    print(f"\n{'=' * 72}")
    print(f"REPRODUCE ALL SELESAI dalam {total_dt:.2f} detik!")
    print(f"  - 22 Grafik (300 DPI) : {root / 'results' / 'grafik_laporan_ppt'}")
    print(f"  - Statistik & XAI CSV : {root / 'results' / 'stats_and_xai'}")
    print(f"  - Presentasi Final    : {ppt_out}")
    print("=" * 72)


if __name__ == "__main__":
    main()
