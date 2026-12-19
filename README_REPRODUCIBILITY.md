# Panduan Reproduksi Hasil, Grafik, Uji Statistik, XAI & PPT

Seluruh analisis grafik laporan, uji statistik formal, interpretabilitas XAI (SHAP & LIME), validasi klinis, dan pembuatan presentasi PowerPoint final dapat direproduksi penuh secara deterministik menggunakan satu perintah.

## 1. Perintah Reproduksi Penuh (1-Klik)

```bash
python reproduce_all.py
```

Skrip di atas menjalankan tiga tahap berurutan:
1. `generate_report_charts.py` — Membaca `results/worker_01_results.csv` s.d. `results/worker_04_results.csv` dan `results/extra_joint3_pmgsgo_clfhpo_results.csv`, lalu menghasilkan **16 grafik** (Bagian 1–5) ke `results/grafik_laporan_ppt/`.
2. `run_stats_and_xai.py` — Menjalankan uji statistik non-parametrik formal (**Friedman**, **Nemenyi Post-Hoc CD**, dan **Pairwise Wilcoxon + Holm-Bonferroni**), pelatihan ulang model XGBoost deterministik (`random_state=101`) pada fitur konsensus BMAO-V3 (`data/framingham.npz` & `data/cleveland.npz`), analisis **SHAP TreeExplainer** + **LIME** + **Validasi Skrining Klinis**, lalu menyimpan tabel CSV/Markdown ke `results/stats_and_xai/` serta **6 grafik** (`06a`–`07c`) ke `results/grafik_laporan_ppt/`.
3. `update_ppt_latest.py` — Membangun ulang presentasi final **44 slide** (`Remixing BMAOV3 & PMG-SGO (Template ITS).pptx`) dari template cadangan bersih (`checkpoints/Remixing BMAOV3 & PMG-SGO (Template ITS)_backup.pptx`) dengan arsitektur umum PMG-SGO dan seluruh 22 grafik terbaru.

## 2. Dependensi Python

`pandas`, `numpy`, `matplotlib`, `scipy`, `scikit-learn`, `xgboost`, `shap`, `lime`, `python-pptx`, `pillow`.

## 3. Struktur Output Utama

- `results/grafik_laporan_ppt/` — 22 grafik PNG (300 DPI) + `INDEX_GRAFIK.md`
- `results/stats_and_xai/` — CSV uji statistik formal, tabel SHAP/biomarker, validasi skrining klinis, & `REPORT_STATS_AND_XAI.md`
- `Remixing BMAOV3 & PMG-SGO (Template ITS).pptx` — Presentasi final (44 slide)
