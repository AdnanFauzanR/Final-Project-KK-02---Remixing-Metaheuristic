# Final Project KK 02 — Remixing Metaheuristic

Panduan singkat menjalankan eksperimen secara paralel di **4 laptop / akun (Google Colab T4 maupun Kaggle GPU T4)**, lalu menggabungkan hasilnya menjadi satu laporan akhir.

---

## 1. Pembagian Tugas Paralel (4 File Utama + 1 Extra)
Semua notebook memakai **10 Dataset × 6 Classifier × 3 Seed (`101, 202, 303`) = 180 run/kombinasi** dengan **rasio pemangkasan fitur `0.01`**:

1. **`01_Worker_Single_and_FSHPO.ipynb`** — Poin 1 (`FS Only`: MA, IBBSA, BBA, BMAOv3), Poin 2 (`HPO Only`: SGO), Poin 3 (`Imbalance Only`: PMG-SGO, SGO, Optuna), Poin 4 (`FS+HPO`: 4×SGO) → **12 kombinasi** (`worker_01_results.csv`).
2. **`02_Worker_FSImb_A_and_HPOImb.ipynb`** — Poin 5 bagian A (`4 FS × {PMG-SGO, SGO}`), Poin 6 (`HPO+Imbalance`: `SGO × {PMG-SGO, SGO, Optuna}`) → **11 kombinasi** (`worker_02_results.csv`).
3. **`03_Worker_FSImb_B_and_Joint3_A.ipynb`** — Poin 5 bagian B (`4 FS × Optuna`), Poin 7 bagian A (`PMG-SGO × 4 FS × SGO` + `SGO × {MA, IBBSA} × SGO`) → **10 kombinasi** (`worker_03_results.csv`).
4. **`04_Worker_Joint3_B_and_Fitness.ipynb`** — Poin 7 bagian B (`SGO × {BBA, BMAOv3} × SGO` + `Optuna × 4 FS × SGO`), ditambah **Uji Fitness Evaluation** (`Accuracy Only`, `BA Only`, `AP Only` dengan `w_f = 0.01`; kondisi `Proposed` otomatis diambil dari hasil Joint-3 `PMG-SGO + BMAOv3 + SGO`) → **9 kombinasi** (`worker_04_results.csv`).
5. **`05_Extra_Joint3_PMGSGO_ClfHPO.ipynb`** *(Opsional / Terpisah)* — `BMAOv3 (FS) + PMG-SGO (Imbalance) + PMG-SGO (Classifier+HPO 6×5)` (`extra_joint3_pmgsgo_clfhpo_results.csv`).
6. **`00_Master_Merge_and_Report.ipynb`** — Menggabungkan hasil Worker 1–4 (+ Extra) menjadi tabel 5 metrik, waktu **per-1-run** & **per-180-run**, serta **Confusion Matrix** pada 3 kategori (**Overall 10 Dataset**, **Balance vs Imbalance**, **Jumlah Fitur Awal 6:4**).

---

## 2. Cara Menjalankan di Google Colab (T4)
1. Upload seluruh folder **`Final Project KK 02 - Remixing Metaheuristic`** ke **Google Drive (`MyDrive`)**.
2. Buka notebook jatah masing-masing di Google Colab, pilih **Runtime → Change runtime type → T4 GPU**, lalu klik **Runtime → Run all**.
3. Jika sesi terputus (batas waktu/koneksi), **cukup buka lagi notebook yang sama dan klik `Run all`** — progres sebelumnya otomatis dilanjutkan tanpa mengulang dari awal.

---

## 3. Cara Menjalankan di Kaggle (GPU T4 x2)
1. Upload **`kaggle_remix_bundle.zip`** ke Kaggle sebagai **New Dataset** (mis. nama `remixing-metaheuristic-bundle`).
2. Import notebook jatah Anda di Kaggle, set **Accelerator: `GPU T4 x2`**, **Internet: `ON`**, **Persistence: `Files only`**.
3. Klik **+ Add Input → Datasets** lalu masukkan dataset bundle tersebut, lalu klik **Run All**.
4. Semua hasil tersimpan di `/kaggle/working/remix_out/results/`. Jika sesi 12 jam selesai, simpan versi output atau tambahkan *Notebook Output* versi sebelumnya via **+ Add Input** lalu **Run All** lagi — seluruh sel selesai otomatis di-`SKIP`.

---

## 4. Menggabungkan Hasil Akhir
1. Kumpulkan file `worker_01_results.csv`, `worker_02_results.csv`, `worker_03_results.csv`, `worker_04_results.csv` *(dan `extra_joint3_pmgsgo_clfhpo_results.csv` jika dijalankan)* ke dalam folder `results/`.
2. Buka **`00_Master_Merge_and_Report.ipynb`** lalu klik **`Run All`**. Semua tabel CSV, laporan Markdown, dan grafik siap presentasi otomatis tersimpan di `results/master_report/`.
