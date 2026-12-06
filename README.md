# 🎓 Repositori Riset Informatika: Early Warning System Retensi Mahasiswa & Exact TreeSHAP

[![Python Version](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.14-blue.svg?logo=python)](https://www.python.org/)
[![Dataset: Kaggle](https://img.shields.io/badge/Dataset-Kaggle%20%7C%20UCI%20Repo-20BEFF.svg?logo=kaggle)](https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg?logo=scikit-learn)](https://scikit-learn.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Gradient%20Boosting-green.svg)](https://en.wikipedia.org/wiki/Gradient_boosting)
[![XAI](https://img.shields.io/badge/XAI-Exact%20TreeSHAP-purple.svg)](https://shap.readthedocs.io/)
[![Status](https://img.shields.io/badge/Tahap-UTS%20%26%20UAS%20Selesai-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Mata Kuliah**: Riset Informatika (Informatics Research)  
> **Topik Riset**: *"Implementasi Algoritma Gradient Boosting Berbasis Biaya Asimetris dan Exact Path-Dependent TreeSHAP untuk Deteksi Dini Risiko Mahasiswa Drop-Out pada Pendidikan Tinggi"*  
> *(Early Detection of Student Drop-Out Risk in Higher Education Using Cost-Sensitive Gradient Boosting and Exact TreeSHAP Explainability)*

---

## 🗺️ Peta Struktur Repositori (Repository Architecture Map)

Repositori ini disusun secara modular memisahkan luaran **Evaluasi Tengah Semester (UTS)** dan luaran **Evaluasi Akhir Semester (UAS)**:

```plaintext
Riset-Informatika/
├── 📄 README.md                                  # Peta utama struktur repositori & panduan navigasi
├── 📄 requirements.txt                           # Dependensi pustaka Python
├── 📄 .gitignore                                 # Filter file sementara, cache, & virtualenv
├── 📄 LICENSE                                    # Lisensi open-source MIT
│
├── 📂 UTS/                                       # [SELESAI] Luaran Tugas Evaluasi Tengah Semester
│   ├── 📂 01-Proposal-Penelitian/                # Proposal Akademik Lengkap 4 Bab
│   │   ├── 📄 README.md
│   │   ├── 📄 Proposal_Penelitian.md
│   │   └── 📄 Proposal_Penelitian.docx
│   ├── 📂 02-Dataset/                            # Dataset Empiris Riil Kaggle / UCI ML Repo
│   │   ├── 📄 README.md
│   │   ├── 📄 student_dropout_dataset.csv        # Data riil 4.424 rekam mahasiswa (36 kolom)
│   │   ├── 📄 data_dictionary.md
│   │   ├── 📄 descriptive_statistics.csv
│   │   └── 🐍 fetch_kaggle_dataset.py
│   ├── 📂 03-Research-Gap/                       # Analisis State-of-the-Art (SOTA) & 4 Gap Riset
│   │   ├── 📄 README.md
│   │   └── 📄 research_gap.md
│   ├── 📂 04-Mind-Map/                           # Research Mind Map & Flowchart CRISP-DM
│   │   ├── 📄 README.md
│   │   └── 📄 research_mindmap.md
│   └── 📂 05-Evaluation-Metric/                  # Rencana Metrik Evaluasi & Uji Awal UTS
│       ├── 📄 README.md
│       ├── 📄 evaluation_metrics.md
│       ├── 📄 metrics_summary.json
│       ├── 🐍 eda_and_baseline.py
│       └── 📂 figures/                           # Grafik evaluasi tahap UTS
│
└── 📂 UAS/                                       # [SELESAI] Luaran Tugas Evaluasi Akhir Semester
    ├── 📂 Draft-Paper/                           # Draft Paper Publikasi Format IEEE / SINTA
    │   ├── 📄 README.md
    │   ├── 📄 Draft_Paper_Publikasi.md           # Naskah artikel ilmiah lengkap format Markdown
    │   ├── 📄 Draft_Paper_Publikasi.docx         # Naskah artikel ilmiah siap cetak (7 figur 300 DPI)
    │   └── 📂 figures/                           # 7 Grafik publikasi (fig1..fig7, 300 DPI)
    │       ├── 📊 fig1_eda_distribution_correlation.png
    │       ├── 📊 fig2_model_comparison_roc_pr.png
    │       ├── 📊 fig3_confusion_threshold_analysis.png
    │       ├── 📊 fig4_ablation_study.png
    │       ├── 📊 fig5_shap_global_summary.png
    │       ├── 📊 fig6_shap_local_waterfalls.png
    │       └── 📊 fig7_xai_fidelity_stability_prescriptive.png
    │
    ├── 📂 Dataset-Final/                         # Dataset Final untuk Riset Kecil (Engineered)
    │   ├── 📄 README.md
    │   ├── 📄 data_dictionary_final.md           # Kamus data 42 fitur (34 asli + 8 engineered)
    │   ├── 📄 dataset_final_engineered.csv       # Dataset lengkap (4.424 baris x 44 kolom)
    │   ├── 📄 train_final.csv                    # Partisi latih terstratifikasi 80% (3.539 baris)
    │   ├── 📄 test_final.csv                     # Partisi uji terisolasi 20% (885 baris)
    │   ├── 📄 feature_vif_summary.csv            # Hasil audit multikolinearitas VIF
    │   ├── 📄 dataset_metadata.json
    │   └── 💾 scaler.joblib
    │
    ├── 📂 Kode/                                  # Kode Reproducible Eksperimen & Generator Dokumen
    │   ├── 📄 README.md
    │   ├── 🐍 preprocessing.py                   # Rekayasa 8 fitur, split 80:20, & VIF audit
    │   ├── 🐍 train_and_evaluate.py              # Benchmark 5 model, tuning, ablasi, & threshold biaya
    │   ├── 🐍 xai_explainer.py                   # Exact Path-Dependent TreeSHAP & Audit XAI
    │   ├── 🐍 build_paper_docx.py                # Generator Draft_Paper_Publikasi.docx
    │   ├── 🐍 build_presentation.py              # Generator Presentasi_UAS_Riset_Informatika.pptx
    │   └── 📂 results/
    │       ├── 📄 experiment_results.json        # Metrik CV 5-Fold, Test Set, Ablasi, Uji Statistik
    │       ├── 📄 xai_results.json               # Hasil Global/Local TreeSHAP, Fidelity, & Stability
    │       └── 💾 gb_proposed_model.joblib
    │
    └── 📂 Presentasi/                            # Slide Presentasi Sidang Akhir UAS
        ├── 📄 README.md
        ├── 📄 Presentasi_UAS_Riset_Informatika.pptx # 16 Slide Widescreen 16:9 + Speaker Notes
        └── 📄 Outline_Slide_Presentasi.md
```

---

## 📌 Ringkasan Pemenuhan Syarat Tugas UTS & UAS

### A. Tahap UTS (Selesai)
| No | Syarat Minimal UTS | Lokasi Utama |
|:---:|:---|:---|
| 1 | **Proposal Penelitian** | [`UTS/01-Proposal-Penelitian/Proposal_Penelitian.md`](UTS/01-Proposal-Penelitian/Proposal_Penelitian.md) & [`Proposal_Penelitian.docx`](UTS/01-Proposal-Penelitian/Proposal_Penelitian.docx) |
| 2 | **Dataset Rencana Riset Kecil** | [`UTS/02-Dataset/student_dropout_dataset.csv`](UTS/02-Dataset/student_dropout_dataset.csv) ($N = 4.424$, Kaggle/UCI) |
| 3 | **Research Gap** | [`UTS/03-Research-Gap/research_gap.md`](UTS/03-Research-Gap/research_gap.md) |
| 4 | **Research Mind Map** | [`UTS/04-Mind-Map/research_mindmap.md`](UTS/04-Mind-Map/research_mindmap.md) |
| 5 | **Rencana Evaluation Metric** | [`UTS/05-Evaluation-Metric/evaluation_metrics.md`](UTS/05-Evaluation-Metric/evaluation_metrics.md) |

### B. Tahap UAS (Selesai)
| No | Syarat Tugas UAS | Lokasi Utama | Ringkasan Capaian |
|:---:|:---|:---|:---|
| 1 | **Draft Paper Publikasi** | [`UAS/Draft-Paper/Draft_Paper_Publikasi.docx`](UAS/Draft-Paper/Draft_Paper_Publikasi.docx)<br>[`UAS/Draft-Paper/Draft_Paper_Publikasi.md`](UAS/Draft-Paper/Draft_Paper_Publikasi.md) | Naskah ilmiah format IEEE/SINTA (Section I–VII, 6 Tabel, 7 Figur 300 DPI, 25 Referensi). |
| 2 | **Dataset yang Telah Digunakan untuk Riset Kecil** | [`UAS/Dataset-Final/dataset_final_engineered.csv`](UAS/Dataset-Final/dataset_final_engineered.csv)<br>[`UAS/Dataset-Final/data_dictionary_final.md`](UAS/Dataset-Final/data_dictionary_final.md) | 4.424 mahasiswa $\times$ 42 fitur prediktor (34 asli + 8 rekayasa domain), partisi `train_final` (3.539) & `test_final` (885), beserta audit VIF. |
| 3 | **Slide Presentasi** | [`UAS/Presentasi/Presentasi_UAS_Riset_Informatika.pptx`](UAS/Presentasi/Presentasi_UAS_Riset_Informatika.pptx)<br>[`UAS/Presentasi/Outline_Slide_Presentasi.md`](UAS/Presentasi/Outline_Slide_Presentasi.md) | 16 slide widescreen 16:9 lengkap dengan 7 figur grafik, tabel benchmark, dan *speaker notes* per slide. |

---

## 📊 Ringkasan Hasil Eksperimen UAS (Test Set Terisolasi $N = 885$)

| Model Evaluasi | CV PR-AUC (5-Fold) | Test Accuracy | Test Precision | Test Recall | Test Macro-F1 | Test ROC-AUC | Test PR-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression (Baseline)** | $0.8756 \pm 0.0138$ | 0.8723 | 0.7841 | 0.8310 | 0.8557 | 0.9295 | 0.8960 |
| **Decision Tree (White-Box)** | $0.7975 \pm 0.0310$ | 0.8610 | 0.7710 | 0.8063 | 0.8424 | 0.9075 | 0.8448 |
| **Random Forest (Bagging)** | $0.8759 \pm 0.0156$ | 0.8904 | 0.8258 | 0.8345 | 0.8746 | 0.9340 | 0.9046 |
| **HistGradientBoosting** | $0.8799 \pm 0.0159$ | 0.8859 | 0.8123 | **0.8380** | 0.8701 | 0.9349 | 0.9113 |
| **Gradient Boosting (Proposed Tuned)** | **$0.8830 \pm 0.0152$** | **0.8938** | **0.8711** | 0.7852 | **0.8748** | **0.9391** | **0.9145** |

* **Optimasi Threshold Biaya Asimetris ($\text{Cost} = 3\cdot FN + FP$, $\tau_{\text{cost}} = 0.36$)**: Meningkatkan Recall deteksi drop-out dari `0.7852` menjadi **`0.8310`** ($FN$ turun dari 61 ke 48) dan memangkas total biaya kesalahan dari `216` menjadi **`199`** (`-7.87%`).
* **Signifikansi Statistik**: Uji McNemar eksak terhadap Logistic Regression pada test set menghasilkan **$p = 0.01266 < 0.05$**.
* **Audit Exact TreeSHAP**: Galat Aksioma Efisiensi maksimum **`1.15e-14`**, Faithfulness AOPC PR-AUC drop **`0.2305`** (vs `0.0149` acak), Stabilitas Lokal Lipschitz **`1.41%`** deviasi $L_2$ relatif, dan **`97.93%`** irisan Top-5 Jaccard.

---

## 🚀 Panduan Replikasi Eksperimen (Quickstart)

```bash
pip install -r requirements.txt
python UAS/Kode/preprocessing.py
python UAS/Kode/train_and_evaluate.py
python UAS/Kode/xai_explainer.py
python UAS/Kode/build_paper_docx.py
python UAS/Kode/build_presentation.py
```

---

## 📄 Lisensi & Hak Cipta
Seluruh kode dan materi riset ini dilisensikan di bawah lisensi terbuka [MIT License](LICENSE).
