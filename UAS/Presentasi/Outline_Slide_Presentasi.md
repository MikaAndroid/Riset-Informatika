# 📑 Outline Slide Presentasi Sidang UAS (16 Slide)
## Deteksi Dini Risiko Mahasiswa Drop-Out Menggunakan Cost-Sensitive Gradient Boosting & Exact TreeSHAP

---

1. **Slide 1 — Halaman Judul**: Judul dwibahasa, identitas peneliti & dosen pengampu, afiliasi program studi.
2. **Slide 2 — Latar Belakang & Urgensi**: KPI empiris (32.12% drop-out keseluruhan, 86.6% saat UKT macet, 78.5% saat kelulusan S2 < 50%) serta dampak akreditasi & mahasiswa.
3. **Slide 3 — Permasalahan Model Saat Ini**: Empat kendala (Black-Box, Deteksi Terlambat S4–S6, Paradoks Akurasi & Biaya Asimetris, Ketiadaan Aksi Preskriptif).
4. **Slide 4 — Research Gap & Novelty**: Peta celah SOTA (2020–2024) dan 4 pilar kebaruan penelitian.
5. **Slide 5 — Dataset Empiris Kaggle / UCI**: Karakteristik $N = 4.424$ sampel riil (0 missing values) & `fig1_eda_distribution_correlation.png`.
6. **Slide 6 — Rekayasa Fitur & Audit VIF**: 8 fitur rekayasa baru (total 42 fitur), partisi terstratifikasi 80:20 tanpa *data leakage*, dan temuan multikolinearitas (19 fitur VIF > 10).
7. **Slide 7 — Metodologi End-to-End (CRISP-DM)**: Alur 5 tahap pipeline, tuning `RandomizedSearchCV`, dan uji signifikansi statistik.
8. **Slide 8 — Model Usulan & Exact TreeSHAP**: Formulasi Cost-Sensitive Gradient Boosting + Lundberg Alg. 2 dengan verifikasi galat efisiensi `1.15e-14`.
9. **Slide 9 — Hasil Benchmark 5 Model**: Tabel lengkap CV & Holdout Test ($N=885$) + hasil Exact McNemar ($p = 0.01266$).
10. **Slide 10 — Kurva ROC-AUC & PR-AUC**: `fig2_model_comparison_roc_pr.png` (PR-AUC = `0.9145`, ROC-AUC = `0.9391`).
11. **Slide 11 — Matriks Konfusi & Optimasi Threshold Biaya**: `fig3_confusion_threshold_analysis.png` ($\tau_{\text{cost}} = 0.36$: Recall `78.5% -> 83.1%`, biaya `216 -> 199`).
12. **Slide 12 — Studi Ablasi**: `fig4_ablation_study.png` (Raw 34 vs Engineered 42 fitur; Semester 1 saja 31 fitur vs Tahun 1 penuh 42 fitur).
13. **Slide 13 — Explainable AI (Global SHAP)**: `fig5_shap_global_summary.png` (Top 3 global drivers: `Sem2_approval_rate`, `Financial_risk_index`, `Sem1_approval_rate`).
14. **Slide 14 — Explainable AI (Local Waterfall)**: `fig6_shap_local_waterfalls.png` (Kasus A Finansial `#363` vs Kasus B Akademik `#471`).
15. **Slide 15 — Audit Kualitas XAI & Distribusi Preskriptif**: `fig7_xai_fidelity_stability_prescriptive.png` (Faithfulness AOPC `0.2305` vs `0.0149`, Stabilitas Lipschitz `1.41%`, Top-5 Jaccard `97.93%`, routing $N=291$ mahasiswa).
16. **Slide 16 — Kesimpulan & Riset Lanjutan**: Ringkasan capaian prediktif, transparansi XAI, dan rencana implementasi dashboard di Indonesia.
