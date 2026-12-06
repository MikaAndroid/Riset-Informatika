# 📝 UAS: Draft Paper Publikasi Ilmiah
## Format Publikasi Ilmiah IEEE / SINTA (Markdown & Microsoft Word DOCX)

Folder ini berisi **Draft Paper Publikasi** lengkap hasil riset UAS Riset Informatika, disusun berdasarkan hasil eksperimen riil pada dataset Kaggle/UCI ($N = 4.424$) dan dilengkapi 7 figur grafik resolusi tinggi (300 DPI).

---

### 📄 Berkas di Folder Ini
* **`Draft_Paper_Publikasi.md`**: Naskah lengkap artikel ilmiah format Markdown (Abstrak dwibahasa, Section I–VII, 6 Tabel, 7 Figur, 25 Referensi IEEE).
* **`Draft_Paper_Publikasi.docx`**: Naskah artikel ilmiah siap cetak format Microsoft Word (.docx) dengan seluruh 7 figur tersemat.
* **`figures/`**: 7 grafik publikasi (300 DPI):
  * `fig1_eda_distribution_correlation.png` — Distribusi 3 kelas & tingkat drop-out menurut faktor finansial/akademik.
  * `fig2_model_comparison_roc_pr.png` — Kurva ROC-AUC dan PR-AUC 5 model pada Test Set ($N=885$).
  * `fig3_confusion_threshold_analysis.png` — Confusion matrix ($\tau=0.50$ vs $\tau_{\text{cost}}=0.36$) & kurva biaya asimetris.
  * `fig4_ablation_study.png` — Studi ablasi fitur rekayasa (34 vs 42) & horizon waktu (Sem 1 vs Tahun 1).
  * `fig5_shap_global_summary.png` — Peringkat Global 12 fitur teratas & beeswarm Exact TreeSHAP.
  * `fig6_shap_local_waterfalls.png` — Waterfall lokal Kasus A (Finansial #363) vs Kasus B (Akademik #471).
  * `fig7_xai_fidelity_stability_prescriptive.png` — Uji Faithfulness AOPC & distribusi intervensi preskriptif ($N=291$).

---

### 🔄 Cara Meregenerasi DOCX
```bash
python UAS/Kode/build_paper_docx.py
```
