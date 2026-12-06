# 💻 UAS: Kode Sumber & Sistem Prediksi Final
## Implementasi Pipeline Rekayasa Fitur, Benchmark 5 Model, & Exact TreeSHAP

Folder ini berisi seluruh kode Python yang dapat direproduksi sepenuhnya (*fully reproducible*) untuk eksperimen UAS Riset Informatika.

---

### 📂 Daftar Modul Kode

| Berkas | Fungsi Utama | Keluaran yang Dihasilkan |
| :--- | :--- | :--- |
| **`preprocessing.py`** | Rekayasa 8 fitur domain baru, analisis multikolinearitas (VIF), split terstratifikasi 80:20, dan fit `StandardScaler` hanya pada data latih (*no data leakage*). | `UAS/Dataset-Final/*.csv`, `dataset_metadata.json`, `scaler.joblib`, `feature_vif_summary.csv`. |
| **`train_and_evaluate.py`** | Tuning `GradientBoostingClassifier` via `RandomizedSearchCV`, benchmark 5 model (5-Fold Stratified CV & Test Set), optimasi *cost-sensitive threshold* ($\text{Cost}=3\cdot FN + FP$), studi ablasi fitur & horizon waktu, serta uji signifikansi statistik (Paired t-test & Exact McNemar). | `results/experiment_results.json`, `results/gb_proposed_model.joblib`, serta `fig1`–`fig4` (300 DPI). |
| **`xai_explainer.py`** | Implementasi murni NumPy **Exact Path-Dependent TreeSHAP** (Lundberg et al., 2020 - Algorithm 2), verifikasi Aksioma Efisiensi (`error < 1e-4`), analisis Global & Local Waterfall, evaluasi kualitas XAI (*Faithfulness AOPC* & *Lipschitz Stability*), serta pemetaan intervensi preskriptif. | `results/xai_results.json`, serta `fig5`–`fig7` (300 DPI). |
| **`build_paper_docx.py`** | Generator otomatis dokumen **Draft Paper Publikasi** format `.docx` lengkap dengan tabel hasil dan gambar 300 DPI tersemat. | `UAS/Draft-Paper/Draft_Paper_Publikasi.docx`. |
| **`build_presentation.py`** | Generator otomatis **Slide Presentasi Sidang UAS** 16:9 (16 slide) berbasis `python-pptx` lengkap dengan visual dan *speaker notes*. | `UAS/Presentasi/Presentasi_UAS_Riset_Informatika.pptx`. |

---

### 🚀 Urutan Eksekusi Replikasi Eksperimen

```bash
python UAS/Kode/preprocessing.py
python UAS/Kode/train_and_evaluate.py
python UAS/Kode/xai_explainer.py
python UAS/Kode/build_paper_docx.py
python UAS/Kode/build_presentation.py
```

---

### ✅ Verifikasi Teknis Utama
* **Exact TreeSHAP Efficiency Axiom**: Terverifikasi pada seluruh $N=885$ sampel uji dengan error maksimum **`1.15e-14`**.
* **Reproducibility**: Seluruh partisi dan pengacakan dikunci dengan `random_state=42`.
