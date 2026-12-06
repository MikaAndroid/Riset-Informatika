# 💾 UAS: Dataset Final & Feature Engineering
## Data Preprocessing, Feature Selection, dan Dataset Akhir

Folder ini berisi **Dataset Akhir (Final)** yang digunakan dalam seluruh eksperimen UAS Riset Informatika, lengkap dengan hasil rekayasa fitur, analisis VIF, dan partisi latih-uji terisolasi.

---

### 📂 Berkas di Folder Ini
* **`dataset_final_engineered.csv`**: Dataset lengkap hasil rekayasa fitur (4.424 baris $\times$ 44 kolom).
* **`train_final.csv`**: Partisi data latih terstratifikasi 80% (3.539 baris; 1.137 Dropout [32.13%]).
* **`test_final.csv`**: Partisi data uji terisolasi 20% (885 baris; 284 Dropout [32.09%]).
* **`data_dictionary_final.md`**: Kamus data lengkap 42 fitur prediktor (34 asli + 8 rekayasa baru) dan interpretasi VIF.
* **`feature_vif_summary.csv`**: Tabel hasil perhitungan *Variance Inflation Factor* (VIF) seluruh fitur pada data latih.
* **`dataset_metadata.json`**: Metadata terstruktur (jumlah sampel, distribusi kelas, ringkasan VIF).
* **`scaler.joblib`**: Objek `StandardScaler` yang di-*fit* eksklusif pada `train_final.csv` (*no data leakage*).

---

### ⚙️ Rekapitulasi Rekayasa Fitur (8 Fitur Baru)
1. `Sem1_approval_rate` & `Sem2_approval_rate` — Rasio kelulusan mata kuliah per semester.
2. `Sem1_eval_efficiency` & `Sem2_eval_efficiency` — Rasio kelulusan per asesmen yang diikuti.
3. `Grade_trend_s2_minus_s1` & `Approved_trend_s2_minus_s1` — Perubahan performa Semester 1 ke Semester 2.
4. `Total_approved_year1` — Total SKS/unit lulus sepanjang tahun pertama.
5. `Financial_risk_index` — Indeks risiko finansial gabungan UKT macet, tunggakan, dan status beasiswa.

---

### 🔄 Cara Meregenerasi Dataset Final
```bash
python UAS/Kode/preprocessing.py
```
