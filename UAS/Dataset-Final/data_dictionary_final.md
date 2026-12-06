# 📚 Kamus Data Final (Final Data Dictionary)
## Riset UAS: Deteksi Dini Risiko Mahasiswa Drop-Out Menggunakan Gradient Boosting & Exact TreeSHAP

Dokumen ini mendeskripsikan dataset final yang telah melalui tahap **pembersihan, rekayasa fitur (*feature engineering*), analisis multikolinearitas (VIF), dan pembagian data terstratifikasi 80:20** tanpa kebocoran data (*no data leakage*).

---

### 1. Ringkasan Dataset Final

| Parameter | Nilai |
| :--- | :--- |
| **Sumber Data Mentah** | `UTS/02-Dataset/student_dropout_dataset.csv` (Kaggle / UCI ML Repo ID: 697) |
| **Total Observasi** | **4.424 Mahasiswa** (`missing values = 0`) |
| **Total Fitur Prediktor** | **42 Fitur** (34 Fitur Asli + 8 Fitur Rekayasa Domain) |
| **Variabel Target** | `Target` (3-Kelas: Graduate, Dropout, Enrolled) & `Target_Dropout` (Biner: 0/1) |
| **Data Latih (`train_final.csv`)** | **3.539 baris** (Non-Dropout: 2.402 [67.87%], Dropout: 1.137 [32.13%]) |
| **Data Uji (`test_final.csv`)** | **885 baris** (Non-Dropout: 601 [67.91%], Dropout: 284 [32.09%]) |

---

### 2. Daftar 8 Fitur Rekayasa Baru (*Engineered Features*)

Seluruh fitur baru dihitung secara deterministik per observasi mahasiswa sehingga **bebas dari kebocoran statistik antar-sampel**:

| No | Nama Fitur Baru | Formula Matematis | Domain | Justifikasi Akademik & Finansial |
|:---:|:---|:---|:---:|:---|
| 35 | `Sem1_approval_rate` | $\frac{\text{S1\_approved}}{\text{S1\_enrolled}}$ (0 jika enrolled = 0) | Akademik S1 | Mengukur proporsi keberhasilan studi Semester 1 relatif terhadap beban SKS yang diambil. |
| 36 | `Sem2_approval_rate` | $\frac{\text{S2\_approved}}{\text{S2\_enrolled}}$ (0 jika enrolled = 0) | Akademik S2 | Mengukur proporsi kelulusan SKS Semester 2 secara ternormalisasi. |
| 37 | `Sem1_eval_efficiency` | $\frac{\text{S1\_approved}}{\text{S1\_evaluations}}$ (0 jika eval = 0) | Akademik S1 | Efisiensi kelulusan terhadap frekuensi asesmen/ujian ulang di Semester 1. |
| 38 | `Sem2_eval_efficiency` | $\frac{\text{S2\_approved}}{\text{S2\_evaluations}}$ (0 jika eval = 0) | Akademik S2 | Efisiensi kelulusan terhadap frekuensi asesmen di Semester 2. |
| 39 | `Grade_trend_s2_minus_s1` | $\text{S2\_grade} - \text{S1\_grade}$ | Tren Tahun 1 | Menangkap lintasan (*trajectory*) peningkatan atau penurunan nilai akademik Semester 1 $\rightarrow$ 2. |
| 40 | `Approved_trend_s2_minus_s1` | $\text{S2\_approved} - \text{S1\_approved}$ | Tren Tahun 1 | Mengukur perubahan jumlah mata kuliah yang lulus antara Semester 1 dan Semester 2. |
| 41 | `Total_approved_year1` | $\text{S1\_approved} + \text{S2\_approved}$ | Akademik Tahun 1 | Akumulasi total kelulusan SKS/unit selama tahun pertama kuliah. |
| 42 | `Financial_risk_index` | $2 \times (1 - \text{Tuition\_up\_to\_date}) + \text{Debtor} - \text{Scholarship}$ | Finansial | Indeks komposit tekanan ekonomi mahasiswa (rentang $-1$ = penerima beasiswa lancar hingga $+3$ = menunggak & UKT macet). |

---

### 3. Ringkasan Fitur Asli (1 - 34)

34 fitur asli dari dataset Kaggle/UCI dipertahankan utuh sesuai dokumentasi [`UTS/02-Dataset/data_dictionary.md`](../../UTS/02-Dataset/data_dictionary.md):
* **Demografi & Personal (7 fitur)**: `Marital_status`, `Nacionality`, `Displaced`, `Educational_special_needs`, `Gender`, `Age_at_enrollment`, `International`.
* **Pendaftaran & Program Studi (5 fitur)**: `Application_mode`, `Application_order`, `Course`, `Daytime_evening_attendance`, `Previous_qualification`.
* **Sosio-Ekonomi & Finansial (7 fitur)**: `Mothers_qualification`, `Fathers_qualification`, `Mothers_occupation`, `Fathers_occupation`, `Scholarship_holder`, `Debtor`, `Tuition_fees_up_to_date`.
* **Akademik Semester 1 (6 fitur)**: `Curricular_units_1st_sem_credited`, `enrolled`, `evaluations`, `approved`, `grade`, `without_evaluations`.
* **Akademik Semester 2 (6 fitur)**: `Curricular_units_2nd_sem_credited`, `enrolled`, `evaluations`, `approved`, `grade`, `without_evaluations`.
* **Makro-Ekonomi (3 fitur)**: `Unemployment_rate`, `Inflation_rate`, `GDP`.

---

### 4. Hasil Analisis Multikolinearitas (*Variance Inflation Factor* / VIF)

Analisis VIF dihitung eksklusif pada `train_final.csv` ($N = 3.539$) dan disimpan di [`feature_vif_summary.csv`](feature_vif_summary.csv):
* **19 fitur** memiliki nilai $\text{VIF} > 10$, di mana **11 fitur** di antaranya bersifat *exact linear collinearity* ($R^2 = 1.0$) akibat kombinasi linear dari 4 fitur komposit (`Grade_trend_s2_minus_s1`, `Approved_trend_s2_minus_s1`, `Total_approved_year1`, `Financial_risk_index`) dengan fitur pembentuknya.
* **4 fitur rasio** memiliki VIF non-eksak tinggi karena transformasi rasio non-linear: `Sem2_approval_rate` (VIF = 75.119), `Sem1_approval_rate` (VIF = 72.890), `Sem2_eval_efficiency` (VIF = 20.918), dan `Sem1_eval_efficiency` (VIF = 19.117).
* **23 fitur** lainnya (demografi, pendaftaran, makro-ekonomi, dan evaluasi tanpa ujian) memiliki $\text{VIF} < 10$ (mayoritas $1.01 - 2.37$).
* **Implikasi Pemodelan**: Kehadiran multikolinearitas pada fitur turunan menjadi dasar pemilihan **Gradient Boosting** sebagai model utama karena arsitektur berbasis pohon keputusan kebal terhadap kolinearitas antarfitur dan tetap mampu memanfaatkan interaksi rasio non-linear secara efektif.
