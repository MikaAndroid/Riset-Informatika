# Early Detection of Student Drop-Out Risk in Higher Education Using Cost-Sensitive Gradient Boosting and Exact TreeSHAP Explainability

**Deteksi Dini Risiko Mahasiswa Drop-Out pada Pendidikan Tinggi Menggunakan Gradient Boosting Berbasis Biaya Asimetris dan Exact TreeSHAP**

**[Nama Mahasiswa / Peneliti]** $^{1,*}$, **[Nama Dosen Pembimbing]** $^{1}$  
$^{1}$ *Program Studi Informatika / Ilmu Komputer, Fakultas Teknologi Informasi*  
*Corresponding Author: [email.mahasiswa@kampus.ac.id]*

---

## Abstract / Abstrak

**Abstract—** High student drop-out rates in higher education impose severe academic, financial, and accreditation burdens on universities. Although existing Educational Data Mining (EDM) models achieve competitive predictive accuracy, most operate as opaque black-box systems, rely on late-stage academic records (Semesters 4–6), overlook asymmetric misclassification costs under class imbalance, and lack prescriptive guidance for academic advisors. To bridge these gaps, this study proposes an interpretable early-warning framework combining **Cost-Sensitive Gradient Boosting** with **Exact Path-Dependent TreeSHAP** restricted strictly to first-year student records (Semesters 1 and 2). Using the empirical Kaggle/UCI benchmark dataset (*Predict Students' Dropout and Academic Success*, $N = 4,424$; 32.12% dropout prevalence), we engineer eight domain-specific ratio, trajectory, and financial-risk features (42 features total) evaluated under a leak-free Stratified 5-Fold Cross-Validation and isolated holdout test protocol ($N_{\text{test}} = 885$). Across five benchmarked classifiers, the tuned Gradient Boosting model outperforms Logistic Regression, Decision Tree, Random Forest, and HistGradientBoosting, achieving a test **PR-AUC of 0.9145**, **ROC-AUC of 0.9391**, **Macro-F1 of 0.8748**, and **Accuracy of 89.38%** (exact McNemar $p = 0.01266$ vs. Logistic Regression). Applying out-of-fold asymmetric cost-threshold optimization ($\text{Cost} = 3\cdot FN + 1\cdot FP$, $\tau_{\text{cost}} = 0.36$) raises dropout Recall from 0.7852 to **0.8310** while reducing total institutional misclassification cost from 216 to **199**. Exact TreeSHAP passes the Efficiency Axiom across all 885 test instances with maximum residual error **$1.15 \times 10^{-14}$**, reveals that three engineered features (`Sem2_approval_rate`, `Financial_risk_index`, and `Sem1_approval_rate`) are the top global risk drivers, demonstrates high faithfulness (AOPC PR-AUC drop = **0.2305** vs. 0.0149 random masking) and local Lipschitz stability (**1.41%** relative $L_2$ deviation; **97.93%** Top-5 Jaccard overlap), and maps flagged students into actionable financial, academic, or hybrid interventions.

**Keywords:** *Educational Data Mining, Student Drop-Out Prediction, Gradient Boosting, Exact TreeSHAP, Explainable AI, Cost-Sensitive Learning, Imbalanced Classification.*

---

**Abstrak—** Tingginya angka putus studi (*drop-out*) di perguruan tinggi menimbulkan beban finansial, operasional, dan akreditasi yang signifikan. Meskipun model *Educational Data Mining* (EDM) terdahulu mampu mencapai akurasi prediktif yang baik, mayoritas masih bersifat kotak hitam (*black-box*), bergantung pada rekam jejak semester lanjut (Semester 4–6), mengabaikan biaya kesalahan asimetris pada data tidak seimbang, serta belum menyediakan rekomendasi intervensi konkret bagi dosen pembimbing akademik. Penelitian ini mengusulkan kerangka sistem peringatan dini (*early-warning system*) yang memadukan **Gradient Boosting Berbasis Biaya Asimetris** dan **Exact Path-Dependent TreeSHAP** yang dibatasi ketat pada data tahun pertama perkuliahan (Semester 1 dan Semester 2). Menggunakan dataset empiris Kaggle/UCI ($N = 4.424$ mahasiswa; prevalensi *drop-out* 32,12%), kami merancang delapan fitur rekayasa domain baru berbasis rasio kelulusan, tren semester, dan indeks risiko finansial (total 42 fitur) yang dievaluasi dengan *Stratified 5-Fold Cross-Validation* dan *holdout test set* terisolasi ($N_{\text{test}} = 885$). Di antara lima model pembanding, model *Gradient Boosting* yang dioptimasi mencapai skor uji **PR-AUC 0,9145**, **ROC-AUC 0,9391**, **Macro-F1 0,8748**, dan **Akurasi 89,38%** (uji McNemar eksak $p = 0,01266$ terhadap Regresi Logistik). Optimasi *threshold* berbasis biaya asimetris ($\text{Cost} = 3\cdot FN + 1\cdot FP$, $\tau_{\text{cost}} = 0,36$) meningkatkan *Recall* deteksi *drop-out* dari 0,7852 menjadi **0,8310** sekaligus menekan total biaya kesalahan dari 216 menjadi **199**. Implementasi Exact TreeSHAP memenuhi Aksioma Efisiensi pada seluruh 885 sampel uji dengan galat maksimum **$1,15 \times 10^{-14}$**, membuktikan tiga fitur rekayasa baru (`Sem2_approval_rate`, `Financial_risk_index`, `Sem1_approval_rate`) sebagai pendorong risiko paling dominan, mencatat tingkat *faithfulness* tinggi (AOPC penurunan PR-AUC = **0,2305** vs 0,0149 *masking* acak) dan stabilitas lokal Lipschitz (**1,41%** deviasi $L_2$ relatif; **97,93%** irisan Top-5 Jaccard), serta memetakan 291 mahasiswa berisiko ke dalam skema intervensi preskriptif yang terarah.

**Kata Kunci:** *Educational Data Mining, Prediksi Drop-Out Mahasiswa, Gradient Boosting, Exact TreeSHAP, Explainable AI, Cost-Sensitive Learning.*

---

## I. Introduction

Higher education retention is a cornerstone of institutional sustainability, student social mobility, and academic accreditation quality. First-year student attrition remains a persistent global challenge: students who withdraw prematurely incur unrecoverable tuition debt and lost career momentum, while universities suffer revenue instability and diminished graduation KPIs. Within Informatics and Computer Science, Educational Data Mining (EDM) and Learning Analytics offer data-driven mechanisms to identify at-risk cohorts before academic failure becomes irreversible [1], [2].

Despite substantial progress in predictive accuracy using Random Forests, Support Vector Machines, and Deep Neural Networks, deploying automated early-warning models into university advising workflows remains constrained by four unresolved research gaps:

1. **Methodological Opacity (Black-Box Gap)**: High-performing ensemble and neural models output scalar risk scores without transparent causal attribution, eroding trust among deans and academic advisors (*Dosen Wali*) who must justify intervention decisions [3], [4].
2. **Temporal Delay (Late-Detection Horizon Gap)**: Many published predictors aggregate transcripts up to Semesters 4–6 [5], leaving insufficient lead time for corrective academic or financial remediation.
3. **Class Imbalance & Asymmetric Cost Blindness (Evaluation Gap)**: Student drop-out is naturally a minority class, and failing to detect an at-risk student (*False Negative*, FN) carries far greater institutional and human cost than scheduling an unnecessary advisory consultation (*False Positive*, FP). Reporting *Overall Accuracy* alone masks poor minority sensitivity [6], [7].
4. **Lack of Actionable Prescriptions (Prescriptive Gap)**: Standard binary outputs (`Dropout` vs. `Persist`) fail to distinguish whether a student's risk stems from tuition arrears requiring emergency financial aid or failed prerequisite coursework requiring academic mentoring [8].

To address all four gaps simultaneously, this study presents an end-to-end interpretable early-warning framework built on authentic institutional records ($N = 4,424$). Our core contributions are fourfold:

* **Domain-Grounded Early-Year Feature Engineering**: We formulate eight leak-free engineered features capturing semester-wise approval ratios, evaluation efficiency, Sem 1-to-Sem 2 grade/credit trajectories, and a composite `Financial_risk_index`, strictly confined to first-year academic and admission indicators.
* **Cost-Sensitive Gradient Boosting & Threshold Calibration**: We benchmark five model families under leak-free Stratified 5-Fold Cross-Validation and optimize the classification decision boundary $\tau_{\text{cost}}$ on out-of-fold probabilities to minimize an explicit asymmetric institutional cost function ($\text{Cost} = 3\cdot FN + 1\cdot FP$).
* **Exact Path-Dependent TreeSHAP Implementation & Axiom Verification**: Rather than relying on heuristic permutation importances or approximate sampling explainers, we implement Exact Path-Dependent TreeSHAP (Lundberg et al., Algorithm 2) [9] directly over the boosted ensemble trees, mathematically verifying the Efficiency Axiom across all 885 test instances ($1.15 \times 10^{-14}$ maximum residual).
* **Formal XAI Quality Auditing & Prescriptive Mapping**: We empirically audit explanation *Faithfulness* (AOPC feature-masking curve) and *Local Lipschitz Stability* ($\epsilon = 0.01\sigma$), and translate individual SHAP decompositions into a concrete four-tier prescriptive intervention protocol for academic advisors.

---

## II. Related Work

Early EDM research relied heavily on interpretable white-box models such as Decision Trees and Logistic Regression [10]. While transparent, linear and single-tree models struggle to capture non-linear interactions between socioeconomic stress and academic momentum. Subsequent studies demonstrated that tree-based ensembles—including XGBoost, LightGBM, CatBoost, and Random Forests—consistently outperform single classifiers on tabular student records [11]–[13]. Realinho et al. [1] curated the benchmark Polytechnic Institute of Portalegre dataset ($N = 4,424$), achieving ~77.2% three-class accuracy across standard classifiers, yet without addressing imbalance-resilient ranking metrics (PR-AUC), asymmetric cost thresholds, or individual-level explainability.

More recently, systematic reviews by Rastrollo-Guerrero et al. [14] noted that fewer than 12% of EDM studies incorporate formal explainability layers. Baranyi et al. [8] applied CatBoost with global SHAP summaries to European engineering cohorts, while Stupariu et al. [15] highlighted Precision-Recall AUC (PR-AUC) under class imbalance. Table I synthesizes how the proposed framework advances beyond representative state-of-the-art studies.

**Table I. Comparative Synthesis of Representative State-of-the-Art Studies**

| Study | Method / Model | Horizon | Imbalance / Cost Handling | XAI & Audit | Prescriptive Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Agrusti et al. (2020) [10] | Decision Tree, LogReg | Multi-year | None | White-box only | None |
| Albreiki et al. (2021) [5] | XGBoost, AdaBoost | Up to Sem 6 | Accuracy focus | None | None |
| Realinho et al. (2022) [1] | RF, SVM, MLP | Year 1 | Basic balance | None | None |
| Bhat et al. (2022) [16] | DNN & LSTM | LMS Clickstream | ROC-AUC | Black-box | None |
| Baranyi et al. (2023) [8] | CatBoost + SHAP | Multi-semester | Accuracy focus | Global SHAP | Limited |
| Stupariu et al. (2024) [15] | Stacking (RF+XGB) | Multi-year | PR-AUC | None | None |
| **Proposed Framework (2026)** | **Tuned Gradient Boosting** | **Strict Year 1 (S1–S2)** | **PR-AUC + Asymmetric $\tau_{\text{cost}}$** | **Exact TreeSHAP + Faithfulness & Lipschitz Audit** | **4-Tier Financial / Academic / Hybrid Mapping** |

---

## III. Methodology

### A. Dataset and Exploratory Characteristics
We utilize the authentic public benchmark dataset *Predict Students' Dropout and Academic Success* sourced from Kaggle and the UCI Machine Learning Repository (Dataset ID: 697) [1], comprising $N = 4,424$ undergraduate records with zero missing values across 34 original attributes spanning demographics, admission pathways, parental socioeconomic background, tuition compliance, first- and second-semester curricular performance, and regional macroeconomic indicators. Following institutional early-warning practice, we formulate binary drop-out detection (`Target_Dropout = 1` for `Dropout`, $n = 1,421$ [32.12%]; `0` for `Graduate` [$n = 2,209$, 49.93%] or `Enrolled` [$n = 794$, 17.95%], totaling $3,003$ [67.88%], imbalance ratio $1 : 2.11$).

![EDA Distribution and Dropout Risk Groups](figures/fig1_eda_distribution_correlation.png)  
*Fig. 1. (a) Empirical 3-class academic status distribution ($N = 4,424$); (b) Empirical drop-out rate across key financial and second-semester academic risk cohorts.*

As illustrated in Fig. 1(b), empirical drop-out risk exhibits stark structural separation: students with overdue tuition (`Tuition_fees_up_to_date = 0`) experience an **86.6%** drop-out rate versus **24.7%** for compliant payers; debtors experience **62.0%** drop-out; scholarship holders exhibit only **12.2%** drop-out; and students passing fewer than 50% of second-semester units (`Sem2_approval_rate < 0.5`) suffer a **78.5%** drop-out rate compared to **14.6%** among peers passing $\ge 50\%$.

### B. Leak-Free Feature Engineering, Splitting, and VIF Audit
To capture normalized academic efficiency, semester-to-semester momentum, and cumulative financial strain without introducing cross-sample statistical leakage, we deterministically engineer 8 per-student features (bringing total predictors to 42):

1. `Sem1_approval_rate` $= \text{S1}_{\text{approved}} / \text{S1}_{\text{enrolled}}$ (0 if enrolled $= 0$)
2. `Sem2_approval_rate` $= \text{S2}_{\text{approved}} / \text{S2}_{\text{enrolled}}$ (0 if enrolled $= 0$)
3. `Sem1_eval_efficiency` $= \text{S1}_{\text{approved}} / \text{S1}_{\text{evaluations}}$ (0 if evaluations $= 0$)
4. `Sem2_eval_efficiency` $= \text{S2}_{\text{approved}} / \text{S2}_{\text{evaluations}}$ (0 if evaluations $= 0$)
5. `Grade_trend_s2_minus_s1` $= \text{S2}_{\text{grade}} - \text{S1}_{\text{grade}}$
6. `Approved_trend_s2_minus_s1` $= \text{S2}_{\text{approved}} - \text{S1}_{\text{approved}}$
7. `Total_approved_year1` $= \text{S1}_{\text{approved}} + \text{S2}_{\text{approved}}$
8. `Financial_risk_index` $= 2 \cdot (1 - \text{Tuition\_fees\_up\_to\_date}) + \text{Debtor} - \text{Scholarship\_holder}$

The engineered dataset ($4,424 \times 44$) is partitioned via stratified 80:20 splitting (`random_state=42`) into `train_final.csv` ($N = 3,539$; 1,137 Dropouts [32.13%]) and an isolated holdout `test_final.csv` ($N = 885$; 284 Dropouts [32.09%]). A `StandardScaler` is fitted strictly on `train_final` only. A Variance Inflation Factor (VIF) audit on `train_final` (Table II) identifies 19 features with $\text{VIF} > 10$ (including 11 exact linear collinearities from composite trend/index features and 4 non-exact ratio features with $\text{VIF} \in [19.12, 75.12]$), while 23 demographic, admission, and macroeconomic features remain below $\text{VIF} = 10$. This multicollinearity motivates regularized tree-based boosting, which naturally partitions non-linear ratios without matrix inversion instability.

**Table II. Summary of Variance Inflation Factor (VIF) Audit on `train_final` ($N = 3,539$)**

| Engineered Feature | $R^2$ vs. Remaining Features | VIF | Collinearity Category |
| :--- | :---: | :---: | :--- |
| `Grade_trend_s2_minus_s1` | 1.0000 | $> 999$ | Exact linear composite ($\text{S2}-\text{S1}$) |
| `Approved_trend_s2_minus_s1` | 1.0000 | $> 999$ | Exact linear composite ($\text{S2}-\text{S1}$) |
| `Total_approved_year1` | 1.0000 | $> 999$ | Exact linear composite ($\text{S1}+\text{S2}$) |
| `Financial_risk_index` | 1.0000 | $> 999$ | Exact linear financial index |
| `Sem2_approval_rate` | 0.9867 | 75.119 | High non-linear ratio collinearity |
| `Sem1_approval_rate` | 0.9863 | 72.890 | High non-linear ratio collinearity |
| `Sem2_eval_efficiency` | 0.9522 | 20.918 | Moderate-high ratio collinearity |
| `Sem1_eval_efficiency` | 0.9477 | 19.117 | Moderate-high ratio collinearity |

### C. Model Benchmarking & Cost-Sensitive Threshold Optimization
We benchmark five distinct model families under Stratified 5-Fold Cross-Validation on `train_final`:
1. **Logistic Regression (Linear Baseline)** with `StandardScaler` inside a CV `Pipeline` and `class_weight='balanced'`.
2. **Decision Tree (White-Box Baseline)** (`max_depth=6`, `min_samples_leaf=10`, `class_weight='balanced'`).
3. **Random Forest (Bagging Ensemble)** (`n_estimators=200`, `max_depth=12`, `min_samples_leaf=3`, `class_weight='balanced'`).
4. **HistGradientBoosting** (`max_iter=200`, `learning_rate=0.05`, `max_depth=5`, `class_weight='balanced'`).
5. **Gradient Boosting (Proposed Tuned)** tuned via `RandomizedSearchCV` (16 iterations, Stratified 5-Fold CV optimizing `average_precision`), yielding optimal hyperparameters: `n_estimators=250`, `learning_rate=0.03`, `max_depth=4`, `subsample=0.9`, `min_samples_leaf=20`. Comparing unweighted vs. sample-weighted fitting on CV PR-AUC ($0.8830$ vs. $0.8804$), unweighted gradient updates preserve superior probability calibration, which is subsequently adjusted at the decision threshold stage.

Because failing to intervene on a true dropout student ($\text{Cost}(FN)$) is substantially costlier than a preventive advising check-in ($\text{Cost}(FP)$), we define an asymmetric expected institutional cost function:

$$\text{Cost}(\tau) = 3 \cdot FN(\tau) + 1 \cdot FP(\tau)$$

We sweep $\tau \in [0.10, 0.90]$ (step 0.01) exclusively on **out-of-fold (OOF) CV probabilities** of `train_final` to select $\tau_{\text{cost}}$ without touching the test set.

### D. Exact Path-Dependent TreeSHAP & Formal XAI Quality Audits
Given a boosted additive ensemble $f(x) = \phi_0 + \eta \sum_{m=1}^{M} h_m(x)$ in log-odds space, we implement **Exact Path-Dependent TreeSHAP** (Lundberg et al., Algorithm 2) [9] recursively tracking subset coverage fractions $(z, o)$ and polynomial subset weights $w$ via `EXTEND`, `UNWIND`, and `RECURSE` directly over the `DecisionTreeRegressor` structures of `GradientBoostingClassifier`. Because scikit-learn updates only terminal leaf values during Newton-Raphson log-odds steps, each tree's expected value is computed precisely from weighted leaf expectations. TreeSHAP guarantees the four Shapley axioms—*Efficiency*, *Symmetry*, *Dummy*, and *Additivity*—such that for every instance $x$:

$$f(x) = \phi_0 + \sum_{j=1}^{42} \phi_j(x)$$

We further audit explanation quality along two formal dimensions:
1. **Explanation Faithfulness (Fidelity)**: Masking the top-$k$ global SHAP features ($k \in \{1, 3, 5, 8, 12, 15\}$) with `train_final` medians and measuring the Area Over the Perturbation Curve ($\text{AOPC}_{\text{PR-AUC}}$) relative to 10-seed random masking.
2. **Local Lipschitz Stability**: Perturbing continuous predictors of $N = 100$ test instances by Gaussian noise $\epsilon = 0.01\sigma_j$ over 5 trials and measuring mean relative $L_2$ SHAP deviation $\|\Phi(x') - \Phi(x)\|_2 / \|\Phi(x)\|_2$ alongside Top-5 feature Jaccard rank stability.

Finally, each student flagged above $\tau_{\text{cost}}$ is automatically routed into one of four prescriptive intervention tiers based on domain-aggregated positive SHAP log-odds shares ($\text{Financial}$ vs. $\text{Academic}$ vs. $\text{Demographic/Macro}$).

---

## IV. Experimental Results

### A. Five-Model Benchmark (5-Fold CV & Isolated Test Set)
Table III summarizes the Stratified 5-Fold Cross-Validation results (`train_final`, $N = 3,539$) and isolated holdout evaluation (`test_final`, $N = 885$) across all five classifiers at default threshold $\tau = 0.50$.

**Table III. Five-Model Performance Comparison (5-Fold CV Mean $\pm$ SD and Holdout Test Set $N = 885$)**

| Model | CV PR-AUC | CV ROC-AUC | Test Acc | Test Prec | Test Recall | Test F1 | Test Macro-F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | $0.8756 \pm 0.0138$ | $0.9189 \pm 0.0126$ | 0.8723 | 0.7841 | 0.8310 | 0.8068 | 0.8557 | 0.9295 | 0.8960 |
| Decision Tree (White-Box) | $0.7975 \pm 0.0310$ | $0.8905 \pm 0.0143$ | 0.8610 | 0.7710 | 0.8063 | 0.7883 | 0.8424 | 0.9075 | 0.8448 |
| Random Forest (Bagging) | $0.8759 \pm 0.0156$ | $0.9174 \pm 0.0124$ | 0.8904 | 0.8258 | 0.8345 | **0.8301** | 0.8746 | 0.9340 | 0.9046 |
| HistGradientBoosting | $0.8799 \pm 0.0159$ | $0.9179 \pm 0.0105$ | 0.8859 | 0.8123 | **0.8380** | 0.8250 | 0.8701 | 0.9349 | 0.9113 |
| **Gradient Boosting (Proposed)** | **$0.8830 \pm 0.0152$** | **$0.9203 \pm 0.0125$** | **0.8938** | **0.8711** | 0.7852 | 0.8259 | **0.8748** | **0.9391** | **0.9145** |

The proposed tuned Gradient Boosting model achieves the **highest CV PR-AUC (0.8830)**, **highest CV ROC-AUC (0.9203)**, **highest Test PR-AUC (0.9145)**, **highest Test ROC-AUC (0.9391)**, **highest Test Macro-F1 (0.8748)**, **highest Test Accuracy (89.38%)**, and **highest Test Precision (87.11%)**—far exceeding the white-box Decision Tree baseline (+0.0697 Test PR-AUC) and outperforming Logistic Regression (+0.0185 Test PR-AUC). Statistical significance testing confirms that the test-set improvement over Logistic Regression is statistically significant under an exact two-sided McNemar's test ($n_{01} = 36$ cases corrected by GB vs. $n_{10} = 17$, **$p = 0.01266 < 0.05$**; paired $t$-test on 5-fold CV PR-AUC yields $t = 2.5639, p = 0.0624$). Fig. 2 illustrates the superior separation of the proposed model across all operating points.

![Model Comparison ROC and PR Curves](figures/fig2_model_comparison_roc_pr.png)  
*Fig. 2. Receiver Operating Characteristic (a) and Precision-Recall (b) curves comparing all five models on the isolated holdout test set ($N = 885$; baseline dropout prevalence = 0.321).*

### B. Cost-Sensitive Threshold Optimization
Out-of-fold probability sweeping on `train_final` identifies $\tau_{F1} = 0.40$ and cost-optimal $\tau_{\text{cost}} = 0.36$. Table IV and Fig. 3 demonstrate how applying $\tau_{\text{cost}} = 0.36$ on `test_final` shifts the operational trade-off in favor of student retention.

**Table IV. Threshold Calibration Impact on Holdout Test Set ($N = 885$) for Proposed Gradient Boosting**

| Operating Point | Threshold ($\tau$) | Accuracy | Precision | Recall (Sensitivity) | F1 (Dropout) | TN / FP / FN / TP | Institutional Cost ($3\cdot FN + FP$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Threshold | 0.50 | **0.8938** | **0.8711** | 0.7852 | 0.8259 | 568 / 33 / 61 / 223 | 216 |
| OOF F1-Optimal ($\tau_{F1}$) | 0.40 | 0.8893 | 0.8298 | 0.8239 | **0.8269** | 553 / 48 / 50 / 234 | **198** |
| **OOF Cost-Optimal ($\tau_{\text{cost}}$)** | **0.36** | 0.8836 | 0.8110 | **0.8310** | 0.8209 | 546 / 55 / 48 / 236 | **199** |

Lowering the decision threshold from 0.50 to $\tau_{\text{cost}} = 0.36$ rescues **13 additional at-risk students** ($FN$ drops from 61 to 48, raising Recall from 78.52% to **83.10%**) at the modest cost of 22 additional low-cost advisory check-ins ($FP$ rises from 33 to 55), cutting total asymmetric institutional cost from 216 to 199 (**7.87% cost reduction**) while maintaining strong Precision (**81.10%**).

![Confusion Matrix and Cost Optimization](figures/fig3_confusion_threshold_analysis.png)  
*Fig. 3. Confusion matrices at default $\tau = 0.50$ (a) and cost-optimal $\tau_{\text{cost}} = 0.36$ (b), alongside the out-of-fold asymmetric cost, recall, and precision curves (c).*

### C. Ablation Studies: Feature Engineering & Temporal Horizon
To quantify the isolated contributions of our 8 engineered features and early-stage horizon selection, Table V and Fig. 4 present controlled ablations using identical tuned Gradient Boosting hyperparameters.

**Table V. Ablation Studies on Feature Engineering and Observation Horizon (Holdout Test Set $N = 885$)**

| Ablation Configuration | Features | CV PR-AUC | Test Accuracy | Test Recall | Test Macro-F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Baseline Features | 34 | $0.8811 \pm 0.0121$ | 0.8893 | 0.7782 | 0.8694 | 0.9376 | 0.9102 |
| **Engineered Full Year 1 (Proposed)** | **42** | **$0.8830 \pm 0.0152$** | **0.8938** | **0.7852** | **0.8748** | **0.9391** | **0.9145** |
| Early-Stage Semester 1 Only | 31 | $0.8608 \pm 0.0127$ | 0.8667 | 0.7254 | 0.8411 | 0.9187 | 0.8863 |

Two practical findings emerge: (1) adding the 8 engineered ratio, trajectory, and financial-risk features improves every single evaluation metric over raw attributes alone (+0.0043 PR-AUC, +0.0054 Macro-F1, +0.0070 Recall, and lower Test Cost from 224 to 216); (2) even when restricted strictly to **Semester 1 Only** (31 features, before any second-semester grades exist), the model already attains a strong **Test PR-AUC of 0.8863** and **ROC-AUC of 0.9187**, enabling a two-stage institutional deployment (preliminary triage at end of Semester 1, refined diagnosis at end of Semester 2).

![Ablation Studies](figures/fig4_ablation_study.png)  
*Fig. 4. Controlled ablation comparison: (a) 34 raw features vs. 42 engineered features; (b) Semester 1 only (31 features) vs. Full Year 1 S1+S2 (42 features).*

---

## V. Explainability & Actionable Discussion

### A. Exact TreeSHAP Verification & Global Feature Attribution
Across all $N = 885$ holdout test instances, our exact path-dependent TreeSHAP implementation satisfies the additive Efficiency Axiom ($f(x) = \phi_0 + \sum \phi_j(x)$ with $\phi_0 = -1.123795$ log-odds) with a maximum numerical residual error of **$1.15 \times 10^{-14}$** (double-precision machine epsilon).

![Global TreeSHAP Summary](figures/fig5_shap_global_summary.png)  
*Fig. 5. Global Exact TreeSHAP attribution on the holdout test set ($N = 885$): (a) Top-12 mean absolute SHAP values; (b) Beeswarm distribution of feature value impact in log-odds.*

Remarkably, **the top three global drivers of drop-out risk are all newly engineered features**:
1. **`Sem2_approval_rate`** ($\text{mean } |\phi| = 1.0790$, Academic): Dominates institutional risk—low pass ratios sharply push log-odds positive ($+1.0$ to $+3.0$), whereas high pass rates provide strong protective buffering ($\approx -1.2$).
2. **`Financial_risk_index`** ($\text{mean } |\phi| = 0.3952$, Financial): High composite financial strain (overdue tuition + debt without scholarship) induces severe positive log-odds surges ($+1.0$ to $+3.0$).
3. **`Sem1_approval_rate`** ($\text{mean } |\phi| = 0.3157$, Academic): Captures foundational first-semester momentum.
4. **`Age_at_enrollment`** ($0.2034$) and **`Course`** ($0.1974$): Reflect adult-learner work-study pressures and program-specific attrition baselines, followed by `Curricular_units_2nd_sem_grade` ($0.1069$) and `Curricular_units_2nd_sem_evaluations` ($0.1051$).

### B. Local Waterfall Case Studies: Financial vs. Academic Risk Profiles
Fig. 6 demonstrates how local SHAP waterfall decompositions prevent misdirected advising by distinguishing students who share high predicted risk but require fundamentally different remedies.

![Local TreeSHAP Waterfalls](figures/fig6_shap_local_waterfalls.png)  
*Fig. 6. Exact TreeSHAP local waterfall explanations for two true drop-out test instances: (a) Financial-driven Case A (Test #363); (b) Academic-driven Case B (Test #471).*

* **Case A — Financial-Driven Drop-Out (Test Instance #363, $P = 70.43\%$, Actual = Dropout)**: Despite strong academic resilience—passing 87.5% of courses in both Semester 2 ($\phi = -0.6917$) and Semester 1 ($\phi = -0.2698$) with 14 total approved units ($\phi = -0.3420$)—this student's `Financial_risk_index = 3.0` ($\phi = +2.9405$) and `Debtor = 1` ($\phi = +0.2413$) account for **78.51%** of positive risk attribution. Sending this student to academic tutoring would miss the true cause; the system correctly prescribes **Financial Relief Intervention** (tuition installment restructuring or emergency scholarship).
* **Case B — Academic-Driven Drop-Out (Test Instance #471, $P = 98.09\%$, Actual = Dropout)**: This student has zero tuition arrears (`Tuition_fees_up_to_date = 1`, `Debtor = 0`, financial share only **0.36%**). Instead, complete second-semester collapse (`Sem2_approval_rate = 0.0`, $\phi = +2.6087$; `Curricular_units_2nd_sem_evaluations = 0`, $\phi = +0.7429$; `Sem1_approval_rate = 0.1429`, $\phi = +0.3407$) contributes **86.02%** of positive log-odds, routing the advisor directly toward **Academic Mentoring Intervention** (course-load reduction, peer tutoring, and prerequisite remediation).

### C. Formal XAI Quality Audits & Institutional Intervention Distribution
Table VI and Fig. 7 present quantitative verification of explanation reliability alongside campus-wide intervention routing at $\tau_{\text{cost}} = 0.36$.

**Table VI. Formal XAI Quality Evaluation Summary (Holdout Test Set)**

| XAI Audit Dimension | Evaluation Protocol | Measured Metric Value | Interpretation |
| :--- | :--- | :---: | :--- |
| **Axiomatic Exactness** | Efficiency Residual $\max \|(\phi_0 + \sum \phi_j) - f(x)\|$ | **$1.15 \times 10^{-14}$** | Exact additive attribution |
| **Faithfulness (Fidelity)** | AOPC PR-AUC Drop (SHAP Top-$k$ vs. Random, $k \le 15$) | **0.2305** vs. 0.0149 | **15.5×** sharper decay than random masking |
| **Local Stability** | Lipschitz Perturbation ($\epsilon = 0.01\sigma$, $N=100 \times 5$) | **1.41%** Rel-$L_2$ dev. | Well below 5% instability ceiling |
| **Rank Consistency** | Top-5 SHAP Feature Jaccard under Perturbation | **0.9793** (97.93%) | Highly consistent advisor explanations |

![XAI Fidelity and Prescriptive Distribution](figures/fig7_xai_fidelity_stability_prescriptive.png)  
*Fig. 7. (a) Faithfulness PR-AUC decay curve under Top-$k$ SHAP masking vs. random masking; (b) Distribution of prescribed interventions across all 291 flagged test students at $\tau_{\text{cost}} = 0.36$.*

Masking just the top 3 SHAP features causes Test PR-AUC to plunge from 0.9145 to **0.7168** (and to **0.5642** at $k=15$), whereas masking 15 random features retains a PR-AUC of **0.8859**, proving that TreeSHAP pinpoints the true causal decision drivers of the model. Across all **291 test students** flagged at $\tau_{\text{cost}} = 0.36$, **228 (78.4%)** are routed to *Academic Mentoring Intervention*, **43 (14.8%)** to *Financial Relief Intervention*, **15 (5.2%)** to *Hybrid Financial + Academic* support, and **5 (1.7%)** to *Socio-Demographic Counseling*.

---

## VI. Threats to Validity & Limitations

Several threats to validity warrant consideration prior to production deployment:
1. **External Validity (Cross-Institution Generalizability)**: The empirical dataset originates from a Portuguese polytechnic institution. While financial arrears, scholarship status, and first-year course approval rates represent universal attrition mechanisms, curriculum structures and tuition models (such as Indonesian UKT tiers) require local recalibration before deployment.
2. **Construct Validity of Binary Target Grouping**: Merging `Enrolled` with `Graduate` into the non-dropout class aligns with immediate early-warning triage, but some `Enrolled` students may still withdraw in later years; future longitudinal tracking should incorporate survival analysis.
3. **Algorithmic Fairness & Sensitive Attributes**: Global TreeSHAP reveals non-zero attributions for `Age_at_enrollment` ($0.2034$) and `Gender` ($0.0877$). Operational dashboards must pair these signals with fairness audits to prevent discriminatory stereotyping and ensure interventions remain strictly supportive.
4. **Absence of Real-Time Behavioral Engagement**: The dataset captures semester-level administrative transcripts rather than weekly Learning Management System (LMS) clickstreams or attendance logs, which could enable even earlier intra-semester warnings.

---

## VII. Conclusion & Future Work

This study presented an interpretable, cost-sensitive early-warning framework for predicting first-year student drop-out risk in higher education using **Tuned Gradient Boosting** and **Exact Path-Dependent TreeSHAP**. Evaluated on the authentic Kaggle/UCI benchmark ($N = 4,424$), our 8 domain-engineered features and tuned ensemble achieved **0.9145 PR-AUC**, **0.9391 ROC-AUC**, and **0.8748 Macro-F1**, significantly outperforming baseline classifiers ($p = 0.01266$ vs. Logistic Regression). Asymmetric cost-threshold calibration ($\tau_{\text{cost}} = 0.36$) improved dropout sensitivity to **83.10%** while lowering institutional cost by 7.87%. Exact TreeSHAP achieved **$1.15 \times 10^{-14}$** efficiency error, high faithfulness (AOPC = **0.2305**), and robust Lipschitz stability (**1.41%** deviation; **97.93%** Top-5 Jaccard overlap), bridging predictive analytics and targeted student support.

Future work will focus on: (1) deploying an interactive Streamlit Early-Warning Dashboard for live advisor validation across Indonesian university cohorts, (2) integrating intra-semester LMS engagement telemetry via multimodal boosting, and (3) conducting prospective A/B intervention trials to measure real-world retention lift.

---

## References

[1] V. Realinho, J. Machado, L. Baptista, and M. V. Martins, "Predicting student dropout and academic success," *Data*, vol. 7, no. 11, p. 146, 2022.  
[2] C. Romero and S. Ventura, "Educational data mining and learning analytics: An updated survey," *WIREs Data Mining and Knowledge Discovery*, vol. 10, no. 3, p. e1355, 2020.  
[3] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," in *Proc. ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 1135–1144.  
[4] C. Molnar, *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable*, 2nd ed. Munich, Germany: Leanpub, 2022.  
[5] B. Albreiki, N. Zaki, and H. Alashwal, "A systematic literature review of student’s performance prediction using machine learning," *IEEE Access*, vol. 9, pp. 79579–79592, 2021.  
[6] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating imbalanced datasets," *PLoS ONE*, vol. 10, no. 3, p. e0118432, 2015.  
[7] H. He and E. A. Garcia, "Learning from imbalanced data," *IEEE Trans. Knowledge and Data Engineering*, vol. 21, no. 9, pp. 1263–1284, 2009.  
[8] M. Baranyi, M. Nagy, and R. Molontay, "Interpretable machine learning for student dropout prediction: A comparative study of explainability methods," *Expert Systems with Applications*, vol. 213, p. 118873, 2023.  
[9] S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, 2020.  
[10] G. Agrusti, G. Bonavolontà, and M. Mezzini, "Analytical paradigms for early prediction of student dropout in higher education," *Computers & Education*, vol. 154, p. 103927, 2020.  
[11] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794.  
[12] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 3146–3154.  
[13] L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: Unbiased boosting with categorical features," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 31, 2018, pp. 6638–6648.  
[14] J. L. Rastrollo-Guerrero, J. A. Gómez-Pulido, and A. Durán-Domínguez, "Analyzing and predicting students’ performance by means of machine learning: A review," *Applied Sciences*, vol. 10, no. 3, p. 1042, 2020.  
[15] M. S. Stupariu et al., "Evaluating machine learning models under extreme class imbalance for higher education retention," *Int. J. Educational Technology in Higher Education*, vol. 21, no. 1, pp. 1–22, 2024.  
[16] S. Bhat, R. Raju, and K. Bikshapathi, "Leveraging deep learning for early detection of student dropout in virtual learning environments," *IEEE Trans. Learning Technologies*, vol. 15, no. 4, pp. 512–525, 2022.  
[17] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 4765–4774.  
[18] V. Tinto, *Leaving College: Rethinking the Causes and Cures of Student Attrition*, 2nd ed. Chicago, IL, USA: Univ. of Chicago Press, 1993.  
[19] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.  
[20] M. V. Martins, D. Tolledo, J. Machado, L. M. T. Baptista, and V. Realinho, "Early prediction of student’s performance in higher education: A case study," in *Trends and Applications in Information Systems and Technologies*, Springer, 2021, pp. 166–175.  
[21] J. A. Ortiz-Lozano, A. Rua-Vieites, P. Bilbao-Calabuig, and M. Casadesús-Fa, "University student retention: Best time and data to identify undergraduate students at risk of dropout," *Innovations in Education and Teaching International*, vol. 57, no. 1, pp. 74–85, 2020.  
[22] D. Alvarez-Melis and T. S. Jaakkola, "On the robustness of interpretability methods," in *Proc. ICML Workshop on Human Interpretability in Machine Learning*, 2018.  
[23] W. Samek, A. Binder, G. Montavon, S. Lapuschkin, and K.-R. Müller, "Evaluating the visualization of what a deep neural network has learned," *IEEE Trans. Neural Networks and Learning Systems*, vol. 28, no. 11, pp. 2660–2673, 2017.  
[24] T. Fawcett, "An introduction to ROC analysis," *Pattern Recognition Letters*, vol. 27, no. 8, pp. 861–874, 2006.  
[25] E. Tanuar et al., "Penerapan algoritma data mining untuk prediksi kelulusan mahasiswa tepat waktu," *Jurnal Sistem Informasi Bisnis*, vol. 12, no. 1, pp. 45–52, 2022.
