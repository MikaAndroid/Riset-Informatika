"""
Script: train_and_evaluate.py
Lokasi: UAS/Kode/train_and_evaluate.py
Deskripsi:
1. Benchmark 5 model (Logistic Regression, Decision Tree, Random Forest,
   HistGradientBoosting, dan Tuned Gradient Boosting) dengan Stratified 5-Fold CV
   pada train_final.csv dan evaluasi akhir pada test_final.csv (N=885).
2. Cost-sensitive threshold optimization (Cost = 3*FN + 1*FP) via Out-of-Fold CV.
3. Studi Ablasi: (a) Raw 34 vs Engineered 42 fitur, (b) Semester 1 Only vs Year 1 Full.
4. Uji Signifikansi Statistik (Paired t-test pada CV folds & Exact McNemar test pada Test Set).
5. Ekspor metrik ke results/experiment_results.json & 4 grafik publikasi (300 DPI).
"""

import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#334155", "axes.linewidth": 0.8})


def compute_metrics(y_true, y_proba, threshold=0.50, fn_cost=3.0, fp_cost=1.0):
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    total_cost = float(fn_cost * fn + fp_cost * fp)
    return {
        "Threshold": round(float(threshold), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Dropout": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Macro_F1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_proba)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_proba)), 4),
        "Confusion_Matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "Expected_Cost_3FN_1FP": total_cost,
    }


def evaluate_cv(estimator, X, y, cv, use_sample_weight=False):
    fold_metrics = {
        "Accuracy": [],
        "Precision": [],
        "Recall": [],
        "F1_Dropout": [],
        "Macro_F1": [],
        "ROC_AUC": [],
        "PR_AUC": [],
    }
    oof_proba = np.zeros(len(y), dtype=float)

    for train_idx, val_idx in cv.split(X, y):
        est = clone(estimator)
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

        if use_sample_weight:
            sw = compute_sample_weight("balanced", y_tr)
            est.fit(X_tr, y_tr, sample_weight=sw)
        else:
            est.fit(X_tr, y_tr)

        proba = est.predict_proba(X_va)[:, 1]
        oof_proba[val_idx] = proba
        m = compute_metrics(y_va, proba, threshold=0.50)
        for k in fold_metrics:
            fold_metrics[k].append(m[k])

    summary = {}
    for k, vals in fold_metrics.items():
        summary[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        summary[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
    return summary, fold_metrics, oof_proba


def mcnemar_exact_test(y_true, pred_a, pred_b):
    """Exact McNemar test membandingkan kesalahan model A vs model B."""
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    n01 = int(np.sum((~correct_a) & correct_b))  # A salah, B benar
    n10 = int(np.sum(correct_a & (~correct_b)))  # A benar, B salah
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        res = stats.binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)
    return {"n_A_wrong_B_right": n01, "n_A_right_B_wrong": n10, "p_value": round(p_val, 6)}


def generate_figures(df_full, test_df, y_test, test_probas, test_metrics, sweep_df, tau_cost, tau_f1, ablation_results, fig_dir):
    # -------------------------------------------------------------
    # Fig 1: EDA Class Distribution & Dropout Rate by Key Groups
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    counts_3 = df_full["Target"].value_counts()
    colors_3 = ["#1B365D", "#E63946", "#0D9488"]
    bars1 = axes[0].bar(counts_3.index, counts_3.values, color=colors_3, edgecolor="#1E293B", width=0.55)
    axes[0].set_title("(a) Distribusi Status Akademik Riil (N = 4.424)", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_ylabel("Jumlah Mahasiswa", fontsize=10)
    axes[0].set_ylim(0, max(counts_3.values) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 45, f"{int(h)}\n({h/len(df_full)*100:.1f}%)",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    groups = [
        ("UKT Macet\n(Tuition=0)", df_full[df_full["Tuition_fees_up_to_date"] == 0]["Target_Dropout"].mean() * 100),
        ("UKT Lancar\n(Tuition=1)", df_full[df_full["Tuition_fees_up_to_date"] == 1]["Target_Dropout"].mean() * 100),
        ("Penunggak\n(Debtor=1)", df_full[df_full["Debtor"] == 1]["Target_Dropout"].mean() * 100),
        ("Beasiswa\n(Scholar=1)", df_full[df_full["Scholarship_holder"] == 1]["Target_Dropout"].mean() * 100),
        ("Lulus S2 < 50%\n(Sem2 Rate<0.5)", df_full[df_full["Sem2_approval_rate"] < 0.5]["Target_Dropout"].mean() * 100),
        ("Lulus S2 >= 50%\n(Sem2 Rate>=0.5)", df_full[df_full["Sem2_approval_rate"] >= 0.5]["Target_Dropout"].mean() * 100),
    ]
    g_labels = [g[0] for g in groups]
    g_vals = [g[1] for g in groups]
    g_colors = ["#E63946", "#0D9488", "#E63946", "#0D9488", "#E63946", "#0D9488"]
    bars2 = axes[1].barh(g_labels[::-1], g_vals[::-1], color=g_colors[::-1], edgecolor="#1E293B", height=0.6)
    axes[1].set_title("(b) Tingkat Drop-Out Riil Menurut Faktor Finansial & Akademik", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xlabel("Persentase Mahasiswa Drop-Out (%)", fontsize=10)
    axes[1].set_xlim(0, 105)
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    for b in bars2:
        w = b.get_width()
        axes[1].text(w + 1.5, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_eda_distribution_correlation.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------
    # Fig 2: 5-Model ROC & PR Curves on Test Set
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    palette = {
        "Logistic_Regression_Baseline": "#64748B",
        "Decision_Tree_WhiteBox": "#F59E0B",
        "Random_Forest_Bagging": "#2563EB",
        "HistGradientBoosting": "#0D9488",
        "Gradient_Boosting_Proposed": "#E63946",
    }
    labels_clean = {
        "Logistic_Regression_Baseline": "Logistic Regression (Baseline)",
        "Decision_Tree_WhiteBox": "Decision Tree (White-Box)",
        "Random_Forest_Bagging": "Random Forest (Bagging)",
        "HistGradientBoosting": "HistGradientBoosting",
        "Gradient_Boosting_Proposed": "Gradient Boosting (Proposed Tuned)",
    }

    for name, proba in test_probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_val = test_metrics[name]["ROC_AUC"]
        lw = 2.6 if "Proposed" in name else 1.7
        axes[0].plot(fpr, tpr, color=palette[name], lw=lw, label=f"{labels_clean[name]} (AUC={auc_val:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (0.5000)")
    axes[0].set_title("(a) Kurva ROC-AUC pada Holdout Test Set (N = 885)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    axes[0].set_ylabel("True Positive Rate (Recall)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    for name, proba in test_probas.items():
        prec_v, rec_v, _ = precision_recall_curve(y_test, proba)
        pr_val = test_metrics[name]["PR_AUC"]
        lw = 2.6 if "Proposed" in name else 1.7
        axes[1].plot(rec_v, prec_v, color=palette[name], lw=lw, label=f"{labels_clean[name]} (PR-AUC={pr_val:.4f})")
    base_rate = float(np.mean(y_test))
    axes[1].axhline(base_rate, color="#475569", linestyle="--", lw=1.1, label=f"Prevalensi Baseline ({base_rate:.3f})")
    axes[1].set_title("(b) Kurva Precision-Recall (PR-AUC) pada Test Set (N = 885)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Recall (Cakupan Mahasiswa Drop-Out)", fontsize=10)
    axes[1].set_ylabel("Precision (Ketepatan Peringatan Dini)", fontsize=10)
    axes[1].set_ylim(0.25, 1.03)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_model_comparison_roc_pr.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------
    # Fig 3: Confusion Matrices (Default 0.50 vs Cost-Optimal) & Cost Curve
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    gb_proba = test_probas["Gradient_Boosting_Proposed"]

    for idx, (thr, title_txt) in enumerate([
        (0.50, "(a) Gradient Boosting (Threshold = 0.50)"),
        (tau_cost, f"(b) Cost-Optimal Threshold (tau = {tau_cost:.2f})"),
    ]):
        cm = confusion_matrix(y_test, (gb_proba >= thr).astype(int))
        ax = axes[idx]
        ax.imshow(cm, cmap="Blues", aspect="auto")
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                lbl = "TN" if (r == 0 and c == 0) else "FP" if (r == 0 and c == 1) else "FN" if (r == 1 and c == 0) else "TP"
                ax.text(c, r, f"{lbl}\n{val}", ha="center", va="center", fontsize=12, fontweight="bold",
                        color="white" if val > cm.max() * 0.5 else "#0F172A")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-Dropout (0)", "Dropout (1)"], fontsize=9)
        ax.set_yticklabels(["Non-Dropout (0)", "Dropout (1)"], fontsize=9)
        ax.set_xlabel("Prediksi Model", fontsize=10)
        ax.set_ylabel("Aktual (Ground Truth)", fontsize=10)
        ax.set_title(title_txt, fontsize=10.5, fontweight="bold", pad=10)

    ax3 = axes[2]
    ax3_r = ax3.twinx()
    l1, = ax3.plot(sweep_df["threshold"], sweep_df["cost"], color="#E63946", lw=2.2, label="Total Biaya (3*FN + FP)")
    l2, = ax3_r.plot(sweep_df["threshold"], sweep_df["recall"], color="#0D9488", lw=1.8, linestyle="--", label="OOF Recall")
    l3, = ax3_r.plot(sweep_df["threshold"], sweep_df["precision"], color="#2563EB", lw=1.8, linestyle=":", label="OOF Precision")
    ax3.axvline(tau_cost, color="#1B365D", linestyle="-.", lw=1.5, label=f"Optimal tau_cost = {tau_cost:.2f}")
    ax3.set_title("(c) Kurva Optimasi Biaya Asimetris (OOF CV)", fontsize=10.5, fontweight="bold", pad=10)
    ax3.set_xlabel("Decision Threshold (tau)", fontsize=10)
    ax3.set_ylabel("Biaya Asimetris (3*FN + FP)", color="#E63946", fontsize=9.5)
    ax3_r.set_ylabel("Recall / Precision", color="#0F172A", fontsize=9.5)
    ax3.grid(True, linestyle="--", alpha=0.4)
    lines = [l1, l2, l3]
    lbls = [l.get_label() for l in lines]
    ax3.legend(lines, lbls, loc="upper center", fontsize=8, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig3_confusion_threshold_analysis.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------
    # Fig 4: Ablation Study (Feature Engineering & Temporal Horizon)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    metrics_keys = ["PR_AUC", "ROC_AUC", "Macro_F1", "Recall"]
    x_pos = np.arange(len(metrics_keys))
    width = 0.34

    raw_vals = [ablation_results["Raw_34_Features"]["Test"][k] for k in metrics_keys]
    eng_vals = [ablation_results["Engineered_42_Features"]["Test"][k] for k in metrics_keys]
    b1 = axes[0].bar(x_pos - width / 2, raw_vals, width, label="34 Fitur Asli (Raw)", color="#64748B", edgecolor="#1E293B")
    b2 = axes[0].bar(x_pos + width / 2, eng_vals, width, label="42 Fitur (Raw + 8 Engineered)", color="#1B365D", edgecolor="#1E293B")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["PR-AUC", "ROC-AUC", "Macro-F1", "Recall (0.50)"], fontsize=9.5)
    axes[0].set_ylim(0.65, 1.02)
    axes[0].set_ylabel("Skor Evaluasi Test Set", fontsize=10)
    axes[0].set_title("(a) Ablasi Rekayasa Fitur (Raw 34 vs Engineered 42)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    sem1_vals = [ablation_results["Sem1_Early_Only"]["Test"][k] for k in metrics_keys]
    yr1_vals = [ablation_results["Year1_Full_S1_S2"]["Test"][k] for k in metrics_keys]
    sem1_n = ablation_results["Sem1_Early_Only"]["n_features"]
    yr1_n = ablation_results["Year1_Full_S1_S2"]["n_features"]
    b3 = axes[1].bar(x_pos - width / 2, sem1_vals, width, label=f"Semester 1 Saja ({sem1_n} Fitur)", color="#F59E0B", edgecolor="#1E293B")
    b4 = axes[1].bar(x_pos + width / 2, yr1_vals, width, label=f"Tahun 1 Penuh S1+S2 ({yr1_n} Fitur)", color="#0D9488", edgecolor="#1E293B")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["PR-AUC", "ROC-AUC", "Macro-F1", "Recall (0.50)"], fontsize=9.5)
    axes[1].set_ylim(0.65, 1.02)
    axes[1].set_ylabel("Skor Evaluasi Test Set", fontsize=10)
    axes[1].set_title("(b) Ablasi Horizon Waktu (Semester 1 vs Tahun 1 S1+S2)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower right", fontsize=8.5)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig4_ablation_study.png"), dpi=300, bbox_inches="tight")
    plt.close()


def run_experiments():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))

    dataset_dir = os.path.join(project_root, "UAS", "Dataset-Final")
    results_dir = os.path.join(current_dir, "results")
    fig_dir = os.path.join(project_root, "UAS", "Draft-Paper", "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    df_full = pd.read_csv(os.path.join(dataset_dir, "dataset_final_engineered.csv"))
    train_df = pd.read_csv(os.path.join(dataset_dir, "train_final.csv"))
    test_df = pd.read_csv(os.path.join(dataset_dir, "test_final.csv"))
    with open(os.path.join(dataset_dir, "dataset_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    all_features = meta["raw_features"] + meta["engineered_features"]
    X_train, y_train = train_df[all_features], train_df["Target_Dropout"]
    X_test, y_test = test_df[all_features], test_df["Target_Dropout"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=" * 75)
    print("1. TUNING GRADIENT BOOSTING (RandomizedSearchCV, 5-Fold Stratified CV)...")
    print("=" * 75)
    param_dist = {
        "n_estimators": [120, 150, 200, 250],
        "learning_rate": [0.03, 0.05, 0.08, 0.10],
        "max_depth": [3, 4, 5],
        "subsample": [0.8, 0.9, 1.0],
        "min_samples_leaf": [5, 10, 20],
    }
    search = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=42),
        param_distributions=param_dist,
        n_iter=16,
        scoring="average_precision",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_params = search.best_params_
    print(f"Best GB Params (unweighted CV PR-AUC={search.best_score_:.4f}): {best_params}")

    # Bandingkan unweighted vs balanced sample_weight pada CV PR-AUC
    gb_unw = GradientBoostingClassifier(**best_params, random_state=42)
    gb_bal = GradientBoostingClassifier(**best_params, random_state=42)
    cv_unw, folds_unw, oof_unw = evaluate_cv(gb_unw, X_train, y_train, cv, use_sample_weight=False)
    cv_bal, folds_bal, oof_bal = evaluate_cv(gb_bal, X_train, y_train, cv, use_sample_weight=True)
    use_sw_for_gb = cv_bal["PR_AUC_mean"] >= cv_unw["PR_AUC_mean"]
    print(f"CV PR-AUC Unweighted={cv_unw['PR_AUC_mean']:.4f} vs Sample-Weighted={cv_bal['PR_AUC_mean']:.4f} -> use_sample_weight={use_sw_for_gb}")

    # -------------------------------------------------------------
    # 2. 5-MODEL BENCHMARK (CV + TEST SET)
    # -------------------------------------------------------------
    print("\n" + "=" * 75)
    print("2. BENCHMARK 5 MODEL (5-FOLD CV & TEST SET N=885)...")
    print("=" * 75)
    models_spec = {
        "Logistic_Regression_Baseline": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))]),
            False,
        ),
        "Decision_Tree_WhiteBox": (
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=42),
            False,
        ),
        "Random_Forest_Bagging": (
            RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=5, class_weight="balanced", random_state=42),
            False,
        ),
        "Gradient_Boosting_Proposed": (
            GradientBoostingClassifier(**best_params, random_state=42),
            use_sw_for_gb,
        ),
    }

    cv_results = {}
    cv_fold_scores = {}
    test_results = {}
    test_probas = {}
    fitted_models = {}

    for name, (est, use_sw) in models_spec.items():
        summary, folds, oof_p = evaluate_cv(est, X_train, y_train, cv, use_sample_weight=use_sw)
        cv_results[name] = summary
        cv_fold_scores[name] = folds

        final_est = clone(est)
        if use_sw:
            sw_full = compute_sample_weight("balanced", y_train)
            final_est.fit(X_train, y_train, sample_weight=sw_full)
        else:
            final_est.fit(X_train, y_train)
        fitted_models[name] = final_est

        proba_test = final_est.predict_proba(X_test)[:, 1]
        test_probas[name] = proba_test
        test_results[name] = compute_metrics(y_test, proba_test, threshold=0.50)

        print(f"{name:30s} | CV PR-AUC={summary['PR_AUC_mean']:.4f}±{summary['PR_AUC_std']:.4f} | Test PR-AUC={test_results[name]['PR_AUC']:.4f} | Test ROC-AUC={test_results[name]['ROC_AUC']:.4f} | Test Macro-F1={test_results[name]['Macro_F1']:.4f}")

    # Simpan model Gradient Boosting final untuk Exact TreeSHAP
    gb_proposed = fitted_models["Gradient_Boosting_Proposed"]
    joblib.dump(gb_proposed, os.path.join(results_dir, "gb_proposed_model.joblib"))

    # -------------------------------------------------------------
    # 3. COST-SENSITIVE THRESHOLD OPTIMIZATION ON OOF PROBABILITIES
    # -------------------------------------------------------------
    print("\n" + "=" * 75)
    print("3. COST-SENSITIVE THRESHOLD OPTIMIZATION (3*FN + 1*FP)...")
    print("=" * 75)
    oof_gb = oof_bal if use_sw_for_gb else oof_unw
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    sweep_rows = []
    for thr in thresholds:
        m_oof = compute_metrics(y_train, oof_gb, threshold=thr, fn_cost=3.0, fp_cost=1.0)
        sweep_rows.append({
            "threshold": float(thr),
            "cost": m_oof["Expected_Cost_3FN_1FP"],
            "f1": m_oof["F1_Dropout"],
            "recall": m_oof["Recall"],
            "precision": m_oof["Precision"],
        })
    sweep_df = pd.DataFrame(sweep_rows)
    tau_cost = float(sweep_df.loc[sweep_df["cost"].idxmin(), "threshold"])
    tau_f1 = float(sweep_df.loc[sweep_df["f1"].idxmax(), "threshold"])

    gb_test_proba = test_probas["Gradient_Boosting_Proposed"]
    test_default = compute_metrics(y_test, gb_test_proba, threshold=0.50)
    test_tau_f1 = compute_metrics(y_test, gb_test_proba, threshold=tau_f1)
    test_tau_cost = compute_metrics(y_test, gb_test_proba, threshold=tau_cost)

    print(f"OOF Optimal tau_F1={tau_f1:.2f} | OOF Optimal tau_cost={tau_cost:.2f}")
    print(f"Test @0.50     : Recall={test_default['Recall']:.4f}, Prec={test_default['Precision']:.4f}, F1={test_default['F1_Dropout']:.4f}, Cost={test_default['Expected_Cost_3FN_1FP']:.0f}")
    print(f"Test @tau_cost : Recall={test_tau_cost['Recall']:.4f}, Prec={test_tau_cost['Precision']:.4f}, F1={test_tau_cost['F1_Dropout']:.4f}, Cost={test_tau_cost['Expected_Cost_3FN_1FP']:.0f}")

    # -------------------------------------------------------------
    # 4. ABLATION STUDIES
    # -------------------------------------------------------------
    print("\n" + "=" * 75)
    print("4. ABLATION STUDIES (FEATURE ENGINEERING & TEMPORAL HORIZON)...")
    print("=" * 75)
    raw_feats = meta["raw_features"]
    sem1_only_feats = [
        f for f in all_features
        if ("2nd_sem" not in f) and ("Sem2_" not in f) and ("trend" not in f) and ("Total_approved_year1" not in f)
    ]

    ablation_configs = {
        "Raw_34_Features": raw_feats,
        "Engineered_42_Features": all_features,
        "Sem1_Early_Only": sem1_only_feats,
        "Year1_Full_S1_S2": all_features,
    }
    ablation_results = {}
    for ab_name, feat_list in ablation_configs.items():
        est_ab = GradientBoostingClassifier(**best_params, random_state=42)
        cv_ab, _, _ = evaluate_cv(est_ab, train_df[feat_list], y_train, cv, use_sample_weight=use_sw_for_gb)
        est_fit = clone(est_ab)
        if use_sw_for_gb:
            est_fit.fit(train_df[feat_list], y_train, sample_weight=compute_sample_weight("balanced", y_train))
        else:
            est_fit.fit(train_df[feat_list], y_train)
        p_ab = est_fit.predict_proba(test_df[feat_list])[:, 1]
        t_ab = compute_metrics(y_test, p_ab, threshold=0.50)
        ablation_results[ab_name] = {"n_features": len(feat_list), "CV": cv_ab, "Test": t_ab}
        print(f"{ab_name:24s} ({len(feat_list):2d} feats) | Test PR-AUC={t_ab['PR_AUC']:.4f} | Test ROC-AUC={t_ab['ROC_AUC']:.4f} | Test Macro-F1={t_ab['Macro_F1']:.4f}")

    # -------------------------------------------------------------
    # 5. STATISTICAL SIGNIFICANCE TESTS
    # -------------------------------------------------------------
    t_pr, p_pr = stats.ttest_rel(cv_fold_scores["Gradient_Boosting_Proposed"]["PR_AUC"], cv_fold_scores["Logistic_Regression_Baseline"]["PR_AUC"])
    t_roc, p_roc = stats.ttest_rel(cv_fold_scores["Gradient_Boosting_Proposed"]["ROC_AUC"], cv_fold_scores["Logistic_Regression_Baseline"]["ROC_AUC"])
    pred_lr_test = (test_probas["Logistic_Regression_Baseline"] >= 0.50).astype(int)
    pred_gb_test = (test_probas["Gradient_Boosting_Proposed"] >= 0.50).astype(int)
    mcnemar_res = mcnemar_exact_test(y_test.to_numpy(), pred_lr_test, pred_gb_test)

    stat_tests = {
        "Proposed_GB_vs_Baseline_LR": {
            "CV_PR_AUC_paired_t_stat": round(float(t_pr), 4),
            "CV_PR_AUC_p_value": round(float(p_pr), 6),
            "CV_ROC_AUC_paired_t_stat": round(float(t_roc), 4),
            "CV_ROC_AUC_p_value": round(float(p_roc), 6),
            "Test_McNemar_Exact_at_0.50": mcnemar_res,
        }
    }
    print(f"\nPaired t-test (GB vs LR CV PR-AUC): t={t_pr:.4f}, p={p_pr:.6f}")
    print(f"Paired t-test (GB vs LR CV ROC-AUC): t={t_roc:.4f}, p={p_roc:.6f}")
    print(f"McNemar Exact (Test @0.50): {mcnemar_res}")

    # -------------------------------------------------------------
    # 6. GENERATE FIGURES & SAVE JSON
    # -------------------------------------------------------------
    generate_figures(df_full, test_df, y_test, test_probas, test_results, sweep_df, tau_cost, tau_f1, ablation_results, fig_dir)
    print(f"\n[OK] Figures fig1..fig4 saved to {fig_dir}")

    experiment_output = {
        "best_gb_hyperparameters": best_params,
        "gb_uses_balanced_sample_weight": bool(use_sw_for_gb),
        "cv_5fold_results": cv_results,
        "test_set_results_at_0.50": test_results,
        "threshold_optimization": {
            "oof_tau_f1": tau_f1,
            "oof_tau_cost_3FN_1FP": tau_cost,
            "test_default_0.50": test_default,
            "test_at_tau_f1": test_tau_f1,
            "test_at_tau_cost": test_tau_cost,
        },
        "ablation_studies": ablation_results,
        "statistical_tests": stat_tests,
    }
    with open(os.path.join(results_dir, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(experiment_output, f, indent=4)
    print(f"[OK] experiment_results.json saved cleanly.")


if __name__ == "__main__":
    run_experiments()
