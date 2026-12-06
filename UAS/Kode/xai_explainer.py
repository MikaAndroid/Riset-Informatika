"""
Script: xai_explainer.py
Lokasi: UAS/Kode/xai_explainer.py
Deskripsi:
1. Implementasi Exact Path-Dependent TreeSHAP (Lundberg et al., 2020 - Algorithm 2)
   berbasis NumPy murni pada GradientBoostingClassifier hasil tuning.
2. Verifikasi ketat Aksioma Efisiensi (max_efficiency_error < 1e-4) pada 885 sampel uji.
3. Ekstraksi Global SHAP Summary, 2 Studi Kasus Lokal Waterfall (Finansial vs Akademik),
   Evaluasi Kualitas XAI (Faithfulness/Fidelity AOPC & Local Lipschitz Stability),
   dan Pemetaan Intervensi Preskriptif Dosen Wali.
4. Ekspor hasil ke results/xai_results.json serta fig5..fig7 (300 DPI).
"""

import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#334155", "axes.linewidth": 0.8})


# ==============================================================================
# EXACT PATH-DEPENDENT TREESHAP (Lundberg et al., 2020 - Algorithm 2)
# ==============================================================================

def _extend_path(path, p_z, p_o, p_i):
    """Memperluas path elemen subset fitur dengan (p_z, p_o, p_i)."""
    l = len(path)
    new_path = [[item[0], item[1], item[2], item[3]] for item in path]
    new_path.append([p_i, p_z, p_o, 1.0 if l == 0 else 0.0])
    for i in range(l - 1, -1, -1):
        new_path[i + 1][3] += p_o * new_path[i][3] * (i + 1) / (l + 1)
        new_path[i][3] = p_z * new_path[i][3] * (l - i) / (l + 1)
    return new_path


def _unwind_path(path, idx):
    """Menghapus elemen pada posisi idx dan mengembalikan bobot kombinasi sebelumnya."""
    n = len(path) - 1
    z = path[idx][1]
    o = path[idx][2]
    new_path = [
        [
            path[j if j < idx else j + 1][0],
            path[j if j < idx else j + 1][1],
            path[j if j < idx else j + 1][2],
            path[j][3],
        ]
        for j in range(n)
    ]
    d = path[n][3]

    if o != 0.0:
        for j in range(n - 1, -1, -1):
            t = new_path[j][3]
            new_path[j][3] = d * (n + 1) / ((j + 1) * o)
            d = t - new_path[j][3] * z * (n - j) / (n + 1)
    else:
        for j in range(n - 1, -1, -1):
            new_path[j][3] = (new_path[j][3] * (n + 1)) / (z * (n - j))
    return new_path


def _unwound_sum(path, idx):
    """Menghitung jumlah bobot himpunan bagian setelah membuang elemen pada indeks idx."""
    n = len(path) - 1
    z = path[idx][1]
    o = path[idx][2]
    d = path[n][3]
    total = 0.0

    if o != 0.0:
        for j in range(n - 1, -1, -1):
            t = path[j][3]
            w_prev = d * (n + 1) / ((j + 1) * o)
            total += w_prev
            d = t - w_prev * z * (n - j) / (n + 1)
    else:
        for j in range(n - 1, -1, -1):
            total += (path[j][3] * (n + 1)) / (z * (n - j))
    return total


def _tree_shap_single_row(tree, x_row, phi_out):
    """Rekursi TreeSHAP eksak untuk 1 sampel x_row pada 1 DecisionTreeRegressor."""
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    values = tree.value[:, 0, 0]
    node_samples = tree.weighted_n_node_samples

    def recurse(node, path, p_z, p_o, p_i):
        path = _extend_path(path, p_z, p_o, p_i)
        left = children_left[node]
        right = children_right[node]

        if left == -1:  # leaf node
            val = values[node]
            for i in range(1, len(path)):
                w_sum = _unwound_sum(path, i)
                phi_out[path[i][0]] += w_sum * (path[i][2] - path[i][1]) * val
            return

        feat_idx = feature[node]
        hot_child = left if x_row[feat_idx] <= threshold[node] else right
        cold_child = right if hot_child == left else left

        incoming_z = 1.0
        incoming_o = 1.0
        found_idx = -1
        for k in range(1, len(path)):
            if path[k][0] == feat_idx:
                found_idx = k
                break
        if found_idx != -1:
            incoming_z = path[found_idx][1]
            incoming_o = path[found_idx][2]
            path = _unwind_path(path, found_idx)

        r_parent = node_samples[node]
        r_hot = node_samples[hot_child]
        r_cold = node_samples[cold_child]

        recurse(hot_child, path, incoming_z * (r_hot / r_parent), incoming_o, feat_idx)
        recurse(cold_child, path, incoming_z * (r_cold / r_parent), 0.0, feat_idx)

    recurse(0, [], 1.0, 1.0, -1)


def _tree_weighted_leaf_expectation(tree, node=0):
    """Menghitung ekspektasi nilai daun tertimbang sejati (karena GradientBoostingClassifier
    memperbarui nilai terminal region di daun tanpa memperbarui value node internal)."""
    if tree.children_left[node] == -1:
        return float(tree.weighted_n_node_samples[node] * tree.value[node, 0, 0])
    return _tree_weighted_leaf_expectation(tree, tree.children_left[node]) + _tree_weighted_leaf_expectation(
        tree, tree.children_right[node]
    )


def compute_exact_gb_treeshap(gb_model, X_df):
    """Menghitung base_value dan matriks Exact TreeSHAP (N, M) untuk GradientBoostingClassifier."""
    X_arr = X_df.to_numpy(dtype=float)
    n_samples, n_features = X_arr.shape
    lr = float(gb_model.learning_rate)
    init_raw = float(gb_model._raw_predict_init(X_arr[:1])[0, 0])

    trees = [est[0].tree_ for est in gb_model.estimators_]
    tree_roots = sum(
        _tree_weighted_leaf_expectation(t, 0) / float(t.weighted_n_node_samples[0])
        for t in trees
    )
    base_value = init_raw + lr * tree_roots

    shap_values = np.zeros((n_samples, n_features), dtype=float)
    for i in range(n_samples):
        phi_i = np.zeros(n_features, dtype=float)
        row_i = X_arr[i]
        for t in trees:
            _tree_shap_single_row(t, row_i, phi_i)
        shap_values[i] = lr * phi_i

    return base_value, shap_values


# ==============================================================================
# DOMAIN GROUPING & PRESCRIPTIVE MAPPING
# ==============================================================================

FINANCIAL_FEATURES = {
    "Tuition_fees_up_to_date",
    "Debtor",
    "Scholarship_holder",
    "Financial_risk_index",
}

ACADEMIC_FEATURES = {
    "Curricular_units_1st_sem_credited",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_without_evaluations",
    "Curricular_units_2nd_sem_credited",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
    "Curricular_units_2nd_sem_without_evaluations",
    "Sem1_approval_rate",
    "Sem2_approval_rate",
    "Sem1_eval_efficiency",
    "Sem2_eval_efficiency",
    "Grade_trend_s2_minus_s1",
    "Approved_trend_s2_minus_s1",
    "Total_approved_year1",
}


def classify_prescriptive_action(shap_row, feature_names):
    fin_pos = 0.0
    acad_pos = 0.0
    demo_pos = 0.0
    for f, val in zip(feature_names, shap_row):
        if val <= 0:
            continue
        if f in FINANCIAL_FEATURES:
            fin_pos += val
        elif f in ACADEMIC_FEATURES:
            acad_pos += val
        else:
            demo_pos += val

    total_pos = fin_pos + acad_pos + demo_pos
    if total_pos <= 1e-9:
        return "General Academic Monitoring", 0.0, 0.0, 0.0

    fin_share = fin_pos / total_pos
    acad_share = acad_pos / total_pos
    demo_share = demo_pos / total_pos

    if fin_share >= 0.40 and acad_share < 0.40:
        cat = "Financial Relief Intervention"
    elif acad_share >= 0.40 and fin_share < 0.40:
        cat = "Academic Mentoring Intervention"
    elif fin_share >= 0.25 and acad_share >= 0.25:
        cat = "Hybrid Financial + Academic"
    else:
        cat = "Socio-Demographic Counseling"

    return cat, fin_share, acad_share, demo_share


def clean_feat_label(name):
    return (
        name.replace("Curricular_units_", "CU_")
        .replace("_without_evaluations", "_no_eval")
        .replace("_evaluations", "_eval")
        .replace("_up_to_date", "_uptodate")
        .replace("_", " ")
    )


# ==============================================================================
# VISUALIZATION FUNCTIONS (300 DPI)
# ==============================================================================

def plot_global_shap(X_test, shap_values, feature_names, fig_path):
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:12]
    top_names = [clean_feat_label(feature_names[i]) for i in top_idx][::-1]
    top_vals = mean_abs[top_idx][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    y_pos = np.arange(len(top_names))
    axes[0].barh(y_pos, top_vals, color="#1B365D", edgecolor="#0F172A", height=0.65)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_names, fontsize=9)
    axes[0].set_xlabel("Mean |SHAP Value| (Dampak Rata-Rata Log-Odds)", fontsize=9.5)
    axes[0].set_title("(a) Peringkat Global 12 Fitur Paling Berpengaruh", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    for y_i, v in enumerate(top_vals):
        axes[0].text(v + 0.008, y_i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, max(top_vals) * 1.18)

    # Beeswarm-style scatter
    rng = np.random.default_rng(42)
    X_arr = X_test.to_numpy(dtype=float)
    for plot_i, feat_idx in enumerate(top_idx[::-1]):
        sv = shap_values[:, feat_idx]
        fv = X_arr[:, feat_idx]
        f_min, f_max = np.min(fv), np.max(fv)
        norm_fv = (fv - f_min) / (f_max - f_min) if f_max > f_min else np.zeros_like(fv)
        jitter = rng.uniform(-0.22, 0.22, size=len(sv))
        sc = axes[1].scatter(sv, np.full_like(sv, plot_i) + jitter, c=norm_fv, cmap="coolwarm", s=10, alpha=0.65, edgecolors="none")

    axes[1].axvline(0, color="#0F172A", linestyle="--", lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(top_names))
    axes[1].set_xlabel("Nilai SHAP (Log-Odds: < 0 Menahan Risiko | > 0 Mendorong Drop-Out)", fontsize=9.5)
    axes[1].set_title("(b) Distribusi Arah Pengaruh Nilai Fitur (SHAP Beeswarm)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    cbar = fig.colorbar(sc, ax=axes[1], fraction=0.035, pad=0.03)
    cbar.set_label("Nilai Fitur Ternormalisasi (Biru=Rendah, Merah=Tinggi)", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_local_waterfalls(case_a, case_b, base_value, feature_names, fig_path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    for ax, case, title_prefix in [
        (axes[0], case_a, "(a) Kasus A: Risiko Dominan Finansial"),
        (axes[1], case_b, "(b) Kasus B: Risiko Dominan Akademik"),
    ]:
        sv = np.array(case["all_shap"])
        x_vals = np.array(case["all_x"])
        top_idx = np.argsort(np.abs(sv))[::-1][:8]
        rest_sum = float(np.sum(sv) - np.sum(sv[top_idx]))

        labels = [f"{clean_feat_label(feature_names[i])} = {x_vals[i]:.2f}" for i in top_idx][::-1]
        contribs = [float(sv[i]) for i in top_idx][::-1]
        labels = [f"34 Fitur Lainnya"] + labels
        contribs = [rest_sum] + contribs

        # Build waterfall positions from base_value
        starts = []
        running = base_value
        for c in contribs:
            starts.append(running)
            running += c

        y_pos = np.arange(len(labels))
        colors = ["#E63946" if c > 0 else "#0D9488" for c in contribs]
        widths = np.abs(contribs)
        lefts = [s if c >= 0 else s + c for s, c in zip(starts, contribs)]

        ax.barh(y_pos, widths, left=lefts, color=colors, edgecolor="#1E293B", height=0.62)
        ax.axvline(base_value, color="#64748B", linestyle="--", lw=1.2, label=f"Base E[f(x)]={base_value:.2f}")
        ax.axvline(running, color="#1B365D", linestyle="-", lw=1.6, label=f"Output f(x)={running:.2f} (P={case['prob']:.1%})")

        for y_i, (l, w, c) in enumerate(zip(lefts, widths, contribs)):
            sign = "+" if c >= 0 else ""
            txt_x = l + w + 0.05 if c >= 0 else l - 0.05
            ha = "left" if c >= 0 else "right"
            ax.text(txt_x, y_i, f"{sign}{c:.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold",
                    color="#B91C1C" if c > 0 else "#0F766E")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Kontribusi Log-Odds terhadap Risiko Drop-Out", fontsize=9.5)
        ax.set_title(
            f"{title_prefix}\nSampel Uji #{case['test_idx']} | Aktual=Dropout | Aksi: {case['action']}",
            fontsize=10,
            fontweight="bold",
            pad=10,
        )
        all_edges = lefts + [l + w for l, w in zip(lefts, widths)] + [base_value, running]
        span = max(all_edges) - min(all_edges)
        ax.set_xlim(min(all_edges) - 0.25 * span, max(all_edges) + 0.25 * span)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        legend_handles = [
            Patch(facecolor="#E63946", label="Pendorong Drop-Out (+)"),
            Patch(facecolor="#0D9488", label="Penahan / Protektif (-)"),
        ]
        ax.legend(handles=legend_handles, loc="lower right", fontsize=8, frameon=True)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fidelity_and_prescriptive(fidelity_rows, presc_counts, fig_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    ks = [r["k_masked"] for r in fidelity_rows]
    shap_pr = [r["shap_top_k_PR_AUC"] for r in fidelity_rows]
    rand_pr = [r["random_k_PR_AUC_mean"] for r in fidelity_rows]

    axes[0].plot(ks, shap_pr, marker="o", color="#E63946", lw=2.3, label="Masking Top-k Fitur SHAP")
    axes[0].plot(ks, rand_pr, marker="s", color="#64748B", lw=1.8, linestyle="--", label="Masking k Fitur Acak (Mean 10 Seeds)")
    axes[0].set_title("(a) Uji Faithfulness / Fidelity (Penurunan PR-AUC saat Masking)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Jumlah Fitur Teratas yang Dimasking (k)", fontsize=9.5)
    axes[0].set_ylabel("PR-AUC pada Test Set", fontsize=9.5)
    axes[0].set_xticks(ks)
    axes[0].set_ylim(0.25, 0.96)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)
    for k_v, s_v in zip(ks, shap_pr):
        axes[0].text(k_v, s_v + 0.015, f"{s_v:.3f}", ha="center", fontsize=8, color="#B91C1C", fontweight="bold")

    cats = list(presc_counts.keys())
    vals = list(presc_counts.values())
    total_flagged = sum(vals)
    c_map = ["#1B365D", "#E63946", "#0D9488", "#F59E0B"][:len(cats)]
    bars = axes[1].barh(cats[::-1], vals[::-1], color=c_map[::-1], edgecolor="#1E293B", height=0.55)
    axes[1].set_title(f"(b) Distribusi Rekomendasi Preskriptif (Mahasiswa Flagged N={total_flagged})", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Jumlah Mahasiswa Flagged Berisiko (pada tau_cost)", fontsize=9.5)
    axes[1].set_xlim(0, max(vals) * 1.25)
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    for b in bars:
        w = b.get_width()
        axes[1].text(w + 3, b.get_y() + b.get_height() / 2, f"{int(w)} ({w/total_flagged*100:.1f}%)",
                     va="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def run_xai():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))

    dataset_dir = os.path.join(project_root, "UAS", "Dataset-Final")
    results_dir = os.path.join(current_dir, "results")
    fig_dir = os.path.join(project_root, "UAS", "Draft-Paper", "figures")

    train_df = pd.read_csv(os.path.join(dataset_dir, "train_final.csv"))
    test_df = pd.read_csv(os.path.join(dataset_dir, "test_final.csv"))
    with open(os.path.join(dataset_dir, "dataset_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(results_dir, "experiment_results.json"), "r", encoding="utf-8") as f:
        exp_res = json.load(f)

    gb_model = joblib.load(os.path.join(results_dir, "gb_proposed_model.joblib"))
    all_features = meta["raw_features"] + meta["engineered_features"]
    X_train = train_df[all_features]
    X_test = test_df[all_features]
    y_test = test_df["Target_Dropout"].to_numpy()
    tau_cost = float(exp_res["threshold_optimization"]["oof_tau_cost_3FN_1FP"])

    print("=" * 75)
    print("1. MENGHITUNG EXACT PATH-DEPENDENT TREESHAP PADA TEST SET (N=885)...")
    print("=" * 75)
    base_value, shap_values = compute_exact_gb_treeshap(gb_model, X_test)
    model_raw_margin = gb_model.decision_function(X_test)
    shap_sum_margin = base_value + shap_values.sum(axis=1)
    max_efficiency_error = float(np.max(np.abs(shap_sum_margin - model_raw_margin)))
    print(f"Base Value E[f(x)]    : {base_value:.6f}")
    print(f"Max Efficiency Error  : {max_efficiency_error:.2e}")
    assert max_efficiency_error < 1e-4, f"Efficiency Axiom gagal! Error={max_efficiency_error}"
    print("[VERIFIED] Efficiency Axiom TreeSHAP lolos (< 1e-4)!")

    # 2. Global SHAP Feature Ranking
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    ranked_idx = np.argsort(mean_abs_shap)[::-1]
    global_top15 = [
        {
            "rank": int(r + 1),
            "feature": all_features[idx],
            "mean_abs_shap": round(float(mean_abs_shap[idx]), 4),
            "domain": "Financial" if all_features[idx] in FINANCIAL_FEATURES else ("Academic" if all_features[idx] in ACADEMIC_FEATURES else "Demographic/Macro"),
        }
        for r, idx in enumerate(ranked_idx[:15])
    ]
    print("\nTop 5 Global SHAP Features:")
    for item in global_top15[:5]:
        print(f" #{item['rank']} {item['feature']}: {item['mean_abs_shap']:.4f} ({item['domain']})")

    # 3. Local Waterfall Case Studies (Case A: Financial-driven, Case B: Academic-driven)
    test_proba = gb_model.predict_proba(X_test)[:, 1]
    fin_indices = [i for i, f in enumerate(all_features) if f in FINANCIAL_FEATURES]
    acad_indices = [i for i, f in enumerate(all_features) if f in ACADEMIC_FEATURES]

    best_case_a_idx, best_case_a_score = None, -1.0
    best_case_b_idx, best_case_b_score = None, -1.0

    for i in range(len(X_test)):
        if y_test[i] != 1 or test_proba[i] < 0.70:
            continue
        fin_pos = float(np.sum(np.maximum(0.0, shap_values[i, fin_indices])))
        acad_pos = float(np.sum(np.maximum(0.0, shap_values[i, acad_indices])))
        if X_test.iloc[i]["Tuition_fees_up_to_date"] == 0 and fin_pos > best_case_a_score:
            best_case_a_score = fin_pos
            best_case_a_idx = i
        if X_test.iloc[i]["Tuition_fees_up_to_date"] == 1 and X_test.iloc[i]["Debtor"] == 0 and acad_pos > best_case_b_score:
            best_case_b_score = acad_pos
            best_case_b_idx = i

    def pack_case(idx):
        cat, fin_s, acad_s, demo_s = classify_prescriptive_action(shap_values[idx], all_features)
        sv = shap_values[idx]
        top_i = np.argsort(np.abs(sv))[::-1][:8]
        return {
            "test_idx": int(idx),
            "prob": round(float(test_proba[idx]), 4),
            "margin_fx": round(float(model_raw_margin[idx]), 4),
            "actual_target": int(y_test[idx]),
            "action": cat,
            "financial_share": round(float(fin_s), 4),
            "academic_share": round(float(acad_s), 4),
            "demographic_share": round(float(demo_s), 4),
            "top_features": [
                {
                    "feature": all_features[j],
                    "value": round(float(X_test.iloc[idx, j]), 4),
                    "shap_value": round(float(sv[j]), 4),
                }
                for j in top_i
            ],
            "all_shap": [float(v) for v in sv],
            "all_x": [float(v) for v in X_test.iloc[idx].to_numpy()],
        }

    case_a = pack_case(best_case_a_idx)
    case_b = pack_case(best_case_b_idx)
    print(f"\nCase A (Financial): Test #{case_a['test_idx']} P={case_a['prob']:.4f} -> {case_a['action']}")
    print(f"Case B (Academic) : Test #{case_b['test_idx']} P={case_b['prob']:.4f} -> {case_b['action']}")

    # 4. Formal XAI Quality Evaluation: Faithfulness (Fidelity)
    print("\n" + "=" * 75)
    print("2. EVALUASI KUALITAS XAI: FAITHFULNESS (FIDELITY) & LIPSCHITZ STABILITY...")
    print("=" * 75)
    train_medians = X_train.median().to_numpy(dtype=float)
    ks = [0, 1, 3, 5, 8, 12, 15]
    fidelity_rows = []
    rng = np.random.default_rng(42)

    base_pr = float(average_precision_score(y_test, test_proba))
    base_roc = float(roc_auc_score(y_test, test_proba))

    for k in ks:
        if k == 0:
            fidelity_rows.append({
                "k_masked": 0,
                "shap_top_k_PR_AUC": round(base_pr, 4),
                "shap_top_k_ROC_AUC": round(base_roc, 4),
                "random_k_PR_AUC_mean": round(base_pr, 4),
                "random_k_ROC_AUC_mean": round(base_roc, 4),
            })
            continue

        X_masked_shap = X_test.copy()
        for col_idx in ranked_idx[:k]:
            X_masked_shap.iloc[:, col_idx] = train_medians[col_idx]
        p_shap = gb_model.predict_proba(X_masked_shap)[:, 1]
        pr_s = float(average_precision_score(y_test, p_shap))
        roc_s = float(roc_auc_score(y_test, p_shap))

        rand_prs, rand_rocs = [], []
        for _ in range(10):
            r_cols = rng.choice(len(all_features), size=k, replace=False)
            X_masked_r = X_test.copy()
            for col_idx in r_cols:
                X_masked_r.iloc[:, col_idx] = train_medians[col_idx]
            p_r = gb_model.predict_proba(X_masked_r)[:, 1]
            rand_prs.append(float(average_precision_score(y_test, p_r)))
            rand_rocs.append(float(roc_auc_score(y_test, p_r)))

        fidelity_rows.append({
            "k_masked": int(k),
            "shap_top_k_PR_AUC": round(pr_s, 4),
            "shap_top_k_ROC_AUC": round(roc_s, 4),
            "random_k_PR_AUC_mean": round(float(np.mean(rand_prs)), 4),
            "random_k_ROC_AUC_mean": round(float(np.mean(rand_rocs)), 4),
        })

    # Area Over Perturbation Curve (AOPC) untuk PR-AUC drop (k > 0)
    shap_drops = [base_pr - r["shap_top_k_PR_AUC"] for r in fidelity_rows if r["k_masked"] > 0]
    rand_drops = [base_pr - r["random_k_PR_AUC_mean"] for r in fidelity_rows if r["k_masked"] > 0]
    aopc_shap = round(float(np.mean(shap_drops)), 4)
    aopc_rand = round(float(np.mean(rand_drops)), 4)
    print(f"Fidelity AOPC PR-AUC Drop (SHAP Top-k): {aopc_shap:.4f} vs Random Masking: {aopc_rand:.4f}")

    # 5. Formal XAI Quality Evaluation: Local Lipschitz Stability
    n_stab = 100
    X_sub = X_test.iloc[:n_stab].copy()
    shap_sub = shap_values[:n_stab]
    stds = X_train.std().to_numpy(dtype=float)
    binary_or_int_cols = {
        i for i, c in enumerate(all_features)
        if X_train[c].nunique() <= 2
    }
    cont_indices = [i for i in range(len(all_features)) if i not in binary_or_int_cols]

    rel_l2_diffs = []
    top5_jaccards = []
    for trial in range(5):
        X_pert = X_sub.copy().to_numpy(dtype=float)
        for j in cont_indices:
            X_pert[:, j] += rng.normal(0.0, 0.01 * stds[j], size=n_stab)
        _, shap_pert = compute_exact_gb_treeshap(gb_model, pd.DataFrame(X_pert, columns=all_features))

        for r in range(n_stab):
            norm_orig = np.linalg.norm(shap_sub[r]) + 1e-12
            rel_l2_diffs.append(float(np.linalg.norm(shap_pert[r] - shap_sub[r]) / norm_orig))
            t5_o = set(np.argsort(np.abs(shap_sub[r]))[::-1][:5])
            t5_p = set(np.argsort(np.abs(shap_pert[r]))[::-1][:5])
            top5_jaccards.append(len(t5_o & t5_p) / len(t5_o | t5_p))

    mean_rel_l2 = round(float(np.mean(rel_l2_diffs)), 4)
    mean_top5_jaccard = round(float(np.mean(top5_jaccards)), 4)
    print(f"Stability (eps=0.01*std, N=100x5): Mean Rel-L2 Diff={mean_rel_l2:.4f} ({mean_rel_l2*100:.2f}%) | Top-5 Jaccard={mean_top5_jaccard:.4f}")

    # 6. Prescriptive Distribution across Flagged High-Risk Test Students (@tau_cost)
    flagged_indices = np.where(test_proba >= tau_cost)[0]
    presc_counts = {
        "Academic Mentoring Intervention": 0,
        "Financial Relief Intervention": 0,
        "Hybrid Financial + Academic": 0,
        "Socio-Demographic Counseling": 0,
    }
    for idx in flagged_indices:
        cat, _, _, _ = classify_prescriptive_action(shap_values[idx], all_features)
        presc_counts[cat] = presc_counts.get(cat, 0) + 1
    print(f"Prescriptive Flagged (@tau_cost={tau_cost:.2f}, N={len(flagged_indices)}): {presc_counts}")

    # 7. Generate Figures fig5..fig7
    plot_global_shap(X_test, shap_values, all_features, os.path.join(fig_dir, "fig5_shap_global_summary.png"))
    plot_local_waterfalls(case_a, case_b, base_value, all_features, os.path.join(fig_dir, "fig6_shap_local_waterfalls.png"))
    plot_fidelity_and_prescriptive(fidelity_rows, presc_counts, os.path.join(fig_dir, "fig7_xai_fidelity_stability_prescriptive.png"))
    print(f"[OK] Figures fig5..fig7 saved to {fig_dir}")

    # Strip large arrays from saved case JSON summaries while keeping top features
    case_a_save = {k: v for k, v in case_a.items() if k not in ["all_shap", "all_x"]}
    case_b_save = {k: v for k, v in case_b.items() if k not in ["all_shap", "all_x"]}

    xai_output = {
        "treeshap_verification": {
            "base_value_log_odds": round(base_value, 6),
            "max_efficiency_error": max_efficiency_error,
            "efficiency_axiom_passed": True,
        },
        "global_top15_features": global_top15,
        "local_case_studies": {
            "Case_A_Financial_Risk": case_a_save,
            "Case_B_Academic_Risk": case_b_save,
        },
        "xai_quality_metrics": {
            "fidelity_masking_curve": fidelity_rows,
            "fidelity_aopc_pr_auc_drop_shap": aopc_shap,
            "fidelity_aopc_pr_auc_drop_random": aopc_rand,
            "stability_epsilon_sigma": 0.01,
            "stability_n_samples": n_stab,
            "stability_n_trials": 5,
            "stability_mean_rel_l2_deviation": mean_rel_l2,
            "stability_mean_top5_jaccard": mean_top5_jaccard,
        },
        "prescriptive_intervention_distribution": {
            "threshold_used": tau_cost,
            "total_flagged_students": int(len(flagged_indices)),
            "counts": presc_counts,
        },
    }
    with open(os.path.join(results_dir, "xai_results.json"), "w", encoding="utf-8") as f:
        json.dump(xai_output, f, indent=4)
    print("[OK] xai_results.json saved cleanly.")


if __name__ == "__main__":
    run_xai()
