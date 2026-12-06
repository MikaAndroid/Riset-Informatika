"""
Script: preprocessing.py
Lokasi: UAS/Kode/preprocessing.py
Deskripsi: Pipeline pra-pemrosesan data, rekayasa fitur (feature engineering),
analisis multikolinearitas (VIF), penskalaan tanpa kebocoran data (no data leakage),
dan penyimpanan dataset final untuk eksperimen UAS Riset Informatika.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def compute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung 8 fitur rekayasa domain pendidikan tinggi secara deterministik per baris."""
    out = df.copy()

    s1_enrolled = out["Curricular_units_1st_sem_enrolled"].to_numpy(dtype=float)
    s1_approved = out["Curricular_units_1st_sem_approved"].to_numpy(dtype=float)
    s1_eval = out["Curricular_units_1st_sem_evaluations"].to_numpy(dtype=float)
    s1_grade = out["Curricular_units_1st_sem_grade"].to_numpy(dtype=float)

    s2_enrolled = out["Curricular_units_2nd_sem_enrolled"].to_numpy(dtype=float)
    s2_approved = out["Curricular_units_2nd_sem_approved"].to_numpy(dtype=float)
    s2_eval = out["Curricular_units_2nd_sem_evaluations"].to_numpy(dtype=float)
    s2_grade = out["Curricular_units_2nd_sem_grade"].to_numpy(dtype=float)

    tuition = out["Tuition_fees_up_to_date"].to_numpy(dtype=float)
    debtor = out["Debtor"].to_numpy(dtype=float)
    scholarship = out["Scholarship_holder"].to_numpy(dtype=float)

    out["Sem1_approval_rate"] = np.divide(s1_approved, s1_enrolled, out=np.zeros_like(s1_approved), where=s1_enrolled > 0)
    out["Sem2_approval_rate"] = np.divide(s2_approved, s2_enrolled, out=np.zeros_like(s2_approved), where=s2_enrolled > 0)
    out["Sem1_eval_efficiency"] = np.divide(s1_approved, s1_eval, out=np.zeros_like(s1_approved), where=s1_eval > 0)
    out["Sem2_eval_efficiency"] = np.divide(s2_approved, s2_eval, out=np.zeros_like(s2_approved), where=s2_eval > 0)
    out["Grade_trend_s2_minus_s1"] = s2_grade - s1_grade
    out["Approved_trend_s2_minus_s1"] = s2_approved - s1_approved
    out["Total_approved_year1"] = s1_approved + s2_approved
    out["Financial_risk_index"] = (1.0 - tuition) * 2.0 + debtor - scholarship

    return out


def compute_vif_table(X_train: pd.DataFrame) -> pd.DataFrame:
    """Menghitung Variance Inflation Factor (VIF) untuk setiap fitur pada X_train."""
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_train)
    cols = list(X_train.columns)
    rows = []

    for j, col in enumerate(cols):
        y_j = X_std[:, j]
        X_other = np.delete(X_std, j, axis=1)
        reg = LinearRegression()
        reg.fit(X_other, y_j)
        r2 = float(reg.score(X_other, y_j))
        collinear_exact = r2 >= 0.9999
        vif = 9999.0 if collinear_exact else float(1.0 / (1.0 - r2))
        rows.append(
            {
                "Feature": col,
                "R_squared": round(r2, 6),
                "VIF": round(vif, 3),
                "Exact_Collinear_Note": bool(collinear_exact),
            }
        )

    vif_df = pd.DataFrame(rows).sort_values(by="VIF", ascending=False).reset_index(drop=True)
    return vif_df


def run_preprocessing():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))

    raw_csv = os.path.join(project_root, "UTS", "02-Dataset", "student_dropout_dataset.csv")
    final_dir = os.path.join(project_root, "UAS", "Dataset-Final")
    os.makedirs(final_dir, exist_ok=True)

    df_raw = pd.read_csv(raw_csv)
    assert df_raw.isna().sum().sum() == 0, "Dataset mentah mengandung missing values!"

    raw_features = [c for c in df_raw.columns if c not in ["Target", "Target_Dropout"]]
    df_eng = compute_engineered_features(df_raw)
    assert df_eng.isna().sum().sum() == 0, "Dataset hasil rekayasa mengandung NaN!"

    engineered_features = [
        "Sem1_approval_rate",
        "Sem2_approval_rate",
        "Sem1_eval_efficiency",
        "Sem2_eval_efficiency",
        "Grade_trend_s2_minus_s1",
        "Approved_trend_s2_minus_s1",
        "Total_approved_year1",
        "Financial_risk_index",
    ]
    all_features = raw_features + engineered_features
    ordered_cols = all_features + ["Target", "Target_Dropout"]
    df_eng = df_eng[ordered_cols]

    # Stratified 80:20 split
    train_df, test_df = train_test_split(
        df_eng,
        test_size=0.20,
        random_state=42,
        stratify=df_eng["Target_Dropout"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Fit StandardScaler hanya pada X_train (no data leakage)
    scaler = StandardScaler()
    scaler.fit(train_df[all_features])
    joblib.dump(scaler, os.path.join(final_dir, "scaler.joblib"))

    # Hitung VIF hanya pada X_train
    vif_df = compute_vif_table(train_df[all_features])
    vif_df.to_csv(os.path.join(final_dir, "feature_vif_summary.csv"), index=False)

    # Simpan dataset CSV
    df_eng.to_csv(os.path.join(final_dir, "dataset_final_engineered.csv"), index=False)
    train_df.to_csv(os.path.join(final_dir, "train_final.csv"), index=False)
    test_df.to_csv(os.path.join(final_dir, "test_final.csv"), index=False)

    # Simpan metadata ringkas
    metadata = {
        "source_dataset": "UTS/02-Dataset/student_dropout_dataset.csv",
        "total_rows": int(len(df_eng)),
        "total_columns": int(df_eng.shape[1]),
        "n_raw_features": int(len(raw_features)),
        "n_engineered_features": int(len(engineered_features)),
        "n_total_features": int(len(all_features)),
        "raw_features": raw_features,
        "engineered_features": engineered_features,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "class_distribution_full": {
            "Non_Dropout_0": int((df_eng["Target_Dropout"] == 0).sum()),
            "Dropout_1": int((df_eng["Target_Dropout"] == 1).sum()),
            "Dropout_rate_pct": round(float(df_eng["Target_Dropout"].mean() * 100.0), 2),
        },
        "class_distribution_train": {
            "Non_Dropout_0": int((train_df["Target_Dropout"] == 0).sum()),
            "Dropout_1": int((train_df["Target_Dropout"] == 1).sum()),
            "Dropout_rate_pct": round(float(train_df["Target_Dropout"].mean() * 100.0), 2),
        },
        "class_distribution_test": {
            "Non_Dropout_0": int((test_df["Target_Dropout"] == 0).sum()),
            "Dropout_1": int((test_df["Target_Dropout"] == 1).sum()),
            "Dropout_rate_pct": round(float(test_df["Target_Dropout"].mean() * 100.0), 2),
        },
        "vif_summary": {
            "n_features_vif_gt_10": int((vif_df["VIF"] > 10.0).sum()),
            "n_features_exact_collinear": int(vif_df["Exact_Collinear_Note"].sum()),
            "top_5_vif": vif_df.head(5).to_dict(orient="records"),
            "engineered_features_vif": vif_df[vif_df["Feature"].isin(engineered_features)].to_dict(orient="records"),
        },
    }

    with open(os.path.join(final_dir, "dataset_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"[OK] dataset_final_engineered.csv: {df_eng.shape}")
    print(f"[OK] train_final.csv: {train_df.shape} | Dropout={metadata['class_distribution_train']['Dropout_1']}")
    print(f"[OK] test_final.csv : {test_df.shape} | Dropout={metadata['class_distribution_test']['Dropout_1']}")
    print(f"[OK] feature_vif_summary.csv & scaler.joblib & dataset_metadata.json saved.")


if __name__ == "__main__":
    run_preprocessing()
