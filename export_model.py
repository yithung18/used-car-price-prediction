"""
Export Trained Model from Journal Pipeline
================================================
Replicates the EXACT preprocessing pipeline from py file.
It is from ipynb to py file.

Trains all three models (XGBoost, Gradient Boosting, Random Forest),
picks Random Forest (the best performer), and exports:
    - The trained RandomForestRegressor
    - The fitted LabelEncoder objects
    - Feature column order
    - Unique values for frontend dropdowns
    - Evaluation metrics for all 3 models

Output: model/trained_model.joblib
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn import metrics
from collections import defaultdict
import copy
import joblib
import os

# ── Configuration ──────────────────────────────────────────────────────
DATASET_PATH = r"D:\MMU\Degree\FYP\Dataset\metacar_fyp_v3.csv"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "trained_model.joblib")


def main():
    print("[*] Loading dataset from:", DATASET_PATH)
    df = pd.read_csv(DATASET_PATH)
    total_raw = len(df)
    print(f"    Raw rows: {total_raw:,}")

    # ── 1. Drop rows with null Owner_Type ──────────────────────────────
    df = df.dropna(subset=["Owner_Type"])

    # ── 2. Feature engineering: Car Model = Brand + Model ──────────────
    df["Car Model"] = df["Brand"] + " " + df["Model"]

    # ── 3. Engine cleaning ─────────────────────────────────────────────
    is_ev = df["Fuel_Type"] == "EV"
    is_valid_engine = (
        df["Engine"]
        .astype(str)
        .str.match(r"^\s*\d(\.\d)?\s*[Ll]?\s*$", na=False)
    )
    df = df[is_ev | is_valid_engine]
    df.loc[df["Fuel_Type"] == "EV", "Engine"] = "0"

    # ── 4. Strip units (L, km, RM, commas, spaces) ────────────────────
    df["Engine"] = df["Engine"].astype(str).str.replace(r"[^\d.]", "", regex=True)
    df["Mileage"] = df["Mileage"].astype(str).str.replace(r"[^\d.]", "", regex=True)
    df["Price"] = df["Price"].astype(str).str.replace(r"[^\d.]", "", regex=True)

    # ── 5. Owner_Type cannot be '0' ────────────────────────────────────
    df = df[df["Owner_Type"].astype(str) != "0"]

    # ── 6. Remove general noise / missing values ──────────────────────
    noise_list = ["-", "nan", "NaN", "UNDEFINED", "?", "", " "]
    df = df[~df.astype(str).isin(noise_list).any(axis=1)]
    df = df.dropna()

    # ── 7. Cast numeric columns ────────────────────────────────────────
    df["Mileage"] = pd.to_numeric(df["Mileage"], errors="coerce")
    df["Engine"] = pd.to_numeric(df["Engine"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    # ── 8. Select final feature set ────────────────────────────────────
    features_train = [
        "Car Model", "Year", "Fuel_Type", "Transmission",
        "Mileage", "Engine", "Seat", "Owner_Type", "Price",
    ]
    df = pd.DataFrame(df, columns=features_train)
    df = df.dropna()
    total_clean = len(df)
    print(f"    Clean rows: {total_clean:,}")

    # ── 9. Collect unique values for frontend dropdowns ────────────────
    unique_values = {}
    unique_values["car_models"] = sorted(df["Car Model"].unique().tolist())
    unique_values["fuel_types"] = sorted(df["Fuel_Type"].unique().tolist())
    unique_values["transmissions"] = sorted(df["Transmission"].unique().tolist())
    unique_values["seats"] = sorted(
        [str(int(s)) if float(s) == int(float(s)) else str(s) for s in df["Seat"].unique()]
    )
    unique_values["owner_types"] = sorted(df["Owner_Type"].astype(str).unique().tolist())
    unique_values["year_range"] = [int(df["Year"].min()), int(df["Year"].max())]
    unique_values["mileage_range"] = [int(df["Mileage"].min()), int(df["Mileage"].max())]
    unique_values["engine_range"] = [float(df["Engine"].min()), float(df["Engine"].max())]

    # ── 10. Label-encode categorical columns ───────────────────────────
    df_regressor = copy.deepcopy(df)
    cols_numeric = np.array(df.columns[df.dtypes != object])

    for col in df_regressor.columns:
        if col not in cols_numeric:
            df_regressor[col] = df_regressor[col].map(str)

    df_cat_only = df_regressor.drop(columns=cols_numeric)
    cols_numeric = np.array(df.columns[df.dtypes != object])

    d = defaultdict(LabelEncoder)
    df_cat_encoded = df_cat_only.apply(lambda x: d[x.name].fit_transform(x))
    df_cat_encoded[cols_numeric] = df[cols_numeric]

    label_encoders = dict(d)

    # ── 11. Remove outliers (IQR) ──────────────────────────────────────
    def remove_outliers(frame, col):
        q1 = frame[col].quantile(0.25)
        q3 = frame[col].quantile(0.75)
        iqr = q3 - q1
        return frame[(frame[col] >= q1 - 1.5 * iqr) & (frame[col] <= q3 + 1.5 * iqr)]

    df_final = df_cat_encoded.copy()
    df_final = remove_outliers(df_final, "Price")
    df_final = remove_outliers(df_final, "Mileage")

    # ── 12. Log-transform the target ───────────────────────────────────
    y_log = np.log1p(df_final["Price"].values)
    X_final = df_final.drop(columns=["Price"]).values
    feature_columns = df_final.drop(columns=["Price"]).columns.tolist()

    # ── 13. Train / test split ─────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y_log, test_size=0.25, random_state=42,
    )

    # ── 14. Train all three models (matching journal exactly) ──────────
    print("[*] Training Random Forest...")
    rf = RandomForestRegressor(random_state=42)
    rf.fit(X_train, y_train)

    print("\n[*] Training XGBoost...")
    xgb = XGBRegressor(random_state=42)
    xgb.fit(X_train, y_train)

    print("[*] Training Gradient Boosting...")
    gb = GradientBoostingRegressor(random_state=42)
    gb.fit(X_train, y_train)

    # ── 15. Evaluate all three models ──────────────────────────────────
    def evaluate(name, model_obj):
        y_pred_log = model_obj.predict(X_test)
        y_test_orig = np.expm1(y_test)
        y_pred_orig = np.expm1(y_pred_log)
        mae = metrics.mean_absolute_error(y_test_orig, y_pred_orig)
        r2 = metrics.r2_score(y_test, y_pred_log)
        accuracy = model_obj.score(X_test, y_test)
        print(f"  {name}:")
        print(f"    MAE      = RM {mae:,.2f}")
        print(f"    R2       = {r2:.4f}")
        print(f"    Accuracy = {accuracy:.4f}")
        return {
            "name": name,
            "mae": round(float(mae), 2),
            "r2": round(float(r2), 4),
            "accuracy": round(float(accuracy * 100), 2),
        }

    print("\n[*] Evaluation Results:")
    metrics_xgb = evaluate("Extreme Gradient Boosting (XGBoost)", xgb)
    metrics_gb = evaluate("Gradient Boosting", gb)
    metrics_rf = evaluate("Random Forest", rf)

    # ── 16. Select best model (Random Forest) ──────────────────────────
    best_model = rf
    best_metrics = metrics_rf
    best_name = "Random Forest"
    print(f"\n[OK] Best model: {best_name}")

    # ── 17. Feature importances from the best model ────────────────────
    importances = best_model.feature_importances_
    fi = sorted(
        zip(feature_columns, importances.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )
    feature_importance = [
        {"feature": f, "importance": round(i, 4)} for f, i in fi
    ]

    # ── 18. All model comparison for the frontend ──────────────────────
    all_models_metrics = [metrics_rf, metrics_xgb, metrics_gb]
    # Sort by accuracy descending
    all_models_metrics.sort(key=lambda x: x["accuracy"], reverse=True)

    # ── 19. Dataset statistics ─────────────────────────────────────────
    dataset_stats = {
        "total_raw": total_raw,
        "total_clean": total_clean,
        "total_models": len(unique_values["car_models"]),
        "total_brands": len(set(m.split(" ")[0] for m in unique_values["car_models"])),
        "avg_price": round(float(df["Price"].mean()), 2),
        "median_price": round(float(df["Price"].median()), 2),
    }

    # ── 20. Package and export ─────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    artifacts = {
        "model": best_model,
        "model_name": best_name,
        "label_encoders": label_encoders,
        "feature_columns": feature_columns,
        "unique_values": unique_values,
        "metrics": best_metrics,
        "all_models_metrics": all_models_metrics,
        "feature_importance": feature_importance,
        "dataset_stats": dataset_stats,
    }

    joblib.dump(artifacts, OUTPUT_FILE)
    file_size = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"\n[OK] Model exported to: {OUTPUT_FILE}")
    print(f"    File size: {file_size:.1f} MB")
    print(f"    Model: {best_name}")
    print(f"    Features: {feature_columns}")
    print(f"    Accuracy: {best_metrics['accuracy']:.2f}%")
    print(f"    R2: {best_metrics['r2']:.4f}")
    print(f"    MAE: RM {best_metrics['mae']:,.2f}")
    print("\n[OK] Done! You can now run the web server with: python app.py")


if __name__ == "__main__":
    main()
