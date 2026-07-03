"""
Used Car Price Prediction Web Application (v2)
================================================
Flask backend that loads the PRE-TRAINED Random Forest model exported
from the journal pipeline. No training happens on startup — the
model loads instantly from the exported .joblib file.

Best model: Random Forest (selected from journal evaluation results)
"""

from flask import Flask, render_template, jsonify, request
import numpy as np
import joblib
import os

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Global state populated on startup
# ---------------------------------------------------------------------------
model = None
label_encoders = {}
feature_columns = []
unique_values = {}
model_name = ""
model_metrics = {}
all_models_metrics = []
feature_importance = []
dataset_stats = {}

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "trained_model.joblib")


def load_trained_model():
    """
    Load the pre-trained Random Forest model and all associated artifacts
    exported by export_model.py. No training happens here — instant startup.
    """
    global model, label_encoders, feature_columns, unique_values
    global model_name, model_metrics, all_models_metrics, feature_importance, dataset_stats

    print("[*] Loading pre-trained model from:", MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        print("[ERROR] Model file not found!")
        print("        Please run 'python export_model.py' first to export the trained model.")
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    artifacts = joblib.load(MODEL_PATH)

    model = artifacts["model"]
    model_name = artifacts["model_name"]
    label_encoders = artifacts["label_encoders"]
    feature_columns = artifacts["feature_columns"]
    unique_values = artifacts["unique_values"]
    model_metrics = artifacts["metrics"]
    all_models_metrics = artifacts["all_models_metrics"]
    feature_importance = artifacts["feature_importance"]
    dataset_stats = artifacts["dataset_stats"]

    # Attach metrics and stats to unique_values for the frontend API
    unique_values["metrics"] = model_metrics
    unique_values["all_models_metrics"] = all_models_metrics
    unique_values["feature_importance"] = feature_importance
    unique_values["dataset_stats"] = dataset_stats
    unique_values["model_name"] = model_name

    print(f"[OK] {model_name} model loaded instantly!")
    print(f"     Accuracy: {model_metrics['accuracy']:.2f}%")
    print(f"     R2: {model_metrics['r2']:.4f}")
    print(f"     MAE: RM {model_metrics['mae']:,.2f}")
    print(f"     Features: {feature_columns}")
    print(f"     Car models: {dataset_stats['total_models']}")
    print(f"     Clean samples: {dataset_stats['total_clean']:,}")


# ===========================================================================
# Routes
# ===========================================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/options")
def get_options():
    """Return dropdown values, model metrics, and comparison data for the frontend."""
    return jsonify(unique_values)


@app.route("/api/predict", methods=["POST"])
def predict():
    """Accept feature values as JSON, return predicted price."""
    data = request.json

    try:
        # Encode categoricals using the stored LabelEncoders
        car_model_enc = label_encoders["Car Model"].transform([data["car_model"]])[0]
        fuel_type_enc = label_encoders["Fuel_Type"].transform([data["fuel_type"]])[0]
        transmission_enc = label_encoders["Transmission"].transform([data["transmission"]])[0]
        seat_enc = label_encoders["Seat"].transform([str(data["seat"])])[0]
        owner_type_enc = label_encoders["Owner_Type"].transform([str(data["owner_type"])])[0]

        # Assemble the feature vector in the exact column order used during training
        features = np.array([[
            car_model_enc,
            fuel_type_enc,
            transmission_enc,
            seat_enc,
            owner_type_enc,
            int(data["year"]),
            float(data["mileage"]),
            float(data["engine"]),
        ]])

        # Model predicts log(price) -> expm1 to revert
        log_price = model.predict(features)[0]
        price = float(np.expm1(log_price))

        return jsonify({
            "success": True,
            "predicted_price": round(price, 2),
            "predicted_price_formatted": f"RM {price:,.2f}",
            "model_used": model_name,
        })

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)})


# ===========================================================================
# Entry-point
# ===========================================================================
if __name__ == "__main__":
    load_trained_model()
    app.run(debug=False, port=5000)
