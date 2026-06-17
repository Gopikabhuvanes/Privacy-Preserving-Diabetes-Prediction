import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json
import numpy as np
from flask import Flask, render_template, request, jsonify

# Import modules
from utils.data_utils import load_dataset, preprocess, get_statistics, FEATURE_NAMES
from utils.differential_privacy import DifferentialPrivacy
from models.dp_model import DPLogisticRegression
from utils.charts import (
    accuracy_vs_epsilon_chart,
    loss_curves_chart,
    noise_distribution_chart,
    metrics_radar_chart,
    feature_importance_chart,
)

app = Flask(__name__)

# Load data once at startup
DF = load_dataset()
X_TRAIN, X_TEST, Y_TRAIN, Y_TEST = preprocess(DF)
STATS = get_statistics(DF)

EPSILON_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
CACHED_RESULTS = {}

# ====================== TRAINING FUNCTION ======================
def train_model(epsilon: float, mechanism: str, n_epochs: int = 80, lr: float = 0.05):
    key = (round(epsilon, 2), mechanism)
    if key in CACHED_RESULTS:
        return CACHED_RESULTS[key]

    print(f"[TRAIN] Starting → ε={epsilon:.2f}, mechanism={mechanism}, epochs={n_epochs}")

    model = DPLogisticRegression(
        epsilon=epsilon,
        mechanism=mechanism,
        n_epochs=n_epochs,
        learning_rate=lr,
        batch_size=32,
        clip_norm=1.0
    )

    model.fit(X_TRAIN, Y_TRAIN)
    result = model.evaluate(X_TEST, Y_TEST)
    result["weights"] = model.weights.tolist()

    CACHED_RESULTS[key] = result

    print(f"[TRAIN] Completed → Accuracy: {result['accuracy']}% | Privacy: {result['privacy_level']}")
    return result

# ====================== ROUTES ======================
@app.route("/")
def index():
    return render_template("index.html", stats=STATS)

@app.route("/api/train", methods=["POST"])
def api_train():
    data = request.get_json() or {}
    epsilon = float(data.get("epsilon", 1.0))
    mechanism = data.get("mechanism", "gaussian")
    n_epochs = int(data.get("n_epochs", 80))
    lr = float(data.get("lr", 0.05))

    epsilon = max(0.01, min(epsilon, 50.0))
    result = train_model(epsilon, mechanism, n_epochs, lr)
    return jsonify(result)

@app.route("/api/compare", methods=["POST"])
def api_compare():
    data = request.get_json() or {}
    mechanism = data.get("mechanism", "gaussian")
    epsilons = data.get("epsilons", EPSILON_VALUES)

    results = [train_model(float(e), mechanism) for e in epsilons]

    charts = {
        "accuracy_vs_epsilon": accuracy_vs_epsilon_chart(results),
        "loss_curves": loss_curves_chart(results),
        "radar": metrics_radar_chart(results),
        "noise_dist": noise_distribution_chart([float(e) for e in epsilons], mechanism),
    }

    # Feature importance for the best model
    best = max(results, key=lambda r: r.get("accuracy", 0))
    charts["feature_importance"] = feature_importance_chart(
        np.array(best.get("weights", [])), FEATURE_NAMES, best.get("epsilon", 1.0)
    )

    return jsonify({"results": results, "charts": charts})

@app.route("/api/noise_demo", methods=["POST"])
def api_noise_demo():
    data = request.get_json() or {}
    epsilon = float(data.get("epsilon", 1.0))
    mechanism = data.get("mechanism", "gaussian")
    epsilons = [0.1, 0.5, 1.0, 2.0, 5.0]
    chart = noise_distribution_chart(epsilons, mechanism)
    return jsonify({"chart": chart})

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json() or {}
    epsilon = float(data.get("epsilon", 1.0))
    mechanism = data.get("mechanism", "gaussian")

    features = [
        float(data.get("Pregnancies", 2)),
        float(data.get("Glucose", 120)),
        float(data.get("BloodPressure", 70)),
        float(data.get("SkinThickness", 25)),
        float(data.get("Insulin", 80)),
        float(data.get("BMI", 28.0)),
        float(data.get("DiabetesPedigreeFunction", 0.4)),
        float(data.get("Age", 35)),
    ]

    # Get trained model
    train_model(epsilon, mechanism)  # ensure model is trained
    model = DPLogisticRegression(epsilon=epsilon, mechanism=mechanism)
    model.fit(X_TRAIN, Y_TRAIN)

    X_input = np.array([features])
    proba = float(model.predict_proba(X_input)[0])
    prediction = int(model.predict(X_input)[0])

    return jsonify({
        "probability": round(proba * 100, 2),
        "prediction": prediction,
        "label": "Diabetic" if prediction == 1 else "Non-Diabetic",
        "epsilon": epsilon,
        "mechanism": mechanism,
        "privacy_level": DifferentialPrivacy.privacy_loss(epsilon),
    })


if __name__ == "__main__":
    print("\n" + "="*75)
    print("   DP-ML Shield - Privacy-Preserving Diabetes Prediction")
    print("   Backend Ready → Visit: http://127.0.0.1:5000")
    print("="*75 + "\n")
    app.run(debug=True, port=5000)