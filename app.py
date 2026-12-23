"""AarogyaAI - SDG 3 Capstone Prototype (Lenovo LEAP Milestone 8).
Flask app: enters 10 mean nucleus features from a lab report,
predicts Benign/Malignant with probability using a trained
Logistic Regression pipeline. Educational prototype only.
Run:  python app.py   ->  http://127.0.0.1:5000
"""
import json, os, pickle
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "model.pkl"), "rb") as f:
    MODEL = pickle.load(f)
with open(os.path.join(BASE, "metrics.json")) as f:
    METRICS = json.load(f)

FEATURES = METRICS["feature_names"]

@app.route("/")
def index():
    return render_template("index.html", features=FEATURES, metrics=METRICS)

@app.route("/predict", methods=["POST"])
def predict():
    values = []
    for name in FEATURES:
        try:
            values.append(float(request.form.get(name, 0)))
        except (TypeError, ValueError):
            values.append(0.0)
    proba = MODEL.predict_proba([values])[0]
    pred = int(MODEL.predict([values])[0])  # 0=malignant, 1=benign
    label = "Benign" if pred == 1 else "Malignant"
    # Feature contribution: coefficient * standardised value (direction only)
    clf = MODEL.named_steps["clf"]; scaler = MODEL.named_steps["scaler"]
    scaled = scaler.transform([values])[0]
    contributions = [
        {"feature": n, "value": round(float(v), 3),
         "impact": round(float(c * s), 3)}
        for n, v, c, s in zip(FEATURES, values, clf.coef_[0], scaled)
    ]
    contributions.sort(key=lambda d: abs(d["impact"]), reverse=True)
    return jsonify({
        "label": label,
        "probability_benign": round(float(proba[1]) * 100, 1),
        "probability_malignant": round(float(proba[0]) * 100, 1),
        "contributions": contributions[:5],
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
