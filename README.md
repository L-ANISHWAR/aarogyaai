# AarogyaAI — AI Solution for SDG 3 (Good Health & Well-Being)

**Lenovo LEAP Artificial Intelligence — Milestone 8 Capstone Project**
Built by: Anishwar

## Problem
Breast cancer is far more treatable when caught early, yet in many
settings a fine-needle aspirate (FNA) lab report is hard for a patient
to interpret and specialist review can be slow. A fast, explainable
first-pass screening aid can help people know what to do next.

## Objective
Build a working AI prototype that takes the 10 mean cell-nucleus
measurements from an FNA report and estimates Benign vs Malignant
with a probability and the features influencing the result.

## Solution
Logistic Regression pipeline (StandardScaler + LogisticRegression)
trained on the Wisconsin Diagnostic Breast Cancer dataset
(569 patient samples), served by a small Flask web app.
`train_model.py` trains + evaluates + saves `model.pkl`/`metrics.json`;
`app.py` serves the UI at http://127.0.0.1:5000.

## Results (held-out 20% test split)
See `metrics.json` — accuracy, precision, recall, F1 and the
confusion matrix are computed on samples the model never saw in training.

## Run it
```
pip install -r requirements.txt
python train_model.py
python app.py
```

## Future scope
- Add a phone-photo report reader (OCR) so users don't type values.
- Validate on hospital data from multiple regions; calibrate probabilities.
- Add uncertainty warnings and referral guidance; clinician review workflow.
- Port the same pipeline pattern to other early-screening reports.

> Educational prototype only — not a diagnostic medical device.
