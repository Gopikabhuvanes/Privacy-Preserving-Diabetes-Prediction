# 🔐 DP-ML Shield — Privacy-Preserving Machine Learning

A complete implementation of Differential Privacy in ML training,
applied to healthcare (diabetes prediction).

## 📦 Dataset
**Pima Indians Diabetes Database**
- Kaggle: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- 768 patient records, 8 clinical features
- Binary classification: diabetic vs. non-diabetic

> If `diabetes.csv` is not present, the app auto-generates a statistically
> realistic synthetic dataset so you can run it immediately.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Download real dataset from Kaggle and place it as:
#    dp_ml_project/diabetes.csv

# 3. Run the app
cd dp_ml_project
python app.py

# 4. Open http://127.0.0.1:5000
```

## 🏗️ Project Structure

```
dp_ml_project/
├── app.py                          # Flask backend + API routes
├── requirements.txt
├── templates/
│   └── index.html                  # Full frontend (single file)
├── models/
│   └── dp_model.py                 # DP Logistic Regression (DP-SGD)
└── utils/
    ├── differential_privacy.py     # Laplace, Gaussian, Exponential mechanisms
    ├── data_utils.py               # Dataset loading + preprocessing
    └── charts.py                   # Plotly chart generators
```

## 🔬 DP Mechanisms Implemented

| Mechanism     | Type          | Noise Distribution     | Privacy Guarantee |
|---------------|---------------|------------------------|-------------------|
| Laplace       | Pure DP       | Lap(Δf / ε)            | ε-DP              |
| Gaussian      | Approximate DP| N(0, σ²)               | (ε, δ)-DP         |
| Exponential   | Categorical   | Proportional to exp(ε·q)| ε-DP              |

## 📊 Features

- **Train Tab**: Train a single model with custom ε, mechanism, epochs, learning rate
- **Compare Tab**: Side-by-side analysis of ε ∈ {0.1, 0.5, 1, 2, 5, 10}
  - Accuracy vs ε trade-off curve
  - Multi-metric radar chart
  - Noise distribution comparison
  - Training loss curves
  - Feature importance
- **Predict Tab**: Make privacy-preserving predictions on custom patient data
- **Theory Tab**: Mathematical definitions, DP-SGD pipeline, concept cards

## 🎓 Key Concepts

- **ε (epsilon)**: Privacy budget. Lower = stronger privacy, more noise, lower accuracy
- **δ (delta)**: Failure probability for approximate DP (Gaussian mechanism)
- **Sensitivity**: Max change one person's data can cause in output
- **Gradient Clipping**: Bounds sensitivity before noise addition
- **DP-SGD**: Gradient perturbation for end-to-end private training
- **Moments Accountant**: Tracks composed privacy budget over training steps
