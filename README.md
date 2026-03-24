# FDIA Detection in Smart Grid using Machine Learning
### PROJECT – 1 (EE-327) | 3rd Year Electrical Engineering
**Team:** Yash Agarwal (2311301231) · Aditya Chaugaonkar (2311301228) · Yash Sajwan (2311301224)

---

## Overview

This project detects **False Data Injection Attacks (FDIA)** in Smart Grids using
four classical Machine Learning classifiers trained on power system sensor data
(bus voltage magnitudes and phase angles).

### Attack types modelled
| Attack | Description |
|--------|-------------|
| Random FDI | Large random noise injected on a random subset of buses |
| Ramp FDI | Gradual cumulative drift on sensor readings |
| Stealthy FDI | Subtle constant bias — hard to detect by threshold rules |

---

## Project Structure

```
FDIA_Project/
│
├── generate_data.py     ← Step 1: Generate synthetic dataset (or load real one)
├── train.py             ← Step 2: Train all 4 ML models, save best
├── test.py              ← Step 3: Evaluate saved model on test data
├── requirements.txt     ← Python dependencies
│
├── data/                ← (auto-created) contains dataset CSV
│   └── fdia_dataset.csv
│
├── models/              ← (auto-created) saved models
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── best_model_info.pkl
│
└── results/             ← (auto-created) all plots and reports
    ├── dataset_distribution.png
    ├── confusion_matrix_*.png
    ├── roc_curves.png
    ├── model_comparison.png
    ├── feature_importance.png
    ├── test_confusion_matrix.png
    ├── test_predictions.csv
    └── training_summary.txt
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Option A — Use Real Dataset (from GitHub)
Download these files from https://github.com/ruanjiaqi01/False-Data-Injection-Attack-Dataset
and place them in the `data/` folder:
```
data/
  30bus_normal.csv
  30bus_attack.csv
```
Then **skip** generate_data.py and go straight to Step 3.

### 2. Option B — Generate Synthetic Dataset (if real data unavailable)
```bash
python generate_data.py
```
This creates `data/fdia_dataset.csv` with **8000 samples** (4000 normal + 4000 attack)
and saves a class-distribution plot to `results/`.

### 3. Train Models
```bash
python train.py
```
Trains **4 classifiers** (Random Forest, Gradient Boosting, SVM, Logistic Regression):
- Prints accuracy % and ROC-AUC for each
- Saves the best model to `models/best_model.pkl`
- Saves all comparison plots to `results/`

### 4. Test / Evaluate
```bash
# Default: uses 20% held-out test split
python test.py

# Custom CSV (with labels):
python test.py --csv data/my_test_data.csv

# Custom CSV (no labels — just prediction):
python test.py --csv data/unlabelled_readings.csv
```

---

## Models Used

| Model | Why Used |
|-------|----------|
| **Random Forest** | Ensemble of decision trees — robust, handles non-linearity |
| **Gradient Boosting** | Boosted trees — very high accuracy on tabular data |
| **SVM (RBF kernel)** | Effective in high-dimensional feature spaces |
| **Logistic Regression** | Baseline linear classifier — fast, interpretable |

---

## Features (60 total per sample)
- **V_bus_1 … V_bus_30** — Voltage magnitude (per-unit) of each bus
- **Ang_bus_1 … Ang_bus_30** — Phase angle (degrees) of each bus
- **5 engineered features** — mean, std, max, min, range of voltage vector

---

## Expected Results

| Model | Expected Accuracy |
|-------|:-----------------:|
| Random Forest | ~97–99% |
| Gradient Boosting | ~96–98% |
| SVM (RBF) | ~94–97% |
| Logistic Regression | ~88–93% |

---

## Connection to Research Paper

This project is directly motivated by:
> *"Detection and Mitigation of Cyber-Attacks on AGC Systems of Low Inertia Power Grid"*
> — Roy & Debbarma, IEEE Systems Journal, 2020

The paper proposes CDMP (rule-based ACE forecasting); this project extends it with
a **data-driven ML approach** that classifies tampered sensor measurements directly
from bus state vectors — applicable to smart meters, substations, and SCADA systems.

---

## Output Files Description

| File | Description |
|------|-------------|
| `results/model_comparison.png` | Bar chart comparing accuracy & AUC of all models |
| `results/roc_curves.png` | ROC curves for all 4 models on test set |
| `results/confusion_matrix_*.png` | Per-model confusion matrix |
| `results/feature_importance.png` | Top-20 most important bus features |
| `results/training_summary.txt` | Full text report with metrics |
| `results/test_predictions.csv` | Per-sample predictions with probabilities |
