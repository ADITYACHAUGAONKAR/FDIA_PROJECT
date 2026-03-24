"""
============================================================
  FDIA Detection in Smart Grid — Test / Inference Script
  Project: EE-327 | 3rd Year Electrical Engineering
============================================================

Run AFTER train.py has completed.

Usage:
  python test.py                        # uses default test split
  python test.py --csv data/my_data.csv # run on a custom CSV file
"""

import os, sys, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
import joblib
import warnings
warnings.filterwarnings("ignore")

MODELS_DIR  = "models"
DATA_DIR    = "data"
RESULTS_DIR = "results"
RANDOM_SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# Helpers (same as train.py — kept independent)
# ──────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in df.columns if c != "label"]
    X = df[feat_cols].copy()
    X["mean_voltage"] = X.mean(axis=1)
    X["std_voltage"]  = X.std(axis=1)
    X["max_voltage"]  = X.max(axis=1)
    X["min_voltage"]  = X.min(axis=1)
    X["range_voltage"]= X["max_voltage"] - X["min_voltage"]
    df_out = X.copy()
    if "label" in df.columns:
        df_out["label"] = df["label"].values
    return df_out


def load_model_and_scaler():
    model_path  = os.path.join(MODELS_DIR, "best_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    info_path   = os.path.join(MODELS_DIR, "best_model_info.pkl")

    for p in [model_path, scaler_path]:
        if not os.path.exists(p):
            sys.exit(f"[ERROR] {p} not found. Run train.py first.")

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    info   = joblib.load(info_path) if os.path.exists(info_path) else {}
    name   = info.get("name", "Unknown")
    print(f"[INFO] Loaded model  : {name}")
    print(f"[INFO] Train accuracy: {info.get('accuracy', 0)*100:.2f}%")
    return model, scaler, name


# ──────────────────────────────────────────────
# Evaluate on a labelled DataFrame
# ──────────────────────────────────────────────
def evaluate(model, scaler, df: pd.DataFrame, model_name: str):
    df_fe = engineer_features(df)
    feat_cols = [c for c in df_fe.columns if c != "label"]

    X = scaler.transform(df_fe[feat_cols].values)
    y = df_fe["label"].values

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    acc  = accuracy_score(y, y_pred)
    auc  = roc_auc_score(y, y_prob)
    cm   = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("\n" + "=" * 55)
    print("  TEST RESULTS")
    print("=" * 55)
    print(f"  Model            : {model_name}")
    print(f"  Total Samples    : {len(y)}")
    print(f"  Normal Samples   : {(y==0).sum()}")
    print(f"  Attack Samples   : {(y==1).sum()}")
    print("-" * 55)
    print(f"  ✅ Test Accuracy  : {acc*100:.2f}%")
    print(f"  ✅ ROC-AUC Score  : {auc:.4f}")
    print(f"  ✅ Precision (Attack): "
          f"{tp/(tp+fp)*100:.2f}%")
    print(f"  ✅ Recall (Attack)   : "
          f"{tp/(tp+fn)*100:.2f}%")
    print(f"  ✅ True Positives : {tp}  |  True Negatives : {tn}")
    print(f"  ✅ False Positives: {fp}  |  False Negatives: {fn}")
    print("-" * 55)
    print(f"\n{classification_report(y, y_pred, target_names=['Normal','FDIA Attack'])}")

    # ── Save confusion matrix plot ─────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Reds")
    fig.colorbar(im, ax=ax)
    classes = ["Normal", "FDIA Attack"]
    tick_marks = np.arange(2)
    ax.set_xticks(tick_marks); ax.set_xticklabels(classes)
    ax.set_yticks(tick_marks); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title(f"Test Confusion Matrix — {model_name}\n"
                 f"Accuracy: {acc*100:.2f}%  |  AUC: {auc:.4f}",
                 fontsize=11, fontweight="bold")
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=16,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "test_confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix plot saved → {out}")

    # ── Save result CSV ────────────────────────
    result_df = df_fe[feat_cols[:5]].copy()   # first 5 raw features
    result_df["true_label"]      = y
    result_df["predicted_label"] = y_pred
    result_df["attack_prob_%"]   = (y_prob * 100).round(2)
    result_df["correct"]         = (y == y_pred)
    out_csv = os.path.join(RESULTS_DIR, "test_predictions.csv")
    result_df.to_csv(out_csv, index=False)
    print(f"[INFO] Predictions saved → {out_csv}")

    return acc, auc


# ──────────────────────────────────────────────
# Predict on unlabelled data (no ground truth)
# ──────────────────────────────────────────────
def predict_only(model, scaler, df: pd.DataFrame):
    df_fe = engineer_features(df)
    feat_cols = [c for c in df_fe.columns if c != "label"]
    X = scaler.transform(df_fe[feat_cols].values)
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    labels = ["Normal" if p == 0 else "⚠️  FDIA ATTACK" for p in y_pred]
    print("\n" + "=" * 55)
    print("  PREDICTIONS (no ground truth)")
    print("=" * 55)
    for i, (lbl, prob) in enumerate(zip(labels, y_prob)):
        print(f"  Sample {i+1:>4d}: {lbl:<20} | Attack Prob: {prob*100:.1f}%")

    attack_count  = (y_pred == 1).sum()
    normal_count  = (y_pred == 0).sum()
    print(f"\n  Summary: {normal_count} Normal, {attack_count} Attack samples")

    out_csv = os.path.join(RESULTS_DIR, "predictions_unlabelled.csv")
    df_out  = pd.DataFrame({
        "predicted_label": y_pred,
        "class":           labels,
        "attack_prob_%":   (y_prob * 100).round(2)
    })
    df_out.to_csv(out_csv, index=False)
    print(f"[INFO] Predictions saved → {out_csv}")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="FDIA Detection — Test Script")
    parser.add_argument("--csv", type=str, default=None,
        help="Path to a custom CSV file for prediction. "
             "If it has a 'label' column, metrics will be computed.")
    args = parser.parse_args()

    model, scaler, model_name = load_model_and_scaler()

    if args.csv:
        # ── Custom CSV provided ────────────────
        print(f"\n[INFO] Loading custom data: {args.csv}")
        df = pd.read_csv(args.csv)
        print(f"[INFO] Shape: {df.shape}")
        if "label" in df.columns:
            evaluate(model, scaler, df, model_name)
        else:
            predict_only(model, scaler, df)
    else:
        # ── Use default test split from saved dataset ──
        csv_path = os.path.join(DATA_DIR, "fdia_dataset.csv")
        if not os.path.exists(csv_path):
            sys.exit(
                "[ERROR] data/fdia_dataset.csv not found.\n"
                "        Run generate_data.py or train.py first."
            )
        df = pd.read_csv(csv_path)
        from sklearn.model_selection import train_test_split
        _, df_test = train_test_split(
            df, test_size=0.2, random_state=RANDOM_SEED,
            stratify=df["label"])
        print(f"[INFO] Using default test split — {len(df_test)} samples")
        evaluate(model, scaler, df_test, model_name)

    print("\n[INFO] Testing complete.\n")


if __name__ == "__main__":
    main()
