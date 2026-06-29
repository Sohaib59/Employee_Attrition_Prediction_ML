"""
predict_batch.py
-----------------
Score a real-world CSV of employees with the trained model.
- If the CSV has an 'Attrition' column (ground truth), prints performance metrics.
- Always writes predictions + probabilities to an output CSV.

Usage:
    python3 predict_batch.py --input new_employees.csv --output scored_employees.csv
"""

import argparse
import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix, classification_report)

MODEL_PATH = "../reports/best_model_xgboost.pkl"
SCALER_PATH = "../reports/scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
FEATURES = list(scaler.feature_names_in_)

CAT_COLS = ["BusinessTravel", "Department", "EducationField", "JobRole", "MaritalStatus"]
DROP_COLS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]  # non-predictive, same as training


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df["Gender"] = (df["Gender"] == "Male").astype(int)
    df["OverTime"] = (df["OverTime"] == "Yes").astype(int)
    df = pd.get_dummies(df, columns=[c for c in CAT_COLS if c in df.columns])
    df = df.reindex(columns=FEATURES, fill_value=0)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to real-world employee CSV")
    parser.add_argument("--output", default="scored_employees.csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    has_ground_truth = "Attrition" in raw.columns

    y_true = None
    if has_ground_truth:
        y_true = raw["Attrition"].map({"Yes": 1, "No": 0})

    X = preprocess(raw.drop(columns=["Attrition"]) if has_ground_truth else raw)
    X_scaled = scaler.transform(X)

    probs = model.predict_proba(X_scaled)[:, 1]
    preds = (probs >= args.threshold).astype(int)

    out = raw.copy()
    out["Predicted_Attrition"] = pd.Series(preds).map({1: "Yes", 0: "No"})
    out["Attrition_Probability"] = probs.round(3)
    out.to_csv(args.output, index=False)
    print(f"Scored {len(out)} employees -> {args.output}")

    if has_ground_truth:
        print("\n--- Performance on this real-world batch (ground truth found) ---")
        print(f"Accuracy : {accuracy_score(y_true, preds):.3f}")
        print(f"Precision: {precision_score(y_true, preds):.3f}")
        print(f"Recall   : {recall_score(y_true, preds):.3f}")
        print(f"F1-Score : {f1_score(y_true, preds):.3f}")
        print(f"ROC-AUC  : {roc_auc_score(y_true, probs):.3f}")
        print("\nConfusion Matrix [[TN, FP], [FN, TP]]:")
        print(confusion_matrix(y_true, preds))
        print("\n", classification_report(y_true, preds, target_names=["Stay", "Leave"]))
    else:
        print(f"\nNo 'Attrition' column found — predictions only, no metrics computed.")
        print(out[["Predicted_Attrition", "Attrition_Probability"]].head())


if __name__ == "__main__":
    main()
