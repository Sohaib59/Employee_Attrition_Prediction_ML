"""Predict attrition risk for a new employee using the trained XGBoost model."""

import joblib
import pandas as pd

model = joblib.load("../reports/best_model_xgboost.pkl")
scaler = joblib.load("../reports/scaler.pkl")
FEATURES = list(scaler.feature_names_in_)


def predict(emp: dict, threshold: float = 0.5) -> dict:
    """emp: dict of raw employee values (see example below for required keys)."""
    row = pd.DataFrame([emp])
    row["Gender"] = (row["Gender"] == "Male").astype(int)
    row["OverTime"] = (row["OverTime"] == "Yes").astype(int)
    row = pd.get_dummies(row, columns=["BusinessTravel", "Department",
                                        "EducationField", "JobRole", "MaritalStatus"])
    row = row.reindex(columns=FEATURES, fill_value=0)          # align to training columns
    row_scaled = scaler.transform(row)
    prob = model.predict_proba(row_scaled)[0, 1]
    return {"prediction": "Yes" if prob >= threshold else "No",
            "attrition_probability": round(float(prob), 3)}


if __name__ == "__main__":
    example = {
        "Age": 29, "DailyRate": 800, "DistanceFromHome": 12, "Education": 3,
        "EnvironmentSatisfaction": 2, "Gender": "Male", "HourlyRate": 55,
        "JobInvolvement": 3, "JobLevel": 1, "JobSatisfaction": 2,
        "MonthlyIncome": 2900, "MonthlyRate": 14000, "NumCompaniesWorked": 3,
        "OverTime": "Yes", "PercentSalaryHike": 13, "PerformanceRating": 3,
        "RelationshipSatisfaction": 2, "StockOptionLevel": 0, "TotalWorkingYears": 5,
        "TrainingTimesLastYear": 2, "WorkLifeBalance": 2, "YearsAtCompany": 1,
        "YearsInCurrentRole": 1, "YearsSinceLastPromotion": 0, "YearsWithCurrManager": 1,
        "BusinessTravel": "Travel_Frequently", "Department": "Sales",
        "EducationField": "Marketing", "JobRole": "Sales Executive",
        "MaritalStatus": "Single",
    }
    print(predict(example))
