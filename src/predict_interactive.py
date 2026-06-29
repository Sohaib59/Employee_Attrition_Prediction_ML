"""
predict_interactive.py
-----------------------
Type in a real employee's details and get a live attrition risk prediction
from the trained XGBoost model.

Usage:
    python3 predict_interactive.py
"""

import joblib
import pandas as pd

model = joblib.load("../reports/best_model_xgboost.pkl")
scaler = joblib.load("../reports/scaler.pkl")
FEATURES = list(scaler.feature_names_in_)


def ask(prompt, cast=str, choices=None, default=None):
    while True:
        raw = input(f"{prompt}" + (f" [{default}]" if default is not None else "") + ": ").strip()
        if raw == "" and default is not None:
            return default
        try:
            val = cast(raw)
        except ValueError:
            print("  -> Invalid value, try again.")
            continue
        if choices and val not in choices:
            print(f"  -> Must be one of {choices}")
            continue
        return val


def collect_employee():
    print("\n--- Enter Employee Details (press Enter to accept defaults) ---\n")
    emp = {
        "Age": ask("Age", int, default=30),
        "MonthlyIncome": ask("Monthly Income ($)", int, default=5000),
        "DistanceFromHome": ask("Distance From Home (miles)", int, default=8),
        "OverTime": ask("Works OverTime", str, choices=["Yes", "No"], default="No"),
        "BusinessTravel": ask("Business Travel", str,
                               choices=["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
                               default="Travel_Rarely"),
        "Department": ask("Department", str,
                           choices=["Sales", "Research & Development", "Human Resources"],
                           default="Sales"),
        "JobRole": ask("Job Role", str, default="Sales Executive"),
        "MaritalStatus": ask("Marital Status", str,
                              choices=["Single", "Married", "Divorced"], default="Single"),
        "EducationField": ask("Education Field", str, default="Marketing"),
        "Gender": ask("Gender", str, choices=["Male", "Female"], default="Male"),
        "JobSatisfaction": ask("Job Satisfaction (1-4)", int, default=3),
        "EnvironmentSatisfaction": ask("Environment Satisfaction (1-4)", int, default=3),
        "WorkLifeBalance": ask("Work-Life Balance (1-4)", int, default=3),
        "TotalWorkingYears": ask("Total Working Years", int, default=8),
        "YearsAtCompany": ask("Years At Company", int, default=3),
        "StockOptionLevel": ask("Stock Option Level (0-3)", int, default=0),
        "NumCompaniesWorked": ask("Number of Companies Worked", int, default=2),
        # Fields the model needs but rarely matter for a quick check — sensible defaults
        "DailyRate": 800, "Education": 3, "HourlyRate": 55, "JobInvolvement": 3,
        "JobLevel": 2, "MonthlyRate": 14000, "PercentSalaryHike": 13,
        "PerformanceRating": 3, "RelationshipSatisfaction": 3,
        "TrainingTimesLastYear": 2, "YearsInCurrentRole": None,
        "YearsSinceLastPromotion": 1, "YearsWithCurrManager": None,
    }
    emp["YearsInCurrentRole"] = emp["YearsAtCompany"]
    emp["YearsWithCurrManager"] = emp["YearsAtCompany"]
    return emp


def predict(emp: dict) -> dict:
    row = pd.DataFrame([emp])
    row["Gender"] = (row["Gender"] == "Male").astype(int)
    row["OverTime"] = (row["OverTime"] == "Yes").astype(int)
    row = pd.get_dummies(row, columns=["BusinessTravel", "Department",
                                        "EducationField", "JobRole", "MaritalStatus"])
    row = row.reindex(columns=FEATURES, fill_value=0)
    prob = model.predict_proba(scaler.transform(row))[0, 1]
    return {"prediction": "Yes (likely to leave)" if prob >= 0.5 else "No (likely to stay)",
            "attrition_probability": round(float(prob), 3)}


if __name__ == "__main__":
    while True:
        employee = collect_employee()
        result = predict(employee)
        print(f"\n>>> Prediction: {result['prediction']}")
        print(f">>> Attrition Probability: {result['attrition_probability']:.1%}\n")

        if ask("Predict another employee? (y/n)", str, choices=["y", "n"], default="n") != "y":
            break
