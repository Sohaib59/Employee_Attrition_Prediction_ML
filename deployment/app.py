"""
Employee Attrition Risk Predictor
Hexovate Solutions | ML Internship
Model: Calibrated Logistic Regression (best generalisation on IBM HR Analytics dataset)
"""

import gradio as gr
import joblib
import pandas as pd
import numpy as np

model     = joblib.load("best_model_xgboost.pkl")
scaler    = joblib.load("scaler.pkl")
THRESHOLD = joblib.load("optimal_threshold.pkl")   # optimised for F1, not default 0.5
FEATURES  = list(scaler.feature_names_in_)


def preprocess(emp: dict) -> pd.DataFrame:
    row = pd.DataFrame([emp])
    row["Gender"]  = (row["Gender"]  == "Male").astype(int)
    row["OverTime"] = (row["OverTime"] == "Yes").astype(int)
    row = pd.get_dummies(row, columns=["BusinessTravel", "Department",
                                        "EducationField", "JobRole", "MaritalStatus"])
    return row.reindex(columns=FEATURES, fill_value=0)


def predict(age, income, distance, overtime, travel, dept, role, marital,
            edu_field, gender, job_sat, env_sat, wlb, total_yrs, yrs_company,
            stock, num_companies):

    emp = {
        "Age": age, "MonthlyIncome": income, "DistanceFromHome": distance,
        "OverTime": overtime, "BusinessTravel": travel, "Department": dept,
        "JobRole": role, "MaritalStatus": marital, "EducationField": edu_field,
        "Gender": gender, "JobSatisfaction": job_sat, "EnvironmentSatisfaction": env_sat,
        "WorkLifeBalance": wlb, "TotalWorkingYears": total_yrs, "YearsAtCompany": yrs_company,
        "StockOptionLevel": stock, "NumCompaniesWorked": num_companies,
        # Sensible defaults for less-impactful fields
        "DailyRate": 800, "Education": 3, "HourlyRate": 55, "JobInvolvement": 3,
        "JobLevel": max(1, min(5, age // 12 - 1)), "MonthlyRate": 14000,
        "PercentSalaryHike": 13, "PerformanceRating": 3, "RelationshipSatisfaction": 3,
        "TrainingTimesLastYear": 2, "YearsInCurrentRole": yrs_company,
        "YearsSinceLastPromotion": max(0, yrs_company - 2), "YearsWithCurrManager": yrs_company,
    }

    row_scaled = scaler.transform(preprocess(emp).values)  # .values suppresses feature name warning
    prob = model.predict_proba(row_scaled)[0, 1]
    risk_label = "🔴 High Risk — Likely to Leave" if prob >= THRESHOLD else "🟢 Low Risk — Likely to Stay"

    bar = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
    return (
        f"{risk_label}\n\n"
        f"Attrition Probability: {prob:.1%}\n"
        f"[{bar}]\n\n"
        f"Threshold used: {THRESHOLD:.2f} (F1-optimised)\n"
        f"Model: Calibrated Logistic Regression"
    )


with gr.Blocks(title="Employee Attrition Predictor") as demo:
    gr.Markdown("# 🏢 Employee Attrition Risk Predictor")
    gr.Markdown("Trained on IBM HR Analytics data. Enter an employee's profile to estimate their attrition risk.")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 👤 Personal & Work Info")
            age       = gr.Slider(18, 60, value=30, step=1, label="Age")
            gender    = gr.Radio(["Male", "Female"], value="Male", label="Gender")
            marital   = gr.Dropdown(["Single", "Married", "Divorced"], value="Single", label="Marital Status")
            income    = gr.Number(value=5000, label="Monthly Income ($)")
            distance  = gr.Slider(1, 30, value=8, step=1, label="Distance From Home (miles)")

        with gr.Column():
            gr.Markdown("### 💼 Job Details")
            dept      = gr.Dropdown(["Sales", "Research & Development", "Human Resources"],
                                     value="Sales", label="Department")
            role      = gr.Dropdown(["Sales Executive", "Research Scientist", "Laboratory Technician",
                                      "Manufacturing Director", "Healthcare Representative", "Manager",
                                      "Sales Representative", "Research Director", "Human Resources"],
                                     value="Sales Executive", label="Job Role")
            edu_field = gr.Dropdown(["Life Sciences", "Medical", "Marketing",
                                      "Technical Degree", "Other", "Human Resources"],
                                     value="Marketing", label="Education Field")
            overtime  = gr.Radio(["Yes", "No"], value="No", label="Works OverTime")
            travel    = gr.Dropdown(["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
                                     value="Travel_Rarely", label="Business Travel")

        with gr.Column():
            gr.Markdown("### 📊 Satisfaction & Tenure")
            job_sat   = gr.Slider(1, 4, value=3, step=1, label="Job Satisfaction (1=Low, 4=High)")
            env_sat   = gr.Slider(1, 4, value=3, step=1, label="Environment Satisfaction")
            wlb       = gr.Slider(1, 4, value=3, step=1, label="Work-Life Balance")
            total_yrs = gr.Slider(0, 40, value=8, step=1, label="Total Working Years")
            yrs_co    = gr.Slider(0, 40, value=3, step=1, label="Years At Company")
            stock     = gr.Slider(0, 3, value=0, step=1, label="Stock Option Level")
            num_cos   = gr.Slider(0, 9, value=2, step=1, label="Number of Companies Worked")

    predict_btn = gr.Button("🔍 Predict Attrition Risk", variant="primary")
    output      = gr.Textbox(label="Prediction Result", lines=7)

    predict_btn.click(fn=predict,
                      inputs=[age, income, distance, overtime, travel, dept, role,
                               marital, edu_field, gender, job_sat, env_sat, wlb,
                               total_yrs, yrs_co, stock, num_cos],
                      outputs=output)

    gr.Markdown("---")
    gr.Markdown("**Top attrition drivers:** OverTime · EnvironmentSatisfaction · WorkLifeBalance · JobSatisfaction · MonthlyIncome")

if __name__ == "__main__":
    demo.launch()
