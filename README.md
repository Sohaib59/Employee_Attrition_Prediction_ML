# Employee Attrition Prediction

> End-to-end ML pipeline that predicts employee attrition risk and surfaces its key drivers — built as part of the Hexovate Solutions AI/ML Internship.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-blue)
![Gradio](https://img.shields.io/badge/Gradio-4.0-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Live Demo

🚀 **[Try it on Hugging Face Spaces](https://huggingface.co/spaces/Sohaib59/employee-attrition-predictor)**
*(Deploy the `deployment/` folder to activate this link)*

---

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ✅ | 0.690 | 0.323 | 0.705 | **0.443** | **0.739** |
| XGBoost | 0.833 | 0.222 | 0.045 | 0.075 | 0.752 |
| Random Forest | 0.827 | 0.370 | 0.227 | 0.282 | 0.746 |
| Decision Tree | 0.827 | 0.360 | 0.205 | 0.261 | 0.706 |

**Logistic Regression selected** — smallest train/test gap (0.308 vs 0.433–0.603 for tree models), best F1, and after calibration + threshold optimisation (threshold=0.55) achieves **Recall 0.705** — correctly flags ~70% of real leavers.

---

## Project Structure

```
employee-attrition-project/
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   # IBM HR Analytics (1,470 × 35)
├── notebooks/
│   └── employee_attrition_prediction.ipynb     # Full pipeline notebook
├── figures/                                    # 10 EDA + evaluation plots
├── reports/
│   ├── Final_Report.pdf                        # 2-page submission report
│   ├── model_comparison_results.csv
│   ├── best_model_xgboost.pkl                  # Calibrated model
│   ├── scaler.pkl
│   └── optimal_threshold.pkl                   # F1-optimised threshold (0.55)
├── deployment/
│   ├── app.py                                  # Gradio app (Hugging Face Spaces)
│   ├── best_model_xgboost.pkl
│   ├── scaler.pkl
│   ├── optimal_threshold.pkl
│   └── requirements.txt
├── src/
│   ├── predict_interactive.py                  # CLI: type in one employee, get prediction
│   ├── predict_batch.py                        # Score a CSV + compute live metrics
│   └── generate_dataset.py                     # Synthetic data generator (see note)
├── requirements.txt
└── README.md
```

---

## Pipeline

```
Raw Data → EDA → Preprocessing → Model Training → Evaluation → Overfitting Audit
→ Calibration → Threshold Optimisation → SHAP → Deployment
```

1. **EDA** — class distribution, correlation heatmap, categorical attrition-rate charts
2. **Preprocessing** — drop constant/ID columns · label-encode binary cats · one-hot encode multi-cats · stratified 80/20 split · `StandardScaler` (fit on train only) · SMOTE (train only)
3. **Model Training** — Logistic Regression · Decision Tree · Random Forest · XGBoost
4. **Overfitting Audit** — train vs test F1 gap checked for every model before selection
5. **Calibration** — `CalibratedClassifierCV` (isotonic) to fix probability reliability
6. **Threshold Optimisation** — optimal F1 threshold found (0.55, not default 0.50)
7. **Bonus** — SHAP explainability · GridSearchCV (leakage-safe via `ImbPipeline`) · 5-fold stratified CV

---

## Quickstart

```bash
git clone https://github.com/Sohaib59/employee-attrition-prediction.git
cd employee-attrition-prediction
pip install -r requirements.txt

# Run full notebook
jupyter notebook notebooks/employee_attrition_prediction.ipynb

# Interactive CLI prediction
python3 src/predict_interactive.py

# Batch score a CSV
python3 src/predict_batch.py --input your_employees.csv --output scored.csv
```

---

## Key Findings

- **OverTime** is the single strongest attrition driver across Logistic Regression coefficients, XGBoost feature importance, and SHAP — employees on forced overtime are significantly more likely to leave.
- **Low EnvironmentSatisfaction, WorkLifeBalance, and JobSatisfaction** rank consistently in the top 5 — satisfaction, not just pay, drives attrition.
- Attrition is concentrated among **short-tenure, low-income, single** employees who **travel frequently**.
- **Business recommendation:** HR should prioritise overtime management, satisfaction check-ins for year-0/1 employees, and compensation review for junior bands — these are the highest-leverage, most explainable levers.

---

## Dataset Note

Download the real IBM HR Analytics CSV from [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), place it at `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`, then `Kernel → Restart & Run All`. No code changes needed.

---

## Author

**Sohaib** | AI/ML Intern, Hexovate Solutions
[GitHub](https://github.com/Sohaib59) · [LinkedIn](https://linkedin.com/in/sohaibshahzad) · [Kaggle](https://kaggle.com/sohaibdev)
