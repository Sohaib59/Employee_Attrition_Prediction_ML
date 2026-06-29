from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                 Image, ListFlowable, ListItem)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER

styles = getSampleStyleSheet()
styles.add(ParagraphStyle('H1c', parent=styles['Heading1'], fontSize=16, spaceAfter=10,
                           textColor=colors.HexColor('#1A1A40')))
styles.add(ParagraphStyle('H2c', parent=styles['Heading2'], fontSize=12, spaceBefore=10,
                           spaceAfter=4, textColor=colors.HexColor('#5B2C9D')))
styles.add(ParagraphStyle('Body', parent=styles['Normal'], fontSize=9.3, leading=12.5))
styles.add(ParagraphStyle('Small', parent=styles['Normal'], fontSize=8, leading=10,
                           textColor=colors.grey))

doc = SimpleDocTemplate("/home/claude/attrition_project/reports/Final_Report.pdf",
                         pagesize=letter,
                         topMargin=0.55*inch, bottomMargin=0.55*inch,
                         leftMargin=0.65*inch, rightMargin=0.65*inch)

story = []

story.append(Paragraph("Employee Attrition Prediction — Final Report", styles['H1c']))
story.append(Paragraph("Hexovate Solutions | AI/ML Internship Assignment | Team Manager: Ahmad Hanif", styles['Small']))
story.append(Spacer(1, 10))

# ---- APPROACH ----
story.append(Paragraph("Approach", styles['H2c']))
story.append(Paragraph(
    "The IBM HR Analytics Employee Attrition &amp; Performance dataset (1,470 records, 35 features) "
    "was used to build a full binary-classification pipeline. After EDA, constant/ID columns "
    "(EmployeeCount, StandardHours, Over18, EmployeeNumber) were dropped as non-predictive. "
    "Binary categoricals (e.g. Gender, OverTime) were label-encoded; multi-class categoricals "
    "(BusinessTravel, Department, JobRole, MaritalStatus, EducationField) were one-hot encoded. "
    "Data was split 80/20 with stratification on the target <b>before</b> any scaling or "
    "resampling, to prevent data leakage. Numerical features were standardized with "
    "StandardScaler (fit on train only). Class imbalance (~85% stayed / ~15% left) was addressed "
    "with SMOTE applied strictly to the training set; tree ensembles additionally used "
    "class_weight='balanced' as a second safeguard.", styles['Body']))

# ---- MODELS USED ----
story.append(Paragraph("Models Used", styles['H2c']))
model_list = [
    "<b>Logistic Regression</b> — interpretable linear baseline; coefficients map directly to odds of leaving.",
    "<b>Decision Tree</b> — non-linear, rule-based, human-readable splits for HR stakeholders.",
    "<b>Random Forest</b> — ensemble of trees; robust to overfitting and noisy HR survey features.",
    "<b>XGBoost</b> — gradient boosting; typically the strongest performer on tabular HR data.",
]
story.append(ListFlowable(
    [ListItem(Paragraph(t, styles['Body']), leftIndent=10) for t in model_list],
    bulletType='bullet', start='circle'))

# ---- RESULTS SUMMARY ----
story.append(Paragraph("Results Summary", styles['H2c']))
data = [
    ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    ["Logistic Regression", "0.690", "0.288", "0.727", "0.413", "0.733"],
    ["Random Forest", "0.827", "0.370", "0.227", "0.282", "0.746"],
    ["Decision Tree", "0.827", "0.360", "0.205", "0.261", "0.706"],
    ["XGBoost", "0.840", "0.385", "0.114", "0.175", "0.752"],
]
t = Table(data, colWidths=[1.55*inch, 0.85*inch, 0.85*inch, 0.75*inch, 0.85*inch, 0.85*inch])
t.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1A1A40')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('ALIGN', (1,0), (-1,-1), 'CENTER'),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CCCCCC')),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F3EFFA')]),
    ('TOPPADDING', (0,0), (-1,-1), 4),
    ('BOTTOMPADDING', (0,0), (-1,-1), 4),
]))
story.append(t)
story.append(Spacer(1, 5))
story.append(Paragraph(
    "<b>Reading the trade-off:</b> Logistic Regression has the highest Recall (0.727) — it catches "
    "the most true leavers, which matters most for an early-warning HR system, at the cost of more "
    "false alarms (lower Precision). Random Forest and XGBoost have the highest Accuracy/ROC-AUC "
    "and Precision — fewer false alarms, but they currently miss more true leavers (lower Recall) "
    "due to the dataset's strong class imbalance (~85/15). For a deployed early-warning tool, "
    "Logistic Regression or a Recall-optimized threshold on XGBoost is the more defensible choice; "
    "for a high-confidence shortlist for HR follow-up calls, XGBoost's higher Precision is preferable.",
    styles['Body']))

# ---- KEY INSIGHTS ----
story.append(Paragraph("Key Insights (EDA + Feature Importance)", styles['H2c']))
insights = [
    "<b>OverTime</b> is the single strongest driver in both Random Forest and XGBoost feature "
    "importance, and SHAP confirms it pushes individual predictions toward 'will leave'.",
    "Low <b>EnvironmentSatisfaction</b>, <b>WorkLifeBalance</b>, and <b>JobSatisfaction</b> scores "
    "rank consistently in the top 5 features across both models — satisfaction, not just pay, "
    "drives attrition.",
    "Attrition is concentrated among <b>early-tenure</b> employees (low YearsAtCompany / "
    "TotalWorkingYears) and those with <b>frequent business travel</b>.",
    "<b>Single</b> employees show a higher attrition rate than married/divorced employees, "
    "and attrition skews toward <b>lower JobLevel / lower MonthlyIncome</b> bands.",
    "<b>Business recommendation:</b> HR should prioritize overtime workload management, "
    "satisfaction/work-life-balance interventions, and retention check-ins for employees in "
    "their first 1–2 years — these are the highest-leverage, most explainable levers identified "
    "by the model.",
]
story.append(ListFlowable(
    [ListItem(Paragraph(t, styles['Body']), leftIndent=10) for t in insights],
    bulletType='bullet', start='circle'))

# ---- CHALLENGES FACED ----
story.append(Paragraph("Challenges Faced", styles['H2c']))
story.append(Paragraph(
    "<b>Class imbalance:</b> with only ~15% positive (Attrition=Yes) cases, naive models default "
    "toward predicting the majority class. This was addressed with SMOTE (train-only, post-split) "
    "plus class_weight='balanced' for tree models, and by reporting Precision/Recall/F1/ROC-AUC "
    "together rather than Accuracy alone, since Accuracy is misleading on imbalanced data. "
    "<b>Data leakage risk:</b> scaling and SMOTE were deliberately fit only on the training fold "
    "(after the train/test split) to keep the test set a clean, untouched generalization check. "
    "<b>SMOTE + cross-validation leakage:</b> an early version of the GridSearchCV and 5-fold CV "
    "steps applied SMOTE/scaling once before splitting into folds — this lets synthetic points "
    "derived from the same original rows leak across train/validation folds and inflates the "
    "reported score. This was caught and corrected by wrapping StandardScaler + SMOTE + the "
    "classifier inside a single imblearn Pipeline, refit fresh on every fold. The corrected, "
    "leakage-safe GridSearchCV F1 (0.215) is consistent with the 5-fold CV range for XGBoost "
    "(0.19 +/- 0.04), confirming the reported scores now reflect genuine generalization rather "
    "than an inflated estimate.",
    styles['Body']))

story.append(Spacer(1, 8))
story.append(Paragraph(
    "Full code, all EDA/SHAP figures, and the 5-fold CV / GridSearchCV bonus analysis are in "
    "<i>notebooks/employee_attrition_prediction.ipynb</i> and the project GitHub repository.",
    styles['Small']))

doc.build(story)
print("PDF report built.")
