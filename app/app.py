
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Credit Risk Analytics",
    page_icon="💳",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models"
REPORT_PATH = ROOT / "reports"

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------

@st.cache_resource
def load_models():
    logistic = joblib.load(MODEL_PATH / "logistic_regression.pkl")
    random_forest = joblib.load(MODEL_PATH / "random_forest.pkl")
    return logistic, random_forest

logistic_model, rf_model = load_models()

# -------------------------------------------------
# CUSTOM STYLING
# -------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #F5F7FB;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E5E7EB;
}
h1, h2, h3 {
    color: #12213B;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.title("💳 Credit Risk Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Credit Risk Prediction",
        "Model Comparison",
        "Feature Importance",
        "Risk Analysis"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Credit Risk Prediction ML Project")
st.sidebar.caption("Educational demonstration only")

# -------------------------------------------------
# DASHBOARD
# -------------------------------------------------

if page == "Dashboard":

    st.title("Credit Risk Analytics Dashboard")

    st.write(
        "An interactive machine learning application "
        "for analysing historical credit default risk."
    )

    col1, col2, col3 = st.columns(3)

    comparison_path = REPORT_PATH / "model_comparison.csv"
    comparison = pd.read_csv(comparison_path)

    rf_result = comparison[
        comparison["Model"] == "Random Forest"
    ].iloc[0]

    with col1:
        st.metric("Random Forest Accuracy",
                  f"{rf_result['Accuracy']:.2%}")

    with col2:
        st.metric("ROC-AUC",
                  f"{rf_result['ROC-AUC']:.3f}")

    with col3:
        st.metric("Recall",
                  f"{rf_result['Recall']:.2%}")

    st.markdown("---")

    st.subheader("Project Overview")

    st.write("""
    This project uses historical credit data to predict whether
    a borrower may experience serious delinquency.

    Models used:
    - Logistic Regression
    - Random Forest Classifier

    Evaluation metrics:
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - ROC-AUC
    - PR-AUC
    """)

    st.warning(
        "Educational use only. This model is not validated "
        "for real-world lending or Indian credit decisions."
    )

# -------------------------------------------------
# CREDIT RISK PREDICTION
# -------------------------------------------------

elif page == "Credit Risk Prediction":

    st.title("Credit Risk Prediction")

    st.write(
        "Enter customer financial information to estimate "
        "the probability of serious delinquency."
    )

    with st.form("customer_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            revolving = st.number_input(
                "Revolving Utilization",
                min_value=0.0,
                max_value=10.0,
                value=0.30,
                step=0.01
            )

            debt_ratio = st.number_input(
                "Debt Ratio",
                min_value=0.0,
                value=0.40,
                step=0.01
            )

            monthly_income = st.number_input(
                "Monthly Income (USD)",
                min_value=0.0,
                value=5000.0,
                step=100.0
            )

            dependents = st.number_input(
                "Number of Dependents",
                min_value=0,
                max_value=20,
                value=1
            )

        with col2:

            late_30_59 = st.number_input(
                "30-59 Days Past Due",
                min_value=0,
                max_value=95,
                value=0
            )

            late_60_89 = st.number_input(
                "60-89 Days Past Due",
                min_value=0,
                max_value=95,
                value=0
            )

            late_90 = st.number_input(
                "90+ Days Past Due",
                min_value=0,
                max_value=95,
                value=0
            )

            open_credit = st.number_input(
                "Open Credit Lines and Loans",
                min_value=0,
                max_value=100,
                value=5
            )

            real_estate = st.number_input(
                "Real Estate Loans",
                min_value=0,
                max_value=50,
                value=1
            )

        submitted = st.form_submit_button(
            "Predict Credit Risk",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "RevolvingUtilizationOfUnsecuredLines": revolving,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": monthly_income,
            "NumberOfOpenCreditLinesAndLoans": open_credit,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
            "NumberOfDependents": dependents
        }])

        probability = rf_model.predict_proba(
            input_data
        )[0][1]

        st.markdown("---")

        st.subheader("Prediction Results")

        st.metric(
            "Estimated Default Probability",
            f"{probability:.2%}"
        )

        st.progress(float(probability))

        if probability >= 0.65:
            st.error("Higher predicted default risk")
        else:
            st.success("Lower predicted default risk")

        st.caption(
            "The 0.65 threshold is an experimental threshold "
            "selected during model evaluation. This output is "
            "not a lending decision."
        )

# -------------------------------------------------
# MODEL COMPARISON
# -------------------------------------------------

elif page == "Model Comparison":

    st.title("Model Performance Comparison")

    comparison = pd.read_csv(
        REPORT_PATH / "model_comparison.csv"
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    melted = comparison.melt(
        id_vars="Model",
        value_vars=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "PR-AUC"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Model Performance Metrics"
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------
# FEATURE IMPORTANCE
# -------------------------------------------------

elif page == "Feature Importance":

    st.title("Feature Importance Analysis")

    feature_path = REPORT_PATH / "feature_importance.csv"

    if feature_path.exists():

        feature_data = pd.read_csv(feature_path)

        st.dataframe(
            feature_data,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            feature_data,
            x=feature_data.columns[-1],
            y=feature_data.columns[0],
            orientation="h",
            title="Random Forest Feature Importance"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Feature importance report not found.")

# -------------------------------------------------
# RISK ANALYSIS
# -------------------------------------------------

elif page == "Risk Analysis":

    st.title("Model Risk Analysis")

    threshold_path = REPORT_PATH / "threshold_analysis.csv"

    if threshold_path.exists():

        threshold_data = pd.read_csv(threshold_path)

        st.subheader("Classification Threshold Analysis")

        st.dataframe(
            threshold_data,
            use_container_width=True,
            hide_index=True
        )

        fig = px.line(
            threshold_data,
            x="Threshold",
            y=["Precision", "Recall", "F1 Score"],
            markers=True,
            title="Threshold vs Model Performance"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Evaluation Visualizations")

    for filename, title in [
        ("roc_curve.png", "ROC Curve"),
        ("precision_recall_curve.png", "Precision-Recall Curve"),
        ("confusion_matrices.png", "Confusion Matrices"),
        ("feature_importance.png", "Feature Importance")
    ]:

        image_path = REPORT_PATH / filename

        if image_path.exists():
            st.markdown(f"### {title}")
            st.image(str(image_path), use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Built using Python, Scikit-learn and Streamlit")
