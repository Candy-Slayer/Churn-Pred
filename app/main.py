from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL = Path(__file__).resolve().parent.parent / "model" / "model.pkl"
YN = ["Yes", "No"]
NET = ["Yes", "No", "No internet service"]

st.title("📞 Telco Customer Churn Prediction")
if not MODEL.exists():
    st.error("No model found. Run `python train.py` first.")
    st.stop()
bundle = st.cache_resource(joblib.load)(MODEL)
if not isinstance(bundle, dict):
    st.error("This is the old model file. Run `python train.py` to replace it.")
    st.stop()

choices = {
    "gender": ["Male", "Female"], "SeniorCitizen": [0, 1], "Partner": YN, "Dependents": YN,
    "PhoneService": YN, "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"], "OnlineSecurity": NET,
    "OnlineBackup": NET, "DeviceProtection": NET, "TechSupport": NET, "StreamingTV": NET,
    "StreamingMovies": NET, "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YN,
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}

with st.form("customer"):
    row = {name: st.selectbox(name, options) for name, options in choices.items()}
    row["tenure"] = st.number_input("tenure (months)", min_value=0, value=1, step=1)
    row["MonthlyCharges"] = st.number_input("MonthlyCharges", min_value=0.0, value=70.0)
    row["TotalCharges"] = st.number_input("TotalCharges", min_value=0.0, value=70.0)
    submitted = st.form_submit_button("Predict")

if submitted:
    proba = bundle["pipeline"].predict_proba(pd.DataFrame([row]))[0, 1]
    st.metric("Churn probability", f"{proba:.0%}")
    if proba >= bundle["threshold"]:
        st.error("✅Customer is likely to leave.")
    else:
        st.success("❌ Customer is not likely to leave.")
    test = bundle["test"]
    st.caption(f"On unseen test data, {test['precision']:.0%} of flagged customers left, "
               f"and {test['recall']:.0%} of leavers were flagged.")
