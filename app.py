
import streamlit as st
import pandas as pd
import joblib

# Load our trained model and settings
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")
threshold = joblib.load("churn_threshold.pkl")

# Page design
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉"
)

st.title("Customer Churn Predictor")
st.write("Estimate whether a telecom customer is likely to leave.")

# Get customer details
tenure = st.slider("Months with company", 0, 72, 12)

monthly = st.number_input(
    "Monthly charges ($)",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

total = st.number_input(
    "Total charges ($)",
    min_value=0.0,
    max_value=10000.0,
    value=840.0
)

contract = st.selectbox(
    "Contract type",
    ["Month-to-month", "One year", "Two year"]
)

# Make prediction
if st.button("Predict churn risk"):

    input_data = pd.DataFrame([{
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Contract_One year": 1 if contract == "One year" else 0,
        "Contract_Two year": 1 if contract == "Two year" else 0
    }])

    input_data = input_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    probability = model.predict_proba(input_data)[0][1]

    if probability >= threshold:
        st.error(f"Potential churn risk: {probability:.0%}")
    else:
        st.success(f"Lower churn risk: {probability:.0%}")

    st.caption("This is a model estimate, not a guarantee.")
    st.caption("Built with Python, Scikit-learn and Streamlit")