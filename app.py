import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Stroke Prediction", layout="centered")
st.title("🧠 Stroke Prediction App")

# Load model assets
model = joblib.load("stroke_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

st.subheader("Patient Details")

# User inputs (core numerical features)
age = st.number_input("Age", 1, 120, 45)
hypertension = st.selectbox("Hypertension", [0, 1])
heart_disease = st.selectbox("Heart Disease", [0, 1])
avg_glucose_level = st.number_input("Average Glucose Level", 50.0, 300.0, 100.0)
bmi = st.number_input("BMI", 10.0, 60.0, 25.0)

if st.button("Predict Stroke Risk"):

    # Create empty dataframe with EXACT trained features
    input_df = pd.DataFrame(
        np.zeros((1, len(feature_names))),
        columns=feature_names
    )

    # Fill known values ONLY if column exists
    for col, val in {
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi
    }.items():
        if col in input_df.columns:
            input_df[col] = val

    # Scale & predict
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠️ High Risk of Stroke\nProbability: {probability:.2%}")
    else:
        st.success(f"✅ Low Risk of Stroke\nProbability: {probability:.2%}")
