import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Credit Card Risk Assessment Engine", layout="centered")
st.title("🛡️ High-Risk Applicant Identification System")
st.markdown("---")

@st.cache_resource
def load_artifacts():
    with open('decision_tree_model.pkl', 'rb') as m_file:
        model = pickle.load(m_file)
    with open('scaler.pkl', 'rb') as s_file:
        scaler = pickle.load(s_file)
    return model, scaler

try:
    dt_model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("❌ Crucial pickle files missing! Make sure 'decision_tree_model.pkl' and 'scaler.pkl' are in this folder.")
    st.stop()

with st.form("risk_form"):
    st.subheader("📋 Applicant Profile Data")
    gender_input = st.selectbox("Applicant Gender", ["Female", "Male"])
    annual_income = st.number_input("Annual Income ($)", min_value=0.0, value=150000.0, step=5000.0)
    emp_duration = st.number_input("Employment Duration (Years)", min_value=0.0, value=5.0, step=0.5)
    income_type = st.selectbox("Income Type Group", ["Working", "Commercial associate", "Pensioner", "State servant", "Student"])
    education_level = st.selectbox("Highest Education Level attained", [
        "Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary", "Academic degree"
    ])
    submit_button = st.form_submit_button("Run Risk Assessment Engine")

if submit_button:
    input_data = {
        'Gender': 1 if gender_input == "Male" else 0,
        'Annual_Income': annual_income,
        'Employment_Duration': emp_duration,
        'Income_Type_Pensioner': 1 if income_type == "Pensioner" else 0,
        'Income_Type_State servant': 1 if income_type == "State servant" else 0,
        'Income_Type_Student': 1 if income_type == "Student" else 0,
        'Income_Type_Working': 1 if income_type == "Working" else 0,
        'Education_Level_Higher education': 1 if education_level == "Higher education" else 0,
        'Education_Level_Incomplete higher': 1 if education_level == "Incomplete higher" else 0,
        'Education_Level_Lower secondary': 1 if education_level == "Lower secondary" else 0,
        'Education_Level_Secondary / secondary special': 1 if education_level == "Secondary / secondary special" else 0
    }
    
    input_df = pd.DataFrame([input_data])
    scaled_input = scaler.transform(input_df)
    prediction = dt_model.predict(scaled_input)[0]
    prediction_proba = dt_model.predict_proba(scaled_input)[0]
    
    st.markdown("---")
    st.subheader("🎯 Assessment Results Decision Log")
    if prediction == 1:
        st.success(f"✅ **Application Status: APPROVED** (Confidence: {prediction_proba[1]:.1%})")
    else:
        st.error(f"🚨 **Application Status: REJECTED (High-Risk)** (Confidence: {prediction_proba[0]:.1%})")
