{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "4f074d8f-a102-4ebe-926b-cacf47ce6e69",
   "metadata": {},
   "outputs": [
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "2026-06-29 15:41:05.170 \n",
      "  \u001b[33m\u001b[1mWarning:\u001b[0m to view this Streamlit app on a browser, run it with the following\n",
      "  command:\n",
      "\n",
      "    streamlit run C:\\Users\\TRISHA\\anaconda3\\Lib\\site-packages\\ipykernel_launcher.py [ARGUMENTS]\n",
      "2026-06-29 15:41:07.600 Session state does not function when running a script without `streamlit run`\n"
     ]
    }
   ],
   "source": [
    "import streamlit as st\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import pickle\n",
    "\n",
    "st.set_page_config(page_title=\"Credit Card Risk Assessment Engine\", layout=\"centered\")\n",
    "\n",
    "st.title(\"🛡️ High-Risk Applicant Identification System\")\n",
    "st.markdown(\"---\")\n",
    "st.write(\"Enter the applicant's profile metrics below to run a real-time compliance and credit risk evaluation.\")\n",
    "\n",
    "@st.cache_resource\n",
    "def load_artifacts():\n",
    "    with open('decision_tree_model.pkl', 'rb') as m_file:\n",
    "        model = pickle.load(m_file)\n",
    "    with open('scaler.pkl', 'rb') as s_file:\n",
    "        scaler = pickle.load(s_file)\n",
    "    return model, scaler\n",
    "\n",
    "try:\n",
    "    dt_model, scaler = load_artifacts()\n",
    "except FileNotFoundError:\n",
    "    st.error(\"❌ Crucial pickle files missing! Make sure 'decision_tree_model.pkl' and 'scaler.pkl' are in the same folder as app.py.\")\n",
    "    st.stop()\n",
    "\n",
    "# 3. Form Input collection fields matching our encoded features\n",
    "with st.form(\"risk_form\"):\n",
    "    st.subheader(\"📋 Applicant Profile Data\")\n",
    "    \n",
    "    gender_input = st.selectbox(\"Applicant Gender\", [\"Female\", \"Male\"])\n",
    "    annual_income = st.number_input(\"Annual Income ($)\", min_value=0.0, value=150000.0, step=5000.0)\n",
    "    emp_duration = st.number_input(\"Employment Duration (Years)\", min_value=0.0, value=5.0, step=0.5)\n",
    "    \n",
    "    income_type = st.selectbox(\"Income Type Group\", [\"Working\", \"Commercial associate\", \"Pensioner\", \"State servant\", \"Student\"])\n",
    "    education_level = st.selectbox(\"Highest Education Level attained\", [\n",
    "        \"Secondary / secondary special\", \n",
    "        \"Higher education\", \n",
    "        \"Incomplete higher\", \n",
    "        \"Lower secondary\", \n",
    "        \"Academic degree\"\n",
    "    ])\n",
    "    \n",
    "    submit_button = st.form_submit_button(\"Run Risk Assessment Engine\")\n",
    "\n",
    "if submit_button:\n",
    "    input_data = {\n",
    "        'Gender': 1 if gender_input == \"Male\" else 0,\n",
    "        'Annual_Income': annual_income,\n",
    "        'Employment_Duration': emp_duration,\n",
    "        'Income_Type_Pensioner': 1 if income_type == \"Pensioner\" else 0,\n",
    "        'Income_Type_State servant': 1 if income_type == \"State servant\" else 0,\n",
    "        'Income_Type_Student': 1 if income_type == \"Student\" else 0,\n",
    "        'Income_Type_Working': 1 if income_type == \"Working\" else 0,\n",
    "        \n",
    "        'Education_Level_Higher education': 1 if education_level == \"Higher education\" else 0,\n",
    "        'Education_Level_Incomplete higher': 1 if education_level == \"Incomplete higher\" else 0,\n",
    "        'Education_Level_Lower secondary': 1 if education_level == \"Lower secondary\" else 0,\n",
    "        'Education_Level_Secondary / secondary special': 1 if education_level == \"Secondary / secondary special\" else 0\n",
    "    }\n",
    "    input_df = pd.DataFrame([input_data])\n",
    "    scaled_input = scaler.transform(input_df)\n",
    "    prediction = dt_model.predict(scaled_input)[0]\n",
    "    prediction_proba = dt_model.predict_proba(scaled_input)[0]\n",
    "    \n",
    "    st.markdown(\"---\")\n",
    "    st.subheader(\"🎯 Assessment Results Decision Log\")\n",
    "    \n",
    "    if prediction == 1:\n",
    "        st.success(\"✅ **Application Status: APPROVED**\")\n",
    "        st.info(f\"The structural risk algorithm profiles this client as a stable applicant. Confidence score: {prediction_proba[1]:.1%}\")\n",
    "    else:\n",
    "        st.error(\"🚨 **Application Status: REJECTED (High-Risk Category)**\")\n",
    "        st.warning(f\"Compliance Alert: This applicant patterns high-risk default attributes based on payment delinquency thresholds. Confidence score: {prediction_proba[0]:.1%}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "7e12cab9-a5df-4baf-b857-678a8d29d948",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.7"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
