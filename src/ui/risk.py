# siprogen/ui/risk.py

import pandas as pd
import streamlit as st
import numpy as np
from pathlib import Path
from siprogen.ml.risk import load_risk_model, predict_default_risk
from siprogen.ui.chat import inject_chat_css

# Make sure this function is defined within the file or imported
def collect_client_data():
    """Render input fields for client data and return them as a dictionary."""
    st.header("Client Information")
    st.write("Please fill out the following details to assess the loan default risk.")

    col1, col2 = st.columns(2)

    with col1:
        name_contract_type = st.selectbox("Contract Type", ["Cash loan", "Revolving loans"])
        code_gender = st.selectbox("Gender", ["M", "F", "XNA"])
        flag_own_car = st.selectbox("Owns a Car?", ["Y", "N"])
        flag_own_realty = st.selectbox("Owns Realty?", ["Y", "N"])
        cnt_children = st.number_input("Number of Children", min_value=0, value=0)
        amt_income_total = st.number_input("Total Income (USD)", min_value=0, value=150000)
        amt_credit = st.number_input("Credit Amount (USD)", min_value=0, value=500000)
        amt_annuity = st.number_input("Loan Annuity (USD)", min_value=0, value=25000)

    with col2:
        name_education_type = st.selectbox("Education Level", ["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary", "Academic degree"])
        name_family_status = st.selectbox("Family Status", ["Single / not married", "Married", "Civil marriage", "Widow", "Separated"])
        days_birth = st.number_input("Age in Days (-ve is younger)", min_value=-30000, max_value=0, value=-15000)
        days_employed = st.number_input("Days Employed (-ve is longer)", min_value=-20000, max_value=0, value=-3000)
        occupation_type = st.selectbox("Occupation", ["Laborers", "Sales staff", "Core staff", "Managers", "Drivers"])
        cnt_fam_members = st.number_input("Family Members", min_value=1, value=1)
        region_population_relative = st.number_input("Region Population Relative", format="%.6f", value=0.018801)
        ext_source_2 = st.number_input("External Source 2 Score", format="%.6f", value=0.62226)

    return {
        "NAME_CONTRACT_TYPE": name_contract_type,
        "CODE_GENDER": code_gender,
        "FLAG_OWN_CAR": flag_own_car,
        "FLAG_OWN_REALTY": flag_own_realty,
        "CNT_CHILDREN": cnt_children,
        "AMT_INCOME_TOTAL": amt_income_total,
        "AMT_CREDIT": amt_credit,
        "AMT_ANNUITY": amt_annuity,
        "NAME_EDUCATION_TYPE": name_education_type,
        "NAME_FAMILY_STATUS": name_family_status,
        "DAYS_BIRTH": days_birth,
        "DAYS_EMPLOYED": days_employed,
        "OCCUPATION_TYPE": occupation_type,
        "CNT_FAM_MEMBERS": cnt_fam_members,
        "REGION_POPULATION_RELATIVE": region_population_relative,
        "EXT_SOURCE_2": ext_source_2
    }


def render_risk_tab():
    st.header("Home Credit Default Risk Prediction")
    st.write("Fill out the client's information to predict their loan default risk.")

    client_data = collect_client_data()

    if st.button("Predict Risk"):
        pipe, le = load_risk_model()

        risk = predict_default_risk(pipe, le, [client_data])
        predicted_risk = risk[0]["predicted_risk"]

        if predicted_risk == "Default":
            st.error(f"⚠️ **Predicted Risk:** {predicted_risk.upper()}")
        else:
            st.success(f"✅ **Predicted Risk:** {predicted_risk.upper()}")

        st.subheader("Client Data")
        st.dataframe(pd.DataFrame([client_data]).T.rename(columns={0: "Value"}))