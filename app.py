import streamlit as st
import numpy as np
import pickle

# Load model
with open("covid_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("COVID-19 Case Prediction App")

st.write("Enter the country indicators to estimate predicted daily COVID cases.")

# Input fields
stringency_index = st.number_input("Stringency Index", min_value=0.0, max_value=100.0, value=50.0)
population = st.number_input("Population", min_value=1000.0, value=1000000.0)
population_density = st.number_input("Population Density", min_value=1.0, value=100.0)
median_age = st.number_input("Median Age", min_value=10.0, max_value=60.0, value=30.0)
diabetes_prevalence = st.number_input("Diabetes Prevalence (%)", min_value=0.0, max_value=30.0, value=8.0)
female_smokers = st.number_input("Female Smokers (%)", min_value=0.0, max_value=60.0, value=10.0)
male_smokers = st.number_input("Male Smokers (%)", min_value=0.0, max_value=80.0, value=20.0)
life_expectancy = st.number_input("Life Expectancy", min_value=40.0, max_value=90.0, value=70.0)
human_development_index = st.number_input("Human Development Index", min_value=0.0, max_value=1.0, value=0.7)

if st.button("Predict COVID Cases"):

    # Log transform same as training
    population = np.log1p(population)
    population_density = np.log1p(population_density)

    features = np.array([[stringency_index,
                          population,
                          population_density,
                          median_age,
                          diabetes_prevalence,
                          female_smokers,
                          male_smokers,
                          life_expectancy,
                          human_development_index]])

    # Apply scaler
    features_scaled = scaler.transform(features)

    # Predict log cases
    prediction_log = model.predict(features_scaled)[0]

    # Convert back from log
    prediction_cases = np.expm1(prediction_log)

    st.success(f"Predicted Daily COVID Cases: {int(prediction_cases)}")