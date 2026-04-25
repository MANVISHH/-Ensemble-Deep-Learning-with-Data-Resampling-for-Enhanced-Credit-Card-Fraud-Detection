import streamlit as st
import numpy as np
import pickle

# Load trained model & scaler
model = pickle.load(open("fraud_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("💳 Credit Card Fraud Detection App")
st.write("Enter transaction details to check for fraud")

# Input features
time = st.number_input("Time", value=0.0)

v_features = []
for i in range(1, 29):
    v_features.append(st.number_input(f"V{i}", value=0.0))

amount = st.number_input("Amount", value=0.0)

# Convert to array
input_data = np.array([time] + v_features + [amount]).reshape(1, -1)

# Scale
scaled_data = scaler.transform(input_data)

if st.button("Predict"):
    prediction = model.predict(scaled_data)
    if prediction[0] == 1:
        st.error("🚨 Fraud Detected!")
    else:
        st.success("✅ Transaction is Legit")
