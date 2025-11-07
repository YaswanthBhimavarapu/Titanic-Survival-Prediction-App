# app.py
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("titanic_model.joblib")

st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢", layout="centered")

# --- App Title ---
st.title("🚢 Titanic Survival Prediction App")
st.write("Predict whether a passenger would have survived the Titanic disaster.")

# --- Input fields ---
st.header("Enter Passenger Details")

pclass = st.selectbox("Passenger Class (1 = Upper, 2 = Middle, 3 = Lower)", [1, 2, 3])
sex = st.selectbox("Gender", ["male", "female"])
age = st.number_input("Age", min_value=0, max_value=100, value=25)
sibsp = st.number_input("Number of Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Number of Parents/Children Aboard", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare Paid ($)", min_value=0.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

# --- Create DataFrame ---
input_data = pd.DataFrame({
    "Pclass": [pclass],
    "Sex": [sex],
    "Age": [age],
    "SibSp": [sibsp],
    "Parch": [parch],
    "Fare": [fare],
    "Embarked": [embarked]
})

# --- Prediction Button ---
if st.button("Predict Survival"):
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"✅ This passenger **would have survived**! (Probability: {proba:.2f})")
    else:
        st.error(f"❌ This passenger **would not have survived**. (Probability: {proba:.2f})")


