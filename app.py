import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ================================
# Page Config
# ================================
st.set_page_config(layout="centered")

st.title("Air Pollution Level Prediction")
st.markdown("Predict air pollution severity using environmental metrics and machine learning.")

# ================================
# Load Dataset
# ================================
data = pd.read_csv("Air_Pollution_Level_Dataset_100.csv")

X = data.drop("Pollution_Level", axis=1)
y = data["Pollution_Level"]

# ================================
# Train-Test Split & Model
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ================================
# Model Accuracy
# ================================
accuracy = accuracy_score(y_test, model.predict(X_test))
st.metric("Model Accuracy", f"{accuracy*100:.2f}%")

# ================================
# User Input Section
# ================================
st.header("Enter Environmental Parameters")

emission = st.slider("Emission Level", 10, 100, 50)
reactivity = st.slider("Chemical Reactivity Index", 1, 10, 5)
lifetime = st.slider("Atmospheric Lifetime (years)", 1, 100, 25)
usage = st.slider("Usage Intensity", 10, 100, 50)
regulation = st.slider("Regulation Strength", 0, 4, 2)

# ================================
# Prediction
# ================================
if st.button("Predict Pollution Level"):

    user_input = pd.DataFrame({
        "Emission_Level": [emission],
        "Chemical_Reactivity_Index": [reactivity],
        "Atmospheric_Lifetime_Years": [lifetime],
        "Usage_Intensity": [usage],
        "Regulation_Strength": [regulation]
    })

    prediction = model.predict(user_input)[0]

    pollution_label = {
        1: "Low – Safe air quality",
        2: "Moderate – Sensitive groups should be cautious",
        3: "High – Health risk present",
        4: "Severe – Dangerous air quality"
    }

    # Color-based alerts
    if prediction == 1:
        st.success("Low pollution level")
    elif prediction == 2:
        st.warning("Moderate pollution level")
    elif prediction == 3:
        st.error("High pollution level")
    else:
        st.error("Severe pollution level. Stay indoors.")

    st.info(pollution_label[prediction])

# ================================
# Reset Button
# ================================
if st.button("Reset Inputs"):
    st.rerun()