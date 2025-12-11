import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

@st.cache_resource
def train_model():
    # Load dataset from same folder as app.py
    df = pd.read_excel("kaggle_dataset.xlsx")

    # Simple feature engineering
    df["Delivery_Delay"] = df["Actual_Delivery_Days"] - df["Expected_Delivery_Days"]

    feature_cols = [
        "Expected_Delivery_Days",
        "Actual_Delivery_Days",
        "Distance_km",
        "Material_Cost",
        "Quantity",
        "Delivery_Delay",
    ]

    X = df[feature_cols]
    y = df["On_Time"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    test_accuracy = model.score(X_test, y_test)
    return model, feature_cols, test_accuracy


st.title("On-Time Delivery Prediction App")

st.write("This app predicts whether a delivery will be **On Time** or **Late**.")

# Train model once and reuse
model, feature_cols, test_acc = train_model()
st.write(f"Model test accuracy: **{test_acc:.3f}**")

st.header("Enter Shipment Details:")

expected = st.number_input("Expected Delivery Days", min_value=1, max_value=60, value=5)
actual = st.number_input("Actual Delivery Days", min_value=1, max_value=60, value=5)
distance = st.number_input("Distance (km)", min_value=1.0, value=100.0, step=1.0)
cost = st.number_input("Material Cost", min_value=1.0, value=1000.0, step=10.0)
qty = st.number_input("Quantity", min_value=1, value=10, step=1)

if st.button("Predict"):
    delay = actual - expected

    input_df = pd.DataFrame(
        [[expected, actual, distance, cost, qty, delay]],
        columns=feature_cols,
    )

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0, 1]

    if pred == 1:
        st.success(f"Prediction: **ON TIME** ✅  (probability: {prob:.2f})")
    else:
        st.error(f"Prediction: **LATE** ❌  (on-time probability: {prob:.2f})")

