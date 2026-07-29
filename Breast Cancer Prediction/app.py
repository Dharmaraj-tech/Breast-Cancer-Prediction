import streamlit as st
import pandas as pd
import joblib

# -------------------------
# Load Model
# -------------------------
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Breast Cancer Detection", layout="wide")

st.title("🩺 Breast Cancer Detection using Machine Learning")

st.write("Upload a CSV file containing the 30 diagnostic features.")

# -------------------------
# Upload CSV
# -------------------------

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")

    st.dataframe(df)

    # -------------------------
    # Prediction
    # -------------------------

    if st.button("Predict"):

        try:

            scaled_data = scaler.transform(df)

            predictions = model.predict(scaled_data)

            probability = model.predict_proba(scaled_data)

            result = df.copy()

            result["Prediction"] = [
                "Benign" if p == 1 else "Malignant"
                for p in predictions
            ]

            result["Confidence (%)"] = (
                probability.max(axis=1) * 100
            ).round(2)

            st.success("Prediction Completed")

            st.dataframe(result)

            csv = result.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Result CSV",
                csv,
                file_name="prediction_result.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Error : {e}")