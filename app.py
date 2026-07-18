
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("decision_tree_model.pkl")
features = joblib.load("feature_names.pkl")

st.set_page_config(page_title="AMR Prediction", layout="wide")

st.title("🧬 Antimicrobial Resistance Prediction")
st.write("Upload a CSV file to predict the resistance classes.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(data.head())

    missing = [col for col in features if col not in data.columns]

    if missing:
        st.error(f"Missing columns: {missing}")
    else:
        predictions = model.predict(data[features])
        data["Prediction"] = predictions

        st.success("Prediction completed successfully!")
        st.dataframe(data)

        csv = data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Results",
            csv,
            "predictions.csv",
            "text/csv"
        )
