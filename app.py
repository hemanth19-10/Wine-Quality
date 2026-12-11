
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "wine-quality.pkl"
    return joblib.load(model_path)

model = load_model()

# Application title
st.title("🍷 Wine Quality Prediction")
st.write("Enter the wine chemical properties to predict its quality.")

st.divider()

# Input form
with st.form("wine_inputs"):

    st.subheader("Enter Wine Properties")

    col1, col2 = st.columns(2)

    with col1:
        fixed = st.number_input(
            "Fixed Acidity",
            min_value=3.0,
            max_value=16.0,
            value=7.0,
            step=0.1
        )

        volatile = st.number_input(
            "Volatile Acidity",
            min_value=0.0,
            max_value=2.0,
            value=0.5,
            step=0.01
        )

        citric = st.number_input(
            "Citric Acid",
            min_value=0.0,
            max_value=2.0,
            value=0.3,
            step=0.01
        )

        residual = st.number_input(
            "Residual Sugar",
            min_value=0.0,
            max_value=20.0,
            value=2.0,
            step=0.1
        )

        chlorides = st.number_input(
            "Chlorides",
            min_value=0.0,
            max_value=2.0,
            value=0.08,
            step=0.01
        )

        freesulfur = st.number_input(
            "Free Sulfur Dioxide",
            min_value=0.0,
            max_value=100.0,
            value=15.0
        )

    with col2:
        sulfurdioxide = st.number_input(
            "Total Sulfur Dioxide",
            min_value=0.0,
            max_value=300.0,
            value=46.0
        )

        density = st.number_input(
            "Density",
            min_value=0.9,
            max_value=1.1,
            value=0.997,
            step=0.001,
            format="%.4f"
        )

        ph = st.number_input(
            "pH Value",
            min_value=2.0,
            max_value=5.0,
            value=3.3,
            step=0.01
        )

        sulphates = st.number_input(
            "Sulphates",
            min_value=0.0,
            max_value=3.0,
            value=0.6,
            step=0.01
        )

        alcohol = st.number_input(
            "Alcohol",
            min_value=0.0,
            max_value=20.0,
            value=10.0,
            step=0.1
        )

    submit = st.form_submit_button(
        "🍷 Predict Wine Quality",
        use_container_width=True
    )

# Prediction
if submit:

    data = pd.DataFrame([{
        "fixed acidity": fixed,
        "volatile acidity": volatile,
        "citric acid": citric,
        "residual sugar": residual,
        "chlorides": chlorides,
        "free sulfur dioxide": freesulfur,
        "total sulfur dioxide": sulfurdioxide,
        "density": density,
        "pH": ph,
        "sulphates": sulphates,
        "alcohol": alcohol
    }])

    try:
        prediction = model.predict(data)[0]

        st.divider()
        st.subheader("Prediction Result")

        st.write(f"Predicted Class: **{prediction}**")

        if prediction == 1:
            st.success("🍷 Good Quality Wine!")
        else:
            st.warning("Wine classified as Bad Quality.")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
