
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.datasets import load_breast_cancer

# ---------------- PAGE CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Breast Cancer AI | Classification",
    page_icon="🎗️",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

model = joblib.load(BASE_DIR / "breast_cancer_model.pkl")
feature_names = joblib.load(BASE_DIR / "feature_names.pkl")

cancer = load_breast_cancer()

dataset = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)

default_values = dataset.median()

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
h1 {
    color: #17365d;
}
h2, h3 {
    color: #245b78;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e1e8ef;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.title("🎗️ Breast Cancer Classification")
st.subheader("Machine Learning Based Healthcare Application")

st.write(
    "An educational application that uses Machine Learning "
    "to classify breast cancer measurements."
)

st.divider()

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("About the Project")

    st.write(
        "This project explores the use of machine learning "
        "for breast cancer classification."
    )

    st.markdown("### Technologies Used")

    st.write("• Python")
    st.write("• Pandas and NumPy")
    st.write("• Scikit-learn")
    st.write("• Random Forest")
    st.write("• Streamlit")

    st.divider()

    st.markdown("### Model Information")
    st.write("Algorithm: Random Forest")
    st.write("Dataset: Wisconsin Breast Cancer Dataset")
    st.write("Features: 30")

    st.caption(
        "Developed as an academic Biotechnology "
        "and Data Science project."
    )

# ---------------- PERFORMANCE OVERVIEW ----------------

st.markdown("### Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Test Accuracy", "97.37%")

with col2:
    st.metric("Training Algorithm", "Random Forest")

with col3:
    st.metric("Input Features", "30")

st.caption(
    "Accuracy is measured on the held-out test dataset, "
    "not on individual predictions."
)

st.divider()

# ---------------- INPUT SECTION ----------------

st.markdown("### Enter Feature Measurements")

st.info(
    "Enter the 30 measurement values below. "
    "Default values are dataset medians provided for demonstration."
)

input_values = {}

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        with col1 if i % 2 == 0 else col2:

            input_values[feature] = st.number_input(
                feature,
                value=float(default_values[feature]),
                format="%.4f",
                key=f"input_{i}"
            )

    submitted = st.form_submit_button(
        "🔍 Predict Classification",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------

if submitted:

    input_data = pd.DataFrame(
        [input_values],
        columns=feature_names
    )

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    probability_results = dict(
        zip(model.classes_, probabilities)
    )

    st.divider()

    st.markdown("## Prediction Results")

    if prediction == "Benign":
        st.success("Model Prediction: BENIGN")
    else:
        st.error("Model Prediction: MALIGNANT")

    st.markdown("### Model-Estimated Class Probabilities")

    prob_col1, prob_col2 = st.columns(2)

    with prob_col1:
        st.metric(
            "Benign",
            f"{probability_results.get('Benign', 0) * 100:.2f}%"
        )

        st.progress(
            float(probability_results.get("Benign", 0))
        )

    with prob_col2:
        st.metric(
            "Malignant",
            f"{probability_results.get('Malignant', 0) * 100:.2f}%"
        )

        st.progress(
            float(probability_results.get("Malignant", 0))
        )

    st.caption(
        "These values are model-estimated probabilities, "
        "not medical certainty."
    )

# ---------------- FOOTER ----------------

st.divider()

st.markdown("### About This Application")

st.write(
    "This project demonstrates how machine learning "
    "can be applied to a breast cancer classification dataset."
)

st.warning(
    "Disclaimer: This application is developed strictly for "
    "educational and academic purposes. It is not clinically "
    "validated and must not be used for medical diagnosis "
    "or treatment decisions."
)
