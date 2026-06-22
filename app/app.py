"""
app.py

Streamlit UI for the Phishing Website Detector.
Loads the trained model, scaler, and feature name order, accepts a URL from
the user, extracts features live via feature_extractor.py, scales them, and
displays a prediction.

Run with:  streamlit run app/app.py
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd
from feature_extractor import extract_features

st.set_page_config(
    page_title="Phishing Website Detector",
    page_icon="🛡️",
    layout="centered",
)

# ---- Custom styling ----
st.markdown(
    """
    <style>
    .main { background-color: #f7fafa; }
    h1 { color: #1F4E5C; }
    div.stButton > button {
        background-color: #1F4E5C;
        color: white;
        border-radius: 8px;
        padding: 0.5em 1.5em;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #163a45;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    """Loads the trained model, scaler, and expected feature order.
    Cached so this only runs once per app session, not on every click.
    """
    model = joblib.load("../models/phishing_model.pkl")
    scaler = joblib.load("../models/scaler.pkl")
    feature_names = joblib.load("../models/feature_names.pkl")
    return model, scaler, feature_names


st.title("🛡️ Phishing Website Detector")
st.write(
    "Paste a website URL below to check whether it looks legitimate or "
    "shows signs of being a phishing site."
)

# Load model artifacts -- show a friendly error if they're missing rather than crashing
try:
    model, scaler, feature_names = load_artifacts()
    artifacts_loaded = True
except FileNotFoundError:
    artifacts_loaded = False
    st.error(
        "Model files not found. Make sure `phishing_model.pkl`, `scaler.pkl`, "
        "and `feature_names.pkl` are in the `models/` folder (train them first "
        "in notebooks/analysis.ipynb, then download them there)."
    )

url_input = st.text_input("Website URL", placeholder="https://example.com")
check_clicked = st.button("Check Website")

if check_clicked and artifacts_loaded:
    if not url_input.strip():
        st.warning("Please enter a URL first.")
    else:
        with st.spinner("Analyzing the website..."):
            result = extract_features(url_input)

        if "error" in result:
            st.warning(
                f"Couldn't fully reach this site ({result['error']}). "
                "Showing a prediction based on URL-only features, which may be less reliable."
            )

        # Build the feature vector in the exact order the model expects
        try:
            feature_values = [result[name] for name in feature_names]
        except KeyError as missing:
            st.error(
                f"Feature mismatch: {missing} is expected by the model but was not "
                "produced by feature_extractor.py. Check that FEATURE_ORDER in "
                "feature_extractor.py matches models/feature_names.pkl exactly."
            )
            st.stop()

        feature_df = pd.DataFrame([feature_values], columns=feature_names)

        # CRITICAL: scale before predicting -- the model was trained on scaled data
        feature_scaled = scaler.transform(feature_df)

        prediction = model.predict(feature_scaled)[0]
        probabilities = model.predict_proba(feature_scaled)[0]
        confidence = max(probabilities) * 100

        if prediction == 1:
            st.success(f"✅ This looks like a **legitimate** website. ({confidence:.1f}% confidence)")
        else:
            st.error(f"⚠️ This looks like a **phishing** website. ({confidence:.1f}% confidence)")

        with st.expander("See extracted feature values"):
            st.dataframe(feature_df.T.rename(columns={0: "Value"}))

elif check_clicked and not artifacts_loaded:
    st.warning("Cannot make a prediction until the model files are available. See the error above.")
