from pathlib import Path

import joblib
import streamlit as st


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "spam_model.joblib")


model = load_model()

st.title("Email Spam Detector")
email = st.text_area("Enter your email")

if st.button("Check"):
    if not email.strip():
        st.warning("Pehle email likhein")
    elif model.predict([email])[0] == "spam":
        st.error("Spam Email")
    else:
        st.success("Not Spam Email")
