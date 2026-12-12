from pathlib import Path
import streamlit as st
import joblib

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():

    model_path = BASE_DIR / "models" / "disease_model.pkl"
    tfidf_path = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if not tfidf_path.exists():
        raise FileNotFoundError(f"Vectorizer file not found: {tfidf_path}")

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)

    return model, tfidf

model, tfidf = load_model()
