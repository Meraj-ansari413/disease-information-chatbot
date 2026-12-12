from pathlib import Path
import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="Disease Information Chatbot",
    page_icon="🤖",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model_path = BASE_DIR / "models" / "disease_model.pkl"
    tfidf_path = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)

    return model, tfidf

model, tfidf = load_model()
