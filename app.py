
import streamlit as st
import joblib
import re

# Page configuration
st.set_page_config(
    page_title="Disease Information Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Load trained model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load("models/disease_model.pkl")
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")
    return model, tfidf

model, tfidf = load_model()

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Application title
st.title("🤖 Disease Information Chatbot")

st.write(
    "Enter a symptom description to explore "
    "the predicted dataset category."
)

# Medical safety warning
st.warning(
    "Educational project only. This chatbot does not "
    "diagnose diseases or replace medical advice. "
    "Do not use its predictions for treatment decisions."
)

# User input
user_input = st.text_area(
    "Describe your symptoms:",
    placeholder="Example: I have fever and headache"
)

# Prediction button
if st.button("Predict Dataset Label"):

    if not user_input.strip():
        st.error("Please enter a symptom description.")

    elif len(user_input.strip()) < 10:
        st.error("Please enter a more detailed description.")

    else:
        cleaned_input = clean_text(user_input)

        if not cleaned_input:
            st.error("Please enter a valid text description.")

        else:
            # Convert input into numerical features
            input_tfidf = tfidf.transform([cleaned_input])

            # Predict dataset label
            prediction = model.predict(input_tfidf)

            # Display result
            st.subheader("Chatbot Response")

            st.success(
                f"Predicted dataset label: {prediction[0]}"
            )

            st.info(
                "This is a machine-learning text classification "
                "result, not a confirmed medical condition."
            )

# Footer
st.divider()

st.caption(
    "Developed as an educational Machine Learning and NLP project."
)
