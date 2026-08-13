import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from pathlib import Path

# -----------------------------
# Download NLTK data
# -----------------------------
nltk.download("stopwords")

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "logistic_regression.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

# -----------------------------
# Load model and vectorizer
# -----------------------------
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# -----------------------------
# Text Preprocessing
# -----------------------------
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML
    text = re.sub(r"<.*?>", "", text)

    # Keep only alphabets
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# -----------------------------
# Prediction Function
# -----------------------------
def predict_news(news):

    vector = vectorizer.transform([news])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    if prediction == 0:
        return "🟢 REAL NEWS", probability[0]
    else:
        return "🔴 FAKE NEWS", probability[1]

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection using Machine Learning")

st.write(
"""
This application predicts whether a news article is **Real** or **Fake**
using a Logistic Regression Machine Learning model.
"""
)

st.sidebar.title("Model Information")

st.sidebar.write("Algorithm : Logistic Regression")
st.sidebar.write("Vectorizer : TF-IDF")
st.sidebar.write("Dataset : WELFake")

news = st.text_area(
    "Enter News Article",
    height=250
)

if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter a news article.")

    else:

        result, confidence = predict_news(news)

        st.subheader("Prediction")

        if "REAL" in result:
            st.success(result)
        else:
            st.error(result)

        st.write(f"Confidence : **{confidence*100:.2f}%**")