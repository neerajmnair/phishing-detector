import streamlit as st
import joblib
import re
import numpy as np
import nltk
from scipy.sparse import hstack
from nltk.corpus import stopwords

# Load Models

model = joblib.load("./models/model.pkl")
tfidf = joblib.load("./models/tfidf.pkl")

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))
# Text Preprocessing

def clean_text(text):

    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def tokenize(text):
    return text.split()


def remove_stopwords(tokens):
    return [word for word in tokens if word not in stop_words]

# Metadata Extraction

keywords = [
    "verify",
    "password",
    "account",
    "urgent",
    "click",
    "login",
    "bank",
    "security",
    "confirm",
    "update"
]


def extract_metadata(raw_text):
    url_count = len(
        re.findall(r'http[s]?://|www\.', raw_text)
    )

    exclamation_count = raw_text.count("!")

    uppercase_words = sum(
        word.isupper()
        for word in raw_text.split()
    )

    email_length = len(raw_text)

    keyword_count = sum(
        raw_text.lower().count(word)
        for word in keywords
    )

    word_count = len(raw_text.split())

    metadata = np.array([[
        url_count,
        exclamation_count,
        uppercase_words,
        email_length,
        keyword_count,
        word_count
    ]])

    return metadata

# Prediction

def predict_email(email):

    metadata = extract_metadata(email)
    cleaned = clean_text(email)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    processed = " ".join(tokens)
    tfidf_vector = tfidf.transform([processed])
    final_features = hstack([tfidf_vector, metadata])
    prediction = model.predict(final_features)[0]
    confidence = model.predict_proba(final_features)[0].max()

    return prediction, confidence, metadata

# Streamlit UI

st.set_page_config(
    page_title="AI Phishing Email Detector",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI-Driven Phishing Email Detection")

st.write(
    "Paste an email below to determine whether it is **Legitimate** or **Phishing**."
)

email = st.text_area(
    "Email",
    height=250,
    placeholder="Paste email here..."
)

if st.button("Analyze Email"):

    if email.strip() == "":
        st.warning("Please enter an email.")

    else:
        prediction, confidence, metadata = predict_email(email)
        st.divider()

        if prediction == 0:
            st.error("🚨 Phishing Email Detected")

        else:
            st.success("✅ Legitimate Email")

        st.metric(
            "Confidence",
            f"{confidence*100:.2f}%"
        )

        st.subheader("Extracted Metadata")

        names = [
            "URLs",
            "Exclamation Marks",
            "Uppercase Words",
            "Email Length",
            "Keyword Count",
            "Word Count"
        ]

        cols = st.columns(3)

        for i, (name, value) in enumerate(zip(names, metadata[0])):
            cols[i % 3].metric(name, int(value))

st.sidebar.title("About")

st.sidebar.info(
"""
### Model

Random Forest

### Features

- TF-IDF
- URL Count
- Keyword Count
- Uppercase Words
- Exclamation Marks
- Email Length
- Word Count

Developed using
- Python
- Scikit-learn
- Streamlit
"""
)