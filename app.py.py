import re
import joblib
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="News Topic Classifier", page_icon="📰")

stop_words = set(ENGLISH_STOP_WORDS)


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    model = joblib.load("best_model.pkl")
    return vectorizer, model


def clean_text(text):
    text = re.sub(r"[^a-zA-Z\s]", " ", text).lower()
    return " ".join(w for w in text.split() if w not in stop_words)


def predict(news, vectorizer, model):
    clean = clean_text(news)
    if not clean:
        return None
    vec = vectorizer.transform([clean])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
    else:  # LinearSVC / SGD: convert decision scores to probabilities (softmax)
        s = model.decision_function(vec)[0]
        e = np.exp(s - s.max())
        probs = e / e.sum()
    return dict(zip([str(c) for c in model.classes_], probs))


vectorizer, model = load_artifacts()

st.title("📰 News Topic Classifier")
st.write("AIC354 Semester Project – TF-IDF + Machine Learning model trained on the full "
         "AG News dataset (120,000 articles). Classes: **World, Sports, Business, Sci/Tech**.")

examples = {
    "Sports": "Manchester United beat Liverpool 3-1 in a thrilling Premier League match",
    "Business": "Oil prices fall as stock markets react to interest rate cuts",
    "Sci/Tech": "Apple unveils new chip and AI features for its latest laptops",
    "World": "Leaders meet at the UN summit to discuss the peace agreement",
}
choice = st.selectbox("Try an example (optional)", ["-- write your own --"] + list(examples))
default = examples.get(choice, "")
news = st.text_area("Enter an English news headline / description", value=default, height=120)

if st.button("Predict Topic", type="primary"):
    if not news.strip():
        st.warning("Please enter some news text.")
    else:
        result = predict(news, vectorizer, model)
        if result is None:
            st.warning("Text has no usable words. Please write a longer sentence.")
        else:
            top = max(result, key=result.get)
            st.success(f"Predicted Topic: **{top}** ({result[top]:.1%})")
            st.bar_chart(result)
