import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

try:
    nltk.download('stopwords', quiet=True)
except:
    pass

# Page config
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

# Load models and vectorizers
base_path = os.path.dirname(__file__)

with open(os.path.join(base_path, 'sentiment_model.pkl'), 'rb') as f:
    lr_model = pickle.load(f)

with open(os.path.join(base_path, 'nb_model.pkl'), 'rb') as f:
    nb_model = pickle.load(f)

with open(os.path.join(base_path, 'svm_model.pkl'), 'rb') as f:
    svm_model = pickle.load(f)

with open(os.path.join(base_path, 'tfidf_vectorizer.pkl'), 'rb') as f:
    tfidf = pickle.load(f)

with open(os.path.join(base_path, 'count_vectorizer.pkl'), 'rb') as f:
    cv = pickle.load(f)

# Text preprocessing (using simple split instead of word_tokenize)
ps = PorterStemmer()
try:
    stop_words = set(stopwords.words('english'))
except:
    stop_words = set()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [ps.stem(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Title
st.title("💬 Sentiment Analysis App")
st.write("Enter a customer review below to classify it as **Positive**, **Negative**, or **Neutral**.")
st.markdown("---")

# Input fields
col1, col2 = st.columns(2)

with col1:
    classifier = st.selectbox("Choose Classifier", ["Logistic Regression", "Naive Bayes", "SVM"])

with col2:
    vectorizer_choice = st.selectbox("Feature Extraction", ["TF-IDF", "CountVectorizer"])

review_text = st.text_area("Enter Customer Review", placeholder="Type your review here...", height=150)

st.markdown("---")

# Predict button
if st.button("🔍 Analyze Sentiment"):
    if review_text.strip() == "":
        st.warning("⚠️ Please enter a review to analyze.")
    else:
        cleaned = preprocess_text(review_text)

        # Predict
        if classifier == "Logistic Regression":
            prediction = lr_model.predict(tfidf.transform([cleaned]))[0]
            probability = lr_model.predict_proba(tfidf.transform([cleaned]))[0]
            classes = lr_model.classes_
        elif classifier == "Naive Bayes":
            prediction = nb_model.predict(cv.transform([cleaned]))[0]
            probability = nb_model.predict_proba(cv.transform([cleaned]))[0]
            classes = nb_model.classes_
        else:
            prediction = svm_model.predict(tfidf.transform([cleaned]))[0]
            probability = None
            classes = svm_model.classes_

        st.markdown("---")

        if prediction == "Positive":
            st.success(f"😊 **Sentiment: POSITIVE**")
            st.markdown("### 🌟 Insights:")
            st.write("- Customer is satisfied with the product/service")
            st.write("- Consider using this review as a testimonial")
            st.write("- Engage with customer to build loyalty")
            st.write("- Offer upsell or referral opportunities")

        elif prediction == "Negative":
            st.error(f"😠 **Sentiment: NEGATIVE**")
            st.markdown("### 🚨 Recommended Actions:")
            st.write("- Immediately follow up with the customer")
            st.write("- Offer a refund, replacement, or compensation")
            st.write("- Escalate to customer support team")
            st.write("- Analyze root cause to prevent future issues")

        else:
            st.info(f"😐 **Sentiment: NEUTRAL**")
            st.markdown("### 💡 Suggestions:")
            st.write("- Reach out to understand customer needs better")
            st.write("- Offer personalized recommendations")
            st.write("- Encourage customer to leave detailed feedback")
            st.write("- Monitor for any shift in sentiment over time")

        # Show probability bar
        if probability is not None:
            st.markdown("---")
            st.markdown("### 📊 Prediction Probabilities")
            prob_df = pd.DataFrame({
                'Sentiment': classes,
                'Probability': probability
            })
            st.bar_chart(prob_df.set_index('Sentiment'))

        # Show preprocessed text
        st.markdown("---")
        st.markdown("### 🔎 Preprocessed Text")
        st.code(cleaned)
