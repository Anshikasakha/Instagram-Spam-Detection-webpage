# app.py

import streamlit as st
import pickle

# Load the saved model and vectorizer
with open("spam_detector.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Streamlit app setup
st.set_page_config(page_title="Instagram Spam Detector", layout="centered")
st.title("🚫 Instagram Spam Comment Detector")
st.markdown("Enter an Instagram comment below to detect whether it's **spam** or **not** using an ML model.")

# Input text box
comment = st.text_area("Write a comment to check:")

# Prediction logic
if st.button("Check"):
    if comment.strip() != "":
        comment_vectorized = vectorizer.transform([comment.lower()])
        prediction = model.predict(comment_vectorized)[0]
        if prediction == 1:
            st.error("⚠️ This comment is likely **SPAM**.")
        else:
            st.success("✅ This comment is likely **NOT SPAM**.")
    else:
        st.warning("Please enter a comment.")
