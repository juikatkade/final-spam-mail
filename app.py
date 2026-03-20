import streamlit as st
import pickle

# Load vectorizer and model
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("📨 SMS Spam Detector")

message = st.text_area("Enter your message here:")

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message to check!")
    else:
        vector = vectorizer.transform([message])
        result = model.predict(vector)[0]
        st.success("Spam 🚫" if result == 1 else "Ham ✅")
