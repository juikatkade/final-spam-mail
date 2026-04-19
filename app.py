"""
app.py
------
Streamlit UI for the Hybrid SMS Spam Detector.
Premium AI SaaS style UI with custom heuristics.
"""

import os
import pickle
import numpy as np
import streamlit as st

from preprocessing import clean_text
from features import extract_handcrafted, build_feature_matrix

# Attempt to load PyTorch & Transformers
try:
    import torch
    import scipy
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    DEVICE = "cpu"

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Spam Detection",
    page_icon="🛡️",
    layout="centered"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }
  
  /* Modern AI Gradient Background */
  .stApp {
    background: linear-gradient(135deg, #020617, #1e3a8a, #312e81);
    color: #e2e8f0;
    min-height: 100vh;
  }
  
  /* Main Container */
  .main-wrapper {
    max-width: 680px;
    margin: 0 auto;
    padding: 3rem 1.5rem;
    animation: fadeIn 0.8s ease-in-out;
  }

  /* Glassmorphism Card */
  .glass-card {
    background: rgba(15, 23, 42, 0.4);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 24px;
    padding: 32px;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.1);
  }

  /* Typography */
  .header-title {
    text-align: center;
    font-weight: 800;
    font-size: 3rem;
    margin-bottom: 0.5rem;
    background: linear-gradient(to right, #ffffff, #93c5fd);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
  }
  .header-subtitle {
    text-align: center;
    font-weight: 500;
    font-size: 1.1rem;
    color: #94a3b8;
    margin-bottom: 2rem;
  }

  /* Input TextArea */
  .stTextArea textarea {
    background: rgba(2, 6, 23, 0.5) !important;
    border: 1px solid rgba(148, 163, 184, 0.15) !important;
    color: #f8fafc !important;
    border-radius: 16px;
    font-size: 16px;
    padding: 1.2rem;
    box-shadow: inset 0 2px 4px rgba(0,0,0,0.3);
    transition: all 0.3s ease;
  }
  .stTextArea textarea:focus {
    border-color: #06b6d4 !important;
    box-shadow: 0 0 15px rgba(6, 182, 212, 0.3), inset 0 2px 4px rgba(0,0,0,0.3) !important;
    outline: none !important;
  }
  
  /* Primary Button */
  .stButton > button {
    background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%);
    color: white;
    font-weight: 700;
    font-size: 17px;
    letter-spacing: 0.5px;
    border: none;
    border-radius: 16px;
    padding: 0.9rem 2rem;
    width: 100%;
    margin-top: 1rem;
    transition: all 0.3s ease;
    box-shadow: 0 8px 25px rgba(6, 182, 212, 0.4);
  }
  .stButton > button:hover {
    transform: translateY(-3px) scale(1.02);
    box-shadow: 0 12px 30px rgba(6, 182, 212, 0.6);
    color: white;
  }

  /* Result Cards */
  .result-card-spam {
    background: linear-gradient(135deg, rgba(220, 38, 38, 0.15) 0%, rgba(153, 27, 27, 0.4) 100%);
    border: 1px solid rgba(220, 38, 38, 0.5);
    border-radius: 24px;
    padding: 40px 24px;
    text-align: center;
    box-shadow: 0 15px 50px rgba(220, 38, 38, 0.2);
    animation: slideUpFade 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
  }
  
  .result-card-safe {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(6, 95, 70, 0.4) 100%);
    border: 1px solid rgba(16, 185, 129, 0.5);
    border-radius: 24px;
    padding: 40px 24px;
    text-align: center;
    box-shadow: 0 15px 50px rgba(16, 185, 129, 0.2);
    animation: slideUpFade 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
  }

  .title-icon { font-size: 3.5rem; margin-bottom: 0.5rem; filter: drop-shadow(0 4px 6px rgba(0,0,0,0.3)); }
  .result-title { font-size: 2rem; font-weight: 800; margin-bottom: 0.5rem; letter-spacing: -0.5px; }
  .confidence-text { font-size: 4.5rem; font-weight: 800; letter-spacing: -2px; margin: 0.5rem 0; line-height: 1; }
  
  .safe-text { color: #10b981; text-shadow: 0 2px 10px rgba(16, 185, 129, 0.3); }
  .spam-text { color: #ef4444; text-shadow: 0 2px 10px rgba(239, 68, 68, 0.3); }

  /* Explanation section */
  .explanation-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #cbd5e1;
    margin-top: 2rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    padding-bottom: 0.5rem;
    text-align: left;
  }
  
  .explanation-box {
    background: rgba(2, 6, 23, 0.4);
    border-radius: 16px;
    padding: 24px;
    text-align: left;
    border: 1px solid rgba(255,255,255,0.05);
  }
  
  .explanation-item {
    font-size: 16px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    color: #e2e8f0;
    font-weight: 500;
  }
  .explanation-item:last-child { margin-bottom: 0; }
  .explanation-icon { margin-right: 14px; font-size: 1.3rem; }

  /* Animations */
  @keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
  }
  @keyframes slideUpFade {
    from { opacity: 0; transform: translateY(30px); }
    to { opacity: 1; transform: translateY(0); }
  }
</style>
""", unsafe_allow_html=True)

# ─── Load Models ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Initializing AI Engine...")
def load_models():
    tfidf, xgb, meta_clf, tokenizer, bert = None, None, None, None, None
    try:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('xgb_model.pkl', 'rb') as f:
            xgb = pickle.load(f)
    except Exception:
        return None, None, None, None, None

    if TRANSFORMERS_AVAILABLE and os.path.exists('meta_model.pkl') and os.path.exists('distilbert_local'):
        try:
            with open('meta_model.pkl', 'rb') as f:
                meta_clf = pickle.load(f)
            tokenizer = AutoTokenizer.from_pretrained('distilbert_local')
            bert = AutoModelForSequenceClassification.from_pretrained('distilbert_local').to(DEVICE)
            bert.eval()
        except Exception:
            meta_clf, tokenizer, bert = None, None, None
            
    return tfidf, xgb, meta_clf, tokenizer, bert

def get_bert_prob(text: str, tokenizer, bert):
    enc = tokenizer(
        [text], padding=True, truncation=True,
        max_length=64, return_tensors='pt'
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        out = bert(**enc)
    probs = scipy.special.softmax(out.logits.cpu().numpy(), axis=1)
    return probs[0, 1]

def spam_keyword_score(text):
    spam_words = ['offer', 'discount', 'win', 'free', 'loan', 'earn', 'job', 'urgent', 'immediately', 'hurry']
    text_lower = text.lower()
    return sum(1 for word in spam_words if word in text_lower)

def ham_score(text):
    ham_words = ['assignment', 'meeting', 'appointment', 'doctor', 'class', 'exam', 'project', 'schedule', 'confirmed', 'reminder']
    text_lower = text.lower()
    return sum(1 for word in ham_words if word in text_lower)

# ─── Main UI ──────────────────────────────────────────────────────────────────

st.markdown('<div class="main-wrapper">', unsafe_allow_html=True)

st.markdown("<div class='header-title'>AI Spam Detection System</div>", unsafe_allow_html=True)
st.markdown("<div class='header-subtitle'>Smart detection using Machine Learning + NLP</div>", unsafe_allow_html=True)

tfidf, xgb, meta_clf, tokenizer, bert = load_models()

st.markdown('<div class="glass-card">', unsafe_allow_html=True)
message = st.text_area("Message content", placeholder="Paste your message here...", height=140, label_visibility="collapsed")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    scan_clicked = st.button("Scan Message")
st.markdown('</div>', unsafe_allow_html=True)

if scan_clicked:
    if not message.strip():
        st.warning("Please enter a message to scan.")
    else:
        if xgb is None or tfidf is None:
            st.error("Error: ML Models not found. Please ensure 'tfidf_vectorizer.pkl' and 'xgb_model.pkl' exist.")
        else:
            with st.spinner("Analyzing semantics..."):
                cleaned = clean_text(message)
                tfidf_vec = tfidf.transform([cleaned])
                hc = extract_handcrafted([message])
                X_xgb = build_feature_matrix(tfidf_vec, hc)
                prob_xgb = xgb.predict_proba(X_xgb)[0, 1]

                if meta_clf and tokenizer and bert:
                    try:
                        prob_bert = get_bert_prob(message, tokenizer, bert)
                        X_meta = np.array([[prob_xgb, prob_bert]])
                        model_prob = meta_clf.predict_proba(X_meta)[0, 1]
                    except Exception:
                        model_prob = prob_xgb
                else:
                    model_prob = prob_xgb
                
                # Apply custom heuristics
                final_score = model_prob
                text_lower = message.lower()
                
                ham_kw = ham_score(message)
                spam_kw = spam_keyword_score(message)
                has_link = "http" in text_lower or "https" in text_lower
                
                if ham_kw > 0:
                    final_score -= 0.3
                else:
                    spam_boost = 0.0
                    if has_link:
                        spam_boost += 0.2
                    if spam_kw > 0:
                        spam_boost += 0.2
                        
                    final_score += min(0.3, spam_boost)
                    
                final_score = max(0.0, min(1.0, final_score))
                
                threshold = 0.50
                is_spam = final_score > threshold
                
                # Explanation logic
                explanations = []
                if has_link:
                    explanations.append(("⚠️", "Contains suspicious link"))
                if spam_kw > 0:
                    explanations.append(("⚠️", "Uses promotional or urgency language"))
                
                if ham_kw > 0:
                    explanations.append(("✔", "Looks like normal conversational message"))
                elif is_spam and not explanations:
                    explanations.append(("⚠️", "Matches known spam patterns"))
                elif not is_spam and not explanations:
                    explanations.append(("✔", "Clean text pattern detected"))

                st.markdown("<div style='height: 40px;'></div>", unsafe_allow_html=True)

                if is_spam:
                    spam_html = f"""
                    <div class="result-card-spam">
                        <div class="title-icon">🚨</div>
                        <div class="result-title spam-text">Spam Detected</div>
                        <div class="confidence-text spam-text">{final_score:.1%}</div>
                        <div style="color: #cbd5e1; font-weight: 600; letter-spacing: 2px; text-transform: uppercase; font-size: 0.85rem; margin-bottom: 1rem;">Confidence Score</div>
                    </div>
                    """
                    st.markdown(spam_html, unsafe_allow_html=True)
                else:
                    safe_html = f"""
                    <div class="result-card-safe">
                        <div class="title-icon">✅</div>
                        <div class="result-title safe-text">Safe Message</div>
                        <div class="confidence-text safe-text">{final_score:.1%}</div>
                        <div style="color: #cbd5e1; font-weight: 600; letter-spacing: 2px; text-transform: uppercase; font-size: 0.85rem; margin-bottom: 1rem;">Confidence Score</div>
                    </div>
                    """
                    st.markdown(safe_html, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("### Why this result?")
                for icon, text in explanations:
                    st.markdown(f"{icon} **{text}**")

st.markdown('</div>', unsafe_allow_html=True)
